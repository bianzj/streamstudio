// VoxelEB CPU 节点断点：仅保存跨节点状态，用输入指纹和记录校验和拒绝不兼容或损坏的数据。

#pragma once

// VoxelEB native CPU only. A checkpoint is the committed state at the END of
// a weather node, not a cache of output products. Keep the original start;
// extend end, and optionally append/replace future forcing. No GPU/flow state.
#include "cpu_canopy_balance.h"
#include "cpu_water_input.h"
#include "voxel_water_field.h"  // 2026-12-15：逐体元水柱断点
#include "../shared/io/engine_environment.h"
#include "../shared/physics/energy_convergence.h"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <type_traits>

namespace histream::voxeleb {

class CpuEbCheckpoint {
    // Native binary v1: fixed-width header, cell records, checksum over header
    // and records. Bump version for incompatible state/physics changes.
    static constexpr uint64_t magic = 0x504342454c584f56ULL; // VOXLEBCP, little endian
    static constexpr uint64_t version = 1;
    using Header = std::array<uint64_t, 8>;
    static_assert(sizeof(float) == 4 && sizeof(SoilState) == sizeof(float) *
        (3 + kCpuSoilColumnLayers + 2 * (kCpuSoilHistoryNodes + kCpuSoilMemoryModes)));

    // FNV-1a for accidental corruption and compatibility checks, not authentication.
    struct Hash {
        uint64_t value = 14695981039346656037ULL;
        // 将可平凡复制对象的原始字节依次纳入 FNV-1a 校验。
        template<class T> void add(const T& item) {
            static_assert(std::is_trivially_copyable_v<T>);
            const auto* p = reinterpret_cast<const unsigned char*>(&item);
            for (size_t i = 0; i < sizeof(T); ++i) value = (value ^ p[i]) * 1099511628211ULL;
        }
        // 按参数顺序累积各字段；改变顺序也会改变指纹。
        template<class... T> void fields(const T&... items) { (add(items), ...); }
    };

    const FileIO& input;
    const VoxelebIO& scene;
    const bool canopy;
    CpuWaterInput& water;
    // 2026-12-15：逐体元水柱（可空）。水量平衡断点由 v2（全场单水柱 3 个 double）改为 v3（柱数 + 每柱 3 个 double）；
    //   旧 v2 断点不兼容，按“冷启动重算”回退并提示。未启用水量平衡的 v1 断点不变。
    // 2026-12-15：v4 = 每柱 3 个 θ + 冠层截留量 + 待入流地表水（侧向汇流与截留的持久状态）；旧 v2/v3 断点冷启动并提示。
    // 2026-12-15：v5 = v4 + 每柱地表积水深 + Green–Ampt 事件累计入渗（积水与入渗的持久状态）；旧 v4 冷启动并提示。
    // 2026-12-15：v6：记录布局同 v5，但积水深的含义变为地表漫流状态（overlandFlow = kinematic 时节点末仍在流动的地表水），
    //   且层间下渗缺省改为 Campbell；旧 v5 冷启动并提示。
    VoxelWaterField* field;
    static constexpr uint64_t waterVersion = 6;
    // 未启用土壤水时沿用基础版本，否则使用含水柱状态的版本。
    uint64_t stateVersion() const { return water.enabled ? waterVersion : version; }
    std::filesystem::path output;
    Hash signature;
    int next;

    // Fingerprint resolved physical inputs, not file names, host pointers,
    // temporary run directories or future weather. Link order is significant.
    void fingerprint() {
        const auto& project = *input.m_pVoxelebXml;
        const auto& bg = project.scenexml.background;
        const auto& cfg = project.settingxml;
        const auto& mesh = *scene.m_meshio;
        const auto& soil = mesh.soilsets.at(mesh.meshLinks.at(0).bioId);
        auto& h = signature;
        h.fields(scene.startTimeNode, scene.lat, scene.lon, scene.m_year, scene.m_timezone,
                 bg.sceneSize.x, bg.sceneSize.y, bg.sceneSize.z, bg.sceneOrigin.x, bg.sceneOrigin.y, bg.sceneOrigin.z,
                 bg.stepsize_surface, bg.stepsize_height, bg.voxelFillThreshold, project.meteoxml.meta.Tsold,
                 project.lightxml.diffuseFractionMode, project.lightxml.direct, project.lightxml.diffuse,
                 cfg.stabilityCorrection, cfg.stabilityPrescribedL, cfg.heatRoughnessKb, cfg.soilBottomBoundary,
                 cfg.maxUnconvergedFraction, cfg.longwaveFallback,
                 soil.method, soil.rss, soil.rssMethod, soil.thermalMethod, soil.cs, soil.rhos, soil.lambdas,
                  soil.Tsoil, soil.smc, soil.SatWater, soil.inertiaHistory);
        if (soil.method == 2 && project.meteoxml.initialSoilProfileC)
            h.add(*project.meteoxml.initialSoilProfileC);
        for (const auto& b : input.m_unitShortwaveShapes) h.fields(b.direct, b.diffuse);
        for (const auto& b : mesh.fixedSpectrals) h.fields(b.reflectance, b.transmittance);
        for (const auto& m : mesh.meshLinks) h.fields(m.type, m.spectralId, m.canopyId, m.bioId);
        for (const auto& inst : scene.m_instanceio->instanceLinks) h.add(inst.meshId);
        for (const auto& v : scene.m_voxelio->voxellinks) h.add(v); // 48 bytes, no padding
        if (water.enabled) {
            const auto& c = water.config;
            h.fields(c.thicknessM, c.wiltingPoint, c.fieldCapacity, c.saturation, c.rootDepthM,
                     c.infiltrationMmDay, c.drainageMmDay, c.stressCritical, c.compensate, c.stressWiltingWetness,
                     water.state.theta, water.initialFromMaterial, uint64_t(field ? field->columnCount() : 0));
            // 2026-12-15：方法选项改变物理，断点不通用。
            const auto& o = water.options;
            h.fields(int(o.lateralFlow), water.lateralConductivityMmDay(), int(o.interception), o.interceptionPerLai,
                     o.irrigationAboveCanopy, int(o.soilSpectrum), o.soilSpectrumStep);
            // 2026-12-15：第三批方法选项与参数。
            h.fields(int(o.ponding), int(o.boundary), o.depressionStorageMm, o.pondSpectrumMm, int(o.wetCanopy),
                     int(c.infiltrationMethod), c.saturatedConductivityMmDay, c.wettingFrontSuctionMm);
            // 2026-12-15：地表漫流与层间下渗。
            h.fields(int(o.overlandFlow), o.manningN, int(c.percolationMethod), c.campbellB);
        }
        if (!canopy) return;
        h.fields(scene.voxelFlags, scene.vegetationTemperatureMethod, scene.shortwaveScatteringOrders,
                 scene.canopyResistanceNetwork, scene.setting.scale, scene.setting.n_jump, scene.stepsize_surface,
                 scene.setting.voxelSize.x, scene.setting.voxelSize.y, scene.setting.voxelSize.z);
        for (const auto& a : scene.aeroconds) h.fields(a.L, a.hc_veg, a.lai, a.leafwidth);
        for (const auto& c : mesh.canopies)
            h.fields(c.structureType, c.height, c.lai, c.density, c.leafwidth, c.G, c.LIDFa, c.LIDFb,
                     c.hspot, c.lidfValid, c.lidf, c.diffuseG);
        for (const auto& b : mesh.leafbios)
            h.fields(b.Vcmax, b.m, b.BallBerry, b.Type, b.kV, b.Rdparam, b.Tparam, b.Tyear, b.beta,
                     b.kNPQs, b.qLs, b.stressfactor, b.Tcor);
    }

    // 把该节点的供水、气象与实测辐射拆分信息计入输入指纹。
    void forcing(Hash& hash, int node) const {
        if (water.enabled) hash.add(water.amounts(node));
        const auto& m = scene.meteos.at(node);
        hash.fields(m.t, m.Ta, m.ea, m.p, m.u, m.Rin, m.Rli, m.z, m.sm, m.Ca, m.Oa, m.dTime,
                    input.m_meteoMeasuredSplit.at(node));
    }

    // 将断点校验失败转换为携带原因的异常，交给加载方处理。
    static void check(bool valid, const char* message) {
        if (!valid) throw std::runtime_error(message);
    }

    // 断点中的表面温度须位于 175–380 K 闭区间。
    static bool temperature(float kelvin) { return kelvin >= 175.f && kelvin <= 380.f; }

    // 检查表面温度与受光比例范围，以及土层剖面和热历史的有限性。
    static void validate(const SoilState& s) {
        check(temperature(s.sunlitK) && temperature(s.shadedK) && s.previousSunlit >= -1.f && s.previousSunlit <= 1.f,
              "invalid soil surface state");
        for (float x : s.profileC) check(std::isfinite(x), "invalid soil column");
        for (const auto& side : s.history) {
            for (float x : side.recentC) check(std::isfinite(x), "invalid thermal history");
            for (float x : side.modes) check(std::isfinite(x), "invalid inertia tail");
        }
    }

    // 按流类型读或写定长记录，并将实际数据纳入校验。
    template<class IO, class T> static void transfer(IO& stream, Hash& hash, T& data) {
        static_assert(std::is_trivially_copyable_v<T>);
        if constexpr (std::is_same_v<IO, std::ifstream>)
            stream.read(reinterpret_cast<char*>(&data), sizeof(data));
        else
            stream.write(reinterpret_cast<const char*>(&data), sizeof(data));
        hash.add(data);
    }

    // 区分平坦土壤与冠层场景，只传输后续节点需要的持久热状态。
    template<class IO, class Cells> void records(IO& file, Hash& hash, Cells& states) const {
        constexpr bool reading = std::is_same_v<IO, std::ifstream>;
        if constexpr (std::is_same_v<typename Cells::value_type, SoilNodeResult>) {
            transfer(file, hash, states.front().state);
            validate(states.front().state);
        } else {
            // Radiation and fluxes are recalculated by the solver. Do not persist
            // shared_ptr representations or allocate columns for foliage.
            for (size_t i = 0; i < states.size(); ++i) {
                const auto& voxel = scene.m_voxelio->voxellinks.at(i);
                if (!voxel.isValid) continue;
                auto& s = states[i];
                const auto& mesh = canopy_balance::meshFor(scene, voxel);
                if (mesh.type == int(Type::SOIL)) {
                    SoilState ground{};
                    if constexpr (!reading) {
                        check(bool(s.soilState), "missing soil column");
                        ground = *s.soilState;
                    }
                    transfer(file, hash, ground);
                    validate(ground);
                    if constexpr (reading) {
                        s.soilState = std::make_shared<SoilState>(ground);
                        s.sunlitK = ground.sunlitK;
                        s.shadedK = ground.shadedK;
                    }
                } else {
                    std::array<float, 4> leaf{s.sunlitK, s.shadedK, s.rssSun, s.rssShade};
                    transfer(file, hash, leaf);
                    check(temperature(leaf[0]) && temperature(leaf[1]) && std::isfinite(leaf[2]) && std::isfinite(leaf[3]),
                          "invalid leaf state");
                    if constexpr (reading) {
                        s.sunlitK = leaf[0]; s.shadedK = leaf[1]; s.rssSun = leaf[2]; s.rssShade = leaf[3];
                    }
                }
            }
        }
    }

    // 核对版本、场景与历史驱动，恢复节点状态和后续运行位置。
    template<class Cells> void load(const std::filesystem::path& path, Cells& states, int& status) {
        std::ifstream file(path, std::ios::binary);
        check(file.is_open(), "input unavailable");
        file.exceptions(std::ios::badbit | std::ios::failbit);
        Header header{};
        Hash hash;
        transfer(file, hash, header);
        if (water.enabled && header[0] == magic && header[1] == 2)
            throw std::runtime_error("checkpoint v2 holds one plot-wide water column; per-voxel soil columns (v4) need a fresh run");
        if (water.enabled && header[0] == magic && header[1] == 3)
            throw std::runtime_error("checkpoint v3 lacks canopy interception and lateral run-on state (v4); fresh run");
        if (water.enabled && header[0] == magic && header[1] == 4)  // 2026-12-15
            throw std::runtime_error("checkpoint v4 lacks ponded water and Green-Ampt infiltration state (v5); fresh run");
        if (water.enabled && header[0] == magic && header[1] == 5)  // 2026-12-15
            throw std::runtime_error("checkpoint v5 predates overland flow and Campbell percolation (v6); fresh run");
        check(header[0] == magic && header[1] == stateVersion(), "bad magic/version");
        check(header[2] == uint64_t(canopy) && header[3] == states.size(), "incompatible scene layout");
        check(header[4] == uint64_t(scene.startTimeNode) && header[5] >= header[4] &&
              header[5] < uint64_t(scene.endTimeNode), "incompatible node interval");
        check(header[6] == 0 || header[6] == stream_engine::kEnergyConvergenceWarningExit, "invalid status");
        const int last = int(header[5]);
        Hash prefix = signature;
        for (int node = scene.startTimeNode; node <= last; ++node) forcing(prefix, node);
        check(header[7] == prefix.value, "scene or weather history mismatch");
        // Never allocate from untrusted file counts or partially mutate live state.
        Cells candidate(states.size());
        records(file, hash, candidate);
        std::vector<WaterColumnState> columns;
        std::vector<double> canopyStore, pending, ponds, cumulative;
        if (water.enabled) {
            check(field != nullptr, "missing soil water columns");
            uint64_t count{};
            transfer(file, hash, count);
            check(count == field->columnCount(), "soil column count mismatch");
            columns.resize(field->columnCount());
            canopyStore.resize(field->columnCount());
            pending.resize(field->columnCount());
            ponds.resize(field->columnCount());
            cumulative.resize(field->columnCount());
            for (std::size_t k = 0; k < columns.size(); ++k) {
                transfer(file, hash, columns[k].theta);
                check(validWaterColumnState(water.config, columns[k]), "invalid water column");
                std::array<double, 4> extra{};  // 2026-12-15：v5 截留、待入流、积水、累计入渗
                transfer(file, hash, extra);
                for (const double x : extra) check(x >= 0.0 && std::isfinite(x), "invalid interception, run-on or ponding state");
                canopyStore[k] = extra[0];
                pending[k] = extra[1];
                ponds[k] = extra[2];
                cumulative[k] = extra[3];
            }
        }
        uint64_t checksum{};
        file.read(reinterpret_cast<char*>(&checksum), sizeof(checksum));
        check(checksum == hash.value && file.peek() == std::char_traits<char>::eof(), "checksum or length mismatch");
        states.swap(candidate);
        if (water.enabled) {
            field->states().swap(columns);
            field->canopyStorage().swap(canopyStore);
            field->pendingRunOn().swap(pending);
            field->pond().swap(ponds);
            field->cumulativeInfiltration().swap(cumulative);
        }
        signature = prefix;
        status = int(header[6]);
        next = last + 1;
        std::cout << "VOXELEB_CHECKPOINT\trestored\tnode=" << last << "\tnext=" << next << std::endl;
        if (next == scene.endTimeNode) std::cout << "PROGRESS\t100\tVoxelEB CPU already completed" << std::endl;
    }

public:
    // 根据输入输出配置尝试续算；加载失败时报告原因并回到冷启动。
    template<class Cells> CpuEbCheckpoint(const FileIO& source, const VoxelebIO& model, Cells& states, int& status, CpuWaterInput& profile,
                                          VoxelWaterField* columns = nullptr)
        : input(source), scene(model), canopy(std::is_same_v<typename Cells::value_type, CanopyState>), water(profile),
          field(columns), next(model.startTimeNode) {
        const char* in = stream_engine::environment("STREAM_ENGINE_VOXELEB_CHECKPOINT_IN");
        const char* out = stream_engine::environment("STREAM_ENGINE_VOXELEB_CHECKPOINT_OUT");
        if ((!in || !*in) && (!out || !*out)) return;
        if (input.m_pVoxelebXml->fluidxml.enabled) {
            std::cerr << "VOXELEB_CHECKPOINT\tfallback\tfluid state unsupported; cold run, no save\n";
            return;
        }
        try {
            fingerprint();
            if (out && *out) output = std::filesystem::u8path(out);
            if (in && *in) load(std::filesystem::u8path(in), states, status);
        } catch (const std::exception& e) {
            std::cerr << "VOXELEB_CHECKPOINT\tfallback\tcold run from node=" << next << "\t" << e.what() << std::endl;
        }
    }

    // 返回首个仍需计算的气象节点，而非已提交的节点。
    int firstNode() const { return next; }

    // 将允许续算的节点状态写入断点；写入失败后停写但不中止求解。
    template<class Cells> void commit(int node, const Cells& states, int status) {
        if (output.empty()) return;
        if (status != 0 && status != stream_engine::kEnergyConvergenceWarningExit) {
            std::cerr << "VOXELEB_CHECKPOINT\tsave-skipped\tnode output failed; retaining prior checkpoint\n";
            output.clear();
            return;
        }
        std::filesystem::path temp;
        try {
            forcing(signature, node);
            if (std::filesystem::exists(output)) {
                uint64_t existing{};
                std::ifstream prior(output, std::ios::binary);
                check(prior.read(reinterpret_cast<char*>(&existing), sizeof(existing)) && existing == magic,
                      "will not replace a non-checkpoint file");
            }
            temp = output;
            temp += ".tmp-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
            std::ofstream file(temp, std::ios::binary | std::ios::trunc);
            file.exceptions(std::ios::badbit | std::ios::failbit);
            Header header{magic, stateVersion(), uint64_t(canopy), states.size(), uint64_t(scene.startTimeNode),
                          uint64_t(node), uint64_t(status), signature.value};
            Hash hash;
            transfer(file, hash, header);
            records(file, hash, states);
            if (water.enabled) {
                check(field != nullptr, "missing soil water columns");
                uint64_t count = field->columnCount();
                transfer(file, hash, count);
                for (std::size_t k = 0; k < field->states().size(); ++k) {
                    const auto& column = field->states()[k];
                    check(validWaterColumnState(water.config, column), "invalid water column");
                    auto theta = column.theta;
                    transfer(file, hash, theta);
                    std::array<double, 4> extra{field->canopyStorage().at(k), field->pendingRunOn().at(k),
                                                field->pond().at(k), field->cumulativeInfiltration().at(k)};  // 2026-12-15 v5/v6
                    transfer(file, hash, extra);
                }
            }
            file.write(reinterpret_cast<const char*>(&hash.value), sizeof(hash.value));
            file.close();
            std::error_code renameError;
            for (int attempt = 0; attempt < 5; ++attempt) {
                std::filesystem::rename(temp, output, renameError);
                if (!renameError) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(25 * (attempt + 1)));
            }
            if (renameError) throw std::filesystem::filesystem_error("rename checkpoint", temp, output, renameError);
            std::cout << "VOXELEB_CHECKPOINT\tsaved\tnode=" << node << std::endl;
        } catch (const std::exception& e) {
            std::error_code ignored;
            if (!temp.empty()) std::filesystem::remove(temp, ignored);
            std::cerr << "VOXELEB_CHECKPOINT\tsave-failed\tnode=" << node << "\t" << e.what()
                      << "; continuing without writes" << std::endl;
            output.clear();
        }
    }
};

} // namespace histream::voxeleb
