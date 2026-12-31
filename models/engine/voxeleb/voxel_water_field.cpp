// 2026-12-15：逐体元土壤水柱的实现（CPU 与 GPU 后端共用；水柱物理见 cpu_water_column.h）。
// nlohmann 必须先于工程头文件包含（后者定义了与其模板参数同名的宏，与 cpu_voxeleb.cpp 相同的包含顺序）。
#include <nlohmann/json.hpp>
#include "../shared/io/fileio.h"
#include "voxel_water_field.h"
#include "voxel_ground_height.h"
#include "../shared/compute/observation_time.h"

#include <gdal_priv.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

// ---------------------------------------------------------------------------------------------
// 2026-12-15：侧向汇流（soilWater.lateralFlow = "routing"，缺省；"none" 为不做，原行为）。
//   列高程：该列最高土壤体元的顶面（voxel_ground_height.h，与 buffer.cpp 地形经验场同一函数），GPU 与 CPU 都由体元
//   网格得到；DEM 地形体元化后同样是体元 y。原生 CPU 只支持平坦土壤，所以地形汇流实际只在 GPU 后端起作用。
//   邻域：8 邻域，水平距离 Δx（对角 √2Δx），等高线长度权重按 Quinn et al. (1991, Hydrol. Process. 5:59–79) 的
//   多方向流（MFD/FD8）：正向 0.5Δx、对角 0.354Δx。只流向严格更低的邻柱。
//   a) 地表径流汇流：在 begin 内按高程从高到低（拓扑序）逐列入渗，每列超渗径流按 tanβ·L 加权分给更低邻柱，作为
//      下游列“本节点”的来水，与降雨一起进入同一个 beginWaterColumn（同一节点内处理，入渗规则只有一份）。
//      体元化地形是台阶状，台面内部的柱没有更低邻居：沿等高台面按离“有更低邻居的柱”的步数（广度优先，
//      Garbrecht & Martz 1997 的平地处理思路）流向更近的柱；全场平坦、或闭合洼地、或场景边缘的台面没有出口，
//      其径流计为边界出流（不做积水）。节点末的露水超渗（finish 阶段）同样按这些权重分给下游，但下一节点才入渗
//      （m_pending，进断点）。
//   b) 浅层壤中流：只有超过田间持水量的可动水 W = (θ − θfc)·d 可侧向移动；各层（表层、根层、深层，相对各自地表
//      的同一层）分别流向更低邻柱的同一层。Darcy / Dupuit–Forchheimer 运动波近似（水力梯度取地表坡度 tanβ，
//      TOPMODEL：Beven & Kirkby 1979；SWAT 运动蓄水模型：Sloan & Moore 1984）：饱和厚度 H = W / (θs − θfc)，
//      单位柱面积的流出 q = Ks·tanβ·H·L / Δx。参数 lateralConductivityMmDay（缺省 = drainageMmDay，各向同性）。
//      显式线性水库：每子步每列流出 ≤ 0.5 倍可动水（不足时自动加子步），接收层不超过饱和（超出部分留在上游）。
//   c) 平地（相邻柱高程相同）时两项都为 0，结果与 "none" 逐位相同（输入只加 0.0）。
//   d) 全场水量闭合：Σ(土壤 + 冠层截留 + 待入流地表水的储量变化) = 降雨 + 灌溉 + 凝结 − 蒸散 − 深层排水 − 边界出流。
// 冠层截留（soilWater.interception = "bucket"，缺省）：每列容量 S = interceptionPerLai × 该列 LAI（与 WaterFootprint
//   同一 LAD 权重）。降雨先充满截留库，余下为穿透雨；节点末叶片潜热（蒸散）先从截留库扣除（湿叶蒸发），余下才是
//   蒸腾、从根区取水；叶片露水先进截留库，满后滴落土面。灌溉缺省为地面灌溉不经截留（irrigationAboveCanopy = true
//   时同降雨）。叶片能量平衡不区分干/湿叶面，只是水源分配（截留水先用）。
// ---------------------------------------------------------------------------------------------
// 2026-12-15：积水与洼地蓄水（soilWater.ponding = "fill-spill"，缺省；"none" 为上面 a) 的原行为）。
//   每柱持久状态 pondMm（地表积水深，断点 v5）。本节点地表供水 = 穿透雨 + 灌溉 + 上游来水 + 已有积水，入渗后剩余的
//   先留作微地形蓄水（≤ depressionStorageMm，缺省 2 mm，不参与列间流动），超出部分（可动水）：
//   ① 有下游的柱（多方向流 / 台面）按 Quinn 权重交给下游柱，在同一节点内入渗（同 a)）；
//   ② 场景边缘出口柱（boundary = open：位于柱范围边缘、没有更低邻柱；边界外视为与该柱同高，只有超过微地形蓄水的部分
//      流出）计为边界出流；boundary = closed 时边缘柱与内部同样处理，不出流；
//   ③ 无出口柱（闭合洼地、闭合台面，等高相连的一组为一个洼地）收集可动水，begin 末尾按水面高程蓄积（fillSpill）：
//      以洼地为湖，优先队列按邻柱水面高程（地面 + 超过微地形蓄水的积水）从低到高淹没（Priority-Flood，Barnes, Lehman
//      & Mulla 2014, Comput. Geosci. 62:117–127），湖面升到最低邻柱高程才把它并入（湖面在湖内各柱持平）；遇到比湖面低、
//      不属于本湖的柱即为溢出口，余水从该柱顺下游流向其他洼地或边缘出口；遇到水面同高的另一湖则合并（Fill-Spill-Merge 的
//      做法，Barnes, Callaghan & Wickert 2020, Earth Surf. Dynam. 9:105–121）。湖内各柱积水 = 微地形蓄水 + (湖面 − 地面)。
//      每节点按当前积水重新求平衡，下一节点湖水先入渗、再重新汇集，平地等高柱的水面因此趋于持平。
//   积水的蒸发：有积水的列按自由水面蒸发（土壤表面阻抗 rss = 0，CPU soilAtMoisture / GPU localSoilResistance 同一规则），
//   蒸发上限 = 积水 + 表层可蒸发水；节点末土面蒸发先耗积水。积水深 > pondSpectrumMm（缺省 1 mm）时该列按饱和含水量取
//   BSM 光谱变体（per-column 光谱）；发射率与反照率随光谱变体，不另做水体（积水浅，不建水面体元）。
//   全场闭合加积水储量：Σ(土壤 + 截留 + 待入流 + 积水) 的变化 = 降雨 + 灌溉 + 凝结 − 蒸散（含积水蒸发）− 深层排水 − 边界出流。
// 2026-12-15：入渗（soilWater.infiltration）：green-ampt（缺省）见 cpu_water_column.h；事件累计入渗 F 为逐柱持久状态。
// 2026-12-15：湿叶（soilWater.wetCanopy = "deardorff"，缺省，且 interception = bucket）：fwet = (S/Smax)^(2/3)
//   （Deardorff 1978；ISBA、Noah、CLM 同式），湿叶部分按只有边界层阻抗的潜在蒸发、上限 = 截留量，干叶部分按气孔导度、
//   上限 = 根区可供量（cpu_canopy_balance.h budget / GPU evapo.comp）。节点末湿叶蒸发（能量平衡分开给出）从截留库扣，
//   余下才是蒸腾。"none" 为原行为（叶片潜热先由截留水供给、不改能量平衡）。
// 2026-12-15：地表漫流（soilWater.overlandFlow = "kinematic"，缺省；"instant" 为上面“积水与洼地蓄水”的节点内瞬时汇流，逐位复现；
//   只在 lateralFlow = routing 且 ponding = fill-spill 时起作用）。状态仍是逐柱积水深 pondMm（节点末仍在坡面上的水留到下一节点）。
//   节点内显式子步（overlandKinematic）：每子步 ① 按 Courant 条件 Δt ≤ Δx/c 取子步（c = 5/3·v，运动波波速），不超过 150 s；
//   ② 超过 depressionStorageMm 的水深 d 按 Manning 单宽流量 q = (1/n)·d^(5/3)·S^(1/2) 流出（n = manningN，缺省 0.1），S 为
//   水面坡度（地面 + d），流向水面更低的 8 邻柱，按 Quinn 多方向流权重 S·L 分配；出流宽度取柱宽、S 取最陡方向，每子步流出
//   ≤ 可动水，并按两柱水面高差的 1/16 限幅（平地与湖面上不振荡）。坡面上 d ≪ 地面高差，即运动波；平地上只由水面坡度驱动
//   （零惯性的扩散波形式），不另设坡度下限。③ 本子步降雨 / 灌溉到达，再按 Green–Ampt 子步公式（cpu_water_column.h
//   greenAmptPotentialMm，同一份）入渗，不超过本节点储水能力；上游来水在下游柱同一子步开始入渗（run-on infiltration）。
//   boundary = open：场景边缘、无更低邻柱的出口柱（与 instant 同一判据）向场景外方向按同一 Manning 公式出流，外侧地面与该柱
//   同高、无积水，S = d / 距离；closed 不出流。洼地（Priority-Flood 拓扑中无出口的柱）不另做瞬时蓄积：水按水面坡度流入、
//   水面升到溢出口高程后再按 Manning 流出（fill-spill 的过程形式）；诊断按“与洼地相连、有自由水面的柱组”计湖。
//   子步超过 kMaxOverlandSubsteps 时本节点不改状态、降级为 instant 并标注（诊断 overlandFlowEffective / overlandDegraded）。
//   节点末各柱入渗总量交给 beginWaterColumn（prescribedInfiltration）做层间下渗，水柱物理仍只有一份。
// ---------------------------------------------------------------------------------------------

namespace histream::voxeleb {
namespace {

// 将水平坐标 x、z 分装到 64 位键的高低两半，供水柱查找使用。
std::int64_t columnKey(int x, int z) { return (std::int64_t(x) << 32) ^ std::int64_t(std::uint32_t(z)); }

// 柱的统计量（每柱面积相同，算术平均即面积加权平均；stdev 为总体标准差）。
nlohmann::json stats(const std::vector<double>& values)
{
    if (values.empty()) return nullptr;
    double sum = 0.0, low = values.front(), high = values.front();
    for (const double x : values) { sum += x; low = (std::min)(low, x); high = (std::max)(high, x); }
    const double mean = sum / double(values.size());
    double square = 0.0;
    for (const double x : values) square += (x - mean) * (x - mean);
    return {{"mean", mean}, {"min", low}, {"max", high}, {"stdev", std::sqrt(square / double(values.size()))}};
}

constexpr int kOffsets[8][2]{{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
// 2026-12-15：地表漫流（kinematic）的子步上限与诊断时段。004 山地 2 m 体元台阶坡度 1、积水 1–3 cm 时 Courant 条件要求
//   1–4 s 的子步（每 30 min 节点 500–2000 步），上限取 20000（最小平均子步 0.09 s）；超过时降级为 instant。
constexpr long kMaxOverlandSubsteps = 20000;
constexpr double kOverlandBinSeconds = 150.0;  // 与 Green–Ampt 的最大子步相同

} // namespace

// 按水平位置建立土壤水柱，关联上方叶片，初始化含水量和可选汇流状态。
VoxelWaterField::VoxelWaterField(const CpuWaterInput& input, const FileIO& file, const VoxelebIO& scene, std::string backend,
                                 const std::vector<float>* prescribedSurface)
    : m_input(input), m_backend(std::move(backend))
{
    (void)file;
    if (!input.enabled) throw std::invalid_argument("soil water input is not enabled");
    const auto& links = scene.m_voxelio->voxellinks;
    const auto& meshes = scene.m_meshio->meshLinks;
    const auto& instances = scene.m_instanceio->instanceLinks;
    const auto& canopies = scene.m_meshio->canopies;
    m_column.assign(links.size(), -1);
    m_kind.assign(links.size(), 0);
    m_weight.assign(links.size(), 0.0);
    m_meshSpectral.assign(links.size(), -1);
    // 校验实例与网格索引，无法关联的体元返回空指针。
    const auto meshOf = [&](const VoxelLink& v) -> const MeshLink* {
        if (v.instanceId < 0 || std::size_t(v.instanceId) >= instances.size()) return nullptr;
        const auto id = instances[v.instanceId].meshId;
        return std::size_t(id) < meshes.size() ? &meshes[id] : nullptr;
    };
    std::unordered_map<std::int64_t, int> index;
    for (std::size_t i = 0; i < links.size(); ++i) {
        const auto& v = links[i];
        const auto* mesh = v.isValid ? meshOf(v) : nullptr;
        if (!mesh || mesh->type != int(Type::SOIL)) continue;
        // 2026-12-15：列高程 = 最高土壤体元顶面。
        const double top = double(voxelGroundHeightM(v.voxelId.y, scene.stepsize_height));
        const auto [it, added] = index.emplace(columnKey(v.voxelId.x, v.voxelId.z), int(m_columns.size()));
        if (added) m_columns.push_back({v.voxelId.x, v.voxelId.z, 0, 0.0, mesh->bioId, i, top});
        auto& column = m_columns[it->second];
        ++column.soilFaces;
        if (top > column.elevation) {
            column.elevation = top;
            column.firstVoxel = i; // 最高土壤面提供表层初值与柱级诊断的代表材质。
            column.bioId = mesh->bioId;
        }
        m_column[i] = it->second;
        m_kind[i] = 1;
        m_weight[i] = 1.0;
        m_meshSpectral[i] = mesh->spectralId;
    }
    if (m_columns.empty()) throw std::runtime_error("no soil voxels for the per-voxel water balance");
    // 叶片：权重与原 WaterFootprint 相同（LAD·scale，单位柱面积的叶面积）；正下方无柱时归最近的柱。
    std::unordered_map<std::int64_t, int> nearest;
    for (std::size_t i = 0; i < links.size(); ++i) {
        const auto& v = links[i];
        const auto* mesh = v.isValid ? meshOf(v) : nullptr;
        if (!mesh || mesh->type != int(Type::VEGETATION) || mesh->canopyId < 0 || std::size_t(mesh->canopyId) >= canopies.size())
            continue;
        const auto& canopy = canopies[mesh->canopyId];
        if (canopy.structureType == 2 || canopy.structureType == 3) continue; // 参与介质无蒸腾
        const double weight = double(canopy_balance::density(scene, v, canopy)) * scene.setting.scale;
        if (!(weight > 0.0) || !std::isfinite(weight)) continue;
        const auto key = columnKey(v.voxelId.x, v.voxelId.z);
        int column = -1;
        if (const auto hit = index.find(key); hit != index.end()) column = hit->second;
        else if (const auto memo = nearest.find(key); memo != nearest.end()) column = memo->second, ++m_reassignedLeaves;
        else {
            double best = (std::numeric_limits<double>::max)();
            for (std::size_t c = 0; c < m_columns.size(); ++c) {
                const double dx = double(m_columns[c].x) - v.voxelId.x, dz = double(m_columns[c].z) - v.voxelId.z;
                if (dx * dx + dz * dz < best) { best = dx * dx + dz * dz; column = int(c); }
            }
            nearest[key] = column;
            ++m_reassignedLeaves;
        }
        m_column[i] = column;
        m_kind[i] = 2;
        m_weight[i] = weight;
        m_columns[column].leafArea += weight;
        ++m_leafVoxels;
    }
    // 初值：配置的 initialTheta；未给时取该柱土壤材质 smc；有地形经验场（GPU terrainEnvironment.soilEnabled）时
    // 表层取经验场，深层按“配置剖面 × 经验场/配置表层”缩放：保留配置的垂向形状，同时让谷地（经验场更湿）整柱更湿，
    // 避免整柱都取表层经验值而丢掉配置给出的深层差异。
    const auto& config = m_input.config;
    const auto& soils = scene.m_meshio->soilsets;
    m_state.resize(m_columns.size());
    for (std::size_t c = 0; c < m_columns.size(); ++c) {
        auto state = m_input.state;
        if (m_input.initialFromMaterial) {
            const int bio = m_columns[c].bioId;
            const float smc = bio >= 0 && std::size_t(bio) < soils.size() ? soils[bio].smc : float(config.fieldCapacity);
            state = initialWaterColumn(config, double(smc));
        }
        const auto first = m_columns[c].firstVoxel;
        if (prescribedSurface && first < prescribedSurface->size() && (*prescribedSurface)[first] >= 0.0f &&
            std::isfinite((*prescribedSurface)[first])) {
            const double surface = std::clamp(double((*prescribedSurface)[first]), 0.0, config.saturation);
            const double reference = state.theta[0];
            for (int k = 2; k >= 0; --k)
                state.theta[k] = k == 0 ? surface
                    : reference > 0.0 ? std::clamp(state.theta[k] * surface / reference, 0.0, config.saturation) : state.theta[k];
        }
        m_state[c] = state;
    }
    const std::size_t n = m_columns.size();
    m_step.resize(n);
    m_evaporationLimit.assign(n, -1.0f);
    m_transpirationLimit.assign(n, -1.0f);
    // 2026-12-15：侧向汇流与截留的持久状态（断点 v4）及逐节点量。
    m_canopy.assign(n, 0.0);
    m_pending.assign(n, 0.0);
    m_canopyBefore = m_canopyAfterRain = m_interceptedRain = m_interceptedIrrigation = m_canopy;
    m_pendingBefore = m_upstream = m_beginRouted = m_beginBoundary = m_pending;
    // 2026-12-15：积水、Green–Ampt 累计入渗（断点 v5）与湿叶。
    m_pond.assign(n, 0.0);
    m_cumulative.assign(n, 0.0);
    m_pondBefore = m_pondAtSolve = m_surfaceIn = m_surfaceOut = m_pitVolume = m_fwet = m_pond;
    m_wetLimit.assign(n, -1.0);
    buildRouting(scene);
    const auto& o = m_input.options;
    std::cout << "VOXEL_WATER\tcolumns=" << n << "\tleafVoxels=" << m_leafVoxels
              << "\treassignedLeafVoxels=" << m_reassignedLeaves << "\tsource=" << m_input.source
              << "\tbackend=" << m_backend << "\tinitial=" << (m_input.initialFromMaterial ? "material-smc" : "initialTheta")
              << (prescribedSurface ? "+terrain" : "")
              << "\tlateralFlow=" << o.lateralFlowName() << "\tinterception=" << o.interceptionName()
              << "\tsoilSpectrum=" << o.soilSpectrumName()
              << "\tponding=" << o.pondingName() << "\tboundary=" << o.boundaryName()
              << "\tinfiltration=" << (config.infiltrationMethod == InfiltrationMethod::constant ? "constant" : "green-ampt")
              << "\twetCanopy=" << o.wetCanopyName();
    if (config.infiltrationMethod == InfiltrationMethod::greenAmpt)
        std::cout << "\tsaturatedConductivityMmDay=" << config.greenAmptConductivityMmDay()
                  << "\twettingFrontSuctionMm=" << config.wettingFrontSuctionMm;
    if (ponding()) std::cout << "\tdepressionStorageMm=" << o.depressionStorageMm;
    // 2026-12-15：地表漫流与层间下渗。
    std::cout << "\toverlandFlow=" << o.overlandFlowName() << (kinematic() ? "" : "(inactive)");
    if (kinematic()) std::cout << "\tmanningN=" << o.manningN;
    std::cout << "\tpercolation=" << (config.percolationMethod == PercolationMethod::capped ? "capped" : "campbell");
    if (config.percolationMethod == PercolationMethod::campbell)
        std::cout << "\tcampbellB=" << config.campbellB << "\tpercolationKsMmDay=" << config.saturatedKsMmDay();
    if (routing())
        std::cout << "\tlateralConductivityMmDay=" << m_input.lateralConductivityMmDay() << "\tdrainingColumns=" << m_routedColumns
                  << "\tflatColumns=" << m_flatColumns << "\toutletColumns=" << m_pitColumns;
    if (routing() && ponding()) std::cout << "\tedgeOutletColumns=" << m_outletColumns << "\tpitColumns=" << m_pitColumnsFill;
    if (bucket()) std::cout << "\tinterceptionPerLai=" << o.interceptionPerLai << "\tirrigationAboveCanopy=" << o.irrigationAboveCanopy;
    std::cout << std::endl;
}

// 2026-12-15：侧向汇流拓扑（见文件头说明）。none 时只给出恒等顺序、无路由。
void VoxelWaterField::buildRouting(const VoxelebIO& scene)
{
    const std::size_t n = m_columns.size();
    m_surfaceRoutes.assign(n, {});
    m_subsurfaceRoutes.assign(n, {});
    m_order.resize(n);
    std::iota(m_order.begin(), m_order.end(), std::size_t{0});
    m_routedColumns = m_flatColumns = m_pitColumns = 0;
    // 2026-12-15：fill-spill 用的柱类别与邻柱表（lateralFlow = none 时各柱独立，积水只留在本柱）。
    m_surfaceKind.assign(n, SurfaceKind::routed);
    m_neighbour.assign(n, {-1, -1, -1, -1, -1, -1, -1, -1});
    m_orderPosition.resize(n);
    m_outletColumns = m_pitColumnsFill = 0;
    m_outside.assign(n, 0);  // 2026-12-15
    if (!routing()) { std::iota(m_orderPosition.begin(), m_orderPosition.end(), std::size_t{0}); return; }
    std::unordered_map<std::int64_t, int> index;
    index.reserve(n * 2);
    for (std::size_t c = 0; c < n; ++c) index.emplace(columnKey(m_columns[c].x, m_columns[c].z), int(c));
    const double dx = scene.stepsize_surface > 0.0f && std::isfinite(scene.stepsize_surface) ? double(scene.stepsize_surface) : 1.0;
    m_dx = dx;  // 2026-12-15
    const auto& config = m_input.config;
    const double drainable = (std::max)(config.saturation - config.fieldCapacity, 1e-6);  // 可排水孔隙度 θs − θfc
    const double conductivity = m_input.lateralConductivityMmDay();
    // 按给定平面偏移查找相邻水柱，缺列时返回 −1。
    const auto neighbour = [&](std::size_t k, int o) -> int {
        const auto hit = index.find(columnKey(m_columns[k].x + kOffsets[o][0], m_columns[k].z + kOffsets[o][1]));
        return hit == index.end() ? -1 : hit->second;
    };
    for (std::size_t k = 0; k < n; ++k) for (int o = 0; o < 8; ++o) m_neighbour[k][o] = neighbour(k, o);
    int minX = m_columns.front().x, maxX = minX, minZ = m_columns.front().z, maxZ = minZ;
    for (const auto& column : m_columns) {
        minX = (std::min)(minX, column.x); maxX = (std::max)(maxX, column.x);
        minZ = (std::min)(minZ, column.z); maxZ = (std::max)(maxZ, column.z);
    }
    const bool openEdges = ponding() && m_input.options.boundary == BoundaryMethod::open;
    std::vector<int> flat(n, -1);  // 平台广度优先步数：0 = 有更低邻柱；-1 = 无出口
    std::deque<std::size_t> queue;
    for (std::size_t k = 0; k < n; ++k) {
        double total = 0.0;
        for (int o = 0; o < 8; ++o) {
            const int j = neighbour(k, o);
            if (j < 0 || !(m_columns[j].elevation < m_columns[k].elevation)) continue;
            const bool diagonal = o >= 4;
            const double distance = diagonal ? dx * std::sqrt(2.0) : dx;
            const double contour = diagonal ? 0.354 : 0.5;  // Quinn et al. 1991
            const double slope = (m_columns[k].elevation - m_columns[j].elevation) / distance;  // tanβ
            m_surfaceRoutes[k].push_back({j, slope * contour});
            total += slope * contour;
            // q = Ks·tanβ·(W/φd)·L/Δx（mm/d，W 与 Δx 同用 mm）→ 速率系数 Ks·tanβ·L/(φd·1000·Δx)（1/d）。
            const double rate = conductivity * slope * contour / (drainable * 1000.0 * dx);
            if (rate > 0.0 && std::isfinite(rate)) m_subsurfaceRoutes[k].push_back({j, rate});
        }
        if (total > 0.0) {
            for (auto& link : m_surfaceRoutes[k]) link.value /= total;
            flat[k] = 0;
            queue.push_back(k);
            ++m_routedColumns;
        } else {
            m_surfaceRoutes[k].clear();
            // 2026-12-15：fill-spill + open：场景边缘、没有更低邻柱的柱为出口（边界外与本柱同高），台面向它汇流。
            const auto& c = m_columns[k];
            if (openEdges && (c.x == minX || c.x == maxX || c.z == minZ || c.z == maxZ)) {
                m_surfaceKind[k] = SurfaceKind::outlet;
                flat[k] = 0;
                queue.push_back(k);
                ++m_outletColumns;
                // 2026-12-15：漫流（kinematic）用的场景外方向：落在柱范围之外的邻域方向（范围内缺柱的方向不算）。
                for (int o = 0; o < 8; ++o) {
                    const int x = c.x + kOffsets[o][0], z = c.z + kOffsets[o][1];
                    if (x < minX || x > maxX || z < minZ || z > maxZ) m_outside[k] |= (unsigned char)(1u << o);
                }
            }
        }
    }
    // 台面：沿等高柱向“有更低邻柱”的柱汇流（步数递减方向，等高线长度 / 距离加权）。
    while (!queue.empty()) {
        const auto k = queue.front();
        queue.pop_front();
        for (int o = 0; o < 8; ++o) {
            const int j = neighbour(k, o);
            if (j < 0 || flat[j] >= 0 || m_columns[j].elevation != m_columns[k].elevation) continue;
            flat[j] = flat[k] + 1;
            queue.push_back(std::size_t(j));
        }
    }
    for (std::size_t k = 0; k < n; ++k) {
        if (flat[k] < 0) {
            ++m_pitColumns;
            if (ponding()) { m_surfaceKind[k] = SurfaceKind::pit; ++m_pitColumnsFill; }  // 2026-12-15
            continue;
        }
        if (flat[k] == 0) continue;
        double total = 0.0;
        for (int o = 0; o < 8; ++o) {
            const int j = neighbour(k, o);
            if (j < 0 || flat[j] != flat[k] - 1 || m_columns[j].elevation != m_columns[k].elevation) continue;
            const bool diagonal = o >= 4;
            const double weight = (diagonal ? 0.354 : 0.5) / (diagonal ? std::sqrt(2.0) : 1.0);
            m_surfaceRoutes[k].push_back({j, weight});
            total += weight;
        }
        for (auto& link : m_surfaceRoutes[k]) link.value /= total;
        ++m_flatColumns;
    }
    // 拓扑序：高程从高到低，同高程按台面步数从远到近（下游柱总在上游柱之后），再按柱号。
    std::stable_sort(m_order.begin(), m_order.end(), [&](std::size_t a, std::size_t b) {
        if (m_columns[a].elevation != m_columns[b].elevation) return m_columns[a].elevation > m_columns[b].elevation;
        return flat[a] > flat[b];
    });
    for (std::size_t p = 0; p < n; ++p) m_orderPosition[m_order[p]] = p;  // 2026-12-15
}

// 2026-12-15：把一柱的地表径流按路由比例分给下游柱（最后一个下游取余数，分配量与流出量逐位相等）；无路由时计为边界出流。
void VoxelWaterField::routeSurface(std::size_t column, double runoffMm, std::vector<double>& target, double& boundary,
                                   double& routed) const
{
    if (!(runoffMm > 0.0)) return;
    const auto& routes = m_surfaceRoutes[column];
    if (!routing() || routes.empty()) { boundary += runoffMm; return; }
    double given = 0.0;
    for (std::size_t r = 0; r < routes.size(); ++r) {
        const double amount = r + 1 == routes.size() ? runoffMm - given : runoffMm * routes[r].value;
        target[std::size_t(routes[r].to)] += amount;
        given += amount;
    }
    routed += runoffMm;
}

// 2026-12-15：浅层壤中流（见文件头 b）。inflow / outflow：逐柱本节点侧向流入 / 流出（mm）。
void VoxelWaterField::subsurfaceFlow(double stepSeconds, std::vector<double>& inflow, std::vector<double>& outflow)
{
    const std::size_t n = m_columns.size();
    if (!routing() || !(stepSeconds > 0.0) || !std::isfinite(stepSeconds)) return;
    const auto& c = m_input.config;
    const double days = stepSeconds / 86400.0;
    std::vector<double> rate(n, 0.0);
    double fastest = 0.0;
    for (std::size_t k = 0; k < n; ++k) {
        for (const auto& link : m_subsurfaceRoutes[k]) rate[k] += link.value;
        fastest = (std::max)(fastest, rate[k] * days);
    }
    if (!(fastest > 0.0)) return;
    const int substeps = int((std::min)(10000.0, (std::max)(1.0, std::ceil(fastest / 0.5))));
    const double h = days / substeps;
    std::vector<double> send(n), received(n), delta(n);
    for (int layer = 0; layer < 3; ++layer) {
        const double depth = 1000.0 * c.thicknessM[layer];
        for (int s = 0; s < substeps; ++s) {
            std::fill(received.begin(), received.end(), 0.0);
            std::fill(delta.begin(), delta.end(), 0.0);
            for (std::size_t k = 0; k < n; ++k) {
                const double mobile = (std::max)(0.0, m_state[k].theta[layer] - c.fieldCapacity) * depth;
                send[k] = rate[k] > 0.0 ? mobile * (std::min)(1.0, rate[k] * h) : 0.0;
                if (send[k] > 0.0) for (const auto& link : m_subsurfaceRoutes[k])
                    received[std::size_t(link.to)] += send[k] * link.value / rate[k];
            }
            // 接收层不超过饱和：超出时按比例减少流入（未送出的水留在上游）。
            for (std::size_t k = 0; k < n; ++k) {
                const double room = (std::max)(0.0, (c.saturation - m_state[k].theta[layer]) * depth);
                received[k] = received[k] > room ? room / received[k] : 1.0;  // 复用为缩放系数
            }
            for (std::size_t k = 0; k < n; ++k) {
                if (!(send[k] > 0.0)) continue;
                for (const auto& link : m_subsurfaceRoutes[k]) {
                    const auto j = std::size_t(link.to);
                    const double q = send[k] * link.value / rate[k] * received[j];
                    delta[k] -= q;
                    delta[j] += q;
                    outflow[k] += q;
                    inflow[j] += q;
                }
            }
            for (std::size_t k = 0; k < n; ++k) {
                if (delta[k] == 0.0) continue;
                // 舍入只可能越过饱和 1e-16 量级，夹住以免断点校验失败（对闭合的影响远小于 1e-6 mm）。
                m_state[k].theta[layer] = (std::min)(m_state[k].theta[layer] + delta[k] / depth, c.saturation);
            }
        }
    }
}

// 2026-12-15：洼地蓄积与溢出（fill-spill，见文件头“积水与洼地蓄水”③）。输入：m_pond（各柱微地形蓄水，≤ depressionStorage）、
//   m_pitVolume（流入无出口柱的可动水）；输出：m_pond（湖内各柱 = 蓄水 + 湖面 − 地面）、m_beginBoundary（经边缘出口流出）、
//   m_surfaceIn / m_surfaceOut（逐柱地表水收支，供单柱闭合）。每柱面积相同，体积以 mm（柱均）计，1 m 水深 = 1000 mm。
void VoxelWaterField::fillSpill()
{
    const std::size_t n = m_columns.size();
    const double sd = (std::max)(0.0, m_input.options.depressionStorageMm);
    const bool open = m_input.options.boundary == BoundaryMethod::open;
    struct Lake { std::vector<std::size_t> cells; double level{}; double volume{}; int parent{}; };
    std::vector<Lake> lakes;
    std::vector<int> lakeOf(n, -1);
    const std::vector<double> before = m_pond;
    // 洼地种子：等高相连的无出口柱为一个湖。
    for (std::size_t k = 0; k < n; ++k) {
        if (m_surfaceKind[k] != SurfaceKind::pit || lakeOf[k] >= 0) continue;
        const int id = int(lakes.size());
        lakes.push_back({});
        auto& lake = lakes.back();
        lake.parent = id;
        lake.level = m_columns[k].elevation;
        std::deque<std::size_t> queue{k};
        lakeOf[k] = id;
        while (!queue.empty()) {
            const auto c = queue.front();
            queue.pop_front();
            lake.cells.push_back(c);
            lake.volume += m_pitVolume[c];
            for (const int j : m_neighbour[c])
                if (j >= 0 && lakeOf[j] < 0 && m_surfaceKind[j] == SurfaceKind::pit && m_columns[j].elevation == lake.level) {
                    lakeOf[j] = id;
                    queue.push_back(std::size_t(j));
                }
        }
        std::sort(lake.cells.begin(), lake.cells.end());
    }
    if (lakes.empty()) return;
    // 沿父链接查找合并洼地的代表，并在查找过程中压缩路径。
    const auto find = [&](int a) {
        while (lakes[a].parent != a) a = lakes[a].parent = lakes[lakes[a].parent].parent;
        return a;
    };
    // 把 amount 填入柱 j 的微地形蓄水，返回剩余。
    const auto fillStorage = [&](std::size_t j, double amount) {
        const double take = (std::min)(amount, (std::max)(0.0, sd - m_pond[j]));
        m_pond[j] += take;
        return amount - take;
    };
    std::deque<int> work;
    std::vector<char> queued(lakes.size(), 0);
    // 只把当前洼地代表加入队列一次，避免重复处理合并前的编号。
    const auto schedule = [&](int id) { id = find(id); if (!queued[id]) { queued[id] = 1; work.push_back(id); } };
    // 溢流：从柱 j 顺下游（拓扑序）分配，先填微地形蓄水，进入湖柱则交给该湖，边缘出口流出。
    std::vector<double> incoming(n, 0.0);
    using Item = std::pair<std::size_t, std::size_t>;  // (拓扑序位置, 柱)
    // 按汇流顺序分发给定水量，沿下坡路径推进到下游汇点。
    const auto descend = [&](std::size_t start, double amount) {
        std::priority_queue<Item, std::vector<Item>, std::greater<Item>> heap;
        incoming[start] += amount;
        heap.push({m_orderPosition[start], start});
        while (!heap.empty()) {
            const auto k = heap.top().second;
            heap.pop();
            const double w = incoming[k];
            incoming[k] = 0.0;
            if (!(w > 0.0)) continue;
            if (lakeOf[k] >= 0) {
                const int id = find(lakeOf[k]);
                m_surfaceIn[k] += w;
                m_surfaceOut[k] += w;
                lakes[id].volume += w;
                schedule(id);
                continue;
            }
            const double rest = fillStorage(k, w);
            if (!(rest > 0.0)) continue;
            m_surfaceIn[k] += rest;
            m_surfaceOut[k] += rest;
            if (m_surfaceKind[k] == SurfaceKind::outlet) { m_beginBoundary[k] += rest; continue; }
            const auto& routes = m_surfaceRoutes[k];
            if (routes.empty()) { m_beginBoundary[k] += rest; continue; }  // 不应发生：无路由的柱都是出口或湖
            double given = 0.0;
            for (std::size_t r = 0; r < routes.size(); ++r) {
                const double share = r + 1 == routes.size() ? rest - given : rest * routes[r].value;
                const auto to = std::size_t(routes[r].to);
                incoming[to] += share;
                given += share;
                heap.push({m_orderPosition[to], to});
            }
        }
    };
    // 湖的初始化：先填满种子柱的微地形蓄水。
    for (std::size_t id = 0; id < lakes.size(); ++id) {
        for (const auto c : lakes[id].cells) lakes[id].volume = fillStorage(c, lakes[id].volume);
        if (lakes[id].volume > 0.0) schedule(int(id));
    }
    using Entry = std::pair<double, std::size_t>;  // (水面高程, 柱)
    std::vector<std::size_t> stamp(n, 0);
    std::size_t pass = 0, pops = 0;
    const std::size_t budget = 200 * n + 100000;
    while (!work.empty()) {
        const int id = find(work.front());
        work.pop_front();
        queued[id] = 0;
        auto& lake = lakes[id];
        if (!(lake.volume > 0.0)) continue;
        ++pass;
        std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> front;
        // 已归入洼地时取共用水位，否则用列高程加可动积水深度（m）。
        const auto surface = [&](std::size_t j) {
            return lakeOf[j] >= 0 ? lakes[find(lakeOf[j])].level
                                  : m_columns[j].elevation + (std::max)(0.0, m_pond[j] - sd) / 1000.0;
        };
        // 将尚未访问的邻列按水面高程加入扩张前沿。
        const auto pushNeighbours = [&](std::size_t c) {
            for (const int j : m_neighbour[c])
                if (j >= 0 && stamp[j] != pass && !(lakeOf[j] >= 0 && find(lakeOf[j]) == id)) {
                    stamp[j] = pass;
                    front.push({surface(std::size_t(j)), std::size_t(j)});
                }
        };
        for (const auto c : lake.cells) pushNeighbours(c);
        while (lake.volume > 0.0) {
            if (++pops > budget) { m_lakeDegraded = true; break; }
            const double cells = double(lake.cells.size());
            if (front.empty()) {  // 全场闭合（closed）且已连成一湖：湖面继续上升
                lake.level += lake.volume / (cells * 1000.0);
                lake.volume = 0.0;
                break;
            }
            const auto [key, j] = front.top();
            front.pop();
            if (lakeOf[j] >= 0 && find(lakeOf[j]) == id) continue;
            if (key > lake.level) {
                const double need = cells * (key - lake.level) * 1000.0;
                if (lake.volume < need) {
                    lake.level += lake.volume / (cells * 1000.0);
                    lake.volume = 0.0;
                    break;
                }
                lake.volume -= need;
                lake.level = key;
            }
            if (lakeOf[j] >= 0) {
                const int other = find(lakeOf[j]);
                if (key < lake.level) {  // 另一湖水面更低：溢入
                    lakes[other].volume += lake.volume;
                    m_surfaceIn[j] += lake.volume;   // 记在接收湖的岸边柱（湖内再分配由终态积水差给出）
                    m_surfaceOut[j] += lake.volume;
                    lake.volume = 0.0;
                    schedule(other);
                    break;
                }
                // 水面同高：合并（另一湖的柱已在其湖面，补齐未满的微地形蓄水）。
                auto& merged = lakes[other];
                merged.parent = id;
                for (const auto c : merged.cells) {
                    lakeOf[c] = id;
                    lake.volume = fillStorage(c, lake.volume + 0.0);
                }
                lake.volume += merged.volume;
                merged.volume = 0.0;
                const auto first = lake.cells.size();
                lake.cells.insert(lake.cells.end(), merged.cells.begin(), merged.cells.end());
                merged.cells.clear();
                for (auto c = first; c < lake.cells.size(); ++c) pushNeighbours(lake.cells[c]);
                continue;
            }
            if (open && m_surfaceKind[j] == SurfaceKind::outlet) {  // 边缘出口：湖面停在出口地面，余水流出场景
                const double rest = fillStorage(j, lake.volume);
                if (rest > 0.0) {
                    m_surfaceIn[j] += rest;
                    m_surfaceOut[j] += rest;
                    m_beginBoundary[j] += rest;
                    m_lakeBoundary += rest;
                }
                lake.volume = 0.0;
                break;
            }
            if (key < lake.level) {  // 溢出口：余水顺下游
                const double rest = lake.volume;
                lake.volume = 0.0;
                descend(j, rest);
                break;
            }
            // 与湖面同高：并入湖（先填满其微地形蓄水）。
            lake.volume = fillStorage(j, lake.volume);
            if (m_pond[j] < sd) break;
            lake.cells.push_back(j);
            lakeOf[j] = id;
            pushNeighbours(j);
        }
        if (m_lakeDegraded) break;
    }
    if (m_lakeDegraded) {
        // 健壮优先：迭代超出预算时，未分配的水留在各湖第一个柱上（水量守恒），并标注降级。
        for (std::size_t id = 0; id < lakes.size(); ++id) if (lakes[id].volume > 0.0 && !lakes[id].cells.empty()) {
            m_pond[lakes[id].cells.front()] += lakes[id].volume;
            lakes[id].volume = 0.0;
        }
        std::cerr << "VOXEL_WATER\twarning\tfill-spill exceeded its iteration budget; remaining ponded water left in place" << std::endl;
    }
    // 终态：湖内各柱积水 = 微地形蓄水 + (湖面 − 地面)。
    for (std::size_t id = 0; id < lakes.size(); ++id) {
        if (lakes[id].parent != int(id)) continue;
        bool any = false;
        for (const auto c : lakes[id].cells) {
            const double depth = lakes[id].level - m_columns[c].elevation;
            if (depth > 0.0) { m_pond[c] = (std::max)(m_pond[c], sd + depth * 1000.0); any = true; ++m_lakeColumns; }
        }
        m_lakeCount += any;
    }
    for (std::size_t k = 0; k < n; ++k) m_surfaceIn[k] += m_pond[k] - before[k];
}

// 2026-12-15：地表漫流（soilWater.overlandFlow = "kinematic"，缺省；见文件头“地表漫流”）。
bool VoxelWaterField::overlandKinematic(const std::array<double, 2>& pulse, double stepSeconds)
{
    const std::size_t n = m_columns.size();
    const auto& c = m_input.config;
    const auto& o = m_input.options;
    const double T = stepSeconds;
    const double sd = (std::max)(0.0, o.depressionStorageMm);
    const double inverseN = 1.0 / o.manningN;
    const double dx = m_dx;
    const double days = T / 86400.0;
    const bool greenAmpt = c.infiltrationMethod == InfiltrationMethod::greenAmpt;
    const double ks = (std::max)(0.0, c.saturatedKsMmDay()) / 86400.0;          // mm/s
    const double constantRate = (std::max)(0.0, c.infiltrationMmDay) / 86400.0;  // mm/s（infiltration = constant）
    std::vector<double> h(n), rate(n), capacity(n), suction(n), cumulative(n), infiltrated(n, 0.0), supply(n),
        inflow(n, 0.0), outflow(n, 0.0), boundary(n, 0.0), delta(n), eta(n);
    std::vector<char> touched(n, 0);
    for (std::size_t k = 0; k < n; ++k) {
        WaterColumnState state{};
        for (int i = 0; i < 3; ++i) {  // 与 beginWaterColumn 同一修复规则
            const double x = m_state[k].theta[i];
            state.theta[i] = std::isfinite(x) ? std::clamp(x, 0.0, c.saturation) : c.fieldCapacity;
        }
        h[k] = m_pendingBefore[k] + m_pondBefore[k];
        const double ground = (pulse[0] - m_interceptedRain[k]) + (pulse[1] - m_interceptedIrrigation[k]);
        rate[k] = (std::max)(0.0, ground) / T;
        supply[k] = h[k] + (std::max)(0.0, ground);
        std::array<double, 3> percolation{};
        capacity[k] = (std::max)(0.0, waterColumnCapacityMm(c, state, std::numeric_limits<double>::infinity(), days, percolation));
        suction[k] = c.wettingFrontSuctionMm * (std::max)(0.0, c.saturation - state.theta[0]);
        cumulative[k] = std::isfinite(m_cumulative[k]) ? (std::max)(0.0, m_cumulative[k]) : 0.0;
    }
    // 一柱的下坡方向：水面高程更低的邻柱（j ≥ 0），以及 open 边界出口柱的场景外方向（j = −1，外侧地面与本柱同高、无积水）。
    struct Direction { int to; double slope, weight, limit; };
    // 枚举本列的有效漫流方向，返回方向数并记录最陡坡度。
    const auto directions = [&](std::size_t k, std::array<Direction, 8>& list, double& steepest) {
        int count = 0;
        steepest = 0.0;
        for (int dir = 0; dir < 8; ++dir) {
            const double length = dir >= 4 ? dx * std::sqrt(2.0) : dx;
            const double contour = dir >= 4 ? 0.354 : 0.5;  // Quinn et al. 1991
            const int j = m_neighbour[k][dir];
            double drop = 0.0, limit = std::numeric_limits<double>::infinity();
            if (j >= 0) {
                drop = eta[k] - eta[std::size_t(j)];
                // 方向限幅：每个方向每子步至多送出两水面高差的 1/16（8 个方向同时给同一柱时接收柱也只升高半个高差），
                //   保证平地 / 湖面上水面不在一个子步内翻转（Hunter et al. 2005 流量限幅的 8 邻域形式）。
                limit = drop * 1000.0 / 16.0;
            } else if (m_outside[k] & (1u << dir)) {
                drop = eta[k] - m_columns[k].elevation;
            } else continue;
            if (!(drop > 0.0)) continue;
            const double slope = drop / length;
            list[count++] = {j, slope, slope * contour, limit};
            steepest = (std::max)(steepest, slope);
        }
        return count;
    };
    const int bins = (std::max)(1, int(std::ceil(T / kOverlandBinSeconds - 1e-9)));
    auto& report = m_overland;
    report.active = true;
    report.binSeconds = kOverlandBinSeconds;
    report.boundaryMm.assign(std::size_t(bins), 0.0);
    report.pondMm.assign(std::size_t(bins), 0.0);
    report.infiltrationMm.assign(std::size_t(bins), 0.0);
    report.minStepSeconds = T;
    double t = 0.0;
    int bin = 0;
    double edge = (std::min)(T, kOverlandBinSeconds);
    long steps = 0;
    std::array<Direction, 8> list{};
    while (t < T) {
        if (++steps > kMaxOverlandSubsteps) return false;
        for (std::size_t k = 0; k < n; ++k)
            eta[k] = m_columns[k].elevation + (std::max)(0.0, h[k] - sd) / 1000.0;  // 水面高程（m）
        // ① Courant 条件：Δt ≤ Δx / c，运动波波速 c = (5/3)·v，v = (1/n)·d^(2/3)·S^(1/2)（d：超过微地形蓄水的水深，m；
        //    S：最陡的水面坡度）。
        double fastest = 0.0;
        for (std::size_t k = 0; k < n; ++k) {
            const double mobile = h[k] - sd;
            if (!(mobile > 0.0)) continue;
            double steepest = 0.0;
            if (!directions(k, list, steepest)) continue;
            const double velocity = inverseN * std::pow(mobile / 1000.0, 2.0 / 3.0) * std::sqrt(steepest);
            report.maxVelocityMs = (std::max)(report.maxVelocityMs, velocity);
            fastest = (std::max)(fastest, 5.0 / 3.0 * velocity);
        }
        double dt = (std::min)(T - t, edge - t);
        if (fastest > 0.0) dt = (std::min)(dt, dx / fastest);
        if (!(dt > 0.0)) dt = (std::max)(T - t, 0.0);
        report.minStepSeconds = (std::min)(report.minStepSeconds, dt);
        report.maxCourant = (std::max)(report.maxCourant, fastest * dt / dx);
        // ② 漫流：单宽流量 q = (1/n)·d^(5/3)·S^(1/2)（Manning），柱的流出深度 = q·Δt/Δx（出流宽度取柱宽 Δx、S 取最陡水面
        //    坡度：网格方向的平面坡上与一维运动波逐式相同），按多方向流权重 S·L 分给各下坡方向；流出不超过可动水。
        std::fill(delta.begin(), delta.end(), 0.0);
        double toBoundary = 0.0;
        for (std::size_t k = 0; k < n; ++k) {
            const double mobile = h[k] - sd;
            if (!(mobile > 0.0)) continue;
            double steepest = 0.0;
            const int count = directions(k, list, steepest);
            if (!count) continue;
            const double out = (std::min)(mobile, 1000.0 * inverseN * std::pow(mobile / 1000.0, 5.0 / 3.0) *
                                                      std::sqrt(steepest) * dt / dx);
            if (!(out > 0.0)) continue;
            double total = 0.0;
            for (int d = 0; d < count; ++d) total += list[d].weight;
            for (int d = 0; d < count; ++d) {
                const double amount = (std::min)(out * list[d].weight / total, list[d].limit);
                if (!(amount > 0.0)) continue;
                delta[k] -= amount;
                outflow[k] += amount;
                touched[k] = 1;
                if (list[d].to >= 0) {
                    const auto j = std::size_t(list[d].to);
                    delta[j] += amount;
                    inflow[j] += amount;
                    touched[j] = 1;
                } else {
                    boundary[k] += amount;
                    toBoundary += amount;
                }
            }
        }
        for (std::size_t k = 0; k < n; ++k) if (delta[k] != 0.0) h[k] = (std::max)(0.0, h[k] + delta[k]);
        // ③ 本子步来水（降雨 / 灌溉在节点内均匀到达）与入渗（Green–Ampt 积水条件子步公式，与 greenAmptInfiltrationMm
        //    同一函数；不超过本节点储水能力）。run-on 在接收柱的同一子步就开始入渗。
        double infiltratedNow = 0.0;
        for (std::size_t k = 0; k < n; ++k) {
            h[k] += rate[k] * dt;
            if (h[k] > 0.0 && capacity[k] > 0.0) {
                const double potential = greenAmpt ? greenAmptPotentialMm(suction[k], cumulative[k], ks * dt) : constantRate * dt;
                const double take = (std::min)({h[k], potential, capacity[k]});
                h[k] -= take;
                cumulative[k] += take;
                capacity[k] -= take;
                infiltrated[k] += take;
                infiltratedNow += take;
            }
            if (h[k] > 0.0) touched[k] = 1;
        }
        report.boundaryMm[std::size_t(bin)] += toBoundary;
        report.infiltrationMm[std::size_t(bin)] += infiltratedNow;
        t += dt;
        if (edge - t <= 1e-9 * T) {  // 时段末：记积水，进入下一时段
            t = edge;
            double pond = 0.0;
            for (const double x : h) pond += x;
            report.pondMm[std::size_t(bin)] = pond;
            if (bin + 1 < bins) ++bin;
            edge = (std::min)(T, (bin + 1) * kOverlandBinSeconds);
        }
    }
    report.substeps = steps;
    // 写回：无地表水滞留、无列间交换的柱与 instant 的单柱入渗完全等价，直接用同一次 beginWaterColumn 调用（平地、全入渗时
    //   与 lateralFlow = none 逐位相同）；其余柱把子步累计的入渗量交给水柱（只与储水能力取小，舍入余量回到积水）。
    const double scale = 1.0 / double(n);
    for (auto* series : {&report.boundaryMm, &report.pondMm, &report.infiltrationMm}) for (auto& x : *series) x *= scale;
    for (std::size_t k = 0; k < n; ++k) {
        if (!touched[k]) {
            const double initial = m_pendingBefore[k] + m_pondBefore[k];
            const double rain = pulse[0] - m_interceptedRain[k] + initial;
            m_step[k] = beginWaterColumn(c, m_state[k], rain, pulse[1] - m_interceptedIrrigation[k], T, initial, &m_cumulative[k]);
            m_pond[k] = (std::max)(0.0, m_step[k].runoffMm);
            continue;
        }
        m_step[k] = beginWaterColumn(c, m_state[k], infiltrated[k], 0.0, T, 0.0, nullptr, true);
        m_pond[k] = h[k] + (std::max)(0.0, m_step[k].runoffMm);
        m_cumulative[k] = supply[k] > 0.0 || inflow[k] > 0.0 ? cumulative[k] : 0.0;
        m_surfaceIn[k] = inflow[k];
        m_surfaceOut[k] = outflow[k];
        m_beginBoundary[k] = boundary[k];
        m_beginRouted[k] = outflow[k] - boundary[k];
        report.boundaryOutflowMm += boundary[k] * scale;
    }
    // 湖（诊断）：与无出口柱（Priority-Flood 拓扑的洼地）相连、有自由水面（超过微地形蓄水 ≥ 0.01 mm）的柱组。
    std::vector<char> seen(n, 0);
    for (std::size_t k = 0; k < n; ++k) {
        if (seen[k] || m_surfaceKind[k] != SurfaceKind::pit || !(m_pond[k] - sd >= kFreeWaterMm)) continue;
        std::deque<std::size_t> queue{k};
        seen[k] = 1;
        while (!queue.empty()) {
            const auto a = queue.front();
            queue.pop_front();
            ++m_lakeColumns;
            for (const int j : m_neighbour[a])
                if (j >= 0 && !seen[j] && m_pond[j] - sd >= kFreeWaterMm) { seen[j] = 1; queue.push_back(std::size_t(j)); }
        }
        ++m_lakeCount;
    }
    return true;
}

// 每个节点先处理供水与入渗，再计算蒸散上限；返回全场平均表层含水量。
double VoxelWaterField::begin(int node, double stepSeconds)
{
    const auto pulse = m_input.amounts(node);
    const auto& c = m_input.config;
    const auto& o = m_input.options;
    const std::size_t n = m_columns.size();
    // 2026-12-15：冠层截留（bucket）：降雨先充满截留库，余下为穿透雨；灌溉缺省不经截留。
    m_canopyBefore = m_canopy;
    m_canopyAfterRain = m_canopy;
    m_interceptedRain.assign(n, 0.0);
    m_interceptedIrrigation.assign(n, 0.0);
    if (bucket() && stepSeconds > 0.0 && std::isfinite(stepSeconds)) {
        for (std::size_t k = 0; k < n; ++k) {
            if (!(m_columns[k].leafArea > 0.0)) continue;
            double room = (std::max)(0.0, o.interceptionPerLai * m_columns[k].leafArea - m_canopy[k]);
            m_interceptedRain[k] = (std::min)(pulse[0], room);
            room -= m_interceptedRain[k];
            m_interceptedIrrigation[k] = o.irrigationAboveCanopy ? (std::min)(pulse[1], room) : 0.0;
            m_canopyAfterRain[k] = m_canopy[k] + m_interceptedRain[k] + m_interceptedIrrigation[k];
        }
    }
    // 2026-12-15：地表来水 = 上节点滞留的 m_pending + 本节点上游柱的超渗径流（按拓扑序在本柱入渗之前到齐）。
    m_pendingBefore = m_pending;
    std::fill(m_pending.begin(), m_pending.end(), 0.0);
    m_upstream.assign(n, 0.0);
    m_beginRouted.assign(n, 0.0);
    m_beginBoundary.assign(n, 0.0);
    // 2026-12-15：积水（fill-spill）：本节点开始时的积水与上节点待入流一起作为“节点开始已在地表”的供水。
    m_pondBefore = m_pond;
    m_surfaceIn.assign(n, 0.0);
    m_surfaceOut.assign(n, 0.0);
    m_pitVolume.assign(n, 0.0);
    m_lakeBoundary = 0.0;
    m_lakeCount = m_lakeColumns = 0;
    m_lakeDegraded = false;
    const double storage = (std::max)(0.0, o.depressionStorageMm);
    double sum = 0.0;
    // 2026-12-15：地表漫流 kinematic（缺省）；子步超限时降级为 instant（下面的原流程）并标注。
    m_overland = OverlandReport{};
    bool overlandDone = false;
    if (kinematic() && stepSeconds > 0.0 && std::isfinite(stepSeconds)) {
        overlandDone = overlandKinematic(pulse, stepSeconds);
        if (!overlandDone) {
            m_overland = OverlandReport{};
            m_overland.degraded = true;
            ++m_overlandDegradedNodes;
            std::cerr << "VOXEL_WATER\twarning\tnode=" << node << "\toverlandFlow=kinematic exceeded " << kMaxOverlandSubsteps
                      << " substeps; this node uses overlandFlow=instant" << std::endl;
        }
    }
    for (const std::size_t k : m_order) {
        if (overlandDone) break;
        const double rain = pulse[0] - m_interceptedRain[k] + (m_pendingBefore[k] + m_upstream[k])
                            + (ponding() ? m_pondBefore[k] : 0.0);
        const double initial = m_pendingBefore[k] + (ponding() ? m_pondBefore[k] : 0.0);
        auto& step = m_step[k] = beginWaterColumn(c, m_state[k], rain, pulse[1] - m_interceptedIrrigation[k], stepSeconds,
                                                  initial, &m_cumulative[k]);
        if (!ponding()) {
            routeSurface(k, step.runoffMm, m_upstream, m_beginBoundary[k], m_beginRouted[k]);
            continue;
        }
        // 2026-12-15：fill-spill：超渗水先留作微地形蓄水，余下的可动水按柱类别去向（无侧向流时全部留在本柱）。
        const double surplus = (std::max)(0.0, step.runoffMm);
        const double retained = routing() ? (std::min)(surplus, storage) : surplus;
        const double excess = surplus - retained;
        m_pond[k] = retained;
        if (!(excess > 0.0)) continue;
        m_surfaceOut[k] += excess;
        switch (m_surfaceKind[k]) {
        case SurfaceKind::routed: routeSurface(k, excess, m_upstream, m_beginBoundary[k], m_beginRouted[k]); break;
        case SurfaceKind::outlet: m_beginBoundary[k] += excess; break;
        case SurfaceKind::pit: m_pitVolume[k] += excess; break;
        }
    }
    if (ponding() && routing() && !overlandDone) fillSpill();
    m_pondAtSolve = m_pond;
    // 逐柱供水上限（积水平衡之后，积水计入土面蒸发上限）。
    for (std::size_t k = 0; k < n; ++k) {
        const auto& column = m_columns[k];
        const auto& step = m_step[k];
        // 与原全场 WaterNode::begin 同一规则（只换成本柱）：供水上限在 EB 迭代内执行，而不是在温度收敛后削减 LE。
        // 表层同时可供根系与蒸发时，只预留重叠可吸水部分的一半给根系，保留低于根系下限但高于风干下限的可蒸发水，
        // 保证蒸发上限随表层含水量连续单调递增（避免在 rootFloor 处骤降到近零）。
        const double extractable = step.surfaceMoisture - (std::max)(c.wiltingPoint, c.stressWiltingWetness * c.saturation);
        const bool overlap = column.leafArea > 0 && step.rootWeight[0] > 0 && extractable > 0;
        double evap = overlap
            ? (std::max)(0.0, step.evapAvailableMm - 0.5 * extractable * 1000.0 * c.thicknessM[0])
            : step.evapAvailableMm;
        const bool timed = step.stepSeconds > 0.0;
        // 2026-12-15：有积水时蒸发上限 = 积水 + 表层可蒸发水（自由水面先耗积水）。根区可供量仍按不含积水的表层计。
        const double evapSoil = evap;
        if (ponding() && m_pond[k] > 0.0) evap += m_pond[k];
        m_evaporationLimit[k] = timed && column.soilFaces > 0 ? float(evap / (column.soilFaces * step.stepSeconds)) : -1.0f;
        m_transpirationLimit[k] = -1.0f;
        m_fwet[k] = 0.0;
        m_wetLimit[k] = -1.0;
        if (timed && column.leafArea > 0) {
            const auto after = finishWaterColumn(c, step, evapSoil, 0.0);
            double supply = 0.0;
            if (c.compensate) {
                for (int layer = 0; layer < 3; ++layer)
                    if (after.layerStress[layer] > 0.0 && after.rootWeight[layer] > 0.0) supply += after.availableMm[layer];
            } else {
                supply = after.rootAvailableMm;
                for (int layer = 0; layer < 3; ++layer) if (after.rootWeight[layer] > 0.0)
                    supply = (std::min)(supply, after.layerStress[layer] > 0 ? after.availableMm[layer] / after.rootWeight[layer] : 0.0);
            }
            const double area = 2.0 * column.leafArea * step.stepSeconds;
            if (deardorff()) {
                // 2026-12-15：湿叶/干叶（Deardorff 1978）：fwet = (S/Smax)^(2/3)；湿叶部分上限 = 截留量，干叶（蒸腾）上限 = 根区可供量。
                const double capacity = o.interceptionPerLai * column.leafArea;
                const double store = m_canopyAfterRain[k];
                m_fwet[k] = capacity > 0.0 && store > 0.0 ? std::pow((std::min)(1.0, store / capacity), 2.0 / 3.0) : 0.0;
                m_transpirationLimit[k] = float((supply + 0.0) / area);
                m_wetLimit[k] = store / area;
            } else {
                // 2026-12-15：叶片可蒸散的水 = 根区可供量 + 截留库（湿叶蒸发优先用截留水；无截留时 + 0.0，逐位不变）。
                m_transpirationLimit[k] = float((supply + m_canopyAfterRain[k]) / area);
            }
        }
    }
    for (std::size_t k = 0; k < n; ++k) sum += m_step[k].surfaceMoisture;
    m_begun = true;
    return sum / double(n);
}

// 2026-12-15：土壤光谱（见头文件）。
bool VoxelWaterField::updateOptics(const FileIO& file, VoxelebIO& scene, double meanSurface,
                                   water_optics::SoilSpectrumVariants* variants)
{
    const bool wanted = m_input.options.soilSpectrum == SoilSpectrumMethod::perColumn;
    if (wanted && variants && variants->active()) {
        bool changed = false, any = false;
        // 2026-12-08 参数统一：柱给出水分，网格给出原始光谱，非 BSM 和非土壤均不改行。
        m_voxelRow.assign(m_column.size(), -1);
        for (std::size_t i = 0; i < m_column.size(); ++i) {
            if (m_kind[i] != 1) continue;
            const int k = m_column[i];
            // 2026-12-15：积水深 > pondSpectrumMm 时按饱和含水量取光谱变体（积水浅，不另做水体光谱）。
            const bool flooded = ponding() && m_pondAtSolve[k] > m_input.options.pondSpectrumMm;
            const double moisture = flooded ? m_input.config.saturation : m_step[k].surfaceMoisture;
            m_voxelRow[i] = variants->row(file, scene, variants->variant(moisture), changed, m_meshSpectral[i]);
            any = any || m_voxelRow[i] >= 0;
        }
        if (any) {
            scene.voxelSpectralRows = m_voxelRow;
            m_spectrumPerColumn = true;
            std::ostringstream note;
            note << "per-column BSM soil spectra (surface moisture quantized to " << variants->step() << " m3/m3, "
                 << variants->resolvedCount() << " of " << variants->count() << " variants resolved)";
            m_spectrumNote = note.str();
            return changed;
        }
    }
    scene.voxelSpectralRows.clear();
    m_spectrumPerColumn = false;
    m_spectrumNote = "field-mean surface moisture";
    if (wanted) {
        const std::string reason = variants ? (variants->active() ? "no variant could be resolved" : variants->reason())
                                            : "variant table not reserved by this backend";
        m_spectrumNote += " (per-column requested but unavailable: " + reason + ")";
        if (!m_spectrumWarned)
            std::cerr << "VOXEL_WATER\tsoilSpectrum\tper-column unavailable (" << reason << "); using field-mean" << std::endl;
        m_spectrumWarned = true;
    }
    return water_optics::updateSoil(file, scene, float(meanSurface));
}

// 将柱级反馈展开为体元材质：土壤更新热参数，叶片接收根系胁迫和供水上限。
void VoxelWaterField::materials(const FileIO& file, const VoxelebIO& scene, const SoilMaterial& base,
                                std::vector<SoilMaterial>& out) const
{
    out.assign(m_column.size(), base);
    const float saturation = float(m_input.config.saturation);
    for (std::size_t i = 0; i < m_column.size(); ++i) {
        const int k = m_column[i];
        if (k < 0) continue;
        if (m_kind[i] == 1) {
            const auto instance = scene.m_voxelio->voxellinks[i].instanceId;
            const auto meshId = scene.m_instanceio->instanceLinks.at(instance).meshId;
            out[i] = soilAtMoisture(file, scene, float(m_step[k].surfaceMoisture), saturation,
                                    voxelSpectralRow(i), freeWater(k), meshId);
            out[i].rootStress = float(m_step[k].stress);
            out[i].evaporationLimit = m_evaporationLimit[k];
        } else {
            out[i].rootStress = float(m_step[k].stress);
            out[i].transpirationLimit = m_transpirationLimit[k];
            if (deardorff()) {  // 2026-12-15：湿叶比例与湿叶部分供水上限
                out[i].wetFraction = float(m_fwet[k]);
                out[i].wetLimit = float(m_wetLimit[k]);
            }
        }
    }
}

// 地面返回自由水面标记，叶片返回湿叶比例；不适用时返回 −1。
float VoxelWaterField::voxelWetFraction(std::size_t voxel) const
{
    if (voxel >= m_column.size() || m_column[voxel] < 0) return -1.0f;
    const auto k = std::size_t(m_column[voxel]);
    if (m_kind[voxel] == 1) return ponding() ? (freeWater(k) ? 1.0f : 0.0f) : -1.0f;
    return deardorff() ? float(m_fwet[k]) : -1.0f;
}

// 仅对启用 Deardorff 的叶片返回湿叶蒸发上限，其余返回 −1。
float VoxelWaterField::voxelWetLimit(std::size_t voxel) const
{
    if (voxel >= m_column.size() || m_column[voxel] < 0 || m_kind[voxel] != 2 || !deardorff()) return -1.0f;
    return float(m_wetLimit[std::size_t(m_column[voxel])]);
}

// 土壤体元在节点开始前取持久状态，开始后取求解时刻的表层水分。
float VoxelWaterField::voxelSurface(std::size_t voxel) const
{
    return voxel < m_column.size() && m_column[voxel] >= 0 && m_kind[voxel] == 1
        ? float(m_begun ? m_step[m_column[voxel]].surfaceMoisture : m_state[m_column[voxel]].theta[0]) : -1.0f;
}

// 有水柱映射时，按地面或叶片分别返回蒸发或蒸腾上限。
float VoxelWaterField::voxelWaterLimit(std::size_t voxel) const
{
    if (voxel >= m_column.size() || m_column[voxel] < 0) return -1.0f;
    return m_kind[voxel] == 1 ? m_evaporationLimit[m_column[voxel]] : m_transpirationLimit[m_column[voxel]];
}

// 仅返回叶片所在柱的根系胁迫系数，非叶片或未映射时返回 −1。
float VoxelWaterField::voxelRootStress(std::size_t voxel) const
{
    return voxel < m_column.size() && m_column[voxel] >= 0 && m_kind[voxel] == 2
        ? float(m_step[m_column[voxel]].stress) : -1.0f;
}

// 只为使用 BSM 的土壤体元返回逐列变体行；−1 表示沿用网格光谱。
int VoxelWaterField::voxelSpectralRow(std::size_t voxel) const
{
    return m_spectrumPerColumn && voxel < m_voxelRow.size() ? m_voxelRow[voxel] : -1;
}

// 按体元链接顺序导出求解时刻的表层水分，非土壤位置填 −1。
std::vector<float> VoxelWaterField::voxelSurfaceMoisture() const
{
    std::vector<float> out(m_column.size(), -1.0f);
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = voxelSurface(i);
    return out;
}

// 归集体元通量并结算逐柱水量，处理侧向再分配并写出水量诊断。
void VoxelWaterField::finish(int node, const FileIO& file, const VoxelebIO& scene, double stepSeconds,
                             const std::function<VoxelWaterSample(std::size_t)>& sample, bool bsmUpdated)
{
    const auto& config = m_input.config;
    const auto& options = m_input.options;
    const std::size_t n = m_columns.size();
    const auto pulse = m_input.amounts(node);
    std::vector<PlotWaterFlux> flux(n);
    for (std::size_t i = 0; i < m_column.size(); ++i) {
        const int k = m_column[i];
        if (k < 0) continue;
        const auto s = sample(i);
        auto& f = flux[k];
        // 与原 WaterFootprint::integrate 相同：保留上一状态的体元不计通量，只把本柱标为降级。
        if (s.rejected) { f.rejected = true; continue; }
        const bool leaf = m_kind[i] == 2;
        const double sun = std::clamp(double(s.solar), 0.0, 1.0);
        f.add(leaf, m_weight[i] * sun, s.sunlitK, s.latentSunlit, stepSeconds, s.grossSunlit, s.wetSunlit);
        f.add(leaf, m_weight[i] * (1.0 - sun), s.shadedK, s.latentShaded, stepSeconds, s.grossShaded, s.wetShaded);
    }
    // 2026-12-15：逐柱 finish（湿叶蒸发 → 积水蒸发 → 土面蒸发 → 蒸腾），节点末露水超渗径流：fill-spill 时留作本柱积水，
    //   否则分给下游（下节点入渗）。
    std::vector<WaterColumnResult> results(n);
    std::vector<double> wetEvaporation(n, 0.0), canopyDew(n, 0.0), finishRouted(n, 0.0), finishBoundary(n, 0.0),
        pondEvaporation(n, 0.0);
    for (std::size_t k = 0; k < n; ++k) {
        const auto& f = flux[k];
        double store = m_canopyAfterRain[k];
        if (bucket() && m_columns[k].leafArea > 0.0) {
            const double capacity = options.interceptionPerLai * m_columns[k].leafArea;
            canopyDew[k] = (std::min)(f.leafDew, (std::max)(0.0, capacity - store));
            store += canopyDew[k];
            // 2026-12-15：deardorff 时只有能量平衡给出的湿叶部分来自截留库（超出截留量的部分计入蒸腾，从根区取）；
            //   none 时叶片潜热先由截留水供给（原行为）。
            wetEvaporation[k] = (std::min)(store, deardorff() ? f.wetLeaf : f.transpiration);
            store -= wetEvaporation[k];
        }
        double soilDemand = f.evaporation;
        if (ponding() && m_pond[k] > 0.0 && soilDemand > 0.0) {  // 2026-12-15：积水先蒸发
            pondEvaporation[k] = (std::min)(m_pond[k], soilDemand);
            m_pond[k] -= pondEvaporation[k];
            soilDemand -= pondEvaporation[k];
        }
        results[k] = finishWaterColumn(config, m_step[k], soilDemand, f.transpiration - wetEvaporation[k],
                                       f.dew - canopyDew[k]);
        m_canopy[k] = store;
        m_state[k] = results[k].state;
        const double dewRunoff = results[k].runoffMm - m_step[k].runoffMm;
        if (ponding()) m_pond[k] += (std::max)(0.0, dewRunoff);
        else routeSurface(k, dewRunoff, m_pending, finishBoundary[k], finishRouted[k]);
    }
    // 2026-12-15：浅层壤中流（routing；平地或 none 时无流动）。
    std::vector<double> subIn(n, 0.0), subOut(n, 0.0);
    subsurfaceFlow(stepSeconds, subIn, subOut);

    // 全场汇总（每柱面积相同：算术平均 = 面积加权平均）。
    struct Sum {
        double rain{}, irrigation{}, infiltration{}, runoff{}, drainage{}, before{}, after{}, evaporation{}, transpiration{},
            condensation{}, evaporationDeficit{}, transpirationDeficit{}, residual{}, surface{}, root{}, stress{},
            gross{}, soilT{}, soilArea{}, canopyT{}, leafArea{}, resistance{}, conductivity{}, capacity{}, emissivity{};
        // 2026-12-15：截留与侧向汇流。
        double intercepted{}, throughfall{}, wetEvaporation{}, canopyDew{}, canopyBefore{}, canopyAfter{},
            pendingBefore{}, pendingAfter{}, runOn{}, routed{}, boundary{}, subsurface{};
        // 2026-12-15：积水与入渗。
        double pondBefore{}, pondAfter{}, pondAtSolve{}, pondEvaporation{}, surfaceIn{}, surfaceOut{}, cumulative{};
        std::array<double, 3> percolation{}, uptake{}, atSolve{}, end{};
    } sum;
    std::vector<double> surfaceSolve(n), surfaceEnd(n), rootEnd(n), stressSolve(n), evaporation(n), transpiration(n),
        lateralIn(n), boundaryOut(n), canopyEnd(n), elevation(n), pondEnd(n);
    double maxResidual = 0.0;
    std::size_t degradedColumns = 0, deficitColumns = 0, rejectedColumns = 0, invalidColumns = 0;
    const float saturation = float(config.saturation);
    for (std::size_t k = 0; k < n; ++k) {
        const auto& step = m_step[k];
        const auto& f = flux[k];
        const auto& r = results[k];
        // 侧向汇流后的终态诊断（无汇流时与 finish 的终态相同）。
        WaterColumnStep ended{};
        ended.state = m_state[k];
        water_column_detail::diagnose(config, ended);
        // 单柱完整闭合：土壤 + 截留 + 待入流地表水的储量变化 = 降雨 + 灌溉 + 露水 + 侧向流入 − 蒸散 − 排水 − 径流 − 壤中流出。
        // 2026-12-15：fill-spill 时加积水储量；地表水的列间收支为上游来水 + 洼地蓄积/溢流的流入（m_surfaceIn）与
        //   超出微地形蓄水的可动水流出（m_surfaceOut），露水超渗留作积水。
        const double columnResidual = ponding()
            ? r.initialStorageMm + m_canopyBefore[k] + m_pendingBefore[k] + m_pondBefore[k]
                + pulse[0] + pulse[1] + f.dew + m_upstream[k] + m_surfaceIn[k] + subIn[k]
                - r.evaporationMm - pondEvaporation[k] - r.transpirationMm - wetEvaporation[k] - r.deepDrainageMm
                - m_surfaceOut[k] - subOut[k] - ended.storageMm - m_canopy[k] - m_pond[k]
            : r.initialStorageMm + m_canopyBefore[k] + m_pendingBefore[k]
                + pulse[0] + pulse[1] + f.dew + m_upstream[k] + subIn[k]
                - r.evaporationMm - r.transpirationMm - wetEvaporation[k] - r.deepDrainageMm - r.runoffMm - subOut[k]
                - ended.storageMm - m_canopy[k];
        const bool deficit = r.evaporationDeficitMm + r.transpirationDeficitMm > 1e-6;
        rejectedColumns += f.rejected;
        invalidColumns += r.degraded;
        deficitColumns += deficit;
        degradedColumns += f.rejected || r.degraded || deficit || std::abs(columnResidual) > 1e-6;
        maxResidual = (std::max)(maxResidual, std::abs(columnResidual));
        sum.rain += pulse[0]; sum.irrigation += pulse[1]; sum.infiltration += r.infiltrationMm;
        sum.runoff += r.runoffMm; sum.drainage += r.deepDrainageMm; sum.before += r.initialStorageMm; sum.after += ended.storageMm;
        sum.evaporation += r.evaporationMm; sum.transpiration += r.transpirationMm; sum.condensation += f.dew;
        sum.evaporationDeficit += r.evaporationDeficitMm; sum.transpirationDeficit += r.transpirationDeficitMm;
        sum.residual += columnResidual;
        sum.intercepted += m_interceptedRain[k] + m_interceptedIrrigation[k];
        sum.throughfall += pulse[0] - m_interceptedRain[k];
        sum.wetEvaporation += wetEvaporation[k]; sum.canopyDew += canopyDew[k];
        sum.canopyBefore += m_canopyBefore[k]; sum.canopyAfter += m_canopy[k];
        sum.pendingBefore += m_pendingBefore[k]; sum.pendingAfter += m_pending[k];
        sum.runOn += m_upstream[k] + m_pendingBefore[k];
        sum.routed += m_beginRouted[k] + finishRouted[k];
        sum.boundary += m_beginBoundary[k] + finishBoundary[k];
        sum.subsurface += subOut[k];
        sum.pondBefore += m_pondBefore[k]; sum.pondAfter += m_pond[k]; sum.pondAtSolve += m_pondAtSolve[k];  // 2026-12-15
        sum.pondEvaporation += pondEvaporation[k]; sum.surfaceIn += m_surfaceIn[k]; sum.surfaceOut += m_surfaceOut[k];
        sum.cumulative += m_cumulative[k];
        sum.surface += step.surfaceMoisture; sum.root += step.rootMoisture; sum.stress += step.stress;
        for (int layer = 0; layer < 3; ++layer) {
            sum.percolation[layer] += r.percolationMm[layer];
            sum.uptake[layer] += r.uptakeMm[layer];
            sum.atSolve[layer] += step.state.theta[layer];
            sum.end[layer] += m_state[k].theta[layer];
        }
        sum.gross += f.gross; sum.soilT += f.temperature; sum.soilArea += f.groundArea;
        sum.canopyT += f.canopyTemperature; sum.leafArea += f.leafArea;
        // 土壤热/阻抗诊断：与 CPU 逐体元材质同一函数（GPU 着色器用同一 Sellers / Johansen 与同一饱和含水量）。
        const auto surfaceVoxel = m_columns[k].firstVoxel;
        const auto instance = scene.m_voxelio->voxellinks[surfaceVoxel].instanceId;
        const auto meshId = scene.m_instanceio->instanceLinks.at(instance).meshId;
        const auto material = soilAtMoisture(file, scene, float(step.surfaceMoisture), saturation,
                                             voxelSpectralRow(surfaceVoxel), freeWater(k), meshId);
        sum.resistance += material.vaporResistance; sum.conductivity += material.conductivity;
        sum.capacity += double(material.density) * material.heatCapacity; sum.emissivity += material.longwaveEmissivity;
        surfaceSolve[k] = step.surfaceMoisture;
        surfaceEnd[k] = m_state[k].theta[0];
        rootEnd[k] = ended.rootMoisture;
        stressSolve[k] = step.stress;
        evaporation[k] = r.evaporationMm + pondEvaporation[k];  // 2026-12-15：含积水蒸发
        transpiration[k] = r.transpirationMm;
        lateralIn[k] = m_upstream[k] + subIn[k] + m_pending[k] + m_surfaceIn[k];
        boundaryOut[k] = m_beginBoundary[k] + finishBoundary[k];
        canopyEnd[k] = m_canopy[k];
        elevation[k] = m_columns[k].elevation;
        pondEnd[k] = m_pond[k];
    }
    const double scale = 1.0 / double(n);
    // 将全场累计标量按列数折算为平均值。
    const auto mean = [&](double x) { return x * scale; };
    // 分别将三层累计量换算为各层的全场均值。
    const auto meanArray = [&](const std::array<double, 3>& a) {
        return std::array<double, 3>{a[0] * scale, a[1] * scale, a[2] * scale};
    };
    const double residual = mean(sum.residual);
    // 全场闭合（与 docs/crop-twin.md 的检查式相同，2026-12-15 加截留与侧向汇流）：土壤、冠层截留、待入流地表水三项
    // 储量的变化 = 降雨 + 灌溉 + 凝结 − 土面蒸发 − 蒸腾 − 湿叶蒸发 − 深层排水 − 边界出流（列间侧向流在全场相消）。
    // 2026-12-15：fill-spill 时再加积水储量与积水蒸发（none 时二者为 0，不参与求和，逐位不变）。
    const double balance = ponding()
        ? mean(sum.before + sum.canopyBefore + sum.pendingBefore + sum.pondBefore + sum.rain + sum.irrigation + sum.condensation
               - sum.evaporation - sum.pondEvaporation - sum.transpiration - sum.wetEvaporation - sum.drainage - sum.boundary
               - sum.after - sum.canopyAfter - sum.pendingAfter - sum.pondAfter)
        : mean(sum.before + sum.canopyBefore + sum.pendingBefore + sum.rain + sum.irrigation + sum.condensation
               - sum.evaporation - sum.transpiration - sum.wetEvaporation - sum.drainage - sum.boundary
               - sum.after - sum.canopyAfter - sum.pendingAfter);
    const double deficits = mean(sum.evaporationDeficit + sum.transpirationDeficit);
    const bool degraded = rejectedColumns || invalidColumns || deficits > 1e-6 || std::abs(residual) > 1e-6 || m_lakeDegraded;
    const auto& first = m_step.front();
    std::cout << "VOXEL_WATER\tnode=" << node << "\tcolumns=" << n << "\tsurface=" << mean(sum.surface)
              << "\tsurfaceMin=" << *std::min_element(surfaceSolve.begin(), surfaceSolve.end())
              << "\tsurfaceMax=" << *std::max_element(surfaceSolve.begin(), surfaceSolve.end())
              << "\troot=" << mean(sum.root) << "\tstress=" << mean(sum.stress) << "\tBSM=" << (bsmUpdated || m_spectrumPerColumn)
              << "\tsoilSpectrum=" << (m_spectrumPerColumn ? "per-column" : "field-mean")
              << "\tinterceptionMm=" << mean(sum.intercepted) << "\twetLeafEvaporationMm=" << mean(sum.wetEvaporation)
              << "\tlateralInflowMm=" << mean(sum.runOn + sum.subsurface + sum.pendingAfter)
              << "\tboundaryOutflowMm=" << mean(sum.boundary)
              << "\tpondMm=" << mean(sum.pondAfter) << "\tpondEvaporationMm=" << mean(sum.pondEvaporation)  // 2026-12-15
              << "\tlakes=" << m_lakeCount << "\tlakeColumns=" << m_lakeColumns;
    if (m_overland.active)  // 2026-12-15
        std::cout << "\toverlandSubsteps=" << m_overland.substeps << "\tmaxVelocityMs=" << m_overland.maxVelocityMs;
    if (m_overland.degraded) std::cout << "\toverlandFlow=instant(degraded)";
    std::cout << "\tresidualMm=" << residual << "\tbalanceMm=" << balance << "\tmaxColumnResidualMm=" << maxResidual
              << "\tdegradedColumns=" << degradedColumns << "\tdegraded=" << degraded << std::endl;

    // 逐柱产品：俯视 GeoTIFF（与流体切片同一写出方式，fluid_raster.cpp）。
    const auto time = tiffObservationMinute(node >= 0 && std::size_t(node) < scene.meteos.size() ? scene.meteos[node].t : 0.0f);
    std::ostringstream stamp;
    stamp << "DOY" << time.dayOfYear << '_' << std::setw(2) << std::setfill('0') << time.minuteOfDay / 60 << '-'
          << std::setw(2) << time.minuteOfDay % 60;
    const std::string productName = "soil_water_T=" + stamp.str() + ".tif";
    bool productWritten = false;
    try {
        int minX = m_columns.front().x, maxX = minX, minZ = m_columns.front().z, maxZ = minZ;
        for (const auto& column : m_columns) {
            minX = (std::min)(minX, column.x); maxX = (std::max)(maxX, column.x);
            minZ = (std::min)(minZ, column.z); maxZ = (std::max)(maxZ, column.z);
        }
        const int nx = maxX - minX + 1, nz = maxZ - minZ + 1;
        if (nx <= 0 || nz <= 0 || double(nx) * nz > 1.0e9) throw std::runtime_error("invalid soil column extent");
        const float noData = std::numeric_limits<float>::quiet_NaN();
        // 2026-12-15：前 6 个波段不变，后加侧向流入、边界出流、截留量、地表高程；第三批再加节点末积水深（第 11 波段）。
        const std::vector<const std::vector<double>*> layers{&surfaceSolve, &surfaceEnd, &rootEnd, &stressSolve, &evaporation,
                                                             &transpiration, &lateralIn, &boundaryOut, &canopyEnd, &elevation,
                                                             &pondEnd};
        std::vector<std::vector<float>> bands(layers.size(), std::vector<float>(std::size_t(nx) * nz, noData));
        for (std::size_t k = 0; k < n; ++k) {
            const auto pixel = std::size_t(maxZ - m_columns[k].z) * nx + std::size_t(m_columns[k].x - minX);
            for (std::size_t b = 0; b < layers.size(); ++b) bands[b][pixel] = float((*layers[b])[k]);
        }
        GDALAllRegister();
        auto* driver = GetGDALDriverManager()->GetDriverByName("GTiff");
        if (!driver) throw std::runtime_error("GDAL GTiff driver is unavailable");
        const auto path = std::filesystem::path(scene.projectDir) / productName;
        std::unique_ptr<GDALDataset, decltype(&GDALClose)> dataset(
            driver->Create(path.string().c_str(), nx, nz, int(bands.size()), GDT_Float32, nullptr), GDALClose);
        if (!dataset) throw std::runtime_error("cannot create " + path.string());
        const double spacing = scene.stepsize_surface;
        double transform[]{scene.sceneOrigin_XYZ.x + minX * spacing, spacing, 0.0,
                           scene.sceneOrigin_XYZ.y + (maxZ + 1.0) * spacing, 0.0, -spacing};
        dataset->SetGeoTransform(transform);
        const std::string model = std::string("VoxelEB per-voxel three-layer soil water column (lateralFlow=") +
            options.lateralFlowName() + ", interception=" + options.interceptionName() + ", soilSpectrum=" +
            (m_spectrumPerColumn ? "per-column" : "field-mean") + ", ponding=" + options.pondingName() + ", boundary=" +
            options.boundaryName() + ", infiltration=" +
            (config.infiltrationMethod == InfiltrationMethod::constant ? "constant" : "green-ampt") + ", wetCanopy=" +
            options.wetCanopyName() + ", overlandFlow=" + options.overlandFlowName() + ", percolation=" +
            (config.percolationMethod == PercolationMethod::capped ? "capped" : "campbell") + ")";
        dataset->SetMetadataItem("MODEL", model.c_str());
        dataset->SetMetadataItem("TIME", stamp.str().c_str());
        dataset->SetMetadataItem("BACKEND", m_backend.c_str());
        dataset->SetMetadataItem("COORDINATE_SYSTEM", "Local scene coordinates in metres");
        const char* names[]{"Surface soil moisture at EB solve", "Surface soil moisture at end of node",
                            "Root-zone soil moisture at end of node", "Root water stress at EB solve",
                            "Soil evaporation (including ponded water)", "Transpiration",
                            "Lateral inflow (surface run-on, depression filling + subsurface)",
                            "Boundary outflow (runoff leaving the scene; ponding=none: also runoff without a downslope outlet)",
                            "Canopy interception storage at end of node", "Ground elevation",
                            "Ponded water depth at end of node"};
        const char* units[]{"m3/m3", "m3/m3", "m3/m3", "1", "mm", "mm", "mm", "mm", "mm", "m", "mm"};
        for (std::size_t b = 0; b < bands.size(); ++b) {
            auto* band = dataset->GetRasterBand(int(b) + 1);
            band->SetDescription(names[b]);
            band->SetUnitType(units[b]);
            band->SetNoDataValue(noData);
            if (band->RasterIO(GF_Write, 0, 0, nx, nz, bands[b].data(), nx, nz, GDT_Float32, 0, 0) != CE_None)
                throw std::runtime_error("cannot write soil water raster band");
        }
        dataset.reset();
        productWritten = true;
        std::cout << "SOIL_WATER_OUTPUT\t" << path.string() << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "VOXEL_WATER\twarning\tper-column product not written: " << e.what() << std::endl;
    }

    try {
        // 保留原全场单水柱的全部字段（python/stream-growth twin_feedback.py、VoxelRT 光谱快照读取），改为全场平均。
        // 2026-12-15：rainMm / irrigationMm 为冠层上方总量；condensationMm 为全部露水（含叶面接住的部分）；
        //   residualMm 为单柱完整闭合（含截留、侧向流）的平均；storage*Mm 仍为土壤储量。
        nlohmann::json report = {{"kind", "voxel-water-node"}, {"schemaVersion", 1}, {"node", node},
            {"doy", node >= 0 && static_cast<size_t>(node) < scene.meteos.size() ? nlohmann::json(scene.meteos[node].t) : nlohmann::json(nullptr)},
            {"stepSeconds", first.stepSeconds}, {"surfaceMoisture", mean(sum.surface)}, {"rootMoisture", mean(sum.root)},
            {"thetaAtSolve", meanArray(sum.atSolve)}, {"thetaEnd", meanArray(sum.end)}, {"stress", mean(sum.stress)},
            {"rootWeight", first.rootWeight},
            {"rainMm", mean(sum.rain)}, {"irrigationMm", mean(sum.irrigation)}, {"infiltrationMm", mean(sum.infiltration)},
            {"runoffMm", mean(sum.runoff)}, {"deepDrainageMm", mean(sum.drainage)}, {"percolationMm", meanArray(sum.percolation)},
            {"storageBeforeMm", mean(sum.before)}, {"storageAfterMm", mean(sum.after)}, {"uptakeMm", meanArray(sum.uptake)},
            {"evaporationMm", mean(sum.evaporation)}, {"transpirationMm", mean(sum.transpiration)},
            {"condensationMm", mean(sum.condensation)},
            {"evaporationDeficitMm", mean(sum.evaporationDeficit)}, {"transpirationDeficitMm", mean(sum.transpirationDeficit)},
            {"soilResistanceSm", mean(sum.resistance)}, {"conductivityWmK", mean(sum.conductivity)},
            {"heatCapacityJm3K", mean(sum.capacity)}, {"emissivity", mean(sum.emissivity)},
            {"soilTemperatureK", sum.soilArea > 0 ? nlohmann::json(sum.soilT / sum.soilArea) : nlohmann::json(nullptr)},
            {"canopyTemperatureK", sum.leafArea > 0 ? nlohmann::json(sum.canopyT / sum.leafArea) : nlohmann::json(nullptr)},
            {"leafAreaIndex", mean(sum.leafArea)},
            {"grossPhotosynthesis", mean(sum.gross)}, {"bsmUpdated", bsmUpdated || m_spectrumPerColumn}, {"degraded", degraded},
            {"residualMm", residual},
            // 2026-12-15：逐体元水柱的新增字段。
            {"backend", m_backend}, {"source", m_input.source},
            {"aggregation", "per-voxel soil columns, area-weighted (equal-area columns) field mean"},
            {"columnCount", n}, {"leafVoxelCount", m_leafVoxels}, {"reassignedLeafVoxels", m_reassignedLeaves},
            {"surfaceMoistureStats", stats(surfaceSolve)}, {"surfaceMoistureEndStats", stats(surfaceEnd)},
            {"rootMoistureEndStats", stats(rootEnd)}, {"stressStats", stats(stressSolve)},
            {"evaporationMmStats", stats(evaporation)}, {"transpirationMmStats", stats(transpiration)},
            {"balanceResidualMm", balance}, {"maxAbsColumnResidualMm", maxResidual},
            {"degradedColumnCount", degradedColumns}, {"deficitColumnCount", deficitColumns},
            {"rejectedColumnCount", rejectedColumns}, {"invalidColumnCount", invalidColumns},
            {"supplyLimits", "per-voxel (soil evaporation limit, leaf transpiration limit and root stress of its column)"},
            {"bsmSpectrum", m_spectrumNote},
            {"lateralFlow", routing()}, {"canopyInterception", bucket()},
            {"product", productWritten ? nlohmann::json(productName) : nlohmann::json(nullptr)}};
        // 2026-12-15：方法选项与截留、侧向汇流的分项（全场平均 mm）。
        report["lateralFlowMethod"] = options.lateralFlowName();
        report["interceptionMethod"] = options.interceptionName();
        report["soilSpectrumMethod"] = options.soilSpectrumName();
        report["soilSpectrumEffective"] = m_spectrumPerColumn ? "per-column" : "field-mean";
        report["lateralConductivityMmDay"] = m_input.lateralConductivityMmDay();
        report["interceptionPerLai"] = options.interceptionPerLai;
        report["irrigationAboveCanopy"] = options.irrigationAboveCanopy;
        report["interceptionMm"] = mean(sum.intercepted);
        report["throughfallMm"] = mean(sum.throughfall);
        report["interceptionEvaporationMm"] = mean(sum.wetEvaporation);
        report["canopyCondensationMm"] = mean(sum.canopyDew);
        report["canopyStorageBeforeMm"] = mean(sum.canopyBefore);
        report["canopyStorageAfterMm"] = mean(sum.canopyAfter);
        report["pendingRunOnBeforeMm"] = mean(sum.pendingBefore);
        report["pendingRunOnAfterMm"] = mean(sum.pendingAfter);
        report["surfaceRunOnMm"] = mean(sum.runOn);
        report["subsurfaceLateralMm"] = mean(sum.subsurface);
        report["lateralInflowMm"] = mean(sum.runOn + sum.subsurface + sum.pendingAfter + sum.surfaceIn);
        report["lateralOutflowMm"] = mean(sum.routed + sum.subsurface);
        report["boundaryOutflowMm"] = mean(sum.boundary);
        report["lateralInflowMmStats"] = stats(lateralIn);
        report["boundaryOutflowMmStats"] = stats(boundaryOut);
        report["elevationStats"] = stats(elevation);
        report["routing"] = {{"drainingColumns", m_routedColumns}, {"flatColumns", m_flatColumns}, {"outletColumns", m_pitColumns}};
        // 2026-12-15：第三批方法选项（积水、边界、入渗、湿叶）与积水分项（全场平均 mm）。
        report["pondingMethod"] = options.pondingName();
        report["boundaryMethod"] = options.boundaryName();
        report["infiltrationMethod"] = config.infiltrationMethod == InfiltrationMethod::constant ? "constant" : "green-ampt";
        report["wetCanopyMethod"] = options.wetCanopyName();
        report["wetCanopyEffective"] = deardorff() ? "deardorff" : "none";
        report["depressionStorageMm"] = options.depressionStorageMm;
        report["saturatedConductivityMmDay"] = config.greenAmptConductivityMmDay();
        report["wettingFrontSuctionMm"] = config.wettingFrontSuctionMm;
        report["pondBeforeMm"] = mean(sum.pondBefore);
        report["pondAtSolveMm"] = mean(sum.pondAtSolve);
        report["pondAfterMm"] = mean(sum.pondAfter);
        report["pondEvaporationMm"] = mean(sum.pondEvaporation);
        report["pondMmStats"] = stats(pondEnd);
        report["pondedColumnCount"] = std::count_if(pondEnd.begin(), pondEnd.end(), [](double x) { return x > 0.0; });
        report["lakeCount"] = m_lakeCount;
        report["lakeColumnCount"] = m_lakeColumns;
        report["lakeBoundaryOutflowMm"] = mean(m_lakeBoundary);
        report["fillSpillDegraded"] = m_lakeDegraded;
        report["surfaceTransferInMm"] = mean(sum.surfaceIn);
        report["surfaceTransferOutMm"] = mean(sum.surfaceOut);
        report["cumulativeInfiltrationMm"] = mean(sum.cumulative);
        report["fillSpill"] = {{"edgeOutletColumns", m_outletColumns}, {"pitColumns", m_pitColumnsFill}};
        // 2026-12-15：地表漫流与层间下渗（第四批）。overland 只在本节点按 kinematic 求解时有子步与时段序列。
        report["overlandFlowMethod"] = options.overlandFlowName();
        report["overlandFlowEffective"] = m_overland.active ? "kinematic" : (kinematic() ? "instant (degraded)" : "instant");
        report["manningN"] = options.manningN;
        report["percolationMethod"] = config.percolationMethod == PercolationMethod::capped ? "capped" : "campbell";
        report["campbellB"] = config.campbellB;
        report["percolationConductivityMmDay"] =
            config.percolationMethod == PercolationMethod::capped ? config.drainageMmDay : config.saturatedKsMmDay();
        report["overlandDegraded"] = m_overland.degraded;
        if (m_overland.active) {
            report["overland"] = {{"substeps", m_overland.substeps}, {"minStepSeconds", m_overland.minStepSeconds},
                                  {"maxVelocityMs", m_overland.maxVelocityMs}, {"maxCourant", m_overland.maxCourant},
                                  {"boundaryOutflowMm", m_overland.boundaryOutflowMm},
                                  {"binSeconds", m_overland.binSeconds},
                                  {"boundaryOutflowSeriesMm", m_overland.boundaryMm},
                                  {"pondSeriesMm", m_overland.pondMm},
                                  {"infiltrationSeriesMm", m_overland.infiltrationMm}};
        }
        {
            double fwet = 0.0, wetLeaf = 0.0, leafLatent = 0.0;
            std::size_t leafColumns = 0;
            for (std::size_t k = 0; k < n; ++k) if (m_columns[k].leafArea > 0.0) {
                fwet += m_fwet[k]; ++leafColumns;
                wetLeaf += flux[k].wetLeaf; leafLatent += flux[k].transpiration;
            }
            report["wetLeafFractionMean"] = leafColumns ? fwet / double(leafColumns) : 0.0;  // 求解时刻 fwet（有叶的柱平均）
            report["wetLeafLatentMm"] = mean(wetLeaf);           // 能量平衡给出的湿叶蒸发（deardorff）
            report["wetLeafShareOfLeafLatent"] = leafLatent > 0.0 ? wetLeaf / leafLatent : 0.0;
        }
        report["balanceEquation"] = ponding()
            ? "d(soil + canopy interception + pending run-on + ponded water) = rain + irrigation + condensation - "
              "evaporation - pondEvaporation - transpiration - interceptionEvaporation - deepDrainage - boundaryOutflow"
            : "d(soil + canopy interception + pending run-on) = rain + irrigation + condensation - "
              "evaporation - transpiration - interceptionEvaporation - deepDrainage - boundaryOutflow";
        const auto dir = std::filesystem::path(scene.projectDir) / "diagnostics";
        std::filesystem::create_directories(dir);
        std::ofstream out(dir / ("water_node=" + std::to_string(node) + ".json"));
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out << report.dump(2) << '\n';
        out.close();
    } catch (const std::exception& e) {
        std::cerr << "VOXEL_WATER\tdiagnostic failed\t" << e.what() << std::endl;
    }
}

} // namespace histream::voxeleb
