// VoxelEB 与 VoxelRT 共用的土壤光谱更新：支持背景行更新和按含水量量化、延迟解析的 BSM 变体。

#pragma once

// Native VoxelRT / VoxelEB CPU only. Call between nodes, never while a solver
// is reading the material tables. theta is volumetric water content (m3/m3).
// 2026-12-15：VoxelEB 的 GPU 后端同样调用本文件（主机端改表后重传光谱缓冲）；逐列土壤光谱的变体表
//   SoilSpectrumVariants 也在这里（CPU 与 GPU 同一份变体表、同一 BSM 解析）。
#include "../shared/histream/compo.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>
#include <type_traits>
#include <vector>

namespace histream::water_optics {
namespace detail {

// 报告保留原土壤光谱的原因，返回假通知调用方本次未更新。
inline bool keepSoilSpectrum(const char* reason) noexcept
{
    std::fprintf(stderr, "VOXEL_WATER_OPTICS\tfallback\tkeeping previous soil spectrum: %s\n", reason);
    return false;
}

// 2026-12-08 参数统一：按实际网格绑定收集土壤 BSM，不能拿背景的亮度、湿端或纹理代替其它材料。
// 逐体元模式写私有行，可安全地与非土壤共用原谱；直接更新原行时则严格排除这种共享。
template<class Project, class Scene>
inline std::vector<int> soilBsmRows(const Project* project, const Scene& scene, bool inPlace)
{
    if (!project || !scene.m_meshio || !scene.m_defined) return {};
    std::vector<int> rows;
    std::vector<unsigned char> used(project->spectralxmls.size());
    for (const auto& link : scene.m_meshio->meshLinks) {
        const auto id = std::size_t(link.spectralId);
        if (id >= used.size() || project->spectralxmls[id].type != spectralType::BSM) continue;
        if (link.type != static_cast<int>(Type::SOIL)) {
            if (inPlace) used[id] = 2;
        } else if (!used[id]) {
            used[id] = 1;
            rows.push_back(int(id));
        }
    }
    rows.erase(std::remove_if(rows.begin(), rows.end(), [&](int id) { return used[id] == 2; }), rows.end());
    return rows;
}

// targetRow（2026-12-15）：< 0 时改写背景光谱行本身（全场平均，原行为）；>= 0 时把同一 BSM 在 theta 下的结果写到该行
//   （逐列光谱变体，SoilSpectrumVariants 预留的行）。
template<class Project, class Scene>
inline bool update(const Project* project, Scene& scene, float theta, int sourceRow, long long targetRow = -1) noexcept
{
    try {
        auto& mesh = *scene.m_meshio;
        const auto id = static_cast<std::size_t>(sourceRow);
        const auto& original = project->spectralxmls.at(id);
        if (!std::isfinite(theta) || theta < 0.f || theta > 1.f)
            return keepSoilSpectrum("expected a finite water fraction in [0,1]");

        const auto& sensor = project->sensorxml.waves;
        const auto row = targetRow >= 0 ? static_cast<std::size_t>(targetRow) : id;
        if (sensor.empty() || id >= mesh.spectrals.size() / sensor.size() || row >= mesh.spectrals.size() / sensor.size())
            return keepSoilSpectrum("invalid sensor spectrum layout");
        constexpr bool energy = std::is_same_v<Scene, VoxelebIO>;
        constexpr std::size_t fixedCount = N1 + 1;
        // Resolve a single BSM realization for all bands. Preserve Compo's
        // wavelengths, moisture normalization and thermal wet/dry endpoints.
        std::vector<float> combined;
        if constexpr (energy) {
            if (id >= mesh.fixedSpectrals.size() / fixedCount || row >= mesh.fixedSpectrals.size() / fixedCount)
                return keepSoilSpectrum("invalid energy spectrum layout");
            combined.reserve(sensor.size() + fixedCount);
            combined.insert(combined.end(), sensor.begin(), sensor.end());
            for (int k = 0; k < N1; ++k) combined.push_back(400.f + k);
            combined.push_back(10500.f);
        }
        auto material = original;
        material.bsm.SMC = theta;
        const auto& wavelengths = energy ? combined : sensor;
        const auto resolved = Compo().resolveSpectrals(material, wavelengths, sensor, scene.m_defined->m_fluspectCoeff);
        if (resolved.size() != wavelengths.size()) return keepSoilSpectrum("incomplete BSM spectrum");
        for (const auto& s : resolved)
            if (!(s.reflectance >= 0.f && s.transmittance >= 0.f && s.reflectance + s.transmittance <= 1.00001f))
                return keepSoilSpectrum("invalid BSM optical coefficients");

        // Commit only after both rows have passed all checks. Do not swap or
        // resize any mesh vector: solver references and cached links stay valid.
        std::copy_n(resolved.data(), sensor.size(), mesh.spectrals.data() + row * sensor.size());
        if constexpr (energy)
            std::copy_n(resolved.data() + sensor.size(), fixedCount, mesh.fixedSpectrals.data() + row * fixedCount);
        return true;
    } catch (const std::exception& e) {
        return keepSoilSpectrum(e.what());
    } catch (...) {
        return keepSoilSpectrum("unable to resolve BSM spectrum");
    }
}

template<class Project, class Scene>
inline bool updateAll(const Project* project, Scene& scene, float theta) noexcept
{
    try {
        bool changed = false;
        for (int id : soilBsmRows(project, scene, true)) changed |= update(project, scene, theta, id);
        return changed;
    } catch (const std::exception& e) {
        return keepSoilSpectrum(e.what());
    }
}
} // namespace detail

// True means the optical tables were updated. The caller must also refresh
// derived node values (soil emissivity, broadband absorption, canopy cache).
inline bool updateSoil(const FileIO& input, VoxelrtIO& scene, float theta) noexcept
{
    return detail::updateAll(input.m_pVoxelrtXml.get(), scene, theta);
}

// 使用当前含水量更新能量场景的背景土壤光谱。
inline bool updateSoil(const FileIO& input, VoxelebIO& scene, float theta) noexcept
{
    return detail::updateAll(input.m_pVoxelebXml.get(), scene, theta);
}

// 2026-12-15：逐列土壤光谱的变体表（soilWater.soilSpectrum = "per-column"，VoxelEB 的 CPU 与 GPU 后端共用）。
//   在 spectrals（传感器波段）与 fixedSpectrals（2002 能量波段）末尾各追加 count 行，第 v 行是同一 BSM 在
//   θ = v·step 下的光谱（按需解析，首次用到时才算）。两张表的行号相同（追加前两表行数必须相等），体元用
//   VoxelebIO::voxelSpectralRows（主机）/ VoxelAir.soilSpectrum（GPU，行号 + 1）指向变体行；背景光谱行本身保持
//   配置的 BSM 含水量不变。必须在 GPU 建缓冲、CPU 建辐射缓存之前调用 reserve（追加会改变向量容量）。
class SoilSpectrumVariants {
public:
    // 只有成功预留至少一行变体时才可按含水量查询。
    bool active() const { return m_count > 0; }
    // 提供预留失败的原因，供调用方解释为何沿用背景光谱。
    const std::string& reason() const { return m_reason; }
    // 返回追加区首行的绝对行号，变体索引相对此行计数。
    int firstRow() const { return m_first; }
    // 返回作为变体初始副本来源的背景光谱行。
    int baseRow() const { return m_base; }
    // 返回已预留的变体总数，包括尚未计算的行。
    int count() const { return int(m_state.size()); }
    // 返回相邻变体间的体积含水量间隔。
    double step() const { return m_step; }
    // 仅统计首次解析成功的行，跳过未使用和已失败的行。
    std::size_t resolvedCount() const { return std::size_t(std::count(m_state.begin(), m_state.end(), 1)); }

    // 量化：v = round(θ / step)，夹到 [0, count-1]。
    int variant(double theta) const {
        if (!active() || !std::isfinite(theta)) return -1;
        return std::clamp(int(std::lround(theta / m_step)), 0, m_count - 1);
    }

    // VoxelEB 同时为传感器谱和能量谱预留同号变体行。
    bool reserve(const FileIO& input, VoxelebIO& scene, double saturation, double step) noexcept
    {
        return reserveRows(input.m_pVoxelebXml.get(), scene, saturation, step);
    }
    // 2026-12-15：VoxelRT（三维栅格参数的逐列土壤光谱）：只有传感器波段表 spectrals，没有能量波段表。
    bool reserve(const FileIO& input, VoxelrtIO& scene, double saturation, double step) noexcept
    {
        return reserveRows(input.m_pVoxelrtXml.get(), scene, saturation, step);
    }

    // 变体 v 的行号（首次用到时解析；解析失败返回 -1，调用方用背景光谱行）。changed：本次新解析了一行（GPU 需重传）。
    int row(const FileIO& input, VoxelebIO& scene, int v, bool& changed, int base) noexcept
    {
        return resolveRow(input.m_pVoxelebXml.get(), scene, v, changed, base);
    }
    // VoxelRT 仅解析传感器谱，首次成功时通知调用方刷新设备表。
    int row(const FileIO& input, VoxelrtIO& scene, int v, bool& changed, int base) noexcept
    {
        return resolveRow(input.m_pVoxelrtXml.get(), scene, v, changed, base);
    }

private:
    // 核验背景与光谱表尺寸，再以背景行副本初始化所有量化档位。
    template<class Project, class Scene>
    bool reserveRows(const Project* project, Scene& scene, double saturation, double step) noexcept
    {
        m_count = 0;
        try {
            constexpr bool energy = std::is_same_v<Scene, VoxelebIO>;
            const auto sources = detail::soilBsmRows(project, scene, false);
            if (sources.empty()) { m_reason = "no bound BSM soil spectrum"; return false; }
            auto& mesh = *scene.m_meshio;
            const std::size_t bands = scene.waves.size(), fixedCount = N1 + 1;
            if (bands == 0 || mesh.spectrals.size() % bands ||
                (energy && (mesh.fixedSpectrals.size() % fixedCount ||
                            mesh.spectrals.size() / bands != mesh.fixedSpectrals.size() / fixedCount))) {
                m_reason = "sensor and energy spectrum tables have different row counts"; return false;
            }
            if (!(step > 0.0) || !(saturation > 0.0)) { m_reason = "invalid moisture step or saturation"; return false; }
            const int count = int(std::floor(saturation / step + 0.5)) + 1;
            const std::size_t rows = mesh.spectrals.size() / bands, total = sources.size() * count;
            if (count <= 0 || count > 1001 || rows + total > std::size_t(INT32_MAX)) { m_reason = "too many spectrum variants"; return false; }
            m_offset.assign(rows, -1);
            for (std::size_t i = 0; i < sources.size(); ++i) m_offset.at(sources[i]) = int(i * count);
            m_state.assign(total, 0);
            mesh.spectrals.reserve(mesh.spectrals.size() + total * bands);
            if constexpr (energy) mesh.fixedSpectrals.reserve(mesh.fixedSpectrals.size() + total * fixedCount);
            for (std::size_t base : sources) {
                for (int v = 0; v < count; ++v) {
                    for (std::size_t k = 0; k < bands; ++k) mesh.spectrals.push_back(mesh.spectrals[base * bands + k]);
                    if constexpr (energy)
                        for (std::size_t k = 0; k < fixedCount; ++k) mesh.fixedSpectrals.push_back(mesh.fixedSpectrals[base * fixedCount + k]);
                }
            }
            m_first = int(rows);
            m_base = sources.front();
            m_count = count;
            m_step = step;
            m_reason.clear();
            return true;
        } catch (const std::exception& e) {
            m_reason = e.what();
        } catch (...) {
            m_reason = "unable to reserve soil spectrum variants";
        }
        m_count = 0;
        return false;
    }

    // 每档最多解析一次，成功返回绝对行号，越界或解析失败返回 −1。
    template<class Project, class Scene>
    int resolveRow(const Project* project, Scene& scene, int v, bool& changed, int base) noexcept
    {
        if (!active() || v < 0 || v >= m_count || std::size_t(base) >= m_offset.size() || m_offset[base] < 0) return -1;
        const int index = m_offset[base] + v;
        auto& state = m_state[std::size_t(index)];
        if (state == 0) {
            state = detail::update(project, scene, float(v * m_step), base, m_first + index) ? 1 : 2;
            changed = changed || state == 1;
        }
        return state == 1 ? m_first + index : -1;
    }

    int m_first = -1, m_base = -1, m_count = 0;
    double m_step = 0.01;
    std::vector<int> m_offset; // 每个已绑定 BSM 源行独立占用 m_count 档，非 BSM 为 -1。
    std::vector<unsigned char> m_state;
    std::string m_reason = "not reserved";
};

// 2026-12-15：三维栅格参数（surface_raster.h）的逐列土壤光谱：按逐体元含水量（< 0 = 该体元不改）给背景 BSM 光谱的
//   土壤体元指定变体行（与 soilWater per-column 同一变体表、同一量化）。rows 输出逐体元行号（-1 = 网格光谱）；
//   返回是否新解析了变体行（GPU 需重传光谱表）。VoxelRT 与 VoxelEB、GPU 与原生 CPU 共用。
template<class Scene>
inline bool assignSoilRows(SoilSpectrumVariants& variants, const FileIO& input, Scene& scene,
                           const std::vector<float>& moisture, std::vector<int>& rows) noexcept
{
    bool changed = false;
    try {
        const auto& links = scene.m_voxelio->voxellinks;
        const auto& instances = scene.m_instanceio->instanceLinks;
        const auto& meshes = scene.m_meshio->meshLinks;
        rows.assign(links.size(), -1);
        if (!variants.active()) return false;
        for (std::size_t i = 0; i < links.size() && i < moisture.size(); ++i) {
            if (!(moisture[i] >= 0.0f) || links[i].instanceId < 0 || std::size_t(links[i].instanceId) >= instances.size()) continue;
            const auto mesh = instances[std::size_t(links[i].instanceId)].meshId;
            if (mesh >= meshes.size() || meshes[mesh].type != static_cast<int>(Type::SOIL)) continue;
            rows[i] = variants.row(input, scene, variants.variant(moisture[i]), changed, meshes[mesh].spectralId);
        }
    } catch (...) {
        rows.clear();
    }
    return changed;
}

} // namespace histream::water_optics
