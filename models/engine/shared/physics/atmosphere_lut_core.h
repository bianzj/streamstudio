// ==========================================================================
// 文件：atmosphere_lut_core.h
// 功能：大气查找表（MODTRAN LUT，SMLUT001 二进制或 v1/v2 CSV）的读取、缓存与插值——全引擎唯一实现。
//       三维引擎（atmosphere_lut.h 的 sampleAtmosphereLut）与像元引擎（imaging/pixel_atmosphere.h）都调用这里，
//       不依赖 histream/structs.h 或 glm，ENGINE_BUILD_3D=OFF 时也能编译。
// 2026-12-15 合并：原先 atmosphere_lut.h 与 pixel_atmosphere.h 各有一份解析与插值，已出现漂移
//       （像元版缺 .csv → .bin 回退、缺波长范围保护、CSV 不限幅、表头判断不同）。现只留本文件一份。
// 约定：波长 nm（有效 350–14000 nm，范围外返回“无校正”并由调用方告警）；传感器高度 km；天顶角度；
//       能见度 km；水汽 g cm-2；程辐射 W m-2 sr-1 um-1。
// 轴外处理（2026-12-15）：
//   - 传感器高度低于表的最低格点（内置表为 1 km）：按路径长度线性归向 0 km 处的“无大气”
//     （T → 1、L_path → 0），不再把 120 m 无人机按 1 km 的整层衰减算；
//   - 天顶角超过表的最大格点（内置表为 60°）：按大气质量（1/cosθ，θ ≤ 85°）外推 T = T_max^(m/m_max)，
//     程辐射按 (1 − T) 同比例放大，不再恒等于 60° 的值；
//   - 高度高于表的最高格点（内置表 10 km）：取最高格点（10 km 以上平流层吸收未计，调用方可写说明）。
// ==========================================================================

#ifndef STREAM_ATMOSPHERE_LUT_CORE_H
#define STREAM_ATMOSPHERE_LUT_CORE_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

// 单个波长/几何下的大气校正结果：透过率 T（缺省 1 = 不衰减）与程辐射 L_path（缺省 0）。
struct AtmosphereCorrection
{
    float transmittance{1.0f};
    float pathRadiance{0.0f};
};

// 2026-12-15：大气参数输入范围——全引擎唯一定义。像元引擎（imaging/config.cpp）与三维引擎（io/projectjson.cpp、
// io/fileio_json.cpp、io/fileio.cpp 的 XML 路径、physics/facet_image.cpp）都按这一组值夹逼；JS（server/**）与 Python
// 用同一组值。超出 LUT 轴的值由下面的 bracket 取最近格点。原三维侧为 [0.5, 5] g cm-2 与 [10, 50] km，与像元侧不一致。
namespace atmosphere_range {
inline constexpr double kWaterVaporRange[2] = {0.0, 20.0};   // 水汽柱 g cm-2
inline constexpr double kVisibilityRange[2] = {0.5, 200.0};  // 能见度 km
// 将水汽量限制在查找表支持的坐标范围内。
inline double clampWaterVapor(double value) { return std::clamp(value, kWaterVaporRange[0], kWaterVaporRange[1]); }
// 对能见度限幅，避免超出 LUT 轴范围外推。
inline double clampVisibility(double value) { return std::clamp(value, kVisibilityRange[0], kVisibilityRange[1]); }
} // namespace atmosphere_range

namespace atmosphere_lut_detail {

constexpr float kMinWavelengthNm = 350.0f;
constexpr float kMaxWavelengthNm = 14000.0f;
constexpr const char* kDefaultModel = "midlatitude-summer";
constexpr const char* kDefaultAerosol = "rural";

struct Spectrum
{
    std::vector<float> wavelength;
    std::vector<float> transmittance;
    std::vector<float> pathRadiance;
};

// 整张 LUT：四个插值轴（升序去重）+ 以整数键（物理量 ×1000 取整）索引的光谱表；models / aerosols 供调用方校验名称。
struct Table
{
    bool valid{false};
    std::string openedPath;
    std::vector<float> waterVapor;
    std::vector<float> visibility;
    std::vector<float> altitude;
    std::vector<float> zenith;
    std::set<std::string> models;
    std::set<std::string> aerosols;
    std::map<std::tuple<std::string, std::string, int, int, int, int>, Spectrum> spectra;
};

// 将离散坐标轴排序去重，便于二分查找相邻节点。
inline void uniqueSort(std::vector<float>& values)
{
    std::sort(values.begin(), values.end());
    values.erase(std::unique(values.begin(), values.end()), values.end());
}

// 按波长同步重排光谱各列，保持同一采样点的数据对应。
inline void sortSpectrum(Spectrum& spectrum)
{
    const std::size_t count = std::min(spectrum.wavelength.size(),
        std::min(spectrum.transmittance.size(), spectrum.pathRadiance.size()));
    if (count < 2U) return;
    std::vector<std::size_t> order(count);
    for (std::size_t index = 0; index < count; ++index) order[index] = index;
    std::stable_sort(order.begin(), order.end(), [&spectrum](std::size_t lhs, std::size_t rhs) {
        return spectrum.wavelength[lhs] < spectrum.wavelength[rhs];
    });
    std::vector<float> wavelength(count), transmittance(count), pathRadiance(count);
    for (std::size_t index = 0; index < count; ++index) {
        wavelength[index] = spectrum.wavelength[order[index]];
        transmittance[index] = spectrum.transmittance[order[index]];
        pathRadiance[index] = spectrum.pathRadiance[order[index]];
    }
    spectrum.wavelength.swap(wavelength);
    spectrum.transmittance.swap(transmittance);
    spectrum.pathRadiance.swap(pathRadiance);
}

// 将浮点坐标量化为千分单位的整数查找键。
inline int key(float value) { return static_cast<int>(std::lround(value * 1000.0f)); }

// 读取 SMLUT001（小端 float32 规则网格，tools/convert-atmosphere-lut.mjs 生成）。
// 2026-12-15：分配前校验各维度上限、乘积溢出与文件剩余长度，损坏/截断文件返回 false 而不是巨额分配。
inline bool loadBinary(std::istream& file, Table& table)
{
    std::uint32_t counts[8]{};
    if (!file.read(reinterpret_cast<char*>(counts), sizeof(counts))) return false;
    const std::uint32_t nModels = counts[0], nAerosols = counts[1], nWater = counts[2], nVis = counts[3],
                        nAlt = counts[4], nZen = counts[5], nWave = counts[6], flags = counts[7];
    constexpr std::uint32_t kAxisLimit = 4096;
    if (flags != 0 || !nModels || !nAerosols || !nWater || !nVis || !nAlt || !nZen || !nWave ||
        nModels > 256 || nAerosols > 256 || nWater > kAxisLimit || nVis > kAxisLimit || nAlt > kAxisLimit ||
        nZen > kAxisLimit || nWave > 100000) return false;
    const std::uint64_t totalGrid = std::uint64_t(nModels) * nAerosols * nWater * nVis * nAlt * nZen;
    const std::uint64_t totalSamples = totalGrid * nWave;
    constexpr std::uint64_t kSampleLimit = 512ull * 1024 * 1024;  // 每个数组至多 2 GiB
    if (totalGrid == 0 || totalSamples / nWave != totalGrid || totalSamples > kSampleLimit) return false;

    auto readStrings = [&](std::uint32_t count, std::vector<std::string>& out) -> bool {
        out.resize(count);
        for (std::uint32_t i = 0; i < count; ++i) {
            std::uint16_t len = 0;
            if (!file.read(reinterpret_cast<char*>(&len), sizeof(len))) return false;
            out[i].resize(len);
            if (len > 0 && !file.read(out[i].data(), len)) return false;
        }
        return true;
    };
    std::vector<std::string> models, aerosols;
    if (!readStrings(nModels, models) || !readStrings(nAerosols, aerosols)) return false;

    // 剩余长度必须容得下全部轴与两个样本数组。
    const std::streampos here = file.tellg();
    file.seekg(0, std::ios::end);
    const std::streampos end = file.tellg();
    file.seekg(here);
    if (here < 0 || end < here) return false;
    const std::uint64_t needed = (std::uint64_t(nWater) + nVis + nAlt + nZen + nWave + 2 * totalSamples) * sizeof(float);
    if (std::uint64_t(end - here) < needed) return false;

    std::vector<float> wave(nWave), water(nWater), vis(nVis), alt(nAlt), zen(nZen);
    auto readFloats = [&](std::vector<float>& out) {
        return static_cast<bool>(file.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(float))));
    };
    if (!readFloats(water) || !readFloats(vis) || !readFloats(alt) || !readFloats(zen) || !readFloats(wave)) return false;
    std::vector<float> trans(static_cast<std::size_t>(totalSamples)), pathRad(static_cast<std::size_t>(totalSamples));
    if (!readFloats(trans) || !readFloats(pathRad)) return false;

    std::size_t gridIdx = 0;
    for (const auto& model : models)
        for (const auto& aerosol : aerosols)
            for (float w : water)
                for (float v : vis)
                    for (float a : alt)
                        for (float z : zen) {
                            Spectrum sp;
                            sp.wavelength = wave;
                            const std::size_t base = gridIdx * nWave;
                            sp.transmittance.assign(trans.begin() + static_cast<std::ptrdiff_t>(base),
                                                    trans.begin() + static_cast<std::ptrdiff_t>(base + nWave));
                            sp.pathRadiance.assign(pathRad.begin() + static_cast<std::ptrdiff_t>(base),
                                                   pathRad.begin() + static_cast<std::ptrdiff_t>(base + nWave));
                            sortSpectrum(sp);
                            table.spectra.emplace(std::make_tuple(model, aerosol, key(w), key(v), key(a), key(z)), std::move(sp));
                            ++gridIdx;
                        }
    table.waterVapor = water;
    table.visibility = vis;
    table.altitude = alt;
    table.zenith = zen;
    uniqueSort(table.waterVapor);
    uniqueSort(table.visibility);
    uniqueSort(table.altitude);
    uniqueSort(table.zenith);
    table.models.insert(models.begin(), models.end());
    table.aerosols.insert(aerosols.begin(), aerosols.end());
    table.valid = !table.spectra.empty();
    return table.valid;
}

// .csv（大小写不限）不存在时尝试同目录同名 .bin（旧工程写 simple_modtran_lut.csv，内置表已转为 .bin）。
inline std::string resolveBinaryFallbackPath(const std::string& path)
{
    if (path.size() >= 4) {
        std::string ext = path.substr(path.size() - 4);
        std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (ext == ".csv") return path.substr(0, path.size() - 4) + ".bin";
    }
    return {};
}

// 读取并解析 LUT（自动识别 SMLUT001 或 v1/v2 CSV）。path 为本地代码页窄字符串（与引擎其余文件打开同一约定）。
inline Table load(const std::string& path)
{
    Table table;
    std::string openedPath = path;
    std::ifstream file(openedPath, std::ios::binary);
    if (!file) {
        const std::string fallback = resolveBinaryFallbackPath(path);
        if (!fallback.empty()) {
            file.open(fallback, std::ios::binary);
            if (file) openedPath = fallback;
        }
    }
    if (!file) {
        std::cerr << "WARNING: atmosphere LUT could not be opened: \"" << path
                  << "\"; atmosphere correction will be skipped" << std::endl;
        return table;
    }
    table.openedPath = openedPath;
    char magic[8]{};
    if (file.read(magic, 8) && std::memcmp(magic, "SMLUT001", 8) == 0) {
        if (!loadBinary(file, table)) {
            std::cerr << "WARNING: binary atmosphere LUT is corrupted: \"" << openedPath
                      << "\"; atmosphere correction will be skipped" << std::endl;
            return Table{};
        }
        return table;
    }
    file.clear();
    file.seekg(0, std::ios::beg);
    std::string line;
    bool version2 = false;
    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        if (line.rfind("atmosphere_model", 0) == 0) { version2 = true; continue; }
        if (line.rfind("visibility", 0) == 0) continue;  // v1 列名行
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream row(line);
        std::string model{kDefaultModel}, aerosol{kDefaultAerosol};
        float waterVapor = 2.0f, visibility = 0.0f, altitude = 0.0f, zenith = 0.0f;
        float wavelength = 0.0f, transmittance = 1.0f, pathRadiance = 0.0f;
        if (version2) {
            if (!(row >> model >> aerosol >> waterVapor >> visibility >> altitude >> zenith
                >> wavelength >> transmittance >> pathRadiance)) continue;
        } else if (!(row >> visibility >> altitude >> zenith >> wavelength >> transmittance >> pathRadiance)) continue;
        if (!(wavelength > 0.0f)) continue;
        table.waterVapor.push_back(waterVapor);
        table.visibility.push_back(visibility);
        table.altitude.push_back(altitude);
        table.zenith.push_back(zenith);
        table.models.insert(model);
        table.aerosols.insert(aerosol);
        auto& spectrum = table.spectra[{model, aerosol, key(waterVapor), key(visibility), key(altitude), key(zenith)}];
        spectrum.wavelength.push_back(wavelength);
        spectrum.transmittance.push_back(std::clamp(transmittance, 0.0f, 1.0f));
        spectrum.pathRadiance.push_back(std::max(0.0f, pathRadiance));
    }
    for (auto& entry : table.spectra) sortSpectrum(entry.second);
    uniqueSort(table.waterVapor);
    uniqueSort(table.visibility);
    uniqueSort(table.altitude);
    uniqueSort(table.zenith);
    table.valid = !table.spectra.empty() && !table.waterVapor.empty() && !table.visibility.empty()
        && !table.altitude.empty() && !table.zenith.empty();
    return table;
}

// 按路径缓存（进程内，线程安全；同一路径只解析一次）。
inline const Table& cached(const std::string& path)
{
    static std::mutex cacheMutex;
    static std::map<std::string, Table> cache;
    const std::lock_guard<std::mutex> lock(cacheMutex);
    auto found = cache.find(path);
    if (found == cache.end()) found = cache.emplace(path, load(path)).first;
    return found->second;
}

// 查找包围目标值的轴节点；超出两端时返回同一边界两次。
inline std::pair<float, float> bracket(const std::vector<float>& axis, float value)
{
    if (value <= axis.front()) return {axis.front(), axis.front()};
    if (value >= axis.back()) return {axis.back(), axis.back()};
    const auto upper = std::upper_bound(axis.begin(), axis.end(), value);
    return {*(upper - 1), *upper};
}

// 在相邻波长之间插值，空谱返回默认样本。
inline AtmosphereCorrection spectralSample(const Spectrum& spectrum, float wavelength)
{
    if (spectrum.wavelength.empty()) return {};
    if (wavelength <= spectrum.wavelength.front()) return {spectrum.transmittance.front(), spectrum.pathRadiance.front()};
    if (wavelength >= spectrum.wavelength.back()) return {spectrum.transmittance.back(), spectrum.pathRadiance.back()};
    const auto upper = std::upper_bound(spectrum.wavelength.begin(), spectrum.wavelength.end(), wavelength);
    const std::size_t right = static_cast<std::size_t>(upper - spectrum.wavelength.begin());
    const std::size_t left = right - 1;
    const float span = spectrum.wavelength[right] - spectrum.wavelength[left];
    const float weight = span > 0.0f ? (wavelength - spectrum.wavelength[left]) / span : 0.0f;
    return {
        spectrum.transmittance[left] + (spectrum.transmittance[right] - spectrum.transmittance[left]) * weight,
        spectrum.pathRadiance[left] + (spectrum.pathRadiance[right] - spectrum.pathRadiance[left]) * weight
    };
}

// 计算上端或下端的线性权重，退化区间仅赋权给下端。
inline float axisWeight(float value, float low, float high, bool upper)
{
    if (high <= low) return upper ? 0.0f : 1.0f;
    const float fraction = std::clamp((value - low) / (high - low), 0.0f, 1.0f);
    return upper ? fraction : 1.0f - fraction;
}

// 检查模型和气溶胶名称是否收录在表中，空名称按缺省值处理。
inline bool hasModel(const Table& table, const std::string& model, const std::string& aerosol)
{
    return table.models.count(model.empty() ? kDefaultModel : model) &&
           table.aerosols.count(aerosol.empty() ? kDefaultAerosol : aerosol);
}

// 以纳米为单位判定波长是否在可用光谱范围内。
inline bool wavelengthCovered(float wavelengthNm)
{
    return wavelengthNm >= kMinWavelengthNm && wavelengthNm <= kMaxWavelengthNm;
}

// 四轴（水汽、能见度、高度、天顶角）16 角点多线性插值 + 轴外处理（见文件头）。
// ok=false：表无效、波长超出 350–14000 nm、或 model/aerosol 在表中不存在——此时返回无校正，调用方须告警。
inline AtmosphereCorrection sample(const Table& table, const std::string& modelName, const std::string& aerosolName,
                                   float waterVaporValue, float visibilityValue, float altitudeKm, float zenithDeg,
                                   float wavelengthNm, bool* ok = nullptr)
{
    if (ok) *ok = false;
    if (!table.valid || !wavelengthCovered(wavelengthNm)) return {};
    const std::string model = modelName.empty() ? kDefaultModel : modelName;
    const std::string aerosol = aerosolName.empty() ? kDefaultAerosol : aerosolName;
    const float altitude = std::max(0.0f, altitudeKm);
    const float zenith = std::abs(zenithDeg);
    const auto wB = bracket(table.waterVapor, waterVaporValue);
    const auto vB = bracket(table.visibility, visibilityValue);
    const auto aB = bracket(table.altitude, altitude);
    const auto zB = bracket(table.zenith, zenith);
    AtmosphereCorrection result{0.0f, 0.0f};
    float accumulated = 0.0f;
    for (int iw = 0; iw < 2; ++iw) for (int iv = 0; iv < 2; ++iv)
        for (int ia = 0; ia < 2; ++ia) for (int iz = 0; iz < 2; ++iz) {
        const float w = iw ? wB.second : wB.first;
        const float v = iv ? vB.second : vB.first;
        const float a = ia ? aB.second : aB.first;
        const float z = iz ? zB.second : zB.first;
        const float weight = axisWeight(waterVaporValue, wB.first, wB.second, iw != 0)
            * axisWeight(visibilityValue, vB.first, vB.second, iv != 0)
            * axisWeight(altitude, aB.first, aB.second, ia != 0)
            * axisWeight(zenith, zB.first, zB.second, iz != 0);
        if (weight <= 0.0f) continue;
        const auto found = table.spectra.find({model, aerosol, key(w), key(v), key(a), key(z)});
        if (found == table.spectra.end()) continue;
        const auto s = spectralSample(found->second, wavelengthNm);
        result.transmittance += weight * s.transmittance;
        result.pathRadiance += weight * s.pathRadiance;
        accumulated += weight;
    }
    if (accumulated <= 0.0f) return {};
    result.transmittance = std::clamp(result.transmittance / accumulated, 0.0f, 1.0f);
    result.pathRadiance = std::max(0.0f, result.pathRadiance / accumulated);

    // 天顶角超出表的最大格点：按大气质量外推（θ 上限 85°）。
    const float zMax = table.zenith.back();
    if (zenith > zMax && zMax < 85.0f && result.transmittance > 0.0f && result.transmittance < 1.0f) {
        constexpr float rad = 3.14159265358979323846f / 180.0f;
        const float ratio = std::cos(zMax * rad) / std::cos(std::min(zenith, 85.0f) * rad);
        const float t = std::pow(result.transmittance, ratio);
        result.pathRadiance *= (1.0f - t) / (1.0f - result.transmittance);
        result.transmittance = t;
    }
    // 高度低于表的最低格点：按路径长度线性归向 0 km（无大气）。
    const float aMin = table.altitude.front();
    if (altitude < aMin && aMin > 0.0f) {
        const float f = altitude / aMin;
        result.transmittance = 1.0f - f * (1.0f - result.transmittance);
        result.pathRadiance *= f;
    }
    if (ok) *ok = true;
    return result;
}

} // namespace atmosphere_lut_detail

#endif // STREAM_ATMOSPHERE_LUT_CORE_H
