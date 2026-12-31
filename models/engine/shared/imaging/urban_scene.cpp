// ==========================================================================
// 文件：urban_scene.cpp
// 功能：城市参数解析、8 组分与 4 组分温度的映射、城市热红外辐亮度合成（声明与约定见 urban_scene.h、urban_spec.h）。
// ==========================================================================

#include "urban_scene.h"
#include "physics/brightness.h"
#include "../physics/unified_exchange.h"  // kIndoorConvection = 7.69（indoorHeatTransferCoefficient 缺省）

#include <cpl_json.h>

#include <algorithm>
#include <cmath>
#include <string>

namespace stream {
namespace {

// 从城市配置读取数值并处理缺省输入。
bool readNumber(const CPLJSONObject& object, const char* key, double& value, std::string& problem)
{
    const auto item = object[key];
    if (!item.IsValid() || item.GetType() == CPLJSONObject::Type::Null) return true;
    const auto type = item.GetType();
    if (type != CPLJSONObject::Type::Integer && type != CPLJSONObject::Type::Long && type != CPLJSONObject::Type::Double) {
        problem = std::string(key) + " 不是数";
        return false;
    }
    value = item.ToDouble(value);
    if (!std::isfinite(value)) { problem = std::string(key) + " 不是有限值"; return false; }
    return true;
}

// 读取按组分或波段排列的城市参数序列。
bool readList(const CPLJSONObject& object, const char* key, std::vector<double>& values, std::string& problem)
{
    const auto item = object[key];
    if (!item.IsValid() || item.GetType() == CPLJSONObject::Type::Null) return true;
    std::vector<double> parsed;
    if (item.GetType() == CPLJSONObject::Type::Array) {
        const auto list = item.ToArray();
        for (int index = 0; index < list.Size(); ++index) parsed.push_back(list[index].ToDouble(std::nan("")));
    } else {
        parsed.push_back(item.ToDouble(std::nan("")));
    }
    if (parsed.empty()) { problem = std::string(key) + " 为空"; return false; }
    for (const double value : parsed)
        if (!(value >= 0.0 && value <= 1.0)) { problem = std::string(key) + " 须在 0–1 之间"; return false; }
    values = std::move(parsed);
    return true;
}

}  // namespace

// 将工程中的城市字段整理成建筑几何和辐射参数。
bool parseUrbanSpec(const CPLJSONObject& object, UrbanSpec& spec, std::string& problem)
{
    UrbanSpec parsed;
    auto& b = parsed.building;
    const struct { const char* key; double* value; } numbers[] = {
        {"length", &b.length}, {"width", &b.width}, {"height", &b.height}, {"density", &b.density}, {"azimuth", &b.azimuth},
        {"roofEmissivity", &parsed.roofEmissivity}, {"wallEmissivity", &parsed.wallEmissivity},
        {"streetEmissivity", &parsed.streetEmissivity}, {"roofConductivity", &parsed.roofConductivity},
        {"wallConductivity", &parsed.wallConductivity}, {"roofCapacity", &parsed.roofCapacity},
        {"wallCapacity", &parsed.wallCapacity}, {"roofThickness", &parsed.roofThickness},
        {"wallThickness", &parsed.wallThickness}, {"indoorTemperature", &parsed.indoorTemperature},
        // 2026-12-09 方法选项（决定 #14）：先读旧键 indoorConvection（别名），再读新键 indoorHeatTransferCoefficient，两者都写时新键为准。
        {"indoorConvection", &parsed.indoorHeatTransferCoefficient},
        {"indoorHeatTransferCoefficient", &parsed.indoorHeatTransferCoefficient}};
    for (const auto& item : numbers)
        if (!readNumber(object, item.key, *item.value, problem)) return false;
    for (const auto& [key, list] : {std::pair<const char*, std::vector<double>*>{"roofReflectance", &parsed.roofReflectance},
                                    {"wallReflectance", &parsed.wallReflectance},
                                    {"streetReflectance", &parsed.streetReflectance}})
        if (!readList(object, key, *list, problem)) return false;
    if (!(b.length > 0.0 && b.width > 0.0 && b.height >= 0.0 && b.density >= 0.0)) {
        problem = "建筑长、宽须为正，高、密度不能为负";
        return false;
    }
    if (!(b.footprint() < 1.0)) {
        problem = "屋顶覆盖 density × length × width 须小于 1";
        return false;
    }
    for (const double e : {parsed.roofEmissivity, parsed.wallEmissivity})
        if (!(e > 0.0 && e <= 1.0)) { problem = "屋顶、墙面发射率须在 (0, 1]"; return false; }
    if (parsed.streetEmissivity >= 0.0 && !(parsed.streetEmissivity > 0.0 && parsed.streetEmissivity <= 1.0)) {
        problem = "街道发射率须在 (0, 1]";
        return false;
    }
    for (const double v : {parsed.roofConductivity, parsed.wallConductivity, parsed.roofCapacity, parsed.wallCapacity,
                           parsed.roofThickness, parsed.wallThickness})
        if (!(v > 0.0)) { problem = "屋顶、墙面的导热率、热容、厚度须为正"; return false; }
    if (!(parsed.indoorTemperature > 200.0 && parsed.indoorTemperature < 350.0)) { problem = "室内温度须在 200–350 K"; return false; }
    // 2026-12-08 公式统一（规范 §1.18）：室内 Robin 边界 h_in；不可用（非正 / 非有限 / 过大）时回退 7.69，不使整个城市参数失效。
    if (!(parsed.indoorHeatTransferCoefficient > 0.0 && parsed.indoorHeatTransferCoefficient <= 1000.0))
        parsed.indoorHeatTransferCoefficient = stream::unified::kIndoorConvection;
    b.azimuth = std::fmod(std::fmod(b.azimuth, 360.0) + 360.0, 360.0);
    parsed.enabled = true;
    spec = parsed;
    return true;
}

// 按城市八组分索引返回输出使用的名称。
const char* urbanComponentName(int band)
{
    static const char* names[kUrbanComponents] = {"roof sunlit (K)", "roof shaded (K)", "wall sunlit (K)", "wall shaded (K)",
                                                  "street sunlit (K)", "street shaded (K)", "leaf sunlit (K)", "leaf shaded (K)"};
    return band >= 0 && band < kUrbanComponents ? names[band] : "";
}

// 把四组分温度展开成城市观测核要求的八组分顺序。
std::array<double, kUrbanComponents> urbanFromFour(const std::array<double, 4>& four)
{
    const double leafSun = std::isfinite(four[2]) ? four[2] : four[0];
    const double leafShade = std::isfinite(four[3]) ? four[3] : four[1];
    return {leafSun, leafShade, leafSun, leafShade, four[0], four[1], four[2], four[3]};
}

// 将城市温度映射回公共的叶片和土壤四组分顺序。
std::array<double, 4> fourFromUrban(const std::array<double, kUrbanComponents>& u, bool hasLeaves)
{
    if (hasLeaves) return {u[4], u[5], u[6], u[7]};
    return {u[4], u[5], 0.5 * (u[0] + u[2]), 0.5 * (u[1] + u[3])};
}

// 按八组分方向权重合成城市像元的热辐亮度和温度。
bool urbanThermalPixel(const std::array<double, 8>& weights, const std::array<double, kUrbanComponents>& temperatures,
                       const std::vector<double>& wavelengths, double skyTemperature, std::vector<double>& brightness,
                       std::vector<double>& surface)
{
    brightness.assign(wavelengths.size(), std::nan(""));
    surface.assign(wavelengths.size(), std::nan(""));
    double emissivity = 0.0;
    for (int band = 0; band < kUrbanComponents; ++band) {
        const double w = weights[urbanWeightIndex[band]];
        if (!std::isfinite(w)) return false;
        if (w > 0.0 && !(std::isfinite(temperatures[band]) && temperatures[band] > 0.0)) return false;
        emissivity += std::max(w, 0.0);
    }
    if (!(emissivity > 0.0)) return false;
    const double reflectivity = std::clamp(1.0 - emissivity, 0.0, 1.0);
    for (size_t b = 0; b < wavelengths.size(); ++b) {
        double radiance = 0.0;
        for (int band = 0; band < kUrbanComponents; ++band) {
            const double w = weights[urbanWeightIndex[band]];
            if (w > 0.0) radiance += w * planck(temperatures[band], wavelengths[b]);
        }
        if (!(radiance > 0.0)) return false;
        const double sky = std::isfinite(skyTemperature) && skyTemperature > 0.0 ? planck(skyTemperature, wavelengths[b]) : 0.0;
        brightness[b] = inversePlanck(radiance + reflectivity * sky, wavelengths[b]);
        surface[b] = inversePlanck(radiance / std::clamp(emissivity, 1e-6, 1.0), wavelengths[b]);
    }
    return true;
}

}  // namespace stream
