// ==========================================================================
// 文件：surface_raster.cpp
// 功能：体元引擎逐列参数（土壤含水量、冠层结构、叶片光学和组分温度）的共用实现，约定见 surface_raster.h。
// ==========================================================================

#include <nlohmann/json.hpp>  // JSON 头需在 structs.h 定义 N1/N2 宏之前

#include "surface_raster.h"

#include "../histream/structs.h"
#include "../histream/structs_cg.h"
#include "../../voxeleb/voxel_ground_height.h"

#include <cpl_conv.h>
#include <gdal_priv.h>
#include <ogr_spatialref.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>

namespace histream::surface_raster {
namespace {

using Json = nlohmann::json;
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

// 2026-12-15：一个键：数字 = 常数，字符串 = 文件，对象 = {source, value, file, band, times, resample}。
Field parseField(const Json& root, const char* key, std::vector<std::string>& warnings)
{
    Field field;
    field.key = key;
    if (!root.is_object() || !root.contains(key) || root[key].is_null()) return field;
    const Json& item = root[key];
    if (item.is_number()) {
        field.value = item.get<double>();
        field.present = std::isfinite(field.value);
        return field;
    }
    if (item.is_string()) {
        field.file = item.get<std::string>();
        field.present = field.fromFile = !field.file.empty();
        return field;
    }
    if (!item.is_object()) {
        warnings.push_back(std::string(key) + " 须为对象 {source, value, file, band}，已忽略");
        return field;
    }
    if (item.contains("file") && item["file"].is_string()) field.file = item["file"].get<std::string>();
    if (item.contains("value") && item["value"].is_number()) field.value = item["value"].get<double>();
    else if (item.contains("value") && !item["value"].is_null())
        warnings.push_back(std::string(key) + ".value 须为数值，已忽略");
    if (item.contains("band")) {
        if (item["band"].is_number_integer() && item["band"].get<int>() >= 1) field.band = item["band"].get<int>();
        else warnings.push_back(std::string(key) + ".band 须为 ≥ 1 的整数，按 1 读取");
    }
    if (item.contains("times") && !item["times"].is_null()) {
        bool ok = item["times"].is_array() && !item["times"].empty();
        if (ok) for (const auto& t : item["times"]) {
            if (!t.is_number() || !std::isfinite(t.get<double>())) { ok = false; break; }
            if (!field.times.empty() && !(t.get<double>() > field.times.back())) { ok = false; break; }
            field.times.push_back(t.get<double>());
        }
        if (!ok) {
            field.times.clear();
            warnings.push_back(std::string(key) + ".times 须为递增的年积日数组（与气象节点 t 同一格式），已忽略时间维");
        }
    }
    if (item.contains("resample")) {
        const auto mode = item["resample"].is_string() ? item["resample"].get<std::string>() : std::string();
        if (mode == "nearest") field.bilinear = false;
        else if (mode != "bilinear") warnings.push_back(std::string(key) + ".resample 须为 bilinear 或 nearest，按 bilinear");
    }
    std::string source = item.contains("source") && item["source"].is_string() ? item["source"].get<std::string>() : "";
    if (source.empty()) source = !field.file.empty() ? "raster" : "constant";
    if (source == "raster" || source == "file") {
        field.fromFile = !field.file.empty();
        if (!field.fromFile) {
            if (std::isfinite(field.value)) {
                warnings.push_back(std::string(key) + "：source = raster 但没有 file，改用 value 常数");
            } else {
                warnings.push_back(std::string(key) + "：source = raster 但没有 file，已忽略");
                return field;
            }
        }
    } else if (source == "constant") {
        field.fromFile = false;
        if (!std::isfinite(field.value)) {
            if (!field.file.empty()) warnings.push_back(std::string(key) + "：source = constant 但 value 不是有限数值，已忽略");
            return field;
        }
    } else {
        warnings.push_back(std::string(key) + ".source = \"" + source + "\" 不是 constant / raster，已忽略");
        return field;
    }
    field.present = field.fromFile || std::isfinite(field.value);
    return field;
}

struct Transform {
    double gt[6]{0, 1, 0, 0, 0, 1};
    bool valid{false};
    std::string projection;
};

// 读取 GDAL 仿射变换并标记是否具有可用的空间参考。
Transform transformOf(GDALDataset& dataset)
{
    Transform t;
    t.valid = dataset.GetGeoTransform(t.gt) == CE_None;
    // GDAL 对无地理参考的文件返回失败；单位变换（0,1,0,0,0,1）同样视为无地理参考。
    if (t.valid && t.gt[0] == 0 && t.gt[1] == 1 && t.gt[2] == 0 && t.gt[3] == 0 && t.gt[4] == 0 && t.gt[5] == 1) t.valid = false;
    if (const char* wkt = dataset.GetProjectionRef(); wkt && *wkt) t.projection = wkt;
    return t;
}

// 读一个波段为 float（行优先）：nodata、非有限值 → NaN；声明了 scale/offset 时在 nodata 判定之后应用。
bool readBand(GDALDataset& dataset, int band, std::vector<float>& values)
{
    const int width = dataset.GetRasterXSize(), height = dataset.GetRasterYSize();
    auto* raster = dataset.GetRasterBand(band);
    if (!raster) return false;
    values.assign(std::size_t(width) * height, kNaN);
    if (raster->RasterIO(GF_Read, 0, 0, width, height, values.data(), width, height, GDT_Float32, 0, 0) != CE_None) return false;
    int hasNoData = 0;
    const double noData = raster->GetNoDataValue(&hasNoData);
    int hasScale = 0, hasOffset = 0;
    const double scale = raster->GetScale(&hasScale), offset = raster->GetOffset(&hasOffset);
    for (auto& v : values) {
        if (!std::isfinite(v) || (hasNoData && v == float(noData))) { v = kNaN; continue; }
        if (hasScale || hasOffset) v = float(v * (hasScale ? scale : 1.0) + (hasOffset ? offset : 0.0));
    }
    return true;
}

// 双线性（像元中心在 i+0.5）或最近邻取值；越出栅格返回 NaN；邻点有 NaN 时按剩余权重归一。
float sample(const std::vector<float>& values, int width, int height, double pc, double pr, bool bilinear)
{
    if (!(pc >= 0.0 && pr >= 0.0 && pc <= width && pr <= height)) return kNaN;
    if (!bilinear) {
        const int c = std::clamp(int(std::floor(pc)), 0, width - 1), r = std::clamp(int(std::floor(pr)), 0, height - 1);
        return values[std::size_t(r) * width + c];
    }
    const double fx = std::clamp(pc - 0.5, 0.0, double(width - 1)), fy = std::clamp(pr - 0.5, 0.0, double(height - 1));
    const int c0 = int(std::floor(fx)), r0 = int(std::floor(fy));
    const int c1 = std::min(c0 + 1, width - 1), r1 = std::min(r0 + 1, height - 1);
    const double ax = fx - c0, ay = fy - r0;
    double sum = 0.0, weight = 0.0;
    const auto add = [&](int c, int r, double w) {
        const float v = values[std::size_t(r) * width + c];
        if (w > 0.0 && std::isfinite(v)) { sum += w * v; weight += w; }
    };
    add(c0, r0, (1 - ax) * (1 - ay));
    add(c1, r0, ax * (1 - ay));
    add(c0, r1, (1 - ax) * ay);
    add(c1, r1, ax * ay);
    return weight > 1e-12 ? float(sum / weight) : kNaN;
}

struct Stats { std::size_t count{}; double minimum{}, mean{}, maximum{}; };
// 统计有效列的数量、极值和均值。
Stats statsOf(const std::vector<float>& values)
{
    Stats s;
    double sum = 0.0;
    s.minimum = std::numeric_limits<double>::infinity();
    s.maximum = -s.minimum;
    for (const float v : values) if (std::isfinite(v)) {
        ++s.count; sum += v;
        s.minimum = std::min<double>(s.minimum, v);
        s.maximum = std::max<double>(s.maximum, v);
    }
    if (s.count) s.mean = sum / double(s.count);
    else s.minimum = s.maximum = 0.0;
    return s;
}

// 将列统计转成 JSON；没有有效列时不写数值统计。
Json statsJson(const std::vector<float>& values)
{
    const auto s = statsOf(values);
    Json out{{"validColumns", s.count}};
    if (s.count) { out["min"] = s.minimum; out["mean"] = s.mean; out["max"] = s.maximum; }
    return out;
}

// 导出字段来源等元数据，区分未配置与已配置字段。
Json fieldJson(const Field& field, const ColumnRaster& raster)
{
    Json out{{"present", field.present}};
    if (!field.present) return out;
    out["source"] = field.fromFile ? "raster" : "constant";
    if (field.fromFile) { out["file"] = field.file; out["band"] = field.band; out["resample"] = field.bilinear ? "bilinear" : "nearest"; }
    else out["value"] = field.value;
    if (!field.times.empty()) out["times"] = field.times;
    out["loaded"] = raster.valid();
    out["layers"] = raster.layers.size();
    if (raster.valid()) out["firstLayer"] = statsJson(raster.layers.front());
    return out;
}

// 2026-12-16：逐列叶片参数的六个键（顺序同 kLeafKeys）。
std::array<Field*, kLeafParameterCount> leafFields(Settings& s)
{
    return {&s.cab, &s.car, &s.anth, &s.cw, &s.cdm, &s.leafN};
}
// 按叶片参数的固定通道顺序提供只读字段视图。
std::array<const Field*, kLeafParameterCount> leafFields(const Settings& s)
{
    return {&s.cab, &s.car, &s.anth, &s.cw, &s.cdm, &s.leafN};
}

// 2026-12-16：组分温度的四个子键（soilSunlit, soilShaded, leafSunlit, leafShaded）与有效范围（K）。
constexpr double kTemperatureMinimum = 150.0, kTemperatureMaximum = 400.0;
// 按日照土、阴影土、日照叶、阴影叶顺序提供温度字段。
std::array<Field*, 4> temperatureFields(Settings& s)
{
    return {&s.soilSunlit, &s.soilShaded, &s.leafSunlit, &s.leafShaded};
}
// 沿用四组分顺序访问温度字段，不重排通道。
std::array<const Field*, 4> temperatureFields(const Settings& s)
{
    return {&s.soilSunlit, &s.soilShaded, &s.leafSunlit, &s.leafShaded};
}

// 2026-12-16：正则化不完全 Beta 函数 I_x(a, b)（lai.profile = beta 的 CDF；Lentz 连分式，Numerical Recipes betacf）。
// 2026-12-17：unconverged（可空）：到 kMaxIterations 仍未达到 kEpsilon 时加 1（结果仍用最后一次近似，调用方 warning 计数）。
double betaContinuedFraction(double a, double b, double x, std::size_t* unconverged = nullptr)
{
    constexpr int kMaxIterations = 300;
    constexpr double kEpsilon = 1e-15, kTiny = 1e-300;
    const double qab = a + b, qap = a + 1.0, qam = a - 1.0;
    double c = 1.0, d = 1.0 - qab * x / qap;
    if (std::fabs(d) < kTiny) d = kTiny;
    d = 1.0 / d;
    double h = d;
    for (int m = 1; m <= kMaxIterations; ++m) {
        const int m2 = 2 * m;
        double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d; if (std::fabs(d) < kTiny) d = kTiny;
        c = 1.0 + aa / c; if (std::fabs(c) < kTiny) c = kTiny;
        d = 1.0 / d;
        h *= d * c;
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d; if (std::fabs(d) < kTiny) d = kTiny;
        c = 1.0 + aa / c; if (std::fabs(c) < kTiny) c = kTiny;
        d = 1.0 / d;
        const double delta = d * c;
        h *= delta;
        if (std::fabs(delta - 1.0) < kEpsilon) return h;
    }
    if (unconverged) ++*unconverged;
    return h;
}
// 求 Beta 分布累积概率，在单位区间两端直接返回边界值。
double betaCdf(double x, double a, double b, std::size_t* unconverged = nullptr)
{
    if (!(x > 0.0)) return 0.0;
    if (!(x < 1.0)) return 1.0;
    const double front = std::exp(std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b) + a * std::log(x) + b * std::log1p(-x));
    if (x < (a + 1.0) / (a + b + 2.0)) return front * betaContinuedFraction(a, b, x, unconverged) / a;
    return 1.0 - front * betaContinuedFraction(b, a, 1.0 - x, unconverged) / b;
}

} // namespace

// 解析逐列参数配置，空输入保留默认设置并收集解析告警。
Settings parseSettings(const std::string& json, std::vector<std::string>& warnings)
{
    Settings settings;
    if (json.empty()) return settings;
    Json root;
    try {
        root = Json::parse(json);
    } catch (const std::exception& e) {
        warnings.push_back(std::string("三维栅格参数无法解析：") + e.what());
        return settings;
    }
    settings.soilMoisture = parseField(root, "soilMoisture", warnings);
    settings.lai = parseField(root, "lai", warnings);
    // 2026-12-16：lai.profile（uniform 缺省 | scale | beta）与 beta 的 profileA / profileB（> 0，缺省 2、2）。
    if (root.is_object() && root.contains("lai") && root["lai"].is_object()) {
        const Json& item = root["lai"];
        if (item.contains("profile") && !item["profile"].is_null()) {
            const auto profile = item["profile"].is_string() ? item["profile"].get<std::string>() : std::string();
            if (profile == "uniform") settings.laiProfile = 0;
            else if (profile == "scale") settings.laiProfile = 1;
            else if (profile == "beta") settings.laiProfile = 2;
            else warnings.push_back("lai.profile 须为 uniform / scale / beta，按 uniform");
        }
        for (auto [name, target] : {std::pair{"profileA", &settings.profileA}, std::pair{"profileB", &settings.profileB}}) {
            if (!item.contains(name) || item[name].is_null()) continue;
            const double value = item[name].is_number() ? item[name].get<double>() : std::numeric_limits<double>::quiet_NaN();
            if (value > 0.0 && std::isfinite(value)) *target = value;
            else warnings.push_back(std::string("lai.") + name + " 须为正数，按 2");
        }
        if (settings.laiProfile != 2 && (item.contains("profileA") || item.contains("profileB")))
            warnings.push_back("lai.profileA / profileB 只在 profile = beta 时使用");
    }
    settings.vegetationHeight = parseField(root, "vegetationHeight", warnings);
    settings.vegetationBase = parseField(root, "vegetationBase", warnings);
    settings.lad = parseField(root, "ladFile", warnings);
    // 2026-12-16：逐列叶片 PROSPECT-D 参数（键名同 PixelEB surface.*；car / anth 另认 cca / cant 别名）。
    settings.cab = parseField(root, "cab", warnings);
    settings.car = parseField(root, "car", warnings);
    if (!settings.car.present) settings.car = parseField(root, "cca", warnings);
    settings.anth = parseField(root, "anth", warnings);
    if (!settings.anth.present) settings.anth = parseField(root, "cant", warnings);
    settings.cw = parseField(root, "cw", warnings);
    settings.cdm = parseField(root, "cdm", warnings);
    settings.leafN = parseField(root, "leafN", warnings);
    // 2026-12-16：逐列组分温度（嵌套对象 componentTemperatures.{soilSunlit, soilShaded, leafSunlit, leafShaded}）。
    if (root.is_object() && root.contains("componentTemperatures") && !root["componentTemperatures"].is_null()) {
        const Json& group = root["componentTemperatures"];
        if (!group.is_object()) {
            warnings.push_back("componentTemperatures 须为对象 {soilSunlit, soilShaded, leafSunlit, leafShaded}，已忽略");
        } else {
            for (auto [field, name] : {std::pair{&settings.soilSunlit, "soilSunlit"}, std::pair{&settings.soilShaded, "soilShaded"},
                                       std::pair{&settings.leafSunlit, "leafSunlit"}, std::pair{&settings.leafShaded, "leafShaded"}}) {
                *field = parseField(group, name, warnings);
                field->key = std::string("componentTemperatures.") + name;
            }
            for (auto it = group.begin(); it != group.end(); ++it)
                if (it.key() != "soilSunlit" && it.key() != "soilShaded" && it.key() != "leafSunlit" && it.key() != "leafShaded")
                    warnings.push_back("componentTemperatures." + it.key() + " 不是 soilSunlit / soilShaded / leafSunlit / leafShaded，已忽略");
        }
    }
    // 2026-12-15：冠层高度 / 底高单独给出而没有 LAI 时不起作用。
    if (!settings.vegetation() && (settings.vegetationHeight.present || settings.vegetationBase.present))
        warnings.push_back("vegetationHeight / vegetationBase 需要与 lai 一起给出，已忽略");
    return settings;
}

// 根据水平尺寸和间距建立 X/Z 列网格，负尺寸按零处理。
ColumnGrid columnGrid(const Background& background, int nx, int nz, float spacing)
{
    ColumnGrid grid;
    grid.nx = std::max(nx, 0);
    grid.nz = std::max(nz, 0);
    grid.spacing = spacing > 0.0f && std::isfinite(spacing) ? double(spacing) : 1.0;
    grid.sceneX = background.sceneSize.x;
    grid.sceneY = background.sceneSize.y;
    if (background.isDEM && !background.DEMFile.empty()) grid.demFile = background.DEMFile;
    return grid;
}

// 将常量或栅格输入采样到列网格，缺省字段不分配数据层。
ColumnRaster loadField(const Field& field, const ColumnGrid& grid, const std::string& label, double minimum, double maximum,
                       std::vector<std::string>& warnings)
{
    ColumnRaster out;
    const std::size_t n = grid.size();
    if (!field.present || n == 0) return out;
    if (!field.fromFile) {
        if (!(field.value >= minimum && field.value <= maximum)) {
            std::ostringstream text;
            text << label << " 常数 " << field.value << " 超出有效范围 [" << minimum << ", " << maximum << "]，回落到原值";
            warnings.push_back(text.str());
            return out;
        }
        out.layers.assign(1, std::vector<float>(n, float(field.value)));
        return out;
    }
    GDALAllRegister();
    std::unique_ptr<GDALDataset> dataset;
    if (std::filesystem::is_regular_file(std::filesystem::u8path(field.file)))
        dataset.reset(static_cast<GDALDataset*>(GDALOpenEx(field.file.c_str(), GDAL_OF_RASTER | GDAL_OF_READONLY, nullptr, nullptr, nullptr)));
    if (!dataset) {
        warnings.push_back(label + " 栅格无法读取（文件不存在或不是 GDAL 可识别的栅格）：" + field.file + "，回落到原值");
        return out;
    }
    const int width = dataset->GetRasterXSize(), height = dataset->GetRasterYSize(), bands = dataset->GetRasterCount();
    if (width <= 0 || height <= 0 || bands <= 0) {
        warnings.push_back(label + " 栅格为空：" + field.file + "，回落到原值");
        return out;
    }
    if (field.band > bands) {
        warnings.push_back(label + " 没有第 " + std::to_string(field.band) + " 波段（共 " + std::to_string(bands) + " 个），回落到原值");
        return out;
    }
    std::vector<double> times = field.times;
    int count = 1;
    if (!times.empty()) {
        if (field.band + int(times.size()) - 1 > bands) {
            warnings.push_back(label + " 的 times 有 " + std::to_string(times.size()) + " 个时刻，但从第 " + std::to_string(field.band) +
                               " 波段起只有 " + std::to_string(bands - field.band + 1) + " 个波段：只用第 " +
                               std::to_string(field.band) + " 波段，不做时间插值");
            times.clear();
        } else {
            count = int(times.size());
        }
    }
    // 映射方式（见头文件 A / B）。
    const Transform source = transformOf(*dataset);
    Transform dem;
    int demWidth = 0, demHeight = 0;
    if (source.valid && !grid.demFile.empty()) {
        std::unique_ptr<GDALDataset> demSet(static_cast<GDALDataset*>(
            GDALOpenEx(grid.demFile.c_str(), GDAL_OF_RASTER | GDAL_OF_READONLY, nullptr, nullptr, nullptr)));
        if (demSet) { dem = transformOf(*demSet); demWidth = demSet->GetRasterXSize(); demHeight = demSet->GetRasterYSize(); }
    }
    const bool geographic = source.valid && dem.valid && demWidth >= 2 && demHeight >= 2;
    std::vector<double> pc(n, -1.0), pr(n, -1.0);
    bool sameSize = width == grid.nx && height == grid.nz;
    if (geographic) {
        double inverse[6];
        if (!GDALInvGeoTransform(const_cast<double*>(source.gt), inverse)) {
            warnings.push_back(label + " 的地理变换不可逆，回落到原值");
            return out;
        }
        std::unique_ptr<OGRCoordinateTransformation, decltype(&OGRCoordinateTransformation::DestroyCT)> convert(nullptr,
            &OGRCoordinateTransformation::DestroyCT);
        if (!source.projection.empty() && !dem.projection.empty()) {
            OGRSpatialReference from, to;
            if (from.SetFromUserInput(dem.projection.c_str()) == OGRERR_NONE && to.SetFromUserInput(source.projection.c_str()) == OGRERR_NONE) {
                from.SetAxisMappingStrategy(OAMS_TRADITIONAL_GIS_ORDER);
                to.SetAxisMappingStrategy(OAMS_TRADITIONAL_GIS_ORDER);
                if (!from.IsSame(&to)) {
                    convert.reset(OGRCreateCoordinateTransformation(&from, &to));
                    if (!convert) warnings.push_back(label + " 与 DEM 的坐标系无法转换，按同一坐标系处理");
                }
            }
        }
        for (int z = 0; z < grid.nz; ++z) for (int x = 0; x < grid.nx; ++x) {
            // 与 scene.cpp demHeightAboveMinimum 同一摆放：场景 x → DEM 行（翻转），场景 z → DEM 列，整幅 DEM 拉伸到场景。
            const double sx = (x + 0.5) * grid.spacing, sz = (z + 0.5) * grid.spacing;
            const double u = std::clamp(sz / std::max(1.0, grid.sceneY), 0.0, 1.0) * (demWidth - 1);
            const double v = (1.0 - std::clamp(sx / std::max(1.0, grid.sceneX), 0.0, 1.0)) * (demHeight - 1);
            double mx = dem.gt[0] + (u + 0.5) * dem.gt[1] + (v + 0.5) * dem.gt[2];
            double my = dem.gt[3] + (u + 0.5) * dem.gt[4] + (v + 0.5) * dem.gt[5];
            if (convert && !convert->Transform(1, &mx, &my)) continue;
            const auto k = grid.column(x, z);
            pc[k] = inverse[0] + inverse[1] * mx + inverse[2] * my;
            pr[k] = inverse[3] + inverse[4] * mx + inverse[5] * my;
        }
    } else {
        if (source.valid && !grid.demFile.empty())
            warnings.push_back(label + "：DEM 没有地理参考，栅格按整幅覆盖场景处理（俯视北上）");
        if (!sameSize) {
            std::ostringstream text;
            text << label << " 栅格 " << width << " × " << height << " 与地面列网格 " << grid.nx << " × " << grid.nz
                 << " 尺寸不同且无法按地理参考对齐：整幅按比例最近邻对应到场景（俯视北上）";
            warnings.push_back(text.str());
        }
        for (int z = 0; z < grid.nz; ++z) for (int x = 0; x < grid.nx; ++x) {
            const auto k = grid.column(x, z);
            // 影像列 ↔ x（东），影像第 0 行 ↔ 最大 z（北）。
            pc[k] = (x + 0.5) * double(width) / grid.nx;
            pr[k] = (grid.nz - 1 - z + 0.5) * double(height) / grid.nz;
        }
    }
    std::size_t outside = 0, outOfRange = 0;
    std::vector<float> values;
    for (int layer = 0; layer < count; ++layer) {
        if (!readBand(*dataset, field.band + layer, values)) {
            warnings.push_back(label + " 第 " + std::to_string(field.band + layer) + " 波段读取失败，回落到原值");
            out.layers.clear();
            return out;
        }
        for (auto& v : values)
            if (std::isfinite(v) && !(v >= minimum && v <= maximum)) { v = kNaN; ++outOfRange; }
        std::vector<float> columns(n, kNaN);
        for (std::size_t k = 0; k < n; ++k) {
            columns[k] = sample(values, width, height, pc[k], pr[k], geographic ? field.bilinear : false);
            if (layer == 0 && !(pc[k] >= 0.0 && pr[k] >= 0.0 && pc[k] <= width && pr[k] <= height)) ++outside;
        }
        out.layers.push_back(std::move(columns));
    }
    if (outside) warnings.push_back(label + "：" + std::to_string(outside) + " 个地面列落在栅格范围之外，回落到原值");
    if (outOfRange) {
        std::ostringstream text;
        text << label << "：" << outOfRange << " 个像元超出有效范围 [" << minimum << ", " << maximum << "]，按 nodata 回落";
        warnings.push_back(text.str());
    }
    out.times = count > 1 ? times : std::vector<double>{};
    const auto s = statsOf(out.layers.front());
    if (s.count < n)
        warnings.push_back(label + "：" + std::to_string(n - s.count) + " / " + std::to_string(n) + " 个地面列为 nodata，回落到原值");
    return out;
}

// 按列和时刻取得栅格值；不可用或越界时返回调用方给定的备用值。
float columnValue(const ColumnRaster& raster, std::size_t column, double time, float fallback)
{
    if (!raster.valid() || column >= raster.layers.front().size()) return fallback;
    const auto& layers = raster.layers;
    if (layers.size() == 1 || raster.times.size() != layers.size() || !std::isfinite(time)) {
        const float v = layers.front()[column];
        return std::isfinite(v) ? v : fallback;
    }
    const auto& t = raster.times;
    std::size_t upper = std::size_t(std::upper_bound(t.begin(), t.end(), time) - t.begin());
    if (upper == 0) upper = 1;
    if (upper >= t.size()) upper = t.size() - 1;
    const std::size_t lower = upper - 1;
    const float a = layers[lower][column], b = layers[upper][column];
    const double w = std::clamp((time - t[lower]) / (t[upper] - t[lower]), 0.0, 1.0);
    if (std::isfinite(a) && std::isfinite(b)) return float(a + (b - a) * w);
    // 一侧 nodata：取有效的一侧；两侧都无效回落。
    if (std::isfinite(a)) return a;
    if (std::isfinite(b)) return b;
    return fallback;
}

// 保存告警并同步输出带模块标记的诊断信息。
void SceneRasters::warn(const std::string& text)
{
    m_warnings.push_back(text);
    std::cerr << "SURFACE_RASTER\twarning\t" << text << std::endl;
}

// 解析配置并装配逐列参数场，收集字段载入时的告警。
std::shared_ptr<SceneRasters> SceneRasters::create(const std::string& json, const Background& background, int nx, int nz,
                                                   float spacing, const std::string& engine)
{
    std::vector<std::string> warnings;
    auto settings = parseSettings(json, warnings);
    // 旧 XML 背景的 LAD 栅格（background.isLad / ladfile）走同一兼容入口。
    if (!settings.lad.present && background.isLad && !background.ladfile.empty()) {
        settings.lad.key = "ladFile";
        settings.lad.file = background.ladfile;
        settings.lad.present = settings.lad.fromFile = true;
    }
    // 2026-12-16：逐列叶片参数只 VoxelRT 使用；其它体元引擎（VoxelEB）warning 后忽略（其余键照常，结果不受影响）。
    if (settings.leaf() && engine != "VoxelRT") {
        warnings.push_back(engine + " 暂不支持逐列叶片参数（cab / car / anth / cw / cdm / leafN），已忽略");
        for (auto* field : leafFields(settings)) *field = Field{};
    }
    // 2026-12-16：组分温度只 VoxelRT 使用（VoxelEB 的温度来自能量平衡）。
    if (settings.temperature() && engine != "VoxelRT") {
        warnings.push_back(engine + " 不支持逐列组分温度（componentTemperatures，温度来自能量平衡），已忽略");
        for (auto* field : temperatureFields(settings)) *field = Field{};
    }
    if (!settings.any()) {
        for (const auto& w : warnings) std::cerr << "SURFACE_RASTER\twarning\t" << w << std::endl;
        return nullptr;
    }
    auto rasters = std::make_shared<SceneRasters>();
    rasters->m_settings = settings;
    rasters->m_engine = engine;
    rasters->m_grid = columnGrid(background, nx, nz, spacing);
    auto& grid = rasters->m_grid;
    if (settings.soil())
        rasters->m_soil = loadField(settings.soilMoisture, grid, "soilMoisture", 0.0, 1.0, warnings);
    if (settings.lai.present) {
        rasters->m_lai = loadField(settings.lai, grid, "lai", 0.0, 20.0, warnings);
        rasters->m_height = loadField(settings.vegetationHeight, grid, "vegetationHeight", 0.0, 1000.0, warnings);
        rasters->m_base = loadField(settings.vegetationBase, grid, "vegetationBase", 0.0, 1000.0, warnings);
        if (settings.lad.present) warnings.push_back("同时给了 lai 与 ladFile：按 lai 计算，ladFile 未使用");
        if (rasters->m_lai.timeVarying() || rasters->m_height.timeVarying() || rasters->m_base.timeVarying())
            warnings.push_back("LAI / 冠层高度的时间维只取运行起始节点（体元几何在一次运行中不变）");
    } else if (settings.lad.present) {
        rasters->m_lad = loadField(settings.lad, grid, "ladFile", 0.0, 100.0, warnings);
    }
    {
        const auto fields = leafFields(settings);
        bool timeVarying = false;
        for (int p = 0; p < kLeafParameterCount; ++p) {
            if (!fields[p]->present) continue;
            rasters->m_leaf[p] = loadField(*fields[p], grid, kLeafKeys[p], kLeafMinimum[p], kLeafMaximum[p], warnings);
            timeVarying = timeVarying || rasters->m_leaf[p].timeVarying();
        }
        if (timeVarying) warnings.push_back("逐列叶片参数的时间维只取第一层（VoxelRT 没有气象时间）");
    }
    {
        const auto fields = temperatureFields(settings);
        bool timeVarying = false;
        for (std::size_t c = 0; c < fields.size(); ++c) {
            if (!fields[c]->present) continue;
            rasters->m_temperature[c] = loadField(*fields[c], grid, fields[c]->key, kTemperatureMinimum, kTemperatureMaximum, warnings);
            timeVarying = timeVarying || rasters->m_temperature[c].timeVarying();
        }
        if (timeVarying) warnings.push_back("组分温度的时间维只取第一层（VoxelRT 没有气象时间）");
        if (settings.temperature())
            for (std::size_t c = 0; c < fields.size(); ++c)
                if (!fields[c]->present)
                    warnings.push_back(fields[c]->key.empty() ? std::string("componentTemperatures 有子键未给出，该组分用材质温度")
                                                              : fields[c]->key + " 未给出，该组分用材质温度");
    }
    if (rasters->m_soil.valid()) {
        float maximum = 0.0f;
        for (const auto& layer : rasters->m_soil.layers) for (const float v : layer) if (std::isfinite(v)) maximum = std::max(maximum, v);
        rasters->m_soilMaximum = maximum;
    }
    for (const auto& w : warnings) rasters->warn(w);
    const auto describe = [&](const Field& field, const ColumnRaster& raster) {
        if (!field.present) return;
        const auto s = raster.valid() ? statsOf(raster.layers.front()) : Stats{};
        std::cout << "SURFACE_RASTER\t" << field.key << "\tengine=" << engine << "\tsource=" << (field.fromFile ? "raster" : "constant")
                  << (field.fromFile ? "\tfile=" + field.file : "") << "\tlayers=" << raster.layers.size()
                  << "\tvalidColumns=" << s.count << '/' << grid.size();
        if (s.count) std::cout << "\tmin=" << s.minimum << "\tmean=" << s.mean << "\tmax=" << s.maximum;
        std::cout << (raster.valid() ? "" : "\tunused(fallback)") << std::endl;
    };
    describe(settings.soilMoisture, rasters->m_soil);
    describe(settings.lai, rasters->m_lai);
    describe(settings.vegetationHeight, rasters->m_height);
    describe(settings.vegetationBase, rasters->m_base);
    if (!settings.lai.present) describe(settings.lad, rasters->m_lad);
    {
        const auto fields = leafFields(settings);
        for (int p = 0; p < kLeafParameterCount; ++p) describe(*fields[p], rasters->m_leaf[p]);
    }
    {
        const auto fields = temperatureFields(settings);
        for (std::size_t c = 0; c < fields.size(); ++c) describe(*fields[c], rasters->m_temperature[c]);
    }
    return rasters;
}

// 判断四个温度通道是否至少有一个已载入。
bool SceneRasters::temperature() const
{
    for (const auto& raster : m_temperature) if (raster.valid()) return true;
    return false;
}

// 为每个体元生成日照与阴影温度对，缺失项用负值标记。
std::vector<float> SceneRasters::componentTemperatures(double time, const std::vector<VoxelLink>& links,
                                                       const std::vector<InstanceLink>& instances,
                                                       const std::vector<MeshLink>& meshes, const std::vector<Canopy>& canopies)
{
    std::vector<float> out(links.size() * 2, -1.0f);
    m_temperatureSoilVoxels = m_temperatureLeafVoxels = 0;
    m_temperatureRecorded = true;
    if (!temperature()) return out;
    std::size_t soilCandidates = 0, leafCandidates = 0;
    for (std::size_t i = 0; i < links.size(); ++i) {
        const auto& v = links[i];
        if (v.instanceId < 0 || std::size_t(v.instanceId) >= instances.size()) continue;
        if (!m_grid.inside(v.voxelId.x, v.voxelId.z)) continue;
        const auto meshId = instances[std::size_t(v.instanceId)].meshId;
        if (std::size_t(meshId) >= meshes.size()) continue;
        const auto& mesh = meshes[meshId];
        int first = -1;  // m_temperature 下标：土壤 0/1，叶片 2/3
        if (meshId == 0) {
            if (mesh.type == int(Type::SOIL)) { first = 0; ++soilCandidates; }
        } else if (v.isValid && v.hexId < 0 && mesh.type == int(Type::VEGETATION) && mesh.canopyId >= 0 &&
                   std::size_t(mesh.canopyId) < canopies.size() && canopies[std::size_t(mesh.canopyId)].structureType == 0) {
            first = 2;
            ++leafCandidates;
        }
        if (first < 0) continue;
        const auto column = m_grid.column(v.voxelId.x, v.voxelId.z);
        const float sunlit = columnValue(m_temperature[first], column, time, -1.0f);
        const float shaded = columnValue(m_temperature[first + 1], column, time, -1.0f);
        out[2 * i] = sunlit > 0.0f ? sunlit : -1.0f;
        out[2 * i + 1] = shaded > 0.0f ? shaded : -1.0f;
        if (sunlit > 0.0f || shaded > 0.0f) ++(first == 0 ? m_temperatureSoilVoxels : m_temperatureLeafVoxels);
    }
    if ((m_temperature[0].valid() || m_temperature[1].valid()) && soilCandidates == 0)
        warn("soilSunlit / soilShaded 未使用：背景不是土壤（Type Soil）");
    if ((m_temperature[2].valid() || m_temperature[3].valid()) && leafCandidates == 0)
        warn("leafSunlit / leafShaded 未使用：场景中没有湍流植被体元（需要类型 Vegetation、冠层 structureType = canopy 的对象）");
    std::cout << "SURFACE_RASTER\tcomponentTemperature\tengine=" << m_engine << "\tsoilVoxels=" << m_temperatureSoilVoxels << '/'
              << soilCandidates << "\tleafVoxels=" << m_temperatureLeafVoxels << '/' << leafCandidates << std::endl;
    return out;
}

// 检测数组中是否存在至少一个有限样本。
bool LeafColumn::any() const
{
    for (const float v : values) if (std::isfinite(v)) return true;
    return false;
}

// 判断是否有可用的叶片光学栅格。
bool SceneRasters::leaf() const
{
    for (const auto& raster : m_leaf) if (raster.valid()) return true;
    return false;
}

// 按约定的通道顺序提取单列叶片参数。
LeafColumn SceneRasters::leafColumn(std::size_t column, double time) const
{
    LeafColumn out;
    for (int p = 0; p < kLeafParameterCount; ++p) out.values[p] = columnValue(m_leaf[p], column, time, kNaN);
    return out;
}

// 记录叶片参数实际应用的体元数及变体统计。
void SceneRasters::recordLeaf(std::size_t voxels, std::size_t variantVoxels, std::size_t variants, std::size_t fallbackVoxels)
{
    m_leafRecorded = true;
    m_leafVoxels = voxels;
    m_leafVariantVoxels = variantVoxels;
    m_leafVariants = variants;
    m_leafFallbackVoxels = fallbackVoxels;
}

// 将逐列植被参数分配到垂直体元，并保留输入与应用结果供核查。
void SceneRasters::applyVegetation(double time, float stepHeight, std::vector<VoxelLink>& links,
                                   const std::vector<InstanceLink>& instances, const std::vector<MeshLink>& meshes,
                                   const std::vector<Canopy>& canopies)
{
    const std::size_t n = m_grid.size();
    m_laiInput.assign(n, kNaN);
    m_laiApplied.assign(n, kNaN);
    m_heightUsed.assign(n, kNaN);
    m_baseUsed.assign(n, kNaN);
    m_vegetationVoxels = m_emptyVoxels = m_laiColumns = m_missingColumns = m_shortColumns = 0;
    m_hexVoxelsSkipped = m_scaledColumns = m_scaleFallbackColumns = 0;
    m_betaUnconverged = m_hexOnlyColumns = 0;
    const int profile = m_lai.valid() ? m_settings.laiProfile : 0;
    if (profile != 0) {
        m_laiOriginal.assign(n, kNaN);
        m_centroidBefore.assign(n, kNaN);
        m_centroidAfter.assign(n, kNaN);
    }
    if (!vegetation() || n == 0) return;
    const double step = stepHeight > 0.0f && std::isfinite(stepHeight) ? double(stepHeight) : m_grid.spacing;
    const auto meshOf = [&](const VoxelLink& v) -> const MeshLink* {
        if (v.instanceId < 0 || std::size_t(v.instanceId) >= instances.size()) return nullptr;
        const auto id = instances[std::size_t(v.instanceId)].meshId;
        return std::size_t(id) < meshes.size() ? &meshes[id] : nullptr;
    };
    // 地面高度：背景网格（meshId 0）体元顶面，与逐体元水柱、地形经验场同一函数 voxelGroundHeightM。
    std::vector<double> ground(n, 0.0);
    std::vector<unsigned char> hasGround(n, 0);
    std::vector<std::vector<std::size_t>> columnVoxels(n);
    std::vector<unsigned char> hexColumn(n, 0);  // 2026-12-17：本列有被跳过的 HEX 植被体元
    for (std::size_t i = 0; i < links.size(); ++i) {
        const auto& v = links[i];
        if (!m_grid.inside(v.voxelId.x, v.voxelId.z)) continue;
        const auto k = m_grid.column(v.voxelId.x, v.voxelId.z);
        if (v.instanceId >= 0 && std::size_t(v.instanceId) < instances.size() && instances[std::size_t(v.instanceId)].meshId == 0) {
            const double top = double(histream::voxeleb::voxelGroundHeightM(v.voxelId.y, float(step)));
            ground[k] = hasGround[k] ? std::max(ground[k], top) : top;
            hasGround[k] = 1;
            continue;
        }
        const auto* mesh = v.isValid ? meshOf(v) : nullptr;
        if (!mesh || mesh->type != int(Type::VEGETATION)) continue;
        if (mesh->canopyId < 0 || std::size_t(mesh->canopyId) >= canopies.size() || canopies[std::size_t(mesh->canopyId)].structureType != 0)
            continue;
        if (v.hexId >= 0) { ++m_hexVoxelsSkipped; hexColumn[k] = 1; continue; }  // 2026-12-16：HEX 体元的密度来自 voxelHexs，不改
        columnVoxels[k].push_back(i);
        ++m_vegetationVoxels;
    }
    // 2026-12-17：HEX 告警不分 profile（uniform 同样跳过 HEX 体元）。
    if (m_hexVoxelsSkipped)
        warn(std::to_string(m_hexVoxelsSkipped) + " 个 HEX 植被体元（heterogeneousVoxel）的叶密度来自 HEX 参数，" +
             (m_lai.valid() ? "LAI 栅格" : "ladFile 栅格") + "不改变它们");
    if (m_vegetationVoxels == 0) {
        warn(std::string(m_lai.valid() ? "LAI" : "ladFile") +
             " 栅格未使用：场景中没有可承载 LAD 的湍流植被体元（需要类型 Vegetation、冠层 structureType = canopy 的对象，"
             "例如覆盖全场的草地层）");
        return;
    }
    for (std::size_t k = 0; k < n; ++k) {
        auto& voxels = columnVoxels[k];
        if (m_lad.valid() && !m_lai.valid()) {
            // 兼容入口：逐列 LAD，整列同一密度。
            const float lad = columnValue(m_lad, k, time, kNaN);
            if (!std::isfinite(lad) || voxels.empty()) continue;
            double applied = 0.0;
            for (const auto i : voxels) {
                links[i].leafDensity = lad > 0.0f ? lad : -1.0f;
                applied += std::max(lad, 0.0f) * step;
                if (!(lad > 0.0f)) ++m_emptyVoxels;
            }
            m_laiApplied[k] = float(applied);
            continue;
        }
        const float lai = columnValue(m_lai, k, time, kNaN);
        m_laiInput[k] = lai;
        if (!std::isfinite(lai)) continue;
        if (voxels.empty()) {
            // 2026-12-17：只有 HEX 植被体元的列不算“没有植被”（已在上面的 HEX 告警中计数）。
            if (hexColumn[k]) { if (lai > 0.0f) ++m_hexOnlyColumns; }
            else if (lai > 0.0f) ++m_missingColumns;
            continue;
        }
        // 2026-12-16：非 uniform 时记录本列原有的叶面积（体元已有密度，resolvedLeafDensity）与 LAD 重心高度（地面以上）。
        const auto resolvedOf = [&](std::size_t i) {
            const auto* mesh = meshOf(links[i]);
            return double(resolvedLeafDensity(links[i].leafDensity, canopies[std::size_t(mesh->canopyId)].density));
        };
        const auto centroidOf = [&](const auto& densityOf) {
            double sum = 0.0, moment = 0.0;
            for (const auto i : voxels) {
                const double d = densityOf(i);
                sum += d;
                moment += d * (links[i].voxelId.y * step - ground[k] + 0.5 * step);
            }
            return sum > 0.0 ? moment / sum : std::numeric_limits<double>::quiet_NaN();
        };
        double original = 0.0;
        if (profile != 0) {
            for (const auto i : voxels) original += resolvedOf(i) * step;
            m_laiOriginal[k] = float(original);
            m_centroidBefore[k] = float(centroidOf(resolvedOf));
        }
        if (profile == 1) {
            // scale：保留列内已有分布，整列乘 factor（原列 LAI 为 0 时退回 uniform）。
            if (original > 0.0) {
                const double factor = double(lai) / original;
                double applied = 0.0;
                for (const auto i : voxels) {
                    const double density = resolvedOf(i) * factor;
                    if (density > 0.0) { links[i].leafDensity = float(density); applied += density * step; }
                    else { links[i].leafDensity = -1.0f; ++m_emptyVoxels; }
                }
                m_laiApplied[k] = float(applied);
                m_centroidAfter[k] = float(centroidOf([&](std::size_t i) { return double(std::max(links[i].leafDensity, 0.0f)); }));
                ++m_laiColumns;
                ++m_scaledColumns;
                continue;
            }
            ++m_scaleFallbackColumns;
        }
        // 本列植被体元的高度范围（地面以上）：冠层高度 / 底高未给或无效时的回落值。
        double spanBottom = std::numeric_limits<double>::infinity(), spanTop = -spanBottom;
        for (const auto i : voxels) {
            const double bottom = links[i].voxelId.y * step - ground[k];
            spanBottom = std::min(spanBottom, bottom);
            spanTop = std::max(spanTop, bottom + step);
        }
        double base = columnValue(m_base, k, time, kNaN);
        double top = columnValue(m_height, k, time, kNaN);
        const bool hasTop = std::isfinite(top), hasBase = std::isfinite(base);
        if (!hasTop) top = spanTop;
        if (!hasBase) base = hasTop ? 0.0 : std::max(0.0, spanBottom);  // 冠层高度也没给时取植被体元的实际范围
        if (!(top > base)) { top = spanTop; base = std::max(0.0, spanBottom); }
        if (!(top > base)) continue;
        m_heightUsed[k] = float(top);
        m_baseUsed[k] = float(base);
        // 列内 LAD = LAI / (height − base)；体元按与 [base, height] 的重叠比例取值。
        const double lad = double(lai) / (top - base);
        double applied = 0.0;
        for (const auto i : voxels) {
            const double bottom = links[i].voxelId.y * step - ground[k];
            const double overlap = std::max(0.0, std::min(bottom + step, top) - std::max(bottom, base));
            double density = lad * overlap / step;
            if (profile == 2 && overlap > 0.0) {
                // 2026-12-16：beta —— 体元权重 = Beta CDF 在相对高度 [t0, t1] 上之差，列内权重和 = 1（体元覆盖 [base, top] 时）。
                const double t0 = (std::max(bottom, base) - base) / (top - base), t1 = (std::min(bottom + step, top) - base) / (top - base);
                density = double(lai) * (betaCdf(t1, m_settings.profileA, m_settings.profileB, &m_betaUnconverged) -
                                         betaCdf(t0, m_settings.profileA, m_settings.profileB, &m_betaUnconverged)) / step;
            }
            if (density > 0.0) { links[i].leafDensity = float(density); applied += density * step; }
            else { links[i].leafDensity = -1.0f; ++m_emptyVoxels; }
        }
        m_laiApplied[k] = float(applied);
        if (profile != 0)
            m_centroidAfter[k] = float(centroidOf([&](std::size_t i) { return double(std::max(links[i].leafDensity, 0.0f)); }));
        ++m_laiColumns;
        if (applied < 0.99 * lai - 1e-6) ++m_shortColumns;
    }
    if (m_missingColumns)
        warn(std::to_string(m_missingColumns) + " 个地面列 LAI > 0 但没有植被体元，这些列的 LAI 未使用");
    if (m_hexOnlyColumns)
        warn(std::to_string(m_hexOnlyColumns) + " 个地面列 LAI > 0 但只有 HEX 植被体元，这些列的 LAI 未使用");
    if (m_betaUnconverged)
        warn(std::to_string(m_betaUnconverged) + " 次 Beta CDF 连分式在 300 次迭代内未收敛（profileA / profileB 过大？），"
             "这些体元的权重用最后一次近似值，可能不精确");
    if (m_shortColumns)
        warn(std::to_string(m_shortColumns) + " 个地面列的植被体元没有覆盖 [vegetationBase, vegetationHeight]，实际列 LAI 小于输入"
             "（见 surface_rasters.tif 的 LAI applied 波段）");
    std::cout << "SURFACE_RASTER\tvegetation\tengine=" << m_engine << "\tvoxels=" << m_vegetationVoxels << "\temptyVoxels=" << m_emptyVoxels
              << "\tcolumns=" << m_laiColumns << "\tmissingColumns=" << m_missingColumns << "\tshortColumns=" << m_shortColumns << std::endl;
    if (profile != 0) {
        if (m_scaleFallbackColumns)
            warn(std::to_string(m_scaleFallbackColumns) + " 个地面列原有叶面积为 0，lai.profile = scale 退回 uniform");
        if (profile == 1 && (m_height.valid() || m_base.valid()))
            warn("lai.profile = scale 保留体元已有的垂直分布，vegetationHeight / vegetationBase 只在退回 uniform 的列使用");
        std::cout << "SURFACE_RASTER\tlaiProfile\t" << (profile == 1 ? "scale" : "beta") << "\ta=" << m_settings.profileA
                  << "\tb=" << m_settings.profileB << "\tscaledColumns=" << m_scaledColumns << "\tscaleFallbackColumns="
                  << m_scaleFallbackColumns << "\thexVoxelsSkipped=" << m_hexVoxelsSkipped << std::endl;
    }
}

// 逐体元生成土壤含水量覆盖值；无覆盖时保留负值标记。
std::vector<float> SceneRasters::soilMoisture(double time, const std::vector<VoxelLink>& links,
                                              const std::vector<InstanceLink>& instances, const std::vector<MeshLink>& meshes,
                                              const std::vector<SoilSet>* soils) const
{
    std::vector<float> out(links.size(), -1.0f);
    if (!soil()) return out;
    float saturation = 1.0f;
    if (soils && !meshes.empty() && meshes[0].bioId >= 0 && std::size_t(meshes[0].bioId) < soils->size()) {
        const float value = (*soils)[std::size_t(meshes[0].bioId)].SatWater;
        // 2026-12-08 参数统一：0.05 是 BSM 的短波响应下界，不得抬高土壤的实际饱和上限。
        saturation = std::clamp(value, 0.0f, 1.0f);
    }
    for (std::size_t i = 0; i < links.size(); ++i) {
        const auto& v = links[i];
        if (v.instanceId < 0 || std::size_t(v.instanceId) >= instances.size()) continue;
        const auto meshId = instances[std::size_t(v.instanceId)].meshId;
        if (meshId != 0 || meshes.empty() || meshes[0].type != int(Type::SOIL)) continue;
        if (!m_grid.inside(v.voxelId.x, v.voxelId.z)) continue;
        const float value = columnValue(m_soil, m_grid.column(v.voxelId.x, v.voxelId.z), time, -1.0f);
        out[i] = value >= 0.0f ? std::min(value, saturation) : -1.0f;
    }
    return out;
}

// 导出栅格应用结果；未指定目录或网格为空时跳过。
void SceneRasters::writeProducts(const std::string& outputDir, double time, const std::vector<float>* voxelSoil, float fallbackSoil,
                                 const std::vector<VoxelLink>& links, const std::vector<InstanceLink>& instances,
                                 const std::vector<MeshLink>& meshes, const std::string& backend) const
{
    const std::size_t n = m_grid.size();
    if (outputDir.empty() || n == 0) return;
    std::vector<std::pair<std::string, std::vector<float>>> layers;
    std::vector<const char*> units;
    if (soil()) {
        std::vector<float> input(n, kNaN), applied(n, kNaN);
        for (std::size_t k = 0; k < n; ++k) input[k] = columnValue(m_soil, k, time, kNaN);
        std::vector<int> topY(n, std::numeric_limits<int>::min());
        for (std::size_t i = 0; i < links.size(); ++i) {
            const auto& v = links[i];
            if (v.instanceId < 0 || std::size_t(v.instanceId) >= instances.size() || instances[std::size_t(v.instanceId)].meshId != 0) continue;
            if (meshes.empty() || meshes[0].type != int(Type::SOIL) || !m_grid.inside(v.voxelId.x, v.voxelId.z)) continue;
            const auto k = m_grid.column(v.voxelId.x, v.voxelId.z);
            if (v.voxelId.y < topY[k]) continue;
            topY[k] = v.voxelId.y;
            const float value = voxelSoil && i < voxelSoil->size() ? (*voxelSoil)[i] : -1.0f;
            applied[k] = value >= 0.0f ? value : fallbackSoil;
        }
        layers.emplace_back("Soil moisture input [m3/m3] (raster after resampling; NaN = nodata)", std::move(input));
        units.push_back("m3/m3");
        layers.emplace_back("Soil moisture applied to the ground voxel [m3/m3] (fallback where nodata)", std::move(applied));
        units.push_back("m3/m3");
    }
    if (vegetation()) {
        layers.emplace_back("LAI input (NaN = nodata)", m_laiInput);
        units.push_back("m2/m2");
        layers.emplace_back("LAI applied (sum of voxel LAD x layer thickness)", m_laiApplied);
        units.push_back("m2/m2");
        layers.emplace_back("Vegetation height used (above ground)", m_heightUsed);
        units.push_back("m");
        layers.emplace_back("Vegetation base used (above ground)", m_baseUsed);
        units.push_back("m");
        // 2026-12-16：lai.profile 非 uniform 时加原有列 LAI 与 LAD 重心高度（前 / 后）。
        if (!m_laiOriginal.empty()) {
            layers.emplace_back("LAI before the raster (existing voxel leaf density)", m_laiOriginal);
            units.push_back("m2/m2");
            layers.emplace_back("LAD centroid height before (above ground)", m_centroidBefore);
            units.push_back("m");
            layers.emplace_back("LAD centroid height after (above ground)", m_centroidAfter);
            units.push_back("m");
        }
    }
    // 2026-12-16：逐列叶片参数（输入，NaN 列用网格光谱）。
    static constexpr const char* leafUnits[kLeafParameterCount] = {"ug/cm2", "ug/cm2", "ug/cm2", "cm", "g/cm2", "1"};
    for (int p = 0; p < kLeafParameterCount; ++p) {
        if (!m_leaf[p].valid()) continue;
        std::vector<float> input(n, kNaN);
        for (std::size_t k = 0; k < n; ++k) input[k] = columnValue(m_leaf[p], k, time, kNaN);
        layers.emplace_back(std::string("Leaf ") + kLeafKeys[p] + " input (NaN = nodata, grid spectrum parameter used)", std::move(input));
        units.push_back(leafUnits[p]);
    }
    // 2026-12-16：组分温度（输入，NaN 列用材质 thermals）。
    {
        const auto fields = temperatureFields(m_settings);
        for (std::size_t c = 0; c < fields.size(); ++c) {
            if (!m_temperature[c].valid()) continue;
            std::vector<float> input(n, kNaN);
            for (std::size_t k = 0; k < n; ++k) input[k] = columnValue(m_temperature[c], k, time, kNaN);
            layers.emplace_back(fields[c]->key + " input (NaN = nodata, material temperature used)", std::move(input));
            units.push_back("K");
        }
    }
    const auto directory = std::filesystem::u8path(outputDir);
    Json report{{"kind", "voxel-surface-rasters"}, {"schemaVersion", 1}, {"engine", m_engine}, {"backend", backend},
                {"time", std::isfinite(time) ? Json(time) : Json(nullptr)},
                {"columns", {{"nx", m_grid.nx}, {"nz", m_grid.nz}, {"spacingM", m_grid.spacing},
                             {"orientation", "north-up: image column = x, image row 0 = largest z"}}},
                {"soilMoisture", fieldJson(m_settings.soilMoisture, m_soil)}, {"lai", fieldJson(m_settings.lai, m_lai)},
                {"vegetationHeight", fieldJson(m_settings.vegetationHeight, m_height)},
                {"vegetationBase", fieldJson(m_settings.vegetationBase, m_base)}, {"ladFile", fieldJson(m_settings.lad, m_lad)},
                {"warnings", m_warnings}};
    if (vegetation())
        report["vegetation"] = {{"vegetationVoxels", m_vegetationVoxels}, {"emptyVoxels", m_emptyVoxels},
                                {"columnsApplied", m_laiColumns}, {"columnsWithoutVegetation", m_missingColumns},
                                {"columnsShort", m_shortColumns}, {"laiApplied", statsJson(m_laiApplied)}};
    // 2026-12-17：HEX 计数不分 profile（只在有时写，未出现 HEX 的工程 json 不变）。
    if (vegetation() && m_hexVoxelsSkipped) {
        report["vegetation"]["hexVoxelsSkipped"] = m_hexVoxelsSkipped;
        report["vegetation"]["columnsHexOnly"] = m_hexOnlyColumns;
    }
    if (vegetation() && m_lai.valid()) {
        static constexpr const char* profileNames[] = {"uniform", "scale", "beta"};
        report["vegetation"]["profile"] = profileNames[std::clamp(m_settings.laiProfile, 0, 2)];
        if (m_settings.laiProfile == 2) {
            report["vegetation"]["profileA"] = m_settings.profileA;
            report["vegetation"]["profileB"] = m_settings.profileB;
            report["vegetation"]["betaUnconverged"] = m_betaUnconverged;  // 2026-12-17
        }
        if (!m_laiOriginal.empty()) {
            report["vegetation"]["scaledColumns"] = m_scaledColumns;
            report["vegetation"]["scaleFallbackColumns"] = m_scaleFallbackColumns;
            report["vegetation"]["hexVoxelsSkipped"] = m_hexVoxelsSkipped;
            report["vegetation"]["laiBefore"] = statsJson(m_laiOriginal);
            report["vegetation"]["ladCentroidBefore"] = statsJson(m_centroidBefore);
            report["vegetation"]["ladCentroidAfter"] = statsJson(m_centroidAfter);
        }
    }
    {
        const auto fields = leafFields(m_settings);
        bool anyLeaf = false;
        for (int p = 0; p < kLeafParameterCount; ++p) {
            if (!fields[p]->present) continue;
            report[kLeafKeys[p]] = fieldJson(*fields[p], m_leaf[p]);
            anyLeaf = true;
        }
        if (anyLeaf && m_leafRecorded)
            report["leaf"] = {{"vegetationVoxels", m_leafVoxels}, {"variantVoxels", m_leafVariantVoxels},
                              {"spectrumVariants", m_leafVariants}, {"fallbackVoxels", m_leafFallbackVoxels},
                              {"quantization", {{"cab", kLeafStep[0]}, {"car", kLeafStep[1]}, {"anth", kLeafStep[2]},
                                                {"cw", kLeafStep[3]}, {"cdm", kLeafStep[4]}, {"leafN", kLeafStep[5]}}}};
    }
    if (m_settings.temperature()) {
        const auto fields = temperatureFields(m_settings);
        Json group = Json::object();
        for (std::size_t c = 0; c < fields.size(); ++c)
            group[fields[c]->key.substr(fields[c]->key.find('.') + 1)] = fieldJson(*fields[c], m_temperature[c]);
        if (m_temperatureRecorded) group["applied"] = {{"soilVoxels", m_temperatureSoilVoxels}, {"leafVoxels", m_temperatureLeafVoxels}};
        report["componentTemperatures"] = group;
    }
    std::string product;
    try {
        if (layers.empty()) throw std::runtime_error("no usable raster (all inputs fell back)");  // 全部回落时不写空 TIFF
        std::filesystem::create_directories(directory);
        GDALAllRegister();
        auto* driver = GetGDALDriverManager()->GetDriverByName("GTiff");
        if (!driver) throw std::runtime_error("GDAL GTiff driver is unavailable");
        const auto path = directory / "surface_rasters.tif";
        std::unique_ptr<GDALDataset, decltype(&GDALClose)> dataset(
            driver->Create(path.string().c_str(), m_grid.nx, m_grid.nz, int(layers.size()), GDT_Float32, nullptr), GDALClose);
        if (!dataset) throw std::runtime_error("cannot create " + path.string());
        double transform[]{0.0, m_grid.spacing, 0.0, m_grid.nz * m_grid.spacing, 0.0, -m_grid.spacing};
        dataset->SetGeoTransform(transform);
        dataset->SetMetadataItem("MODEL", "Voxel surface rasters (soil moisture, LAI, vegetation height)");
        dataset->SetMetadataItem("COORDINATE_SYSTEM", "Local scene coordinates in metres");
        dataset->SetMetadataItem("BACKEND", backend.c_str());
        for (std::size_t b = 0; b < layers.size(); ++b) {
            std::vector<float> image(n, kNaN);
            for (int z = 0; z < m_grid.nz; ++z) for (int x = 0; x < m_grid.nx; ++x)
                image[std::size_t(m_grid.nz - 1 - z) * m_grid.nx + x] = layers[b].second[m_grid.column(x, z)];
            auto* band = dataset->GetRasterBand(int(b) + 1);
            band->SetDescription(layers[b].first.c_str());
            band->SetUnitType(units[b]);
            band->SetNoDataValue(kNaN);
            if (band->RasterIO(GF_Write, 0, 0, m_grid.nx, m_grid.nz, image.data(), m_grid.nx, m_grid.nz, GDT_Float32, 0, 0) != CE_None)
                throw std::runtime_error("cannot write surface raster band");
            report["bands"].push_back({{"index", b + 1}, {"name", layers[b].first}, {"unit", units[b]}, {"stats", statsJson(layers[b].second)}});
        }
        dataset.reset();
        product = path.filename().string();
        std::cout << "SURFACE_RASTER_OUTPUT\t" << path.string() << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "SURFACE_RASTER\twarning\tsurface_rasters.tif not written: " << e.what() << std::endl;
    }
    report["product"] = product;
    try {
        std::filesystem::create_directories(directory / "diagnostics");
        std::ofstream file(directory / "diagnostics" / "surface_rasters.json", std::ios::trunc);
        file << report.dump(2) << '\n';
        if (!file) throw std::runtime_error("write failed");
    } catch (const std::exception& e) {
        std::cerr << "SURFACE_RASTER\twarning\tdiagnostics/surface_rasters.json not written: " << e.what() << std::endl;
    }
}

} // namespace histream::surface_raster
