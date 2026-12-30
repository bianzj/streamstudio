// ==========================================================================
// 文件：config.cpp
// 功能：解析 STREAM 运行配置 JSON（kind = stream-image-config，schemaVersion = 2），
//   校验并填充 ImageConfig；任何不合法的配置都以 std::runtime_error 报告（中文提示）。
// 主要模块/步骤：
//   1. 匿名辅助函数：numberOr / integerOr（严格数值读取，类型错误时报错而非静默为 0）、
//      readBands（读取光学/热红外波段并校验范围）
//   2. readImageConfig 的解析顺序：
//      基本路径与过境时刻 → surface（类型/LAI/土壤湿度/DEM/地形/土壤亮度/经纬度）→ view（vza/vaa）
//      → region → optical/thermal 波段 → inversion → assimilation → temperature（RT 组分 / EB）
//      → energy / 发射率 / 土壤热参数 / 反射天空 → 其他选项（线程、预热）
// 数据流：配置 JSON 文件 → readImageConfig → ImageConfig（见 config.h）。
// 约定：光学波段中心波长单位 nm（400–2400）；热红外波段单位 μm（3–20）；角度为度；
//   overpass 为 UTC 秒（parseUtc）。许多缺省值用于兼容旧工程，见各处 FIX 注释。
// ==========================================================================

#include "config.h"
#include "classes.h"
#include "physics/constants.h"  // kDefaultHotspot
#include "physics/microwave_presets.h"
#include "../../pixeleb/forcing/forcing_metadata.h"
#include "../io/utc.h"
#include "../io/seproject.h"

#include <iostream>
#include <cpl_json.h>

#include <cmath>
#include <algorithm>
#include <optional>
#include <stdexcept>
#include <set>

namespace {

// 模块：严格读取数值字段的辅助函数（numberOr 读实数，integerOr 读整数）。
// 缺省：键不存在或为 null 时返回 fallback；类型不是数值/不是整数时抛异常，
// path 为用于报错的配置路径。
// FIX(2026-11-24 C2/C3): GDAL's CPLJSONObject::GetDouble/GetInteger turn a string, bool or object into 0 without a word
// (diffuseFraction "abc" became 0, minWindSpeed "x" became 0). Numeric configuration fields must be JSON numbers.
double numberOr(const CPLJSONObject& parent, const std::string& key, double fallback, const std::string& path)
{
    const auto value = parent.GetObj(key);
    if (!value.IsValid() || value.GetType() == CPLJSONObject::Type::Null) return fallback;
    const auto type = value.GetType();
    if (type != CPLJSONObject::Type::Integer && type != CPLJSONObject::Type::Long && type != CPLJSONObject::Type::Double)
        throw std::runtime_error(path + " 须为数值（JSON 数字），当前为 " + value.ToString());
    return value.ToDouble();
}

// 作用：字段是否“写了”（存在且不是 null），与 numberOr 的缺省判据一致（2026-12-08，用于“写了才覆盖地类表”的参数）。
bool given(const CPLJSONObject& parent, const std::string& key)
{
    const auto value = parent.GetObj(key);
    return value.IsValid() && value.GetType() != CPLJSONObject::Type::Null;
}

int integerOr(const CPLJSONObject& parent, const std::string& key, int fallback, const std::string& path)
{
    const double value = numberOr(parent, key, fallback, path);
    if (!std::isfinite(value) || value != std::floor(value) || std::abs(value) > 1.0e9)
        throw std::runtime_error(path + " 须为整数，当前为 " + std::to_string(value));
    return static_cast<int>(value);
}

}  // namespace

namespace stream {
namespace {

// 作用：读取 section.bands 数组为 SpectralBand 列表并校验。
// 输入：中心波长允许范围 [low, high]、单位文字 unit（仅用于报错）、label（光学/热红外）、
//       thermal（热红外附加带宽检查）、maxBands（光学 512 / 热红外 64）。
// 说明：波段名中的逗号、花括号、换行替换为空格，避免破坏下游 CSV/JSON 输出；
//       光学波段额外支持可选实测光谱响应曲线 srf（[[wl_nm, weight], ...] 或 {wavelengths, weights}）。
std::vector<SpectralBand> readBands(const CPLJSONObject& section, double low, double high, const std::string& unit, const std::string& label, bool thermal, size_t maxBands)
{
    std::vector<SpectralBand> bands;
    const auto array = section.GetArray("bands");
    for (int index = 0; index < array.Size(); ++index) {
        const auto item = array[index];
        std::string name = item.GetString("name", "B" + std::to_string(index + 1));
        for (auto& c : name) if (c == ',' || c == '{' || c == '}' || c == '\r' || c == '\n') c = ' ';
        SpectralBand band{name, item.GetDouble("center", NAN), item.GetDouble("fwhm", 0), {}};
        if (!std::isfinite(band.center) || band.center < low || band.center > high)
            throw std::runtime_error(label + "波段 " + band.name + " 的中心波长须在 " + std::to_string(low) + "–" + std::to_string(high) + " " + unit);
        if (!std::isfinite(band.fwhm) || band.fwhm < 0) throw std::runtime_error(label + "波段 " + band.name + " 的带宽无效");
        // 热红外带宽上限 2·(center − 0.1)（单位同波长），保证带宽下沿仍为正波长（待核对）。
        // 热红外按波段中心单色计算，半高宽只记录；仍限制在物理可解释范围内。
        if (thermal && band.fwhm > 2 * (band.center - 0.1))
            throw std::runtime_error(label + "波段 " + band.name + " 的带宽不能超过 " + std::to_string(2 * (band.center - 0.1)) + " " + unit);
        if (!thermal) {
            const auto srf = item.GetObj("srf");
            if (srf.IsValid() && srf.GetType() == CPLJSONObject::Type::Array) {
                const auto pts = srf.ToArray();
                for (int k = 0; k < pts.Size(); ++k) {
                    if (pts[k].GetType() == CPLJSONObject::Type::Array) {
                        const auto pair = pts[k].ToArray();
                        if (pair.Size() >= 2) {
                            const double wl = pair[0].ToDouble(), w = pair[1].ToDouble();
                            if (std::isfinite(wl) && std::isfinite(w) && wl > 0.0 && w >= 0.0)
                                band.srf.emplace_back(wl <= 20.0 ? wl * 1000.0 : wl, w);
                        }
                    }
                }
            } else if (srf.IsValid() && srf.GetType() == CPLJSONObject::Type::Object) {
                const auto wls = srf.GetArray("wavelengths");
                const auto ws = srf.GetArray("weights");
                const int n = std::min(wls.IsValid() ? wls.Size() : 0, ws.IsValid() ? ws.Size() : 0);
                for (int k = 0; k < n; ++k) {
                    const double wl = wls[k].ToDouble(), w = ws[k].ToDouble();
                    if (std::isfinite(wl) && std::isfinite(w) && wl > 0.0 && w >= 0.0)
                        band.srf.emplace_back(wl <= 20.0 ? wl * 1000.0 : wl, w);
                }
            }
        }
        bands.push_back(std::move(band));
    }
    if (bands.size() > maxBands) throw std::runtime_error(label + "波段不能超过 " + std::to_string(maxBands) + " 个");
    return bands;
}

// 2026-12-09 方法选项（docs/param-audit/method-options-decisions.md）：方法键的读取。取值一律交给共用库
// stream::unified::parseOption（canonical 名、大小写、旧取值别名与回退规则三引擎相同）；这里只负责“新键优先、旧键别名”
// 与提示文字。JSON 布尔与整数转成文本再解析（stabilityCorrection 的 true / false，旧整数编码）。
namespace ue = stream::unified;

// 作用：字段写了（非 null、非空串）时返回其文本；布尔 → "true" / "false"，整数值的数 → 整数文本。
std::optional<std::string> optionText(const CPLJSONObject& parent, const std::string& key)
{
    if (!parent.IsValid() || parent.GetType() != CPLJSONObject::Type::Object) return std::nullopt;
    const auto value = parent.GetObj(key);
    if (!value.IsValid() || value.GetType() == CPLJSONObject::Type::Null) return std::nullopt;
    std::string text;
    switch (value.GetType()) {
    case CPLJSONObject::Type::Boolean: text = value.ToBool() ? "true" : "false"; break;
    case CPLJSONObject::Type::Integer:
    case CPLJSONObject::Type::Long: text = std::to_string(value.ToLong()); break;
    case CPLJSONObject::Type::Double: {
        const double number = value.ToDouble();
        text = std::isfinite(number) && number == std::floor(number) && std::abs(number) < 1e9
            ? std::to_string(static_cast<long long>(number)) : value.ToString();
        break;
    }
    case CPLJSONObject::Type::String: text = value.ToString(); break;
    default: text = value.Format(CPLJSONObject::PrettyFormat::Plain); break;
    }
    if (ue::detail::trimOption(text).empty()) return std::nullopt;
    return text;
}

// 作用：可选取值列表文字（用于提示），如 “formula、constant”。
template <class E>
std::string optionChoices()
{
    std::string list;
    for (const auto* e = ue::OptionTraits<E>::names; e->text; ++e) list += (list.empty() ? "" : "、") + std::string(e->text);
    return list;
}

// 作用：读取一个方法键。先读新键 temperature.energy.<key>；没写时读旧键（legacyParent.legacyKey，路径 legacyPath）。
// 都没写 → 推荐值（set 不变）。未知取值 → 推荐值并写 warning（健壮优先，不报错）；旧键 / 旧取值 → 只写日志提示。
template <class E>
E readMethodOption(const CPLJSONObject& energy, ImageConfig& config, bool* set = nullptr,
                   const CPLJSONObject* legacyParent = nullptr, const char* legacyKey = nullptr, const char* legacyPath = nullptr)
{
    const char* key = ue::optionKey<E>();
    std::string path = std::string("temperature.energy.") + key;
    auto text = optionText(energy, key);
    bool legacy = false;
    if (!text && legacyParent && legacyKey) {
        text = optionText(*legacyParent, legacyKey);
        path = legacyPath ? legacyPath : legacyKey;
        legacy = true;
    }
    if (!text) return ue::optionRecommended<E>();
    if (set) *set = true;
    const auto parsed = ue::parseOption<E>(*text);
    if (parsed.fellBack)
        config.optionWarnings.push_back(path + " = \"" + *text + "\" 不是可用取值（可选：" + optionChoices<E>() + "），已按推荐值 " +
                                        ue::optionName(parsed.value) + " 计算");
    else if (legacy || parsed.alias)
        config.optionNotes.push_back(path + " = \"" + *text + "\" 是旧写法，已按 " + key + " = " + ue::optionName(parsed.value) +
                                     " 读取（新工程请写 temperature.energy." + key + "）");
    return parsed.value;
}

}  // namespace

// 作用：读取并校验运行配置，返回 ImageConfig。
// 输入：配置 JSON 路径 path；输出：填充好的 ImageConfig；失败抛 std::runtime_error。
// 说明：配置按节解析，各节的缺省值保持与旧工程一致，见下面各步骤。
ImageConfig readImageConfig(const std::string& path, std::optional<TemperatureMode> expectedMode)
{
    const auto inputPath = pathFromUtf8(path);
    const bool seproject = stream_engine::isSeProject(inputPath);
    const auto projectDirectory = std::filesystem::absolute(inputPath).parent_path();
    std::string modeName;
    CPLJSONDocument document;
    CPLJSONObject root;
    if (seproject) {
        if (expectedMode) modeName = *expectedMode == TemperatureMode::Eb ? "pixeleb" : "pixelrt";
        root = stream_engine::readSeProjectMode(inputPath, modeName);
    } else {
        if (!document.Load(path)) throw std::runtime_error("无法读取配置 JSON：" + path);
        root = document.GetRoot();
    }
    if (root.GetString("kind", seproject ? "stream-image-config" : "") != "stream-image-config" ||
        root.GetInteger("schemaVersion", seproject ? 2 : 0) != 2)
        throw std::runtime_error("配置须为 stream-image-config，schemaVersion 2");

    const auto inputFile = [&](const std::string& value) {
        if (!seproject || value.empty()) return value;
        return utf8FromPath((projectDirectory / pathFromUtf8(value)).lexically_normal());
    };
    const auto inputField = [&](const CPLJSONObject& object, const char* key) {
        auto field = readField(object, key);
        field.file = inputFile(field.file);
        return field;
    };

    ImageConfig config;
    config.outputDir = pathFromUtf8(inputFile(root.GetString("outputDir", seproject ? "output/" + modeName : "")));
    config.dataDir = pathFromUtf8(inputFile(root.GetString("dataDir", "")));
    if (seproject && config.dataDir.empty()) config.dataDir = stream_engine::runtimeDirectory() / "stream-defined";
    if (config.outputDir.empty() || (!seproject && !std::filesystem::is_directory(config.outputDir)))
        throw std::runtime_error("输出目录不存在");
    if (config.dataDir.empty() || !std::filesystem::is_directory(config.dataDir)) throw std::runtime_error("STREAM 数据目录不存在");
    if (!parseUtc(root.GetString("overpass", ""), config.overpass)) throw std::runtime_error("过境时刻须为 UTC，格式 YYYY-MM-DDTHH:MM:SSZ");

    const auto split = root.GetObj("inversion");
    if (split.GetString("target") == "split-window") {
        if (modeName == "pixeleb" || root.GetObj("temperature").GetString("mode", "rt") != "rt")
            throw std::runtime_error("分裂窗地表温度反演使用 pixelrt 运行入口");
        const auto assimilation = root.GetObj("assimilation").GetString("observation");
        if (!assimilation.empty() && assimilation != "none")
            throw std::runtime_error("分裂窗反演和同化请分开运行");
        const auto required = [&](const CPLJSONObject& section, const char* key) {
            const auto field = inputField(section, key);
            if (!field.present()) throw std::runtime_error(std::string("分裂窗缺少 ") + key);
            return field;
        };
        SplitWindowConfig request;
        request.coefficients = pathFromUtf8(inputFile(split.GetString("coefficients")));
        if (request.coefficients.empty()) throw std::runtime_error("分裂窗缺少系数文件");
        request.btShort = required(split, "btShort");
        request.btLong = required(split, "btLong");
        if (!request.btShort.fromFile() || !request.btLong.fromFile())
            throw std::runtime_error("分裂窗亮温必须使用栅格文件");
        request.waterVapour = required(split, "waterVapour");
        request.vza = required(split, "vza");
        request.mask = inputField(split, "mask");
        const auto tirt = split["tirt"];
        if (tirt.IsValid()) {
            if (tirt.GetType() != CPLJSONObject::Type::Object)
                throw std::runtime_error("分裂窗 TiRT 配置须为对象");
            if (split["emissivityShort"].IsValid() || split["emissivityLong"].IsValid())
                throw std::runtime_error("分裂窗请选择 TiRT 计算或导入发射率");
            request.tirt = SplitWindowTiRT{
                required(tirt, "lai"), required(tirt, "soilShort"), required(tirt, "soilLong"),
                required(tirt, "leafShort"), required(tirt, "leafLong"),
                required(tirt, "sza"), required(tirt, "saa"), required(tirt, "vaa"),
                // 2026-12-08 参数统一：分裂窗没有地类图，热点缺省用通用回退值 0.2（原 0.1，与地类表回退不一致）。
                numberOr(tirt, "hotspot", kDefaultHotspot, "inversion.tirt.hotspot")};
            if (!(request.tirt->hotspot > 0 && request.tirt->hotspot <= 1))
                throw std::runtime_error("TiRT 热点参数须在 (0, 1] 内");
        } else {
            request.emissivityShort = required(split, "emissivityShort");
            request.emissivityLong = required(split, "emissivityLong");
        }
        config.splitWindow = std::move(request);
        config.threads = root.GetInteger("threads", 0);
        if (seproject) std::filesystem::create_directories(config.outputDir);
        return config;
    }

    // 步骤 2：读取 surface：类型（IGBP）、LAI、土壤湿度、DEM 等栅格场（readField 支持常数或文件）。
    const auto surface = root.GetObj("surface");
    config.type = inputField(surface, "type");
    config.lai = inputField(surface, "lai");
    config.soilMoisture = inputField(surface, "soilMoisture");
    // 2026-12-08：逐像元植被参数（可选，常数或栅格）；2026-12-14 补齐 PROSPECT-D car/anth（别名 cca/cant）。
    config.cab = inputField(surface, "cab");
    config.car = inputField(surface, "car");
    if (!config.car.present()) config.car = inputField(surface, "cca");
    config.anth = inputField(surface, "anth");
    if (!config.anth.present()) config.anth = inputField(surface, "cant");
    config.cw = inputField(surface, "cw");
    config.cdm = inputField(surface, "cdm");
    config.leafN = inputField(surface, "leafN");
    config.vcmax = inputField(surface, "vcmax");
    config.canopyHeight = inputField(surface, "vegetationHeight");  // 不叫 canopyHeight：那是旧树冠三元组的键
    config.soilEmissivityField = inputField(surface, "soilEmissivity");  // 2026-12-20：逐像元土壤干端发射率（如 ASTER GED 底图）
    config.soilAlbedoField = inputField(surface, "soilAlbedo");  // 2026-12-26：逐像元干土短波反照率（如 HR-GACD 底图）
    // 2026-12-08：用户地类参数 classTable：字符串（文件路径）或 {file, entries}。文件不存在等问题不在这里报错，
    // 由 loadClassTable 写 warning 并沿用内置值（健壮优先）。
    const auto classTable = root.GetObj("classTable");
    if (classTable.IsValid()) {
        if (classTable.GetType() == CPLJSONObject::Type::String) {
            const std::string file = classTable.ToString();
            if (!file.empty()) config.classTableFile = pathFromUtf8(inputFile(file));
        } else if (classTable.GetType() == CPLJSONObject::Type::Object) {
            const std::string file = classTable.GetString("file", "");
            if (!file.empty()) config.classTableFile = pathFromUtf8(inputFile(file));
            const auto entries = classTable.GetObj("entries");
            if (entries.IsValid() && entries.GetType() != CPLJSONObject::Type::Null)
                config.classTableEntries = entries.Format(CPLJSONObject::PrettyFormat::Plain);
        } else {
            config.retiredOptionWarnings.push_back("classTable 须为文件路径或 {file, entries}，已忽略");
        }
    }
    config.dem = inputField(surface, "dem");
    const auto needleLeafModel = surface["needleLeafModel"];
    if (needleLeafModel.IsValid()) {
        const auto name = needleLeafModel.ToString();
        if (needleLeafModel.GetType() != CPLJSONObject::Type::String || (name != "Prospect" && name != "Liberty"))
            throw std::runtime_error("surface.needleLeafModel 必须为 Prospect 或 Liberty");
        config.libertyForNeedleleaf = name == "Liberty";
    }
    // 步骤 2a：地形辐射模式 none / single / facet / cones（旧名 composite 映射为 facet 并写 warning）；
    //         single、facet 检查必须提供的坡度、坡向、DEM 栅格及取值范围（坡度 0–90°，坡向 0–360°）。
    //         旧配置的 hill / ridge（2026-12-06 起已取消，复合地形只留 cones）不报错：记下原模式与坡度、密度字段，
    //         由 image.cpp 换算成同坡度、同覆盖度的锥群并写 warning。
    const auto terrain = surface.GetObj("terrain");
    if (terrain.IsValid() && terrain.GetType() == CPLJSONObject::Type::Object) {
        const auto terrainMode = terrain.GetString("mode", "none");
        if (terrainMode == "single") {
            config.terrainRadiation = TerrainRadiation::Single;
            config.terrainSlopeField = inputField(terrain, "slope");
            config.terrainAspectField = inputField(terrain, "aspect");
            if (!config.terrainSlopeField.present()) throw std::runtime_error("单一坡需要坡度（常数或栅格）");
            if (!config.terrainAspectField.present()) throw std::runtime_error("单一坡需要坡向（常数或栅格）");
            if (!config.terrainSlopeField.fromFile()) {
                config.terrainSlope = config.terrainSlopeField.value;
                if (!(config.terrainSlope >= 0.0 && config.terrainSlope < 90.0))
                    throw std::runtime_error("单一坡坡度须在 0–90 度之间");
            }
            if (!config.terrainAspectField.fromFile()) {
                config.terrainAspect = config.terrainAspectField.value;
                if (!(config.terrainAspect >= 0.0 && config.terrainAspect < 360.0))
                    throw std::runtime_error("单一坡坡向须在 0–360 度之间");
            }
        } else if (terrainMode == "facet" || terrainMode == "composite") {
            // composite 是 facet（DEM 面元法）的旧名（自 2.0.0 起只是别名）：映射为 facet 并写 warning（2026-12-06 审计 A10）。
            if (terrainMode == "composite")
                config.retiredOptionWarnings.push_back("surface.terrain.mode = composite 是 facet（DEM 面元法）的旧名，已按 facet 计算；"
                                                       "请把工程改为 mode = facet");
            if (!config.dem.fromFile()) throw std::runtime_error("面元法需要 DEM 栅格");
            config.terrainRadiation = TerrainRadiation::Facet;
        } else if (terrainMode == "hill" || terrainMode == "ridge") {
            // 旧配置兼容：山包 / 山脊复合坡已取消，按统计锥群（cones）计算。这里不校验、不抛异常；
            // 字段读不出来（类型不对等）时当作没给，image.cpp 按平地并写 warning。
            config.terrainRadiation = TerrainRadiation::Cones;
            config.legacyTerrainMode = terrainMode;
            const auto legacyField = [&](const char* key) {
                Field field;
                try { field = inputField(terrain, key); } catch (const std::exception&) { field = Field{}; }
                if (!field.present()) {  // 也接受直接写成数的旧写法（"slope": 30）
                    const auto value = terrain[key];
                    if (value.IsValid() && (value.GetType() == CPLJSONObject::Type::Integer || value.GetType() == CPLJSONObject::Type::Long ||
                                            value.GetType() == CPLJSONObject::Type::Double))
                        field.value = value.ToDouble();
                }
                return field;
            };
            config.legacySlopeField = legacyField("slope");
            config.legacyDensityField = legacyField("density");
        } else if (terrainMode == "cones") {
            // 2026-12-06（TiRT 移植 T3b）：统计锥复合地形（TiRT terrain_type = 2）。全局参数 height / radius / density
            // 或 shapes（多类锥的数组），按地类的覆盖写在 classes 数组里（每项 {"classes": [地类码…], 参数或 shapes，
            // "enabled": false 表示这些地类按平地}）。参数不可用只记原因（coneProblems），相应地类按平地继续，不抛异常。
            config.terrainRadiation = TerrainRadiation::Cones;
            const auto number = [](const CPLJSONObject& object, const char* key) {
                const auto value = object[key];
                if (!value.IsValid()) return std::numeric_limits<double>::quiet_NaN();
                if (value.GetType() == CPLJSONObject::Type::Integer || value.GetType() == CPLJSONObject::Type::Long ||
                    value.GetType() == CPLJSONObject::Type::Double)
                    return value.ToDouble(std::numeric_limits<double>::quiet_NaN());
                return std::numeric_limits<double>::quiet_NaN();
            };
            // 一个对象的锥形：shapes 数组优先，否则 height / radius / density；全部缺省时返回 false（没有给锥）。
            const auto shapesOf = [&](const CPLJSONObject& object, const std::string& source, std::vector<ConeShape>& shapes) {
                shapes.clear();
                const auto list = object["shapes"];
                const auto one = [&](const CPLJSONObject& item, const std::string& where) {
                    const ConeShape shape{number(item, "height"), number(item, "radius"), number(item, "density")};
                    if (!(std::isfinite(shape.height) && shape.height > 0.0 && std::isfinite(shape.radius) && shape.radius > 0.0 &&
                          std::isfinite(shape.density) && shape.density >= 0.0)) {
                        config.coneProblems.push_back(where + "：锥高 height、锥底半径 radius 须为正数，密度 density（个 m⁻²）须为非负数");
                        return false;
                    }
                    shapes.push_back(shape);
                    return true;
                };
                if (list.IsValid() && list.GetType() == CPLJSONObject::Type::Array) {
                    const auto items = list.ToArray();
                    if (items.Size() == 0) {
                        config.coneProblems.push_back(source + ".shapes：空数组");
                        return false;
                    }
                    for (int index = 0; index < items.Size(); ++index)
                        if (!one(items[index], source + ".shapes[" + std::to_string(index) + "]")) { shapes.clear(); return false; }
                    return true;
                }
                if (!object["height"].IsValid() && !object["radius"].IsValid() && !object["density"].IsValid()) return false;
                return one(object, source);
            };
            config.coneGlobalGiven = shapesOf(terrain, "surface.terrain", config.coneShapes);
            const auto overrides = terrain["classes"];
            if (overrides.IsValid() && overrides.GetType() == CPLJSONObject::Type::Array) {
                const auto items = overrides.ToArray();
                for (int index = 0; index < items.Size(); ++index) {
                    const auto item = items[index];
                    const std::string source = "surface.terrain.classes[" + std::to_string(index) + "]";
                    ImageConfig::ConeTerrainOverride entry;
                    entry.source = source;
                    const auto codes = item.GetArray("classes");
                    if (codes.IsValid())
                        for (int k = 0; k < codes.Size(); ++k) {
                            const int code = codes[k].ToInteger(-1);
                            if (code >= 0 && code <= 255) entry.classes.push_back(code);
                        }
                    if (entry.classes.empty()) {
                        config.coneProblems.push_back(source + "：没有可用的地类码（classes 须为 0–255 的整数数组），忽略该项");
                        continue;
                    }
                    entry.enabled = item.GetBool("enabled", true);
                    if (entry.enabled && !shapesOf(item, source, entry.shapes)) {
                        if (entry.shapes.empty())
                            config.coneProblems.push_back(source + "：没有可用的锥参数，这些地类按平地处理");
                        entry.enabled = false;
                    }
                    config.coneOverrides.push_back(std::move(entry));
                }
            } else if (overrides.IsValid() && overrides.GetType() != CPLJSONObject::Type::Null) {
                config.coneProblems.push_back("surface.terrain.classes 须为数组，忽略");
            }
            if (!config.coneGlobalGiven && config.coneOverrides.empty())
                config.coneProblems.push_back("统计锥复合地形没有给出锥参数（height、radius、density 或 shapes），全部按平地处理");
        } else if (terrainMode != "none") {
            throw std::runtime_error("地形辐射模式须为 none、single、facet 或 cones");
        }
    }
    // 步骤 2b：BSM 土壤亮度；负值（缺省 -1）表示使用 classes.json；给定则须在 0.05–1.0。
    config.soilBrightness = surface.GetDouble("soilBrightness", -1.0);
    if (!std::isfinite(config.soilBrightness) || config.soilBrightness > 1.0 || (config.soilBrightness > 0.0 && config.soilBrightness < 0.05))
        throw std::runtime_error("地表土壤亮度 soilBrightness 须为 0.05–1.0 或省略（使用 classes.json）");
    config.latitude = inputField(surface, "latitude");
    config.longitude = inputField(surface, "longitude");
    // 步骤 2c：冠层结构（2026-12-06，TiRT 移植 T1）。surface.canopyStructure（对象或数组）、surface.rows / cropRows、
    //         surface.crown 解析为 config.canopyStructures；参数不可用的条目只记录原因（structureProblems）并列入
    //         ignoredStructureKeys，运行继续按均质冠层处理（健壮优先，不抛异常）。
    //         场景级的旧标量键（treeStand、canopyHeight、crownShape）仍不使用，照旧记入 ignoredStructureKeys。
    {
        const auto addStructure = [&](const CPLJSONObject& item, const std::string& hint, const std::string& source) {
            // 旧的闭合级别键（2026-12-06 起闭合只有 standard）：忽略并写一条 warning，条目本身照常使用。
            if (item.IsValid() && item.GetType() == CPLJSONObject::Type::Object && item["closure"].IsValid())
                config.retiredOptionWarnings.push_back(source + ".closure（" + item["closure"].ToString() +
                                                       "）已取消：冠层闭合只有 standard，该键已忽略");
            CanopyStructure structure;
            std::string problem;
            if (!parseCanopyStructure(item, hint, structure, problem)) {
                config.structureProblems.push_back(source + "：" + problem);
                config.ignoredStructureKeys.push_back(source);
                return;
            }
            ImageConfig::CanopyStructureOverride entry;
            entry.structure = structure;
            entry.source = source;
            const auto codes = item.GetArray("classes");
            if (codes.IsValid() && codes.Size() > 0) {
                for (int index = 0; index < codes.Size(); ++index) {
                    const int code = codes[index].ToInteger(-1);
                    if (code >= 0 && code <= 255) entry.classes.push_back(code);
                }
            } else if (structure.kind == CanopyKind::Row) entry.classes = {12, 14};
            else if (structure.kind == CanopyKind::Crown) entry.classes = {1, 2, 3, 4, 5};
            if (entry.classes.empty()) {
                config.structureProblems.push_back(source + "：没有可用的地类码（classes 须为 0–255 的整数数组）");
                config.ignoredStructureKeys.push_back(source);
                return;
            }
            config.canopyStructures.push_back(std::move(entry));
        };
        const auto structure = surface["canopyStructure"];
        if (structure.IsValid() && structure.GetType() == CPLJSONObject::Type::Array) {
            const auto list = structure.ToArray();
            for (int index = 0; index < list.Size(); ++index)
                addStructure(list[index], "", "surface.canopyStructure[" + std::to_string(index) + "]");
        } else if (structure.IsValid() && structure.GetType() != CPLJSONObject::Type::Null) {
            addStructure(structure, "", "surface.canopyStructure");
        }
        for (const char* key : {"rows", "cropRows"})
            if (surface.GetObj(key).IsValid()) addStructure(surface.GetObj(key), "row", std::string("surface.") + key);
        if (surface.GetObj("crown").IsValid()) addStructure(surface.GetObj("crown"), "crown", "surface.crown");
        for (const char* key : {"treeStand", "canopyHeight", "crownShape"})
            if (surface.GetObj(key).IsValid()) config.ignoredStructureKeys.push_back(std::string("surface.") + key);
        // 旧的全局闭合级别键 surface.canopyClosure（2026-12-06 起已取消，闭合只有 standard）：忽略并写 warning。
        if (const auto closure = surface["canopyClosure"]; closure.IsValid() && closure.GetType() != CPLJSONObject::Type::Null)
            config.retiredOptionWarnings.push_back("surface.canopyClosure（" + closure.ToString() +
                                                   "）已取消：冠层闭合只有 standard，该键已忽略");
    }
    // 步骤 2d：城市参数（2026-12-06，TiRT 移植 T4）。surface.urban 为对象或数组；不可用的条目只记原因（urbanProblems），
    //         这些地类按原来的模型继续（健壮优先，不抛异常）。
    {
        const auto addUrban = [&](const CPLJSONObject& item, const std::string& source) {
            if (!item.GetBool("enabled", true)) return;
            ImageConfig::UrbanOverride entry;
            entry.source = source;
            // 栅格形式的建筑参数先取出来，常数部分交给 parseUrbanSpec。
            CPLJSONObject constants;
            constants = item.Clone();
            const char* rasterKeys[] = {"length", "width", "height", "density", "azimuth"};
            Field* rasters[] = {&entry.length, &entry.width, &entry.height, &entry.density, &entry.azimuth};
            for (int k = 0; k < 5; ++k) {
                const auto value = item.GetObj(rasterKeys[k]);
                if (value.IsValid() && value.GetType() == CPLJSONObject::Type::Object) {
                    *rasters[k] = inputField(item, rasterKeys[k]);
                    constants.Delete(rasterKeys[k]);
                    if (!rasters[k]->fromFile() && std::isfinite(rasters[k]->value)) constants.Add(rasterKeys[k], rasters[k]->value);
                }
            }
            std::string problem;
            if (!parseUrbanSpec(constants, entry.spec, problem)) {
                config.urbanProblems.push_back(source + "：" + problem);
                return;
            }
            const auto codes = item.GetArray("classes");
            if (codes.IsValid() && codes.Size() > 0) {
                for (int index = 0; index < codes.Size(); ++index) {
                    const int code = codes[index].ToInteger(-1);
                    if (code >= 0 && code <= 255) entry.classes.push_back(code);
                }
            } else entry.classes = {13};
            if (entry.classes.empty()) {
                config.urbanProblems.push_back(source + "：没有可用的地类码（classes 须为 0–255 的整数数组）");
                return;
            }
            config.urbanSpecs.push_back(std::move(entry));
        };
        const auto urban = surface["urban"];
        if (urban.IsValid() && urban.GetType() == CPLJSONObject::Type::Array) {
            const auto list = urban.ToArray();
            for (int index = 0; index < list.Size(); ++index) addUrban(list[index], "surface.urban[" + std::to_string(index) + "]");
        } else if (urban.IsValid() && urban.GetType() == CPLJSONObject::Type::Object) {
            addUrban(urban, "surface.urban");
        }
    }
    // 步骤 3：观测几何 vza / vaa（常数或栅格）；地表类型必须来自栅格文件。
    const auto view = root.GetObj("view");
    config.vza = inputField(view, "vza");
    config.vaa = inputField(view, "vaa");
    if (!config.type.fromFile()) throw std::runtime_error("缺少地表类型（IGBP）栅格");

    // 步骤 4：可选的行列子区域（起止行列，缺省为 0；是否包含端点由使用方决定，待核对）。
    const auto region = root.GetObj("region");
    if (region.IsValid() && region.GetType() == CPLJSONObject::Type::Object) {
        config.region = true;
        config.startRow = region.GetInteger("startRow", 0);
        config.endRow = region.GetInteger("endRow", 0);
        config.startColumn = region.GetInteger("startColumn", 0);
        config.endColumn = region.GetInteger("endColumn", 0);
    }

    // 步骤 5：光学（中心波长 400–2500 nm，最多 512 波段）、热红外（3–20 μm，最多 64 波段）、被动微波（0.5–100 GHz）
    //         与主动微波 SAR（0.3–100 GHz，>40 GHz 外推）；启用但无波段时报错。被动/主动微波均为配置级全波段能力，不在界面显式展示。
    const auto optical = root.GetObj("optical");
    const auto thermal = root.GetObj("thermal");
    const auto microwave = root.GetObj("microwave");
    const auto radar = root.GetObj("radar");
    config.opticalEnabled = optical.GetBool("enabled", false);
    config.thermalEnabled = thermal.GetBool("enabled", false);
    config.microwaveEnabled = microwave.GetBool("enabled", false);
    config.radarEnabled = radar.GetBool("enabled", false);
    // 激光雷达 / 毫米波雷达点云需要显式三维几何，只在 RayTracing 与 FacetRT / FacetEB 中模拟；像元模式忽略并提示。
    for (const char* key : {"lidar", "mmwave"})
        if (root.GetObj(key).GetBool("enabled", false))
            std::cerr << "stream-engine: warning: " << key << ".enabled is ignored in pixel modes; point clouds are simulated in eRaytracing / eFacetRT / eFacetEB / eVoxelRT / eVoxelEB\n";
    config.nonVegetationSpectra = optical.GetBool("nonVegetationSpectra", true);
    config.opticalTerrainSlope = optical.GetBool("terrainSlope", true);
    if (config.opticalEnabled) config.opticalBands = readBands(optical, kFirstWavelength, kLastOpticalWavelength, "nm", "光学", false, kMaxOpticalBands);
    // A3-10：热红外波段、反演与同化共用 kThermalWavelengthMinUm/MaxUm（3.0–20.0 μm）。
    if (config.thermalEnabled) config.thermalBands = readBands(thermal, kThermalWavelengthMinUm, kThermalWavelengthMaxUm, "μm", "热红外", true, kMaxThermalBands);
    if (config.opticalEnabled && config.opticalBands.empty()) throw std::runtime_error("已启用光学模拟但没有波段");
    if (config.thermalEnabled && config.thermalBands.empty()) throw std::runtime_error("已启用热红外模拟但没有波段");
    if (config.microwaveEnabled) {
        const auto mwNumber = [](const CPLJSONObject& parent, const char* primary, const char* alias, double fallback, const std::string& path, bool* wasGiven = nullptr) {
            if (wasGiven) *wasGiven = false;
            if (given(parent, primary)) {
                if (wasGiven) *wasGiven = true;
                return numberOr(parent, primary, fallback, path);
            }
            if (alias && given(parent, alias)) {
                if (wasGiven) *wasGiven = true;
                return numberOr(parent, alias, fallback, path);
            }
            return fallback;
        };
        const auto mwField = [&](const char* primary, const char* alias, double fallback, double lo, double hi, const std::string& label, Field& outField, double& outDefault) {
            outDefault = fallback;
            const char* chosen = given(microwave, primary) ? primary : (alias && given(microwave, alias) ? alias : nullptr);
            if (!chosen) return;
            const auto obj = microwave.GetObj(chosen);
            const auto type = obj.GetType();
            if (type == CPLJSONObject::Type::Object) {
                outField = inputField(microwave, chosen);
                if (!outField.fromFile() && std::isfinite(outField.value)) {
                    if (outField.value < lo || outField.value > hi)
                        throw std::runtime_error("microwave." + std::string(chosen) + "（" + label + "）须在 " + std::to_string(lo) + "–" + std::to_string(hi) + " 之间");
                    outDefault = outField.value;
                }
            } else {
                const double v = numberOr(microwave, chosen, fallback, "microwave." + std::string(chosen));
                if (!std::isfinite(v) || v < lo || v > hi)
                    throw std::runtime_error("microwave." + std::string(chosen) + "（" + label + "）须在 " + std::to_string(lo) + "–" + std::to_string(hi) + " 之间");
                outDefault = v;
                outField.value = v;
            }
        };
        double defaultClay = kDefaultMicrowaveClay, defaultRms = kDefaultMicrowaveRmsMm, defaultCorr = kDefaultMicrowaveCorrMm;
        mwField("clayFraction", "clay_fraction", kDefaultMicrowaveClay, 0.0, 1.0, "土壤黏粒比例", config.microwaveClay, defaultClay);
        mwField("roughnessRmsMm", "roughness_rms_mm", kDefaultMicrowaveRmsMm, 0.0, 10000.0, "表面均方根高度 mm", config.microwaveRms, defaultRms);
        mwField("correlationLengthMm", "correlation_length_mm", kDefaultMicrowaveCorrMm, 0.001, 1000000.0, "相关长度 mm", config.microwaveCorr, defaultCorr);
        const double defaultOmega = mwNumber(microwave, "omega", nullptr, kDefaultMicrowaveOmega, "microwave.omega");
        const double defaultB = mwNumber(microwave, "bFactor", "b_factor", kDefaultMicrowaveB, "microwave.bFactor");
        const double defaultVwcPerLai = mwNumber(microwave, "vwcPerLai", "vwc_per_lai", kDefaultMicrowaveVwcPerLai, "microwave.vwcPerLai");
        const double defaultMaxVwc = mwNumber(microwave, "maxVwc", "max_vwc", kDefaultMicrowaveMaxVwc, "microwave.maxVwc");
        if (!std::isfinite(defaultOmega) || defaultOmega < 0.0 || defaultOmega > 1.0)
            throw std::runtime_error("microwave.omega 须在 0–1 之间");
        if (!std::isfinite(defaultB) || defaultB < 0.0 || defaultB > 100.0)
            throw std::runtime_error("microwave.bFactor 须在 0–100 之间");
        if (!std::isfinite(defaultVwcPerLai) || defaultVwcPerLai < 0.0 || defaultVwcPerLai > 100.0)
            throw std::runtime_error("microwave.vwcPerLai 须在 0–100 之间");
        if (!std::isfinite(defaultMaxVwc) || defaultMaxVwc < 0.0 || defaultMaxVwc > 1000.0)
            throw std::runtime_error("microwave.maxVwc 须在 0–1000 之间");
        // 海面风速与盐度（与主动微波 radar.waterWindMs / radar.waterSalinityPsu 同键名、同缺省）。
        config.microwaveWaterWindMs = mwNumber(microwave, "waterWindMs", "water_wind_ms", kDefaultWaterWindMs,
                                               "microwave.waterWindMs", &config.microwaveWaterWindGiven);
        config.microwaveWaterSalinityPsu = mwNumber(microwave, "waterSalinityPsu", "water_salinity_psu",
                                                    kDefaultWaterSalinityPsu, "microwave.waterSalinityPsu");
        if (!std::isfinite(config.microwaveWaterWindMs) || config.microwaveWaterWindMs < 0.0 || config.microwaveWaterWindMs > 60.0)
            throw std::runtime_error("microwave.waterWindMs 须在 0–60 m/s 之间");
        if (!std::isfinite(config.microwaveWaterSalinityPsu) || config.microwaveWaterSalinityPsu < 0.0 || config.microwaveWaterSalinityPsu > 45.0)
            throw std::runtime_error("microwave.waterSalinityPsu 须在 0–45 psu 之间");
        const auto array = microwave.GetArray("bands");
        for (int index = 0; index < array.Size(); ++index) {
            const auto item = array[index];
            std::string name = item.GetString("name", "MW" + std::to_string(index + 1));
            for (auto& c : name) if (c == ',' || c == '{' || c == '}' || c == '\r' || c == '\n') c = ' ';
            const std::string ctx = "microwave.bands[" + std::to_string(index) + "]";
            double freq = NAN;
            if (given(item, "frequencyGHz")) freq = numberOr(item, "frequencyGHz", NAN, ctx + ".frequencyGHz");
            else if (given(item, "center_frequency_ghz")) freq = numberOr(item, "center_frequency_ghz", NAN, ctx + ".center_frequency_ghz");
            else if (given(item, "center")) freq = numberOr(item, "center", NAN, ctx + ".center");
            else if (given(item, "frequency")) freq = numberOr(item, "frequency", NAN, ctx + ".frequency");
            if (!std::isfinite(freq) || freq < kMicrowaveFreqMinGHz || freq > kMicrowaveFreqMaxGHz)
                throw std::runtime_error("微波波段 " + name + " 的中心频率须在 " + std::to_string(kMicrowaveFreqMinGHz) + "–" + std::to_string(kMicrowaveFreqMaxGHz) + " GHz");
            MicrowaveBand band;
            band.name = std::move(name);
            band.frequencyGHz = freq;
            band.clayFraction = mwNumber(item, "clayFraction", "clay_fraction", defaultClay, ctx + ".clayFraction", &band.clayOverride);
            band.roughnessRmsMm = mwNumber(item, "roughnessRmsMm", "roughness_rms_mm", defaultRms, ctx + ".roughnessRmsMm", &band.rmsOverride);
            band.correlationLengthMm = mwNumber(item, "correlationLengthMm", "correlation_length_mm", defaultCorr, ctx + ".correlationLengthMm", &band.corrOverride);
            band.omega = mwNumber(item, "omega", nullptr, defaultOmega, ctx + ".omega");
            band.bFactor = mwNumber(item, "bFactor", "b_factor", defaultB, ctx + ".bFactor");
            band.vwcPerLai = mwNumber(item, "vwcPerLai", "vwc_per_lai", defaultVwcPerLai, ctx + ".vwcPerLai");
            band.maxVwc = mwNumber(item, "maxVwc", "max_vwc", defaultMaxVwc, ctx + ".maxVwc");
            bool qSet = false;
            const double qVal = mwNumber(item, "q", nullptr, -1.0, ctx + ".q", &qSet);
            if (qSet) {
                if (!std::isfinite(qVal) || qVal < 0.0 || qVal > 0.5)
                    throw std::runtime_error("微波波段 " + band.name + " 的极化混合系数 q 须在 0–0.5 之间");
                band.qOverride = qVal;
            }
            if (!std::isfinite(band.clayFraction) || band.clayFraction < 0.0 || band.clayFraction > 1.0 ||
                !std::isfinite(band.roughnessRmsMm) || band.roughnessRmsMm < 0.0 || band.roughnessRmsMm > 10000.0 ||
                !std::isfinite(band.correlationLengthMm) || band.correlationLengthMm < 0.001 || band.correlationLengthMm > 1000000.0 ||
                !std::isfinite(band.omega) || band.omega < 0.0 || band.omega > 1.0 ||
                !std::isfinite(band.bFactor) || band.bFactor < 0.0 || band.bFactor > 100.0 ||
                !std::isfinite(band.vwcPerLai) || band.vwcPerLai < 0.0 || band.vwcPerLai > 100.0 ||
                !std::isfinite(band.maxVwc) || band.maxVwc < 0.0 || band.maxVwc > 1000.0)
                throw std::runtime_error("微波波段 " + band.name + " 的物理参数超出有效范围");
            config.microwaveBands.push_back(std::move(band));
        }
        // 没有显式 bands 时按传感器预设 microwave.preset 展开（缺省或未知预设回退 STREAM 三锚点并写 warning，不中止）。
        if (config.microwaveBands.empty()) {
            const std::string presetKey = microwave.GetString("preset", "");
            const auto& table = passiveMicrowavePresets();
            const MicrowaveSensorPreset* preset = presetKey.empty() ? nullptr : findMicrowavePreset(table, presetKey);
            if (!preset) {
                preset = &table.front();
                config.optionWarnings.push_back(presetKey.empty()
                    ? "微波已启用但没有 bands 和 preset，按 STREAM 三锚点（1.41 / 6.925 / 10.65 GHz）模拟"
                    : "未知的被动微波预设 microwave.preset=\"" + presetKey + "\"，已回退 STREAM 三锚点；可用：" + microwavePresetKeyList(table));
            }
            for (const auto& ch : preset->channels) {
                MicrowaveBand band;
                band.name = ch.name;
                band.frequencyGHz = ch.frequencyGHz;
                band.clayFraction = defaultClay;
                band.roughnessRmsMm = defaultRms;
                band.correlationLengthMm = defaultCorr;
                band.omega = defaultOmega;
                band.bFactor = defaultB;
                band.vwcPerLai = defaultVwcPerLai;
                band.maxVwc = defaultMaxVwc;
                config.microwaveBands.push_back(std::move(band));
            }
        }
        if (config.microwaveBands.empty()) throw std::runtime_error("已启用微波模拟但没有波段");
        if (config.microwaveBands.size() > static_cast<size_t>(kMaxMicrowaveBands))
            throw std::runtime_error("微波波段不能超过 " + std::to_string(kMaxMicrowaveBands) + " 个");
    }
    if (config.radarEnabled) {
        const auto rdNumber = [](const CPLJSONObject& parent, const char* primary, const char* alias, double fallback, const std::string& path, bool* wasGiven = nullptr) {
            if (wasGiven) *wasGiven = false;
            if (given(parent, primary)) {
                if (wasGiven) *wasGiven = true;
                return numberOr(parent, primary, fallback, path);
            }
            if (alias && given(parent, alias)) {
                if (wasGiven) *wasGiven = true;
                return numberOr(parent, alias, fallback, path);
            }
            return fallback;
        };
        double defaultRms = kDefaultRadarRmsMm;
        const char* rmsKey = given(radar, "roughnessRmsMm") ? "roughnessRmsMm" : (given(radar, "roughness_rms_mm") ? "roughness_rms_mm" : nullptr);
        if (rmsKey) {
            const auto obj = radar.GetObj(rmsKey);
            if (obj.GetType() == CPLJSONObject::Type::Object) {
                config.radarRms = inputField(radar, rmsKey);
                if (!config.radarRms.fromFile() && std::isfinite(config.radarRms.value)) {
                    if (config.radarRms.value < 0.0 || config.radarRms.value > 10000.0)
                        throw std::runtime_error("radar." + std::string(rmsKey) + " 须在 0–10000 mm 之间");
                    defaultRms = config.radarRms.value;
                }
            } else {
                const double v = numberOr(radar, rmsKey, kDefaultRadarRmsMm, "radar." + std::string(rmsKey));
                if (!std::isfinite(v) || v < 0.0 || v > 10000.0)
                    throw std::runtime_error("radar." + std::string(rmsKey) + " 须在 0–10000 mm 之间");
                defaultRms = v;
                config.radarRms.value = v;
            }
        }
        const double defaultACo = rdNumber(radar, "wcmACo", "wcm_a_co", kDefaultRadarWcmACo, "radar.wcmACo");
        const double defaultACross = rdNumber(radar, "wcmACross", "wcm_a_cross", kDefaultRadarWcmACross, "radar.wcmACross");
        const double defaultB = rdNumber(radar, "wcmB", "wcm_b", kDefaultRadarWcmB, "radar.wcmB");
        const double defaultVwcPerLai = rdNumber(radar, "vwcPerLai", "vwc_per_lai", kDefaultRadarVwcPerLai, "radar.vwcPerLai");
        const double defaultMaxVwc = rdNumber(radar, "maxVwc", "max_vwc", kDefaultRadarMaxVwc, "radar.maxVwc");
        const double defaultWind = rdNumber(radar, "waterWindMs", "water_wind_ms", kDefaultRadarWaterWindMs, "radar.waterWindMs",
                                            &config.radarWaterWindGiven);
        config.radarWaterSalinityPsu = rdNumber(radar, "waterSalinityPsu", "water_salinity_psu", kDefaultWaterSalinityPsu,
                                                "radar.waterSalinityPsu");
        if (!std::isfinite(config.radarWaterSalinityPsu) || config.radarWaterSalinityPsu < 0.0 || config.radarWaterSalinityPsu > 45.0)
            throw std::runtime_error("radar.waterSalinityPsu 须在 0–45 psu 之间");
        if (given(radar, "looks")) {
            const double looks = numberOr(radar, "looks", 0.0, "radar.looks");
            if (!std::isfinite(looks) || looks < 0.0 || looks > 64.0)
                throw std::runtime_error("radar.looks 须在 0–64 之间");
            config.radarLooks = static_cast<int>(std::lround(looks));
        }
        if (!std::isfinite(defaultACo) || defaultACo < 0.0 || defaultACo > 10.0 ||
            !std::isfinite(defaultACross) || defaultACross < 0.0 || defaultACross > 10.0 ||
            !std::isfinite(defaultB) || defaultB < 0.0 || defaultB > 100.0 ||
            !std::isfinite(defaultVwcPerLai) || defaultVwcPerLai < 0.0 || defaultVwcPerLai > 100.0 ||
            !std::isfinite(defaultMaxVwc) || defaultMaxVwc < 0.0 || defaultMaxVwc > 1000.0 ||
            !std::isfinite(defaultWind) || defaultWind < 0.0 || defaultWind > 60.0)
            throw std::runtime_error("radar 全局物理参数超出有效范围");
        const auto array = radar.GetArray("bands");
        for (int index = 0; index < array.Size(); ++index) {
            const auto item = array[index];
            std::string name = item.GetString("name", "SAR" + std::to_string(index + 1));
            for (auto& c : name) if (c == ',' || c == '{' || c == '}' || c == '\r' || c == '\n') c = ' ';
            const std::string ctx = "radar.bands[" + std::to_string(index) + "]";
            double freq = NAN;
            if (given(item, "frequencyGHz")) freq = numberOr(item, "frequencyGHz", NAN, ctx + ".frequencyGHz");
            else if (given(item, "center_frequency_ghz")) freq = numberOr(item, "center_frequency_ghz", NAN, ctx + ".center_frequency_ghz");
            else if (given(item, "center")) freq = numberOr(item, "center", NAN, ctx + ".center");
            else if (given(item, "frequency")) freq = numberOr(item, "frequency", NAN, ctx + ".frequency");
            if (!std::isfinite(freq) || freq < kRadarFreqMinGHz || freq > kRadarFreqMaxGHz)
                throw std::runtime_error("主动微波波段 " + name + " 的中心频率须在 " + std::to_string(kRadarFreqMinGHz) + "–" + std::to_string(kRadarFreqMaxGHz) + " GHz");
            RadarBand band;
            band.name = std::move(name);
            band.frequencyGHz = freq;
            band.roughnessRmsMm = rdNumber(item, "roughnessRmsMm", "roughness_rms_mm", defaultRms, ctx + ".roughnessRmsMm", &band.rmsOverride);
            band.wcmACo = rdNumber(item, "wcmACo", "wcm_a_co", defaultACo, ctx + ".wcmACo");
            band.wcmACross = rdNumber(item, "wcmACross", "wcm_a_cross", defaultACross, ctx + ".wcmACross");
            band.wcmB = rdNumber(item, "wcmB", "wcm_b", defaultB, ctx + ".wcmB");
            band.vwcPerLai = rdNumber(item, "vwcPerLai", "vwc_per_lai", defaultVwcPerLai, ctx + ".vwcPerLai");
            band.maxVwc = rdNumber(item, "maxVwc", "max_vwc", defaultMaxVwc, ctx + ".maxVwc");
            band.waterWindMs = rdNumber(item, "waterWindMs", "water_wind_ms", defaultWind, ctx + ".waterWindMs", &band.windOverride);
            band.windOverride = band.windOverride || config.radarWaterWindGiven;
            if (!std::isfinite(band.roughnessRmsMm) || band.roughnessRmsMm < 0.0 || band.roughnessRmsMm > 10000.0 ||
                !std::isfinite(band.wcmACo) || band.wcmACo < 0.0 || band.wcmACo > 10.0 ||
                !std::isfinite(band.wcmACross) || band.wcmACross < 0.0 || band.wcmACross > 10.0 ||
                !std::isfinite(band.wcmB) || band.wcmB < 0.0 || band.wcmB > 100.0 ||
                !std::isfinite(band.vwcPerLai) || band.vwcPerLai < 0.0 || band.vwcPerLai > 100.0 ||
                !std::isfinite(band.maxVwc) || band.maxVwc < 0.0 || band.maxVwc > 1000.0 ||
                !std::isfinite(band.waterWindMs) || band.waterWindMs < 0.0 || band.waterWindMs > 60.0)
                throw std::runtime_error("主动微波波段 " + band.name + " 的物理参数超出有效范围");
            config.radarBands.push_back(std::move(band));
        }
        // 没有显式 bands 时按传感器预设 radar.preset 展开（缺省或未知预设回退 Sentinel-1 C 波段并写 warning，不中止）。
        if (config.radarBands.empty()) {
            const std::string presetKey = radar.GetString("preset", "");
            const auto& table = radarPresets();
            const MicrowaveSensorPreset* preset = presetKey.empty() ? nullptr : findMicrowavePreset(table, presetKey);
            if (!preset) {
                preset = &table.front();
                config.optionWarnings.push_back(presetKey.empty()
                    ? "主动微波已启用但没有 bands 和 preset，按 Sentinel-1 C 波段（5.405 GHz）模拟"
                    : "未知的主动微波预设 radar.preset=\"" + presetKey + "\"，已回退 Sentinel-1；可用：" + microwavePresetKeyList(table));
            }
            for (const auto& ch : preset->channels) {
                RadarBand band;
                band.name = ch.name;
                band.frequencyGHz = ch.frequencyGHz;
                band.roughnessRmsMm = defaultRms;
                band.wcmACo = defaultACo;
                band.wcmACross = defaultACross;
                band.wcmB = defaultB;
                band.vwcPerLai = defaultVwcPerLai;
                band.maxVwc = defaultMaxVwc;
                band.waterWindMs = defaultWind;
                band.windOverride = config.radarWaterWindGiven;
                config.radarBands.push_back(std::move(band));
            }
        }
        if (config.radarBands.empty()) throw std::runtime_error("已启用主动微波模拟但没有波段");
        if (config.radarBands.size() > static_cast<size_t>(kMaxRadarBands))
            throw std::runtime_error("主动微波波段不能超过 " + std::to_string(kMaxRadarBands) + " 个");
    }

    // 步骤 5a：可选大气传输配置 atmosphere（复用三维引擎的 SMLUT001 二进制或 CSV 查找表）。
    const auto atmosphere = root.GetObj("atmosphere");
    if (atmosphere.IsValid() && atmosphere.GetType() == CPLJSONObject::Type::Object) {
        auto& atm = config.atmosphere;
        atm.enabled = atmosphere.GetBool("enabled", false);
        const std::string lut = atmosphere.GetString("lutFile", "");
        if (!lut.empty()) atm.lutFile = pathFromUtf8(inputFile(lut));
        atm.model = atmosphere.GetString("model", "midlatitude-summer");
        atm.aerosol = atmosphere.GetString("aerosol", "rural");
        // 2026-12-15：范围取 atmosphere_lut_core.h 的 atmosphere_range（与三维引擎、JS、Python 同一组值）。
        atm.waterVapor = atmosphere_range::clampWaterVapor(numberOr(atmosphere, "waterVapor", 2.0, "atmosphere.waterVapor"));
        atm.visibility = atmosphere_range::clampVisibility(numberOr(atmosphere, "visibility", 23.0, "atmosphere.visibility"));
        atm.sensorAltitude = std::max(0.0, numberOr(atmosphere, "sensorAltitude", 705000.0, "atmosphere.sensorAltitude"));
    }
    // 步骤 5b：微波大气（被动 TOA 亮温 / 主动双程衰减）。与光学同一 atmosphere 节、同一 enabled / model / waterVapor /
    //          sensorAltitude；微波专有键（云液水等）不在界面体现，只在配置里给出。仅在启用被动或主动微波时生效。
    if (config.microwaveEnabled || config.radarEnabled) {
        auto& mwa = config.microwaveAtmosphere;
        mwa.enabled = config.atmosphere.enabled;
        mwa.model = config.atmosphere.model;
        mwa.waterVapor = config.atmosphere.waterVapor;
        mwa.sensorAltitudeM = config.atmosphere.sensorAltitude;
        if (mwa.enabled) {
            bool known = true;
            microwaveStandardAtmosphere(mwa.model, &known);
            if (!known) config.optionWarnings.push_back("微波大气：未知的 atmosphere.model=\"" + mwa.model +
                                                        "\"，按 midlatitude-summer 剖面计算（可用 midlatitude-summer / midlatitude-winter / tropical）");
            const auto mwaNumber = [&](const char* key, double fallback, double lo, double hi, bool* wasGiven = nullptr) {
                if (wasGiven) *wasGiven = false;
                if (!given(atmosphere, key)) return fallback;
                const double v = numberOr(atmosphere, key, fallback, std::string("atmosphere.") + key);
                if (!std::isfinite(v) || v < lo || v > hi)
                    throw std::runtime_error(std::string("atmosphere.") + key + " 须在 " + std::to_string(lo) + "–" + std::to_string(hi) + " 之间");
                if (wasGiven) *wasGiven = true;
                return v;
            };
            mwa.surfaceTemperatureK = mwaNumber("surfaceTemperatureK", mwa.surfaceTemperatureK, 180.0, 340.0,
                                                &config.microwaveAtmosphereTemperatureGiven);
            mwa.surfacePressureHpa = mwaNumber("surfacePressureHpa", mwa.surfacePressureHpa, 300.0, 1100.0,
                                               &config.microwaveAtmospherePressureGiven);
            mwa.surfaceAltitudeM = mwaNumber("surfaceAltitudeM", mwa.surfaceAltitudeM, -500.0, 8000.0,
                                             &config.microwaveAtmosphereAltitudeGiven);
            mwa.cloudLiquidWater = mwaNumber("cloudLiquidWater", mwa.cloudLiquidWater, 0.0, 10.0);
            mwa.cloudBaseKm = mwaNumber("cloudBaseKm", mwa.cloudBaseKm, 0.0, 15.0);
            mwa.cloudTopKm = mwaNumber("cloudTopKm", mwa.cloudTopKm, 0.0, 16.0);
            if (mwa.cloudTopKm <= mwa.cloudBaseKm) {
                config.optionWarnings.push_back("微波大气：cloudTopKm 不高于 cloudBaseKm，云顶按云底 + 1 km 计算");
                mwa.cloudTopKm = mwa.cloudBaseKm + 1.0;
            }
        }
    }

    // 步骤 6：反演设置。target = none / lst / lsct；启用时读取 1–32 个热红外观测
    //         （波长 3–20 μm，σ 0–10 K）、掩膜、先验 sd（0.1–100 K）与相关系数（0–0.95）、
    //         发射率误差（0–0.1）、窗口（1–9 的奇数）、最大迭代（1–100）。
    const auto inversion = root.GetObj("inversion");
    if (inversion.IsValid() && inversion.GetType() == CPLJSONObject::Type::Object) {
        const auto target = inversion.GetString("target", "none");
        if (target == "lst") config.inversion.target = InversionTarget::Lst;
        else if (target == "lsct") config.inversion.target = InversionTarget::Lsct;
        else if (target == "lai" || target == "cab" || target == "biochem") {
            config.retrieveCab = target == "cab";
            config.retrieveBiochem = target == "biochem";
            config.opticalInversionReflectance = inputFile(inversion.GetString("reflectance"));
            config.opticalInversionMask = inputField(inversion, "laiMask");
            if (config.opticalInversionReflectance.empty()) throw std::runtime_error("光学反演缺少地表反射率栅格");
            if (config.opticalBands.size() < 2) throw std::runtime_error("光学反演至少需要两个波段");
            if (config.retrieveCab) {
                if (!config.lai.present()) throw std::runtime_error("叶绿素反演需要给定 LAI");
                if (std::none_of(config.opticalBands.begin(), config.opticalBands.end(),
                    [](const SpectralBand& band) { return band.center >= 500 && band.center <= 750; }))
                    throw std::runtime_error("叶绿素反演至少需要一个 500–750 nm 光学波段");
                config.libertyForNeedleleaf = false;
            }
            if (config.retrieveBiochem) {
                config.libertyForNeedleleaf = false;
                config.biochemSigmaReflectance = std::clamp(inversion.GetDouble("sigmaReflectance", 0.015), 1e-4, 0.5);
                const auto paramList = inversion.GetArray("parameters");
                if (paramList.IsValid() && paramList.Size() > 0) {
                    for (int i = 0; i < paramList.Size(); ++i) {
                        const std::string p = paramList[i].ToString();
                        if (p == "lai" || p == "cab" || p == "car" || p == "anth" || p == "cw" || p == "cdm" || p == "n")
                            config.biochemParameters.push_back(p);
                        else
                            throw std::runtime_error("biochem 反演不支持参数：" + p + "（可选 lai、cab、car、anth、cw、cdm、n）");
                    }
                }
                if (config.biochemParameters.empty())
                    config.biochemParameters = {"lai", "cab", "cw", "cdm"};
            }
            if (modeName == "pixeleb" || root.GetObj("temperature").GetString("mode", "rt") != "rt")
                throw std::runtime_error("光学反演使用 pixelrt 运行入口");
        } else if (target != "none") throw std::runtime_error("inversion.target 须为 lst、lsct、lai、cab、biochem 或 none");
    }
    if (config.inversion.enabled()) {
        auto& inv = config.inversion;
        const auto list = inversion.GetArray("observations");
        if (list.Size() < 1) throw std::runtime_error("反演至少需要一个热红外观测");
        if (list.Size() > 32) throw std::runtime_error("反演观测不能超过 32 个");
        for (int index = 0; index < list.Size(); ++index) {
            const auto item = list[index];
            InversionObservation observation;
            observation.name = item.GetString("name", "obs" + std::to_string(index + 1));
            const auto kind = item.GetString("kind", "brightness");
            if (kind == "lst") observation.kind = ObservationKind::Lst;
            else if (kind != "brightness") throw std::runtime_error("观测 " + observation.name + " 的类型须为 brightness 或 lst");
            observation.value = inputField(item, "value");
            if (!observation.value.present()) throw std::runtime_error("观测 " + observation.name + " 缺少亮温栅格或常数");
            // 2026-12-08 参数统一：LST 观测缺波长时取代表波长 10.5 µm（与服务端、同化 lstWavelengthUm 相同）；亮温观测仍须给出。
            // A3-10：波长合法范围统一取 config.h 常量（3.0–20.0 μm）。
            observation.wavelength = item.GetDouble("wavelength", observation.kind == ObservationKind::Lst ? kDefaultLstWavelengthUm : NAN);
            if (!(observation.wavelength >= kThermalWavelengthMinUm && observation.wavelength <= kThermalWavelengthMaxUm))
                throw std::runtime_error("观测 " + observation.name + " 的波长须在 3–20 μm");
            // 2026-12-08 参数统一：σ 缺省按观测类型取，与同化相同（LST 1 K、亮温 0.5 K）；下限 0.01 K 与服务端相同。
            observation.sigma = item.GetDouble("sigma", observation.kind == ObservationKind::Lst ? kDefaultSigmaLstK : kDefaultSigmaBrightnessK);
            if (!(observation.sigma >= 0.01 && observation.sigma <= 10))
                throw std::runtime_error("观测 " + observation.name + " 的误差 σ 须在 0.01–10 K");
            observation.vza = inputField(item, "vza");
            observation.vaa = inputField(item, "vaa");
            inv.observations.push_back(observation);
        }
        inv.mask = inputField(inversion, "mask");
        const auto prior = inversion.GetObj("prior");
        if (prior.IsValid() && prior.GetType() == CPLJSONObject::Type::Object) {
            inv.priorSd = prior.GetDouble("sd", kDefaultTemperaturePriorSd);
            inv.priorCorrelation = prior.GetDouble("correlation", kDefaultTemperatureCorrelation);
        }
        inv.emissivitySd = inversion.GetDouble("emissivitySd", 0.01);
        inv.window = inversion.GetInteger("window", kDefaultInversionWindow);
        inv.maxIterations = inversion.GetInteger("maxIterations", 20);
        if (!(inv.priorSd >= 0.1 && inv.priorSd <= 100)) throw std::runtime_error("背景场误差 prior.sd 须在 0.1–100 K");
        if (!(inv.priorCorrelation >= 0 && inv.priorCorrelation <= 0.95)) throw std::runtime_error("背景场相关系数须在 0–0.95");
        if (!(inv.emissivitySd >= 0 && inv.emissivitySd <= 0.1)) throw std::runtime_error("发射率误差须在 0–0.1");
        if (inv.window < 1 || inv.window > 9 || inv.window % 2 == 0) throw std::runtime_error("反演窗口须为 1–9 的奇数");
        if (inv.maxIterations < 1 || inv.maxIterations > 100) throw std::runtime_error("反演迭代次数须在 1–100");
    }
    // 步骤 7：同化设置。observation = brightness / lst / components / none；
    //         启用时必须给 data；不确定度（uncertainty）与协方差（covariance）二选一；
    //         各 sigma 须为有限正数；lstWavelengthUm 须在 [3, 20] μm（A3-10 与热红外/反演统一）；
    //         rejectQaBits 须为 uint16 位掩码；观测层级只支持 canopy（亮温）/ surface（其他），
    //         不支持 TOA；sourceIds / priorSourceIds 为来源标识字符串数组。
    const auto assimilation = root.GetObj("assimilation");
    if (assimilation.IsValid() && assimilation.GetType() == CPLJSONObject::Type::Object) {
        auto& as = config.assimilation;
        as.joint = assimilation.GetBool("joint", false);
        const auto observation = assimilation.GetString("observation", "none");
        if (observation == "brightness") as.observation = AssimilationObservation::Brightness;
        else if (observation == "lst") as.observation = AssimilationObservation::Lst;
        else if (observation == "components") as.observation = AssimilationObservation::Components;
        else if (observation != "none") throw std::runtime_error("assimilation.observation 须为 brightness、lst、components 或 none");
        if (as.joint && !as.enabled()) throw std::runtime_error("协同同化需要热红外观测");
        if (as.enabled()) {
            as.data = inputFile(assimilation.GetString("data", ""));
            if (as.data.empty()) throw std::runtime_error("同化需要观测数据文件");
            as.optical = inputFile(assimilation.GetString("optical", ""));
            if (as.joint && as.optical.empty()) throw std::runtime_error("协同同化需要光学反射率观测");
            as.uncertainty = inputFile(assimilation.GetString("uncertainty", ""));
            as.covariance = inputFile(assimilation.GetString("covariance", ""));
            if (!as.uncertainty.empty() && !as.covariance.empty())
                throw std::runtime_error("supply assimilation uncertainty or covariance, not both");
            as.qa = inputFile(assimilation.GetString("qa", ""));
            as.opticalUncertainty = inputFile(assimilation.GetString("opticalUncertainty", ""));
            as.opticalQa = inputFile(assimilation.GetString("opticalQa", ""));
            // 局部函数：读取必须为有限正数的 assimilation 字段，类型不是数值或值非正则抛异常。
            const auto positive = [&](const char* key, double fallback) {
                const auto field = assimilation.GetObj(key);
                if (field.IsValid() && field.GetType() != CPLJSONObject::Type::Integer &&
                    field.GetType() != CPLJSONObject::Type::Long && field.GetType() != CPLJSONObject::Type::Double)
                    throw std::runtime_error(std::string(key) + " must be numeric");
                const double value = assimilation.GetDouble(key, fallback);
                if (!std::isfinite(value) || value <= 0)
                    throw std::runtime_error(std::string("assimilation.") + key + " must be finite and positive");
                return value;
            };
            as.sigmaBrightnessK = positive("sigmaBrightnessK", as.sigmaBrightnessK);
            as.sigmaLstK = positive("sigmaLstK", as.sigmaLstK);
            as.sigmaComponentK = positive("sigmaComponentK", as.sigmaComponentK);
            as.sigmaReflectance = positive("sigmaReflectance", as.sigmaReflectance);
            as.lstWavelengthUm = positive("lstWavelengthUm", as.lstWavelengthUm);
            // A3-10：同化 LST 代表波长与热红外波段、反演观测统一为 [kThermalWavelengthMinUm, kThermalWavelengthMaxUm]（3.0–20.0 μm）。
            if (as.lstWavelengthUm < kThermalWavelengthMinUm || as.lstWavelengthUm > kThermalWavelengthMaxUm)
                throw std::runtime_error("assimilation.lstWavelengthUm must be in [3, 20] um");
            const double rejectBits = assimilation.GetDouble("rejectQaBits", as.rejectQaBits);
            if (!std::isfinite(rejectBits) || rejectBits < 0 || rejectBits > 65535 || std::floor(rejectBits) != rejectBits)
                throw std::runtime_error("assimilation.rejectQaBits must be a uint16 bit mask");
            as.rejectQaBits = static_cast<unsigned>(rejectBits);
            const double adoptBits = assimilation.GetDouble("adoptRejectBits", as.adoptRejectBits);
            if (!std::isfinite(adoptBits) || adoptBits < 0 || adoptBits > 65535 || std::floor(adoptBits) != adoptBits)
                throw std::runtime_error("assimilation.adoptRejectBits must be a uint16 bit mask");
            as.adoptRejectBits = static_cast<unsigned>(adoptBits);
            const std::string expectedLevel = as.observation == AssimilationObservation::Brightness ? "canopy" : "surface";
            as.observationLevel = assimilation.GetString("observationLevel", expectedLevel);
            if (as.observationLevel != expectedLevel)
                throw std::runtime_error("assimilation.observationLevel must be " + expectedLevel + "; TOA is unsupported");
            const auto sources = [&](const char* key) {
                std::vector<std::string> result;
                const auto field = assimilation.GetObj(key);
                if (field.IsValid() && field.GetType() != CPLJSONObject::Type::Array)
                    throw std::runtime_error(std::string(key) + " must be an array of source IDs");
                const auto array = assimilation.GetArray(key);
                for (int i = 0; i < array.Size(); ++i) {
                    if (array[i].GetType() != CPLJSONObject::Type::String || array[i].ToString().empty())
                        throw std::runtime_error(std::string(key) + " must contain nonempty source IDs");
                    result.push_back(array[i].ToString());
                }
                return result;
            };
            as.sourceIds = sources("sourceIds");
            as.priorSourceIds = sources("priorSourceIds");
            for (const auto& id : as.sourceIds)
                if (std::find(as.priorSourceIds.begin(), as.priorSourceIds.end(), id) != as.priorSourceIds.end())
                    throw std::runtime_error("assimilation source IDs overlap the prior source IDs");
            // 步骤 7a：附加观测视角（最多 16 个，仅用于亮温同化）；每个视角须给出亮温文件与 VZA/VAA，
            //         且同一文件不得在多个视角中重复计入（以规范化路径和 equivalent 判重）。
            const auto views = assimilation.GetArray("views");
            std::vector<std::filesystem::path> observationFiles{std::filesystem::absolute(pathFromUtf8(as.data)).lexically_normal()};
            if (views.IsValid()) {
                if (views.Size() > 16) throw std::runtime_error("同化的附加观测视角不能超过 16 个");
                if (views.Size() > 0 && as.observation != AssimilationObservation::Brightness)
                    throw std::runtime_error("附加观测视角只用于同化亮温");
                for (int index = 0; index < views.Size(); ++index) {
                    const auto item = views[index];
                    AssimilationView view;
                    view.data = inputFile(item.GetString("data", ""));
                    if (!view.data.empty()) {
                        const auto path = std::filesystem::absolute(pathFromUtf8(view.data)).lexically_normal();
                        for (const auto& previous : observationFiles) {
                            std::error_code error;
                            if (path == previous || std::filesystem::equivalent(path, previous, error))
                                throw std::runtime_error("a brightness file cannot be counted in multiple views");
                        }
                        observationFiles.push_back(path);
                    }
                    view.uncertainty = inputFile(item.GetString("uncertainty", ""));
                    view.qa = inputFile(item.GetString("qa", ""));
                    view.vza = inputField(item, "vza");
                    view.vaa = inputField(item, "vaa");
                    if (view.data.empty() || !view.vza.present() || !view.vaa.present())
                        throw std::runtime_error("附加观测视角 " + std::to_string(index + 1) + " 需要亮温文件与 VZA/VAA");
                    as.views.push_back(view);
                }
            }
            // 步骤 7b：一致性检查：亮温同化需热红外波段；光学观测需光学波段；同化与反演互斥。
            if (as.observation == AssimilationObservation::Brightness && !config.thermalEnabled)
                throw std::runtime_error("同化亮温需要启用热红外波段（观测文件每个波段对应一个热红外波段）");
            if (!as.optical.empty() && !config.opticalEnabled)
                throw std::runtime_error("光学反射率观测需要启用光学波段（文件每个波段对应一个光学波段）");
            if (config.inversion.enabled() || !config.opticalInversionReflectance.empty()) throw std::runtime_error("同化与单独的温度反演（inversion）不能同时使用");
        }
    }
    // 至少要有一项任务：光学模拟、热红外模拟、被动微波模拟、主动微波模拟、反演或同化。
    if (!config.opticalEnabled && !config.thermalEnabled && !config.microwaveEnabled && !config.radarEnabled && !config.inversion.enabled() && !config.assimilation.enabled())
        throw std::runtime_error("请至少启用光学、热红外、微波、主动雷达模拟、反演或同化");

    // 步骤 8：温度来源 temperature.mode：eb（能量平衡，读气象强迫与 energy 参数）
    //         或 rt（直接给定四个组分温度）。
    const auto temperature = root.GetObj("temperature");
    const auto mode = temperature.GetString("mode", modeName == "pixeleb" ? "eb" : "rt");
    if (config.assimilation.joint && mode != "eb") throw std::runtime_error("协同同化需要 PixelEB 能量平衡背景场");
    if (seproject && ((modeName == "pixeleb" && mode != "eb") || (modeName == "pixelrt" && mode != "rt")))
        throw std::invalid_argument("temperature.mode conflicts with modes." + modeName);
    if (mode == "eb") {
        config.mode = TemperatureMode::Eb;
        // 步骤 8a：EB 气象强迫：网格形态需要数据包（pack 或旧的 era5.pack），站点形态需要站点 CSV 或
        //         元数据中登记的站点文件；元数据可为预设名、文件路径或内联 JSON 对象，
        //         提前解析以便在读栅格之前就报错。
        // Weather forcing (docs/forcing-metadata.md 8): temperature.forcing {pack, files, metadata} or the older era5.pack;
        // temperature.forcingMetadata is shorthand for forcing.metadata.
        const auto forcing = temperature.GetObj("forcing");
        std::string pack = forcing.GetString("pack", "");
        if (pack.empty()) pack = temperature.GetObj("era5").GetString("pack", "");
        config.era5Pack = pathFromUtf8(inputFile(pack));
        config.forcingBaseDir = projectDirectory;
        auto metadata = forcing.GetObj("metadata");
        if (!metadata.IsValid()) metadata = temperature.GetObj("forcingMetadata");
        if (metadata.IsValid()) {
            if (metadata.GetType() == CPLJSONObject::Type::String) config.forcingMetadata = metadata.ToString();
            else if (metadata.GetType() == CPLJSONObject::Type::Object) config.forcingMetadata = metadata.Format(CPLJSONObject::PrettyFormat::Plain);
            else throw std::runtime_error("temperature.forcing.metadata 须为预设名、元数据文件路径或元数据对象");
        }
        const auto files = forcing.GetArray("files");
        for (int index = 0; index < files.Size(); ++index)
            config.forcingFiles.push_back(pathFromUtf8(inputFile(files[index].ToString())));
        bool stationForm = false;
        // 2026-12-09 方法选项（决定 #4）：缺 L↓ 时的晴空式 temperature.energy.longwaveFallback（prata 推荐 | brutsaert | swinbank | none），
        // 优先于强迫元数据的旧键 variables.longwaveDown.fallback（见 forcing_metadata.cpp applyLongwaveFallback）。在这里先读，
        // 以便下面的元数据校验就按最终取值判断（none 而元数据没有长波 → 报错，保持原义）。
        config.longwaveFallback = readMethodOption<ue::LongwaveFallback>(temperature.GetObj("energy"), config, &config.longwaveFallbackSet);
        if (!config.forcingMetadata.empty()) {
            // Validated here so a wrong document fails before any raster is read; the data side is checked when the data open.
            ForcingMetadata resolved = resolveForcingMetadata(config.forcingMetadata, config.forcingBaseDir);
            ForcingIssues longwaveIssues;
            applyLongwaveFallback(resolved, config.longwaveFallbackSet ? ue::optionName(config.longwaveFallback) : "", longwaveIssues);
            if (!longwaveIssues.ok()) throw std::runtime_error(longwaveIssues.errorText());
            stationForm = resolved.station();
            if (stationForm && config.forcingFiles.empty() && resolved.stations.empty())
                throw std::runtime_error("气象强迫元数据 \"" + resolved.name + "\" 是站点形态，需要 temperature.forcing.files（站点 CSV）或元数据里登记的站点文件");
        }
        if (!stationForm && config.era5Pack.empty())
            throw std::runtime_error(config.forcingMetadata.empty() ? "EB 模式需要气象数据包" : "网格形态的气象强迫需要数据包（temperature.forcing.pack 或 temperature.era5.pack）");
        // 土壤水分来源：era5（强迫包提供）或 user（用户给定的 surface.soilMoisture）；
        // elevationCorrection 缺省开启（按 DEM 做高程订正，具体订正见使用方，待核对）。
        const auto source = temperature.GetObj("soilMoisture").GetString("source", "era5");
        if (source != "era5" && source != "user") throw std::runtime_error("土壤水分来源须为 era5 或 user");
        config.soilMoistureFromEra5 = source == "era5";
        config.elevationCorrection = temperature.GetBool("elevationCorrection", true);
        // 步骤 8b：EB 预热（spin-up）时次数 spinupHours：缺省 7，范围 0–240；
        //         非整数向上取整（减 1e-9 以免浮点误差多进一位）。
        // FIX(2026-11-21 B10, 2026-11-24): spin-up length = number of ERA5 hourly nodes before the overpass. Default 7:
        // the 2 m air temperature already constrains the result strongly, and 7 matches the 7 h surface heat history
        // TIRTEB keeps (so the history is full at the overpass). Counted in nodes relative to the overpass, never from a
        // fixed clock time (2026-11-21 used 24 h; the first version used 00 UTC of the overpass day).
        // A non-integer value is rounded up to whole nodes.
        const auto spinup = temperature.GetObj("spinupHours");
        if (spinup.IsValid() && spinup.GetType() != CPLJSONObject::Type::Integer &&
            spinup.GetType() != CPLJSONObject::Type::Long && spinup.GetType() != CPLJSONObject::Type::Double)
            throw std::runtime_error("temperature.spinupHours 须为数值（起转时次个数，缺省 7）");
        const double spinupValue = temperature.GetDouble("spinupHours", 7.0);
        if (!std::isfinite(spinupValue) || spinupValue < 0.0 || spinupValue > 240.0)
            throw std::runtime_error("temperature.spinupHours 须在 0–240 之间（起转时次个数，缺省 7）");
        config.spinupHours = static_cast<int>(std::ceil(spinupValue - 1e-9));
        // 步骤 8c：energy 子节：方案固定为 tirt；土壤热通量方法 surface/depth/direct；
        //         温度求解 robust/direct；漫射比例 diffuseFraction（-1 = Erbs 估算，否则 0–1）；
        //         土壤阻抗（constant 或 sellers 依湿度）；各物理参数缺省值对齐 TIRTEB
        //         （input_tirteb.csv），并做范围检查。
        const auto energy = temperature.GetObj("energy");
        // 方案只有 tirt。旧值 tirt-analytic（同一方案的旧名）忽略并写 warning（2026-12-06 审计 A10）；其他值仍报错。
        const auto scheme = energy.GetString("scheme", "tirt");
        if (scheme == "tirt-analytic")
            config.retiredOptionWarnings.push_back("temperature.energy.scheme = tirt-analytic 是 tirt 的旧名，已按 tirt 计算；该值已忽略");
        else if (scheme != "tirt") throw std::runtime_error("能量平衡方案须为 tirt");
        // 2026-12-09 方法选项（决定 #10）：soilHeatMethod 取 surface（推荐，缺省）| depth | direct，共用库解析
        // （fe/ve 的旧整数编码 1/2/0 也接受）；未知取值按 surface 并警告（原为报错）。
        switch (readMethodOption<ue::SoilHeatMethod>(energy, config)) {
            case ue::SoilHeatMethod::depth: config.soilHeatMethod = SoilHeatMethod::Depth; break;
            case ue::SoilHeatMethod::direct: config.soilHeatMethod = SoilHeatMethod::Direct; break;
            case ue::SoilHeatMethod::surface: default: config.soilHeatMethod = SoilHeatMethod::Surface; break;
        }
        const auto temperatureMethod = energy.GetString("temperatureMethod", "robust");
        if (temperatureMethod != "robust" && temperatureMethod != "direct")
            throw std::runtime_error("temperatureMethod 须为 robust 或 direct");
        config.robustTemperature = temperatureMethod == "robust";
        // 2026-12-09 方法选项（决定 #12）：直散拆分 diffuseSplit = erbs（推荐，缺字段即 erbs）| fixed，固定比例 diffuseFraction
        // （0–1，缺省 0.2）。旧写法：没有 diffuseSplit 时 diffuseFraction = −1 即 erbs，0–1 的数即 fixed（旧工程结果不变）。
        // 这是有意的缺省变化：原来什么都不写时按固定 0.2。有实测直散列时仍优先实测（pixel_forcing，未改）。
        const double fraction = numberOr(energy, "diffuseFraction", 0.2, "temperature.energy.diffuseFraction");
        if (!std::isfinite(fraction) || !(fraction == -1.0 || (fraction >= 0.0 && fraction <= 1.0)))
            throw std::runtime_error("diffuseFraction 须为 0 到 1 之间的数（固定比例，缺省 0.2；旧写法 -1 表示 Erbs）");
        const bool fractionGiven = given(energy, "diffuseFraction");
        if (optionText(energy, "diffuseSplit")) {
            config.diffuseSplit = readMethodOption<ue::DiffuseSplit>(energy, config);
            if (config.diffuseSplit == ue::DiffuseSplit::fixed && fraction < 0.0)
                config.optionWarnings.push_back("temperature.energy.diffuseSplit = fixed 而 diffuseFraction = -1（Erbs 的旧写法），已按固定比例 0.2 计算");
        } else if (fractionGiven) {
            config.diffuseSplit = fraction < 0.0 ? ue::DiffuseSplit::erbs : ue::DiffuseSplit::fixed;
            config.optionNotes.push_back("temperature.energy.diffuseFraction = " + std::to_string(fraction) + " 没有 diffuseSplit，按旧义读作 diffuseSplit = " +
                                         ue::optionName(config.diffuseSplit) + "（新工程请写 temperature.energy.diffuseSplit）");
        } else config.diffuseSplit = ue::optionRecommended<ue::DiffuseSplit>();
        config.diffuseFractionFixed = fraction >= 0.0 ? fraction : 0.2;
        config.diffuseFraction = config.diffuseSplit == ue::DiffuseSplit::erbs ? -1.0 : config.diffuseFractionFixed;
        config.enforceSolarLimit = energy.GetBool("enforceSolarLimit", true);
        // 2026-12-09 方法选项（决定 #8）：土壤表面阻抗方法 soilResistanceMethod = sellers（推荐）| constant，常数值仍为
        // soilResistance.value。旧写法 soilResistance.method 为别名；只写 value 不写方法时按旧义为 constant。
        // 只有写了方法（或只写 value）才覆盖地类表的阻抗方法；只有写了 value 才覆盖 soil.surfaceResistance。
        const auto resistance = energy.GetObj("soilResistance");
        const bool resistanceObject = resistance.IsValid() && resistance.GetType() == CPLJSONObject::Type::Object;
        bool resistanceMethodSet = false;
        const ue::SoilResistanceMethod resistanceMethod = readMethodOption<ue::SoilResistanceMethod>(
            energy, config, &resistanceMethodSet, resistanceObject ? &resistance : nullptr, "method", "temperature.energy.soilResistance.method");
        if (resistanceObject) {
            // FIX(2026-11-21 B-S1): the value replaces fixedResistance of every soil class (image.cpp buildSurface),
            // so it gets the class-table rule (> 0, classes.cpp) plus a type check and a physical upper bound; 0 or a
            // negative value used to reach the latent-heat resistance unchecked.
            const auto valueField = resistance.GetObj("value");
            if (valueField.IsValid() && valueField.GetType() != CPLJSONObject::Type::Integer &&
                valueField.GetType() != CPLJSONObject::Type::Long && valueField.GetType() != CPLJSONObject::Type::Double)
                throw std::runtime_error("soilResistance.value 须为数值（s m⁻¹）");
            config.soilResistance = numberOr(resistance, "value", 200.0, "soilResistance.value");
            if (!std::isfinite(config.soilResistance) || !(config.soilResistance > 0.0) || config.soilResistance > 1.0e5)
                throw std::runtime_error("soilResistance.value 须在 (0, 100000] s m⁻¹ 之间（土壤表面阻抗，TIRTEB 默认 200），当前为 " +
                                         std::to_string(config.soilResistance));
            config.soilResistanceValueSet = given(resistance, "value");
        }
        if (resistanceMethodSet) {
            config.soilResistanceMethodSet = true;
            config.soilResistanceFromMoisture = resistanceMethod == ue::SoilResistanceMethod::sellers;
        } else if (config.soilResistanceValueSet) {
            // 2026-12-03 (2.2.0): a value given without a method keeps its old meaning (constant).
            config.soilResistanceMethodSet = true;
            config.soilResistanceFromMoisture = false;
            config.optionNotes.push_back("temperature.energy.soilResistance 只写了 value，按旧义读作 soilResistanceMethod = constant");
        }
        // 以下参数缺省值：stomatalG0 0.01、minWindSpeed 0.05 m s-1、maxAerodynamicResistance 400 s m-1
        // （<=0 表示不限幅）、referenceHeight 15 m（2026-12-08 起只在写了时覆盖地类表 atmosphere.referenceHeight）、heatRoughnessKb -1（<=0 按公式：2026-12-08 公式统一，规范 §4）、
        // 发射率 土壤 0.955 / 叶 = 地类 1 − reflTir − transTir（内置 0.975，2026-12-08 起与成像共用）、土壤导热率 1.55、体积热容 1.298e6（这两项 2026-12-08 起只在写了时覆盖地类表 soil.*）、
        // soilHeatFraction 0.35（2026-11-28 由 0.25 统一）、光谱分组宽度 50 nm、最大迭代 50。
        config.stomatalG0 = numberOr(energy, "stomatalG0", 0.01, "temperature.energy.stomatalG0");
        config.minWindSpeed = numberOr(energy, "minWindSpeed", 0.05, "temperature.energy.minWindSpeed");
        config.maxAerodynamicResistance = numberOr(energy, "maxAerodynamicResistance", 400.0, "temperature.energy.maxAerodynamicResistance");
        config.referenceHeight = numberOr(energy, "referenceHeight", 15.0, "temperature.energy.referenceHeight");
        config.referenceHeightSet = given(energy, "referenceHeight");
        config.heatRoughnessKb = numberOr(energy, "heatRoughnessKb", -1.0, "temperature.energy.heatRoughnessKb");
        if (!std::isfinite(config.heatRoughnessKb))
            throw std::runtime_error("heatRoughnessKb 须为数值（heatRoughnessMethod = constant 时的 kB⁻¹，0–25）");
        // 2026-12-09 方法选项（决定 #2）：kB⁻¹ 方法 heatRoughnessMethod = formula（推荐）| constant。上限三引擎统一 25：
        // 超出时夹到 25 并警告（原 st 上限 20、超出报错）。没写方法键而 heatRoughnessKb > 0 → constant（旧义：全局覆盖）。
        if (config.heatRoughnessKb > ue::kKbMax) {
            config.optionWarnings.push_back("temperature.energy.heatRoughnessKb = " + std::to_string(config.heatRoughnessKb) +
                                            " 超过上限 25，已按 25 计算");
            config.heatRoughnessKb = ue::kKbMax;
        }
        config.heatRoughnessMethod = readMethodOption<ue::HeatRoughnessMethod>(energy, config, &config.heatRoughnessMethodSet);
        if (!config.heatRoughnessMethodSet && config.heatRoughnessKb > 0.0) {
            config.heatRoughnessMethod = ue::HeatRoughnessMethod::constant;
            config.optionNotes.push_back("temperature.energy.heatRoughnessKb > 0 而没有 heatRoughnessMethod，按旧义读作 heatRoughnessMethod = constant");
        }
        if (config.heatRoughnessMethodSet && config.heatRoughnessMethod == ue::HeatRoughnessMethod::formula && config.heatRoughnessKb > 0.0)
            config.optionWarnings.push_back("temperature.energy.heatRoughnessMethod = formula 时不使用 heatRoughnessKb（" +
                                            std::to_string(config.heatRoughnessKb) + "）；常数 kB⁻¹ 请写 heatRoughnessMethod = constant");
        // 2026-12-09 方法选项（决定 #1）：stabilityCorrection = true（推荐，MOST）| false（隐藏：中性，ψ = 0、1/L 固定为 0）。
        // prescribedL（VoxelEB 旧工程取 XML 里的 L）对 st 没有意义：按 true 并警告。
        config.stabilityCorrection = readMethodOption<ue::StabilityCorrection>(energy, config);
        if (config.stabilityCorrection == ue::StabilityCorrection::prescribedL) {
            config.optionWarnings.push_back("temperature.energy.stabilityCorrection = prescribedL 只用于 VoxelEB 旧工程（取 XML 给定的 L），"
                                            "STREAM 没有给定 L 的输入，已按 true（MOST）计算");
            config.stabilityCorrection = ue::StabilityCorrection::on;
        }
        // 2026-12-09 方法选项（决定 #3、#6；#4 longwaveFallback 已在上面气象强迫处读取）。
        config.urbanRoughnessMethod = readMethodOption<ue::UrbanRoughnessMethod>(energy, config);
        config.canopyResistanceNetwork = readMethodOption<ue::CanopyResistanceNetwork>(energy, config);
        // 2026-12-09 方法选项（决定 #7）：深层土柱下边界 soilBottomBoundary = zeroFlux（推荐）| fixedTemperature（隐藏），
        // 只对 soilHeatMethod = depth 有效；固定温度取 deepSoilTemperature（K，200–350），否则 ERA5 stl4，否则起转初值（警告，见 pixelebio / pixeleb）。
        config.soilBottomBoundary = readMethodOption<ue::SoilBottomBoundary>(energy, config);
        if (given(energy, "deepSoilTemperature")) {
            const double deep = numberOr(energy, "deepSoilTemperature", NAN, "temperature.energy.deepSoilTemperature");
            if (std::isfinite(deep) && deep > 200.0 && deep < 350.0) config.deepSoilTemperature = deep;
            else config.optionWarnings.push_back("temperature.energy.deepSoilTemperature = " + std::to_string(deep) +
                                                 " K 不在 200–350 K，已忽略");
        }
        if (config.soilBottomBoundary == ue::SoilBottomBoundary::fixedTemperature && config.soilHeatMethod != SoilHeatMethod::Depth)
            config.optionWarnings.push_back("temperature.energy.soilBottomBoundary = fixedTemperature 只对 soilHeatMethod = depth 有效，本次不起作用");
        // 2026-12-09 方法选项（决定 #11）：photosynthesisModel = collatz（推荐）| cb6f（备选，2026-12-27）| md12。
        // cb6f：Johnson & Berry (2021)，只替换 C3 叶片的光限制速率；md12 在 STREAM 没有实现，按 collatz 计算并警告。
        config.photosynthesisModel = readMethodOption<ue::PhotosynthesisModel>(energy, config);
        if (config.photosynthesisModel == ue::PhotosynthesisModel::md12) {
            config.optionWarnings.push_back("temperature.energy.photosynthesisModel = md12：STREAM 没有 MD12 光合模型的实现，已按 collatz 计算");
            config.photosynthesisModel = ue::PhotosynthesisModel::collatz;
        }
        config.cb6fVqmaxRatio = numberOr(energy, "cb6fVqmaxRatio", 3.5, "temperature.energy.cb6fVqmaxRatio");
        if (!(config.cb6fVqmaxRatio > 0.1 && config.cb6fVqmaxRatio < 50.0)) {
            config.optionWarnings.push_back("temperature.energy.cb6fVqmaxRatio 须在 0.1–50 之间，已按 3.5 计算");
            config.cb6fVqmaxRatio = 3.5;
        }
        // maxAerodynamicResistance <= 0 deliberately means "no cap" (energy.cpp resistanceCap).
        if (!std::isfinite(config.maxAerodynamicResistance))
            throw std::runtime_error("maxAerodynamicResistance 须为数值（<=0 表示不限幅）");
        config.soilEmissivity = numberOr(energy, "soilEmissivity", 0.955, "temperature.energy.soilEmissivity");
        // A3-8：soilEmissivity 为 null 时不再视为显式覆盖，与 leafEmissivitySet 同样用 given() 判定。
        config.soilEmissivitySet = given(energy, "soilEmissivity");
        config.leafEmissivity = numberOr(energy, "leafEmissivity", 0.975, "temperature.energy.leafEmissivity");
        config.leafEmissivitySet = given(energy, "leafEmissivity");
        config.soilConductivity = numberOr(energy, "soilConductivity", 1.55, "temperature.energy.soilConductivity");
        config.soilVolumetricCapacity = numberOr(energy, "soilVolumetricCapacity", 1.298e6, "temperature.energy.soilVolumetricCapacity");
        config.soilConductivitySet = given(energy, "soilConductivity");
        config.soilVolumetricCapacitySet = given(energy, "soilVolumetricCapacity");
        // 2026-12-09 方法选项（决定 #9）：soilThermalMethod = johansen（推荐，按含水量）| constant；旧键 soilThermal（moisture = johansen）为别名。
        config.soilThermalFromMoisture = readMethodOption<ue::SoilThermalMethod>(energy, config, nullptr, &energy, "soilThermal",
                                                                                 "temperature.energy.soilThermal") == ue::SoilThermalMethod::johansen;
        // 叶片水分胁迫 β(θ)：moisture（缺省，2026-12-03）按土壤相对含水量线性插值；constant 只用地类表的 stress。
        const auto leafStress = energy.GetString("leafWaterStress", "moisture");
        if (leafStress != "constant" && leafStress != "moisture") throw std::runtime_error("leafWaterStress 须为 moisture（缺省）或 constant");
        config.leafStressFromMoisture = leafStress == "moisture";
        config.stressWiltingWetness = numberOr(energy, "stressWiltingWetness", 0.2, "temperature.energy.stressWiltingWetness");
        config.stressCriticalWetness = numberOr(energy, "stressCriticalWetness", 0.6, "temperature.energy.stressCriticalWetness");
        // 2026-12-20（方法选项 #15）：β(θ) 作用对象。vcmaxG0（推荐，缺省）：同时乘 Vcmax 与残余导度 g0；vcmax：只乘 Vcmax（原做法）。
        config.leafStressOnG0 = readMethodOption<ue::LeafStressTarget>(energy, config) == ue::LeafStressTarget::vcmaxG0;
        if (!(config.stressWiltingWetness >= 0.0) || !(config.stressCriticalWetness <= 1.0) ||
            !(config.stressCriticalWetness > config.stressWiltingWetness + 1e-6))
            throw std::runtime_error("须满足 0 ≤ stressWiltingWetness < stressCriticalWetness ≤ 1（相对含水量）");
        config.soilHeatFraction = numberOr(energy, "soilHeatFraction", 0.35, "temperature.energy.soilHeatFraction");
        if (!(config.soilHeatFraction >= 0.0 && config.soilHeatFraction <= 1.0))
            throw std::runtime_error("soilHeatFraction 须在 0 与 1 之间");
        config.solarBinWidth = integerOr(energy, "spectralBinNm", 50, "temperature.energy.spectralBinNm");
        if (config.solarBinWidth < 1 || config.solarBinWidth > 100) throw std::runtime_error("spectralBinNm 须在 1–100 nm 之间");
        config.maxIterations = integerOr(energy, "maxIterations", 50, "temperature.energy.maxIterations");
        // 联合求解后备没有开关（固定为只对主求解未闭合的像元 / 时次启用）。旧配置里的 energy.jointSolver
        // （auto / true / false，2026-12-06 起已取消）忽略并写 warning，任何取值都不报错。
        if (const auto joint = energy["jointSolver"]; joint.IsValid() && joint.GetType() != CPLJSONObject::Type::Null)
            config.retiredOptionWarnings.push_back("temperature.energy.jointSolver（" + joint.ToString() +
                                                   "）已取消：联合求解后备固定为只对主求解未闭合的像元 / 时次启用，该键已忽略");
        config.maxUnconvergedFraction = numberOr(energy, "maxUnconvergedFraction", config.maxUnconvergedFraction,
                                                 "temperature.energy.maxUnconvergedFraction");
        if (!stream_engine::validMaxUnconvergedFraction(config.maxUnconvergedFraction))
            throw std::runtime_error("temperature.energy.maxUnconvergedFraction 须在 0.01–1 之间");
        config.iceMelt = energy.GetBool("iceMelt", true);
        // energy.maxStabilityIterations：早已不用（温度与 1/L 共用 maxIterations）。2026-12-06（审计 A10）起不再读取、不校验类型
        // （此前写成 1.5、"x" 会让整次运行报错），任何取值都忽略并写 warning。
        if (const auto stability = energy["maxStabilityIterations"]; stability.IsValid() && stability.GetType() != CPLJSONObject::Type::Null)
            config.retiredOptionWarnings.push_back("temperature.energy.maxStabilityIterations（" + stability.Format(CPLJSONObject::PrettyFormat::Plain) +
                                                   "）已不使用：温度与稳定度 1/L 共用 maxIterations，该键已忽略");
        // EB 参数的统一合法性检查（正数/范围）。
        if (!(config.stomatalG0 > 0) || !(config.minWindSpeed >= 0) || !(config.referenceHeight > 0) ||
            !(config.leafEmissivity > 0 && config.leafEmissivity <= 1) ||
            !(config.soilConductivity > 0) || !(config.soilVolumetricCapacity > 0) || config.maxIterations < 1)
            throw std::runtime_error("能量平衡参数超出有效范围");
    // 步骤 8d：RT 模式——四个组分温度：一个多波段文件，或按 soilSunlit、soilShaded、leafSunlit、
    //         leafShaded 四个字段分别给出（依次对应 Tss、Tsh、Tcs、Tch）。
    } else if (mode == "rt") {
        const auto components = temperature.GetObj("components");
        config.componentsFile = inputFile(components.GetString("file", ""));
        const char* keys[] = {"soilSunlit", "soilShaded", "leafSunlit", "leafShaded"};
        for (int index = 0; index < 4; ++index) config.components[index] = inputField(components, keys[index]);
        // 2026-12-06（T4）：城市 8 组分温度（可选）。
        const auto urban = temperature.GetObj("urban");
        if (urban.IsValid() && urban.GetType() == CPLJSONObject::Type::Object) {
            config.urbanTemperatureFile = inputFile(urban.GetString("file", ""));
            const char* urbanKeys[] = {"roofSunlit", "roofShaded", "wallSunlit", "wallShaded",
                                       "streetSunlit", "streetShaded", "leafSunlit", "leafShaded"};
            for (int index = 0; index < 8; ++index) config.urbanTemperatures[index] = inputField(urban, urbanKeys[index]);
        }
    } else {
        throw std::runtime_error("温度模式须为 rt 或 eb");
    }
    // 步骤 9：EB 与 RT 共用的热红外发射设置（均位于 temperature.energy 下）：
    //         土壤发射率（RT 才在此读取干土值及漫射比例；RT 无短波输入，不支持 -1/Erbs）、
    //         饱和土壤发射率、Hapke 方向发射率开关与系数、地表温度归一化方式，并做一致性检查。
    // Thermal emission settings shared by EB and RT (2026-11-20: they used to be read only in EB mode, so RT imaging
    // and RT-background retrievals silently ran with the defaults). They stay under temperature.energy.
    {
        const auto energy = temperature.GetObj("energy");
        if (mode != "eb") {
            config.soilEmissivity = numberOr(energy, "soilEmissivity", 0.955, "temperature.energy.soilEmissivity");
            // A3-8：soilEmissivity 为 null 时不再视为显式覆盖，与 leafEmissivitySet 同样用 given() 判定。
            config.soilEmissivitySet = given(energy, "soilEmissivity");
            // 2026-12-08 参数统一：叶片发射率覆盖同样作用于 RT 成像（EB 在上面的 energy 子节读取）。
            config.leafEmissivity = numberOr(energy, "leafEmissivity", 0.975, "temperature.energy.leafEmissivity");
            config.leafEmissivitySet = given(energy, "leafEmissivity");
            if (!(config.leafEmissivity > 0 && config.leafEmissivity <= 1))
                throw std::runtime_error("temperature.energy.leafEmissivity 须在 (0, 1] 之间");
            // FIX(2026-11-24 C5): RT imaging (optical reflectance) used a hard-coded 0.2 and ignored energy.diffuseFraction.
            // It is now read here. RT has no shortwave input, so Erbs cannot be evaluated.
            // 2026-12-09 方法选项（决定 #12）：RT 只能用固定比例 diffuseFraction（缺省 0.2）。显式要求 erbs（diffuseSplit = erbs 或旧写法
            // diffuseFraction = −1）时按固定比例并警告（原为报错）；没写 diffuseSplit 时直接用固定比例（RT 不适用 Erbs 缺省）。
            const double fraction = numberOr(energy, "diffuseFraction", 0.2, "temperature.energy.diffuseFraction");
            if (!std::isfinite(fraction) || !(fraction == -1.0 || (fraction >= 0.0 && fraction <= 1.0)))
                throw std::runtime_error("diffuseFraction 须为 0 到 1 之间的数（固定比例，缺省 0.2）");
            const bool erbsRequested = (optionText(energy, "diffuseSplit") &&
                                        readMethodOption<ue::DiffuseSplit>(energy, config) == ue::DiffuseSplit::erbs) || fraction < 0.0;
            config.diffuseFractionFixed = fraction >= 0.0 ? fraction : 0.2;
            config.diffuseFraction = config.diffuseFractionFixed;
            config.diffuseSplit = ue::DiffuseSplit::fixed;
            if (erbsRequested)
                config.optionWarnings.push_back("RT 模式没有短波辐射输入，diffuseSplit = erbs 不可用，已按固定比例 diffuseFraction = " +
                                                std::to_string(config.diffuseFractionFixed) + " 计算");
        }
        // Negative selects the built-in dry-to-wet gain; otherwise it is the
        // emissivity at saturation and must be a valid value above the dry one.
        config.soilEmissivityWet = numberOr(energy, "soilEmissivityWet", -1.0, "temperature.energy.soilEmissivityWet");
        // 2026-12-09 方法选项（决定 #13）：soilEmissivityModel = hapke（推荐，缺省）| constant，共用库解析
        // （fe/ve 旧值 Hapke / None / Lambert 也接受）；未知取值按 hapke 并警告（原为报错）。
        config.hapkeSoilEmissivity = readMethodOption<ue::SoilEmissivityModel>(energy, config) == ue::SoilEmissivityModel::hapke;
        // 2026-12-09 方法选项（决定 #5）：天空亮温角度分布 skyAngularModel = isotropic（推荐）| angular（Unsworth & Monteith 1975，
        // 归一到半球积分 = L↓），只影响方向成像的反射天空项（thermal_view.cpp skyTemperatureForView）；EB 与 RT 都读。
        config.skyAngularModel = readMethodOption<ue::SkyAngularModel>(energy, config);
        config.hapkeSoilK = numberOr(energy, "soilEmissivityK", 1.0, "temperature.energy.soilEmissivityK");
        if (!(config.hapkeSoilK > 0)) throw std::runtime_error("soilEmissivityK 须为正数");
        const auto normalisation = energy.GetString("surfaceTemperatureNormalisation", "retrieval");
        if (normalisation != "retrieval" && normalisation != "directional")
            throw std::runtime_error("surfaceTemperatureNormalisation 须为 retrieval 或 directional");
        config.referenceSurfaceTemperature = normalisation == "retrieval";
        if (!(config.soilEmissivity > 0 && config.soilEmissivity <= 1) ||
            (config.soilEmissivityWet >= 0 && !(config.soilEmissivityWet > 0 && config.soilEmissivityWet <= 1)))
            throw std::runtime_error("土壤发射率参数超出有效范围");
        // Wet soil cannot emit less than dry soil.
        if (config.soilEmissivityWet >= 0 && config.soilEmissivityWet < config.soilEmissivity)
            throw std::runtime_error("soilEmissivityWet 须不小于 soilEmissivity（饱和土壤发射率不能低于干土）");
        config.outputEcoFluxes = energy.GetBool("outputEcoFluxes", false);
    }
    // 步骤 10：反射天空长波 skyLongwave：{mode: auto|none}、常数（0–700 W m-2）或栅格；
    //          结果存入 skySource / skyLongwave（语义见 config.h）。
    // Reflected sky of the thermal brightness temperature.
    const auto sky = root.GetObj("skyLongwave");
    if (sky.IsValid() && sky.GetType() != CPLJSONObject::Type::Null && sky.GetType() != CPLJSONObject::Type::Object)
        throw std::runtime_error("skyLongwave 须为对象，如 {\"value\": 300}、{\"file\": ...} 或 {\"mode\": \"none\"}，当前为 " + sky.ToString());
    if (sky.IsValid() && sky.GetType() == CPLJSONObject::Type::Object) {
        const auto skyMode = sky.GetString("mode", "auto");
        config.skyLongwave = inputField(root, "skyLongwave");
        if (skyMode == "none") config.skySource = ImageConfig::SkySource::None;
        else if (config.skyLongwave.present()) config.skySource = ImageConfig::SkySource::Field;
        else if (skyMode != "auto") throw std::runtime_error("skyLongwave.mode 须为 auto 或 none，或给出常数/栅格（W m⁻²）");
        if (config.skySource == ImageConfig::SkySource::Field && !config.skyLongwave.fromFile() &&
            !(config.skyLongwave.value >= 0.0 && config.skyLongwave.value <= 700.0))
            throw std::runtime_error("skyLongwave 常数须在 0–700 W m⁻²（0 表示不计反射天空）");
    }
    // 步骤 11：常数形式的几何输入范围检查：VZA 0–90°（不含 90）、VAA ±360°、纬度 ±90°、
    //          经度 −180–360°；栅格输入不在此检查。
    // Constant geometry inputs: reject values outside the physical range instead of silently dropping every pixel.
    const auto constantRange = [](const Field& field, double low, double high, bool includeHigh, const char* label) {
        if (field.fromFile() || !std::isfinite(field.value)) return;
        if (!(field.value >= low && (includeHigh ? field.value <= high : field.value < high)))
            throw std::runtime_error(std::string(label) + "常数须在 " + std::to_string(static_cast<int>(low)) + "–" +
                                     std::to_string(static_cast<int>(high)) + " 度之间");
    };
    constantRange(config.vza, 0.0, 90.0, false, "观测天顶角 VZA ");
    constantRange(config.vaa, -360.0, 360.0, true, "观测方位角 VAA ");
    constantRange(config.latitude, -90.0, 90.0, true, "纬度 ");
    constantRange(config.longitude, -180.0, 360.0, true, "经度 ");
    // 线程数；缺省 0（由使用方决定，通常为自动，待核对）。
    config.threads = root.GetInteger("threads", 0);
    if (seproject) std::filesystem::create_directories(config.outputDir);
    return config;
}

}  // namespace stream
