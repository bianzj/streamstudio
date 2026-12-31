// ==========================================================================
// 文件：projectjson.cpp
// 功能：stream-engine 引擎读取 project.json（GUI/服务端写出的工程文件）的统一入口，
//       负责加载校验、按段取子对象、路径解析，以及带缺省值的宽松字段读取。
// 主要模块：
//   1. 匿名命名空间：空对象/空数组哨兵、objectMember/arrayMember、executableDirectory
//   2. ProjectJson::load：路径与文件名检查、JSON 解析、format/schemaVersion 校验
//   3. 各配置段访问器（scene/light/sensor/control/objects/spectra/...）
//   4. 路径解析：resolve、outputDirectory、runtimeDefinedDirectory、meteorologyPath
//   5. 宽松取值：numbers/names/string/number/integer/boolean（缺失或类型不符回退缺省值）
//   6. hasSpecularReflection：判断工程中是否有任何对象/背景启用镜面反射
//   7. sensorBands：传感器波段列表（须与前端 project-schema.js 逐条规则一致）
//   8. viewAngles：观测几何（VZA/VAA）列表，支持单角度、主平面、半球采样
// 数据流：命令行给出 project.json 路径 → load → 各模块经访问器读取 configuration 下的段。
// 与其他文件的关系：声明在 projectjson.h；sensorBands 与
//   src/renderer/src/project-schema.js 的 sensorBandValues() 必须保持一致，
//   服务端 server.mjs 按同一波段列表解析 Facet 结果。
// 重要约定：角度单位为度；VAA 归一化到 [0,360)；波长数值单位与 project.json 一致（nm）；
//   一般字段缺失时回退缺省值；土壤含水量单位和显式越界值在导入边界严格校验。
// ==========================================================================

#include "projectjson.h"
#include "soil_moisture_input.h"
#include "method_options.h"  // 2026-12-09 方法选项（决定 #3）
#include "seproject.h"
#include "../imaging/physics/microwave_presets.h"
#include "../physics/atmosphere_lut_core.h"  // 2026-12-15：atmosphere_range（水汽 / 能见度范围唯一定义）

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>

#ifdef _WIN32
#include <windows.h>
#endif

namespace {
// 本引擎能读取的 project.json schemaVersion 上限；超出则 load 报错。
// 对应前端 project-schema.js 的 PROJECT_SCHEMA_VERSION；统一工程的 UNIFIED_SCHEMA_VERSION 单独维护。
constexpr int kLatestProjectSchemaVersion = 6;

// 空对象/空数组哨兵：段缺失或类型不符时返回其引用，使访问器永远不返回悬空引用。
const ProjectJson::Json emptyObject = ProjectJson::Json::object();
const ProjectJson::Json emptyArray = ProjectJson::Json::array();

// 作用：取 value[key] 且要求其为对象；value 非对象、键缺失或类型不符时返回空对象。
const ProjectJson::Json& objectMember(const ProjectJson::Json& value, const char* key) {
    if (!value.is_object()) return emptyObject;
    const auto found = value.find(key);
    return found != value.end() && found->is_object() ? *found : emptyObject;
}

// 作用：取 value[key] 且要求其为数组；否则返回空数组。
const ProjectJson::Json& arrayMember(const ProjectJson::Json& value, const char* key) {
    if (!value.is_object()) return emptyArray;
    const auto found = value.find(key);
    return found != value.end() && found->is_array() ? *found : emptyArray;
}

// 作用：返回可执行文件所在目录，用于定位随程序发布的 defined/ 与 assets/。
// 说明：非 Windows 或取路径失败时退化为当前工作目录。
std::filesystem::path executableDirectory() {
#ifdef _WIN32
    // DEFERRED[中] 安全: GetModuleFileNameA 按 ANSI 代码页返回，安装目录含代码页外字符时被替换为 '?'，runtimeDefinedDirectory()（optipar/Esun/Esky/meteo）与 assets 回退查找全部失败；建议：改用 GetModuleFileNameW 并以 std::filesystem::path(std::wstring) 构造。
    std::vector<char> buffer(32768, '\0');
    const DWORD length = GetModuleFileNameA(nullptr, buffer.data(),
                                            static_cast<DWORD>(buffer.size()));
    if (length > 0 && length < buffer.size())
        return std::filesystem::path(std::string(buffer.data(), length)).parent_path();
#endif
    return std::filesystem::current_path();
}

// 作用：把 NaN/Inf 替换为缺省值，避免非有限数进入后续物理计算。
float clean(float value, float fallback) {
    return std::isfinite(value) ? value : fallback;
}

// 主、被动微波的覆盖值同一有效域，-1 表示沿用材质；不将无效覆盖值当成缺省。
double microwaveSoilOverride(const ProjectJson::Json& source, const std::string& path) {
    for (const char* key : {"soilMoisture", "soil_moisture"}) {
        const auto it = source.find(key);
        if (it == source.end() || it->is_null()) continue;
        const std::string field = path + '.' + key;
        const double value = it->is_number() ? it->get<double>() :
            stream_engine::soil_input::parse(it->is_string() ? it->get<std::string>() : "", field);
        if (value == -1.0 || (value >= 0.0 && value <= 0.8)) return value;
        throw std::runtime_error(field + " must be in [0,0.8] m3/m3 or -1 for no override");
    }
    return -1.0;
}

// 在各三维求解器分流前一次性迁移旧值。内存中的 root 和 configuration 必须看到同一组值。
void importSoilMoisture(ProjectJson::Json& configuration) {
    namespace sm = stream_engine::soil_input;
    const auto unit = configuration.find("soilMoistureUnit");
    const bool legacy = sm::legacy(unit == configuration.end() ? nullptr :
        (unit->is_string() ? unit->get_ref<const std::string&>().c_str() : ""));
    const auto convert = [](ProjectJson::Json& object, const char* key, const std::string& path, bool allowLegacy) {
        const auto it = object.find(key);
        if (it == object.end() || it->is_null()) return;
        const std::string field = path + '.' + key;
        const double value = it->is_number() ? it->get<double>()
            : sm::parse(it->is_string() ? it->get<std::string>() : "", field);
        *it = sm::fraction(value, allowLegacy, field);
    };
    for (const char* section : {"spectra", "materials"}) {
        auto list = configuration.find(section);
        if (list == configuration.end() || !list->is_array()) continue;
        for (std::size_t i = 0; i < list->size(); ++i) {
            auto& item = (*list)[i];
            auto params = item.find("params");
            if (params == item.end() || !params->is_object()) continue;
            const std::string path = std::string(section) + '[' + std::to_string(i) + "].params";
            convert(*params, "SMC", path, legacy);
            if (std::string(section) == "materials") convert(*params, "Satwater", path, legacy);
        }
    }
    auto meteo = configuration.find("meteo");
    if (meteo != configuration.end()) convert(*meteo, "SatWater", "meteo", false);
    configuration["soilMoistureUnit"] = "m3/m3";
}

// 2026-12-08 参数统一：只在内存中为冲突的绑定追加记录。原始表和行号不动，
// 后续网格仍按原始参数取值，不能读到先前网格的覆盖值（包括显式的 0）。
class SoilBindingTable {
    using Json = ProjectJson::Json;
    Json& rows;
    std::map<std::string, std::size_t> indices;
    std::map<std::pair<std::string, double>, std::string> variants;
public:
    explicit SoilBindingTable(Json& list) : rows(list) {
        for (std::size_t i = 0; i < rows.size(); ++i)
            indices.emplace(ProjectJson::string(rows[i], "name"), i);
    }
    const Json& find(const std::string& name) const {
        const auto it = indices.find(name);
        return it == indices.end() || name.empty() ? emptyObject : rows.at(it->second);
    }
    std::string atMoisture(const std::string& name, double theta) {
        auto& alias = variants[{name, theta}];
        if (alias.empty()) {
            Json copy = find(name);
            alias = "__soil_binding_" + std::to_string(rows.size());
            while (indices.count(alias)) alias += '_';
            copy["name"] = alias;
            copy["params"]["SMC"] = theta;
            rows.push_back(std::move(copy));
        }
        return alias;
    }
};

void bindSoilMoisture(ProjectJson::Json& configuration) {
    using Json = ProjectJson::Json;
    auto materials = configuration.find("materials");
    if (materials == configuration.end() || !materials->is_array()) return;
    auto spectra = configuration.find("spectra");
    Json empty = Json::array();
    SoilBindingTable soils(*materials), optics(spectra != configuration.end() && spectra->is_array() ? *spectra : empty);
    const auto isSoil = [](const std::string& type) { return type == "Soil" || type == "soil"; };
    const auto bind = [&](Json& binding, const Json& parent, bool background) {
        if (!binding.is_object() || ProjectJson::string(binding, "energyModel") == "wood") return;
        const auto name = ProjectJson::string(binding, "materialName", ProjectJson::string(parent, "materialName", "soilset"));
        const auto& material = soils.find(name);
        if (material.empty() || !isSoil(ProjectJson::string(material, "type", "Soil")) ||
            ProjectJson::string(material, "energyModel") == "wood" || ProjectJson::string(material, "energyModel") == "photovoltaic") return;
        const auto& params = objectMember(material, "params");
        // 当前水柱场只有一套水力参数；缺失时继承背景土壤。由 CpuWaterInput 验证后才生效，
        // disabled 或无效配置仍回到各个材质的静态值，绝不反写到共享材料表。
        if (background && params.contains("Satwater") && params["Satwater"].is_number()) {
            auto& scene = configuration.at("scene");
            auto water = scene.find("soilWater");
            if (water != scene.end() && water->is_object() && !water->contains("saturation") &&
                ProjectJson::boolean(*water, "enabled", true)) (*water)["saturation"] = params["Satwater"];
        }
        const auto spectral = ProjectJson::string(binding, "spectralName", ProjectJson::string(parent, "spectralName", "soil"));
        const auto& spectrum = optics.find(spectral);
        if (ProjectJson::string(spectrum, "model") != "BSM") return;
        const auto& source = objectMember(spectrum, "params");
        const double optical = source.contains("SMC") && source["SMC"].is_number() ? source["SMC"].get<double>() : 0.25;
        if (params.contains("SMC") && params["SMC"].is_number()) {
            const double theta = params["SMC"].get<double>();
            if (theta != optical) binding["spectralName"] = optics.atMoisture(spectral, theta);
        } else if (optical != 0.25) {
            binding["materialName"] = soils.atMoisture(name, optical);
        }
    };
    // 与 fileio_json 的 bindingNames 及 Facet 的 joinedNames 一致：有网格时逐键继承对象默认值。
    auto& scene = configuration["scene"];
    if (scene.is_null()) scene = Json::object();
    if (scene.is_object()) {
        auto& background = scene["background"];
        if (background.is_null()) background = Json::object();
        if (isSoil(ProjectJson::string(background, "materialType", "Soil"))) bind(background, emptyObject, true);
    }
    if (arrayMember(objectMember(configuration, "objects"), "items").empty()) return;
    for (auto& object : configuration["objects"]["items"]) {
        if (!isSoil(ProjectJson::string(object, "type")) || object.contains("medium")) continue;
        if (arrayMember(object, "meshes").empty()) bind(object, emptyObject, false);
        else for (auto& mesh : object["meshes"]) bind(mesh, object, false);
    }
}
}

// 从工程文件装载配置，多模式工程按请求选取对应段。
ProjectJson ProjectJson::load(const std::string& path, std::string_view mode) {
    if (path.empty()) throw std::invalid_argument("Project path is required");
    ProjectJson result;
    result.m_inputPath = std::filesystem::absolute(path).lexically_normal();
    const bool unified = stream_engine::isSeProject(result.m_inputPath);
    if (unified) {
        if (mode.empty()) throw std::invalid_argument("A scene mode is required for seproject.json");
        const auto settings = stream_engine::readSeProjectMode(result.m_inputPath, mode);
        result.m_root = Json::parse(settings.Format(CPLJSONObject::PrettyFormat::Plain));
        if (!result.m_root.contains("format")) result.m_root["format"] = "stream-engine-project";
        if (!result.m_root.contains("schemaVersion")) result.m_root["schemaVersion"] = 1;
    } else {
        std::string fileName = result.m_inputPath.filename().string();
        std::transform(fileName.begin(), fileName.end(), fileName.begin(),
                       [](unsigned char value) { return static_cast<char>(std::tolower(value)); });
        if (fileName != "project.json")
            throw std::invalid_argument("stream-engine accepts seproject.json or project.json");
        std::ifstream input(result.m_inputPath, std::ios::binary);
        if (!input) throw std::runtime_error("Cannot open project.json: " + result.m_inputPath.string());
        try { input >> result.m_root; }
        catch (const std::exception& error) {
            throw std::runtime_error(std::string("Invalid project.json: ") + error.what());
        }
        if (!result.m_root.is_object()) throw std::runtime_error("project.json root must be an object");
    }
    // 步骤 3：校验格式标识与 schemaVersion；缺省值兼容没有这些字段的旧工程。
    // 场景段格式名统一为 stream-engine-project（与 seproject.json 同名，二者按文件名与结构区分）；
    // 旧名 stream-engine-scene、histream-project 照常读取。
    const std::string format = string(result.m_root, "format", "stream-engine-project");
    if (format != "stream-engine-project" && format != "stream-engine-scene" && format != "histream-project")
        throw std::runtime_error("Unsupported project format: " + format);
    const int version = integer(result.m_root, "schemaVersion", 1);
    if (version < 1 || version > kLatestProjectSchemaVersion)
        throw std::runtime_error("Unsupported project schemaVersion; expected 1-" +
                                 std::to_string(kLatestProjectSchemaVersion));
    if (unified) {
        auto configuration = result.m_root.find("configuration");
        if (configuration == result.m_root.end() || !configuration->is_object())
            throw std::runtime_error("seproject.json mode '" + std::string(mode) + "' has no configuration object");
        const std::string output = string(result.m_root, "outputDir");
        if (!output.empty()) (*configuration)["outDir"] = output;
        else if (string(*configuration, "outDir").empty())
            (*configuration)["outDir"] = "output/" + std::string(mode);
    }
    if (objectMember(result.m_root, "configuration").empty()) throw std::runtime_error("project.json has no configuration object");
    importSoilMoisture(result.m_root["configuration"]);
    bindSoilMoisture(result.m_root["configuration"]);
    result.m_configuration = result.m_root["configuration"];
    return result;
}

// 配置段访问器：均返回 configuration 下对应成员；缺失时返回空对象/空数组。
// 注意 objects() 取的是 configuration.objects.items，meteorology() 对应键名 "meteo"。
const ProjectJson::Json& ProjectJson::scene() const { return objectMember(m_configuration, "scene"); }
// 借出光照配置，缺失时使用空对象。
const ProjectJson::Json& ProjectJson::light() const { return objectMember(m_configuration, "light"); }
// 借出传感器与观测几何配置，缺失时使用空对象。
const ProjectJson::Json& ProjectJson::sensor() const { return objectMember(m_configuration, "sensor"); }
// 借出控制参数段，供后端和物理方法解析共用。
const ProjectJson::Json& ProjectJson::control() const { return objectMember(m_configuration, "control"); }
// 显式尺寸优先；仅在启用自动模式且尺寸不全时请求按建筑几何估计。
urban::Canyon ProjectJson::urbanCanyon() const {
    const auto& settings = control();
    const auto it = settings.find("urbanAerodynamics");
    if (it == settings.end() || it->is_null()) return {};
    // 2026-12-30：{ "auto": true } 且没有给建筑高度、街宽时，由引擎按场景建筑几何推算。
    if (boolean(*it, "auto", false) && !(number(*it, "buildingHeight", 0) > 0 && number(*it, "streetWidth", 0) > 0)) {
        urban::Canyon canyon = urban::automaticCanyonRequest(number(*it, "planAreaIndex", -1), number(*it, "frontalAreaIndex", -1));
        canyon.roughnessMethod = method_options::controlOption<stream::unified::UrbanRoughnessMethod>(settings);
        return canyon;
    }
    // 2026-12-08 公式统一（规范 §1.6）：可选 planAreaIndex（λp）、frontalAreaIndex（λf），缺省 −1 = 未给出。
    urban::Canyon canyon = urban::canyonGeometry(number(*it, "buildingHeight", 0), number(*it, "streetWidth", 0),
                                                 number(*it, "planAreaIndex", -1), number(*it, "frontalAreaIndex", -1));
    // 2026-12-09 方法选项（决定 #3）：control.urbanRoughnessMethod（macdonald | ruleOfThumb）。
    canyon.roughnessMethod = method_options::controlOption<stream::unified::UrbanRoughnessMethod>(settings);
    return canyon;
}
// 返回 objects.items 数组而非包含该数组的外层对象。
const ProjectJson::Json& ProjectJson::objects() const { return arrayMember(objectMember(m_configuration, "objects"), "items"); }
// 获取供材质绑定引用的光谱条目序列。
const ProjectJson::Json& ProjectJson::spectra() const { return arrayMember(m_configuration, "spectra"); }
// 获取冠层参数条目，保留原有索引顺序。
const ProjectJson::Json& ProjectJson::canopies() const { return arrayMember(m_configuration, "canopies"); }
// 获取热学参数条目，缺失时返回空数组。
const ProjectJson::Json& ProjectJson::thermals() const { return arrayMember(m_configuration, "thermals"); }
// 获取材质绑定列表，不在访问器内解析物理参数。
const ProjectJson::Json& ProjectJson::materials() const { return arrayMember(m_configuration, "materials"); }
// 将气象输入接口映射到配置中的 meteo 段。
const ProjectJson::Json& ProjectJson::meteorology() const { return objectMember(m_configuration, "meteo"); }
// 获取大气传输和环境配置。
const ProjectJson::Json& ProjectJson::atmosphere() const { return objectMember(m_configuration, "atmosphere"); }
// 获取流体配置，未配置时采用空对象。
const ProjectJson::Json& ProjectJson::fluid() const { return objectMember(m_configuration, "fluid"); }
// 优先读取配置段的被动微波选项，再回退到根级同名段。
const ProjectJson::Json& ProjectJson::microwave() const {
    const auto& cfg = objectMember(m_configuration, "microwave");
    if (!cfg.empty()) return cfg;
    return objectMember(m_root, "microwave");
}

// 作用：三维微波大气（被动/主动共用）：随 configuration.atmosphere.enabled，与光学同一 model / waterVapor
// （同 readAtmosphere 的取值与限幅），传感器高度取 sensor.height（与光学大气校正同一取值），
// 微波专有键 surfaceTemperatureK / surfacePressureHpa / surfaceAltitudeM / cloudLiquidWater / cloudBaseKm / cloudTopKm 可选。
// 2026-12-15：model / waterVapor 等取值不再依赖 enabled（原先 enabled=false 直接返回缺省，毫米波雷达因此忽略
//   atmosphere.model / waterVapor）。enabled 只表示光学/热红外与被动/主动微波整层大气校正开关：被动与主动三维微波经
//   buildMicrowaveAtmosphere 仍按 cfg.enabled 判断是否启用，行为不变；毫米波雷达的水平路径气温/水汽始终读取这些值。
stream::MicrowaveAtmosphereConfig ProjectJson::microwaveAtmosphereConfig(std::vector<std::string>* warnings) const {
    stream::MicrowaveAtmosphereConfig cfg;
    const auto& atm = atmosphere();
    cfg.enabled = boolean(atm, "enabled", false);
    cfg.model = string(atm, "model", "midlatitude-summer");
    bool known = true;
    stream::microwaveStandardAtmosphere(cfg.model, &known);
    if (!known) {
        if (warnings) warnings->push_back("微波大气：未知的 atmosphere.model=\"" + cfg.model + "\"，按 midlatitude-summer 剖面计算");
        cfg.model = "midlatitude-summer";
    }
    // 2026-12-15：水汽范围取 atmosphere_range（全引擎同一组值 [0, 20] g cm-2；原 [0.5, 5]）。
    cfg.waterVapor = atmosphere_range::clampWaterVapor(static_cast<double>(number(atm, "waterVapor", 2.0f)));
    cfg.sensorAltitudeM = std::max(0.01, static_cast<double>(number(sensor(), "height", 3000.0f)));
    const auto opt = [&](const char* key, double fallback, double lo, double hi) {
        const float v = number(atm, key, std::numeric_limits<float>::quiet_NaN());
        return std::isfinite(v) ? std::clamp(static_cast<double>(v), lo, hi) : fallback;
    };
    cfg.surfaceTemperatureK = opt("surfaceTemperatureK", cfg.surfaceTemperatureK, 180.0, 340.0);
    cfg.surfacePressureHpa = opt("surfacePressureHpa", cfg.surfacePressureHpa, 300.0, 1100.0);
    cfg.surfaceAltitudeM = opt("surfaceAltitudeM", cfg.surfaceAltitudeM, -500.0, 8000.0);
    cfg.cloudLiquidWater = opt("cloudLiquidWater", cfg.cloudLiquidWater, 0.0, 10.0);
    cfg.cloudBaseKm = opt("cloudBaseKm", cfg.cloudBaseKm, 0.0, 15.0);
    cfg.cloudTopKm = opt("cloudTopKm", cfg.cloudTopKm, 0.0, 16.0);
    if (cfg.cloudTopKm <= cfg.cloudBaseKm) {
        if (warnings) warnings->push_back("微波大气：cloudTopKm 不高于 cloudBaseKm，云顶按云底 + 1 km 计算");
        cfg.cloudTopKm = cfg.cloudBaseKm + 1.0;
    }
    return cfg;
}

// 将被动微波设置转成可执行的传感器与波段参数。
histream::mw3d::Config ProjectJson::microwaveConfig() const {
    histream::mw3d::Config cfg;
    const auto& mw = microwave();
    if (mw.empty() || !boolean(mw, "enabled", false)) return cfg;

    const auto numOf = [&](const Json& obj, const char* primary, const char* alias, double fallback, bool* given = nullptr) {
        if (given) *given = false;
        const auto readKey = [&](const char* key) -> std::pair<bool, double> {
            if (!key || !obj.is_object()) return {false, fallback};
            const auto it = obj.find(key);
            if (it == obj.end() || it->is_null()) return {false, fallback};
            if (it->is_number()) {
                const double v = it->get<double>();
                if (std::isfinite(v)) return {true, v};
            }
            return {false, fallback};
        };
        if (const auto [ok, v] = readKey(primary); ok) { if (given) *given = true; return v; }
        if (const auto [ok, v] = readKey(alias); ok) { if (given) *given = true; return v; }
        return fallback;
    };
    const auto pairOf = [&](const Json& obj, const char* key, std::array<double, 2> fallback) {
        if (!obj.is_object()) return fallback;
        const auto it = obj.find(key);
        if (it == obj.end() || !it->is_array() || it->size() < 2) return fallback;
        if ((*it)[0].is_number() && (*it)[1].is_number()) {
            const double r = (*it)[0].get<double>(), im = (*it)[1].get<double>();
            if (std::isfinite(r) && std::isfinite(im) && r >= 1.0 && im >= 0.0) return std::array<double, 2>{r, im};
        }
        return fallback;
    };

    const double baseClay = std::clamp(numOf(mw, "clayFraction", "clay_fraction", stream::kDefaultMicrowaveClay), 0.0, 1.0);
    const double baseRms = std::clamp(numOf(mw, "roughnessRmsMm", "roughness_rms_mm", stream::kDefaultMicrowaveRmsMm), 0.0, 10000.0);
    const double baseCorr = std::clamp(numOf(mw, "correlationLengthMm", "correlation_length_mm", stream::kDefaultMicrowaveCorrMm), 0.001, 1000000.0);
    const double baseOmega = std::clamp(numOf(mw, "omega", nullptr, stream::kDefaultMicrowaveOmega), 0.0, 1.0);
    const double baseB = std::clamp(numOf(mw, "bFactor", "b_factor", stream::kDefaultMicrowaveB), 0.0, 100.0);
    const double baseVwc = std::clamp(numOf(mw, "vwcPerLai", "vwc_per_lai", stream::kDefaultMicrowaveVwcPerLai), 0.0, 100.0);
    const double baseMaxVwc = std::clamp(numOf(mw, "maxVwc", "max_vwc", stream::kDefaultMicrowaveMaxVwc), 0.0, 1000.0);
    const double baseQ = numOf(mw, "q", nullptr, -1.0);

    cfg.soilMoistureOverride = microwaveSoilOverride(mw, "microwave");
    cfg.skyBrightnessK = std::clamp(numOf(mw, "skyBrightnessK", "sky_brightness_k", 0.0), 0.0, 350.0);
    cfg.buildingPermittivity = pairOf(mw, "buildingPermittivity", cfg.buildingPermittivity);
    cfg.woodPermittivity = pairOf(mw, "woodPermittivity", cfg.woodPermittivity);
    cfg.metalPermittivity = pairOf(mw, "metalPermittivity", cfg.metalPermittivity);
    cfg.otherPermittivity = pairOf(mw, "otherPermittivity", cfg.otherPermittivity);
    cfg.solidRoughnessRmsMm = std::clamp(numOf(mw, "solidRoughnessRmsMm", nullptr, cfg.solidRoughnessRmsMm), 0.0, 10000.0);
    cfg.solidCorrelationLengthMm = std::clamp(numOf(mw, "solidCorrelationLengthMm", nullptr, cfg.solidCorrelationLengthMm), 0.001, 1000000.0);
    cfg.samples = std::clamp(integer(mw, "samples", cfg.samples), 1, 64);
    cfg.maxLeafHits = std::clamp(integer(mw, "maxLeafHits", cfg.maxLeafHits), 1, 256);
    cfg.waterWindMs = std::clamp(numOf(mw, "waterWindMs", "water_wind_ms", stream::kDefaultWaterWindMs), 0.0, 60.0);
    cfg.waterSalinityPsu = std::clamp(numOf(mw, "waterSalinityPsu", "water_salinity_psu", stream::kDefaultWaterSalinityPsu), 0.0, 45.0);
    cfg.atmosphere = microwaveAtmosphereConfig(&cfg.warnings);

    const auto& bands = arrayMember(mw, "bands");
    for (size_t i = 0; i < bands.size() && cfg.bands.size() < static_cast<size_t>(stream::kMaxMicrowaveBands); ++i) {
        const auto& item = bands[i];
        if (!item.is_object()) continue;
        stream::MicrowaveBand b;
        b.name = string(item, "name", "MW" + std::to_string(i + 1));
        for (char& c : b.name) if (c == ',' || c == '{' || c == '}' || c == '\r' || c == '\n') c = ' ';
        double freq = numOf(item, "frequencyGHz", "center_frequency_ghz", std::numeric_limits<double>::quiet_NaN());
        if (!std::isfinite(freq)) freq = numOf(item, "center", "frequency", std::numeric_limits<double>::quiet_NaN());
        if (!std::isfinite(freq) || freq < stream::kMicrowaveFreqMinGHz || freq > stream::kMicrowaveFreqMaxGHz) {
            cfg.warnings.push_back("微波波段 " + b.name + " 频率无效（须在 0.5–100 GHz），已跳过");
            continue;
        }
        b.frequencyGHz = freq;
        b.clayFraction = std::clamp(numOf(item, "clayFraction", "clay_fraction", baseClay, &b.clayOverride), 0.0, 1.0);
        b.roughnessRmsMm = std::clamp(numOf(item, "roughnessRmsMm", "roughness_rms_mm", baseRms, &b.rmsOverride), 0.0, 10000.0);
        b.correlationLengthMm = std::clamp(numOf(item, "correlationLengthMm", "correlation_length_mm", baseCorr, &b.corrOverride), 0.001, 1000000.0);
        b.omega = std::clamp(numOf(item, "omega", nullptr, baseOmega), 0.0, 1.0);
        b.bFactor = std::clamp(numOf(item, "bFactor", "b_factor", baseB), 0.0, 100.0);
        b.vwcPerLai = std::clamp(numOf(item, "vwcPerLai", "vwc_per_lai", baseVwc), 0.0, 100.0);
        b.maxVwc = std::clamp(numOf(item, "maxVwc", "max_vwc", baseMaxVwc), 0.0, 1000.0);
        bool qGiven = false;
        const double qVal = numOf(item, "q", nullptr, baseQ, &qGiven);
        b.qOverride = (qGiven || baseQ >= 0.0) ? std::clamp(qVal, 0.0, 0.5) : -1.0;
        bool interpolated = false;
        stream::microwaveQhnQ(b.frequencyGHz, b.qOverride, &interpolated);
        if (interpolated) {
            std::ostringstream msg;
            msg << "微波波段 " << b.name << "(" << std::fixed << std::setprecision(2) << b.frequencyGHz
                << " GHz) 不在 L/C/X 三锚点窗口内，Q 按三锚点插值/钳位计算";
            cfg.warnings.push_back(msg.str());
        }
        cfg.bands.push_back(std::move(b));
    }
    // 没有有效 bands 时按 microwave.preset 展开（缺省或未知预设回退 STREAM 三锚点并写 warning；与像元版同一预设表）。
    if (cfg.bands.empty()) {
        const std::string presetKey = string(mw, "preset", "");
        const auto& table = stream::passiveMicrowavePresets();
        const stream::MicrowaveSensorPreset* preset = presetKey.empty() ? nullptr : stream::findMicrowavePreset(table, presetKey);
        if (!preset) {
            preset = &table.front();
            cfg.warnings.push_back(presetKey.empty()
                ? "microwave.enabled=true 但没有有效的 bands 和 preset，按 STREAM 三锚点（1.41 / 6.925 / 10.65 GHz）模拟"
                : "未知的被动微波预设 microwave.preset=\"" + presetKey + "\"，已回退 STREAM 三锚点；可用：" + stream::microwavePresetKeyList(table));
        }
        for (const auto& ch : preset->channels) {
            stream::MicrowaveBand b;
            b.name = ch.name;
            b.frequencyGHz = ch.frequencyGHz;
            b.clayFraction = baseClay;
            b.roughnessRmsMm = baseRms;
            b.correlationLengthMm = baseCorr;
            b.omega = baseOmega;
            b.bFactor = baseB;
            b.vwcPerLai = baseVwc;
            b.maxVwc = baseMaxVwc;
            b.qOverride = baseQ >= 0.0 ? std::clamp(baseQ, 0.0, 0.5) : -1.0;
            cfg.bands.push_back(std::move(b));
        }
    }
    cfg.enabled = true;
    return cfg;
}

// 定位主动雷达配置，兼容根级工程字段。
const ProjectJson::Json& ProjectJson::radar() const {
    const auto& cfg = objectMember(m_configuration, "radar");
    if (!cfg.empty()) return cfg;
    return objectMember(m_root, "radar");
}

// 把雷达配置交由统一的波段与极化参数解析入口处理。
histream::mw3d::RadarConfig ProjectJson::radarConfig() const {
    const auto& rd = radar();
    if (rd.empty() || !boolean(rd, "enabled", false)) return {};
    return radarConfigFrom(rd);
}

// 作用：按 configuration.radar 的键名解析一个主动微波配置对象（不检查 enabled）；毫米波雷达（mmwaveConfig）
//   用同一函数解析表面散射参数，保证两者键名、缺省与限幅一致。
histream::mw3d::RadarConfig ProjectJson::radarConfigFrom(const Json& rd) const {
    histream::mw3d::RadarConfig cfg;

    const auto numOf = [&](const Json& obj, const char* primary, const char* alias, double fallback, bool* given = nullptr) {
        if (given) *given = false;
        const auto readKey = [&](const char* key) -> std::pair<bool, double> {
            if (!key || !obj.is_object()) return {false, fallback};
            const auto it = obj.find(key);
            if (it == obj.end() || it->is_null()) return {false, fallback};
            if (it->is_number()) {
                const double v = it->get<double>();
                if (std::isfinite(v)) return {true, v};
            }
            return {false, fallback};
        };
        if (const auto [ok, v] = readKey(primary); ok) { if (given) *given = true; return v; }
        if (const auto [ok, v] = readKey(alias); ok) { if (given) *given = true; return v; }
        return fallback;
    };
    const auto pairOf = [&](const Json& obj, const char* key, std::array<double, 2> fallback) {
        if (!obj.is_object()) return fallback;
        const auto it = obj.find(key);
        if (it == obj.end() || !it->is_array() || it->size() < 2) return fallback;
        if ((*it)[0].is_number() && (*it)[1].is_number()) {
            const double r = (*it)[0].get<double>(), im = (*it)[1].get<double>();
            if (std::isfinite(r) && std::isfinite(im) && r >= 1.0 && im >= 0.0) return std::array<double, 2>{r, im};
        }
        return fallback;
    };

    const double defRms = std::clamp(numOf(rd, "roughnessRmsMm", "roughness_rms_mm", stream::kDefaultRadarRmsMm), 0.0, 10000.0);
    const double defACo = std::clamp(numOf(rd, "wcmACo", "wcm_a_co", stream::kDefaultRadarWcmACo), 0.0, 10.0);
    const double defACross = std::clamp(numOf(rd, "wcmACross", "wcm_a_cross", stream::kDefaultRadarWcmACross), 0.0, 10.0);
    const double defB = std::clamp(numOf(rd, "wcmB", "wcm_b", stream::kDefaultRadarWcmB), 0.0, 100.0);
    const double defVwcPerLai = std::clamp(numOf(rd, "vwcPerLai", "vwc_per_lai", stream::kDefaultRadarVwcPerLai), 0.0, 100.0);
    const double defMaxVwc = std::clamp(numOf(rd, "maxVwc", "max_vwc", stream::kDefaultRadarMaxVwc), 0.0, 1000.0);
    const double defWind = std::clamp(numOf(rd, "waterWindMs", "water_wind_ms", stream::kDefaultRadarWaterWindMs), 0.5, 60.0);

    cfg.soilMoistureOverride = microwaveSoilOverride(rd, "radar");

    cfg.buildingPermittivity = pairOf(rd, "buildingPermittivity", cfg.buildingPermittivity);
    cfg.woodPermittivity = pairOf(rd, "woodPermittivity", cfg.woodPermittivity);
    cfg.metalPermittivity = pairOf(rd, "metalPermittivity", cfg.metalPermittivity);
    cfg.otherPermittivity = pairOf(rd, "otherPermittivity", cfg.otherPermittivity);
    cfg.solidRoughnessRmsMm = std::clamp(numOf(rd, "solidRoughnessRmsMm", nullptr, cfg.solidRoughnessRmsMm), 0.0, 1000.0);
    cfg.dihedralGain = std::clamp(numOf(rd, "dihedralGain", "dihedral_gain", cfg.dihedralGain), 0.0, 100.0);
    cfg.dihedralSigma = std::clamp(numOf(rd, "dihedralSigma", "dihedral_sigma", cfg.dihedralSigma), 0.005, 1.0);
    cfg.looks = std::clamp(integer(rd, "looks", cfg.looks), 0, 64);
    cfg.samples = std::clamp(integer(rd, "samples", cfg.samples), 1, 64);
    cfg.maxLeafHits = std::clamp(integer(rd, "maxLeafHits", cfg.maxLeafHits), 1, 256);
    cfg.waterSalinityPsu = std::clamp(numOf(rd, "waterSalinityPsu", "water_salinity_psu", stream::kDefaultWaterSalinityPsu), 0.0, 45.0);
    cfg.atmosphere = microwaveAtmosphereConfig(&cfg.warnings);

    const auto& bands = arrayMember(rd, "bands");
    for (size_t i = 0; i < bands.size() && cfg.bands.size() < static_cast<size_t>(stream::kMaxRadarBands); ++i) {
        const auto& item = bands[i];
        if (!item.is_object()) continue;
        double freq = numOf(item, "frequencyGHz", "center_frequency_ghz", -1.0);
        if (freq < 0.0) freq = numOf(item, "center", "frequency", -1.0);
        if (!std::isfinite(freq) || freq < stream::kRadarFreqMinGHz || freq > stream::kRadarFreqMaxGHz) {
            std::ostringstream msg;
            msg << "主动微波波段 #" << (i + 1) << " 频率超出 " << stream::kRadarFreqMinGHz << "–" << stream::kRadarFreqMaxGHz << " GHz，已跳过";
            cfg.warnings.push_back(msg.str());
            continue;
        }
        if (freq > stream::kRadarCalibratedMaxGHz) {
            std::ostringstream msg;
            msg << "主动微波波段 #" << (i + 1) << "（" << freq << " GHz）高于 " << stream::kRadarCalibratedMaxGHz
                << " GHz：土壤 Oh/Mironov 与 Water Cloud 缺省系数为外推";
            cfg.warnings.push_back(msg.str());
        }
        stream::RadarBand b;
        b.name = string(item, "name", "SAR" + std::to_string(i + 1));
        for (auto& c : b.name) if (c == ',' || c == '{' || c == '}' || c == '\r' || c == '\n') c = ' ';
        b.frequencyGHz = freq;
        b.roughnessRmsMm = std::clamp(numOf(item, "roughnessRmsMm", "roughness_rms_mm", defRms, &b.rmsOverride), 0.0, 10000.0);
        b.wcmACo = std::clamp(numOf(item, "wcmACo", "wcm_a_co", defACo), 0.0, 10.0);
        b.wcmACross = std::clamp(numOf(item, "wcmACross", "wcm_a_cross", defACross), 0.0, 10.0);
        b.wcmB = std::clamp(numOf(item, "wcmB", "wcm_b", defB), 0.0, 100.0);
        b.vwcPerLai = std::clamp(numOf(item, "vwcPerLai", "vwc_per_lai", defVwcPerLai), 0.0, 100.0);
        b.maxVwc = std::clamp(numOf(item, "maxVwc", "max_vwc", defMaxVwc), 0.0, 1000.0);
        b.waterWindMs = std::clamp(numOf(item, "waterWindMs", "water_wind_ms", defWind), 0.5, 60.0);
        cfg.bands.push_back(std::move(b));
    }
    // 没有有效 bands 时按 radar.preset 展开（缺省或未知预设回退 Sentinel-1 并写 warning；与像元版同一预设表）。
    if (cfg.bands.empty()) {
        const std::string presetKey = string(rd, "preset", "");
        const auto& table = stream::radarPresets();
        const stream::MicrowaveSensorPreset* preset = presetKey.empty() ? nullptr : stream::findMicrowavePreset(table, presetKey);
        if (!preset) {
            preset = &table.front();
            cfg.warnings.push_back(presetKey.empty()
                ? "radar.enabled=true 但没有有效的 bands 和 preset，按 Sentinel-1 C 波段（5.405 GHz）模拟"
                : "未知的主动微波预设 radar.preset=\"" + presetKey + "\"，已回退 Sentinel-1；可用：" + stream::microwavePresetKeyList(table));
        }
        for (const auto& ch : preset->channels) {
            stream::RadarBand b;
            b.name = ch.name;
            b.frequencyGHz = ch.frequencyGHz;
            b.roughnessRmsMm = defRms;
            b.wcmACo = defACo;
            b.wcmACross = defACross;
            b.wcmB = defB;
            b.vwcPerLai = defVwcPerLai;
            b.maxVwc = defMaxVwc;
            b.waterWindMs = defWind;
            cfg.bands.push_back(std::move(b));
        }
    }
    cfg.enabled = true;
    return cfg;
}

// 定位激光雷达配置，兼容根级工程字段。
const ProjectJson::Json& ProjectJson::lidar() const {
    const auto& cfg = objectMember(m_configuration, "lidar");
    if (!cfg.empty()) return cfg;
    return objectMember(m_root, "lidar");
}

namespace {
// 作用：激光雷达/毫米波雷达配置共用的有界数值读取：缺失或 null 返回 fallback；非数值/非有限值回退并记 warning；
//   越界限幅并记 warning（warning 前缀为节名，如 "lidar."）。
double boundedNumber(const ProjectJson::Json& obj, const char* section, const char* key, double fallback, double lo, double hi,
                     std::vector<std::string>& warnings) {
    if (!obj.is_object()) return fallback;
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_null()) return fallback;
    if (!it->is_number() || !std::isfinite(it->get<double>())) {
        warnings.push_back(std::string(section) + key + " 不是有效数值，已用缺省值");
        return fallback;
    }
    const double value = it->get<double>();
    if (value < lo || value > hi) {
        std::ostringstream msg;
        msg << section << key << "=" << value << " 超出范围 [" << lo << ", " << hi << "]，已限幅";
        warnings.push_back(msg.str());
        return std::clamp(value, lo, hi);
    }
    return value;
}

// 统一文本大小写，便于匹配平台或模式别名。
std::string lowerText(std::string text) {
    for (char& c : text) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return text;
}

// 两个数构成的平面点（[north, east] 或 {north, east}）。
bool northEastPoint(const ProjectJson::Json& value, std::array<double, 2>& out) {
    if (value.is_array() && value.size() >= 2 && value[0].is_number() && value[1].is_number()) {
        out = {value[0].get<double>(), value[1].get<double>()};
    } else if (value.is_object() && value.contains("north") && value.contains("east") &&
               value["north"].is_number() && value["east"].is_number()) {
        out = {value["north"].get<double>(), value["east"].get<double>()};
    } else return false;
    return std::isfinite(out[0]) && std::isfinite(out[1]);
}
}  // namespace

// 作用：解析 configuration.lidar（三维激光雷达点云/全波形模拟）。缺失或 enabled=false 时返回关闭的缺省配置。
// 约定：数值一律按 double 读取（地理原点坐标需要双精度）；非有限值回退缺省；越界值限幅并记 warning；
//   平台/扫描方式的未知取值回退缺省并记 warning（健壮优先，不抛异常）。键名与取值见 physics/lidar_config.h。
histream::lidar::Config ProjectJson::lidarConfig() const {
    histream::lidar::Config cfg;
    const auto& ld = lidar();
    if (ld.empty() || !boolean(ld, "enabled", false)) return cfg;
    auto& warnings = cfg.warnings;
    const auto num = [&](const Json& obj, const char* key, double fallback, double lo, double hi) {
        return boundedNumber(obj, "lidar.", key, fallback, lo, hi, warnings);
    };
    const auto lower = [](std::string text) { return lowerText(std::move(text)); };
    const double big = 1.0e12;
    const std::string platform = lower(string(ld, "platform", "airborne"));
    if (platform == "airborne" || platform == "als" || platform == "uav" || platform == "uls") cfg.platform = histream::lidar::Platform::Airborne;
    else if (platform == "terrestrial" || platform == "tls" || platform == "ground") cfg.platform = histream::lidar::Platform::Terrestrial;
    else if (platform == "spaceborne" || platform == "satellite" || platform == "gedi") cfg.platform = histream::lidar::Platform::Spaceborne;
    else warnings.push_back("未知的 lidar.platform=\"" + platform + "\"，按 airborne 模拟（可用 airborne / terrestrial / spaceborne）");
    cfg.wavelengthNm = num(ld, "wavelengthNm", cfg.wavelengthNm, 400.0, 2500.0);
    cfg.beamDivergenceMrad = num(ld, "beamDivergenceMrad", cfg.beamDivergenceMrad, -1.0, 100.0);
    cfg.pulseWidthNs = num(ld, "pulseWidthNs", cfg.pulseWidthNs, -1.0, 100.0);
    cfg.footprintSamples = static_cast<int>(num(ld, "footprintSamples", cfg.footprintSamples, -1.0, 4096.0));
    cfg.maxReturns = static_cast<int>(num(ld, "maxReturns", cfg.maxReturns, 1.0, 7.0));
    cfg.detectionThreshold = num(ld, "detectionThreshold", cfg.detectionThreshold, -1.0, 10.0);
    cfg.referenceRangeM = num(ld, "referenceRangeM", cfg.referenceRangeM, -1.0, 1.0e7);
    cfg.maxRangeM = num(ld, "maxRangeM", cfg.maxRangeM, -1.0, 1.0e7);
    // 2026-12-15：≤0 为“按平台缺省”的哨兵，但极小正数会被当作有效值（发散角≈0 使光斑子射线退化为一条、
    //   参考距离≈0 使回波振幅 (R_ref/R)² 全部低于门限、量程≈0 没有回波）。正数低于物理下限时夹到下限并记 warning。
    const auto sentinelFloor = [&](double& value, const char* key, double minimum) {
        if (value > 0.0 && value < minimum) {
            std::ostringstream msg;
            msg << "lidar." << key << "=" << value << " 低于下限 " << minimum << "，按 " << minimum << " 计算（≤0 表示按平台缺省）";
            warnings.push_back(msg.str());
            value = minimum;
        }
    };
    sentinelFloor(cfg.beamDivergenceMrad, "beamDivergenceMrad", 0.01);
    sentinelFloor(cfg.pulseWidthNs, "pulseWidthNs", 0.1);
    sentinelFloor(cfg.detectionThreshold, "detectionThreshold", 1.0e-6);
    sentinelFloor(cfg.referenceRangeM, "referenceRangeM", 1.0);
    sentinelFloor(cfg.maxRangeM, "maxRangeM", 1.0);
    cfg.rangeNoiseM = num(ld, "rangeNoiseM", cfg.rangeNoiseM, 0.0, 10.0);
    cfg.binNs = num(ld, "binNs", cfg.binNs, 0.05, 20.0);
    cfg.atmosphereTransmittance = num(ld, "atmosphereTransmittance", cfg.atmosphereTransmittance, 0.0, 1.0);
    cfg.leafTransmission = boolean(ld, "leafTransmission", cfg.leafTransmission);
    cfg.maxInteractions = static_cast<int>(num(ld, "maxInteractions", cfg.maxInteractions, 1.0, 1024.0));
    cfg.seed = static_cast<uint32_t>(num(ld, "seed", cfg.seed, 0.0, 4294967295.0));
    if (const auto it = ld.find("waveform"); it != ld.end() && it->is_boolean()) cfg.waveform = it->get<bool>() ? 1 : 0;
    cfg.maxPulses = static_cast<long long>(num(ld, "maxPulses", static_cast<double>(cfg.maxPulses), 1.0, 2.0e9));
    cfg.originEast = num(ld, "originEast", 0.0, -big, big);
    cfg.originNorth = num(ld, "originNorth", 0.0, -big, big);
    cfg.originHeight = num(ld, "originHeight", 0.0, -1.0e6, 1.0e6);
    cfg.epsg = static_cast<int>(num(ld, "epsg", 0.0, 0.0, 65535.0));
    cfg.fileName = string(ld, "fileName", cfg.fileName);
    if (cfg.fileName.empty()) cfg.fileName = "lidar";

    // 两个数构成的点（[north, east] 或 {north, east}）。
    const auto pointOf = [](const Json& value, std::array<double, 2>& out) { return northEastPoint(value, out); };

    const auto& air = objectMember(ld, "airborne");
    auto& a = cfg.airborne;
    a.altitudeM = num(air, "altitudeM", a.altitudeM, 1.0, 100000.0);
    a.speedMs = num(air, "speedMs", a.speedMs, 0.1, 1000.0);
    a.pulseRateHz = num(air, "pulseRateHz", a.pulseRateHz, 1.0, 1.0e7);
    a.scanRateHz = num(air, "scanRateHz", a.scanRateHz, 0.01, 10000.0);
    a.scanAngleDeg = num(air, "scanAngleDeg", a.scanAngleDeg, 0.0, 75.0);
    a.headingDeg = num(air, "headingDeg", a.headingDeg, -360.0, 720.0);
    a.overlap = num(air, "overlap", a.overlap, 0.0, 0.9);
    const std::string pattern = lower(string(air, "pattern", string(air, "scanPattern", "oscillating")));
    if (pattern == "oscillating" || pattern == "zigzag") a.pattern = histream::lidar::ScanPattern::Oscillating;
    else if (pattern == "line" || pattern == "rotating" || pattern == "polygon") a.pattern = histream::lidar::ScanPattern::Line;
    else if (pattern == "conic" || pattern == "palmer") a.pattern = histream::lidar::ScanPattern::Conic;
    else warnings.push_back("未知的 lidar.airborne.pattern=\"" + pattern + "\"，按 oscillating（摆镜往复）扫描");
    for (const auto& line : arrayMember(air, "lines")) {
        std::array<double, 2> p0{}, p1{};
        bool ok = false;
        if (line.is_array() && line.size() >= 4) {
            ok = true;
            for (int k = 0; k < 4; ++k) ok = ok && line[k].is_number() && std::isfinite(line[k].get<double>());
            if (ok) { p0 = {line[0].get<double>(), line[1].get<double>()}; p1 = {line[2].get<double>(), line[3].get<double>()}; }
        } else if (line.is_object()) {
            ok = pointOf(line.value("start", Json()), p0) && pointOf(line.value("end", Json()), p1);
        }
        if (ok) a.lines.push_back({p0[0], p0[1], p1[0], p1[1]});
        else warnings.push_back("lidar.airborne.lines 中有无法识别的航线（应为 [north0, east0, north1, east1] 或 {start, end}），已忽略");
    }

    const auto& tls = objectMember(ld, "terrestrial");
    auto& t = cfg.terrestrial;
    for (const auto& station : arrayMember(tls, "stations")) {
        std::array<double, 2> p{};
        double height = 1.5;
        if (station.is_array() && station.size() >= 3 && station[2].is_number()) height = station[2].get<double>();
        else if (station.is_object() && station.contains("height") && station["height"].is_number()) height = station["height"].get<double>();
        if (pointOf(station, p) && std::isfinite(height)) t.stations.push_back({p[0], p[1], std::clamp(height, 0.0, 1000.0)});
        else warnings.push_back("lidar.terrestrial.stations 中有无法识别的站点（应为 [north, east, 离地高度]），已忽略");
    }
    t.azimuthStartDeg = num(tls, "azimuthStartDeg", t.azimuthStartDeg, -360.0, 720.0);
    t.azimuthEndDeg = num(tls, "azimuthEndDeg", t.azimuthEndDeg, -360.0, 720.0);
    t.elevationMinDeg = num(tls, "elevationMinDeg", t.elevationMinDeg, -90.0, 90.0);
    t.elevationMaxDeg = num(tls, "elevationMaxDeg", t.elevationMaxDeg, -90.0, 90.0);
    t.angularStepDeg = num(tls, "angularStepDeg", t.angularStepDeg, 0.001, 10.0);
    t.pulseRateHz = num(tls, "pulseRateHz", t.pulseRateHz, 1.0, 1.0e7);

    const auto& sp = objectMember(ld, "spaceborne");
    auto& s = cfg.spaceborne;
    s.altitudeM = num(sp, "altitudeM", s.altitudeM, 1000.0, 2.0e6);
    s.footprintDiameterM = num(sp, "footprintDiameterM", s.footprintDiameterM, 0.1, 1000.0);
    s.alongTrackSpacingM = num(sp, "alongTrackSpacingM", s.alongTrackSpacingM, 1.0, 1.0e5);
    s.crossTrackSpacingM = num(sp, "crossTrackSpacingM", s.crossTrackSpacingM, 1.0, 1.0e5);
    s.headingDeg = num(sp, "headingDeg", s.headingDeg, -360.0, 720.0);
    s.offNadirDeg = num(sp, "offNadirDeg", s.offNadirDeg, -30.0, 30.0);
    cfg.enabled = true;
    return cfg;
}

// 定位毫米波点云传感器配置，兼容根级工程字段。
const ProjectJson::Json& ProjectJson::mmwave() const {
    const auto& cfg = objectMember(m_configuration, "mmwave");
    if (!cfg.empty()) return cfg;
    return objectMember(m_root, "mmwave");
}

// 作用：解析 configuration.mmwave（三维主动毫米波雷达点云）。缺失或 enabled=false 时返回关闭的缺省配置。
// 约定：同 lidarConfig（有界数值、未知取值回退并记 warning）。表面散射参数（土壤水分、介电常数、粗糙度、Water Cloud、
//   二面角、水面风速/盐度等）用 radar 节同一键名写在 mmwave 节内，由 radarConfigFrom 解析为单波段（frequencyGHz）。
histream::mmwave::Config ProjectJson::mmwaveConfig() const {
    histream::mmwave::Config cfg;
    const auto& mw = mmwave();
    if (mw.empty() || !boolean(mw, "enabled", false)) return cfg;
    auto& warnings = cfg.warnings;
    const auto num = [&](const char* key, double fallback, double lo, double hi) {
        return boundedNumber(mw, "mmwave.", key, fallback, lo, hi, warnings);
    };
    const std::string platform = lowerText(string(mw, "platform", "vehicle"));
    if (platform == "vehicle" || platform == "car" || platform == "automotive") cfg.platform = histream::mmwave::Platform::Vehicle;
    else if (platform == "station" || platform == "roadside" || platform == "fixed") cfg.platform = histream::mmwave::Platform::Station;
    else if (platform == "uav" || platform == "drone" || platform == "airborne") cfg.platform = histream::mmwave::Platform::Uav;
    else warnings.push_back("未知的 mmwave.platform=\"" + platform + "\"，按 vehicle 模拟（可用 vehicle / station / uav）");
    cfg.frequencyGHz = num("frequencyGHz", cfg.frequencyGHz, stream::kRadarFreqMinGHz, stream::kRadarFreqMaxGHz);
    if (cfg.frequencyGHz < 30.0)
        warnings.push_back("mmwave.frequencyGHz 低于 30 GHz（不属毫米波），按同一雷达方程与表面算子照常模拟");
    cfg.bandwidthGHz = num("bandwidthGHz", cfg.bandwidthGHz, 0.01, 10.0);
    const std::string pol = lowerText(string(mw, "polarization", "VV"));
    if (pol == "vv") cfg.polarization = histream::mmwave::Polarization::VV;
    else if (pol == "hh") cfg.polarization = histream::mmwave::Polarization::HH;
    else if (pol == "vh" || pol == "hv") cfg.polarization = histream::mmwave::Polarization::VH;
    else warnings.push_back("未知的 mmwave.polarization=\"" + pol + "\"，按 VV");
    cfg.maxRangeM = num("maxRangeM", cfg.maxRangeM, 1.0, 5000.0);
    cfg.fovAzimuthDeg = num("fovAzimuthDeg", cfg.fovAzimuthDeg, 0.1, 89.0);
    cfg.fovElevationDeg = num("fovElevationDeg", cfg.fovElevationDeg, 0.0, 89.0);
    cfg.azimuthResolutionDeg = num("azimuthResolutionDeg", cfg.azimuthResolutionDeg, 0.05, 60.0);
    cfg.elevationResolutionDeg = num("elevationResolutionDeg", cfg.elevationResolutionDeg, 0.05, 60.0);
    cfg.beamwidthAzimuthDeg = num("beamwidthAzimuthDeg", cfg.beamwidthAzimuthDeg, -1.0, 180.0);
    cfg.beamwidthElevationDeg = num("beamwidthElevationDeg", cfg.beamwidthElevationDeg, -1.0, 180.0);
    // 2026-12-15：波束宽度 ≤0 为“按视场缺省”的哨兵；极小正数使视场边缘方向图增益下溢为 0，RCS 反演写出 inf。
    //   正数低于 0.5° 时夹到 0.5° 并记 warning。
    for (auto [value, key] : {std::pair<double*, const char*>{&cfg.beamwidthAzimuthDeg, "beamwidthAzimuthDeg"},
                              std::pair<double*, const char*>{&cfg.beamwidthElevationDeg, "beamwidthElevationDeg"}}) {
        constexpr double kMinBeamwidthDeg = 0.5;
        if (*value > 0.0 && *value < kMinBeamwidthDeg) {
            std::ostringstream msg;
            msg << "mmwave." << key << "=" << *value << "° 低于下限 " << kMinBeamwidthDeg << "°，按 " << kMinBeamwidthDeg << "° 计算";
            warnings.push_back(msg.str());
            *value = kMinBeamwidthDeg;
        }
    }
    cfg.raySpacingDeg = num("raySpacingDeg", cfg.raySpacingDeg, -1.0, 10.0);
    cfg.transmitPowerDbm = num("transmitPowerDbm", cfg.transmitPowerDbm, -30.0, 80.0);
    cfg.antennaGainDbi = num("antennaGainDbi", cfg.antennaGainDbi, -10.0, 60.0);
    cfg.noiseFigureDb = num("noiseFigureDb", cfg.noiseFigureDb, 0.0, 40.0);
    cfg.integrationTimeMs = num("integrationTimeMs", cfg.integrationTimeMs, 0.01, 10000.0);
    cfg.systemLossDb = num("systemLossDb", cfg.systemLossDb, 0.0, 40.0);
    cfg.pfa = num("pfa", cfg.pfa, 1.0e-12, 0.1);
    cfg.minSnrDb = num("minSnrDb", cfg.minSnrDb, -10.0, 60.0);
    cfg.cfarGuardCells = static_cast<int>(num("cfarGuardCells", cfg.cfarGuardCells, 0.0, 64.0));
    cfg.cfarTrainingCells = static_cast<int>(num("cfarTrainingCells", cfg.cfarTrainingCells, 1.0, 256.0));
    cfg.maxDetections = static_cast<int>(num("maxDetections", cfg.maxDetections, 1.0, 1.0e6));
    cfg.coherent = boolean(mw, "coherent", cfg.coherent);
    cfg.thermalNoise = boolean(mw, "thermalNoise", cfg.thermalNoise);
    cfg.multipath = boolean(mw, "multipath", cfg.multipath);
    cfg.maxLeafHits = static_cast<int>(num("maxLeafHits", cfg.maxLeafHits, 1.0, 256.0));
    cfg.airTemperatureK = num("airTemperatureK", cfg.airTemperatureK, 200.0, 340.0);
    cfg.airPressureHpa = num("airPressureHpa", cfg.airPressureHpa, 300.0, 1100.0);
    cfg.waterVaporDensityGm3 = num("waterVaporDensityGm3", cfg.waterVaporDensityGm3, 0.0, 60.0);
    cfg.fogLiquidWaterGm3 = num("fogLiquidWaterGm3", cfg.fogLiquidWaterGm3, 0.0, 5.0);
    for (const auto& point : arrayMember(mw, "path")) {
        std::array<double, 2> p{};
        if (northEastPoint(point, p)) cfg.path.push_back(p);
        else warnings.push_back("mmwave.path 中有无法识别的点（应为 [north, east] 或 {north, east}），已忽略");
    }
    cfg.heightM = num("heightM", cfg.heightM, -1.0, 10000.0);
    cfg.speedMs = num("speedMs", cfg.speedMs, -1.0, 300.0);
    cfg.frameRateHz = num("frameRateHz", cfg.frameRateHz, 0.1, 1000.0);
    cfg.maxFrames = static_cast<int>(num("maxFrames", cfg.maxFrames, 1.0, 10000.0));
    cfg.boresightAzimuthDeg = num("boresightAzimuthDeg", cfg.boresightAzimuthDeg, -360.0, 720.0);
    cfg.mountAzimuthDeg = num("mountAzimuthDeg", cfg.mountAzimuthDeg, -360.0, 360.0);
    cfg.tiltDeg = num("tiltDeg", cfg.tiltDeg, -90.0, 90.0);
    cfg.seed = static_cast<uint32_t>(num("seed", cfg.seed, 0.0, 4294967295.0));
    cfg.rangeAzimuthMap = boolean(mw, "rangeAzimuthMap", cfg.rangeAzimuthMap);
    const double big = 1.0e12;
    cfg.originEast = num("originEast", 0.0, -big, big);
    cfg.originNorth = num("originNorth", 0.0, -big, big);
    cfg.originHeight = num("originHeight", 0.0, -1.0e6, 1.0e6);
    cfg.epsg = static_cast<int>(num("epsg", 0.0, 0.0, 65535.0));
    cfg.fileName = string(mw, "fileName", cfg.fileName);
    if (cfg.fileName.empty()) cfg.fileName = "mmwave";
    // 表面散射：mmwave 节当作 radar 节解析，波段只有一个（frequencyGHz）；radar 节自身的 bands/preset 不参与。
    Json surface = mw;
    surface.erase("preset");
    surface["bands"] = Json::array({Json{{"name", "mmWave"}, {"frequencyGHz", cfg.frequencyGHz}}});
    cfg.surface = radarConfigFrom(surface);
    for (auto& w : cfg.surface.warnings) warnings.push_back("mmwave: " + w);
    cfg.surface.warnings.clear();
    if (cfg.surface.bands.empty()) warnings.push_back("mmwave 表面散射波段无效，毫米波模拟将跳过");
    cfg.enabled = true;
    return cfg;
}

// 作用：把工程内的路径字符串解析为绝对/规范化路径。
// 规则：绝对路径原样规范化；相对路径先相对工程目录；若不存在且以 assets 开头，
//       则从可执行文件目录逐级向上查找同名 assets 资源，找不到仍返回工程目录下的路径。
std::filesystem::path ProjectJson::resolve(const std::string& value) const {
    if (value.empty()) return {};
    // JSON strings are UTF-8; a plain std::string path would be decoded with
    // the ANSI code page and garble non-ASCII names.
    const std::filesystem::path path = std::filesystem::u8path(value);
    if (path.is_absolute()) return path.lexically_normal();
    const std::filesystem::path local = (projectDirectory() / path).lexically_normal();
    std::error_code existsError;
    if (std::filesystem::exists(local, existsError) || path.begin() == path.end() || *path.begin() != "assets")
        return local;
    for (std::filesystem::path parent = executableDirectory(); !parent.empty(); parent = parent.parent_path()) {
        const std::filesystem::path candidate = (parent / path).lexically_normal();
        existsError.clear();
        if (std::filesystem::exists(candidate, existsError)) return candidate;
        if (parent == parent.root_path()) break;
    }
    return local;
}

// 输出目录：configuration.outDir（缺省 "output"），相对工程目录解析。
std::filesystem::path ProjectJson::outputDirectory() const {
    return resolve(string(m_configuration, "outDir", "output"));
}

// 随程序发布的 defined/ 目录（光谱、气象等内置数据），位于可执行文件旁。
std::filesystem::path ProjectJson::runtimeDefinedDirectory() const {
    return executableDirectory() / "defined";
}

// 作用：气象文件路径。path 为空、defined/meteo.txt 或 GUI 的占位文本
//       "stream-engine 内置气象数据" 时使用内置 defined/meteo.txt，否则按工程路径解析。
std::filesystem::path ProjectJson::meteorologyPath() const {
    const std::string value = string(meteorology(), "path", "defined/meteo.txt");
    if (value.empty() || value == "defined/meteo.txt" || value == "HiStream 内置气象数据")
        return runtimeDefinedDirectory() / "meteo.txt";
    return resolve(value);
}

// 作用：把数组、数字或字符串（分隔符 , ; 空格）解析为 float 列表。
// 说明：数组中非数字项、字符串中无法解析或非有限的片段被静默丢弃。
std::vector<float> ProjectJson::numbers(const Json& value) {
    std::vector<float> result;
    if (value.is_array()) {
        for (const auto& item : value) if (item.is_number()) result.push_back(item.get<float>());
        return result;
    }
    std::string text;
    if (value.is_string()) text = value.get<std::string>();
    else if (value.is_number()) text = value.dump();
    std::replace(text.begin(), text.end(), ';', ',');
    std::replace(text.begin(), text.end(), ' ', ',');
    std::istringstream input(text);
    std::string token;
    while (std::getline(input, token, ',')) {
        if (token.empty()) continue;
        try {
            const float parsed = std::stof(token);
            if (std::isfinite(parsed)) result.push_back(parsed);
        } catch (...) {}
    }
    return result;
}

// 作用：把字符串数组或逗号分隔的字符串解析为名称列表（逗号分隔时去首尾空白、跳过空项）。
std::vector<std::string> ProjectJson::names(const Json& value) {
    std::vector<std::string> result;
    if (value.is_array()) {
        for (const auto& item : value) if (item.is_string()) result.push_back(item.get<std::string>());
        return result;
    }
    if (!value.is_string()) return result;
    std::istringstream input(value.get<std::string>());
    std::string token;
    const auto addTrimmed = [&result](std::string part) {
        const auto first = part.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) return;
        const auto last = part.find_last_not_of(" \t\r\n");
        result.push_back(part.substr(first, last - first + 1));
    };
    while (std::getline(input, token, ',')) addTrimmed(token);
    return result;
}

// 宽松取字符串：键缺失或为 null 回退 fallback；非字符串值以 JSON 文本（dump）返回。
std::string ProjectJson::string(const Json& object, const char* key, const std::string& fallback) {
    if (!object.is_object()) return fallback;
    const auto found = object.find(key);
    if (found == object.end()) return fallback;
    if (found->is_string()) return found->get<std::string>();
    return found->is_null() ? fallback : found->dump();
}

// 宽松取浮点数：接受数值或可解析的字符串；解析失败或非有限值回退 fallback。
float ProjectJson::number(const Json& object, const char* key, float fallback) {
    if (!object.is_object()) return fallback;
    const auto found = object.find(key);
    if (found == object.end()) return fallback;
    try {
        if (found->is_number()) return clean(found->get<float>(), fallback);
        if (found->is_string()) return clean(std::stof(found->get<std::string>()), fallback);
    } catch (...) {}
    return fallback;
}

// 宽松取整数：整型值饱和到 int 范围（防止溢出）；浮点/字符串经 number 后四舍五入。
int ProjectJson::integer(const Json& object, const char* key, int fallback) {
    if (!object.is_object()) return fallback;
    const auto found = object.find(key);
    if (found == object.end()) return fallback;
    if (found->is_number_unsigned()) {
        const unsigned long long value = found->get<unsigned long long>();
        return value > 2147483647ULL ? 2147483647 : static_cast<int>(value);
    }
    if (found->is_number_integer()) {
        const long long value = found->get<long long>();
        if (value > 2147483647LL) return 2147483647;
        if (value < -2147483647LL - 1) return -2147483647 - 1;
        return static_cast<int>(value);
    }
    return static_cast<int>(std::lround(number(object, key, static_cast<float>(fallback))));
}

// 宽松取布尔：接受 bool、整数（非 0 为真）、字符串 "true"/"1"；其他类型回退 fallback。
bool ProjectJson::boolean(const Json& object, const char* key, bool fallback) {
    if (!object.is_object()) return fallback;
    const auto found = object.find(key);
    if (found == object.end()) return fallback;
    if (found->is_boolean()) return found->get<bool>();
    if (found->is_number_integer()) return found->get<int>() != 0;
    if (found->is_string()) return found->get<std::string>() == "true" || found->get<std::string>() == "1";
    return fallback;
}

// 作用：判断工程是否至少有一个启用镜面反射的表面（背景或任一对象/网格）。
// 说明：每个绑定（背景、对象、网格）的镜面开关可以是新写法 specularEnabled/specular.enabled，
//       也可以缺省，缺省时回退旧写法——control.specularEnabled（缺省开）加光谱项
//       specular.enabled 且 fraction>0（fraction 缺省 0.5）。
bool ProjectJson::hasSpecularReflection() const {
    // 光谱项的 specular 设置是否生效：enabled 且 fraction>0。
    const auto enabled = [](const Json& setting) {
        return boolean(setting, "enabled", false) && number(setting, "fraction", 0.5f) > 0.0f;
    };
    // 旧工程兼容：绑定未声明镜面开关时，由 control 总开关与同名光谱项的 specular 设置决定。
    const auto legacy = [&](const std::string& name) {
        if (!boolean(control(), "specularEnabled", true)) return false;
        for (const auto& spectrum : spectra())
            if (string(spectrum, "name") == name) return enabled(objectMember(spectrum, "specular"));
        return false;
    };
    // 判断单个绑定（背景/对象/网格）：按 spectralName（缺省 fallback）找光谱项，
    // 绑定自身开关为开且该光谱项 specular.fraction>0 才算启用。
    const auto bindingEnabled = [&](const Json& binding, const std::string& fallback) {
        const std::string name = string(binding, "spectralName", fallback);
        if (!binding.contains("specularEnabled") &&
            (!binding.contains("specular") || !binding["specular"].is_object())) return legacy(name);
        const bool active = binding.contains("specularEnabled")
            ? boolean(binding, "specularEnabled", false)
            : boolean(binding["specular"], "enabled", false);
        if (!active) return false;
        for (const auto& spectrum : spectra())
            if (string(spectrum, "name") == name)
                return number(objectMember(spectrum, "specular"), "fraction", 0.5f) > 0.0f;
        return false;
    };
    // 背景默认光谱名 soil；对象未写 spectralName 时同样回退 soil，网格回退到所属对象的名称。
    if (bindingEnabled(objectMember(scene(), "background"), "soil")) return true;
    for (const auto& object : objects()) {
        const auto bindings = arrayMember(object, "meshes");
        const auto fallback = string(object, "spectralName", "soil");
        if (bindings.empty()) {
            if (bindingEnabled(object, fallback)) return true;
        } else {
            for (const auto& mesh : bindings) if (bindingEnabled(mesh, fallback)) return true;
        }
    }
    return false;
}

// Sensor band list.  MUST stay rule-for-rule identical to sensorBandValues() in
// src/renderer/src/project-schema.js: the server rasterizes Facet results with
// the JS list, so any difference in band count or order makes it read the
// per-band records at the wrong offsets.  JS rules reproduced here:
//   * values are rounded to 6 decimals (cleanNumber) and de-duplicated on that key;
//   * a continuous range yields floor((end-start)/step + 1e-9) + 1 bands and also
//     appends `end` when the step does not land on it exactly;
//   * custom bands keep their room: the range is truncated to 800 - (#custom);
//   * the merged list is sorted by wavelength and then truncated to 800.
// Arithmetic is done in double as in JS; the result is converted to float last.
// （规则说明见上方原注释）实现分三步：解析自定义波段 → 生成连续范围 → 去重、排序、截断。
std::vector<float> ProjectJson::sensorBands() const {
    // 以下几个 lambda 复刻 JS 的数值语义（Number、truthiness 等），保持与前端结果一致。
    constexpr size_t kMaxSensorBands = 800;  // project-schema.js MAX_SENSOR_BANDS
    const auto cleanNumber = [](double value) { return std::round(value * 1000000.0) / 1000000.0; };
    const auto bandKey = [](double cleaned) { return std::llround(cleaned * 1000000.0); };
    // JS Number(token): the whole token must be numeric.
    const auto parseNumber = [](const std::string& token, double& parsed) {
        if (token.empty()) return false;
        char* end = nullptr;
        parsed = std::strtod(token.c_str(), &end);
        return end == token.c_str() + token.size() && std::isfinite(parsed);
    };
    // project-schema.js number(value, fallback): null/blank -> fallback.
    const auto jsNumber = [&](const char* key, double fallback) {
        const Json& owner = sensor();
        const auto found = owner.find(key);
        if (found == owner.end() || found->is_null()) return fallback;
        double parsed = fallback;
        if (found->is_number()) parsed = found->get<double>();
        else if (found->is_boolean()) parsed = found->get<bool>() ? 1.0 : 0.0;
        else if (found->is_string()) {
            std::string text = found->get<std::string>();
            const auto first = text.find_first_not_of(" \t\r\n");
            if (first == std::string::npos) return fallback;
            text = text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1);
            if (!parseNumber(text, parsed)) return fallback;
        } else return fallback;
        return std::isfinite(parsed) ? parsed : fallback;
    };
    // JS truthiness of sensor.continuousBands.
    const auto truthy = [&](const char* key) {
        const Json& owner = sensor();
        const auto found = owner.find(key);
        if (found == owner.end() || found->is_null()) return false;
        if (found->is_boolean()) return found->get<bool>();
        if (found->is_number()) { const double v = found->get<double>(); return v != 0.0 && !std::isnan(v); }
        if (found->is_string()) return !found->get<std::string>().empty();
        return true;
    };
    // JS: String(sensor.bands || '').split(/[\s,;]+/).map(Number).filter(finite && > 0)
    // 步骤 1：解析 sensor.bands 中的自定义波段（分隔符为空白、逗号、分号；仅保留 >0 的有限数）。
    std::vector<double> custom;
    {
        std::string text;
        const Json& owner = sensor();
        const auto found = owner.find("bands");
        if (found != owner.end()) {
            const auto append = [&text](const Json& item) {
                if (!text.empty()) text += ',';
                if (item.is_string()) text += item.get<std::string>();
                else if (item.is_number()) text += item.dump();
            };
            if (found->is_array()) for (const auto& item : *found) append(item);
            else if (found->is_string() || found->is_number()) append(*found);
        }
        std::string token;
        const auto flush = [&]() {
            double parsed = 0.0;
            if (parseNumber(token, parsed) && parsed > 0.0) custom.push_back(parsed);
            token.clear();
        };
        for (const char ch : text) {
            if (ch == ',' || ch == ';' || std::isspace(static_cast<unsigned char>(ch))) flush();
            else token += ch;
        }
        flush();
    }
    // 记录自定义波段的去重键（6 位小数），用于从 800 的上限中为其预留名额。
    std::set<long long> customKeys;
    for (double value : custom) customKeys.insert(bandKey(cleanNumber(value)));

    // 步骤 2：若启用 continuousBands，按 bandStart/bandEnd/bandStep（缺省 400/2500/10）生成连续波段。
    std::vector<double> merged;
    if (truthy("continuousBands")) {
        const double start = jsNumber("bandStart", 400.0);
        const double end = jsNumber("bandEnd", 2500.0);
        const double step = jsNumber("bandStep", 10.0);
        if (start > 0.0 && end >= start && step > 0.0) {
            // 1e-9 容差避免浮点误差少算最后一个波段；capacity 为扣除自定义波段后的剩余名额。
            const double count = std::floor((end - start) / step + 1e-9) + 1.0;
            const double capacity = static_cast<double>(
                kMaxSensorBands > customKeys.size() ? kMaxSensorBands - customKeys.size() : 0);
            const size_t generated = static_cast<size_t>((std::min)(count, capacity));
            for (size_t index = 0; index < generated; ++index)
                merged.push_back(cleanNumber(start + static_cast<double>(index) * step));
            if (count <= capacity && static_cast<double>(merged.size()) < capacity &&
                std::abs(start + (count - 1.0) * step - end) > 1e-6)
                merged.push_back(cleanNumber(end));
        }
    }
    // 步骤 3：合并自定义波段，6 位小数去重，升序排序，超过 800 截断（并向 stderr 报告）。
    merged.insert(merged.end(), custom.begin(), custom.end());
    std::vector<double> unique;
    std::set<long long> keys;
    for (double value : merged) {
        const double cleaned = cleanNumber(value);
        if (keys.insert(bandKey(cleaned)).second) unique.push_back(cleaned);
    }
    std::sort(unique.begin(), unique.end());
    if (unique.size() > kMaxSensorBands) {
        // Same truncation as JS slice(0, 800); report it instead of dropping silently.
        std::cerr << "stream-engine: sensor band list truncated from " << unique.size()
                  << " to " << kMaxSensorBands << " bands\n";
        unique.resize(kMaxSensorBands);
    }
    std::vector<float> values;
    values.reserve(unique.size());
    for (double value : unique) values.push_back(static_cast<float>(value));
    // The engine needs at least one band; the GUI rejects an empty list
    // (validateProject) and server.mjs falls back to the same 10500 nm.
    if (values.empty()) values.push_back(10500.0f);
    return values;
}

// 作用：生成传感器观测角列表，每项 {VZA, VAA}（度）。
// 模式：perspective 投影只取单个 vza/vaa；否则按 principalPlane（主平面+垂直主平面）、
//       hemisphere（128 个半球均匀采样）或单角度（二者都关时）生成。
// 说明：VZA 限幅到 [0,89.999]；VAA 归一化到 [0,360)；key 以 1e-4 度量化去重，
//       天顶（VZA≈0）不论 VAA 合并为一项。
std::vector<std::array<float, 2>> ProjectJson::viewAngles() const {
    std::vector<std::array<float, 2>> result;
    std::set<std::pair<int, int>> keys;
    // 添加一个观测角：限幅、归一化 VAA、去重后加入 result。
    const auto add = [&](float vza, float vaa) {
        vza = std::clamp(vza, 0.0f, 89.999f);
        vaa = std::fmod(std::fmod(vaa, 360.0f) + 360.0f, 360.0f);
        const auto key = vza < 1e-6f ? std::pair<int, int>{0, 0}
                                     : std::pair<int, int>{static_cast<int>(std::lround(vza * 10000)), static_cast<int>(std::lround(vaa * 10000))};
        if (keys.insert(key).second) result.push_back({vza, vaa});
    };
    if (string(sensor(), "projection", "parallel") == "perspective") {
        add(number(sensor(), "vza", 0.0f), number(sensor(), "vaa", 0.0f));
        return result;
    }
    const bool principal = boolean(sensor(), "principalPlane", false);
    const bool hemisphere = boolean(sensor(), "hemisphere", false);
    const float solarAzimuth = number(light(), "azimuth", 0.0f);
    if (!principal && !hemisphere) add(number(sensor(), "vza", 0.0f), number(sensor(), "vaa", 0.0f));
    // 主平面：VAA = 太阳方位 + offset（0 为主平面，90 为垂直主平面）；
    // VZA 从 -75 到 75 步长 5，负角度代表对侧（VAA 加 180）。
    if (principal) for (float offset : {0.0f, 90.0f})
        for (int angle = -75; angle <= 75; angle += 5)
            add(static_cast<float>(std::abs(angle)), solarAzimuth + offset + (angle < 0 ? 180.0f : 0.0f));
    // 半球采样：cos(VZA) 在 [cos75°, 1] 上等间隔，方位角按黄金角（约 137.5°）递增，
    // 得到近似均匀的 128 个方向。
    if (hemisphere) {
        const float golden = static_cast<float>(3.14159265358979323846 * (3.0 - std::sqrt(5.0)));
        const float minimumCosine = std::cos(75.0f * 3.14159265358979323846f / 180.0f);
        for (int index = 0; index < 128; ++index) {
            // Match TiRT-EB: sample the VZA 0..75 degree spherical cap, not
            // the complete hemisphere down to the 90-degree horizon.
            const float cosine = 1.0f - (1.0f - minimumCosine)
                * static_cast<float>(index) / 127.0f;
            add(std::acos(cosine) * 180.0f / 3.14159265358979323846f,
                index * golden * 180.0f / 3.14159265358979323846f);
        }
    }
    return result;
}
