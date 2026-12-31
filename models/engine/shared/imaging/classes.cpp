// ==========================================================================
// 文件：classes.cpp
// 功能：读取地类参数表 classes/classes.json（kind = stream-classes，schemaVersion = 1），填充 ClassTable。
// 主要模块：
//   1. number()：带类型与有限性检查的数值字段读取（缺省返回 fallback）
//   2. readGround()：读取地面热/辐射/阻抗参数并校验范围（热惯量可换算体积热容）
//   3. ClassTable::find()：按像元地类码（浮点，四舍五入到 0–255）查表，缺失返回 nullptr
//   4. loadClassTable()：解析土壤光学、大气、空气动力学、各地类的冠层/叶片/光合/地面参数
// 数据流：classes.json → loadClassTable → ClassTable（256 项）→ shared/imaging/image.cpp 逐像元取参数。
// 关系：类型定义在 classes.h，冠层/叶片/BSM 结构在 physics/types.h，光合/空气动力学/地面在 pixeleb/energy.h。
// 约定：缺省值与 TiRT/TIRTEB read_defined 对齐（见 docs/stream-porting.md“地类参数”）；参数错误一律抛 std::runtime_error，
//       消息为中文并指出出错的地类字段路径（如 classes[13].ground）。
// ==========================================================================

#include "classes.h"
#include "../io/raster.h"

#include <cpl_json.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <functional>
#include <initializer_list>
#include <stdexcept>
#include <vector>

namespace stream {
namespace {

// 作用：读取 JSON 数值字段。键不存在返回 fallback；类型不是整数/长整/浮点，或值非有限，抛出带 context 的错误。
// 说明：不接受字符串形式的数字，避免静默当作 0。
double number(const CPLJSONObject& object, const char* key, double fallback, const std::string& context)
{
    const auto value = object.GetObj(key);
    if (!value.IsValid()) return fallback;
    const auto type = value.GetType();
    if (type != CPLJSONObject::Type::Integer && type != CPLJSONObject::Type::Long && type != CPLJSONObject::Type::Double)
        throw std::runtime_error("地类参数 " + context + "." + key + " 须为数值");
    const double result = value.ToDouble();
    if (!std::isfinite(result)) throw std::runtime_error("地类参数 " + context + "." + key + " 无效");
    return result;
}

// 地面到冠层空气的传热路径。整段阻抗与按摩擦速度计算边界层不能同时指定。
void readGroundExchange(const CPLJSONObject& object, Ground& g, const std::string& context)
{
    g.roughness = number(object, "roughness", g.roughness, context);
    g.soilBoundaryResistance = number(object, "soilBoundaryResistance", g.soilBoundaryResistance, context);
    g.boundaryKb = number(object, "boundaryKb", g.boundaryKb, context);
    const auto air = object.GetObj("canopyAirResistance");
    if (air.IsValid()) {
        if (air.GetType() != CPLJSONObject::Type::Object)
            throw std::runtime_error(context + ".canopyAirResistance 须为包含 unstable、stable 的对象");
        g.canopyUnstable = number(air, "unstable", -1, context + ".canopyAirResistance");
        g.canopyStable = number(air, "stable", -1, context + ".canopyAirResistance");
    }
    if (!(g.roughness > 0 && g.roughness <= 0.1 && g.boundaryKb >= 0 && g.boundaryKb <= 25 &&
          g.soilBoundaryResistance >= 0 && g.soilBoundaryResistance <= 1e5))
        throw std::runtime_error(context + " 的 roughness、boundaryKb 或 soilBoundaryResistance 超出范围");
    if (!(g.canopyUnstable == 0 && g.canopyStable == 0) &&
        !(g.canopyUnstable > 0 && g.canopyUnstable <= 1e5 && g.canopyStable > 0 && g.canopyStable <= 1e5 && g.boundaryKb == 0))
        throw std::runtime_error(context + ".canopyAirResistance 须成对取 (0, 100000] s/m，且不能同时启用 boundaryKb");
}

// 作用：在 ground 缺省值基础上读取地面参数（发射率、导热率、体积热容、饱和含水量、kB-1、表面阻抗）并校验。
// 说明：只给 thermalInertia 且没给 volumetricCapacity 时，按热惯量 I = sqrt(λ·C) 换算 C = I²/λ（λ 下限 1e-6）；
//       写了 surfaceResistance 即改用常数阻抗（关闭含水量关系）；发射率须在 (0,1]，其余须为正，否则报错。
Ground readGround(const CPLJSONObject& object, Ground ground, const std::string& context)
{
    ground.emissivity = static_cast<float>(number(object, "emissivity", ground.emissivity, context));
    ground.conductivity = number(object, "conductivity", ground.conductivity, context);
    ground.volumetricCapacity = number(object, "volumetricCapacity", ground.volumetricCapacity, context);
    const double inertia = number(object, "thermalInertia", 0.0, context);
    if (inertia > 0.0 && !object.GetObj("volumetricCapacity").IsValid())
        ground.volumetricCapacity = inertia * inertia / std::max(ground.conductivity, 1e-6);
    ground.saturatedMoisture = static_cast<float>(number(object, "saturatedMoisture", ground.saturatedMoisture, context));
    // 2026-12-08 公式统一（规范 §4）：kB⁻¹ 由公式按地面类型给出；内置 classes.json 不再写 heatRoughnessKb。
    // 用户 classTable（文件或 entries）写了 ground.heatRoughnessKb（或 soil.heatRoughnessKb）时，> 0 的值作为该地类的显式覆盖；
    // （2026-12-09 方法选项：这是旧写法。没写 heatRoughnessMethod 时仍按该地类常数覆盖；constant 时代替 heatRoughnessKbConstant；
    //  显式 formula 时不用，见 pixeleb.cpp buildSurface。）
    // <= 0 表示按公式。地面类型决定方案：soil / snow / ice / glacier → Yang 2008，water → Brutsaert 光滑面，
    // 其他（impervious、urban、road、asphalt、concrete、roof…）→ Kanda 2007。
    ground.heatRoughnessKb = std::max(number(object, "heatRoughnessKb", ground.heatRoughnessKb, context), 0.0);
    // 2026-12-09 方法选项（决定 #2）：heatRoughnessMethod = constant 的地类常数表 ground.heatRoughnessKbConstant（恢复 c9dd762
    // 的地类值；缺省 ln 10 = 2.302585092994046）。formula 时不用。须 ≥ 0；> 25 在使用时夹到 25 并警告（pixeleb.cpp）。
    ground.heatRoughnessKbConstant = number(object, "heatRoughnessKbConstant", ground.heatRoughnessKbConstant, context);
    if (!(ground.heatRoughnessKbConstant >= 0.0))
        throw std::runtime_error("地类参数 " + context + ".heatRoughnessKbConstant 须不小于 0（常数 kB⁻¹）");
    if (object.GetObj("surface").IsValid()) {
        const std::string surface = object.GetString("surface", "soil");
        ground.heatRoughnessScheme = surface == "water" ? kHeatRoughnessBrutsaert
            : (surface == "soil" || surface == "snow" || surface == "ice" || surface == "glacier") ? kHeatRoughnessYang
            : kHeatRoughnessKanda;
    }
    if (object.GetObj("surfaceResistance").IsValid()) {
        ground.moistureResistance = false;
        ground.fixedResistance = static_cast<float>(number(object, "surfaceResistance", ground.fixedResistance, context));
    }
    if (!(ground.emissivity > 0 && ground.emissivity <= 1) || !(ground.conductivity > 0) ||
        !(ground.volumetricCapacity > 0) ||
        !(ground.saturatedMoisture > 0 && ground.saturatedMoisture <= 1) || !(ground.fixedResistance > 0))
        throw std::runtime_error("地类参数 " + context + " 的地面参数超出范围");
    return ground;
}

// 作用：按候选键依次读取可选数值；键都不存在返回 NaN，存在但不是数值时把 bad 置真并返回 NaN。
double optionalNumber(const CPLJSONObject& object, std::initializer_list<const char*> keys, bool& bad)
{
    for (const char* key : keys) {
        const auto value = object.GetObj(key);
        if (!value.IsValid() || value.GetType() == CPLJSONObject::Type::Null) continue;
        const auto type = value.GetType();
        if (type != CPLJSONObject::Type::Integer && type != CPLJSONObject::Type::Long && type != CPLJSONObject::Type::Double) {
            bad = true;
            return std::nan("");
        }
        return value.ToDouble();
    }
    return std::nan("");
}

}  // namespace

// 说明见 classes.h。结构参数出错不抛异常：健壮优先，调用方按均质冠层继续并给出警告。
bool parseCanopyStructure(const CPLJSONObject& object, const std::string& typeHint, CanopyStructure& structure,
                          std::string& problem)
{
    structure = CanopyStructure{};
    problem.clear();
    if (!object.IsValid() || object.GetType() != CPLJSONObject::Type::Object) {
        problem = "冠层结构须为对象";
        return false;
    }
    std::string type = object.GetString("type", typeHint);
    std::transform(type.begin(), type.end(), type.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    bool bad = false;
    // 闭合级别只有 standard（2026-12-06 精简）。旧配置里的 "closure" 键不读取；调用方发现该键时写一条 warning
    // （地类表：ClassParameters::retiredClosureKey；运行配置：ImageConfig::retiredOptionWarnings）。
    if (type == "hom" || type == "homogeneous" || type == "none") return true;
    if (type == "row" || type == "rows" || type == "croprows") {
        structure.kind = CanopyKind::Row;
        structure.rowWidth = optionalNumber(object, {"width", "rowWidth"}, bad);
        structure.rowBlank = optionalNumber(object, {"blank", "rowBlank"}, bad);
        const double spacing = optionalNumber(object, {"spacing", "rowSpacing"}, bad);
        if (!std::isfinite(structure.rowBlank) && std::isfinite(spacing)) structure.rowBlank = spacing - structure.rowWidth;
        structure.rowHeight = optionalNumber(object, {"height", "rowHeight"}, bad);
        const double azimuth = optionalNumber(object, {"azimuth", "rowAzimuth"}, bad);
        structure.rowAzimuth = std::isfinite(azimuth) ? azimuth : 0.0;
        if (bad || !structure.valid()) {
            problem = "垄行结构需要 width > 0、blank >= 0（或 spacing >= width）、height > 0，单位 m";
            structure = CanopyStructure{};
            return false;
        }
        return true;
    }
    if (type == "crown" || type == "crowns" || type == "forest") {
        structure.kind = CanopyKind::Crown;
        structure.crownDensity = optionalNumber(object, {"density", "crownDensity", "treeStand"}, bad);
        structure.crownVertical = optionalNumber(object, {"halfHeight", "crownVertical"}, bad);
        const double crownHeight = optionalNumber(object, {"crownHeight", "canopyHeight"}, bad);
        if (!std::isfinite(structure.crownVertical) && std::isfinite(crownHeight)) structure.crownVertical = 0.5 * crownHeight;
        structure.crownHorizontal = optionalNumber(object, {"radius", "crownRadius"}, bad);
        const double shape = optionalNumber(object, {"shape", "crownShape"}, bad);  // crown height / crown diameter
        if (!std::isfinite(structure.crownHorizontal) && shape > 0.0) structure.crownHorizontal = structure.crownVertical / shape;
        const double base = optionalNumber(object, {"baseHeight", "crownBase"}, bad);
        structure.crownBase = std::isfinite(base) ? base : structure.crownVertical;
        if (bad || !structure.valid() || structure.crownBase < 0.0) {
            problem = "树冠结构需要 density > 0（株 m-2）、radius > 0、halfHeight > 0（或 crownHeight）、baseHeight >= 0，单位 m";
            structure = CanopyStructure{};
            return false;
        }
        return true;
    }
    problem = "冠层结构的 type 须为 homogeneous（缺省）、row 或 crown" + (type.empty() ? std::string() : "，当前为 " + type);
    return false;
}

namespace {

// 作用：从一个地类条目里找冠层结构。优先级：structure（带 type）> rows / cropRows > crown >
//       canopy.treeStand + canopy.canopyHeight + canopy.crownShape 三元组。找到可用结构后其余键不再看。
// 输出：entry.structure；有结构键但都不可用时 entry.structureProblem 与 entry.ignoredStructure 记录原因与键名。
void readClassStructure(const CPLJSONObject& item, const CPLJSONObject& canopy, ClassParameters& entry)
{
    struct Source { CPLJSONObject object; const char* key; const char* hint; };
    struct Key { const char* key; const char* hint; };
    static constexpr Key classKeys[] = {{"structure", ""}, {"rows", "row"}, {"cropRows", "row"}, {"crown", "crown"}};
    static constexpr Key canopyKeys[] = {{"rows", "row"}, {"cropRows", "row"}};
    std::vector<Source> sources;
    for (const Key& item_ : classKeys)
        if (item.GetObj(item_.key).IsValid()) sources.push_back({item.GetObj(item_.key), item_.key, item_.hint});
    for (const Key& item_ : canopyKeys)
        if (canopy.GetObj(item_.key).IsValid()) sources.push_back({canopy.GetObj(item_.key), item_.key, item_.hint});
    const bool triple = canopy.GetObj("treeStand").IsValid() || canopy.GetObj("canopyHeight").IsValid() || canopy.GetObj("crownShape").IsValid();
    if (triple) sources.push_back({canopy, "canopy.treeStand/canopyHeight/crownShape", "crown"});
    std::string problems, keys;
    // 旧的闭合级别键（2026-12-06 起只有 standard）：忽略，记下来由 image.cpp 写 warning。
    for (const auto& source : sources)
        if (source.object.GetType() == CPLJSONObject::Type::Object && source.object["closure"].IsValid()) entry.retiredClosureKey = true;
    for (const auto& source : sources) {
        CanopyStructure structure;
        std::string problem;
        if (parseCanopyStructure(source.object, source.hint, structure, problem)) {
            entry.structure = structure;
            return;
        }
        problems += (problems.empty() ? "" : "；") + std::string(source.key) + "：" + problem;
        keys += (keys.empty() ? "" : ",") + std::string(source.key);
    }
    for (const char* key : {"crownHeight", "crownRadius"})
        if (canopy.GetObj(key).IsValid() && !triple) keys += (keys.empty() ? "" : ",") + std::string("canopy.") + key;
    entry.structureProblem = problems;
    entry.ignoredStructure = keys;
}

}  // namespace

// 作用：按地类码取参数。非有限、不在 0–255 或表中该项为 Missing 时返回 nullptr（调用方按无效/填充处理）。
const ClassParameters* ClassTable::find(float code) const
{
    if (!std::isfinite(code)) return nullptr;
    const long value = std::lround(code);
    if (value < 0 || value > 255) return nullptr;
    const auto& entry = classes[static_cast<size_t>(value)];
    return entry.surface == SurfaceKind::Missing ? nullptr : &entry;
}

// 作用：读取并校验 classes.json，返回 ClassTable。
// 步骤 1：检查 kind / schemaVersion；2：读取土壤（BSM 光学、缺省含水量、地面参数、阻抗模式）；
// 步骤 3：读取大气（CO2、O2、气象参考高度）与空气动力学系数；4：逐个地类读取名称、类型、冠层、叶片、光合、地面。
namespace {
ClassTable parseClassTable(const CPLJSONObject& root);
}

// 从文件读取基础地类表，无法打开时报告输入错误。
ClassTable loadClassTable(const std::filesystem::path& file)
{
    CPLJSONDocument document;
    if (!document.Load(utf8FromPath(file))) throw std::runtime_error("无法读取地类参数表：" + utf8FromPath(file));
    const auto root = document.GetRoot();
    if (root.GetString("kind", "") != "stream-classes" || root.GetInteger("schemaVersion", 0) != 1)
        throw std::runtime_error("地类参数表格式无效：" + utf8FromPath(file));
    return parseClassTable(root);
}

namespace {

// 作用：把 overlay 深度合并进 base（就地修改 base 所指的 JSON）：两边都是对象的键递归合并，其余整项替换或新增。
void mergeInto(CPLJSONObject base, const CPLJSONObject& overlay)
{
    for (const auto& child : overlay.GetChildren()) {
        const std::string name = child.GetName();
        if (name.empty() || name.find('/') != std::string::npos) continue;
        auto existing = base.GetObj(name);
        const auto type = child.GetType();
        if (existing.IsValid() && existing.GetType() == CPLJSONObject::Type::Object && type == CPLJSONObject::Type::Object) {
            mergeInto(existing, child);
            continue;
        }
        base.Delete(name);
        // 标量按类型写入（CPLJSONObject::Clone 只适用于对象 / 数组）；null 表示删除该键（回到缺省值）。
        switch (type) {
        case CPLJSONObject::Type::Integer: base.Add(name, child.ToInteger()); break;
        case CPLJSONObject::Type::Long: base.Add(name, static_cast<GInt64>(child.ToLong())); break;
        case CPLJSONObject::Type::Double: base.Add(name, child.ToDouble()); break;
        case CPLJSONObject::Type::Boolean: base.Add(name, child.ToBool()); break;
        case CPLJSONObject::Type::String: base.Add(name, child.ToString()); break;
        case CPLJSONObject::Type::Object:
        case CPLJSONObject::Type::Array: base.Add(name, child.Clone()); break;
        default: break;
        }
    }
}

// 作用：把一个地类条目合并进表（按 code 找；没有则加入）。返回 false 表示条目没有有效的 code。
bool mergeClass(CPLJSONObject& root, const CPLJSONObject& item, const CPLJSONObject& base)
{
    if (item.GetType() != CPLJSONObject::Type::Object) return false;
    const auto codeValue = item.GetObj("code");
    if (!codeValue.IsValid() || (codeValue.GetType() != CPLJSONObject::Type::Integer && codeValue.GetType() != CPLJSONObject::Type::Long))
        return false;
    const int code = codeValue.ToInteger();
    if (code < 0 || code > 255) return false;
    auto list = root.GetArray("classes");
    if (!list.IsValid()) {
        root.Add("classes", CPLJSONArray());
        list = root.GetArray("classes");
    }
    for (int index = 0; index < list.Size(); ++index) {
        auto target = list[index];
        if (target.GetInteger("code", -1) == code) {
            // 2026-12-26：内置表给沙漠（16）、冰雪（15）写了 ground.spectrum。用户只改 ground.reflectance 或 ground.surface、
            // 没给 spectrum 时去掉内置波谱，否则用户的设置会被波谱盖住而不起作用。
            const auto ground = item.GetObj("ground");
            auto builtinGround = target.GetObj("ground");
            // 季节性积雪保留冠层。覆雪取内置 15 类，退雪恢复原地类；不能从已覆盖的表继承另一种地面的参数。
            const auto previous = builtinGround.GetString("surface", "soil");
            const auto next = ground.GetString("surface", previous);
            if (code != 15 && previous != next && (next == "snow" || previous == "snow")) {
                const auto originals = base.GetArray("classes");
                for (int j = 0; j < originals.Size(); ++j) {
                    if (originals[j].GetInteger("code", -1) != (next == "snow" ? 15 : code)) continue;
                    const auto original = originals[j].GetObj("ground");
                    if (!original.IsValid() || original.GetString("surface", "soil") != next) break;
                    auto defaults = original.Clone();
                    if (ground.GetObj("reflectance").IsValid()) defaults.Delete("spectrum");
                    target.Delete("ground");
                    target.Add("ground", defaults);
                    mergeInto(target, item);
                    return true;
                }
                if (previous == "snow") {
                    target.Delete("ground");
                    mergeInto(target, item);
                    return true;
                }
            }
            if (previous != next) {
                for (const char* key : {"roughness", "soilBoundaryResistance", "boundaryKb", "canopyAirResistance"})
                    if (builtinGround.GetObj(key).IsValid()) builtinGround.Delete(key);
            }
            if (ground.IsValid() && builtinGround.IsValid() && !ground.GetObj("spectrum").IsValid() &&
                (ground.GetObj("reflectance").IsValid() || ground.GetObj("surface").IsValid()))
                builtinGround.Delete("spectrum");
            // 用户改写沙漠（内置 surface = soil）的 ground.surface 时，内置的沙漠热参数与表面阻抗也一并去掉：
            // 写 soil 即回到普通土壤（BSM、按含水量计算），写其他类型时沿用该类型原来的缺省值。
            if (ground.IsValid() && builtinGround.IsValid() && ground.GetObj("surface").IsValid() &&
                builtinGround.GetString("surface", "soil") == "soil")
                for (const char* key : {"conductivity", "volumetricCapacity", "thermalInertia", "surfaceResistance"})
                    if (builtinGround.GetObj(key).IsValid()) builtinGround.Delete(key);
            mergeInto(target, item);
            return true;
        }
    }
    list.Add(item.Clone());
    return true;
}

}  // namespace

// 先读取基础地类表，再按覆盖文件与内联条目合并参数。
ClassTable loadClassTable(const std::filesystem::path& file, const ClassTableOverlay& overlay,
                          std::vector<std::string>& warnings, std::vector<std::string>& applied)
{
    CPLJSONDocument document;
    if (!document.Load(utf8FromPath(file))) throw std::runtime_error("无法读取地类参数表：" + utf8FromPath(file));
    const auto base = document.GetRoot();
    if (base.GetString("kind", "") != "stream-classes" || base.GetInteger("schemaVersion", 0) != 1)
        throw std::runtime_error("地类参数表格式无效：" + utf8FromPath(file));
    ClassTable table = parseClassTable(base);
    if (overlay.empty()) return table;

    // 逐项应用：每个改动先在副本上合并并完整解析一遍，解析通过才采用；不通过的只跳过这一项（健壮优先）。
    CPLJSONObject working = base.Clone();
    const auto tryApply = [&](const std::string& label, const std::function<bool(CPLJSONObject&)>& change) {
        CPLJSONObject trial = working.Clone();
        try {
            if (!change(trial)) {
                warnings.push_back("用户地类参数 " + label + " 没有有效的地类码 code（0–255），已跳过");
                return;
            }
            table = parseClassTable(trial);
            working = trial;
            applied.push_back(label);
        } catch (const std::exception& error) {
            warnings.push_back("用户地类参数 " + label + " 不可用（" + error.what() + "），已跳过，该处沿用内置值");
        }
    };
    const auto applyDocument = [&](const CPLJSONObject& root, const std::string& source) {
        if (root.GetType() == CPLJSONObject::Type::Array) {  // 只有条目数组
            const CPLJSONArray list(root);
            for (int index = 0; index < list.Size(); ++index) {
                const auto item = list[index];
                tryApply(source + "[" + std::to_string(index) + "]：地类 " + std::to_string(item.GetInteger("code", -1)),
                         [&](CPLJSONObject& trial) { return mergeClass(trial, item, base); });
            }
            return;
        }
        if (root.GetType() != CPLJSONObject::Type::Object) {
            warnings.push_back("用户地类参数 " + source + " 须为对象或条目数组，已忽略");
            return;
        }
        for (const char* key : {"soil", "atmosphere", "aerodynamics"}) {
            const auto part = root.GetObj(key);
            if (part.IsValid() && part.GetType() == CPLJSONObject::Type::Object)
                tryApply(source + "." + key, [&](CPLJSONObject& trial) {
                    auto target = trial.GetObj(key);
                    if (!target.IsValid()) { trial.Add(key, part.Clone()); return true; }
                    mergeInto(target, part);
                    return true;
                });
        }
        const auto list = root.GetArray("classes");
        if (root.GetObj("classes").IsValid() && !list.IsValid())
            warnings.push_back("用户地类参数 " + source + ".classes 须为数组，已忽略");
        for (int index = 0; list.IsValid() && index < list.Size(); ++index) {
            const auto item = list[index];
            tryApply(source + ".classes[" + std::to_string(index) + "]：地类 " + std::to_string(item.GetInteger("code", -1)),
                     [&](CPLJSONObject& trial) { return mergeClass(trial, item, base); });
        }
    };
    if (!overlay.file.empty()) {
        CPLJSONDocument user;
        if (!std::filesystem::is_regular_file(overlay.file) || !user.Load(utf8FromPath(overlay.file)))
            warnings.push_back("用户地类参数文件读不了（" + utf8FromPath(overlay.file) + "），沿用内置地类表");
        else {
            const auto root = user.GetRoot();
            const std::string kind = root.GetType() == CPLJSONObject::Type::Object ? root.GetString("kind", "stream-classes") : "stream-classes";
            if (kind != "stream-classes") warnings.push_back("用户地类参数文件的 kind 为 " + kind + "（应为 stream-classes），按地类表读取");
            applyDocument(root, "文件");
        }
    }
    if (!overlay.entries.empty()) {
        CPLJSONDocument user;
        if (!user.LoadMemory(overlay.entries)) warnings.push_back("用户地类参数 classTable.entries 不是有效 JSON，已忽略");
        else applyDocument(user.GetRoot(), "entries");
    }
    return table;
}

namespace {

// 将合并后的 JSON 转成土壤、大气和各地类的物理参数表。
ClassTable parseClassTable(const CPLJSONObject& root)
{
    ClassTable table;
    // 步骤 2：土壤。BSM 缺省 brightness 0.25、“latitude”25、“longitude”45（BSM 光谱形状参数），缺省含水量 0.25；
    //         resistance = "sellers"（缺省；旧写法 "moisture" 同义）时土壤表面阻抗取含水量关系（Sellers 型），"constant" 时取 surfaceResistance。
    //         2026-12-08：缺省由 constant 改为 sellers，与引擎实际缺省一致——此前 PixelEB 总用运行配置覆盖这一项，
    //         地类表写的 constant 从未生效；现在配置不写 energy.soilResistance 时按地类表执行。
    const auto soil = root.GetObj("soil");
    const auto optics = soil.GetObj("optics");
    table.soilOptics.brightness = static_cast<float>(number(optics, "brightness", 0.25, "soil.optics"));
    table.soilOptics.latitude = static_cast<float>(number(optics, "latitude", 25, "soil.optics"));
    table.soilOptics.longitude = static_cast<float>(number(optics, "longitude", 45, "soil.optics"));
    const double defaultMoisture = number(soil, "defaultMoisture", table.defaultSoilMoisture, "soil");
    if (defaultMoisture < 0.0 || defaultMoisture > 1.0)
        throw std::runtime_error("地类参数 soil.defaultMoisture 须为 [0,1] 的体积含水量（m³/m³），例如 0.25");
    table.defaultSoilMoisture = static_cast<float>(defaultMoisture);
    Ground soilGround;
    soilGround = readGround(soil, soilGround, "soil");
    const auto resistanceMethod = soil.GetString("resistance", "sellers");
    if (resistanceMethod != "sellers" && resistanceMethod != "moisture" && resistanceMethod != "constant")
        throw std::runtime_error("地类参数 soil.resistance 须为 sellers（缺省）或 constant");
    soilGround.moistureResistance = resistanceMethod != "constant";

    // 步骤 3：大气成分（CO₂ 缺省 380 ppm，O₂ 缺省 209 mmol/mol）、气象参考高度缺省 15 m（2026-12-08 由 10 改为 15，
    //         与 classes.json 和运行配置一致；PixelEB 在配置未写 energy.referenceHeight 时用它）与空气动力学系数缺省值。
    const auto atmosphere = root.GetObj("atmosphere");
    table.co2 = number(atmosphere, "co2", 380, "atmosphere");
    table.o2 = number(atmosphere, "o2", 209, "atmosphere");
    table.referenceHeight = number(atmosphere, "referenceHeight", 15, "atmosphere");
    if (!(table.referenceHeight > 0)) throw std::runtime_error("地类参数 atmosphere.referenceHeight 须大于 0");
    const auto aero = root.GetObj("aerodynamics");
    table.aerodynamics.cd = static_cast<float>(number(aero, "cd", 0.2, "aerodynamics"));
    table.aerodynamics.cd1 = static_cast<float>(number(aero, "cd1", 20.6, "aerodynamics"));
    table.aerodynamics.cr = number(aero, "cr", 0.35, "aerodynamics");
    table.aerodynamics.psicor = static_cast<float>(number(aero, "psicor", 0.2, "aerodynamics"));
    table.aerodynamics.cssoil = static_cast<float>(number(aero, "cssoil", 0.01, "aerodynamics"));
    table.aerodynamics.soilBoundary = static_cast<float>(number(aero, "soilBoundaryResistance", 10, "aerodynamics"));
    if (!(table.aerodynamics.soilBoundary >= 0 && table.aerodynamics.soilBoundary <= 1e5))
        throw std::runtime_error("aerodynamics.soilBoundaryResistance 须在 0–100000 s/m 之间");
    Ground forestSnow, lowSnow;
    for (const char* key : {"forestSnow", "lowSnow"}) {
        const auto profile = aero.GetObj(key);
        if (!profile.IsValid()) continue;
        if (profile.GetType() != CPLJSONObject::Type::Object)
            throw std::runtime_error(std::string("aerodynamics.") + key + " 须为对象");
        readGroundExchange(profile, std::string(key) == "forestSnow" ? forestSnow : lowSnow, std::string("aerodynamics.") + key);
    }

    // 步骤 4：逐个地类。code 须在 0–255；surface = water / fill / 其他（植被）；填充类不读冠层与叶片；
    //         所有地类先继承土壤地面参数，再被各自的 ground 块覆盖。
    const auto list = root.GetArray("classes");
    for (int index = 0; index < list.Size(); ++index) {
        const auto item = list[index];
        const int code = item.GetInteger("code", -1);
        if (code < 0 || code > 255) throw std::runtime_error("地类参数表中的地类编码须为 0–255");
        const std::string context = "classes[" + std::to_string(code) + "]";
        ClassParameters entry;
        entry.name = item.GetString("name", "地类 " + std::to_string(code));
        const auto surface = item.GetString("surface", "vegetation");
        entry.surface = surface == "water" ? SurfaceKind::Water : surface == "fill" ? SurfaceKind::Fill : SurfaceKind::Vegetation;
        entry.ground = soilGround;
        if (entry.surface != SurfaceKind::Fill) {
            const auto canopy = item.GetObj("canopy");
            entry.canopy.type = code;
            entry.canopy.height = static_cast<float>(number(canopy, "height", 1.0, context));
            entry.canopy.leafWidth = static_cast<float>(number(canopy, "leafWidth", 0.05, context));
            entry.canopy.leafProjection = static_cast<float>(number(canopy, "leafProjection", 0.5, context));
            entry.canopy.hotspot = static_cast<float>(number(canopy, "hotspot", 0.2, context));
            // 冠层缺省：高度 1 m、叶宽 0.05 m、叶片投影 G = 0.5、热点 0.2。
            // 2026-12-06（TiRT 移植 T1）：树冠/垄行结构键读入 entry.structure，平地像元的成像按该结构计算；
            // 键存在但参数不可用时记入 entry.ignoredStructure / structureProblem，image.cpp 警告并按均质冠层处理。
            readClassStructure(item, canopy, entry);
            // （2026-12-06 审计 A6：原来这里还把三元组另存进 Canopy::treeStand/canopyHeight/crownShape，只供已删除的
            //  effective_lai.cpp 使用，已去掉；三元组由上面的 readClassStructure 解析成树冠结构。）
            // 叶片 PROSPECT-D 参数与热红外反/透射率；缺省取 LeafOptics 的内置值（car/anth 缺省 0）。
            const auto leaf = item.GetObj("leaf");
            entry.leaf.cab = static_cast<float>(number(leaf, "cab", entry.leaf.cab, context));
            entry.leaf.cw = static_cast<float>(number(leaf, "cw", entry.leaf.cw, context));
            entry.leaf.cdm = static_cast<float>(number(leaf, "cdm", entry.leaf.cdm, context));
            entry.leaf.cs = static_cast<float>(number(leaf, "cs", entry.leaf.cs, context));
            entry.leaf.n = static_cast<float>(number(leaf, "n", entry.leaf.n, context));
            const double carFallback = number(leaf, "cca", entry.leaf.car, context);
            const double anthFallback = number(leaf, "cant", entry.leaf.anth, context);
            entry.leaf.car = static_cast<float>(number(leaf, "car", carFallback, context));
            entry.leaf.anth = static_cast<float>(number(leaf, "anth", anthFallback, context));
            entry.leaf.reflTir = static_cast<float>(number(leaf, "reflTir", entry.leaf.reflTir, context));
            entry.leaf.transTir = static_cast<float>(number(leaf, "transTir", entry.leaf.transTir, context));
            // PROSPECT is defined for N >= 1 (one compact layer at least); N < 1 gives non-physical R/T.
            if (!(entry.leaf.n >= 1)) throw std::runtime_error("地类参数 " + context + ".leaf.n 须不小于 1（PROSPECT 结构参数）");
            if (!(entry.leaf.car >= 0.0f && entry.leaf.anth >= 0.0f))
                throw std::runtime_error("地类参数 " + context + ".leaf.car / anth 须非负");
            // 光合：pathway C3 → 3，C4 → 4，其他（含 none）→ 0（无气孔光合，叶片阻抗取 625000 s m-1 的无气孔处理，见 docs/stream-porting.md）。
            // 缺字段回退（2026-12-08 参数统一，与 FacetEB / VoxelEB / Python 同值）：vcmax C3/C4 为 60、none 为 0；Ball-Berry 斜率 8；
            // 暗呼吸/Vcmax 0.015、胁迫 1；temperature 数组需恰好 5 个数才覆盖缺省 [0.2, 0.3, 288, 313, 328]（energy.h）。
            const auto photo = item.GetObj("photosynthesis");
            const auto pathway = photo.GetString("pathway", "none");
            entry.photosynthesis.pathway = pathway == "C3" ? 3 : pathway == "C4" ? 4 : 0;
            entry.photosynthesis.vcmax = static_cast<float>(number(photo, "vcmax", entry.photosynthesis.pathway ? 60 : 0, context));
            entry.photosynthesis.ballBerrySlope = static_cast<float>(number(photo, "ballBerrySlope", 8, context));
            entry.photosynthesis.respiration = static_cast<float>(number(photo, "respiration", 0.015, context));
            entry.photosynthesis.stress = static_cast<float>(number(photo, "stress", 1, context));
            // FIX(2026-11-21 B3): default true as TiRT biochemical.py (tcor = 1) and StreamEarth (Tcor = 1); false left
            // Vcmax/Rd/Kc/Ko at their 25 °C values for every class except grassland.
            entry.photosynthesis.temperatureCorrection = photo.GetBool("temperatureCorrection", true);
            const auto temperature = photo.GetArray("temperature");
            if (temperature.IsValid() && temperature.Size() == 5)
                for (int k = 0; k < 5; ++k) entry.photosynthesis.temperature[k] = static_cast<float>(temperature[k].ToDouble());
            // 地面：缺省继承土壤；非 soil 的地面（不透水面、冰雪、水体）按平面地面处理，用常数反射率（缺省 0.15）与常数发射率，
            // 不用含水量相关发射率与 Hapke 土壤表；snow / ice / glacier 同时置 ice = true（地面温度上限 273.15 K）。
            const auto ground = item.GetObj("ground");
            if (ground.IsValid()) {
                entry.ground = readGround(ground, soilGround, context + ".ground");
                entry.groundThermalGiven = ground.GetObj("conductivity").IsValid() || ground.GetObj("volumetricCapacity").IsValid() ||
                    ground.GetObj("thermalInertia").IsValid();
                entry.groundResistanceGiven = ground.GetObj("surfaceResistance").IsValid();
                // Any non-soil ground (impervious, snow, water) is a flat surface with a constant emissivity: no
                // moisture-dependent emissivity and no Hapke soil table (water: 2026-11-20, used to default to soil).
                const std::string groundSurface = ground.GetString("surface", "soil");
                entry.ice = groundSurface == "snow" || groundSurface == "ice" || groundSurface == "glacier";
                // 仅有植被的积雪地类采用雪面廓线；不把常年冰盖、城市或沙漠当成林下积雪。
                if (entry.ice && ((code >= 1 && code <= 12) || code == 14)) {
                    const Ground& snow = code <= 5 ? forestSnow : lowSnow;
                    entry.ground.roughness = snow.roughness;
                    entry.ground.soilBoundaryResistance = snow.soilBoundaryResistance;
                    entry.ground.boundaryKb = snow.boundaryKb;
                    entry.ground.canopyUnstable = snow.canopyUnstable;
                    entry.ground.canopyStable = snow.canopyStable;
                }
                readGroundExchange(ground, entry.ground, context + ".ground");
                if (groundSurface == "soil") {
                    entry.warmWetlandBoundaryResistance = number(ground, "warmWetlandBoundaryResistance", 0, context + ".ground");
                    if (!(entry.warmWetlandBoundaryResistance >= 0 && entry.warmWetlandBoundaryResistance <= 1e5))
                        throw std::runtime_error("地类参数 " + context + ".ground.warmWetlandBoundaryResistance 须在 0–100000 s/m 之间");
                }
                if (groundSurface != "soil") {
                    entry.groundKind = GroundKind::Flat;
                    if (groundSurface == "water") entry.groundSurfaceKind = GroundSurfaceKind::Water;
                    else if (entry.ice) entry.groundSurfaceKind = GroundSurfaceKind::Snow;
                    else if (groundSurface == "impervious" || groundSurface == "urban" || groundSurface == "road" ||
                             groundSurface == "asphalt" || groundSurface == "concrete")
                        entry.groundSurfaceKind = GroundSurfaceKind::Impervious;
                    else entry.groundSurfaceKind = GroundSurfaceKind::Flat;
                    entry.groundReflectance = static_cast<float>(number(ground, "reflectance", 0.15, context + ".ground"));
                    if (!(entry.groundReflectance >= 0 && entry.groundReflectance <= 1))
                        throw std::runtime_error("地类参数 " + context + ".ground.reflectance 须在 0–1 之间");
                }
                // 可选自定义地表光谱 ground.spectrum（文件路径或 [[wl, refl], ...] 控制点数组）。
                const auto spectrum = ground.GetObj("spectrum");
                if (spectrum.IsValid() && spectrum.GetType() == CPLJSONObject::Type::String) {
                    const std::string text = spectrum.ToString();
                    if (!text.empty()) entry.groundSpectrumFile = pathFromUtf8(text);
                } else if (spectrum.IsValid() && spectrum.GetType() == CPLJSONObject::Type::Array) {
                    const auto points = spectrum.ToArray();
                    for (int k = 0; k < points.Size(); ++k) {
                        const auto pt = points[k];
                        if (pt.GetType() == CPLJSONObject::Type::Array) {
                            const auto pair = pt.ToArray();
                            if (pair.Size() >= 2)
                                entry.groundSpectrumPoints.emplace_back(pair[0].ToDouble(), pair[1].ToDouble());
                        }
                    }
                }
            }
            // 2026-12-06（TiRT 移植 T4）：城市参数（建筑、屋顶 / 墙面 / 街道）。不可用时只记原因，image.cpp 警告并按原模型处理。
            const auto urban = item.GetObj("urban");
            if (urban.IsValid() && urban.GetType() == CPLJSONObject::Type::Object && urban.GetBool("enabled", true)) {
                std::string problem;
                if (!parseUrbanSpec(urban, entry.urban, problem)) entry.urbanProblem = problem;
            }
        }
        table.classes[static_cast<size_t>(code)] = entry;
    }
    return table;
}

}  // namespace

}  // namespace stream
