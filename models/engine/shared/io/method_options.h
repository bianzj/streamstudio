// ==========================================================================
// 文件：shared/io/method_options.h
// 功能：三维引擎（FacetEB / FacetRT / VoxelEB / VoxelRT）工程 JSON 的方法选项读取（新键 + 旧键别名）。
// 2026-12-09 方法选项（决定 #1–#14，docs/param-audit/method-options-decisions.md）：
//   取值解析一律用共用库 stream::unified::parseOption / optionFromCode（unified_exchange.h 第 0b 节），
//   这里只做“键在哪里、旧键怎么映射、出问题怎么警告”。键的位置（GUI 写出，见决定文档“补充”）：
//     control.stabilityCorrection（true|false|"prescribedL"）、control.heatRoughnessMethod + control.heatRoughnessKb、
//     control.urbanRoughnessMethod、control.longwaveFallback、control.skyAngularModel、control.canopyResistanceNetwork、
//     control.soilBottomBoundary、control.soilHeatMethod（旧 control.soilTemperatureMethod 0/1/2、材质 params.method）、
//     control.photosynthesisModel（旧 control.vegetationTemperatureMethod 0/1；cb6f 只有 STREAM 实现，这里回退 collatz）、light.diffuseSplit（旧 light.diffuseFractionMode）、
//     scene.background.soilEmissivityModel（旧 heterogeneityEnabled；强度 angularEffectStrength 隐藏）、
//     Soil 材质 params.soilResistanceMethod / params.soilThermalMethod（旧 rssMethod / thermalMethod）。
//   未知取值 → 推荐值并警告（stderr “stream-engine: warning:”，运行日志可见），不报错退出（用户规则 4）；
//   旧键或旧取值写法 → 照常读取，并提示一次新键名（stderr “stream-engine: note:”）。同一条消息只打印一次。
// ==========================================================================
#pragma once

#include "../physics/unified_exchange.h"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

namespace method_options {

namespace ue = stream::unified;
using Json = nlohmann::json;

// 同一条消息只输出一次（配置读取是单线程的；一次运行里 JSON 会被多处读取）。
inline void message(const char* level, const std::string& text)
{
    static std::set<std::string> printed;
    if (!printed.insert(std::string(level) + text).second) return;
    std::cerr << "stream-engine: " << level << ": " << text << '\n';
}
// 以警告级别报告无效选项或兼容回退。
inline void warn(const std::string& text) { message("warning", text); }
// 记录正常的选项转换说明，与异常回退区分。
inline void note(const std::string& text) { message("note", text); }

// object[key] 存在且非 null。
inline const Json* member(const Json& object, const char* key)
{
    if (!object.is_object()) return nullptr;
    const auto found = object.find(key);
    if (found == object.end() || found->is_null()) return nullptr;
    return &*found;
}

// 方法选项值 → 文本：字符串原样；布尔 "true"/"false"；整数（含整数值的浮点）十进制；其他 dump()（必然回退并警告）。
inline std::string optionText(const Json& value)
{
    if (value.is_string()) return value.get<std::string>();
    if (value.is_boolean()) return value.get<bool>() ? "true" : "false";
    if (value.is_number_integer() || value.is_number_unsigned()) return std::to_string(value.get<long long>());
    if (value.is_number_float()) {
        const double v = value.get<double>();
        if (std::isfinite(v) && v == std::floor(v) && std::abs(v) < 1.0e9) return std::to_string(static_cast<long long>(v));
    }
    return value.dump();
}

// 一个候选来源：object 中的 key（path 为写进提示里的完整键名，如 "control.soilHeatMethod"）。legacy = 旧键。
struct Source {
    const Json* object;
    const char* key;
    const char* path;
    bool legacy;
};

// 解析结果：value 为取值；given = 工程里找到了某个来源（否则为推荐值）。
template <class E> struct Resolved {
    E value = ue::optionRecommended<E>();
    bool given = false;
};

// 按来源顺序取第一个存在的值，用 parseOption 解析；未知值 → 推荐值 + 警告；旧键/旧值 → 提示新写法。
template <class E>
Resolved<E> resolve(std::initializer_list<Source> sources)
{
    for (const Source& source : sources) {
        if (!source.object) continue;
        const Json* value = member(*source.object, source.key);
        if (!value) continue;
        const std::string text = optionText(*value);
        const ue::ParsedOption<E> parsed = ue::parseOption<E>(text);
        const char* canonical = ue::optionName(parsed.value);
        if (parsed.fellBack) {
            warn(std::string(source.path) + " = " + value->dump() + " is not a known " + ue::optionKey<E>() +
                 " value; using the recommended \"" + canonical + "\"");
        } else if (source.legacy || parsed.alias) {
            note(std::string(source.path) + " = " + value->dump() + " read as " + ue::optionKey<E>() + " = \"" +
                 canonical + "\" (legacy key or value; new projects write the new key and value)");
        }
        return {parsed.value, true};
    }
    return {};
}

// 决定 #2：kB⁻¹ 方法与常数值。kb = 写给求解器的全局覆盖值（0 = 公式；> 0 = constant 的值，已夹到 25）。
struct HeatRoughness {
    ue::HeatRoughnessMethod method = ue::HeatRoughnessMethod::formula;
    double kb = 0.0;
};
// 读取热粗糙度方案及常量 kB⁻¹ 等相关控制项。
inline HeatRoughness heatRoughness(const Json& control)
{
    HeatRoughness out;
    const Json* kbValue = member(control, "heatRoughnessKb");
    double kb = std::numeric_limits<double>::quiet_NaN();
    if (kbValue && kbValue->is_number()) kb = kbValue->get<double>();
    else if (kbValue && kbValue->is_string()) {
        try { kb = std::stod(kbValue->get<std::string>()); } catch (...) {}
    }
    const auto method = resolve<ue::HeatRoughnessMethod>({{&control, "heatRoughnessMethod", "control.heatRoughnessMethod", false}});
    // 旧工程：没有方法键、只写了正数 heatRoughnessKb → constant（决定 #2）。
    out.method = method.given ? method.value
        : (std::isfinite(kb) && kb > 0.0 ? ue::HeatRoughnessMethod::constant : ue::HeatRoughnessMethod::formula);
    if (out.method == ue::HeatRoughnessMethod::formula) {
        if (method.given && std::isfinite(kb) && kb > 0.0)
            note("control.heatRoughnessKb is ignored because control.heatRoughnessMethod = \"formula\"");
        return out;
    }
    const auto constant = ue::constantHeatRoughnessKb(kb);
    if (constant.fellBack && std::isfinite(kb) && kb > 0.0)
        warn("control.heatRoughnessKb = " + std::to_string(kb) + " exceeds the upper limit; clamped to " +
             std::to_string(ue::kKbMax));
    else if (constant.fellBack && kbValue)
        warn("control.heatRoughnessKb is not a positive number; heatRoughnessMethod = \"constant\" uses the default " +
             std::to_string(ue::kKbConstantDefault));
    out.kb = constant.value;
    return out;
}

// 决定 #1：stabilityCorrection（true | false | "prescribedL"）。
inline ue::StabilityCorrection stability(const Json& control)
{
    return resolve<ue::StabilityCorrection>({{&control, "stabilityCorrection", "control.stabilityCorrection", false}}).value;
}

// 决定 #4：longwaveFallback；fe/ve 的 none 视为 prata 并警告（健壮优先，与库 clearSkyLongwave(none) 的回退一致）。
inline ue::LongwaveFallback longwaveFallback(const Json& control)
{
    auto value = resolve<ue::LongwaveFallback>({{&control, "longwaveFallback", "control.longwaveFallback", false}}).value;
    if (value == ue::LongwaveFallback::none) {
        warn("control.longwaveFallback = \"none\" is not supported by the 3D engines; missing downwelling longwave uses "
             "\"prata\"");
        value = ue::LongwaveFallback::prata;
    }
    return value;
}

// 决定 #10：控制级 soilHeatMethod（新键优先，其次旧 control.soilTemperatureMethod）。given = false 时用材质 params.method。
inline Resolved<ue::SoilHeatMethod> controlSoilHeat(const Json& control)
{
    return resolve<ue::SoilHeatMethod>({{&control, "soilHeatMethod", "control.soilHeatMethod", false},
                                        {&control, "soilTemperatureMethod", "control.soilTemperatureMethod", true}});
}
// 土壤材质最终的 soilHeatMethod：控制级给了就用控制级，否则材质旧 params.method，否则推荐值 surface。
inline ue::SoilHeatMethod materialSoilHeat(const Json& control, const Json& params)
{
    const auto global = controlSoilHeat(control);
    if (global.given) return global.value;
    return resolve<ue::SoilHeatMethod>({{&params, "soilHeatMethod", "params.soilHeatMethod", false},
                                        {&params, "method", "params.method", true}}).value;
}

// 决定 #8 / #9：材质级土壤阻抗与热物性方法。
inline ue::SoilResistanceMethod soilResistance(const Json& params)
{
    return resolve<ue::SoilResistanceMethod>({{&params, "soilResistanceMethod", "params.soilResistanceMethod", false},
                                              {&params, "rssMethod", "params.rssMethod", true}}).value;
}
// 解析土壤热参数方案，兼容旧材质字段 thermalMethod。
inline ue::SoilThermalMethod soilThermal(const Json& params)
{
    return resolve<ue::SoilThermalMethod>({{&params, "soilThermalMethod", "params.soilThermalMethod", false},
                                           {&params, "thermalMethod", "params.thermalMethod", true}}).value;
}

// 决定 #11：photosynthesisModel（旧 control.vegetationTemperatureMethod 0/1）。
inline ue::PhotosynthesisModel photosynthesis(const Json& control)
{
    const auto value = resolve<ue::PhotosynthesisModel>({{&control, "photosynthesisModel", "control.photosynthesisModel", false},
                                             {&control, "vegetationTemperatureMethod", "control.vegetationTemperatureMethod", true}}).value;
    // 2026-12-27：cb6f 只在 STREAM 实现；三维引擎的整数字段只认 0/1，回退推荐值并警告。
    if (value == ue::PhotosynthesisModel::cb6f) {
        warn("control.photosynthesisModel = \"cb6f\" is not implemented in the 3D engines; using the recommended \"collatz\"");
        return ue::PhotosynthesisModel::collatz;
    }
    return value;
}

// 决定 #12：light.diffuseSplit（旧 light.diffuseFractionMode），缺字段 = erbs（原引擎缺字段为 fixed，有意的默认变化）。
inline ue::DiffuseSplit diffuseSplit(const Json& light)
{
    return resolve<ue::DiffuseSplit>({{&light, "diffuseSplit", "light.diffuseSplit", false},
                                      {&light, "diffuseFractionMode", "light.diffuseFractionMode", true}}).value;
}

// 决定 #13：scene.background.soilEmissivityModel（旧 heterogeneityEnabled：true → hapke，false → constant），缺字段 = hapke。
// 返回 Hapke 角度效应强度（hapke：angularEffectStrength，隐藏参数，缺省 1.0，夹到 [0, 1]；constant：0）。
// 2026-12-10（用户决定）：Hapke 土壤发射率 CPU 与 GPU 做成一个——GPU 改用 CPU 的半球锚定后，
// 缺省强度 1.0 与 STREAM 成像完全一致（原 0.5 是为弥补两侧公式不等价）。
inline constexpr float kDefaultAngularEffectStrength = 1.0f;
// 从背景配置解析发射率模型，兼容旧异质性开关。
inline ue::SoilEmissivityModel soilEmissivity(const Json& background)
{
    const auto model = resolve<ue::SoilEmissivityModel>({{&background, "soilEmissivityModel", "scene.background.soilEmissivityModel", false}});
    if (model.given) return model.value;
    // 旧开关：布尔（或 0/1、"true"/"1"，与原 ProjectJson::boolean 同规则）。
    if (const Json* old = member(background, "heterogeneityEnabled")) {
        const bool on = old->is_boolean() ? old->get<bool>()
            : old->is_number() ? old->get<double>() != 0.0
            : old->is_string() && (old->get<std::string>() == "true" || old->get<std::string>() == "1");
        note("scene.background.heterogeneityEnabled = " + old->dump() + " read as soilEmissivityModel = \"" +
             (on ? "hapke" : "constant") + "\" (legacy key; new projects write scene.background.soilEmissivityModel)");
        return on ? ue::SoilEmissivityModel::hapke : ue::SoilEmissivityModel::constant;
    }
    return model.value;
}
// 读取背景角度效应强度，供方向性发射率计算使用。
inline float angularEffectStrength(const Json& background)
{
    if (soilEmissivity(background) != ue::SoilEmissivityModel::hapke) return 0.0f;
    float strength = kDefaultAngularEffectStrength;
    if (const Json* value = member(background, "angularEffectStrength"); value && value->is_number()) {
        const double v = value->get<double>();
        if (std::isfinite(v)) strength = static_cast<float>(v);
    }
    return std::clamp(strength, 0.0f, 1.0f);
}

// 其余控制级单键选项（决定 #3、#5、#6、#7）。
template <class E>
E controlOption(const Json& control)
{
    const std::string key = ue::optionKey<E>();
    const std::string path = "control." + key;
    return resolve<E>({{&control, ue::optionKey<E>(), path.c_str(), false}}).value;
}

}  // namespace method_options
