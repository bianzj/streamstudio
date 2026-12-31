// VoxelEB 水量平衡输入：将项目或环境配置解析为水柱参数、方法开关与按节点索引的供水脉冲。

#pragma once

#include "../shared/io/engine_environment.h"
#include "cpu_water_column.h"
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>

namespace histream::voxeleb {

// The water configuration is opt-in. A bad or unavailable input must not change
// the existing fixed-moisture simulation. All external theta values are fractions.
// 2026-12-15：启用入口改为工程配置 configuration.scene.soilWater（内容与 water.json 相同，由 fileio_json.cpp
//   原样保存为 JSON 文本）；环境变量 STREAM_ENGINE_VOXEL_WATER 保留为兼容入口，两者都给时以工程为准并提示。
//   原生 CPU 与 GPU 后端都经本函数解析（同一口径）。流场不再拒绝：逐柱水量平衡只用每个体元自己的潜热。
// 2026-12-15：逐体元水柱的三个方法选项（键名、取值名、缺省值与 docs/crop-twin.md、models/engine/docs/stream.md 一致）。
//   lateralFlow   "none" | "routing"（缺省）：列间侧向汇流（地表径流多方向汇流 + 浅层壤中流），见 voxel_water_field.cpp。
//   interception  "none" | "bucket"（缺省）：冠层截留水桶（容量 = interceptionPerLai × 该列 LAI）。
//   soilSpectrum  "field-mean" | "per-column"（缺省）：BSM 土壤光谱按全场平均 / 按该列表层含水量（量化步长 soilSpectrumStep）。
enum class LateralFlowMethod { none, routing };
enum class InterceptionMethod { none, bucket };
enum class SoilSpectrumMethod { fieldMean, perColumn };
// 2026-12-15：第三批方法选项（键名、取值名、缺省值与 docs/crop-twin.md、models/engine/docs/stream.md 一致）。
//   ponding       "fill-spill"（缺省）| "none"：地表积水与洼地蓄水（none = 原行为，无出口柱的径流计为边界出流）；
//   boundary      "open"（缺省）| "closed"：fill-spill 时场景边缘的出流条件；
//   infiltration  "green-ampt"（缺省）| "constant"：入渗能力（见 cpu_water_column.h）；
//   wetCanopy     "deardorff"（缺省）| "none"：叶片能量平衡区分湿叶/干叶（Deardorff 1978 fwet = (S/Smax)^(2/3)）。
enum class PondingMethod { fillSpill, none };
enum class BoundaryMethod { open, closed };
enum class WetCanopyMethod { deardorff, none };
// 2026-12-15：地表漫流（overlandFlow）："kinematic"（推荐，缺省）| "instant"。kinematic：超过微地形蓄水的积水按 Manning
//   公式在节点内显式子步流动（水面坡度、多方向流），与 Green–Ampt 入渗逐子步交替，见 voxel_water_field.cpp；instant：
//   上一批的行为（节点内瞬时交给下游 / 出口 / 洼地，逐位复现）。只在 lateralFlow = routing 且 ponding = fill-spill 时起作用。
enum class OverlandFlowMethod { kinematic, instant };

struct WaterMethodOptions {
    LateralFlowMethod lateralFlow = LateralFlowMethod::routing;
    // 浅层壤中流的饱和侧向导水率（mm/d）。<0 表示未给：取 drainageMmDay（各向同性；SWAT 以同一层 Ksat 计垂向与侧向流，
    // Neitsch et al. 2011, SWAT Theoretical Documentation 2:3.5）。
    double lateralConductivityMmDay = -1.0;
    InterceptionMethod interception = InterceptionMethod::bucket;
    // 单位叶面积截留容量（mm）：Noilhan & Planton (1989, ISBA) Wr,max = 0.2·veg·LAI mm；Dickinson (1984, BATS) 用 0.1。
    double interceptionPerLai = 0.2;
    bool irrigationAboveCanopy = false; // 缺省按地面灌溉（滴灌/漫灌），不经冠层截留
    SoilSpectrumMethod soilSpectrum = SoilSpectrumMethod::perColumn;
    double soilSpectrumStep = 0.01;     // m3/m3，逐列光谱的含水量量化步长
    // 2026-12-15：积水、边界、湿叶。
    PondingMethod ponding = PondingMethod::fillSpill;
    BoundaryMethod boundary = BoundaryMethod::open;
    // 微地形蓄水（mm）：积水不超过它时不参与列间流动。SWMM（Rossman 2015）不透水面 1.3–2.5 mm、透水面 2.5–5 mm，
    // HEC-HMS 地表蓄水常用 1.3–5 mm；缺省 2 mm。
    double depressionStorageMm = 2.0;
    // 积水深超过此值（mm）时该列表层按饱和含水量取 BSM 光谱变体（per-column 光谱）。
    double pondSpectrumMm = 1.0;
    WetCanopyMethod wetCanopy = WetCanopyMethod::deardorff;
    // 2026-12-15：地表漫流与 Manning 糙率 n（s m^-1/3）。Engman (1986, J. Irrig. Drain. Eng. 112:39–53) 坡面漫流 n：
    //   休耕地 0.05、传统耕作 0.06–0.22、天然草场 0.13、短草 0.15、茂密草地 0.24；缺省 0.1（农田 / 稀疏草地，全场一个值）。
    OverlandFlowMethod overlandFlow = OverlandFlowMethod::kinematic;
    double manningN = 0.1;

    // 侧向汇流选项的配置名：关闭或按流向汇流。
    const char* lateralFlowName() const { return lateralFlow == LateralFlowMethod::none ? "none" : "routing"; }
    // 冠层截留选项的配置名：关闭或容量桶。
    const char* interceptionName() const { return interception == InterceptionMethod::none ? "none" : "bucket"; }
    // 土壤光谱的空间粒度：全场均值或逐列。
    const char* soilSpectrumName() const { return soilSpectrum == SoilSpectrumMethod::fieldMean ? "field-mean" : "per-column"; }
    // 积水处理方式：关闭或先蓄满后溢流。
    const char* pondingName() const { return ponding == PondingMethod::none ? "none" : "fill-spill"; }
    // 域边界的排水约束：封闭或开放。
    const char* boundaryName() const { return boundary == BoundaryMethod::closed ? "closed" : "open"; }
    // 湿冠层蒸发方案：关闭或 Deardorff 参数化。
    const char* wetCanopyName() const { return wetCanopy == WetCanopyMethod::none ? "none" : "deardorff"; }
    // 地表漫流方案：瞬时转移或运动波。
    const char* overlandFlowName() const { return overlandFlow == OverlandFlowMethod::instant ? "instant" : "kinematic"; }
};

struct CpuWaterInput {
    WaterColumnConfig config = defaultWaterColumnConfig();
    WaterColumnState state{};
    bool enabled = false;
    bool initialFromMaterial = false; // 2026-12-15：未给 initialTheta 时由逐柱模块取土壤材质 smc
    std::string source;               // 2026-12-15："project" 或 "environment"
    WaterMethodOptions options;       // 2026-12-15：侧向汇流、冠层截留、逐列土壤光谱
    std::map<int, std::array<double, 2>> pulses;

    // 2026-12-15：有效的侧向导水率（未给时：percolation = capped 取 drainageMmDay（原行为）；campbell 取土壤饱和导水率
    //   Ks（saturatedConductivityMmDay，与 Green–Ampt、层间下渗同一参数，各向同性））。
    double lateralConductivityMmDay() const {
        if (options.lateralConductivityMmDay >= 0.0) return options.lateralConductivityMmDay;
        return config.percolationMethod == PercolationMethod::capped ? config.drainageMmDay : config.saturatedKsMmDay();
    }

    // 2026-12-15：方法选项解析。取值名不认识或数值无效时写 warning 并保留缺省（健壮优先，不因此关掉整个水量平衡）。
    static void parseOptions(const nlohmann::json& j, WaterMethodOptions& o, WaterColumnConfig* c = nullptr) {
        // 只接受两个约定的字符串选项，非法值告警且不覆盖原设置。
        const auto choice = [&](const char* key, const char* first, const char* second, auto& target, auto a, auto b) {
            if (!j.contains(key)) return;
            try {
                const auto value = j.at(key).get<std::string>();
                if (value == first) target = a;
                else if (value == second) target = b;
                else throw std::runtime_error("expected \"" + std::string(first) + "\" or \"" + second + "\"");
            } catch (const std::exception& e) {
                std::cerr << "VOXEL_WATER\twarning\tsoilWater." << key << ": " << e.what() << "; using the default" << std::endl;
            }
        };
        // 只在数值落入给定闭区间时覆盖参数，越界或类型错误则告警。
        const auto number = [&](const char* key, double& target, double low, double high) {
            if (!j.contains(key)) return;
            try {
                const double value = j.at(key).get<double>();
                if (!(value >= low && value <= high)) throw std::runtime_error("outside [" + std::to_string(low) + ", " + std::to_string(high) + "]");
                target = value;
            } catch (const std::exception& e) {
                std::cerr << "VOXEL_WATER\twarning\tsoilWater." << key << ": " << e.what() << "; using the default" << std::endl;
            }
        };
        choice("lateralFlow", "none", "routing", o.lateralFlow, LateralFlowMethod::none, LateralFlowMethod::routing);
        number("lateralConductivityMmDay", o.lateralConductivityMmDay, 0.0, 1.0e6);
        choice("interception", "none", "bucket", o.interception, InterceptionMethod::none, InterceptionMethod::bucket);
        number("interceptionPerLai", o.interceptionPerLai, 0.0, 10.0);
        if (j.contains("irrigationAboveCanopy")) {
            try { o.irrigationAboveCanopy = j.at("irrigationAboveCanopy").get<bool>(); }
            catch (const std::exception& e) {
                std::cerr << "VOXEL_WATER\twarning\tsoilWater.irrigationAboveCanopy: " << e.what() << "; using false" << std::endl;
            }
        }
        choice("soilSpectrum", "field-mean", "per-column", o.soilSpectrum, SoilSpectrumMethod::fieldMean, SoilSpectrumMethod::perColumn);
        number("soilSpectrumStep", o.soilSpectrumStep, 0.001, 0.1);
        // 2026-12-15：积水、边界、入渗、湿叶（推荐的取值排第一，作缺省）。
        choice("ponding", "fill-spill", "none", o.ponding, PondingMethod::fillSpill, PondingMethod::none);
        choice("boundary", "open", "closed", o.boundary, BoundaryMethod::open, BoundaryMethod::closed);
        number("depressionStorageMm", o.depressionStorageMm, 0.0, 1000.0);
        number("pondSpectrumMm", o.pondSpectrumMm, 0.0, 1000.0);
        choice("wetCanopy", "deardorff", "none", o.wetCanopy, WetCanopyMethod::deardorff, WetCanopyMethod::none);
        // 2026-12-15：地表漫流与 Manning n。
        choice("overlandFlow", "kinematic", "instant", o.overlandFlow, OverlandFlowMethod::kinematic, OverlandFlowMethod::instant);
        number("manningN", o.manningN, 0.005, 2.0);
        if (c) {
            choice("infiltration", "green-ampt", "constant", c->infiltrationMethod, InfiltrationMethod::greenAmpt,
                   InfiltrationMethod::constant);
            number("saturatedConductivityMmDay", c->saturatedConductivityMmDay, 0.0, 1.0e6);
            number("wettingFrontSuctionMm", c->wettingFrontSuctionMm, 0.0, 1.0e5);
            // 2026-12-15：层间下渗方法与 Campbell b。
            choice("percolation", "campbell", "capped", c->percolationMethod, PercolationMethod::campbell,
                   PercolationMethod::capped);
            number("campbellB", c->campbellB, 1.0, 30.0);
            // 旧键 drainageMmDay 是 capped 的界面上限；campbell 的层间导水率是土壤 Ks（与 Green–Ampt 同一参数）。旧配置给了
            // 不同的 drainageMmDay 时提示（不静默改写），需要原口径时用 percolation = "capped"。
            if (c->percolationMethod == PercolationMethod::campbell && j.contains("drainageMmDay") &&
                c->drainageMmDay != c->saturatedKsMmDay())
                std::cerr << "VOXEL_WATER\tnote\tsoilWater.drainageMmDay=" << c->drainageMmDay
                          << " applies to percolation=\"capped\" only; percolation=\"campbell\" uses the soil Ks "
                          << c->saturatedKsMmDay() << " mm/d (saturatedConductivityMmDay, else infiltrationMmDay)" << std::endl;
        }
    }

    // 返回节点的降雨和灌溉脉冲，未登记的节点两项均为零。
    std::array<double, 2> amounts(int node) const {
        const auto it = pulses.find(node);
        return it == pulses.end() ? std::array<double, 2>{} : it->second;
    }

    // 2026-12-15：解析一份水量配置（工程键或环境变量文件共用）。strict=true（环境变量文件）时要求 kind/schemaVersion；
    // 工程键可省略二者（缺省 voxel-water / 1）。出错抛异常，由 read 降级为固定含水量。
    static CpuWaterInput parse(const nlohmann::json& j, bool snapshot, bool strict) {
        CpuWaterInput w;
        auto& c = w.config;
        if (!j.is_object()) throw std::runtime_error("water input must be a JSON object");
        if ((strict || j.contains("schemaVersion")) && j.at("schemaVersion") != 1) throw std::runtime_error("unsupported water schema");
        const std::string kind = strict || j.contains("kind") ? j.at("kind").get<std::string>() : "voxel-water";
        if (snapshot && kind == "voxel-water-node") {
            // Replay the surface seen by the EB solver, not the end-of-step state.
            const double x = j.at("surfaceMoisture").get<double>();
            if (!(x >= 0 && x <= 1)) throw std::runtime_error("invalid optical moisture");
            w.state.theta[0] = x;
            w.enabled = true;
            return w;
        }
        if (kind != "voxel-water") throw std::runtime_error("expected voxel-water input");
        if (j.contains("thicknessM")) {
            if (j.at("thicknessM").size() != 3) throw std::runtime_error("expected three layer depths");
            j.at("thicknessM").get_to(c.thicknessM);
        }
        c.wiltingPoint = j.value("wiltingPoint", c.wiltingPoint);
        c.fieldCapacity = j.value("fieldCapacity", c.fieldCapacity);
        c.saturation = j.value("saturation", c.saturation);
        c.rootDepthM = j.value("rootDepthM", c.rootDepthM);
        c.infiltrationMmDay = j.value("infiltrationMmDay", c.infiltrationMmDay);
        c.drainageMmDay = j.value("drainageMmDay", c.drainageMmDay);
        c.compensate = j.value("compensate", c.compensate);
        c.stressCritical = j.value("stressCriticalWetness", c.stressCritical);
        c.stressWiltingWetness = j.value("stressWiltingWetness", c.stressWiltingWetness);
        if (!validWaterColumnConfig(c)) throw std::runtime_error("invalid soil parameters");
        parseOptions(j, w.options, &c);  // 2026-12-15（第三批起含入渗方法与 Green–Ampt 参数）
        if (!validWaterColumnConfig(c)) throw std::runtime_error("invalid infiltration parameters");
        if (j.contains("initialTheta")) {
            if (j.at("initialTheta").size() != 3) throw std::runtime_error("expected three initialTheta values");
            j.at("initialTheta").get_to(w.state.theta);
            if (!validWaterColumnState(c, w.state)) throw std::runtime_error("initialTheta outside [0, saturation]");
        } else {
            // 2026-12-15：未给 initialTheta 时各柱取其土壤材质 smc（voxel_water_field.cpp）；此处占位为田间持水量。
            w.state = initialWaterColumn(c, c.fieldCapacity);
            w.initialFromMaterial = true;
        }
        if (!snapshot && j.contains("inputs")) {
            if (!j.at("inputs").is_array()) throw std::runtime_error("inputs must be an array");
            for (const auto& row : j.at("inputs")) {
                try {
                    if (!row.at("node").is_number_integer()) throw std::runtime_error("node must be integer");
                    const auto n = row.at("node").get<int64_t>();
                    const auto rain = row.value("rainMm", 0.0), irrigation = row.value("irrigationMm", 0.0);
                    if (n < 0 || n > INT32_MAX || !(rain >= 0 && rain <= 1e5 && irrigation >= 0 && irrigation <= 1e5))
                        throw std::runtime_error("invalid node or water depth");
                    if (w.pulses.count(int(n))) std::cerr << "VOXEL_WATER\trevision\tnode=" << n << " last valid record used\n";
                    w.pulses[int(n)] = {rain, irrigation};
                } catch (const std::exception& e) {
                    std::cerr << "VOXEL_WATER\tskipped input\t" << e.what() << '\n';
                }
            }
        }
        w.enabled = true;
        return w;
    }

    // projectJson：configuration.scene.soilWater 的 JSON 文本（空表示工程未给）。
    static CpuWaterInput read(bool snapshot, const std::string& projectJson = {}) {
        const char* path = stream_engine::environment("STREAM_ENGINE_VOXEL_WATER");
        const bool environment = path && *path;
        if (!projectJson.empty()) {
            if (environment)
                std::cerr << "VOXEL_WATER\tsource\tconfiguration.scene.soilWater and STREAM_ENGINE_VOXEL_WATER both given;"
                             " using the project configuration" << std::endl;
            try {
                const auto j = nlohmann::json::parse(projectJson);
                if (j.is_object() && j.contains("enabled") && !j.at("enabled").get<bool>()) {
                    std::cout << "VOXEL_WATER\tdisabled\tconfiguration.scene.soilWater.enabled=false" << std::endl;
                    return {};
                }
                auto w = parse(j, snapshot, false);
                w.source = "project";
                return w;
            } catch (const std::exception& e) {
                std::cerr << "VOXEL_WATER\tfallback\tfixed moisture: configuration.scene.soilWater: " << e.what() << std::endl;
                return {};
            }
        }
        if (!environment) return {};
        try {
            std::ifstream in(std::filesystem::u8path(path));
            if (!in) throw std::runtime_error("cannot open water input");
            auto w = parse(nlohmann::json::parse(in), snapshot, true);
            w.source = "environment";
            return w;
        } catch (const std::exception& e) {
            std::cerr << "VOXEL_WATER\tfallback\tfixed moisture: " << e.what() << std::endl;
            return {};
        }
    }
};

} // namespace histream::voxeleb
