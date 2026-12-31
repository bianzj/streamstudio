// VoxelEB 三层水柱：以体积含水量保存层状态，按毫米水深核算入渗、蒸散、层间输运与根区胁迫。

#pragma once

// Flat-plot, three-bucket water balance for the CPU VoxelEB driver (C++17).
// One well-mixed column per footprint. 2026-12-15：由 voxel_water_field.h 为每个土壤体元柱 (x,z) 各建一根
// （CPU 与 GPU VoxelEB 共用），本文件仍是唯一的水柱物理。Fluxes are water depths
// in mm over the column per node; the caller integrates LE, area and time once.
// No Richards flow, lateral transport, capillary rise, snow or ponding. Supply
// liquid throughfall, not gross rain if interception has already been applied.
// 2026-12-15：积水（地表滞留、洼地蓄水）与列间汇流在 voxel_water_field.cpp；本文件只给单柱的入渗（Green–Ampt 或常数）、
//   排水、蒸发与吸水。
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <type_traits>

namespace histream::voxeleb {

// 2026-12-15：入渗能力方法（soilWater.infiltration）。greenAmpt（推荐，缺省）：Green & Ampt (1911)，降雨情形按
//   Mein & Larson (1973)；constant：原行为，入渗上限 = infiltrationMmDay × 节点天数（逐位复现）。
enum class InfiltrationMethod : int { greenAmpt = 0, constant = 1 };
// 2026-12-15：层间重力下渗方法（soilWater.percolation）。campbell（推荐，缺省）：各层向下的重力排水 = 非饱和导水率
//   K(θ) = Ks·(θ/θs)^(2b+3)（Campbell 1974；参数 b 按质地，Clapp & Hornberger 1978：壤土 5.39），单位梯度，节点内按
//   dθ/dt = −K(θ)/d 的解析解积分（只排田间持水量以上的水，与水桶的原约定相同）；Ks 与 Green–Ampt 是同一个土壤饱和
//   导水率 saturatedConductivityMmDay（SWAT 层间下渗与 Noah/CLM 的重力排水都用同一层 Ksat）。capped：原行为，每个
//   层间界面每节点最多 drainageMmDay × 节点天数（逐位复现）。
enum class PercolationMethod : int { campbell = 0, capped = 1 };

struct WaterColumnConfig {
    std::array<double, 3> thicknessM; // surface, main root layer, deep reservoir
    double wiltingPoint, fieldCapacity, saturation; // volumetric, m3/m3
    double rootDepthM; // 0 disables uptake; penetration stops at column bottom
    double infiltrationMmDay, drainageMmDay; // surface and each lower interface
    double stressCritical; // fraction of saturation (PixelEB stressCriticalWetness)
    bool compensate;
    double stressWiltingWetness; // fraction of saturation, NOT volumetric SMW
    // 2026-12-15：Green–Ampt 参数。saturatedConductivityMmDay < 0 表示未给：取 infiltrationMmDay（保持旧配置含义）；
    //   wettingFrontSuctionMm：湿润锋吸力 ψ（Rawls, Brakensiek & Miller 1983 质地表：砂壤土 110.1 mm、壤土 88.9 mm；
    //   缺省 110 mm）。
    InfiltrationMethod infiltrationMethod;
    double saturatedConductivityMmDay, wettingFrontSuctionMm;
    // 2026-12-15：层间下渗方法与 Campbell b（Clapp & Hornberger 1978 表 2：砂土 4.05、砂壤土 4.90、壤土 5.39、
    //   粉壤土 5.30、黏壤土 8.52；缺省壤土 5.39）。
    PercolationMethod percolationMethod;
    double campbellB;

    // 2026-12-15：土壤饱和导水率 Ks（mm/d）：Green–Ampt 入渗与 campbell 层间下渗同一个值。未给 saturatedConductivityMmDay
    //   时沿用旧键 infiltrationMmDay（保持旧配置含义）。
    double saturatedKsMmDay() const noexcept {
        return saturatedConductivityMmDay >= 0.0 ? saturatedConductivityMmDay : infiltrationMmDay;
    }
    // Green–Ampt 与 Campbell 共用同一饱和导水率，单位为 mm/d。
    double greenAmptConductivityMmDay() const noexcept { return saturatedKsMmDay(); }
};

struct WaterColumnState {
    std::array<double, 3> theta; // sole persistent state, volumetric m3/m3
};
static_assert(std::is_trivial_v<WaterColumnConfig> && std::is_standard_layout_v<WaterColumnConfig>);
static_assert(std::is_trivial_v<WaterColumnState> && std::is_standard_layout_v<WaterColumnState> &&
              sizeof(WaterColumnState) == 3 * sizeof(double));

// 返回三层壤土初始配置，默认采用 Green–Ampt 入渗和 Campbell 下渗。
inline constexpr WaterColumnConfig defaultWaterColumnConfig() noexcept {
    // streamgrowth/soils.py medium; wofost.py K0/SOPE/KSUB = 10 cm/d.
    // 1 m maize RDMCR (crop_parameters.json), 3 m column, 10 cm surface.
    // PixelEB shared/imaging/config.h: stressCriticalWetness, stressWiltingWetness.
    // 2026-12-08 参数统一：缺少水柱 saturation 和背景 Satwater 时与三维土壤同为 0.45。
    return {{0.10, 0.90, 2.00}, 0.10, 0.32, 0.45, 1.00, 100.0, 100.0, 0.60, true, 0.20,
            InfiltrationMethod::greenAmpt, -1.0, 110.0,  // 2026-12-15：Green–Ampt 缺省
            PercolationMethod::campbell, 5.39};          // 2026-12-15：Campbell 层间下渗缺省（壤土 b）
}

// 检查层厚、水分阈值顺序、导水率及入渗和下渗方法参数。
inline bool validWaterColumnConfig(const WaterColumnConfig& c) noexcept {
    for (double h : c.thicknessM)
        if (!(h > 0.0 && h <= (std::numeric_limits<double>::max)() / 10000.0)) return false;
    return c.wiltingPoint >= 0.0 && c.wiltingPoint < c.fieldCapacity &&
           c.fieldCapacity < c.saturation && c.saturation <= 1.0 &&
           std::isfinite(c.rootDepthM) && c.rootDepthM >= 0.0 &&
           std::isfinite(c.infiltrationMmDay) && c.infiltrationMmDay >= 0.0 &&
           std::isfinite(c.drainageMmDay) && c.drainageMmDay >= 0.0 &&
           c.stressWiltingWetness >= 0.0 && c.stressCritical > c.stressWiltingWetness + 1e-6 &&
           c.stressCritical <= 1.0 &&
           // 2026-12-15：Green–Ampt 参数
           (c.infiltrationMethod == InfiltrationMethod::greenAmpt || c.infiltrationMethod == InfiltrationMethod::constant) &&
           std::isfinite(c.saturatedConductivityMmDay) && c.saturatedConductivityMmDay <= 1.0e6 &&
           std::isfinite(c.wettingFrontSuctionMm) && c.wettingFrontSuctionMm >= 0.0 && c.wettingFrontSuctionMm <= 1.0e5 &&
           // 2026-12-15：层间下渗
           (c.percolationMethod == PercolationMethod::campbell || c.percolationMethod == PercolationMethod::capped) &&
           std::isfinite(c.campbellB) && c.campbellB >= 1.0 && c.campbellB <= 30.0;
}

// 同时要求配置有效、各层含水量在零与饱和含水量之间。
inline bool validWaterColumnState(const WaterColumnConfig& c, const WaterColumnState& s) noexcept {
    if (!validWaterColumnConfig(c)) return false;
    for (double theta : s.theta) if (!(theta >= 0.0 && theta <= c.saturation)) return false;
    return true;
}

// 三层共用限幅后的初始含水量；非有限输入回退到田间持水量。
inline WaterColumnState initialWaterColumn(const WaterColumnConfig& config, double theta) noexcept {
    const auto c = validWaterColumnConfig(config) ? config : defaultWaterColumnConfig();
    const double x = std::isfinite(theta) ? std::clamp(theta, 0.0, c.saturation) : c.fieldCapacity;
    return {{x, x, x}};
}

// Transient diagnostics describe the state at return: after rain in begin,
// after ET in finish. Surface and root supplies overlap: do NOT add them.
struct WaterColumnStep {
    WaterColumnState state;
    double surfaceMoisture, rootMoisture, stress; // depth mean theta, root-weighted beta
    double evapAvailableMm, rootAvailableMm;
    std::array<double, 3> availableMm, rootWeight, layerStress; // accessible root water and shares
    double stepSeconds, rainMm, irrigationMm, infiltrationMm, runoffMm, deepDrainageMm;
    std::array<double, 3> percolationMm; // downward transfer out of each layer; [2] exits plot
    double initialStorageMm, storageMm, residualMm;
    bool degraded;
};

struct WaterColumnResult : WaterColumnStep {
    double evaporationDemandMm, transpirationDemandMm; // positive demand only
    double evaporationMm, transpirationMm, condensationMm; // nonnegative magnitudes
    double evaporationDeficitMm, transpirationDeficitMm;
    std::array<double, 3> uptakeMm, withdrawalMm; // root only; root + surface evaporation
};

namespace water_column_detail {
// 按层厚把体积含水量换算为毫米水深，再累加全柱储水量。
inline double storage(const WaterColumnConfig& c, const WaterColumnState& s) noexcept {
    double total = 0.0;
    for (int i = 0; i < 3; ++i) total += s.theta[i] * (1000.0 * c.thicknessM[i]);
    return total;
}

// 无效或过大的通量置零并标记降级；仅显式许可时保留负值。
inline double flux(double x, bool& degraded, bool signedFlux = false) noexcept {
    // Leave headroom for adding rain, irrigation and both condensation terms.
    if ((!signedFlux && x < 0.0) || !(std::abs(x) <= (std::numeric_limits<double>::max)() / 16.0)) {
        degraded = true;
        return 0.0;
    }
    return x;
}

// 诊断表层可蒸发水和根区可用水；平均含水量按深度、胁迫按根密度加权。
inline void diagnose(const WaterColumnConfig& c, WaterColumnStep& step) noexcept {
    const auto& theta = step.state.theta;
    step.storageMm = storage(c, step.state);
    step.surfaceMoisture = theta[0];
    // streamgrowth/soilwater.py Bucket.fluxes: air-dry evaporation floor SMW/3.
    step.evapAvailableMm = (std::max)(0.0, theta[0] - c.wiltingPoint / 3.0) * (1000.0 * c.thicknessM[0]);
    const double depth = (std::min)(c.rootDepthM, c.thicknessM[0] + c.thicknessM[1] + c.thicknessM[2]);
    step.rootMoisture = depth > 0.0 ? 0.0 : theta[0];
    step.rootAvailableMm = step.stress = 0.0;
    double top = 0.0;
    for (int i = 0; i < 3; ++i) {
        const double contact = std::clamp(depth - top, 0.0, c.thicknessM[i]);
        const double fraction = depth > 0.0 ? contact / depth : 0.0;
        // Integrate triangular root density 2(1-z/D)/D only over rooted depth.
        // Mean moisture is geometric, not density-weighted. No extraction below D.
        const double a = contact > 0.0 ? top / depth : 0.0;
        step.rootWeight[i] = fraction * (std::max)(0.0, 2.0 - 2.0 * a - fraction);
        step.rootMoisture += fraction * theta[i];
        step.availableMm[i] = (std::max)(0.0, theta[i] - c.wiltingPoint) * (1000.0 * contact);
        step.rootAvailableMm += step.availableMm[i];
        // Same relative-wetness beta as shared/shader/stream/pixel_energy.h.
        // SMW additionally limits physical extraction, even if beta is nonzero.
        const double wet = std::clamp(theta[i] / (std::max)(c.saturation, 1e-6), 0.0, 1.0);
        step.layerStress[i] = std::clamp((wet - c.stressWiltingWetness) /
            (std::max)(c.stressCritical - c.stressWiltingWetness, 1e-6), 0.0, 1.0);
        if (step.availableMm[i] > 0.0) step.stress += step.rootWeight[i] * step.layerStress[i];
        top += c.thicknessM[i];
    }
    step.stress = std::clamp(step.stress, 0.0, 1.0);
}
} // namespace water_column_detail

// 2026-12-15：Green–Ampt 入渗能力（Green & Ampt 1911；降雨情形 Mein & Larson 1973）。f = Ks·(1 + ψΔθ/F)，
//   F 为本次事件累计入渗（mm）。节点按 150 s 估算子步数（上限 1000），每子步可用水 = 积水 + 均分来水，
//   到达），积水条件下子步末累计入渗 F1 由 Green–Ampt 精确积分式 F1 − F − ψΔθ·ln((F1+ψΔθ)/(F+ψΔθ)) = Ks·Δt
//   （单调凸函数，Newton 从右侧收敛）给出，实际入渗 = min(可用水, F1 − F)（供水不足时全部入渗，即 Mein–Larson
//   的未积水阶段）。返回本节点的入渗能力（< initialMm + inflowMm；全部可入渗时为 +∞）；调用方再与供水、储水能力取小。
// 2026-12-15：单个子步的积水条件入渗量（mm）：kt = Ks·Δt（mm），s = ψΔθ（mm），f = 子步初累计入渗 F（mm）。
//   greenAmptInfiltrationMm 与地表漫流（voxel_water_field.cpp，overlandFlow = kinematic）的子步共用这一份公式。
inline double greenAmptPotentialMm(double s, double f, double kt) noexcept
{
    double potential = kt;  // ψΔθ = 0：f = Ks
    if (s > 0.0 && kt > 0.0) {
        // 积分方程对候选累计入渗量 x 的残差，用于括界和牛顿更新。
        const auto g = [&](double x) { return x - f - s * std::log((x + s) / (f + s)) - kt; };
        double x = f + kt + std::sqrt(2.0 * s * kt);
        for (int grow = 0; grow < 60 && g(x) < 0.0; ++grow) x = f + 2.0 * (x - f);
        for (int it = 0; it < 60; ++it) {
            const double next = x - g(x) * (x + s) / (std::max)(x, 1e-300);  // g'(x) = x / (x + ψΔθ)
            if (!std::isfinite(next) || !(next < x)) break;
            const double change = x - next;
            x = (std::max)(next, f);
            if (change <= 1e-12 * (1.0 + x)) break;
        }
        potential = (std::max)(kt, x - f);
    }
    return potential;
}

// 子步累计实际入渗量；有效时间步内若来水全部入渗，返回正无穷表示不受此项限制。
inline double greenAmptInfiltrationMm(double conductivityMmDay, double suctionDeltaMm, double cumulativeMm,
                                      double initialMm, double inflowMm, double stepSeconds) noexcept
{
    if (!(stepSeconds > 0.0) || !std::isfinite(stepSeconds)) return 0.0;
    const double ks = (std::max)(0.0, conductivityMmDay) / 86400.0;  // mm/s
    const double s = std::isfinite(suctionDeltaMm) ? (std::max)(0.0, suctionDeltaMm) : 0.0;
    const int substeps = int(std::clamp(std::ceil(stepSeconds / 150.0), 1.0, 1000.0));
    const double h = stepSeconds / substeps, arriving = (std::max)(0.0, inflowMm) / substeps;
    double f = std::isfinite(cumulativeMm) ? (std::max)(0.0, cumulativeMm) : 0.0;
    double ponded = (std::max)(0.0, initialMm), total = 0.0;
    for (int k = 0; k < substeps; ++k) {
        ponded += arriving;
        if (!(ponded > 0.0)) continue;
        const double kt = ks * h;
        const double potential = greenAmptPotentialMm(s, f, kt);
        const double take = (std::min)(ponded, potential);
        ponded -= take;
        f += take;
        total += take;
    }
    // 2026-12-15：全部供水都能入渗时返回 +∞（“不受 Green–Ampt 限制”），调用方取 min(供水, 储水能力)，避免逐子步求和的
    //   舍入留下 1e-16 mm 量级的“积水”。
    return ponded > 0.0 ? total : std::numeric_limits<double>::infinity();
}

// 2026-12-15：Campbell 重力排水（percolation = campbell）。第 layer 层从含水量 theta 开始、无来水时 days 天内在单位梯度下
//   排出的水量（mm）：dθ/dt = −K(θ)/d，K = Ks·(θ/θs)^c，c = 2b + 3（Campbell 1974），解析解
//   (θ1/θs)^(1−c) = (θ0/θs)^(1−c) + (c − 1)·Ks·t/(θs·d)。不扣田间持水量约束（调用方取 min(可排水, 本值)）。
inline double campbellDrainageMm(const WaterColumnConfig& c, int layer, double theta, double days) noexcept
{
    const double depthMm = 1000.0 * c.thicknessM[layer];
    const double ks = c.saturatedKsMmDay();
    if (!(theta > 0.0) || !(ks > 0.0) || !(days > 0.0) || !(depthMm > 0.0) || !(c.saturation > 0.0)) return 0.0;
    const double exponent = 2.0 * c.campbellB + 3.0;
    const double x0 = (std::min)(1.0, theta / c.saturation);
    const double y = std::pow(x0, 1.0 - exponent) + (exponent - 1.0) * ks * days / (c.saturation * depthMm);
    const double x1 = std::pow(y, -1.0 / (exponent - 1.0));
    return std::isfinite(x1) ? (std::max)(0.0, (x0 - x1) * c.saturation * depthMm) : 0.0;
}

// 2026-12-15：各层间界面本节点可通过的下渗上限（自下而上，下层不能超过饱和）与表层可接收的入渗量（储水能力）。
//   capped：每个界面 drainageMmDay × days（原实现，逐位相同）；campbell：该层从饱和开始的 Campbell 排水量（任何含水量下
//   的最大排水）。available = 节点内全部供水 + 初始储水（只在全柱几乎无水时才起作用）。
inline double waterColumnCapacityMm(const WaterColumnConfig& c, const WaterColumnState& state, double available, double days,
                                    std::array<double, 3>& percolationMm) noexcept
{
    const double drainLimit = c.drainageMmDay * days;
    const bool campbell = c.percolationMethod == PercolationMethod::campbell;
    // Work from bottom up to respect downstream saturation. Each interface
    // may pass its rate limit ONCE, including displaced old water.
    double capacity = available;
    for (int i = 2; i >= 0; --i) {
        const double limit = campbell ? campbellDrainageMm(c, i, c.saturation, days) : drainLimit;
        percolationMm[i] = (std::min)(limit, capacity);
        capacity = (c.saturation - state.theta[i]) * (1000.0 * c.thicknessM[i]) + percolationMm[i];
    }
    return capacity;
}

// Pure predictor: call once per weather node, outside EB iterations. The old
// checkpoint is untouched. Gravity drains only the excess over field capacity.
// 2026-12-15：initialSurfaceMm 为 rainMm + irrigationMm 中节点开始时已在地表的部分（积水），其余视为节点内均匀到达；
//   cumulativeInfiltrationMm（可空）为 Green–Ampt 的事件累计入渗 F（进出），本节点无任何供水时重置为 0。
//   infiltrationMethod = constant 时两者都不用，结果与原实现逐位相同。
// 2026-12-15：prescribedInfiltration = true 时 rainMm + irrigationMm 是调用方已按入渗能力算好的入渗量（地表漫流
//   overlandFlow = kinematic 在子步内与 Green–Ampt 交替得到），这里只与储水能力取小（超出部分作为径流返还调用方）。
inline WaterColumnStep beginWaterColumn(const WaterColumnConfig& config, const WaterColumnState& previous,
                                        double rainMm, double irrigationMm, double stepSeconds,
                                        double initialSurfaceMm = 0.0, double* cumulativeInfiltrationMm = nullptr,
                                        bool prescribedInfiltration = false) noexcept {
    WaterColumnStep step{};
    const bool valid = validWaterColumnConfig(config);
    const auto c = valid ? config : defaultWaterColumnConfig();
    step.degraded = !valid || !validWaterColumnState(c, previous);
    for (int i = 0; i < 3; ++i) {
        const double x = previous.theta[i];
        step.state.theta[i] = std::isfinite(x) ? std::clamp(x, 0.0, c.saturation) : c.fieldCapacity;
    }
    // Closure starts from the repaired state; input repair is not a water flux.
    step.initialStorageMm = water_column_detail::storage(c, step.state);
    if (!(stepSeconds > 0.0) || !std::isfinite(stepSeconds)) {
        step.degraded = true;
        water_column_detail::diagnose(c, step);
        return step;
    }
    step.stepSeconds = stepSeconds;
    step.rainMm = water_column_detail::flux(rainMm, step.degraded);
    step.irrigationMm = water_column_detail::flux(irrigationMm, step.degraded);
    const double input = step.rainMm + step.irrigationMm;
    const double days = stepSeconds / 86400.0;
    const double capacity = waterColumnCapacityMm(c, step.state, input + step.initialStorageMm, days, step.percolationMm);
    step.infiltrationMm = (std::min)({input, c.infiltrationMmDay * days, capacity});
    if (prescribedInfiltration) {
        step.infiltrationMm = (std::min)(input, capacity);  // 2026-12-15：入渗能力已由调用方逐子步施加
    } else if (c.infiltrationMethod == InfiltrationMethod::greenAmpt) {
        // 2026-12-15：Green–Ampt。Δθ = θs − θ0（θ0 为本节点开始时表层含水量；事件中表层变湿后 Δθ 变小，入渗趋于 Ks）。
        const double before = cumulativeInfiltrationMm && std::isfinite(*cumulativeInfiltrationMm)
            ? (std::max)(0.0, *cumulativeInfiltrationMm) : 0.0;
        const double initial = std::clamp(std::isfinite(initialSurfaceMm) ? initialSurfaceMm : 0.0, 0.0, input);
        const double delta = (std::max)(0.0, c.saturation - step.state.theta[0]);
        const double potential = greenAmptInfiltrationMm(c.greenAmptConductivityMmDay(), c.wettingFrontSuctionMm * delta,
                                                         before, initial, input - initial, stepSeconds);
        step.infiltrationMm = (std::min)({input, potential, capacity});
        if (cumulativeInfiltrationMm) *cumulativeInfiltrationMm = input > 0.0 ? before + step.infiltrationMm : 0.0;
    }
    step.runoffMm = input - step.infiltrationMm;
    double incoming = step.infiltrationMm;
    for (int i = 0; i < 3; ++i) {
        const double depthMm = 1000.0 * c.thicknessM[i];
        const double excess = (step.state.theta[i] - c.fieldCapacity) * depthMm + incoming;
        double limit = step.percolationMm[i];
        if (c.percolationMethod == PercolationMethod::campbell) {
            // 2026-12-15：Campbell：按来水后的含水量（≤ 饱和）积分本节点排水。来水使本层饱和时它等于饱和排水量 ≥ 上限，
            //   因此本层不会超过饱和（与自下而上算出的储水能力一致）。
            const double wetted = (std::min)(c.saturation, step.state.theta[i] + incoming / depthMm);
            limit = (std::min)(limit, campbellDrainageMm(c, i, wetted, days));
        }
        const double out = std::clamp(excess, 0.0, limit);
        step.state.theta[i] = std::clamp(step.state.theta[i] + (incoming - out) / depthMm, 0.0, c.saturation);
        step.percolationMm[i] = out;
        incoming = out;
    }
    step.deepDrainageMm = incoming;
    water_column_detail::diagnose(c, step);
    step.residualMm = step.initialStorageMm + step.infiltrationMm - step.deepDrainageMm - step.storageMm;
    return step;
}

// Corrector: use the SAME config and begin result for every EB trial. Only
// commit result.state once. Demand is already EB/stress-adjusted: do not apply
// beta a second time to the total. Deficits must be reconciled by the driver.
inline WaterColumnResult finishWaterColumn(const WaterColumnConfig& config, const WaterColumnStep& step,
                                          double evaporationDemandMm, double transpirationDemandMm,
                                          double dewMm = 0.0) noexcept {
    WaterColumnResult r{};
    static_cast<WaterColumnStep&>(r) = step;
    const bool valid = validWaterColumnConfig(config);
    const auto c = valid ? config : defaultWaterColumnConfig();
    r.degraded = r.degraded || !valid;
    const double e = water_column_detail::flux(evaporationDemandMm, r.degraded, true);
    const double t = water_column_detail::flux(transpirationDemandMm, r.degraded, true);
    r.evaporationDemandMm = (std::max)(0.0, e);
    r.transpirationDemandMm = (std::max)(0.0, t);
    if (!(step.stepSeconds > 0.0)) {
        r.degraded = true;
        r.evaporationDeficitMm = r.evaporationDemandMm;
        r.transpirationDeficitMm = r.transpirationDemandMm;
        return r;
    }
    // Condensate drips to the surface. Excess runs off; never grant a second
    // infiltration/drainage budget or record negative root water extraction.
    r.condensationMm = (std::max)(0.0, -e) + (std::max)(0.0, -t) + water_column_detail::flux(dewMm, r.degraded);
    const double topMm = 1000.0 * c.thicknessM[0];
    const double retained = (std::min)(r.condensationMm, (c.saturation - r.state.theta[0]) * topMm);
    r.runoffMm += r.condensationMm - retained;
    const double evaporatable = (std::max)(0.0, (r.state.theta[0] - c.wiltingPoint / 3.0) * topMm + retained);
    r.evaporationMm = (std::min)(r.evaporationDemandMm, evaporatable);
    r.evaporationDeficitMm = r.evaporationDemandMm - r.evaporationMm;
    r.state.theta[0] = std::clamp(r.state.theta[0] + (retained - r.evaporationMm) / topMm, 0.0, c.saturation);
    // Surface evaporation has priority. Recompute the overlapping root supply.
    water_column_detail::diagnose(c, r);
    double remaining = r.transpirationDemandMm;
    for (int pass = 0; pass < (c.compensate ? 3 : 1) && remaining > 0.0; ++pass) {
        std::array<double, 3> weights{};
        double sum = 0.0;
        for (int i = 0; i < 3; ++i) {
            const double beta = r.layerStress[i];
            if (pass == 0) weights[i] = r.rootWeight[i];
            else if (r.availableMm[i] > r.uptakeMm[i]) weights[i] = r.rootWeight[i] * beta;
            sum += weights[i];
        }
        if (!(sum > 0.0)) break;
        const double demand = remaining;
        for (int i = 0; i < 3; ++i) {
            if (!(r.layerStress[i] > 0.0)) continue;
            const double share = demand * (weights[i] / sum);
            const double take = (std::min)({share, remaining, r.availableMm[i] - r.uptakeMm[i]});
            r.uptakeMm[i] += take;
            remaining -= take;
        }
    }
    for (int i = 0; i < 3; ++i) {
        r.withdrawalMm[i] = r.uptakeMm[i] + (i == 0 ? r.evaporationMm : 0.0);
        r.transpirationMm += r.uptakeMm[i];
        r.state.theta[i] = (std::max)(0.0, r.state.theta[i] - r.uptakeMm[i] / (1000.0 * c.thicknessM[i]));
    }
    r.transpirationDeficitMm = (std::max)(0.0, r.transpirationDemandMm - r.transpirationMm);
    water_column_detail::diagnose(c, r);
    r.residualMm = r.initialStorageMm + r.infiltrationMm + retained - r.deepDrainageMm
                   - r.evaporationMm - r.transpirationMm - r.storageMm;
    return r;
}

} // namespace histream::voxeleb
