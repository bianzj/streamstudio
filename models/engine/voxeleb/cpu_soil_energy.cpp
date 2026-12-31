// VoxelEB CPU 土壤能量求解：联立气动交换和地表热收支，将候选温度与已提交的热历史分开。

#include "cpu_soil_energy.h"

#include "../shared/physics/energyphysics.h"
#include "../shared/physics/physical_constants.h"
#include "../shared/physics/physical_flow.h"
#include "../shared/physics/unified_exchange.h"
#include "../shared/shader/physical_budget.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

// 2026-12-08 公式统一（规范 §1.1–1.5、§1.11、§1.14–1.17）：VoxelEB 平坦土壤 CPU 回退与 GPU 管线同一套公式：
//   - 裸土整体阻抗：d = 0、z0m = 0.01 m、z = max(zref, 2)，z0h = z0m·e^{−kB⁻¹}（Yang 2008，显热取本节点的地表显热；
//     heatRoughnessKb > 0 覆盖），ra = stream::unified::bulkResistance；参考风为 Deardorff 有效风 hypot(U, w*)；
//     可选 MOST（本平坦土壤即场景，1/L 由地表显热与 u* 求，ζ 夹到 [−5, 1]）；原为中性对数廓线 z0h = z0m。
//   - 删除 Kondo–Ishida 自由对流（原 facetphysics::groundExchange，已从共享代码删除）；
//   - 允许凝露（e_a ≥ e_s(T) 时绕过 rss），删除 θ < 0.03 时 LE = 0 的截断；
//   - 方法 2 土柱：顶层 1 cm、逐层 ×1.3 到 3 m（17 层），单元中心有限体积，下边界零通量（与 GPU、FacetEB、STREAM 同一网格）；
//     原为 8 节点 0–1 m、底部 Dirichlet（Tsoil）。
namespace histream::voxeleb {
namespace {
namespace ue = stream::unified;

constexpr float kelvinOffset = 273.15f;
// 2026-12-08 参数统一：σ 由 5.67e-8（导数）/5.6704e-8（发射项）统一为 CODATA 2018 值。
constexpr float sigma = static_cast<float>(physconst::kStefanBoltzmann);
constexpr float heatCapacityAir = 1004.0f;
constexpr float soilRadiationFraction = 0.35f;
constexpr float closureTolerance = 2.0f;
// 2026-12-05 与 GPU（shared/shader/histream/global.glsl、voxeleb/shader/budget.comp）对齐：
//   温度限幅 [175, 380] K（原 220–373 K）、湿空气密度（原常数 1.2047 kg m-3）、牛顿单步限幅 ±5 K（原无限幅）。
constexpr float minTemperatureK = 175.0f;   // TMIN_THRESHOLD
constexpr float maxTemperatureK = 380.0f;   // TMAX_THRESHOLD
constexpr float newtonStepMaxK = 5.0f;      // NEWTON_STEP_MAX
// 湿空气密度（kg m-3），与 GPU 的 RHOA 宏同式：p（hPa）、ea（hPa）、Ta（°C）。
float moistAirDensity(const SoilWeather& weather)
{
    const float pressure = (std::max)(weather.pressureHpa, 1.0e-6f);
    const float vapour = (std::max)(weather.vaporPressureHpa, 0.0f);
    const float density = 100.0f * pressure * (1.0f - 0.378f * vapour / pressure) / (287.05f * (weather.airTemperatureC + kelvinOffset));
    return std::isfinite(density) && density > 0.0f ? density : 1.2047f;
}
static_assert(kCpuSoilColumnLayers == facetphysics::soilLayers);
constexpr double pi = 2.0 * physconst::kHalfPi;

#include "../shared/shader/histream/voxel_soil_memory.h"

// Same logarithmic quadrature as functions.glsl::soilMemoryMode. The explicit
// weights and tail are expressed relative to the newest interval's sqrt(dt).
struct InertiaKernel {
    double step{};
    std::array<double, kCpuSoilHistoryNodes> recent{};
    std::array<double, kCpuSoilMemoryModes> weight{}, decay{};
};

// 按时间步复用热惯量卷积核，避免同一节点逐格重复计算系数。
const InertiaKernel& inertiaKernel(double step)
{
    // All local-airflow cells use the same step. Avoid 12 exponentials per cell.
    thread_local InertiaKernel kernel;
    if (kernel.step == step) return kernel;
    kernel.step = step;
    for (int k = 1; k < kCpuSoilHistoryNodes; ++k)
        kernel.recent[k] = std::sqrt(k + 1.0) - std::sqrt(double(k));
    for (int j = 0; j < kCpuSoilMemoryModes; ++j) {
        soilMemoryMode(j, step, kernel.weight[j], kernel.decay[j]);
        kernel.weight[j] /= std::sqrt(step);
    }
    return kernel;
}

// Move both histories before evaluating G, but only on the candidate state:
// a rejected node must not advance time. A canopy casts fractional shadows.
void transferHistory(SoilState& state, float solar)
{
    if (state.previousSunlit >= 0.0f && state.previousSunlit != solar) {
        const auto transfer = facetphysics::sunlitStateTransfer(state.previousSunlit, solar);
        auto& sun = state.history[0];
        auto& shade = state.history[1];
        for (int k = 0; k < kCpuSoilHistoryNodes; ++k)
            facetphysics::applySunlitStateTransfer(transfer, sun.recentC[k], shade.recentC[k]);
        for (int j = 0; j < kCpuSoilMemoryModes; ++j)
            facetphysics::applySunlitStateTransfer(transfer, sun.modes[j], shade.modes[j]);
    }
    state.previousSunlit = solar;
}

// 将近期地温和衰减模态的贡献合并为当前储热响应的偏移量。
double historyOffset(const SoilSurfaceHistory& history, const InertiaKernel& kernel, bool full)
{
    const auto& t = history.recentC;
    double offset = -t.front();
    for (int k = 1; k < kCpuSoilHistoryNodes; ++k) offset += (t[k - 1] - t[k]) * kernel.recent[k];
    if (full)
        for (int j = 0; j < kCpuSoilMemoryModes; ++j) offset += history.modes[j] * kernel.weight[j];
    return offset;
}

// 在候选历史中推进衰减尾项，并把当前表温从 K 换为 °C 写入队首。
bool advanceHistory(SoilSurfaceHistory& history, float surfaceK, const InertiaKernel& kernel, bool full)
{
    auto& t = history.recentC;
    if (full) {
        const float leaving = t[t.size() - 2] - t.back();
        for (int j = 0; j < kCpuSoilMemoryModes; ++j) {
            history.modes[j] = static_cast<float>(kernel.decay[j] * history.modes[j] + leaving);
            if (!std::isfinite(history.modes[j])) return false;
        }
    }
    std::copy_backward(t.begin(), t.end() - 1, t.end());
    t.front() = surfaceK - kelvinOffset;
    return true;
}

// 裸土整体阻抗（s m-1）：sensible 为地表显热（W m-2，Yang kB⁻¹ 与 w*），inverseL 为 1/L（中性 0）。
struct BareExchange { float resistance; double frictionVelocity, height; };
// 依据显热与 1/L 估计裸土交换阻力，同时返回摩擦速度和参考高度。
BareExchange bareSoilResistance(const SoilWeather& weather, double sensible, double inverseL)
{
    constexpr double z0 = 0.01;
    const double height = (std::max)(double(weather.referenceHeightM), 2.0);
    const double density = moistAirDensity(weather);
    const double airK = double(weather.airTemperatureC) + kelvinOffset;
    const double wind = ue::effectiveWind(double(weather.windMps), ue::convectiveVelocity(sensible, density, airK));
    const double ustar = ue::frictionVelocity(wind, height, z0, inverseL);
    const double viscosity = ue::airKinematicViscosity(airK, double(weather.pressureHpa) * 100.0);
    const double kb = ue::heatRoughnessKb(ue::kKbYang2008, z0, ustar, sensible, density, viscosity,
                                          (std::max)(0.0, double(weather.heatRoughnessKb)));
    const double resistance = ue::bulkResistance(height, z0, kb, wind, inverseL);
    return {std::isfinite(resistance) && resistance >= 1.0 ? static_cast<float>(resistance) : 50.0f, ustar, height};
}

struct Evaluation {
    SoilFluxes flux;
    float slope;
};

// 由当前表温核算净辐射、显热、潜热、储热和残差，并给出迭代斜率。
Evaluation evaluate(float temperature, float shortwave, float resistance, float storageSlope,
                    float conductiveFlux, const SoilWeather& weather, const SoilMaterial& material)
{
    const float temperatureC = temperature - kelvinOffset;
    const float excess = temperatureC - weather.airTemperatureC;
    const float airDensity = moistAirDensity(weather);
    const float airHeatCapacity = airDensity * heatCapacityAir;
    const float scaledTemperature = temperature / 100.0f;
    const float emitted = scaledTemperature * scaledTemperature * scaledTemperature * scaledTemperature * material.longwaveEmissivity * (sigma * 1.0e8f);
    const float net = shortwave + weather.downwellingLongwave * material.longwaveEmissivity - emitted;
    const float sensible = airHeatCapacity * excess / resistance;

    // 潜热（2026-12-08 公式统一 §1.14、§1.15）：不再截断干土；凝露时绕过 rss。
    const float kelvinDenominator = 237.3f + temperatureC;
    const float saturation = 6.107f * std::pow(10.0f, 7.5f * temperatureC / kelvinDenominator);
    // 2026-12-08 参数统一：ln10 由近似 2.3026 改为精确值。
    const float saturationSlope = saturation * static_cast<float>(physconst::kLn10) * 7.5f * 237.3f / (kelvinDenominator * kelvinDenominator);
    const float pressureToHumidity = 18.0f / 28.96f / weather.pressureHpa;
    const float vaporization = latentHeatJkg(temperatureC);
    const float vapourResistance = static_cast<float>(ue::vapourResistance(
        double(resistance), double(material.vaporResistance), double(weather.vaporPressureHpa), double(saturation)));
    const float scale = airDensity * vaporization * pressureToHumidity / (std::max)(vapourResistance, 1.0f);
    const float demand = scale * (saturation - weather.vaporPressureHpa);
    const bool limited = material.evaporationLimit >= 0 && demand > material.evaporationLimit * vaporization;
    const float latent = limited ? material.evaporationLimit * vaporization : demand;
    const float latentSlope = limited ? 0.f : (std::max)(0.0f, scale * saturationSlope);

    const bool proportional = material.method == 0;
    const float storage = proportional ? soilRadiationFraction * net : conductiveFlux;
    const float radiativeScale = proportional ? 1.0f - soilRadiationFraction : 1.0f;
    const float slope = radiativeScale * 4.0f * material.longwaveEmissivity * sigma * temperature * temperature * temperature +
        airHeatCapacity / resistance + latentSlope + storageSlope;
    const float residual = streamBudgetResidual(net, sensible, latent, storage, 0.f, 0.f);
    return {{net, sensible, latent, storage, residual}, (std::max)(slope, 1.0f)};
}

// 仅当残差有限且绝对值不超过热闭合容差时判为收敛。
bool closed(const SoilFluxes& flux)
{
    return std::isfinite(flux.residual) && std::abs(flux.residual) <= closureTolerance;
}

} // namespace

// 显式层中心温度只初始化土柱；表温和热惯量历史仍从 Tsold 起步。
SoilState initialSoilState(float surfaceK, float deepC,
                           const std::array<float, kCpuSoilColumnLayers>* initialProfileC)
{
    SoilState state{surfaceK, surfaceK, {}};
    const float surfaceC = surfaceK - kelvinOffset;
    for (auto& history : state.history) history.recentC.fill(surfaceC);
    if (initialProfileC) {
        state.profileC = *initialProfileC;
        return state;
    }
    const auto& edges = facetphysics::soilEdges;
    for (std::size_t k = 0; k < state.profileC.size(); ++k) {
        const float fraction = static_cast<float>(0.5 * (edges[k] + edges[k + 1]) / ue::kColumnDepth);
        state.profileC[k] = surfaceC + fraction * (deepC - surfaceC);
    }
    return state;
}

// 每个节点预先构造储热响应，供两种照明状态在温度迭代中复用。
SoilStorageResponse prepareSoilStorage(SoilState& candidate, const SoilMaterial& material,
                                       float solar, float stepSeconds, facetphysics::SoilResponse& column)
{
    SoilStorageResponse response;
    const double capacity = double(material.heatCapacity) * material.density;
    if (material.method == 1) {
        transferHistory(candidate, solar);
        const auto& kernel = inertiaKernel(stepSeconds);
        response.slope = 2.0 * std::sqrt(capacity * material.conductivity / (pi * stepSeconds));
        for (int side = 0; side < 2; ++side)
            response.offsetC[side] = historyOffset(candidate.history[side], kernel, material.fullHistory);
    } else if (material.method == 2) {
        facetphysics::SoilProfile profile;
        std::copy(candidate.profileC.begin(), candidate.profileC.end(), profile.begin());
        if (std::all_of(profile.begin(), profile.end(), [](double t) { return std::isfinite(t); }) &&
            std::isfinite(capacity) && std::isfinite(material.conductivity) &&
            (!material.fixedBottom || std::isfinite(material.deepTemperatureC))) {
            column = facetphysics::soilResponse(profile, material.deepTemperatureC,
                (std::max)(double(material.conductivity), 1.0e-6), (std::max)(capacity, 1.0),
                (std::max)(double(stepSeconds), 1.0), material.fixedBottom);
            response.slope = column.fluxSlope();
        } else {
            column.conductance = std::numeric_limits<double>::quiet_NaN(); // retain the old state below
        }
    }
    return response;
}

// 按所选方法推进热历史或共享土柱剖面，返回候选状态能否使用。
bool commitSoilStorage(SoilState& candidate, const SoilMaterial& material, float solar,
                       float stepSeconds, const facetphysics::SoilResponse& column)
{
    if (material.method == 1) {
        const auto& kernel = inertiaKernel(stepSeconds);
        return advanceHistory(candidate.history[0], candidate.sunlitK, kernel, material.fullHistory) &&
               advanceHistory(candidate.history[1], candidate.shadedK, kernel, material.fullHistory);
    }
    if (material.method == 2) {
        const float actualSurface = (1.0f - solar) * candidate.shadedK + solar * candidate.sunlitK;
        const auto profile = column.profile(actualSurface - kelvinOffset);
        std::transform(profile.begin(), profile.end(), candidate.profileC.begin(), [](double t) { return static_cast<float>(t); });
        return std::all_of(candidate.profileC.begin(), candidate.profileC.end(), [](float value) { return std::isfinite(value); });
    }
    return true;
}

// 从已提交状态求解受光和背阴表温，返回两侧通量、迭代次数与闭合状态。
SoilNodeResult solveSoilNode(const SoilWeather& weather, const SoilMaterial& material, const SoilState& previous,
                             float localResistance)
{
    if (material.method < 0 || material.method > 2 || !std::isfinite(weather.pressureHpa) ||
        !std::isfinite(weather.stepSeconds) || !(weather.pressureHpa > 0.0f && weather.stepSeconds > 0.0f)) {
        throw std::invalid_argument("CPU soil energy requires a positive pressure and time step and soil method 0, 1 or 2");
    }

    // 优先沿用有效表温，否则由气温加偏移初始化并限制到允许范围。
    const auto startingTemperature = [&](float value, float offset) {
        if (std::isfinite(value) && value >= minTemperatureK && value <= maxTemperatureK) return value;
        const float ambient = weather.airTemperatureC + kelvinOffset + offset;
        return std::isfinite(ambient) ? std::clamp(ambient, minTemperatureK, maxTemperatureK) : kelvinOffset;
    };
    SoilState prior = previous;
    prior.sunlitK = startingTemperature(prior.sunlitK, 2.0f);
    prior.shadedK = startingTemperature(prior.shadedK, 1.0f);
    SoilState state = prior;
    // 显热（场景 = 本土壤，按实际照明状态取）与 1/L 的不动点，0.5 欠松弛（与 GPU command.cpp、FacetEB 相同）。
    double sceneSensible = 0.0, inverseL = 0.0;
    const bool local = localResistance > 0.0f;
    // 正的局地阻力优先，否则由当前场景显热和稳定度重新求值。
    const auto resistanceNow = [&]() {
        return local ? localResistance : bareSoilResistance(weather, sceneSensible, inverseL).resistance;
    };
    float resistance = resistanceNow();
    // Both conduction laws are affine in surface temperature. Form the two
    // Duhamel offsets or eliminate the shared column just once per node.
    facetphysics::SoilResponse column;
    const float solar = weather.sunlit ? 1.0f : 0.0f;
    const auto response = prepareSoilStorage(state, material, solar, weather.stepSeconds, column);
    const double storageSlope = response.slope;
    const auto& offset = response.offsetC;
    // 宽带积分已在场景层完成；节点内只给实际受光面计入直射。
    float sunlitShortwave = 0.f, shadedShortwave = 0.f;
    const auto shortwave = [&] {
        shadedShortwave = weather.absorbedDiffuseShortwave;
        sunlitShortwave = shadedShortwave + (weather.sunlit ? weather.absorbedDirectShortwave : 0.f);
    };
    const auto evaluateState = [&](float temperature, bool sunlit) {
        const float surfaceC = temperature - kelvinOffset;
        const double storage = material.method == 2 ? column.flux(surfaceC) : storageSlope * (surfaceC + offset[sunlit ? 0 : 1]);
        return evaluate(temperature, sunlit ? sunlitShortwave : shadedShortwave, resistance,
                        static_cast<float>(storageSlope), static_cast<float>(storage), weather, material);
    };

    int iterations = 0;
    // 2026-12-08 收敛控制（与 GPU command.cpp、STREAM 同一思路，不改物理公式）：1/L 判据可在显热空间满足——
    // |H + ρcpTa u*³(1/L)/(κg)| ≤ ΔH（ΔH = 1 W m-2，即本函数的显热容差），且 1/L 与 H 不矛盾（H·(1/L) ≤ ΔH/4 的噪声，
    // 或近中性 |ζ| ≤ 0.1）；1/L 自适应欠松弛（误差变号时系数减半、下限 0.02，同号 ×1.1、上限 0.5）。
    constexpr double sensibleTolerance = 1.0;
    double stabilityRelax = 0.5, previousStabilityError = 0.0;
    const auto iterate = [&](int iteration) {
        const auto sunlit = evaluateState(state.sunlitK, true);
        const auto shaded = evaluateState(state.shadedK, false);
        const float damping = iteration < 8 ? 0.9f : iteration < 20 ? 0.5f : 0.25f;
        // 对牛顿温差先阻尼再限幅，非有限候选值不覆盖旧温度。
        const auto updated = [&](float temperature, const Evaluation& evaluation) {
            const float step = std::clamp(damping * evaluation.flux.residual / evaluation.slope, -newtonStepMaxK, newtonStepMaxK);
            const float next = temperature + step;
            return std::isfinite(next) ? std::clamp(next, minTemperatureK, maxTemperatureK) : temperature;
        };
        state.sunlitK = updated(state.sunlitK, sunlit);
        state.shadedK = updated(state.shadedK, shaded);
        iterations = iteration + 1;
        // 交换参数的不动点（w*、Yang kB⁻¹、可选 1/L）；收敛要求显热变化 ≤ 1 W m-2 与 1/L 稳定。
        bool exchangeConverged = true;
        if (!local) {
            const double sensible = weather.sunlit ? sunlit.flux.sensible : shaded.flux.sensible;
            if (std::isfinite(sensible)) {
                exchangeConverged = std::abs(sensible - sceneSensible) <= sensibleTolerance;
                sceneSensible += 0.5 * (sensible - sceneSensible);
                if (weather.stabilityCorrection) {
                    const auto bare = bareSoilResistance(weather, sceneSensible, inverseL);
                    const double density = double(moistAirDensity(weather));
                    const double airK = double(weather.airTemperatureC) + kelvinOffset;
                    const double desired = ue::inverseObukhov(sceneSensible, density, airK, bare.frictionVelocity, bare.height);
                    const double u = (std::max)(bare.frictionVelocity, ue::kUstarMin);
                    const double mismatch = std::abs(sceneSensible + density * ue::kCpAir * airK * u * u * u * inverseL /
                                                     (ue::kKarman * ue::kGravity));
                    const bool signConsistent = (inverseL >= 0.0 ? sceneSensible : -sceneSensible) <= 0.25 * sensibleTolerance ||
                        std::abs(inverseL * bare.height) <= 0.1;
                    const bool stabilityConverged =
                        std::abs(desired - inverseL) * bare.height <= 0.02 + 0.02 * std::abs(desired * bare.height) ||
                        (signConsistent && mismatch <= sensibleTolerance);
                    exchangeConverged = exchangeConverged && stabilityConverged;
                    if (!stabilityConverged) {
                        const double error = desired - inverseL;
                        stabilityRelax = previousStabilityError * error < 0.0 ? (std::max)(0.02, 0.5 * stabilityRelax)
                                                                              : (std::min)(0.5, 1.1 * stabilityRelax);
                        previousStabilityError = error;
                        inverseL += stabilityRelax * error;
                    }
                }
                resistance = resistanceNow();
            }
        }
        return iteration >= 2 && closed(sunlit.flux) && closed(shaded.flux) && exchangeConverged;
    };
    SoilFluxes sunlit{}, shaded{};
    const auto finalize = [&] {
        sunlit = evaluateState(state.sunlitK, true).flux;
        shaded = evaluateState(state.shadedK, false).flux;
    };
    const bool valid = physical_flow::runEnergyStep(shortwave,
        [&] { physical_flow::couple(50, iterate, finalize); },
        [&] {
            return std::isfinite(sunlit.residual) && std::isfinite(shaded.residual) &&
                commitSoilStorage(state, material, solar, weather.stepSeconds, column);
        });
    if (!valid) {
        return {prior, evaluateState(prior.sunlitK, true).flux, evaluateState(prior.shadedK, false).flux,
            iterations, false, true};
    }
    return {state, sunlit, shaded, iterations, closed(sunlit) && closed(shaded), false};
}

} // namespace histream::voxeleb
