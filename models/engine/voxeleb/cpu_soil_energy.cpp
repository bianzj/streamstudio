#include "cpu_soil_energy.h"

#include "../shared/physics/physical_constants.h"
#include "../shared/physics/unified_exchange.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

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
using SoilProfile = decltype(SoilState::profileC);

const std::vector<double>& columnLayers()
{
    static const std::vector<double> layers = ue::soilColumnLayers();
    return layers;
}

double layerThickness(std::size_t k)
{
    const auto& layers = columnLayers();
    return k < layers.size() ? layers[k] : layers.back();
}

struct ColumnResult {
    SoilProfile profile;
    float flux;
};

// 方法 2 土柱：单元中心后向 Euler，上边界为地表温度（到首单元中心半层），下边界零通量。G = k/(½Δz₀)·(Ts − T₀_new)。
ColumnResult advanceColumn(const SoilProfile& prior, const SoilMaterial& material, float surfaceC, float stepSeconds)
{
    const double capacity = (std::max)(double(material.heatCapacity) * double(material.density), 1.0);
    const double timestep = (std::max)(double(stepSeconds), 1.0);
    const double conductivity = (std::max)(double(material.conductivity), 1.0e-6);
    constexpr std::size_t n = SoilProfile{}.size();
    std::array<double, n> p{}, q{};
    const double top = conductivity / (0.5 * layerThickness(0));
    for (std::size_t i = 0; i < n; ++i) {
        const double up = i == 0 ? top : conductivity / (0.5 * (layerThickness(i - 1) + layerThickness(i)));
        const double down = i + 1 < n ? conductivity / (0.5 * (layerThickness(i) + layerThickness(i + 1))) : 0.0;
        const double storage = capacity * layerThickness(i) / timestep;
        double diagonal = storage + up + down;
        double rhs = storage * prior[i] + (i == 0 ? up * surfaceC : 0.0);
        // 2026-12-09 方法选项（决定 #7）：fixedTemperature 时最深单元经半层距离连到固定底温（GPU Soilheatflux 同式）。
        if (material.fixedBottom && i + 1 == n) {
            const double bottom = conductivity / (0.5 * layerThickness(i));
            diagonal += bottom;
            rhs += bottom * double(material.deepTemperatureC);
        }
        if (i > 0) {
            diagonal -= up * p[i - 1];
            rhs += up * q[i - 1];
        }
        p[i] = down / diagonal;
        q[i] = rhs / diagonal;
    }
    SoilProfile profile{};
    double next = q[n - 1];
    profile[n - 1] = static_cast<float>(next);
    for (std::size_t i = n - 1; i-- > 0;) {
        next = p[i] * next + q[i];
        profile[i] = static_cast<float>(next);
    }
    return {profile, static_cast<float>(top * (surfaceC - double(profile[0])))};
}

// 裸土整体阻抗（s m-1）：sensible 为地表显热（W m-2，Yang kB⁻¹ 与 w*），inverseL 为 1/L（中性 0）。
struct BareExchange { float resistance; double frictionVelocity, height; };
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

Evaluation evaluate(float temperature, float shortwave, float resistance, float storageSlope,
                    const SoilProfile& prior, const SoilWeather& weather, const SoilMaterial& material)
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
    const float vaporization = (2.501f - 0.002361f * temperatureC) * 1.0e6f;
    const float vapourResistance = static_cast<float>(ue::vapourResistance(
        double(resistance), double(material.vaporResistance), double(weather.vaporPressureHpa), double(saturation)));
    const float scale = airDensity * vaporization * pressureToHumidity / (std::max)(vapourResistance, 1.0f);
    const float latent = scale * (saturation - weather.vaporPressureHpa);
    const float latentSlope = (std::max)(0.0f, scale * saturationSlope);

    const bool proportional = material.method == 0;
    const float storage = proportional ? soilRadiationFraction * net :
        advanceColumn(prior, material, temperatureC, weather.stepSeconds).flux;
    const float radiativeScale = proportional ? 1.0f - soilRadiationFraction : 1.0f;
    const float slope = radiativeScale * 4.0f * material.longwaveEmissivity * sigma * temperature * temperature * temperature +
        airHeatCapacity / resistance + latentSlope + storageSlope;
    return {{net, sensible, latent, storage, net - (sensible + latent + storage)}, (std::max)(slope, 1.0f)};
}

bool closed(const SoilFluxes& flux)
{
    return std::isfinite(flux.residual) && std::abs(flux.residual) <= closureTolerance;
}

} // namespace

SoilState initialSoilState(float surfaceK, float deepC)
{
    SoilState state{surfaceK, surfaceK, {}};
    const float surfaceC = surfaceK - kelvinOffset;
    double top = 0.0;
    for (std::size_t k = 0; k < state.profileC.size(); ++k) {
        const double thickness = layerThickness(k);
        const float fraction = static_cast<float>(std::clamp((top + 0.5 * thickness) / ue::kColumnDepth, 0.0, 1.0));
        top += thickness;
        state.profileC[k] = surfaceC + fraction * (deepC - surfaceC);
    }
    return state;
}

SoilNodeResult solveSoilNode(const SoilWeather& weather, const SoilMaterial& material, const SoilState& previous,
                             float localResistance)
{
    if ((material.method != 0 && material.method != 2) || !std::isfinite(weather.pressureHpa) ||
        !(weather.pressureHpa > 0.0f && weather.stepSeconds > 0.0f)) {
        throw std::invalid_argument("CPU soil energy requires a positive pressure and time step and soil method 0 or 2");
    }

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
    const auto resistanceNow = [&]() {
        return local ? localResistance : bareSoilResistance(weather, sceneSensible, inverseL).resistance;
    };
    float resistance = resistanceNow();
    const float storageSlope = material.method == 0 ? 0.0f : advanceColumn({}, material, 1.0f, weather.stepSeconds).flux;
    const auto evaluateState = [&](float temperature, bool sunlit) {
        const float shortwave = weather.absorbedDiffuseShortwave + (sunlit && weather.sunlit ? weather.absorbedDirectShortwave : 0.0f);
        return evaluate(temperature, shortwave, resistance, storageSlope, previous.profileC, weather, material);
    };

    int iterations = 0;
    // 2026-12-08 收敛控制（与 GPU command.cpp、STREAM 同一思路，不改物理公式）：1/L 判据可在显热空间满足——
    // |H + ρcpTa u*³(1/L)/(κg)| ≤ ΔH（ΔH = 1 W m-2，即本函数的显热容差），且 1/L 与 H 不矛盾（H·(1/L) ≤ ΔH/4 的噪声，
    // 或近中性 |ζ| ≤ 0.1）；1/L 自适应欠松弛（误差变号时系数减半、下限 0.02，同号 ×1.1、上限 0.5）。
    constexpr double sensibleTolerance = 1.0;
    double stabilityRelax = 0.5, previousStabilityError = 0.0;
    for (int iteration = 0; iteration < 50; ++iteration) {
        const auto sunlit = evaluateState(state.sunlitK, true);
        const auto shaded = evaluateState(state.shadedK, false);
        const float damping = iteration < 8 ? 0.9f : iteration < 20 ? 0.5f : 0.25f;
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
        if (iteration >= 2 && closed(sunlit.flux) && closed(shaded.flux) && exchangeConverged) break;
    }

    const auto sunlit = evaluateState(state.sunlitK, true).flux;
    const auto shaded = evaluateState(state.shadedK, false).flux;
    bool valid = std::isfinite(sunlit.residual) && std::isfinite(shaded.residual);
    if (material.method == 2 && valid) {
        const float actualSurface = weather.sunlit ? state.sunlitK : state.shadedK;
        state.profileC = advanceColumn(previous.profileC, material, actualSurface - kelvinOffset, weather.stepSeconds).profile;
        valid = std::all_of(state.profileC.begin(), state.profileC.end(), [](float value) { return std::isfinite(value); });
    }
    if (!valid) {
        return {prior, evaluateState(prior.sunlitK, true).flux, evaluateState(prior.shadedK, false).flux,
            iterations, false, true};
    }
    return {state, sunlit, shaded, iterations, closed(sunlit) && closed(shaded), false};
}

} // namespace histream::voxeleb
