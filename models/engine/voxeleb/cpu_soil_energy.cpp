#include "cpu_soil_energy.h"

#include "../shared/physics/energyphysics.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace histream::voxeleb {
namespace {

constexpr float kelvinOffset = 273.15f;
constexpr float sigma = 5.67e-8f;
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

struct ColumnResult {
    SoilProfile profile;
    float flux;
};

// VoxelEB method 2 uses eight nodes and a surface half-cell on a fixed 1 m grid.
ColumnResult advanceColumn(const SoilProfile& prior, const SoilMaterial& material, float surfaceC,
                           float lowerBoundaryC, float stepSeconds)
{
    constexpr SoilProfile depth{0.0f, 0.02f, 0.04f, 0.10f, 0.20f, 0.40f, 0.60f, 1.0f};
    const float capacity = (std::max)(material.heatCapacity * material.density, 1.0f);
    const float timestep = (std::max)(stepSeconds, 1.0f);
    const float conductivity = material.conductivity;
    SoilProfile multiplier{}, rhs{}, profile{};
    rhs.front() = surfaceC;
    rhs.back() = lowerBoundaryC;
    for (std::size_t k = 1; k + 1 < depth.size(); ++k) {
        const float upper = conductivity / (depth[k] - depth[k - 1]);
        const float lower = conductivity / (depth[k + 1] - depth[k]);
        const float storage = capacity * 0.5f * (depth[k + 1] - depth[k - 1]) / timestep;
        const float denominator = storage + upper + lower - upper * multiplier[k - 1];
        multiplier[k] = lower / denominator;
        rhs[k] = (storage * prior[k] + upper * rhs[k - 1]) / denominator;
    }
    profile.back() = rhs.back();
    for (std::size_t k = depth.size() - 1; k > 0; --k)
        profile[k - 1] = multiplier[k - 1] * profile[k] + rhs[k - 1];
    const float thickness = depth[1] - depth[0];
    const float surfaceStorage = capacity * 0.5f * thickness * (profile[0] - prior[0]) / timestep;
    return {profile, surfaceStorage + conductivity * (profile[0] - profile[1]) / thickness};
}

float bareSoilResistance(const SoilWeather& weather)
{
    constexpr float roughness = 0.01f;
    constexpr float vonKarman = 0.4f;
    const float reference = (std::max)(weather.referenceHeightM, 2.0f);
    const float logProfile = std::log((reference - roughness) / roughness);
    const float friction = (std::max)(0.001f, vonKarman * (std::max)(weather.windMps, 0.05f) / logProfile);
    const float resistance = logProfile / (vonKarman * friction);
    return std::isfinite(resistance) && resistance >= 1.0f ? resistance : 50.0f;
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
    const auto exchange = facetphysics::groundExchange(resistance, excess, false);
    const float airDensity = moistAirDensity(weather);
    const float airHeatCapacity = airDensity * heatCapacityAir;
    const float scaledTemperature = temperature / 100.0f;
    const float emitted = scaledTemperature * scaledTemperature * scaledTemperature * scaledTemperature * material.longwaveEmissivity * 5.6704f;
    const float net = shortwave + weather.downwellingLongwave * material.longwaveEmissivity - emitted;
    const float sensible = airHeatCapacity * excess / exchange.resistance;

    float latent = 0.0f, latentSlope = 0.0f;
    if (material.moistureFraction >= 0.03f) {
        const float kelvinDenominator = 237.3f + temperatureC;
        const float saturation = 6.107f * std::pow(10.0f, 7.5f * temperatureC / kelvinDenominator);
        const float saturationSlope = saturation * 2.3026f * 7.5f * 237.3f / (kelvinDenominator * kelvinDenominator);
        const float pressureToHumidity = 18.0f / 28.96f / weather.pressureHpa;
        const float vaporization = (2.501f - 0.002361f * temperatureC) * 1.0e6f;
        const float scale = airDensity * vaporization * pressureToHumidity /
            (std::max)(exchange.resistance + material.vaporResistance, 1.0f);
        latent = scale * (saturation - weather.vaporPressureHpa);
        latentSlope = scale * saturationSlope;
    }

    const bool proportional = material.method == 0;
    const float storage = proportional ? soilRadiationFraction * net :
        advanceColumn(prior, material, temperatureC, material.deepTemperatureC, weather.stepSeconds).flux;
    const float radiativeScale = proportional ? 1.0f - soilRadiationFraction : 1.0f;
    const float slope = radiativeScale * 4.0f * material.longwaveEmissivity * sigma * temperature * temperature * temperature +
        airHeatCapacity * (1.0f / exchange.resistance + exchange.extraSlope) + latentSlope + storageSlope;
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
    for (std::size_t k = 0; k < state.profileC.size(); ++k) {
        const float fraction = static_cast<float>(k) / static_cast<float>(state.profileC.size() - 1);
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
    const float resistance = localResistance > 0.0f ? localResistance : bareSoilResistance(weather);
    const float storageSlope = material.method == 0 ? 0.0f : advanceColumn({}, material, 1.0f, 0.0f, weather.stepSeconds).flux;
    const auto evaluateState = [&](float temperature, bool sunlit) {
        const float shortwave = weather.absorbedDiffuseShortwave + (sunlit && weather.sunlit ? weather.absorbedDirectShortwave : 0.0f);
        return evaluate(temperature, shortwave, resistance, storageSlope, previous.profileC, weather, material);
    };

    int iterations = 0;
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
        if (iteration >= 2 && closed(sunlit.flux) && closed(shaded.flux)) break;
    }

    const auto sunlit = evaluateState(state.sunlitK, true).flux;
    const auto shaded = evaluateState(state.shadedK, false).flux;
    bool valid = std::isfinite(sunlit.residual) && std::isfinite(shaded.residual);
    if (material.method == 2 && valid) {
        const float actualSurface = weather.sunlit ? state.sunlitK : state.shadedK;
        state.profileC = advanceColumn(previous.profileC, material, actualSurface - kelvinOffset,
            material.deepTemperatureC, weather.stepSeconds).profile;
        valid = std::all_of(state.profileC.begin(), state.profileC.end(), [](float value) { return std::isfinite(value); });
    }
    if (!valid) {
        return {prior, evaluateState(prior.sunlitK, true).flux, evaluateState(prior.shadedK, false).flux,
            iterations, false, true};
    }
    return {state, sunlit, shaded, iterations, closed(sunlit) && closed(shaded), false};
}

} // namespace histream::voxeleb
