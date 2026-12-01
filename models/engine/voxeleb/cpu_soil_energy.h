#pragma once

#include <array>

namespace histream::voxeleb {

struct SoilWeather {
    float airTemperatureC;
    float vaporPressureHpa;
    float pressureHpa;
    float windMps;
    float referenceHeightM;
    float absorbedDirectShortwave;
    float absorbedDiffuseShortwave;
    float downwellingLongwave;
    float stepSeconds;
    bool sunlit;
};

struct SoilMaterial {
    int method;
    float longwaveEmissivity;
    float vaporResistance;
    float moistureFraction;
    float heatCapacity;
    float density;
    float conductivity;
    float deepTemperatureC;
};

struct SoilState {
    float sunlitK;
    float shadedK;
    std::array<float, 8> profileC;
};

struct SoilFluxes {
    float netRadiation;
    float sensible;
    float latent;
    float storage;
    float residual;
};

struct SoilNodeResult {
    SoilState state;
    SoilFluxes sunlit;
    SoilFluxes shaded;
    int iterations;
    bool converged;
    bool retainedPreviousState;
};

SoilState initialSoilState(float surfaceK, float deepC);
// A positive local resistance replaces the reference-height neutral wind profile.
SoilNodeResult solveSoilNode(const SoilWeather& weather, const SoilMaterial& material, const SoilState& previous,
                             float localResistance = 0.0f);

} // namespace histream::voxeleb
