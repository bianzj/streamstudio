#pragma once

#include "../shared/imaging/assimilation.h"

#include <array>
#include <cstddef>
#include <map>
#include <vector>

namespace stream {

struct PixelEbForcing;
struct SolarBins;

// Input surface and spatial bounds shared by forcing preparation and the EB solve.
struct PixelEbScene {
    const ImageConfig& config;
    const ClassTable& classes;
    const Grid& grid;
    const std::vector<float>& type;
    const std::vector<float>& latitude;
    const std::vector<float>& longitude;
    int startRow, endRow, startColumn, endColumn;
};

struct PixelEbSpectra {
    const SolarBins& solar;
    const std::map<int, std::vector<float>>& leafReflectance;
    const std::map<int, std::vector<float>>& leafTransmittance;
    const std::map<int, std::vector<float>>& flatGround;
    const std::vector<std::vector<float>>& soil;
};

struct PixelEbInputs {
    const PixelEbScene& scene;
    const PixelEbForcing& forcing;
    const TerrainFields& terrain;
    const std::vector<float>& lai;
    const std::vector<float>& dem;
    const std::vector<float>& soilMoisture;
    PixelEbSpectra spectra;
    int dayOfYear;
};

struct PixelEbDiagnostics {
    long long solvedPixels = 0;
    long long convergedPixels = 0;
    long long stablePixels = 0;
    long long bracketPixels = 0;
    long long waterPixels = 0;
    long long failedPixels = 0;
    long long noForcingPixels = 0;
    long long clampedPixels = 0;
    long long iceMeltPixels = 0;
    long long iceCappedPixels = 0;
    double iceMeltSum = 0.0;
    bool iceInScene = false;
};

// Zero-based indices in the forcing raster, also consumed by the imaging operators.
constexpr size_t kPixelEbShortwaveBand = 4;
constexpr size_t kPixelEbLongwaveBand = 5;

struct PixelEbNodeConvergence {
    double time;
    size_t failedUnits;
    size_t totalUnits;
    stream_engine::EnergyConvergence status;
};

struct PixelEbProducts {
    std::vector<std::vector<float>> forcing, fluxes;
    std::vector<float> diffuseFraction;
    PixelEbDiagnostics diagnostics;
    std::vector<PixelEbNodeConvergence> convergenceNodes;
    stream_engine::EnergyConvergence convergenceStatus = stream_engine::EnergyConvergence::Passed;
    EbSolver solver;  // Re-solves at analysed controls when assimilation is enabled.
};

// components holds the EB background in Tss/Tsh/Tcs/Tch order. The inputs and their
// referenced data must outlive the optional assimilation solver returned in the products.
PixelEbProducts runPixelEb(const PixelEbInputs& inputs, std::array<std::vector<float>, 4>& components);

}  // namespace stream
