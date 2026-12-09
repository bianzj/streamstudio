#pragma once

#include <array>

namespace histream::voxeleb {

// 2026-12-08 公式统一（规范 §1.17）：方法 2 土柱层数（与 GPU SOIL_COLUMN_LAYERS、stream::unified::soilColumnLayers 一致）。
inline constexpr int kCpuSoilColumnLayers = 17;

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
    // 2026-12-08 公式统一（规范 §1.1、§1.4、§1.23）：MOST 稳定度修正（场景 = 本平坦土壤）与裸土 kB⁻¹ 显式覆盖（>0）。
    bool stabilityCorrection{false};
    float heatRoughnessKb{0.0f};
};

// vaporResistance：土壤表面阻抗 rss（调用方按 Sellers 或常数给出）；heatCapacity·density、conductivity：
// 调用方按 Johansen 或材质常数给出（2026-12-08 公式统一 §1.14、§1.16）。
struct SoilMaterial {
    int method;
    float longwaveEmissivity;
    float vaporResistance;
    float moistureFraction;
    float heatCapacity;
    float density;
    float conductivity;
    float deepTemperatureC;
    // 2026-12-09 方法选项（决定 #7）：soilBottomBoundary = fixedTemperature 时方法 2 土柱底部（3 m）固定为 deepTemperatureC
    // （材质 Tsoil）；缺省 false = 零通量。
    bool fixedBottom{false};
};

struct SoilState {
    float sunlitK;
    float shadedK;
    std::array<float, kCpuSoilColumnLayers> profileC;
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
// A positive local resistance replaces the reference-height wind profile.
SoilNodeResult solveSoilNode(const SoilWeather& weather, const SoilMaterial& material, const SoilState& previous,
                             float localResistance = 0.0f);

} // namespace histream::voxeleb
