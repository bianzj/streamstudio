// VoxelEB CPU 土壤热接口：约定气象、土壤材质、两侧通量和跨节点历史的单位与布局。

#pragma once

#include <array>

namespace facetphysics { struct SoilResponse; }

namespace histream::voxeleb {

// 2026-12-08 公式统一（规范 §1.17）：方法 2 土柱层数（与 GPU SOIL_COLUMN_LAYERS、stream::unified::soilColumnLayers 一致）。
inline constexpr int kCpuSoilColumnLayers = 17;

// CPU 土壤和冠层使用同一汽化潜热：正向 LE 与水量回扣必须可逆。
inline float latentHeatJkg(float temperatureC) { return (2.501f - 0.002361f * temperatureC) * 1.0e6f; }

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
    bool fullHistory{false}; // method 1: add the exponential tail beyond the explicit nodes
    // 负值禁用。内部单位为 kg m⁻² s⁻¹（每个单面），限制正蒸发而不限制凝露。
    float evaporationLimit{-1.0f}, transpirationLimit{-1.0f}, rootStress{1.0f};
    // 2026-12-15：叶片湿叶比例 fwet（soilWater.wetCanopy = deardorff；<= 0 为原干叶路径）与湿叶部分的供水上限
    //   （kg m⁻² s⁻¹，每单面，按该体元叶面积平均；<0 不限）。此时 transpirationLimit 只限干叶部分（根区供水）。
    //   与 GPU VoxelAir.wetFraction / wetLimit 同一含义。土壤积水不走这里：积水列 vaporResistance = 0、蒸发上限含积水。
    float wetFraction{-1.0f}, wetLimit{-1.0f};
};

// Match TLASTNUM and SOIL_MEMORY_MODES without pulling GPU headers into the CPU solver.
inline constexpr int kCpuSoilHistoryNodes = 8;
inline constexpr int kCpuSoilMemoryModes = 12;
struct SoilSurfaceHistory {
    std::array<float, kCpuSoilHistoryNodes> recentC{}; // newest first
    std::array<float, kCpuSoilMemoryModes> modes{};  // weighted temperature changes, K
};

struct SoilState {
    float sunlitK;
    float shadedK;
    std::array<float, kCpuSoilColumnLayers> profileC;
    std::array<SoilSurfaceHistory, 2> history{}; // sunlit, shaded
    float previousSunlit{-1.0f}; // fraction; negative before the first committed method-1 node
};

// Prepare a candidate history once before the coupled EB sweeps. Method 1:
// G = slope * (surfaceC + offsetC[side]); method 2: G = column.flux(surfaceC).
// Only publish the candidate if commitSoilStorage succeeds at final temperatures.
struct SoilStorageResponse {
    double slope{};
    std::array<double, 2> offsetC{}; // sunlit, shaded
};
SoilStorageResponse prepareSoilStorage(SoilState& candidate, const SoilMaterial& material,
                                       float solar, float stepSeconds, facetphysics::SoilResponse& column);
bool commitSoilStorage(SoilState& candidate, const SoilMaterial& material, float solar,
                       float stepSeconds, const facetphysics::SoilResponse& column);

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

SoilState initialSoilState(float surfaceK, float deepC,
                           const std::array<float, kCpuSoilColumnLayers>* initialProfileC);
// A positive local resistance replaces the reference-height wind profile.
SoilNodeResult solveSoilNode(const SoilWeather& weather, const SoilMaterial& material, const SoilState& previous,
                             float localResistance = 0.0f);

} // namespace histream::voxeleb
