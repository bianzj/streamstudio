#pragma once

#include "../shared/imaging/assimilation.h"
#include "../shared/imaging/physics/structured_canopy.h"
#include "../shared/imaging/physics/terrain_cones.h"
#include "../shared/imaging/urban_spec.h"

#include <array>
#include <cstddef>
#include <functional>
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
    // 2026-12-06（TiRT 移植 T2）：各地类的冠层结构与垄行半球间隙查找表（image.cpp 已按场景降级过）。
    // 为空或地类为均质冠层时按 hom3 求解，结果与以前逐位相同；只用于平地、正向求解（同化仍按均质冠层）。
    const std::array<CanopyStructure, 256>* structures = nullptr;
    const std::map<int, RowHemisphere>* rowTables = nullptr;
    // 2026-12-06（TiRT 移植 T5）：城市地类（image.cpp 已降级过）。urbanBuilding 给出像元的建筑参数（地类值或逐像元栅格），
    // urbanExchange 给出缓存的墙面-街道视角因子；为空时用地类值、逐像元计算。城市像元走 8 组分城市能量平衡。
    const std::array<const UrbanSpec*, 256>* urbanSpecs = nullptr;
    std::function<UrbanBuilding(size_t pixel, int code)> urbanBuilding;
    std::function<UrbanExchange(size_t pixel, int code, const UrbanBuilding& building)> urbanExchange;
    // 2026-12-06（TiRT 移植 T3b）：统计锥复合地形（surface.terrain.mode = "cones"）。非空且地类有锥时，该像元的短波 /
    // 长波按 13 个面元群（平地 + 12 个锥面方位）合成（pixeleb/cone_energy.h，TiRT terrain_energy）；只用一类锥
    // （image.cpp 已选好并标注）。为空时与以前逐位相同。
    const std::array<const ConeShape*, 256>* coneShapes = nullptr;
    // 2026-12-08：逐像元植被参数（为空时全部按地类参数，结果与以前逐位相同）。leafKeys[像元] 为叶片光谱的键
    // （spectra.leafReflectance 的键：地类码或 256 起的变体），-1 表示按地类码；vcmax、canopyHeight 中 NaN 的像元按地类。
    const std::vector<int>* leafKeys = nullptr;
    const std::vector<float>* vcmax = nullptr;
    const std::vector<float>* canopyHeight = nullptr;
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
    long long structuredPixels = 0;  // 过境时刻按垄行 / 树冠求解的像元（T2）
    long long urbanPixels = 0;       // 过境时刻按城市能量平衡求解的像元（T5）
    long long jointSolverPixels = 0; // 任一时次用过联合求解后备的像元（T6）
    long long jointSolverNodes = 0;  // 用过联合求解后备的像元时次（T6）
    long long conePixels = 0;        // 过境时刻按统计锥复合地形求解的像元（T3b）
};

// Zero-based indices in the forcing raster, also consumed by the imaging operators.
constexpr size_t kPixelEbAirTemperatureBand = 0;  // 2026-12-08（规范 §1.20）：成像的过境太阳位置折射用 Ta、p
constexpr size_t kPixelEbPressureBand = 2;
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
    std::vector<std::vector<float>> urbanComponents;  // T5: 8 bands (urban_scene.h order), empty without urban classes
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
