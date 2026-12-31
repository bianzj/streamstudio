// 像元能量平衡接口：声明场景、光谱与强迫输入，以及过境温度之外的诊断和同化产品。

#pragma once

#include "../shared/imaging/assimilation.h"
#include "../shared/imaging/ground_albedo.h"
#include "../shared/imaging/physics/structured_canopy.h"
#include "../shared/imaging/physics/terrain_cones.h"
#include "../shared/imaging/urban_spec.h"

#include <array>
#include <cstddef>
#include <functional>
#include <map>
#include <string>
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
    // 2026-12-15：城市屋顶 / 墙面内置物理光谱（UrbanRoof / UrbanWall）的太阳加权宽带反照率（未手填反射率时用）。
    double urbanRoofAlbedo = 0.2, urbanWallAlbedo = 0.25;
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
    // 2026-12-12 像元 EB 的 GPU 版本：0 = CPU，1 = auto（场景够大时 GPU），2 = gpu（显式；不可用时回退 CPU 并写 warning）。
    // 同化开启时调用方传 0（观测算子须与 CPU 重解一致）。
    int energyBackend = 0;
    // 2026-12-20：逐像元土壤干端发射率（surface.soilEmissivity）；为空或 NaN 的像元用地类值，结果与以前逐位相同。
    const std::vector<float>* soilEmissivity = nullptr;
    // 2026-12-26：逐像元干土短波反照率（surface.soilAlbedo）的分档光谱表；为空或 level = -1 的像元用原光谱，结果与以前逐位相同。
    const GroundAlbedoTables* groundAlbedo = nullptr;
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
    long long gpuPixels = 0;         // 2026-12-12：在 GPU 上求解的像元（0 = 全部 CPU）
    std::string gpuDevice;           // GPU 名称（gpuPixels > 0 时）
    std::string gpuFallback;         // 非空：请求了 GPU 但改用 CPU 的原因
    std::string gpuValidation;       // 影子校验（STREAM_PIXELEB_VALIDATE）的摘要；空 = 没有校验
};

// Zero-based indices in the forcing raster, also consumed by the imaging operators.
constexpr size_t kPixelEbAirTemperatureBand = 0;  // 2026-12-08（规范 §1.20）：成像的过境太阳位置折射用 Ta、p
constexpr size_t kPixelEbPressureBand = 2;
constexpr size_t kPixelEbWindBand = 3;            // 2026-12-15：微波海面风速（未显式给出 waterWindMs 时）
constexpr size_t kPixelEbShortwaveBand = 4;
constexpr size_t kPixelEbLongwaveBand = 5;

struct PixelEbNodeConvergence {
    double time;
    size_t failedUnits;
    size_t totalUnits;
    stream_engine::EnergyConvergence status;
    bool exceededMaximum = false;  // 只有未收敛比例严格超过上限时为真；无有效输出也会警告，但不等于超限。
};

struct PixelEbProducts {
    std::vector<std::vector<float>> forcing, fluxes;
    std::vector<std::vector<float>> ecoFluxes;        // 2026-12-16：可选 5 波段 [ET, Ec, Es, GPP, NPP]（outputEcoFluxes=true 时填充）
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
