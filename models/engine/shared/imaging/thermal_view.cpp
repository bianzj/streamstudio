// ==========================================================================
// 文件：thermal_view.cpp
// 功能：热红外观测算子的实现（声明见 thermal_view.h）。正向成像、同化和 LST/LSCT 反演共用，
//       保证三者使用相同的四组分权重与反射天空项
// 主要模块：
//   1. solarPosition：NREL SPA 太阳位置（2026-12-08 起含大气折射，ΔT 用 Espenak–Meeus）
//   2. thermalWeightsT：四组分有效发射率权重（TiRT 比例 × 发射率 + hom3 多次散射），
//      夜间（太阳在地平线以下）把光照组分并入阴影组分
//   3. thermalSceneAt / setThermalMaterial：按地形模式与地类构造 ThermalScene 的几何与材料部分
//   4. localRelativeAzimuth：斜坡面局地坐标系下的太阳—观测相对方位角
//   5. localViewOf：像元的局地视角（平地：水平几何；单坡/面元：坡面局地几何）
//   6. thermalPixel：合成亮温与发射率归一化表面温度（double 与 Ad 两种标量）
//   7. thermalSceneWeights：同一算子的线性形式（面积平均权重），供反演使用
//   8. 天空温度换算：skyTemperatureFromLongwave、swinbankLongwave；显式模板实例化
// 数据流：config/类参数 → ThermalScene → 权重 w_k → 辐亮度 Σ w_k B(T_k) + (1 − Σw) B(T_sky)
//         → 逆 Planck 得亮温；表面温度（LST 产品）为发射辐亮度 / 有效发射率，不含反射天空
// 约定：角度为度；温度 K；组分顺序 [土壤光照, 土壤阴影, 叶片光照, 叶片阴影]；
//       方位角自北起顺时针；Σw 为方向有效发射率，1 − Σw 为方向—半球反射率（Kirchhoff）
// ==========================================================================

#include "thermal_view.h"
#include "../io/utc.h"
#include "physics/brightness.h"
#include "physics/canopy.h"
#include "physics/constants.h"
#include "physics/spa.h"
#include "../physics/unified_exchange.h"  // 2026-12-08 公式统一（规范 §1.11）

#include <cmath>

namespace stream {

// 模块：太阳位置。输入 Unix 秒（取整到秒）、纬度/经度（度）、海拔（m，非有限时取 0）、气压（hPa）与气温（°C）；
// 输出天顶角与方位角（度，方位自北起顺时针）；SPA 计算失败时 ok=false。
// 2026-12-08 公式统一（规范 §1.20）：做大气折射（原 pressure = 0 不折射），p、T 取气象（调用方传入；无气象或非有限时
// 1013.25 hPa、15 °C）；ΔT 用 Espenak–Meeus（spaDeltaT，与 FacetEB / VoxelEB 同一定义；原固定 69 s）；海拔取 DEM。
Sun solarPosition(double unixSeconds, double latitude, double longitude, double elevation, double pressureHPa,
                  double temperatureC)
{
    const UtcTime time = utcFromSeconds(std::round(unixSeconds));
    spa_data sun{};
    sun.year = time.year; sun.month = time.month; sun.day = time.day;
    sun.hour = time.hour; sun.minute = time.minute; sun.second = static_cast<int>(std::lround(time.second)) % 60;
    sun.timezone = 0;
    sun.delta_t = spaDeltaT(time.year, time.month);
    sun.latitude = latitude; sun.longitude = longitude;
    sun.elevation = std::isfinite(elevation) ? elevation : 0;
    // SPA 的有效范围：气压 0–5000 mbar、气温 −273–6000 °C；越界 / 非有限时取标准大气（健壮优先，不让单位问题中止）。
    sun.pressure = std::isfinite(pressureHPa) && pressureHPa > 0.0 && pressureHPa <= 5000.0 ? pressureHPa : kSpaStandardPressure;
    sun.temperature = std::isfinite(temperatureC) && temperatureC > -90.0 && temperatureC < 70.0 ? temperatureC : kSpaStandardTemperature;
    sun.atmos_refract = kSpaAtmosphericRefraction;
    sun.function = SPA_ZA;
    Sun result;
    if (SPACalc{}.spa_calculate(&sun) != 0) return result;
    result.zenith = sun.zenith;
    result.azimuth = sun.azimuth;
    result.ok = true;
    return result;
}

// 模块：四组分有效发射率权重 w = [土壤光照, 土壤阴影, 叶片光照, 叶片阴影]（模板：double 或 Ad）。
// 有叶（lai > 0）时 = 四组分比例 × 发射率 + hom3 热红外多次散射贡献，无叶时只有土壤两项；
// 各项下限 0；Σw 为方向有效发射率。可对 LAI 与土壤发射率求导（同化用）。
template <class T>
std::array<T, 4> thermalWeightsT(const HomCanopyT<T>& nodes, const T& lai, double hotspot, double sunZenithDeg,
                                 double viewZenithDeg, double relativeAzimuthDeg, double leafEmissivity,
                                 const T& soilEmissivity)
{
    const FourFractionsT<T> parts = canopyFractionsT<T>(lai, hotspot, sunZenithDeg, viewZenithDeg, std::abs(relativeAzimuthDeg));
    std::array<T, 4> w;
    if (lai > 0.0) {
        const ThermalScatterT<T> scatter = homThermalScatter<T>(nodes, T(leafEmissivity), soilEmissivity, viewZenithDeg, sunZenithDeg);
        w = {ad::max(0.0, parts.soilSun * soilEmissivity + scatter.soilSun),
             ad::max(0.0, parts.soilShade * soilEmissivity + scatter.soilShade),
             ad::max(0.0, parts.leafSun * leafEmissivity + scatter.leafSun),
             ad::max(0.0, parts.leafShade * leafEmissivity + scatter.leafShade)};
    } else {
        w = {ad::max(0.0, parts.soilSun * soilEmissivity), ad::max(0.0, parts.soilShade * soilEmissivity), T(0.0), T(0.0)};
    }
    // 步骤：太阳在（局地）地平线以下时无光照组分，把光照权重并入对应阴影组分，Σw 不变。
    // 2026-11-20: with the sun at or below the (local) horizon nothing is sunlit. The canopy kernels clamp the
    // zenith to 89.999°, which left ~15 % "sunlit leaf" weight at night; merge the sunlit shares into the shaded
    // components as the optical path does (canopy.cpp). Σw (the effective emissivity) is unchanged.
    if (!(sunZenithDeg < 90.0)) {
        w[1] = w[1] + w[0];
        w[3] = w[3] + w[2];
        w[0] = T(0.0);
        w[2] = T(0.0);
    }
    return w;
}

std::array<double, 4> thermalWeights(const HomCanopy& nodes, double lai, double hotspot, double sunZenithDeg,
                                     double viewZenithDeg, double relativeAzimuthDeg, double leafEmissivity,
                                     double soilEmissivity)
{
    return thermalWeightsT<double>(nodes, lai, hotspot, sunZenithDeg, viewZenithDeg, relativeAzimuthDeg,
                                   leafEmissivity, soilEmissivity);
}

// 模块：构造 ThermalScene 的几何部分。flat：局地几何 = 水平几何（视天顶角上限 89.9°）；
// single/facet：按坡度/坡向求局地太阳与观测天顶角及局地相对方位角。
// 统计锥复合地形（cones）不改这里的几何（水平几何），锥群由调用方设 scene.cones。
// 返回 false 表示面元背向传感器（cos 观测角 ≤ 0），该像元不可见。
bool thermalSceneAt(const TerrainFields& terrain, size_t pixel, double sza, double saa, double vza, double vaa,
                    ThermalScene& scene)
{
    scene.sza = sza;
    scene.saa = saa;
    scene.vza = vza;
    scene.vaa = vaa;
    scene.thermalView = std::min(vza, 89.9);
    scene.thermalSza = sza;
    // Single slope and the DEM facet field both give one plane per pixel (2026-11-20: single slope used to be
    // imaged with the horizontal geometry although its shortwave forcing was tilted).
    if ((terrain.mode == TerrainRadiation::Facet || terrain.mode == TerrainRadiation::Single) &&
        terrain.slope && !terrain.slope->empty() && terrain.aspect && !terrain.aspect->empty()) {   // 坡度与坡向都要有（缺坡向时按水平面处理，不解引用空指针）
        const double beta = (*terrain.slope)[pixel] * kPi / 180.0;
        const double aspect = (*terrain.aspect)[pixel] * kPi / 180.0;
        const double vzaRad = vza * kPi / 180.0, vaaRad = vaa * kPi / 180.0;
        const double cosView = std::cos(beta) * std::cos(vzaRad) + std::sin(beta) * std::sin(vzaRad) * std::cos(vaaRad - aspect);
        if (cosView <= 0.0) return false;
        scene.thermalView = std::acos(std::clamp(cosView, -1.0, 1.0)) * 180.0 / kPi;
        const double szaRad = sza * kPi / 180.0, saaRad = saa * kPi / 180.0;
        const double cosSun = std::cos(beta) * std::cos(szaRad) + std::sin(beta) * std::sin(szaRad) * std::cos(saaRad - aspect);
        scene.thermalSza = std::acos(std::clamp(cosSun, -1.0, 1.0)) * 180.0 / kPi;
        // FIX(2026-11-21 S-2): the hotspot / sunlit-fraction kernels also need the azimuth difference in the slope
        // plane, not the horizontal vaa - saa (only the zenith angles used to be transformed).
        scene.thermalRelative = localRelativeAzimuth(sza, saa, vza, vaa, scene.thermalSza, scene.thermalView);
        scene.facetSlope = (*terrain.slope)[pixel];
        scene.facetAspect = (*terrain.aspect)[pixel];
    }
    return true;
}

// 模块：构造 ThermalScene 的材料部分：热点参数、叶片发射率 = 1 − reflTir − transTir（限幅 0.01–1）、
// 土壤干端发射率（限幅 0.01–1）、饱和端值、是否土壤地面、Hapke 表（仅土壤且配置启用时）、
// LST 归一化约定。叶片发射率取地类值而非 EB 宽带的 leafEmissivity（见 README）。
void setThermalMaterial(ThermalScene& scene, const ImageConfig& config, const ClassParameters& entry,
                        const std::map<int, MoistureSoilEmissivity>& tables, int code)
{
    scene.hotspot = entry.canopy.hotspot;
    scene.leafEmissivity = std::clamp(1.0 - entry.leaf.reflTir - entry.leaf.transTir, 0.01, 1.0);
    // Dry (class) value: the retrieval convention normalises by it; the radiance uses the water-content value.
    scene.soilFixed = std::clamp(static_cast<double>(entry.ground.emissivity), 0.01, 1.0);
    scene.soilWet = config.soilEmissivityWet;
    scene.soil = entry.groundKind == GroundKind::Soil;
    const auto table = tables.find(code);
    scene.hapke = config.hapkeSoilEmissivity && scene.soil && table != tables.end() ? &table->second : nullptr;
    scene.reference = config.referenceSurfaceTemperature;
}

// 模块：斜坡面局地相对方位角（度，0–180）。利用散射角的旋转不变性
// cos(dphi') = (s·v − cos(sza')cos(vza')) / (sin(sza')sin(vza'))；任一局地方向接近面元法线时
// 方位角无定义，退回水平的 vaa − saa（对核函数无影响）。
double localRelativeAzimuth(double szaDeg, double saaDeg, double vzaDeg, double vaaDeg, double localSzaDeg,
                            double localVzaDeg)
{
    // FIX(2026-11-21 S-2): azimuth difference in the facet plane from the rotation-invariant scattering angle.
    const double d = kPi / 180.0;
    const double horizontal = std::fmod(vaaDeg - saaDeg, 360.0);
    const double dot = std::cos(szaDeg * d) * std::cos(vzaDeg * d) +
                       std::sin(szaDeg * d) * std::sin(vzaDeg * d) * std::cos((vaaDeg - saaDeg) * d);
    const double denominator = std::sin(localSzaDeg * d) * std::sin(localVzaDeg * d);
    if (!(std::abs(denominator) > 1e-9)) return horizontal;
    const double cosine = (dot - std::cos(localSzaDeg * d) * std::cos(localVzaDeg * d)) / denominator;
    return std::acos(std::clamp(cosine, -1.0, 1.0)) / d;
}

// 匿名命名空间：局地视角与结构化冠层权重的内部工具。
namespace {

// 模块：像元的局地视角 localViewOf（thermalPixel、thermalSceneWeights 与 structuredTerrainReflectance 共用，保证三者一致）。
// 平地：水平几何；单坡 / 面元：坡面局地的太阳、观测天顶角与相对方位角，另带坡度与坡向（度，平地为 0、0）
// 供垄行 / 树冠在坡面局地坐标中计算。2026-12-06 精简：原来的 forEachThermalView 还枚举山包（12 个锥面方位）
// 与山脊（两翼 + 端面）的子面元并按投影面积合成，这两种复合地形去掉后每个像元只有一个视角。
// FIX(2026-11-21 S-1/S-2): one view per pixel, shared by the radiance synthesis and its linear weights; the facet
// azimuth is local (S-2).
struct LocalView {
    double sza = 0.0, view = 0.0, relative = 0.0;  // local sun zenith, view zenith, relative azimuth (degrees)
    double facetSlope = 0.0, facetAspect = 0.0;    // degrees; 0, 0 on flat pixels
};
LocalView localViewOf(const ThermalScene& scene)
{
    const double horizontal = std::fmod(scene.vaa - scene.saa, 360.0);
    const bool tilted = std::isfinite(scene.facetSlope) && std::isfinite(scene.facetAspect);
    return {scene.thermalSza, scene.thermalView, std::isfinite(scene.thermalRelative) ? scene.thermalRelative : horizontal,
            tilted ? scene.facetSlope : 0.0, tilted ? scene.facetAspect : 0.0};
}

// 模块：非均质冠层（垄行 / 树冠）是否用于本像元：结构与节点都已给出且有叶。
// 2026-12-06（T3）：地形像元也走结构化计算（坡面局地坐标），不再限于平地。
bool structuredScene(const ThermalScene& scene, double lai)
{
    return scene.structure && scene.structureNodes && lai > 0.0 && scene.structure->structured();
}

// 模块：非均质冠层的四组分权重（TiRT canopy_closure.thermal_weights，standard 级别）。
// 与 thermalWeightsT 相同的后处理：各项下限 0；太阳在地平线以下时光照权重并入阴影组分。
// facetSlope > 0 的像元（单坡、面元）在坡面局地坐标中计算（run._slope_result）；
// 平地用 T1 的平面闭合（保持 T1 结果逐位不变）。
std::array<double, 4> structuredSceneWeights(const ThermalScene& scene, double lai, double soilEmissivity,
                                             double facetSlope = 0.0, double facetAspect = 0.0)
{
    if (facetSlope > 0.0)
        return structuredSlopeThermalWeights(*scene.structure, *scene.structureNodes, lai, scene.hotspot, scene.leafEmissivity,
                                             soilEmissivity, soilEmissivity, scene.vza, scene.vaa, scene.sza, scene.saa,
                                             facetSlope, facetAspect);
    std::array<double, 4> w = structuredThermalWeights(*scene.structure, *scene.structureNodes, lai, scene.hotspot,
                                                       scene.leafEmissivity, soilEmissivity, soilEmissivity,
                                                       scene.thermalView, scene.vaa, scene.sza, scene.saa);
    for (double& value : w) value = std::max(0.0, value);
    if (!(scene.sza < 90.0)) {
        w[1] += w[0];
        w[3] += w[2];
        w[0] = w[2] = 0.0;
    }
    return w;
}

}  // namespace

// 模块：单像元热红外观测算子。输入四组分温度（K）、LAI、土壤含水量、波长（μm）；
// 输出各波长的亮温（含反射天空项）与发射率归一化表面温度（不含反射天空）。
// 返回 false：辐亮度非正，或权重大于 0 的组分温度缺失。
template <class T>
bool thermalPixel(const ThermalScene& scene, const std::array<T, 4>& temperatures, const T& lai, const T& moisture,
                  const std::vector<double>& wavelengths, std::vector<T>& brightness, std::vector<T>& surface)
{
    const size_t bands = wavelengths.size();
    brightness.assign(bands, T(std::nan("")));
    surface.assign(bands, T(std::nan("")));
    // 步骤 1：预先计算各波段的各向同性天空辐亮度，并准备土壤发射率、权重计算的局部函数。
    // Isotropic sky radiance per band for the reflected term (0 when no sky temperature is set).
    std::vector<double> sky(bands, 0.0);
    if (std::isfinite(scene.skyTemperature) && scene.skyTemperature > 0.0)
        for (size_t b = 0; b < bands; ++b) sky[b] = planck(scene.skyTemperature, wavelengths[b]);
    // FIX(2026-11-21 S-2): the relative azimuth is local for slope / facet pixels, horizontal otherwise (localViewOf).
    const HomCanopyT<T> nodes(lai);
    const T soilMoist = scene.soil ? soilEmissivityAtMoistureT<T>(scene.soilFixed, scene.soilWet, moisture) : T(scene.soilFixed);
    const auto soilAt = [&](double view) -> T {
        if (!scene.hapke) return soilMoist;
        return scene.hapke->atT(view, moisture);
    };
    const bool structured = structuredScene(scene, ad::value(lai));
    const auto weightsAt = [&](double localSza, double localView, double relative, std::array<T, 4>& w,
                               std::array<T, 4>& wf, double facetSlope, double facetAspect) {
        if (scene.cones) {
            // 统计锥复合地形（T3b）：权重按 terrain_cones，不带导数（同化不走这条路径）。
            const auto set = [&](double soil, std::array<T, 4>& out) {
                const auto values = coneSceneWeights(scene, ad::value(lai), soil);
                for (int k = 0; k < 4; ++k) out[k] = T(values[k]);
            };
            set(ad::value(soilAt(localView)), w);
            if (scene.reference) set(scene.soilFixed, wf);
            else wf = w;
            return;
        }
        if (structured) {
            // 垄行 / 树冠：权重按结构计算（坡面在局地坐标中），不带导数（同化不走这条路径）。
            const auto set = [&](double soil, std::array<T, 4>& out) {
                const auto values = structuredSceneWeights(scene, ad::value(lai), soil, facetSlope, facetAspect);
                for (int k = 0; k < 4; ++k) out[k] = T(values[k]);
            };
            set(ad::value(soilAt(localView)), w);
            if (scene.reference) set(scene.soilFixed, wf);
            else wf = w;
            return;
        }
        w = thermalWeightsT<T>(nodes, lai, scene.hotspot, localSza, localView, relative, scene.leafEmissivity, soilAt(localView));
        if (scene.reference)
            wf = thermalWeightsT<T>(nodes, lai, scene.hotspot, localSza, localView, relative, scene.leafEmissivity, T(scene.soilFixed));
        else wf = w;
    };
    // Radiance (per wavelength) and effective emissivity of one set of weights; false if a weighted component is missing.
    // `reflectivity` = 1 − Σw of the physical weights (directional-hemispherical reflectance, Kirchhoff).
    const auto accumulate = [&](const std::array<T, 4>& w, const std::array<T, 4>& wf, std::vector<T>& radiance, T& effective,
                                T& reflectivity) {
        radiance.assign(bands, T(0.0));
        effective = T(0.0);
        T emissivity(0.0);
        for (int k = 0; k < 4; ++k) {
            if (!ad::isfinite(temperatures[k])) {
                if (w[k] > 0.0 || wf[k] > 0.0) return false;
                continue;
            }
            if (w[k] > 0.0)
                for (size_t b = 0; b < bands; ++b) radiance[b] += w[k] * planckT<T>(temperatures[k], wavelengths[b]);
            if (wf[k] > 0.0) effective += wf[k];
            emissivity += w[k];
        }
        reflectivity = ad::clamp(T(1.0) - emissivity, 0.0, 1.0);
        return true;
    };

    // 步骤 2：每个像元一个视角（平地 / 单坡 / 面元；统计锥复合地形在 weightsAt 里按 terrain_cones 给权重）：
    //         直接合成辐亮度。亮温 = 逆 Planck(发射 + 反射天空)，表面温度 = 逆 Planck(发射 / 有效发射率)，
    //         有效发射率按 LST 约定下限取 1e-6。
    std::array<T, 4> w, wf;
    const LocalView local = localViewOf(scene);
    weightsAt(local.sza, local.view, local.relative, w, wf, local.facetSlope, local.facetAspect);
    std::vector<T> radiance;
    T effective, reflectivity;
    if (!accumulate(w, wf, radiance, effective, reflectivity)) return false;
    effective = ad::clamp(effective, 1e-6, 1.0);
    for (size_t b = 0; b < bands; ++b) {
        if (!(radiance[b] > 0.0)) return false;
        // Brightness: surface-leaving radiance = emitted + reflected sky; LST product: emitted / ε (unchanged).
        brightness[b] = inversePlanckT<T>(radiance[b] + reflectivity * sky[b], wavelengths[b]);
        surface[b] = inversePlanckT<T>(radiance[b] / effective, wavelengths[b]);
    }
    return true;
}

// 作用：宽带下行长波 L↓ (W m-2) → 等效黑体天空温度 (L↓/σ)^(1/4) (K)；L↓ 非正或非有限时返回 NaN。
// 2026-12-08 公式统一（规范 §1.11）：调用共用库 ue::skyTemperature（库回退值 0 在这里转成 NaN，调用方按“无天空项”处理）。
// 说明：宽带折算会略高估大气窗区天空辐亮度（见 README“热红外观测算子”）。
double skyTemperatureFromLongwave(double longwave)
{
    return std::isfinite(longwave) && longwave > 0.0 ? stream::unified::skyTemperature(longwave) : std::nan("");
}

double skyTemperatureForView(double longwave, double viewZenithDeg, stream::unified::SkyAngularModel model, double airTemperatureK)
{
    namespace ue = stream::unified;
    if (model != ue::SkyAngularModel::angular || !std::isfinite(viewZenithDeg)) return skyTemperatureFromLongwave(longwave);
    if (!(std::isfinite(longwave) && longwave > 0.0)) return std::nan("");
    const double cosTheta = std::cos(viewZenithDeg * ue::kPi / 180.0);
    const double radiance = ue::skyAngularRadiance(longwave, cosTheta, model,
                                                   std::isfinite(airTemperatureK) && airTemperatureK > 0.0 ? airTemperatureK : -1.0);
    return skyTemperatureFromLongwave(ue::kPi * radiance);
}

// 模块：thermalPixel 的线性形式。输出四组分权重 w、固定地类土壤发射率下的权重 fixed
// （Σfixed 为 LST 产品归一化因子）和方向反射率 reflectivity（反射天空 = reflectivity × B(T_sky)）。
bool thermalSceneWeights(const ThermalScene& scene, double lai, double moisture, std::array<double, 4>& w,
                         std::array<double, 4>& fixed, double& reflectivity)
{
    // FIX(2026-11-21 S-1): the weights of thermalPixel in the same local view, so that
    // sum_k w_k B(T_k) + reflectivity B_sky reproduces the brightness radiance of thermalPixel and sum_k fixed_k its
    // LST normaliser (for finite component temperatures).
    const HomCanopy nodes(lai);
    const double soilMoist = scene.soil ? soilEmissivityAtMoisture(scene.soilFixed, scene.soilWet, moisture) : scene.soilFixed;
    const bool structured = structuredScene(scene, lai);
    const LocalView local = localViewOf(scene);
    const double soil = scene.hapke ? scene.hapke->at(local.view, moisture) : soilMoist;
    w = scene.cones ? coneSceneWeights(scene, lai, soil)
        : structured ? structuredSceneWeights(scene, lai, soil, local.facetSlope, local.facetAspect)
        : thermalWeights(nodes, lai, scene.hotspot, local.sza, local.view, local.relative, scene.leafEmissivity, soil);
    fixed = !scene.reference ? w
        : scene.cones ? coneSceneWeights(scene, lai, scene.soilFixed)
        : structured ? structuredSceneWeights(scene, lai, scene.soilFixed, local.facetSlope, local.facetAspect)
        : thermalWeights(nodes, lai, scene.hotspot, local.sza, local.view, local.relative, scene.leafEmissivity, scene.soilFixed);
    double emissivity = 0.0;
    for (int k = 0; k < 4; ++k) emissivity += w[k];
    reflectivity = std::clamp(1.0 - emissivity, 0.0, 1.0);
    return true;
}
// 作用：Swinbank 晴空下行长波 5.31e-13 · Ta^6 (W m-2)；Ta ≤ 150 K 或非有限时返回 NaN。
// 2026-12-08 公式统一（规范 §1.11）：保留为 RT 模式“没有水汽压”时的回退，经共用库 ue::swinbankLongwave。
double swinbankLongwave(double airTemperatureK)
{
    return std::isfinite(airTemperatureK) && airTemperatureK > 150.0 ? stream::unified::swinbankLongwave(airTemperatureK) : std::nan("");
}

// 2026-12-06（T3）：垄行 / 树冠在地形上的光学方向反射率。坡面（单坡、面元）按 structuredSlopeReflectance
// （局地几何，直射按 cos i / cos θs、天空按 (1 + cos β)/2 投影到水平面辐照），平地按平面闭合。
// 观测方向在坡面之下（背向传感器）时返回 NaN。
double structuredTerrainReflectance(const ThermalScene& scene, double lai, double leafReflectance, double leafTransmittance,
                                    double soilReflectance, double diffuseFraction, bool sunlit)
{
    if (!scene.structure || !scene.structureNodes) return std::nan("");
    const double view = std::min(scene.vza, 89.9);
    const LocalView local = localViewOf(scene);
    const double value = local.facetSlope > 0.0
        ? structuredSlopeReflectance(*scene.structure, *scene.structureNodes, lai, scene.hotspot, leafReflectance,
                                     leafTransmittance, soilReflectance, scene.vza, scene.vaa, scene.sza, scene.saa,
                                     local.facetSlope, local.facetAspect, diffuseFraction, sunlit)
        : structuredReflectance(*scene.structure, *scene.structureNodes, lai, scene.hotspot, leafReflectance,
                                leafTransmittance, soilReflectance, view, scene.vaa, scene.sza, scene.saa,
                                diffuseFraction, sunlit);
    return std::isfinite(value) ? value : std::nan("");
}
// 2026-12-06（T3b）：统计锥复合地形。冠层按 scene.structure（为空 = 均质），standard 闭合；锥面上的 LAI 与树冠密度乘 cos β（terrain_cones 内部处理）。
namespace {
ConeCanopy coneCanopyOf(const ThermalScene& scene, double lai)
{
    ConeCanopy canopy;
    if (scene.structure) canopy.structure = *scene.structure;
    canopy.lai = std::max(lai, 0.0);
    canopy.hotspot = scene.hotspot;
    canopy.rowTable = canopy.structure.kind == CanopyKind::Row ? scene.rowTable : nullptr;
    return canopy;
}
}  // namespace

double coneSceneReflectance(const ThermalScene& scene, double lai, double leafReflectance, double leafTransmittance,
                            double soilReflectance, double diffuseFraction, bool sunlit)
{
    if (!scene.cones || !scene.cones->valid()) return std::nan("");
    const bool lit = sunlit && scene.sza < 90.0;
    return coneReflectance(*scene.cones, coneCanopyOf(scene, lai), leafReflectance, leafTransmittance, soilReflectance,
                           std::min(scene.vza, 89.9), scene.vaa, std::min(scene.sza, 89.0), scene.saa,
                           lit ? diffuseFraction : 1.0, lit);
}

std::array<double, 4> coneSceneWeights(const ThermalScene& scene, double lai, double soilEmissivity)
{
    std::array<double, 4> w{0.0, 0.0, 0.0, 0.0};
    if (!scene.cones || !scene.cones->valid()) return w;
    w = coneThermalWeights(*scene.cones, coneCanopyOf(scene, lai), scene.leafEmissivity, soilEmissivity,
                           std::min(scene.vza, 89.9), scene.vaa, std::min(scene.sza, 89.0), scene.saa);
    for (double& value : w) value = std::isfinite(value) ? std::max(0.0, value) : 0.0;
    if (!(scene.sza < 90.0)) {
        w[1] += w[0];
        w[3] += w[2];
        w[0] = w[2] = 0.0;
    }
    return w;
}

// 显式实例化：double（成像、反演）与 Ad（同化自动微分）。
template std::array<double, 4> thermalWeightsT<double>(const HomCanopyT<double>&, const double&, double, double, double,
                                                       double, double, const double&);
template std::array<Ad, 4> thermalWeightsT<Ad>(const HomCanopyT<Ad>&, const Ad&, double, double, double, double, double,
                                               const Ad&);
template bool thermalPixel<double>(const ThermalScene&, const std::array<double, 4>&, const double&, const double&,
                                   const std::vector<double>&, std::vector<double>&, std::vector<double>&);
template bool thermalPixel<Ad>(const ThermalScene&, const std::array<Ad, 4>&, const Ad&, const Ad&,
                               const std::vector<double>&, std::vector<Ad>&, std::vector<Ad>&);

}  // namespace stream
