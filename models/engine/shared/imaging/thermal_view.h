// ==========================================================================
// 文件：thermal_view.h
// 功能：热红外观测几何与观测算子的声明，供正向成像（image.cpp）、同化（assimilation.cpp）
//       和反演（inversion.cpp）共用，保证三者使用完全相同的四组分权重
// 主要模块：
//   1. 太阳位置（solarPosition，NREL SPA）
//   2. 随含水量变化的土壤方向发射率（MoistureSoilEmissivity，Hapke 表干/湿两端混合）
//   3. 四组分有效发射率权重（thermalWeights / thermalWeightsT，后者可对 LAI、土壤发射率求导）
//   4. ThermalScene：单像元的热红外视角（几何、地形复合、发射率设置、反射天空）
//   5. 天空等效温度（skyTemperatureFromLongwave、swinbankLongwave）
//   6. thermalPixel：亮温与发射率归一化表面温度；thermalSceneWeights：线性形式的权重
//   7. 地形：局地相对方位角、TerrainFields、thermalSceneAt、setThermalMaterial
// 数据流：config + 类参数 → setThermalMaterial / thermalSceneAt 填 ThermalScene
//         → thermalPixel（成像、同化）或 thermalSceneWeights（反演）→ 亮温/表面温度/权重
// 约定：角度单位为度；温度 K；长波 W m-2；组分顺序 [土壤光照, 土壤阴影, 叶片光照, 叶片阴影]
//       方位角自北起顺时针；实现在 thermal_view.cpp，模板核按标量类型（double 或 Ad）实例化
// ==========================================================================

#pragma once
// Thermal observation geometry shared by forward imaging (image.cpp) and assimilation (assimilation.cpp).
// Both must see exactly the same component weights, otherwise an analysis of a simulated image would not
// reproduce the state that generated it. All kernels are templates on the scalar type (double or Ad).
#include "config.h"
#include "classes.h"
#include "physics/dual.h"
#include "physics/hapke.h"
#include "physics/radiosity.h"
#include "physics/soil_emissivity.h"
#include "physics/structured_canopy.h"
#include "physics/terrain_cones.h"

#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <vector>

namespace stream {

// 太阳位置：zenith/azimuth 为度，ok 表示计算有效。
struct Sun { double zenith = 0, azimuth = 0; bool ok = false; };

// NREL SPA solar position, degrees; azimuth clockwise from north.
// 2026-12-08 公式统一（规范 §1.20）：做大气折射，pressureHPa / temperatureC 取气象；缺省（RT 无气象）1013.25 hPa、15 °C；
// ΔT = spaDeltaT（Espenak–Meeus）；elevation 取 DEM（非有限时 0 m）。
Sun solarPosition(double unixSeconds, double latitude, double longitude, double elevation, double pressureHPa = 1013.25,
                  double temperatureC = 15.0);
// 2026-12-12（GPU 能量平衡前置核）：solarPosition 的“按时刻”部分——同一时刻（取整到秒、ΔT 同上）的地心量
// nu（视恒星时）、alpha（地心赤经）、delta（赤纬，度）、r（日地距离，AU）；站心部分在 GPU 上（pixel_solar.h pxsun_topocentric）。
struct SunGeocentric { double nu = 0, alpha = 0, delta = 0, r = 1; bool ok = false; };
SunGeocentric solarGeocentric(double unixSeconds);

// 模块：随含水量变化的土壤方向发射率（干端与饱和端两张 Hapke 表按含水量权重混合）。
// atT 为模板版本，可对含水量求导（同化用）。
// Directional soil emissivity at a water content. The Hapke albedo solve is
// anchored to the hemispherical emissivity, so one table is built at the dry
// class value and one at saturation and the two are blended by the same
// moisture weight that scales the level (second-order accurate over the
// <= 0.04 emissivity range between them).
struct MoistureSoilEmissivity {
    SoilEmissivityTable dry, wet;
    // 分别以干湿两端的半球发射率构建方向表。
    void build(double K, double dryEmissivity, double wetEmissivity)
    {
        dry.build(K, std::clamp(dryEmissivity, 1e-6, 1.0));
        wet.build(K, std::clamp(wetEmissivity, 1e-6, 1.0));
    }
    // 依据含水量权重混合两张表在观测方向的发射率。
    double at(double viewZenithDeg, double moisture) const
    {
        const double weight = soilWetWeight(moisture);
        if (!(weight > 0.0)) return dry.at(viewZenithDeg);
        return dry.at(viewZenithDeg) * (1.0 - weight) + wet.at(viewZenithDeg) * weight;
    }
    // 在混合干湿端方向值时保留含水量对发射率的导数。
    template <class T>
    T atT(double viewZenithDeg, const T& moisture) const
    {
        const T weight = soilWetWeightT(moisture);
        if (!(weight > 0.0)) return T(dry.at(viewZenithDeg));
        return dry.at(viewZenithDeg) * (T(1.0) - weight) + wet.at(viewZenithDeg) * weight;
    }
};

// 模块：四组分有效发射率权重 w_k（TiRT 比例 × 发射率 + hom3 多次散射）。
// Effective-emissivity weights of [soil sun, soil shade, leaf sun, leaf shade] for one view: TiRT standard
// four-component fractions times the component emissivity, plus the hom3 multiple-scattering contribution.
// The directional radiance of the pixel is sum_k w_k B(T_k); sum_k w_k is its effective emissivity.
std::array<double, 4> thermalWeights(const HomCanopy& nodes, double lai, double hotspot, double sunZenithDeg,
                                     double viewZenithDeg, double relativeAzimuthDeg, double leafEmissivity,
                                     double soilEmissivity);
// Differentiable with respect to LAI and the soil emissivity.
template <class T>
std::array<T, 4> thermalWeightsT(const HomCanopyT<T>& nodes, const T& lai, double hotspot, double sunZenithDeg,
                                 double viewZenithDeg, double relativeAzimuthDeg, double leafEmissivity,
                                 const T& soilEmissivity);

// 模块：ThermalScene——单像元、单视角的热红外场景参数。
// 字段单位：角度为度；skyTemperature 为 K。
// Thermal view of one pixel: geometry (flat, or the local frame of a single slope / DEM facet) and emissivity settings.
// 2026-12-06 精简：山包 / 山脊的子面元复合（ThermalTerrain::Hill / Ridge 及 slope、coverage、strike、endFraction）已去掉；
// 复合地形只有统计锥群（cones 指针）。
struct ThermalScene {
    double sza = 0, saa = 0;                 // horizontal solar geometry, degrees
    double vza = 0, vaa = 0;                 // view geometry, degrees
    double thermalSza = 0, thermalView = 0;  // local geometry (facet slope), = sza / min(vza, 89.9) otherwise
    // FIX(2026-11-21 S-2): sun-view relative azimuth in the local (slope-plane) frame of a single-slope / facet
    // pixel, degrees in [0, 180]; NaN = horizontal vaa - saa (flat pixels).
    double thermalRelative = std::numeric_limits<double>::quiet_NaN();
    double hotspot = 0.2, leafEmissivity = 0.975;  // 2026-12-08 参数统一（实际由地类值填入）
    double soilFixed = 0.955, soilWet = -1.0;  // dry class emissivity, saturated value (-1 = built-in gain)
    bool soil = true;                          // soil ground (moisture-dependent) or flat ground
    const MoistureSoilEmissivity* hapke = nullptr;
    // 2026-12-20：逐像元干端发射率（surface.soilEmissivity）/ 地类干端值。Hapke 表与含水量插值的结果都乘这个比例
    // （保留地类表的角度形状，幅度换成像元值）；1 = 用地类值（与以前逐位相同）。soilFixed 已是像元值。
    double soilScale = 1.0;
    bool reference = true;  // LST product normalises by the fixed class emissivity
    // Reflected sky (2026-11-20): equivalent blackbody temperature of the isotropic downwelling sky,
    // T_sky = (L↓/σ)^(1/4), K. The brightness temperature adds (1 − Σw)·B(T_sky, λ), Σw = directional effective
    // emissivity (Kirchhoff). NaN = no reflected sky (legacy). The LST product stays emitted radiance / ε.
    double skyTemperature = std::numeric_limits<double>::quiet_NaN();
    // 2026-12-06（TiRT 移植 T1）：非均质冠层（垄行 / 离散树冠）。两个指针都非空时，四组分权重改由
    // physics/structured_canopy 计算（需要绝对方位 saa、vaa）：平地走平面闭合；T3 起单一坡、DEM 面元
    // 在坡面局地坐标中计算（垄行走向也换到局地坐标）。否则按均质冠层。
    // 只有正向成像设置它们：同化与反演不设置，仍用均质冠层（这两个量不可自动微分）。
    // Rows / crowns: when both pointers are set the component weights come from physics/structured_canopy
    // (flat: plane closure; T3: single slope / facet in the local frame). Forward imaging only.
    const CanopyStructure* structure = nullptr;
    const CanopyNodes* structureNodes = nullptr;
    // 2026-12-06（T3）：单一坡 / DEM 面元像元的坡度与坡向（度），垄行、树冠在坡面局地坐标中计算用；平地为 NaN。
    double facetSlope = std::numeric_limits<double>::quiet_NaN();
    double facetAspect = std::numeric_limits<double>::quiet_NaN();
    // 2026-12-06（TiRT 移植 T3b）：统计锥复合地形（surface.terrain.mode = "cones"）。非空时四组分权重与光学反射率按
    // physics/terrain_cones（TiRT terrain_forest / optical_terrain_standard）计算：冠层取 structure（为空 = 均质），
    // 闭合按 standard，垄行半球间隙取 rowTable。只有正向成像设置它（double，不可自动微分）；同化与反演按平地。
    const ConeTerrain* cones = nullptr;
    const RowHemisphere* rowTable = nullptr;
};

// 模块：反射天空项的来源换算（宽带下行长波 → 等效黑体天空温度；RT 缺省的 Swinbank 估计）。
// Equivalent sky temperature of a broadband downwelling longwave flux [W m-2]; NaN when the flux is not positive.
double skyTemperatureFromLongwave(double longwave);
// 2026-12-09 方法选项（决定 #5）：反射天空项按观测方向的等效天空温度。isotropic（缺省）：与 skyTemperatureFromLongwave
// 逐位相同。angular：镜面方向（天顶角 = 观测天顶角 viewZenithDeg，水平面）的天空辐亮度 L(θ)（共用库 skyAngularRadiance，
// Unsworth & Monteith 1975，归一到 ∫L cosθ dΩ = L↓）换成等效温度 (π·L(θ)/σ)^¼。airTemperatureK 为屏蔽高度气温（≤ 0 / NaN = 未知，
// 用参考半球发射率 0.745）。只影响方向成像的反射天空项；能量平衡的 L↓ 不变。
double skyTemperatureForView(double longwave, double viewZenithDeg, stream::unified::SkyAngularModel model,
                             double airTemperatureK = -1.0);
// Clear-sky downwelling longwave from the air temperature (Swinbank 1963, L↓ = 5.31e-13 Ta^6 W m-2); the RT
// default when no L↓ is configured (the shaded component temperature stands in for the air temperature).
double swinbankLongwave(double airTemperatureK);

// 模块：单像元热红外观测算子（正向成像用 double，同化用 Ad 自动微分）。
// Top-of-canopy brightness temperature and surface temperature product for each wavelength. The forward imaging
// runs it with double; the assimilation runs it with Ad (derivatives with respect to the component temperatures,
// LAI and soil moisture). Returns false when the radiance is invalid or a weighted component is missing.
template <class T>
bool thermalPixel(const ThermalScene& scene, const std::array<T, 4>& temperatures, const T& lai, const T& moisture,
                  const std::vector<double>& wavelengths, std::vector<T>& brightness, std::vector<T>& surface);

// FIX(2026-11-21 S-1): the linear form of thermalPixel for one scene: effective weights `w` (radiance =
// sum_k w_k B(T_k)), the weights `fixed` with the fixed class soil emissivity (LST-product normaliser = sum fixed)
// and the directional reflectivity (reflected sky = reflectivity * B(T_sky)). Same geometry (flat / single slope /
// facet, local frame) as thermalPixel, so the LST / LSCT retrieval uses the imaging operator also with terrain.
bool thermalSceneWeights(const ThermalScene& scene, double lai, double moisture, std::array<double, 4>& w,
                         std::array<double, 4>& fixed, double& reflectivity);

// FIX(2026-11-21 S-2): relative azimuth (degrees, [0, 180]) between the sun and the view direction measured in the
// plane of a tilted facet whose local zenith angles are localSza / localVza (TiRT theory §5.2: global directions are
// transformed to the slope-local frame first). Uses the rotation invariance of the scattering angle:
// cos(dphi') = (s.v - cos(sza') cos(vza')) / (sin(sza') sin(vza')). Falls back to the horizontal value when either
// local direction is (near) the facet normal, where the azimuth is undefined and does not affect the kernels.
double localRelativeAzimuth(double szaDeg, double saaDeg, double vzaDeg, double vaaDeg, double localSzaDeg,
                            double localVzaDeg);

// 模块：地形字段与场景构造（单一坡与面元 facet 用 slope/aspect；不使用的模式为空指针）。
// 统计锥复合地形（cones）的参数按地类给（ConeTerrain），不在这里。
// Per-pixel terrain fields of the run (null / empty when the mode does not use them).
struct TerrainFields {
    TerrainRadiation mode = TerrainRadiation::None;
    const std::vector<float>* slope = nullptr;  // single slope / facet
    const std::vector<float>* aspect = nullptr;
};
// Geometry part of the thermal scene of one pixel and view; false when the facet faces away from the sensor.
bool thermalSceneAt(const TerrainFields& terrain, size_t pixel, double sza, double saa, double vza, double vaa,
                    ThermalScene& scene);
// Pass the pixel dry-end override explicitly (NaN for class/global fallback) in every observation operator.
void setThermalMaterial(ThermalScene& scene, const ImageConfig& config, const ClassParameters& entry,
                        const std::map<int, MoistureSoilEmissivity>& tables, int code,
                        double pixelDryEmissivity);

// 2026-12-06（T3）：垄行 / 树冠像元在地形上的光学方向反射率（scene 需设置 structure 与 structureNodes）。
// 单一坡 / 面元：坡面闭合（structuredSlopeReflectance，以水平面总辐照为参照）；平地：平面闭合。
// 观测方向在坡面之下时返回 NaN。2026-12-16 新增模板版本供同化（Ad，对 LAI 与 soilReflectance 链式求导）。
double structuredTerrainReflectance(const ThermalScene& scene, double lai, double leafReflectance, double leafTransmittance,
                                    double soilReflectance, double diffuseFraction, bool sunlit);
template <class T>
T structuredTerrainReflectanceT(const ThermalScene& scene, const T& lai, double leafReflectance, double leafTransmittance,
                                const T& soilReflectance, double diffuseFraction, bool sunlit);

// 2026-12-06（T3b）：统计锥复合地形像元（scene.cones 非空）的光学方向反射率（optical_terrain_standard，以水平面辐照为
// 参照）与四组分有效发射率权重（terrain_forest；太阳在地平线以下时光照并入阴影）。2026-12-16 新增模板版本供同化（Ad）。
double coneSceneReflectance(const ThermalScene& scene, double lai, double leafReflectance, double leafTransmittance,
                            double soilReflectance, double diffuseFraction, bool sunlit);
template <class T>
T coneSceneReflectanceT(const ThermalScene& scene, const T& lai, double leafReflectance, double leafTransmittance,
                        const T& soilReflectance, double diffuseFraction, bool sunlit);
std::array<double, 4> coneSceneWeights(const ThermalScene& scene, double lai, double soilEmissivity);

}  // namespace stream
