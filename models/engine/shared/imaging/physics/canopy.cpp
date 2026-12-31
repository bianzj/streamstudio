// ==========================================================================
// 文件：canopy.cpp
// 功能：均匀冠层的标准闭合：四组分（光照/阴影土壤与叶片）可见面积比例、一次散射系数
//       与冠层顶方向反射率（一次散射 + hom3 多次散射）
// 主要模块：
//   1. leafCorrelation：双尺度热点的叶片尺度相关（row_closure.leaf_correlation）
//   2. twoLayerSunlitLeaf：可见光照叶片比例的两层近似（hotspot.two_layer_sunlit_leaf，c = 0）
//   3. gauss64 / volumeScattering：高斯积分节点与单叶倾角的体散射函数（rt_transfer.volscatt）
//   4. canopyFractionsT / canopyFractions：四组分比例（模板，可对 LAI 自动微分）
//   5. sphericalCoefficients：球面叶片分布的一次散射系数 ks、ko、sob、sof
//   6. canopyReflectanceT / canopyReflectance：冠层方向反射率（BRF/HDRF）
// 数据流：app/image.cpp 与 energy.cpp 取四组分比例；光学成像取 canopyReflectance；
//         多次散射部分由 radiosity.h 的 hom3 节点辐射度提供
// 约定：角度均为度；方位差取 [0, 180]；叶倾角分布为球面（G = 0.5）；
//       模板版本可同时用 double 与 Ad（dual.h），分支与限幅按数值走，导数取当前分支
// 来源：对应 TiRT 的 canopy_closure、hotspot、row_closure、vnir（见 docs/stream-porting.md 模块对照）
// 实现：2026-12-12 起在单源核 shared/shader/stream/pixel_canopy.h（本文件只做 double / Ad 分派）
// ==========================================================================

#include "canopy.h"
#include "constants.h"
#include "pixel_kernels.h"
#include "radiosity.h"

#include <limits>
#include <type_traits>

namespace stream {

// 2026-12-12（像元引擎完整 GPU 版本）：实现在单源核 shared/shader/stream/pixel_canopy.h（px_canopyFractions、
// px_sphericalCoefficients、px_canopyReflectance；GPU 成像核用同一份源码），这里按标量类型选 double（pxd）或 Ad（pxad）实例化。
// 原实现（leafCorrelation、twoLayerSunlitLeaf、gauss64、volumeScattering 与三个模板）已删除；tests/stream/pixel_kernel_check
// 按删除前记录的指纹核对 double 与 Ad（值与 8 个导数）逐位不变。

// 模块：四组分（光照土壤、阴影土壤、光照叶片、阴影叶片）在观测方向上的可见面积比例。
// 输入：lai、hotspot、太阳/观测天顶角与相对方位（度）；输出四个比例，总和为 1（有叶时）。
// 说明：lai <= 0 时全部为光照土壤。对 LAI 可微（T = Ad）。
template <class T>
FourFractionsT<T> canopyFractionsT(const T& lai, double hotspot, double sunZenith, double viewZenith,
                                   double relativeAzimuth)
{
    FourFractionsT<T> result;
    if constexpr (std::is_same_v<T, double>) {
        const pxd::PxFour f = pxd::px_canopyFractions(lai, hotspot, sunZenith, viewZenith, relativeAzimuth);
        result = {f.soilSun, f.soilShade, f.leafSun, f.leafShade};
    } else {
        const pxad::PxFour f = pxad::px_canopyFractions(lai, hotspot, sunZenith, viewZenith, relativeAzimuth);
        result = {f.soilSun, f.soilShade, f.leafSun, f.leafShade};
    }
    return result;
}

// 以双精度调用冠层可见比例核，保持与自动微分入口相同的组分顺序。
FourFractions canopyFractions(double lai, double hotspot, double sunZenith, double viewZenith, double relativeAzimuth)
{
    return canopyFractionsT<double>(lai, hotspot, sunZenith, viewZenith, relativeAzimuth);
}

// 模块：球面叶倾角分布的一次散射系数（TiRT vnir.spherical_coefficients）：ks、ko 为太阳/观测方向消光系数，sob、sof 为
// 后向/前向散射系数（64 点 Gauss-Legendre 对体散射函数积分）。
SphericalCoefficients sphericalCoefficients(double sunZenith, double viewZenith, double relativeAzimuth)
{
    const pxd::PxSpherical c = pxd::px_sphericalCoefficients(sunZenith, viewZenith, relativeAzimuth);
    SphericalCoefficients result;
    result.ks = c.ks;
    result.ko = c.ko;
    result.sob = c.sob;
    result.sof = c.sof;
    return result;
}

// 模块：冠层顶方向反射率（BRF；全漫射时即 HDRF），一次散射 + hom3 多次散射。对 LAI 与 soilReflectance 可微。
template <class T>
T canopyReflectanceT(const T& lai, double hotspot, double sunZenith, double sunAzimuth, double viewZenith,
                     double viewAzimuth, double leafReflectance, double leafTransmittance, const T& soilReflectance,
                     double diffuseFraction, bool sunlit)
{
    if constexpr (std::is_same_v<T, double>)
        return pxd::px_canopyReflectance(lai, hotspot, sunZenith, sunAzimuth, viewZenith, viewAzimuth, leafReflectance, leafTransmittance,
                                         soilReflectance, diffuseFraction, sunlit);
    else
        return pxad::px_canopyReflectance(lai, hotspot, sunZenith, sunAzimuth, viewZenith, viewAzimuth, leafReflectance, leafTransmittance,
                                          soilReflectance, diffuseFraction, sunlit);
}

// 用双精度求平地均匀冠层的方向反射率。
double canopyReflectance(double lai, double hotspot, double sunZenith, double sunAzimuth, double viewZenith,
                         double viewAzimuth, double leafReflectance, double leafTransmittance,
                         double soilReflectance, double diffuseFraction, bool sunlit)
{
    return canopyReflectanceT<double>(lai, hotspot, sunZenith, sunAzimuth, viewZenith, viewAzimuth, leafReflectance,
                                      leafTransmittance, soilReflectance, diffuseFraction, sunlit);
}

// 模块：坡面均质冠层方向反射率（与正向成像 pxd::px_opticalPrepareSlope / px_opticalBand 同一单源核）。
// 背向传感器（!facing）返回 NaN；对 LAI 与 soilReflectance 可微（pxad::）。
template <class T>
T canopySlopeReflectanceT(const T& lai, double hotspot, double sunZenith, double sunAzimuth, double viewZenith,
                          double viewAzimuth, double slopeDeg, double aspectDeg, double leafReflectance,
                          double leafTransmittance, const T& soilReflectance, double diffuseFraction, bool sunlit)
{
    if constexpr (std::is_same_v<T, double>) {
        const pxd::PxOpticalPre pre = pxd::px_opticalPrepareSlope(
            lai, hotspot, sunZenith, sunAzimuth, viewZenith, viewAzimuth, slopeDeg, aspectDeg, diffuseFraction, sunlit);
        if (!pre.facing) return std::numeric_limits<double>::quiet_NaN();
        return pxd::px_opticalBand(pre, leafReflectance, leafTransmittance, soilReflectance);
    } else {
        const pxad::PxOpticalPre pre = pxad::px_opticalPrepareSlope(
            lai, hotspot, sunZenith, sunAzimuth, viewZenith, viewAzimuth, slopeDeg, aspectDeg, diffuseFraction, sunlit);
        if (!pre.facing) return Ad(std::numeric_limits<double>::quiet_NaN());
        return pxad::px_opticalBand(pre, leafReflectance, leafTransmittance, soilReflectance);
    }
}

// 将坡度与坡向交给共用双精度冠层反射核。
double canopySlopeReflectance(double lai, double hotspot, double sunZenith, double sunAzimuth, double viewZenith,
                              double viewAzimuth, double slopeDeg, double aspectDeg, double leafReflectance,
                              double leafTransmittance, double soilReflectance, double diffuseFraction, bool sunlit)
{
    return canopySlopeReflectanceT<double>(lai, hotspot, sunZenith, sunAzimuth, viewZenith, viewAzimuth, slopeDeg,
                                           aspectDeg, leafReflectance, leafTransmittance, soilReflectance,
                                           diffuseFraction, sunlit);
}

// 显式实例化：把自动微分版本编译进本文件，使 header 中只有声明时其他文件也能链接。
template FourFractionsT<Ad> canopyFractionsT<Ad>(const Ad&, double, double, double, double);
template Ad canopyReflectanceT<Ad>(const Ad&, double, double, double, double, double, double, double, const Ad&,
                                   double, bool);
template Ad canopySlopeReflectanceT<Ad>(const Ad&, double, double, double, double, double, double, double, double,
                                        double, const Ad&, double, bool);

}  // namespace stream
