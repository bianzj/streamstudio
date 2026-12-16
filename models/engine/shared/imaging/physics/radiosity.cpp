// ==========================================================================
// 文件：radiosity.cpp
// 功能：hom3 均匀冠层“节点辐射度”的实现（土壤 + 两层等厚冠层的 5 状态线性系统），
//       给出短波/长波的全阶多次散射吸收、热红外有效发射率的多次散射项、方向多次散射反射。
// 主要模块（2026-12-12 起实现都在单源核 shared/shader/stream/pixel_canopy.h，本文件只做 HomCanopyT ↔ PxHom 换算与
// double / Ad 分派；GPU 核用同一份源码）：
//   1. HomCanopyT 构造与 split（px_homBuild / px_homSplit）
//   2. homAbsorbed（px_homAbsorbed）、homThermalScatter、homBeamMultiple / homSkyMultiple、homLongwave（px_homLongwave）
//   3. 文件末尾对 T = double 与 T = Ad（前向自动微分）做显式实例化
// 数据流：canopy.cpp / shortwave.cpp / energy.cpp / app 成像代码构造 HomCanopyT，再调用本文件接口；
//       T = double 为正向模型，T = Ad（physics/dual.h）同时携带对 LAI、反照率、发射率、温度的导数（同化用）。
// 约定：节点 0 = 土壤（容量 1）；节点 1 = 下层冠层、节点 2 = 上层冠层（容量各 4 tau，tau = G·LAI/2）；
//       状态 0..2 为各节点的“向上/出射”辐亮度状态，状态 3、4 为节点 1、2 的“向下”半部分（down[]）；
//       arrive 的两个通道：2*n 为从下方到达节点 n，2*n+1 为从上方到达节点 n（由 buildScatter 的用法推得）。
//       叶片投影系数 kG = 0.5；天顶角单位为度；辐亮度与通量按 π 换算（Lambertian）。
// ==========================================================================

#include "radiosity.h"
#include "constants.h"
#include "pixel_kernels.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>

namespace stream {
namespace {

// 单源核换算：pixel_kernels.h pixelHom（HomCanopyT ↔ PxHom）。
template <class T>
auto toKernel(const HomCanopyT<T>& nodes) { return pixelHom(nodes); }

}  // namespace

// 作用：E3(x) = 0.5·[e^-x (1 - x) + x² E1(x)]；x <= 0 时返回 E3(0) = 0.5（单源核 px_e3）。
double exponentialIntegral3(double x) { return pxd::px_e3(x); }

// 作用：由 LAI 构造三节点（土壤 + 两层冠层）的几何量（容量、交换因子、逃逸概率、到达矩阵、辐亮度系数）。
// 2026-12-12：实现在单源核 pixel_canopy.h（px_homBuild），这里拷贝到 HomCanopyT 的字段。
template <class T>
HomCanopyT<T>::HomCanopyT(const T& lai)
{
    soil[0] = true;
    soil[1] = soil[2] = false;
    down[0] = -1;
    down[1] = 3;
    down[2] = 4;
    const auto h = [&] {
        if constexpr (std::is_same_v<T, double>) return pxd::px_homBuild(lai);
        else return pxad::px_homBuild(lai);
    }();
    for (int i = 0; i < kHomNodes; ++i) {
        capacity[i] = h.capacity[i];
        escape[i] = h.escape[i];
        for (int j = 0; j < kHomNodes; ++j) factors[i][j] = h.factors[i][j];
    }
    for (int s = 0; s < kHomStates; ++s) {
        radiance[s] = h.radiance[s];
        for (int a = 0; a < 2 * kHomNodes; ++a) arrive[s][a] = h.arrive[s][a];
    }
}

// 作用：垂直光束（或沿视线方向）自上而下到达各节点的份额（px_homSplit）：out[0] 为到达土壤的缝隙率，
//       out[1]、out[2] 为被下层 / 上层冠层截获的份额。
template <class T>
void HomCanopyT<T>::split(double zenithDeg, T out[kHomNodes]) const
{
    if constexpr (std::is_same_v<T, double>) pxd::px_homSplit(toKernel(*this), zenithDeg, out);
    else pxad::px_homSplit(toKernel(*this), zenithDeg, out);
}

// 作用：单组到达（arrivals，可加各状态发射源 sources）的全阶短波吸收：first 未散射吸收、total 散射场吸收
// （全阶 = first + total，W m-2 地面）。实现在单源核 pixel_canopy.h（px_homAbsorbed）。
template <class T>
void homAbsorbed(const HomCanopyT<T>& nodes, const SameAs<T>& soilAlbedo, const SameAs<T>& leafRho,
                 const SameAs<T>& leafTau, const T arrivals[2 * kHomNodes], const T* sources,
                 T first[kHomNodes], T total[kHomNodes])
{
    T noSources[kHomStates]{};
    const T* used = sources ? sources : noSources;
    if constexpr (std::is_same_v<T, double>)
        pxd::px_homAbsorbed(toKernel(nodes), soilAlbedo, leafRho, leafTau, arrivals, used, sources != nullptr, first, total);
    else
        pxad::px_homAbsorbed(toKernel(nodes), soilAlbedo, leafRho, leafTau, arrivals, used, sources != nullptr, first, total);
}

// 作用：热红外各组分在观测方向上的“多次散射有效发射率”增量（px_homThermalScatter）。
template <class T>
ThermalScatterT<T> homThermalScatter(const HomCanopyT<T>& nodes, const SameAs<T>& leafEmissivity,
                                     const SameAs<T>& soilEmissivity, double viewZenithDeg, double sunZenithDeg)
{
    const auto f = [&] {
        if constexpr (std::is_same_v<T, double>) return pxd::px_homThermalScatter(toKernel(nodes), leafEmissivity, soilEmissivity, viewZenithDeg, sunZenithDeg);
        else return pxad::px_homThermalScatter(toKernel(nodes), leafEmissivity, soilEmissivity, viewZenithDeg, sunZenithDeg);
    }();
    ThermalScatterT<T> result;
    result.soilSun = f.soilSun;
    result.soilShade = f.soilShade;
    result.leafSun = f.leafSun;
    result.leafShade = f.leafShade;
    return result;
}

// 作用：太阳光束的二阶及以上多次散射，沿视线方向的冠层 / 土壤贡献（px_homBeamMultiple）。
template <class T>
DirectionalMultipleT<T> homBeamMultiple(const HomCanopyT<T>& nodes, const SameAs<T>& soilAlbedo, double leafRho,
                                        double leafTau, double sunZenithDeg, double viewZenithDeg)
{
    const auto m = [&] {
        if constexpr (std::is_same_v<T, double>) return pxd::px_homBeamMultiple(toKernel(nodes), soilAlbedo, leafRho, leafTau, sunZenithDeg, viewZenithDeg);
        else return pxad::px_homBeamMultiple(toKernel(nodes), soilAlbedo, leafRho, leafTau, sunZenithDeg, viewZenithDeg);
    }();
    DirectionalMultipleT<T> result;
    result.canopy = m.canopy;
    result.soil = m.soil;
    return result;
}

// 作用：单位各向同性天空辐照的全阶多次散射，沿视线方向的冠层 / 土壤贡献（px_homSkyMultiple）。
template <class T>
DirectionalMultipleT<T> homSkyMultiple(const HomCanopyT<T>& nodes, const SameAs<T>& soilAlbedo, double leafRho,
                                       double leafTau, double viewZenithDeg)
{
    const auto m = [&] {
        if constexpr (std::is_same_v<T, double>) return pxd::px_homSkyMultiple(toKernel(nodes), soilAlbedo, leafRho, leafTau, viewZenithDeg);
        else return pxad::px_homSkyMultiple(toKernel(nodes), soilAlbedo, leafRho, leafTau, viewZenithDeg);
    }();
    DirectionalMultipleT<T> result;
    result.canopy = m.canopy;
    result.soil = m.soil;
    return result;
}

// 作用：长波全阶吸收：天空下行 sky（W m-2，各向同性）加各节点自身热发射，求四个组分每单位面积的吸收（W m-2）。
// 对应 TiRT tirteb_radiation.longwave。实现在单源核 pixel_canopy.h（px_homLongwave，σ 取引擎常数）。
template <class T>
LongwaveAbsorptionT<T> homLongwave(const HomCanopyT<T>& nodes, const SameAs<T>& leafEmissivity,
                                   const SameAs<T>& soilEmissivity, double sky,
                                   const SameAs<T>& soilSunlitTemperature, const SameAs<T>& soilShadedTemperature,
                                   const SameAs<T>& leafSunlitTemperature, const SameAs<T>& leafShadedTemperature,
                                   double sunZenithDeg, bool sunlit)
{
    const auto f = [&] {
        if constexpr (std::is_same_v<T, double>)
            return pxd::px_homLongwave(toKernel(nodes), leafEmissivity, soilEmissivity, sky, soilSunlitTemperature, soilShadedTemperature,
                                       leafSunlitTemperature, leafShadedTemperature, sunZenithDeg, sunlit, kStefanBoltzmann);
        else
            return pxad::px_homLongwave(toKernel(nodes), leafEmissivity, soilEmissivity, sky, soilSunlitTemperature, soilShadedTemperature,
                                        leafSunlitTemperature, leafShadedTemperature, sunZenithDeg, sunlit, kStefanBoltzmann);
    }();
    LongwaveAbsorptionT<T> result;
    result.soilSun = f.soilSun;
    result.soilShade = f.soilShade;
    result.leafSun = f.leafSun;
    result.leafShade = f.leafShade;
    return result;
}

// 显式实例化：对 double（正向）与 Ad（带导数）两种标量类型生成上述模板，使实现保留在本 .cpp 中。
// Array parameters are spelled exactly as declared: MSVC mangles a decayed array differently from a plain pointer.
#define STREAM_RADIOSITY_INSTANTIATE(T)                                                                              \
    template struct HomCanopyT<T>;                                                                                 \
    template void homAbsorbed<T>(const HomCanopyT<T>&, const T&, const T&, const T&, const T[2 * kHomNodes],        \
                                 const T*, T[kHomNodes], T[kHomNodes]);                                            \
    template ThermalScatterT<T> homThermalScatter<T>(const HomCanopyT<T>&, const T&, const T&, double, double);     \
    template DirectionalMultipleT<T> homBeamMultiple<T>(const HomCanopyT<T>&, const T&, double, double, double,    \
                                                        double);                                                   \
    template DirectionalMultipleT<T> homSkyMultiple<T>(const HomCanopyT<T>&, const T&, double, double, double);    \
    template LongwaveAbsorptionT<T> homLongwave<T>(const HomCanopyT<T>&, const T&, const T&, double, const T&,     \
                                                   const T&, const T&, const T&, double, bool);

STREAM_RADIOSITY_INSTANTIATE(double)
STREAM_RADIOSITY_INSTANTIATE(Ad)

}  // namespace stream
