// ==========================================================================
// 文件：shortwave.cpp
// 功能：TIRTEB 风格的短波分配与吸收：把水平面向下短波分成直射/漫射，按光谱分组用 hom3 节点辐射度
//       求土壤与叶片（光照/阴影）的吸收短波、PAR 光合光量子通量、场景反照率。
// 主要模块：
//   1. 轨道因子 E0、晴空直射法向辐照上限（Meinel + Kasten–Young 大气质量）
//   2. makeSolarBins / binSpectrum：1 nm 太阳谱按 binWidthNm 分组、叶片/土壤光谱组内平均
//   3. requestedDiffuseFraction（Erbs 反算）与 admissibleDiffuseFraction（晴空 DNI 上限限幅）
//   4. shortwaveComponents<T>：逐波段 hom3 求解 → 各组分吸收（T = double 或 Ad，用于同化求导）
//   5. absorbShortwave：double 版封装，附带诊断量（clearnessIndex、directNormal、albedo 等）
// 数据流：energy.cpp / 成像代码给出全球短波、太阳天顶角、LAI、光谱 → 本文件 → 各组分吸收（W m-2）。
// 关系：节点辐射度由 radiosity.cpp 提供；光谱网格常数在 constants.h（400–2400 nm，1 nm）。
// 约定：吸收量按“每单位组分面积”给出（土壤按土壤面积、叶片按叶面积）；天顶角为度；kG = 0.5；
//       太阳在地平线以下或受光面不被照亮时，全部短波按漫射处理（FIX 2026-11-21 C10）。
// ==========================================================================

#include "shortwave.h"
#include "../shared/imaging/physics/constants.h"
#include "../shared/imaging/physics/pixel_kernels.h"
#include "../shared/imaging/physics/radiosity.h"
#include "../shared/physics/shortwave_split.h"  // 2026-12-08：Spencer 日地距离唯一实现

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>

namespace stream {
namespace {

// 常数：叶片投影系数 G（球面叶片分布）；太阳常数、日地距离与低太阳角规则见下方（2026-11-28 与 stream-engine 统一）。
// kPhotons：把波长 λ(nm) 乘它即得 μmol J-1（即 1e-3/(N_A·h·c)），用于 PAR 光量子换算。
// 2026-11-28：N_A·h·c 改用 CODATA 2018 精确值（constants.h kPhotonDivisor，与 stream-engine 相同；原为 N_A 6.02214e23、h 6.6262e-34）。
constexpr double kG = kLeafProjection;  // 2026-12-08: single definition in physics/constants.h
// 2026-11-28 stream-engine / STREAM 统一：Erbs 晴空指数与 Meinel DNI 都用 1367 W m-2（Erbs et al. 1982、Duffie & Beckman 的
// 取法，与 stream-engine shortwave_split.h 相同；原 Erbs 用 1361），日地距离订正用 Spencer (1971) 级数（与 stream-engine 相同；
// 原为 1 + 0.033·cos(2π·doy/365)，两者相差最多约 0.1 %），太阳高度角低于 1° 时 Erbs 全部按漫射（与 stream-engine 相同，
// 避免 cos θs → 0 时晴空指数发散）。
constexpr double kSolarConstant = 1367.0;      // W m-2, Erbs clearness index and Meinel clear-sky DNI
constexpr double kMeanSolarConstant = 1367.0;  // W m-2, Meinel clear-sky DNI
constexpr double kLowSunCosine = 0.0175;       // cos(SZA) below which (elevation < 1 degree) Erbs gives all diffuse
constexpr double kPhotons = 1.0 / kPhotonDivisor;

// 日地距离订正 (r0/r)² = Spencer (1971)，doy 取 1..366；dayOfYear <= 0（无日期）取 doy = 3（近日点附近）。
// 2026-12-08 公式统一（规范 §1.20 赤纬 / 日地距离共用一个函数）：调用 shared/physics/shortwave_split.h 的
// eccentricityFactor（FacetEB / VoxelEB 用的同一份 Spencer 级数），结果逐位不变。
// 2026-12-12：日地距离、晴空 DNI 上限、请求 / 允许的漫射份额的实现在单源核 shared/shader/stream/pixel_meteo.h
// （GPU 气象前置核同一份源码），这里调用 pxd 实例化；结果逐位不变（pixel_shortwave_check 的指纹）。
double orbitalFactor(int dayOfYear) { return pxd::pxm_orbitalFactor(dayOfYear); }

// 作用：晴空直射法向辐照上限（W m-2）= 1367·E0·0.7^(AM^0.678)（Meinel），AM 用 Kasten–Young 大气质量。
// 输入：太阳天顶角（度）；天顶角 >= 90° 返回 0。用于把超出晴空上限的直射转为漫射（enforceSolarLimit）。
double solarDirectNormalLimit(double szaDeg, int dayOfYear) { return pxd::pxm_directNormalLimit(szaDeg, dayOfYear); }

}  // namespace

// 作用：把 1 nm 参考太阳直射谱 fesun 与天空谱 fesky 按 binWidthNm 连续分组，累计每组形状权重。
// 输出：每组的 [first,last) 下标、直射/漫射权重，以及 PAR 组（400–700 nm）的光量子系数 photon。
// 说明：不足一个组宽的尾部并入最后一组，跨过 700 nm 的分组在 PAR 边界拆开；
//       组平均波长用 (fesun+fesky) 加权，权重为 0 时取几何中点；
//       光谱网格为 400–2400 nm、2001 点（constants.h）。
SolarBins makeSolarBins(const std::vector<float>& fesun, const std::vector<float>& fesky, int binWidthNm)
{
    SolarBins bins;
    const int width = std::max(1, binWidthNm);
    constexpr int parEnd = 700 - kFirstWavelength + 1;
    for (int groupFirst = 0; groupFirst < kSpectralCount;) {
        int last = groupFirst + width;
        if (kSpectralCount - last < width) last = kSpectralCount;
        for (int first = groupFirst; first < last;) {
            const int end = first < parEnd ? std::min(last, parEnd) : last;
            double direct = 0.0, diffuse = 0.0, weightedWavelength = 0.0;
            for (int index = first; index < end; ++index) {
                direct += fesun[index];
                diffuse += fesky[index];
                weightedWavelength += (static_cast<double>(fesun[index]) + fesky[index]) * (kFirstWavelength + index);
            }
            const double meanWavelength = direct + diffuse > 0.0
                ? weightedWavelength / (direct + diffuse)
                : kFirstWavelength + 0.5 * (first + end - 1);
            bins.range.push_back({first, end});
            bins.direct.push_back(direct);
            bins.diffuse.push_back(diffuse);
            bins.photon.push_back(end <= parEnd ? meanWavelength * kPhotons : 0.0);
            bins.directTotal += direct;
            bins.diffuseTotal += diffuse;
            first = end;
        }
        groupFirst = last;
    }
    return bins;
}

// 作用：把 1 nm 光谱（叶片反射/透射、土壤反射）按同一分组取组内算术平均，供节点辐射度求解。
std::vector<float> binSpectrum(const SolarBins& bins, const std::vector<float>& spectrum)
{
    std::vector<float> result(bins.size());
    for (size_t bin = 0; bin < bins.size(); ++bin) {
        const auto [first, last] = bins.range[bin];
        double sum = 0.0;
        for (int index = first; index < last; ++index) sum += spectrum[index];
        result[bin] = static_cast<float>(last > first ? sum / (last - first) : 0.0);
    }
    return result;
}

// 2026-12-15：分档光谱的太阳加权宽带值（城市屋顶 / 墙面 / 街道宽带短波反照率，与光学同一条光谱）。
double solarWeightedBroadband(const SolarBins& bins, const std::vector<float>& binned)
{
    if (binned.empty()) return 0.0;
    double weighted = 0.0, total = 0.0, plain = 0.0;
    for (const float value : binned) plain += value;
    plain /= static_cast<double>(binned.size());
    if (binned.size() != bins.size()) return plain;
    for (size_t bin = 0; bin < bins.size(); ++bin) {
        const double w = bins.direct[bin] + bins.diffuse[bin];
        weighted += w * binned[bin];
        total += w;
    }
    return total > 0.0 ? weighted / total : plain;
}

// 作用：无日期的三参数版本（兼容旧调用），等价于近日点 E0 = 1.033，见下方四参数版本。
double requestedDiffuseFraction(double globalShortwave, double szaDeg, double configured)
{
    // FIX(2026-11-21 C7): no date -> perihelion orbital factor (TiRT _orbital_factor without solar_day_of_year).
    return requestedDiffuseFraction(globalShortwave, szaDeg, configured, 0);
}

// 作用：请求的漫射比例。configured 在 [0,1] 内直接采用（缺省 0.2）；否则按 Erbs 公式由晴空指数 kt 反算。
// 输入：水平面全球短波（W m-2）、太阳天顶角（度）、日序数；输出：漫射份额 [0,1]。
// 步骤：太阳在地平线以下或高度角 < 1° 取 1；kt = 全球短波/(1367·E0·cos θs)，限幅 [0,1.2]；
//       分段 kt<=0.22、0.22–0.80（四次多项式）、>0.80 取 0.165。
double requestedDiffuseFraction(double globalShortwave, double szaDeg, double configured, int dayOfYear)
{
    return pxd::pxm_requestedDiffuse(globalShortwave, szaDeg, configured, dayOfYear);
}

// 作用：在请求漫射份额基础上施加晴空 DNI 上限：直射水平分量不得超过 DNI_limit·cos θs，
//       超出部分转为漫射（返回 max(请求值, 1 - 上限/全球短波)），总短波不变。
// 说明：*limit（可选）返回法向上限；太阳在地平线以下时恒返回 1；enforceLimit = false 时只返回请求值。
double admissibleDiffuseFraction(double globalShortwave, double szaDeg, int dayOfYear, double configured,
                                 bool enforceLimit, double* limit)
{
    double normalLimit = 0.0;
    const double fraction = pxd::pxm_admissibleDiffuse(globalShortwave, szaDeg, dayOfYear, configured, enforceLimit, normalLimit);
    if (limit) *limit = normalLimit;
    return fraction;
}

// 作用：double 版短波吸收入口，计算诊断量并调用 shortwaveComponents<double> 取组分吸收。
// 输入：太阳分组 sun、叶片/土壤分组光谱、LAI、全球短波、天顶角、日序数、请求漫射份额、sunlit。
// 输出：ShortwaveAbsorption（吸收按组分面积；albedo = 1 - 吸收/入射；诊断 clearness、DNI 等）。
// 步骤 1：算请求/允许的漫射份额与晴空指数诊断；步骤 2：受光面不被照亮则漫射份额取 1；
// 步骤 3：光谱或太阳谱不全时只返回诊断量；步骤 4：调用 shortwaveComponents 并拷贝字段。
ShortwaveAbsorption absorbShortwave(const SolarBins& sun, const OpticalSpectra& spectra, double lai,
                                    double globalShortwave, double szaDeg, int dayOfYear, double requestedFraction,
                                    bool enforceLimit, bool sunlit)
{
    ShortwaveAbsorption result;
    result.diffuseFractionRequested = requestedDiffuseFraction(globalShortwave, szaDeg, requestedFraction, dayOfYear);  // FIX(2026-11-21 C7)
    result.directNormalLimit = solarDirectNormalLimit(szaDeg, dayOfYear);
    const double cosine = std::cos(szaDeg * kPi / 180.0);
    result.clearnessIndex = cosine > 0.0
        ? globalShortwave / (kSolarConstant * orbitalFactor(dayOfYear) * cosine)
        : std::numeric_limits<double>::quiet_NaN();
    // 无短波或无太阳分组时，吸收量保持 0，只返回已算的诊断量。
    if (globalShortwave <= 0.0 || sun.size() == 0) return result;
    result.diffuseFraction = admissibleDiffuseFraction(globalShortwave, szaDeg, dayOfYear, requestedFraction,
                                                      enforceLimit, &result.directNormalLimit);
    // FIX(2026-11-21 C10): a receiving surface that is not sunlit gets no beam; the whole flux is diffuse (it is
    // also distributed that way in shortwaveComponents), so the diagnostics report fd = 1 / partition limited.
    if (!(sunlit && szaDeg < 90.0)) result.diffuseFraction = 1.0;
    result.partitionLimited = result.diffuseFraction > result.diffuseFractionRequested + 1e-12;
    result.directNormal = (szaDeg < 90.0 && globalShortwave > 0.0)
        ? globalShortwave * (1.0 - result.diffuseFraction) / std::max(cosine, 1e-12)
        : 0.0;
    if (!spectra.leafReflectance || !spectra.leafTransmittance || !spectra.soilReflectance) return result;
    if (!(sun.directTotal > 0.0) || !(sun.diffuseTotal > 0.0)) return result;

    const ShortwaveComponentsT<double> parts = shortwaveComponents<double>(
        sun, *spectra.leafReflectance, *spectra.leafTransmittance, *spectra.soilReflectance, lai, globalShortwave,
        result.diffuseFraction, szaDeg, sunlit);
    result.soilDirect = parts.soilDirect;
    result.leafDirect = parts.leafDirect;
    result.soilDiffuseSun = parts.soilDiffuseSun;
    result.soilDiffuseShade = parts.soilDiffuseShade;
    result.leafDiffuseSun = parts.leafDiffuseSun;
    result.leafDiffuseShade = parts.leafDiffuseShade;
    result.soilMean = parts.soilMean;
    result.leafMean = parts.leafMean;
    result.parLeafDirect = parts.parLeafDirect;
    result.parLeafDiffuse = parts.parLeafDiffuse;
    result.parLeafDiffuseSun = parts.parLeafDiffuseSun;
    result.parLeafDiffuseShade = parts.parLeafDiffuseShade;
    result.soilSunlitFraction = parts.soilSunlitFraction;
    result.laiSunlit = parts.laiSunlit;
    result.albedo = parts.incident > 0.0 ? 1.0 - parts.absorbed / parts.incident : 0.0;
    return result;
}

// 作用：给定漫射份额，逐波段用 hom3 节点辐射度求各组分吸收（同化时 T = Ad 对 LAI 与土壤光谱求导）。
// 2026-12-12（像元引擎完整 GPU 版本）：实现在单源核 shared/shader/stream/pixel_shortwave.h（pxs_homComponents；GPU 前置核用同一份
// 源码），这里按 T 选 double（pxd）或 Ad（pxad）实例化。原模板体已删除；tests/stream/pixel_shortwave_check 按删除前记录的
// 指纹核对 double 与 Ad（值与导数）逐位不变。
namespace {
template <class R, class C>
ShortwaveComponentsT<R> fromKernel(const C& c)
{
    ShortwaveComponentsT<R> out;
    out.soilDirect = c.soilDirect;
    out.leafDirect = c.leafDirect;
    out.soilDiffuseSun = c.soilDiffuseSun;
    out.soilDiffuseShade = c.soilDiffuseShade;
    out.leafDiffuseSun = c.leafDiffuseSun;
    out.leafDiffuseShade = c.leafDiffuseShade;
    out.soilMean = c.soilMean;
    out.leafMean = c.leafMean;
    out.parLeafDirect = c.parLeafDirect;
    out.parLeafDiffuse = c.parLeafDiffuse;
    out.parLeafDiffuseSun = c.parLeafDiffuseSun;
    out.parLeafDiffuseShade = c.parLeafDiffuseShade;
    out.soilSunlitFraction = c.soilSunlitFraction;
    out.laiSunlit = c.laiSunlit;
    out.absorbed = c.absorbed;
    out.incident = c.incident;
    return out;
}
}  // namespace

template <class T, class SoilSpectrum>
ShortwaveComponentsT<T> shortwaveComponents(const SolarBins& sun, const std::vector<float>& leafReflectance,
                                            const std::vector<float>& leafTransmittance, const SoilSpectrum& soilSpectrum,
                                            const T& lai, double globalShortwave, double diffuseFraction,
                                            double szaDeg, bool sunlit)
{
    if constexpr (std::is_same_v<T, double>) {
        const pxd::PxsSpectra spectra{sun.direct.data(), sun.diffuse.data(), sun.photon.data(), leafReflectance.data(),
                                      leafTransmittance.data(), soilSpectrum.data()};
        const pxd::PxsSun bins{static_cast<int>(sun.size()), sun.directTotal, sun.diffuseTotal};
        return fromKernel<double>(pxd::pxs_homComponents(spectra, bins, lai, globalShortwave, diffuseFraction, szaDeg, sunlit));
    } else {
        pxad::PxsSpectra spectra{sun.direct.data(), sun.diffuse.data(), sun.photon.data(), leafReflectance.data(),
                                 leafTransmittance.data(), nullptr, nullptr};
        if constexpr (std::is_same_v<typename SoilSpectrum::value_type, Ad>) spectra.soilAd = soilSpectrum.data();
        else spectra.soil = soilSpectrum.data();
        const pxad::PxsSun bins{static_cast<int>(sun.size()), sun.directTotal, sun.diffuseTotal};
        return fromKernel<Ad>(pxad::pxs_homComponents(spectra, bins, lai, globalShortwave, diffuseFraction, szaDeg, sunlit));
    }
}

// 显式实例化：double（正向）、Ad + Ad 土壤谱（对 LAI 与土壤光谱求导）、Ad + float 土壤谱（只对 LAI 求导）。
template ShortwaveComponentsT<double> shortwaveComponents<double, std::vector<float>>(
    const SolarBins&, const std::vector<float>&, const std::vector<float>&, const std::vector<float>&, const double&,
    double, double, double, bool);
template ShortwaveComponentsT<Ad> shortwaveComponents<Ad, std::vector<Ad>>(
    const SolarBins&, const std::vector<float>&, const std::vector<float>&, const std::vector<Ad>&, const Ad&,
    double, double, double, bool);
template ShortwaveComponentsT<Ad> shortwaveComponents<Ad, std::vector<float>>(
    const SolarBins&, const std::vector<float>&, const std::vector<float>&, const std::vector<float>&, const Ad&,
    double, double, double, bool);

}  // namespace stream
