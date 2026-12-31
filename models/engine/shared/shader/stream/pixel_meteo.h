// ==========================================================================
// 文件：pixel_meteo.h
// 功能：像元能量平衡的气象前置（2026-12-12，像元引擎完整 GPU 版本，方案步 6）——GLSL / C++ 单源核：
//   1. Spencer 日地距离、Meinel 晴空 DNI 上限、请求 / 允许的漫射份额（Erbs 与 DNI 上限）
//   2. NOAA 近似太阳位置的按像元部分（时角、天顶角余弦、方位角；按时刻的赤纬、时差、分钟由 CPU 给出）
//   3. 强迫的时间插值（瞬时量、小时通量的小时中心插值、短波晴空指数插值）、高程订正、水汽压封顶、风速合成
//   4. 接收面短波（水平短波拆直散、坡面入射余弦与天空视角）
//   5. 网格 / 站点强迫的缺测感知加权平均（4 个格点或站点）
//   C++ 端：pxd（pixel_kernels.h）供 pixeleb/shortwave.cpp、pixeleb/forcing/*.cpp 调用（与原式逐位相同，
//   tests/stream/pixel_shortwave_check 的指纹守住）；shared/physics/shortwave_split.h 以 PXM_PARTITION_ONLY 局部实例化
//   日地距离和水平直散分配。GLSL 端由能量平衡的气象前置核包含（float）。
// 约定：角度入口为度、内部为弧度；时间为 Unix 秒；温度 K、气压 hPa、辐射 W m-2。
// ==========================================================================
#ifndef PIXEL_METEO_H
#define PIXEL_METEO_H

#define PXM_PI 3.14159265358979323846
#ifndef PXM_FNAN
#ifdef __cplusplus
#define PXM_FNAN std::numeric_limits<float>::quiet_NaN()
#else
#define PXM_FNAN uintBitsToFloat(0x7fc00000u)
#endif
#endif

// Spencer (1971) 日地距离修正 (r0/r)²，doy 限幅到 1..366（shortwave_split.h eccentricityFactor）。
PX_FN PX_D pxm_eccentricity(int dayOfYear)
{
    int day = dayOfYear < 1 ? 1 : (dayOfYear > 366 ? 366 : dayOfYear);
    PX_D gamma = PX_D(2.0) * PX_D(PXM_PI) * PX_D(day - 1) / PX_D(365.0);
    return PX_D(1.000110) + PX_D(0.034221) * PX_DCOS(gamma) + PX_D(0.001280) * PX_DSIN(gamma) +
        PX_D(0.000719) * PX_DCOS(PX_D(2.0) * gamma) + PX_D(0.000077) * PX_DSIN(PX_D(2.0) * gamma);
}

// Shared EB partition, independent of the scale-specific forcing reader. A
// measured pair is a boundary condition, not an additional empirical method.
// The caller retains the source/QA flag and applies its own DNI and slope rules.
PX_FN PX_D pxm_erbsFraction(PX_D clearness)
{
    if (clearness <= PX_D(0.22)) return PX_D(1.0) - PX_D(0.09) * (clearness < PX_D(0.0) ? PX_D(0.0) : clearness);
    if (clearness <= PX_D(0.80))
        return PX_D(0.9511) - PX_D(0.1604) * clearness + PX_D(4.388) * clearness * clearness -
               PX_D(16.638) * clearness * clearness * clearness + PX_D(12.336) * PX_DPOW(clearness, PX_D(4.0));
    return PX_D(0.165);
}

#define PXM_SOLAR_CONSTANT 1367.0     // W m-2：Erbs 晴空指数与 Meinel DNI
#define PXM_LOW_SUN_COSINE 0.0175     // Erbs 计算的低太阳高度边界，不覆盖有效实测分量。

// Erbs and diagnostic clearness index, including when measured shares are used.
// The caller checks the denominator. Projection onto an inclined surface is later.
PX_FN PX_D pxm_clearness(PX_D horizontal, PX_D orbitalFactor, PX_D cosine)
{
    return horizontal / (PX_D(PXM_SOLAR_CONSTANT) * orbitalFactor * cosine);
}

#ifndef PXM_PARTITION_ONLY

// 日地距离订正：doy <= 0（无日期）取 3（近日点附近）（shortwave.cpp orbitalFactor）。
PX_FN PX_D pxm_orbitalFactor(int dayOfYear) { return pxm_eccentricity(dayOfYear > 0 ? (dayOfYear < 366 ? dayOfYear : 366) : 3); }

// Meinel 晴空直射法向辐照上限 1367·E0·0.7^(AM^0.678)，AM 为 Kasten–Young 大气质量；天顶角 >= 90° 为 0。
PX_FN PX_D pxm_directNormalLimit(PX_D szaDeg, int dayOfYear)
{
    if (szaDeg >= PX_D(90.0)) return PX_D(0.0);
    PX_D airMass = PX_D(1.0) / (PX_DCOS(szaDeg * PX_D(PXM_PI) / PX_D(180.0)) + PX_D(0.50572) * PX_DPOW(PX_D(96.07995) - szaDeg, PX_D(-1.6364)));
    return PX_D(PXM_SOLAR_CONSTANT) * pxm_orbitalFactor(dayOfYear) * PX_DPOW(PX_D(0.7), PX_DPOW(airMass, PX_D(0.678)));
}

// 请求的漫射份额：configured ∈ [0, 1] 直接采用，否则按 Erbs 由晴空指数反算（shortwave.cpp requestedDiffuseFraction）。
PX_FN PX_D pxm_requestedDiffuse(PX_D globalShortwave, PX_D szaDeg, PX_D configured, int dayOfYear)
{
    if (configured >= PX_D(0.0) && configured <= PX_D(1.0)) return configured;
    if (!(globalShortwave > PX_D(0.0)) || !(szaDeg < PX_D(90.0))) return PX_D(1.0);
    PX_D cosine = PX_DMAX(PX_DCOS(szaDeg * PX_D(PXM_PI) / PX_D(180.0)), PX_D(1e-6));
    if (!(cosine > PX_D(PXM_LOW_SUN_COSINE))) return PX_D(1.0);
    PX_D clearness = PX_DCLAMP(pxm_clearness(globalShortwave, pxm_orbitalFactor(dayOfYear), cosine), PX_D(0.0), PX_D(1.2));
    return PX_DCLAMP(pxm_erbsFraction(clearness), PX_D(0.0), PX_D(1.0));
}

// 允许的漫射份额（晴空 DNI 上限：直射水平分量不超过上限·cos θs，超出转为漫射）；limit 为法向上限
// （shortwave.cpp admissibleDiffuseFraction）。
PX_FN PX_D pxm_admissibleDiffuse(PX_D globalShortwave, PX_D szaDeg, int dayOfYear, PX_D configured, bool enforceLimit,
                                 PX_OUT(PX_D) limit)
{
    PX_D requested = pxm_requestedDiffuse(globalShortwave, szaDeg, configured, dayOfYear);
    PX_D normalLimit = pxm_directNormalLimit(szaDeg, dayOfYear);
    limit = normalLimit;
    if (!(szaDeg < PX_D(90.0)) && globalShortwave > PX_D(0.0)) return PX_D(1.0);
    if (!enforceLimit) return requested;
    PX_D total = PX_DMAX(globalShortwave, PX_D(0.0));
    if (total <= PX_D(0.0)) return requested;
    PX_D horizontalLimit = normalLimit * PX_DMAX(PX_DCOS(szaDeg * PX_D(PXM_PI) / PX_D(180.0)), PX_D(0.0));
    return PX_DMAX(requested, PX_D(1.0) - PX_DMIN(horizontalLimit / total, PX_D(1.0)));
}

// ---------------------------------------------------------------- NOAA 近似太阳位置（pixel_forcing.cpp noaaSun）
// 按时刻的部分（CPU：日序、分钟、分数年角 → 赤纬、时差）。
struct PxmNoaaTime {
    PX_D declination;  // rad
    PX_D equation;     // 时差（分钟）
    PX_D minutes;      // UTC 当日分钟
};

struct PxmNoaaSun {
    PX_D declination;
    PX_D hourAngle;
    PX_D latitude;
    PX_D cosZenith;
};

// 从地点与时刻的 NOAA 参数估算太阳位置，供短波时间插值使用。
PX_FN PxmNoaaSun pxm_noaaSun(PX_IN(PxmNoaaTime) t, PX_D latitudeDeg, PX_D longitudeDeg)
{
    PX_D solarMinutes = t.minutes + t.equation + PX_D(4.0) * longitudeDeg;
    PxmNoaaSun sun;
    sun.declination = t.declination;
    sun.hourAngle = (solarMinutes / PX_D(4.0) - PX_D(180.0)) * PX_D(PXM_PI) / PX_D(180.0);
    sun.latitude = latitudeDeg * PX_D(PXM_PI) / PX_D(180.0);
    sun.cosZenith = PX_DSIN(sun.latitude) * PX_DSIN(t.declination) + PX_DCOS(sun.latitude) * PX_DCOS(t.declination) * PX_DCOS(sun.hourAngle);
    return sun;
}

// 方位角（弧度，自北顺时针；太阳在天顶附近取 0）（approximateSunAzimuth）。
PX_FN PX_D pxm_noaaAzimuth(PX_IN(PxmNoaaSun) sun)
{
    PX_D cosZenith = sun.cosZenith;
    PX_D sinZenith = PX_DSQRT(PX_DMAX(PX_D(0.0), PX_D(1.0) - cosZenith * cosZenith));
    if (sinZenith < PX_D(1e-6)) return PX_D(0.0);
    PX_D sinAzimuth = -PX_DCOS(sun.declination) * PX_DSIN(sun.hourAngle) / sinZenith;
    PX_D cosAzimuth = (PX_DSIN(sun.declination) - PX_DSIN(sun.latitude) * cosZenith) / (PX_DCOS(sun.latitude) * sinZenith);
    return PX_DATAN2(sinAzimuth, cosAzimuth);
}

// ---------------------------------------------------------------- 时间插值与强迫组装（pixel_forcing.cpp）
// 瞬时量：前后整点线性插值，恰在整点（fraction < 1e-9）取前一个整点。
PX_FN PX_D pxm_instant(PX_D a, PX_D b, PX_D fraction)
{
    if (fraction < PX_D(1e-9)) return a;
    return (PX_D(1.0) - fraction) * a + fraction * b;
}

// 小时通量（放在小时中心）的线性插值（长波）。
PX_FN PX_D pxm_centred(PX_D fluxA, PX_D fluxB, PX_D f) { return (PX_D(1.0) - f) * fluxA + f * fluxB; }

// 水平短波：小时中心的晴空指数 F/μ 线性插值再乘瞬时 μ；中心 μ ≤ 0.05 或通量无效的一侧不用；结果限在 [0, 1400·μ]。
PX_FN PX_D pxm_shortwave(PX_D mu, PX_D fluxA, PX_D fluxB, PX_D muA, PX_D muB, PX_D f)
{
    if (mu <= PX_D(0.0)) return PX_D(0.0);
    bool validA = muA > PX_D(0.05) && PX_DISFINITE(fluxA);
    bool validB = muB > PX_D(0.05) && PX_DISFINITE(fluxB);
    PX_D value;
    if (validA && validB) value = ((PX_D(1.0) - f) * fluxA / muA + f * fluxB / muB) * mu;
    else if (validA) value = fluxA / muA * mu;
    else if (validB) value = fluxB / muB * mu;
    else value = (PX_D(1.0) - f) * fluxA + f * fluxB;
    return PX_DCLAMP(value, PX_D(0.0), PX_D(1400.0) * mu);
}

// 强迫组装（PixelForcing::at 的气温、水汽压、气压、风速）：气温按递减率订正，水汽压由露点算出并封顶到订正后气温的饱和值，
// 气压按 exp(−g·Δh/(R_d·Ta)) 折到像元高程，风速由 10 m 分量合成。须先包含 pixel_energy.h（饱和水汽压 pxe_saturationC）。
struct PxmAir {
    PX_D ta;
    PX_D ea;
    PX_D p;
    PX_D wind;
};

// 按高程差修正气温和气压，限制水汽压至饱和值并合成水平风速。
PX_FN PxmAir pxm_air(PX_D t2m, PX_D d2m, PX_D sp, PX_D u10, PX_D v10, PX_D lapseRate, PX_D shift)
{
    PxmAir air;
    air.ta = t2m - lapseRate * shift;
    air.ea = PX_DMIN(pxe_saturationC(d2m - PX_D(273.15)), pxe_saturationC(air.ta - PX_D(273.15)));
    air.p = sp / PX_D(100.0) * PX_DEXP(-PX_D(9.80665) * shift / (PX_D(287.05) * air.ta));
    air.wind = PX_DSQRT(u10 * u10 + v10 * v10);
    return air;
}

// ---------------------------------------------------------------- 接收面短波（PixelForcing::surfaceShortwave 的共用实现）
struct PxmSurfaceShortwave {
    PX_D horizontal;
    PX_D horizontalDiffuseFraction;
    bool limited;
    bool tilted;
    PX_D global;
    PX_D diffuseShare;
    PX_D cosIncidence;
};

// horizontal 为水平短波（pxm_shortwave 的结果），mu 为瞬时 cos z，sunAzimuth、slope、aspect 为弧度。
PX_FN PxmSurfaceShortwave pxm_surfaceShortwave(PX_D horizontal, PX_D szaDeg, int dayOfYear, bool enforceLimit, PX_D mu, PX_D sunAzimuth,
                                               PX_D slope, PX_D aspect, PX_D diffuseConfigured)
{
    PxmSurfaceShortwave result;
    result.horizontal = horizontal;
    result.horizontalDiffuseFraction = PX_D(0.0);
    result.limited = false;
    result.tilted = false;
    result.global = result.horizontal;
    result.diffuseShare = PX_D(0.0);
    result.cosIncidence = PX_DMAX(PX_DCOS(szaDeg * PX_D(PXM_PI) / PX_D(180.0)), PX_D(0.0));
    if (!(slope > PX_D(1e-6))) return result;
    result.tilted = true;
    PX_D requested = pxm_requestedDiffuse(result.horizontal, szaDeg, diffuseConfigured, dayOfYear);
    PX_D unusedLimit;
    result.horizontalDiffuseFraction = pxm_admissibleDiffuse(result.horizontal, szaDeg, dayOfYear, diffuseConfigured, enforceLimit, unusedLimit);
    result.limited = result.horizontalDiffuseFraction > requested + PX_D(1e-12);
    if (!(result.horizontal > PX_D(0.0)) || !(mu > PX_D(0.0))) {
        result.global = PX_D(0.0);
        result.diffuseShare = PX_D(1.0);
        result.cosIncidence = PX_D(0.0);
        return result;
    }
    PX_D sinZenith = PX_DSQRT(PX_DMAX(PX_D(0.0), PX_D(1.0) - mu * mu));
    PX_D meanCos = PX_DMAX(PX_D(0.0), PX_DCOS(slope) * mu + PX_DSIN(slope) * sinZenith * PX_DCOS(sunAzimuth - aspect));
    PX_D skyTerm = PX_D(0.5) * (PX_D(1.0) + PX_DCOS(slope));
    PX_D fd = result.horizontalDiffuseFraction;
    // 2026-12-15：坡面直射 cos i / cos z 的分母取下限 cos 85°（px_slopeSunCosine，与光学坡面同一常量，pixel_canopy.h）。
    PX_D direct = result.horizontal * (PX_D(1.0) - fd) * meanCos / px_slopeSunCosine(mu);
    PX_D diffuse = result.horizontal * fd * skyTerm;
    PX_D total = direct + diffuse;
    if (total > PX_D(1400.0)) {
        direct *= PX_D(1400.0) / total;
        diffuse *= PX_D(1400.0) / total;
    }
    result.global = direct + diffuse;
    result.diffuseShare = result.global > PX_D(0.0) ? diffuse / result.global : PX_D(1.0);
    result.cosIncidence = direct > PX_D(0.0) ? PX_DCLAMP(meanCos, PX_D(0.0), PX_D(1.0)) : PX_D(0.0);
    return result;
}

// ---------------------------------------------------------------- 缺测感知的加权平均（4 个格点 / 站点）
// grid（era5 Pack::sample）：剔除缺测、权重重新归一；权重和 ≤ 1e-6 时取第一个有效值；全部缺测 NaN。
// station（StationSource::at）：只用权重 > 0 的站点，剔除缺测重新归一；权重和 ≤ 1e-9 时 NaN。
// 乘积按 float 计算后累加到 PX_D（与原式 float·float 的求值相同）。
PX_FN float pxm_sample4(PX_IN_ARR(float) values[4], PX_IN_ARR(float) weights[4], bool station)
{
    PX_D sum = PX_D(0.0);
    PX_D total = PX_D(0.0);
    for (int k = 0; k < 4; ++k) {
        if (station && !(weights[k] > 0.0f)) continue;
        float value = values[k];
        if (!PX_DISFINITE(value)) continue;
        sum += weights[k] * value;
        total += weights[k];
    }
    if (station) return total > PX_D(1e-9) ? float(sum / total) : PXM_FNAN;
    if (total > PX_D(1e-6)) return float(sum / total);
    for (int k = 0; k < 4; ++k)
        if (PX_DISFINITE(values[k])) return values[k];
    return PXM_FNAN;
}

#endif  // PXM_PARTITION_ONLY

#endif
