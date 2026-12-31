// ==========================================================================
// 文件：pixel_canopy.h
// 功能：像元引擎（PixelRT / PixelEB 成像）均质冠层逐像元物理的单源核——GLSL 4.50 与 C++17 共用同一份源码
//   （2026-12-11，像元引擎完整 GPU 版本）。C++ 端由 shared/imaging/physics/pixel_kernels.h 在命名空间里
//   包含本文件：pxd（double，CPU 正向，与原 canopy.cpp / radiosity.cpp / thermal_view.cpp 逐位相同）、
//   pxad（Ad，同化自动微分）；GLSL 端由 shared/shader/stream/pixel_imaging.comp 包含（float）。
// 主要模块：
//   1. 语言适配宏（PX_R 可微标量、PX_D 普通标量、PX_EXP… 数学、PX_CLAMP/MIN/MAX 与 std 相同的取舍且保留 NaN）
//   2. 四组分比例：px_leafCorrelation、px_twoLayerSunlitLeaf、px_canopyFractions（TiRT 标准均质闭合）
//   3. 一次散射：px_volumeScattering、px_sphericalCoefficients（64 点 Gauss）
//   4. hom3 节点辐射度：px_e1/px_e3、PxHom（px_homBuild、px_homSplit）、散射矩阵、5×5 列选主元消元
//   5. 热红外多次散射 px_homThermalScatter、方向多次散射 px_homBeamMultiple / px_homSkyMultiple
//   6. 冠层方向反射率 px_canopyReflectance、四组分有效发射率权重 px_thermalWeights
//   7. 土壤含水量发射率 px_soilWetWeight / px_soilEmissivityAtMoisture、Planck 与观测合成 px_planck / px_inversePlanck
// 约定：角度为度；组分顺序 [土壤光照, 土壤阴影, 叶片光照, 叶片阴影]；节点 0 = 土壤、1 = 下层、2 = 上层冠层；
//   状态 3、4 为节点 1、2 的下行半部分；到达通道 2n 从下方、2n+1 从上方到达节点 n。
// 子集约束：不用指针/递归/动态分配/异常/模板/lambda；数组参数用 PX_*_ARR 宏；循环有静态上界。
//   改公式只改这里（GPU、CPU、同化三处同时生效）。
// ==========================================================================
#ifndef PIXEL_CANOPY_H
#define PIXEL_CANOPY_H

#ifdef __cplusplus
// C++：包含方先定义 PX_R（double 或 Ad）、PX_D（double）以及下列数学宏，再包含本文件（见 pixel_kernels.h）。
#define PX_FN inline
#define PX_IN(T) const T&
#define PX_OUT(T) T&
#define PX_INOUT(T) T&
#define PX_IN_ARR(T) const T
#define PX_OUT_ARR(T) T
#define PX_INOUT_ARR(T) T
#else
#define PX_R float
#define PX_D float
#define PX_FN
#define PX_IN(T) in T
#define PX_OUT(T) out T
#define PX_INOUT(T) inout T
#define PX_IN_ARR(T) in T
#define PX_OUT_ARR(T) out T
#define PX_INOUT_ARR(T) inout T
// 与 std::min / max / clamp 相同的取舍规则（相等取第一个；clamp 让 NaN 原样通过）；GLSL 内建 min/max 遇 NaN 未定义。
// 选择较小值，比较不成立时保留左值以匹配 CPU 分支。
float px_min(float a, float b) { return b < a ? b : a; }
// 选择较大值，参数相等时仍保留左值。
float px_max(float a, float b) { return a < b ? b : a; }
// 按顺序检查上下界，比较均不成立时保留原值，包括 NaN。
float px_clamp(float x, float lo, float hi) { return x < lo ? lo : (hi < x ? hi : x); }
// expm1 / log1p：小参数用级数，避免 exp(x)-1、log(1+x) 的相消。
float px_expm1(float x) { return abs(x) < 1e-3 ? x * (1.0 + x * (0.5 + x * (1.0 / 6.0))) : exp(x) - 1.0; }
// 小参数使用三次展开计算 log(1+x)，避免加一时丢失有效位。
float px_log1p(float x) { return abs(x) < 1e-3 ? x * (1.0 - x * (0.5 - x * (1.0 / 3.0))) : log(1.0 + x); }
// 对商向零截断再求余，与 C++ 的 fmod 对齐。
float px_fmod(float x, float y) { return x - y * trunc(x / y); }
// 同时排除 NaN 与正负无穷，供像元质量检查使用。
bool px_isfinite(float x) { return !isnan(x) && !isinf(x); }
#define PX_EXP(x) exp(x)
#define PX_EXPM1(x) px_expm1(x)
#define PX_LOG(x) log(x)
#define PX_LOG1P(x) px_log1p(x)
#define PX_SQRT(x) sqrt(x)
#define PX_MIN(a, b) px_min(a, b)
#define PX_MAX(a, b) px_max(a, b)
#define PX_CLAMP(x, lo, hi) px_clamp(x, lo, hi)
#define PX_VAL(x) (x)
#define PX_ISFINITE(x) px_isfinite(x)
#define PX_DABS(x) abs(x)
#define PX_DCOS(x) cos(x)
#define PX_DSIN(x) sin(x)
#define PX_DTAN(x) tan(x)
#define PX_DACOS(x) acos(x)
#define PX_DSQRT(x) sqrt(x)
#define PX_DEXP(x) exp(x)
#define PX_DLOG(x) log(x)
#define PX_DEXPM1(x) px_expm1(x)
#define PX_DLOG1P(x) px_log1p(x)
#define PX_DFMOD(x, y) px_fmod(x, y)
#define PX_DMIN(a, b) px_min(a, b)
#define PX_DMAX(a, b) px_max(a, b)
#define PX_DCLAMP(x, lo, hi) px_clamp(x, lo, hi)
#define PX_DPOW5(x) ((x) * (x) * (x) * (x) * (x))
#define PX_DSQUARE_POW(x) ((x) * (x))
#define PX_POW4(x) (((x) * (x)) * ((x) * (x)))
// float 下 1e-300 下溢为 0、1e300 上溢为 inf：换成 float 可表示的量级（CPU 双精度保留原值，见 pixel_kernels.h）。
#define PX_TINY 1e-30
#define PX_HUGE 1e30
#define PX_E1_SERIES_EPS 1e-7
#define PX_E1_LENTZ_EPS 1e-7
#define PX_SKIP_ZERO_FACTOR 1
#define PX_ROBUST_LOCAL_AZIMUTH 1
#define PX_E3T(x) px_e3(x)
#define PX_GAUSS_NODE(i) PX_GAUSS64_NODE[i]
#define PX_GAUSS_WEIGHT(i) PX_GAUSS64_WEIGHT[i]
#define PX_NAN uintBitsToFloat(0x7fc00000u)
#endif

#define PX_PI 3.14159265358979323846
#define PX_LEAF_G 0.5          // 叶片投影系数 G（球面叶倾角，与 physics/constants.h kLeafProjection 同值）
#define PX_HOM_NODES 3
#define PX_HOM_STATES 5
// 2026-12-15：坡面直射因子 max(cos i, 0)/cos z 的分母下限 cos 85°（sza 88–89.9° 时迎阳陡坡比值可达数百）。
// 光学（px_opticalPrepareSlope、pixel_structured.h px_structuredOpticalSetup）与 EB 接收面短波（pixel_meteo.h
// pxm_surfaceShortwave）共用这一处定义（pixel_shortwave.h 锥面直射按面积归一、不发散，不用）。
#define PX_SLOPE_SUN_COS_MIN 0.0871557427476582
// 为坡面太阳方向余弦设置下限，避免掠入射时除数趋零。
PX_FN PX_D px_slopeSunCosine(PX_D cosZenith) { return PX_DMAX(cosZenith, PX_D(PX_SLOPE_SUN_COS_MIN)); }

#ifndef __cplusplus
// 64 点 Gauss-Legendre 节点与权重（[-1, 1]，由 canopy.cpp gauss64 同一算法生成；C++ 端运行时计算同一张表）。
const float PX_GAUSS64_NODE[64] = float[64](0.999305042, 0.996340117, 0.991013371, 0.983336254, 0.973326828, 0.961008800, 0.946411375, 0.929569172, 0.910522137, 0.889315446, 0.865999398, 0.840629296, 0.813265315, 0.783972359, 0.752819907, 0.719881850, 0.685236313, 0.648965471, 0.611155355, 0.571895646, 0.531279464, 0.489403146, 0.446366017, 0.402270158, 0.357220158, 0.311322872, 0.264687162, 0.217423644, 0.169644420, 0.121462819, 0.0729931218, 0.0243502927, -0.0243502927, -0.0729931218, -0.121462819, -0.169644420, -0.217423644, -0.264687162, -0.311322872, -0.357220158, -0.402270158, -0.446366017, -0.489403146, -0.531279464, -0.571895646, -0.611155355, -0.648965471, -0.685236313, -0.719881850, -0.752819907, -0.783972359, -0.813265315, -0.840629296, -0.865999398, -0.889315446, -0.910522137, -0.929569172, -0.946411375, -0.961008800, -0.973326828, -0.983336254, -0.991013371, -0.996340117, -0.999305042);
const float PX_GAUSS64_WEIGHT[64] = float[64](0.00178328072, 0.00414703326, 0.00650445797, 0.00884675983, 0.0111681395, 0.0134630479, 0.0157260305, 0.0179517158, 0.0201348232, 0.0222701738, 0.0243527026, 0.0263774697, 0.0283396726, 0.0302346571, 0.0320579284, 0.0338051618, 0.0354722133, 0.0370551285, 0.0385501532, 0.0399537411, 0.0412625632, 0.0424735151, 0.0435837245, 0.0445905582, 0.0454916279, 0.0462847966, 0.0469681828, 0.0475401657, 0.0479993886, 0.0483447622, 0.0485754674, 0.0486909570, 0.0486909570, 0.0485754674, 0.0483447622, 0.0479993886, 0.0475401657, 0.0469681828, 0.0462847966, 0.0454916279, 0.0445905582, 0.0435837245, 0.0424735151, 0.0412625632, 0.0399537411, 0.0385501532, 0.0370551285, 0.0354722133, 0.0338051618, 0.0320579284, 0.0302346571, 0.0283396726, 0.0263774697, 0.0243527026, 0.0222701738, 0.0201348232, 0.0179517158, 0.0157260305, 0.0134630479, 0.0111681395, 0.00884675983, 0.00650445797, 0.00414703326, 0.00178328072);
#endif

// ---------------------------------------------------------------- 角度工具
// 天顶角限幅到 89.999°（避免 tan/cos 在地平线发散）及其余弦。
PX_FN PX_D px_zenith(PX_D angle) { return PX_DMIN(PX_DABS(angle), PX_D(89.999)); }
// 限制天顶角后由度转弧度，计算投影余弦。
PX_FN PX_D px_cosine(PX_D angle) { return PX_DCOS(px_zenith(angle) * PX_D(PX_PI) / PX_D(180.0)); }

// ---------------------------------------------------------------- 四组分比例（canopy.cpp）
// 叶片尺度热点相关（row_closure.leaf_correlation）：两方向重合时 1；hotspot ≤ 0 时 0；否则 (1 − e^−a)/a。
PX_FN PX_D px_leafCorrelation(PX_D hotspot, PX_D sunZenith, PX_D viewZenith, PX_D relativeAzimuth)
{
    PX_D sunTan = PX_DTAN(px_zenith(sunZenith) * PX_D(PX_PI) / PX_D(180.0));
    PX_D viewTan = PX_DTAN(px_zenith(viewZenith) * PX_D(PX_PI) / PX_D(180.0));
    PX_D s = PX_DSIN(relativeAzimuth * PX_D(PX_PI) / PX_D(360.0));
    PX_D separation = PX_DSQRT(PX_DMAX(PX_D(0.0), (viewTan - sunTan) * (viewTan - sunTan) +
        PX_D(4.0) * viewTan * sunTan * PX_DSQUARE_POW(s)));
    if (separation == PX_D(0.0)) return PX_D(1.0);
    if (hotspot <= PX_D(0.0)) return PX_D(0.0);
    PX_D a = separation * PX_D(2.0) / (PX_D(PX_LEAF_G) / px_cosine(sunZenith) + PX_D(PX_LEAF_G) / px_cosine(viewZenith)) / hotspot;
    return -PX_DEXPM1(-a) / a;
}

// 可见光照叶片比例的两层近似（hotspot.two_layer_sunlit_leaf，均质冠层 c = 0）。
PX_FN PX_R px_twoLayerSunlitLeaf(PX_IN(PX_R) lai, PX_IN(PX_R) viewGap, PX_IN(PX_R) sunGap, PX_IN(PX_R) sunlitSoil)
{
    PX_R pv = PX_CLAMP(viewGap, 1e-12, 1.0);
    PX_R ps = PX_CLAMP(sunGap, 1e-12, 1.0);
    PX_R pss = PX_MAX(sunlitSoil, PX_TINY);
    PX_R kv = -PX_LOG(pv) / lai;
    PX_R ks = -PX_LOG(ps) / lai;
    PX_R overlap = PX_CLAMP(PX_LOG(pss / (pv * ps)) / lai, PX_R(0.0), PX_MIN(kv, ks));
    PX_R index = PX_MAX(0.82 - 0.08 * lai, 0.02);
    PX_R upper = PX_SQRT((-PX_LOG(PX_R(1.0) - (PX_R(1.0) - pv) * index) / PX_MAX(kv * lai, 1e-12)) *
                         (-PX_LOG(PX_R(1.0) - (PX_R(1.0) - ps) * index) / PX_MAX(ks * lai, 1e-12)));
    PX_R laiUpper = lai * upper;
    PX_R laiBottom = lai * (PX_R(1.0) - upper);
    PX_R litBackground = PX_EXP(-(ks + kv - overlap) * laiUpper);
    PX_R litBottom = PX_R(1.0) - PX_EXP(-overlap * laiBottom);
    return PX_CLAMP(PX_R(1.0) - PX_EXP(-kv * laiUpper) + litBottom * litBackground, PX_R(0.0), PX_R(1.0) - pv);
}

struct PxFour {
    PX_R soilSun;
    PX_R soilShade;
    PX_R leafSun;
    PX_R leafShade;
};

// 四组分可见面积比例（TiRT 标准均质闭合）；lai ≤ 0 时全部为光照土壤。
PX_FN PxFour px_canopyFractions(PX_IN(PX_R) lai, PX_D hotspot, PX_D sunZenith, PX_D viewZenith, PX_D relativeAzimuth)
{
    PxFour result;
    result.soilSun = PX_R(0.0);
    result.soilShade = PX_R(0.0);
    result.leafSun = PX_R(0.0);
    result.leafShade = PX_R(0.0);
    if (!(lai > 0.0)) { result.soilSun = PX_R(1.0); return result; }
    PX_D muS = PX_DMAX(px_cosine(sunZenith), PX_D(1e-6));
    PX_D muV = PX_DMAX(px_cosine(viewZenith), PX_D(1e-6));
    PX_D ks = PX_D(PX_LEAF_G) / muS;
    PX_D kv = PX_D(PX_LEAF_G) / muV;
    PX_R gs = PX_EXP(-ks * lai);
    PX_R gv = PX_EXP(-kv * lai);
    PX_R ts = ks * lai;
    PX_R tv = kv * lai;
    PX_D correlation = px_leafCorrelation(hotspot, sunZenith, viewZenith, relativeAzimuth);
    PX_R shared_ = PX_MIN(PX_MIN(tv, ts), PX_SQRT(tv * ts) * correlation);
    PX_R joint = PX_EXP(-(ts + tv - shared_));  // 观测可见的光照土壤
    PX_R leafSun = px_twoLayerSunlitLeaf(lai, gv, gs, joint);
    result.soilSun = PX_CLAMP(joint, PX_R(0.0), gv);
    result.soilShade = PX_MAX(0.0, gv - result.soilSun);
    result.leafSun = PX_CLAMP(leafSun, PX_R(0.0), PX_MAX(0.0, PX_R(1.0) - gv));
    result.leafShade = PX_MAX(0.0, PX_R(1.0) - gv - result.leafSun);
    return result;
}

// ---------------------------------------------------------------- 一次散射（canopy.cpp）
// Verhoef 体散射函数（TiRT rt_transfer.volscatt），叶倾角 tilt（度）下的前向/后向散射因子。
PX_FN void px_volumeScattering(PX_D sunZenith, PX_D viewZenith, PX_D relativeAzimuth, PX_D tilt,
                               PX_OUT(PX_D) forward, PX_OUT(PX_D) backward)
{
    PX_D pi = PX_D(PX_PI);
    PX_D costS = PX_DCOS(sunZenith * pi / PX_D(180.0));
    PX_D costO = PX_DCOS(viewZenith * pi / PX_D(180.0));
    PX_D sintS = PX_DSIN(sunZenith * pi / PX_D(180.0));
    PX_D sintO = PX_DSIN(viewZenith * pi / PX_D(180.0));
    PX_D costL = PX_DCOS(tilt * pi / PX_D(180.0));
    PX_D sintL = PX_DSIN(tilt * pi / PX_D(180.0));
    PX_D cosRaa = PX_DCOS(relativeAzimuth * pi / PX_D(180.0));
    PX_D cs = costL * costS;
    PX_D co = costL * costO;
    PX_D ss = sintL * sintS;
    PX_D so = sintL * sintO;
    PX_D cosBts = PX_DABS(ss) > PX_D(1e-6) ? -cs / ss : PX_D(5.0);
    PX_D cosBto = PX_DABS(so) > PX_D(1e-6) ? -co / so : PX_D(5.0);
    PX_D bts;
    PX_D ds;
    PX_D bto;
    PX_D dos;
    if (PX_DABS(cosBts) < PX_D(1.0)) { bts = PX_DACOS(cosBts); ds = ss; }
    else { bts = pi; ds = cs; }
    if (PX_DABS(cosBto) < PX_D(1.0)) { bto = PX_DACOS(cosBto); dos = so; }
    else if (viewZenith < PX_D(90.0)) { bto = pi; dos = co; }
    else { bto = PX_D(0.0); dos = -co; }
    PX_D btran1 = PX_DABS(bts - bto);
    PX_D btran2 = pi - PX_DABS(bts + bto - pi);
    PX_D raa = pi / PX_D(180.0) * PX_DABS(relativeAzimuth);
    PX_D bt1;
    PX_D bt2;
    PX_D bt3;
    if (raa <= btran1) { bt1 = raa; bt2 = btran1; bt3 = btran2; }
    else if (raa <= btran2) { bt1 = btran1; bt2 = raa; bt3 = btran2; }
    else { bt1 = btran1; bt2 = btran2; bt3 = raa; }
    PX_D t1 = PX_D(2.0) * cs * co + ss * so * cosRaa;
    PX_D t2 = bt2 > PX_D(0.0) ? PX_DSIN(bt2) * (PX_D(2.0) * ds * dos + ss * so * PX_DCOS(bt1) * PX_DCOS(bt3)) : PX_D(0.0);
    backward = PX_DMAX(((pi - bt2) * t1 + t2) / (PX_D(2.0) * pi * pi), PX_D(0.0));
    forward = PX_DMAX((-bt2 * t1 + t2) / (PX_D(2.0) * pi * pi), PX_D(0.0));
}

struct PxSpherical {
    PX_D ks;
    PX_D ko;
    PX_D sob;
    PX_D sof;
};

// 球面叶倾角分布的一次散射系数（TiRT vnir.spherical_coefficients）：ks、ko = 0.5/cos，sob、sof 为 64 点 Gauss 积分。
PX_FN PxSpherical px_sphericalCoefficients(PX_D sunZenith, PX_D viewZenith, PX_D relativeAzimuth)
{
    PxSpherical result;
    PX_D pi = PX_D(PX_PI);
    PX_D cs = PX_DMAX(PX_DCOS(sunZenith * pi / PX_D(180.0)), PX_D(1e-6));
    PX_D cv = PX_DMAX(PX_DCOS(viewZenith * pi / PX_D(180.0)), PX_D(1e-6));
    result.ks = PX_D(0.5) / cs;
    result.ko = PX_D(0.5) / cv;
    result.sob = PX_D(0.0);
    result.sof = PX_D(0.0);
    for (int i = 0; i < 64; ++i) {
        PX_D mu = PX_D(0.5) * (PX_GAUSS_NODE(i) + PX_D(1.0));
        PX_D weight = PX_D(0.5) * PX_GAUSS_WEIGHT(i);
        PX_D tilt = PX_DACOS(PX_DMIN(mu, PX_D(1.0))) * PX_D(180.0) / pi;
        PX_D forward = PX_D(0.0);
        PX_D backward = PX_D(0.0);
        px_volumeScattering(sunZenith, viewZenith, relativeAzimuth, tilt, forward, backward);
        result.sob += weight * pi * backward / (cs * cv);
        result.sof += weight * pi * forward / (cs * cv);
    }
    return result;
}

// ---------------------------------------------------------------- hom3 节点辐射度（radiosity.cpp）
// E1(x)，x > 0：x ≤ 1 用级数，否则 Lentz 连分式。
PX_FN PX_D px_e1(PX_D x)
{
    if (!(x > PX_D(0.0))) return PX_D(PX_HUGE);
    if (x <= PX_D(1.0)) {
        PX_D sum = PX_D(-0.57721566490153286) - PX_DLOG(x);
        PX_D power = PX_D(1.0);
        for (int k = 1; k <= 80; ++k) {
            power *= x / PX_D(k);
            PX_D term = power / PX_D(k);
            sum += (k % 2 == 1) ? term : -term;
            if (PX_DABS(term) < PX_D(PX_E1_SERIES_EPS) * PX_DABS(sum)) break;
        }
        return sum;
    }
    PX_D b = x + PX_D(1.0);
    PX_D c = PX_D(PX_HUGE);
    PX_D d = PX_D(1.0) / b;
    PX_D h = d;
    for (int i = 1; i <= 200; ++i) {
        PX_D a = -PX_D(i) * PX_D(i);
        b += PX_D(2.0);
        d = PX_D(1.0) / (a * d + b);
        c = b + a / c;
        PX_D delta = c * d;
        h *= delta;
        if (PX_DABS(delta - PX_D(1.0)) < PX_D(PX_E1_LENTZ_EPS)) break;
    }
    return h * PX_DEXP(-x);
}

// E3(x) = 0.5·[e^−x (1 − x) + x² E1(x)]；x ≤ 0 时 0.5。
PX_FN PX_D px_e3(PX_D x)
{
    if (!(x > PX_D(0.0))) return PX_D(0.5);
    return PX_D(0.5) * (PX_DEXP(-x) * (PX_D(1.0) - x) + x * x * px_e1(x));
}

// hom3 节点几何（由 LAI 构造）：容量、交换因子、逃逸概率、到达矩阵 arrive[状态][到达通道]、辐亮度系数。
// 节点 0 为土壤；冠层节点 1、2 的下行状态为 3、4（px_homDown）。
struct PxHom {
    PX_R capacity[PX_HOM_NODES];
    PX_R factors[PX_HOM_NODES][PX_HOM_NODES];
    PX_R escape[PX_HOM_NODES];
    PX_R arrive[PX_HOM_STATES][2 * PX_HOM_NODES];
    PX_R radiance[PX_HOM_STATES];
};

// 均匀冠层节点零代表土壤，其他节点为叶层。
PX_FN bool px_homSoil(int node) { return node == 0; }
// 将两层叶片映射到向下辐射状态，土壤没有对应状态。
PX_FN int px_homDown(int node) { return node == 1 ? 3 : (node == 2 ? 4 : -1); }

// 漫射截获 X(τ) = 1 − 2 E3(τ)。
PX_FN PX_R px_intercept(PX_IN(PX_R) opticalDepth) { return PX_R(1.0) - 2.0 * PX_E3T(opticalDepth); }

// 把非负 LAI 均分为两层，预计算土壤和叶层之间的辐射交换。
PX_FN PxHom px_homBuild(PX_IN(PX_R) lai)
{
    PxHom h;
    PX_R area = PX_MAX(lai, 0.0);
    PX_R tau = PX_LEAF_G * area / 2.0;  // 两层等厚
    h.capacity[0] = PX_R(1.0);
    h.capacity[1] = 4.0 * tau;
    h.capacity[2] = h.capacity[1];
    PX_R exchange[PX_HOM_NODES][PX_HOM_NODES];
    for (int i = 0; i < PX_HOM_NODES; ++i)
        for (int j = 0; j < PX_HOM_NODES; ++j) exchange[i][j] = PX_R(0.0);
    for (int i = 1; i < PX_HOM_NODES; ++i) {
        for (int j = 1; j < PX_HOM_NODES; ++j) {
            if (i == j) exchange[i][j] = 4.0 * tau - 2.0 * px_intercept(tau);
            else if (abs(i - j) == 1) exchange[i][j] = 2.0 * px_intercept(tau) - px_intercept(2.0 * tau);
            else {
                int gap = abs(i - j) - 1;
                exchange[i][j] = (px_intercept(PX_D(gap + 1) * tau) - px_intercept(PX_D(gap) * tau)) -
                                 (px_intercept(PX_D(gap + 2) * tau) - px_intercept(PX_D(gap + 1) * tau));
            }
        }
        PX_R below = PX_D(i - 1) * tau;
        exchange[0][i] = px_intercept(below + tau) - px_intercept(below);
        exchange[i][0] = exchange[0][i];
    }
    for (int row = 0; row < PX_HOM_NODES; ++row)
        for (int column = 0; column < PX_HOM_NODES; ++column)
            h.factors[row][column] = h.capacity[row] > 0.0 ? exchange[row][column] / h.capacity[row] : PX_R(0.0);
    for (int node = 0; node < PX_HOM_NODES; ++node) {
        PX_R sum = PX_R(0.0);
        for (int other = 0; other < PX_HOM_NODES; ++other) sum += h.factors[node][other];
        h.escape[node] = PX_CLAMP(PX_R(1.0) - sum, 0.0, 1.0);
    }
    for (int state = 0; state < PX_HOM_STATES; ++state)
        for (int arrival = 0; arrival < 2 * PX_HOM_NODES; ++arrival) h.arrive[state][arrival] = PX_R(0.0);
    for (int node = 0; node < PX_HOM_NODES; ++node) {
        if (px_homSoil(node)) {
            for (int other = 0; other < PX_HOM_NODES; ++other) h.arrive[node][2 * other] = h.factors[node][other];
            continue;
        }
        PX_R higher = PX_R(0.0);
        PX_R lower = PX_R(0.0);
        int down = px_homDown(node);
        for (int other = 0; other < PX_HOM_NODES; ++other) {
            if (other > node) { h.arrive[node][2 * other] = 2.0 * h.factors[node][other]; higher += h.factors[node][other]; }
            else if (other < node) { h.arrive[down][2 * other + 1] = 2.0 * h.factors[node][other]; lower += h.factors[node][other]; }
        }
        h.arrive[node][2 * node] = PX_MAX(0.0, PX_R(1.0) - 2.0 * (higher + h.escape[node]));
        h.arrive[down][2 * node + 1] = PX_MAX(0.0, PX_R(1.0) - 2.0 * lower);
    }
    for (int state = 0; state < PX_HOM_STATES; ++state) h.radiance[state] = PX_R(0.0);
    for (int node = 0; node < PX_HOM_NODES; ++node)
        h.radiance[node] = h.capacity[node] > 0.0 ? PX_R(px_homSoil(node) ? 1.0 : 2.0) / (PX_PI * h.capacity[node]) : PX_R(0.0);
    return h;
}

// 自上而下到达各节点的份额：parts[0] 土壤缝隙率，parts[1]、parts[2] 下层/上层截获。
PX_FN void px_homSplit(PX_IN(PxHom) h, PX_D zenithDeg, PX_OUT_ARR(PX_R) parts[PX_HOM_NODES])
{
    PX_D cosine = PX_DMAX(px_cosine(zenithDeg), PX_D(1e-6));
    PX_R opticalDepth = PX_LEAF_G * h.capacity[1] / cosine;  // capacity[1] = LAI
    PX_R halfDepth = 0.5 * opticalDepth;
    PX_R top = PX_R(1.0) - PX_EXP(-halfDepth);
    parts[0] = PX_EXP(-opticalDepth);
    parts[1] = PX_EXP(-halfDepth) * top;
    parts[2] = top;
}

// 散射矩阵 scatter[状态][到达通道]：土壤各向同性反射；冠层从下方到达 → 上行取 forward、下行取 back，从上方相反。
PX_FN void px_homScatter(PX_IN(PX_R) soilAlbedo, PX_IN(PX_R) back, PX_IN(PX_R) forward,
                         PX_OUT_ARR(PX_R) scatter[PX_HOM_STATES][2 * PX_HOM_NODES])
{
    for (int state = 0; state < PX_HOM_STATES; ++state)
        for (int arrival = 0; arrival < 2 * PX_HOM_NODES; ++arrival) scatter[state][arrival] = PX_R(0.0);
    for (int node = 0; node < PX_HOM_NODES; ++node) {
        if (px_homSoil(node)) {
            scatter[node][2 * node] = soilAlbedo;
            scatter[node][2 * node + 1] = soilAlbedo;
        } else {
            scatter[node][2 * node] = forward;
            scatter[node][2 * node + 1] = back;
            int down = px_homDown(node);
            scatter[down][2 * node] = back;
            scatter[down][2 * node + 1] = forward;
        }
    }
}

// 系统矩阵 I − scatter × arrive。
PX_FN void px_homSystem(PX_IN(PxHom) h, PX_IN_ARR(PX_R) scatter[PX_HOM_STATES][2 * PX_HOM_NODES],
                        PX_OUT_ARR(PX_R) matrix[PX_HOM_STATES][PX_HOM_STATES])
{
    for (int row = 0; row < PX_HOM_STATES; ++row)
        for (int column = 0; column < PX_HOM_STATES; ++column) {
            PX_R transfer = PX_R(0.0);
            for (int arrival = 0; arrival < 2 * PX_HOM_NODES; ++arrival) transfer += scatter[row][arrival] * h.arrive[column][arrival];
            matrix[row][column] = PX_R(row == column ? 1.0 : 0.0) - transfer;
        }
}

// 5×5 列选主元高斯消元，b 为 5×columns（≤ 4）的右端项，被解覆盖；对角元 |·| < 1e-12 的列/行跳过（奇异保护）。
PX_FN void px_solve5(PX_INOUT_ARR(PX_R) a[PX_HOM_STATES][PX_HOM_STATES], PX_INOUT_ARR(PX_R) b[PX_HOM_STATES][4], int columns)
{
    for (int column = 0; column < PX_HOM_STATES; ++column) {
        int pivot = column;
        for (int row = column + 1; row < PX_HOM_STATES; ++row)
            if (PX_DABS(PX_VAL(a[row][column])) > PX_DABS(PX_VAL(a[pivot][column]))) pivot = row;
        if (pivot != column) {
            for (int k = 0; k < PX_HOM_STATES; ++k) { PX_R t = a[column][k]; a[column][k] = a[pivot][k]; a[pivot][k] = t; }
            for (int k = 0; k < columns; ++k) { PX_R t = b[column][k]; b[column][k] = b[pivot][k]; b[pivot][k] = t; }
        }
        PX_R diagonal = a[column][column];
        if (PX_DABS(PX_VAL(diagonal)) < PX_D(1e-12)) continue;
        for (int row = column + 1; row < PX_HOM_STATES; ++row) {
            PX_R factor = a[row][column] / diagonal;
#if PX_SKIP_ZERO_FACTOR
            if (factor == 0.0) continue;
#endif
            for (int k = column; k < PX_HOM_STATES; ++k) a[row][k] -= factor * a[column][k];
            for (int k = 0; k < columns; ++k) b[row][k] -= factor * b[column][k];
        }
    }
    for (int row = PX_HOM_STATES - 1; row >= 0; --row) {
        PX_R diagonal = a[row][row];
        if (PX_DABS(PX_VAL(diagonal)) < PX_D(1e-12)) continue;
        for (int k = 0; k < columns; ++k) {
            PX_R value = b[row][k];
            for (int column = row + 1; column < PX_HOM_STATES; ++column) value -= a[row][column] * b[column][k];
            b[row][k] = value / diagonal;
        }
    }
}

// 各状态在观测方向上的可见权重（只有节点出射状态 0..2 被看到）。
PX_FN void px_homLanding(PX_IN(PxHom) h, PX_IN_ARR(PX_R) fractions[PX_HOM_NODES], PX_OUT_ARR(PX_R) seen[PX_HOM_STATES])
{
    for (int state = 0; state < PX_HOM_STATES; ++state) seen[state] = PX_R(0.0);
    for (int node = 0; node < PX_HOM_NODES; ++node) seen[node] = fractions[node] * h.radiance[node];
}

// 热红外各组分在观测方向上的多次散射有效发射率增量（homThermalScatter）。
PX_FN PxFour px_homThermalScatter(PX_IN(PxHom) h, PX_IN(PX_R) leafEmissivity, PX_IN(PX_R) soilEmissivity,
                                  PX_D viewZenithDeg, PX_D sunZenithDeg)
{
    PX_R view[PX_HOM_NODES];
    PX_R sun[PX_HOM_NODES];
    px_homSplit(h, viewZenithDeg, view);
    px_homSplit(h, sunZenithDeg, sun);
    PX_D kSun = PX_D(PX_LEAF_G) / PX_DMAX(px_cosine(sunZenithDeg), PX_D(1e-6));
    PX_R sunlit[PX_HOM_NODES];
    for (int node = 0; node < PX_HOM_NODES; ++node) {
        if (px_homSoil(node)) sunlit[node] = sun[node];
        else {
            PX_R leafArea = h.capacity[node] / (4.0 * PX_LEAF_G);
            sunlit[node] = leafArea > 0.0 ? sun[node] / (kSun * leafArea) : PX_R(0.0);
        }
        sunlit[node] = PX_CLAMP(sunlit[node], 0.0, 1.0);
    }
    PX_R source[PX_HOM_NODES][4];
    for (int node = 0; node < PX_HOM_NODES; ++node)
        for (int c = 0; c < 4; ++c) source[node][c] = PX_R(0.0);
    for (int node = 0; node < PX_HOM_NODES; ++node) {
        if (px_homSoil(node)) {
            source[node][0] = soilEmissivity * sunlit[node];
            source[node][1] = soilEmissivity * (PX_R(1.0) - sunlit[node]);
        } else {
            source[node][2] = leafEmissivity * sunlit[node];
            source[node][3] = leafEmissivity * (PX_R(1.0) - sunlit[node]);
        }
    }
    PX_R emitted[PX_HOM_STATES][4];
    for (int state = 0; state < PX_HOM_STATES; ++state)
        for (int c = 0; c < 4; ++c) emitted[state][c] = PX_R(0.0);
    for (int node = 0; node < PX_HOM_NODES; ++node)
        for (int component = 0; component < 4; ++component) {
            PX_R power = PX_PI * h.capacity[node] * source[node][component];
            if (px_homSoil(node)) emitted[node][component] = power;
            else {
                emitted[node][component] = 0.5 * power;
                emitted[px_homDown(node)][component] = 0.5 * power;
            }
        }
    PX_R scatter[PX_HOM_STATES][2 * PX_HOM_NODES];
    px_homScatter(PX_R(1.0) - soilEmissivity, 2.0 * (PX_R(1.0) - leafEmissivity) / 3.0, (PX_R(1.0) - leafEmissivity) / 3.0, scatter);
    PX_R rhs[PX_HOM_STATES][4];
    for (int state = 0; state < PX_HOM_STATES; ++state)
        for (int component = 0; component < 4; ++component) rhs[state][component] = emitted[state][component];
    PX_R matrix[PX_HOM_STATES][PX_HOM_STATES];
    px_homSystem(h, scatter, matrix);
    px_solve5(matrix, rhs, 4);
    PX_R seen[PX_HOM_STATES];
    px_homLanding(h, view, seen);
    PX_R values[4];
    for (int component = 0; component < 4; ++component) {
        PX_R value = PX_R(0.0);
        for (int state = 0; state < PX_HOM_STATES; ++state) value += seen[state] * (rhs[state][component] - emitted[state][component]);
        values[component] = value;
    }
    PxFour result;
    result.soilSun = values[0];
    result.soilShade = values[1];
    result.leafSun = values[2];
    result.leafShade = values[3];
    return result;
}

struct PxMultiple {
    PX_R canopy;
    PX_R soil;
};

// 太阳光束的二阶及以上多次散射沿视线方向的冠层/土壤贡献（单位光束）。
PX_FN PxMultiple px_homBeamMultiple(PX_IN(PxHom) h, PX_IN(PX_R) soilAlbedo, PX_D leafRho, PX_D leafTau,
                                    PX_D sunZenithDeg, PX_D viewZenithDeg)
{
    PxMultiple result;
    result.canopy = PX_R(0.0);
    result.soil = PX_R(0.0);
    if (!(h.capacity[1] > 0.0)) return result;
    PX_R view[PX_HOM_NODES];
    PX_R sun[PX_HOM_NODES];
    px_homSplit(h, viewZenithDeg, view);
    px_homSplit(h, sunZenithDeg, sun);
    PX_R scatter[PX_HOM_STATES][2 * PX_HOM_NODES];
    px_homScatter(soilAlbedo, PX_R((PX_D(2.0) * leafRho + leafTau) / PX_D(3.0)), PX_R((leafRho + PX_D(2.0) * leafTau) / PX_D(3.0)), scatter);
    PX_R first[PX_HOM_STATES];
    PX_R rhs[PX_HOM_STATES][4];
    for (int state = 0; state < PX_HOM_STATES; ++state) {
        first[state] = PX_R(0.0);
        for (int c = 0; c < 4; ++c) rhs[state][c] = PX_R(0.0);
    }
    for (int state = 0; state < PX_HOM_STATES; ++state)
        for (int node = 0; node < PX_HOM_NODES; ++node) first[state] += scatter[state][2 * node + 1] * sun[node];
    for (int state = 0; state < PX_HOM_STATES; ++state) rhs[state][0] = first[state];
    PX_R matrix[PX_HOM_STATES][PX_HOM_STATES];
    px_homSystem(h, scatter, matrix);
    px_solve5(matrix, rhs, 1);
    PX_R seen[PX_HOM_STATES];
    px_homLanding(h, view, seen);
    for (int state = 0; state < PX_HOM_NODES; ++state) {
        PX_R difference = rhs[state][0] - first[state];
        if (px_homSoil(state)) result.soil += PX_PI * seen[state] * difference;
        else result.canopy += PX_PI * seen[state] * difference;
    }
    return result;
}

// 单位各向同性天空辐照的全阶多次散射沿视线方向的冠层/土壤贡献。
PX_FN PxMultiple px_homSkyMultiple(PX_IN(PxHom) h, PX_IN(PX_R) soilAlbedo, PX_D leafRho, PX_D leafTau, PX_D viewZenithDeg)
{
    PxMultiple result;
    result.canopy = PX_R(0.0);
    result.soil = PX_R(0.0);
    if (!(h.capacity[1] > 0.0)) return result;
    PX_R view[PX_HOM_NODES];
    px_homSplit(h, viewZenithDeg, view);
    PX_R scatter[PX_HOM_STATES][2 * PX_HOM_NODES];
    px_homScatter(soilAlbedo, PX_R((PX_D(2.0) * leafRho + leafTau) / PX_D(3.0)), PX_R((leafRho + PX_D(2.0) * leafTau) / PX_D(3.0)), scatter);
    PX_R sky[PX_HOM_NODES];
    PX_R total = PX_R(0.0);
    for (int node = 0; node < PX_HOM_NODES; ++node) { sky[node] = h.escape[node] * h.capacity[node]; total += sky[node]; }
    if (!(total > 0.0)) return result;
    PX_R rhs[PX_HOM_STATES][4];
    for (int state = 0; state < PX_HOM_STATES; ++state)
        for (int c = 0; c < 4; ++c) rhs[state][c] = PX_R(0.0);
    for (int state = 0; state < PX_HOM_STATES; ++state)
        for (int node = 0; node < PX_HOM_NODES; ++node) rhs[state][0] += scatter[state][2 * node + 1] * (sky[node] / total);
    PX_R matrix[PX_HOM_STATES][PX_HOM_STATES];
    px_homSystem(h, scatter, matrix);
    px_solve5(matrix, rhs, 1);
    PX_R seen[PX_HOM_STATES];
    px_homLanding(h, view, seen);
    for (int state = 0; state < PX_HOM_NODES; ++state) {
        if (px_homSoil(state)) result.soil += PX_PI * seen[state] * rhs[state][0];
        else result.canopy += PX_PI * seen[state] * rhs[state][0];
    }
    return result;
}

// 单组到达（可加各状态的发射源）的全阶吸收（radiosity.cpp absorbed）：first = 外部到达的未散射吸收，total = 散射场的吸收
// （全阶 = first + total，每单位地面）。scatter 由调用方按该波段的土壤反照率与叶片 back / forward 填好。
PX_FN void px_homAbsorbedScatter(PX_IN(PxHom) h, PX_IN_ARR(PX_R) scatter[PX_HOM_STATES][2 * PX_HOM_NODES], PX_IN(PX_R) soilAlbedo,
                                 PX_IN(PX_R) leafRho, PX_IN(PX_R) leafTau, PX_IN_ARR(PX_R) arrivals[2 * PX_HOM_NODES],
                                 PX_IN_ARR(PX_R) sources[PX_HOM_STATES], bool hasSources, PX_OUT_ARR(PX_R) first[PX_HOM_NODES],
                                 PX_OUT_ARR(PX_R) total[PX_HOM_NODES])
{
    PX_R rhs[PX_HOM_STATES][4];
    for (int state = 0; state < PX_HOM_STATES; ++state) {
        for (int c = 0; c < 4; ++c) rhs[state][c] = PX_R(0.0);
        PX_R value = hasSources ? sources[state] : PX_R(0.0);
        for (int arrival = 0; arrival < 2 * PX_HOM_NODES; ++arrival) value += scatter[state][arrival] * arrivals[arrival];
        rhs[state][0] = value;
    }
    PX_R matrix[PX_HOM_STATES][PX_HOM_STATES];
    px_homSystem(h, scatter, matrix);
    px_solve5(matrix, rhs, 1);
    for (int node = 0; node < PX_HOM_NODES; ++node) {
        PX_R absorptivity = px_homSoil(node) ? PX_R(1.0) - soilAlbedo : PX_R(1.0) - leafRho - leafTau;
        first[node] = (arrivals[2 * node] + arrivals[2 * node + 1]) * absorptivity;
        PX_R incident = PX_R(0.0);
        for (int state = 0; state < PX_HOM_STATES; ++state)
            incident += rhs[state][0] * (h.arrive[state][2 * node] + h.arrive[state][2 * node + 1]);
        total[node] = incident * absorptivity;
    }
}

// 短波（或含发射源）的全阶吸收（radiosity.cpp homAbsorbed）：叶片 ρ / τ 拆成 back = (2ρ + τ)/3、forward = (ρ + 2τ)/3。
PX_FN void px_homAbsorbed(PX_IN(PxHom) h, PX_IN(PX_R) soilAlbedo, PX_IN(PX_R) leafRho, PX_IN(PX_R) leafTau,
                          PX_IN_ARR(PX_R) arrivals[2 * PX_HOM_NODES], PX_IN_ARR(PX_R) sources[PX_HOM_STATES], bool hasSources,
                          PX_OUT_ARR(PX_R) first[PX_HOM_NODES], PX_OUT_ARR(PX_R) total[PX_HOM_NODES])
{
    PX_R scatter[PX_HOM_STATES][2 * PX_HOM_NODES];
    px_homScatter(soilAlbedo, (2.0 * leafRho + leafTau) / 3.0, (leafRho + 2.0 * leafTau) / 3.0, scatter);
    px_homAbsorbedScatter(h, scatter, soilAlbedo, leafRho, leafTau, arrivals, sources, hasSources, first, total);
}

// 长波全阶吸收（radiosity.cpp homLongwave，TiRT tirteb_radiation.longwave）：天空下行 sky 与各节点在四组分温度下的发射，
// 返回每单位组分面积的吸收（W m-2）。sigma 为 Stefan–Boltzmann 常数（能量平衡取引擎值；GPU 的线性算子取 1、温度取 0 / 1，
// 即逐列的单位 σT⁴）。
PX_FN PxFour px_homLongwave(PX_IN(PxHom) h, PX_IN(PX_R) leafEmissivity, PX_IN(PX_R) soilEmissivity, PX_D sky,
                            PX_IN(PX_R) soilSunlitTemperature, PX_IN(PX_R) soilShadedTemperature, PX_IN(PX_R) leafSunlitTemperature,
                            PX_IN(PX_R) leafShadedTemperature, PX_D sunZenithDeg, bool sunlit, PX_D sigma)
{
    bool lit = sunlit && sunZenithDeg < 90.0;
    PX_R sun[PX_HOM_NODES];
    for (int node = 0; node < PX_HOM_NODES; ++node) sun[node] = PX_R(0.0);
    if (lit) px_homSplit(h, sunZenithDeg, sun);
    PX_D extinction = PX_D(PX_LEAF_G) / PX_DMAX(px_cosine(PX_DMIN(sunZenithDeg, PX_D(85.0))), PX_D(1e-6));
    PX_R area[PX_HOM_NODES];
    PX_R sunlitArea[PX_HOM_NODES];
    for (int node = 0; node < PX_HOM_NODES; ++node) {
        area[node] = px_homSoil(node) ? h.capacity[node] : h.capacity[node] / (4.0 * PX_LEAF_G);
        sunlitArea[node] = lit ? PX_MIN(px_homSoil(node) ? sun[node] : sun[node] / extinction, area[node]) : PX_R(0.0);
    }
    PX_R exitance[PX_HOM_NODES];
    for (int node = 0; node < PX_HOM_NODES; ++node) {
        PX_R share = area[node] > 0.0 ? sunlitArea[node] / area[node] : PX_R(0.0);
        PX_R sunTemperature = px_homSoil(node) ? soilSunlitTemperature : leafSunlitTemperature;
        PX_R shadeTemperature = px_homSoil(node) ? soilShadedTemperature : leafShadedTemperature;
        PX_R emissivity = px_homSoil(node) ? soilEmissivity : leafEmissivity;
        PX_R meanFourthPower = share * PX_POW4(sunTemperature) + (PX_R(1.0) - share) * PX_POW4(shadeTemperature);
        exitance[node] = emissivity * meanFourthPower * sigma / PX_PI;
    }
    PX_R sources[PX_HOM_STATES];
    for (int state = 0; state < PX_HOM_STATES; ++state) sources[state] = PX_R(0.0);
    for (int node = 0; node < PX_HOM_NODES; ++node) {
        PX_R power = PX_PI * h.capacity[node] * exitance[node];
        if (px_homSoil(node)) sources[node] = power;
        else {
            sources[node] = 0.5 * power;
            sources[px_homDown(node)] = 0.5 * power;
        }
    }
    PX_R skyPower[PX_HOM_NODES];
    PX_R skySum = PX_R(0.0);
    for (int node = 0; node < PX_HOM_NODES; ++node) { skyPower[node] = h.escape[node] * h.capacity[node]; skySum += skyPower[node]; }
    PX_R arrivals[2 * PX_HOM_NODES];
    for (int k = 0; k < 2 * PX_HOM_NODES; ++k) arrivals[k] = PX_R(0.0);
    for (int node = 0; node < PX_HOM_NODES; ++node)
        if (skySum > 0.0) arrivals[2 * node + 1] = sky * skyPower[node] / skySum;
    PX_R scatter[PX_HOM_STATES][2 * PX_HOM_NODES];
    px_homScatter(PX_R(1.0) - soilEmissivity, 2.0 * (PX_R(1.0) - leafEmissivity) / 3.0, (PX_R(1.0) - leafEmissivity) / 3.0, scatter);
    PX_R first[PX_HOM_NODES];
    PX_R total[PX_HOM_NODES];
    px_homAbsorbedScatter(h, scatter, PX_R(1.0) - soilEmissivity, PX_R(1.0) - leafEmissivity, PX_R(0.0), arrivals, sources, true, first, total);
    PX_R mean[4];
    for (int k = 0; k < 4; ++k) {
        bool soilMask = k < 2;
        bool sunlitPart = k == 0 || k == 2;
        PX_R weightSum = PX_R(0.0);
        for (int node = 0; node < PX_HOM_NODES; ++node) {
            if (px_homSoil(node) != soilMask || !(area[node] > 0.0)) continue;
            weightSum += sunlitPart ? sunlitArea[node] : (area[node] - sunlitArea[node]);
        }
        bool fallback = !(weightSum > 1e-12);
        PX_R sum = PX_R(0.0);
        PX_R normalizer = PX_R(0.0);
        for (int node = 0; node < PX_HOM_NODES; ++node) {
            if (px_homSoil(node) != soilMask || !(area[node] > 0.0)) continue;
            PX_R weight = fallback ? area[node] : (sunlitPart ? sunlitArea[node] : (area[node] - sunlitArea[node]));
            sum += (first[node] + total[node]) / area[node] * weight;
            normalizer += weight;
        }
        mean[k] = normalizer > 0.0 ? sum / normalizer : PX_R(0.0);
    }
    PxFour result;
    result.soilSun = mean[0];
    result.soilShade = mean[1];
    result.leafSun = mean[2];
    result.leafShade = mean[3];
    return result;
}

// ---------------------------------------------------------------- 冠层方向反射率与热红外权重
// 冠层方向反射率中与波段无关的部分（四组分比例、一次散射系数、hom3 节点）每像元只算一次，各波段只做依赖 ρ/τ 的求解。
struct PxOpticalPre {
    PxFour parts;
    PxSpherical coefficients;
    PxHom nodes;
    PX_D direct;
    PX_D diffuse;
    PX_D sunZenith;
    PX_D viewZenith;
    bool canopy;  // lai > 1e-10：否则只有土壤
    bool facing;  // false = 坡面背向传感器（光学结果为 NaN）
};

// 预计算与波长无关的直散比例及观测几何，供多个光学波段复用。
PX_FN PxOpticalPre px_opticalPrepare(PX_IN(PX_R) lai, PX_D hotspot, PX_D sunZenith, PX_D sunAzimuth, PX_D viewZenith,
                                     PX_D viewAzimuth, PX_D diffuseFraction, bool sunlit)
{
    PxOpticalPre pre;
    pre.direct = sunlit ? PX_D(1.0) - diffuseFraction : PX_D(0.0);
    pre.diffuse = diffuseFraction;
    pre.sunZenith = sunZenith;
    pre.viewZenith = viewZenith;
    pre.canopy = lai > 1e-10;
    pre.facing = true;
    if (!pre.canopy) return pre;
    PX_D relative = PX_DFMOD(viewAzimuth - sunAzimuth + PX_D(540.0), PX_D(360.0)) - PX_D(180.0);
    PxFour parts = px_canopyFractions(lai, hotspot, sunZenith, viewZenith, PX_DABS(relative));
    if (!sunlit) {
        PxFour merged;
        merged.soilSun = PX_R(0.0);
        merged.soilShade = parts.soilSun + parts.soilShade;
        merged.leafSun = PX_R(0.0);
        merged.leafShade = parts.leafSun + parts.leafShade;
        parts = merged;
    }
    pre.parts = parts;
    pre.coefficients = px_sphericalCoefficients(PX_DMIN(sunZenith, PX_D(89.9)), PX_DMIN(viewZenith, PX_D(89.9)), PX_DABS(relative));
    pre.nodes = px_homBuild(lai);
    return pre;
}

// 一个波段的方向反射率：一次散射 + hom3 多次散射（直射束与天空漫射分别按 direct、diffuse 加权）。
PX_FN PX_R px_opticalBand(PX_IN(PxOpticalPre) pre, PX_D leafReflectance, PX_D leafTransmittance, PX_IN(PX_R) soilReflectance)
{
    if (!pre.canopy) return pre.direct * soilReflectance + pre.diffuse * soilReflectance;
    PX_R single = pre.direct * ((pre.coefficients.sob * leafReflectance + pre.coefficients.sof * leafTransmittance) /
                                    PX_DMAX(pre.coefficients.ko, PX_D(1e-9)) * pre.parts.leafSun +
                                soilReflectance * pre.parts.soilSun);
    PX_R multiple = PX_R(0.0);
    if (pre.direct > PX_D(0.0) && pre.sunZenith < PX_D(90.0)) {
        PxMultiple beam = px_homBeamMultiple(pre.nodes, soilReflectance, leafReflectance, leafTransmittance, pre.sunZenith, pre.viewZenith);
        multiple += pre.direct * (beam.canopy + beam.soil);
    }
    if (pre.diffuse > PX_D(0.0)) {
        PxMultiple sky = px_homSkyMultiple(pre.nodes, soilReflectance, leafReflectance, leafTransmittance, pre.viewZenith);
        multiple += pre.diffuse * (sky.canopy + sky.soil);
    }
    return single + multiple;
}

// 冠层顶方向反射率（BRF；全漫射时 HDRF）= 一次散射 + hom3 多次散射。sunlit = false：只算阴影组分（直射贡献 0）。
PX_FN PX_R px_canopyReflectance(PX_IN(PX_R) lai, PX_D hotspot, PX_D sunZenith, PX_D sunAzimuth, PX_D viewZenith,
                                PX_D viewAzimuth, PX_D leafReflectance, PX_D leafTransmittance, PX_IN(PX_R) soilReflectance,
                                PX_D diffuseFraction, bool sunlit)
{
    PxOpticalPre pre = px_opticalPrepare(lai, hotspot, sunZenith, sunAzimuth, viewZenith, viewAzimuth, diffuseFraction, sunlit);
    return px_opticalBand(pre, leafReflectance, leafTransmittance, soilReflectance);
}

// 四组分有效发射率权重（已给出四组分比例 parts 时）：比例 × 发射率 + hom3 热红外多次散射，各项下限 0；
// 太阳在（局地）地平线以下时光照权重并入阴影组分（Σw 不变）。
PX_FN PxFour px_thermalWeightsFromParts(PX_IN(PxFour) parts, PX_IN(PxHom) nodes, PX_IN(PX_R) lai, PX_D sunZenithDeg,
                                        PX_D viewZenithDeg, PX_D leafEmissivity, PX_IN(PX_R) soilEmissivity)
{
    PxFour w;
    if (lai > 0.0) {
        PxFour scatter = px_homThermalScatter(nodes, PX_R(leafEmissivity), soilEmissivity, viewZenithDeg, sunZenithDeg);
        w.soilSun = PX_MAX(0.0, parts.soilSun * soilEmissivity + scatter.soilSun);
        w.soilShade = PX_MAX(0.0, parts.soilShade * soilEmissivity + scatter.soilShade);
        w.leafSun = PX_MAX(0.0, parts.leafSun * leafEmissivity + scatter.leafSun);
        w.leafShade = PX_MAX(0.0, parts.leafShade * leafEmissivity + scatter.leafShade);
    } else {
        w.soilSun = PX_MAX(0.0, parts.soilSun * soilEmissivity);
        w.soilShade = PX_MAX(0.0, parts.soilShade * soilEmissivity);
        w.leafSun = PX_R(0.0);
        w.leafShade = PX_R(0.0);
    }
    if (!(sunZenithDeg < PX_D(90.0))) {
        w.soilShade = w.soilShade + w.soilSun;
        w.leafShade = w.leafShade + w.leafSun;
        w.soilSun = PX_R(0.0);
        w.leafSun = PX_R(0.0);
    }
    return w;
}

// 四组分有效发射率权重 w（thermal_view.cpp thermalWeightsT）。relativeAzimuthDeg 取绝对值。
PX_FN PxFour px_thermalWeights(PX_IN(PxHom) nodes, PX_IN(PX_R) lai, PX_D hotspot, PX_D sunZenithDeg, PX_D viewZenithDeg,
                               PX_D relativeAzimuthDeg, PX_D leafEmissivity, PX_IN(PX_R) soilEmissivity)
{
    PxFour parts = px_canopyFractions(lai, hotspot, sunZenithDeg, viewZenithDeg, PX_DABS(relativeAzimuthDeg));
    return px_thermalWeightsFromParts(parts, nodes, lai, sunZenithDeg, viewZenithDeg, leafEmissivity, soilEmissivity);
}

// ---------------------------------------------------------------- 局地观测几何（thermal_view.cpp thermalSceneAt / localViewOf）
// 坡面局地相对方位角（度，[0, 180]）：散射角旋转不变；任一局地方向接近法线时退回水平的 vaa − saa。
PX_FN PX_D px_localRelativeAzimuth(PX_D szaDeg, PX_D saaDeg, PX_D vzaDeg, PX_D vaaDeg, PX_D localSzaDeg, PX_D localVzaDeg)
{
    PX_D d = PX_D(PX_PI) / PX_D(180.0);
    PX_D horizontal = PX_DFMOD(vaaDeg - saaDeg, PX_D(360.0));
    PX_D dotValue = PX_DCOS(szaDeg * d) * PX_DCOS(vzaDeg * d) +
                    PX_DSIN(szaDeg * d) * PX_DSIN(vzaDeg * d) * PX_DCOS((vaaDeg - saaDeg) * d);
    PX_D denominator = PX_DSIN(localSzaDeg * d) * PX_DSIN(localVzaDeg * d);
    if (!(PX_DABS(denominator) > PX_D(1e-9))) return horizontal;
    PX_D cosineValue = (dotValue - PX_DCOS(localSzaDeg * d) * PX_DCOS(localVzaDeg * d)) / denominator;
    return PX_DACOS(PX_DCLAMP(cosineValue, PX_D(-1.0), PX_D(1.0))) / d;
}

// 像元的局地视角：平地（slope/aspect 非有限）= 水平几何（视天顶角上限 89.9°）；单坡 / DEM 面元 = 坡面局地的太阳、观测天顶角
// 与相对方位角。返回 false：面元背向传感器（cos 观测角 ≤ 0）。
struct PxLocalView {
    PX_D sza;
    PX_D view;
    PX_D relative;
    PX_D facetSlope;   // 平地 0
    PX_D facetAspect;  // 平地 0
};

// 由坡度与坡向把太阳和观测方向转换到局地坐标，并判断可见性。
PX_FN bool px_localView(PX_D slopeDeg, PX_D aspectDeg, PX_D sza, PX_D saa, PX_D vza, PX_D vaa, PX_OUT(PxLocalView) local)
{
    local.sza = sza;
    local.view = PX_DMIN(vza, PX_D(89.9));
    local.relative = PX_DFMOD(vaa - saa, PX_D(360.0));
    local.facetSlope = PX_D(0.0);
    local.facetAspect = PX_D(0.0);
    if (!(PX_ISFINITE(slopeDeg) && PX_ISFINITE(aspectDeg))) return true;
    PX_D pi = PX_D(PX_PI);
    PX_D beta = slopeDeg * pi / PX_D(180.0);
    PX_D aspect = aspectDeg * pi / PX_D(180.0);
    PX_D vzaRad = vza * pi / PX_D(180.0);
    PX_D vaaRad = vaa * pi / PX_D(180.0);
    PX_D cosView = PX_DCOS(beta) * PX_DCOS(vzaRad) + PX_DSIN(beta) * PX_DSIN(vzaRad) * PX_DCOS(vaaRad - aspect);
    if (cosView <= PX_D(0.0)) return false;
    local.view = PX_DACOS(PX_DCLAMP(cosView, PX_D(-1.0), PX_D(1.0))) * PX_D(180.0) / pi;
    PX_D szaRad = sza * pi / PX_D(180.0);
    PX_D saaRad = saa * pi / PX_D(180.0);
    PX_D cosSun = PX_DCOS(beta) * PX_DCOS(szaRad) + PX_DSIN(beta) * PX_DSIN(szaRad) * PX_DCOS(saaRad - aspect);
    local.sza = PX_DACOS(PX_DCLAMP(cosSun, PX_D(-1.0), PX_D(1.0))) * PX_D(180.0) / pi;
#ifdef PX_ROBUST_LOCAL_AZIMUTH
    // float（GPU）：(s·v − cos cos)/(sin sin) 在热点附近是两个接近的数相减，acos 再把误差放大（热点尖点处亮温差可达 0.05 K）；
    // 改用坡面内投影向量的 atan2(|sp × vp|, sp · vp)，数学上与 px_localRelativeAzimuth 相同、数值稳定。退化判据同为 |sp||vp| ≤ 1e-9。
    {
        PX_D sinS = PX_DSIN(szaRad);
        PX_D sinV = PX_DSIN(vzaRad);
        vec3 s = vec3(sinS * PX_DCOS(saaRad), sinS * PX_DSIN(saaRad), PX_DCOS(szaRad));
        vec3 v = vec3(sinV * PX_DCOS(vaaRad), sinV * PX_DSIN(vaaRad), PX_DCOS(vzaRad));
        vec3 n = vec3(PX_DSIN(beta) * PX_DCOS(aspect), PX_DSIN(beta) * PX_DSIN(aspect), PX_DCOS(beta));
        vec3 sp = s - dot(s, n) * n;
        vec3 vp = v - dot(v, n) * n;
        if (!(length(sp) * length(vp) > PX_D(1e-9))) local.relative = PX_DFMOD(vaa - saa, PX_D(360.0));
        else local.relative = atan(length(cross(sp, vp)), dot(sp, vp)) * PX_D(180.0) / pi;
    }
#else
    local.relative = px_localRelativeAzimuth(sza, saa, vza, vaa, local.sza, local.view);
#endif
    local.facetSlope = slopeDeg;
    local.facetAspect = aspectDeg;
    return true;
}

// 2026-12-14（多光谱/高光谱第一要务）：均质冠层在单坡 / DEM 面元上的光学预处理（CPU / GPU 单源核）。
// 平地（slope 非有限或 <= 0）直接走 px_opticalPrepare（与原平地结果逐位相同）；
// 坡面按 px_localView 旋转太阳与观测角，直射权重乘 max(cos i, 0)/cos θs、天空漫射权重乘 (1 + cos β)/2
// （与 pixel_structured.h px_structuredOpticalSetup 口径完全一致）；坡面背向传感器时 pre.facing = false。
PX_FN PxOpticalPre px_opticalPrepareSlope(PX_IN(PX_R) lai, PX_D hotspot, PX_D sunZenith, PX_D sunAzimuth, PX_D viewZenith,
                                          PX_D viewAzimuth, PX_D slopeDeg, PX_D aspectDeg, PX_D diffuseFraction, bool sunlit)
{
    if (!(PX_ISFINITE(slopeDeg) && PX_ISFINITE(aspectDeg) && slopeDeg > PX_D(0.0))) {
        return px_opticalPrepare(lai, hotspot, sunZenith, sunAzimuth, PX_DMIN(viewZenith, PX_D(89.9)), viewAzimuth,
                                 diffuseFraction, sunlit);
    }
    PxOpticalPre pre;
    pre.direct = PX_D(0.0);
    pre.diffuse = PX_D(0.0);
    pre.sunZenith = PX_D(90.0);
    pre.viewZenith = PX_D(0.0);
    pre.canopy = lai > 1e-10;
    PxLocalView local;
    if (!px_localView(slopeDeg, aspectDeg, sunZenith, sunAzimuth, viewZenith, viewAzimuth, local)) {
        pre.facing = false;
        return pre;
    }
    pre.facing = true;
    PX_D rad = PX_D(PX_PI) / PX_D(180.0);
    PX_D beta = slopeDeg * rad;
    PX_D z = PX_DMIN(PX_DABS(sunZenith), PX_D(89.9)) * rad;
    PX_D cosLocalSun = PX_DCOS(PX_DMIN(local.sza, PX_D(180.0)) * rad);
    bool localLit = sunlit && sunZenith < PX_D(90.0) && local.sza < PX_D(90.0) && cosLocalSun > PX_D(0.0);
    pre.direct = localLit ? (PX_D(1.0) - diffuseFraction) * cosLocalSun / px_slopeSunCosine(PX_DCOS(z)) : PX_D(0.0);  // 2026-12-15：分母下限 cos 85°
    pre.diffuse = diffuseFraction * (PX_D(1.0) + PX_DCOS(beta)) / PX_D(2.0);
    pre.sunZenith = localLit ? PX_DMIN(local.sza, PX_D(89.9)) : PX_D(90.0);
    pre.viewZenith = PX_DMIN(local.view, PX_D(89.9));
    if (!pre.canopy) return pre;
    PX_D rel = PX_DABS(local.relative);
    PxFour parts = px_canopyFractions(lai, hotspot, pre.sunZenith, pre.viewZenith, rel);
    if (!localLit) {
        PxFour merged;
        merged.soilSun = PX_R(0.0);
        merged.soilShade = parts.soilSun + parts.soilShade;
        merged.leafSun = PX_R(0.0);
        merged.leafShade = parts.leafSun + parts.leafShade;
        parts = merged;
    }
    pre.parts = parts;
    pre.coefficients = px_sphericalCoefficients(PX_DMIN(pre.sunZenith, PX_D(89.9)), pre.viewZenith, rel);
    pre.nodes = px_homBuild(lai);
    return pre;
}
// ---------------------------------------------------------------- 土壤发射率（soil_emissivity.h）
// 体积含水量 → 湿度权重 1 − exp(−max(SMC − 0.05, 0)/0.25)；非有限或超出 [0,1] m³/m³ 时取干端。
PX_FN PX_R px_soilWetWeight(PX_IN(PX_R) moisture)
{
    if (!PX_ISFINITE(moisture) || PX_VAL(moisture) < PX_D(0.0) || PX_VAL(moisture) > PX_D(1.0)) return PX_R(0.0);
    PX_R above = PX_MAX(PX_CLAMP(moisture, 0.0, 1.0) - 0.05, 0.0);
    return PX_R(1.0) - PX_EXP(-above / 0.25);
}

// 饱和（湿端）发射率：wet < 0 或非有限 → min(干端 + 0.03, 0.995)；湿端不低于干端。
PX_FN PX_D px_soilSaturatedEmissivity(PX_D dryEmissivity, PX_D wetEmissivity)
{
    PX_D dry = PX_DCLAMP(PX_ISFINITE(dryEmissivity) ? dryEmissivity : PX_D(0.955), PX_D(0.0), PX_D(1.0));
    PX_D wet = wetEmissivity;
    if (!PX_ISFINITE(wet) || wet < PX_D(0.0)) wet = PX_DMIN(dry + PX_D(0.03), PX_D(0.995));
    wet = PX_DCLAMP(wet, PX_D(0.0), PX_D(1.0));
    return wet < dry ? dry : wet;
}

// 按土壤水分在干端与湿端发射率之间插值，保护无效输入。
PX_FN PX_R px_soilEmissivityAtMoisture(PX_D dryEmissivity, PX_D wetEmissivity, PX_IN(PX_R) moisture)
{
    PX_D dry = PX_DCLAMP(PX_ISFINITE(dryEmissivity) ? dryEmissivity : PX_D(0.955), PX_D(0.0), PX_D(1.0));
    PX_D wet = px_soilSaturatedEmissivity(dry, wetEmissivity);
    return PX_CLAMP(dry + (wet - dry) * px_soilWetWeight(moisture), 0.0, 1.0);
}

// ---------------------------------------------------------------- Planck（brightness.h，波长 µm，CODATA 2018）
#define PX_PLANCK_C1 1.19104297239718841e8
#define PX_PLANCK_C2 14387.768775039338

// 由开尔文温度与微米波长计算单色黑体辐亮度。
PX_FN PX_R px_planck(PX_IN(PX_R) temperatureK, PX_D wavelengthUm)
{
    return PX_D(PX_PLANCK_C1) / PX_DPOW5(wavelengthUm) / PX_EXPM1(PX_D(PX_PLANCK_C2) / (wavelengthUm * temperatureK));
}

// 由正辐亮度反演开尔文亮温，非正输入返回 NaN。
PX_FN PX_R px_inversePlanck(PX_IN(PX_R) radiance, PX_D wavelengthUm)
{
    if (!(radiance > 0.0)) return PX_R(PX_NAN);
    return PX_D(PX_PLANCK_C2) / (wavelengthUm * PX_LOG1P(PX_D(PX_PLANCK_C1) / (radiance * PX_DPOW5(wavelengthUm))));
}

// ---------------------------------------------------------------- 热红外观测合成（thermal_view.cpp thermalPixel）
// 辐亮度 L_b = Σ_{w_k>0} w_k B(T_k)；亮温 = B⁻¹(L_b + ρ B(T_sky))，ρ = clamp(1 − Σw, 0, 1)；
// 表面温度（LST 产品）= B⁻¹(L_b / clamp(Σ_{wf_k>0} wf_k, 1e-6, 1))。Σw、Σwf 只计温度有限的组分；
// 权重大于 0 的组分温度缺失时整像元无效（ok = false）。
struct PxThermalPrep {
    bool ok;
    PX_R effective;     // LST 归一化因子（已限幅）
    PX_R reflectivity;  // 方向—半球反射率（Kirchhoff）
};

// 按日照土、阴影土、日照叶、阴影叶的顺序读取组分值。
PX_FN PX_R px_four(PX_IN(PxFour) f, int k)
{
    return k == 0 ? f.soilSun : (k == 1 ? f.soilShade : (k == 2 ? f.leafSun : f.leafShade));
}

// 校验有效组分的温度和权重，预计算有效发射率及天空反射比例。
PX_FN PxThermalPrep px_thermalPrepare(PX_IN(PxFour) w, PX_IN(PxFour) wf, PX_IN(PxFour) temperatures)
{
    PxThermalPrep prep;
    prep.ok = true;
    prep.effective = PX_R(0.0);
    prep.reflectivity = PX_R(0.0);
    PX_R emissivity = PX_R(0.0);
    for (int k = 0; k < 4; ++k) {
        PX_R wk = px_four(w, k);
        PX_R fk = px_four(wf, k);
        if (!PX_ISFINITE(px_four(temperatures, k))) {
            if (wk > 0.0 || fk > 0.0) { prep.ok = false; return prep; }
            continue;
        }
        if (fk > 0.0) prep.effective += fk;
        emissivity += wk;
    }
    prep.reflectivity = PX_CLAMP(PX_R(1.0) - emissivity, 0.0, 1.0);
    prep.effective = PX_CLAMP(prep.effective, 1e-6, 1.0);
    return prep;
}

// 一个波段的亮温与表面温度；skyRadiance = B(T_sky, λ)（无天空项时 0）。返回 false：辐亮度非正。
PX_FN bool px_thermalBand(PX_IN(PxFour) w, PX_IN(PxFour) temperatures, PX_IN(PxThermalPrep) prep, PX_D wavelengthUm,
                          PX_D skyRadiance, PX_OUT(PX_R) brightness, PX_OUT(PX_R) surface)
{
    PX_R radiance = PX_R(0.0);
    for (int k = 0; k < 4; ++k) {
        PX_R tk = px_four(temperatures, k);
        if (!PX_ISFINITE(tk)) continue;
        PX_R wk = px_four(w, k);
        if (wk > 0.0) radiance += wk * px_planck(tk, wavelengthUm);
    }
    brightness = PX_R(PX_NAN);
    surface = PX_R(PX_NAN);
    if (!(radiance > 0.0)) return false;
    brightness = px_inversePlanck(radiance + prep.reflectivity * skyRadiance, wavelengthUm);
    surface = px_inversePlanck(radiance / prep.effective, wavelengthUm);
    return true;
}

#endif
