// ==========================================================================
// 文件：pixel_energy.h
// 功能：像元引擎四组分能量平衡（PixelEB 的单节点求解）——GLSL（单精度）/ C++17 单源核（2026-12-11，像元引擎完整 GPU 版本）。
//   C++ 端由 physics/pixel_kernels.h 在 pxd（PXE_T）里包含，与原实现 pixeleb/energy.cpp + heat_conduction.cpp +
//   shared/physics/unified_exchange.h（用到的部分）逐位相同（tests/stream/pixel_energy_check.cpp 守住）；GLSL 端由
//   pixel_energy.comp 等包含（PXE_T 为 float，按单精度调整有限差分步长和迭代容差）。须先包含 pixel_canopy.h（hom3 长波）。
// 主要模块（与原 C++ 逐函数对应，函数名加 pxe_ 前缀）：
//   1. 共用交换关系（unified_exchange.h）：ψ、粗糙子层、冠顶 Kh、阵风、ν、kB⁻¹（Yang / Kanda / Brutsaert）、u*、廓线风速、
//      整体阻抗、叶片边界层与冠层阻抗网络（ground / scope）、Tetens、Ball–Berry 自洽求解、凝露阻抗、Sellers 土壤阻抗
//   2. 土壤热传导（heat_conduction.cpp）：7 h 历史卷积、3 m 土柱（隐式）线性化与推进
//   3. energy.cpp：气孔阻抗（Farquhar + Ball–Berry）、Raupach 阻抗网络、hom3 长波、四组分平衡、温度牛顿步、
//      solveEnergyNode（联合迭代 + 1/L 括号法 + 有界 LM 联合后备 + 状态推进）
// 约定：温度 K，通量 W m-2，阻抗 s m-1，气压 hPa；标量类型 PXE_T（C++ double，GLSL float）。
// 实例化：pxd（double，CPU 正向）、pxad（Ad，同化的残差；PXE_AD + PXE_RESIDUAL_ONLY，只编译到 pxe_fluxes）、GLSL（float）。
//   长波两种方式：longwaveMode 0 = hom3（有叶）/ 土壤直接吸收（无叶）（与原式相同）；1 = 4×5 线性算子（统计锥 ConeLongwaveLinear
//   的矩阵；GPU 上垄行 / 树冠也用它，CPU 回退仍按 row3 / crown2 逐次求解）。
// ==========================================================================
#ifndef PIXEL_ENERGY_H
#define PIXEL_ENERGY_H

// 保留像元求解器及其隐式导数的舍入顺序：先减 LE，再减 H。
#define STREAM_BUDGET_LATENT_FIRST 1
#include "../physical_budget.h"
#undef STREAM_BUDGET_LATENT_FIRST

#ifndef __cplusplus
// GLSL：单精度（2026-12-12 用户决定：EB 的 GPU 版本用单精度即可；全 PXE_T 在本机 GPU 上比 128 线程 CPU 慢约 25 倍）。
// float 下需要换的常数：主元下限（1e-300 下溢为 0）与有限差分步长（1e-6·scale 在 T ≈ 300 K 时小于 float 的 ulp）。
#define PXE_T float
#define PXE_TINY_PIVOT 1e-30
#define PXE_FD_STEP 1e-3
#define PXE_BIG 3.0e38     // 原式的 1e300（float 的上限内）
#define PXE_BB_TOL 1e-4     // Ball–Berry 的 Ci 二分（ppm）：1e-6 在 float 下到不了（Ci ≈ 300 ppm 的 ulp ≈ 3e-5），每次都会跑满 40 步
// 对二、三、四次整数幂使用直接乘法，其余指数交给内置幂函数。
float px_pow(float x, float y)
{
    if (y == 2.0) return x * x;
    if (y == 3.0) return x * x * x;
    if (y == 4.0) { float x2 = x * x; return x2 * x2; }
    return pow(x, y);
}
#define PX_DPOW(x, y) px_pow(x, y)
#define PX_DCBRT(x) (sign(x) * pow(abs(x), 1.0 / 3.0))
#define PX_DSINH(x) sinh(x)
#define PX_DLOG10(x) (log(x) * 0.4342944819)
#define PX_DISFINITE(x) px_isfinite(x)
#define PX_DINF uintBitsToFloat(0x7f800000u)
#define PX_DATAN_E(x) atan(x)
// 土柱层厚（ue::soilColumnLayers()：顶层 1 cm、逐层 ×1.3、总深 3 m，17 层）。
const float PXE_LAYERS[17] = float[17](0.01, 0.013, 0.0169, 0.02197, 0.028561, 0.0371293, 0.04826809, 0.062748517, 0.0815730721,
    0.10604499373, 0.137858491849, 0.1792160394037, 0.23298085122481, 0.302875106592253, 0.393737638569929, 0.511858930140908,
    0.815277969389399);
#define PXE_LAYER(i) PXE_LAYERS[i]
#endif

// PXE_VALUE：取值（Ad 实例化去掉导数；double / GLSL 为原值）。
#ifndef PXE_VALUE
#define PXE_VALUE(x) (x)
#endif
// 1/L 括号法回退的开关：C++ 取 PxeNode.bracketFallback，GLSL 总是启用。
#ifdef __cplusplus
#define PXE_BRACKET_ALLOWED(node) && (node).bracketFallback
#else
#define PXE_BRACKET_ALLOWED(node)
#endif
#define PXE_LAYER_COUNT 17
#define PXE_COLUMN 18          // 剖面节点数（地表 + 17 层底）
// 7 h 历史的上限：GPU 24（1 h 步长时 8 个；步长 ≥ 1050 s 都够，更短的步长交 CPU）；C++ 实例化在包含前定义更大的值
// （pixel_kernels.h：512，步长 ≥ 50 s），使 CPU 回退不受此限。
#ifndef PXE_HISTORY
#define PXE_HISTORY 24
#endif

// 常数（energy.cpp / unified_exchange.h / physics/constants.h 的原值）
#define PXE_CP 1004.0
#define PXE_RD 287.05
#define PXE_MAIR 28.96
#define PXE_MH2O 18.0
#define PXE_SIGMA 5.670374419e-8
#define PXE_KARMAN 0.4
#define PXE_GRAVITY 9.80665
#define PXE_PI 3.14159265358979323846
#define PXE_KELVIN 273.15
#define PXE_KB_FALLBACK 2.302585092994046
#define PXE_HISTORY_SECONDS 25200.0

// ---------------------------------------------------------------- 输入、状态、输出
// 单像元地表参数（EnergySurface 中能量平衡用到的部分；float 字段已按原值换成 PXE_T）。
struct PxeSurface {
    PXE_T lai;
    PXE_T height;
    PXE_T leafWidth;
    PXE_T leafEmissivity;
    PXE_T soilMoisture;
    // ground
    bool moistureResistance;
    PXE_T fixedResistance;
    PXE_T saturatedMoisture;
    PXE_T soilEmissivity;
    PXE_T conductivity;
    PXE_T volumetricCapacity;
    PXE_T heatRoughnessKb;
    PXE_T groundRoughness;
    PXE_T boundaryKb;
    PXE_T canopyUnstable;
    PXE_T canopyStable;
    int heatRoughnessScheme;
    bool fixedBottom;
    PXE_T bottomTemperature;
    // leaf
    int pathway;
    PXE_T vcmax;
    PXE_T ballBerrySlope;
    PXE_T respiration;
    PXE_T stress;
    bool moistureStress;
    PXE_T stressWilting;
    PXE_T stressCritical;
    bool stressG0;             // 2026-12-20 leafStressTarget = vcmaxG0：β(θ) 也乘 Ball–Berry 残余导度 g0
    bool temperatureCorrection;
    PXE_T leafTemperature[5];
    bool cb6f;                 // photosynthesisModel = cb6f（Johnson & Berry 2021，只用于 C3）
    PXE_T cb6fRatio;           // Vqmax25 / Vcmax25
    // aero
    PXE_T cd;
    PXE_T cd1;
    PXE_T cr;
    PXE_T psicor;
    PXE_T cssoil;
    PXE_T soilBoundary;
    PXE_T minWindSpeed;
    PXE_T maxResistance;
    // 其余
    PXE_T referenceHeight;
    PXE_T co2;
    PXE_T o2;
    PXE_T stomatalG0;
    int soilHeatMethod;        // 0 direct，1 surface，2 depth
    bool robustTemperature;
    PXE_T soilHeatFraction;
    int maxIterations;
    PXE_T temperatureCap;
    bool stabilityCorrection;
    int canopyNetwork;         // 0 ground，1 scope
    int longwaveMode;          // 0 hom3 / 土壤直接吸收，1 线性算子，2 row3 / crown2（只有 C++：PxeNode 的回调）
#ifdef __cplusplus
    // C++ 专用（GPU 打包不含）：调用方给定的土壤热惯量（同化：随土壤水分变化，Ad；energyInputs.soilInertia）。
    bool hasInertia = false;
    PXE_T inertiaValue = PXE_T(0.0);
#endif
};

struct PxeForcing {
    PXE_T ta;
    PXE_T ea;
    PXE_T p;
    PXE_T wind;
    PXE_T shortwave;
    PXE_T longwave;
};

// 每单位组分面积的短波吸收与 PAR（energyInputs 的取法：parSun = parLeafDirect + parLeafDiffuseSun）。
struct PxeShortwave {
    PXE_T soilDirect;
    PXE_T soilDiffuseSun;
    PXE_T soilDiffuseShade;
    PXE_T leafDirect;
    PXE_T leafDiffuseSun;
    PXE_T leafDiffuseShade;
    PXE_T parSun;
    PXE_T parShade;
    PXE_T soilSunlitFraction;
    PXE_T laiSunlit;
};

// 7 h 地表历史分向阳和阴影；depth 每像元一根 3 m 土柱，sun.profile 为主，shade.profile 仅镜像以兼容状态布局。
// 历史各段的间隔对场景内所有像元相同，单独传入（PxeIntervals）。
struct PxeSoil {
    PXE_T history[PXE_HISTORY];
    int historyCount;
    PXE_T profile[PXE_COLUMN];
    int profileCount;
};

struct PxeIntervals {
    PXE_T values[PXE_HISTORY];
    int count;
};

struct PxeState {
    PXE_T soilSunlit;
    PXE_T soilShaded;
    PXE_T leafSunlit;
    PXE_T leafShaded;
    PXE_T inverseObukhov;
    PXE_T sceneSensible;
    PxeSoil sun;
    PxeSoil shade;
};

struct PxeDiagnostics {
    PXE_T netRadiation;
    PXE_T sensible;
    PXE_T latent;
    PXE_T ground;
    PXE_T residual;
    PXE_T stabilityResidual;
    PXE_T gustResidual;
    PXE_T soilSunlitFraction;
    PXE_T laiSunlit;
    PXE_T airDensity;
    PXE_T ustar;
    PXE_T displacement;
    PXE_T roughness;
    PXE_T canopyWeight;
    PXE_T obukhovLength;
    PXE_T meltFlux;
    // 2026-12-16：碳水通量诊断（同化/生态通量输出使用，不改变既有能量项）：
    // gpp / npp（叶片净同化近似，与 VoxelEB 同口径，μmol CO2 m-2 s-1），
    // etMmH / transpirationMmH / soilEvaporationMmH（蒸散发、冠层蒸腾、土壤蒸发，mm h-1）。
    PXE_T gpp;
    PXE_T npp;
    PXE_T etMmH;
    PXE_T transpirationMmH;
    PXE_T soilEvaporationMmH;
    int iterations;
    bool meltLimited;
    bool valid;
    bool converged;
    bool stabilityConverged;
    bool stabilityLimited;
    bool fallbackUsed;
    bool jointUsed;
    bool deferred;          // GPU 第一遍：长尾像元留给第二遍（状态未改）
};

// ---------------------------------------------------------------- 共用交换关系（unified_exchange.h）
PX_FN PXE_T pxe_zeta(PXE_T zMinusD, PXE_T inverseObukhov)
{
    PXE_T z = zMinusD * inverseObukhov;
    if (!PX_DISFINITE(z)) return 0.0;
    return PX_DCLAMP(z, -5.0, 1.0);
}

// 按受限的稳定度参数计算动量积分修正，无效输入返回中性值。
PX_FN PXE_T pxe_psim(PXE_T zeta0)
{
    PXE_T z = zeta0;
    if (!PX_DISFINITE(z)) return 0.0;
    z = PX_DCLAMP(z, -5.0, 1.0);
    if (z >= 0.0) return -5.0 * z;
    PXE_T x = PX_DPOW(1.0 - 16.0 * z, 0.25);
    return 2.0 * PX_DLOG((1.0 + x) / 2.0) + PX_DLOG((1.0 + x * x) / 2.0) - 2.0 * PX_DATAN_E(x) +
           PXE_PI / 2.0;
}

// 求热量积分稳定度修正，区分稳定和不稳定层结。
PX_FN PXE_T pxe_psih(PXE_T zeta0)
{
    PXE_T z = zeta0;
    if (!PX_DISFINITE(z)) return 0.0;
    z = PX_DCLAMP(z, -5.0, 1.0);
    if (z >= 0.0) return -5.0 * z;
    PXE_T x = PX_DPOW(1.0 - 16.0 * z, 0.25);
    return 2.0 * PX_DLOG((1.0 + x * x) / 2.0);
}

// 结合冠层高度与粗糙子层顶高计算扩散修正因子。
PX_FN PXE_T pxe_phstar(PXE_T height, PXE_T sublayerTop, PXE_T displacement, PXE_T inverseObukhov)
{
    PXE_T z = height;
    PXE_T zt = pxe_zeta(z, inverseObukhov);
    if (zt < 0.0) {
        PXE_T x = PX_DPOW(1.0 - 16.0 * zt, 0.25);
        return (z - displacement) / PX_DMAX(sublayerTop - displacement, 1.0e-9) * ((x * x - 1.0) / (x * x + 1.0));
    }
    return -5.0 * zt;
}

// 由摩擦速度与粗糙子层几何求冠顶以上的附加阻抗。
PX_FN PXE_T pxe_roughnessSublayerResistance(PXE_T ustar, PXE_T zr, PXE_T hc, PXE_T d, PXE_T inverseObukhov)
{
    if (!(PX_DISFINITE(ustar) && PX_DISFINITE(zr) && PX_DISFINITE(hc) && PX_DISFINITE(d))) return 0.0;
    PXE_T u = PX_DMAX(ustar, 0.001);
    return 1.0 / (PXE_KARMAN * u) *
           ((zr - hc) / PX_DMAX(zr - d, 1.0e-6) - pxe_phstar(zr, zr, d, inverseObukhov) + pxe_phstar(hc, zr, d, inverseObukhov));
}

// 按冠顶高度和稳定度计算热量涡扩散系数。
PX_FN PXE_T pxe_canopyTopKh(PXE_T ustar, PXE_T zr, PXE_T hc, PXE_T d, PXE_T inverseObukhov)
{
    if (!(PX_DISFINITE(ustar) && PX_DISFINITE(zr) && PX_DISFINITE(hc) && PX_DISFINITE(d))) return 1.0e-6;
    PXE_T u = PX_DMAX(ustar, 0.001);
    PXE_T kh = PXE_KARMAN * u * PX_DMAX(zr - d, 1.0e-6);
    PXE_T zh = pxe_zeta(hc - d, inverseObukhov);
    if (zh < 0.0) kh = kh * PX_DSQRT(PX_DMAX(1.0 - 16.0 * zh, 1.0e-6));
    else if (zh > 0.0) kh = kh / (1.0 + 5.0 * zh);
    return PX_DMAX(kh, 1.0e-6);
}

// 根据向上显热通量、空气密度和温度估算浮力驱动的对流速度。
PX_FN PXE_T pxe_convectiveVelocity(PXE_T sensible, PXE_T density, PXE_T airTemperature)
{
    if (!(PX_DISFINITE(sensible) && PX_DISFINITE(density) && PX_DISFINITE(airTemperature))) return 0.0;
    if (!(sensible > 0.0) || !(density > 0.0) || !(airTemperature > 0.0)) return 0.0;
    return PX_DCBRT(PXE_GRAVITY * 1000.0 * sensible / (density * PXE_CP * airTemperature));
}

// 将背景风速与对流速度按平方和合成，避免静风奇异性。
PX_FN PXE_T pxe_effectiveWind(PXE_T wind, PXE_T wstar)
{
    PXE_T u = PX_DISFINITE(wind) ? PX_DMAX(wind, 0.05) : 0.05;
    PXE_T w = PX_DISFINITE(wstar) ? PX_DMAX(wstar, 0.0) : 0.0;
    return PX_DSQRT(u * u + w * w);
}

// 由绝对温度和帕斯卡气压估算空气运动黏度，注意输入不是 hPa。
PX_FN PXE_T pxe_airKinematicViscosity(PXE_T airTemperature, PXE_T pressurePa)
{
    if (!(PX_DISFINITE(airTemperature) && PX_DISFINITE(pressurePa)) || !(airTemperature > 0.0) || !(pressurePa > 0.0))
        return 1.327e-5 * PX_DPOW(288.15 / 273.15, 1.81);
    return 1.327e-5 * (101325.0 / pressurePa) * PX_DPOW(airTemperature / 273.15, 1.81);
}

// 将 kB⁻¹ 限制在 [0, 25]，非有限值改用统一缺省常数。
PX_FN PXE_T pxe_clampKb(PXE_T kb)
{
    if (!PX_DISFINITE(kb)) return PXE_KB_FALLBACK;
    return PX_DCLAMP(kb, 0.0, 25.0);
}

// 按 Yang 方案用摩擦速度和显热构造热粗糙度比。
PX_FN PXE_T pxe_kbYang(PXE_T z0m, PXE_T ustar, PXE_T sensible, PXE_T density, PXE_T viscosity)
{
    if (!(PX_DISFINITE(z0m) && PX_DISFINITE(ustar) && PX_DISFINITE(sensible) && PX_DISFINITE(density) && PX_DISFINITE(viscosity)) ||
        !(z0m > 0.0) || !(density > 0.0) || !(viscosity > 0.0))
        return PXE_KB_FALLBACK;
    PXE_T u = PX_DMAX(ustar, 0.01);
    PXE_T tstar = -sensible / (density * PXE_CP * u);
    PXE_T z0h = 70.0 * viscosity / u * PX_DEXP(-7.2 * PX_DSQRT(u) * PX_DPOW(PX_DMAX(PX_DABS(tstar), 1.0e-12), 0.25));
    return pxe_clampKb(PX_DLOG(z0m / z0h));
}

// 按 Kanda 方案从粗糙度雷诺数估算 kB⁻¹。
PX_FN PXE_T pxe_kbKanda(PXE_T z0m, PXE_T ustar, PXE_T viscosity)
{
    if (!(PX_DISFINITE(z0m) && PX_DISFINITE(ustar) && PX_DISFINITE(viscosity)) || !(z0m > 0.0) || !(viscosity > 0.0))
        return PXE_KB_FALLBACK;
    PXE_T u = PX_DMAX(ustar, 0.01);
    PXE_T reynolds = u * z0m / viscosity;
    return pxe_clampKb(1.29 * PX_DPOW(reynolds, 0.25) - 2.0);
}

// 按 Brutsaert 光滑面关系估计热粗糙度比。
PX_FN PXE_T pxe_kbBrutsaert(PXE_T z0m, PXE_T ustar, PXE_T viscosity)
{
    if (!(PX_DISFINITE(z0m) && PX_DISFINITE(ustar) && PX_DISFINITE(viscosity)) || !(z0m > 0.0) || !(viscosity > 0.0))
        return PXE_KB_FALLBACK;
    PXE_T u = PX_DMAX(ustar, 0.01);
    PXE_T z0h = PX_DMIN(30.0 * viscosity / u * PX_DEXP(-13.6 * PXE_KARMAN * PX_DPOW(0.71, 2.0 / 3.0)),
                         0.01);
    PXE_T kb = PX_DLOG(z0m / z0h);
    if (!PX_DISFINITE(kb)) return PXE_KB_FALLBACK;
    return PX_DMIN(kb, 25.0);
}

// 优先使用有限正覆盖值，否则按方法编码选择热粗糙度方案。
PX_FN PXE_T pxe_heatRoughnessKb(int scheme, PXE_T z0m, PXE_T ustar, PXE_T sensible, PXE_T density, PXE_T viscosity, PXE_T overrideKb)
{
    if (PX_DISFINITE(overrideKb) && overrideKb > 0.0) return overrideKb;
    if (scheme == 1) return pxe_kbKanda(z0m, ustar, viscosity);
    if (scheme == 2) return pxe_kbBrutsaert(z0m, ustar, viscosity);
    return pxe_kbYang(z0m, ustar, sensible, density, viscosity);
}

// 用稳定度修正的对数风廓线求摩擦速度。
PX_FN PXE_T pxe_frictionVelocity(PXE_T wind, PXE_T zMinusD, PXE_T z0m, PXE_T inverseObukhov)
{
    PXE_T height = PX_DISFINITE(zMinusD) ? PX_DMAX(zMinusD, 1.01) : 1.01;
    PXE_T z0 = PX_DISFINITE(z0m) ? PX_DCLAMP(z0m, 1.0e-5, height / 2.0) : 1.0e-5;
    PXE_T u = PX_DISFINITE(wind) ? PX_DMAX(wind, 0.05) : 0.05;
    PXE_T momentum = PX_DLOG(height / z0) - pxe_psim(pxe_zeta(height, inverseObukhov)) + pxe_psim(pxe_zeta(z0, inverseObukhov));
    return PX_DMAX(PXE_KARMAN * u / PX_DMAX(momentum, 0.1), 0.001);
}

// 将参考风速换算到扣除零平面位移后的目标高度。
PX_FN PXE_T pxe_windAtHeight(PXE_T referenceWind, PXE_T referenceMinusD, PXE_T zMinusD, PXE_T z0m, PXE_T inverseObukhov)
{
    if (!(PX_DISFINITE(referenceMinusD) && PX_DISFINITE(zMinusD))) return 0.01;
    PXE_T uref = PX_DISFINITE(referenceWind) ? PX_DMAX(referenceWind, 0.05) : 0.05;
    PXE_T z0 = PX_DISFINITE(z0m) ? PX_DMAX(z0m, 1.0e-5) : 1.0e-5;
    PXE_T psi0 = pxe_psim(pxe_zeta(z0, inverseObukhov));
    PXE_T top = PX_DLOG(PX_DMAX(zMinusD / z0, 1.01)) - pxe_psim(pxe_zeta(zMinusD, inverseObukhov)) + psi0;
    PXE_T bottom = PX_DLOG(PX_DMAX(referenceMinusD / z0, 1.01)) - pxe_psim(pxe_zeta(referenceMinusD, inverseObukhov)) + psi0;
    return PX_DMAX(uref * top / PX_DMAX(bottom, 0.1), 0.01);
}

// 根据热力与动量粗糙度、摩擦速度和稳定度求整体空气动力阻抗。
PX_FN PXE_T pxe_bulkResistance(PXE_T zMinusD, PXE_T z0m, PXE_T kb, PXE_T wind, PXE_T inverseObukhov)
{
    PXE_T height = PX_DISFINITE(zMinusD) ? PX_DMAX(zMinusD, 1.01) : 1.01;
    PXE_T z0 = PX_DISFINITE(z0m) ? PX_DCLAMP(z0m, 1.0e-5, height / 2.0) : 1.0e-5;
    PXE_T u = PX_DISFINITE(wind) ? PX_DMAX(wind, 0.05) : 0.05;
    PXE_T kbValue = PX_DISFINITE(kb) ? kb : PXE_KB_FALLBACK;
    PXE_T z0h = PX_DMAX(z0 * PX_DEXP(-kbValue), 1.0e-12);
    PXE_T momentum = PX_DLOG(height / z0) - pxe_psim(pxe_zeta(height, inverseObukhov)) + pxe_psim(pxe_zeta(z0, inverseObukhov));
    PXE_T heat = PX_DLOG(height / z0h) - pxe_psih(pxe_zeta(height, inverseObukhov)) + pxe_psih(pxe_zeta(z0h, inverseObukhov));
    return PX_DMAX(PX_DMAX(momentum, 0.1) * PX_DMAX(heat, 0.1) / (PXE_KARMAN * PXE_KARMAN * u), 1.0e-3);
}

// 从叶宽和局地风速估算单叶边界层阻抗。
PX_FN PXE_T pxe_leafBoundaryResistance(PXE_T leafWidth, PXE_T leafWind)
{
    PXE_T u = PX_DISFINITE(leafWind) ? PX_DMAX(leafWind, 0.01) : 0.01;
    PXE_T w = PX_DISFINITE(leafWidth) ? leafWidth : 0.0;
    return 70.0 * PX_DSQRT(PX_DMAX(w / u, 1.0e-8));
}

// 按叶面积指数把单叶边界层阻抗折算到单位地表面积。
PX_FN PXE_T pxe_canopyLeafBoundaryResistance(PXE_T leafWidth, PXE_T leafWind, PXE_T lai)
{
    PXE_T area = PX_DISFINITE(lai) ? PX_DMAX(lai, 1.0e-6) : 1.0e-6;
    return pxe_leafBoundaryResistance(leafWidth, leafWind) / area;
}

// 串联冠层上方、土壤廓线及边界阻抗，并给总阻抗设正下限。
PX_FN PXE_T pxe_soilPathResistance(PXE_T above, PXE_T soilProfile, PXE_T soilBoundary)
{
    return PX_DMAX(above + soilProfile + soilBoundary, 1.0e-3);
}

// 按网络编码选择普通串联或 SCOPE 土壤路径阻抗。
PX_FN PXE_T pxe_canopySoilResistance(int network, PXE_T above, PXE_T lai, PXE_T soilProfile, PXE_T soilBoundary)
{
    if (network == 1) {
        PXE_T area = PX_DISFINITE(lai) ? PX_DMAX(lai, 0.0) : 0.0;
        return PX_DMAX((area + 1.0) * (above + soilProfile + soilBoundary), 1.0e-3);
    }
    return pxe_soilPathResistance(above, soilProfile, soilBoundary);
}

// 按网络编码计算折算到单位地表面积的冠层叶片阻抗。
PX_FN PXE_T pxe_canopyLeafResistanceGround(int network, PXE_T above, PXE_T lai, PXE_T leafWidth, PXE_T leafWind)
{
    if (network == 1) {
        PXE_T area = PX_DISFINITE(lai) ? PX_DMAX(lai, 1.0e-6) : 1.0e-6;
        return PX_DMAX(((area + 1.0) * above + pxe_leafBoundaryResistance(leafWidth, leafWind)) / area, 1.0e-3);
    }
    return PX_DMAX(above + pxe_canopyLeafBoundaryResistance(leafWidth, leafWind, lai), 1.0e-3);
}

// Tetens 饱和水汽压（hPa），输入 K（ue::saturationVapourPressure）。
PX_FN PXE_T pxe_saturationK(PXE_T kelvin)
{
    PXE_T c = kelvin - PXE_KELVIN;
    return 6.107 * PX_DPOW(10.0, 7.5 * c / (237.3 + c));
}
// 输入摄氏度（energy.cpp saturationVapourPressure：先加 273.15 再交给共用库，按原式保留这次往返的舍入）。
PX_FN PXE_T pxe_saturationC(PXE_T celsius) { return pxe_saturationK(celsius + PXE_KELVIN); }

// 由摄氏温度和饱和水汽压求饱和曲线斜率。
PX_FN PXE_T pxe_saturationSlope(PXE_T celsius)
{
    PXE_T es = pxe_saturationC(celsius);
    return es * PX_DLOG(10.0) * 7.5 * 237.3 / PX_DPOW(237.3 + celsius, 2.0);
}

// 按开尔文温度计算水的汽化潜热，单位 J/kg。
PX_FN PXE_T pxe_latentHeat(PXE_T kelvin) { return (2.501 - 0.002361 * (kelvin - 273.15)) * 1.0e6; }

// 将气压与水汽压从 hPa 换为 Pa 后计算湿空气密度。
PX_FN PXE_T pxe_airDensity(PX_IN(PxeForcing) forcing)
{
    PXE_T pressure = PX_DMAX(forcing.p, 1e-6) * 100.0;
    PXE_T vapour = PX_DMAX(forcing.ea, 0.0) * 100.0;
    PXE_T virtualTemperature = forcing.ta / (1.0 - 0.378 * vapour / pressure);
    return pressure / (PXE_RD * virtualTemperature);
}

// 凝露时只保留空气动力阻抗，蒸发时再计入表面阻抗。
PX_FN PXE_T pxe_vapourResistance(PXE_T ra, PXE_T rs, PXE_T ea, PXE_T esSurface)
{
    if (ea >= esSurface) return PX_DMAX(ra, 1.0e-3);
    return PX_DMAX(ra + PX_DMAX(rs, 0.0), 1.0e-3);
}

// ---------------------------------------------------------------- Ball–Berry 自洽求解（ue::ballBerrySolve，PXE_T）
// Farquhar 光合的系数（stomatalResistanceT 里 assimilation 回调捕获的量）。
struct PxeFarquhar {
    bool c4;
    PXE_T vcmax;
    PXE_T mm;
    PXE_T vsC3;
    PXE_T kpep;
    PXE_T je;
    PXE_T gamma;
    PXE_T effcon;
    PXE_T rd;
    PXE_T ppm2bar;
    bool cb6f;
    PXE_T cyclicYield;         // cb6f：环式电子流的 ATP 产率 nc（nl = 0.75 nc）
};

// 取受限判别式的减号根；二次项消失时改解线性方程。
PX_FN PXE_T pxe_smallerRoot(PXE_T a, PXE_T b, PXE_T c)
{
    if (a == 0.0) return -c / b;
    return (-b - PX_DSQRT(PX_DMAX(b * b - 4.0 * a * c, 0.0))) / (2.0 * a);
}

// 把胞间 CO₂ 浓度换成分压并按光合途径计算同化速率。
PX_FN PXE_T pxe_assimilation(PX_IN(PxeFarquhar) f, PXE_T ciPpm)
{
    PXE_T ci = ciPpm * f.ppm2bar;
    PXE_T vc = f.c4 ? f.vcmax : f.vcmax * (ci - f.gamma) / (f.mm + ci);
    PXE_T vs = f.c4 ? f.kpep * ci : f.vsC3;
    PXE_T ve = f.c4 ? f.je * f.effcon : f.je * (ci - f.gamma) / (ci + 2.0 * f.gamma) * f.effcon;
    // cb6f：je = PSI 电子流 JP700。Aj = JP700 / eta (Ci - G*) / (4 Ci + 8 G*)，eta = 1 - nl/nc + (3 + 7 G*/Ci) / ((4 + 8 G*/Ci) nc)，nl/nc = 0.75。
    if (f.cb6f) ve = f.je * (ci - f.gamma) / (ci + 2.0 * f.gamma + (3.0 * ci + 7.0 * f.gamma) / f.cyclicYield);
    // 2026-12-08 参数统一：Collatz 在补偿点以下同面元、体元取较大根（令 x = -v 后取较小根）。
    PXE_T v = !f.cb6f && vc < 0.0 ? -pxe_smallerRoot(0.8, vc + ve, vc * ve)
                                   : pxe_smallerRoot(0.8, -(vc + ve), vc * ve);
    PXE_T ag = pxe_smallerRoot(0.98, -(v + vs), v * vs);
    return ag - f.rd;
}

// 对非有限的同化结果以零回退，避免污染气孔迭代。
PX_FN PXE_T pxe_assimilationFinite(PX_IN(PxeFarquhar) f, PXE_T ci)
{
    PXE_T a = pxe_assimilation(f, ci);
    return PX_DISFINITE(a) ? a : 0.0;
}

// 按净同化和边界层导度估算叶面 CO₂，浓度设正下限。
PX_FN PXE_T pxe_leafSurfaceCO2(PXE_T ca, PXE_T assimilation, PXE_T gb)
{
    return PX_DMAX(ca - 1.37 * assimilation / PX_DMAX(gb, 1.0e-6), 1.0e-3);
}

// 用 Ball–Berry 关系计算气孔导度，无正同化时保留基础导度。
PX_FN PXE_T pxe_ballBerryConductance(PXE_T assimilation, PXE_T cs, PXE_T gb, PXE_T ea, PXE_T ei, PXE_T g0, PXE_T slope)
{
    PXE_T base = PX_DMAX(g0, 0.0);
    if (!(assimilation > 0.0) || !PX_DISFINITE(assimilation)) return base;
    PXE_T k = slope * assimilation / PX_DMAX(cs, 1.0e-3);
    PXE_T b0 = PX_DMAX(gb, 1.0e-6);
    PXE_T eiv = PX_DMAX(ei, 1.0e-6);
    PXE_T eav = PX_DMAX(ea, 0.0);
    if (!(eav < eiv)) return base + k;
    PXE_T b = b0 - base - k;
    PXE_T c = -b0 * (base + k * eav / eiv);
    PXE_T root = PX_DSQRT(PX_DMAX(b * b - 4.0 * c, 0.0));
    PXE_T gs = b > 0.0 ? -2.0 * c / (b + root) : (-b + root) / 2.0;
    return PX_DMAX(gs, base);
}

// 由叶面状态和气孔导度推算下一次胞间 CO₂ 目标。
PX_FN PXE_T pxe_ballBerryCiTarget(PXE_T assimilation, PXE_T ca, PXE_T gb, PXE_T ea, PXE_T ei, PXE_T g0, PXE_T slope, PXE_T ciMin)
{
    PXE_T a = assimilation;
    PXE_T cs = pxe_leafSurfaceCO2(ca, a, gb);
    if (!(a > 0.0)) {
        PXE_T base = PX_DMAX(g0, 0.0);
        return PX_DMAX(ciMin, base > 0.0 ? cs - 1.6 * a / base : cs);
    }
    PXE_T gs = pxe_ballBerryConductance(a, cs, gb, ea, ei, g0, slope);
    return PX_DMAX(ciMin, cs - 1.6 * a / PX_DMAX(gs, 1.0e-6));
}

// 返回 gs（mol m-2 s-1）并通过 netOut 输出叶片净同化速率 A_n（μmol CO2 m-2 leaf s-1）。
// 参数：Ca、gb、ea、ei、g0、斜率、Ci 下限比例（C3 0.3、C4 0.1）。
PX_FN PXE_T pxe_ballBerrySolveFull(PX_IN(PxeFarquhar) f, PXE_T caIn, PXE_T gb, PXE_T ea, PXE_T ei, PXE_T g0, PXE_T slope,
                                   PXE_T ciMinFraction, PX_OUT(PXE_T) netOut)
{
    PXE_T ca = PX_DISFINITE(caIn) ? PX_DMAX(caIn, 1.0e-3) : 1.0e-3;
    PXE_T ciMin = ciMinFraction * ca;
    PXE_T aCa = pxe_assimilationFinite(f, ca);
    PXE_T ci = ca;
    PXE_T a = aCa;
#ifdef PXE_AD
    if (aCa > 0.0) {
        double lower = PXE_VALUE(ciMin);
        double upper = PXE_VALUE(ca);
        double civ = upper;
        for (int iteration = 0; iteration < 40; ++iteration) {
            civ = 0.5 * (lower + upper);
            double target = PXE_VALUE(pxe_ballBerryCiTarget(pxe_assimilationFinite(f, PXE_T(civ)), ca, gb, ea, ei, g0, slope, ciMin));
            if (std::abs(civ - target) <= PXE_BB_TOL || upper - lower <= PXE_BB_TOL) break;
            if (civ > target) upper = civ;
            else lower = civ;
        }
        PXE_T ciT = PXE_T(civ);
        PXE_T residual = ciT - pxe_ballBerryCiTarget(pxe_assimilationFinite(f, ciT), ca, gb, ea, ei, g0, slope, ciMin);
        double step = std::max(1.0e-6 * std::abs(civ), 1.0e-6);
        double plus = (civ + step) - PXE_VALUE(pxe_ballBerryCiTarget(pxe_assimilationFinite(f, PXE_T(civ + step)), ca, gb, ea, ei, g0, slope, ciMin));
        double minus = (civ - step) - PXE_VALUE(pxe_ballBerryCiTarget(pxe_assimilationFinite(f, PXE_T(civ - step)), ca, gb, ea, ei, g0, slope, ciMin));
        double slopeF = (plus - minus) / (2.0 * step);
        if (std::isfinite(slopeF) && std::abs(slopeF) > 1.0e-12) ciT = ciT - (residual - PXE_T(PXE_VALUE(residual))) / slopeF;
        ci = ciT;
        a = pxe_assimilationFinite(f, ci);
    }
#else
    if (aCa > 0.0) {
        PXE_T lower = ciMin;
        PXE_T upper = ca;
        ci = upper;
        for (int iteration = 0; iteration < 40; ++iteration) {
            ci = 0.5 * (lower + upper);
            PXE_T target = pxe_ballBerryCiTarget(pxe_assimilationFinite(f, ci), ca, gb, ea, ei, g0, slope, ciMin);
            if (PX_DABS(ci - target) <= PXE_BB_TOL || upper - lower <= PXE_BB_TOL) break;
            if (ci > target) upper = ci;
            else lower = ci;
        }
        a = pxe_assimilationFinite(f, ci);
    }
#endif
    netOut = a;
    PXE_T cs = pxe_leafSurfaceCO2(ca, a, gb);
    PXE_T gs = pxe_ballBerryConductance(a, cs, gb, ea, ei, g0, slope);
    if (a > 0.0) gs = PX_DMAX(gs, 1.6 * a / PX_DMAX(cs - ciMin, 1.0e-3));
    return PX_DMAX(gs, 0.0);
}

// 调用完整气孔求解，仅保留返回值并忽略附加净同化输出。
PX_FN PXE_T pxe_ballBerrySolve(PX_IN(PxeFarquhar) f, PXE_T caIn, PXE_T gb, PXE_T ea, PXE_T ei, PXE_T g0, PXE_T slope, PXE_T ciMinFraction)
{
    PXE_T unusedNet = 0.0;
    return pxe_ballBerrySolveFull(f, caIn, gb, ea, ei, g0, slope, ciMinFraction, unusedNet);
}

// 叶片气孔阻抗（每单位叶面积，s m-1）与叶片总光合/净同化速率（μmol CO2 m-2 leaf s-1，同 VoxelEB 口径）。
PX_FN PXE_T pxe_leafBiochemistry(PX_IN(PxeSurface) s, PXE_T leafTemperature, PXE_T par, PXE_T vcmax25, PX_IN(PxeForcing) forcing,
                                 PXE_T density, PXE_T soilMoisture, PXE_T leafAero, PX_OUT(PXE_T) grossOut, PX_OUT(PXE_T) netOut)
{
    grossOut = 0.0;
    netOut = 0.0;
    if (s.pathway != 3 && s.pathway != 4) return 625000.0;
    bool c4 = s.pathway == 4;
    PXE_T effcon = c4 ? 1.0 / 6.0 : 1.0 / 5.0;
    PXE_T slti = s.leafTemperature[0];
    PXE_T shti = s.leafTemperature[1];
    PXE_T thl = s.leafTemperature[2];
    PXE_T thh = s.leafTemperature[3];
    PXE_T trdm = s.leafTemperature[4];
    PXE_T tcor = s.temperatureCorrection ? 1.0 : 0.0;
    PXE_T tref = 25.0 + 273.15;
    PXE_T kc25 = 350.0e-6;
    PXE_T ko25 = 450.0e-3;
    PXE_T p = PX_DMAX(forcing.p, 1e-6);
    PXE_T ca = s.co2;
    PXE_T oxygen = c4 ? 0.0 : (s.o2 * 1e-3) * (p * 1e-3);
    PXE_T kpep25 = (vcmax25 / 56.0) * 1e6;
    PXE_T kd = PX_DMAX(0.8738, 0.0301 * (leafTemperature - 273.15) + 0.0773);
    PXE_T qt = 0.1 * (leafTemperature - tref) * tcor;
    PXE_T th = 1.0 + tcor * PX_DEXP(shti * (leafTemperature - thh));
    PXE_T tl = 1.0 + tcor * PX_DEXP(slti * (thl - leafTemperature));
    PXE_T kc = kc25 * PX_DEXP(PX_DLOG(2.1) * qt);
    PXE_T ko = ko25 * PX_DEXP(PX_DLOG(1.2) * qt);
    PXE_T kpep = kpep25 * PX_DEXP(PX_DLOG(1.8) * qt);
    // 2026-12-08 参数统一：土壤水分 β 独立于材质 stress；后者为零时也不能丢失 β。
    PXE_T waterFactor = 1.0;
    if (s.moistureStress) {
        PXE_T saturation = PX_DMAX(s.saturatedMoisture, 1e-6);
        PXE_T wilting = s.stressWilting;
        PXE_T critical = s.stressCritical;
        PXE_T wetness = PX_DCLAMP(soilMoisture / saturation, 0.0, 1.0);
        waterFactor = PX_DCLAMP((wetness - wilting) / PX_DMAX(critical - wilting, 1e-6), 0.0, 1.0);
    }
    PXE_T stress = s.stress * waterFactor;
    PxeFarquhar f;
    PXE_T minCi;
    if (!c4) {
        f.vcmax = vcmax25 * PX_DEXP(PX_DLOG(2.1) * qt) / th * stress;
        f.mm = kc * (1.0 + oxygen / ko);
        f.vsC3 = vcmax25 / 2.0 * PX_DEXP(PX_DLOG(1.8) * qt);
        minCi = 0.3;
    } else {
        f.vcmax = vcmax25 * PX_DEXP(PX_DLOG(2.1) * qt) / (th * tl) * stress;
        f.mm = 0.0;
        f.vsC3 = 0.0;
        minCi = 0.1;
    }
    PXE_T specificity = 2600.0 * PX_DEXP(PX_DLOG(0.75) * qt);
    f.rd = s.respiration * vcmax25 * PX_DEXP(PX_DLOG(1.8) * qt) / (1.0 + PX_DEXP(1.3 * (leafTemperature - trdm)));
    PXE_T po0 = 4.0 / (0.05 + kd + 4.0);
    f.je = 0.5 * po0 * par;
    f.cb6f = s.cb6f && !c4;
    f.cyclicYield = 1.0;
    if (f.cb6f) {
        // JP700 = Q Vqmax / (Q + Vqmax / (a1 phi1max))；a1 = 1 - 0.52，phi1max = 14.5 / 15.1；Vqmax 活化能 43540 J/mol；
        // 高温失活放在 nl、nc 上（Hd = 152040 J/mol，S = 495 J/mol/K）。
        PXE_T dt = tcor * (leafTemperature - tref);
        PXE_T tk = tref + dt;
        PXE_T vqmax = PX_DMAX(s.cb6fRatio * vcmax25 * PX_DEXP(43540.0 / 8.314 * dt / (tref * tk)), 1.0e-6);
        PXE_T q = PX_DMAX(par, 0.0);
        f.je = q * vqmax / (q + vqmax / (0.48 * 14.5 / 15.1));
        f.cyclicYield = (1.0 + PX_DEXP((495.0 * tref - 152040.0) / (8.314 * tref))) / (1.0 + PX_DEXP((495.0 * tk - 152040.0) / (8.314 * tk)));
    }
    f.gamma = 0.5 * oxygen / specificity;
    f.ppm2bar = 1e-6 * (p * 1e-3);
    f.c4 = c4;
    f.kpep = kpep;
    f.effcon = effcon;
    PXE_T gb = (1.0 / PX_DMAX(leafAero, 1e-3)) * PX_DMAX(density, 1.0e-6) / 28.96e-3;
    PXE_T netA = 0.0;
    // 2026-12-20（方法选项 #15 leafStressTarget）：vcmaxG0 时同一 β 也乘 g0（只有土壤水分胁迫部分；地类 stress 照旧只乘 Vcmax），
    // 土壤干到 β = 0 时不再留 g0 × LAI 的残余蒸腾。FLUXNET 205 站 2000–2014：草地 LE RMSE 58.9 → 51.8 W/m²。vcmax 时与原式逐位相同。
    PXE_T g0 = PX_DMAX(s.stomatalG0, 0.0);
    if (s.stressG0) g0 = g0 * waterFactor;
    // 同面元、体元：无光、无 CO₂、零斜率或完全胁迫时仅保留暗呼吸及残余导度，避免 Ci 下限反抬 gs。
    PXE_T gs = g0;
    if (par <= 0.0 || ca <= 0.0 || s.ballBerrySlope == 0.0 || stress <= 0.0) netA = -f.rd;
    else gs = pxe_ballBerrySolveFull(f, ca, gb, PX_DMAX(forcing.ea, 0.0), pxe_saturationK(leafTemperature),
                                     g0, s.ballBerrySlope, minCi, netA);
    netOut = PX_DISFINITE(netA) ? netA : 0.0;
    grossOut = PX_DISFINITE(netA + f.rd) ? PX_DMAX(netA + f.rd, 0.0) : 0.0;
    gs = PX_DISFINITE(gs) ? gs : 0.0;
    gs = PX_DMAX(gs, g0);
    PXE_T resistance = (density / (PXE_MAIR * 1e-3)) / PX_DMAX(gs, 1e-12);
    return PX_DCLAMP(resistance, 1.0, 625000.0);
}

// 叶片气孔阻抗（每单位叶面积，s m-1；stomatalResistanceT<PXE_T>）。
PX_FN PXE_T pxe_stomatalResistance(PX_IN(PxeSurface) s, PXE_T leafTemperature, PXE_T par, PXE_T vcmax25, PX_IN(PxeForcing) forcing,
                                    PXE_T density, PXE_T soilMoisture, PXE_T leafAero)
{
    PXE_T unusedGross = 0.0, unusedNet = 0.0;
    return pxe_leafBiochemistry(s, leafTemperature, par, vcmax25, forcing, density, soilMoisture, leafAero, unusedGross, unusedNet);
}

// 在固定阻力与含水量驱动的土壤表面阻力之间选择。
PX_FN PXE_T pxe_soilSurfaceResistance(PX_IN(PxeSurface) s, PXE_T moisture)
{
    if (!s.moistureResistance) return PX_DMAX(s.fixedResistance, 0.0);
    PXE_T saturation = PX_DISFINITE(s.saturatedMoisture) ? PX_DMAX(s.saturatedMoisture, 1.0e-6) : 1.0e-6;
    PXE_T theta = PX_DISFINITE(moisture) ? moisture : 0.0;
    return PX_DEXP(8.206 - 4.255 * PX_DCLAMP(theta / saturation, 0.0, 1.0));
}

// ---------------------------------------------------------------- 土壤热传导（heat_conduction.cpp）
PX_FN PXE_T pxe_inertia(PX_IN(PxeSurface) s)
{
#ifdef __cplusplus
    if (s.hasInertia) return s.inertiaValue;
#endif
    return PX_DSQRT(s.conductivity * s.volumetricCapacity);
}

// 按历史温度和时间间隔加权计算地表储热通量。
PX_FN PXE_T pxe_surfaceHeatFlux(PXE_T temperature, PX_IN(PxeSoil) soil, PX_IN(PxeIntervals) intervals, PXE_T dtSeconds, PXE_T inertia)
{
    PXE_T dt = PX_DMAX(dtSeconds, 1.0);
    PXE_T elapsed = 0.0;
    PXE_T weighted = 0.0;
    for (int index = 0; index < soil.historyCount; ++index) {
        PXE_T duration = index == 0 ? dt : (index - 1 < intervals.count ? intervals.values[index - 1] : dt);
        PXE_T interval = PX_DMAX(duration, 1.0);
        PXE_T end = PX_DMIN(elapsed + interval, PXE_HISTORY_SECONDS);
        PXE_T newer = index == 0 ? temperature : soil.history[index - 1];
        weighted += (newer - soil.history[index]) / interval * (PX_DSQRT(end) - PX_DSQRT(elapsed));
        elapsed += interval;
        if (elapsed >= PXE_HISTORY_SECONDS) break;
    }
    return 2.0 * inertia / PX_DSQRT(3.14159265358979323846) * weighted;
}

#ifndef PXE_RESIDUAL_ONLY
// 隐式土柱一步（columnProfile）：old 为 18 个节点（地表 + 17 层底），返回新剖面写入 result（result[0] = 地表）。
PX_FN void pxe_columnProfile(PX_IN_ARR(PXE_T) old[PXE_COLUMN], PXE_T surface, PX_IN(PxeSurface) s, PXE_T dt,
                             PX_OUT_ARR(PXE_T) result[PXE_COLUMN])
{
    PXE_T conductance[PXE_LAYER_COUNT];
    PXE_T storage[PXE_LAYER_COUNT];
    PXE_T lower[PXE_LAYER_COUNT];
    PXE_T upper[PXE_LAYER_COUNT];
    PXE_T diagonal[PXE_LAYER_COUNT];
    PXE_T rhs[PXE_LAYER_COUNT];
    for (int index = 0; index < PXE_LAYER_COUNT; ++index) conductance[index] = s.conductivity / PXE_LAYER(index);
    for (int index = 0; index < PXE_LAYER_COUNT; ++index) {
        PXE_T above = PXE_LAYER(index);
        PXE_T below = index + 1 < PXE_LAYER_COUNT ? PXE_LAYER(index + 1) : 0.0;
        storage[index] = s.volumetricCapacity * 0.5 * (above + below) / dt;
    }
    for (int index = 0; index < PXE_LAYER_COUNT; ++index) {
        PXE_T above = conductance[index];
        PXE_T below = index + 1 < PXE_LAYER_COUNT ? conductance[index + 1] : 0.0;
        lower[index] = index > 0 ? -above : 0.0;
        upper[index] = -below;
        diagonal[index] = storage[index] + above + below;
        rhs[index] = storage[index] * old[index + 1];
    }
    if (s.fixedBottom) {
        PXE_T bottom = PX_DISFINITE(s.bottomTemperature) ? s.bottomTemperature : old[PXE_LAYER_COUNT];
        lower[PXE_LAYER_COUNT - 1] = 0.0;
        upper[PXE_LAYER_COUNT - 1] = 0.0;
        diagonal[PXE_LAYER_COUNT - 1] = 1.0;
        rhs[PXE_LAYER_COUNT - 1] = bottom;
    }
    rhs[0] += conductance[0] * surface;
    for (int index = 1; index < PXE_LAYER_COUNT; ++index) {
        PXE_T multiplier = lower[index] / diagonal[index - 1];
        diagonal[index] -= multiplier * upper[index - 1];
        rhs[index] -= multiplier * rhs[index - 1];
    }
    result[PXE_LAYER_COUNT] = rhs[PXE_LAYER_COUNT - 1] / diagonal[PXE_LAYER_COUNT - 1];
    for (int index = PXE_LAYER_COUNT - 2; index >= 0; --index)
        result[index + 1] = (rhs[index] - upper[index] * result[index + 2]) / diagonal[index];
    result[0] = surface;
}

// columnStart：剖面补齐 / 截断到 18 个节点（空剖面用 temperature 填）。
PX_FN void pxe_columnStart(PX_IN(PxeSoil) soil, PXE_T temperature, PX_OUT_ARR(PXE_T) old[PXE_COLUMN])
{
    int count = soil.profileCount;
    int lastIndex = (count < PXE_COLUMN ? count : PXE_COLUMN) - 1;
    PXE_T last = count > 0 ? soil.profile[lastIndex] : temperature;
    for (int index = 0; index < PXE_COLUMN; ++index) old[index] = index < count ? soil.profile[index] : last;
    if (count == 0) old[0] = temperature;
}

#endif  // PXE_RESIDUAL_ONLY

// depthHeatFlux 的线性化 G = intercept + slope·T（每个节点一次）；剖面为空（冷启动）时 cached = false（G 取 0）。
struct PxeDepthLinear {
    bool cached;
    PXE_T slope;
    PXE_T intercept;
};

#ifndef PXE_RESIDUAL_ONLY
// 将土柱响应预先化为斜率与截距，供本时次反复求值。
PX_FN PxeDepthLinear pxe_depthLinear(PX_IN(PxeSoil) soil, PXE_T dtSeconds, PX_IN(PxeSurface) s)
{
    PxeDepthLinear result;
    result.cached = false;
    result.slope = 0.0;
    result.intercept = 0.0;
    if (soil.profileCount == 0) return result;
    PXE_T dt = PX_DMAX(dtSeconds, 1.0);
    PXE_T old[PXE_COLUMN];
    pxe_columnStart(soil, soil.profile[0], old);
    PXE_T zero[PXE_COLUMN];
    PXE_T unit[PXE_COLUMN];
    pxe_columnProfile(old, 0.0, s, dt, zero);
    pxe_columnProfile(old, 1.0, s, dt, unit);
    PXE_T response = unit[1] - zero[1];
    PXE_T conduction = s.conductivity / PXE_LAYER(0);
    PXE_T storage = s.volumetricCapacity * 0.5 * PXE_LAYER(0) / dt;
    result.slope = conduction * (1.0 - response) + storage;
    result.intercept = -conduction * zero[1] - storage * old[0];
    result.cached = true;
    return result;
}

// 历史前插当前组分温度（保留到 7 h）。
// 新的间隔表对场景内所有像元相同，由 pxe_advanceIntervals 单独求（GPU 主机端 / 原 C++）。
PX_FN void pxe_advanceHistory(PXE_T temperature, PX_INOUT(PxeSoil) soil, PX_IN(PxeIntervals) intervals, PXE_T dtSeconds)
{
    PXE_T dt = PX_DMAX(dtSeconds, 1.0);
    PXE_T elapsed = 0.0;
    int retained = 0;
    for (int index = 0; index <= intervals.count; ++index) {
        PXE_T interval = index == 0 ? dt : intervals.values[index - 1];
        elapsed += interval;
        ++retained;
        if (elapsed >= PXE_HISTORY_SECONDS) break;
    }
    int count = soil.historyCount + 1;
    if (count > retained + 1) count = retained + 1;
    if (count > PXE_HISTORY) count = PXE_HISTORY;
    for (int index = count - 1; index >= 1; --index) soil.history[index] = soil.history[index - 1];
    soil.history[0] = temperature;
    soil.historyCount = count;
}

// 两个地表共用上一时刻的 G(T) = a + bT，故按面积混合上边界与混合热通量等价。
// 缺测保持时不使用本时次的短波，沿用上一时次的混合边界（profile[0]）。
PX_FN void pxe_commitSoil(PX_INOUT(PxeState) state, PX_IN(PxeIntervals) intervals, PXE_T dtSeconds,
                          PX_IN(PxeSurface) s, PXE_T sunFraction, bool hold)
{
    pxe_advanceHistory(state.soilSunlit, state.sun, intervals, dtSeconds);
    pxe_advanceHistory(state.soilShaded, state.shade, intervals, dtSeconds);
    if (s.soilHeatMethod != 2) return;
    PXE_T boundary = hold && state.sun.profileCount > 0 ? state.sun.profile[0]
        : sunFraction * state.soilSunlit + (1.0 - sunFraction) * state.soilShaded;
    PXE_T old[PXE_COLUMN];
    pxe_columnStart(state.sun, boundary, old);
    PXE_T next[PXE_COLUMN];
    pxe_columnProfile(old, boundary, s, PX_DMAX(dtSeconds, 1.0), next);
    for (int index = 0; index < PXE_COLUMN; ++index) {
        state.sun.profile[index] = next[index];
        state.shade.profile[index] = next[index];
    }
    state.sun.profileCount = PXE_COLUMN;
    state.shade.profileCount = PXE_COLUMN;
}

// 推进热历史所用的时间间隔，截取有效窗口内的记录。
PX_FN void pxe_advanceIntervals(PX_IN(PxeIntervals) intervals, PXE_T dtSeconds, PX_OUT(PxeIntervals) result)
{
    PXE_T dt = PX_DMAX(dtSeconds, 1.0);
    PXE_T elapsed = 0.0;
    int retained = 0;
    for (int index = 0; index <= intervals.count; ++index) {
        PXE_T interval = index == 0 ? dt : intervals.values[index - 1];
        elapsed += interval;
        ++retained;
        if (elapsed >= PXE_HISTORY_SECONDS) break;
    }
    int count = retained < intervals.count + 1 ? retained : intervals.count + 1;
    if (count > PXE_HISTORY) count = PXE_HISTORY;
    for (int index = 0; index < PXE_HISTORY; ++index) result.values[index] = 0.0;
    for (int index = 0; index < count; ++index) result.values[index] = index == 0 ? dt : intervals.values[index - 1];
    result.count = count;
}

#endif  // PXE_RESIDUAL_ONLY

// ---------------------------------------------------------------- 阻抗网络（energy.cpp aerodynamicResistances<PXE_T>）
struct PxeResistances {
    PXE_T commonHeat;  // 冠层空气至参考高度的共享感热路径（不从水汽阻抗扣除）
    PXE_T leaf;
    PXE_T soil;
    PXE_T ustar;
    PXE_T displacement;
    PXE_T height;
    PXE_T roughness;
    PXE_T weight;
    bool limited;
};

// 在 LAI 从 0 到 0.5 之间平滑过渡裸土与冠层贡献。
PX_FN PXE_T pxe_canopyWeight(PXE_T lai)
{
    PXE_T x = PX_DCLAMP(lai / 0.5, 0.0, 1.0);
    return x * x * (3.0 - 2.0 * x);
}

// 按裸土粗糙度和当前强迫求无冠层空气动力阻抗。
PX_FN PXE_T pxe_bareSoilResistance(PX_IN(PxeSurface) s, PX_IN(PxeForcing) forcing, PXE_T height, PXE_T wind, PXE_T ustar,
                                    PXE_T inverseObukhov, PXE_T density, PXE_T sceneSensible)
{
    PXE_T viscosity = pxe_airKinematicViscosity(forcing.ta, forcing.p * 100.0);
    PXE_T kb = pxe_heatRoughnessKb(s.heatRoughnessScheme, s.groundRoughness, ustar, sceneSensible, density, viscosity, s.heatRoughnessKb);
    return pxe_bulkResistance(height, s.groundRoughness, kb, wind, inverseObukhov);
}

// 对正参数分段计算对数比值，降低极端参数下的舍入误差。
PX_FN PXE_T pxe_logRatio(PXE_T argument0)
{
    PXE_T argument = PX_DMAX(argument0, 1e-8);
    if (argument > 50.0) return PX_DLOG1P(-2.0 * PX_DEXP(-argument));
    PXE_T e = PX_DEXP(argument);
    return PX_DLOG((e - 1.0) / (e + 1.0));
}

// 组装地面路径阻抗，林下雪面采用温差平滑过渡而非重复叠加。
PX_FN PXE_T pxe_groundPath(PX_IN(PxeSurface) s, PXE_T soilProfile, PXE_T ustar, PXE_T airMinusGround)
{
    if (s.canopyUnstable > 0.0) {
        // 林下雪面：地气温差 ±1 K 内平滑过渡，替换整段廓线和边界层，而不是再加一次。
        PXE_T x = PX_DCLAMP(0.5 + 0.5 * airMinusGround, 0.0, 1.0);
        return s.canopyUnstable + (s.canopyStable - s.canopyUnstable) * x * x * (3.0 - 2.0 * x);
    }
    PXE_T boundary = s.boundaryKb > 0.0 ? s.boundaryKb / (PXE_KARMAN * PX_DMAX(ustar, 0.01)) : s.soilBoundary;
    return soilProfile + boundary;
}

// 将风速、植被和地面路径组合成各组分的空气动力阻抗。
PX_FN PxeResistances pxe_resistances(PX_IN(PxeSurface) s, PX_IN(PxeForcing) forcing, PXE_T inverseObukhov, PXE_T density,
                                    PXE_T sceneSensible, PXE_T airMinusGround)
{
    PxeResistances result;
    result.commonHeat = 0.0;
    result.leaf = 0.0;
    result.soil = 0.0;
    result.ustar = 0.001;
    result.displacement = 0.0;
    result.height = 1.0;
    result.roughness = s.groundRoughness;
    result.weight = 0.0;
    result.limited = false;
    PXE_T lai = PX_DMAX(s.lai, 0.0);
    PXE_T hc = PX_DMAX(s.height, 0.1);
    PXE_T cap = s.maxResistance > 0.0 ? s.maxResistance : PX_DINF;
    PXE_T wstar = pxe_convectiveVelocity(sceneSensible, density, forcing.ta);
    PXE_T wind0 = pxe_effectiveWind(PX_DMAX(PX_DMAX(forcing.wind, s.minWindSpeed), 0.01), wstar);
    PXE_T wind = wind0;
    PXE_T z = PX_DMAX(s.referenceHeight, hc + 0.1);
    PXE_T weight = pxe_canopyWeight(lai);
    PXE_T profileReference = z + weight * (PX_DMAX(z, 2.5 * hc) - z);
    PXE_T referenceZeta = profileReference * inverseObukhov;
    result.limited = referenceZeta > 1.0 || referenceZeta < -5.0;
    // 对整条廓线使用同一个受限的 1/L，避免各高度独立截断后出现不一致的梯度。
    if (s.canopyNetwork == 0) inverseObukhov = PX_DCLAMP(inverseObukhov, -5.0 / profileReference, 1.0 / profileReference);
    result.weight = weight;
    // 裸土整体阻抗：无叶与稀疏植被（权重 < 1）两处用同一组参数，只算一次（GPU 核的代码量；值与原式两处分别计算相同）。
    bool leafy = lai > 0.0;
    PXE_T bareUstar = 0.0;
    PXE_T bareSoil = 0.0;
    if (!leafy || weight < 1.0) {
        bareUstar = pxe_frictionVelocity(wind0, z, s.groundRoughness, inverseObukhov);
        bareSoil = PX_DMIN(pxe_bareSoilResistance(s, forcing, z, wind0, bareUstar, inverseObukhov, density, sceneSensible), cap);
    }
    if (!leafy) {
        result.ustar = bareUstar;
        result.soil = bareSoil;
        result.leaf = 0.0;
        result.height = z;
        result.weight = 0.0;
        return result;
    }
    PXE_T sq = PX_DSQRT(PX_DMAX(s.cd1 * lai / 2.0, 1e-8));
    PXE_T g1 = PX_DMAX(PX_DPOW(PX_DMAX(s.cssoil + s.cr * lai / 2.0, 1e-8), -0.5), 3.3);
    PXE_T n = s.cd * lai / (2.0 * PXE_KARMAN * PXE_KARMAN);
    PXE_T zr = 2.5 * hc;
    PXE_T displacement = hc * (1.0 - (1.0 - PX_DEXP(-sq)) / sq);
    PXE_T roughness = PX_DMAX((hc - displacement) * PX_DEXP(-PXE_KARMAN * g1 + s.psicor), 1e-4);
    PXE_T ustar = pxe_frictionVelocity(wind, z - displacement, roughness, inverseObukhov);
    PXE_T kh = pxe_canopyTopKh(ustar, zr, hc, displacement, inverseObukhov);
    PXE_T canopyWind = pxe_windAtHeight(wind, z - displacement, hc - displacement, roughness, inverseObukhov);
    PXE_T rai = z > zr ? 1.0 / (PXE_KARMAN * ustar) *
        (PX_DLOG(PX_DMAX((z - displacement) / PX_DMAX(zr - displacement, 1e-6), 1.01)) -
         pxe_psih(pxe_zeta(z - displacement, inverseObukhov)) + pxe_psih(pxe_zeta(zr - displacement, inverseObukhov))) : 0.0;
    PXE_T rar;
    if (s.canopyNetwork == 0) {
        // 只积分到实际参考高度；phiMean 是区间内热量稳定度函数的解析平均。
        PXE_T upper = PX_DMIN(z, zr);
        PXE_T za = pxe_zeta(hc - displacement, inverseObukhov);
        PXE_T zb = pxe_zeta(upper - displacement, inverseObukhov);
        PXE_T phiMean = za < 0.0 ? 2.0 / (PX_DSQRT(1.0 - 16.0 * za) + PX_DSQRT(1.0 - 16.0 * zb)) : 1.0 + 2.5 * (za + zb);
        rar = (upper - hc) * phiMean / (PXE_KARMAN * ustar * (zr - displacement));
    } else {
        rar = pxe_roughnessSublayerResistance(ustar, zr, hc, displacement, inverseObukhov);
    }
    bool thin = s.canopyNetwork == 0 && n >= 0.0 && n < 1e-5;
    bool nPositive = !thin && n > 1e-12;
    PXE_T profile = nPositive ? hc * PX_DSINH(n) / (n * kh) : hc / kh;
    PXE_T rac = nPositive ? profile * (pxe_logRatio(n) - pxe_logRatio(n * (roughness + displacement) / hc)) : 0.0;
    PXE_T windLeaf = PX_DMAX(canopyWind * PX_DEXP(n * ((roughness + displacement) / hc - 1.0)), 0.01);
    PXE_T soilProfile = nPositive
        ? profile * (pxe_logRatio(n * (roughness + displacement) / hc) - pxe_logRatio(n * s.groundRoughness / hc))
        : 0.0;
    if (thin) {
        rac = profile * PX_DLOG(hc / (roughness + displacement));
        soilProfile = profile * PX_DLOG((roughness + displacement) / s.groundRoughness);
    }
    PXE_T above = PX_DMIN(rai + rar + rac, cap);
    if (s.canopyNetwork == 0) result.commonHeat = weight * above;
    PXE_T boundary = pxe_canopyLeafBoundaryResistance(s.leafWidth, windLeaf, lai);
    result.leaf = boundary <= cap ? pxe_canopyLeafResistanceGround(s.canopyNetwork, above, lai, s.leafWidth, windLeaf)
                                  : pxe_soilPathResistance(above, cap, 0.0);
    PXE_T soilPath = pxe_groundPath(s, soilProfile, ustar, airMinusGround);
    result.soil = soilPath <= cap ? pxe_canopySoilResistance(s.canopyNetwork, above, lai, soilPath, 0.0)
                                  : pxe_soilPathResistance(above, cap, 0.0);
    result.ustar = ustar;
    result.displacement = displacement;
    result.height = z;
    result.roughness = roughness;
    if (weight < 1.0) {
        result.ustar = weight * result.ustar + (1.0 - weight) * bareUstar;
        result.soil = weight * result.soil + (1.0 - weight) * bareSoil;
        result.displacement *= weight;
        result.roughness = PX_DEXP(weight * PX_DLOG(result.roughness) + (1.0 - weight) * PX_DLOG(s.groundRoughness));
    }
    return result;
}

// hom3 长波（radiosity.cpp homLongwave）：实现在 pixel_canopy.h 的 px_homLongwave（CPU、同化 Ad 与 GPU 共用），σ 取引擎常数。
PX_FN void pxe_homLongwave(PX_IN(PxHom) nodes, PXE_T leafEmissivity, PXE_T soilEmissivity, PXE_T sky, PXE_T tss, PXE_T tsh, PXE_T tls,
                           PXE_T tlh, PXE_T sunZenithDeg, bool sunlit, PX_OUT_ARR(PXE_T) result[4])
{
    PxFour f = px_homLongwave(nodes, leafEmissivity, soilEmissivity, PXE_VALUE(sky), tss, tsh, tls, tlh, PXE_VALUE(sunZenithDeg), sunlit, PXE_SIGMA);
    result[0] = f.soilSun;
    result[1] = f.soilShade;
    result[2] = f.leafSun;
    result[3] = f.leafShade;
}

// ---------------------------------------------------------------- 四组分平衡（energy.cpp balances / fluxes）
// 组分顺序（数组下标）：0 光照土壤，1 阴影土壤，2 光照叶片，3 阴影叶片。各组分的计算互不依赖，按下标循环（GPU 核里只有一个调用点），
// 运算与原式逐一相同。
struct PxeComponent {
    PXE_T net;
    PXE_T sensible;
    PXE_T latent;
    PXE_T ground;
    PXE_T residual;
    PXE_T melt;
};

// 反馈误差反号时减半松弛因子，同号时逐步恢复。
PX_FN PXE_T pxe_stabilityRelaxation(PXE_T relax, PXE_T previousError, PXE_T error)
{
    return previousError * error < 0.0 ? PX_DMAX(0.02, relax * 0.5) : PX_DMIN(0.5, relax * 1.1);
}

// 只将达到冰点上限时的正余热划给融化。降温时仍按负残差迭代。
PX_FN PXE_T pxe_meltSurplus(PXE_T temperature, PXE_T cap, PX_INOUT(PXE_T) residual)
{
    if (temperature >= cap && residual > 0.0 && PX_DISFINITE(residual)) {
        PXE_T melt = residual;
        residual = 0.0;
        return melt;
    }
    return 0.0;
}

struct PxeSolution {
    PxeComponent component[4];
    PxeResistances aero;
    PXE_T soilResistance;
    PXE_T leafResistance[2];   // 光照、阴影叶片（每单位地面）
    PXE_T leafGross[2];        // 光照、阴影单叶总光合（μmol CO2 m-2 leaf s-1）
    PXE_T leafNet[2];          // 光照、阴影单叶净同化（μmol CO2 m-2 leaf s-1）
    PXE_T sceneSensible;
    PXE_T gustResidual;
    PXE_T density;
    PXE_T soilSunlitFraction;
    PXE_T laiSunlit;
    PXE_T maxResidual;
    PXE_T sceneMelt;
    bool melting;
};

// 每个节点不变的量：hom3 节点、土柱线性化、长波算子、短波、强迫、时间步、间隔表。
struct PxeNode {
    PxeForcing forcing;
    PxeShortwave shortwave;
    PXE_T szaDeg;
    bool sunlit;
    PXE_T dtSeconds;
    PXE_T density;
    PxHom hom;
    PxeDepthLinear depth;
    PXE_T operatorMatrix[4][5];
    PxeIntervals intervals;
    PXE_T soilArea;         // 每单位水平面积的土壤表面积（统计锥随太阳位置变，见 cone_energy.h coneSoilArea；其余 1）
    int deferAfter;         // GPU 第一遍：迭代这么多次仍未闭合的像元推迟到第二遍（见 pxe_solveEnergyNode）；0 = 不推迟（CPU）
#ifdef __cplusplus
    // C++ 专用（longwaveMode 2，有叶时每次求值调用）：垄行 / 树冠按 row3 / crown2 节点求全阶长波（structured_canopy.h
    // structuredLongwave，与原 energy.cpp balances 相同）。GPU 上垄行 / 树冠用 4×5 线性算子（longwaveMode 1）。
    void (*structuredLongwave)(const void* context, PXE_T leafEmissivity, PXE_T soilEmissivity, PXE_T sky, const PXE_T* t, PXE_T* out) = nullptr;
    const void* structuredContext = nullptr;
    // C++ 专用：false 时不进入 1/L 括号法回退（原 solveEnergyNode 的 bracketFallback = false；PixelEB 总是 true，GPU 总是启用）。
    bool bracketFallback = true;
#endif
};

// fluxes()：按温度 t[4]、1/L、阵风显热求四组分通量，写入 solution（土壤热历史取自 state）。
PX_FN void pxe_fluxes(PX_IN(PxeSurface) s, PX_IN(PxeNode) node, PXE_T inverseObukhov, PXE_T sceneSensible, PX_IN_ARR(PXE_T) t[4],
                      PX_IN(PxeState) state, PX_INOUT(PxeSolution) solution)
{
    PXE_T lai = PX_DMAX(s.lai, 0.0);
    bool leaves = lai > 0.0;
    PXE_T density = node.density;
    PXE_T soilSunFraction = PX_DCLAMP(node.shortwave.soilSunlitFraction, 0.0, 1.0);
    PXE_T groundTemperature = t[1] + soilSunFraction * (t[0] - t[1]);
    PxeResistances aero = pxe_resistances(s, node.forcing, inverseObukhov, density, sceneSensible, node.forcing.ta - groundTemperature);
    solution.aero = aero;
    solution.density = density;
    PXE_T eToQ = PXE_MH2O / PXE_MAIR / PX_DMAX(node.forcing.p, 1e-6);
    PXE_T qa = node.forcing.ea * eToQ;
    PXE_T longwave[4];
    if (s.longwaveMode == 1) {
        PXE_T x[5];
        x[0] = PX_DMAX(node.forcing.longwave, 0.0);
        for (int k = 0; k < 4; ++k) x[k + 1] = PXE_SIGMA * PX_DPOW(t[k], 4.0);
        for (int c = 0; c < 4; ++c) {
            longwave[c] = 0.0;
            for (int k = 0; k < 5; ++k) longwave[c] += node.operatorMatrix[c][k] * x[k];
        }
    }
#ifdef __cplusplus
    else if (s.longwaveMode == 2 && leaves && node.structuredLongwave) {
        node.structuredLongwave(node.structuredContext, s.leafEmissivity, s.soilEmissivity, node.forcing.longwave, t, longwave);
    }
#endif
    else if (leaves) {
        pxe_homLongwave(node.hom, s.leafEmissivity, s.soilEmissivity, node.forcing.longwave, t[0], t[1], t[2], t[3], node.szaDeg, node.sunlit,
                        longwave);
    } else {
        longwave[0] = s.soilEmissivity * node.forcing.longwave;
        longwave[1] = longwave[0];
        longwave[2] = 0.0;
        longwave[3] = 0.0;
    }
    PxeShortwave sw = node.shortwave;
    PXE_T incoming[4];
    incoming[0] = sw.soilDirect + sw.soilDiffuseSun + longwave[0];
    incoming[1] = sw.soilDiffuseShade + longwave[1];
    incoming[2] = sw.leafDirect + sw.leafDiffuseSun + longwave[2];
    incoming[3] = sw.leafDiffuseShade + longwave[3];
    PXE_T raLeaf = PX_DMAX(aero.leaf, 1.0);
    PXE_T raSoil = PX_DMAX(aero.soil, 1.0);
    PXE_T laiSunlit = PX_DCLAMP(sw.laiSunlit, 0.0, lai);
    PXE_T heatAir = node.forcing.ta;
    PXE_T heatLeaf = raLeaf;
    PXE_T heatSoil = raSoil;
    if (leaves && aero.commonHeat > 0.0) {
        heatLeaf = PX_DMAX(raLeaf - aero.commonHeat, 1.0e-6);
        heatSoil = PX_DMAX(raSoil - aero.commonHeat, 1.0e-6);
        PXE_T leafTemperature = t[3] + (laiSunlit / lai) * (t[2] - t[3]);
        PXE_T gl = 1.0 / heatLeaf;
        PXE_T gs = node.soilArea / heatSoil;
        heatAir = heatAir + (gl * (leafTemperature - heatAir) + gs * (groundTemperature - heatAir)) /
                            (gl + gs + 1.0 / aero.commonHeat);
    }
    solution.soilResistance = PX_DMAX(pxe_soilSurfaceResistance(s, s.soilMoisture), 0.0);
    solution.leafResistance[0] = 625000.0;
    solution.leafResistance[1] = 625000.0;
    solution.leafGross[0] = 0.0;
    solution.leafGross[1] = 0.0;
    solution.leafNet[0] = 0.0;
    solution.leafNet[1] = 0.0;
    if (leaves) {
        PXE_T leafAero = raLeaf * lai;
        for (int k = 0; k < 2; ++k) {
            PXE_T grossLeaf = 0.0, netLeaf = 0.0;
            solution.leafResistance[k] = pxe_leafBiochemistry(s, t[2 + k], k == 0 ? sw.parSun : sw.parShade, s.vcmax, node.forcing, density,
                                                              s.soilMoisture, leafAero, grossLeaf, netLeaf) / lai;
            solution.leafGross[k] = grossLeaf;
            solution.leafNet[k] = netLeaf;
        }
    }
    for (int k = 0; k < 4; ++k) {
        PxeComponent flux;
        flux.net = 0.0;
        flux.sensible = 0.0;
        flux.latent = 0.0;
        flux.ground = 0.0;
        flux.residual = 0.0;
        flux.melt = 0.0;
        bool leaf = k >= 2;
        if (!leaf || leaves) {
            PXE_T temperature = t[k];
            PXE_T resistanceAero = PX_DMAX(leaf ? raLeaf : raSoil, 1.0);
            PXE_T resistanceSurface = PX_DMAX(leaf ? solution.leafResistance[k - 2] : solution.soilResistance, 0.0);
            PXE_T absorbed = leaf ? lai * incoming[k] : incoming[k];
            PXE_T factor = leaf ? 2.0 * lai : 1.0;
            PXE_T emissivity = leaf ? s.leafEmissivity : s.soilEmissivity;
            PXE_T es = pxe_saturationK((temperature - 273.15) + PXE_KELVIN);
            PXE_T qi = es * eToQ;
            PXE_T lambda = pxe_latentHeat(temperature);
            flux.latent = density / pxe_vapourResistance(resistanceAero, resistanceSurface, node.forcing.ea, es) * lambda * (qi - qa);
            flux.sensible = density * PXE_CP / (leaf ? heatLeaf : heatSoil) * (temperature - heatAir);
            flux.net = absorbed - emissivity * PXE_SIGMA * PX_DPOW(temperature, 4.0) * factor;
            if (!leaf) {
                // 土壤热通量：direct = f·Rn；surface = 7 h 历史卷积；depth = 土柱线性化（冷启动为 0）。
                if (s.soilHeatMethod == 0) flux.ground = flux.net * s.soilHeatFraction;
                else if (s.soilHeatMethod == 1)
                    flux.ground = pxe_surfaceHeatFlux(temperature, k == 0 ? state.sun : state.shade, node.intervals, node.dtSeconds, pxe_inertia(s));
                else {
                    flux.ground = node.depth.cached ? node.depth.intercept + node.depth.slope * temperature : 0.0;
                }
            }
            flux.residual = streamBudgetResidual(flux.net, flux.sensible, flux.latent, flux.ground, PXE_T(0.0), PXE_T(0.0));
        }
        solution.component[k] = flux;
    }
    // 冰雪只限制阳、阴地面；林上叶片不融雪。
    solution.melting = false;
    if (s.temperatureCap > 0.0) {
        for (int k = 0; k < 2; ++k) {
            solution.component[k].melt = pxe_meltSurplus(t[k], s.temperatureCap, solution.component[k].residual);
            if (solution.component[k].melt > 0.0) solution.melting = true;
        }
    }
    PXE_T laiShade = lai - laiSunlit;
    solution.soilSunlitFraction = soilSunFraction;
    solution.laiSunlit = laiSunlit;
    PXE_T leafWeightSun = lai > 0.0 ? laiSunlit / lai : 0.0;
    PXE_T leafWeightShade = lai > 0.0 ? laiShade / lai : 0.0;
    PXE_T soilArea = node.soilArea;
    PXE_T sceneH = soilArea * (soilSunFraction * solution.component[0].sensible + (1.0 - soilSunFraction) * solution.component[1].sensible) +
                    leafWeightSun * solution.component[2].sensible + leafWeightShade * solution.component[3].sensible;
    solution.gustResidual = PX_DABS(sceneH - sceneSensible);
    solution.sceneSensible = sceneH;
    solution.sceneMelt = soilArea * (soilSunFraction * solution.component[0].melt + (1.0 - soilSunFraction) * solution.component[1].melt) +
                         leafWeightSun * solution.component[2].melt + leafWeightShade * solution.component[3].melt;
    PXE_T maximum = PX_DMAX(PX_DABS(solution.component[0].residual), PX_DABS(solution.component[1].residual));
    if (leaves) maximum = PX_DMAX(PX_DMAX(maximum, PX_DABS(solution.component[2].residual)), PX_DABS(solution.component[3].residual));
    solution.maxResidual = maximum;
}

#ifndef PXE_RESIDUAL_ONLY
// 单组分牛顿步（updateTemperature），返回新温度。
PX_FN PXE_T pxe_updateTemperature(PXE_T temperature, PXE_T residual, PXE_T ra, PXE_T rs, PXE_T groundDerivative, PXE_T emissivity,
                                   PXE_T faces, bool robust, PXE_T density, PX_IN(PxeForcing) forcing, PXE_T cap)
{
    PXE_T old = temperature;
    ra = PX_DMAX(ra, 1.0);
    rs = PX_DMAX(rs, 0.0);
    PXE_T t = PX_DCLAMP(old, 175.0, 380.0);
    if (forcing.ea >= pxe_saturationC(old - 273.15)) rs = 0.0;
    PXE_T denominator = density * PXE_CP / ra +
                         density * pxe_latentHeat(t) * (PXE_MH2O / PXE_MAIR / PX_DMAX(forcing.p, 1e-6)) *
                             pxe_saturationSlope(t - 273.15) / (ra + rs) +
                         4.0 * faces * emissivity * PXE_SIGMA * PX_DPOW(t, 3.0) + groundDerivative;
    if (!PX_DISFINITE(residual) || !PX_DISFINITE(denominator) || denominator <= 1e-6) return temperature;
    PXE_T raw = (robust ? 0.8 : 1.0) * residual / denominator;
    if (!PX_DISFINITE(raw)) return temperature;
    temperature = PX_DCLAMP(old + PX_DCLAMP(raw, -5.0, 5.0), 175.0, 380.0);
    if (cap > 0.0) temperature = PX_DMIN(temperature, cap);
    return temperature;
}

// ---------------------------------------------------------------- 单节点求解（energy.cpp solveEnergyNode）
// 估计 = [Tls, Tlh, Tss, Tsh, 1/L, 阵风显热]（saveEstimate 的顺序）。
struct PxeEstimate {
    PXE_T v[6];
};

struct PxeSolver {
    PXE_T t[4];            // 组分温度（下标顺序见上）
    PXE_T sceneSensible;
    PXE_T inverse;
    PxeSolution solution;
    PXE_T buoyancy;
    bool neutral;
    bool leaves;
};

// 保存四组分温度、1/L 和显热；最后两项的顺序与 LM 未知量相反，须用 pxe_restore 读取。
PX_FN PxeEstimate pxe_save(PX_IN(PxeSolver) w)
{
    PxeEstimate e;
    e.v[0] = w.t[2];
    e.v[1] = w.t[3];
    e.v[2] = w.t[0];
    e.v[3] = w.t[1];
    e.v[4] = w.inverse;
    e.v[5] = w.sceneSensible;
    return e;
}

// 从候选快照恢复四组分温度、逆 Obukhov 长度和场景显热。
PX_FN void pxe_restore(PX_INOUT(PxeSolver) w, PX_IN(PxeEstimate) e)
{
    w.t[2] = e.v[0];
    w.t[3] = e.v[1];
    w.t[0] = e.v[2];
    w.t[1] = e.v[3];
    w.inverse = e.v[4];
    w.sceneSensible = e.v[5];
}

// LM 未知量 x = [Tls, Tlh,] Tss, Tsh, H, 1/L。
PX_FN void pxe_unpack(PX_INOUT(PxeSolver) w, PX_IN_ARR(PXE_T) x[6])
{
    int k = 0;
    if (w.leaves) { w.t[2] = x[k]; ++k; w.t[3] = x[k]; ++k; }
    w.t[0] = x[k]; ++k;
    w.t[1] = x[k]; ++k;
    w.sceneSensible = x[k]; ++k;
    w.inverse = x[k];
}

// 根据目标稳定度、浮力和摩擦速度设置逆 Obukhov 长度的容差。
PX_FN PXE_T pxe_stabilityTolerance(PX_IN(PxeSolver) w, PXE_T estimateTarget, PXE_T ustarValue, PXE_T factor)
{
    PXE_T u = PX_DMAX(ustarValue, 1e-8);
    return factor * PX_DMAX(1e-4 + 0.02 * PX_DABS(estimateTarget), PX_DABS(w.buoyancy) * 1.0 / (u * u * u));
}

// 先检查常规误差，再结合弱风浮力尺度、显热方向和近中性条件判断闭合。
PX_FN bool pxe_stabilityClosedAt(PX_IN(PxeSolver) w, PXE_T estimateTarget, PXE_T ustarValue, PXE_T factor)
{
    PXE_T error = PX_DABS(w.inverse - estimateTarget);
    if (error <= factor * (1e-4 + 0.02 * PX_DABS(estimateTarget))) return true;
    PXE_T u = PX_DMAX(ustarValue, 1e-8);
    if (!(error <= factor * PX_DABS(w.buoyancy) * 1.0 / (u * u * u))) return false;
    PXE_T signedSensible = w.inverse >= 0.0 ? w.solution.sceneSensible : -w.solution.sceneSensible;
    PXE_T height = PX_DMAX(w.solution.aero.height - w.solution.aero.displacement, 1e-3);
    return signedSensible <= 0.25 * 1.0 * factor || PX_DABS(w.inverse * height) <= 0.1;
}

// 校验净辐射、显潜热、储热、融化项和残差均为有限值。
PX_FN bool pxe_finiteComponent(PX_IN(PxeComponent) f)
{
    return PX_DISFINITE(f.net) && PX_DISFINITE(f.sensible) && PX_DISFINITE(f.latent) && PX_DISFINITE(f.ground) && PX_DISFINITE(f.residual) &&
           PX_DISFINITE(f.melt);
}

// 用归一化能量、阵风和稳定度残差的最大项评分，非法候选返回无穷。
PX_FN PXE_T pxe_score(PX_IN(PxeSolver) w, PXE_T estimateTarget)
{
    if (!PX_DISFINITE(estimateTarget) || !PX_DISFINITE(w.inverse) || !PX_DISFINITE(w.sceneSensible) ||
        !PX_DISFINITE(w.solution.gustResidual) || !PX_DISFINITE(w.solution.aero.ustar) || !PX_DISFINITE(w.t[0]) || !PX_DISFINITE(w.t[1]) ||
        !pxe_finiteComponent(w.solution.component[0]) || !pxe_finiteComponent(w.solution.component[1]) ||
        (w.leaves && (!PX_DISFINITE(w.t[2]) || !PX_DISFINITE(w.t[3]) || !pxe_finiteComponent(w.solution.component[2]) ||
                      !pxe_finiteComponent(w.solution.component[3]))))
        return PX_DINF;
    return PX_DMAX(PX_DMAX(w.solution.maxResidual / 2.0, w.solution.gustResidual / (2.0 * 1.0)),
                   PX_DABS(w.inverse - estimateTarget) / pxe_stabilityTolerance(w, estimateTarget, w.solution.aero.ustar, 2.0));
}

// 每个节点不变量的准备（solveEnergyNode 的入口部分）：空气密度、hom3 节点（只随 LAI 变；原式每次评估重建，值相同）、
// 土柱线性化（depth 方法；光照 / 阴影共用）。
PX_FN void pxe_prepareNode(PX_IN(PxeSurface) s, PX_IN(PxeState) state, PX_INOUT(PxeNode) node)
{
    node.density = pxe_airDensity(node.forcing);
    node.hom = px_homBuild(PX_DMAX(s.lai, 0.0));
    node.depth.cached = false;
    node.depth.slope = 0.0;
    node.depth.intercept = 0.0;
    if (s.soilHeatMethod == 2) node.depth = pxe_depthLinear(state.sun, node.dtSeconds, s);
}

// 求解的各阶段：原式的控制流按顺序展开成状态机，使整个求解只有一个通量评估的调用点（驱动把重函数内联到每个调用点，
// 九个调用点的核驱动编译超过 3 分钟）。带 * 的阶段做一次评估。
#define PXE_MAIN 0           // * 联合迭代的一轮
#define PXE_FINAL 1          // * 最终评估
#define PXE_SNAPSHOT 2       // * 括号法未闭合：恢复普通迭代终点后评估
#define PXE_FOUND 3          // * 仍不更好：恢复括号法终点后评估
#define PXE_AFTER_BRACKET 4
#define PXE_BEST 5           // * 恢复最好的估计后评估
#define PXE_JOINT 6
#define PXE_LM_INIT 7        // * LM 初值残差
#define PXE_LM_CHECK 8
#define PXE_LM_JAC_NEXT 9
#define PXE_LM_JAC 10        // * 有限差分一列
#define PXE_LM_JAC_DONE 11
#define PXE_LM_ATTEMPT 12
#define PXE_LM_TRIAL 13      // * 试探步
#define PXE_LM_ATTEMPTS_DONE 14
#define PXE_LM_END 15
#define PXE_LM_FINAL 16      // * LM 结果的最终评估
#define PXE_LM_RESTORE 17    // * 恢复 LM 前的估计后评估
#define PXE_DONE 18

// 联合求解组分温度与稳定度，必要时使用括号法和有界 LM 后备，并输出节点诊断。
PX_FN PxeDiagnostics pxe_solveEnergyNode(PX_IN(PxeSurface) s, PX_IN(PxeNode) node, PX_INOUT(PxeState) state)
{
    PxeDiagnostics diagnostics;
    diagnostics.netRadiation = 0.0;
    diagnostics.sensible = 0.0;
    diagnostics.latent = 0.0;
    diagnostics.ground = 0.0;
    diagnostics.residual = 0.0;
    diagnostics.stabilityResidual = 0.0;
    diagnostics.gustResidual = 0.0;
    diagnostics.soilSunlitFraction = 0.0;
    diagnostics.laiSunlit = 0.0;
    diagnostics.airDensity = 0.0;
    diagnostics.ustar = 0.0;
    diagnostics.displacement = 0.0;
    diagnostics.roughness = 0.0;
    diagnostics.canopyWeight = 0.0;
    diagnostics.obukhovLength = 0.0;
    diagnostics.meltFlux = 0.0;
    diagnostics.gpp = 0.0;
    diagnostics.npp = 0.0;
    diagnostics.etMmH = 0.0;
    diagnostics.transpirationMmH = 0.0;
    diagnostics.soilEvaporationMmH = 0.0;
    diagnostics.iterations = 0;
    diagnostics.meltLimited = false;
    diagnostics.valid = false;
    diagnostics.converged = false;
    diagnostics.stabilityConverged = false;
    diagnostics.stabilityLimited = false;
    diagnostics.fallbackUsed = false;
    diagnostics.jointUsed = false;
    diagnostics.deferred = false;
    PXE_T lai = PX_DMAX(s.lai, 0.0);
    PxeSolver w;
    w.t[0] = state.soilSunlit;
    w.t[1] = state.soilShaded;
    w.t[2] = state.leafSunlit;
    w.t[3] = state.leafShaded;
    w.sceneSensible = state.sceneSensible;
    w.leaves = lai > 0.0;
    if (s.temperatureCap > 0.0)
        for (int k = 0; k < 2; ++k) w.t[k] = PX_DMIN(w.t[k], s.temperatureCap);
    PXE_T density = node.density;
    PXE_T dt = PX_DMAX(node.dtSeconds, 1.0);
    PXE_T groundSlope = 2.0 * pxe_inertia(s) / PX_DSQRT(PXE_PI * dt);
    if (s.soilHeatMethod == 2) groundSlope = node.depth.cached ? node.depth.slope : 0.0;
    w.neutral = !s.stabilityCorrection;
    w.inverse = w.neutral ? 0.0 : (PX_DISFINITE(state.inverseObukhov) ? state.inverseObukhov : 0.0);
    w.buoyancy = -PXE_KARMAN * PXE_GRAVITY / (density * PXE_CP * node.forcing.ta);
    PXE_T target = 0.0;
    bool closed = false;
    bool stabilityClosed = false;
    int iterations = 0;
    PXE_T relax = 0.5;
    PXE_T previousError = 0.0;
    bool bracketMode = false;
    PXE_T bracketLow = 0.0;
    PXE_T bracketHigh = 0.0;
    bool lowSet = false;
    bool highSet = false;
    int expansions = 0;
    int maxIterations = s.maxIterations > 1 ? s.maxIterations : 1;
    int limit = maxIterations;
    int iteration = 0;
    PxeEstimate snapshot;
    for (int k = 0; k < 6; ++k) snapshot.v[k] = 0.0;
    PxeEstimate incoming = pxe_save(w);
    PxeEstimate best = incoming;
    PXE_T bestScore = PX_DINF;
    PXE_T finalScore = 0.0;
    PXE_T finalError = 0.0;
    PxeEstimate found = incoming;
    PXE_T foundScore = 0.0;
    // 联合后备（有界 LM）的量
    bool jointUsed = false;
    bool closedBefore = false;
    PxeEstimate before = incoming;
    PXE_T beforeScore = 0.0;
    int n = w.leaves ? 6 : 4;
    PXE_T coefficient = density * PXE_CP * node.forcing.ta / (PXE_KARMAN * PXE_GRAVITY);
    PXE_T x[6];
    PXE_T r[6];
    PXE_T lower[6];
    PXE_T upper[6];
    PXE_T scale[6];
    PXE_T xe[6];       // 本次评估的未知量（LM 阶段）
    PXE_T re[6];       // 本次评估的残差
    PXE_T jacobian[6][6];
    for (int i = 0; i < 6; ++i) {
        x[i] = 0.0; r[i] = 0.0; lower[i] = 0.0; upper[i] = 0.0; scale[i] = 1.0;
        xe[i] = 0.0; re[i] = 0.0;
        for (int j = 0; j < 6; ++j) jacobian[i][j] = 0.0;
    }
    int evaluations = 0;
    int budget = 4 * maxIterations;
    PXE_T cost = 0.0;
    PXE_T lambda = 1e-3;
    PXE_T stepH = 0.0;
    int column = 0;
    bool ok = true;
    int attempt = 0;
    bool improved = false;
    int phase = PXE_MAIN;
    while (phase != PXE_DONE) {
        // ---- 不评估的阶段（决定下一步）
        if (phase == PXE_AFTER_BRACKET) {
            if (!closed && bestScore < finalScore) { pxe_restore(w, best); phase = PXE_BEST; }
            else phase = PXE_JOINT;
            continue;
        }
        if (phase == PXE_JOINT) {
            if (!closed && PX_DISFINITE(finalScore + 0.0)) {
                closedBefore = closed;
                before = pxe_save(w);
                beforeScore = finalScore;
                {
                    int k = 0;
                    if (w.leaves) { x[k] = w.t[2]; ++k; x[k] = w.t[3]; ++k; }
                    x[k] = w.t[0]; ++k;
                    x[k] = w.t[1]; ++k;
                    x[k] = w.sceneSensible; ++k;
                    x[k] = w.inverse;
                }
                for (int k = 0; k < n - 2; ++k) {
                    lower[k] = 175.0;
                    // 联合求解向量为 [阳叶、阴叶、] 阳土、阴土、阵风、1/L。
                    upper[k] = s.temperatureCap > 0.0 && !(w.leaves && k < 2) ? s.temperatureCap : 380.0;
                    scale[k] = 10.0;
                }
                lower[n - 2] = -1e6;
                upper[n - 2] = 1e6;
                scale[n - 2] = 100.0;
                lower[n - 1] = w.neutral ? 0.0 : -5.0;
                upper[n - 1] = w.neutral ? 0.0 : 5.0;
                scale[n - 1] = PX_DMAX(PX_DABS(w.inverse), 0.1);
                evaluations = 0;
                for (int k = 0; k < n; ++k) x[k] = PX_DCLAMP(x[k], lower[k], upper[k]);
                for (int k = 0; k < 6; ++k) xe[k] = x[k];
                phase = PXE_LM_INIT;
            } else phase = PXE_DONE;
            continue;
        }
        if (phase == PXE_LM_CHECK) {
            if (evaluations < budget && PX_DISFINITE(cost) && cost > 1e-10) {
                for (int i = 0; i < 6; ++i)
                    for (int j = 0; j < 6; ++j) jacobian[i][j] = 0.0;
                column = 0;
                ok = true;
                phase = PXE_LM_JAC_NEXT;
            } else phase = PXE_LM_END;
            continue;
        }
        if (phase == PXE_LM_JAC_NEXT) {
            if (column < n && ok) {
                for (int k = 0; k < 6; ++k) xe[k] = x[k];
                stepH = PXE_FD_STEP * scale[column];
                if (xe[column] + stepH > upper[column]) stepH = -stepH;
                xe[column] += stepH;
                phase = PXE_LM_JAC;
            } else phase = PXE_LM_JAC_DONE;
            continue;
        }
        if (phase == PXE_LM_JAC_DONE) {
            if (!ok || evaluations >= budget) phase = PXE_LM_END;
            else { improved = false; attempt = 0; phase = PXE_LM_ATTEMPT; }
            continue;
        }
        if (phase == PXE_LM_ATTEMPT) {
            if (attempt < 8 && evaluations < budget) {
                PXE_T a[6][6];
                PXE_T g[6];
                for (int i = 0; i < 6; ++i) {
                    g[i] = 0.0;
                    for (int j = 0; j < 6; ++j) a[i][j] = 0.0;
                }
                for (int i = 0; i < n; ++i) {
                    for (int j = 0; j < n; ++j)
                        for (int k = 0; k < n; ++k) a[i][j] += jacobian[k][i] * jacobian[k][j];
                    for (int k = 0; k < n; ++k) g[i] -= jacobian[k][i] * r[k];
                }
                for (int i = 0; i < n; ++i) a[i][i] += lambda * PX_DMAX(a[i][i], 1e-12 / (scale[i] * scale[i]));
                PXE_T step[6];
                for (int i = 0; i < 6; ++i) step[i] = 0.0;
                for (int i = 0; i < n; ++i) step[i] = g[i];
                for (int c = 0; c < n; ++c) {
                    int p = c;
                    for (int i = c + 1; i < n; ++i) if (PX_DABS(a[i][c]) > PX_DABS(a[p][c])) p = i;
                    if (p != c) {
                        for (int k = 0; k < n; ++k) { PXE_T tmp = a[c][k]; a[c][k] = a[p][k]; a[p][k] = tmp; }
                        PXE_T tmp = step[c]; step[c] = step[p]; step[p] = tmp;
                    }
                    if (PX_DABS(a[c][c]) < PXE_TINY_PIVOT) continue;
                    for (int i = c + 1; i < n; ++i) {
                        PXE_T m = a[i][c] / a[c][c];
                        for (int k = c; k < n; ++k) a[i][k] -= m * a[c][k];
                        step[i] -= m * step[c];
                    }
                }
                for (int i = n - 1; i >= 0; --i) {
                    if (PX_DABS(a[i][i]) < PXE_TINY_PIVOT) { step[i] = 0.0; continue; }
                    PXE_T v = step[i];
                    for (int k = i + 1; k < n; ++k) v -= a[i][k] * step[k];
                    step[i] = v / a[i][i];
                }
                for (int k = 0; k < 6; ++k) xe[k] = x[k];
                for (int i = 0; i < n; ++i) xe[i] = PX_DCLAMP(x[i] + (PX_DISFINITE(step[i]) ? step[i] : 0.0), lower[i], upper[i]);
                phase = PXE_LM_TRIAL;
            } else phase = PXE_LM_ATTEMPTS_DONE;
            continue;
        }
        if (phase == PXE_LM_ATTEMPTS_DONE) {
            phase = improved ? PXE_LM_CHECK : PXE_LM_END;
            continue;
        }
        if (phase == PXE_LM_END) {
            pxe_unpack(w, x);
            phase = PXE_LM_FINAL;
            continue;
        }

        // ---- 评估（唯一的调用点）
        bool residualPhase = phase == PXE_LM_INIT || phase == PXE_LM_JAC || phase == PXE_LM_TRIAL;
        if (residualPhase) {
            pxe_unpack(w, xe);
            if (w.neutral) w.inverse = 0.0;
        }
        pxe_fluxes(s, node, w.inverse, w.sceneSensible, w.t, state, w.solution);

        if (residualPhase) {
            ++evaluations;
            for (int i = 0; i < 6; ++i) re[i] = 0.0;
            int k = 0;
            if (w.leaves) { re[k] = w.solution.component[2].residual; ++k; re[k] = w.solution.component[3].residual; ++k; }
            re[k] = w.solution.component[0].residual; ++k;
            re[k] = w.solution.component[1].residual; ++k;
            re[k] = w.solution.sceneSensible - xe[n - 2]; ++k;
            re[k] = w.neutral ? xe[n - 1]
                              : w.solution.sceneSensible + coefficient * PX_DPOW(PX_DMAX(w.solution.aero.ustar, 1e-8), 3.0) * xe[n - 1];
            PXE_T sum = 0.0;
            for (int i = 0; i < n; ++i) sum += re[i] * re[i];
            PXE_T value = PX_DISFINITE(sum) ? sum : PX_DINF;
            if (phase == PXE_LM_INIT) {
                for (int i = 0; i < 6; ++i) r[i] = re[i];
                cost = value;
                lambda = 1e-3;
                phase = PXE_LM_CHECK;
            } else if (phase == PXE_LM_JAC) {
                if (!PX_DISFINITE(value)) { ok = false; phase = PXE_LM_JAC_DONE; }
                else {
                    for (int i = 0; i < n; ++i) jacobian[i][column] = (re[i] - r[i]) / stepH;
                    ++column;
                    phase = PXE_LM_JAC_NEXT;
                }
            } else {
                if (value < cost) {
                    for (int i = 0; i < 6; ++i) { x[i] = xe[i]; r[i] = re[i]; }
                    cost = value;
                    lambda = PX_DMAX(lambda / 3.0, 1e-9);
                    improved = true;
                    phase = PXE_LM_ATTEMPTS_DONE;
                } else {
                    lambda *= 4.0;
                    ++attempt;
                    phase = PXE_LM_ATTEMPT;
                }
            }
            continue;
        }

        if (phase == PXE_MAIN) {
            ++iterations;
            PXE_T ustar = PX_DMAX(w.solution.aero.ustar, 1e-8);
            target = w.neutral ? 0.0 : w.buoyancy * w.solution.sceneSensible / PX_DPOW(ustar, 3.0);
            stabilityClosed = pxe_stabilityClosedAt(w, target, ustar, 1.0);
            PXE_T score = pxe_score(w, target);
            if (score < bestScore) {
                best = pxe_save(w);
                bestScore = score;
            }
            closed = PX_DISFINITE(score) && w.solution.maxResidual <= 0.5 && w.solution.gustResidual <= 1.0 && stabilityClosed;
            bool stop = closed;
            if (!stop) {
                PXE_T previousTemperature[4];
                for (int k = 0; k < 4; ++k) previousTemperature[k] = w.t[k];
                PXE_T previousGust = w.sceneSensible;
                // 牛顿步：原式的顺序是光照叶、阴影叶、光照土壤、阴影土壤；各组分只依赖自己的残差与阻抗，顺序不影响结果。
                for (int k = 0; k < 4; ++k) {
                    bool leaf = k >= 2;
                    if (leaf && !w.leaves) continue;
                    PXE_T groundDerivative = leaf ? 0.0
                        : (s.soilHeatMethod != 0 ? groundSlope
                           : -s.soilHeatFraction * 4.0 * s.soilEmissivity * PXE_SIGMA * PX_DPOW(w.t[k], 3.0));
                    PXE_T path = leaf ? w.solution.aero.leaf : w.solution.aero.soil;
                    if (w.solution.aero.commonHeat > 0.0) {
                        PXE_T ra = PX_DMAX(path, 1.0);
                        groundDerivative += density * PXE_CP * (1.0 / PX_DMAX(ra - w.solution.aero.commonHeat, 1.0e-6) - 1.0 / ra);
                    }
                    w.t[k] = pxe_updateTemperature(w.t[k], w.solution.component[k].residual, path,
                                                   leaf ? w.solution.leafResistance[k - 2] : w.solution.soilResistance, groundDerivative,
                                                   leaf ? s.leafEmissivity : s.soilEmissivity, leaf ? 2.0 * lai : 1.0,
                                                   s.robustTemperature, density, node.forcing, leaf ? 0.0 : s.temperatureCap);
                }
                if (w.leaves) {
                    if (!PX_DISFINITE(w.t[2])) w.t[2] = node.forcing.ta + 2.0;
                    if (!PX_DISFINITE(w.t[3])) w.t[3] = node.forcing.ta + 1.0;
                }
                if (!PX_DISFINITE(w.t[0])) w.t[0] = node.forcing.ta + 2.0;
                if (!PX_DISFINITE(w.t[1])) w.t[1] = node.forcing.ta + 1.0;
                if (s.temperatureCap > 0.0)
                    for (int k = 0; k < 2; ++k) w.t[k] = PX_DMIN(w.t[k], s.temperatureCap);
                w.sceneSensible = w.solution.sceneSensible;
                if (bracketMode) {
                    for (int k = 0; k < 4; ++k) w.t[k] = previousTemperature[k] + 0.25 * (w.t[k] - previousTemperature[k]);
                    w.sceneSensible = previousGust + 0.25 * (w.sceneSensible - previousGust);
                }
                PXE_T error = target - w.inverse;
                if (bracketMode) {
                    if (w.solution.maxResidual <= 0.5 && w.solution.gustResidual <= 1.0) {
                        // 原式括号端点以 NaN 表示“未设”，用 isfinite 判断；这里等价地记下端点是否有限。
                        if (error > 0.0) { bracketLow = w.inverse; lowSet = PX_DISFINITE(w.inverse); }
                        else { bracketHigh = w.inverse; highSet = PX_DISFINITE(w.inverse); }
                        PXE_T next;
                        if (lowSet && highSet) next = 0.5 * (bracketLow + bracketHigh);
                        else {
                            int shift = expansions < 6 ? expansions : 6;
                            ++expansions;
                            PXE_T step = PX_DMAX(PX_DABS(error), 0.05) * PXE_T(1 << shift);
                            next = PX_DCLAMP(w.inverse + (error > 0.0 ? step : -step), -5.0, 5.0);
                        }
                        if (next == w.inverse) stop = true;
                        else w.inverse = next;
                    }
                } else {
                    relax = pxe_stabilityRelaxation(relax, previousError, error);
                    previousError = error;
                    w.inverse = PX_DCLAMP(w.inverse + relax * error, -5.0, 5.0);
                    if (!w.neutral && iteration + 1 == maxIterations PXE_BRACKET_ALLOWED(node)) {
                        bracketMode = true;
                        limit = iteration + 1 + 8 * maxIterations;
                        snapshot = pxe_save(w);
                    }
                }
            }
            ++iteration;
            // 两遍求解（GPU）：第一遍只做普通迭代；到 maxIterations 仍未闭合的像元（括号法 / 联合后备的长尾）在这里停下，
            // 标记 deferred 原样返回（state 未改），由第二遍从头集中成批求解（求解是确定的，推迟与否结果相同；一个 warp 不再等最慢的像元）。
            // 推迟门限 deferAfter 只影响速度；CPU 为 0（不推迟）。
            if (node.deferAfter > 0 && !stop && iteration >= node.deferAfter) {
                diagnostics.deferred = true;
                return diagnostics;
            }
            phase = (stop || iteration >= limit) ? PXE_FINAL : PXE_MAIN;
            continue;
        }

        // 最终评估类阶段（finalEvaluation 的后半）
        {
            PXE_T ustar = PX_DMAX(w.solution.aero.ustar, 1e-8);
            PXE_T finalTarget = w.neutral ? 0.0 : w.buoyancy * w.solution.sceneSensible / PX_DPOW(ustar, 3.0);
            finalError = w.inverse - finalTarget;
            PXE_T score = pxe_score(w, finalTarget);
            stabilityClosed = pxe_stabilityClosedAt(w, finalTarget, ustar, 2.0);
            closed = PX_DISFINITE(score) && stabilityClosed && w.solution.maxResidual <= 2.0 && w.solution.gustResidual <= 2.0 * 1.0;
            finalScore = score;
        }
        if (phase == PXE_FINAL) {
            if (bracketMode && !closed) {
                found = pxe_save(w);
                foundScore = finalScore;
                pxe_restore(w, snapshot);
                phase = PXE_SNAPSHOT;
            } else phase = PXE_AFTER_BRACKET;
        } else if (phase == PXE_SNAPSHOT) {
            if (!closed && !(finalScore < foundScore)) { pxe_restore(w, found); phase = PXE_FOUND; }
            else phase = PXE_AFTER_BRACKET;
        } else if (phase == PXE_FOUND) {
            phase = PXE_AFTER_BRACKET;
        } else if (phase == PXE_BEST) {
            closed = false;
            phase = PXE_JOINT;
        } else if (phase == PXE_LM_FINAL) {
            jointUsed = true;
            if (!(finalScore < beforeScore || (!closedBefore && closed))) { pxe_restore(w, before); phase = PXE_LM_RESTORE; }
            else { iterations += evaluations; phase = PXE_DONE; }
        } else {  // PXE_LM_RESTORE
            jointUsed = false;
            iterations += evaluations;
            phase = PXE_DONE;
        }
    }
    diagnostics.valid = PX_DISFINITE(finalScore);
    if (!diagnostics.valid) pxe_restore(w, incoming);
    state.soilSunlit = w.t[0];
    state.soilShaded = w.t[1];
    state.leafSunlit = w.t[2];
    state.leafShaded = w.t[3];
    state.sceneSensible = w.sceneSensible;
    state.inverseObukhov = w.inverse;
    PXE_T soilSunFraction = diagnostics.valid ? w.solution.soilSunlitFraction : 0.0;
    pxe_commitSoil(state, node.intervals, node.dtSeconds, s, soilSunFraction, !diagnostics.valid);
    if (!diagnostics.valid) return diagnostics;
    PXE_T laiSunlit = w.solution.laiSunlit;
    PXE_T laiShade = lai - laiSunlit;
    PXE_T leafSunWeight = lai > 0.0 ? laiSunlit / lai : 0.0;
    PXE_T leafShadeWeight = lai > 0.0 ? laiShade / lai : 0.0;
    PXE_T soilArea = node.soilArea;
    diagnostics.netRadiation = soilArea * (soilSunFraction * w.solution.component[0].net + (1.0 - soilSunFraction) * w.solution.component[1].net) +
                               leafSunWeight * w.solution.component[2].net + leafShadeWeight * w.solution.component[3].net;
    diagnostics.sensible = w.solution.sceneSensible;
    PXE_T soilLatent = soilArea * (soilSunFraction * w.solution.component[0].latent + (1.0 - soilSunFraction) * w.solution.component[1].latent);
    PXE_T leafLatent = leafSunWeight * w.solution.component[2].latent + leafShadeWeight * w.solution.component[3].latent;
    diagnostics.latent = soilLatent + leafLatent;
    diagnostics.ground = soilArea * (soilSunFraction * w.solution.component[0].ground + (1.0 - soilSunFraction) * w.solution.component[1].ground);
    PXE_T lambdaTa = PX_DMAX(pxe_latentHeat(node.forcing.ta), 1.0e5);
    diagnostics.soilEvaporationMmH = soilLatent / lambdaTa * 3600.0;
    diagnostics.transpirationMmH = leafLatent / lambdaTa * 3600.0;
    diagnostics.etMmH = diagnostics.latent / lambdaTa * 3600.0;
    diagnostics.gpp = lai > 0.0 ? (laiSunlit * w.solution.leafGross[0] + laiShade * w.solution.leafGross[1]) : 0.0;
    diagnostics.npp = lai > 0.0 ? (laiSunlit * w.solution.leafNet[0] + laiShade * w.solution.leafNet[1]) : 0.0;
    diagnostics.residual = w.solution.maxResidual;
    diagnostics.meltFlux = w.solution.sceneMelt;
    diagnostics.meltLimited = w.solution.melting;
    diagnostics.stabilityResidual = PX_DABS(finalError);
    diagnostics.gustResidual = w.solution.gustResidual;
    diagnostics.soilSunlitFraction = soilSunFraction;
    diagnostics.laiSunlit = laiSunlit;
    diagnostics.airDensity = density;
    diagnostics.ustar = w.solution.aero.ustar;
    diagnostics.displacement = w.solution.aero.displacement;
    diagnostics.roughness = w.solution.aero.roughness;
    diagnostics.canopyWeight = w.solution.aero.weight;
    diagnostics.obukhovLength = w.inverse != 0.0 ? 1.0 / w.inverse : PX_DINF;
    diagnostics.iterations = iterations;
    diagnostics.converged = closed;
    diagnostics.stabilityConverged = stabilityClosed;
    diagnostics.stabilityLimited = w.solution.aero.limited;
    diagnostics.fallbackUsed = bracketMode;
    diagnostics.jointUsed = jointUsed;
    state.sceneSensible = w.solution.sceneSensible;
    return diagnostics;
}

// ==========================================================================
// 城市能量平衡（pixeleb/urban_energy.cpp solveUrbanEnergyNode 的迭代部分，2026-12-12 像元 EB 的 GPU 版本）
// 每个时次在 CPU 上准备（pixeleb/energy_kernels.h packUrbanNode）：短波吸收、长波 8×7 线性算子（urbanLongwave 对
// [L↓, σT⁴(墙光照, 墙阴影, 街道光照, 街道阴影, 叶光照, 叶阴影)] 线性）、围护结构与街道热通量对表面温度的线性化
// （隐式差分 / 卷积对表面温度线性）、组分权重、不随 1/L 变的城市粗糙度参数。随温度、1/L、阵风变的量在这里算：
// DOE-2 屋面 / 墙面阻抗、Masson 街谷风、路面对数律 + Kanda kB⁻¹、街道树叶片路径、气孔阻抗、牛顿步。
// 热状态（围护结构剖面、街道热历史）的提交在 CPU（commitUrbanState，O(层数)）。
// 组分顺序：屋顶光照、屋顶阴影、墙面光照、墙面阴影、街道光照、街道阴影、叶片光照、叶片阴影。
// ==========================================================================
struct PxeUrbanNode {
    PxeForcing forcing;
    PXE_T density;
    PXE_T absorbed[8];        // 短波吸收（直射 + 漫射，每单位组分面积）
    PXE_T parSun;             // 光照叶 PAR（直射 + 漫射）
    PXE_T parShade;
    PXE_T longwave[8][7];     // 长波吸收 = A · [max(L↓, 0), σT⁴ 组分 2..7]
    PXE_T groundA[6];         // 组分 0..5 的热通量 G = A + B·T（围护结构；街道 surface / depth 方法）
    PXE_T groundB[6];
    PXE_T groundSlope[6];     // 牛顿步的 dG/dT（groundDerivative）
    PXE_T weights[8];         // 每单位地面的组分面积权重
    PXE_T emissivity[8];
    PXE_T hc;                 // max(楼高, 0.1)
    PXE_T width;              // max(楼宽, 0.1)
    PXE_T z;                  // 参考高度 max(zref, 场景高 + 0.1)
    PXE_T displacement;       // Macdonald / ruleOfThumb d、z0（不随 1/L 变）
    PXE_T roughness;
    PXE_T heatRoughnessKb;    // 路面 kB⁻¹ 的显式覆盖（≤ 0：Kanda）
    PXE_T lai;
    PXE_T leafWidth;
    PXE_T minWind;
    PXE_T maxResistance;
    PXE_T soilHeatFraction;
    bool leaves;
    bool neutral;
    bool streetDirect;        // 街道热通量 direct 方法（G = f·Rn）
    int maxIterations;        // max(surface.maxIterations, 1)·2
#ifdef __cplusplus
    // C++ 专用（CPU 正向）：每次评估直接求长波（urbanLongwave）与围护结构 / 街道热通量（envelopeFlux、surfaceHeatFlux、
    // depthHeatFlux），与原 solveUrbanEnergyNode 相同；为空时用上面的线性形式（GPU）。
    void (*cpuLongwave)(const void* context, const PXE_T* t, PXE_T* out) = nullptr;   // out[8]
    PXE_T (*cpuGround)(const void* context, int component, PXE_T temperature) = nullptr;  // 组分 0..5（街道 direct 除外）
    const void* cpuContext = nullptr;
#endif
};

struct PxeUrbanState {
    PXE_T t[8];
    PXE_T inverseObukhov;
    PXE_T sceneSensible;
};

struct PxeUrbanResult {
    PXE_T netRadiation;
    PXE_T meltFlux;
    PXE_T sensible;
    PXE_T latent;
    PXE_T ground;
    PXE_T residual;
    PXE_T ustar;
    PXE_T obukhovLength;
    PXE_T airDensity;
    PXE_T gustResidual;
    PXE_T stabilityResidual;
    int iterations;
    bool converged;
    bool valid;
};

// TARP 自然对流（ue::tarpNaturalConvection）与 DOE-2 外表面对流（ue::doe2Convection，R_f = 1.52）。
PX_FN PXE_T pxe_tarpNatural(PXE_T deltaT, PXE_T cosTilt)
{
    if (!PX_DISFINITE(deltaT) || !PX_DISFINITE(cosTilt) || deltaT == 0.0) return 0.0;
    PXE_T c = PX_DCLAMP(cosTilt, -1.0, 1.0);
    PXE_T a = PX_DCBRT(PX_DABS(deltaT));
    if ((deltaT > 0.0 && c > 0.0) || (deltaT < 0.0 && c < 0.0)) return 9.482 * a / (7.238 - PX_DABS(c));
    if ((deltaT > 0.0 && c < 0.0) || (deltaT < 0.0 && c > 0.0)) return 1.810 * a / (1.382 + PX_DABS(c));
    return 1.31 * a;
}

// 按风速和迎背风条件求 DOE-2 强迫对流项。
PX_FN PXE_T pxe_doe2Forced(PXE_T wind, int exposure)
{
    PXE_T v = PX_DISFINITE(wind) ? PX_DMAX(wind, 0.05) : 0.05;
    if (exposure == 1) return 3.55 * PX_DPOW(v, 0.617);
    return 3.26 * PX_DPOW(v, 0.89);
}

// exposure：0 迎风、1 背风、2 平均。
PX_FN PXE_T pxe_doe2Convection(PXE_T deltaT, PXE_T cosTilt, PXE_T wind, int exposure)
{
    PXE_T rf = 1.52;
    PXE_T hn = pxe_tarpNatural(deltaT, cosTilt);
    PXE_T windward = pxe_doe2Forced(wind, 0);
    PXE_T one = hn + rf * (PX_DSQRT(hn * hn + windward * windward) - hn);
    if (exposure == 0) return one;
    PXE_T leeward = pxe_doe2Forced(wind, 1);
    PXE_T two = hn + rf * (PX_DSQRT(hn * hn + leeward * leeward) - hn);
    if (exposure == 1) return two;
    return 0.5 * (one + two);
}

// 屋面 / 墙面空气动力阻抗 ρcp/h_c（urban_energy.cpp surfaceResistance）。
PX_FN PXE_T pxe_surfaceResistance(PXE_T deltaT, PXE_T cosTilt, PXE_T wind, PXE_T density, PXE_T cap, int exposure)
{
    PXE_T h = pxe_doe2Convection(deltaT, cosTilt, wind, exposure);
    PXE_T ra = h > 0.0 && PX_DISFINITE(h) ? density * PXE_CP / h : cap;
    return PX_DCLAMP(PX_DMIN(ra, cap), 1.0, PX_DMAX(cap, 1.0));
}

struct PxeUrbanAero {
    PXE_T street;
    PXE_T leaf;
    PXE_T ustar;
    PXE_T roofWind;
    PXE_T canyonWind;
};

// urbanResistances（d、z0、hc、宽、参考高度已由 CPU 准备）。
PX_FN PxeUrbanAero pxe_urbanResistances(PX_IN(PxeUrbanNode) u, PXE_T inverseObukhov, PXE_T sceneSensible)
{
    PxeUrbanAero aero;
    PXE_T cap = u.maxResistance > 0.0 ? u.maxResistance : PX_DINF;
    PXE_T wstar = pxe_convectiveVelocity(sceneSensible, u.density, u.forcing.ta);
    PXE_T reference = PX_DMAX(PX_DMAX(u.forcing.wind, u.minWind), 0.01);
    PXE_T wind = pxe_effectiveWind(reference, wstar);
    aero.ustar = pxe_frictionVelocity(wind, u.z - u.displacement, u.roughness, inverseObukhov);
    aero.roofWind = pxe_windAtHeight(wind, u.z - u.displacement, u.hc - u.displacement, u.roughness, inverseObukhov);
    // Masson 街谷风（ue::massonCanyonWind）：(2/π)·exp(−0.25 h / W)·U_top，U_top 用不含 w* 的参考风。
    PXE_T top = pxe_windAtHeight(reference, u.z - u.displacement, u.hc - u.displacement, u.roughness, inverseObukhov);
    PXE_T w = PX_DISFINITE(u.width) ? PX_DMAX(u.width, 0.1) : 0.1;
    PXE_T h = PX_DISFINITE(u.hc) ? PX_DMAX(u.hc, 0.0) : 0.0;
    PXE_T uCan = pxe_effectiveWind((2.0 / PXE_PI) * PX_DEXP(-0.25 * h / w) * top, wstar);
    PXE_T canyonHeight = PX_DMAX(0.5 * u.hc, 1.01);
    PXE_T roadUstar = pxe_frictionVelocity(uCan, canyonHeight, 0.05, inverseObukhov);
    PXE_T viscosity = pxe_airKinematicViscosity(u.forcing.ta, u.forcing.p * 100.0);
    PXE_T roadKb = pxe_heatRoughnessKb(1, 0.05, roadUstar, sceneSensible, u.density, viscosity, u.heatRoughnessKb);
    aero.street = PX_DMIN(pxe_bulkResistance(canyonHeight, 0.05, roadKb, uCan, inverseObukhov), cap);
    aero.leaf = 0.0;
    PXE_T lai = PX_DMAX(u.lai, 0.0);
    if (lai > 0.0) {
        PXE_T leafWind = PX_DMAX(uCan * PX_DEXP(-0.5 * lai), 0.05);
        PXE_T above = PX_DMIN(pxe_bulkResistance(canyonHeight, 0.05, 0.0, uCan, inverseObukhov), cap);
        PXE_T boundary = pxe_canopyLeafBoundaryResistance(u.leafWidth, leafWind, lai);
        aero.leaf = boundary <= cap ? PX_DMAX(above + boundary, 1.0e-3) : pxe_soilPathResistance(above, cap, 0.0);
    }
    aero.canyonWind = PX_DMAX(uCan, 0.0);
    return aero;
}

struct PxeUrbanFlux {
    PXE_T net[8];
    PXE_T sensible[8];
    PXE_T latent[8];
    PXE_T ground[8];
    PXE_T residual[8];
    PXE_T ra[8];
    PXE_T rs[8];
    PXE_T sceneH;
    PxeUrbanAero aero;
};

// 由候选温度和天空长波评估城市各组分通量与能量残差。
PX_FN void pxe_urbanEvaluate(PX_IN(PxeSurface) s, PX_IN(PxeUrbanNode) u, PX_IN_ARR(PXE_T) t[8], PXE_T inverseObukhov, PXE_T sceneSensible,
                             PX_INOUT(PxeUrbanFlux) f)
{
    PXE_T x[7];
    x[0] = PX_DMAX(u.forcing.longwave, 0.0);
    for (int k = 0; k < 6; ++k) x[k + 1] = PXE_SIGMA * PX_DPOW(t[k + 2], 4.0);
    f.aero = pxe_urbanResistances(u, inverseObukhov, sceneSensible);
    PXE_T cap = u.maxResistance > 0.0 ? u.maxResistance : PX_DINF;
    PXE_T eToQ = PXE_MH2O / PXE_MAIR / PX_DMAX(u.forcing.p, 1e-6);
    PXE_T qa = u.forcing.ea * eToQ;
    PXE_T lai = PX_DMAX(u.lai, 0.0);
#ifdef __cplusplus
    PXE_T cpuLongwave[8];
    if (u.cpuLongwave) u.cpuLongwave(u.cpuContext, t, cpuLongwave);
#endif
    f.sceneH = 0.0;
    for (int k = 0; k < 8; ++k) {
        bool leaf = k >= 6;
        f.ra[k] = 0.0;
        f.rs[k] = 0.0;
        if (leaf && !u.leaves) {
            f.net[k] = 0.0; f.sensible[k] = 0.0; f.latent[k] = 0.0; f.ground[k] = 0.0; f.residual[k] = 0.0;
            continue;
        }
        PXE_T lw = 0.0;
#ifdef __cplusplus
        if (u.cpuLongwave) lw = cpuLongwave[k];
        else
#endif
        for (int j = 0; j < 7; ++j) lw += u.longwave[k][j] * x[j];
        PXE_T incoming = u.absorbed[k] + lw;
        PXE_T raValue;
        if (k < 2) raValue = pxe_surfaceResistance(t[k] - u.forcing.ta, 1.0, f.aero.roofWind, u.density, cap, 0);
        else if (k < 4) raValue = pxe_surfaceResistance(t[k] - u.forcing.ta, 0.0, f.aero.canyonWind, u.density, cap, 2);
        else raValue = leaf ? f.aero.leaf : f.aero.street;
        PXE_T ra = PX_DMAX(raValue, 1.0);
        f.ra[k] = ra;
        f.sensible[k] = u.density * PXE_CP / ra * (t[k] - u.forcing.ta);
        if (leaf) {
            PXE_T par = k == 6 ? u.parSun : u.parShade;
            PXE_T rs = pxe_stomatalResistance(s, t[k], par, s.vcmax, u.forcing, u.density, s.soilMoisture, ra * lai) / lai;
            f.rs[k] = rs;
            PXE_T es = pxe_saturationC(t[k] - 273.15);
            PXE_T qi = es * eToQ;
            PXE_T lambda = (2.501 - 0.002361 * (t[k] - 273.15)) * 1.0e6;
            f.latent[k] = u.density / pxe_vapourResistance(ra, PX_DMAX(rs, 0.0), u.forcing.ea, es) * lambda * (qi - qa);
            f.net[k] = lai * incoming - u.emissivity[k] * PXE_SIGMA * PX_DPOW(t[k], 4.0) * 2.0 * lai;
            f.ground[k] = 0.0;
        } else {
            f.latent[k] = 0.0;
            f.net[k] = incoming - u.emissivity[k] * PXE_SIGMA * PX_DPOW(t[k], 4.0);
            if (k >= 4 && u.streetDirect) f.ground[k] = f.net[k] * u.soilHeatFraction;
#ifdef __cplusplus
            else if (u.cpuGround) f.ground[k] = u.cpuGround(u.cpuContext, k, t[k]);
#endif
            else f.ground[k] = u.groundA[k] + u.groundB[k] * t[k];
        }
        f.residual[k] = streamBudgetResidual(f.net[k], f.sensible[k], f.latent[k], f.ground[k], PXE_T(0.0), PXE_T(0.0));
        f.sceneH += u.weights[k] * f.sensible[k];
    }
}

// 单时次求解（迭代与诊断，热状态提交在 CPU）。state 进：上一时次；出：本时次温度、1/L、阵风显热。
PX_FN PxeUrbanResult pxe_solveUrbanNode(PX_IN(PxeSurface) s, PX_IN(PxeUrbanNode) u, PX_INOUT(PxeUrbanState) state)
{
    PxeUrbanResult result;
    result.netRadiation = 0.0;
    result.sensible = 0.0;
    result.latent = 0.0;
    result.ground = 0.0;
    result.residual = 0.0;
    result.ustar = 0.0;
    result.obukhovLength = 0.0;
    result.airDensity = u.density;
    result.gustResidual = 0.0;
    result.stabilityResidual = 0.0;
    result.iterations = 0;
    result.converged = false;
    result.valid = false;
    PXE_T lai = PX_DMAX(u.lai, 0.0);
    PXE_T t[8];
    for (int k = 0; k < 8; ++k) t[k] = state.t[k];
    PXE_T inverse = u.neutral ? 0.0 : (PX_DISFINITE(state.inverseObukhov) ? state.inverseObukhov : 0.0);
    PXE_T sceneSensible = state.sceneSensible;
    PXE_T best[8];
    for (int k = 0; k < 8; ++k) best[k] = t[k];
    PXE_T bestInverse = inverse;
    PXE_T bestSensible = sceneSensible;
    PXE_T relax = 0.5, previousError = 0.0;
    PXE_T bestScore = PX_DINF;
    PXE_T buoyancy = -PXE_KARMAN * PXE_GRAVITY / (u.density * PXE_CP * u.forcing.ta);
    PXE_T eToQ = PXE_MH2O / PXE_MAIR / PX_DMAX(u.forcing.p, 1e-6);
    PxeUrbanFlux f;
    int iteration = 0;
    bool converged = false;
    bool finished = false;
    // 只有一个评估调用点：迭代的每一轮与最后的诊断评估共用（GPU 驱动按调用点内联）。
    for (;;) {
        // 城市的地面是街道 4/5，屋顶、墙和叶片不封顶。末次诊断也执行同一热汇分配。
        if (s.temperatureCap > 0.0)
            for (int k = 4; k < 6; ++k) t[k] = PX_DMIN(t[k], s.temperatureCap);
        pxe_urbanEvaluate(s, u, t, inverse, sceneSensible, f);
        result.meltFlux = 0.0;
        if (s.temperatureCap > 0.0)
            for (int k = 4; k < 6; ++k)
                result.meltFlux += u.weights[k] * pxe_meltSurplus(t[k], s.temperatureCap, f.residual[k]);
        if (finished) break;
        PXE_T worst = 0.0;
        for (int k = 0; k < 8; ++k) worst = PX_DISFINITE(f.residual[k]) ? PX_DMAX(worst, PX_DABS(f.residual[k])) : PXE_BIG;  // 原式非有限时置 1e300（不是 ∞）
        PXE_T target = u.neutral ? 0.0 : buoyancy * f.sceneH / PX_DPOW(PX_DMAX(f.aero.ustar, 1e-3), 3.0);
        PXE_T stabilityError = PX_DABS(inverse - target);
        PXE_T gust = PX_DABS(f.sceneH - sceneSensible);
        PXE_T score = worst + gust;
        if (score < bestScore) {
            bestScore = score;
            for (int k = 0; k < 8; ++k) best[k] = t[k];
            bestInverse = inverse;
            bestSensible = sceneSensible;
        }
        bool stop = false;
        if (worst < 0.5 && gust < 1.0 && stabilityError < 1e-4 + 0.02 * PX_DABS(target)) {
            converged = true;
            stop = true;
        } else {
            for (int k = 0; k < 8; ++k) {
                if (k >= 6 && !u.leaves) continue;
                PXE_T faces = k >= 6 ? 2.0 * lai : 1.0;
                PXE_T tt = PX_DCLAMP(t[k], 175.0, 380.0);
                PXE_T gd = k < 6 ? PX_DMAX(u.groundSlope[k], 0.0) : 0.0;
                PXE_T denominator = u.density * PXE_CP / f.ra[k] + 4.0 * faces * u.emissivity[k] * PXE_SIGMA * tt * tt * tt + gd;
                if (k >= 6) {
                    PXE_T es = pxe_saturationC(tt - 273.15);
                    PXE_T slope = es * PX_DLOG(10.0) * 7.5 * 237.3 / PX_DPOW(237.3 + tt - 273.15, 2.0);
                    PXE_T vapourPath = pxe_vapourResistance(f.ra[k], PX_DMAX(f.rs[k], 0.0), u.forcing.ea, es);
                    denominator += u.density * (2.501 - 0.002361 * (tt - 273.15)) * 1.0e6 * eToQ * slope / vapourPath;
                }
                if (!PX_DISFINITE(f.residual[k]) || !PX_DISFINITE(denominator) || !(denominator > 0.0)) continue;
                PXE_T step = PX_DCLAMP(0.8 * f.residual[k] / denominator, -5.0, 5.0);
                t[k] = PX_DCLAMP(t[k] + step, 175.0, 380.0);
            }
            for (int k = 0; k < 8; ++k)
                if (!PX_DISFINITE(t[k])) t[k] = u.forcing.ta + (k < 4 ? 2.0 : 1.0);
            // 冷街道与暖屋面可使显热反复变号；沿用普通像元的稳定度松弛和阵风阻尼，不放宽收敛条件。
            PXE_T error = target - inverse;
            if (s.temperatureCap > 0.0) {
                relax = pxe_stabilityRelaxation(relax, previousError, error);
                previousError = error;
                sceneSensible += 0.25 * (f.sceneH - sceneSensible);
            } else sceneSensible = f.sceneH;
            inverse = PX_DCLAMP(inverse + relax * error, -5.0, 5.0);
            if (!PX_DISFINITE(inverse)) inverse = 0.0;
            ++iteration;
            stop = iteration >= u.maxIterations;
        }
        if (stop) {
            if (!converged) {
                for (int k = 0; k < 8; ++k) t[k] = best[k];
                inverse = bestInverse;
                sceneSensible = bestSensible;
            }
            if (!u.leaves) {
                t[6] = 0.5 * (t[0] + t[2]);
                t[7] = 0.5 * (t[1] + t[3]);
            }
            finished = true;
        }
    }
    PXE_T worst = 0.0;
    for (int k = 0; k < 8; ++k) worst = PX_DMAX(worst, PX_DISFINITE(f.residual[k]) ? PX_DABS(f.residual[k]) : PXE_BIG);
    for (int k = 0; k < 8; ++k) {
        result.netRadiation += u.weights[k] * f.net[k];
        result.sensible += u.weights[k] * f.sensible[k];
        result.latent += u.weights[k] * f.latent[k];
        result.ground += u.weights[k] * f.ground[k];
    }
    result.residual = worst;
    result.iterations = iteration + 1;
    result.converged = converged && worst <= 2.0;
    result.ustar = f.aero.ustar;
    result.obukhovLength = inverse != 0.0 ? 1.0 / inverse : PX_DINF;
    result.gustResidual = PX_DABS(f.sceneH - sceneSensible);
    PXE_T target = u.neutral ? 0.0 : buoyancy * f.sceneH / PX_DPOW(PX_DMAX(f.aero.ustar, 1e-3), 3.0);
    result.stabilityResidual = PX_DABS(inverse - target);
    bool finite = PX_DISFINITE(result.netRadiation) && PX_DISFINITE(result.sensible);
    for (int k = 0; k < 8; ++k) finite = finite && PX_DISFINITE(t[k]);
    result.valid = finite;
    for (int k = 0; k < 8; ++k) state.t[k] = t[k];
    state.inverseObukhov = inverse;
    state.sceneSensible = f.sceneH;
    return result;
}

#endif  // PXE_RESIDUAL_ONLY

#endif
