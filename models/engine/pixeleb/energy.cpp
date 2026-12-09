// ==========================================================================
// 文件：energy.cpp
// 功能：STREAM EB 的四组分（光照/阴影土壤、光照/阴影叶片）能量平衡单节点求解（TIRTEB 移植）
// 主要模块：
//   1. 饱和水汽压、潜热、空气密度与 Monin–Obukhov 相似性函数（Similarity）
//   2. 空气动力学阻抗：裸土整体阻抗 bulkResistance 与 Raupach 冠层阻抗网络 aerodynamicResistances
//   3. 叶片气孔阻抗 stomatalResistanceT（Farquhar + Ball-Berry）与土壤表面阻抗
//   4. balances / fluxes：给定温度与阻抗下的四组分通量与残差 R = Rn - H - LE (- G)
//   5. updateTemperature：带阻尼的牛顿温度更新（单步限幅、温度上下限、冰雪上限）
//   6. solveEnergyNode：温度、对流阵风显热与 1/L 的联合迭代，含过境节点的 1/L 括号法回退
//   7. energyInputs / energyResiduals：把同一套平衡暴露给同化，Ad 版本用于隐式微分
// 数据流：app/image.cpp 逐时次调用 solveEnergyNode（输入气象强迫 Forcing、短波吸收
//         ShortwaveAbsorption、状态 EnergyState）→ 返回诊断量与更新后的温度、热状态；
//         同化用 energyResiduals<Ad> 得到 dR/dT、dR/dx，按 dT/dx = -(dR/dT)^-1 dR/dx 求导
// 关系：声明见 energy.h；调用 heat_conduction（G）、radiosity（长波吸收）、dual.h（自动微分）
// 约定：温度 K，通量 W m-2，阻抗 s m-1，气压/水汽压 hPa，风速 m s-1；
//       四组分温度限制在 [175, 380] K（冰雪类另有 273.15 K 上限，多余能量记为融化热汇）；
//       1/L 限制在 ±5 m-1；收敛判据与最终验收阈值不同（见 docs/stream-porting.md“稳定度”）
// ==========================================================================

#include "energy.h"
#include "../shared/imaging/physics/constants.h"
#include "../shared/imaging/physics/radiosity.h"
#include "../shared/imaging/physics/structured_canopy.h"
#include "../shared/physics/unified_exchange.h"  // 2026-12-08 公式统一（规范 §0）：st 侧交换关系全部调用共用库

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>

namespace stream {

namespace ue = stream::unified;

// 作用：Tetens 饱和水汽压 es（hPa），输入摄氏温度（水面公式，冰面未单独处理）。
// 2026-12-08 公式统一（规范 §1.13）：与共用库 ue::saturationVapourPressure 同式（库输入为 K）。
double saturationVapourPressure(double celsius)
{
    return ue::saturationVapourPressure(celsius + ue::kKelvin);
}

namespace {

// 模块：能量平衡数值常数与收敛判据（数值取自 TIRTEB，README/PORTING 的描述需与此保持一致）。
// 说明：kInnerResidual（组分能量残差 W m-2）、kGustTolerance（阵风显热 W m-2）、
//       kStabilityAbsTol/RelTol（1/L 残差）是迭代中的收敛判据；kResidualThreshold
//       等“最终验收”阈值比迭代判据宽（见 docs/stream-porting.md“稳定度”）。
constexpr double kCP = 1004.0;
constexpr double kRd = 287.05;
constexpr double kMAir = 28.96;
constexpr double kMH2O = 18.0;
constexpr double kSigma = kStefanBoltzmann;  // FIX(2026-11-24 T1): was a separate 5.67e-8
// 2026-11-28 stream-engine / STREAM 统一：最终验收的组分能量残差 5 → 2 W m-2，与 FacetEB、VoxelEB 的
// 收敛阈值（energyphysics.h facetEnergyResidualThreshold、global.glsl RAD_THRESHOLD）相同。只影响 converged 标记。
constexpr double kResidualThreshold = 2.0;
constexpr double kInnerThreshold = 1e-4;
// Keep README, PORTING and scene_summary stability descriptions consistent with these tolerances.
constexpr double kNewtonRelaxRobust = 0.8;   // damped Newton for the default "robust" temperature method
constexpr double kInnerResidual = 0.5;       // W m-2, component energy-balance residual for convergence
constexpr double kGustTolerance = 1.0;       // W m-2, scene sensible heat used for the convective gust velocity
constexpr double kStabilityAbsTol = 1e-4;    // m-1, |1/L - target|
constexpr double kStabilityRelTol = 0.02;    //      + 2 % of |target|
constexpr double kStabilityRelax = 0.5;      // 1/L relaxation per iteration
// FIX(2026-11-24): fixed relaxation 0.5 cannot converge a strongly unstable canopy (u* ~ 0.05-0.2 m/s, LAI ~ 2-3: the 1/L target map is
// steeper than -3 and the iteration falls into a period-6 limit cycle, 50 iterations without convergence). The relaxation is therefore
// adaptive: halved (down to kStabilityRelaxMin) when the 1/L error changes sign (overshoot), grown back by 10 % per step while the sign is steady.
// Sweeping the first adaptive iteration (0/5/10/15/20/30) on the Beijing example: starting at iteration 0 left the fewest unconverged pixels.
constexpr double kStabilityRelaxMin = 0.02;
constexpr double kStabilityRelaxShrink = 0.5;
constexpr double kStabilityRelaxGrow = 1.1;
constexpr double kMaxInverseObukhov = 5.0;   // m-1
constexpr double kMaxStep = 5.0;             // K per Newton step
// FIX(2026-11-24 M2): component-temperature limits [kComponentTemperatureMin, kComponentTemperatureMax] (energy.h);
// the lower limit was 240 K, which clamped polar / winter-night pixels at 240 K, left them unconverged with H of
// hundreds of W m-2, and was inconsistent with the 180 K clamp of the Newton denominator. 175 K is below any real
// near-surface temperature yet keeps the Newton iteration inside the validity range of the saturation formulas.
constexpr double kTmin = kComponentTemperatureMin;
constexpr double kTmax = kComponentTemperatureMax;
constexpr double kSparseLai = 0.5;
constexpr double kBracketDamping = 0.25;       // under-relaxation of the temperature and gust updates in the bracketing mode
constexpr int kBracketBudget = 8;            // extra iterations of the bracketing mode, in units of maxIterations
                                             // (2026-12-08: 4 → 8; with the bracket enabled on every node, low-wind spin-up nodes need it)

// 作用：饱和水汽压对温度的导数 des/dT（hPa K-1），对应上面 Tetens 公式的解析导数。
double saturationSlope(double celsius)
{
    const double es = saturationVapourPressure(celsius);
    return es * std::log(10.0) * 7.5 * 237.3 / std::pow(237.3 + celsius, 2.0);  // 2026-12-08: exact ln 10 (was 2.3026)
}

// 作用：水的汽化潜热 L（J kg-1），随温度线性变化（0 °C 时 2.501e6）。
double latentHeat(double kelvin) { return (2.501 - 0.002361 * (kelvin - 273.15)) * 1.0e6; }

// 作用：湿空气密度（kg m-3）：用虚温 Tv = Ta / (1 - 0.378 e/p)，ρ = p / (Rd Tv)。
// 输入：气温 Ta（K）、水汽压 ea（hPa）、气压 p（hPa）。
double airDensity(const Forcing& forcing)
{
    const double pressure = std::max(forcing.p, 1e-6) * 100.0;
    const double vapour = std::max(forcing.ea, 0.0) * 100.0;
    const double virtualTemperature = forcing.ta / (1.0 - 0.378 * vapour / pressure);
    return pressure / (kRd * virtualTemperature);
}

// 模块：Monin–Obukhov 相似性函数（稳定度修正）。
// 2026-12-08 公式统一（规范 §1.1、§1.2）：ψm、ψh、φ* 全部调用共用库 shared/physics/unified_exchange.h
// （Paulson / Dyer，ζ = z·(1/L) 一律夹到 [−5, 1]）。原来本文件自带的 Similarity（稳定侧 1/L 取 min(1/L, 1/zref)，
// 不稳定侧不限幅）已删除；这里只留一个把 1/L 绑在一起的薄包装，避免每处都写 ue::psim(ue::zeta(z, 1/L))。
struct Similarity {
    double inverse = 0.0;  // 1/L, m-1
    template <class T>
    T psim(const T& height) const { return T(ue::psim(ue::zeta(height, inverse))); }
    template <class T>
    T psih(const T& height) const { return T(ue::psih(ue::zeta(height, inverse))); }
};

// 模块：冠层权重 = smoothstep(LAI / 0.5)。LAI 越过 kSparseLai = 0.5 时从裸土阻抗路径
//       平滑过渡到冠层阻抗网络，避免稀疏植被处结果突变。
template <class T>
T canopyWeightT(const T& lai)
{
    const T x = ad::clamp(lai / kSparseLai, 0.0, 1.0);
    return x * x * (3.0 - 2.0 * x);
}
double canopyWeight(double lai)
{
    const double x = std::clamp(lai / kSparseLai, 0.0, 1.0);
    return x * x * (3.0 - 2.0 * x);
}

// 模块：裸土/稀疏植被的整体空气动力阻抗 ra（s m-1）。
// 2026-12-08 公式统一（规范 §1.4、§1.5）：ra = ue::bulkResistance（与 st 原式同式，保护值见库）；
//       kB⁻¹ 由 ue::heatRoughnessKb 按地面类型给出（自然土壤 / 冰雪 Yang 2008，不透水面 Kanda 2007，水面 Brutsaert），
//       ground.heatRoughnessKb > 0（用户 classTable 或运行配置 energy.heatRoughnessKb）为显式覆盖。
//       Yang 用的 H 取场景显热（与阵风、1/L 同一个冻结量），ν(T, p) 用气温与气压。
// FIX(2026-11-21 B4): kB^-1 acts only here, i.e. on the bare-soil bulk path (LAI = 0, and the 1 - smoothstep share
// for LAI < 0.5); the canopy network has no kB^-1 term (see energy.h).
constexpr double kBareRoughness = 0.01;  // m, bare-soil z0m (TiRT)
double bareSoilResistance(const EnergySurface& surface, const Forcing& forcing, double height, double wind, double ustar,
                          double inverseObukhov, double density, double sceneSensible)
{
    const double viscosity = ue::airKinematicViscosity(forcing.ta, forcing.p * 100.0);  // hPa → Pa
    const double kb = ue::heatRoughnessKb(surface.ground.heatRoughnessScheme, kBareRoughness, ustar, sceneSensible, density,
                                          viscosity, surface.ground.heatRoughnessKb);
    return ue::bulkResistance(height, kBareRoughness, kb, wind, inverseObukhov);
}

// 工具：分段阻抗上限 maxResistance（缺省 400 s m-1）；<= 0 表示不设上限。
double resistanceCap(const Aerodynamics& aero) { return aero.maxResistance > 0.0 ? aero.maxResistance : std::numeric_limits<double>::infinity(); }

// 作用：ln((e^a - 1)/(e^a + 1)) = ln tanh(a/2)，用于冠层内指数型扩散廓线的积分；
//       a > 50 时改用 log1p(-2 e^-a) 避免 e^a 溢出，a 下限 1e-8。
template <class T>
T logRatio(const T& argument0)
{
    const T argument = ad::max(argument0, 1e-8);
    if (ad::value(argument) > 50.0) return ad::log1p(-2.0 * ad::exp(-argument));
    const T e = ad::exp(argument);
    return ad::log((e - 1.0) / (e + 1.0));
}

// Aerodynamic resistances. FIX(2026-11-24 M3/A4): templated on the scalar of LAI, so that the assimilation's Ad run
// carries dRa/dLAI (displacement, roughness, u*, rac, leaf boundary layer, canopy weight) into the Jacobian; before, the
// resistances were frozen doubles and LAI only acted through the radiation and the leaf-area scaling of the fluxes.
// 1/L and the convective gust (sceneSensible) stay frozen inputs (README, quasi-Newton note). The double
// instantiation is the forward solve and performs the same arithmetic as before.
template <class T>
struct ResistancesT {
    T leaf{0.0}, soil{0.0};
    double ustar = 0.001, displacement = 0, height = 1, roughness = 0.01, weight = 0;
    bool limited = false;
};
using Resistances = ResistancesT<double>;

// 模块：Raupach 冠层空气动力学阻抗网络（SCOPE resistances 的 TIRTEB 版本）。
// 输入：地表参数、气象强迫、1/L、空气密度、场景显热（用于对流阵风）、叶面积 leafArea（可为 Ad）。
// 输出：叶片阻抗 leaf、土壤阻抗 soil（s m-1），以及 u*、位移高度 d、粗糙度 z0、参考高度 z、
//       冠层权重与 limited（稳定度被 1/zref 限幅）标志。
// 步骤 1：有效风速 = sqrt(u² + w*²)，w* 为由场景显热估计的对流速度（待核对：w* 公式中的 1000 为假设的
//         对流边界层高度 m）；各分量下限见 minWindSpeed。
// 步骤 2：参考高度 z = max(referenceHeight, 冠层高 + 0.1 m)；廓线稳定度参考高度随冠层权重
//         在 z 与 2.5 hc 之间过渡；建立 Similarity。
// 步骤 3：LAI = 0 时直接用 z0 = 0.01 m 的裸土整体阻抗并返回。
// 步骤 4：有叶时按 Raupach：位移高度 d、粗糙度 z0（G1 下限 3.3）、摩擦速度 u*，
//         再算冠层上方 rai、粗糙度亚层 rar、冠层内 rac 与叶片边界层、土壤路径阻抗。
// 步骤 5：冠层上方三段共用，分别加叶片边界层/土壤路径阻抗，各段限幅到 cap。
// 步骤 6：LAI < 0.5 时 u*、土壤阻抗、位移与粗糙度按冠层权重与裸土值混合（叶阻抗不混合）。
template <class T>
ResistancesT<T> aerodynamicResistances(const EnergySurface& surface, const Forcing& forcing, double inverseObukhov,
                                       double density, double sceneSensible, const T& leafArea)
{
    ResistancesT<T> result;
    const T lai = ad::max(leafArea, 0.0);
    const double hc = std::max(surface.height, 0.1);
    const double cap = resistanceCap(surface.aero);
    // 2026-12-08 公式统一（规范 §1.3）：Deardorff w*（zi = 1000 m，场景显热）与有效风速 U_eff = √(U² + w*²) 调用共用库。
    const double wstar = ue::convectiveVelocity(sceneSensible, density, forcing.ta);
    const double wind0 = ue::effectiveWind(std::max({forcing.wind, surface.aero.minWindSpeed, 0.01}), wstar);
    const T wind(wind0);
    // （已知近似：气象驱动量被直接当作参考高度 z 处的值，见 README“EB 的参考高度”。）
    // DEFERRED[中] 物理: 驱动量是 ERA5 的 10 m 风（u10/v10）和 2 m 气温/露点（t2m/d2m），这里却直接当作高度 z=max(15 m, hc+0.1) 处的值。森林（hc 10–30 m）时 z 远高于 10 m 和 2 m，而 ERA5 诊断量是相对于其自身 d+z0 的；风偏小、气温梯度偏大，导致 ra 偏大、H 符号/量级偏差；建议：用 ERA5 自身粗糙度按对数廓线把 u10、t2m 外推到 z（或把 z 设为 10 m/2 m 并相应计算 rai），至少对 hc>2 m 的地类记日志提示
    const double z = std::max(surface.referenceHeight, hc + 0.1);
    const T weight = canopyWeightT<T>(lai);
    const T profileReference = z + weight * (std::max(z, 2.5 * hc) - z);
    const Similarity similarity{inverseObukhov};
    // 2026-12-08 公式统一（规范 §1.1）：limited = 廓线参考高度处的 ζ 超出 [−5, 1] 被夹取。
    const double referenceZeta = ad::value(profileReference) * inverseObukhov;
    result.limited = referenceZeta > ue::kZetaMax || referenceZeta < ue::kZetaMin;
    result.weight = ad::value(weight);

    if (!(ad::value(lai) > 0.0)) {
        result.ustar = ue::frictionVelocity(wind0, z, kBareRoughness, inverseObukhov);
        result.soil = std::min(bareSoilResistance(surface, forcing, z, wind0, result.ustar, inverseObukhov, density, sceneSensible), cap);
        result.leaf = 0.0;
        result.height = z;
        result.roughness = kBareRoughness;
        result.weight = 0.0;
        return result;
    }

    // 步骤 4：Raupach 位移高度与粗糙度：sq = sqrt(cd1·LAI/2)，d = hc(1 - (1 - e^-sq)/sq)，
    //         z0 = (hc - d)·exp(-κ G1 + psicor)，G1 = max(3.3, (cssoil + cr·LAI/2)^-1/2)；
    //         n 为冠层内扩散系数的衰减指数，zr = 2.5 hc 为粗糙度亚层顶。
    const T sq = ad::sqrt(ad::max(surface.aero.cd1 * lai / 2.0, 1e-8));
    const T g1 = ad::max(ad::pow(ad::max(surface.aero.cssoil + surface.aero.cr * lai / 2.0, 1e-8), -0.5), 3.3);
    const T n = surface.aero.cd * lai / (2.0 * kVonKarman * kVonKarman);
    const double zr = 2.5 * hc;
    const T displacement = hc * (1.0 - (1.0 - ad::exp(-sq)) / sq);
    const T roughness = ad::max((hc - displacement) * ad::exp(-kVonKarman * g1 + surface.aero.psicor), 1e-4);
    // FIX(2026-11-24 L3): the former `if (hc > z)` branch (SCOPE's "wind at a point below the canopy top") was dead code:
    // z = max(referenceHeight, hc + 0.1) is always above hc. Removed; results unchanged.
    // 2026-12-08 公式统一（规范 §1.2、§1.5）：u*、冠顶 Kh（√(1−16ζ) / (1+5ζ) 修正）、粗糙子层 rar（Garratt φ*）与
    // 冠顶风速（对数廓线换算）调用共用库。
    const T ustar = ue::frictionVelocity(wind, z - displacement, roughness, inverseObukhov);
    const T kh = ue::canopyTopKh(ustar, zr, hc, displacement, inverseObukhov);
    const T canopyWind = ue::windAtHeight(wind, z - displacement, hc - displacement, roughness, inverseObukhov);
    const T rai = z > zr ? 1.0 / (kVonKarman * ustar) *
        (ad::log(ad::max((z - displacement) / ad::max(zr - displacement, 1e-6), 1.01)) -
         similarity.psih(T(z - displacement)) + similarity.psih(T(zr - displacement))) : T(0.0);
    // 2026-11-20: the stability terms belong inside 1/(κu*) (they were subtracted from the resistance in s m-1, a
    // unit error inherited from SCOPE resistances.m / TIRTEB). phstar = 0 when neutral, so neutral runs are unchanged.
    const T rar = ue::roughnessSublayerResistance(ustar, zr, hc, displacement, inverseObukhov);
    const bool nPositive = ad::value(n) > 1e-12;
    const T profile = nPositive ? hc * ad::sinh(n) / (n * kh) : hc / kh;
    const T rac = nPositive ? profile * (logRatio<T>(n) - logRatio<T>(n * (roughness + displacement) / hc)) : T(0.0);
    const T windLeaf = ad::max(canopyWind * ad::exp(n * ((roughness + displacement) / hc - 1.0)), 0.01);
    const T soilProfile = nPositive
        ? profile * (logRatio<T>(n * (roughness + displacement) / hc) - logRatio<T>(n * 0.01 / hc))
        : T(0.0);
    // 步骤 5：冠层上方三段（rai + rar + rac）共用，分别加叶片边界层/土壤路径阻抗后限幅。
    // 2026-12-08 公式统一（规范 §1.9、§1.10）：地面面积制串联网络调用共用库（叶 above + 70/LAI·√(w/u)，
    // 土 above + rws + rbs）；分段上限 maxResistance 仍由这里施加（库不含上限）。
    const T above = ad::min(rai + rar + rac, cap);
    const T boundary = ue::canopyLeafBoundaryResistance(surface.leafWidth, windLeaf, lai);
    // 2026-12-09 方法选项（决定 #6）：canopyResistanceNetwork = scope 时用 SCOPE 的 (LAI+1) 放大网络（共用库
    // scopeLeafResistanceGround / scopeSoilResistance）；ground（缺省）调用原来的两个函数，结果逐位不变。
    const auto network = surface.canopyNetwork;
    result.leaf = ad::value(boundary) <= cap ? T(ue::canopyLeafResistanceGround(network, above, lai, surface.leafWidth, windLeaf))
                                             : T(ue::soilPathResistance(above, cap, 0.0));
    const T soilPath = soilProfile + surface.aero.soilBoundary;
    result.soil = ad::value(soilPath) <= cap ? T(ue::canopySoilResistance(network, above, lai, soilProfile, surface.aero.soilBoundary))
                                             : T(ue::soilPathResistance(above, cap, 0.0));
    result.ustar = ad::value(ustar);
    result.displacement = ad::value(displacement);
    result.height = z;
    result.roughness = ad::value(roughness);

    // 步骤 6：稀疏植被（冠层权重 < 1）：u*、土壤阻抗、位移高度按权重向裸土值过渡，
    //         粗糙度在对数空间混合。
    if (ad::value(weight) < 1.0) {
        const double bareUstar = ue::frictionVelocity(wind0, z, kBareRoughness, inverseObukhov);
        const double bareSoil = std::min(bareSoilResistance(surface, forcing, z, wind0, bareUstar, inverseObukhov, density, sceneSensible), cap);
        result.ustar = ad::value(weight) * result.ustar + (1.0 - ad::value(weight)) * bareUstar;
        result.soil = weight * result.soil + (1.0 - weight) * bareSoil;
        result.displacement *= ad::value(weight);
        result.roughness = std::exp(ad::value(weight) * std::log(result.roughness) + (1.0 - ad::value(weight)) * std::log(kBareRoughness));
    }
    return result;
}
// 作用：二次方程较小根（a = 0 时退化为线性解）；气孔模型中用它做光合限制的钝化最小值（见 stomatalResistanceT）。
// Smaller root of a x^2 + b x + c.
template <class T>
T smallerRoot(double a, const T& b, const T& c)
{
    if (a == 0.0) return -c / b;
    return (-b - ad::sqrt(ad::max(b * b - 4.0 * a * c, 0.0))) / (2.0 * a);
}

// 作用：Tetens 饱和水汽压的模板版本，可对温度自动微分（2026-12-08 公式统一：调用共用库，输入摄氏度）。
template <class T>
T saturationVapourPressureT(const T& celsius)
{
    return T(ue::saturationVapourPressure(celsius + ue::kKelvin));
}

template <class T>
T latentHeatT(const T& kelvin) { return (2.501 - 0.002361 * (kelvin - 273.15)) * 1.0e6; }

// 模块：叶片气孔阻抗（Farquhar 光合 + Ball-Berry 气孔模型，TiRT base/biochemical.py）。
// 输入：叶温、叶片吸收的 PAR、25 °C 的 Vcmax（同化的控制量之一）、气象强迫与空气密度，
//       以及叶片到参考空气的水汽阻抗 leafAero（每单位叶面积，s m-1；= LAI × 地面面积制叶片阻抗）。
// 输出：每单位叶面积的气孔阻抗（s m-1）；非 C3/C4（pathway = 0）时取 625000 s m-1（等效不蒸腾）。
// 步骤 1：设定 C3/C4 参数；温度修正因子 qt、th、tl 仅在 temperatureCorrection 时启用。
// 步骤 2：Rubisco 限制 vc、光限制 ve、输出（sink）限制 vs；C4 用 PEP 羧化 kpep。
// 步骤 3：2026-12-08 公式统一（规范 §1.13）：Ball–Berry 改为叶面湿度 e_s = (gb·ea + gs·ei)/(gb + gs) 与叶面 CO2
//         Cs = Ca − 1.37A/gb 的自洽求解（ue::ballBerrySolve：对 Ci 二分，最多 40 次，容差 1e-6 ppm，与 FacetEB / VoxelEB 相同；
//         Ad 下按隐函数定理传导数）。原式 RH = ea/es(Tl)、Cs = Ca 的闭式 Ci = Cs(1 − 1.6/(m·RH)) 已删除。
// 步骤 4：用 smallerRoot 做钝化最小值（θ = 0.8 合并 vc、ve，θ = 0.98 再合并 vs）得总同化 ag，
//         净同化 A = ag - rd；gs（mol m-2 s-1）由求解器给出（A ≤ 0 时 gs = g0），
//         阻抗 = (空气摩尔密度 ρ/M_air) / gs，限幅 [1, 625000] s m-1（健壮优先，不新增中止）。
// Farquhar / Ball-Berry leaf resistance [s m-1] per unit leaf area, with the g0 conductance floor.
// Templated on the leaf temperature, PAR and Vcmax25 (the EB control of the assimilation).
template <class T>
T stomatalResistanceT(const EnergySurface& surface, const T& leafTemperature, const T& par, const T& vcmax25,
                      const Forcing& forcing, double density, const T& soilMoisture, const T& leafAero)
{
    if (surface.leaf.pathway != 3 && surface.leaf.pathway != 4) return T(625000.0);
    const bool c4 = surface.leaf.pathway == 4;
    // 步骤 1：C4 / C3 的量子效率相关常数 effcon 与温度响应参数（slti、shti、thl、thh、trdm）。
    const double effcon = c4 ? 1.0 / 6.0 : 1.0 / 5.0;
    const double slti = surface.leaf.temperature[0], shti = surface.leaf.temperature[1];
    const double thl = surface.leaf.temperature[2], thh = surface.leaf.temperature[3], trdm = surface.leaf.temperature[4];
    const double tcor = surface.leaf.temperatureCorrection ? 1.0 : 0.0;
    const double tref = 25.0 + 273.15;
    const double kc25 = 350.0e-6, ko25 = 450.0e-3;
    const double p = std::max(forcing.p, 1e-6);
    const double ca = surface.co2;
    const double oxygen = c4 ? 0.0 : (surface.o2 * 1e-3) * (p * 1e-3);
    // 步骤 2：25 °C 参数换算到叶温（Q10 型 qt = 0.1·(T - Tref)·tcor），Kc、Ko、Kpep、Vcmax、Rd 各取不同底数。
    const T kpep25 = (vcmax25 / 56.0) * 1e6;
    const T kd = ad::max(0.8738, 0.0301 * (leafTemperature - 273.15) + 0.0773);
    const T qt = 0.1 * (leafTemperature - tref) * tcor;
    const T th = 1.0 + tcor * ad::exp(shti * (leafTemperature - thh));
    const T tl = 1.0 + tcor * ad::exp(slti * (thl - leafTemperature));
    const T kc = kc25 * ad::exp(std::log(2.1) * qt);
    const T ko = ko25 * ad::exp(std::log(1.2) * qt);
    const T kpep = kpep25 * ad::exp(std::log(1.8) * qt);
    // 水分胁迫：地类常数 stress × β(θ)。β 在相对含水量 θ/θs 的 [萎蔫, 临界] 区间线性 0→1（可对土壤水分微分）。
    T stress = T(surface.leaf.stress);
    if (surface.leaf.moistureStress) {
        const double saturation = std::max(surface.ground.saturatedMoisture, 1e-6);
        const double wilting = surface.leaf.stressWiltingWetness, critical = surface.leaf.stressCriticalWetness;
        const T wetness = ad::clamp(soilMoisture / saturation, 0.0, 1.0);
        stress = stress * ad::clamp((wetness - wilting) / std::max(critical - wilting, 1e-6), 0.0, 1.0);
    }
    T vcmax, mm, vsC3;
    double minCi;
    if (!c4) {
        vcmax = vcmax25 * ad::exp(std::log(2.1) * qt) / th * stress;
        mm = kc * (1.0 + oxygen / ko);
        vsC3 = vcmax25 / 2.0 * ad::exp(std::log(1.8) * qt);
        minCi = 0.3;
    } else {
        vcmax = vcmax25 * ad::exp(std::log(2.1) * qt) / (th * tl) * stress;
        mm = T(0.0);
        vsC3 = T(0.0);
        minCi = 0.1;
    }
    const T specificity = 2600.0 * ad::exp(std::log(0.75) * qt);
    const T rd = surface.leaf.respiration * vcmax25 * ad::exp(std::log(1.8) * qt) /
                 (1.0 + ad::exp(1.3 * (leafTemperature - trdm)));
    // 步骤 2（续）：光系统量子产率 po0、电子传递限制 je、CO2 补偿点 gamma。
    const T po0 = 4.0 / (0.05 + kd + 4.0);
    const T je = 0.5 * po0 * par;
    const T gamma = 0.5 * oxygen / specificity;
    const double ppm2bar = 1e-6 * (p * 1e-3);
    // 净同化 A(Ci)（µmol m-2 s-1）；Ci 为 ppm，内部按 bar 分压计算（与原式相同）。
    const auto assimilation = [&](const T& ciPpm) -> T {
        const T ci = ciPpm * ppm2bar;
        const T vc = c4 ? vcmax : vcmax * (ci - gamma) / (mm + ci);
        const T vs = c4 ? kpep * ci : vsC3;
        const T ve = c4 ? je * effcon : je * (ci - gamma) / (ci + 2.0 * gamma) * effcon;
        // 非直角双曲线的联合限制（SCOPE 做法）：v = min_θ(vc, ve)，ag = min_θ(v, vs)。
        const T v = smallerRoot<T>(0.8, -(vc + ve), vc * ve);
        const T ag = smallerRoot<T>(0.98, -(v + vs), v * vs);
        return ag - rd;
    };
    // 步骤 3：叶面湿度 / 叶面 CO2 自洽的 Ball–Berry（ue::ballBerrySolve）。gb 为叶片到参考空气的水汽导度（mol m-2 s-1）。
    ue::BallBerryParams<T> params;
    params.ca = T(ca);
    params.gb = ue::velocityToMolar(1.0 / ad::max(leafAero, 1e-3), density);
    params.ea = T(std::max(forcing.ea, 0.0));
    params.ei = T(ue::saturationVapourPressure(leafTemperature));
    params.g0 = T(std::max(surface.stomatalG0, 0.0));
    params.slope = T(surface.leaf.ballBerrySlope);
    params.ciMinFraction = minCi;
    const ue::BallBerryResult<T> solved = ue::ballBerrySolve(assimilation, params);
    // 下限：净同化 <= 0（夜间等）或非有限时 gs 取 stomatalG0（见 docs/stream-porting.md“气孔”）。
    T gs = ad::isfinite(solved.gs) ? solved.gs : T(0.0);
    gs = ad::max(gs, surface.stomatalG0);
    const T resistance = (density / (kMAir * 1e-3)) / ad::max(gs, 1e-12);
    return ad::clamp(resistance, 1.0, 625000.0);
}

// 作用：土壤表面阻抗 rs（s m-1）。常数模式取 fixedResistance；
//       含水量模式（moistureResistance，缺省）：2026-12-08 公式统一（规范 §1.14）调用 ue::sellersSoilResistance
//       （Sellers 1992：exp(8.206 − 4.255·θ/θs)，θs 为地类饱和含水量；不对干土截断）。
template <class T>
T soilSurfaceResistanceT(const EnergySurface& surface, const T& moisture)
{
    if (!surface.ground.moistureResistance) return T(std::max(surface.ground.fixedResistance, 0.0));
    return T(ue::sellersSoilResistance(moisture, surface.ground.saturatedMoisture));
}

// 结构：单个组分的通量（W m-2）：净辐射、显热、潜热、土壤热通量、残差 R = Rn - H - LE (- G)、
//       融化热汇 melt（仅冰雪温度上限情形）。Fluxes 汇总四个组分；Solution 为一次节点求解结果；
//       BalancesT 为固定阻抗下的四组分平衡（可对 Ad 实例化）。
template <class T> struct ComponentFluxT { T net{}, sensible{}, latent{}, ground{}, residual{}, melt{}; };
using ComponentFlux = ComponentFluxT<double>;
struct Fluxes { ComponentFlux soilSunlit, soilShaded, leafSunlit, leafShaded; };

struct Solution {
    Fluxes fluxes;
    Resistances aero;
    double soilResistance = 0, leafResistanceSun = 625000, leafResistanceShade = 625000;
    double sceneSensible = 0, gustResidual = 1e9, density = 1.2;
    double soilSunlitFraction = 0, laiSunlit = 0;
    double maxResidual = 1e9;
    double sceneMelt = 0;
    bool melting = false;
    bool closed = false;
};

template <class T>
struct BalancesT {
    ComponentFluxT<T> soilSunlit, soilShaded, leafSunlit, leafShaded;
    T soilResistance{}, leafResistanceSun = T(625000.0), leafResistanceShade = T(625000.0);
};

// 模块：四组分能量平衡（光照/阴影土壤、光照/阴影叶片）在给定阻抗和温度下的通量与残差。
// 步骤 1：有叶时用 hom3 全阶长波吸收（homLongwave），无叶时土壤直接吸收下行长波。
// 步骤 2：入射 = 短波（直射 + 漫射）+ 长波。
// 步骤 3：土壤与叶片阻抗（叶片气孔阻抗除以 LAI 折算到冠层）。
// 步骤 4：按组分计算 LE = ρ/(ra + rs)·λ·(q*(T) - qa)、H = ρ cp (T - Ta)/ra、
//         Rn = 入射 - ε σ T⁴ · factor（叶片 factor = 2·LAI，两面发射），R = Rn - LE - H。
// 步骤 5：土壤再扣除 G（direct：Rn 的固定比例；surface：7 h 历史卷积；depth：土柱线性化）。
// The four component balances at fixed aerodynamic resistances (one implementation for the forward solve and
// for the implicit derivatives of the assimilation).
template <class T>
BalancesT<T> balances(const EnergySurface& surface, const EnergyInputsT<T>& in, const Forcing& forcing,
                      double szaDeg, bool sunlit, double dtSeconds, const EnergyState& thermal,
                      const ResistancesT<T>& aero, double density)
{
    BalancesT<T> out;
    const T lai = ad::max(in.lai, 0.0);
    const double eToQ = kMH2O / kMAir / std::max(forcing.p, 1e-6);
    const double qa = forcing.ea * eToQ;
    const double ta = forcing.ta;
    const bool leaves = lai > 0.0;

    LongwaveAbsorptionT<T> longwave;
    bool structuredLongwaveDone = false;
    if constexpr (std::is_same_v<T, double>) {
        // 2026-12-06（TiRT 移植 T3b）：统计锥复合地形的长波（面元群互易交换，有叶无叶都走它）。
        if (surface.longwave) {
            const auto values = surface.longwave->absorbed(surface.leafEmissivity, in.soilEmissivity, forcing.longwave,
                                                           in.soilSunlit, in.soilShaded, in.leafSunlit, in.leafShaded);
            longwave.soilSun = values[0];
            longwave.soilShade = values[1];
            longwave.leafSun = values[2];
            longwave.leafShade = values[3];
            structuredLongwaveDone = true;
        }
        // 2026-12-06（TiRT 移植 T2）：垄行 / 树冠按 row3 / crown2 节点求全阶长波交换（tirteb_radiation.longwave）。
        if (!structuredLongwaveDone && leaves && surface.structured) {
            const auto values = structuredLongwave(surface.structured->nodes, surface.structured->layout, surface.leafEmissivity,
                                                   in.soilEmissivity, forcing.longwave, in.soilSunlit, in.soilShaded,
                                                   in.leafSunlit, in.leafShaded);
            longwave.soilSun = values[0];
            longwave.soilShade = values[1];
            longwave.leafSun = values[2];
            longwave.leafShade = values[3];
            structuredLongwaveDone = true;
        }
    }
    if (structuredLongwaveDone) {
    } else if (leaves) {
        const HomCanopyT<T> nodes(lai);
        longwave = homLongwave<T>(nodes, T(surface.leafEmissivity), in.soilEmissivity, forcing.longwave,
                                  in.soilSunlit, in.soilShaded, in.leafSunlit, in.leafShaded, szaDeg, sunlit);
    } else {
        longwave.soilSun = longwave.soilShade = in.soilEmissivity * forcing.longwave;
    }
    const T soilIncomingSun = in.soilDirect + in.soilDiffuseSun + longwave.soilSun;
    const T soilIncomingShade = in.soilDiffuseShade + longwave.soilShade;
    const T leafIncomingSun = in.leafDirect + in.leafDiffuseSun + longwave.leafSun;
    const T leafIncomingShade = in.leafDiffuseShade + longwave.leafShade;

    const T raLeaf = ad::max(aero.leaf, 1.0);
    const T raSoil = ad::max(aero.soil, 1.0);
    out.soilResistance = ad::max(soilSurfaceResistanceT<T>(surface, in.soilMoisture), 0.0);
    if (leaves) {
        // 2026-12-08 公式统一（规范 §1.13）：Ball–Berry 叶面湿度 / 叶面 CO2 需要每单位叶面积的叶片水汽阻抗 = LAI × ra_leaf。
        const T leafAero = raLeaf * lai;
        out.leafResistanceSun = stomatalResistanceT<T>(surface, in.leafSunlit, in.parSun, in.vcmax, forcing, density, in.soilMoisture, leafAero) / lai;
        out.leafResistanceShade = stomatalResistanceT<T>(surface, in.leafShaded, in.parShade, in.vcmax, forcing, density, in.soilMoisture, leafAero) / lai;
    }

    const auto component = [&](const T& temperature, const T& ra, const T& rs, const T& incoming, const T& factor,
                               const T& emissivity) {
        ComponentFluxT<T> flux;
        const T resistanceAero = ad::max(ra, 1.0);
        const T resistanceSurface = ad::max(rs, 0.0);
        const T es = saturationVapourPressureT(temperature - 273.15);
        const T qi = es * eToQ;
        const T lambda = latentHeatT(temperature);
        // 2026-12-08 公式统一（规范 §1.15）：允许负潜热；凝露（ea ≥ es(T)）时绕过气孔 / 土壤表面阻抗，只用 ra。
        flux.latent = density / ue::vapourResistance(resistanceAero, resistanceSurface, forcing.ea, es) * lambda * (qi - qa);
        flux.sensible = density * kCP / resistanceAero * (temperature - ta);
        flux.net = incoming - emissivity * kSigma * ad::pow(temperature, 4.0) * factor;
        flux.residual = flux.net - flux.latent - flux.sensible;
        return flux;
    };

    if (leaves) {
        out.leafSunlit = component(in.leafSunlit, raLeaf, out.leafResistanceSun, lai * leafIncomingSun, 2.0 * lai,
                                   T(surface.leafEmissivity));
        out.leafShaded = component(in.leafShaded, raLeaf, out.leafResistanceShade, lai * leafIncomingShade, 2.0 * lai,
                                   T(surface.leafEmissivity));
    }
    out.soilSunlit = component(in.soilSunlit, raSoil, out.soilResistance, soilIncomingSun, T(1.0), in.soilEmissivity);
    out.soilShaded = component(in.soilShaded, raSoil, out.soilResistance, soilIncomingShade, T(1.0), in.soilEmissivity);

    const ThermalMaterial material = surface.ground.material();
    const auto groundFlux = [&](const T& temperature, const T& net, const SoilThermalState& state) -> T {
        switch (surface.soilHeatMethod) {
            case SoilHeatMethod::Direct: return net * surface.soilHeatFraction;
            case SoilHeatMethod::Surface: return surfaceHeatFluxT<T>(temperature, state, dtSeconds, in.soilInertia);
            case SoilHeatMethod::Depth: default:
                // The implicit column is linear in the surface temperature: G = intercept + slope T.
                depthHeatFlux(ad::value(temperature), state, dtSeconds, material);
                if (!state.depthCached) return T(0.0);
                return state.depthIntercept + state.depthSlope * temperature;
        }
    };
    out.soilSunlit.ground = groundFlux(in.soilSunlit, out.soilSunlit.net, thermal.soilSunState);
    out.soilShaded.ground = groundFlux(in.soilShaded, out.soilShaded.net, thermal.soilShadeState);
    out.soilSunlit.residual -= out.soilSunlit.ground;
    out.soilShaded.residual -= out.soilShaded.ground;
    return out;
}

// 模块：按当前状态（组分温度、1/L、阵风显热）一次性计算四组分通量，写入 solution。
// 步骤 1：求阻抗（aerodynamicResistances）与四组分平衡（balances）。
// 步骤 2：冰雪温度上限（temperatureCap > 0）：组分在上限且残差为正时，多余能量记为融化 melt、残差置 0。
// 步骤 3：用光照土壤比例与光照/阴影叶面积比例加权，得到场景显热 sceneH（用于对流阵风的闭合）与场景 melt。
// 步骤 4：记录组分最大残差 maxResidual（有叶 4 个，无叶 2 个）。
void fluxes(const EnergySurface& surface, const Forcing& forcing, const ShortwaveAbsorption& shortwave,
            double szaDeg, bool sunlit, double inverseObukhov, double density, double dtSeconds, double sceneSensible,
            EnergyState& state, Solution& solution)
{
    const double lai = std::max(surface.lai, 0.0);
    const bool leaves = lai > 0.0;
    const EnergyInputsT<double> inputs = energyInputs(surface, shortwave, state);
    const Resistances aero = aerodynamicResistances<double>(surface, forcing, inverseObukhov, density, sceneSensible, surface.lai);
    solution.aero = aero;
    solution.density = density;
    const BalancesT<double> b = balances<double>(surface, inputs, forcing, szaDeg, sunlit, dtSeconds, state, aero, density);
    solution.soilResistance = b.soilResistance;
    solution.leafResistanceSun = b.leafResistanceSun;
    solution.leafResistanceShade = b.leafResistanceShade;
    Fluxes result{b.soilSunlit, b.soilShaded, b.leafSunlit, b.leafShaded};
    // Snow / ice: a component sitting on the temperature cap with a surplus of energy melts it instead of warming
    // (the surplus is the melt flux; the component balance then closes). A component below the cap, or on it with a
    // deficit, is unchanged, so classes without a cap follow the original path bit for bit.
    solution.melting = false;
    if (surface.temperatureCap > 0.0) {
        const auto limit = [&](ComponentFlux& flux, double temperature) {
            if (temperature >= surface.temperatureCap && flux.residual > 0.0) {
                flux.melt = flux.residual;
                flux.residual = 0.0;
                solution.melting = true;
            }
        };
        limit(result.soilSunlit, state.soilSunlit);
        limit(result.soilShaded, state.soilShaded);
        if (leaves) {
            limit(result.leafSunlit, state.leafSunlit);
            limit(result.leafShaded, state.leafShaded);
        }
    }

    const double soilSunFraction = std::clamp(shortwave.soilSunlitFraction, 0.0, 1.0);
    const double laiSunlit = std::clamp(shortwave.laiSunlit, 0.0, lai);
    const double laiShade = lai - laiSunlit;
    solution.soilSunlitFraction = soilSunFraction;
    solution.laiSunlit = laiSunlit;
    const auto leafWeightSun = lai > 0.0 ? laiSunlit / lai : 0.0;
    const auto leafWeightShade = lai > 0.0 ? laiShade / lai : 0.0;
    // T3b：soilArea（统计锥地形的土壤表面积 / 水平面积）只乘土壤项；缺省 1.0 时 1.0 * x == x，结果逐位不变。
    const double soilArea = surface.soilArea;
    const double sceneH = soilArea * (soilSunFraction * result.soilSunlit.sensible +
                                      (1.0 - soilSunFraction) * result.soilShaded.sensible) +
                          leafWeightSun * result.leafSunlit.sensible + leafWeightShade * result.leafShaded.sensible;
    solution.gustResidual = std::abs(sceneH - sceneSensible);
    solution.sceneSensible = sceneH;
    solution.sceneMelt = soilArea * (soilSunFraction * result.soilSunlit.melt + (1.0 - soilSunFraction) * result.soilShaded.melt) +
                         leafWeightSun * result.leafSunlit.melt + leafWeightShade * result.leafShaded.melt;
    solution.fluxes = result;
    double maximum;
    if (leaves) maximum = std::max({std::abs(result.soilSunlit.residual), std::abs(result.soilShaded.residual),
                                    std::abs(result.leafSunlit.residual), std::abs(result.leafShaded.residual)});
    else maximum = std::max(std::abs(result.soilSunlit.residual), std::abs(result.soilShaded.residual));
    solution.maxResidual = maximum;
}

// 模块：单个组分的温度牛顿更新。输入：残差 R（W m-2）、气动阻抗 ra、表面阻抗 rs、
//       dG/dT、发射率、辐射发射面数 faces（叶片 2·LAI，土壤 1）、cap（冰雪温度上限，0 为不限）。
// 说明：分母非有限或 <= 1e-6 时不更新；更新量 = 阻尼系数 × R / 分母，限幅 ±kMaxStep。
// Newton step on one component balance R(T) = Rn - H - LE - G with the full derivative
// -dR/dT = rho cp / ra + rho lambda dq*/dT / (ra + rs) + 4 n eps sigma T^3 + dG/dT.
// (The former "robust" step dropped the latent and soil-heat terms and was scaled by 0.08, so it needed
// ~170 steps for the inner tolerance while only 50 were allowed: no pixel ever converged.)
// "robust" damps the step (0.8); every step is limited to kMaxStep and to [kTmin, kTmax].
void updateTemperature(double& temperature, double residual, double ra, double rs, double groundDerivative,
                       double emissivity, double faces, bool robust, double density, const Forcing& forcing,
                       double cap = 0.0)
{
    const double old = temperature;
    ra = std::max(ra, 1.0);
    rs = std::max(rs, 0.0);
    const double t = std::clamp(old, kTmin, kTmax);
    // 2026-12-08 公式统一（规范 §1.15）：与通量一致，凝露（ea ≥ es(T)）时水汽路径只有 ra。
    if (forcing.ea >= saturationVapourPressure(old - 273.15)) rs = 0.0;
    const double denominator = density * kCP / ra +
                               density * latentHeat(t) * (kMH2O / kMAir / std::max(forcing.p, 1e-6)) *
                                   saturationSlope(t - 273.15) / (ra + rs) +
                               4.0 * faces * emissivity * kSigma * std::pow(t, 3.0) + groundDerivative;
    if (!std::isfinite(residual) || !std::isfinite(denominator) || denominator <= 1e-6) return;
    const double raw = (robust ? kNewtonRelaxRobust : 1.0) * residual / denominator;
    if (!std::isfinite(raw)) return;
    temperature = std::clamp(old + std::clamp(raw, -kMaxStep, kMaxStep), kTmin, kTmax);
    if (cap > 0.0) temperature = std::min(temperature, cap);   // snow / ice cannot be warmer than the melting point
}

}  // namespace

// 模块：把地表参数、短波吸收与当前状态整理为 double 版 EnergyInputsT（温度、LAI、土壤水分、Vcmax、
//       土壤发射率与热惰性、各短波分量、PAR）。同化把它转为 Ad 并给控制量播种导数。
EnergyInputsT<double> energyInputs(const EnergySurface& surface, const ShortwaveAbsorption& shortwave,
                                   const EnergyState& state)
{
    EnergyInputsT<double> in;
    in.soilSunlit = state.soilSunlit;
    in.soilShaded = state.soilShaded;
    in.leafSunlit = state.leafSunlit;
    in.leafShaded = state.leafShaded;
    in.lai = surface.lai;
    in.soilMoisture = surface.soilMoisture;
    in.vcmax = surface.leaf.vcmax;
    in.soilEmissivity = surface.ground.emissivity;
    in.soilInertia = surface.ground.material().inertia();
    in.soilDirect = shortwave.soilDirect;
    in.soilDiffuseSun = shortwave.soilDiffuseSun;
    in.soilDiffuseShade = shortwave.soilDiffuseShade;
    in.leafDirect = shortwave.leafDirect;
    in.leafDiffuseSun = shortwave.leafDiffuseSun;
    in.leafDiffuseShade = shortwave.leafDiffuseShade;
    in.parSun = shortwave.parLeafDirect + shortwave.parLeafDiffuseSun;
    in.parShade = shortwave.parLeafDiffuseShade;
    in.soilSunlitFraction = shortwave.soilSunlitFraction;
    in.laiSunlit = shortwave.laiSunlit;
    return in;
}

// 模块：固定 1/L 与阵风显热、土壤热历史时四组分的残差 Rn - H - LE (- G)。
//       forward 求解与同化的隐式微分共用 aerodynamicResistances / balances 的同一份实现；
//       无叶时叶片两项返回 0。
template <class T>
std::array<T, 4> energyResiduals(const EnergySurface& surface, const EnergyInputsT<T>& inputs, const Forcing& forcing,
                                 double szaDeg, bool sunlit, double dtSeconds, const EnergyState& history,
                                 double inverseObukhov, double sceneSensible)
{
    const double density = airDensity(forcing);
    const ResistancesT<T> aero = aerodynamicResistances<T>(surface, forcing, inverseObukhov, density, sceneSensible, inputs.lai);
    const BalancesT<T> b = balances<T>(surface, inputs, forcing, szaDeg, sunlit, dtSeconds, history, aero, density);
    const bool leaves = ad::value(inputs.lai) > 0.0;
    return {b.soilSunlit.residual, b.soilShaded.residual,
            leaves ? b.leafSunlit.residual : T(0.0), leaves ? b.leafShaded.residual : T(0.0)};
}

// 模块：Johansen 土壤导热率与体积热容随含水量的关系（粗质土）。
// 2026-12-08 公式统一（规范 §1.16）：调用共用库 ue::johansenSoilThermal（参数原样；水的体积热容 4.18e6 → 4.186e6）。
// 说明：孔隙度由 saturatedMoisture 限幅到 [0.2, 0.7]；干土导热率由容重经验式给出，
//       饱和导热率为 3^(1-n)·0.57^n，按 Kersten 数（0.7·log10(Sr) + 1，Sr <= 0.05 取 0）插值；
//       体积热容 = (1-n)·2e6 + θ·4.186e6 J m-3 K-1。
template <class T>
void johansenSoilThermal(double saturatedMoisture, const T& moisture, T& conductivity, T& volumetricCapacity)
{
    const auto thermal = ue::johansenSoilThermal(saturatedMoisture, moisture);
    conductivity = T(thermal.conductivity);
    volumetricCapacity = T(thermal.volumetricCapacity);
}

// 2026-12-06（TiRT 移植 T5）：城市能量平衡复用的叶片气孔阻抗与湿空气密度（与四组分能量平衡同一实现）。
double leafStomatalResistance(const EnergySurface& surface, double leafTemperature, double par, const Forcing& forcing,
                              double soilMoisture, double leafAeroResistance)
{
    return stomatalResistanceT<double>(surface, leafTemperature, par, static_cast<double>(surface.leaf.vcmax), forcing,
                                       airDensity(forcing), soilMoisture, leafAeroResistance);
}

double moistAirDensity(const Forcing& forcing) { return airDensity(forcing); }

template std::array<double, 4> energyResiduals<double>(const EnergySurface&, const EnergyInputsT<double>&,
                                                       const Forcing&, double, bool, double, const EnergyState&,
                                                       double, double);
template std::array<Ad, 4> energyResiduals<Ad>(const EnergySurface&, const EnergyInputsT<Ad>&, const Forcing&, double,
                                               bool, double, const EnergyState&, double, double);
template void johansenSoilThermal<double>(double, const double&, double&, double&);
template void johansenSoilThermal<Ad>(double, const Ad&, Ad&, Ad&);

// 模块：单个时间节点的四组分能量平衡求解。
// 输入：地表参数 surface、强迫 forcing、短波吸收、太阳天顶角、是否有直射、时间步 dtSeconds、
//       状态 state（组分温度、1/L、阵风显热、土壤热状态）；bracketFallback 仅过境节点为 true。
// 输出：EnergyDiagnostics（场景加权的 Rn、H、LE、G，残差、阻抗相关量、收敛标志）；
//       副作用：更新 state 的温度、1/L、sceneSensible，并推进土壤热状态（advanceThermalState）。
// 步骤 1：确定 dG/dT 的取法，使牛顿步看到的 G(T) 与残差一致。
// 步骤 2：温度、阵风显热、1/L 的联合迭代（至多 maxIterations）。
// 步骤 3：过境节点未收敛时进入 1/L 括号法回退，必要时恢复到普通迭代的终点。
// 步骤 4：以返回温度重新评估，用较宽的验收阈值判定 converged。
// 步骤 5：提交热状态，汇总场景加权诊断量。
EnergyDiagnostics solveEnergyNode(const EnergySurface& surface, const Forcing& forcing,
                                  const ShortwaveAbsorption& shortwave, double szaDeg, bool sunlit,
                                  double dtSeconds, EnergyState& state, bool bracketFallback)
{
    EnergyDiagnostics diagnostics;
    const double lai = std::max(surface.lai, 0.0);
    const bool leaves = lai > 0.0;
    const double density = airDensity(forcing);
    const ThermalMaterial material = surface.ground.material();
    const double dt = std::max(dtSeconds, 1.0);
    // 步骤 1：surface 方法 dG/dT = 2·I/sqrt(π·dt)（对当前温度的精确导数，只有最新一段历史依赖当前温度）；depth 方法取土柱线性化的斜率；
    //         direct 方法 G = f·Rn，dG/dT = -f·4εσT³。
    // dG/dT of the selected soil heat method, so the Newton step sees the same G(T) as the residual.
    double groundSlope = 2.0 * material.inertia() / std::sqrt(kPi * dt);          // surface (semi-infinite)
    if (surface.soilHeatMethod == SoilHeatMethod::Depth) {
        depthHeatFlux(state.soilSunlit, state.soilSunState, dtSeconds, material);  // fills the linear G(T) cache
        groundSlope = state.soilSunState.depthCached ? state.soilSunState.depthSlope : 0.0;
    }
    const auto groundDerivative = [&](double temperature) {
        if (surface.soilHeatMethod != SoilHeatMethod::Direct) return groundSlope;
        // G = f Rn  ->  dG/dT = -f 4 eps sigma T^3 (G falls as the surface emits more)
        return -surface.soilHeatFraction * 4.0 * surface.ground.emissivity * kSigma * std::pow(temperature, 3.0);
    };
    Solution solution;
    // 2026-12-09 方法选项（决定 #1）：stabilityCorrection = false → 中性：1/L 恒为 0（ψ = 0），目标 1/L 取 0（稳定度残差恒 0），
    // 不进入 1/L 括号法；联合后备里 1/L 也固定为 0。缺省 true 时下面各处与原来逐位相同。
    const bool neutral = !surface.stabilityCorrection;
    double inverse = neutral ? 0.0 : (std::isfinite(state.inverseObukhov) ? state.inverseObukhov : 0.0);
    double target = 0.0;
    bool closed = false, stabilityClosed = false;
    int iterations = 0;
    double relax = kStabilityRelax, previousError = 0.0;  // adaptive 1/L relaxation
    // FIX(2026-11-24 convergence): a node that has not closed after maxIterations (limit cycles of 1/L / temperature, mostly
    // strongly unstable cropland and broadleaf forest) continues in a bracketing mode for kBracketBudget x maxIterations
    // more iterations: temperatures and gust are first closed at a frozen 1/L, then 1/L is moved by expansion + bisection on
    // target(1/L) - 1/L. Nodes that close within maxIterations follow the original path bit for bit.
    bool bracketMode = false;
    double bracketLow = std::numeric_limits<double>::quiet_NaN(), bracketHigh = bracketLow;
    int expansions = 0;
    int limit = std::max(1, surface.maxIterations);
    std::array<double, 6> snapshot{};
    const double buoyancyCoefficient = -kVonKarman * kGravity / (density * kCP * forcing.ta);
    // 2026-12-08 公式统一后的收敛控制（不改物理公式）：1/L 的容差与显热容差一致。目标 1/L = −κgH/(ρcpTa u*³) 由场景显热 H 给出，
    // H 本身只收敛到阵风容差 ΔH（迭代 1 W m-2、验收 2 W m-2），所以 1/L 的要求不应严于 ΔH 对应的 |∂target/∂H|·ΔH
    // = |b|ΔH/u*³（b = buoyancyCoefficient）。等价于联合后备 LM 的稳定度残差 H + ρcpTa/(κg)·u*³·(1/L) 以 W m-2 计不超过 ΔH。
    // u* 大时这一项远小于原容差（u* = 0.3 m s-1 时约 4e-4 m-1），结果不变；只在低风、u* ~ 0.03–0.05 m s-1、H ≈ 0 时起作用——
    // 那时 1/L 对 0.1 W m-2 的显热都敏感（约 0.2 m-1 每 W m-2），原判据实际不可达，迭代在稳定 / 中性两支之间振荡。
    const auto stabilityTolerance = [&](double estimateTarget, double ustarValue, double factor) {
        const double u = std::max(ustarValue, 1e-8);
        return factor * std::max(kStabilityAbsTol + kStabilityRelTol * std::abs(estimateTarget),
                                 std::abs(buoyancyCoefficient) * kGustTolerance / (u * u * u));
    };
    // 2026-12-09（方法选项“另外一并做”，与 VoxelEB / FacetEB 一致，scratch/param-audit/formula-ve-conv-report.md §4）：
    // 1/L 收敛判据 = 原 ζ 型容差（kStabilityAbsTol + 2 %），或 H 空间容差（|b|ΔH/u*³）且“符号一致”：sign(1/L)·H ≤ ΔH/4
    // （不动点上 1/L 与 −H 同号，允许 ΔH/4 的显热噪声）或近中性 |ζ| = |(z − d)/L| ≤ 0.1。没有这条保护时 u* 很小、
    // H(1/L) ≈ 0 的节点上任何稳定的 1/L 都“满足”H 判据，迭代可能停在错误的稳定支。只用于判断收敛（评分 scoreEstimate 不变）。
    const auto stabilityClosedAt = [&](double estimateTarget, double ustarValue, double factor) {
        const double error = std::abs(inverse - estimateTarget);
        if (error <= factor * (kStabilityAbsTol + kStabilityRelTol * std::abs(estimateTarget))) return true;
        const double u = std::max(ustarValue, 1e-8);
        if (!(error <= factor * std::abs(buoyancyCoefficient) * kGustTolerance / (u * u * u))) return false;
        const double signedSensible = inverse >= 0.0 ? solution.sceneSensible : -solution.sceneSensible;
        const double height = std::max(solution.aero.height - solution.aero.displacement, 1e-3);
        return signedSensible <= 0.25 * kGustTolerance * factor || std::abs(inverse * height) <= 0.1;
    };
    const auto saveEstimate = [&]() {
        return std::array<double, 6>{state.leafSunlit, state.leafShaded, state.soilSunlit, state.soilShaded,
                                     inverse, state.sceneSensible};
    };
    const auto restoreEstimate = [&](const std::array<double, 6>& v) {
        state.leafSunlit = v[0]; state.leafShaded = v[1];
        state.soilSunlit = v[2]; state.soilShaded = v[3];
        inverse = v[4]; state.sceneSensible = v[5];
    };
    const auto incoming = saveEstimate();
    auto best = incoming;
    double bestScore = std::numeric_limits<double>::infinity();
    const auto scoreEstimate = [&](double estimateTarget) {
        const auto finiteFlux = [](const ComponentFlux& flux) {
            return std::isfinite(flux.net) && std::isfinite(flux.sensible) && std::isfinite(flux.latent) &&
                   std::isfinite(flux.ground) && std::isfinite(flux.residual) && std::isfinite(flux.melt);
        };
        const auto& flux = solution.fluxes;
        if (!std::isfinite(estimateTarget) || !std::isfinite(inverse) || !std::isfinite(state.sceneSensible) ||
            !std::isfinite(solution.gustResidual) || !std::isfinite(solution.aero.ustar) ||
            !std::isfinite(state.soilSunlit) || !std::isfinite(state.soilShaded) ||
            !finiteFlux(flux.soilSunlit) || !finiteFlux(flux.soilShaded) ||
            (leaves && (!std::isfinite(state.leafSunlit) || !std::isfinite(state.leafShaded) ||
                        !finiteFlux(flux.leafSunlit) || !finiteFlux(flux.leafShaded))))
            return std::numeric_limits<double>::infinity();
        return std::max({solution.maxResidual / kResidualThreshold, solution.gustResidual / (2.0 * kGustTolerance),
                         std::abs(inverse - estimateTarget) / stabilityTolerance(estimateTarget, solution.aero.ustar, 2.0)});
    };

    // 步骤 2：联合迭代。每轮：评估通量 → 检查收敛 → 四组分温度牛顿更新 → 更新阵风显热 →
    //         1/L 松弛更新；括号模式（bracketMode）见上面 FIX 注释。
    // One joint iteration, at most maxIterations (default 50) in total: each pass evaluates the fluxes, takes a
    // damped Newton step on the four component temperatures, updates the convective-gust heat flux and relaxes
    // 1/L towards its Monin-Obukhov target. Converged when energy, gust and stability residuals are all small.
    // Temperature and 1/L share maxIterations; the old configuration key maxStabilityIterations is ignored with a warning
    // (config.cpp).
    for (int iteration = 0; iteration < limit; ++iteration) {
        fluxes(surface, forcing, shortwave, szaDeg, sunlit, inverse, density, dtSeconds, state.sceneSensible,
               state, solution);
        ++iterations;
        const double ustar = std::max(solution.aero.ustar, 1e-8);
        // 步骤 2a：1/L 的 Monin–Obukhov 目标值 -κ g H / (ρ cp Ta u*³)，只用场景显热 H；
        //         收敛 = 组分残差、阵风显热残差与 1/L 残差同时在容差内。
        target = neutral ? 0.0 : buoyancyCoefficient * solution.sceneSensible / std::pow(ustar, 3.0);
        stabilityClosed = stabilityClosedAt(target, ustar, 1.0);
        const double score = scoreEstimate(target);
        if (score < bestScore) {
            best = saveEstimate();
            bestScore = score;
        }
        closed = std::isfinite(score) && solution.maxResidual <= kInnerResidual &&
                 solution.gustResidual <= kGustTolerance && stabilityClosed;
        if (closed) break;
        // 步骤 2b：保存上一轮温度/阵风（括号模式欠松弛用），再对四个组分做牛顿更新。
        const auto& f = solution.fluxes;
        const double previousTemperature[4] = {state.leafSunlit, state.leafShaded, state.soilSunlit, state.soilShaded};
        const double previousGust = state.sceneSensible;
        if (leaves) {
            updateTemperature(state.leafSunlit, f.leafSunlit.residual, solution.aero.leaf, solution.leafResistanceSun,
                              0.0, surface.leafEmissivity, 2.0 * lai, surface.robustTemperature, density, forcing, surface.temperatureCap);
            updateTemperature(state.leafShaded, f.leafShaded.residual, solution.aero.leaf, solution.leafResistanceShade,
                              0.0, surface.leafEmissivity, 2.0 * lai, surface.robustTemperature, density, forcing, surface.temperatureCap);
        }
        updateTemperature(state.soilSunlit, f.soilSunlit.residual, solution.aero.soil, solution.soilResistance,
                          groundDerivative(state.soilSunlit), surface.ground.emissivity, 1.0, surface.robustTemperature,
                          density, forcing, surface.temperatureCap);
        updateTemperature(state.soilShaded, f.soilShaded.residual, solution.aero.soil, solution.soilResistance,
                          groundDerivative(state.soilShaded), surface.ground.emissivity, 1.0, surface.robustTemperature,
                          density, forcing, surface.temperatureCap);
        // 保护：温度非有限时回退为 Ta + 2 K（光照）/ Ta + 1 K（阴影），冰雪类再受上限约束。
        if (leaves) {
            if (!std::isfinite(state.leafSunlit)) state.leafSunlit = forcing.ta + 2.0;
            if (!std::isfinite(state.leafShaded)) state.leafShaded = forcing.ta + 1.0;
        }
        if (!std::isfinite(state.soilSunlit)) state.soilSunlit = forcing.ta + 2.0;
        if (!std::isfinite(state.soilShaded)) state.soilShaded = forcing.ta + 1.0;
        if (surface.temperatureCap > 0.0) {   // non-finite fallbacks above must respect the cap too
            state.leafSunlit = std::min(state.leafSunlit, surface.temperatureCap);
            state.leafShaded = std::min(state.leafShaded, surface.temperatureCap);
            state.soilSunlit = std::min(state.soilSunlit, surface.temperatureCap);
            state.soilShaded = std::min(state.soilShaded, surface.temperatureCap);
        }
        // 步骤 2c：更新对流阵风用的场景显热。
        state.sceneSensible = solution.sceneSensible;
        if (bracketMode) {   // under-relaxed temperature and gust update: the frozen-1/L iteration itself may cycle (period ~5)
            double* targets[4] = {&state.leafSunlit, &state.leafShaded, &state.soilSunlit, &state.soilShaded};
            for (int k = 0; k < 4; ++k) *targets[k] = previousTemperature[k] + kBracketDamping * (*targets[k] - previousTemperature[k]);
            state.sceneSensible = previousGust + kBracketDamping * (state.sceneSensible - previousGust);
        }
        // 步骤 2d：1/L 更新。普通模式：自适应松弛（误差变号时松弛系数减半、下限 0.02，
        //         同号时每步增长 10%、上限 0.5），1/L 限幅 ±5 m-1；
        //         括号模式：先在冻结的 1/L 下闭合温度与阵风，再用扩展 + 二分法找 target(1/L) = 1/L 的根。
        const double error = target - inverse;
        if (bracketMode) {
            if (!(solution.maxResidual <= kInnerResidual && solution.gustResidual <= kGustTolerance)) continue;  // close T and gust at frozen 1/L first
            if (error > 0.0) bracketLow = inverse; else bracketHigh = inverse;
            double next;
            if (std::isfinite(bracketLow) && std::isfinite(bracketHigh)) next = 0.5 * (bracketLow + bracketHigh);
            else {
                const double step = std::max(std::abs(error), 0.05) * static_cast<double>(1 << std::min(expansions++, 6));
                next = std::clamp(inverse + (error > 0.0 ? step : -step), -kMaxInverseObukhov, kMaxInverseObukhov);
            }
            if (next == inverse) break;  // pinned at the 1/L limit: no root in range
            inverse = next;
            continue;
        }
        relax = previousError * error < 0.0 ? std::max(kStabilityRelaxMin, relax * kStabilityRelaxShrink) : std::min(kStabilityRelax, relax * kStabilityRelaxGrow);
        previousError = error;
        inverse = std::clamp(inverse + relax * error, -kMaxInverseObukhov, kMaxInverseObukhov);
        if (bracketFallback && !neutral && iteration + 1 == std::max(1, surface.maxIterations)) {  // original budget exhausted without closure
            bracketMode = true;
            limit = iteration + 1 + kBracketBudget * std::max(1, surface.maxIterations);
            snapshot = saveEstimate();  // The ordinary iteration's final estimate.
        }
    }

    // 步骤 4：用最终温度与 1/L 重新评估并按验收阈值（残差 2 W m-2、阵风 2 W m-2、
    //         稳定度容差 2 倍）判定 converged；迭代内判据更严，二者不同是有意的。
    // Final re-evaluation at the returned temperatures and stability.
    double finalError = 0.0;
    const auto finalEvaluation = [&]() {
        fluxes(surface, forcing, shortwave, szaDeg, sunlit, inverse, density, dtSeconds, state.sceneSensible, state, solution);
        const double ustar = std::max(solution.aero.ustar, 1e-8);
        const double finalTarget = neutral ? 0.0 : buoyancyCoefficient * solution.sceneSensible / std::pow(ustar, 3.0);
        finalError = inverse - finalTarget;
        const double score = scoreEstimate(finalTarget);
        stabilityClosed = stabilityClosedAt(finalTarget, ustar, 2.0);
        closed = std::isfinite(score) && stabilityClosed && solution.maxResidual <= kResidualThreshold &&
                 solution.gustResidual <= 2.0 * kGustTolerance;
        return score;
    };
    double finalScore = finalEvaluation();
    if (bracketMode && !closed) {
        const auto found = saveEstimate();
        const double foundScore = finalScore;
        restoreEstimate(snapshot);
        finalScore = finalEvaluation();
        if (!closed && !(finalScore < foundScore)) {
            restoreEstimate(found);
            finalScore = finalEvaluation();
        }
    }
    if (!closed && bestScore < finalScore) {
        // Keep the most useful finite estimate for the next node, preserving this node's failed convergence flag.
        restoreEstimate(best);
        finalScore = finalEvaluation();
        closed = false;
    }
    // 2026-12-06（TiRT 移植 T6）：联合求解后备（TiRT energy_solver.solve_coupled）。标量迭代与括号法都没有闭合时，
    // 把四组分温度、阵风显热与 1/L 一起作为未知量，用有界 Levenberg–Marquardt（有限差分雅可比）求解
    // [组分残差, H(x) − H, H(x) + ρcpTa/(κg)·u*³·(1/L)] = 0。没有开关：只对未闭合的节点启用（与 TiRT pipeline 相同），
    // 已闭合的节点不受影响；结果更好（闭合或评分更低）才采用，否则恢复原估计。
    bool jointUsed = false;
    if (!closed && std::isfinite(finalScore + 0.0)) {
        const bool closedBefore = closed;
        const auto before = saveEstimate();
        const double beforeScore = finalScore;
        const int n = leaves ? 6 : 4;  // [Tls, Tlh,] Tss, Tsh, H, 1/L
        const double coefficient = density * kCP * forcing.ta / (kVonKarman * kGravity);
        const auto pack = [&]() {
            std::array<double, 6> x{};
            int k = 0;
            if (leaves) { x[k++] = state.leafSunlit; x[k++] = state.leafShaded; }
            x[k++] = state.soilSunlit; x[k++] = state.soilShaded; x[k++] = state.sceneSensible; x[k++] = inverse;
            return x;
        };
        const auto unpack = [&](const std::array<double, 6>& x) {
            int k = 0;
            if (leaves) { state.leafSunlit = x[k++]; state.leafShaded = x[k++]; }
            state.soilSunlit = x[k++]; state.soilShaded = x[k++]; state.sceneSensible = x[k++]; inverse = x[k++];
        };
        double lower[6], upper[6], scale[6];
        for (int k = 0; k < n - 2; ++k) {
            lower[k] = kComponentTemperatureMin;
            upper[k] = surface.temperatureCap > 0.0 ? surface.temperatureCap : kComponentTemperatureMax;
            scale[k] = 10.0;
        }
        lower[n - 2] = -1e6; upper[n - 2] = 1e6; scale[n - 2] = 100.0;
        lower[n - 1] = neutral ? 0.0 : -kMaxInverseObukhov; upper[n - 1] = neutral ? 0.0 : kMaxInverseObukhov;
        scale[n - 1] = std::max(std::abs(inverse), 0.1);
        int evaluations = 0;
        const auto residuals = [&](const std::array<double, 6>& x, std::array<double, 6>& r) {
            unpack(x);
            if (neutral) inverse = 0.0;  // 2026-12-09 决定 #1：中性时 1/L 固定为 0，最后一个残差只约束 x = 0
            fluxes(surface, forcing, shortwave, szaDeg, sunlit, inverse, density, dtSeconds, state.sceneSensible, state, solution);
            ++evaluations;
            const auto& f = solution.fluxes;
            int k = 0;
            if (leaves) { r[k++] = f.leafSunlit.residual; r[k++] = f.leafShaded.residual; }
            r[k++] = f.soilSunlit.residual; r[k++] = f.soilShaded.residual;
            r[k++] = solution.sceneSensible - x[n - 2];
            r[k++] = neutral ? x[n - 1] : solution.sceneSensible + coefficient * std::pow(std::max(solution.aero.ustar, 1e-8), 3.0) * x[n - 1];
            double sum = 0.0;
            for (int i = 0; i < n; ++i) sum += r[i] * r[i];
            return std::isfinite(sum) ? sum : std::numeric_limits<double>::infinity();
        };
        std::array<double, 6> x = pack(), r{};
        for (int k = 0; k < n; ++k) x[k] = std::clamp(x[k], lower[k], upper[k]);
        double cost = residuals(x, r);
        double lambda = 1e-3;
        const int budget = 4 * std::max(1, surface.maxIterations);
        while (evaluations < budget && std::isfinite(cost) && cost > 1e-10) {
            // 有限差分雅可比（按尺度取步长），J 为 n×n。
            double jacobian[6][6]{};
            std::array<double, 6> rp{};
            bool ok = true;
            for (int j = 0; j < n && ok; ++j) {
                std::array<double, 6> xp = x;
                double h = 1e-6 * scale[j];
                if (xp[j] + h > upper[j]) h = -h;
                xp[j] += h;
                if (!std::isfinite(residuals(xp, rp))) { ok = false; break; }
                for (int i = 0; i < n; ++i) jacobian[i][j] = (rp[i] - r[i]) / h;
            }
            if (!ok || evaluations >= budget) break;
            // 带尺度的 LM 步：(JᵀJ + λ diag(JᵀJ)) δ = −Jᵀr，投影回边界。
            bool improved = false;
            for (int attempt = 0; attempt < 8 && evaluations < budget; ++attempt) {
                double a[6][6]{}, g[6]{};
                for (int i = 0; i < n; ++i) {
                    for (int j = 0; j < n; ++j)
                        for (int k = 0; k < n; ++k) a[i][j] += jacobian[k][i] * jacobian[k][j];
                    for (int k = 0; k < n; ++k) g[i] -= jacobian[k][i] * r[k];
                }
                for (int i = 0; i < n; ++i) a[i][i] += lambda * std::max(a[i][i], 1e-12 / (scale[i] * scale[i]));
                // Gauss elimination with partial pivoting.
                double step[6];
                for (int i = 0; i < n; ++i) step[i] = g[i];
                for (int c = 0; c < n; ++c) {
                    int p = c;
                    for (int i = c + 1; i < n; ++i) if (std::abs(a[i][c]) > std::abs(a[p][c])) p = i;
                    if (p != c) { for (int k = 0; k < n; ++k) std::swap(a[c][k], a[p][k]); std::swap(step[c], step[p]); }
                    if (std::abs(a[c][c]) < 1e-300) continue;
                    for (int i = c + 1; i < n; ++i) {
                        const double m = a[i][c] / a[c][c];
                        for (int k = c; k < n; ++k) a[i][k] -= m * a[c][k];
                        step[i] -= m * step[c];
                    }
                }
                for (int i = n - 1; i >= 0; --i) {
                    if (std::abs(a[i][i]) < 1e-300) { step[i] = 0.0; continue; }
                    double v = step[i];
                    for (int k = i + 1; k < n; ++k) v -= a[i][k] * step[k];
                    step[i] = v / a[i][i];
                }
                std::array<double, 6> trial = x, rt{};
                for (int i = 0; i < n; ++i) trial[i] = std::clamp(x[i] + (std::isfinite(step[i]) ? step[i] : 0.0), lower[i], upper[i]);
                const double trialCost = residuals(trial, rt);
                if (trialCost < cost) {
                    x = trial; r = rt; cost = trialCost;
                    lambda = std::max(lambda / 3.0, 1e-9);
                    improved = true;
                    break;
                }
                lambda *= 4.0;
            }
            if (!improved) break;
        }
        unpack(x);
        finalScore = finalEvaluation();
        jointUsed = true;
        if (!(finalScore < beforeScore || (!closedBefore && closed))) {
            restoreEstimate(before);
            finalScore = finalEvaluation();
            jointUsed = false;
        }
        iterations += evaluations;
    }
    diagnostics.valid = std::isfinite(finalScore);
    if (!diagnostics.valid) {
        // Keep the previous temperatures and advance their history by this step.
        restoreEstimate(incoming);
    }
    // 步骤 5：提交 1/L 与两套土壤热状态（光照/阴影），随后汇总场景加权诊断量；
    //         stabilityIterations 与 iterations 相同（温度与 1/L 共用迭代，见 README）。
    const int stabilityIterations = iterations;
    state.inverseObukhov = inverse;

    advanceThermalState(state.soilSunlit, state.soilSunState, dtSeconds, surface.ground.material(),
                        surface.soilHeatMethod == SoilHeatMethod::Depth);
    advanceThermalState(state.soilShaded, state.soilShadeState, dtSeconds, surface.ground.material(),
                        surface.soilHeatMethod == SoilHeatMethod::Depth);

    if (!diagnostics.valid) return diagnostics;

    const double soilSunFraction = solution.soilSunlitFraction;
    const double laiSunlit = solution.laiSunlit;
    const double laiShade = lai - laiSunlit;
    const auto leafSunWeight = lai > 0.0 ? laiSunlit / lai : 0.0;
    const auto leafShadeWeight = lai > 0.0 ? laiShade / lai : 0.0;
    const auto& f = solution.fluxes;
    const double soilArea = surface.soilArea;  // T3b, see fluxes()
    diagnostics.netRadiation = soilArea * (soilSunFraction * f.soilSunlit.net + (1.0 - soilSunFraction) * f.soilShaded.net) +
                               leafSunWeight * f.leafSunlit.net + leafShadeWeight * f.leafShaded.net;
    diagnostics.sensible = solution.sceneSensible;
    diagnostics.latent = soilArea * (soilSunFraction * f.soilSunlit.latent + (1.0 - soilSunFraction) * f.soilShaded.latent) +
                         leafSunWeight * f.leafSunlit.latent + leafShadeWeight * f.leafShaded.latent;
    diagnostics.ground = soilArea * (soilSunFraction * f.soilSunlit.ground + (1.0 - soilSunFraction) * f.soilShaded.ground);
    diagnostics.residual = solution.maxResidual;
    diagnostics.meltFlux = solution.sceneMelt;
    diagnostics.meltLimited = solution.melting;
    diagnostics.stabilityResidual = std::abs(finalError);
    diagnostics.gustResidual = solution.gustResidual;
    diagnostics.soilSunlitFraction = soilSunFraction;
    diagnostics.laiSunlit = laiSunlit;
    diagnostics.airDensity = density;
    diagnostics.ustar = solution.aero.ustar;
    diagnostics.displacement = solution.aero.displacement;
    diagnostics.roughness = solution.aero.roughness;
    diagnostics.canopyWeight = solution.aero.weight;
    diagnostics.obukhovLength = inverse != 0.0 ? 1.0 / inverse : std::numeric_limits<double>::infinity();
    diagnostics.iterations = iterations;
    diagnostics.stabilityIterations = stabilityIterations;
    diagnostics.converged = closed;
    diagnostics.stabilityConverged = stabilityClosed;
    diagnostics.stabilityLimited = solution.aero.limited;
    // fallbackUsed：本节点是否进入过 1/L 括号法回退（仅过境节点在 maxIterations 内未闭合时才会进入；
    // 结果是否最终采用括号法终点，以 converged 与残差为准——括号法不更好时会恢复到普通迭代的终点）。
    diagnostics.fallbackUsed = bracketMode;
    diagnostics.jointUsed = jointUsed;
    state.sceneSensible = solution.sceneSensible;
    return diagnostics;
}

}  // namespace stream


