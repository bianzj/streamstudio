// ==========================================================================
// 文件：energy.cpp
// 功能：STREAM EB 的四组分（光照/阴影土壤、光照/阴影叶片）能量平衡单节点求解（TIRTEB 移植）。
// 2026-12-12（像元引擎完整 GPU 版本）：物理全部在单源核 shared/shader/stream/pixel_energy.h（GLSL / C++ 一份源码：
//   相似性函数、Raupach 阻抗网络、Farquhar + Ball–Berry 气孔阻抗、土壤热通量、hom3 长波、四组分平衡、牛顿步、联合迭代 +
//   1/L 括号法 + 有界 LM 联合后备、状态推进），本文件只做原类型与单源核之间的换算：
//   1. solveEnergyNode：pxd（double）的 pxe_solveEnergyNode；统计锥的线性长波（longwaveMode 1）、垄行 / 树冠的 row3 / crown2
//      长波回调（2）、hom3（0）
//   2. energyInputs / energyResiduals：同化的隐式微分；double 走 pxd、Ad 走 pxad 的 pxe_fluxes（同一份源码）
//   3. leafStomatalResistance / moistAirDensity / saturationVapourPressure：城市能量平衡与强迫换算复用
// 核对：tests/stream/pixel_energy_check 按改动前记录的指纹（诊断量、状态、double 与 Ad 残差含全部导数）逐位不变；
//   stream_jacobian_check 核对同化梯度；回归算例输出逐位不变。原实现（约 1000 行）已删除。
// 约定：温度 K，通量 W m-2，阻抗 s m-1，气压/水汽压 hPa，风速 m s-1。
// ==========================================================================

#include "energy.h"
#include "energy_kernels.h"
#include "../shared/imaging/physics/constants.h"
#include "../shared/imaging/physics/structured_canopy.h"
#include "../shared/physics/physical_flow.h"
#include "../shared/physics/unified_exchange.h"  // 2026-12-08 公式统一（规范 §0）：st 侧交换关系全部调用共用库

#include <algorithm>
#include <cmath>
#include <type_traits>
#include <vector>

namespace stream {

namespace ue = stream::unified;

// 作用：Tetens 饱和水汽压 es（hPa），输入摄氏温度（水面公式，冰面未单独处理）。
// 2026-12-08 公式统一（规范 §1.13）：与共用库 ue::saturationVapourPressure 同式（库输入为 K）。
double saturationVapourPressure(double celsius)
{
    return ue::saturationVapourPressure(celsius + ue::kKelvin);
}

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

namespace {

// 单源核换算的共用部分（2026-12-12）。
// row3 / crown2 的长波回调（单源核 longwaveMode 2；与原 balances 的 structuredLongwave 调用相同）。
void structuredLongwaveHook(const void* context, double leafEmissivity, double soilEmissivity, double sky, const double* t, double* out)
{
    const auto& radiation = *static_cast<const StructuredRadiation*>(context);
    const auto values = structuredLongwave(radiation.nodes, radiation.layout, leafEmissivity, soilEmissivity, sky, t[0], t[1], t[2], t[3]);
    for (int k = 0; k < 4; ++k) out[k] = values[k];
}

// 长波方式：统计锥的线性算子（有叶无叶都用）> 垄行 / 树冠（有叶时；单源核里再判断）> hom3 / 土壤直接吸收。
int longwaveModeOf(const EnergySurface& surface) { return surface.longwave ? 1 : surface.structured ? 2 : 0; }

// 同化 / 残差的输入覆盖地表参数（与原 balances 取 inputs 的位置相同）；残差不做冰雪上限（原 balances 也不做）。
template <class S, class T>
void applyInputs(S& s, const EnergyInputsT<T>& in)
{
    s.lai = in.lai;
    s.soilMoisture = in.soilMoisture;
    s.vcmax = in.vcmax;
    s.soilEmissivity = in.soilEmissivity;
    s.hasInertia = true;
    s.inertiaValue = in.soilInertia;
    s.temperatureCap = 0.0;
}

// 覆写节点中参与通量计算的短波项，使同化输入的导数进入能量残差。
template <class N, class T>
void applyShortwave(N& node, const EnergyInputsT<T>& in)
{
    node.shortwave.soilDirect = in.soilDirect;
    node.shortwave.soilDiffuseSun = in.soilDiffuseSun;
    node.shortwave.soilDiffuseShade = in.soilDiffuseShade;
    node.shortwave.leafDirect = in.leafDirect;
    node.shortwave.leafDiffuseSun = in.leafDiffuseSun;
    node.shortwave.leafDiffuseShade = in.leafDiffuseShade;
    node.shortwave.parSun = in.parSun;
    node.shortwave.parShade = in.parShade;
    node.shortwave.soilSunlitFraction = in.soilSunlitFraction;
    node.shortwave.laiSunlit = in.laiSunlit;
}

}  // namespace

// 模块：固定 1/L 与阵风显热、土壤热历史时四组分的残差 Rn - H - LE (- G)；无叶时叶片两项返回 0。
// 2026-12-12（像元引擎完整 GPU 版本）：实现在单源核 shared/shader/stream/pixel_energy.h（pxe_fluxes），double 走 pxd
// （与正向求解、GPU 同一份源码），同化的 Ad 走 pxad（PXE_AD：Ball–Berry 按隐函数定理传导数，阻抗网络、长波、土壤热通量
// 都对 Ad 输入求导；与原模板相同，原同化路径不用统计锥 / 垄行树冠的长波钩子，按 hom3）。原模板已不在这里调用；
// tests/stream/pixel_energy_check 按改动前记录的指纹核对 double 与 Ad（值与全部导数）逐位不变，stream_jacobian_check 核对梯度。
template <class T>
std::array<T, 4> energyResiduals(const EnergySurface& surface, const EnergyInputsT<T>& inputs, const Forcing& forcing,
                                 double szaDeg, bool sunlit, double dtSeconds, const EnergyState& history,
                                 double inverseObukhov, double sceneSensible)
{
    const bool leaves = ad::value(inputs.lai) > 0.0;
    constexpr bool forward = std::is_same_v<T, double>;
    pxd::PxeSurface base = pixelEnergySurface(surface, forward ? longwaveModeOf(surface) : 0);
    pxd::PxeState baseState = pixelEnergyState(history);
    pxd::PxeNode baseNode{};
    baseNode.forcing = pixelEnergyForcing(forcing);
    baseNode.szaDeg = szaDeg;
    baseNode.sunlit = sunlit;
    baseNode.dtSeconds = dtSeconds;
    baseNode.intervals = pixelEnergyIntervals(history.soilSunState.intervals);
    baseNode.soilArea = surface.soilArea;
    if constexpr (forward) {
        applyInputs(base, inputs);
        applyShortwave(baseNode, inputs);
        if (base.longwaveMode == 1) surface.longwave->linearOperator(surface.leafEmissivity, inputs.soilEmissivity, baseNode.operatorMatrix);
        if (base.longwaveMode == 2) {
            baseNode.structuredLongwave = &structuredLongwaveHook;
            baseNode.structuredContext = surface.structured;
        }
        pxd::pxe_prepareNode(base, baseState, baseNode);
        const double t[4] = {inputs.soilSunlit, inputs.soilShaded, inputs.leafSunlit, inputs.leafShaded};
        pxd::PxeSolution solution;
        pxd::pxe_fluxes(base, baseNode, inverseObukhov, sceneSensible, t, baseState, solution);
        return {solution.component[0].residual, solution.component[1].residual, leaves ? solution.component[2].residual : 0.0,
                leaves ? solution.component[3].residual : 0.0};
    } else {
        // 空气密度与土柱线性化不随控制量变（原模板也取 double）：用 double 实例化准备；hom3 节点随 LAI 变，按 Ad 重建。
        pxd::pxe_prepareNode(base, baseState, baseNode);
        pxad::PxeSurface s = pixelEnergySurface<pxad::PxeSurface>(surface, 0);
        applyInputs(s, inputs);
        pxad::PxeNode node{};
        node.forcing = pixelEnergyForcing<pxad::PxeForcing>(forcing);
        applyShortwave(node, inputs);
        node.szaDeg = szaDeg;
        node.sunlit = sunlit;
        node.dtSeconds = dtSeconds;
        node.density = baseNode.density;
        node.hom = pxad::px_homBuild(ad::max(inputs.lai, 0.0));
        node.depth.cached = baseNode.depth.cached;
        node.depth.slope = baseNode.depth.slope;
        node.depth.intercept = baseNode.depth.intercept;
        node.intervals = pixelEnergyIntervals<pxad::PxeIntervals>(history.soilSunState.intervals);
        node.soilArea = surface.soilArea;
        const pxad::PxeState state = pixelEnergyState<pxad::PxeState>(history);
        const T t[4] = {inputs.soilSunlit, inputs.soilShaded, inputs.leafSunlit, inputs.leafShaded};
        pxad::PxeSolution solution;
        pxad::pxe_fluxes(s, node, T(inverseObukhov), T(sceneSensible), t, state, solution);
        return {solution.component[0].residual, solution.component[1].residual, leaves ? solution.component[2].residual : T(0.0),
                leaves ? solution.component[3].residual : T(0.0)};
    }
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

// 2026-12-06（TiRT 移植 T5）：城市能量平衡复用的叶片气孔阻抗与湿空气密度（与四组分能量平衡同一实现：单源核 pxd）。
double leafStomatalResistance(const EnergySurface& surface, double leafTemperature, double par, const Forcing& forcing,
                              double soilMoisture, double leafAeroResistance)
{
    const pxd::PxeSurface s = pixelEnergySurface(surface, 0);
    const pxd::PxeForcing f = pixelEnergyForcing(forcing);
    return pxd::pxe_stomatalResistance(s, leafTemperature, par, s.vcmax, f, pxd::pxe_airDensity(f), soilMoisture, leafAeroResistance);
}

// 用强迫中的气温、气压和水汽压计算湿空气密度，供城市交换等路径复用。
double moistAirDensity(const Forcing& forcing) { return pxd::pxe_airDensity(pixelEnergyForcing(forcing)); }

template std::array<double, 4> energyResiduals<double>(const EnergySurface&, const EnergyInputsT<double>&,
                                                       const Forcing&, double, bool, double, const EnergyState&,
                                                       double, double);
template std::array<Ad, 4> energyResiduals<Ad>(const EnergySurface&, const EnergyInputsT<Ad>&, const Forcing&, double,
                                               bool, double, const EnergyState&, double, double);
template void johansenSoilThermal<double>(double, const double&, double&, double&);
template void johansenSoilThermal<Ad>(double, const Ad&, Ad&, Ad&);

// 模块：单个时间节点的四组分能量平衡求解。
// 输入：地表参数 surface、强迫 forcing、短波吸收、太阳天顶角、是否有直射、时间步 dtSeconds、
//       状态 state（组分温度、1/L、阵风显热、土壤热状态）；bracketFallback 控制是否启用括号法回退。
// 输出：EnergyDiagnostics（场景加权的 Rn、H、LE、G，残差、阻抗相关量、收敛标志）；
//       副作用：更新 state 的温度、1/L、sceneSensible，并推进土壤热状态。求解步骤见 pixel_energy.h pxe_solveEnergyNode。
EnergyDiagnostics solveEnergyNode(const EnergySurface& surface, const Forcing& forcing,
                                  const ShortwaveAbsorption& shortwave, double szaDeg, bool sunlit,
                                  double dtSeconds, EnergyState& state, bool bracketFallback)
{
    // 2026-12-12（像元引擎完整 GPU 版本）：实现在单源核 shared/shader/stream/pixel_energy.h（pxe_solveEnergyNode，GPU 同一份源码），
    // 这里只做换算：统计锥的线性长波（longwaveMode 1）、垄行 / 树冠的 row3 / crown2 长波回调（2）、hom3（0）。
    // tests/stream/pixel_energy_check 按改动前记录的指纹核对诊断量与状态逐位不变。
    pxd::PxeSurface s = pixelEnergySurface(surface, longwaveModeOf(surface));
    pxd::PxeNode node{};
    pxd::PxeState p = pixelEnergyState(state);
    pxd::PxeDiagnostics result{};
    physical_flow::runEnergyStep(
        [&] {
            // 辐射几何及分组吸收由上游求出，本节点固定受光份额、PAR 和长波算子。
            node.forcing = pixelEnergyForcing(forcing);
            node.shortwave = pixelEnergyShortwave(shortwave);
            node.szaDeg = szaDeg;
            node.sunlit = sunlit;
            node.dtSeconds = dtSeconds;
            node.intervals = pixelEnergyIntervals(state.soilSunState.intervals);
            node.soilArea = surface.soilArea;
            node.bracketFallback = bracketFallback;
            if (s.longwaveMode == 1) surface.longwave->linearOperator(surface.leafEmissivity, surface.ground.emissivity, node.operatorMatrix);
            if (s.longwaveMode == 2) {
                node.structuredLongwave = &structuredLongwaveHook;
                node.structuredContext = surface.structured;
            }
            pxd::pxe_prepareNode(s, p, node);
        },
        [&] { result = pxd::pxe_solveEnergyNode(s, node, p); },
        [&] {
            // 核内只更新局部状态；未收敛时也按核选定的最优解或保持值提交一次。
            pxd::PxeIntervals next{};
            pxd::pxe_advanceIntervals(node.intervals, dtSeconds, next);
            pixelEnergyStateBack(p, std::vector<double>(next.values, next.values + next.count), state);
        });
    return pixelEnergyDiagnostics(result);
}

// A11-1（2026-12-14）：起转时次输入无效时“保持”该时次：不求解，组分温度、1/L、阵风显热不变；土壤热记忆以当前土壤温度
// 推进 dt（与 pxe_solveEnergyNode 求解无效时恢复入口温度后的提交同一写法：pxe_commitSoil + pxe_advanceIntervals），
// 使 Surface 方法的历史长度与场景共用的间隔表（PixelMarchState）保持一致。GPU 的同义分支见 pixel_energy.comp（记录第 39 项 = 2）。
void holdEnergyNode(const EnergySurface& surface, double dtSeconds, EnergyState& state)
{
    const pxd::PxeSurface s = pixelEnergySurface(surface, 0);
    const pxd::PxeIntervals intervals = pixelEnergyIntervals(state.soilSunState.intervals);
    pxd::PxeState p = pixelEnergyState(state);
    pxd::pxe_commitSoil(p, intervals, dtSeconds, s, 0.0, true);
    pxd::PxeIntervals next{};
    pxd::pxe_advanceIntervals(intervals, dtSeconds, next);
    pixelEnergyStateBack(p, std::vector<double>(next.values, next.values + next.count), state);
}

}  // namespace stream
