// ==========================================================================
// 文件：energy_kernels.h
// 功能：原 C++ 能量平衡类型（energy.h：EnergySurface、Forcing、ShortwaveAbsorption、EnergyState）与单源核 pixel_energy.h
//   （stream::pxd::Pxe*）之间的换算（2026-12-11，像元 EB 的 GPU 版本）。对照程序与 GPU 执行器共用。
// 约定：float 参数（Vcmax、Ball–Berry 斜率等）按原值换成 double（与 energy.cpp 里的隐式提升相同）。
// ==========================================================================
#pragma once

#include "energy.h"
#include "cone_energy.h"
#include "urban_energy.h"
#include "../shared/imaging/physics/pixel_kernels.h"
#include "../shared/imaging/physics/structured_canopy.h"
#include "../shared/physics/energyphysics.h"

#include <algorithm>
#include <stdexcept>

namespace stream {

// 将引擎地表参数投影到单源核结构，保留方法开关与土壤边界条件。
template <class P = pxd::PxeSurface>
inline P pixelEnergySurface(const EnergySurface& s, int longwaveMode)
{
    P p{};
    p.lai = s.lai;
    p.height = s.height;
    p.leafWidth = s.leafWidth;
    p.leafEmissivity = s.leafEmissivity;
    p.soilMoisture = s.soilMoisture;
    p.moistureResistance = s.ground.moistureResistance;
    p.fixedResistance = s.ground.fixedResistance;
    p.saturatedMoisture = s.ground.saturatedMoisture;
    p.soilEmissivity = s.ground.emissivity;
    p.conductivity = s.ground.conductivity;
    p.volumetricCapacity = s.ground.volumetricCapacity;
    p.heatRoughnessKb = s.ground.heatRoughnessKb;
    p.groundRoughness = s.ground.roughness;
    p.boundaryKb = s.ground.boundaryKb;
    p.canopyUnstable = s.ground.canopyUnstable;
    p.canopyStable = s.ground.canopyStable;
    p.heatRoughnessScheme = s.ground.heatRoughnessScheme;
    p.fixedBottom = s.ground.fixedBottom;
    p.bottomTemperature = s.ground.bottomTemperature;
    p.pathway = s.leaf.pathway;
    p.vcmax = s.leaf.vcmax;
    p.ballBerrySlope = s.leaf.ballBerrySlope;
    p.respiration = s.leaf.respiration;
    p.stress = s.leaf.stress;
    p.moistureStress = s.leaf.moistureStress;
    p.stressWilting = s.leaf.stressWiltingWetness;
    p.stressCritical = s.leaf.stressCriticalWetness;
    p.stressG0 = s.leaf.stressG0;
    p.cb6f = s.leaf.cb6f;
    p.cb6fRatio = s.leaf.cb6fRatio;
    p.temperatureCorrection = s.leaf.temperatureCorrection;
    for (int k = 0; k < 5; ++k) p.leafTemperature[k] = s.leaf.temperature[k];
    p.cd = s.aero.cd;
    p.cd1 = s.aero.cd1;
    p.cr = s.aero.cr;
    p.psicor = s.aero.psicor;
    p.cssoil = s.aero.cssoil;
    p.soilBoundary = s.aero.soilBoundary;
    p.minWindSpeed = s.aero.minWindSpeed;
    p.maxResistance = s.aero.maxResistance;
    p.referenceHeight = s.referenceHeight;
    p.co2 = s.co2;
    p.o2 = s.o2;
    p.stomatalG0 = s.stomatalG0;
    p.soilHeatMethod = s.soilHeatMethod == SoilHeatMethod::Direct ? 0 : s.soilHeatMethod == SoilHeatMethod::Surface ? 1 : 2;
    p.robustTemperature = s.robustTemperature;
    p.soilHeatFraction = s.soilHeatFraction;
    p.maxIterations = s.maxIterations;
    p.temperatureCap = s.temperatureCap;
    p.stabilityCorrection = s.stabilityCorrection;
    p.canopyNetwork = s.canopyNetwork == stream::unified::CanopyResistanceNetwork::scope ? 1 : 0;
    p.longwaveMode = longwaveMode;
    return p;
}

// 按气温、水汽压、气压、风速、短波和长波的顺序构造强迫记录。
template <class P = pxd::PxeForcing>
inline P pixelEnergyForcing(const Forcing& f) { return P{f.ta, f.ea, f.p, f.wind, f.shortwave, f.longwave}; }

// 只传递能量迭代所需的组分吸收量、光合辐射和受光份额。
inline pxd::PxeShortwave pixelEnergyShortwave(const ShortwaveAbsorption& s)
{
    pxd::PxeShortwave p{};
    p.soilDirect = s.soilDirect;
    p.soilDiffuseSun = s.soilDiffuseSun;
    p.soilDiffuseShade = s.soilDiffuseShade;
    p.leafDirect = s.leafDirect;
    p.leafDiffuseSun = s.leafDiffuseSun;
    p.leafDiffuseShade = s.leafDiffuseShade;
    p.parSun = s.parLeafDirect + s.parLeafDiffuseSun;  // energyInputs 的同一取法
    p.parShade = s.parLeafDiffuseShade;
    p.soilSunlitFraction = s.soilSunlitFraction;
    p.laiSunlit = s.laiSunlit;
    return p;
}

// 间隔表（Surface 方法：场景共用，见 pixeleb.cpp PixelMarchState）。超过 PXE_HISTORY（C++ 512）时抛出；GPU 打包另按 kGpuHistory 检查。
template <class P = pxd::PxeIntervals>
inline P pixelEnergyIntervals(const std::vector<double>& values)
{
    P p{};
    if (values.size() > PXE_HISTORY) throw std::runtime_error("soil heat history longer than the solver state");
    p.count = static_cast<int>(values.size());
    for (std::size_t k = 0; k < values.size(); ++k) p.values[k] = values[k];
    return p;
}

// 校验历史与剖面容量，再把动态数组复制到单源核的定长土壤状态。
template <class P = pxd::PxeSoil>
inline P pixelEnergySoil(const SoilThermalState& s)
{
    P p{};
    if (s.history.size() > PXE_HISTORY || s.profile.size() > PXE_COLUMN) throw std::runtime_error("soil state larger than the solver state");
    p.historyCount = static_cast<int>(s.history.size());
    for (std::size_t k = 0; k < s.history.size(); ++k) p.history[k] = s.history[k];
    p.profileCount = static_cast<int>(s.profile.size());
    for (std::size_t k = 0; k < s.profile.size(); ++k) p.profile[k] = s.profile[k];
    return p;
}

// 转换四组分温度、大气稳定度及土壤热状态，保留跨时次反馈。
template <class P = pxd::PxeState>
inline P pixelEnergyState(const EnergyState& s)
{
    P p{};
    p.soilSunlit = s.soilSunlit;
    p.soilShaded = s.soilShaded;
    p.leafSunlit = s.leafSunlit;
    p.leafShaded = s.leafShaded;
    p.inverseObukhov = s.inverseObukhov;
    p.sceneSensible = s.sceneSensible;
    p.sun = pixelEnergySoil<decltype(p.sun)>(s.soilSunState);
    p.shade = pixelEnergySoil<decltype(p.shade)>(s.soilShadeState);
    return p;
}

// 单源核状态 → 原状态（间隔表由调用方给出：Surface 方法的推进后间隔 = pxe_advanceIntervals）。
inline void pixelEnergyStateBack(const pxd::PxeState& p, const std::vector<double>& intervals, EnergyState& s)
{
    s.soilSunlit = p.soilSunlit;
    s.soilShaded = p.soilShaded;
    s.leafSunlit = p.leafSunlit;
    s.leafShaded = p.leafShaded;
    s.inverseObukhov = p.inverseObukhov;
    s.sceneSensible = p.sceneSensible;
    // 仅复制有效的历史和剖面区间，不把核内定长数组的尾部带回主机。
    const auto back = [&](const pxd::PxeSoil& soil, SoilThermalState& out) {
        out.history.assign(soil.history, soil.history + soil.historyCount);
        out.profile.assign(soil.profile, soil.profile + soil.profileCount);
        out.intervals = intervals;
        out.depthCached = false;
    };
    back(p.sun, s.soilSunState);
    back(p.shade, s.soilShadeState);
}

// 长波的 4×5 线性算子 A：吸收 = A · [L↓, σTss⁴, σTsh⁴, σTls⁴, σTlh⁴]（GPU 的 longwaveMode 1）。统计锥（coneLongwave）与
// 垄行 / 树冠（structuredLongwave）都是线性方程组，对这 5 个量线性：用 σ = 1、单位温度逐列求出（σ·1⁴ = 1，没有舍入）。
inline void coneLongwaveOperator(const ConeRadiation& radiation, double leafEmissivity, double soilEmissivity, double out[4][5])
{
    pxd::pxs_coneLongwaveOperator(radiation.table.data(), radiation.cone, radiation.structure, radiation.planeNodes, radiation.facetNodes,
                                  leafEmissivity, soilEmissivity, out);
}

// 分别激励天空和四个组分，构造结构冠层长波吸收的五列响应矩阵。
inline void structuredLongwaveOperator(const StructuredRadiation& radiation, double leafEmissivity, double soilEmissivity, double out[4][5])
{
    for (int column = 0; column < 5; ++column) {
        double t[4] = {0.0, 0.0, 0.0, 0.0};
        if (column > 0) t[column - 1] = 1.0;
        const auto a = structuredLongwave(radiation.nodes, radiation.layout, leafEmissivity, soilEmissivity, column == 0 ? 1.0 : 0.0, t[0], t[1],
                                          t[2], t[3], 1.0);
        for (int c = 0; c < 4; ++c) out[c][column] = a[c];
    }
}

// 阴影移动时，变化面积带走自身热历史。两侧按同一时钟推进，时间间隔无需混合。
inline void transferUrbanHistory(UrbanEnergyState& state, const std::array<double, 3>& sunlit)
{
    for (int pair = 0; pair < 3; ++pair) {
        const double previous = state.previousSunlit[pair];
        state.previousSunlit[pair] = sunlit[pair];
        if (previous < 0.0) continue;
        const auto move = facetphysics::sunlitStateTransfer(previous, sunlit[pair]);
        if (move.target < 0) continue;
        const int k = 2 * pair;
        facetphysics::applySunlitStateTransfer(move, state.temperatures[k], state.temperatures[k + 1]);
        const auto mix = [&](auto& sun, auto& shade) {
            if (sun.size() != shade.size()) throw std::logic_error("urban thermal histories are out of sync");
            for (size_t i = 0; i < sun.size(); ++i) facetphysics::applySunlitStateTransfer(move, sun[i], shade[i]);
        };
        if (pair < 2) mix(state.envelope[k], state.envelope[k + 1]);
        else {
            mix(state.streetSun.history, state.streetShade.history);
            mix(state.streetSun.profile, state.streetShade.profile);
            state.streetSun.depthCached = state.streetShade.depthCached = false;
        }
    }
}

// ---- 城市能量平衡（2026-12-12）：一个时次的 CPU 准备与热状态提交（迭代在单源核 pxe_solveUrbanNode）。
// 与 solveUrbanEnergyNode 的差别只在舍入：长波按 8×7 线性算子（urbanLongwave 对 [L↓, σT⁴] 线性，按单位输入逐列求出）、
// 围护结构 / 街道热通量按 G = A + B·T（隐式差分与卷积对表面温度线性，取 T = 0、1 两点）。
// linearize = false：不求线性形式（CPU 正向经 cpuLongwave / cpuGround 钩子逐次直接求，见 urban_energy.cpp）。
inline pxd::PxeUrbanNode packUrbanNode(const UrbanEnergySetup& setup, const EnergySurface& surface, const Forcing& forcing,
                                       const UrbanShortwave& sw, double sza, double saa, bool lit, double dt, UrbanEnergyState& state,
                                       bool linearize = true)
{
    pxd::PxeUrbanNode u{};
    u.forcing = pixelEnergyForcing(forcing);
    u.density = moistAirDensity(forcing);
    for (int k = 0; k < 8; ++k) u.absorbed[k] = sw.direct[k] + sw.diffuse[k];
    u.parSun = sw.parDirect + sw.parSun;
    u.parShade = sw.parShade;
    const UrbanGeometry g = urbanGeometry(setup, sza, saa, lit);
    const double roofSun = g.lit ? 1.0 : 0.0, wallSun = g.wallSunlitFraction, buildingSun = g.buildingSun;
    const double ps = sw.soilSunlitFraction * buildingSun;
    // 必须先转移，再为 GPU 线性化通量、为 CPU 提取迭代初值。相同面积重复准备不会再次转移。
    transferUrbanHistory(state, {roofSun, wallSun, ps});
    for (int column = 0; column < (linearize ? 7 : 0); ++column) {
        std::array<double, 8> unit{};
        if (column > 0) unit[column + 1] = 1.0;
        const auto a = urbanLongwave(setup, column == 0 ? 1.0 : 0.0, unit, sza, saa, lit, 1.0);
        for (int k = 0; k < 8; ++k) u.longwave[k][column] = a[k];
    }
    const double conductivity[4] = {setup.roofConductivity, setup.roofConductivity, setup.wallConductivity, setup.wallConductivity};
    const double capacity[4] = {setup.roofCapacity, setup.roofCapacity, setup.wallCapacity, setup.wallCapacity};
    const double thickness[4] = {setup.roofThickness, setup.roofThickness, setup.wallThickness, setup.wallThickness};
    for (int k = 0; k < 4; ++k) {
        // 在同一围护结构剖面上试算不同表温的通量，不推进热历史。
        const auto flux = [&](double t) {
            return envelopeFlux(t, state.envelope[k], dt, conductivity[k], capacity[k], thickness[k], setup.indoorTemperature,
                                setup.envelopeLayers, nullptr, setup.indoorHeatTransferCoefficient);
        };
        if (linearize) {
            u.groundA[k] = flux(0.0);
            u.groundB[k] = flux(1.0) - u.groundA[k];
        }
        u.groundSlope[k] = conductivity[k] / (std::max(thickness[k], 1.0e-3) / std::max(setup.envelopeLayers, 1));
    }
    const ThermalMaterial street = surface.ground.material();
    for (int k = 4; k < 6; ++k) {
        const SoilThermalState& history = k == 4 ? state.streetSun : state.streetShade;
        // 固定进入时的街道热状态，按选定的表温或土柱方法取通量样本。
        const auto flux = [&](double t) {
            return surface.soilHeatMethod == SoilHeatMethod::Surface ? surfaceHeatFlux(t, history, dt, street.inertia())
                                                                     : depthHeatFlux(t, history, dt, street);
        };
        if (surface.soilHeatMethod == SoilHeatMethod::Direct || !linearize) {
            u.groundA[k] = u.groundB[k] = 0.0;
        } else {
            u.groundA[k] = flux(0.0);
            u.groundB[k] = flux(1.0) - u.groundA[k];
        }
        u.groundSlope[k] = surface.soilHeatMethod == SoilHeatMethod::Surface ? 2.0 * street.inertia() / std::sqrt(kPi * std::max(dt, 1.0))
                         : surface.soilHeatMethod == SoilHeatMethod::Depth ? street.conductivity / 0.01 + street.volumetricCapacity * 0.005 / std::max(dt, 1.0)
                                                                           : 0.0;
    }
    const double lai = std::max(setup.canopy.lai, 0.0);
    const bool leaves = setup.canopy.present();
    const double wallArea = setup.building.density * 2.0 * setup.building.height * (setup.building.length + setup.building.width);
    const double leafSunShare = lai > 0.0 ? sw.laiSunlit / lai : 0.0, leafShadeShare = lai > 0.0 ? (lai - sw.laiSunlit) / lai : 0.0;
    const double weights[8] = {g.roof * roofSun, g.roof * (1.0 - roofSun), wallArea * wallSun, wallArea * (1.0 - wallSun),
                               g.ground * ps, g.ground * (1.0 - ps), leaves ? g.ground * leafSunShare * buildingSun : 0.0,
                               leaves ? g.ground * (leafShadeShare + leafSunShare * (1.0 - buildingSun)) : 0.0};
    const double emissivity[8] = {setup.roofEmissivity, setup.roofEmissivity, setup.wallEmissivity, setup.wallEmissivity,
                                  setup.streetEmissivity, setup.streetEmissivity, setup.leafEmissivity, setup.leafEmissivity};
    for (int k = 0; k < 8; ++k) { u.weights[k] = weights[k]; u.emissivity[k] = emissivity[k]; }
    // 不随 1/L 变的城市粗糙度（urbanResistances 同式：中性、阵风 0 时取出 d、z0）。
    const UrbanResistances neutral = urbanResistances(setup, surface.referenceHeight, surface.height, surface.leafWidth,
                                                      surface.aero.minWindSpeed, surface.aero.maxResistance, forcing.wind, forcing.ta,
                                                      u.density, 0.0, 0.0, forcing.p);
    u.hc = std::max(setup.building.height, 0.1);
    u.width = std::max(setup.building.width, 0.1);
    u.z = std::max(surface.referenceHeight, std::max(u.hc, surface.height) + 0.1);
    u.displacement = neutral.displacement;
    u.roughness = neutral.roughness;
    u.heatRoughnessKb = setup.heatRoughnessKb;
    u.lai = setup.canopy.lai;
    u.leafWidth = surface.leafWidth;
    u.minWind = surface.aero.minWindSpeed;
    u.maxResistance = surface.aero.maxResistance;
    u.soilHeatFraction = surface.soilHeatFraction;
    u.leaves = leaves;
    u.neutral = !surface.stabilityCorrection;
    u.streetDirect = surface.soilHeatMethod == SoilHeatMethod::Direct;
    u.maxIterations = std::max(surface.maxIterations, 1) * 2;
    return u;
}

// 提取城市八组分温度、稳定度与场景显热，供节点迭代使用。
inline pxd::PxeUrbanState pixelUrbanState(const UrbanEnergyState& s)
{
    pxd::PxeUrbanState p{};
    for (int k = 0; k < 8; ++k) p.t[k] = s.temperatures[k];
    p.inverseObukhov = s.inverseObukhov;
    p.sceneSensible = s.sceneSensible;
    return p;
}

// 本时次的结果提交到原状态：温度、1/L、阵风显热，围护结构剖面与街道热历史推进（solveUrbanEnergyNode 末尾同式）。
inline void commitUrbanState(const UrbanEnergySetup& setup, const EnergySurface& surface, double dt, const pxd::PxeUrbanState& p,
                             UrbanEnergyState& state)
{
    for (int k = 0; k < 8; ++k) state.temperatures[k] = p.t[k];
    state.inverseObukhov = p.inverseObukhov;
    state.sceneSensible = p.sceneSensible;
    const double conductivity[4] = {setup.roofConductivity, setup.roofConductivity, setup.wallConductivity, setup.wallConductivity};
    const double capacity[4] = {setup.roofCapacity, setup.roofCapacity, setup.wallCapacity, setup.wallCapacity};
    const double thickness[4] = {setup.roofThickness, setup.roofThickness, setup.wallThickness, setup.wallThickness};
    for (int k = 0; k < 4; ++k) {
        std::vector<double> next;
        envelopeFlux(p.t[k], state.envelope[k], dt, conductivity[k], capacity[k], thickness[k], setup.indoorTemperature, setup.envelopeLayers,
                     &next, setup.indoorHeatTransferCoefficient);
        state.envelope[k] = next;
    }
    const ThermalMaterial street = surface.ground.material();
    advanceThermalState(p.t[4], state.streetSun, dt, street, surface.soilHeatMethod == SoilHeatMethod::Depth);
    advanceThermalState(p.t[5], state.streetShade, dt, street, surface.soilHeatMethod == SoilHeatMethod::Depth);
}

// 将城市核的能量收支与迭代结果映射回引擎诊断结构。
inline UrbanEnergyResult pixelUrbanResult(const pxd::PxeUrbanResult& r, const pxd::PxeUrbanNode& u)
{
    UrbanEnergyResult e;
    e.meltFlux = r.meltFlux;
    e.netRadiation = r.netRadiation;
    e.sensible = r.sensible;
    e.latent = r.latent;
    e.ground = r.ground;
    e.residual = r.residual;
    e.ustar = r.ustar;
    e.obukhovLength = r.obukhovLength;
    e.displacement = u.displacement;
    e.roughness = u.roughness;
    e.airDensity = r.airDensity;
    e.gustResidual = r.gustResidual;
    e.stabilityResidual = r.stabilityResidual;
    e.iterations = r.iterations;
    e.converged = r.converged;
    e.valid = r.valid;
    return e;
}

// ---- 统计锥（2026-12-12）：锥形表（与太阳无关的面元群面积、坡度、坡向、天空视角、交换因子；布局见 pixel_shortwave.h PXS_SHAPE_*）。
inline std::vector<double> packConeShapeTable(const ConeShape& shape) { return coneShapeTable(shape); }

// 传递分组数及直射、漫射总量；各组光谱由独立数组提供。
inline pxd::PxsSun pixelSolarBins(const SolarBins& bins)
{
    return pxd::PxsSun{static_cast<int>(bins.size()), bins.directTotal, bins.diffuseTotal};
}

// 结构化节点 → GPU 节点表记录（34 个数：count、states、split、openFraction、capacity 3、escape 3、arrive 4×6；
// 布局与 pixel_energy_prep.comp loadNodes 一致；短波只用到这些字段）。
constexpr int kPrepNodeFloats = 34;
// 按短波前置核的固定偏移写入冠层节点数量、几何与交换参数。
inline void packCanopyNodes(const CanopyNodes& n, float* o)
{
    o[0] = static_cast<float>(n.count);
    o[1] = static_cast<float>(n.states);
    o[2] = n.split ? 1.0f : 0.0f;
    o[3] = static_cast<float>(n.openFraction);
    for (int i = 0; i < 3; ++i) {
        o[4 + i] = static_cast<float>(n.capacity[i]);
        o[7 + i] = static_cast<float>(n.escape[i]);
    }
    for (int s = 0; s < 4; ++s)
        for (int a = 0; a < 6; ++a) o[10 + s * 6 + a] = static_cast<float>(n.arrive[s][a]);
}

// 将单源核的通量与收敛信息转换为场景输出使用的能量诊断。
inline EnergyDiagnostics pixelEnergyDiagnostics(const pxd::PxeDiagnostics& d)
{
    EnergyDiagnostics e;
    e.netRadiation = d.netRadiation;
    e.sensible = d.sensible;
    e.latent = d.latent;
    e.ground = d.ground;
    e.residual = d.residual;
    e.stabilityResidual = d.stabilityResidual;
    e.gustResidual = d.gustResidual;
    e.soilSunlitFraction = d.soilSunlitFraction;
    e.laiSunlit = d.laiSunlit;
    e.airDensity = d.airDensity;
    e.ustar = d.ustar;
    e.displacement = d.displacement;
    e.roughness = d.roughness;
    e.canopyWeight = d.canopyWeight;
    e.obukhovLength = d.obukhovLength;
    e.meltFlux = d.meltFlux;
    e.gpp = d.gpp;
    e.npp = d.npp;
    e.etMmH = d.etMmH;
    e.transpirationMmH = d.transpirationMmH;
    e.soilEvaporationMmH = d.soilEvaporationMmH;
    e.iterations = d.iterations;
    e.stabilityIterations = d.iterations;
    e.meltLimited = d.meltLimited;
    e.valid = d.valid;
    e.converged = d.converged;
    e.stabilityConverged = d.stabilityConverged;
    e.stabilityLimited = d.stabilityLimited;
    e.fallbackUsed = d.fallbackUsed;
    e.jointUsed = d.jointUsed;
    return e;
}

}  // namespace stream
