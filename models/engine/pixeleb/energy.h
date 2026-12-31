// ==========================================================================
// 文件：energy.h
// 功能：STREAM EB 四组分能量平衡的数据结构与接口声明（实现见 energy.cpp）
// 主要内容：
//   1. 参数结构：Photosynthesis（光合/气孔）、Aerodynamics（阻抗网络参数）、Ground（土壤）、
//      EnergySurface（单像元地表与求解设置）
//   2. 输入/状态/输出：Forcing（气象强迫）、EnergyState（组分温度与热历史）、EnergyDiagnostics
//   3. solveEnergyNode：单节点求解；energyInputs / energyResiduals：同化用的可微残差接口
//   4. johansenSoilThermal、saturationVapourPressure：土壤热物性与饱和水汽压
// 约定：温度 K；通量 W m-2；气压/水汽压 hPa；风速 m s-1；Vcmax µmol m-2 s-1（25 °C）；
//       四组分 = 光照土壤、阴影土壤、光照叶片、阴影叶片；残差 R = Rn - H - LE (- G)
// ==========================================================================

#pragma once
#include "heat_conduction.h"
#include "shortwave.h"
#include "../shared/physics/unified_exchange.h"  // 2026-12-09 方法选项：stream::unified 枚举

#include <array>
#include <limits>

namespace stream {

struct StructuredRadiation;  // shared/imaging/physics/structured_canopy.h

// 2026-12-06（TiRT 移植 T3b）：正向求解的长波吸收由调用方提供（统计锥复合地形：面元群之间的互易交换，
// pixeleb/cone_energy.h）。返回每单位组分面积的 [光照土壤, 阴影土壤, 光照叶片, 阴影叶片] 长波吸收。
// 用虚接口，energy.cpp 不依赖具体实现（同化的 Ad 路径不使用）。
struct SurfaceLongwave {
    // 允许通过长波接口指针销毁具体的辐射算子。
    virtual ~SurfaceLongwave() = default;
    virtual std::array<double, 4> absorbed(double leafEmissivity, double soilEmissivity, double sky, double tss, double tsh,
                                           double tls, double tlh) const = 0;
    // 吸收 = A · [max(L↓, 0), σTss⁴, σTsh⁴, σTls⁴, σTlh⁴] 的 4×5 矩阵 A（absorbed 按它计算；单源核的 longwaveMode 1 直接用它）。
    virtual void linearOperator(double leafEmissivity, double soilEmissivity, double out[4][5]) const = 0;
};

// Farquhar photosynthesis with Ball-Berry stomatal closure (TiRT base/biochemical.py).
struct Photosynthesis {
    int pathway = 3;               // 3 = C3, 4 = C4, 0 = no photosynthesis
    float vcmax = 60.0f;           // umol m-2 s-1 at 25 C (2026-12-08 参数统一：回退值 50 → 60，与 FacetEB/VoxelEB/Python 相同)
    float ballBerrySlope = 8.0f;   // 2026-12-08 参数统一：9 → 8
    float respiration = 0.015f;    // dark respiration / Vcmax25
    float stress = 1.0f;
    // 2026-12-03: leaf water stress beta(theta) on top of the class `stress` (soil grounds, energy.leafWaterStress).
    bool moistureStress = false;
    float stressWiltingWetness = 0.2f, stressCriticalWetness = 0.6f;
    // 2026-12-20（方法选项 #15 leafStressTarget）：true = vcmaxG0（推荐，β 同时乘 Vcmax 与 g0），false = vcmax（原做法）。
    bool stressG0 = true;
    bool cb6f = false;             // photosynthesisModel = cb6f
    float cb6fRatio = 3.5f;        // Vqmax25 / Vcmax25
    bool temperatureCorrection = true;  // FIX(2026-11-21 B3): TiRT default tcor = 1 (was false)
    float temperature[5] = {0.2f, 0.3f, 288.0f, 313.0f, 328.0f};  // 2026-12-08 参数统一：281/308 → 288/313
};

// 空气动力学阻抗：cd 控制冠层项 n，cd1 参与位移高度计算，cr、cssoil 和 psicor 参与粗糙度计算。
//       boundaryKb 非正时采用土壤边界层阻抗 soilBoundary（s m-1），公式见 pixel_energy.h；
//       minWindSpeed、maxResistance 为风速下限与各分段阻抗上限。
struct Aerodynamics {
    double cd = 0.2, cd1 = 20.6, cr = 0.35, psicor = 0.2, cssoil = 0.01, soilBoundary = 10.0;
    double minWindSpeed = 0.05;
    double maxResistance = 400.0;
    // 2026-12-08 公式统一（规范 §4）：原来这里有一个未被使用的 heatRoughnessKb 副本，已删除；kB⁻¹ 见 Ground。
};

// kB⁻¹ 方案（与 shared/physics/unified_exchange.h 的 kKbYang2008 / kKbKanda2007 / kKbBrutsaertSmooth 相同编号）。
constexpr int kHeatRoughnessYang = 0;       // 自然土壤 / 裸地 / 冰雪：Yang et al. 2008
constexpr int kHeatRoughnessKanda = 1;      // 不透水面 / 屋面 / 路面 / 城市：Kanda et al. 2007
constexpr int kHeatRoughnessBrutsaert = 2;  // 水面：Brutsaert 光滑面

// 土壤热通量方法：Direct = G 取净辐射的固定比例；Surface = 7 h 表面温度历史卷积；
// Depth = 3 m 土柱（2026-12-08 公式统一，规范 §17：顶层 1 cm、×1.3 加厚、零通量下边界；见 heat_conduction.h）。
enum class SoilHeatMethod { Direct, Surface, Depth };

// Hard limits of the component temperatures in the energy-balance solve, K (FIX 2026-11-24 M2: lower limit 240 -> 175).
constexpr double kComponentTemperatureMin = 175.0;
constexpr double kComponentTemperatureMax = 380.0;

// 结构：土壤/地面参数。moistureResistance 为 true 时表面阻抗随含水量变化（Sellers 型），
//       否则取 fixedResistance；emissivity 为干端宽带发射率；conductivity、volumetricCapacity
//       为土壤热参数。
struct Ground {
    bool moistureResistance = false;
    double fixedResistance = 200.0;   // s m-1, TIRTEB template soil_rss
    double saturatedMoisture = 0.45;
    double emissivity = 0.955;
    double conductivity = 1.55;
    double volumetricCapacity = 1.298e6;
    // kB^-1 = ln(z0/z0h) of this class (2026-12-08: formula by default, see heatRoughnessKb below).
    // FIX(2026-11-21 B4): documentation only. Like TiRT aerodynamic.py (_bulk_resistance, used only by
    // the bare-soil and urban bulk paths), kB^-1 enters only the bare-soil bulk resistance: fully for LAI = 0 and with
    // weight 1 - smoothstep(LAI / 0.5) for 0 < LAI < 0.5. For LAI >= 0.5 it has no effect: the canopy network
    // (rai + rar + rac, leaf boundary layer 70/LAI sqrt(w/u), soil path soilProfile + rbs) carries the excess heat
    // resistance.
    // 2026-12-08 公式统一（规范 §4）：kB⁻¹ 不再取地类表常数，而由公式按地面类型计算（自然土壤 / 冰雪 Yang 2008，
    // 不透水面 Kanda 2007，水面 Brutsaert 光滑面），见 unified_exchange.h heatRoughnessKb。heatRoughnessKb > 0 是显式覆盖
    // （用户 classTable 写了 ground.heatRoughnessKb，或运行配置 energy.heatRoughnessKb > 0）；内置 classes.json 不再写它，缺省 0 = 公式。
    double heatRoughnessKb = 0.0;
    double roughness = 0.01;             // 地面动量粗糙度 (m)，也用于冠层内廓线的下界
    double soilBoundaryResistance = 0.0; // s/m；0 继承全表，非零覆盖该类的 rbs
    double boundaryKb = 0.0;             // > 0：冠层下 rbs = kB⁻¹ / (κ u*)，不同于裸地 heatRoughnessKb
    double canopyUnstable = 0.0, canopyStable = 0.0; // 整段地面到冠层空气的阻抗 (s/m)，成对给出
    int heatRoughnessScheme = kHeatRoughnessYang;  // 由 classes.cpp 按 ground.surface 设置
    // 2026-12-09 方法选项（决定 #2）：heatRoughnessMethod = constant 的地类常数 kB⁻¹（classes.json ground.heatRoughnessKbConstant，
    // 恢复 c9dd762 的地类表：裸土 / 城市 5、稀疏灌丛 / 稀树草原 3、农田镶嵌 2.5、短植被 / 冰雪 / 水体 2、森林 1.5；缺省 ln 10）。
    // formula 时不用。实际进入阻抗的覆盖值由 pixeleb.cpp buildSurface 按方法写到 heatRoughnessKb。
    double heatRoughnessKbConstant = 2.302585092994046;  // = stream::unified::kKbConstantDefault
    // 2026-12-09 方法选项（决定 #7）：深层土柱下边界（见 ThermalMaterial）；由 pixeleb.cpp 按 soilBottomBoundary 设置。
    bool fixedBottom = false;
    double bottomTemperature = std::numeric_limits<double>::quiet_NaN();
    // 提取土壤热物性及底边界设置，供温度剖面和地表热通量求解共用。
    ThermalMaterial material() const { return ThermalMaterial{conductivity, volumetricCapacity, fixedBottom, bottomTemperature}; }
};

// 结构：单像元能量平衡所需的全部地表参数与求解设置（LAI、冠层高、叶片发射率、土壤水分、
//       光合、气动、参考高度、CO2/O2、短波直散分配、迭代上限、冰雪温度上限等）。
struct EnergySurface {
    double lai = 0, height = 1, leafWidth = 0.05, hotspot = 0.2;
    double leafEmissivity = 0.975;  // 2026-12-08 参数统一：调用方用地类 1 − reflTir − transTir
    double soilMoisture = 0.25;
    Ground ground;
    Photosynthesis leaf;
    Aerodynamics aero;
    double referenceHeight = 15.0;  // z, m
    double co2 = 380.0, o2 = 209.0;
    double stomatalG0 = 0.01;       // mol m-2 s-1
    double diffuseFraction = 0.2;   // requested; -1 = Erbs
    bool enforceSolarLimit = true;
    int dayOfYear = 0;
    SoilHeatMethod soilHeatMethod = SoilHeatMethod::Surface;
    bool robustTemperature = true;
    double soilHeatFraction = 0.35;  // 2026-11-28 stream-engine / STREAM 统一：0.25 → 0.35（SCOPE 的 G = 0.35 Rn；stream-engine 两个引擎一直用 0.35）
    int maxIterations = 50;  // temperatures and 1/L share it (the former maxStabilityIterations field was removed 2026-12-06)
    // Only ground temperatures are capped at the melting point. Leaves above snow remain unconstrained.
    // Energy that would warm a component above it is not stored: it is reported as a melt flux and the component balance
    // closes with Rn - H - LE - G - melt = 0 (0 = no limit, the previous behaviour).
    double temperatureCap = 0.0;
    // 2026-12-06（TiRT 移植 T2）：垄行 / 离散树冠。非空时正向求解（double）的长波交换按 row3 / crown2 节点
    // （structured_canopy.h 的 structuredLongwave），短波吸收由调用方用 absorbShortwaveStructured 给出；
    // 为空（缺省）时按均质冠层 hom3，结果与以前逐位相同。同化的 Ad 求导始终按均质冠层。
    const StructuredRadiation* structured = nullptr;
    // 联合求解后备（TiRT energy_solver.solve_coupled，T6）没有开关：只对标量迭代与 1/L 括号法都没闭合的节点启用，
    // 已闭合节点不受影响（与 TiRT pipeline 相同）。2026-12-06 按单一参考原则去掉了原来的 jointSolver 0 / 1 / 2 选项。
    // 2026-12-06（TiRT 移植 T3b）：统计锥复合地形。longwave 非空时正向求解的长波吸收取它（无叶也用）；
    // soilArea 为每单位水平面积的土壤表面积（平地背景 + 锥面，>= 1），场景 Rn / H / LE / G 与阵风显热的土壤项乘它
    // （TiRT scene_fluxes 的地形权重）。缺省 nullptr / 1.0 时结果与以前逐位相同。
    const SurfaceLongwave* longwave = nullptr;
    double soilArea = 1.0;
    // 2026-12-09 方法选项（决定 #1）：stabilityCorrection = false 时中性（ψ = 0）：1/L 固定为 0，不做 1/L 迭代与括号法回退。
    bool stabilityCorrection = true;
    // 2026-12-09 方法选项（决定 #6）：冠层阻抗网络 ground（推荐，地面面积串联）| scope（SCOPE (LAI+1) 放大，共用库）。
    stream::unified::CanopyResistanceNetwork canopyNetwork = stream::unified::CanopyResistanceNetwork::ground;
};

// 结构：气象强迫（标准量）：气温 ta（K）、水汽压 ea、气压 p（hPa）、风速、
//       水平面向下短波与向下长波（W m-2）。
struct Forcing {
    double ta = 288.15;  // K
    double ea = 10.0;    // hPa
    double p = 1013.0;   // hPa
    double wind = 2.0;   // m s-1
    double shortwave = 0.0, longwave = 300.0;
};

// 结构：求解状态，逐节点传递：四组分温度、1/L（m-1）、场景显热（用于对流阵风）、
//       光照/阴影土壤的热历史与土柱。
struct EnergyState {
    double soilSunlit = 293.15, soilShaded = 293.15, leafSunlit = 293.15, leafShaded = 293.15;
    double inverseObukhov = 0.0;
    double sceneSensible = 0.0;
    SoilThermalState soilSunState, soilShadeState;
};

// 结构：节点求解输出的诊断量：场景加权的 Rn、H、LE、G，最大组分残差，稳定度/阵风残差，
//       u*、位移高度、粗糙度、冠层权重、Obukhov 长度，融化热汇，迭代次数与各类收敛/限幅标志。
struct EnergyDiagnostics {
    double netRadiation = 0, sensible = 0, latent = 0, ground = 0;
    double residual = 0;            // max component EB residual, W m-2
    double stabilityResidual = 0;   // |1/L - target|, m-1
    double gustResidual = 0;
    double soilSunlitFraction = 0, laiSunlit = 0;
    double airDensity = 0, ustar = 0, displacement = 0, roughness = 0, canopyWeight = 0;
    double obukhovLength = 0;
    double meltFlux = 0;            // W m-2 scene-weighted melt heat sink of temperature-capped (snow / ice) components
    // 2026-12-16：生态碳水通量（与 VoxelEB 同口径）：GPP/NPP（叶片净同化近似，μmol CO2 m-2 s-1），ET/Ec/Es（mm h-1）。
    double gpp = 0, npp = 0;
    double etMmH = 0, transpirationMmH = 0, soilEvaporationMmH = 0;
    int iterations = 0;
    int stabilityIterations = 0;     // always equal to iterations: temperature and 1/L share one joint iteration (README); kept for the output layout
    bool meltLimited = false;       // at least one component sat on the temperature cap with a surplus of energy
    bool valid = false;  // a finite estimate is available for this node
    bool converged = false, stabilityConverged = false, stabilityLimited = false, fallbackUsed = false;
    bool jointUsed = false;  // T6: the joint LM fallback was applied (and its result kept) at this node
};

// 接口：单节点求解，原地更新 state 并返回诊断量；bracketFallback：maxIterations 内未闭合时启用 1/L 括号法回退
// （PixelEB 自 2026-12-08 起对所有时次传 true，原只对过境节点）。
EnergyDiagnostics solveEnergyNode(const EnergySurface& surface, const Forcing& forcing,
                                  const ShortwaveAbsorption& shortwave, double szaDeg, bool sunlit,
                                  double dtSeconds, EnergyState& state, bool bracketFallback = false);
// A11-1（2026-12-14）：起转时次输入无效时保持该时次（不求解；组分温度不变，土壤热记忆按当前土壤温度持平推进 dtSeconds）。
void holdEnergyNode(const EnergySurface& surface, double dtSeconds, EnergyState& state);
// bracketFallback: a node that has not closed after maxIterations continues with a bracketing / bisection search of 1/L
// (FIX 2026-11-24, see energy.cpp). Until 2026-12-08 only the overpass node used it; since then PixelEB enables it for every
// node, because low-wind spin-up nodes (u* ~ 0.03-0.05 m s-1, H ~ 0) otherwise cycle between the stable and neutral branches.

// Inputs of the four component balances at one node on any scalar type (double or Ad). The forward solve uses
// double; the assimilation evaluates the same balance with Ad to get dR/dT and dR/dx at the converged state
// (implicit differentiation: dT/dx = -(dR/dT)^-1 dR/dx).
template <class T>
struct EnergyInputsT {
    T soilSunlit{}, soilShaded{}, leafSunlit{}, leafShaded{};  // component temperatures, K
    T lai{}, soilMoisture{}, vcmax{}, soilEmissivity{}, soilInertia{};
    // absorbed shortwave per unit component area and PAR (ShortwaveAbsorption)
    T soilDirect{}, soilDiffuseSun{}, soilDiffuseShade{}, leafDirect{}, leafDiffuseSun{}, leafDiffuseShade{};
    T parSun{}, parShade{}, soilSunlitFraction{}, laiSunlit{};
};
EnergyInputsT<double> energyInputs(const EnergySurface& surface, const ShortwaveAbsorption& shortwave,
                                   const EnergyState& state);

// Component residuals Rn - H - LE (- G for soil) at a frozen stability / gust state and soil heat history.
template <class T>
std::array<T, 4> energyResiduals(const EnergySurface& surface, const EnergyInputsT<T>& inputs, const Forcing& forcing,
                                 double szaDeg, bool sunlit, double dtSeconds, const EnergyState& history,
                                 double inverseObukhov, double sceneSensible);

// Johansen soil conductivity / volumetric heat capacity from the water content (coarse soil).
template <class T>
void johansenSoilThermal(double saturatedMoisture, const T& moisture, T& conductivity, T& volumetricCapacity);

// Tetens saturation vapour pressure [hPa] at a temperature in Celsius.
double saturationVapourPressure(double celsius);

// 2026-12-06（TiRT 移植 T5）：城市能量平衡复用：叶片气孔阻抗（每单位叶面积，s m-1；Farquhar + Ball-Berry，
// 与四组分能量平衡相同）与湿空气密度（kg m-3）。
// 2026-12-08 公式统一（规范 §13）：Ball–Berry 用叶面湿度与叶面 CO2 自洽求解，需要叶片到参考空气的水汽阻抗
// leafAeroResistance（每单位叶面积，s m-1，= LAI × 地面面积制叶片阻抗）。
double leafStomatalResistance(const EnergySurface& surface, double leafTemperature, double par, const Forcing& forcing,
                              double soilMoisture, double leafAeroResistance);
double moistAirDensity(const Forcing& forcing);

}  // namespace stream
