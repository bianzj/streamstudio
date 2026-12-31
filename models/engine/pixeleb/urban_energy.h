// ==========================================================================
// 文件：urban_energy.h
// 功能：城市能量平衡（TiRT 移植 T5，2026-12-06）：屋顶、墙面、街道（各分光照 / 阴影）与街道植被叶片的
//       8 组分能量平衡单时次求解。
// 主要接口：
//   1. UrbanEnergySetup：一个像元的建筑、街道植被、材料与热学参数
//   2. urbanGeometry：建筑阴影下的街道受光份额、墙面直射分配（urban_energy.geometry）
//   3. urbanShortwave：逐光谱组的短波吸收（urban_energy.shortwave_inputs：街道 + 四面墙辐射度，街道边界用
//      街道植被的节点算子 hom3 / row3 / crown2）
//   4. urbanLongwave：长波吸收（urban_energy.longwave_inputs：植被 / 街道边界的发射与反射 + 墙面辐射度）
//   5. urbanResistances：城市空气动力学阻抗（2026-12-08 公式统一：Macdonald d/z0、DOE-2 屋面 / 墙面、路面对数律 + Kanda）
//   6. envelopeFlux：屋顶 / 墙面围护结构的隐式差分热传导（室内侧 Robin 边界 h_in = 7.69，2026-12-08 公式统一）
//   7. solveUrbanEnergyNode：温度、对流阵风与 1/L 的联合迭代（eb.rebalance_urban 的牛顿步、evapo.urban_evapotranspiration
//      的通量：城市表面 LE = 0，叶片按四组分能量平衡的气孔阻抗）
// 约定：8 组分按产品顺序（屋顶光照、屋顶阴影、墙面光照、墙面阴影、街道光照、街道阴影、叶片光照、叶片阴影）；
//       吸收短波 / 长波按每单位组分面积（叶片按叶面积）；通量 W m-2；温度 K；角度为度。
//       与 TiRT 对照的是辐射收支（tests/stream/data/tirt_parity_t5.txt）；阻抗与围护结构热通量 2026-12-08 公式统一后有意偏离 TiRT，
//       对照程序只报告差值。
// ==========================================================================

#pragma once
#include "energy.h"
#include "shortwave.h"
#include "../shared/imaging/physics/constants.h"
#include "../shared/imaging/physics/urban.h"
#include "../shared/physics/unified_exchange.h"

#include <array>
#include <vector>

namespace stream {

struct UrbanEnergySetup {
    UrbanBuilding building;
    UrbanCanopy canopy;  // street vegetation (lai = 0: bare street)
    // 2026-12-15：调用方（pixeleb.cpp）未手填时传入内置物理光谱 UrbanRoof / UrbanWall 的太阳加权宽带值；这里的数只是兜底缺省。
    double roofReflectance = 0.2, wallReflectance = 0.25, streetReflectance = 0.15;  // broadband shortwave
    double roofEmissivity = 0.95, wallEmissivity = 0.92, streetEmissivity = 0.955, leafEmissivity = 0.975;
    double roofConductivity = 1.5, roofCapacity = 1.0e6, roofThickness = 0.5;
    double wallConductivity = 1.5, wallCapacity = 1.0e6, wallThickness = 0.5;
    double indoorTemperature = unified::kIndoorTemperature;
    // 2026-12-08 公式统一（规范 §1.18）：墙体 / 屋顶室内 Robin 边界的综合换热系数 h_in（ISO 6946 Rsi = 0.13 → 7.69）。
    // 2026-12-09 方法选项（决定 #14）：名称统一为 indoorHeatTransferCoefficient（与 FacetEB 同名；旧 JSON 键 indoorConvection 为别名）。
    double indoorHeatTransferCoefficient = unified::kIndoorConvection;  // W m-2 K-1
    // 2026-12-09 方法选项（决定 #3）：城市 d、z0 的方法 macdonald（推荐，Macdonald 1998）| ruleOfThumb（Grimmond & Oke 1999）。
    stream::unified::UrbanRoughnessMethod urbanRoughnessMethod = stream::unified::UrbanRoughnessMethod::macdonald;
    // 2026-12-08 公式统一（规范 §4、§1.7）：路面 kB⁻¹ 按 Kanda 2007 公式；> 0 为显式覆盖（classTable ground.heatRoughnessKb
    // 或运行配置 energy.heatRoughnessKb）。屋面 / 墙面改用 DOE-2 换热系数，不再有 kB⁻¹ 与 rbs（原 boundaryResistance 已删除）。
    double heatRoughnessKb = 0.0;
    int envelopeLayers = 3;
    UrbanExchange exchange;  // urbanWallExchange(building, 0)
};

struct UrbanGeometry {
    double roof = 0, ground = 1, walls[4]{}, wallSum = 0;
    bool sun[4]{};            // illuminated facades
    double beam[4]{};         // horizontal beam fraction per unit wall area
    double buildingSun = 0;   // street fraction outside building shadow
    bool lit = false;
    double wallSunlitFraction = 0;
};
UrbanGeometry urbanGeometry(const UrbanEnergySetup& setup, double szaDeg, double saaDeg, bool lit);

// 短波吸收（每单位组分面积，W m-2）。beam / diffuse 为每个光谱组的水平直射 / 天空辐照（W m-2），
// photon 为该组的 μmol J-1 系数（非 PAR 组为 0）；leafRho / leafTau 为同一分组的叶片光谱。
struct UrbanShortwave {
    std::array<double, 8> direct{}, diffuse{};  // product order
    double parDirect = 0, parSun = 0, parShade = 0;  // leaf PAR (umol m-2 s-1 per leaf area)
    double soilSunlitFraction = 0, laiSunlit = 0;    // plane street-canopy flux weights (scene weights)
    double incoming = 0, escaped = 0;
};
UrbanShortwave urbanShortwave(const UrbanEnergySetup& setup, const std::vector<double>& beam, const std::vector<double>& diffuse,
                              const std::vector<double>& photon, const std::vector<float>& leafRho,
                              const std::vector<float>& leafTau, double szaDeg, double saaDeg, bool lit);

// 长波吸收（每单位组分面积，W m-2，产品顺序）。temperatures 为 8 组分温度（产品顺序）；sigma 缺省为引擎常数。
std::array<double, 8> urbanLongwave(const UrbanEnergySetup& setup, double sky, const std::array<double, 8>& temperatures,
                                    double szaDeg, double saaDeg, bool lit, double sigma = kStefanBoltzmann);

// 2026-12-08 公式统一（规范 §1.6、§1.7）：roof / wall 为 ΔT = 0 时的 DOE-2 参考阻抗（诊断用；求解按组分温度调用
// surfaceResistance）；street 为路面对数律 + Kanda kB⁻¹；leaf 为街道树叶片路径（地面面积制）；roofWind、canyonWind 为
// 屋顶高度风与 Masson 街谷风；displacement、roughness 为 Macdonald d、z0。
struct UrbanResistances {
    double roof = 0, wall = 0, street = 0, leaf = 0, ustar = 0.001, displacement = 0, roughness = 0.01, roofWind = 0, canyonWind = 0;
};
// referenceHeight：测风高度 z；canopyHeight：街道植被高（场景高度取它与楼高的较大者）；leafWidth：叶宽（m）；
// pressureHPa：气压（只用于 ν(T, p)）。
UrbanResistances urbanResistances(const UrbanEnergySetup& setup, double referenceHeight, double canopyHeight, double leafWidth,
                                  double minWind, double maxResistance, double wind, double airTemperature, double density,
                                  double inverseObukhov, double sceneSensible, double pressureHPa = 1013.25);

// 屋面 / 墙面的空气动力阻抗 ρcp/h_c（DOE-2，R_f = 1.52）：deltaT = T_surf − T_air，cosTilt 屋面 1、立面 0，wind 为面心高度
// 局地风，cap 为阻抗上限，exposure 为 unified_exchange.h 的 kExposure*。
double surfaceResistance(double deltaT, double cosTilt, double wind, double density, double cap, int exposure);

// 围护结构：隐式差分，profile 为上一时次的 layers + 1 个节点（最后一个是内表面温度，Robin 边界，2026-12-08 规范 §1.18）；
// 返回表面热通量（进入墙体为正），next 非空时写出本时次的剖面。
double envelopeFlux(double surfaceTemperature, const std::vector<double>& profile, double dtSeconds, double conductivity,
                    double capacity, double thickness, double indoor, int layers, std::vector<double>* next = nullptr,
                    double indoorHeatTransferCoefficient = 7.69);

// 一个像元的城市能量平衡状态（逐时次传递）。
struct UrbanEnergyState {
    std::array<double, 8> temperatures{};   // product order
    double inverseObukhov = 0.0, sceneSensible = 0.0;
    std::array<std::vector<double>, 4> envelope;  // roof sunlit, roof shaded, wall sunlit, wall shaded profiles
    SoilThermalState streetSun, streetShade;
    std::array<double, 3> previousSunlit{{-1, -1, -1}}; // roof, wall, street; negative before first node
};
// 2026-12-09 方法选项（决定 #7）：bottomTemperature 有限时街道土柱（depth）初始剖面线性过渡到 3 m 处的该温度。
void initializeUrbanState(UrbanEnergyState& state, const UrbanEnergySetup& setup, double initialTemperature,
                          SoilHeatMethod method, double bottomTemperature = std::numeric_limits<double>::quiet_NaN(),
                          double streetCap = 0.0);

struct UrbanEnergyResult {
    double meltFlux = 0.0;
    double netRadiation = 0, sensible = 0, latent = 0, ground = 0, residual = 0;
    double ustar = 0, obukhovLength = 0, displacement = 0, roughness = 0, airDensity = 0, gustResidual = 0;
    double stabilityResidual = 0;
    int iterations = 0;
    bool converged = false, valid = false;
};

// 单时次求解：shortwave 为本时次的短波吸收（不随温度变），longwaveDown 为下行长波；surface 提供叶片生理、
// 参考高度、阻抗上限、街道（土壤）热学参数与热通量方法。state 原地更新，热历史在返回前推进。
UrbanEnergyResult solveUrbanEnergyNode(const UrbanEnergySetup& setup, const EnergySurface& surface, const Forcing& forcing,
                                       const UrbanShortwave& shortwave, double szaDeg, double saaDeg, bool lit,
                                       double dtSeconds, UrbanEnergyState& state);

}  // namespace stream
