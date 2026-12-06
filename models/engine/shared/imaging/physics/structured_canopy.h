// ==========================================================================
// 文件：structured_canopy.h
// 功能：非均质冠层（垄行、离散树冠）的标准闭合：方向间隙率、四组分可见比例、
//       节点辐射度多次散射（垄行 row3：覆盖土壤 + 开阔土壤 + 冠层；树冠 crown2：土壤 + 冠层）、
//       热红外有效发射率权重与方向反射率。
// 主要接口：
//   1. CanopyStructure：冠层结构（均质 / 垄行 / 树冠）及其几何参数
//   2. rowGap / crownGap：方向间隙率
//   3. structuredFractions：四组分比例（光照土壤、阴影土壤、光照叶片、阴影叶片）
//   4. RowHemisphere：垄行覆盖/开阔土壤半球间隙随 LAI 的查找表（逐像元成像用，避免每个像元做 768 次求根）
//   5. CanopyNodes / structuredNodes：节点几何（容量、交换因子、到达矩阵）
//   6. structuredThermalScatter / structuredShortwaveMultiple：多次散射项
//   7. structuredThermalWeights / structuredReflectance：成像直接调用的两个量
// 来源：TiRT base/canopy_closure.py（standard 级别）、row_closure.py、crown_parametric.py、
//       node_radiosity.py、gap.py、hotspot.py；逐函数对照，参考值见 tests/stream/data/tirt_parity_t1.txt，
//       检查程序 tests/stream/tirt_parity_check.cpp。
// 约定：角度为度；方位角自北起顺时针（垄行走向同此约定，间隙率只取与走向的夹角）；
//       只有 double 版本（不可自动微分）：同化与反演仍按均质冠层处理。
//       均质冠层不走本文件，继续用 canopy.h / radiosity.h 的 hom3 实现。
// ==========================================================================

#pragma once
#include "canopy.h"
#include "constants.h"

#include <array>
#include <vector>

namespace stream {

enum class CanopyKind { Homogeneous, Row, Crown };
// 闭合级别只有 TiRT 的 standard（2026-12-06 按“每项能力只放一个参考实现”精简：upgrade 级别已去掉，
// 多级别对比在 TiRT 里做）。

// 冠层结构。垄行：行宽 rowWidth、行间空白 rowBlank、行高 rowHeight（m），走向 rowAzimuth（度）。
// 树冠：株密度 crownDensity（株 m-2）、椭球垂直半轴 crownVertical、水平半径 crownHorizontal、冠底高 crownBase（m）。
// Canopy structure of one class or pixel. Rows: turbid strips of width / gap / height along rowAzimuth.
// Crowns: Poisson-distributed turbid spheroids (density, vertical semiaxis, horizontal radius, crown base height).
struct CanopyStructure {
    CanopyKind kind = CanopyKind::Homogeneous;
    double rowWidth = 0.5, rowBlank = 0.5, rowHeight = 1.0, rowAzimuth = 0.0;
    double crownDensity = 0.02, crownVertical = 3.0, crownHorizontal = 3.0, crownBase = 3.0;

    bool structured() const { return kind != CanopyKind::Homogeneous; }
    // 参数是否可用于计算（否则调用方回退到均质冠层）。Usable parameters; otherwise the caller falls back to homogeneous.
    bool valid() const;
    // 垄行的开阔地面份额 = 行间 / 行距；树冠 = exp(-密度·π·水平半径²)。
    double openFraction() const;
};

// 垄行方向间隙率（gap.gap_probability_row_analytical）：relativeDeg 为方向方位与垄行走向之差。
double rowGap(double lai, double width, double blank, double height, double zenithDeg, double relativeDeg);
// 树冠方向间隙率（Poisson 椭球遮挡，crown_parametric 的可见土壤比例）。
double crownGap(double lai, double density, double vertical, double horizontal, double zenithDeg);

// 四组分比例（standard 闭合）。lai <= 0（或树冠密度 <= 0）时全部为光照土壤。
// 均质冠层也可经此计算（kind = Homogeneous：垄行的特例 (0.5, 0, 1)，与 canopy.cpp 一致）。
// Four-component fractions of the standard closure (canopy_closure.fractions, level = "standard").
FourFractions structuredFractions(const CanopyStructure& structure, double lai, double hotspot, double viewZenithDeg,
                                  double viewAzimuthDeg, double sunZenithDeg, double sunAzimuthDeg);

// 垄行覆盖土壤与开阔土壤的余弦加权半球间隙（node_radiosity._soil_gaps，32 × 24 个方向）。
// Cosine-weighted hemispherical gaps of the covered and open soil under rows.
void rowSoilGaps(double lai, double width, double blank, double height, double& covered, double& opened);

// 垄行半球间隙随 LAI 的查找表：LAI 0–20、步长 0.05，三次插值（权重与反射率同精确计算之差见对照程序的输出）。
// build() 较慢（约 400 次 rowSoilGaps），每个垄行结构建一次，之后各线程只读。
// Lookup table of rowSoilGaps over LAI; built once per row structure, read-only afterwards.
class RowHemisphere {
public:
    void build(const CanopyStructure& structure);
    bool ready() const { return !covered_.empty(); }
    void at(double lai, double& covered, double& opened) const;

private:
    std::vector<double> covered_, opened_;
};

// 节点几何：最多 3 个节点、4 个状态（各节点的上行状态 + 冠层节点的下行状态）。
// Node geometry of the row3 / crown2 schedules (node_radiosity.Nodes).
constexpr int kStructuredNodes = 3;
constexpr int kStructuredStates = 4;
struct CanopyNodes {
    int count = 0, states = 0;
    bool split = false;  // two soil nodes (covered + open)
    double openFraction = 1.0;
    double capacity[kStructuredNodes]{};
    double factors[kStructuredNodes][kStructuredNodes]{};
    double escape[kStructuredNodes]{};
    bool soil[kStructuredNodes]{};
    int down[kStructuredNodes]{};  // down-going state of a canopy node; -1 for soil
    double arrive[kStructuredStates][2 * kStructuredNodes]{};
    double radiance[kStructuredStates]{};
};

// 由结构与 LAI 构造节点；table 非空且已建好时垄行的半球间隙取查找表，否则逐次精确计算。
CanopyNodes structuredNodes(const CanopyStructure& structure, double lai, const RowHemisphere* table = nullptr);

// 热红外多次散射对四组分有效发射率的贡献（node_radiosity.thermal_scatter）。
std::array<double, 4> structuredThermalScatter(const CanopyStructure& structure, const CanopyNodes& nodes, double lai,
                                               double leafEmissivity, double soilEmissivity, double viewZenithDeg,
                                               double viewAzimuthDeg, double sunZenithDeg, double sunAzimuthDeg);

// 短波多次散射：直射的二阶及以上 + 天空漫射的全阶（node_radiosity.shortwave_multiple）。
double structuredShortwaveMultiple(const CanopyStructure& structure, const CanopyNodes& nodes, double lai,
                                   double leafReflectance, double leafTransmittance, double soilReflectance,
                                   double viewZenithDeg, double viewAzimuthDeg, double sunZenithDeg,
                                   double sunAzimuthDeg, double direct, double diffuse);

// 四组分有效发射率权重 = 比例 × 发射率 + 多次散射（canopy_closure.thermal_weights）。
// soilDirect 为一次项用的土壤方向发射率（如 Hapke 值），soilEmissivity 为多次散射用的土壤发射率。
std::array<double, 4> structuredThermalWeights(const CanopyStructure& structure, const CanopyNodes& nodes, double lai,
                                               double hotspot, double leafEmissivity, double soilEmissivity,
                                               double soilDirect, double viewZenithDeg, double viewAzimuthDeg,
                                               double sunZenithDeg, double sunAzimuthDeg);

// 冠层顶方向反射率（canopy_closure.reflectance）：一次散射 + 节点辐射度多次散射。
double structuredReflectance(const CanopyStructure& structure, const CanopyNodes& nodes, double lai, double hotspot,
                             double leafReflectance, double leafTransmittance, double soilReflectance,
                             double viewZenithDeg, double viewAzimuthDeg, double sunZenithDeg, double sunAzimuthDeg,
                             double diffuseFraction, bool sunlit);

// ---- T2（2026-12-06）：能量平衡的辐射收支（TiRT tirteb_radiation 的 row3 / crown2 版本） ----------------------
// Radiation budget of the energy balance on the row3 / crown2 nodes (tirteb_radiation._layout, absorbed, longwave).

// 节点布局：单位水平光束首先到达各节点的份额 beam、各节点的土壤面积 / 叶面积与光照面积；
// soilSunlit / laiSunlit 为能量平衡的场景权重（光照土壤份额、光照叶面积指数）。
// 太阳天顶角先限到 89.9°（与 TiRT 相同），光照叶面积的消光系数用 min(SZA, 85°)；sunlit 为假或 SZA >= 90° 时无光束。
struct StructuredLayout {
    double beam[kStructuredNodes]{};
    double soilArea[kStructuredNodes]{}, leafArea[kStructuredNodes]{}, sunlitArea[kStructuredNodes]{};
    double soilSunlit = 0.0, laiSunlit = 0.0, soilTotal = 0.0, leafTotal = 0.0;
};
StructuredLayout structuredLayout(const CanopyStructure& structure, const CanopyNodes& nodes, double lai,
                                  double sunZenithDeg, double sunAzimuthDeg, bool sunlit);

// 单位各向同性天空辐照的到达（按逃逸 × 容量分配到“从上方到达”通道，node_radiosity.sky_arrivals）。
void structuredSkyArrivals(const CanopyNodes& nodes, double arrivals[2 * kStructuredNodes]);

// 两组到达（如光束与天空）共用一个波段系统矩阵的全阶吸收（node_radiosity.absorbed）：
// first = 外部到达的直接吸收，total = 散射场的吸收（全阶 = first + total），单位为每单位地面。
void structuredAbsorbedPair(const CanopyNodes& nodes, double soilAlbedo, double leafRho, double leafTau,
                            const double arrivalsA[2 * kStructuredNodes], const double arrivalsB[2 * kStructuredNodes],
                            double firstA[kStructuredNodes], double totalA[kStructuredNodes],
                            double firstB[kStructuredNodes], double totalB[kStructuredNodes]);

// 各节点的吸收功率换成光照 / 阴影组分的单位面积平均（tirteb_radiation._means）；soil 选土壤节点或叶片节点。
void structuredComponentMeans(const CanopyNodes& nodes, const StructuredLayout& layout, const double perNode[kStructuredNodes],
                              bool soil, double& sunlitMean, double& shadedMean);

// 长波全阶吸收（tirteb_radiation.longwave）：各向同性下行长波 sky 与各节点在四组分温度下的发射，
// 返回每单位组分面积的吸收 [光照土壤, 阴影土壤, 光照叶片, 阴影叶片]，W m-2。
// sigma 缺省为引擎的 Stefan–Boltzmann 常数；与 TiRT 对照时传 TiRT 的 5.67e-8。
std::array<double, 4> structuredLongwave(const CanopyNodes& nodes, const StructuredLayout& layout, double leafEmissivity,
                                         double soilEmissivity, double sky, double soilSunlitTemperature,
                                         double soilShadedTemperature, double leafSunlitTemperature,
                                         double leafShadedTemperature, double sigma = kStefanBoltzmann);

// 能量平衡一个时次用到的结构化辐射几何：节点（只随 LAI 变）与该时次的节点布局（随太阳位置变）。
// EnergySurface::structured 指向它时，正向求解的长波交换按 row3 / crown2 节点计算。
struct StructuredRadiation {
    CanopyNodes nodes;
    StructuredLayout layout;
};

// ---- T3（2026-12-06）：坡面上的垄行与树冠（TiRT run._slope_result、optical.reflectance 的 slope 分支） -----------
// Rows / crowns on a tilted plane: global directions are rotated into the slope frame (TiRT solar.slope_direction /
// physicsF.slope1), the row azimuth too, and the plane closure is evaluated with the local angles.

// 一个方向在坡面局地坐标系中的天顶角与方位角（度）；facing 为该方向与坡面法线的点积 >= 0（在坡面之上）。
// 天顶角超过 90° 时按 TiRT 折回 180° − θ（slope1 的约定）。slope = 0 时方位角为原方位（折到 (−180, 180]）。
struct SlopeDirection { double zenith = 0.0, azimuth = 0.0; bool facing = true; };
SlopeDirection slopeDirection(double zenithDeg, double azimuthDeg, double slopeDeg, double aspectDeg);

// 坡面上的四组分有效发射率权重：局地观测、太阳与垄行走向，平面闭合；太阳在坡面之下（或地平线以下）时
// 光照组分并入阴影组分（TiRT 此时把光照温度换成阴影温度，辐亮度相同）。soilDirect 为一次项的土壤方向发射率。
std::array<double, 4> structuredSlopeThermalWeights(const CanopyStructure& structure, const CanopyNodes& nodes, double lai,
                                                    double hotspot, double leafEmissivity, double soilEmissivity,
                                                    double soilDirect, double viewZenithDeg, double viewAzimuthDeg,
                                                    double sunZenithDeg, double sunAzimuthDeg, double slopeDeg,
                                                    double aspectDeg);

// 坡面方向反射率，以水平面总辐照为参照（TiRT optical.reflectance 的 slope 分支）：
// 直射 (1 − f)·max(cos i, 0)/cos θs × 局地 BRF + 天空 f·(1 + cos β)/2 × 局地 HDRF（f = 1）。
// 观测方向在坡面之下时返回 NaN。sunlit 为假时没有直射项。
double structuredSlopeReflectance(const CanopyStructure& structure, const CanopyNodes& nodes, double lai, double hotspot,
                                  double leafReflectance, double leafTransmittance, double soilReflectance,
                                  double viewZenithDeg, double viewAzimuthDeg, double sunZenithDeg, double sunAzimuthDeg,
                                  double slopeDeg, double aspectDeg, double diffuseFraction, bool sunlit);

// 垄行走向换到坡面局地坐标后的结构（树冠、均质原样返回）。
CanopyStructure slopeLocalStructure(const CanopyStructure& structure, double slopeDeg, double aspectDeg);

// ---- T4：城市光学用的节点工具 ------------------------------------------------------------------------
// 单位水平光束首先到达各节点的份额（node_radiosity._covered_split；天顶角先限到 89.999°，垄行取与走向的夹角）。
void structuredSplit(const CanopyStructure& structure, const CanopyNodes& nodes, double lai, double zenithDeg,
                     double azimuthDeg, double out[kStructuredNodes]);

// ---- T5：城市能量平衡用的全阶吸收（node_radiosity.absorbed，带可选的离开功率源） ------------------------
// arrivals[2n] 为外部到达（2 i + 1 从上方），sources[states] 为各状态的离开功率（可为空）；
// first = 外部到达的直接吸收，total = 散射场吸收。
void structuredAbsorbed(const CanopyNodes& nodes, double soilAlbedo, double leafRho, double leafTau,
                        const double arrivals[2 * kStructuredNodes], const double* sources,
                        double first[kStructuredNodes], double total[kStructuredNodes]);

}  // namespace stream
