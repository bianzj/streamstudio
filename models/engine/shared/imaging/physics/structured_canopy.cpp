// ==========================================================================
// 文件：structured_canopy.cpp
// 功能：垄行与离散树冠的标准闭合（声明与接口说明见 structured_canopy.h）。
// 2026-12-12（像元引擎完整 GPU 版本）：实现都在单源核 shared/shader/stream/pixel_structured.h（间隙率、四组分比例、半球间隙、
//   节点、多次散射、热红外权重、反射率、坡面局地坐标、节点吸收）与 pixel_shortwave.h（能量平衡的节点布局、组分平均、长波），
//   GPU 成像 / 能量平衡核用同一份源码；本文件只做 CanopyStructure / CanopyNodes / StructuredLayout 与单源核结构之间的换算，
//   以及 RowHemisphere 查找表的建表与存取。原实现已删除；tests/stream/pixel_kernel_check 按删除前记录的指纹核对逐位不变，
//   tirt_parity_check 与 TiRT 参考值对照。
// 约定：函数与 TiRT 的 Python 实现逐句对应；TiRT 抛异常的地方这里不抛，按数值继续（健壮优先）。
// ==========================================================================

#include "structured_canopy.h"
#include "pixel_kernels.h"
#include "constants.h"
#include "radiosity.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace stream {
namespace {

// 将内核四组分按原顺序转换到成像接口。
std::array<double, 4> four(const pxd::PxFour& f) { return {f.soilSun, f.soilShade, f.leafSun, f.leafShade}; }

// 单源核节点 → CanopyNodes（soil / down 按单源核的约定：最后一个节点为冠层，其下行状态为 count）。
CanopyNodes fromKernel(const pxd::PxNodes& p)
{
    CanopyNodes n;
    n.count = p.count;
    n.states = p.states;
    n.split = p.split;
    n.openFraction = p.openFraction;
    for (int i = 0; i < kStructuredNodes; ++i) {
        n.capacity[i] = p.capacity[i];
        n.escape[i] = p.escape[i];
        n.soil[i] = i < p.count ? pxd::px_nodeSoil(p, i) : false;
        n.down[i] = i < p.count ? pxd::px_nodeDown(p, i) : 0;
        for (int j = 0; j < kStructuredNodes; ++j) n.factors[i][j] = p.factors[i][j];
    }
    for (int s = 0; s < kStructuredStates; ++s) {
        n.radiance[s] = p.radiance[s];
        for (int k = 0; k < 2 * kStructuredNodes; ++k) n.arrive[s][k] = p.arrive[s][k];
    }
    return n;
}

// 按节点复制直射和散射分配信息，生成能量核布局。
pxd::PxsLayout toKernel(const StructuredLayout& l)
{
    pxd::PxsLayout p{};
    for (int node = 0; node < kStructuredNodes; ++node) {
        p.beam[node] = l.beam[node];
        p.soilArea[node] = l.soilArea[node];
        p.leafArea[node] = l.leafArea[node];
        p.sunlitArea[node] = l.sunlitArea[node];
    }
    p.soilSunlit = l.soilSunlit;
    p.laiSunlit = l.laiSunlit;
    p.soilTotal = l.soilTotal;
    p.leafTotal = l.leafTotal;
    return p;
}

constexpr double kTableStep = 0.05;
constexpr int kTableCount = 401;  // LAI 0–20

}  // namespace

// 按垄行或离散树冠类型分别检查几何参数。
bool CanopyStructure::valid() const
{
    if (kind == CanopyKind::Row)
        return std::isfinite(rowWidth) && std::isfinite(rowBlank) && std::isfinite(rowHeight) && std::isfinite(rowAzimuth) &&
               rowWidth > 0.0 && rowBlank >= 0.0 && rowHeight > 0.0;
    if (kind == CanopyKind::Crown)
        return std::isfinite(crownDensity) && std::isfinite(crownVertical) && std::isfinite(crownHorizontal) &&
               std::isfinite(crownBase) && crownDensity > 0.0 && crownVertical > 0.0 && crownHorizontal > 0.0;
    return true;
}

// 从结构参数计算未被冠层覆盖的水平面积比例。
double CanopyStructure::openFraction() const { return pxd::px_openFraction(pixelStructure(*this)); }

// 根据行宽、空行和相对观测角计算垄行透隙率。
double rowGap(double lai, double width, double blank, double height, double zenithDeg, double relativeDeg)
{
    return pxd::px_rowGap(lai, width, blank, height, zenithDeg, relativeDeg);
}

// 按树冠密度、尺度与天顶角计算离散树冠透隙率。
double crownGap(double lai, double density, double vertical, double horizontal, double zenithDeg)
{
    return pxd::px_crownGap(lai, density, vertical, horizontal, zenithDeg);
}

// 用结构冠层核求日照与阴影土壤、叶片的可见比例。
FourFractions structuredFractions(const CanopyStructure& structure, double lai, double hotspot, double viewZenith,
                                  double viewAzimuth, double sunZenith, double sunAzimuth)
{
    const pxd::PxFour f = pxd::px_structuredFractions(pixelStructure(structure), lai, hotspot, viewZenith, viewAzimuth, sunZenith, sunAzimuth);
    return FourFractions{f.soilSun, f.soilShade, f.leafSun, f.leafShade};
}

// 按垄行覆盖区和裸露区分别计算土壤半球间隙。
void rowSoilGaps(double lai, double width, double blank, double height, double& covered, double& opened)
{
    CanopyStructure s;
    s.kind = CanopyKind::Row;
    s.rowWidth = width;
    s.rowBlank = blank;
    s.rowHeight = height;
    const pxd::PxStructure p = pixelStructure(s);
    pxd::px_soilGaps(p, lai, pxd::px_openFraction(p), covered, opened);
}

// 在离散 LAI 网格上预计算两类垄行土壤的间隙表。
void RowHemisphere::build(const CanopyStructure& structure)
{
    covered_.assign(kTableCount, 1.0);
    opened_.assign(kTableCount, 1.0);
    const pxd::PxStructure p = pixelStructure(structure);
    const double openFraction = pxd::px_openFraction(p);
    if (structure.kind != CanopyKind::Row || !(openFraction > 0.0 && openFraction < 1.0)) return;
    // LAI = 0 时没有冠层，两类土壤的半球间隙都是 1。
    #pragma omp parallel for schedule(dynamic, 8)
    for (int index = 1; index < kTableCount; ++index) pxd::px_soilGaps(p, index * kTableStep, openFraction, covered_[index], opened_[index]);
}

// 将 LAI 限制到表内，再插值覆盖区与裸露区的间隙。
void RowHemisphere::at(double lai, double& covered, double& opened) const
{
    const double position = std::clamp(lai / kTableStep, 0.0, static_cast<double>(kTableCount - 1));
    const int lower = std::min(static_cast<int>(position), kTableCount - 2);
    const double t = position - lower;
    // 三次（Catmull-Rom）插值（px_catmullRom，GPU 核同一规则）：两端区间缺少的外侧点用线性外推补上。
    const auto cubic = [&](const std::vector<double>& table) {
        const double p1 = table[lower], p2 = table[lower + 1];
        const double p0 = lower > 0 ? table[lower - 1] : 2.0 * p1 - p2;
        const double p3 = lower + 2 < kTableCount ? table[lower + 2] : 2.0 * p2 - p1;
        return pxd::px_catmullRom(p0, p1, p2, p3, t);
    };
    covered = std::clamp(cubic(covered_), 0.0, 1.0);
    opened = std::clamp(cubic(opened_), 0.0, 1.0);
}

// node_radiosity._covered_nodes：垄行的半球间隙取查找表（有表时）或精确计算，树冠在单源核里精确计算。
CanopyNodes structuredNodes(const CanopyStructure& structure, double lai, const RowHemisphere* table)
{
    const pxd::PxStructure p = pixelStructure(structure);
    const double openFraction = pxd::px_openFraction(p);
    double covered = 1.0, opened = 1.0;
    if (structure.kind == CanopyKind::Row && openFraction > 0.0 && openFraction < 1.0) {
        if (table && table->ready()) table->at(lai, covered, opened);
        else pxd::px_soilGaps(p, lai, openFraction, covered, opened);
    }
    return fromKernel(pxd::px_structuredNodes(p, lai, covered, opened));
}

// 将结构冠层热散射结果按四组分返回。
std::array<double, 4> structuredThermalScatter(const CanopyStructure& structure, const CanopyNodes& nodes, double lai,
                                               double leafEmissivity, double soilEmissivity, double viewZenith,
                                               double viewAzimuth, double sunZenith, double sunAzimuth)
{
    return four(pxd::px_structuredThermalScatter(pixelStructure(structure), pixelNodes(nodes), lai, leafEmissivity, soilEmissivity,
                                                 viewZenith, viewAzimuth, sunZenith, sunAzimuth));
}

// 在给定节点间计算短波多次散射对方向反射的贡献。
double structuredShortwaveMultiple(const CanopyStructure& structure, const CanopyNodes& nodes, double lai,
                                   double leafReflectance, double leafTransmittance, double soilReflectance,
                                   double viewZenith, double viewAzimuth, double sunZenith, double sunAzimuth,
                                   double direct, double diffuse)
{
    return pxd::px_structuredShortwaveMultiple(pixelStructure(structure), pixelNodes(nodes), lai, leafReflectance, leafTransmittance,
                                               soilReflectance, viewZenith, viewAzimuth, sunZenith, sunAzimuth, direct, diffuse);
}

// 组合结构冠层可见比例与散射得到热红外权重。
std::array<double, 4> structuredThermalWeights(const CanopyStructure& structure, const CanopyNodes& nodes, double lai,
                                               double hotspot, double leafEmissivity, double soilEmissivity,
                                               double soilDirect, double viewZenith, double viewAzimuth,
                                               double sunZenith, double sunAzimuth)
{
    return four(pxd::px_structuredThermalWeights(pixelStructure(structure), pixelNodes(nodes), lai, hotspot, leafEmissivity, soilEmissivity,
                                                 soilDirect, viewZenith, viewAzimuth, sunZenith, sunAzimuth));
}

// 由冠层几何和叶土光学特性求方向反射率。
double structuredReflectance(const CanopyStructure& structure, const CanopyNodes& nodes, double lai, double hotspot,
                             double leafReflectance, double leafTransmittance, double soilReflectance,
                             double viewZenith, double viewAzimuth, double sunZenith, double sunAzimuth,
                             double diffuseFraction, bool sunlit)
{
    return pxd::px_structuredReflectance(pixelStructure(structure), pixelNodes(nodes), lai, hotspot, leafReflectance, leafTransmittance,
                                         soilReflectance, viewZenith, viewAzimuth, sunZenith, sunAzimuth, diffuseFraction, sunlit);
}

// ---- T2：能量平衡的辐射收支 ---------------------------------------------------------------------------

// 把辐射节点映射为能量平衡所需的组分布局。
StructuredLayout structuredLayout(const CanopyStructure& structure, const CanopyNodes& nodes, double lai,
                                  double sunZenith, double sunAzimuth, bool sunlit)
{
    // tirteb_radiation._layout（pxs_layout）。
    const pxd::PxsLayout l = pxd::pxs_layout(pixelStructure(structure), pixelNodes(nodes), lai, sunZenith, sunAzimuth, sunlit);
    StructuredLayout layout;
    for (int node = 0; node < kStructuredNodes; ++node) {
        layout.beam[node] = l.beam[node];
        layout.soilArea[node] = l.soilArea[node];
        layout.leafArea[node] = l.leafArea[node];
        layout.sunlitArea[node] = l.sunlitArea[node];
    }
    layout.soilSunlit = l.soilSunlit;
    layout.laiSunlit = l.laiSunlit;
    layout.soilTotal = l.soilTotal;
    layout.leafTotal = l.leafTotal;
    return layout;
}

// 计算天空入射在各节点上的到达量。
void structuredSkyArrivals(const CanopyNodes& nodes, double arrivals[2 * kStructuredNodes])
{
    pxd::px_nodesSkyArrivals(pixelNodes(nodes), arrivals);
}

// 按节点布局及其权重归并为四组分平均值。
void structuredComponentMeans(const CanopyNodes& nodes, const StructuredLayout& layout, const double perNode[kStructuredNodes],
                              bool soil, double& sunlitMean, double& shadedMean)
{
    const pxd::PxNodes n = pixelNodes(nodes);
    const pxd::PxsLayout l = toKernel(layout);
    sunlitMean = pxd::pxs_structuredMean(n, l, perNode, soil, true);
    shadedMean = pxd::pxs_structuredMean(n, l, perNode, soil, false);
}

// 求结构冠层各组分之间以及与天空之间的长波交换。
std::array<double, 4> structuredLongwave(const CanopyNodes& nodes, const StructuredLayout& layout, double leafEmissivity,
                                         double soilEmissivity, double sky, double soilSunlitTemperature,
                                         double soilShadedTemperature, double leafSunlitTemperature,
                                         double leafShadedTemperature, double sigma)
{
    std::array<double, 4> result{};
    pxd::pxs_structuredLongwave(pixelNodes(nodes), toKernel(layout), leafEmissivity, soilEmissivity, sky, soilSunlitTemperature,
                                soilShadedTemperature, leafSunlitTemperature, leafShadedTemperature, sigma, result.data());
    return result;
}

// ---- T3：坡面上的垄行与树冠 ---------------------------------------------------------------------------

// 将天顶角和方位角变换到坡面局部坐标。
SlopeDirection slopeDirection(double zenith, double azimuth, double slope, double aspect)
{
    const pxd::PxSlopeDirection d = pxd::px_slopeDirection(zenith, azimuth, slope, aspect);
    SlopeDirection result;
    result.zenith = d.zenith;
    result.azimuth = d.azimuth;
    result.facing = d.facing;
    return result;
}

// 将垄行方位旋转到局地坡面，保留其他结构参数。
CanopyStructure slopeLocalStructure(const CanopyStructure& structure, double slope, double aspect)
{
    CanopyStructure local = structure;
    local.rowAzimuth = pxd::px_slopeLocalStructure(pixelStructure(structure), slope, aspect).rowAzimuth;
    return local;
}

// 清零输出后按入射方向将辐射分配到结构节点。
void structuredSplit(const CanopyStructure& structure, const CanopyNodes& nodes, double lai, double zenith, double azimuth,
                     double out[kStructuredNodes])
{
    for (int k = 0; k < kStructuredNodes; ++k) out[k] = 0.0;
    if (!(lai > 0.0) || nodes.count < 2) return;
    const pxd::PxStructure p = pixelStructure(structure);
    pxd::px_splitDirection(p, pixelNodes(nodes), lai, pxd::px_clampZenith(zenith), azimuth - pxd::px_rowAzimuthOf(p), out);
}

// 将可选源项与节点散射共同计入吸收量。
void structuredAbsorbed(const CanopyNodes& nodes, double soilAlbedo, double leafRho, double leafTau,
                        const double arrivals[2 * kStructuredNodes], const double* sources,
                        double first[kStructuredNodes], double total[kStructuredNodes])
{
    double source[kStructuredStates]{};
    if (sources)
        for (int k = 0; k < nodes.states; ++k) source[k] = sources[k];
    pxd::px_nodesAbsorbed(pixelNodes(nodes), soilAlbedo, leafRho, leafTau, arrivals, source, sources != nullptr, first, total);
}

// 在坡面局地几何下计算结构冠层的热权重。
std::array<double, 4> structuredSlopeThermalWeights(const CanopyStructure& structure, const CanopyNodes& nodes, double lai,
                                                    double hotspot, double leafEmissivity, double soilEmissivity,
                                                    double soilDirect, double viewZenith, double viewAzimuth,
                                                    double sunZenith, double sunAzimuth, double slope, double aspect)
{
    // run._slope_result（standard）：局地观测、太阳方向与垄行走向，再走平面闭合。
    return four(pxd::px_structuredSlopeThermalWeights(pixelStructure(structure), pixelNodes(nodes), lai, hotspot, leafEmissivity,
                                                      soilEmissivity, soilDirect, viewZenith, viewAzimuth, sunZenith, sunAzimuth, slope,
                                                      aspect));
}

// 在坡面局地几何下计算结构冠层的方向反射率。
double structuredSlopeReflectance(const CanopyStructure& structure, const CanopyNodes& nodes, double lai, double hotspot,
                                  double leafReflectance, double leafTransmittance, double soilReflectance,
                                  double viewZenith, double viewAzimuth, double sunZenith, double sunAzimuth,
                                  double slope, double aspect, double diffuseFraction, bool sunlit)
{
    return pxd::px_structuredSlopeReflectance(pixelStructure(structure), pixelNodes(nodes), lai, hotspot, leafReflectance, leafTransmittance,
                                              soilReflectance, viewZenith, viewAzimuth, sunZenith, sunAzimuth, slope, aspect,
                                              diffuseFraction, sunlit);
}

}  // namespace stream
