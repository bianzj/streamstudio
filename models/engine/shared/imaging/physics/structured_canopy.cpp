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

double CanopyStructure::openFraction() const { return pxd::px_openFraction(pixelStructure(*this)); }

double rowGap(double lai, double width, double blank, double height, double zenithDeg, double relativeDeg)
{
    return pxd::px_rowGap(lai, width, blank, height, zenithDeg, relativeDeg);
}

double crownGap(double lai, double density, double vertical, double horizontal, double zenithDeg)
{
    return pxd::px_crownGap(lai, density, vertical, horizontal, zenithDeg);
}

FourFractions structuredFractions(const CanopyStructure& structure, double lai, double hotspot, double viewZenith,
                                  double viewAzimuth, double sunZenith, double sunAzimuth)
{
    const pxd::PxFour f = pxd::px_structuredFractions(pixelStructure(structure), lai, hotspot, viewZenith, viewAzimuth, sunZenith, sunAzimuth);
    return FourFractions{f.soilSun, f.soilShade, f.leafSun, f.leafShade};
}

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

std::array<double, 4> structuredThermalScatter(const CanopyStructure& structure, const CanopyNodes& nodes, double lai,
                                               double leafEmissivity, double soilEmissivity, double viewZenith,
                                               double viewAzimuth, double sunZenith, double sunAzimuth)
{
    return four(pxd::px_structuredThermalScatter(pixelStructure(structure), pixelNodes(nodes), lai, leafEmissivity, soilEmissivity,
                                                 viewZenith, viewAzimuth, sunZenith, sunAzimuth));
}

double structuredShortwaveMultiple(const CanopyStructure& structure, const CanopyNodes& nodes, double lai,
                                   double leafReflectance, double leafTransmittance, double soilReflectance,
                                   double viewZenith, double viewAzimuth, double sunZenith, double sunAzimuth,
                                   double direct, double diffuse)
{
    return pxd::px_structuredShortwaveMultiple(pixelStructure(structure), pixelNodes(nodes), lai, leafReflectance, leafTransmittance,
                                               soilReflectance, viewZenith, viewAzimuth, sunZenith, sunAzimuth, direct, diffuse);
}

std::array<double, 4> structuredThermalWeights(const CanopyStructure& structure, const CanopyNodes& nodes, double lai,
                                               double hotspot, double leafEmissivity, double soilEmissivity,
                                               double soilDirect, double viewZenith, double viewAzimuth,
                                               double sunZenith, double sunAzimuth)
{
    return four(pxd::px_structuredThermalWeights(pixelStructure(structure), pixelNodes(nodes), lai, hotspot, leafEmissivity, soilEmissivity,
                                                 soilDirect, viewZenith, viewAzimuth, sunZenith, sunAzimuth));
}

double structuredReflectance(const CanopyStructure& structure, const CanopyNodes& nodes, double lai, double hotspot,
                             double leafReflectance, double leafTransmittance, double soilReflectance,
                             double viewZenith, double viewAzimuth, double sunZenith, double sunAzimuth,
                             double diffuseFraction, bool sunlit)
{
    return pxd::px_structuredReflectance(pixelStructure(structure), pixelNodes(nodes), lai, hotspot, leafReflectance, leafTransmittance,
                                         soilReflectance, viewZenith, viewAzimuth, sunZenith, sunAzimuth, diffuseFraction, sunlit);
}

// ---- T2：能量平衡的辐射收支 ---------------------------------------------------------------------------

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

void structuredSkyArrivals(const CanopyNodes& nodes, double arrivals[2 * kStructuredNodes])
{
    pxd::px_nodesSkyArrivals(pixelNodes(nodes), arrivals);
}

void structuredComponentMeans(const CanopyNodes& nodes, const StructuredLayout& layout, const double perNode[kStructuredNodes],
                              bool soil, double& sunlitMean, double& shadedMean)
{
    const pxd::PxNodes n = pixelNodes(nodes);
    const pxd::PxsLayout l = toKernel(layout);
    sunlitMean = pxd::pxs_structuredMean(n, l, perNode, soil, true);
    shadedMean = pxd::pxs_structuredMean(n, l, perNode, soil, false);
}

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

SlopeDirection slopeDirection(double zenith, double azimuth, double slope, double aspect)
{
    const pxd::PxSlopeDirection d = pxd::px_slopeDirection(zenith, azimuth, slope, aspect);
    SlopeDirection result;
    result.zenith = d.zenith;
    result.azimuth = d.azimuth;
    result.facing = d.facing;
    return result;
}

CanopyStructure slopeLocalStructure(const CanopyStructure& structure, double slope, double aspect)
{
    CanopyStructure local = structure;
    local.rowAzimuth = pxd::px_slopeLocalStructure(pixelStructure(structure), slope, aspect).rowAzimuth;
    return local;
}

void structuredSplit(const CanopyStructure& structure, const CanopyNodes& nodes, double lai, double zenith, double azimuth,
                     double out[kStructuredNodes])
{
    for (int k = 0; k < kStructuredNodes; ++k) out[k] = 0.0;
    if (!(lai > 0.0) || nodes.count < 2) return;
    const pxd::PxStructure p = pixelStructure(structure);
    pxd::px_splitDirection(p, pixelNodes(nodes), lai, pxd::px_clampZenith(zenith), azimuth - pxd::px_rowAzimuthOf(p), out);
}

void structuredAbsorbed(const CanopyNodes& nodes, double soilAlbedo, double leafRho, double leafTau,
                        const double arrivals[2 * kStructuredNodes], const double* sources,
                        double first[kStructuredNodes], double total[kStructuredNodes])
{
    double source[kStructuredStates]{};
    if (sources)
        for (int k = 0; k < nodes.states; ++k) source[k] = sources[k];
    pxd::px_nodesAbsorbed(pixelNodes(nodes), soilAlbedo, leafRho, leafTau, arrivals, source, sources != nullptr, first, total);
}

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
