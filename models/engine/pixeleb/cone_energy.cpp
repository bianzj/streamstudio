// ==========================================================================
// 文件：cone_energy.cpp
// 功能：统计锥复合地形的能量平衡辐射收支（声明与约定见 cone_energy.h），与 TiRT terrain_energy 逐句对应。
// 2026-12-12（像元引擎完整 GPU 版本）：实现在单源核 shared/shader/stream/pixel_shortwave.h（pxs_conePatches = _patches /
//   flux_weights，pxs_coneShortwave = prepare_shortwave，pxs_coneLongwave = prepare_longwave，pxs_densities = _densities），
//   GPU 前置核用同一份源码；本文件只做换算与锥形表缓存。原实现已删除；tests/stream/pixel_shortwave_check 按删除前记录的指纹
//   核对短波、长波（引擎 σ 与 TiRT σ、垄行半球表）、线性算子逐位不变，tirt_parity_check 与 TiRT 参考值对照。
// ==========================================================================

#include "cone_energy.h"
#include "energy_kernels.h"
#include "../shared/imaging/physics/constants.h"

#include <algorithm>
#include <cmath>
#include <memory>

namespace stream {
namespace {
constexpr double kDeg = kPi / 180.0;
}  // namespace

// 按高度、半径和密度在线程内缓存与太阳位置无关的面积、坡向、天空及互视系数。
const std::vector<double>& coneShapeTable(const ConeShape& shape)
{
    struct Entry {
        ConeShape shape;
        std::vector<double> table;
    };
    thread_local std::vector<std::unique_ptr<Entry>> cache;
    for (const auto& item : cache)
        if (item->shape.height == shape.height && item->shape.radius == shape.radius && item->shape.density == shape.density) return item->table;
    auto entry = std::make_unique<Entry>();
    entry->shape = shape;
    auto& table = entry->table;
    table.assign(PXS_SHAPE_STRIDE, 0.0);
    const ConeEnergyGeometry g = coneEnergyGeometry(shape, 30.0, 0.0);  // 只取与太阳无关的字段
    table[PXS_SHAPE_COMPOUND] = g.compound ? 1.0 : 0.0;
    table[PXS_SHAPE_HEIGHT] = shape.height;
    table[PXS_SHAPE_RADIUS] = shape.radius;
    table[PXS_SHAPE_DENSITY] = shape.density;
    for (int k = 0; k < PXS_PATCHES; ++k) {
        table[PXS_SHAPE_AREA + k] = g.compound ? g.area[k] : 0.0;
        table[PXS_SHAPE_SLOPE + k] = g.slope[k];
        table[PXS_SHAPE_ASPECT + k] = g.aspect[k];
        table[PXS_SHAPE_SKY + k] = g.compound ? g.sky[k] : 0.0;
        for (int j = 0; j < PXS_PATCHES; ++j) table[PXS_SHAPE_FACTORS + k * PXS_PATCHES + j] = g.factors[k][j];
    }
    cache.push_back(std::move(entry));
    return cache.back()->table;
}

// 为当前太阳方向构建面元群；锥面按坡度余弦折算叶面积和树冠密度，平地沿用原值。
void buildConeRadiation(ConeRadiation& out, const ConeShape& shape, const CanopyStructure& structure, double lai,
                        const RowHemisphere* rowTable, double sza, double saa)
{
    out.table = coneShapeTable(shape);
    const bool compound = out.table[PXS_SHAPE_COMPOUND] != 0.0;
    const double cb = compound ? std::cos(out.table[PXS_SHAPE_SLOPE + 1] * kDeg) : 1.0;
    CanopyStructure facetStructure = structure;
    if (facetStructure.kind == CanopyKind::Crown) facetStructure.crownDensity *= cb;
    const bool present = lai > 0.0 && !(structure.kind == CanopyKind::Crown && !(structure.crownDensity > 0.0));
    out.planeNodes = pxd::PxNodes{};
    out.facetNodes = pxd::PxNodes{};
    if (present && structure.kind != CanopyKind::Homogeneous) {
        const RowHemisphere* table = structure.kind == CanopyKind::Row ? rowTable : nullptr;
        out.planeNodes = pixelNodes(structuredNodes(structure, lai, table));
        if (compound) out.facetNodes = pixelNodes(structuredNodes(facetStructure, lai * cb, table));
    }
    out.structure = pixelStructure(structure);
    out.cone = pxd::pxs_conePatches(out.table.data(), out.structure, out.planeNodes, out.facetNodes, lai, sza, saa);
    for (int k = 0; k < 4; ++k) out.weights[k] = out.cone.weights[k];
}

// 把分组光谱交给锥面交换核，返回土壤、叶片的吸收短波及光合有效辐射。
ShortwaveAbsorption coneShortwave(const ConeRadiation& r, const SolarBins& sun, const std::vector<float>& rho,
                                  const std::vector<float>& tau, const std::vector<float>& soil, double global,
                                  double fraction, double sza)
{
    const pxd::PxsSpectra spectra{sun.direct.data(), sun.diffuse.data(), sun.photon.data(), rho.data(), tau.data(), soil.data()};
    const pxd::PxsConeShortwave a = pxd::pxs_coneShortwave(spectra, r.table.data(), pixelSolarBins(sun), r.cone, r.structure, r.planeNodes,
                                                           r.facetNodes, global, fraction, sza);
    ShortwaveAbsorption out;
    out.diffuseFraction = fraction;
    out.soilDirect = a.soilDirect;
    out.leafDirect = a.leafDirect;
    out.soilDiffuseSun = a.soilDiffuseSun;
    out.soilDiffuseShade = a.soilDiffuseShade;
    out.leafDiffuseSun = a.leafDiffuseSun;
    out.leafDiffuseShade = a.leafDiffuseShade;
    out.soilMean = a.soilMean;
    out.leafMean = a.leafMean;
    out.parLeafDirect = a.parLeafDirect;
    out.parLeafDiffuse = a.parLeafDiffuse;
    out.parLeafDiffuseSun = a.parLeafDiffuseSun;
    out.parLeafDiffuseShade = a.parLeafDiffuseShade;
    out.soilSunlitFraction = a.soilSunlitFraction;
    out.laiSunlit = a.laiSunlit;
    out.albedo = a.albedo;
    return out;
}

// 由天空长波和四组分温度求各组分的长波吸收；允许对照计算显式指定辐射常数。
std::array<double, 4> coneLongwave(const ConeRadiation& r, double el, double es, double skyLw, double tss, double tsh, double tls,
                                   double tlh, double sigma)
{
    // hom3 总用引擎 σ；显式 σ（TiRT 对照的 5.67e-8）按缩放温度实现（σ_engine (s T)⁴ = σ T⁴），缺省 σ 时 s = 1。
    const double scale = sigma == kStefanBoltzmann ? 1.0 : std::pow(sigma / kStefanBoltzmann, 0.25);
    const double t[4] = {tss, tsh, tls, tlh};
    std::array<double, 4> out{};
    pxd::pxs_coneLongwave(r.table.data(), r.cone, r.structure, r.planeNodes, r.facetNodes, el, es, skyLw, t, sigma, kStefanBoltzmann, scale,
                          out.data());
    return out;
}

// 依次只激活天空或一个组分的单位辐射源，用响应填满五列；仅发射率变化时重建。
void ConeLongwaveLinear::build(double el, double es) const
{
    if (!built_ || el != leaf_ || es != soil_) {
        const double unitT = std::pow(1.0 / kStefanBoltzmann, 0.25);  // sigma unitT^4 = 1
        for (int column = 0; column < 5; ++column) {
            double t[4] = {0.0, 0.0, 0.0, 0.0};
            if (column > 0) t[column - 1] = unitT;
            const double scale = column > 0 ? 1.0 / (kStefanBoltzmann * std::pow(unitT, 4.0)) : 1.0;
            const auto a = coneLongwave(*radiation_, el, es, column == 0 ? 1.0 : 0.0, t[0], t[1], t[2], t[3]);
            for (int c = 0; c < 4; ++c) matrix_[c][column] = a[c] * scale;
        }
        leaf_ = el;
        soil_ = es;
        built_ = true;
    }
}

// 将当前发射率对应的四行吸收系数复制给单节点求解器。
void ConeLongwaveLinear::linearOperator(double el, double es, double out[4][5]) const
{
    build(el, es);
    for (int c = 0; c < 4; ++c)
        for (int k = 0; k < 5; ++k) out[c][k] = matrix_[c][k];
}

// 将非负天空长波与四个 σT⁴ 组成列向量，复用响应矩阵求吸收量。
std::array<double, 4> ConeLongwaveLinear::absorbed(double el, double es, double sky, double tss, double tsh, double tls,
                                                   double tlh) const
{
    build(el, es);
    const double x[5] = {std::max(sky, 0.0), kStefanBoltzmann * std::pow(tss, 4.0), kStefanBoltzmann * std::pow(tsh, 4.0),
                         kStefanBoltzmann * std::pow(tls, 4.0), kStefanBoltzmann * std::pow(tlh, 4.0)};
    std::array<double, 4> out{};
    for (int c = 0; c < 4; ++c)
        for (int k = 0; k < 5; ++k) out[c] += matrix_[c][k] * x[k];
    return out;
}

}  // namespace stream
