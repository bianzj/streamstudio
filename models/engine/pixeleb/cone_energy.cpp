// ==========================================================================
// 文件：cone_energy.cpp
// 功能：统计锥复合地形的能量平衡辐射收支（声明与约定见 cone_energy.h），与 TiRT terrain_energy 逐句对应：
//   _patches（面元群的局地太阳、局地垄行走向、面元冠层、平面通量权重 full / dark）、flux_weights、
//   prepare_shortwave（各面元按平面闭合求短波 → 面元群之间的互易漫射交换 → 按面积合成组分吸收）、
//   prepare_longwave（各面元的长波响应 p0、p1 → 面元群辐射度 → 组分吸收）、_densities。
// ==========================================================================

#include "cone_energy.h"
#include "../shared/imaging/physics/constants.h"
#include "structured_shortwave.h"

#include <algorithm>
#include <cmath>

namespace stream {
namespace {

constexpr double kG = kLeafProjection;  // 2026-12-08: single definition in physics/constants.h
constexpr double kDeg = kPi / 180.0;

bool hasCanopy(const ConePatch& p)
{
    return p.lai > 0.0 && !(p.structure.kind == CanopyKind::Crown && !(p.structure.crownDensity > 0.0)) && (p.nodes || p.hom);
}

// tirteb_radiation._plane_flux_weights。
void planeWeights(const ConePatch& p, bool sunlit, double out[4], StructuredLayout* layout)
{
    const bool lit = sunlit && p.zenith < 90.0;
    if (!hasCanopy(p)) {
        out[0] = lit ? 1.0 : 0.0; out[1] = lit ? 0.0 : 1.0; out[2] = out[3] = 0.0;
        return;
    }
    if (p.nodes) {
        const StructuredLayout l = structuredLayout(p.structure, *p.nodes, p.lai, p.zenith, p.azimuth, lit);
        if (layout) *layout = l;
        out[0] = l.soilSunlit; out[1] = 1.0 - l.soilSunlit; out[2] = l.laiSunlit; out[3] = l.leafTotal - l.laiSunlit;
        return;
    }
    double beam[kHomNodes]{};
    if (lit) p.hom->split(std::min(p.zenith, 89.9), beam);
    const double extinction = kG / std::cos(std::min(p.zenith, 85.0) * kDeg);
    double soil = 0.0, leaf = 0.0, lai = 0.0;
    for (int i = 0; i < kHomNodes; ++i) {
        if (p.hom->soil[i]) soil += std::min(beam[i], p.hom->capacity[i]);
        else {
            const double area = p.hom->capacity[i] / (4.0 * kG);
            leaf += std::min(beam[i] / extinction, area);
            lai += area;
        }
    }
    out[0] = soil; out[1] = 1.0 - soil; out[2] = leaf; out[3] = lai - leaf;
}

using Components = ShortwaveComponentsT<double>;

Components respond(const ConePatch& p, const SolarBins& sun, const std::vector<float>& rho, const std::vector<float>& tau,
                   const std::vector<float>& soil, double global, double fraction)
{
    const bool lit = p.visibility > 0.0;
    if (hasCanopy(p) && p.nodes)
        return structuredShortwaveComponents(sun, rho, tau, soil, p.structure, *p.nodes, p.lai, global, fraction, p.zenith,
                                             p.azimuth, lit);
    return shortwaveComponents<double, std::vector<float>>(sun, rho, tau, soil, hasCanopy(p) ? p.lai : 0.0, global, fraction,
                                                           p.zenith, lit);
}

double absorption(const Components& r, const double w[4])
{
    return w[0] * (r.soilDirect + r.soilDiffuseSun) + w[1] * r.soilDiffuseShade + w[2] * (r.leafDirect + r.leafDiffuseSun) +
           w[3] * r.leafDiffuseShade;
}

void addScaled(Components& base, const Components& unit, double extra)
{
    base.soilDirect += extra * unit.soilDirect; base.leafDirect += extra * unit.leafDirect;
    base.soilDiffuseSun += extra * unit.soilDiffuseSun; base.soilDiffuseShade += extra * unit.soilDiffuseShade;
    base.leafDiffuseSun += extra * unit.leafDiffuseSun; base.leafDiffuseShade += extra * unit.leafDiffuseShade;
    base.soilMean += extra * unit.soilMean; base.leafMean += extra * unit.leafMean;
    base.parLeafDirect += extra * unit.parLeafDirect; base.parLeafDiffuse += extra * unit.parLeafDiffuse;
    base.parLeafDiffuseSun += extra * unit.parLeafDiffuseSun; base.parLeafDiffuseShade += extra * unit.parLeafDiffuseShade;
    base.absorbed += extra * unit.absorbed; base.incident += extra * unit.incident;
}

void solve(double a[13][13], double b[13], int n)
{
    for (int c = 0; c < n; ++c) {
        int p = c;
        for (int i = c + 1; i < n; ++i) if (std::abs(a[i][c]) > std::abs(a[p][c])) p = i;
        if (p != c) { for (int k = 0; k < n; ++k) std::swap(a[c][k], a[p][k]); std::swap(b[c], b[p]); }
        if (std::abs(a[c][c]) < 1e-300) continue;
        for (int i = c + 1; i < n; ++i) {
            const double m = a[i][c] / a[c][c];
            for (int k = c; k < n; ++k) a[i][k] -= m * a[c][k];
            b[i] -= m * b[c];
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        if (std::abs(a[i][i]) < 1e-300) continue;
        double v = b[i];
        for (int k = i + 1; k < n; ++k) v -= a[i][k] * b[k];
        b[i] = v / a[i][i];
    }
}

// terrain_energy._densities：零面积的组分取同一材料的平均。
void densities(const double power[4], const double weights[4], double out[4])
{
    for (int k = 0; k < 4; ++k) out[k] = weights[k] > 1e-12 ? power[k] / weights[k] : 0.0;
    for (int start = 0; start < 4; start += 2) {
        const double area = weights[start] + weights[start + 1];
        if (area > 1e-12) {
            const double mean = (power[start] + power[start + 1]) / area;
            for (int k = start; k < start + 2; ++k) if (weights[k] <= 1e-12) out[k] = mean;
        }
    }
}

}  // namespace

void buildConeRadiation(ConeRadiation& out, const ConeShape& shape, const CanopyStructure& structure, double lai,
                        const RowHemisphere* rowTable, double sza, double saa)
{
    out.geometry = coneEnergyGeometry(shape, sza, saa);
    const auto& g = out.geometry;
    const double cb = g.compound ? std::cos(g.slope[1] * kDeg) : 1.0;
    CanopyStructure facetStructure = structure;
    if (facetStructure.kind == CanopyKind::Crown) facetStructure.crownDensity *= cb;
    const bool present = lai > 0.0 && !(structure.kind == CanopyKind::Crown && !(structure.crownDensity > 0.0));
    if (present) {
        if (structure.kind == CanopyKind::Homogeneous) {
            out.planeHom.emplace(lai);
            if (g.compound) out.facetHom.emplace(lai * cb);
        } else {
            const RowHemisphere* table = structure.kind == CanopyKind::Row ? rowTable : nullptr;
            out.planeNodes = structuredNodes(structure, lai, table);
            if (g.compound) out.facetNodes = structuredNodes(facetStructure, lai * cb, table);
        }
    }
    out.patches.assign(g.count, ConePatch{});
    for (int k = 0; k < 4; ++k) out.weights[k] = 0.0;
    for (int k = 0; k < g.count; ++k) {
        ConePatch& p = out.patches[k];
        const bool facet = g.compound && k > 0;
        p.structure = facet ? facetStructure : structure;
        p.lai = facet ? lai * cb : lai;
        if (present) {
            if (structure.kind == CanopyKind::Homogeneous) p.hom = facet ? &*out.facetHom : &*out.planeHom;
            else p.nodes = facet ? &out.facetNodes : &out.planeNodes;
        }
        if (structure.kind == CanopyKind::Row)
            p.structure.rowAzimuth = slopeDirection(90.0, structure.rowAzimuth, g.slope[k], g.aspect[k]).azimuth;
        p.zenith = std::min(g.localZenith[k], 89.0);
        p.azimuth = g.localAzimuth[k];
        p.visibility = g.visibility[k];
        planeWeights(p, p.visibility > 0.0, p.full, &p.litLayout);
        double unused[4];
        planeWeights(p, false, unused, &p.darkLayout);
        p.dark[0] = 0.0; p.dark[1] = p.full[0] + p.full[1]; p.dark[2] = 0.0; p.dark[3] = p.full[2] + p.full[3];
        for (int c = 0; c < 4; ++c) out.weights[c] += g.area[k] * (p.visibility * p.full[c] + (1 - p.visibility) * p.dark[c]);
    }
}

ShortwaveAbsorption coneShortwave(const ConeRadiation& r, const SolarBins& sun, const std::vector<float>& rho,
                                  const std::vector<float>& tau, const std::vector<float>& soil, double global,
                                  double fraction, double sza)
{
    ShortwaveAbsorption out;
    const auto& g = r.geometry;
    const int n = g.count;
    const double rin = std::max(global, 0.0);
    out.diffuseFraction = fraction;
    const double* w = r.weights;
    // 场景权重：引擎能量平衡按每单位土壤面积 / 叶面积的光照份额加权（土壤面积另由 coneSoilArea 给出）。
    out.soilSunlitFraction = w[0] + w[1] > 0.0 ? w[0] / (w[0] + w[1]) : 0.0;
    const double laiTotal = r.patches.empty() ? 0.0 : r.patches[0].lai;
    out.laiSunlit = w[2] + w[3] > 0.0 ? laiTotal * w[2] / (w[2] + w[3]) : 0.0;
    // No shortwave: every absorption is 0 (TiRT _plane_prepare_shortwave returns zeros; the exchange adds nothing).
    if (!(rin > 0.0)) return out;
    const double horizontalDirect = sza < 90.0 ? rin * (1 - fraction) : 0.0;
    std::vector<Components> base(n), unit(n);
    double direct[13], diffuse[13];
    for (int k = 0; k < n; ++k) {
        direct[k] = horizontalDirect * g.direct[k];
        diffuse[k] = rin * fraction * g.sky[k];
        const double incoming = std::max(direct[k] + diffuse[k], 0.0);
        const double share = incoming > 0.0 ? diffuse[k] / incoming : 1.0;
        base[k] = respond(r.patches[k], sun, rho, tau, soil, incoming, share);
    }
    if (g.compound) {
        double matrix[13][13], first[13];
        for (int k = 0; k < n; ++k) {
            unit[k] = respond(r.patches[k], sun, rho, tau, soil, 1.0, 1.0);
            const double reflectivity = 1 - absorption(unit[k], r.patches[k].full);
            first[k] = direct[k] + diffuse[k] - absorption(base[k], r.patches[k].full);
            for (int j = 0; j < n; ++j) matrix[k][j] = (k == j ? 1.0 : 0.0) - reflectivity * g.factors[k][j];
        }
        solve(matrix, first, n);
        for (int k = 0; k < n; ++k) {
            double extra = 0.0;
            for (int j = 0; j < n; ++j) extra += g.factors[k][j] * first[j];
            addScaled(base[k], unit[k], extra);
        }
    }
    double directPower[4]{}, diffusePower[4]{}, parDirect = 0.0, parDiffuse[4]{};
    for (int k = 0; k < n; ++k) {
        const auto& p = r.patches[k];
        const auto& b = base[k];
        const double area = g.area[k], vis = p.visibility;
        directPower[0] += area * p.full[0] * b.soilDirect;
        directPower[2] += area * p.full[2] * b.leafDirect;
        diffusePower[0] += area * vis * p.full[0] * b.soilDiffuseSun;
        diffusePower[1] += area * (p.full[1] * b.soilDiffuseShade + (1 - vis) * p.full[0] * b.soilDiffuseSun);
        diffusePower[2] += area * vis * p.full[2] * b.leafDiffuseSun;
        diffusePower[3] += area * (p.full[3] * b.leafDiffuseShade + (1 - vis) * p.full[2] * b.leafDiffuseSun);
        parDirect += area * p.full[2] * b.parLeafDirect;
        parDiffuse[2] += area * vis * p.full[2] * b.parLeafDiffuseSun;
        parDiffuse[3] += area * (p.full[3] * b.parLeafDiffuseShade + (1 - vis) * p.full[2] * b.parLeafDiffuseSun);
    }
    double diffuseDensity[4], parDensity[4];
    densities(diffusePower, w, diffuseDensity);
    densities(parDiffuse, w, parDensity);
    out.soilDirect = w[0] > 1e-12 ? directPower[0] / w[0] : 0.0;
    out.leafDirect = w[2] > 1e-12 ? directPower[2] / w[2] : 0.0;
    out.soilDiffuseSun = diffuseDensity[0];
    out.soilDiffuseShade = diffuseDensity[1];
    out.leafDiffuseSun = diffuseDensity[2];
    out.leafDiffuseShade = diffuseDensity[3];
    out.soilMean = (diffusePower[0] + diffusePower[1]) / std::max(w[0] + w[1], 1e-12);
    out.leafMean = (diffusePower[2] + diffusePower[3]) / std::max(w[2] + w[3], 1e-12);
    out.parLeafDirect = parDirect / std::max(w[2], 1e-12);
    out.parLeafDiffuseSun = parDensity[2];
    out.parLeafDiffuseShade = parDensity[3];
    out.parLeafDiffuse = (parDiffuse[0] + parDiffuse[1] + parDiffuse[2] + parDiffuse[3]) / std::max(w[2] + w[3], 1e-12);
    double directIncident = 0.0, externalDiffuse = 0.0;
    for (int k = 0; k < n; ++k) {
        directIncident += g.area[k] * direct[k];
        externalDiffuse += g.area[k] * diffuse[k];
    }
    const double absorbed = directPower[0] + directPower[2] + diffusePower[0] + diffusePower[1] + diffusePower[2] + diffusePower[3];
    const double external = directIncident + externalDiffuse;
    out.albedo = external > 0.0 ? 1 - absorbed / std::max(external, 1e-12) : 0.0;
    return out;
}

std::array<double, 4> coneLongwave(const ConeRadiation& r, double el, double es, double skyLw, double tss, double tsh, double tls,
                                   double tlh, double sigma)
{
    const auto& g = r.geometry;
    const int n = g.count;
    const double sky = std::max(skyLw, 0.0);
    // homLongwave always uses the engine sigma; an explicit sigma (the TiRT parity check, 5.67e-8) is applied by
    // scaling the temperatures (sigma_engine (s T)^4 = sigma T^4). s is exactly 1 for the default sigma.
    const double scale = sigma == kStefanBoltzmann ? 1.0 : std::pow(sigma / kStefanBoltzmann, 0.25);
    const auto plane = [&](const ConePatch& p, double irradiance, bool lit) -> std::array<double, 4> {
        if (!hasCanopy(p)) return {es * irradiance, es * irradiance, 0.0, 0.0};
        if (p.nodes)
            return structuredLongwave(*p.nodes, lit ? p.litLayout : p.darkLayout, el, es, irradiance, tss, tsh, tls, tlh, sigma);
        const auto a = homLongwave<double>(*p.hom, el, es, irradiance, scale * tss, scale * tsh, scale * tls, scale * tlh,
                                           p.zenith, lit);
        return {a.soilSun, a.soilShade, a.leafSun, a.leafShade};
    };
    const auto response = [&](const ConePatch& p, double irradiance) {
        std::array<double, 4> result{};
        if (p.visibility > 0.0) {
            const auto lit = plane(p, irradiance, true);
            for (int c = 0; c < 4; ++c) result[c] += p.visibility * p.full[c] * lit[c];
        }
        if (p.visibility < 1.0) {
            const auto dark = plane(p, irradiance, false);
            for (int c = 0; c < 4; ++c) result[c] += (1 - p.visibility) * p.dark[c] * dark[c];
        }
        return result;
    };
    std::vector<std::array<double, 4>> p0(n), p1(n);
    double source[13], reflection[13];
    const double emission[4] = {sigma * es * std::pow(tss, 4.0), sigma * es * std::pow(tsh, 4.0),
                                sigma * 2 * el * std::pow(tls, 4.0), sigma * 2 * el * std::pow(tlh, 4.0)};
    for (int k = 0; k < n; ++k) {
        const auto& p = r.patches[k];
        p0[k] = response(p, 0.0);
        const auto one = response(p, 1.0);
        double emitted = 0.0, sum0 = 0.0, sum1 = 0.0;
        for (int c = 0; c < 4; ++c) {
            p1[k][c] = one[c] - p0[k][c];
            emitted += (p.visibility * p.full[c] + (1 - p.visibility) * p.dark[c]) * emission[c];
            sum0 += p0[k][c];
            sum1 += p1[k][c];
        }
        source[k] = emitted - sum0;
        reflection[k] = 1 - sum1;
    }
    double incident[13];
    if (g.compound) {
        double matrix[13][13], rhs[13];
        for (int k = 0; k < n; ++k) {
            rhs[k] = source[k] + reflection[k] * g.sky[k] * sky;
            for (int j = 0; j < n; ++j) matrix[k][j] = (k == j ? 1.0 : 0.0) - reflection[k] * g.factors[k][j];
        }
        solve(matrix, rhs, n);
        for (int k = 0; k < n; ++k) {
            incident[k] = g.sky[k] * sky;
            for (int j = 0; j < n; ++j) incident[k] += g.factors[k][j] * rhs[j];
        }
    } else {
        incident[0] = sky;  // flat (no cones): plane closure
    }
    double power[4]{};
    for (int k = 0; k < n; ++k)
        for (int c = 0; c < 4; ++c) power[c] += g.area[k] * (p0[k][c] + p1[k][c] * incident[k]);
    double density[4];
    densities(power, r.weights, density);
    return {density[0], density[1], density[2], density[3]};
}

std::array<double, 4> ConeLongwaveLinear::absorbed(double el, double es, double sky, double tss, double tsh, double tls,
                                                   double tlh) const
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
    const double x[5] = {std::max(sky, 0.0), kStefanBoltzmann * std::pow(tss, 4.0), kStefanBoltzmann * std::pow(tsh, 4.0),
                         kStefanBoltzmann * std::pow(tls, 4.0), kStefanBoltzmann * std::pow(tlh, 4.0)};
    std::array<double, 4> out{};
    for (int c = 0; c < 4; ++c)
        for (int k = 0; k < 5; ++k) out[c] += matrix_[c][k] * x[k];
    return out;
}

}  // namespace stream
