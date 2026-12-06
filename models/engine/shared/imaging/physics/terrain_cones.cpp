// ==========================================================================
// 文件：terrain_cones.cpp
// 功能：TiRT 统计锥复合地形（声明与约定见 terrain_cones.h）。函数与 TiRT 逐句对应：
//   terrain_exchange（_mount_projection、_build_hemisphere、_tilted_view_weights、_hemisphere_sums、
//   _terrain_share_geometry、_terrain_sunlit_shares、projection_overlap、TerrainExchange.scatter_terms）、
//   terrain_forest.TerrainForest（calculate_component_direct_emissivity、calculate_component_scatter_emissivity、
//   calculate_effective_component_emissivity）、optical_terrain_standard.reflectance、terrain_energy._geometry。
// 约定：TiRT 抛异常的几何（锥底覆盖 >= 1、尺寸非正）在构造时标为不可用，由调用方（image.cpp）降级为平地并写 warning。
// ==========================================================================

#include "terrain_cones.h"
#include "canopy.h"
#include "constants.h"
#include "radiosity.h"
#include "urban.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace stream {
namespace {

constexpr double kDeg = kPi / 180.0;
constexpr int kParts = 3;          // TerrainForest.n_part
constexpr int kFacets = 10;        // TerrainForest.facet_azimuths and terrain_exchange._FACET_PHI
constexpr int kHemisphere = 9;     // _build_hemisphere(9)
constexpr int kShareTheta = 12, kSharePhi = 24;
using Vec = std::array<double, 3>;

Vec unit(double zenith, double azimuth)
{
    return {std::sin(zenith) * std::cos(azimuth), std::sin(zenith) * std::sin(azimuth), std::cos(zenith)};
}
double dot(const Vec& a, const Vec& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

void unitGauss(int n, std::vector<double>& nodes, std::vector<double>& weights)
{
    nodes.assign(n, 0.0);
    weights.assign(n, 0.0);
    for (int i = 0; i < n; ++i) {
        double x = std::cos(kPi * (i + 0.75) / (n + 0.5)), derivative = 0.0;
        for (int iteration = 0; iteration < 100; ++iteration) {
            double p0 = 1.0, p1 = x;
            for (int degree = 2; degree <= n; ++degree) {
                const double current = ((2.0 * degree - 1.0) * x * p1 - (degree - 1.0) * p0) / degree;
                p0 = p1;
                p1 = current;
            }
            derivative = n * (x * p1 - p0) / (x * x - 1.0);
            const double step = p1 / derivative;
            x -= step;
            if (std::abs(step) < 1e-15) break;
        }
        nodes[n - 1 - i] = 0.5 * (x + 1.0);
        weights[n - 1 - i] = 1.0 / ((1.0 - x * x) * derivative * derivative);
    }
}

// terrain_exchange._mount_projection（标量版）。
double mountProjection(double dh, double radius, double density, double tangent, bool outside = false)
{
    if (dh <= 0.0) return 0.0;
    double length = dh * tangent;
    if (length < radius) length = radius;
    const double gamma = std::asin(radius / length);
    if (outside && length <= radius) return 0.0;
    return density * (1.0 / std::tan(gamma) + gamma + (outside ? -kPi / 2.0 : kPi / 2.0)) * radius * radius;
}

struct HemisphereNodes {
    double tangent[kHemisphere], weight[kHemisphere], theta[kHemisphere];
    HemisphereNodes()
    {
        const double dangle = kPi / 2.0 / kHemisphere;
        for (int i = 0; i < kHemisphere; ++i) {
            const double angle = (i + 0.5) * 90.0 / kHemisphere;
            tangent[i] = std::tan(angle * kDeg);
            weight[i] = std::sin(angle * kDeg) * dangle;
            theta[i] = std::atan(tangent[i]);
        }
    }
};
const HemisphereNodes& hemisphereNodes() { static const HemisphereNodes nodes; return nodes; }

// _tilted_view_weights：坡度 beta 的面元在天顶角 theta 方向上的视角因子权重（上 / 下半球，各自归一）。
void tiltedViewWeights(double beta, const double theta[kHemisphere], double up[kHemisphere], double down[kHemisphere])
{
    for (int side = 0; side < 2; ++side) {
        double* out = side == 0 ? up : down;
        double sum = 0.0;
        for (int i = 0; i < kHemisphere; ++i) {
            const double a = std::sin(beta) * std::sin(theta[i]);
            const double b = (side == 0 ? 1.0 : -1.0) * std::cos(beta) * std::cos(theta[i]);
            const double phi0 = std::acos(std::clamp(-b / std::max(a, 1e-300), -1.0, 1.0));
            const double azimuthal = b >= a ? 2.0 * kPi * b : (b <= -a ? 0.0 : 2.0 * (b * phi0 + a * std::sin(phi0)));
            out[i] = std::sin(theta[i]) * azimuthal;
            sum += out[i];
        }
        for (int i = 0; i < kHemisphere; ++i) out[i] /= sum;
    }
}

// projection_overlap：观测与太阳投影的重叠比，两者都竖直时为 0。
double projectionOverlap(double tv, double ts, double up)
{
    const double den = tv + ts;
    const double num = std::sqrt(std::max(tv * tv + ts * ts - 2.0 * tv * ts * up, 0.0));
    return den > 0.0 ? num / den : 0.0;
}

// ---- 冠层适配（canopy_closure 的钩子） -----------------------------------------------------------------

struct CanopyAt {
    CanopyStructure structure;
    double lai = 0.0, hotspot = 0.2;
    CanopyNodes nodes;
    std::unique_ptr<HomCanopy> hom;
    bool present() const
    {
        return lai > 0.0 && !(structure.kind == CanopyKind::Crown && !(structure.crownDensity > 0.0));
    }
};

// 面元上的冠层：LAI 与树冠密度乘 scale（cos β），节点按新参数重建。
CanopyAt canopyAt(const ConeCanopy& c, double scale)
{
    CanopyAt a;
    a.structure = c.structure;
    a.lai = c.lai * scale;
    a.hotspot = c.hotspot;
    if (a.structure.kind == CanopyKind::Crown) a.structure.crownDensity *= scale;
    if (!a.present()) return a;
    if (a.structure.kind == CanopyKind::Homogeneous) a.hom = std::make_unique<HomCanopy>(a.lai);
    else a.nodes = structuredNodes(a.structure, a.lai, a.structure.kind == CanopyKind::Row ? c.rowTable : nullptr);
    return a;
}

CanopyStructure rowed(const CanopyStructure& s, double rowAzimuth)
{
    CanopyStructure t = s;
    if (t.kind == CanopyKind::Row) t.rowAzimuth = rowAzimuth;
    return t;
}

std::array<double, 4> fractionsOf(const CanopyAt& c, double v, double a, double s, double sa, double rowAzimuth)
{
    if (!c.present()) return {1.0, 0.0, 0.0, 0.0};
    const FourFractions f = structuredFractions(rowed(c.structure, rowAzimuth), c.lai, c.hotspot, v, a, s, sa);
    return {f.soilSun, f.soilShade, f.leafSun, f.leafShade};
}

std::array<double, 4> scatterOf(const CanopyAt& c, double el, double es, double v, double a, double s, double sa, double rowAzimuth)
{
    if (!c.present()) return {0.0, 0.0, 0.0, 0.0};
    if (c.hom) {
        const ThermalScatter t = homThermalScatter<double>(*c.hom, el, es, v, s);
        return {t.soilSun, t.soilShade, t.leafSun, t.leafShade};
    }
    return structuredThermalScatter(rowed(c.structure, rowAzimuth), c.nodes, c.lai, el, es, v, a, s, sa);
}

// node_radiosity.beam_response(...)[0].sum() / sky_response(...)[0].sum()：方向多次散射（单位光束二阶起 / 单位天空全阶）。
double beamMultiple(const CanopyAt& c, double rho, double tau, double soil, double v, double va, double s, double sa, double rowAzimuth)
{
    if (!c.present()) return 0.0;
    if (c.hom) {
        const auto m = homBeamMultiple<double>(*c.hom, soil, rho, tau, s, v);
        return m.canopy + m.soil;
    }
    return structuredShortwaveMultiple(rowed(c.structure, rowAzimuth), c.nodes, c.lai, rho, tau, soil, v, va, s, sa, 1.0, 0.0);
}
double skyMultiple(const CanopyAt& c, double rho, double tau, double soil, double v, double va, double rowAzimuth)
{
    if (!c.present()) return soil;
    if (c.hom) {
        const auto m = homSkyMultiple<double>(*c.hom, soil, rho, tau, v);
        return m.canopy + m.soil;
    }
    return structuredShortwaveMultiple(rowed(c.structure, rowAzimuth), c.nodes, c.lai, rho, tau, soil, v, va, 0.0, 0.0, 0.0, 1.0);
}
// [1]：全阶逃逸反照率。
double beamAlbedo(const CanopyAt& c, double rho, double tau, double soil, double s, double sa, double rowAzimuth)
{
    if (!(c.lai > 1.0e-8) || (c.structure.kind == CanopyKind::Crown && !(c.structure.crownDensity > 0.0))) return soil;
    UrbanCanopy u;
    const CanopyStructure t = rowed(c.structure, rowAzimuth);
    u.lai = c.lai;
    u.hotspot = c.hotspot;
    u.structure = &t;
    u.nodes = &c.nodes;
    return canopyBeamAlbedo(u, rho, tau, soil, s, sa);
}
double skyAlbedo(const CanopyAt& c, double rho, double tau, double soil, double rowAzimuth)
{
    if (!(c.lai > 1.0e-8) || (c.structure.kind == CanopyKind::Crown && !(c.structure.crownDensity > 0.0))) return soil;
    UrbanCanopy u;
    const CanopyStructure t = rowed(c.structure, rowAzimuth);
    u.lai = c.lai;
    u.hotspot = c.hotspot;
    u.structure = &t;
    u.nodes = &c.nodes;
    return canopySkyAlbedo(u, rho, tau, soil);
}

// ---- TerrainForest 的直接项（含光学几何收集） -----------------------------------------------------------

struct OpticalPart { double litWeight, weight; bool facet; double vza, sza, raa, va, sa, ra; };

struct DirectResult {
    std::array<double, 4> weights{};
    double leafViewGround = 0, leafViewFacet = 0;
    // optical collection
    double first[3]{};
    std::vector<OpticalPart> parts;
};

DirectResult directEmissivity(const ConeTerrain& terrain, const ConeCanopy& canopy, double Es, double Em, double vza, double vaa,
                              double sza, double saa, bool optical)
{
    DirectResult out;
    const auto& shapes = terrain.shapes();
    const int n = static_cast<int>(shapes.size());
    double raa = std::abs(vaa - saa);
    if (raa > 180.0) raa = 360.0 - raa;
    const double rd = kPi / 180.0;
    const double ui = std::cos(sza * rd), uv = std::cos(vza * rd);
    (void)uv;
    const double up = std::cos(raa * rd), tantv = std::tan(vza * rd), tants = std::tan(sza * rd);
    // PLANE surface
    double projv = 0, projs = 0, poccupied = 0;
    for (const auto& sh : shapes) {
        poccupied += sh.density * kPi * sh.radius * sh.radius;
        const double dh = sh.height;
        double l = dh * tantv;
        if (l < sh.radius) l = sh.radius;
        double gamma = std::asin(sh.radius / l);
        if (dh > 0 || l > sh.radius) projv += sh.density * (1.0 / std::tan(gamma) + gamma - kPi / 2.0) * sh.radius * sh.radius;
        l = dh * tants;
        if (l < sh.radius) l = sh.radius;
        gamma = std::asin(sh.radius / l);
        if (dh > 0 || l > sh.radius) projs += sh.density * (1.0 / std::tan(gamma) + gamma - kPi / 2.0) * sh.radius * sh.radius;
    }
    projv /= 1 - poccupied;
    projs /= 1 - poccupied;
    double overlapping = projectionOverlap(tantv, tants, up);
    double projvs = projv + projs * overlapping;
    const double pPlaneV = std::exp(-projv) * (1 - poccupied);
    const double pPlaneVSunlit = std::exp(-projvs) * (1 - poccupied);
    const double pPlaneVShaded = pPlaneV - pPlaneVSunlit;

    const CanopyAt plane = canopyAt(canopy, 1.0);
    const double rowAz = canopy.structure.rowAzimuth;
    const bool row = canopy.structure.kind == CanopyKind::Row;
    // _forest_proportions / _canopy_azimuths：垄行用绝对方位，其余用相对方位与 0。
    const auto planeFractions = row ? fractionsOf(plane, vza, vaa, sza, saa, rowAz) : fractionsOf(plane, vza, raa, sza, 0.0, rowAz);
    out.leafViewGround = planeFractions[2] + planeFractions[3];
    const double vegSun = pPlaneVSunlit * planeFractions[2];
    const double vegShade = pPlaneVSunlit * planeFractions[3] + pPlaneVShaded * (planeFractions[2] + planeFractions[3]);
    const double soilSun = pPlaneVSunlit * planeFractions[0];
    const double soilShade = pPlaneVSunlit * planeFractions[1] + pPlaneVShaded * (planeFractions[0] + planeFractions[1]);
    double opticalSlope[3]{};
    if (optical) {
        const auto c = sphericalCoefficients(sza, vza, raa);
        out.first[0] = c.sob / c.ko * vegSun;
        out.first[1] = c.sof / c.ko * vegSun;
        out.first[2] = soilSun;
        out.parts.push_back({pPlaneVSunlit, pPlaneV, false, vza, sza, raa, vaa, saa, rowAz});
    }
    const auto scat = row ? scatterOf(plane, Em, Es, vza, vaa, sza, saa, rowAz) : scatterOf(plane, Em, Es, vza, raa, sza, 0.0, rowAz);
    const double scatSun = pPlaneVSunlit * scat[2];
    const double scatShade = pPlaneVSunlit * scat[3] + pPlaneVShaded * (scat[2] + scat[3]);
    const double scatSoilSun = pPlaneVSunlit * scat[0];
    const double scatSoilShade = pPlaneVSunlit * scat[1] + pPlaneVShaded * (scat[0] + scat[1]);

    // MOUNTAIN surface
    double pMountV = 0, pMountVSunlit = 0, pMountVeg = 0, pMountSoil = 0, pMountVegSunlit = 0, pMountSoilSunlit = 0;
    double pMountScat = 0, pMountScatSunlit = 0, pMountScatSoil = 0, pMountScatSoilSunlit = 0;
    double gapShift = 0.0;
    const Vec vDir = unit(vza * rd, vaa * rd), sDir = unit(sza * rd, saa * rd);
    for (int k1 = 0; k1 < n; ++k1) {
        const auto& s1 = shapes[k1];
        const double radius1 = s1.radius, height1 = s1.height, density1 = s1.density;
        const double dheight = height1 / kParts;
        projv = projs = 0.0;
        const double alpha1 = std::atan(radius1 / height1);
        double l1v = height1 * tantv;
        if (l1v < radius1) l1v = radius1;
        const double gamma1v = std::asin(radius1 / l1v);
        double weight = 0.0;
        for (int kh = 0; kh < kParts; ++kh) {
            const double heightTemp = dheight * (kh + 0.5);
            const double r1 = (1 - heightTemp / height1) * radius1;
            const double w = r1 * kPi * dheight + r1 * 2 + dheight;
            double sumV = 0.0, sumS = 0.0;
            for (const auto& s2 : shapes) {
                const double dh = s2.height - heightTemp;
                double l = dh * tantv;
                if (l < s2.radius) l = s2.radius;
                double gamma = std::asin(s2.radius / l);
                double proj = s2.density * (1.0 / std::tan(gamma) + gamma - kPi / 2.0) * s2.radius * s2.radius;
                if (dh < 0 || l <= s2.radius) proj = 0.0;
                sumV += proj;
                l = dh * tants;
                if (l < s2.radius) l = s2.radius;
                gamma = std::asin(s2.radius / l);
                proj = s2.density * (1.0 / std::tan(gamma) + gamma - kPi / 2.0) * s2.radius * s2.radius;
                if (dh < 0 || l <= s2.radius) proj = 0.0;
                sumS += proj;
            }
            projv += sumV * w;
            projs += sumS * w;
            weight += w;
        }
        projv = projv / kParts / weight / (1 - poccupied);
        projs = projs / kParts / weight / (1 - poccupied);
        overlapping = projectionOverlap(tantv, tants, up);
        projvs = projv + projs * overlapping;
        if (k1 == 0 || projv < gapShift) {
            const double rescale = k1 == 0 ? 1.0 : std::exp(projv - gapShift);
            pMountV *= rescale; pMountVSunlit *= rescale;
            pMountVeg *= rescale; pMountSoil *= rescale;
            pMountVegSunlit *= rescale; pMountSoilSunlit *= rescale;
            pMountScat *= rescale; pMountScatSunlit *= rescale;
            pMountScatSoil *= rescale; pMountScatSoilSunlit *= rescale;
            if (optical) {
                for (double& value : opticalSlope) value *= rescale;
                for (auto& part : out.parts)
                    if (part.facet) { part.litWeight *= rescale; part.weight *= rescale; }
            }
            gapShift = projv;
        }
        const double gapvMount = std::exp(-(projv - gapShift));
        double pMountVTemp;
        if (l1v <= radius1) pMountVTemp = density1 * gapvMount * (kPi * radius1 * radius1);
        else pMountVTemp = density1 * gapvMount * ((1.0 / std::tan(gamma1v) + gamma1v + kPi / 2.0) * radius1 * radius1);
        const double mutual = std::exp(-projs * overlapping);
        const double beta1 = kPi / 2 - alpha1;
        // _self_lit_fraction(beta1, v, s)
        double litNum = 0.0, litDen = 0.0;
        for (int f = 0; f < kFacets; ++f) {
            const Vec normal = unit(beta1, f * 2.0 * kPi / kFacets);
            const double w = std::max(dot(normal, vDir), 0.0);
            litNum += w * (dot(normal, sDir) > 0.0 ? 1.0 : 0.0);
            litDen += w;
        }
        pMountV += pMountVTemp;
        pMountVSunlit += pMountVTemp * mutual * (litNum / litDen);

        // facets
        struct FacetGeometry { double weight, cosang, coss, vzaLoc, szaLoc, raaLoc, va, sa, ra; bool lit; };
        std::vector<FacetGeometry> facets;
        double cosSum = 0.0;
        for (int f = 0; f < kFacets; ++f) {
            const double phi = f * (2.0 * kPi / kFacets);
            const Vec normal = unit(beta1, phi);
            const double cosang = dot(normal, vDir), coss = dot(normal, sDir);
            if (!(cosang > 1e-9)) continue;
            Vec vt{vDir[0] - cosang * normal[0], vDir[1] - cosang * normal[1], vDir[2] - cosang * normal[2]};
            Vec st{sDir[0] - coss * normal[0], sDir[1] - coss * normal[1], sDir[2] - coss * normal[2]};
            const double cosRaa = dot(vt, st) / std::max(std::sqrt(dot(vt, vt)) * std::sqrt(dot(st, st)), 1e-12);
            FacetGeometry g;
            g.cosang = cosang;
            g.coss = coss;
            g.vzaLoc = std::min(std::acos(std::clamp(cosang, -1.0, 1.0)) / rd, 89.999);
            g.szaLoc = std::min(std::acos(std::clamp(coss, -1.0, 1.0)) / rd, 89.0);
            g.raaLoc = std::acos(std::clamp(cosRaa, -1.0, 1.0)) / rd;
            g.lit = coss > 0;
            g.va = g.raaLoc; g.sa = 0.0; g.ra = rowAz;
            if (row) {
                const Vec t1{std::cos(beta1) * std::cos(phi), std::cos(beta1) * std::sin(phi), -std::sin(beta1)};
                const Vec t2{-std::sin(phi), std::cos(phi), 0.0};
                const Vec rowDir = unit(kPi / 2, rowAz * rd);
                const double rn = dot(normal, rowDir);
                const Vec rt{rowDir[0] - rn * normal[0], rowDir[1] - rn * normal[1], rowDir[2] - rn * normal[2]};
                const auto local = [&](const Vec& w) {
                    const double angle = std::atan2(dot(w, t2), dot(w, t1)) * 180.0 / kPi;
                    double m = std::fmod(angle, 360.0);
                    if (m < 0) m += 360.0;
                    return m;
                };
                g.va = local(vt); g.sa = local(st); g.ra = local(rt);
            }
            cosSum += cosang;
            facets.push_back(g);
        }
        for (auto& g : facets) g.weight = g.cosang / cosSum;
        const double cosBeta = std::cos(beta1);
        const CanopyAt facetCanopy = canopyAt(canopy, cosBeta);
        double pcom[4]{};
        double scatVeg = 0, scatVegSun = 0, scatSoil = 0, scatSoilSun = 0;
        for (const auto& g : facets) {
            auto p = fractionsOf(facetCanopy, g.vzaLoc, g.va, g.szaLoc, g.sa, g.ra);
            if (!g.lit) { p[1] += p[0]; p[3] += p[2]; p[0] = 0.0; p[2] = 0.0; }
            for (int k = 0; k < 4; ++k) pcom[k] += p[k] * g.weight;
            if (optical) {
                const double incident = std::max(g.coss, 0.0) / ui;
                const auto c = sphericalCoefficients(g.szaLoc, g.vzaLoc, g.raaLoc);
                opticalSlope[0] += pMountVTemp * mutual * g.weight * incident * p[2] * c.sob / c.ko;
                opticalSlope[1] += pMountVTemp * mutual * g.weight * incident * p[2] * c.sof / c.ko;
                opticalSlope[2] += pMountVTemp * mutual * g.weight * incident * p[0];
                out.parts.push_back({pMountVTemp * mutual * g.weight * (g.lit ? 1.0 : 0.0) * incident, pMountVTemp * g.weight, true,
                                     g.vzaLoc, g.szaLoc, g.raaLoc, g.va, g.sa, g.ra});
            }
            const auto sc = scatterOf(facetCanopy, Em, Es, g.vzaLoc, g.va, g.szaLoc, g.sa, g.ra);
            scatVeg += (sc[2] + sc[3]) * g.weight;
            scatVegSun += sc[2] * (g.lit ? 1.0 : 0.0) * g.weight;
            scatSoil += (sc[0] + sc[1]) * g.weight;
            scatSoilSun += sc[0] * (g.lit ? 1.0 : 0.0) * g.weight;
        }
        pMountVeg += pMountVTemp * (pcom[2] + pcom[3]);
        pMountSoil += pMountVTemp * (pcom[0] + pcom[1]);
        pMountSoilSunlit += pMountVTemp * mutual * pcom[0];
        pMountVegSunlit += pMountVTemp * mutual * pcom[2];
        pMountScat += pMountVTemp * scatVeg;
        pMountScatSunlit += pMountVTemp * mutual * scatVegSun;
        pMountScatSoil += pMountVTemp * scatSoil;
        pMountScatSoilSunlit += pMountVTemp * mutual * scatSoilSun;
    }
    const double pMountVNew = 1 - pPlaneV;
    const double temp = pMountVNew / pMountV;
    const double mVegSun = pMountVegSunlit * temp, mVegShade = pMountVeg * temp - mVegSun;
    const double mSoilSun = pMountSoilSunlit * temp, mSoilShade = pMountSoil * temp - mSoilSun;
    const double mScatSun = pMountScatSunlit * temp, mScatShade = pMountScat * temp - mScatSun;
    const double mScatSoilSun = pMountScatSoilSunlit * temp, mScatSoilShade = pMountScatSoil * temp - mScatSoilSun;
    out.leafViewFacet = pMountVeg / (pMountVeg + pMountSoil);
    if (optical) {
        for (int k = 0; k < 3; ++k) out.first[k] += temp * opticalSlope[k];
        for (auto& part : out.parts)
            if (part.facet) { part.litWeight *= temp; part.weight *= temp; }
    }
    out.weights = {(soilSun + mSoilSun) * Es + scatSoilSun + mScatSoilSun, (soilShade + mSoilShade) * Es + scatSoilShade + mScatSoilShade,
                   (vegSun + mVegSun) * Em + scatSun + mScatSun, (vegShade + mVegShade) * Em + scatShade + mScatShade};
    return out;
}

}  // namespace

// ---- ConeTerrain ----------------------------------------------------------------------------------------

ConeTerrain::ConeTerrain(std::vector<ConeShape> shapes) : shapes_(std::move(shapes))
{
    if (shapes_.empty()) { problem_ = "没有锥"; return; }
    bool anyDensity = false;
    for (const auto& s : shapes_) {
        if (!(std::isfinite(s.height) && std::isfinite(s.radius) && std::isfinite(s.density)) || !(s.height > 0.0) ||
            !(s.radius > 0.0) || s.density < 0.0) {
            problem_ = "锥高、锥底半径须为正，密度不能为负";
            return;
        }
        occupied_ += s.density * kPi * s.radius * s.radius;
        anyDensity = anyDensity || s.density > 0.0;
    }
    if (!(occupied_ < 1.0)) { problem_ = "锥底覆盖 Σ density·π·radius² 须小于 1"; return; }
    flat_ = !anyDensity;
    valid_ = true;
    if (flat_) return;
    // 只保留密度为正的锥（密度 0 的锥类在 TiRT 里不贡献，但会让 log 权重为 -inf）。
    std::vector<ConeShape> kept;
    for (const auto& s : shapes_) if (s.density > 0.0) kept.push_back(s);
    shapes_ = kept;
    const auto& h = hemisphereNodes();
    // _hemisphere_sums_cached(shapes, n_part = 3)
    for (const auto& s1 : shapes_) {
        double wUp[kHemisphere], wDown[kHemisphere];
        tiltedViewWeights(std::atan(s1.height / s1.radius), h.theta, wUp, wDown);
        std::array<double, 3> upRow{}, downRow{};
        const double dheight = s1.height / kParts;
        for (int kh = 0; kh < kParts; ++kh) {
            const double ht = dheight * (kh + 0.5);
            double upSum = 0.0, downSum = 0.0;
            for (int i = 0; i < kHemisphere; ++i) {
                double proj = 0.0;
                for (const auto& s2 : shapes_)
                    if (s2.height - ht > 0) {
                        const double dh = s2.height - ht;
                        proj += mountProjection(dh, s2.radius * dh / s2.height, s2.density, h.tangent[i], true);
                    }
                upSum += std::exp(-proj) * wUp[i];
                proj = 0.0;
                for (const auto& s2 : shapes_) {
                    if (s2.height - ht < 0) proj += mountProjection(s2.height, s2.radius, s2.density, h.tangent[i]);
                    if (s2.height - ht > 0) proj += mountProjection(ht, s2.radius, s2.density, h.tangent[i]);
                }
                downSum += std::exp(-proj) * wDown[i];
            }
            upRow[kh] = upSum;
            downRow[kh] = downSum;
        }
        hemisphere_.up.push_back(upRow);
        hemisphere_.down.push_back(downRow);
    }
    // _terrain_share_geometry
    auto& sh = share_;
    for (const auto& s : shapes_)
        for (int f = 0; f < kFacets; ++f) {
            sh.normals.push_back(unit(std::atan(s.height / s.radius), f * 2.0 * kPi / kFacets));
            sh.area.push_back(s.density * kPi * s.radius * std::hypot(s.height, s.radius));
        }
    const int facets = static_cast<int>(sh.normals.size());
    const int directions = kShareTheta * kSharePhi;
    sh.seenNorm.assign(directions, std::vector<double>(facets));
    sh.recvView.assign(directions, std::vector<double>(facets));
    sh.groundWeight.assign(directions, 0.0);
    sh.facetWeight.assign(shapes_.size(), std::vector<double>(directions));
    for (int i = 0; i < kShareTheta; ++i)
        for (int j = 0; j < kSharePhi; ++j) {
            const int d = i * kSharePhi + j;
            const double theta = (i + 0.5) * kPi / kShareTheta, phi = (j + 0.5) * kPi / 12.0;
            const Vec omega = unit(theta, phi);
            double seenSum = 0.0;
            for (int f = 0; f < facets; ++f) {
                const double c = dot(omega, sh.normals[f]);
                sh.seenNorm[d][f] = std::max(-c, 0.0) * sh.area[f];
                sh.recvView[d][f] = std::max(c, 0.0);
                seenSum += sh.seenNorm[d][f];
            }
            for (int f = 0; f < facets; ++f) sh.seenNorm[d][f] /= std::max(seenSum, 1e-300);
            const double tanTheta = std::abs(std::tan(theta));
            const bool upper = theta < kPi / 2;
            double ground = 0.0;
            for (const auto& s : shapes_) ground += mountProjection(s.height, s.radius, s.density, tanTheta, true);
            const double groundHit = upper ? 1 - std::exp(-ground / (1 - occupied_)) : 0.0;
            sh.groundWeight[d] = std::max(omega[2], 0.0) * std::sin(theta) * groundHit;
            for (size_t k = 0; k < shapes_.size(); ++k) {
                const double z = shapes_[k].height / 3.0;
                double upProj = 0.0, downProj = 0.0;
                for (const auto& s2 : shapes_) {
                    if (s2.height > z)
                        upProj += mountProjection(s2.height - z, s2.radius * (s2.height - z) / s2.height, s2.density, tanTheta, true);
                    downProj += mountProjection(std::min(s2.height, z), s2.radius, s2.density, tanTheta);
                }
                sh.facetWeight[k][d] = std::sin(theta) * (upper ? 1 - std::exp(-upProj) : 1 - std::exp(-downProj));
            }
        }
}

ConeScatterTerms coneScatterTerms(const ConeTerrain& terrain, double vza, double vaa, double sza, double saa)
{
    ConeScatterTerms t;
    const auto& shapes = terrain.shapes();
    double raa = std::fmod(std::abs(vaa - saa), 360.0);
    if (raa > 180) raa = 360 - raa;
    const double rd = kPi / 180.0;
    const double up = std::cos(raa * rd), tantv = std::tan(vza * rd), tants = std::tan(sza * rd);
    double projv = 0, projs = 0, poccupied = 0;
    for (const auto& s : shapes) {
        poccupied += s.density * kPi * s.radius * s.radius;
        const double dh = s.height;
        double l = dh * tantv;
        if (l < s.radius) l = s.radius;
        double gamma = std::asin(s.radius / l);
        if (dh > 0 && l > s.radius) projv += s.density * (1.0 / std::tan(gamma) + gamma - kPi / 2.0) * s.radius * s.radius;
        l = dh * tants;
        if (l < s.radius) l = s.radius;
        gamma = std::asin(s.radius / l);
        if (dh > 0 && l > s.radius) projs += s.density * (1.0 / std::tan(gamma) + gamma - kPi / 2.0) * s.radius * s.radius;
    }
    projv /= 1 - poccupied;
    projs /= 1 - poccupied;
    const double overlapping = projectionOverlap(tantv, tants, up);
    const double projvs = projv + projs * overlapping;
    (void)projvs;
    const double pPlaneV = std::exp(-projv) * (1 - poccupied);
    const double pPlaneS = std::exp(-projs) * (1 - poccupied);
    const auto& hemisphere = terrain.hemisphere();
    double tempSv = 0.0;
    for (const auto& s : shapes) {
        double l = s.height * tantv;
        if (l < s.radius) l = s.radius;
        const double gamma = std::asin(s.radius / l);
        tempSv += s.density * (1.0 / std::tan(gamma) + gamma + kPi / 2.0) * s.radius * s.radius;
    }
    const double i0v = 1 - std::exp(-tempSv);
    std::vector<double> logWeights, upTerms, downTerms;
    for (size_t k1 = 0; k1 < shapes.size(); ++k1) {
        const auto& s1 = shapes[k1];
        const double dheight = s1.height / kParts;
        const double alpha1 = std::atan(s1.radius / s1.height);
        double l1 = s1.height * tantv;
        if (l1 < s1.radius) l1 = s1.radius;
        const double gamma1 = std::asin(s1.radius / l1);
        const double proj1 = (1.0 / std::tan(gamma1) + gamma1 + kPi / 2.0) * s1.radius * s1.radius;
        const double au = 0.5 * (1 + std::sin(alpha1)), ad = 0.5 * (1 - std::sin(alpha1));
        for (int kh = 0; kh < kParts; ++kh) {
            const double ht = dheight * (kh + 0.5);
            const double dS = s1.density * dheight * 2 * (1 - ht / s1.height) / s1.height * proj1;
            double sv = 0.0;
            for (const auto& s2 : shapes)
                if (s2.height - ht > 0) {
                    const double dh = s2.height - ht;
                    const double r2t = s2.radius * dh / s2.height;
                    double l = dh * tantv;
                    if (l < r2t) l = r2t;
                    const double gamma = std::asin(r2t / l);
                    sv += s2.density * (1.0 / std::tan(gamma) + gamma + kPi / 2.0) * r2t * r2t;
                }
            logWeights.push_back(std::log(dS) - sv);
            upTerms.push_back(au * hemisphere.up[k1][kh]);
            downTerms.push_back(ad * hemisphere.down[k1][kh]);
        }
    }
    const double maxLog = *std::max_element(logWeights.begin(), logWeights.end());
    double wSum = 0.0, euSum = 0.0, edSum = 0.0;
    for (size_t i = 0; i < logWeights.size(); ++i) {
        const double w = std::exp(logWeights[i] - maxLog);
        wSum += w;
        euSum += w * upTerms[i];
        edSum += w * downTerms[i];
    }
    double eu = euSum / wSum, ed = edSum / wSum;
    if (eu + ed > 1.0) { const double s = eu + ed; eu /= s; ed /= s; }
    double p = 1 - eu - ed;
    if (i0v == 0) p = eu = ed = 0;
    // ws
    const auto& h = hemisphereNodes();
    double num = 0.0, den = 0.0;
    for (int i = 0; i < kHemisphere; ++i) {
        double proj = 0.0;
        for (const auto& s : shapes)
            if (s.height > 0) proj += mountProjection(s.height, s.radius, s.density, h.tangent[i], true);
        const double f = std::exp(-(proj / (1 - poccupied)));
        const double cw = h.weight[i] * std::cos(std::atan(h.tangent[i]));
        num += f * cw;
        den += cw;
    }
    const double ws = (1 - num / den) * pPlaneV;
    // _terrain_sunlit_shares
    const auto& sh = terrain.share();
    const Vec v = unit(vza * rd, vaa * rd), s = unit(sza * rd, saa * rd);
    const int facets = static_cast<int>(sh.normals.size());
    const int directions = kShareTheta * kSharePhi;
    std::vector<double> facetLit(facets), lit(directions);
    for (int f = 0; f < facets; ++f) facetLit[f] = dot(sh.normals[f], s) > 0 ? 1.0 : 0.0;
    for (int d = 0; d < directions; ++d) {
        double value = 0.0;
        for (int f = 0; f < facets; ++f) value += sh.seenNorm[d][f] * facetLit[f];
        lit[d] = value;
    }
    double sww = 0.0, wTotal = 0.0;
    for (size_t k = 0; k < shapes.size(); ++k) {
        double recv[kFacets], recvSum = 0.0;
        for (int f = 0; f < kFacets; ++f) {
            const int index = static_cast<int>(k) * kFacets + f;
            recv[f] = sh.area[index] * std::max(dot(sh.normals[index], v), 0.0);
            recvSum += recv[f];
        }
        if (recvSum <= 0) continue;
        double numerator = 0.0, denominator = 0.0;
        for (int d = 0; d < directions; ++d) {
            double weight = 0.0;
            for (int f = 0; f < kFacets; ++f) weight += sh.recvView[d][static_cast<int>(k) * kFacets + f] * recv[f];
            weight *= sh.facetWeight[k][d];
            numerator += weight * lit[d];
            denominator += weight;
        }
        sww += recvSum * numerator / denominator;
        wTotal += recvSum;
    }
    sww /= wTotal;
    double gNum = 0.0, gDen = 0.0;
    for (int d = 0; d < directions; ++d) { gNum += sh.groundWeight[d] * lit[d]; gDen += sh.groundWeight[d]; }
    const double sws = gNum / gDen;
    double a = 0.0;
    for (const auto& c : shapes) a += mountProjection(c.height, c.radius, c.density, std::tan(sza * rd), true);
    const double mutualShare = a > 1e-12 ? (1 - std::exp(-a)) / a : 1.0;
    t.i0v = i0v; t.eu = eu; t.ed = ed; t.p = p; t.ws = ws; t.occupied = poccupied; t.planeView = pPlaneV;
    t.groundSunlit = pPlaneS / (1 - poccupied);
    t.sww = sww * mutualShare;
    t.sws = sws * mutualShare;
    return t;
}

std::array<double, 4> coneThermalWeights(const ConeTerrain& terrain, const ConeCanopy& canopy, double Em, double Es, double vza,
                                         double vaa, double sza, double saa)
{
    // run._surface_result：天顶角限到 [1e-3, 89.999]，天底的观测方位取太阳方位。
    const double view = std::min(std::max(std::abs(vza), 1.0e-3), 89.999);
    const double viewAzimuth = std::abs(vza) <= 1.0e-8 ? saa : vaa;
    if (terrain.flat()) {
        const CanopyAt plane = canopyAt(canopy, 1.0);
        auto f = fractionsOf(plane, view, viewAzimuth, sza, saa, canopy.structure.rowAzimuth);
        const auto sc = scatterOf(plane, Em, Es, view, viewAzimuth, sza, saa, canopy.structure.rowAzimuth);
        return {f[0] * Es + sc[0], f[1] * Es + sc[1], f[2] * Em + sc[2], f[3] * Em + sc[3]};
    }
    const DirectResult direct = directEmissivity(terrain, canopy, Es, Em, view, viewAzimuth, sza, saa, false);
    // calculate_component_scatter_emissivity
    const ConeScatterTerms t = coneScatterTerms(terrain, view, viewAzimuth, sza, saa);
    double beta = 0.0;
    for (const auto& s : terrain.shapes()) beta += std::atan(s.height / s.radius);
    beta /= static_cast<double>(terrain.shapes().size());
    std::vector<double> mu, w;
    unitGauss(4, mu, w);
    const double rel[6] = {0, 60, 120, 180, 120, 60};
    const bool row = canopy.structure.kind == CanopyKind::Row;
    const auto hemispherical = [&](double scale, double& gap, double& soilLit, double& leafLit) {
        const CanopyAt c = canopyAt(canopy, scale);
        double g = 0, s0 = 0, s1 = 0, l0 = 0, l1 = 0;
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 6; ++j) {
                const double wt = w[i] * mu[i] / 6.0 * 2.0;
                const double zen = std::acos(mu[i]) * 180.0 / kPi;
                const double sz = std::min(sza, 89.0);
                const auto p = row ? fractionsOf(c, zen, saa + rel[j], sz, saa, canopy.structure.rowAzimuth)
                                   : fractionsOf(c, zen, rel[j], sz, 0.0, canopy.structure.rowAzimuth);
                g += wt * (p[0] + p[1]);
                s0 += wt * p[0];
                s1 += wt * (p[0] + p[1]);
                l0 += wt * p[2];
                l1 += wt * (p[2] + p[3]);
            }
        gap = g;
        soilLit = s0 / std::max(s1, 1e-12);
        leafLit = l0 / std::max(l1, 1e-12);
    };
    double Gg, sigS, sigL, Gf, dummy1, dummy2;
    hemispherical(1.0, Gg, sigS, sigL);
    hemispherical(std::cos(beta), Gf, dummy1, dummy2);
    const double rhoF = direct.leafViewFacet * (1 - Em) + (1 - direct.leafViewFacet) * (1 - Es);
    const double rhoG = direct.leafViewGround * (1 - Em) + (1 - direct.leafViewGround) * (1 - Es);
    const double xff = t.p * t.i0v * rhoF, xfg = t.ws * rhoG, xgf = t.ed * t.i0v * rhoF;
    const double litF = xff * t.sww + xfg * t.sws, litG = xgf * t.groundSunlit;
    const double soil = Es * (Gf * (xff + xfg) + Gg * xgf);
    const double soilSun = Es * sigS * (Gf * litF + Gg * litG);
    const double leaf = Em * ((1 - Gf) * (xff + xfg) + (1 - Gg) * xgf);
    const double leafSun = Em * sigL * ((1 - Gf) * litF + (1 - Gg) * litG);
    std::array<double, 4> scatter{soilSun, soil - soilSun, leafSun, leaf - leafSun};
    const double directSum = direct.weights[0] + direct.weights[1] + direct.weights[2] + direct.weights[3];
    const double budget = std::max(0.0, 1.0 - directSum);
    const double scatterSum = scatter[0] + scatter[1] + scatter[2] + scatter[3];
    if (scatterSum > budget) for (double& value : scatter) value *= budget / scatterSum;
    std::array<double, 4> result;
    for (int k = 0; k < 4; ++k) result[k] = direct.weights[k] + scatter[k];
    return result;
}

double coneReflectance(const ConeTerrain& terrain, const ConeCanopy& canopy, double rho, double tau, double soil, double vza,
                       double vaa, double sza, double saa, double diffuse, bool sunlit)
{
    const double rowAz = canopy.structure.rowAzimuth;
    if (terrain.flat()) {
        // canopy_closure.reflectance（没有锥）。
        CanopyStructure s = canopy.structure;
        const CanopyAt plane = canopyAt(canopy, 1.0);
        return structuredReflectance(s, plane.nodes, canopy.lai, canopy.hotspot, rho, tau, soil, vza, vaa, sza, saa, diffuse, sunlit);
    }
    const double view = std::min(std::max(std::abs(vza), 1.0e-3), 89.999);
    const double viewAzimuth = std::abs(vza) <= 1.0e-8 ? saa : vaa;
    // 光学用 Es = Em = 1 收集几何（optical_terrain_standard：set_spectral_input(1, 1)）；树冠以外 forestshape 的密度不用。
    const DirectResult geometry = directEmissivity(terrain, canopy, 1.0, 1.0, view, viewAzimuth, sza, saa, true);
    const double beam = sunlit ? 1.0 - diffuse : 0.0;
    const double f = diffuse;
    const double first = geometry.first[0] * rho + geometry.first[1] * tau + geometry.first[2] * soil;
    const ConeScatterTerms terms = coneScatterTerms(terrain, view, viewAzimuth, sza, saa);
    const double skyGround = terms.planeView > 0 ? 1.0 - terms.ws / terms.planeView : 0.0;
    double beta = 0.0;
    for (const auto& s : terrain.shapes()) beta += std::atan(s.height / s.radius);
    beta /= static_cast<double>(terrain.shapes().size());
    const double cosine = std::cos(beta);
    const CanopyAt plane = canopyAt(canopy, 1.0), facet = canopyAt(canopy, cosine);
    double canopyTerm = 0.0;
    for (const auto& part : geometry.parts) {
        const CanopyAt& c = part.facet ? facet : plane;
        if (beam && part.litWeight > 0.0)
            canopyTerm += beam * part.litWeight * beamMultiple(c, rho, tau, soil, part.vza, part.va, part.sza, part.sa, part.ra);
        if (f && part.weight > 0.0)
            canopyTerm += f * part.weight * (part.facet ? terms.eu : skyGround) *
                          skyMultiple(c, rho, tau, soil, part.vza, part.va, part.ra);
    }
    // _facet_sources：照亮的面元的平均光束反照率（未做方位旋转的垄行走向，与 TiRT 相同）与天空反照率。
    double facetBeam = 0.0;
    int litFacets = 0;
    const double slope = beta * 180.0 / kPi;
    for (int k = 0; k < kFacets; ++k) {
        const double aspect = k * 360.0 / kFacets;
        const SlopeDirection local = slopeDirection(sza, saa, slope, aspect);
        if (!local.facing) continue;
        const double incident = std::cos(local.zenith * kDeg) / std::cos(sza * kDeg);
        facetBeam += incident * beamAlbedo(facet, rho, tau, soil, std::min(local.zenith, 89.0), local.azimuth, rowAz);
        ++litFacets;
    }
    facetBeam = litFacets ? facetBeam / litFacets : 0.0;
    const double facetAlbedo = skyAlbedo(facet, rho, tau, soil, rowAz);
    const double groundBeam = beamAlbedo(plane, rho, tau, soil, std::min(sza, 89.0), saa, rowAz);
    const double groundAlbedo = skyAlbedo(plane, rho, tau, soil, rowAz);
    const double xff = terms.p * terms.i0v * facetAlbedo, xfg = terms.ws * groundAlbedo, xgf = terms.ed * terms.i0v * facetAlbedo;
    double terrainTerm = beam * ((xff * terms.sww + xfg * terms.sws) * facetBeam + xgf * terms.groundSunlit * groundBeam);
    terrainTerm += f * ((xff + xfg) * terms.eu * facetAlbedo + xgf * skyGround * groundAlbedo);
    return beam * first + canopyTerm + terrainTerm;
}

ConeEnergyGeometry coneEnergyGeometry(const ConeShape& shape, double sza, double saa)
{
    ConeEnergyGeometry g;
    const double cosine = std::max(std::cos(sza * kDeg), 0.0);
    const bool compound = shape.density > 0.0 && shape.height > 0.0;
    g.compound = compound;
    if (!compound) {
        g.count = 1;
        g.area[0] = 1.0;
        g.visibility[0] = 1.0;
        g.sky[0] = 1.0;
    } else {
        const double occupied = shape.density * kPi * shape.radius * shape.radius;
        const double beta = std::atan2(shape.height, shape.radius) * 180.0 / kPi;
        const double cb = std::cos(beta * kDeg);
        g.count = 13;
        g.area[0] = 1 - occupied;
        for (int k = 1; k < 13; ++k) { g.area[k] = occupied / cb / 12; g.slope[k] = beta; g.aspect[k] = (k - 1) * 30.0; }
        const double tangent = std::tan(std::min(std::max(sza, 0.0), 89.99) * kDeg);
        const double shadow = mountProjection(shape.height, shape.radius, shape.density, tangent, true);
        g.visibility[0] = std::exp(-shadow / (1 - occupied));
        for (int k = 1; k < 13; ++k) g.visibility[k] = shadow > 1e-12 ? -std::expm1(-shadow) / shadow : 1.0;
        std::vector<double> mu, w;
        unitGauss(12, mu, w);
        double groundSky = 0.0;
        for (int i = 0; i < 12; ++i)
            groundSky += 2 * mu[i] * w[i] *
                         std::exp(-mountProjection(shape.height, shape.radius, shape.density, std::sqrt(1 - mu[i] * mu[i]) / mu[i], true) /
                                  (1 - occupied));
        const ConeTerrain one({shape});
        const auto& up = one.hemisphere().up[0];
        const double facetSky = (1 + cb) / 2 * ((up[0] + up[1] + up[2]) / 3.0);
        double blocked[13];
        for (int k = 0; k < 13; ++k) blocked[k] = g.area[k] * (1 - (k == 0 ? groundSky : facetSky));
        double exchange[13][13]{}, total = 0.0, areaSum = 0.0;
        for (int k = 0; k < 13; ++k) areaSum += g.area[k];
        for (int i = 0; i < 13; ++i)
            for (int j = 0; j < 13; ++j) { exchange[i][j] = i == j ? 0.0 : blocked[i] * blocked[j]; total += exchange[i][j]; }
        const double target = areaSum - 1.0;
        bool fallback = false;
        for (int i = 0; i < 13; ++i) {
            double row = 0.0;
            for (int j = 0; j < 13; ++j) { exchange[i][j] *= target / std::max(total, 1e-300); row += exchange[i][j]; }
            if (row > g.area[i]) fallback = true;
        }
        if (fallback) {
            total = 0.0;
            for (int i = 0; i < 13; ++i)
                for (int j = 0; j < 13; ++j) { exchange[i][j] = i == j ? 0.0 : g.area[i] * g.area[j]; total += exchange[i][j]; }
            for (int i = 0; i < 13; ++i)
                for (int j = 0; j < 13; ++j) exchange[i][j] *= target / total;
        }
        for (int i = 0; i < 13; ++i) {
            double row = 0.0;
            for (int j = 0; j < 13; ++j) { g.factors[i][j] = exchange[i][j] / g.area[i]; row += g.factors[i][j]; }
            g.sky[i] = 1 - row;
        }
    }
    for (int k = 0; k < g.count; ++k) {
        const SlopeDirection local = slopeDirection(sza, saa, g.slope[k], g.aspect[k]);
        g.localZenith[k] = local.zenith;
        g.localAzimuth[k] = local.azimuth;
        g.visibility[k] *= local.facing && sza < 90.0 ? 1.0 : 0.0;
        g.direct[k] = std::max(std::cos(local.zenith * kDeg), 0.0) * g.visibility[k] / std::max(cosine, 1e-8);
    }
    if (cosine <= 0.0) {
        for (int k = 0; k < g.count; ++k) g.direct[k] = 0.0;
    } else if (compound) {
        double sum = 0.0;
        for (int k = 0; k < g.count; ++k) sum += g.area[k] * g.direct[k];
        for (int k = 0; k < g.count; ++k) g.direct[k] /= std::max(sum, 1e-12);
    }
    return g;
}

}  // namespace stream
