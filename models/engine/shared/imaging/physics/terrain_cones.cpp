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
#include "pixel_kernels.h"
#include "canopy.h"
#include "constants.h"
#include "radiosity.h"
#include "urban.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <memory>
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

// 将弧度制天顶角和方位角转成单位方向向量。
Vec unit(double zenith, double azimuth)
{
    return {std::sin(zenith) * std::cos(azimuth), std::sin(zenith) * std::sin(azimuth), std::cos(zenith)};
}
// 由方向内积求投影余弦。
double dot(const Vec& a, const Vec& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

// 生成映射到单位区间的高斯积分节点与权重。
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
    // 构造半球积分所用的角度网格和权重。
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
// 复用静态半球节点，避免逐像元重新离散。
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
        if (sum > 0.0) {
            for (int i = 0; i < kHemisphere; ++i) out[i] /= sum;
        } else {
            // 缓坡（β ≤ 7.5°）下半球可见方向全部集中在近地平线（θ > 82.5°），离散求积和为 0；
            // 退回到最接近地平线（下半球）或天顶（上半球）的节点，避免 0/0 传播 NaN。
            for (int i = 0; i < kHemisphere; ++i) out[i] = 0.0;
            out[side == 0 ? 0 : kHemisphere - 1] = 1.0;
        }
    }
}

}  // namespace

// ---- ConeTerrain ----------------------------------------------------------------------------------------

// 检查锥群尺寸和占地率，再缓存可见性与交换几何。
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
    if (flat_) { packKernel(); return; }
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
            // A4-1：缓坡（β ≤ 7.5°）时 groundHit 在 12×24 个方向上全为 0（tan 82.5° · tan β ≤ 1），这里保持 TiRT 的离散权重不变；
            // 零分母在单源核 px_coneScatterTerms（pixel_cones.h）里回退平地等价受光份额，CPU / GPU 同一处理。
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
    packKernel();
}

// 将锥群装入 CPU 单源核表，超出支持范围时记录原因。
void ConeTerrain::packKernel()
{
    if (!packConeTerrain(*this, kernel_, true, kCpuConeShapes)) {
        valid_ = false;
        problem_ = "锥类超过 " + std::to_string(kCpuConeShapes) + " 个（统计锥单源核的上限）";
        kernel_.clear();
    }
}

// 组合观测和光照方向得到地形散射项；平地不增加锥体贡献。
ConeScatterTerms coneScatterTerms(const ConeTerrain& terrain, double vza, double vaa, double sza, double saa)
{
    ConeScatterTerms result;
    if (!terrain.valid() || terrain.flat()) return result;
    const pxd::PxConeTerms t = pxd::px_coneScatterTerms(terrain.kernelTable().data(), vza, vaa, sza, saa);
    result.i0v = t.i0v;
    result.eu = t.eu;
    result.ed = t.ed;
    result.p = t.p;
    result.ws = t.ws;
    result.occupied = t.occupied;
    result.planeView = t.planeView;
    result.groundSunlit = t.groundSunlit;
    result.sww = t.sww;
    result.sws = t.sws;
    return result;
}

// terrain_forest 的四组分有效发射率（pixel_cones.h px_coneThermalWeights：直接项 + 冠层散射 + 地形交换，能量预算截断）。
std::array<double, 4> coneThermalWeights(const ConeTerrain& terrain, const ConeCanopy& canopy, double Em, double Es, double vza,
                                         double vaa, double sza, double saa)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    if (!terrain.valid()) return {nan, nan, nan, nan};
    const pxd::PxFour w = pxd::px_coneThermalWeights(terrain.kernelTable().data(), pixelConeCanopy(canopy), Em, Es, vza, vaa, sza, saa);
    return {w.soilSun, w.soilShade, w.leafSun, w.leafShade};
}

// optical_terrain_standard.reflectance（pixel_cones.h px_coneReflectance）。
double coneReflectance(const ConeTerrain& terrain, const ConeCanopy& canopy, double rho, double tau, double soil, double vza,
                       double vaa, double sza, double saa, double diffuse, bool sunlit)
{
    if (!terrain.valid()) return std::numeric_limits<double>::quiet_NaN();
    return pxd::px_coneReflectance(terrain.kernelTable().data(), pixelConeCanopy(canopy), rho, tau, soil, vza, vaa, sza, saa, diffuse,
                                   sunlit);
}

// 2026-12-12（像元 EB 的 GPU 版本）：面元群的面积、坡度、坡向、交换因子与天空视角只取决于锥形（与太阳无关），按锥形缓存
// （每线程一份，锥形逐位相同才命中）；原来每个像元时次都重建一个 ConeTerrain（约 45 µs）。结果逐位不变。
struct ConeShapePart {
    ConeShape shape;
    double area[13]{}, slope[13]{}, aspect[13]{}, factors[13][13]{}, sky[13]{};
};

// 按锥形参数在线程内复用几何分量，避免并行写入冲突。
const ConeShapePart& coneShapePart(const ConeShape& shape)
{
    thread_local std::vector<std::unique_ptr<ConeShapePart>> cache;
    for (const auto& item : cache)
        if (item->shape.height == shape.height && item->shape.radius == shape.radius && item->shape.density == shape.density) return *item;
    auto part = std::make_unique<ConeShapePart>();
    part->shape = shape;
    auto& g = *part;
    const double occupied = shape.density * kPi * shape.radius * shape.radius;
    const double beta = std::atan2(shape.height, shape.radius) * 180.0 / kPi;
    const double cb = std::cos(beta * kDeg);
    g.area[0] = 1 - occupied;
    for (int k = 1; k < 13; ++k) { g.area[k] = occupied / cb / 12; g.slope[k] = beta; g.aspect[k] = (k - 1) * 30.0; }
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
    cache.push_back(std::move(part));
    return *cache.back();
}

// 由太阳位置和锥群参数计算能量平衡的受光几何。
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
        const ConeShapePart& part = coneShapePart(shape);
        g.count = 13;
        for (int k = 0; k < 13; ++k) {
            g.area[k] = part.area[k];
            g.slope[k] = part.slope[k];
            g.aspect[k] = part.aspect[k];
            g.sky[k] = part.sky[k];
            for (int j = 0; j < 13; ++j) g.factors[k][j] = part.factors[k][j];
        }
        const double tangent = std::tan(std::min(std::max(sza, 0.0), 89.99) * kDeg);
        const double shadow = mountProjection(shape.height, shape.radius, shape.density, tangent, true);
        g.visibility[0] = std::exp(-shadow / (1 - occupied));
        for (int k = 1; k < 13; ++k) g.visibility[k] = shadow > 1e-12 ? -std::expm1(-shadow) / shadow : 1.0;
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
