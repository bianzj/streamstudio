// ==========================================================================
// 文件：urban_energy.cpp
// 功能：城市能量平衡（声明与约定见 urban_energy.h）。辐射收支与 TiRT 逐句对应
//       （urban_energy.py、tirteb_radiation）；空气动力阻抗与围护结构室内边界 2026-12-08 起按统一公式规范
//       （scratch/param-audit/formula-spec.md §1.3、§1.6、§1.7、§1.18，共用库 shared/physics/unified_exchange.h）计算，
//       有意偏离 TiRT（aerodynamic.py 城市分支、heat_conduction.implicit_profile 的 Dirichlet 室内边界）；
//       evapo.urban_evapotranspiration、eb.rebalance_urban 的迭代控制沿用（温度、阵风与 1/L 联合松弛迭代）。
// ==========================================================================

#include "urban_energy.h"
#include "../shared/imaging/physics/constants.h"
#include "../shared/imaging/physics/radiosity.h"
#include "../shared/physics/unified_exchange.h"  // 2026-12-08 公式统一（规范 §0）

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>

namespace stream {
namespace ue = stream::unified;
namespace {

constexpr double kDeg = kPi / 180.0;
constexpr double kG = kLeafProjection;  // 2026-12-08: single definition in physics/constants.h
constexpr double kCP = 1004.0;
constexpr double kMAir = 28.96, kMH2O = 18.0;
constexpr double kKappa = 0.4;
constexpr double kNewtonRelax = 0.8;     // eb.WC
constexpr double kMaxStep = 5.0;         // eb.MAX_TEMPERATURE_STEP
// 2026-12-08 公式统一（规范 §1.7）：路面动量粗糙度 z0 = 0.05 m（TEB，Masson 2000 的 z0_road）。
constexpr double kRoadRoughness = 0.05;

double obstructionDepth(const UrbanBuilding& b, double zenith, double azimuth, double origin = 0.0)
{
    const double relative = (azimuth - b.azimuth) * kDeg;
    const double cross = b.length * std::abs(std::cos(relative)) + b.width * std::abs(std::sin(relative));
    return b.density * std::max(b.height - origin, 0.0) * std::tan(zenith * kDeg) * cross;
}

// 小型稠密线性方程组（列选主元）。
void solveDense(double a[5][5], double b[5], int n)
{
    for (int column = 0; column < n; ++column) {
        int pivot = column;
        for (int row = column + 1; row < n; ++row)
            if (std::abs(a[row][column]) > std::abs(a[pivot][column])) pivot = row;
        if (pivot != column) {
            for (int k = 0; k < n; ++k) std::swap(a[column][k], a[pivot][k]);
            std::swap(b[column], b[pivot]);
        }
        if (std::abs(a[column][column]) < 1e-300) continue;
        for (int row = column + 1; row < n; ++row) {
            const double factor = a[row][column] / a[column][column];
            for (int k = column; k < n; ++k) a[row][k] -= factor * a[column][k];
            b[row] -= factor * b[column];
        }
    }
    for (int row = n - 1; row >= 0; --row) {
        if (std::abs(a[row][row]) < 1e-300) continue;
        double value = b[row];
        for (int k = row + 1; k < n; ++k) value -= a[row][k] * b[k];
        b[row] = value / a[row][row];
    }
}

// 街道植被的节点算子：hom3（HomCanopy）或 row3 / crown2（CanopyNodes），加上 tirteb_radiation._layout 的布局。
struct CanopyOp {
    bool present = false, hom = false;
    int n = 0, states = 0;
    bool soil[3]{};
    int down[3]{};
    double capacity[3]{}, escape[3]{};
    double beam[3]{}, soilArea[3]{}, leafArea[3]{}, sunArea[3]{}, planeSun[3]{};
    std::unique_ptr<HomCanopy> homNodes;
    const CanopyNodes* nodes = nullptr;

    void absorbed(double soilAlbedo, double rho, double tau, const double arrivals[6], const double* sources, double first[3],
                  double total[3]) const
    {
        for (int k = 0; k < 3; ++k) first[k] = total[k] = 0.0;
        if (hom) {
            double s[kHomStates]{};
            if (sources) for (int k = 0; k < kHomStates; ++k) s[k] = sources[k];
            homAbsorbed<double>(*homNodes, soilAlbedo, rho, tau, arrivals, sources ? s : nullptr, first, total);
        } else {
            structuredAbsorbed(*nodes, soilAlbedo, rho, tau, arrivals, sources, first, total);
        }
    }
    void skyArrivals(double out[6]) const
    {
        for (int k = 0; k < 6; ++k) out[k] = 0.0;
        double sum = 0.0;
        for (int i = 0; i < n; ++i) sum += escape[i] * capacity[i];
        if (!(sum > 0.0)) return;
        for (int i = 0; i < n; ++i) out[2 * i + 1] = escape[i] * capacity[i] / sum;
    }
    void beamArrivals(double out[6]) const
    {
        for (int k = 0; k < 6; ++k) out[k] = 0.0;
        for (int i = 0; i < n; ++i) out[2 * i + 1] = beam[i];
    }
    // node_radiosity.Nodes.emission：per-node 发射功率（每单位地面）→ 各状态的离开功率。
    void emission(const double power[3], double out[5]) const
    {
        for (int k = 0; k < 5; ++k) out[k] = 0.0;
        for (int i = 0; i < n; ++i) {
            if (soil[i]) out[i] += power[i];
            else { out[i] += 0.5 * power[i]; out[down[i]] += 0.5 * power[i]; }
        }
    }
    // tirteb_radiation._means：各节点的值除以面积，按光照 / 阴影面积加权平均到土壤或叶片。
    void means(const double perNode[3], bool soilMask, double& sunlit, double& shaded) const
    {
        const double* area = soilMask ? soilArea : leafArea;
        const auto mean = [&](bool sunPart) {
            double weights[3]{}, sum = 0.0;
            for (int i = 0; i < n; ++i)
                if (soil[i] == soilMask) { weights[i] = sunPart ? sunArea[i] : area[i] - sunArea[i]; sum += weights[i]; }
            if (sum <= 1.0e-12) {
                sum = 0.0;
                for (int i = 0; i < n; ++i) { weights[i] = soil[i] == soilMask ? area[i] : 0.0; sum += weights[i]; }
            }
            double value = 0.0;
            if (!(sum > 0.0)) return value;
            for (int i = 0; i < n; ++i)
                if (soil[i] == soilMask && area[i] > 0.0) value += perNode[i] / area[i] * (weights[i] / sum);
            return value;
        };
        sunlit = mean(true);
        shaded = mean(false);
    }
};

CanopyOp makeCanopy(const UrbanCanopy& c, double sza, double saa, bool lit, double buildingSun)
{
    CanopyOp op;
    if (!c.present()) return op;
    op.present = true;
    const bool structured = c.structure && c.structure->structured() && c.nodes && c.nodes->count >= 2;
    const bool beamOn = lit && sza < 90.0;
    if (structured) {
        op.nodes = c.nodes;
        op.n = c.nodes->count;
        op.states = c.nodes->states;
        for (int i = 0; i < op.n; ++i) {
            op.soil[i] = c.nodes->soil[i];
            op.down[i] = c.nodes->down[i];
            op.capacity[i] = c.nodes->capacity[i];
            op.escape[i] = c.nodes->escape[i];
        }
        const StructuredLayout layout = structuredLayout(*c.structure, *c.nodes, c.lai, sza, saa, beamOn);
        for (int i = 0; i < op.n; ++i) {
            op.beam[i] = layout.beam[i];
            op.soilArea[i] = layout.soilArea[i];
            op.leafArea[i] = layout.leafArea[i];
            op.planeSun[i] = layout.sunlitArea[i];
            op.sunArea[i] = layout.sunlitArea[i] * buildingSun;
        }
        return op;
    }
    op.hom = true;
    op.homNodes = std::make_unique<HomCanopy>(c.lai);
    const HomCanopy& nodes = *op.homNodes;
    op.n = kHomNodes;
    op.states = kHomStates;
    for (int i = 0; i < kHomNodes; ++i) {
        op.soil[i] = nodes.soil[i];
        op.down[i] = nodes.down[i];
        op.capacity[i] = nodes.capacity[i];
        op.escape[i] = nodes.escape[i];
    }
    if (beamOn) nodes.split(std::min(sza, 89.9), op.beam);
    const double extinction = kG / std::cos(std::min(sza, 85.0) * kDeg);
    for (int i = 0; i < kHomNodes; ++i) {
        if (op.soil[i]) {
            op.soilArea[i] = op.capacity[i];
            op.planeSun[i] = std::min(op.beam[i], op.soilArea[i]);
        } else {
            op.leafArea[i] = op.capacity[i] / (4.0 * kG);
            op.planeSun[i] = std::min(op.beam[i] / extinction, op.leafArea[i]);
        }
        op.sunArea[i] = op.planeSun[i] * buildingSun;
    }
    return op;
}

// urban_energy._facade_means：照亮 / 未照亮墙面按面积加权平均。
void facadeMeans(const UrbanGeometry& g, const double values[4], double& sunlit, double& shaded)
{
    const auto mean = [&](bool sun) {
        double weights[4], sum = 0.0;
        for (int k = 0; k < 4; ++k) { weights[k] = g.walls[k] * (g.sun[k] == sun ? 1.0 : 0.0); sum += weights[k]; }
        if (sum <= 1.0e-14) { sum = 0.0; for (int k = 0; k < 4; ++k) { weights[k] = g.walls[k]; sum += weights[k]; } }
        if (!(sum > 0.0)) return 0.25 * (values[0] + values[1] + values[2] + values[3]);
        double value = 0.0;
        for (int k = 0; k < 4; ++k) value += values[k] * (weights[k] / sum);
        return value;
    };
    sunlit = mean(true);
    shaded = mean(false);
}

// 墙面-街道交换：矩阵、天空视角与面积（墙面积为 0 时没有交换，天空视角为 1）。
void exchangeOf(const UrbanEnergySetup& s, double factors[5][5], double sky[5])
{
    for (int i = 0; i < 5; ++i) { sky[i] = 1.0; for (int j = 0; j < 5; ++j) factors[i][j] = 0.0; }
    if (!s.exchange.ok) return;
    double wallMin = 1e300;
    for (const double w : s.exchange.wallAreas) wallMin = std::min(wallMin, w);
    if (!(wallMin > 1.0e-14)) return;
    for (int i = 0; i < 5; ++i) {
        sky[i] = s.exchange.sky[i];
        for (int j = 0; j < 5; ++j) factors[i][j] = s.exchange.matrix[i][j];
    }
}

// 2026-12-08 公式统一（规范 §1.1、§1.5）：原来这里自带的 Stability（aerodynamic._stability_functions 副本）与
// bulkResistance（energy.cpp 同式的独立副本）已删除，阻抗与稳定度全部调用 shared/physics/unified_exchange.h。

// heat_conduction.implicit_profile 的内部节点后向 Euler；表面为 Dirichlet（给定表面温度）。
// 2026-12-08 公式统一（规范 §1.18）：室内边界由 Dirichlet（最后一个节点 = 室内温度）改为 Robin：最后一个节点是
// 内表面温度（半个控制体储热），q_in = h_in·(T_n − T_indoor)，h_in = 7.69 W m-2 K-1（ISO 6946 Rsi = 0.13）。
std::vector<double> implicitProfile(const std::vector<double>& old, double surface, double indoor, double conductivity,
                                    double capacity, double dz, double dt, double indoorHeatTransferCoefficient)
{
    const int count = static_cast<int>(old.size()) - 1;  // unknown nodes 1..count (count = inner surface)
    if (count <= 0) return {surface};
    const double ratio = conductivity * dt / (capacity * dz * dz);
    const double robin = 2.0 * std::max(indoorHeatTransferCoefficient, 0.0) * dt / (capacity * dz);
    std::vector<double> lower(count, -ratio), diagonal(count, 1.0 + 2.0 * ratio), upper(count, -ratio), rhs(old.begin() + 1, old.end());
    rhs[0] += ratio * surface;
    lower[0] = 0.0;
    // inner surface (half cell): (1 + 2r + b) T_n − 2r T_{n−1} = T_n^old + b T_indoor
    diagonal[count - 1] = 1.0 + 2.0 * ratio + robin;
    if (count >= 2) lower[count - 1] = -2.0 * ratio;
    else rhs[0] += ratio * surface;  // single node: its link to the given surface is 2r as well
    upper[count - 1] = 0.0;
    rhs[count - 1] += robin * indoor;
    for (int i = 1; i < count; ++i) {
        const double multiplier = lower[i] / diagonal[i - 1];
        diagonal[i] -= multiplier * upper[i - 1];
        rhs[i] -= multiplier * rhs[i - 1];
    }
    std::vector<double> result(count);
    result[count - 1] = rhs[count - 1] / diagonal[count - 1];
    for (int i = count - 2; i >= 0; --i) result[i] = (rhs[i] - upper[i] * result[i + 1]) / diagonal[i];
    std::vector<double> profile;
    profile.reserve(count + 1);
    profile.push_back(surface);
    profile.insert(profile.end(), result.begin(), result.end());
    return profile;
}

}  // namespace

UrbanGeometry urbanGeometry(const UrbanEnergySetup& s, double sza, double saa, bool litSurface)
{
    UrbanGeometry g;
    const auto& b = s.building;
    g.roof = b.footprint();
    g.ground = 1.0 - g.roof;
    const double sides[4] = {b.length, b.width, b.length, b.width};
    for (int k = 0; k < 4; ++k) { g.walls[k] = b.density * b.height * sides[k]; g.wallSum += g.walls[k]; }
    g.lit = litSurface && sza < 90.0;
    double incidence[4];
    double projected = 0.0;
    for (int k = 0; k < 4; ++k) {
        incidence[k] = std::max(std::cos((saa - b.azimuth - k * 90.0) * kDeg), 0.0);
        g.sun[k] = g.lit && sza > 1.0e-10 ? incidence[k] > 1.0e-12 : false;
        projected += g.walls[k] * incidence[k];
    }
    g.buildingSun = g.lit ? std::exp(-obstructionDepth(b, std::min(sza, 89.9), saa)) : 0.0;
    for (int k = 0; k < 4; ++k) g.beam[k] = projected > 0.0 ? g.ground * (1.0 - g.buildingSun) * incidence[k] / projected : 0.0;
    double illuminated = 0.0;
    for (int k = 0; k < 4; ++k) illuminated += g.sun[k] ? g.walls[k] : 0.0;
    g.wallSunlitFraction = g.wallSum > 0.0 ? illuminated / g.wallSum : 0.0;
    return g;
}

UrbanShortwave urbanShortwave(const UrbanEnergySetup& s, const std::vector<double>& beamBins, const std::vector<double>& diffuseBins,
                              const std::vector<double>& photon, const std::vector<float>& leafRho,
                              const std::vector<float>& leafTau, double sza, double saa, bool litSurface)
{
    UrbanShortwave out;
    const UrbanGeometry g = urbanGeometry(s, sza, saa, litSurface);
    const CanopyOp canopy = makeCanopy(s.canopy, sza, saa, g.lit, g.buildingSun);
    double factors[5][5], sky[5];
    exchangeOf(s, factors, sky);
    const double areas[5] = {g.ground, g.walls[0], g.walls[1], g.walls[2], g.walls[3]};
    // 平面街道冠层的场景权重（pipeline 用 tirteb_radiation.flux_weights：不含建筑阴影）。
    if (canopy.present) {
        for (int i = 0; i < canopy.n; ++i) (canopy.soil[i] ? out.soilSunlitFraction : out.laiSunlit) += canopy.planeSun[i];
    } else {
        out.soilSunlitFraction = g.lit ? 1.0 : 0.0;
    }
    double skyArr[6], beamArr[6];
    if (canopy.present) { canopy.skyArrivals(skyArr); canopy.beamArrivals(beamArr); }
    double soilSun = 0.0, leafSun = 0.0;
    for (int i = 0; i < canopy.n; ++i) (canopy.soil[i] ? soilSun : leafSun) += canopy.sunArea[i];
    const double rr = std::clamp(s.roofReflectance, 0.0, 1.0), rw = std::clamp(s.wallReflectance, 0.0, 1.0);
    const double rs = std::clamp(s.streetReflectance, 0.0, 1.0);
    const size_t bins = std::min(beamBins.size(), diffuseBins.size());
    for (size_t bin = 0; bin < bins; ++bin) {
        const double beam = g.lit ? std::max(beamBins[bin], 0.0) : 0.0;
        const double diffuse = std::max(diffuseBins[bin], 0.0);
        const double lr = bin < leafRho.size() ? std::clamp(static_cast<double>(leafRho[bin]), 0.0, 1.0) : 0.0;
        const double lt = bin < leafTau.size() ? std::min(std::clamp(static_cast<double>(leafTau[bin]), 0.0, 1.0), 1.0 - lr) : 0.0;
        double skyAbs[3]{}, firstAbs[3]{}, scatterAbs[3]{};
        int nodes = 1;
        if (canopy.present) {
            double first[3], total[3];
            canopy.absorbed(rs, lr, lt, skyArr, nullptr, first, total);
            for (int i = 0; i < canopy.n; ++i) skyAbs[i] = first[i] + total[i];
            canopy.absorbed(rs, lr, lt, beamArr, nullptr, firstAbs, scatterAbs);
            nodes = canopy.n;
        } else {
            skyAbs[0] = firstAbs[0] = 1.0 - rs;
        }
        double skySum = 0.0, beamSum = 0.0;
        for (int i = 0; i < nodes; ++i) { skySum += skyAbs[i]; beamSum += firstAbs[i] + scatterAbs[i]; }
        const double rhoGround = 1.0 - skySum, beamEscape = 1.0 - beamSum;
        const double rho[5] = {rhoGround, rw, rw, rw, rw};
        double matrix[5][5], radiosity[5];
        radiosity[0] = beamEscape * beam * g.buildingSun + rho[0] * diffuse * sky[0];
        for (int k = 0; k < 4; ++k) radiosity[1 + k] = rw * beam * g.beam[k] + rho[1 + k] * diffuse * sky[1 + k];
        for (int i = 0; i < 5; ++i)
            for (int j = 0; j < 5; ++j) matrix[i][j] = (i == j ? 1.0 : 0.0) - rho[i] * factors[i][j];
        solveDense(matrix, radiosity, 5);
        double incident[5];
        for (int i = 0; i < 5; ++i) {
            incident[i] = diffuse * sky[i];
            for (int j = 0; j < 5; ++j) incident[i] += factors[i][j] * radiosity[j];
        }
        double directNode[3]{}, diffuseNode[3]{};
        for (int i = 0; i < nodes; ++i) {
            directNode[i] = beam * g.buildingSun * firstAbs[i];
            diffuseNode[i] = beam * g.buildingSun * scatterAbs[i] + incident[0] * skyAbs[i];
        }
        double streetDirect = 0.0, leafDirect = 0.0, cs[4]{};
        if (!canopy.present) {
            streetDirect = beam * (1.0 - rs);
            cs[0] = cs[1] = diffuseNode[0];
        } else {
            double soilPower = 0.0, leafPower = 0.0;
            for (int i = 0; i < canopy.n; ++i) (canopy.soil[i] ? soilPower : leafPower) += directNode[i];
            if (soilSun > 1.0e-14) streetDirect = soilPower / soilSun;
            if (leafSun > 1.0e-14) leafDirect = leafPower / leafSun;
            canopy.means(diffuseNode, true, cs[0], cs[1]);
            canopy.means(diffuseNode, false, cs[2], cs[3]);
        }
        double wallDirect[4], wallDiffuse[4];
        for (int k = 0; k < 4; ++k) {
            wallDirect[k] = (1.0 - rw) * beam * g.beam[k];
            wallDiffuse[k] = (1.0 - rw) * incident[1 + k];
        }
        double wds, wdh, wfs, wfh;
        facadeMeans(g, wallDirect, wds, wdh);
        facadeMeans(g, wallDiffuse, wfs, wfh);
        out.direct[0] += (1.0 - rr) * beam;
        out.diffuse[0] += (1.0 - rr) * diffuse;
        out.diffuse[1] += (1.0 - rr) * diffuse;
        out.direct[2] += wds;
        out.diffuse[2] += wfs;
        out.diffuse[3] += wfh;
        out.direct[4] += streetDirect;
        out.diffuse[4] += cs[0];
        out.diffuse[5] += cs[1];
        out.direct[6] += leafDirect;
        out.diffuse[6] += cs[2];
        out.diffuse[7] += cs[3];
        const double photons = bin < photon.size() ? photon[bin] : 0.0;
        if (photons > 0.0) {
            out.parDirect += leafDirect * photons;
            out.parSun += cs[2] * photons;
            out.parShade += cs[3] * photons;
        }
        double escaped = g.roof * rr * (beam + diffuse);
        for (int i = 0; i < 5; ++i) escaped += radiosity[i] * sky[i] * areas[i];
        out.escaped += escaped;
        out.incoming += beam + diffuse;
    }
    return out;
}

std::array<double, 8> urbanLongwave(const UrbanEnergySetup& s, double skyIrradiance, const std::array<double, 8>& t,
                                    double sza, double saa, bool litSurface, double sigma)
{
    std::array<double, 8> result{};
    const UrbanGeometry g = urbanGeometry(s, sza, saa, litSurface);
    const double sky = std::max(skyIrradiance, 0.0);
    const double es = s.streetEmissivity, el = s.leafEmissivity, ew = s.wallEmissivity, er = s.roofEmissivity;
    const CanopyOp canopy = makeCanopy(s.canopy, sza, saa, g.lit, g.buildingSun);
    // urban_energy._thermal_boundary：街道（或植被 + 街道）边界的反射率、发射与组分吸收。
    const double tss = std::pow(t[4], 4.0), tsh = std::pow(t[5], 4.0), tls = std::pow(t[6], 4.0), tlh = std::pow(t[7], 4.0);
    double groundRho, groundEmit, response[4]{}, internal[4]{};
    if (!canopy.present) {
        const double share = g.buildingSun;
        groundEmit = es * sigma * (share * tss + (1.0 - share) * tsh);
        groundRho = 1.0 - es;
        response[0] = response[1] = es;
    } else {
        double emit[3]{}, power[3]{}, sources[5]{};
        for (int i = 0; i < canopy.n; ++i) {
            const double area = canopy.soilArea[i] + canopy.leafArea[i];
            const double share = area > 0.0 ? canopy.sunArea[i] / area : 0.0;
            emit[i] = (canopy.soil[i] ? es * (share * tss + (1.0 - share) * tsh) : el * (share * tls + (1.0 - share) * tlh)) * sigma;
            power[i] = kPi * canopy.capacity[i] * (emit[i] / kPi);
        }
        canopy.emission(power, sources);
        double skyArr[6], zero[6]{}, first[3], total[3], skyAbs[3]{}, inner[3]{};
        canopy.skyArrivals(skyArr);
        canopy.absorbed(1.0 - es, 1.0 - el, 0.0, skyArr, nullptr, first, total);
        for (int i = 0; i < canopy.n; ++i) skyAbs[i] = first[i] + total[i];
        canopy.absorbed(1.0 - es, 1.0 - el, 0.0, zero, sources, first, total);
        for (int i = 0; i < canopy.n; ++i) inner[i] = first[i] + total[i];
        double skySum = 0.0, innerSum = 0.0, emitted = 0.0;
        for (int i = 0; i < canopy.n; ++i) { skySum += skyAbs[i]; innerSum += inner[i]; emitted += canopy.capacity[i] * emit[i]; }
        groundRho = 1.0 - skySum;
        groundEmit = emitted - innerSum;
        canopy.means(skyAbs, true, response[0], response[1]);
        canopy.means(skyAbs, false, response[2], response[3]);
        canopy.means(inner, true, internal[0], internal[1]);
        canopy.means(inner, false, internal[2], internal[3]);
    }
    double factors[5][5], skyView[5];
    exchangeOf(s, factors, skyView);
    const double rho[5] = {groundRho, 1.0 - ew, 1.0 - ew, 1.0 - ew, 1.0 - ew};
    double matrix[5][5], radiosity[5];
    radiosity[0] = groundEmit + rho[0] * skyView[0] * sky;
    for (int k = 0; k < 4; ++k)
        radiosity[1 + k] = ew * sigma * std::pow(g.sun[k] ? t[2] : t[3], 4.0) + rho[1 + k] * skyView[1 + k] * sky;
    for (int i = 0; i < 5; ++i)
        for (int j = 0; j < 5; ++j) matrix[i][j] = (i == j ? 1.0 : 0.0) - rho[i] * factors[i][j];
    solveDense(matrix, radiosity, 5);
    double incident[5];
    for (int i = 0; i < 5; ++i) {
        incident[i] = skyView[i] * sky;
        for (int j = 0; j < 5; ++j) incident[i] += factors[i][j] * radiosity[j];
    }
    double wallValues[4];
    for (int k = 0; k < 4; ++k) wallValues[k] = ew * incident[1 + k];
    result[0] = result[1] = er * sky;
    facadeMeans(g, wallValues, result[2], result[3]);
    for (int k = 0; k < 4; ++k) {
        const double courtyard = internal[k] + response[k] * incident[0];
        result[4 + k] = courtyard;
    }
    return result;
}

UrbanResistances urbanResistances(const UrbanEnergySetup& s, double referenceHeight, double canopyHeight, double leafWidth,
                                  double minWind, double maxResistance, double windSpeed, double airTemperature, double density,
                                  double inverseObukhov, double sceneSensible, double pressureHPa)
{
    UrbanResistances out;
    const auto& b = s.building;
    const double cap = maxResistance > 0.0 ? maxResistance : std::numeric_limits<double>::infinity();
    // 2026-12-08 公式统一（规范 §1.3）：Deardorff w*（场景平均 H）与有效风速调用共用库（街谷不再另用 Masson 局地 w*）。
    const double wstar = ue::convectiveVelocity(sceneSensible, density, airTemperature);
    const double wind = ue::effectiveWind(std::max({windSpeed, minWind, 0.01}), wstar);
    const double hc = std::max(b.height, 0.1);
    const double width = std::max(b.width, 0.1);
    const double sceneHeight = std::max(hc, canopyHeight);
    const double z = std::max(referenceHeight, sceneHeight + 0.1);
    // 2026-12-08 公式统一（规范 §1.6）：Macdonald et al. (1998) 交错阵列 d、z0；λp = 建筑覆盖率，
    // λf = 密度·高·(长 + 宽)/2（风向未知，两组立面平均）。原 d 用 4^(−λp)、z0 = 0.1h。
    const double lambdaP = std::clamp(b.footprint(), 0.0, 0.99);
    const double lambdaF = ue::frontalAreaIndex(b.density, b.width, b.length, hc);
    // 2026-12-09 方法选项（决定 #3）：urbanRoughnessMethod 分派（共用库）；ruleOfThumb = Grimmond & Oke 1999 d = 0.7h、z0 = 0.1h（不用 λp、λf）。
    // macdonald（缺省）与原来调用的两个函数相同。
    const auto urbanRoughness = ue::urbanDisplacementRoughness(s.urbanRoughnessMethod, hc, lambdaP, lambdaF);
    const double displacement = urbanRoughness.displacement;
    const double roughness = urbanRoughness.z0m;
    out.ustar = ue::frictionVelocity(wind, z - displacement, roughness, inverseObukhov);
    // 屋顶风：参考风（含 w* 的有效风）按对数廓线（含 ψm）换到屋顶高度；街谷风：Masson U_can = (2/π)·exp(−h/4W)·U_top
    // （U_top 取不含 w* 的参考风廓线，W 取建筑宽，TiRT 原样），再与场景 w* 合成 √(U_can² + w*²)——即 Masson 街谷的
    // √(U_can² + w*²)，只是 w* 改用场景平均 H 的 Deardorff 值（规范 §1.3）。
    out.roofWind = ue::roofWind(wind, z, hc, displacement, roughness, inverseObukhov);
    const double uCan = ue::effectiveWind(
        ue::massonCanyonWind(std::max({windSpeed, minWind, 0.01}), z, hc, width, displacement, roughness, inverseObukhov), wstar);
    // 2026-12-08 公式统一（规范 §1.7）：路面不用 DOE-2，按 TEB 2002 走对数律 + Kanda kB⁻¹：从路面（z0 = 0.05 m，TEB 路面
    // 粗糙度）到街谷风代表高度 h/2，风速 U_can；kB⁻¹ = Kanda 2007（显式覆盖 heatRoughnessKb > 0 时用覆盖值）。
    const double canyonHeight = std::max(0.5 * hc, 1.01);
    const double roadUstar = ue::frictionVelocity(uCan, canyonHeight, kRoadRoughness, inverseObukhov);
    const double viscosity = ue::airKinematicViscosity(airTemperature, pressureHPa * 100.0);
    const double roadKb = ue::heatRoughnessKb(ue::kKbKanda2007, kRoadRoughness, roadUstar, sceneSensible, density, viscosity,
                                              s.heatRoughnessKb);
    out.street = std::min(ue::bulkResistance(canyonHeight, kRoadRoughness, roadKb, uCan, inverseObukhov), cap);
    // 屋面 / 墙面：DOE-2 h_c 依赖表面温度，由 surfaceResistance() 逐组分计算；这里给 ΔT = 0（纯强迫对流）的参考值供诊断。
    out.roof = surfaceResistance(0.0, 1.0, out.roofWind, density, cap, ue::kExposureWindward);
    out.wall = surfaceResistance(0.0, 0.0, uCan, density, cap, ue::kExposureAverage);
    const double lai = std::max(s.canopy.lai, 0.0);
    if (lai > 0.0) {
        // 街道树：叶片路径（地面面积制，规范 §1.10）= 街谷湍流段（对数律、kB⁻¹ = 0：叶片的附加阻抗由边界层项给出）
        // + 70/LAI·√(w/u)（规范 §1.9），叶处风速 U_can·e^(−0.5 LAI)（TiRT 原样）。
        const double leafWind = std::max(uCan * std::exp(-0.5 * lai), 0.05);
        const double above = std::min(ue::bulkResistance(canyonHeight, kRoadRoughness, 0.0, uCan, inverseObukhov), cap);
        const double boundary = ue::canopyLeafBoundaryResistance(leafWidth, leafWind, lai);
        out.leaf = boundary <= cap ? ue::leafPathResistanceGround(above, lai, leafWidth, leafWind) : ue::soilPathResistance(above, cap, 0.0);
    }
    out.displacement = displacement;
    out.roughness = roughness;
    out.canyonWind = std::max(uCan, 0.0);
    return out;
}

// 2026-12-08 公式统一（规范 §1.7）：屋面 / 墙面的空气动力阻抗 ra = ρ cp / h_c，h_c = DOE-2（EnergyPlus 缺省）
// h_n + R_f(√(h_n² + (aV^b)²) − h_n)，R_f = 1.52（MediumRough）；ΔT = T_surf − T_air，cosΣ：屋面 1、立面 0。
// 上限取阻抗上限 maxResistance（缺省 400 s m-1，即 h_c ≥ ρcp/400），下限 1 s m-1。
double surfaceResistance(double deltaT, double cosTilt, double wind, double density, double cap, int exposure)
{
    const double h = ue::doe2Convection(deltaT, cosTilt, wind, ue::kRoughnessMediumRough, exposure);
    const double ra = h > 0.0 && std::isfinite(h) ? density * kCP / h : cap;
    return std::clamp(std::min(ra, cap), 1.0, std::max(cap, 1.0));
}

double envelopeFlux(double surfaceTemperature, const std::vector<double>& profile, double dt, double conductivity,
                    double capacity, double thickness, double indoor, int layers, std::vector<double>* next,
                    double indoorHeatTransferCoefficient)
{
    layers = std::max(layers, 1);
    const double dz = std::max(thickness, 1.0e-3) / layers;
    std::vector<double> old(profile.begin(), profile.end());
    old.resize(layers + 1, indoor);
    const std::vector<double> nodes =
        implicitProfile(old, surfaceTemperature, indoor, conductivity, capacity, dz, std::max(dt, 1.0), indoorHeatTransferCoefficient);
    if (next) *next = nodes;
    return conductivity * (nodes[0] - nodes[1]) / dz;
}

void initializeUrbanState(UrbanEnergyState& state, const UrbanEnergySetup& setup, double initial, SoilHeatMethod method,
                          double bottomTemperature)
{
    state.temperatures.fill(initial);
    state.inverseObukhov = 0.0;
    state.sceneSensible = 0.0;
    // TiRT pipeline：屋顶剖面初值全部取地表初温，墙面剖面全部取室内温度。2026-12-08 公式统一（规范 §1.18）：
    // 最后一个节点是内表面温度（Robin 边界，h_in = indoorHeatTransferCoefficient），不再固定为室内温度。
    for (int k = 0; k < 4; ++k)
        state.envelope[k].assign(setup.envelopeLayers + 1, k < 2 ? initial : setup.indoorTemperature);
    state.streetSun = SoilThermalState{};
    state.streetSun.history = {initial};
    if (method == SoilHeatMethod::Depth) initializeColumn(state.streetSun.profile, initial, initial, initial, bottomTemperature);
    state.streetShade = state.streetSun;
}

UrbanEnergyResult solveUrbanEnergyNode(const UrbanEnergySetup& s, const EnergySurface& surface, const Forcing& forcing,
                                       const UrbanShortwave& sw, double sza, double saa, bool litSurface, double dt,
                                       UrbanEnergyState& state)
{
    UrbanEnergyResult result;
    const UrbanGeometry g = urbanGeometry(s, sza, saa, litSurface);
    const double density = moistAirDensity(forcing);
    const double ta = forcing.ta;
    const double eToQ = kMH2O / kMAir / std::max(forcing.p, 1e-6);
    const double qa = forcing.ea * eToQ;
    const double lai = std::max(s.canopy.lai, 0.0);
    const bool leaves = s.canopy.present();
    const double sigma = kStefanBoltzmann;
    const ThermalMaterial street = surface.ground.material();
    const double streetInertia = street.inertia();
    const double emissivity[8] = {s.roofEmissivity, s.roofEmissivity, s.wallEmissivity, s.wallEmissivity,
                                  s.streetEmissivity, s.streetEmissivity, s.leafEmissivity, s.leafEmissivity};
    // scene_fluxes.urban_weights：每单位地面的组分面积权重（叶片为街道地面份额，通量已按 LAI 折算）。
    const double wallArea = s.building.density * 2.0 * s.building.height * (s.building.length + s.building.width);
    const double roofSun = g.lit ? 1.0 : 0.0, wallSun = g.wallSunlitFraction, buildingSun = g.buildingSun;
    const double ps = sw.soilSunlitFraction * buildingSun;
    const double leafSunShare = lai > 0.0 ? sw.laiSunlit / lai : 0.0, leafShadeShare = lai > 0.0 ? (lai - sw.laiSunlit) / lai : 0.0;
    const double weights[8] = {g.roof * roofSun, g.roof * (1.0 - roofSun), wallArea * wallSun, wallArea * (1.0 - wallSun),
                               g.ground * ps, g.ground * (1.0 - ps), leaves ? g.ground * leafSunShare * buildingSun : 0.0,
                               leaves ? g.ground * (leafShadeShare + leafSunShare * (1.0 - buildingSun)) : 0.0};
    const double conductivity[4] = {s.roofConductivity, s.roofConductivity, s.wallConductivity, s.wallConductivity};
    const double capacity[4] = {s.roofCapacity, s.roofCapacity, s.wallCapacity, s.wallCapacity};
    const double thickness[4] = {s.roofThickness, s.roofThickness, s.wallThickness, s.wallThickness};

    struct Flux { double net[8]{}, sensible[8]{}, latent[8]{}, ground[8]{}, residual[8]{}; double ra[8]{}, rs[8]{}; double sceneH = 0; };
    UrbanResistances aero;
    const auto evaluate = [&](const std::array<double, 8>& t, double inverseObukhov, double sceneSensible, Flux& f) {
        const auto lw = urbanLongwave(s, forcing.longwave, t, sza, saa, litSurface, sigma);
        aero = urbanResistances(s, surface.referenceHeight, surface.height, surface.leafWidth, surface.aero.minWindSpeed,
                                surface.aero.maxResistance, forcing.wind, ta, density, inverseObukhov, sceneSensible, forcing.p);
        const double cap = surface.aero.maxResistance > 0.0 ? surface.aero.maxResistance : std::numeric_limits<double>::infinity();
        f.sceneH = 0.0;
        for (int k = 0; k < 8; ++k) {
            const bool leaf = k >= 6;
            if (leaf && !leaves) { f.net[k] = f.sensible[k] = f.latent[k] = f.ground[k] = f.residual[k] = 0.0; continue; }
            const double incoming = sw.direct[k] + sw.diffuse[k] + lw[k];
            // 2026-12-08 公式统一（规范 §1.7）：屋面（V = 屋顶高度风，水平面按迎风）与墙面（V = U_can，风向未知取迎 / 背风平均）
            // 用 DOE-2 h_c，随组分温度变化；路面对数律 + Kanda kB⁻¹；街道树叶片走地面面积制网络。
            double raValue;
            if (k < 2) raValue = surfaceResistance(t[k] - ta, 1.0, aero.roofWind, density, cap, ue::kExposureWindward);
            else if (k < 4) raValue = surfaceResistance(t[k] - ta, 0.0, aero.canyonWind, density, cap, ue::kExposureAverage);
            else raValue = leaf ? aero.leaf : aero.street;
            const double ra = std::max(raValue, 1.0);
            f.ra[k] = ra;
            f.sensible[k] = density * kCP / ra * (t[k] - ta);
            if (leaf) {
                const double par = k == 6 ? sw.parDirect + sw.parSun : sw.parShade;
                // 2026-12-08 公式统一（规范 §1.13）：Ball–Berry 自洽求解需要每单位叶面积的叶片水汽阻抗 LAI × ra。
                const double rs = leafStomatalResistance(surface, t[k], par, forcing, surface.soilMoisture, ra * lai) / lai;
                f.rs[k] = rs;
                const double es = saturationVapourPressure(t[k] - 273.15);
                const double qi = es * eToQ;
                const double lambda = (2.501 - 0.002361 * (t[k] - 273.15)) * 1.0e6;
                // 2026-12-08 公式统一（规范 §1.15）：凝露时绕过气孔阻抗。
                f.latent[k] = density / ue::vapourResistance(ra, std::max(rs, 0.0), forcing.ea, es) * lambda * (qi - qa);
                f.net[k] = lai * incoming - emissivity[k] * sigma * std::pow(t[k], 4.0) * 2.0 * lai;
                f.ground[k] = 0.0;
            } else {
                f.latent[k] = 0.0;
                f.net[k] = incoming - emissivity[k] * sigma * std::pow(t[k], 4.0);
                if (k < 4) {
                    f.ground[k] = envelopeFlux(t[k], state.envelope[k], dt, conductivity[k], capacity[k], thickness[k],
                                               s.indoorTemperature, s.envelopeLayers, nullptr, s.indoorHeatTransferCoefficient);
                } else {
                    const SoilThermalState& history = k == 4 ? state.streetSun : state.streetShade;
                    switch (surface.soilHeatMethod) {
                        case SoilHeatMethod::Direct: f.ground[k] = f.net[k] * surface.soilHeatFraction; break;
                        case SoilHeatMethod::Surface: f.ground[k] = surfaceHeatFlux(t[k], history, dt, streetInertia); break;
                        case SoilHeatMethod::Depth: default: f.ground[k] = depthHeatFlux(t[k], history, dt, street); break;
                    }
                }
            }
            f.residual[k] = f.net[k] - f.latent[k] - f.sensible[k] - f.ground[k];
            f.sceneH += weights[k] * f.sensible[k];
        }
    };
    const auto groundDerivative = [&](int k) {
        if (k < 4) return conductivity[k] / (std::max(thickness[k], 1.0e-3) / std::max(s.envelopeLayers, 1));
        if (k < 6) {
            if (surface.soilHeatMethod == SoilHeatMethod::Surface) return 2.0 * streetInertia / std::sqrt(kPi * std::max(dt, 1.0));
            if (surface.soilHeatMethod == SoilHeatMethod::Depth) return street.conductivity / 0.01 + street.volumetricCapacity * 0.005 / std::max(dt, 1.0);
        }
        return 0.0;
    };
    std::array<double, 8> t = state.temperatures;
    // 2026-12-09 方法选项（决定 #1）：stabilityCorrection = false → 中性，1/L 恒为 0（目标也取 0）；缺省时与原来逐位相同。
    const bool neutral = !surface.stabilityCorrection;
    double inverse = neutral ? 0.0 : (std::isfinite(state.inverseObukhov) ? state.inverseObukhov : 0.0);
    double sceneSensible = state.sceneSensible;
    std::array<double, 8> best = t;
    double bestInverse = inverse, bestSensible = sceneSensible, bestScore = std::numeric_limits<double>::infinity();
    const double buoyancy = -kKappa * kGravity / (density * kCP * ta);
    const int maxIterations = std::max(surface.maxIterations, 1) * 2;
    Flux f;
    int iteration = 0;
    bool converged = false;
    for (; iteration < maxIterations; ++iteration) {
        evaluate(t, inverse, sceneSensible, f);
        double worst = 0.0;
        for (int k = 0; k < 8; ++k) if (std::isfinite(f.residual[k])) worst = std::max(worst, std::abs(f.residual[k])); else worst = 1e300;
        const double target = neutral ? 0.0 : buoyancy * f.sceneH / std::pow(std::max(aero.ustar, 1e-3), 3.0);
        const double stabilityError = std::abs(inverse - target);
        const double gust = std::abs(f.sceneH - sceneSensible);
        const double score = worst + gust;
        if (score < bestScore) { bestScore = score; best = t; bestInverse = inverse; bestSensible = sceneSensible; }
        if (worst < 0.5 && gust < 1.0 && stabilityError < 1e-4 + 0.02 * std::abs(target)) { converged = true; break; }
        // eb.rebalance_urban：每个组分一次带阻尼的牛顿步（城市表面没有潜热项，叶片有）。
        for (int k = 0; k < 8; ++k) {
            if (k >= 6 && !leaves) continue;
            const double faces = k >= 6 ? 2.0 * lai : 1.0;
            const double tt = std::clamp(t[k], kComponentTemperatureMin, kComponentTemperatureMax);  // 2026-12-08 参数统一：下限 180 → 175 K，与四组分牛顿括号相同
            double denominator = density * kCP / f.ra[k] + 4.0 * faces * emissivity[k] * sigma * tt * tt * tt + std::max(groundDerivative(k), 0.0);
            if (k >= 6) {
                const double es = saturationVapourPressure(tt - 273.15);
                const double slope = es * std::log(10.0) * 7.5 * 237.3 / std::pow(237.3 + tt - 273.15, 2.0);  // 2026-12-08: exact ln 10 (was 2.3026)
                const double vapourPath = ue::vapourResistance(f.ra[k], std::max(f.rs[k], 0.0), forcing.ea, es);  // §1.15 凝露旁路
                denominator += density * (2.501 - 0.002361 * (tt - 273.15)) * 1.0e6 * eToQ * slope / vapourPath;
            }
            if (!std::isfinite(f.residual[k]) || !std::isfinite(denominator) || !(denominator > 0.0)) continue;
            const double step = std::clamp(kNewtonRelax * f.residual[k] / denominator, -kMaxStep, kMaxStep);
            t[k] = std::clamp(t[k] + step, kComponentTemperatureMin, kComponentTemperatureMax);
        }
        for (int k = 0; k < 8; ++k)
            if (!std::isfinite(t[k])) t[k] = ta + (k < 4 ? 2.0 : 1.0);
        sceneSensible = f.sceneH;
        inverse = std::clamp(inverse + 0.5 * (target - inverse), -5.0, 5.0);
        if (!std::isfinite(inverse)) inverse = 0.0;
    }
    if (!converged) { t = best; inverse = bestInverse; sceneSensible = bestSensible; }
    if (!leaves) {
        // eb.rebalance_urban：没有叶时叶片位放屋顶与墙面的平均（4 组分映射同此）。
        t[6] = 0.5 * (t[0] + t[2]);
        t[7] = 0.5 * (t[1] + t[3]);
    }
    evaluate(t, inverse, sceneSensible, f);
    double worst = 0.0;
    for (int k = 0; k < 8; ++k) worst = std::max(worst, std::isfinite(f.residual[k]) ? std::abs(f.residual[k]) : 1e300);
    for (int k = 0; k < 8; ++k) {
        result.netRadiation += weights[k] * f.net[k];
        result.sensible += weights[k] * f.sensible[k];
        result.latent += weights[k] * f.latent[k];
        result.ground += weights[k] * f.ground[k];
    }
    result.residual = worst;
    result.iterations = iteration + 1;
    result.converged = converged && worst <= 2.0;
    result.ustar = aero.ustar;
    result.displacement = aero.displacement;
    result.roughness = aero.roughness;
    result.airDensity = density;
    result.obukhovLength = inverse != 0.0 ? 1.0 / inverse : std::numeric_limits<double>::infinity();
    result.gustResidual = std::abs(f.sceneH - sceneSensible);
    const double target = neutral ? 0.0 : buoyancy * f.sceneH / std::pow(std::max(aero.ustar, 1e-3), 3.0);
    result.stabilityResidual = std::abs(inverse - target);
    bool finite = std::isfinite(result.netRadiation) && std::isfinite(result.sensible);
    for (const double value : t) finite = finite && std::isfinite(value);
    result.valid = finite;
    // 提交本时次：温度、1/L、阵风显热，围护结构剖面与街道热历史推进。
    state.temperatures = t;
    state.inverseObukhov = inverse;
    state.sceneSensible = f.sceneH;
    for (int k = 0; k < 4; ++k) {
        std::vector<double> next;
        envelopeFlux(t[k], state.envelope[k], dt, conductivity[k], capacity[k], thickness[k], s.indoorTemperature, s.envelopeLayers, &next,
                     s.indoorHeatTransferCoefficient);
        state.envelope[k] = next;
    }
    advanceThermalState(t[4], state.streetSun, dt, street, surface.soilHeatMethod == SoilHeatMethod::Depth);
    advanceThermalState(t[5], state.streetShade, dt, street, surface.soilHeatMethod == SoilHeatMethod::Depth);
    return result;
}

}  // namespace stream
