// ==========================================================================
// 文件：urban_energy.cpp
// 功能：城市能量平衡（声明与约定见 urban_energy.h）。辐射收支与 TiRT 逐句对应
//       （urban_energy.py、tirteb_radiation）；空气动力阻抗与围护结构室内边界 2026-12-08 起按统一公式规范
//       （docs/param-audit/formula-spec.md §1.3、§1.6、§1.7、§1.18，共用库 shared/physics/unified_exchange.h）计算，
//       有意偏离 TiRT（aerodynamic.py 城市分支、heat_conduction.implicit_profile 的 Dirichlet 室内边界）；
//       evapo.urban_evapotranspiration、eb.rebalance_urban 的迭代控制沿用（温度、阵风与 1/L 联合松弛迭代）。
// ==========================================================================

#include "urban_energy.h"
#include "energy_kernels.h"
#include "../shared/imaging/physics/constants.h"
#include "../shared/imaging/physics/radiosity.h"
#include "../shared/physics/physical_flow.h"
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

// 按观测方位与建筑朝向的夹角计算建筑的有效遮挡深度。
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

    // 根据冠层类型求各组分的首次和全阶吸收，分别保留直达项和多次散射的贡献。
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
    // 将天空漫射按节点逃逸和容量权重分配到冠层各状态。
    void skyArrivals(double out[6]) const
    {
        for (int k = 0; k < 6; ++k) out[k] = 0.0;
        double sum = 0.0;
        for (int i = 0; i < n; ++i) sum += escape[i] * capacity[i];
        if (!(sum > 0.0)) return;
        for (int i = 0; i < n; ++i) out[2 * i + 1] = escape[i] * capacity[i] / sum;
    }
    // 将直射光束的到达份额写入对应节点的受光状态，其他项清零。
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
        // 在同类节点内按受光或阴影份额加权，避免混合土壤与植被。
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

// 从街道植被参数构造均质或结构冠层交换算子；无植被时返回空算子。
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
    // 按朝向筛选受光或阴影墙面，再依据对应墙面面积取平均。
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

// 根据建筑占地和太阳方向计算屋顶、墙面与街道的几何和受光份额。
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

// 按光谱组求建筑与街道植被之间的短波交换，分配到八个能量组分。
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

// 联合天空下行辐射与各组分热发射，求城市八组分的长波吸收。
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

// 分别计算屋顶、墙面与街道的空气动力阻抗，并约束阻抗上限。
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

// 隐式推进围护结构温度，返回外表面向内的导热通量；仅在请求时写回新剖面。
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

// 初始化八组分温度和反馈量；屋顶从地表初温、墙面从室温、街道按土壤方法起转。
void initializeUrbanState(UrbanEnergyState& state, const UrbanEnergySetup& setup, double initial, SoilHeatMethod method,
                          double bottomTemperature, double streetCap)
{
    state.temperatures.fill(initial);
    state.previousSunlit.fill(-1.0);
    state.inverseObukhov = 0.0;
    state.sceneSensible = 0.0;
    // TiRT pipeline：屋顶剖面初值全部取地表初温，墙面剖面全部取室内温度。2026-12-08 公式统一（规范 §1.18）：
    // 最后一个节点是内表面温度（Robin 边界，h_in = indoorHeatTransferCoefficient），不再固定为室内温度。
    for (int k = 0; k < 4; ++k)
        state.envelope[k].assign(setup.envelopeLayers + 1, k < 2 ? initial : setup.indoorTemperature);
    state.streetSun = SoilThermalState{};
    const double street = streetCap > 0.0 ? std::min(initial, streetCap) : initial;
    state.temperatures[4] = state.temperatures[5] = street;
    state.streetSun.history = {street};
    if (method == SoilHeatMethod::Depth) initializeColumn(state.streetSun.profile, street, street, street, bottomTemperature);
    state.streetShade = state.streetSun;
}

namespace {
// CPU 正向的逐次钩子（单源核 pxe_urbanEvaluate 的 cpuLongwave / cpuGround）：与原 solveUrbanEnergyNode 的 evaluate 相同的调用。
struct UrbanHooks {
    const UrbanEnergySetup* setup;
    const EnergySurface* surface;
    const Forcing* forcing;
    const UrbanEnergyState* state;
    double sza, saa, dt;
    bool lit;
};

// 将单源迭代核传入的八个候选温度转换为城市长波吸收量。
void urbanLongwaveHook(const void* context, const double* t, double* out)
{
    const auto& h = *static_cast<const UrbanHooks*>(context);
    std::array<double, 8> temperatures{};
    for (int k = 0; k < 8; ++k) temperatures[k] = t[k];
    const auto lw = urbanLongwave(*h.setup, h.forcing->longwave, temperatures, h.sza, h.saa, h.lit, kStefanBoltzmann);
    for (int k = 0; k < 8; ++k) out[k] = lw[k];
}

// 按组分选择屋顶或墙体导热、街道表温卷积或土柱求解，不提交下一时次状态。
double urbanGroundHook(const void* context, int k, double temperature)
{
    const auto& h = *static_cast<const UrbanHooks*>(context);
    const UrbanEnergySetup& s = *h.setup;
    if (k < 4) {
        const bool roof = k < 2;
        return envelopeFlux(temperature, h.state->envelope[k], h.dt, roof ? s.roofConductivity : s.wallConductivity,
                            roof ? s.roofCapacity : s.wallCapacity, roof ? s.roofThickness : s.wallThickness, s.indoorTemperature,
                            s.envelopeLayers, nullptr, s.indoorHeatTransferCoefficient);
    }
    const SoilThermalState& history = k == 4 ? h.state->streetSun : h.state->streetShade;
    const ThermalMaterial street = h.surface->ground.material();
    if (h.surface->soilHeatMethod == SoilHeatMethod::Surface) return surfaceHeatFlux(temperature, history, h.dt, street.inertia());
    return depthHeatFlux(temperature, history, h.dt, street);
}
}  // namespace

// 2026-12-12（像元引擎完整 GPU 版本）：迭代在单源核 pixel_energy.h（pxe_solveUrbanNode，GPU 同一份源码）；CPU 经钩子逐次直接求
// 长波与热通量（GPU 用 8×7 线性算子与 G = A + B·T），热状态提交见 energy_kernels.h commitUrbanState。原实现已删除；
// tests/stream/pixel_energy_check 按删除前记录的指纹核对温度与通量逐位不变。
UrbanEnergyResult solveUrbanEnergyNode(const UrbanEnergySetup& s, const EnergySurface& surface, const Forcing& forcing,
                                       const UrbanShortwave& sw, double sza, double saa, bool litSurface, double dt,
                                       UrbanEnergyState& state)
{
    pxd::PxeUrbanNode u{};
    const UrbanHooks hooks{&s, &surface, &forcing, &state, sza, saa, dt, litSurface};
    const pxd::PxeSurface leaf = pixelEnergySurface(surface, 0);
    pxd::PxeUrbanState p{};
    pxd::PxeUrbanResult r{};
    physical_flow::runEnergyStep(
        [&] {
            u = packUrbanNode(s, surface, forcing, sw, sza, saa, litSurface, dt, state, false);
            p = pixelUrbanState(state);
            u.cpuLongwave = &urbanLongwaveHook;
            u.cpuGround = &urbanGroundHook;
            u.cpuContext = &hooks;
        },
        [&] { r = pxd::pxe_solveUrbanNode(leaf, u, p); },
        [&] { commitUrbanState(s, surface, dt, p, state); });
    return pixelUrbanResult(r, u);
}

}  // namespace stream
