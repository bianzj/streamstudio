// ==========================================================================
// 文件：urban.cpp
// 功能：城市光学与热红外（声明与约定见 urban.h）。函数与 TiRT 的 Python 实现逐句对应，便于逐项对照。
// 主要模块：
//   1. 数值工具：Python 取模、Gauss-Legendre 节点、小型稠密线性方程组
//   2. 冠层适配：四组分比例、热红外多次散射、方向反射率、单位光束 / 天空逃逸反照率（hom3 / row3 / crown2）
//   3. obstruction / jointObstruction / urbanWallExchange（optical_urban）
//   4. urbanDirect：几何光学一次项（urban_veg.calculate_direct_emissivity，单一建筑类）
//   5. urbanThermalWeights：一次项 + 街道-墙面辐射度（urban_radiosity）+ 冠层散射
//   6. urbanReflectance：裸城市（optical_urban.urban_reflectance）与带植被（optical_urban_layer.reflectance）
// 约定：TiRT 抛异常的几何（屋顶覆盖 >= 1、视角因子不守恒）在这里返回 NaN / ok = false，由调用方降级。
// ==========================================================================

#include "urban.h"
#include "canopy.h"
#include "constants.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace stream {
namespace {

constexpr double kDeg = kPi / 180.0;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

double pythonMod(double value, double modulus)
{
    double result = std::fmod(value, modulus);
    if (result != 0.0 && (result < 0.0) != (modulus < 0.0)) result += modulus;
    return result;
}

// urban._fold：角度差折到 [0, 180]。
double fold(double angle) { return std::abs(pythonMod(angle + 180.0, 360.0) - 180.0); }

// urban._overlap：太阳与观测阴影的重叠比，两者都竖直时为 0。
double overlap(double tantv, double tants, double up)
{
    const double num = std::sqrt(std::max(tantv * tantv + tants * tants - 2.0 * tantv * tants * up, 0.0));
    const double den = tantv + tants;
    return std::abs(den) > 1.0e-12 ? num / den : 0.0;
}

// Gauss-Legendre 节点与权重，映射到 [0, 1]，升序（numpy leggauss）。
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

// 小型稠密线性方程组（列选主元），a 为 n×n（行主序），b 为 n×m，解写回 b。
void solveDense(std::vector<double>& a, std::vector<double>& b, int n, int m)
{
    for (int column = 0; column < n; ++column) {
        int pivot = column;
        for (int row = column + 1; row < n; ++row)
            if (std::abs(a[row * n + column]) > std::abs(a[pivot * n + column])) pivot = row;
        if (pivot != column) {
            for (int k = 0; k < n; ++k) std::swap(a[column * n + k], a[pivot * n + k]);
            for (int k = 0; k < m; ++k) std::swap(b[column * m + k], b[pivot * m + k]);
        }
        const double diagonal = a[column * n + column];
        if (std::abs(diagonal) < 1e-300) continue;
        for (int row = column + 1; row < n; ++row) {
            const double factor = a[row * n + column] / diagonal;
            if (factor == 0.0) continue;
            for (int k = column; k < n; ++k) a[row * n + k] -= factor * a[column * n + k];
            for (int k = 0; k < m; ++k) b[row * m + k] -= factor * b[column * m + k];
        }
    }
    for (int row = n - 1; row >= 0; --row) {
        const double diagonal = a[row * n + row];
        if (std::abs(diagonal) < 1e-300) continue;
        for (int k = 0; k < m; ++k) {
            double value = b[row * m + k];
            for (int column = row + 1; column < n; ++column) value -= a[row * n + column] * b[column * m + k];
            b[row * m + k] = value / diagonal;
        }
    }
}

// ---- 冠层适配 -------------------------------------------------------------------------------------

bool structuredCanopy(const UrbanCanopy& c) { return c.structure && c.structure->structured() && c.nodes && c.nodes->count >= 2; }

CanopyStructure canopyShape(const UrbanCanopy& c) { return c.structure ? *c.structure : CanopyStructure{}; }

// canopy_closure.fractions（standard）：均质按退化垄行，垄行 / 树冠按各自闭合。
std::array<double, 4> canopyParts(const UrbanCanopy& c, double vza, double vaa, double sza, double saa)
{
    if (!c.present()) return {1.0, 0.0, 0.0, 0.0};
    const FourFractions f = structuredFractions(canopyShape(c), c.lai, c.hotspot, vza, vaa, sza, saa);
    return {f.soilSun, f.soilShade, f.leafSun, f.leafShade};
}

// canopy_closure.canopy_scatter_hook：节点辐射度热红外多次散射（四组分）。
std::array<double, 4> canopyScatter(const UrbanCanopy& c, double el, double es, double vza, double vaa, double sza, double saa)
{
    if (!c.present()) return {0.0, 0.0, 0.0, 0.0};
    if (structuredCanopy(c))
        return structuredThermalScatter(*c.structure, *c.nodes, c.lai, el, es, vza, vaa, sza, saa);
    const HomCanopy nodes(c.lai);
    const ThermalScatter s = homThermalScatter<double>(nodes, el, es, vza, sza);
    return {s.soilSun, s.soilShade, s.leafSun, s.leafShade};
}

// canopy_closure.reflectance（sunlit = True）。
double canopyBrf(const UrbanCanopy& c, double rho, double tau, double soil, double vza, double vaa, double sza, double saa,
                 double diffuse)
{
    if (!c.present()) return (1.0 - diffuse) * soil + diffuse * soil;
    if (structuredCanopy(c))
        return structuredReflectance(*c.structure, *c.nodes, c.lai, c.hotspot, rho, tau, soil, vza, vaa, sza, saa, diffuse, true);
    return canopyReflectance(c.lai, c.hotspot, sza, saa, vza, vaa, rho, tau, soil, diffuse, true);
}

// 通用节点系统（hom3：3 节点 5 状态；row3：3 节点 4 状态；crown2：2 节点 3 状态）。
struct NodeSystem {
    int n = 0, s = 0;
    double capacity[3]{}, escape[3]{};
    bool soil[3]{};
    int down[3]{};
    double arrive[5][6]{};
};

NodeSystem nodeSystem(const UrbanCanopy& c, HomCanopy* homStorage)
{
    NodeSystem system;
    if (structuredCanopy(c)) {
        const CanopyNodes& nodes = *c.nodes;
        system.n = nodes.count;
        system.s = nodes.states;
        for (int i = 0; i < nodes.count; ++i) {
            system.capacity[i] = nodes.capacity[i];
            system.escape[i] = nodes.escape[i];
            system.soil[i] = nodes.soil[i];
            system.down[i] = nodes.down[i];
        }
        for (int state = 0; state < nodes.states; ++state)
            for (int k = 0; k < 2 * nodes.count; ++k) system.arrive[state][k] = nodes.arrive[state][k];
        return system;
    }
    const HomCanopy& nodes = *homStorage;
    system.n = kHomNodes;
    system.s = kHomStates;
    for (int i = 0; i < kHomNodes; ++i) {
        system.capacity[i] = nodes.capacity[i];
        system.escape[i] = nodes.escape[i];
        system.soil[i] = nodes.soil[i];
        system.down[i] = nodes.down[i];
    }
    for (int state = 0; state < kHomStates; ++state)
        for (int k = 0; k < 2 * kHomNodes; ++k) system.arrive[state][k] = nodes.arrive[state][k];
    return system;
}

// node_radiosity：单位从上方到达 power 的全阶逃逸反照率（_escaping @ solve(scatter @ arrivals)）。
double escapedAlbedo(const NodeSystem& system, double soilAlbedo, double rho, double tau, const double power[3])
{
    const double back = (2.0 * rho + tau) / 3.0, forward = (rho + 2.0 * tau) / 3.0;
    double scatter[5][6]{};
    for (int i = 0; i < system.n; ++i) {
        if (system.soil[i]) { scatter[i][2 * i] = soilAlbedo; scatter[i][2 * i + 1] = soilAlbedo; }
        else {
            scatter[i][2 * i] = forward; scatter[i][2 * i + 1] = back;
            scatter[system.down[i]][2 * i] = back; scatter[system.down[i]][2 * i + 1] = forward;
        }
    }
    std::vector<double> matrix(system.s * system.s), rhs(system.s);
    for (int row = 0; row < system.s; ++row) {
        double first = 0.0;
        for (int i = 0; i < system.n; ++i) first += scatter[row][2 * i + 1] * power[i];
        rhs[row] = first;
        for (int column = 0; column < system.s; ++column) {
            double transfer = 0.0;
            for (int k = 0; k < 2 * system.n; ++k) transfer += scatter[row][k] * system.arrive[column][k];
            matrix[row * system.s + column] = (row == column ? 1.0 : 0.0) - transfer;
        }
    }
    solveDense(matrix, rhs, system.s, 1);
    double escaped = 0.0;
    for (int i = 0; i < system.n; ++i) escaped += (system.soil[i] ? 1.0 : 2.0) * system.escape[i] * rhs[i];
    return escaped;
}

// ---- 几何（optical_urban） ------------------------------------------------------------------------

double obstruction(const UrbanBuilding& b, double zenith, double azimuth, double origin = 0.0)
{
    const double relative = (azimuth - b.azimuth) * kDeg;
    const double cross = b.length * std::abs(std::cos(relative)) + b.width * std::abs(std::sin(relative));
    return b.density * std::max(b.height - origin, 0.0) * std::tan(zenith * kDeg) * cross;
}

double jointObstruction(double view, double solar, double relative, double viewDepth, double solarDepth)
{
    const double tv = std::tan(view * kDeg), ts = std::tan(solar * kDeg);
    const double den = tv + ts;
    const double distance = std::sqrt(std::max(0.0, tv * tv + ts * ts - 2.0 * tv * ts * std::cos(relative * kDeg)));
    const double over = den > 1e-12 ? distance / den : 0.0;
    return std::max(viewDepth, solarDepth) + std::min(viewDepth, solarDepth) * over;
}

// ---- 几何光学一次项（urban_veg.calculate_direct_emissivity，ifP = 2，单一建筑类） ---------------------
struct UrbanDirect {
    double wallSun = 0, wallShade = 0, streetSun = 0, streetShade = 0, roofSun = 0, roofShade = 0, leafSun = 0, leafShade = 0;
    double streetViewSunlit = 0, streetViewShaded = 0;  // _street_view（建筑阴影外 / 内的可见街道）
};

UrbanDirect urbanDirect(const UrbanBuilding& b, const UrbanCanopy& c, double vza, double vaa, double sza, double saa)
{
    UrbanDirect out;
    const double raa = fold(vaa - saa);
    const double up = std::cos(raa * kDeg);
    const double tv = std::tan(vza * kDeg), ts = std::tan(sza * kDeg);
    const double laa = b.azimuth, waa = b.azimuth + 90.0;
    const double L = b.length, W = b.width, H = b.height, a = b.density;
    const double cvl = std::abs(std::cos((vaa - laa) * kDeg)), cvw = std::abs(std::cos((vaa - waa) * kDeg));
    const double csl = std::abs(std::cos((saa - laa) * kDeg)), csw = std::abs(std::cos((saa - waa) * kDeg));
    // 街道
    double projv = 0.0, projs = 0.0, proof = 0.0;
    if (H > 0.0) {
        projv = a * (H * L * tv * cvl + H * W * tv * cvw);
        projs = a * (H * L * ts * csl + H * W * ts * csw);
        proof = a * L * W;
    }
    double over = overlap(tv, ts, up);
    double projvs = std::max(projv, projs) + std::min(projv, projs) * over;
    const double streetV = std::exp(-projv) * (1.0 - proof);
    const double streetSunlit = std::exp(-projvs) * (1.0 - proof);
    const double streetShaded = streetV - streetSunlit;
    out.streetViewSunlit = streetSunlit;
    out.streetViewShaded = streetShaded;
    const auto p = canopyParts(c, vza, vaa, sza, saa);
    out.streetSun = streetSunlit * p[0];
    out.streetShade = streetSunlit * p[1] + streetShaded * (p[0] + p[1]);
    out.leafSun = streetSunlit * p[2];
    out.leafShade = streetV * (p[2] + p[3]) - out.leafSun;
    // 屋顶：等高建筑互不遮挡屋顶。
    const double roofV = a * L * W;
    out.roofSun = roofV;
    out.roofShade = roofV - roofV;
    // 墙面：三个高度层的平均遮挡，朝向判断光照面。
    projv = projs = 0.0;
    const int parts = 3;
    for (int kh = 0; kh < parts; ++kh) {
        const double heightTemp = H / parts * (kh + 0.5);
        double proj = (H - heightTemp) * a * tv;
        double roof = a * W * L;
        if (proj < 0.0) { proj = 0.0; roof = 0.0; }
        projv += proj * L * cvl + proj * W * cvw + roof;
        proj = (H - heightTemp) * a * ts;
        roof = a * W * L;
        if (proj < 0.0) { proj = 0.0; roof = 0.0; }
        projs += proj * L * csl + proj * W * csw + roof;
    }
    projv /= parts;
    projs /= parts;
    over = overlap(tv, ts, up);
    projvs = std::max(projv, projs) + std::min(projv, projs) * over;
    const double gapv = std::exp(-projv), gapvs = std::exp(-projvs);
    const auto lit = [&](double normal) {
        return (fold(std::abs(normal - saa)) < 90.0 && fold(std::abs(normal - vaa)) < 90.0) ||
               (fold(std::abs(normal + 180.0 - saa)) < 90.0 && fold(std::abs(normal + 180.0 - vaa)) < 90.0);
    };
    const double lsunlit = lit(laa) ? 1.0 : 0.0, wsunlit = lit(waa) ? 1.0 : 0.0;
    const double sunlitPart = a * gapvs * ((H * L * tv * cvl) * lsunlit + (H * W * tv * cvw * wsunlit));
    const double weight = a * gapv * ((H * L * tv * cvl) + (H * W * tv * cvw));
    const double fraction = weight != 0.0 ? sunlitPart / weight : 0.0;
    const double wallV = 1.0 - streetV - roofV;
    out.wallSun = wallV * fraction;
    out.wallShade = wallV - out.wallSun;
    return out;
}

}  // namespace

bool UrbanBuilding::valid() const
{
    return std::isfinite(length) && std::isfinite(width) && std::isfinite(height) && std::isfinite(density) &&
           std::isfinite(azimuth) && length >= 0.0 && width >= 0.0 && height >= 0.0 && density >= 0.0 && footprint() < 1.0;
}

bool UrbanCanopy::present() const
{
    if (!(lai > 0.0)) return false;
    if (structure && structure->kind == CanopyKind::Crown && !(structure->crownDensity > 0.0)) return false;
    if (structure && structure->structured()) return nodes && nodes->count >= 2;
    return true;
}

UrbanExchange urbanWallExchange(const UrbanBuilding& b, double sourceHeight)
{
    UrbanExchange out;
    if (!b.valid() || b.empty()) return out;
    const double groundArea = 1.0 - b.footprint();
    const double sides[4] = {b.length, b.width, b.length, b.width};
    double wallSum = 0.0;
    for (int k = 0; k < 4; ++k) { out.wallAreas[k] = b.density * b.height * sides[k]; wallSum += out.wallAreas[k]; }
    std::vector<double> mu, w;
    unitGauss(20, mu, w);
    double groundSky = 0.0;
    for (int i = 0; i < 20; ++i) {
        const double zenith = std::acos(mu[i]) / kDeg;
        double mean = 0.0;
        for (int k = 0; k < 72; ++k) mean += std::exp(-obstruction(b, zenith, (k + 0.5) * 5.0 + b.azimuth, sourceHeight));
        groundSky += 2.0 * mu[i] * w[i] * mean / 72.0;
    }
    double groundToWall[4], wallToGround[4];
    for (int k = 0; k < 4; ++k) {
        groundToWall[k] = (1.0 - groundSky) * out.wallAreas[k] / wallSum;
        wallToGround[k] = groundArea * groundToWall[k] / out.wallAreas[k];
    }
    // 墙面之间：方向积分的核，再按互易与行和约束迭代缩放（optical_urban.wall_exchange）。
    double kernel[4][4]{};
    for (int d = 0; d < 720; ++d) {
        const double direction = (d + 0.5) * 2.0 * kPi / 720.0 + b.azimuth * kDeg;
        double incoming[4], outgoing[4];
        for (int k = 0; k < 4; ++k) {
            const double c = std::cos(direction - (b.azimuth + 90.0 * k) * kDeg);
            incoming[k] = std::max(c, 0.0);
            outgoing[k] = std::max(-c, 0.0);
        }
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) kernel[i][j] += incoming[i] * outgoing[j];
    }
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) kernel[i][j] *= out.wallAreas[i] * out.wallAreas[j];
    double symmetric[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) symmetric[i][j] = (kernel[i][j] + kernel[j][i]) / 2.0;
    double target[4], scale[4] = {1.0, 1.0, 1.0, 1.0};
    for (int k = 0; k < 4; ++k) {
        target[k] = out.wallAreas[k] * (1.0 - 2.0 * wallToGround[k]);
        if (target[k] < -1e-10) return out;
    }
    for (int iteration = 0; iteration < 400; ++iteration) {
        double totals[4], worst = 0.0;
        for (int i = 0; i < 4; ++i) {
            double sum = 0.0;
            for (int j = 0; j < 4; ++j) sum += symmetric[i][j] * scale[j];
            totals[i] = scale[i] * sum;
            worst = std::max(worst, std::abs(totals[i] - target[i]));
        }
        if (worst < 1e-11) break;
        for (int i = 0; i < 4; ++i) scale[i] *= std::sqrt(std::max(target[i], 0.0) / std::max(totals[i], 1e-300));
    }
    for (int k = 0; k < 4; ++k) { out.matrix[0][1 + k] = groundToWall[k]; out.matrix[1 + k][0] = wallToGround[k]; }
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) out.matrix[1 + i][1 + j] = scale[i] * symmetric[i][j] * scale[j] / out.wallAreas[i];
    bool ok = true;
    for (int i = 0; i < 5; ++i) {
        double sum = 0.0;
        for (int j = 0; j < 5; ++j) { sum += out.matrix[i][j]; if (out.matrix[i][j] < -1e-10) ok = false; }
        out.sky[i] = 1.0 - sum;
        if (out.sky[i] < -1e-10) ok = false;
    }
    out.ok = ok;
    return out;
}

double canopyBeamAlbedo(const UrbanCanopy& c, double rho, double tau, double soil, double sza, double saa)
{
    if (!c.present()) return soil;
    HomCanopy hom(c.present() && !structuredCanopy(c) ? c.lai : 0.0);
    const NodeSystem system = nodeSystem(c, &hom);
    double power[3]{};
    if (structuredCanopy(c)) structuredSplit(*c.structure, *c.nodes, c.lai, sza, saa, power);
    else hom.split(sza, power);
    return escapedAlbedo(system, soil, rho, tau, power);
}

double canopySkyAlbedo(const UrbanCanopy& c, double rho, double tau, double soil)
{
    if (!c.present()) return soil;
    HomCanopy hom(c.present() && !structuredCanopy(c) ? c.lai : 0.0);
    const NodeSystem system = nodeSystem(c, &hom);
    double power[3]{}, sum = 0.0;
    for (int i = 0; i < system.n; ++i) { power[i] = system.escape[i] * system.capacity[i]; sum += power[i]; }
    if (!(sum > 0.0)) return soil;
    for (int i = 0; i < system.n; ++i) power[i] /= sum;
    return escapedAlbedo(system, soil, rho, tau, power);
}

std::array<double, 8> urbanThermalWeights(const UrbanBuilding& b, const UrbanCanopy& c, double el, double es, double ew,
                                          double er, double vza, double vaa, double sza, double saa,
                                          const UrbanExchange* cached)
{
    std::array<double, 8> result{};
    result.fill(kNaN);
    if (!b.valid()) return result;
    // run._urban_model_geometry：天底观测的方位无定义，城市模型内部取太阳方位；天顶角限到 89.999°。
    if (std::abs(vza) <= 1.0e-8) vaa = saa;
    vza = std::min(std::abs(vza), 89.999);
    const bool vegetated = c.present();
    if (b.empty()) {
        // 没有建筑：街道材料上的平面冠层（run._surface_result 的空建筑分支）。
        const auto parts = canopyParts(c, vza, vaa, sza, saa);
        const auto scatter = vegetated ? canopyScatter(c, el, es, vza, vaa, sza, saa) : std::array<double, 4>{};
        result.fill(0.0);
        result[2] = parts[0] * es + scatter[0];
        result[3] = parts[1] * es + scatter[1];
        result[6] = parts[2] * el + scatter[2];
        result[7] = parts[3] * el + scatter[3];
        return result;
    }
    const UrbanExchange exchange = cached && cached->ok ? *cached : urbanWallExchange(b, 0.0);
    if (!exchange.ok) return result;
    const UrbanDirect d = urbanDirect(b, c, vza, vaa, sza, saa);
    const double direct[8] = {d.wallSun * ew, d.wallShade * ew, d.streetSun * es, d.streetShade * es,
                              d.roofSun * er, d.roofShade * er, d.leafSun * el, d.leafShade * el};
    const double emissivity[8] = {ew, ew, es, es, er, er, el, el};
    // urban_radiosity.scattering_operator：街道 + 四面墙的全阶交换，每个节点按面积平均的光照份额发射。
    double streetSun = 0.0, wallSun[4]{};
    if (sza < 90.0) {
        const double depth = obstruction(b, sza, saa);
        streetSun = std::exp(-depth);
        const double wall = depth < 1.0e-12 ? 1.0 : -std::expm1(-depth) / depth;
        for (int k = 0; k < 4; ++k) wallSun[k] = std::cos((saa - (b.azimuth + 90.0 * k)) * kDeg) > 0.0 ? wall : 0.0;
    }
    std::vector<double> source(5 * 8, 0.0);
    double streetE = es;
    source[0 * 8 + 2] = es * streetSun;
    source[0 * 8 + 3] = es * (1.0 - streetSun);
    if (vegetated) {
        // _street_canopy：街道看到的半球叶片覆盖（通量加权）与其光照份额。
        double leafSum = 0.0, litSum = 0.0, weightSum = 0.0;
        for (int j = 0; j < 12; ++j)
            for (int i = 0; i < 9; ++i) {
                const double zenith = (i + 0.5) * 10.0, azimuth = j * 30.0;
                const double weight = std::cos(zenith * kDeg) * std::sin(zenith * kDeg);
                const auto f = canopyParts(c, zenith, azimuth, sza, saa);
                leafSum += weight * (f[2] + f[3]);
                litSum += weight * f[2];
                weightSum += weight;
            }
        const double cover = leafSum / weightSum;
        const double leafLit = cover > 0.0 ? (litSum / weightSum) / cover : 0.0;
        source[0 * 8 + 2] *= 1.0 - cover;
        source[0 * 8 + 3] *= 1.0 - cover;
        const double lit = streetSun * leafLit;
        source[0 * 8 + 6] = cover * el * lit;
        source[0 * 8 + 7] = cover * el * (1.0 - lit);
        streetE = (1.0 - cover) * es + cover * el;
    }
    for (int k = 0; k < 4; ++k) {
        source[(1 + k) * 8 + 0] = ew * wallSun[k];
        source[(1 + k) * 8 + 1] = ew * (1.0 - wallSun[k]);
    }
    const double reflectance[5] = {1.0 - streetE, 1.0 - ew, 1.0 - ew, 1.0 - ew, 1.0 - ew};
    std::vector<double> matrix(25);
    for (int i = 0; i < 5; ++i)
        for (int j = 0; j < 5; ++j) matrix[i * 5 + j] = (i == j ? 1.0 : 0.0) - reflectance[i] * exchange.matrix[i][j];
    std::vector<double> radiosity = source;
    solveDense(matrix, radiosity, 5, 8);
    double reflected[5][8]{};
    for (int i = 0; i < 5; ++i)
        for (int k = 0; k < 8; ++k) {
            double incoming = 0.0;
            for (int j = 0; j < 5; ++j) incoming += exchange.matrix[i][j] * radiosity[j * 8 + k];
            reflected[i][k] = reflectance[i] * incoming;
        }
    // effective_component_emissivity：一次项 + 看到的街道 / 墙面的反射。
    double visible[8];
    for (int k = 0; k < 8; ++k) visible[k] = emissivity[k] > 0.0 ? direct[k] / emissivity[k] : 0.0;
    const double street = visible[2] + visible[3] + (vegetated ? visible[6] + visible[7] : 0.0);
    double viewWeights[4], viewSum = 0.0;
    const double sides[4] = {b.length, b.width, b.length, b.width};
    for (int k = 0; k < 4; ++k) {
        viewWeights[k] = sides[k] * std::max(std::cos((vaa - (b.azimuth + 90.0 * k)) * kDeg), 0.0);
        viewSum += viewWeights[k];
    }
    for (int k = 0; k < 4; ++k) viewWeights[k] = viewSum > 0.0 ? viewWeights[k] / viewSum : 0.25;
    const double walls = visible[0] + visible[1];
    double sum = 0.0;
    for (int k = 0; k < 8; ++k) {
        double value = direct[k] + street * reflected[0][k];
        for (int wall = 0; wall < 4; ++wall) value += walls * viewWeights[wall] * reflected[1 + wall][k];
        result[k] = value;
        sum += value;
    }
    if (vegetated) {
        // Urban_Veg._canopy_scatter：建筑阴影外 / 内可见街道上的冠层散射，按能量预算截断。
        const auto scat = canopyScatter(c, el, es, vza, vaa, sza, saa);
        double canopy[8]{};
        canopy[2] = d.streetViewSunlit * scat[0];
        canopy[3] = d.streetViewSunlit * scat[1] + d.streetViewShaded * (scat[0] + scat[1]);
        canopy[6] = d.streetViewSunlit * scat[2];
        canopy[7] = d.streetViewSunlit * scat[3] + d.streetViewShaded * (scat[2] + scat[3]);
        const double budget = std::max(0.0, 1.0 - sum);
        const double canopySum = canopy[2] + canopy[3] + canopy[6] + canopy[7];
        const double factor = canopySum > budget ? budget / canopySum : 1.0;
        for (int k = 0; k < 8; ++k) result[k] += canopy[k] * factor;
    }
    return result;
}

double urbanReflectance(const UrbanBuilding& b, const UrbanCanopy& c, double rhoRoof, double rhoWall, double rhoStreet,
                        double rhoLeaf, double tauLeaf, double vza, double vaa, double sza, double saa, double diffuse,
                        bool sunlit, const UrbanExchange* cached)
{
    if (!b.valid() || !(diffuse >= 0.0 && diffuse <= 1.0)) return kNaN;
    const double lit = sunlit ? 1.0 : 0.0;
    const double footprint = b.footprint(), ground = 1.0 - footprint;
    const double relative = std::abs(pythonMod(vaa - saa + 180.0, 360.0) - 180.0);
    const bool vegetated = c.present();
    if (vegetated) {
        // optical_urban_layer.reflectance：植被就是整个街道边界（cover = 1）。
        if (!(sza >= 0.0 && sza < 90.0 && vza >= 0.0 && vza < 90.0)) return kNaN;
        const double beam = canopyBrf(c, rhoLeaf, tauLeaf, rhoStreet, vza, vaa, sza, saa, 0.0);
        const double skyResponse = canopyBrf(c, rhoLeaf, tauLeaf, rhoStreet, vza, vaa, sza, saa, 1.0);
        if (b.empty()) return (1.0 - diffuse) * lit * beam + diffuse * skyResponse;
        const UrbanExchange exchange = cached && cached->ok ? *cached : urbanWallExchange(b, 0.0);
        if (!exchange.ok) return kNaN;
        const double beamAlbedo = canopyBeamAlbedo(c, rhoLeaf, tauLeaf, rhoStreet, sza, saa);
        const double skyAlbedo = canopySkyAlbedo(c, rhoLeaf, tauLeaf, rhoStreet);
        const double viewDepth = obstruction(b, vza, vaa), solarDepth = obstruction(b, sza, saa);
        const double joint = jointObstruction(vza, sza, relative, viewDepth, solarDepth);
        double visible[4], visibleSum = 0.0, incidence[4];
        const double sides[4] = {b.length, b.width, b.length, b.width};
        for (int k = 0; k < 4; ++k) {
            const double normal = b.azimuth + 90.0 * k;
            visible[k] = sides[k] * std::max(std::cos((vaa - normal) * kDeg), 0.0);
            visibleSum += visible[k];
            incidence[k] = std::max(std::cos((saa - normal) * kDeg), 0.0) * std::tan(sza * kDeg);
        }
        for (double& v : visible) v /= std::max(visibleSum, 1e-300);
        const double wallEnergy = ground * (-std::expm1(-solarDepth));
        double projected = 0.0;
        for (int k = 0; k < 4; ++k) projected += exchange.wallAreas[k] * incidence[k];
        double wallSources[4];
        for (int k = 0; k < 4; ++k) wallSources[k] = projected > 0.0 ? wallEnergy * incidence[k] / projected : 0.0;
        const double reflectances[5] = {skyAlbedo, rhoWall, rhoWall, rhoWall, rhoWall};
        double sources[5];
        sources[0] = (1.0 - diffuse) * beamAlbedo * std::exp(-solarDepth) * lit + diffuse * reflectances[0] * exchange.sky[0];
        for (int k = 0; k < 4; ++k)
            sources[1 + k] = (1.0 - diffuse) * rhoWall * wallSources[k] * lit + diffuse * reflectances[1 + k] * exchange.sky[1 + k];
        std::vector<double> matrix(25), radiosity(sources, sources + 5);
        for (int i = 0; i < 5; ++i)
            for (int j = 0; j < 5; ++j) matrix[i * 5 + j] = (i == j ? 1.0 : 0.0) - reflectances[i] * exchange.matrix[i][j];
        solveDense(matrix, radiosity, 5, 1);
        double higher[5]{};
        for (int i = 0; i < 5; ++i)
            for (int j = 0; j < 5; ++j) higher[i] += exchange.matrix[i][j] * radiosity[j];
        const double wallMutual = std::exp(-jointObstruction(vza, sza, relative, footprint + 0.5 * viewDepth,
                                                             footprint + 0.5 * solarDepth) + footprint + 0.5 * viewDepth);
        double wallResponse = 0.0;
        for (int k = 0; k < 4; ++k)
            wallResponse += visible[k] * ((1.0 - diffuse) * lit * rhoWall * wallMutual * incidence[k] +
                                          rhoWall * (diffuse * exchange.sky[1 + k] + higher[1 + k]));
        const double streetVisible = ground * std::exp(-viewDepth);
        const double wallVisible = std::max(0.0, 1.0 - footprint - streetVisible);
        const double streetResponse = (1.0 - diffuse) * lit * ground * std::exp(-joint) * beam +
                                      streetVisible * skyResponse * (diffuse * exchange.sky[0] + higher[0]);
        return footprint * rhoRoof * ((1.0 - diffuse) * lit + diffuse) + wallVisible * wallResponse + streetResponse;
    }
    // optical_urban.urban_reflectance：裸城市（没有植被）。
    if (footprint == 0.0 || b.height == 0.0 || b.empty()) return rhoStreet * ((1.0 - diffuse) * lit + diffuse);
    const UrbanExchange exchange = cached && cached->ok ? *cached : urbanWallExchange(b, 0.0);
    if (!exchange.ok) return kNaN;
    const double viewGround = obstruction(b, vza, vaa), solarGround = obstruction(b, sza, saa);
    const double jointGround = jointObstruction(vza, sza, relative, viewGround, solarGround);
    const double streetVisible = ground * std::exp(-viewGround);
    double viewWeights[4], viewSum = 0.0, incidence[4];
    const double sides[4] = {b.length, b.width, b.length, b.width};
    for (int k = 0; k < 4; ++k) {
        const double normal = b.azimuth + 90.0 * k;
        viewWeights[k] = sides[k] * std::max(std::cos((vaa - normal) * kDeg), 0.0);
        viewSum += viewWeights[k];
        incidence[k] = std::max(std::cos((saa - normal) * kDeg), 0.0) * std::tan(sza * kDeg);
    }
    for (double& v : viewWeights) v /= std::max(viewSum, 1e-300);
    const double wallVisible = std::max(0.0, 1.0 - footprint - streetVisible);
    const double wallMutual = std::exp(-jointObstruction(vza, sza, relative, footprint + 0.5 * viewGround,
                                                         footprint + 0.5 * solarGround) + footprint + 0.5 * viewGround);
    const double incomingGround = std::exp(-solarGround);
    const double wallEnergy = ground * (1.0 - incomingGround);
    double projected = 0.0;
    for (int k = 0; k < 4; ++k) projected += exchange.wallAreas[k] * incidence[k];
    double wallSources[4];
    for (int k = 0; k < 4; ++k) wallSources[k] = projected > 0.0 ? wallEnergy * incidence[k] / projected : 0.0;
    const double bareWallEnergy = ground * (-std::expm1(-solarGround));
    const double treeShade = bareWallEnergy > 0.0 ? wallEnergy / bareWallEnergy : 1.0;
    const double albedos[5] = {rhoStreet, rhoWall, rhoWall, rhoWall, rhoWall};
    double sources[5];
    sources[0] = (1.0 - diffuse) * rhoStreet * std::exp(-solarGround) * lit + diffuse * albedos[0] * exchange.sky[0];
    for (int k = 0; k < 4; ++k)
        sources[1 + k] = (1.0 - diffuse) * rhoWall * wallSources[k] * lit + diffuse * albedos[1 + k] * exchange.sky[1 + k];
    std::vector<double> matrix(25), radiosity(sources, sources + 5);
    for (int i = 0; i < 5; ++i)
        for (int j = 0; j < 5; ++j) matrix[i * 5 + j] = (i == j ? 1.0 : 0.0) - albedos[i] * exchange.matrix[i][j];
    solveDense(matrix, radiosity, 5, 1);
    double multiple[5]{};
    for (int i = 0; i < 5; ++i)
        for (int j = 0; j < 5; ++j) multiple[i] += exchange.matrix[i][j] * radiosity[j];
    double wallResponse = 0.0;
    for (int k = 0; k < 4; ++k)
        wallResponse += viewWeights[k] * ((1.0 - diffuse) * lit * rhoWall * wallMutual * incidence[k] * treeShade +
                                          rhoWall * (diffuse * exchange.sky[1 + k] + multiple[1 + k]));
    const double groundResponse = (1.0 - diffuse) * lit * ground * rhoStreet * std::exp(-jointGround) +
                                  (diffuse * exchange.sky[0] + multiple[0]) * streetVisible * rhoStreet;
    return footprint * rhoRoof * ((1.0 - diffuse) * lit + diffuse) + wallVisible * wallResponse + groundResponse;
}

}  // namespace stream
