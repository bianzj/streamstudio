// ==========================================================================
// 文件：structured_canopy.cpp
// 功能：垄行与离散树冠的标准闭合实现（声明与接口说明见 structured_canopy.h）。
// 主要模块：
//   1. 数值工具：Python 取模、Gauss-Legendre 节点、小型线性方程组（<= 4 阶，列选主元）
//   2. 垄行间隙率 rowGap（gap.gap_probability_row_analytical 的六种条带情形）
//   3. 两相替代 phases、条带重叠 stripOverlap、补偿联合间隙 layer（row_closure）
//   4. 树冠遮挡 blocking、圆重叠 lens、crownSoilFractions（crown_parametric 的土壤两项）
//   5. 可见光照叶片的两层近似（hotspot.two_layer_sunlit_leaf / _covered）
//   6. structuredFractions：标准闭合的四组分比例（canopy_closure.fractions）
//   7. 半球间隙 rowSoilGaps、查找表 RowHemisphere、节点构造 structuredNodes（node_radiosity）
//   8. 多次散射：structuredThermalScatter、structuredShortwaveMultiple
//   9. structuredThermalWeights、structuredReflectance
// 约定：函数与 TiRT 的 Python 实现逐句对应，运算顺序尽量保持一致，便于逐项对照；
//       TiRT 抛异常的地方（交换因子之和超过 1）这里不抛，按数值继续（健壮优先）。
// ==========================================================================

#include "structured_canopy.h"
#include "constants.h"
#include "radiosity.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace stream {
namespace {

constexpr double kG = kLeafProjection;  // 2026-12-08: single definition in physics/constants.h
// 精确的 π/180。constants.h 的 kRad 是为旧内核保留的截断值 0.01745329，与 TiRT 对照时不能用。
constexpr double kDegree = kPi / 180.0;
// 低于此 LAI 时由间隙率反求“空相份额”会丢失全部精度，改用此 LAI 处的份额（node_radiosity._PHASE_LAI）。
constexpr double kPhaseLai = 1.0e-4;

// row_closure._zenith：天顶角取绝对值并限幅到 89.999°。
double clampZenith(double angle) { return std::min(std::abs(angle), 89.999); }

// Python 的浮点取模（结果与除数同号）。
double pythonMod(double value, double modulus)
{
    double result = std::fmod(value, modulus);
    if (result != 0.0 && (result < 0.0) != (modulus < 0.0)) result += modulus;
    return result;
}

// canopy_closure._relative：方位差折到 [0, 180]。
double relativeAzimuth(double viewAzimuth, double sunAzimuth)
{
    return std::abs(pythonMod(viewAzimuth - sunAzimuth + 180.0, 360.0) - 180.0);
}

// Gauss-Legendre 节点与权重，映射到 [0, 1]（升序，与 numpy leggauss 的顺序一致）。
template <int N>
struct UnitGauss {
    double nodes[N], weights[N];
    UnitGauss()
    {
        for (int i = 0; i < N; ++i) {
            double x = std::cos(kPi * (i + 0.75) / (N + 0.5));
            double derivative = 0.0;
            for (int iteration = 0; iteration < 100; ++iteration) {
                double p0 = 1.0, p1 = x;
                for (int degree = 2; degree <= N; ++degree) {
                    const double current = ((2.0 * degree - 1.0) * x * p1 - (degree - 1.0) * p0) / degree;
                    p0 = p1;
                    p1 = current;
                }
                derivative = N * (x * p1 - p0) / (x * x - 1.0);
                const double step = p1 / derivative;
                x -= step;
                if (std::abs(step) < 1e-15) break;
            }
            // Newton 的根按降序得到；倒序存放成升序。
            nodes[N - 1 - i] = 0.5 * (x + 1.0);
            weights[N - 1 - i] = 0.5 * 2.0 / ((1.0 - x * x) * derivative * derivative);
        }
    }
};

const UnitGauss<32>& hemisphereGauss()
{
    static const UnitGauss<32> table;
    return table;
}

// 半球积分的方位采样：垄行的镜像对称把 96 个方位减到一个象限的 24 个（node_radiosity._HEMI_AZIMUTHS）。
constexpr int kHemisphereAzimuths = 24;
double hemisphereAzimuth(int index) { return (index + 0.5) * (90.0 / kHemisphereAzimuths); }

// 列选主元的高斯消元：a 为 n×n，b 为 n×columns，解写回 b。奇异（主元过小）的列跳过，保持原值。
void solveSmall(double a[kStructuredStates][kStructuredStates], double b[kStructuredStates][4], int n, int columns)
{
    for (int column = 0; column < n; ++column) {
        int pivot = column;
        for (int row = column + 1; row < n; ++row)
            if (std::abs(a[row][column]) > std::abs(a[pivot][column])) pivot = row;
        if (pivot != column) {
            for (int k = 0; k < n; ++k) std::swap(a[column][k], a[pivot][k]);
            for (int k = 0; k < columns; ++k) std::swap(b[column][k], b[pivot][k]);
        }
        const double diagonal = a[column][column];
        if (std::abs(diagonal) < 1e-300) continue;
        for (int row = column + 1; row < n; ++row) {
            const double factor = a[row][column] / diagonal;
            if (factor == 0.0) continue;
            for (int k = column; k < n; ++k) a[row][k] -= factor * a[column][k];
            for (int k = 0; k < columns; ++k) b[row][k] -= factor * b[column][k];
        }
    }
    for (int row = n - 1; row >= 0; --row) {
        const double diagonal = a[row][row];
        if (std::abs(diagonal) < 1e-300) continue;
        for (int k = 0; k < columns; ++k) {
            double value = b[row][k];
            for (int column = row + 1; column < n; ++column) value -= a[row][column] * b[column][k];
            b[row][k] = value / diagonal;
        }
    }
}

// ---- 垄行间隙率 ---------------------------------------------------------------------------------------

// gap._strip_pair：c1 e^-x1 + c2 e^-x2 + k (e^-x2 - e^-x1)，差值用 expm1 保精度（k ~ 1/密度）。
double stripPair(double c1, double x1, double c2, double x2, double k)
{
    return c1 * std::exp(-x1) + c2 * std::exp(-x2) - k * std::exp(-x2) * std::expm1(x2 - x1);
}

// ---- 两相替代与补偿联合间隙（row_closure） -------------------------------------------------------------

// row_closure._phases：空相份额 c 与覆盖相光学厚度 t，满足 (1 - c) t = depth、c + (1 - c) e^-t = gap。
void phases(double gap, double depth, double& clear, double& covered)
{
    if (depth < 1.0e-12) { clear = 1.0; covered = 0.0; return; }
    gap = std::min(std::max(gap, std::exp(-depth)), 1.0 - 1.0e-12);
    if (gap - std::exp(-depth) < 1.0e-12) { clear = 0.0; covered = depth; return; }
    double low = depth, high = 2.0 * depth;
    // 上界加倍直到括住根；次数设上限，输入为 NaN 时比较恒为假，循环直接结束。
    for (int doubling = 0; doubling < 1100 && depth / high * -std::expm1(-high) > 1.0 - gap; ++doubling) high *= 2.0;
    for (int iteration = 0; iteration < 80; ++iteration) {
        const double middle = 0.5 * (low + high);
        if (depth / middle * -std::expm1(-middle) > 1.0 - gap) low = middle;
        else high = middle;
    }
    covered = 0.5 * (low + high);
    clear = 1.0 - depth / covered;
}

// row_closure._strip_overlap：周期为 period 的两条带（长 a、b，中心相距 offset）的重叠长度。
double stripOverlap(double a, double b, double offset, double period)
{
    double d = pythonMod(std::abs(offset), period);
    d = std::min(d, period - d);
    return std::min(std::min(a, b), std::max(0.0, 0.5 * (a + b) - d) + std::max(0.0, 0.5 * (a + b) - (period - d)));
}

struct LayerResult { double joint, viewGap, sunPath; };

// row_closure._layer：垄行顶部 fraction 部分的补偿联合间隙、观测间隙与覆盖相内的太阳路径透过率。
LayerResult layer(double lai, double width, double blank, double height, double sunZenith, double sunRelative,
                  double viewZenith, double viewRelative, double correlation, double fraction)
{
    const double layerLai = lai * fraction, layerHeight = height * fraction;
    const double gs = rowGap(layerLai, width, blank, layerHeight, sunZenith, sunRelative);
    const double gv = rowGap(layerLai, width, blank, layerHeight, viewZenith, viewRelative);
    double cs, ts, cv, tv;
    phases(gs, kG * layerLai / std::cos(sunZenith * kDegree), cs, ts);
    phases(gv, kG * layerLai / std::cos(viewZenith * kDegree), cv, tv);
    const double period = width + blank;
    const double shiftSun = layerHeight * std::tan(sunZenith * kDegree) * std::sin(sunRelative * kDegree);
    const double shiftView = layerHeight * std::tan(viewZenith * kDegree) * std::sin(viewRelative * kDegree);
    const double a = 1.0 - cs, b = 1.0 - cv;
    const double both = stripOverlap(a * period, b * period, 0.5 * (shiftSun - shiftView), period) / period;
    const double leaf = correlation == 0.0 ? 1.0 : -std::expm1(-correlation * fraction) / (correlation * fraction);
    const double shared = std::min(std::min(ts, tv), std::sqrt(ts * tv) * leaf);
    const double joint = (1.0 - a - b + both) + (a - both) * std::exp(-ts) + (b - both) * std::exp(-tv) +
                         both * std::exp(-(ts + tv - shared));
    return {std::min(std::min(joint, gs), gv), gv, std::exp(-(ts - shared))};
}

// tan 空间里太阳与观测方向的角距离。
double separation(double viewZenith, double viewAzimuth, double sunZenith, double sunAzimuth)
{
    const double tanSun = std::tan(sunZenith * kDegree), tanView = std::tan(viewZenith * kDegree);
    const double half = std::sin((viewAzimuth - sunAzimuth) * kDegree / 2.0);
    return std::sqrt(std::max(0.0, (tanView - tanSun) * (tanView - tanSun) + 4.0 * tanView * tanSun * half * half));
}

// row_closure.leaf_correlation：层热点的叶片尺度相关 w = (1 - e^-a) / a。
double leafCorrelation(double hotspot, double viewZenith, double viewAzimuth, double sunZenith, double sunAzimuth)
{
    const double zs = clampZenith(sunZenith), zv = clampZenith(viewZenith);
    const double distance = separation(zv, viewAzimuth, zs, sunAzimuth);
    if (distance == 0.0) return 1.0;
    if (hotspot <= 0.0) return 0.0;
    const double a = distance * 2.0 / (kG / std::cos(zs * kDegree) + kG / std::cos(zv * kDegree)) / hotspot;
    return -std::expm1(-a) / a;
}

// row_closure.conditioned_soil：补偿（双尺度）热点下的光照土壤与阴影土壤。
void conditionedSoil(double lai, double hotspot, double width, double blank, double height, double viewZenith,
                     double viewAzimuth, double sunZenith, double sunAzimuth, double rowAzimuth, double& soilSun,
                     double& soilShade)
{
    if (lai <= 0.0) { soilSun = 1.0; soilShade = 0.0; return; }
    const double zs = clampZenith(sunZenith), zv = clampZenith(viewZenith);
    const double distance = separation(zv, viewAzimuth, zs, sunAzimuth);
    const double correction = 2.0 / (kG / std::cos(zs * kDegree) + kG / std::cos(zv * kDegree));
    const double correlation = hotspot <= 0.0
        ? (distance == 0.0 ? 0.0 : std::numeric_limits<double>::infinity())
        : distance * correction / hotspot;
    const LayerResult result = layer(lai, width, blank, height, zs, sunAzimuth - rowAzimuth, zv,
                                     viewAzimuth - rowAzimuth, correlation, 1.0);
    const double soil = std::min(std::max(result.viewGap, 0.0), 1.0);
    soilSun = std::min(std::max(result.joint, 0.0), soil);
    soilShade = soil - soilSun;
}

// ---- 树冠（crown_parametric） --------------------------------------------------------------------------

struct Blocking { double blocked, area, transmittance, depth; };

// crown_parametric._blocking：单个椭球树冠在方向 theta 上的遮挡面积 J、投影面积、平均透过率与光学厚度。
Blocking blocking(double k, double radius, double vertical, double theta)
{
    const double projected = vertical * std::tan(theta);
    const double area = kPi * radius * std::sqrt(radius * radius + projected * projected);
    const double volume = 4.0 / 3.0 * kPi * radius * radius * vertical;
    const double depth = k * volume / (area * std::cos(theta));
    const double x = std::max(1.5 * depth, 1.0e-12);
    const double transmittance = x > 1.0e-4 ? 2.0 * (1.0 - (1.0 + x) * std::exp(-x)) / (x * x) : 1.0 - x * 2.0 / 3.0;
    return {area * (1.0 - transmittance), area, transmittance, depth};
}

// crown_parametric._lens：半径 r1、r2、圆心距 d 的两圆重叠面积。
double lens(double r1, double r2, double d)
{
    const double small = std::min(r1, r2), big = std::max(r1, r2);
    if (d <= big - small) return kPi * small * small;
    if (d >= big + small) return 0.0;
    const double a1 = small * small * std::acos(std::clamp((d * d + small * small - big * big) / (2.0 * d * small), -1.0, 1.0));
    const double a2 = big * big * std::acos(std::clamp((d * d + big * big - small * small) / (2.0 * d * big), -1.0, 1.0));
    const double a3 = 0.5 * std::sqrt(std::max((-d + small + big) * (d + small - big) * (d - small + big) * (d + small + big), 0.0));
    return a1 + a2 - a3;
}

// crown_parametric.crown_fractions（标量版）的土壤两项：Poisson 椭球树冠下的 [光照土壤, 阴影土壤]。
// standard 闭合只用这两项（叶片两项由 twoLayerSunlitLeafCovered 给出）；TiRT 该函数另算的光照叶片份额
// 只服务于 upgrade 级别，2026-12-06 精简时随 upgrade 一起去掉。
std::array<double, 2> crownSoilFractions(double lai, double density, double hotspot, double vertical, double radius,
                                         double base, double viewZenith, double sunZenith, double relative)
{
    if (lai <= 0.0 || density <= 0.0) return {1.0, 0.0};
    const double tv = std::min(std::abs(viewZenith), 89.9) * kDegree, ts = std::min(std::abs(sunZenith), 89.9) * kDegree;
    const double phi = std::abs(pythonMod(relative + 180.0, 360.0) - 180.0) * kDegree;
    const double k = kG * lai / (density * 4.0 / 3.0 * kPi * radius * radius * vertical);
    const Blocking view = blocking(k, radius, vertical, tv), sun = blocking(k, radius, vertical, ts);

    const double centre = std::max(base, 0.0) + vertical;
    const double tanView = std::tan(tv), tanSun = std::tan(ts);
    const double dtan = std::sqrt(std::max(tanView * tanView + tanSun * tanSun - 2.0 * tanView * tanSun * std::cos(phi), 0.0));
    const double cosView = std::cos(tv), cosSun = std::cos(ts);
    const double a = dtan * 2.0 / (kG / cosView + kG / cosSun) / std::max(hotspot * 2.0 * vertical, 1.0e-9) * 4.0 / 3.0 * vertical;
    const double w = a > 1.0e-9 ? (1.0 - std::exp(-a)) / a : 1.0;
    // 联合树冠透过率在对数空间计算，不超过任一单方向透过率。
    const double logJoint = std::log(std::max(view.transmittance, 1.0e-300)) + std::log(std::max(sun.transmittance, 1.0e-300)) +
                            std::min(std::min(std::sqrt(view.depth * sun.depth) * w, view.depth), sun.depth);
    const double joint = std::min(std::min(std::exp(std::min(logJoint, 0.0)), view.transmittance), sun.transmittance);
    double shared = lens(std::sqrt(view.area / kPi), std::sqrt(sun.area / kPi), centre * dtan) *
                    std::max(1.0 - view.transmittance - sun.transmittance + joint, 0.0);
    shared = std::min(std::min(shared, view.blocked), sun.blocked);
    const double soil = std::exp(-density * view.blocked);
    const double soilSunlit = soil * std::exp(-density * (sun.blocked - shared));
    return {soilSunlit, soil - soilSunlit};
}

// ---- 可见光照叶片的两层近似（hotspot） ------------------------------------------------------------------

// hotspot.two_layer_sunlit_leaf。
double twoLayerSunlitLeaf(double lai, double viewGap, double sunGap, double sunlitSoil)
{
    const double pv = std::clamp(viewGap, 1.0e-12, 1.0), ps = std::clamp(sunGap, 1.0e-12, 1.0);
    const double pss = std::max(sunlitSoil, 1.0e-300);
    const double kv = -std::log(pv) / lai, ks = -std::log(ps) / lai;
    const double overlap = std::clamp(std::log(pss / (pv * ps)) / lai, 0.0, std::min(kv, ks));
    const double index = std::max(0.82 - 0.08 * lai, 0.02);
    const double upper = std::sqrt((-std::log(1.0 - (1.0 - pv) * index) / std::max(kv * lai, 1.0e-12)) *
                                   (-std::log(1.0 - (1.0 - ps) * index) / std::max(ks * lai, 1.0e-12)));
    const double laiUpper = lai * upper, laiBottom = lai * (1.0 - upper);
    const double litBackground = std::exp(-(ks + kv - overlap) * laiUpper);
    const double litBottom = 1.0 - std::exp(-overlap * laiBottom);
    return std::clamp(1.0 - std::exp(-kv * laiUpper) + litBottom * litBackground, 0.0, 1.0 - pv);
}

// hotspot.two_layer_sunlit_leaf_covered：叶片只在覆盖相里，空相（行间、林间空地）只属于土壤。
double twoLayerSunlitLeafCovered(double lai, double viewGap, double sunGap, double muView, double muSun, double correlation)
{
    double cv, tv, cs, ts;
    phases(viewGap, kG * lai / muView, cv, tv);
    phases(sunGap, kG * lai / muSun, cs, ts);
    if (tv <= 0.0) return 0.0;
    const double shared = std::min(std::min(tv, ts), std::sqrt(tv * ts) * correlation);
    const double coveredLai = lai / std::max(1.0 - cv, 1.0e-12);
    const double leaf = twoLayerSunlitLeaf(coveredLai, std::exp(-tv), std::exp(-ts), std::exp(-(tv + ts - shared)));
    return std::clamp((1.0 - cv) * leaf, 0.0, 1.0 - viewGap);
}

// ---- 节点辐射度（node_radiosity） -----------------------------------------------------------------------

// 结构的方向间隙率：垄行取与走向的夹角，树冠与方位无关。
double structureGap(const CanopyStructure& s, double lai, double zenith, double relative)
{
    return s.kind == CanopyKind::Crown ? crownGap(lai, s.crownDensity, s.crownVertical, s.crownHorizontal, zenith)
                                       : rowGap(lai, s.rowWidth, s.rowBlank, s.rowHeight, zenith, relative);
}

// node_radiosity._phases：某方向上的空相份额与覆盖相光学厚度（LAI 很小时用 kPhaseLai 处的份额）。
void directionPhases(const CanopyStructure& s, double lai, double zenith, double relative, double mu, double& clear,
                     double& depth)
{
    if (lai >= kPhaseLai) {
        phases(structureGap(s, lai, zenith, relative), kG * lai / mu, clear, depth);
        return;
    }
    double unused;
    phases(structureGap(s, kPhaseLai, zenith, relative), kG * kPhaseLai / mu, clear, unused);
    if (clear < 1.0) depth = kG * lai / mu / (1.0 - clear);
    else { clear = 1.0; depth = 0.0; }
}

// node_radiosity._soil_gaps：覆盖土壤与开阔土壤的余弦加权半球间隙。
void soilGaps(const CanopyStructure& s, double lai, double openFraction, double& covered, double& opened)
{
    covered = opened = 0.0;
    const auto& gauss = hemisphereGauss();
    for (int i = 0; i < 32; ++i) {
        const double mu = gauss.nodes[i];
        const double zenith = std::acos(mu) / kDegree;
        double u = 0.0, g = 0.0;
        for (int azimuth = 0; azimuth < kHemisphereAzimuths; ++azimuth) {
            double clear, depth;
            directionPhases(s, lai, zenith, hemisphereAzimuth(azimuth), mu, clear, depth);
            const double share = std::min(1.0, clear / openFraction);
            u += std::exp(-depth);
            g += share + (1.0 - share) * std::exp(-depth);
        }
        covered += 2.0 * gauss.weights[i] * mu * u / kHemisphereAzimuths;
        opened += 2.0 * gauss.weights[i] * mu * g / kHemisphereAzimuths;
    }
}

// 单一土壤节点时的半球间隙（树冠与方位无关，只取一个方位）。
double hemisphericalGap(const CanopyStructure& s, double lai)
{
    const auto& gauss = hemisphereGauss();
    const int azimuths = s.kind == CanopyKind::Crown ? 1 : kHemisphereAzimuths;
    double hemi = 0.0;
    for (int i = 0; i < 32; ++i) {
        const double mu = gauss.nodes[i];
        const double zenith = std::acos(mu) / kDegree;
        double mean = 0.0;
        for (int azimuth = 0; azimuth < azimuths; ++azimuth) mean += structureGap(s, lai, zenith, hemisphereAzimuth(azimuth));
        hemi += 2.0 * gauss.weights[i] * mu * mean / azimuths;
    }
    return hemi;
}

// 由节点容量、交换因子填好逃逸概率、到达矩阵与辐亮度系数（node_radiosity.Nodes.__init__）。
// 节点层级：土壤节点为 0，冠层节点为 1；冠层只有一个，位于最后。
void finishNodes(CanopyNodes& nodes)
{
    const int n = nodes.count;
    const int canopy = n - 1;
    nodes.states = n + 1;
    for (int i = 0; i < n; ++i) {
        nodes.soil[i] = i != canopy;
        nodes.down[i] = i == canopy ? n : -1;
        double sum = 0.0;
        for (int j = 0; j < n; ++j) sum += nodes.factors[i][j];
        nodes.escape[i] = std::clamp(1.0 - sum, 0.0, 1.0);
    }
    for (auto& row : nodes.arrive) for (double& value : row) value = 0.0;
    for (int i = 0; i < canopy; ++i)
        for (int j = 0; j < n; ++j) nodes.arrive[i][2 * j] = nodes.factors[i][j];
    // 冠层之上没有更高的节点：上行半部分除逃逸外全部自截获；下行半部分到达各土壤节点。
    nodes.arrive[canopy][2 * canopy] = std::max(0.0, 1.0 - 2.0 * nodes.escape[canopy]);
    double lower = 0.0;
    for (int j = 0; j < canopy; ++j) {
        nodes.arrive[n][2 * j + 1] = 2.0 * nodes.factors[canopy][j];
        lower += nodes.factors[canopy][j];
    }
    nodes.arrive[n][2 * canopy + 1] = std::max(0.0, 1.0 - 2.0 * lower);
    for (double& value : nodes.radiance) value = 0.0;
    for (int i = 0; i < n; ++i)
        nodes.radiance[i] = nodes.capacity[i] > 0.0 ? (nodes.soil[i] ? 1.0 : 2.0) / (kPi * nodes.capacity[i]) : 0.0;
}

// node_radiosity._covered_split：某方向上到达各节点的份额（土壤节点为到地面的间隙，冠层为被截获部分）。
void splitDirection(const CanopyStructure& s, const CanopyNodes& nodes, double lai, double zenith, double relative,
                    double out[kStructuredNodes])
{
    const double p = structureGap(s, lai, zenith, relative);
    if (!nodes.split) {
        out[0] = p;
        out[1] = 1.0 - p;
        return;
    }
    double clear, depth;
    directionPhases(s, lai, zenith, relative, std::cos(zenith * kDegree), clear, depth);
    const double share = std::min(1.0, clear / nodes.openFraction);
    const double covered = (1.0 - nodes.openFraction) * std::exp(-depth);
    const double opened = nodes.openFraction * (share + (1.0 - share) * std::exp(-depth));
    // 掠射时两个透过率可能同时下溢：光束全部打在冠层上，避免 0/0。
    const double total = covered + opened;
    out[0] = total > 0.0 ? covered * p / total : 0.0;
    out[1] = total > 0.0 ? opened * p / total : 0.0;
    out[2] = 1.0 - p;
}

// node_radiosity.Nodes._scatter：到达通道 → 各状态出射。
void buildScatter(const CanopyNodes& nodes, double soilAlbedo, double back, double forward,
                  double scatter[kStructuredStates][2 * kStructuredNodes])
{
    for (int state = 0; state < kStructuredStates; ++state)
        for (int arrival = 0; arrival < 2 * kStructuredNodes; ++arrival) scatter[state][arrival] = 0.0;
    for (int node = 0; node < nodes.count; ++node) {
        if (nodes.soil[node]) {
            scatter[node][2 * node] = soilAlbedo;
            scatter[node][2 * node + 1] = soilAlbedo;
        } else {
            scatter[node][2 * node] = forward;
            scatter[node][2 * node + 1] = back;
            scatter[nodes.down[node]][2 * node] = back;
            scatter[nodes.down[node]][2 * node + 1] = forward;
        }
    }
}

// I - scatter × arriveᵀ。
void systemMatrix(const CanopyNodes& nodes, const double scatter[kStructuredStates][2 * kStructuredNodes],
                  double matrix[kStructuredStates][kStructuredStates])
{
    for (int row = 0; row < nodes.states; ++row)
        for (int column = 0; column < nodes.states; ++column) {
            double transfer = 0.0;
            for (int arrival = 0; arrival < 2 * nodes.count; ++arrival) transfer += scatter[row][arrival] * nodes.arrive[column][arrival];
            matrix[row][column] = (row == column ? 1.0 : 0.0) - transfer;
        }
}

double rowAzimuthOf(const CanopyStructure& s) { return s.kind == CanopyKind::Row ? s.rowAzimuth : 0.0; }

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

double CanopyStructure::openFraction() const
{
    if (kind == CanopyKind::Row) return rowBlank / (rowWidth + rowBlank);
    if (kind == CanopyKind::Crown) return std::exp(-crownDensity * kPi * crownHorizontal * crownHorizontal);
    return 0.0;
}

// 垄行方向间隙率。行间占行距不足 3% 时退化为均质冠层；方向与垄行平行或垂直向下时为“情形 0”；
// 其余按沿视线方向折算的行宽、行间与行高在水平面上的投影长度分成六种条带情形（详见 TiRT gap.py 与原论文）。
double rowGap(double lai, double width, double blank, double height, double zenithDeg, double relativeDeg)
{
    const double spacing = width + blank;
    const double cosine = std::cos(zenithDeg * kDegree);
    if (blank / spacing < 0.03) return std::exp(-kG * lai / cosine);
    const double density = lai * spacing / width / height;
    const double relative = pythonMod(std::abs(relativeDeg), 180.0);
    double gap = 0.0;
    if (relative == 0.0 || zenithDeg == 0.0) {
        gap = (width * std::exp(-kG * height * density / cosine) + blank) / spacing;
    } else {
        const double sr = std::sin(relative * kDegree);
        const double w = width / sr, b = blank / sr, s = w + b;
        const double tangent = std::tan(zenithDeg * kDegree), sine = std::sin(zenithDeg * kDegree);
        const double cotangent = 1.0 / tangent;
        const double projected = height * tangent;
        const double number = std::floor(projected / s);
        const double k = 2.0 * sine / kG / density;
        const auto part14 = [&] {
            return stripPair(number * s + w - projected, kG * density * (height - number * b * cotangent) / cosine,
                             number * s + b - projected, number * kG * density * w * cotangent / cosine, k) / s;
        };
        const auto part2 = [&] {
            return stripPair(-number * s - w + projected, (number + 1.0) * kG * density * w * cotangent / cosine,
                             number * s + b - projected, number * kG * density * w * cotangent / cosine, k) / s;
        };
        const auto part36 = [&] {
            return stripPair(-number * s - w + projected, (number + 1.0) * kG * density * w * cotangent / cosine,
                             -number * s - b + projected, kG * density * (height - (number + 1.0) * b * cotangent) / cosine, k) / s;
        };
        const auto part5 = [&] {
            return stripPair(number * s + w - projected, kG * density * (height - number * b * cotangent) / cosine,
                             -number * s - b + projected, kG * density * (height - (number + 1.0) * b * cotangent) / cosine, k) / s;
        };
        // 与 TiRT 相同的判断顺序：区间端点重合时后一种情形覆盖前一种。
        bool matched = false;
        const double base = number * s;
        if (w <= b) {
            if (base <= projected && projected <= base + w) { gap = part14(); matched = true; }
            if (base + w <= projected && projected <= base + b) { gap = part2(); matched = true; }
            if (base + b <= projected && projected <= base + s) { gap = part36(); matched = true; }
        } else {
            if (base <= projected && projected <= base + b) { gap = part14(); matched = true; }
            if (base + b <= projected && projected <= base + w) { gap = part5(); matched = true; }
            if (base + w <= projected && projected <= base + s) { gap = part36(); matched = true; }
        }
        // 舍入使 projected 恰好落在 [base, base + s] 之外时 TiRT 会得到 0；这里取相邻的端点情形。
        if (!matched) gap = projected < base ? part14() : part36();
    }
    return std::clamp(gap, 0.0, 1.0);
}

double crownGap(double lai, double density, double vertical, double horizontal, double zenithDeg)
{
    if (lai <= 0.0 || density <= 0.0) return 1.0;
    const double theta = std::min(std::abs(zenithDeg), 89.9) * kDegree;
    const double k = kG * lai / (density * 4.0 / 3.0 * kPi * horizontal * horizontal * vertical);
    return std::exp(-density * blocking(k, horizontal, vertical, theta).blocked);
}

FourFractions structuredFractions(const CanopyStructure& structure, double lai, double hotspot, double viewZenith,
                                  double viewAzimuth, double sunZenith, double sunAzimuth)
{
    FourFractions result;
    const bool crown = structure.kind == CanopyKind::Crown;
    if (!(lai > 0.0) || (crown && structure.crownDensity <= 0.0)) { result.soilSun = 1.0; return result; }
    const double zv = std::min(std::abs(viewZenith), 89.9), zs = std::min(std::abs(sunZenith), 89.9);
    double soilSun, soilShade, sunGap;
    if (crown) {
        const double base = structure.crownBase;
        const auto parts = crownSoilFractions(lai, structure.crownDensity, hotspot, structure.crownVertical,
                                              structure.crownHorizontal, base, zv, zs, relativeAzimuth(viewAzimuth, sunAzimuth));
        soilSun = parts[0];
        soilShade = parts[1];
        const auto sun = crownSoilFractions(lai, structure.crownDensity, hotspot, structure.crownVertical,
                                            structure.crownHorizontal, base, zs, zs, 0.0);
        sunGap = sun[0] + sun[1];
    } else {
        // 均质冠层在 TiRT 里是垄行的特例 (0.5, 0, 1)：行间为 0，间隙率退化为 Beer 定律。
        const bool row = structure.kind == CanopyKind::Row;
        const double width = row ? structure.rowWidth : 0.5, blank = row ? structure.rowBlank : 0.0;
        const double height = row ? structure.rowHeight : 1.0, azimuth = rowAzimuthOf(structure);
        conditionedSoil(lai, hotspot, width, blank, height, viewZenith, viewAzimuth, sunZenith, sunAzimuth, azimuth,
                        soilSun, soilShade);
        sunGap = rowGap(lai, width, blank, height, clampZenith(sunZenith), sunAzimuth - azimuth);
    }
    const double viewGap = soilSun + soilShade;
    const double leaf = twoLayerSunlitLeafCovered(lai, viewGap, sunGap, std::cos(zv * kDegree), std::cos(zs * kDegree),
                                                  leafCorrelation(hotspot, viewZenith, viewAzimuth, sunZenith, sunAzimuth));
    result.soilSun = soilSun;
    result.soilShade = soilShade;
    result.leafSun = leaf;
    result.leafShade = 1.0 - viewGap - leaf;
    return result;
}

void rowSoilGaps(double lai, double width, double blank, double height, double& covered, double& opened)
{
    CanopyStructure s;
    s.kind = CanopyKind::Row;
    s.rowWidth = width;
    s.rowBlank = blank;
    s.rowHeight = height;
    soilGaps(s, lai, s.openFraction(), covered, opened);
}

namespace {
constexpr double kTableStep = 0.05;
constexpr int kTableCount = 401;  // LAI 0–20
}  // namespace

void RowHemisphere::build(const CanopyStructure& structure)
{
    covered_.assign(kTableCount, 1.0);
    opened_.assign(kTableCount, 1.0);
    const double openFraction = structure.openFraction();
    if (structure.kind != CanopyKind::Row || !(openFraction > 0.0 && openFraction < 1.0)) return;
    // LAI = 0 时没有冠层，两类土壤的半球间隙都是 1。
    #pragma omp parallel for schedule(dynamic, 8)
    for (int index = 1; index < kTableCount; ++index) soilGaps(structure, index * kTableStep, openFraction, covered_[index], opened_[index]);
}

void RowHemisphere::at(double lai, double& covered, double& opened) const
{
    const double position = std::clamp(lai / kTableStep, 0.0, static_cast<double>(kTableCount - 1));
    const int lower = std::min(static_cast<int>(position), kTableCount - 2);
    const double t = position - lower;
    // 三次（Catmull-Rom）插值：两端区间缺少的外侧点用线性外推补上。半球间隙随 LAI 光滑单调，
    // 线性插值在 LAI 较小时误差约 1e-4（反射率），三次插值降到 1e-6 以下。
    const auto cubic = [&](const std::vector<double>& table) {
        const double p1 = table[lower], p2 = table[lower + 1];
        const double p0 = lower > 0 ? table[lower - 1] : 2.0 * p1 - p2;
        const double p3 = lower + 2 < kTableCount ? table[lower + 2] : 2.0 * p2 - p1;
        return p1 + 0.5 * t * (p2 - p0 + t * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3 + t * (3.0 * (p1 - p2) + p3 - p0)));
    };
    covered = std::clamp(cubic(covered_), 0.0, 1.0);
    opened = std::clamp(cubic(opened_), 0.0, 1.0);
}

// node_radiosity._covered_nodes：土壤（覆盖 + 开阔，或单一节点）+ 冠层，交换因子由互易关系给出。
CanopyNodes structuredNodes(const CanopyStructure& structure, double lai, const RowHemisphere* table)
{
    CanopyNodes nodes;
    const double canopy = 4.0 * kG * lai;
    const double openFraction = structure.openFraction();
    nodes.openFraction = openFraction;
    // 垄行用 row3（土壤分成覆盖与开阔两个节点），树冠用 crown2（单一土壤节点）。
    nodes.split = structure.kind == CanopyKind::Row && openFraction > 0.0 && openFraction < 1.0;
    double area[2], toCanopy[2];
    int soils;
    if (nodes.split) {
        double covered, opened;
        if (table && table->ready()) table->at(lai, covered, opened);
        else soilGaps(structure, lai, openFraction, covered, opened);
        area[0] = 1.0 - openFraction;
        area[1] = openFraction;
        toCanopy[0] = 1.0 - covered;
        toCanopy[1] = 1.0 - opened;
        soils = 2;
    } else {
        area[0] = 1.0;
        toCanopy[0] = 1.0 - hemisphericalGap(structure, lai);
        soils = 1;
    }
    double intercepted = 0.0;
    for (int i = 0; i < soils; ++i) intercepted += area[i] * toCanopy[i];
    nodes.count = soils + 1;
    for (int i = 0; i < soils; ++i) {
        nodes.capacity[i] = area[i];
        nodes.factors[i][soils] = toCanopy[i];
        nodes.factors[soils][i] = canopy > 0.0 ? area[i] * toCanopy[i] / canopy : 0.0;
    }
    nodes.capacity[soils] = canopy;
    nodes.factors[soils][soils] = lai > 0.0 ? 1.0 - intercepted / (2.0 * kG * lai) : 0.0;
    finishNodes(nodes);
    return nodes;
}

std::array<double, 4> structuredThermalScatter(const CanopyStructure& structure, const CanopyNodes& nodes, double lai,
                                               double leafEmissivity, double soilEmissivity, double viewZenith,
                                               double viewAzimuth, double sunZenith, double sunAzimuth)
{
    std::array<double, 4> result{0.0, 0.0, 0.0, 0.0};
    if (!(lai > 0.0)) return result;
    const double zv = clampZenith(viewZenith), zs = clampZenith(sunZenith);
    const double azimuth = rowAzimuthOf(structure);
    double view[kStructuredNodes]{}, sun[kStructuredNodes]{};
    splitDirection(structure, nodes, lai, zv, viewAzimuth - azimuth, view);
    splitDirection(structure, nodes, lai, zs, sunAzimuth - azimuth, sun);
    // 光照份额：土壤 = 到达该节点的直射 / 节点面积；叶片 = 截获的直射 / (k_sun × 叶面积)。
    const double kSun = kG / std::cos(zs * kDegree);
    double emitted[kStructuredStates][4]{};
    for (int node = 0; node < nodes.count; ++node) {
        double sunlit;
        if (nodes.soil[node]) sunlit = nodes.capacity[node] > 0.0 ? sun[node] / nodes.capacity[node] : 0.0;
        else {
            const double leafArea = nodes.capacity[node] / (4.0 * kG);
            sunlit = leafArea > 0.0 ? sun[node] / (kSun * leafArea) : 0.0;
        }
        sunlit = std::clamp(sunlit, 0.0, 1.0);
        double source[4]{};
        if (nodes.soil[node]) { source[0] = soilEmissivity * sunlit; source[1] = soilEmissivity * (1.0 - sunlit); }
        else { source[2] = leafEmissivity * sunlit; source[3] = leafEmissivity * (1.0 - sunlit); }
        for (int component = 0; component < 4; ++component) {
            const double power = kPi * nodes.capacity[node] * source[component];
            if (nodes.soil[node]) emitted[node][component] = power;
            else {
                emitted[node][component] = 0.5 * power;
                emitted[nodes.down[node]][component] = 0.5 * power;
            }
        }
    }
    // 热红外：土壤反射 1 - ε_s；叶片反射 1 - ε_l、透射 0，即 back = 2(1 - ε_l)/3、forward = (1 - ε_l)/3。
    double scatter[kStructuredStates][2 * kStructuredNodes];
    buildScatter(nodes, 1.0 - soilEmissivity, 2.0 * (1.0 - leafEmissivity) / 3.0, (1.0 - leafEmissivity) / 3.0, scatter);
    double matrix[kStructuredStates][kStructuredStates], solution[kStructuredStates][4];
    systemMatrix(nodes, scatter, matrix);
    for (int state = 0; state < nodes.states; ++state)
        for (int component = 0; component < 4; ++component) solution[state][component] = emitted[state][component];
    solveSmall(matrix, solution, nodes.states, 4);
    for (int component = 0; component < 4; ++component)
        for (int node = 0; node < nodes.count; ++node)
            result[component] += view[node] * nodes.radiance[node] * (solution[node][component] - emitted[node][component]);
    return result;
}

double structuredShortwaveMultiple(const CanopyStructure& structure, const CanopyNodes& nodes, double lai,
                                   double leafReflectance, double leafTransmittance, double soilReflectance,
                                   double viewZenith, double viewAzimuth, double sunZenith, double sunAzimuth,
                                   double direct, double diffuse)
{
    if (!(lai > 0.0)) return soilReflectance * diffuse;
    const bool beam = direct > 0.0 && sunZenith < 90.0, sky = diffuse > 0.0;
    if (!beam && !sky) return 0.0;
    const double azimuth = rowAzimuthOf(structure);
    double view[kStructuredNodes]{};
    splitDirection(structure, nodes, lai, clampZenith(viewZenith), viewAzimuth - azimuth, view);
    double scatter[kStructuredStates][2 * kStructuredNodes];
    buildScatter(nodes, soilReflectance, (2.0 * leafReflectance + leafTransmittance) / 3.0,
                 (leafReflectance + 2.0 * leafTransmittance) / 3.0, scatter);
    // 第 0 列：单位直射从上方到达各节点后的一次散射；第 1 列：单位各向同性天空（按逃逸 × 容量分配）。
    double first[kStructuredStates][4]{}, solution[kStructuredStates][4]{};
    if (beam) {
        double sun[kStructuredNodes]{};
        splitDirection(structure, nodes, lai, clampZenith(sunZenith), sunAzimuth - azimuth, sun);
        for (int state = 0; state < nodes.states; ++state)
            for (int node = 0; node < nodes.count; ++node) first[state][0] += scatter[state][2 * node + 1] * sun[node];
    }
    if (sky) {
        double weights[kStructuredNodes]{}, sum = 0.0;
        for (int node = 0; node < nodes.count; ++node) { weights[node] = nodes.escape[node] * nodes.capacity[node]; sum += weights[node]; }
        if (sum > 0.0)
            for (int state = 0; state < nodes.states; ++state)
                for (int node = 0; node < nodes.count; ++node) first[state][1] += scatter[state][2 * node + 1] * (weights[node] / sum);
    }
    double matrix[kStructuredStates][kStructuredStates];
    systemMatrix(nodes, scatter, matrix);
    for (int state = 0; state < nodes.states; ++state) { solution[state][0] = first[state][0]; solution[state][1] = first[state][1]; }
    solveSmall(matrix, solution, nodes.states, 2);
    double beamValue = 0.0, skyValue = 0.0;
    for (int node = 0; node < nodes.count; ++node) {
        const double seen = view[node] * nodes.radiance[node];
        beamValue += seen * (solution[node][0] - first[node][0]);  // 直射只取二阶及以上
        skyValue += seen * solution[node][1];                       // 天空取全阶
    }
    double total = 0.0;
    if (sky) total += diffuse * kPi * skyValue;
    if (beam) total += direct * kPi * beamValue;
    return total;
}

std::array<double, 4> structuredThermalWeights(const CanopyStructure& structure, const CanopyNodes& nodes, double lai,
                                               double hotspot, double leafEmissivity, double soilEmissivity,
                                               double soilDirect, double viewZenith, double viewAzimuth,
                                               double sunZenith, double sunAzimuth)
{
    // 均质冠层（统计锥地形、城市街道的均质植被经此进入）用 hom3 节点，与 canopy.cpp 结果相同。
    if (structure.kind == CanopyKind::Homogeneous) {
        const FourFractions parts = structuredFractions(structure, lai, hotspot, viewZenith, viewAzimuth, sunZenith, sunAzimuth);
        std::array<double, 4> weights{parts.soilSun * soilDirect, parts.soilShade * soilDirect,
                                      parts.leafSun * leafEmissivity, parts.leafShade * leafEmissivity};
        if (!(lai > 0.0)) return weights;
        const HomCanopy hom(lai);
        const ThermalScatter scatter = homThermalScatter<double>(hom, leafEmissivity, soilEmissivity, viewZenith, sunZenith);
        weights[0] += scatter.soilSun;
        weights[1] += scatter.soilShade;
        weights[2] += scatter.leafSun;
        weights[3] += scatter.leafShade;
        return weights;
    }
    const FourFractions parts = structuredFractions(structure, lai, hotspot, viewZenith, viewAzimuth, sunZenith, sunAzimuth);
    std::array<double, 4> weights{parts.soilSun * soilDirect, parts.soilShade * soilDirect,
                                  parts.leafSun * leafEmissivity, parts.leafShade * leafEmissivity};
    if (!(lai > 0.0)) return weights;
    const auto scatter = structuredThermalScatter(structure, nodes, lai, leafEmissivity, soilEmissivity, viewZenith,
                                                  viewAzimuth, sunZenith, sunAzimuth);
    for (int k = 0; k < 4; ++k) weights[k] += scatter[k];
    return weights;
}

double structuredReflectance(const CanopyStructure& structure, const CanopyNodes& nodes, double lai, double hotspot,
                             double leafReflectance, double leafTransmittance, double soilReflectance,
                             double viewZenith, double viewAzimuth, double sunZenith, double sunAzimuth,
                             double diffuseFraction, bool sunlit)
{
    const double direct = sunlit ? 1.0 - diffuseFraction : 0.0;
    if (structure.kind == CanopyKind::Homogeneous)
        return canopyReflectance(lai, hotspot, sunZenith, sunAzimuth, viewZenith, viewAzimuth, leafReflectance,
                                 leafTransmittance, soilReflectance, diffuseFraction, sunlit);
    if (!(lai > 0.0) || (structure.kind == CanopyKind::Crown && structure.crownDensity <= 0.0))
        return direct * soilReflectance + diffuseFraction * soilReflectance;
    FourFractions parts = structuredFractions(structure, lai, hotspot, viewZenith, viewAzimuth, sunZenith, sunAzimuth);
    if (!sunlit) parts = FourFractions{0.0, parts.soilSun + parts.soilShade, 0.0, parts.leafSun + parts.leafShade};
    const auto coefficients = sphericalCoefficients(std::min(sunZenith, 89.9), std::min(viewZenith, 89.9),
                                                    relativeAzimuth(viewAzimuth, sunAzimuth));
    const double single = direct * ((coefficients.sob * leafReflectance + coefficients.sof * leafTransmittance) /
                                        coefficients.ko * parts.leafSun + soilReflectance * parts.soilSun);
    return single + structuredShortwaveMultiple(structure, nodes, lai, leafReflectance, leafTransmittance, soilReflectance,
                                                viewZenith, viewAzimuth, sunZenith, sunAzimuth, direct, diffuseFraction);
}

// ---- T2：能量平衡的辐射收支 ---------------------------------------------------------------------------

namespace {

// node_radiosity.absorbed 的核心：columns 组到达 arrivals（可加离开功率源 sources）共用一个系统矩阵，
// 返回每个节点的直接吸收 first 与散射场吸收 total。scatter 已按该波段的土壤反照率与叶片 back / forward 填好。
void absorbedColumns(const CanopyNodes& nodes, const double scatter[kStructuredStates][2 * kStructuredNodes],
                     double soilAbsorptivity, double leafAbsorptivity, const double (*arrivals)[2 * kStructuredNodes],
                     const double (*sources)[kStructuredStates], int columns, double (*first)[kStructuredNodes],
                     double (*total)[kStructuredNodes])
{
    double rhs[kStructuredStates][4]{};
    for (int column = 0; column < columns; ++column)
        for (int state = 0; state < nodes.states; ++state) {
            double value = sources ? sources[column][state] : 0.0;
            for (int arrival = 0; arrival < 2 * nodes.count; ++arrival) value += scatter[state][arrival] * arrivals[column][arrival];
            rhs[state][column] = value;
        }
    double matrix[kStructuredStates][kStructuredStates];
    systemMatrix(nodes, scatter, matrix);
    solveSmall(matrix, rhs, nodes.states, columns);
    for (int column = 0; column < columns; ++column)
        for (int node = 0; node < nodes.count; ++node) {
            const double absorptivity = nodes.soil[node] ? soilAbsorptivity : leafAbsorptivity;
            first[column][node] = (arrivals[column][2 * node] + arrivals[column][2 * node + 1]) * absorptivity;
            double incident = 0.0;
            for (int state = 0; state < nodes.states; ++state)
                incident += rhs[state][column] * (nodes.arrive[state][2 * node] + nodes.arrive[state][2 * node + 1]);
            total[column][node] = incident * absorptivity;
        }
}

}  // namespace

StructuredLayout structuredLayout(const CanopyStructure& structure, const CanopyNodes& nodes, double lai,
                                  double sunZenith, double sunAzimuth, bool sunlit)
{
    StructuredLayout layout;
    // tirteb_radiation._layout：光束在 min(SZA, 89.9°) 上分配；不受光（或太阳在地平线以下）时为 0。
    if (sunlit && sunZenith < 90.0 && lai > 0.0)
        splitDirection(structure, nodes, lai, clampZenith(std::min(sunZenith, 89.9)), sunAzimuth - rowAzimuthOf(structure),
                       layout.beam);
    const double extinction = kG / std::cos(std::min(sunZenith, 85.0) * kDegree);
    for (int node = 0; node < nodes.count; ++node) {
        if (nodes.soil[node]) {
            layout.soilArea[node] = nodes.capacity[node];
            layout.sunlitArea[node] = std::min(layout.beam[node], layout.soilArea[node]);
            layout.soilSunlit += layout.sunlitArea[node];
            layout.soilTotal += layout.soilArea[node];
        } else {
            layout.leafArea[node] = nodes.capacity[node] / (4.0 * kG);
            layout.sunlitArea[node] = std::min(layout.beam[node] / extinction, layout.leafArea[node]);
            layout.laiSunlit += layout.sunlitArea[node];
            layout.leafTotal += layout.leafArea[node];
        }
    }
    return layout;
}

void structuredSkyArrivals(const CanopyNodes& nodes, double arrivals[2 * kStructuredNodes])
{
    for (int k = 0; k < 2 * kStructuredNodes; ++k) arrivals[k] = 0.0;
    double sum = 0.0;
    for (int node = 0; node < nodes.count; ++node) sum += nodes.escape[node] * nodes.capacity[node];
    if (!(sum > 0.0)) return;
    for (int node = 0; node < nodes.count; ++node) arrivals[2 * node + 1] = nodes.escape[node] * nodes.capacity[node] / sum;
}

void structuredAbsorbedPair(const CanopyNodes& nodes, double soilAlbedo, double leafRho, double leafTau,
                            const double arrivalsA[2 * kStructuredNodes], const double arrivalsB[2 * kStructuredNodes],
                            double firstA[kStructuredNodes], double totalA[kStructuredNodes],
                            double firstB[kStructuredNodes], double totalB[kStructuredNodes])
{
    double scatter[kStructuredStates][2 * kStructuredNodes];
    buildScatter(nodes, soilAlbedo, (2.0 * leafRho + leafTau) / 3.0, (leafRho + 2.0 * leafTau) / 3.0, scatter);
    double arrivals[2][2 * kStructuredNodes]{}, first[2][kStructuredNodes]{}, total[2][kStructuredNodes]{};
    for (int k = 0; k < 2 * kStructuredNodes; ++k) { arrivals[0][k] = arrivalsA[k]; arrivals[1][k] = arrivalsB[k]; }
    absorbedColumns(nodes, scatter, 1.0 - soilAlbedo, 1.0 - leafRho - leafTau, arrivals, nullptr, 2, first, total);
    for (int node = 0; node < kStructuredNodes; ++node) {
        firstA[node] = first[0][node];
        totalA[node] = total[0][node];
        firstB[node] = first[1][node];
        totalB[node] = total[1][node];
    }
}

void structuredComponentMeans(const CanopyNodes& nodes, const StructuredLayout& layout, const double perNode[kStructuredNodes],
                              bool soil, double& sunlitMean, double& shadedMean)
{
    const double* area = soil ? layout.soilArea : layout.leafArea;
    const auto mean = [&](bool sunlitPart) {
        double weights[kStructuredNodes]{}, sum = 0.0;
        for (int node = 0; node < nodes.count; ++node) {
            if (nodes.soil[node] != soil) continue;
            weights[node] = sunlitPart ? layout.sunlitArea[node] : area[node] - layout.sunlitArea[node];
            sum += weights[node];
        }
        if (sum <= 1.0e-12) {
            sum = 0.0;
            for (int node = 0; node < nodes.count; ++node) {
                weights[node] = nodes.soil[node] == soil ? area[node] : 0.0;
                sum += weights[node];
            }
        }
        double value = 0.0;
        if (!(sum > 0.0)) return value;
        for (int node = 0; node < nodes.count; ++node)
            if (nodes.soil[node] == soil && area[node] > 0.0) value += perNode[node] / area[node] * (weights[node] / sum);
        return value;
    };
    sunlitMean = mean(true);
    shadedMean = mean(false);
}

std::array<double, 4> structuredLongwave(const CanopyNodes& nodes, const StructuredLayout& layout, double leafEmissivity,
                                         double soilEmissivity, double sky, double soilSunlitTemperature,
                                         double soilShadedTemperature, double leafSunlitTemperature,
                                         double leafShadedTemperature, double sigma)
{
    const double es = std::max(soilEmissivity, 0.0), el = std::max(leafEmissivity, 0.0);
    const double tss = std::pow(soilSunlitTemperature, 4.0), tsh = std::pow(soilShadedTemperature, 4.0);
    const double tls = std::pow(leafSunlitTemperature, 4.0), tlh = std::pow(leafShadedTemperature, 4.0);
    double sources[1][kStructuredStates]{};
    for (int node = 0; node < nodes.count; ++node) {
        const double area = layout.soilArea[node] + layout.leafArea[node];
        const double share = area > 0.0 ? layout.sunlitArea[node] / area : 0.0;
        const double exitance = (nodes.soil[node] ? es * (share * tss + (1.0 - share) * tsh)
                                                  : el * (share * tls + (1.0 - share) * tlh)) * sigma / kPi;
        const double power = kPi * nodes.capacity[node] * exitance;
        if (nodes.soil[node]) sources[0][node] += power;
        else {
            sources[0][node] += 0.5 * power;
            sources[0][nodes.down[node]] += 0.5 * power;
        }
    }
    double arrivals[1][2 * kStructuredNodes];
    structuredSkyArrivals(nodes, arrivals[0]);
    for (double& value : arrivals[0]) value *= sky;
    double scatter[kStructuredStates][2 * kStructuredNodes];
    buildScatter(nodes, 1.0 - es, 2.0 * (1.0 - el) / 3.0, (1.0 - el) / 3.0, scatter);
    double first[1][kStructuredNodes]{}, total[1][kStructuredNodes]{};
    absorbedColumns(nodes, scatter, es, el, arrivals, sources, 1, first, total);
    double absorbed[kStructuredNodes]{};
    for (int node = 0; node < nodes.count; ++node) absorbed[node] = first[0][node] + total[0][node];
    std::array<double, 4> result{};
    structuredComponentMeans(nodes, layout, absorbed, true, result[0], result[1]);
    structuredComponentMeans(nodes, layout, absorbed, false, result[2], result[3]);
    return result;
}

// ---- T3：坡面上的垄行与树冠 ---------------------------------------------------------------------------

SlopeDirection slopeDirection(double zenith, double azimuth, double slope, double aspect)
{
    // physicsF.slope1：把方向旋转到坡面坐标系；天顶角大于 90° 时折回（TiRT 用 PI = 3.1415926 折回，这里照搬）。
    constexpr double tirtPi = 3.1415926;
    const double rd = kPi / 180.0;
    const double sp = std::sin(slope * rd), cp = std::cos(slope * rd);
    const double phi = (azimuth - aspect) * rd;
    const double cosphi = std::cos(phi), sinphi = std::sin(phi);
    const double sv = std::sin(zenith * rd), cv = std::cos(zenith * rd);
    const double x = cosphi * sv * cp - cv * sp;
    const double y = sv * sinphi;
    const double z = sv * cosphi * sp + cp * cv;
    double local = std::acos(std::clamp(z, -1.0, 1.0));
    if (local > tirtPi / 2.0) local = tirtPi - local;
    SlopeDirection result;
    result.zenith = local / rd;
    result.azimuth = x * x + y * y < 1.0e-24 ? 0.0 : std::atan2(y, x) / rd;
    // solar.slope_direction 的可见判据：与坡面法线的点积（用原始方位角）。
    const double incidence = cp * cv + sp * sv * std::cos((azimuth - aspect) * rd);
    result.facing = incidence >= 0.0;
    return result;
}

CanopyStructure slopeLocalStructure(const CanopyStructure& structure, double slope, double aspect)
{
    CanopyStructure local = structure;
    if (structure.kind == CanopyKind::Row) local.rowAzimuth = slopeDirection(90.0, structure.rowAzimuth, slope, aspect).azimuth;
    return local;
}

void structuredSplit(const CanopyStructure& structure, const CanopyNodes& nodes, double lai, double zenith, double azimuth,
                     double out[kStructuredNodes])
{
    for (int k = 0; k < kStructuredNodes; ++k) out[k] = 0.0;
    if (!(lai > 0.0) || nodes.count < 2) return;
    splitDirection(structure, nodes, lai, clampZenith(zenith), azimuth - rowAzimuthOf(structure), out);
}

void structuredAbsorbed(const CanopyNodes& nodes, double soilAlbedo, double leafRho, double leafTau,
                        const double arrivals[2 * kStructuredNodes], const double* sources,
                        double first[kStructuredNodes], double total[kStructuredNodes])
{
    double scatter[kStructuredStates][2 * kStructuredNodes];
    buildScatter(nodes, soilAlbedo, (2.0 * leafRho + leafTau) / 3.0, (leafRho + 2.0 * leafTau) / 3.0, scatter);
    double arrival[1][2 * kStructuredNodes]{}, source[1][kStructuredStates]{}, f[1][kStructuredNodes]{}, t[1][kStructuredNodes]{};
    for (int k = 0; k < 2 * kStructuredNodes; ++k) arrival[0][k] = arrivals[k];
    if (sources)
        for (int k = 0; k < nodes.states; ++k) source[0][k] = sources[k];
    absorbedColumns(nodes, scatter, 1.0 - soilAlbedo, 1.0 - leafRho - leafTau, arrival, sources ? source : nullptr, 1, f, t);
    for (int k = 0; k < kStructuredNodes; ++k) { first[k] = f[0][k]; total[k] = t[0][k]; }
}

std::array<double, 4> structuredSlopeThermalWeights(const CanopyStructure& structure, const CanopyNodes& nodes, double lai,
                                                    double hotspot, double leafEmissivity, double soilEmissivity,
                                                    double soilDirect, double viewZenith, double viewAzimuth,
                                                    double sunZenith, double sunAzimuth, double slope, double aspect)
{
    // run._slope_result（standard）：局地观测、太阳方向与垄行走向，再走平面闭合（_vegetation_result 把天顶角限到 89.999°）。
    const SlopeDirection view = slopeDirection(viewZenith, viewAzimuth, slope, aspect);
    const SlopeDirection sun = slopeDirection(sunZenith, sunAzimuth, slope, aspect);
    const CanopyStructure local = slopeLocalStructure(structure, slope, aspect);
    std::array<double, 4> w = structuredThermalWeights(local, nodes, lai, hotspot, leafEmissivity, soilEmissivity, soilDirect,
                                                       std::min(std::abs(view.zenith), 89.999), view.azimuth,
                                                       std::min(std::abs(sun.zenith), 89.999), sun.azimuth);
    for (double& value : w) value = std::max(0.0, value);
    if (!sun.facing || !(sunZenith < 90.0)) {
        w[1] += w[0];
        w[3] += w[2];
        w[0] = w[2] = 0.0;
    }
    return w;
}

double structuredSlopeReflectance(const CanopyStructure& structure, const CanopyNodes& nodes, double lai, double hotspot,
                                  double leafReflectance, double leafTransmittance, double soilReflectance,
                                  double viewZenith, double viewAzimuth, double sunZenith, double sunAzimuth,
                                  double slope, double aspect, double diffuseFraction, bool sunlit)
{
    const SlopeDirection view = slopeDirection(viewZenith, viewAzimuth, slope, aspect);
    if (!view.facing) return std::numeric_limits<double>::quiet_NaN();
    const SlopeDirection sun = slopeDirection(sunZenith, sunAzimuth, slope, aspect);
    const double b = slope * kDegree, z = sunZenith * kDegree;
    const double incidence = std::cos(b) * std::cos(z) + std::sin(b) * std::sin(z) * std::cos((sunAzimuth - aspect) * kDegree);
    const double direct = sunlit && sunZenith < 90.0 ? (1.0 - diffuseFraction) * std::max(incidence, 0.0) / std::cos(z) : 0.0;
    const double sky = diffuseFraction * (1.0 + std::cos(b)) / 2.0;
    const CanopyStructure local = slopeLocalStructure(structure, slope, aspect);
    const double localSun = std::min(sun.zenith, 89.9);
    double value = 0.0;
    if (direct > 0.0)
        value += direct * structuredReflectance(local, nodes, lai, hotspot, leafReflectance, leafTransmittance, soilReflectance,
                                                view.zenith, view.azimuth, localSun, sun.azimuth, 0.0, true);
    if (sky > 0.0)
        value += sky * structuredReflectance(local, nodes, lai, hotspot, leafReflectance, leafTransmittance, soilReflectance,
                                             view.zenith, view.azimuth, localSun, sun.azimuth, 1.0, true);
    return value;
}

}  // namespace stream
