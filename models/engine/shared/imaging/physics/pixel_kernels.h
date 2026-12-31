// ==========================================================================
// 文件：pixel_kernels.h
// 功能：在 C++ 中实例化像元单源核 shared/shader/stream/pixel_canopy.h（2026-12-11，像元引擎完整 GPU 版本）。
//   pxd：PX_R = PX_D = double，CPU 正向（与原 canopy.cpp / radiosity.cpp / thermal_view.cpp 逐位相同，
//        tests/stream/pixel_kernel_check.cpp 守住）；
//   pxad：PX_R = Ad（同化自动微分）、PX_D = double。
//   GLSL 端同一文件由 shared/shader/stream/pixel_imaging.comp 包含（float）。数学宏映射到 ad::（对 double 与 std 完全相同）。
// ==========================================================================
#pragma once

#include "dual.h"
#include "../../physics/unified_exchange.h"

#include <vector>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>

namespace stream {
namespace pixelk_detail {

// 64 点 Gauss-Legendre（与 canopy.cpp gauss64 同一算法、同一运行时计算，保证逐位相同）。
struct Gauss64 { double nodes[64]; double weights[64]; };
// 复用 64 点高斯积分节点和权重，避免重复构造。
inline const Gauss64& gauss64()
{
    static const Gauss64 table = [] {
        Gauss64 result{};
        constexpr int count = 64;
        constexpr double pi = 3.14159265358979323846;
        for (int i = 0; i < count; ++i) {
            double x = std::cos(pi * (i + 0.75) / (count + 0.5));
            double derivative = 0.0;
            for (int iteration = 0; iteration < 100; ++iteration) {
                double p0 = 1.0, p1 = x;
                for (int degree = 2; degree <= count; ++degree) {
                    const double current = ((2.0 * degree - 1.0) * x * p1 - (degree - 1.0) * p0) / degree;
                    p0 = p1;
                    p1 = current;
                }
                derivative = count * (x * p1 - p0) / (x * x - 1.0);
                const double step = p1 / derivative;
                x -= step;
                if (std::abs(step) < 1e-15) break;
            }
            result.nodes[i] = x;
            result.weights[i] = 2.0 / ((1.0 - x * x) * derivative * derivative);
        }
        return result;
    }();
    return table;
}

// 单位区间 32 点 Gauss-Legendre（升序；与 structured_canopy.cpp UnitGauss<32> 同一算法、同一表达式，逐位相同）。
struct Gauss32 { double nodes[32]; double weights[32]; };
// 复用 32 点高斯积分节点和权重。
inline const Gauss32& gauss32()
{
    static const Gauss32 table = [] {
        Gauss32 result{};
        constexpr int N = 32;
        constexpr double pi = 3.14159265358979323846;
        for (int i = 0; i < N; ++i) {
            double x = std::cos(pi * (i + 0.75) / (N + 0.5));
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
            result.nodes[N - 1 - i] = 0.5 * (x + 1.0);
            result.weights[N - 1 - i] = 0.5 * 2.0 / ((1.0 - x * x) * derivative * derivative);
        }
        return result;
    }();
    return table;
}

// 单位区间 N 点 Gauss-Legendre（升序；权重 1/((1−x²)P'²)，与 urban.cpp / terrain_cones.cpp unitGauss 同一算法与表达式）。
template <int N>
struct UnitGaussHalf { double nodes[N]; double weights[N]; };
// 按模板阶数缓存单位区间半表所需的高斯节点和权重。
template <int N>
inline const UnitGaussHalf<N>& unitGaussHalf()
{
    static const UnitGaussHalf<N> table = [] {
        UnitGaussHalf<N> result{};
        constexpr double pi = 3.14159265358979323846;
        for (int i = 0; i < N; ++i) {
            double x = std::cos(pi * (i + 0.75) / (N + 0.5)), derivative = 0.0;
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
            result.nodes[N - 1 - i] = 0.5 * (x + 1.0);
            result.weights[N - 1 - i] = 1.0 / ((1.0 - x * x) * derivative * derivative);
        }
        return result;
    }();
    return table;
}

}  // namespace pixelk_detail
}  // namespace stream

// 公共的 C++ 映射（两个实例化相同的部分）。
#define PX_EXP(x) ::stream::ad::exp(x)
#define PX_EXPM1(x) ::stream::ad::expm1(x)
#define PX_LOG(x) ::stream::ad::log(x)
#define PX_LOG1P(x) ::stream::ad::log1p(x)
#define PX_SQRT(x) ::stream::ad::sqrt(x)
#define PX_MIN(a, b) ::stream::ad::min(a, b)
#define PX_MAX(a, b) ::stream::ad::max(a, b)
#define PX_CLAMP(x, lo, hi) ::stream::ad::clamp(x, lo, hi)
#define PX_VAL(x) ::stream::ad::value(x)
#define PX_ISFINITE(x) ::stream::ad::isfinite(x)
#define PX_DABS(x) std::abs(x)
#define PX_DCOS(x) std::cos(x)
#define PX_DSIN(x) std::sin(x)
#define PX_DTAN(x) std::tan(x)
#define PX_DACOS(x) std::acos(x)
#define PX_DSQRT(x) std::sqrt(x)
#define PX_DEXP(x) std::exp(x)
#define PX_DLOG(x) std::log(x)
#define PX_DEXPM1(x) std::expm1(x)
#define PX_DLOG1P(x) std::log1p(x)
#define PX_DFMOD(x, y) std::fmod(x, y)
#define PX_DMIN(a, b) std::min(a, b)
#define PX_DMAX(a, b) std::max(a, b)
#define PX_DCLAMP(x, lo, hi) std::clamp(x, lo, hi)
#define PX_DPOW5(x) std::pow(x, 5.0)
#define PX_POW4(x) ::stream::ad::pow(x, 4.0)
#define PX_DSQUARE_POW(x) std::pow(x, 2.0)
#define PX_TINY 1e-300
#define PX_HUGE 1e300
#define PX_E1_SERIES_EPS 1e-17
#define PX_E1_LENTZ_EPS 1e-16
#define PX_GAUSS_NODE(i) ::stream::pixelk_detail::gauss64().nodes[i]
#define PX_GAUSS_WEIGHT(i) ::stream::pixelk_detail::gauss64().weights[i]
#define PX_NAN std::numeric_limits<double>::quiet_NaN()
// pixel_structured.h（结构化冠层，只有 double 实例化）用到的映射，保持 structured_canopy.cpp 的原常数。
#define PX_GAUSS32_NODE_AT(i) ::stream::pixelk_detail::gauss32().nodes[i]
#define PX_GAUSS32_WEIGHT_AT(i) ::stream::pixelk_detail::gauss32().weights[i]
#define PX_INF std::numeric_limits<double>::infinity()
#define PX_DATAN2(y, x) std::atan2(y, x)
#define PX_DFLOOR(x) std::floor(x)
#define PX_PHASE_DEPTH_EPS 1.0e-12
#define PX_PHASE_EQUAL_EPS 1.0e-12
#define PX_PHASE_ONE (1.0 - 1.0e-12)
#define PX_TINY2 1.0e-24
// pixel_urban.h（城市，只有 double 实例化）。
#define PX_GAUSS20_NODE_AT(i) ::stream::pixelk_detail::unitGaussHalf<20>().nodes[i]
#define PX_GAUSS20_WEIGHT_AT(i) ::stream::pixelk_detail::unitGaussHalf<20>().weights[i]
#define PX_EXCHANGE_EPS 1e-11
// pixel_cones.h（统计锥，只有 double 实例化）：锥群表以 const double* 传入；C++ 端节点不查表（与 ConeCanopy.rowTable = nullptr 相同）。
#define PX_DATAN(x) std::atan(x)
#define PX_DASIN(x) std::asin(x)
#define PX_GAUSS4_NODE_AT(i) ::stream::pixelk_detail::unitGaussHalf<4>().nodes[i]
#define PX_GAUSS4_WEIGHT_AT(i) ::stream::pixelk_detail::unitGaussHalf<4>().weights[i]
#define PX_CONE_PARAM const double* cone
#define PX_CONE_AT(i) cone[i]
// 垄行半球表：C++ 端 rowSlot ≥ 0 时取 pixelConeRowTable(slot)（terrain_cones.cpp 按 ConeCanopy.rowTable 登记，每线程一张），
// 与原 canopyAt 的 structuredNodes(structure, lai, rowTable) 相同；否则精确计算。
#define PX_CONE_NODES(s, slot, lai) pixelConeNodes(s, slot, lai)
// pixel_energy.h（能量平衡，只有 double 实例化；数学与 energy.cpp / unified_exchange.h 的 std:: 调用逐一相同）。
// pixel_shortwave.h（短波吸收，只有 double 实例化）：光谱以 PxsSpectra 指针给出（与原实现的 std::vector 元素逐一相同）。
#define PXS_PARAM const PxsSpectra& spectra
#define PXS_ARG spectra
#define PXS_DIRECT(b) spectra.direct[b]
#define PXS_DIFFUSE(b) spectra.diffuse[b]
#define PXS_PHOTON(b) spectra.photon[b]
#define PXS_RHO(b) static_cast<double>(spectra.rho[b])
#define PXS_TAU(b) static_cast<double>(spectra.tau[b])
#define PXS_SOIL(b) static_cast<double>(spectra.soil[b])
#define PXS_SHAPE_PARAM const double* shape
#define PXS_SHAPE_ARG shape
#define PXS_SHAPE(i) shape[i]
#define PXE_T double
#define PXE_VALUE(x) (x)
// 土壤热历史上限：C++ 512（7 h 内步长 ≥ 50 s），GPU 24（pixel_energy.comp，energy_gpu.h kGpuHistory）。
#define PXE_HISTORY 512
#define PXE_TINY_PIVOT 1e-300
#define PXE_FD_STEP 1e-6
#define PXE_BB_TOL 1.0e-6
#define PXE_BIG 1e300
#define PX_DPOW(x, y) std::pow(x, y)
#define PX_DCBRT(x) std::cbrt(x)
#define PX_DSINH(x) std::sinh(x)
#define PX_DLOG10(x) std::log10(x)
#define PX_DISFINITE(x) std::isfinite(x)
#define PX_DINF std::numeric_limits<double>::infinity()
#define PX_DATAN_E(x) std::atan(x)

// ---------------------------------------------------------------- double 实例化
namespace stream::pxd {
using std::abs;
// pixel_energy.h 的土柱层厚：与 heat_conduction.cpp 同一个共用库函数（运行时计算，逐位相同）。
inline double pxeLayer(int index)
{
    static const std::vector<double> layers = ::stream::unified::soilColumnLayers();
    return layers[static_cast<std::size_t>(index)];
}
#define PXE_LAYER(i) pxeLayer(i)
// pixel_shortwave.h 的光谱句柄（太阳分组 double、叶片 / 土壤 float，与 SolarBins / OpticalSpectra 同类型）。
struct PxsSpectra {
    const double* direct;
    const double* diffuse;
    const double* photon;
    const float* rho;
    const float* tau;
    const float* soil;
};
#define PX_R double
#define PX_D double
#define PX_SKIP_ZERO_FACTOR 1
#define PX_E3T(x) px_e3(x)
#include "../../shader/stream/pixel_canopy.h"
#include "../../shader/stream/pixel_structured.h"
#include "../../shader/stream/pixel_urban.h"
// 锥类上限：C++ 实例化 16（CPU 正向与成像都经单源核；锥类实际 1–3 个），GPU 核 4（pixel_cones.h 缺省值）。
#define PX_CONE_MAX_SHAPES 16
// pixel_cones.h 的节点钩子（定义在本文件后部的 pixelConeNodes，按 rowSlot 取已登记的垄行半球表）。
PxNodes pixelConeNodes(const PxStructure& s, int slot, double lai);
#include "../../shader/stream/pixel_cones.h"
#include "../../shader/stream/pixel_energy.h"
#include "../../shader/stream/pixel_shortwave.h"
#include "../../shader/stream/pixel_solar.h"
#include "../../shader/stream/pixel_meteo.h"
#undef PX_E3T
#undef PX_SKIP_ZERO_FACTOR
#undef PX_R
#undef PX_D
}  // namespace stream::pxd

// 原 C++ 冠层结构 → 单源核结构（kind：0 均质、1 垄行、2 树冠）。
#include "structured_canopy.h"
#include "terrain_cones.h"
#include "urban.h"
namespace stream {
// 将行距、方位和树冠尺度复制到像元核的结构参数。
inline pxd::PxStructure pixelStructure(const CanopyStructure& s)
{
    pxd::PxStructure p;
    p.kind = s.kind == CanopyKind::Row ? 1 : s.kind == CanopyKind::Crown ? 2 : 0;
    p.rowWidth = s.rowWidth;
    p.rowBlank = s.rowBlank;
    p.rowHeight = s.rowHeight;
    p.rowAzimuth = s.rowAzimuth;
    p.crownDensity = s.crownDensity;
    p.crownVertical = s.crownVertical;
    p.crownHorizontal = s.crownHorizontal;
    p.crownBase = s.crownBase;
    return p;
}

// 将建筑尺寸、密度和方位映射到城市核布局。
inline pxd::PxBuilding pixelBuilding(const UrbanBuilding& b)
{
    return pxd::PxBuilding{b.length, b.width, b.height, b.density, b.azimuth};
}

// CanopyNodes（row3 / crown2 节点）→ 单源核节点（逐字段拷贝）。
inline pxd::PxNodes pixelNodes(const CanopyNodes& n)
{
    pxd::PxNodes p{};
    p.count = n.count;
    p.states = n.states;
    p.split = n.split;
    p.openFraction = n.openFraction;
    for (int i = 0; i < kStructuredNodes; ++i) {
        p.capacity[i] = n.capacity[i];
        p.escape[i] = n.escape[i];
        for (int j = 0; j < kStructuredNodes; ++j) p.factors[i][j] = n.factors[i][j];
    }
    for (int s = 0; s < kStructuredStates; ++s) {
        p.radiance[s] = n.radiance[s];
        for (int k = 0; k < 2 * kStructuredNodes; ++k) p.arrive[s][k] = n.arrive[s][k];
    }
    return p;
}

// UrbanCanopy → 单源核：structure 非空（垄行 / 树冠）时连同节点一起拷贝；nodes 为空时节点数记 0。
inline pxd::PxUrbanCanopy pixelUrbanCanopy(const UrbanCanopy& c)
{
    pxd::PxUrbanCanopy p{};
    p.lai = c.lai;
    p.hotspot = c.hotspot;
    p.hasStructure = c.structure != nullptr;
    p.structure = c.structure ? pixelStructure(*c.structure) : pixelStructure(CanopyStructure{});
    p.nodes.count = 0;
    if (c.nodes) p.nodes = pixelNodes(*c.nodes);
    return p;
}

// 锥群表的锥类上限：GPU 核（pixel_imaging.comp）按 4 布局，C++ 单源核按 PX_CONE_MAX_SHAPES（16）。
constexpr int kGpuConeShapes = 4;
constexpr int kCpuConeShapes = PX_CONE_MAX_SHAPES;

// ConeTerrain 的缓存 → 单源核的锥群表（布局见 pixel_cones.h PX_CONE_*_FOR(maxShapes)）。锥类超过 maxShapes 时返回 false
// （GPU 打包：调用方留 CPU）。平地锥群（全部密度为 0）默认返回 false：GPU 核不带平地分支；C++ 与对照程序用 allowFlat。
inline bool packConeTerrain(const ConeTerrain& terrain, std::vector<double>& out, bool allowFlat = false, int maxShapes = kGpuConeShapes)
{
    const int m = maxShapes;
    out.assign(PX_CONE_STRIDE_FOR(m), 0.0);
    if (!terrain.valid()) return false;
    if (terrain.flat()) { out[1] = 1.0; return allowFlat; }
    const auto& shapes = terrain.shapes();
    if (shapes.empty() || shapes.size() > static_cast<size_t>(m)) return false;
    out[0] = static_cast<double>(shapes.size());
    out[2] = terrain.occupied();
    for (size_t k = 0; k < shapes.size(); ++k) {
        out[PX_CONE_SHAPES + 3 * k] = shapes[k].height;
        out[PX_CONE_SHAPES + 3 * k + 1] = shapes[k].radius;
        out[PX_CONE_SHAPES + 3 * k + 2] = shapes[k].density;
        for (int kh = 0; kh < PX_CONE_PARTS; ++kh) {
            out[PX_CONE_UP_FOR(m) + 3 * k + kh] = terrain.hemisphere().up[k][kh];
            out[PX_CONE_DOWN_FOR(m) + 3 * k + kh] = terrain.hemisphere().down[k][kh];
        }
    }
    const auto& sh = terrain.share();
    for (size_t f = 0; f < sh.normals.size(); ++f) {
        for (int c = 0; c < 3; ++c) out[PX_CONE_NORMALS_FOR(m) + 3 * f + c] = sh.normals[f][c];
        out[PX_CONE_AREA_FOR(m) + f] = sh.area[f];
    }
    const size_t slots = static_cast<size_t>(PX_CONE_FACETS) * m;
    for (int d = 0; d < PX_CONE_DIRECTIONS; ++d) {
        out[PX_CONE_GROUND_FOR(m) + d] = sh.groundWeight[d];
        for (size_t k = 0; k < shapes.size(); ++k) out[PX_CONE_FACETW_FOR(m) + k * PX_CONE_DIRECTIONS + d] = sh.facetWeight[k][d];
        for (size_t f = 0; f < sh.normals.size(); ++f) {
            out[PX_CONE_SEEN_FOR(m) + d * slots + f] = sh.seenNorm[d][f];
            out[PX_CONE_RECV_FOR(m) + d * slots + f] = sh.recvView[d][f];
        }
    }
    return true;
}

// 锥群冠层的垄行半球表：rowSlot 0 表示“本线程登记的那张表”（pixelConeCanopy 登记，terrain_cones 的单次调用内有效）。
inline const RowHemisphere*& pixelConeRowTable()
{
    thread_local const RowHemisphere* table = nullptr;
    return table;
}

// 将冠层参数及节点装入统计锥核使用的结构体。
inline pxd::PxConeCanopy pixelConeCanopy(const ConeCanopy& c)
{
    pxd::PxConeCanopy p{};
    p.structure = pixelStructure(c.structure);
    p.lai = c.lai;
    p.hotspot = c.hotspot;
    p.rowSlot = -1;
    if (c.rowTable && c.rowTable->ready()) {
        pixelConeRowTable() = c.rowTable;
        p.rowSlot = 0;
    }
    return p;
}

// 将城市天空与墙面交换系数映射为单源核布局。
inline pxd::PxExchange pixelExchange(const UrbanExchange& e)
{
    pxd::PxExchange p{};
    for (int i = 0; i < 5; ++i) {
        p.sky[i] = e.sky[i];
        for (int j = 0; j < 5; ++j) p.matrix[i][j] = e.matrix[i][j];
    }
    for (int k = 0; k < 4; ++k) p.wallAreas[k] = e.wallAreas[k];
    p.ok = e.ok;
    return p;
}
}  // namespace stream

// ---------------------------------------------------------------- Ad 实例化（同化）
#undef PIXEL_CANOPY_H
namespace stream::pxad {
using std::abs;
#define PX_R ::stream::Ad
#define PX_D double
// Ad 路径不跳过恰为 0 的消元因子（零值仍可能带导数），E3 用链式法则补导数 dE3/dx = −E2(x)。
#define PX_SKIP_ZERO_FACTOR 0
inline ::stream::Ad px_e3_ad(const ::stream::Ad& x);
#define PX_E3T(x) px_e3_ad(x)
#include "../../shader/stream/pixel_canopy.h"
// 为三阶指数积分补充自动微分传播规则。
inline ::stream::Ad px_e3_ad(const ::stream::Ad& x)
{
    const double v = x.v;
    const double e2 = v > 0.0 ? std::exp(-v) - v * px_e1(v) : 1.0;
    return ::stream::ad::chain(x, px_e3(v), -e2);
}
// pixel_shortwave.h 的均质分支（同化对 LAI、土壤光谱求导，2026-12-12）：土壤光谱为 float（只对 LAI 求导）或 Ad。
struct PxsSpectra {
    const double* direct;
    const double* diffuse;
    const double* photon;
    const float* rho;
    const float* tau;
    const float* soil;
    const ::stream::Ad* soilAd;
};
#undef PXS_SOIL
#define PXS_SOIL(b) (spectra.soilAd ? spectra.soilAd[b] : ::stream::Ad(static_cast<double>(spectra.soil[b])))
#define PXS_HOM_ONLY 1
#undef PIXEL_SHORTWAVE_H
#include "../../shader/stream/pixel_shortwave.h"
#undef PXS_HOM_ONLY
#undef PX_E3T
#undef PX_SKIP_ZERO_FACTOR
#undef PX_R
#undef PX_D
}  // namespace stream::pxad

// HomCanopyT 换算放在 pxad 实例化之后（两个命名空间的 PxHom 都已完整）。
#include "radiosity.h"
#include <type_traits>
namespace stream {
// HomCanopyT（hom3 节点）→ 单源核 PxHom（double → pxd，Ad → pxad；逐字段拷贝）。
template <class T>
auto pixelHom(const HomCanopyT<T>& nodes)
{
    using Hom = std::conditional_t<std::is_same_v<T, double>, pxd::PxHom, pxad::PxHom>;
    Hom h;
    for (int i = 0; i < kHomNodes; ++i) {
        h.capacity[i] = nodes.capacity[i];
        h.escape[i] = nodes.escape[i];
        for (int j = 0; j < kHomNodes; ++j) h.factors[i][j] = nodes.factors[i][j];
    }
    for (int s = 0; s < kHomStates; ++s) {
        h.radiance[s] = nodes.radiance[s];
        for (int a = 0; a < 2 * kHomNodes; ++a) h.arrive[s][a] = nodes.arrive[s][a];
    }
    return h;
}

}  // namespace stream

// pixel_cones.h 的节点钩子：rowSlot 0 取本线程登记的垄行半球表（与原 canopyAt 相同），否则精确计算。
namespace stream::pxd {
// 为统计锥场景准备冠层节点，供局部坡面计算复用。
inline PxNodes pixelConeNodes(const PxStructure& s, int slot, double lai)
{
    if (slot == 0 && ::stream::pixelConeRowTable()) {
        double covered = 1.0, opened = 1.0;
        const double open = px_openFraction(s);
        if (s.kind == 1 && open > 0.0 && open < 1.0) ::stream::pixelConeRowTable()->at(lai, covered, opened);
        return px_structuredNodes(s, lai, covered, opened);
    }
    return px_structuredNodesExact(s, lai);
}
}  // namespace stream::pxd

// ---------------------------------------------------------------- 能量平衡的 Ad 实例化（同化的残差，2026-12-12）
// pixel_energy.h 以 PXE_T = Ad、PXE_AD、PXE_RESIDUAL_ONLY 再包含一次（只编译到 pxe_fluxes：同化在收敛点求 dR/dT 与 dR/dx，
// energy.cpp energyResiduals<Ad>）。数学宏换成 ad::（对 double 参数与 std:: 完全相同），包含后恢复。
#pragma push_macro("PX_DABS")
#pragma push_macro("PX_DSQRT")
#pragma push_macro("PX_DEXP")
#pragma push_macro("PX_DLOG")
#pragma push_macro("PX_DEXPM1")
#pragma push_macro("PX_DLOG1P")
#pragma push_macro("PX_DMIN")
#pragma push_macro("PX_DMAX")
#pragma push_macro("PX_DCLAMP")
#pragma push_macro("PX_DPOW")
#pragma push_macro("PX_DCBRT")
#pragma push_macro("PX_DSINH")
#pragma push_macro("PX_DLOG10")
#pragma push_macro("PX_DISFINITE")
#pragma push_macro("PX_DATAN_E")
#pragma push_macro("PXE_T")
#pragma push_macro("PXE_VALUE")
#undef PX_DABS
#undef PX_DSQRT
#undef PX_DEXP
#undef PX_DLOG
#undef PX_DEXPM1
#undef PX_DLOG1P
#undef PX_DMIN
#undef PX_DMAX
#undef PX_DCLAMP
#undef PX_DPOW
#undef PX_DCBRT
#undef PX_DSINH
#undef PX_DLOG10
#undef PX_DISFINITE
#undef PX_DATAN_E
#undef PXE_T
#undef PXE_VALUE
#define PX_DABS(x) ::stream::ad::abs(x)
#define PX_DSQRT(x) ::stream::ad::sqrt(x)
#define PX_DEXP(x) ::stream::ad::exp(x)
#define PX_DLOG(x) ::stream::ad::log(x)
#define PX_DEXPM1(x) ::stream::ad::expm1(x)
#define PX_DLOG1P(x) ::stream::ad::log1p(x)
#define PX_DMIN(a, b) ::stream::ad::min(a, b)
#define PX_DMAX(a, b) ::stream::ad::max(a, b)
#define PX_DCLAMP(x, lo, hi) ::stream::ad::clamp(x, lo, hi)
#define PX_DPOW(x, y) ::stream::ad::pow(x, y)
#define PX_DCBRT(x) ::stream::ad::cbrt(x)
#define PX_DSINH(x) ::stream::ad::sinh(x)
#define PX_DLOG10(x) ::stream::ad::log10(x)
#define PX_DISFINITE(x) ::stream::ad::isfinite(x)
#define PX_DATAN_E(x) ::stream::ad::atan(x)
#define PXE_T ::stream::Ad
#define PXE_VALUE(x) ::stream::ad::value(x)
#define PXE_AD 1
#define PXE_RESIDUAL_ONLY 1
#undef PIXEL_ENERGY_H
namespace stream::pxad {
using std::abs;
#include "../../shader/stream/pixel_energy.h"
}  // namespace stream::pxad
#undef PXE_AD
#undef PXE_RESIDUAL_ONLY
#pragma pop_macro("PX_DABS")
#pragma pop_macro("PX_DSQRT")
#pragma pop_macro("PX_DEXP")
#pragma pop_macro("PX_DLOG")
#pragma pop_macro("PX_DEXPM1")
#pragma pop_macro("PX_DLOG1P")
#pragma pop_macro("PX_DMIN")
#pragma pop_macro("PX_DMAX")
#pragma pop_macro("PX_DCLAMP")
#pragma pop_macro("PX_DPOW")
#pragma pop_macro("PX_DCBRT")
#pragma pop_macro("PX_DSINH")
#pragma pop_macro("PX_DLOG10")
#pragma pop_macro("PX_DISFINITE")
#pragma pop_macro("PX_DATAN_E")
#pragma pop_macro("PXE_T")
#pragma pop_macro("PXE_VALUE")
