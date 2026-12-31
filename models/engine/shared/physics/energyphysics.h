// ==========================================================================
// 文件：energyphysics.h
// 功能：FacetRT/FacetEB（面元能量平衡）的物理公式与数值小求解器，纯头文件、无 Vulkan 依赖。
// 主要模块：
//   1. 能量平衡收敛判据（残差阈值 2 W m-2、失败面元比例 < 0.1 %、等效温度残差 ≤ 0.5 K）
//   2. 土壤 17 层有限体积（深 3 m）的后向欧拉响应 T_i = offset_i + slope_i * T_surface
//   3. 阳照/阴影两态之间的面积守恒状态转移（sunlitStateTransfer）
//   4. 建筑墙/屋面多层（最多 6 层 × 10 单元）有限体积及室内 Robin 边界的同类响应
//   5. Monin-Obukhov 相似函数 psiM/psiH/phiH 与冠层空气动力学阻抗 aerodynamics()
//   6. DOE-2 表面对流换热与 1/L 估计（inverseObukhov）
//   7. 叶片温度牛顿-二分求根（temperatureRoot）与叶温-气孔阻抗耦合求解（coupledLeaf、stomatalRoot）
// 数据流：facetrtcore.cpp 在每个节点先调用 soilResponse/wallResponse 把内部消元成对表面温度的
//   线性响应，耦合迭代中只更新表面温度；再用 aerodynamics 得到叶/土阻抗，用 doe2Exchange 计算
//   表面对流换热，最后用 facetEnergyViolation 与分位数判据判断是否收敛。
// 约定：温度 K；热通量 W m-2；阻抗 s m-1；导度 m s-1；长度 m；容积热容 J m-3 K-1；
//   土壤/墙体通量 flux 以向下（进入介质）为正；逆 Obukhov 长度 1/L 单位 m-1，ζ = z/L 限于 [-5, 1]。
// 与其他文件：facetrtcore.cpp 调用下述 CPU 实现；GPU 求解入口在 faceteb 的 energy.comp，二者并非同一份源码。
// ==========================================================================

#pragma once
#include "physical_constants.h"
// 2026-12-08 公式统一（规范 §0）：稳定度、粗糙子层、阵风、kB⁻¹、整体阻抗、阻抗网络、DOE-2 等统一调用共用库。
#include "unified_exchange.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace facetphysics {

// 模块：能量单元温度的统一限幅（2026-11-28 stream-engine / STREAM 统一：FacetEB 原为 [220, 360] K，
// VoxelEB [220, 373] K，STREAM [175, 380] K，统一取 STREAM 的范围）。叶温求根括号、非叶面元牛顿更新共用。
inline constexpr double surfaceTemperatureMinK = 175.0;
inline constexpr double surfaceTemperatureMaxK = 380.0;

// 模块：能量平衡收敛判据。单个面元侧的残差 R = 净辐射 + 内部/源项 - 显热 - 潜热 - 储热
// （物体面元再减光伏）；|R| ≥ 2 W m-2 或非有限数即为“失败”。
inline constexpr double facetEnergyResidualThreshold = 2.0;
// Cap on the largest temperature-equivalent residual |R| / (dR/dT) of any
// facet side. The 0.1 % count alone let a converged node keep a few facets
// tens of W/m2 (> 1 K) out of balance.
inline constexpr double facetEnergyMaxEquivalentK = 0.5;
// 残差非有限或绝对值达到阈值时，将对应面元侧计为未收敛。
inline bool facetEnergyViolation(double residual) {
    return !std::isfinite(residual) || std::abs(residual) >= facetEnergyResidualThreshold;
}
// 收敛条件之一：失败面元数占比严格小于 0.1 %（无面元时视为未收敛）。
inline bool facetEnergyConverged(uint32_t failingFacets, uint32_t totalFacets) {
    // Strictly less than 0.1%; integer arithmetic avoids boundary rounding.
    return totalFacets > 0 && uint64_t(failingFacets) * 1000U < totalFacets;
}
// 完整收敛条件：失败面元比例达标，且最大等效温度残差（|R| / (dR/dT)，K）有限并 ≤ 0.5 K。
// （2026-12-05 起 FacetEB 节点迭代改用下面的分位数版本；本函数保留给其他调用方与测试。）
inline bool facetEnergyConverged(uint32_t failingFacets, uint32_t totalFacets,
                                 double maximumEquivalentK) {
    return facetEnergyConverged(failingFacets, totalFacets) &&
        std::isfinite(maximumEquivalentK) &&
        maximumEquivalentK <= facetEnergyMaxEquivalentK;
}
// 分位数版本（2026-12-05，审阅 F2）：等效温度残差超过 0.5 K 的面元也必须少于 0.1 %（即 99.9 % 分位数 ≤ 0.5 K），
// 最大值只进诊断。原先要求“全场最大值 ≤ 0.5 K”：弱风强光下少数叶片的气孔–叶温联立根很平，每轮总有几个叶片
// 换一个根，最大值永远压不下去，节点跑满迭代上限（结果相同，只是多花数倍时间）。
inline bool facetEnergyConvergedQuantile(uint32_t failingFacets, uint32_t equivalentFailingFacets,
                                         uint32_t totalFacets) {
    return facetEnergyConverged(failingFacets, totalFacets) &&
        facetEnergyConverged(equivalentFailingFacets, totalFacets);
}

// 模块：土壤一维热传导（FacetEB 土壤方法 2 的土柱）。
// 2026-12-08 公式统一（规范 §1.17）：网格改为共用库 soilColumnLayers()：顶层 1 cm，逐层 ×1.3，到 3 m
// （17 个单元，最后一层并入余量 0.8153 m），下边界改为零通量（原 12 层到 3 m、底部 Dirichlet 固定初始土温）。
// 单元中心离散；上边界是待求的表面温度。
inline constexpr std::array<double, 18> makeSoilEdges() {
    std::array<double, 18> edges{};
    double thickness = stream::unified::kColumnTopLayer;
    for (size_t i = 1; i + 1 < edges.size(); ++i) {
        edges[i] = edges[i - 1] + thickness;
        thickness *= stream::unified::kColumnGrowth;
    }
    edges.back() = stream::unified::kColumnDepth;
    return edges;
}
inline constexpr std::array<double, 18> soilEdges = makeSoilEdges();
inline constexpr size_t soilLayers = soilEdges.size() - 1;
using SoilProfile = std::array<double, soilLayers>;
// 土壤对表面温度的线性响应：消去内部单元后，新时刻各层温度 T_i = offset_i + slope_i * Ts，
// conductance 为表面到第 1 层中心的导热导度（W m-2 K-1）。flux() 返回进入土壤的热通量 G（W m-2）。
struct SoilResponse {
    SoilProfile offset{}, slope{}; // T_i(new) = offset_i + slope_i * T_surface(new)
    double conductance{};
    // 由首层温度响应求入土热通量相对于表面温度的斜率。
    double fluxSlope() const { return conductance * (1 - slope[0]); }
    // 代入当前表面温度求向下为正的土壤热通量。
    double flux(double surface) const { return conductance * ((1 - slope[0]) * surface - offset[0]); }
    // 从线性响应重建全部土层的新时刻温度。
    SoilProfile profile(double surface) const {
        SoilProfile result{};
        for (size_t i = 0; i < soilLayers; ++i) result[i] = offset[i] + slope[i] * surface;
        return result;
    }
};

// Area-conserving transfer between the sunlit (0) and shaded (1) thermal
// states of one surface when its sunlit part changes from pOld to pNew. The
// area that changes state carries its own history: if p falls, the share
// pOld-pNew leaves the sunlit state and is merged into the shaded state
// (area-weighted mean), otherwise pNew-pOld moves from shaded to sunlit. The
// donor state keeps its values, so sum(p * C * T) is unchanged. `target` < 0
// means nothing moves (p unchanged); then no value may be touched.
struct SunlitStateTransfer { int target{-1}; double keep{1}, take{0}; };
// 按日照面积变化求两种状态之间的转移权重，供历史量守恒混合。
inline SunlitStateTransfer sunlitStateTransfer(double pOld, double pNew) {
    SunlitStateTransfer t;
    if (!(pOld != pNew) || !std::isfinite(pOld) || !std::isfinite(pNew)) return t;
    pOld = std::clamp(pOld, 0.0, 1.0); pNew = std::clamp(pNew, 0.0, 1.0);
    if (pOld == pNew) return t;
    const bool toShade = pNew < pOld;
    const double moved = std::abs(pOld - pNew);
    const double resident = toShade ? 1.0 - pOld : pOld;
    t.target = toShade ? 1 : 0;
    t.keep = resident / (resident + moved);
    t.take = moved / (resident + moved);
    return t;
}
// 把转移系数应用到一对晴/阴状态量（温度、土壤/墙体剖面各层等）：只改写接收一侧，供体不变。
template <class T>
inline void applySunlitStateTransfer(const SunlitStateTransfer& t, T& sunlit, T& shaded) {
    if (t.target < 0) return;
    T& target = t.target == 0 ? sunlit : shaded;
    const T& source = t.target == 0 ? shaded : sunlit;
    target = static_cast<T>(t.keep * static_cast<double>(target) + t.take * static_cast<double>(source));
}

// 模块：土壤后向欧拉响应。输入：上一时刻剖面 previous（K）、底边界温度（K）、导热系数
// （W m-1 K-1）、容积热容（J m-3 K-1）、时间步 dt（s）；输出：SoilResponse。
// 用追赶法（Thomas）的前向消元与回代，同时携带“对表面温度的系数”（boundary）以得到 slope。
// Backward Euler: C_i (T_i-new - T_i-old)/dt = q_upper - q_lower.
// Eliminate the tridiagonal interior once per node, not once per EB iteration.
// 2026-12-08 公式统一（规范 §1.17）：下边界零通量；bottomTemperature 参数保留（接口兼容），不再参与计算。
// 2026-12-09 方法选项（决定 #7，soilBottomBoundary）：fixedBottom = true（fixedTemperature，隐藏选项）时最深单元经半层距离
// 连到 3 m 处的固定温度 bottomTemperature（K，c9dd762 原 Dirichlet 离散）；缺省 false = 零通量（推荐，逐位同原式）。
inline SoilResponse soilResponse(const SoilProfile& previous, double bottomTemperature,
                                 double conductivity, double volumetricCapacity, double dt, bool fixedBottom = false) {
    // 步骤 1：参数必须为正且有限，否则直接抛错，避免静默产生 NaN。
    if (!(conductivity > 0 && volumetricCapacity > 0 && dt > 0) ||
        !std::isfinite(conductivity + volumetricCapacity + dt) || (fixedBottom && !std::isfinite(bottomTemperature)))
        throw std::runtime_error("Invalid FacetEB soil thermal parameters");
    // 步骤 2：逐层组装三对角方程并前向消元；第 0 层的上邻是表面（取半个单元距离），
    // boundary[i] 记录 Ts 对该层方程右端的贡献系数。
    SoilProfile upper{}, diagonal{}, rhs{}, boundary{};
    for (size_t i = 0; i < soilLayers; ++i) {
        if (!std::isfinite(previous[i])) throw std::runtime_error("Nonfinite soil profile");
        const double width = soilEdges[i + 1] - soilEdges[i];
        // up/down：与上/下相邻节点的导度；两单元中心间距为两侧半宽之和，首/末单元到边界取半宽。
        const double up = conductivity / (i ? .5 * (soilEdges[i + 1] - soilEdges[i - 1]) : .5 * width);
        // 最深单元下边界零通量（规范 §1.17），down = 0；固定底温时为到底边界的半宽导度。
        const double down = i + 1 < soilLayers ? conductivity / (.5 * (soilEdges[i + 2] - soilEdges[i]))
            : fixedBottom ? conductivity / (.5 * width) : 0.0;
        const double storage = volumetricCapacity * width / dt;
        diagonal[i] = storage + up + down;
        upper[i] = i + 1 < soilLayers ? -down : 0;
        rhs[i] = storage * previous[i] + (fixedBottom && i + 1 == soilLayers ? down * bottomTemperature : 0.0);
        boundary[i] = i == 0 ? up : 0;
        if (i) {
            const double factor = -up / diagonal[i - 1];
            diagonal[i] -= factor * upper[i - 1];
            rhs[i] -= factor * rhs[i - 1];
            boundary[i] -= factor * boundary[i - 1];
        }
    }
    SoilResponse response;
    // 表面到第 1 层中心的导度，用于 flux()/fluxSlope()。
    response.conductance = conductivity / (.5 * (soilEdges[1] - soilEdges[0]));
    // 步骤 3：从最深层向上回代，分别得到 offset 与 slope（二者都是对 Ts 线性展开的系数）。
    for (size_t i = soilLayers; i-- > 0;) {
        response.offset[i] = (rhs[i] - (i + 1 < soilLayers ? upper[i] * response.offset[i + 1] : 0)) / diagonal[i];
        response.slope[i] = (boundary[i] - (i + 1 < soilLayers ? upper[i] * response.slope[i + 1] : 0)) / diagonal[i];
    }
    return response;
}

// Building wall/roof construction (FacetEB material wallMode "wall"): up to
// maxWallLayers layers from the outer to the inner face. Every layer is split
// into the same cell-centred finite volumes refined towards both of its faces.
// The outer face carries the solved surface temperature; the inner face
// exchanges with the indoor air (combined convection + radiation h_in) through
// the half-cell conduction: q_in = (T_last - T_in) / (w/2k + 1/h_in). Two
// cells of one layer are coupled by k / ((w_a + w_b)/2); cells on either side
// of a layer interface by the series resistance w_a/2k_a + w_b/2k_b (the
// width-weighted harmonic mean). One layer is the original homogeneous slab,
// operation for operation.
inline constexpr std::array<double, 11> wallEdgeFractions{0, .025, .07, .15, .3, .5, .7, .85, .93, .975, 1};
inline constexpr size_t wallCellsPerLayer = wallEdgeFractions.size() - 1;
inline constexpr size_t maxWallLayers = 6;
inline constexpr size_t maxWallCells = wallCellsPerLayer * maxWallLayers;
using WallProfile = std::array<double, maxWallCells>;
// 墙体单层参数：thickness（m）、conductivity（W m-1 K-1）、volumetricCapacity（J m-3 K-1）；
// 缺省值对应单层均质板。2026-12-08 参数统一：缺省改为城市 T5（urban_spec.h）同一套墙体
// 0.5 m / 1.5 / 1.0e6，室温由 kIndoorTemperature 统一给定。
// 2026-12-08 公式统一（规范 §1.18）：h_in 8 → 7.69 W m-2 K-1（ISO 6946 Rsi = 0.13 m2 K W-1，共用库 kIndoorConvection）。
struct WallLayer {
    double thickness{.5}, conductivity{1.5}, volumetricCapacity{1.0e6};
};
// 多层墙体/屋面：layers[0] 为最外层。每层固定分 wallCellsPerLayer 个单元，
// 单元 i 属于第 i / wallCellsPerLayer 层。indoorK 为室内空气温度（K），
// indoorCoefficient 为室内综合换热系数 h_in（W m-2 K-1，含对流与辐射）。
struct WallSlab {
    std::array<WallLayer, maxWallLayers> layers{};
    size_t layerCount{1};
    double indoorK{stream::unified::kIndoorTemperature}, indoorCoefficient{stream::unified::kIndoorConvection};
    // 参数校验：层数 1–6，单层厚度 ≤ 5 m 且总厚 ≤ 5 m，各物性为正有限数，
    // 室内温度在 (200, 400) K 内；不合格抛 std::runtime_error。
    void validate() const {
        double total = 0;
        bool valid = layerCount >= 1 && layerCount <= maxWallLayers && indoorCoefficient > 0 &&
                     indoorK > 200 && indoorK < 400 && std::isfinite(indoorK + indoorCoefficient);
        for (size_t l = 0; valid && l < layerCount; ++l) {
            const auto& layer = layers[l];
            valid = layer.thickness > 0 && layer.thickness <= 5 && layer.conductivity > 0 &&
                    layer.volumetricCapacity > 0 &&
                    std::isfinite(layer.thickness + layer.conductivity + layer.volumetricCapacity);
            total += layer.thickness;
        }
        if (!valid || !(total <= 5))
            throw std::runtime_error("Invalid FacetEB wall parameters (layers/thickness, lambdas, rhos, cs, indoor)");
    }
    // 按材料层数和每层固定分段数计算墙体离散单元总数。
    size_t cells() const { return layerCount * wallCellsPerLayer; }
    // 由单元全局索引定位所属材料层。
    const WallLayer& layerOf(size_t i) const { return layers[i / wallCellsPerLayer]; }
    // 累加各材料层厚度得到墙体总厚度。
    double thickness() const {
        double sum = 0;
        for (size_t l = 0; l < layerCount; ++l) sum += layers[l].thickness;
        return sum;
    }
    // 以层内相邻边界之差乘材料层厚度，求当前单元实际宽度。
    double width(size_t i) const {
        const size_t j = i % wallCellsPerLayer;
        return layerOf(i).thickness * (wallEdgeFractions[j + 1] - wallEdgeFractions[j]);
    }
    // 读取当前单元所属材料的导热率。
    double conductivity(size_t i) const { return layerOf(i).conductivity; }
    // 读取当前单元所属材料的体积热容。
    double capacity(size_t i) const { return layerOf(i).volumetricCapacity; }
    // Conductance between cells i - 1 and i (0 < i < cells()).
    double innerConductance(size_t i) const {
        if (i % wallCellsPerLayer) return conductivity(i) / (.5 * (width(i) + width(i - 1)));
        return 1.0 / (.5 * width(i - 1) / conductivity(i - 1) + .5 * width(i) / conductivity(i));
    }
    // Conductance between the outer surface and the first cell centre.
    double surfaceConductance() const { return conductivity(0) / (.5 * width(0)); }
    // 串联最内半单元热阻和室内表面换热热阻，求等效导度。
    double indoorConductance() const {
        const size_t last = cells() - 1;
        return 1.0 / (.5 * width(last) / conductivity(last) + 1.0 / indoorCoefficient);
    }
    // 最内层单元到室内空气的热流（W m-2，指向室内为正）。
    double indoorFlux(const WallProfile& p) const { return indoorConductance() * (p[cells() - 1] - indoorK); }
    // 墙体内表面温度（K）：室内气温加上热流经 h_in 的温降。
    double innerSurfaceK(const WallProfile& p) const { return indoorK + indoorFlux(p) / indoorCoefficient; }
    // 单位墙面积的热含量 Σ C_i * w_i * T_i（J m-2，以 0 K 为基准），用于储热/闭合诊断。
    double heat(const WallProfile& p) const {
        double sum = 0;
        for (size_t i = 0; i < cells(); ++i) sum += capacity(i) * width(i) * p[i];
        return sum;
    }
    // Steady conduction between the surface and the indoor air (series
    // resistances of the layers and 1/h_in).
    WallProfile steadyProfile(double surfaceK) const {
        double resistance = 0;
        for (size_t l = 0; l < layerCount; ++l) resistance += layers[l].thickness / layers[l].conductivity;
        const double total = resistance + 1.0 / indoorCoefficient;
        WallProfile p{};
        double before = 0;
        for (size_t i = 0; i < cells(); ++i) {
            const size_t j = i % wallCellsPerLayer;
            const auto& layer = layerOf(i);
            // before：当前层之前各整层的热阻之和（m2 K W-1）。
            if (i && !j) before += layers[i / wallCellsPerLayer - 1].thickness / layers[i / wallCellsPerLayer - 1].conductivity;
            const double depth = layer.thickness * .5 * (wallEdgeFractions[j] + wallEdgeFractions[j + 1]);
            p[i] = surfaceK + (indoorK - surfaceK) * (before + depth / layer.conductivity) / total;
        }
        return p;
    }
};
// 墙体对表面温度的线性响应，含义同 SoilResponse；cells 为有效单元数。
struct WallResponse {
    WallProfile offset{}, slope{}; // T_i(new) = offset_i + slope_i * T_surface(new)
    double conductance{};
    size_t cells{};
    // 由外层响应求进入墙体的热通量对外表温度的导数。
    double fluxSlope() const { return conductance * (1 - slope[0]); }
    // 以外表面温度计算进入墙体的传导热通量。
    double flux(double surface) const { return conductance * ((1 - slope[0]) * surface - offset[0]); }
    // 重建墙体有效单元的新温度，不遍历未使用的预留空间。
    WallProfile profile(double surface) const {
        WallProfile result{};
        for (size_t i = 0; i < cells; ++i) result[i] = offset[i] + slope[i] * surface;
        return result;
    }
};
// Backward Euler, as soilResponse, with the indoor Robin boundary.
// innerSource (W m-2 of wall area, default 0): internal heat released in the
// innermost cell (machinery behind a ship plate); 0 leaves the old arithmetic.
inline WallResponse wallResponse(const WallProfile& previous, const WallSlab& slab, double dt, double innerSource = 0) {
    // 步骤 1：先校验墙体与时间步，非法输入直接抛错。
    slab.validate();
    if (!(dt > 0)) throw std::runtime_error("Invalid FacetEB wall time step");
    const size_t n = slab.cells();
    // 步骤 2：组装三对角并前向消元；最内层以室内 Robin 边界（indoorConductance、indoorK）闭合。
    WallProfile upper{}, diagonal{}, rhs{}, boundary{};
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(previous[i])) throw std::runtime_error("Nonfinite wall profile");
        const double width = slab.width(i);
        const double up = i ? slab.innerConductance(i) : slab.surfaceConductance();
        const double down = i + 1 < n ? slab.innerConductance(i + 1) : slab.indoorConductance();
        const double storage = slab.capacity(i) * width / dt;
        diagonal[i] = storage + up + down;
        upper[i] = i + 1 < n ? -down : 0;
        rhs[i] = storage * previous[i] + (i + 1 == n ? down * slab.indoorK : 0);
        // 内热源（如船体钢板后的机械热）加到最内单元；为 0 时算术与旧版完全一致。
        if (i + 1 == n && innerSource != 0) rhs[i] += innerSource;
        boundary[i] = i == 0 ? up : 0;
        if (i) {
            const double factor = -up / diagonal[i - 1];
            diagonal[i] -= factor * upper[i - 1];
            rhs[i] -= factor * rhs[i - 1];
            boundary[i] -= factor * boundary[i - 1];
        }
    }
    WallResponse response;
    response.cells = n;
    response.conductance = slab.surfaceConductance();
    // 步骤 3：回代得到 offset 与 slope。
    for (size_t i = n; i-- > 0;) {
        response.offset[i] = (rhs[i] - (i + 1 < n ? upper[i] * response.offset[i + 1] : 0)) / diagonal[i];
        response.slope[i] = (boundary[i] - (i + 1 < n ? upper[i] * response.slope[i + 1] : 0)) / diagonal[i];
    }
    return response;
}

// 2026-12-08 公式统一（规范 §1.1）：ψm/ψh/φh 改为共用库 stream::unified::psim/psih/phih（Paulson/Dyer，ζ 夹到 [−5, 1]），
// 这里只保留旧名的薄包装。
inline double psiM(double zeta) { return stream::unified::psim(zeta); }
// 调用统一热量稳定度积分修正函数。
inline double psiH(double zeta) { return stream::unified::psih(zeta); }
// 调用统一热量稳定度梯度函数。
inline double phiH(double zeta) { return stream::unified::phih(zeta); }
// 空气动力学结果：叶片/土壤的显热-水汽交换阻抗（s m-1）、摩擦速度 u*（m s-1）、
// 有效高度 effectiveHeight（= 参考高度 - 位移高度 d，m，用于把 1/L 换算成 ζ）、
// 位移高度 displacement 与动量粗糙度 roughness（m，供物体面元把参考风换算到面心高度，规范 §1.7）。
struct Aerodynamics {
    float leafResistance{}, soilResistance{};
    double frictionVelocity{}, effectiveHeight{};
    double displacement{}, roughness{.01};
};
// 裸地整体阻抗的 kB⁻¹ 输入（规范 §1.4）：sensible 为柱平均显热（W m-2，Yang 2008 的 T* 用），
// density 空气密度，viscosity 空气运动黏度 ν（m2 s-1，≤0 取 15 °C 值），kbOverride > 0 为显式覆盖。
struct BareSoilExchange {
    double sensible{0}, density{1.2}, viscosity{-1}, kbOverride{0};
};
// 模块：单个地面柱的冠层空气动力学阻抗。
// 输入：参考高度（m）、有效风速（m s-1，调用方已并入 Deardorff w*，规范 §1.3）、冠层高度 height（m）、LAI、
// 叶宽 leafWidth（m）、1/L（m-1，缺省 0 即中性）、裸地 kB⁻¹ 输入；输出：Aerodynamics。
// 2026-12-08 公式统一：
//   §1.4/§1.5 裸地：z0m = 0.01 m、d = 0，z0h = z0m·e^{−kB⁻¹}（Yang 2008），ra = bulkResistance（共用库）；
//             原为 z0h = z0m、z = max(2, zref) − 0.01。
//   §1.2 粗糙子层 rar 与冠顶 Kh 改为 st 的 Garratt φ* 形式（roughnessSublayerResistance、canopyTopKh），替换 8 点 φH 积分。
//   §1.10 删除 SCOPE 的 (LAI+1) 放大：叶（按单片叶面积）= LAI·above + 70√(w/u)，土壤 = above + rws + rbs（rbs = 10）。
//   §1.4 LAI 过渡统一为 st 的 smoothstep(LAI/0.5)：土壤阻抗、u*、d、ln z0 按权重在冠层与裸地之间混合（叶阻抗不混合）；
//        原为 LAI ≤ 0.01 硬切换。
inline Aerodynamics aerodynamics(double referenceHeight, double wind, double height,
                                 double lai, double leafWidth, double inverseL = 0,
                                 const BareSoilExchange& bareInput = {},
                                 stream::unified::CanopyResistanceNetwork network = stream::unified::CanopyResistanceNetwork::ground) {
    namespace ue = stream::unified;
    // cd 冠层拖曳系数 0.2；cr、cssoil 为 Raupach (1994) 的粗糙元/基底拖曳系数。
    constexpr double kappa = physconst::kVonKarman, cd = .2, cr = .35, cssoil = .01;
    const double u = std::max(ue::kMinWind, std::isfinite(wind) ? wind : 0.0);
    // 步骤 1：裸地整体阻抗（d = 0，z0m = 0.01 m），kB⁻¹ 用 Yang 2008（或显式覆盖）。
    const double zBare = std::max(2.0, referenceHeight), z0Bare = .01;
    const double ustarBare = ue::frictionVelocity(u, zBare, z0Bare, inverseL);
    const double viscosity = bareInput.viscosity > 0 ? bareInput.viscosity : ue::airKinematicViscosity(-1.0, -1.0);
    const double kb = ue::heatRoughnessKb(ue::kKbYang2008, z0Bare, ustarBare, bareInput.sensible,
                                          bareInput.density, viscosity, bareInput.kbOverride);
    const double rBare = std::max(1.0, ue::bulkResistance(zBare, z0Bare, kb, u, inverseL));
    const Aerodynamics bare{static_cast<float>(rBare), static_cast<float>(rBare), ustarBare, zBare, 0.0, z0Bare};
    if (!(height > .01) || !(lai > 0)) return bare;
    // 步骤 2：有植被冠层。参考高度至少高出冠层顶 max(2 m, 0.5h)。
    const double h = height, area = lai;
    const double z = std::max(referenceHeight, h + std::max(2.0, .5 * h));
    // 步骤 3：Raupach 位移高度 d、粗糙度 z0 与摩擦速度 u*。
    const double sq = std::sqrt(20.6 * area / 2);
    const double g1 = std::max(3.3, std::pow(cssoil + cr * area / 2, -0.5));
    const double d = h * (1 + std::expm1(-sq) / sq);
    const double z0 = (h - d) * std::exp(-kappa * g1 + .2);
    const double zr = 2.5 * h, n = cd * area / (2 * kappa * kappa);
    const double ustar = ue::frictionVelocity(u, z - d, z0, inverseL);
    // 步骤 4：惯性子层 rai（参考高度高于 zr 时）与粗糙子层 rar（Garratt φ*，共用库）。
    const double rai = z > zr ? (std::log((z - d) / (zr - d)) - ue::psih(ue::zeta(z - d, inverseL)) +
        ue::psih(ue::zeta(zr - d, inverseL))) / (kappa * ustar) : 0;
    const double rar = ue::roughnessSublayerResistance(ustar, zr, h, d, inverseL);
    // 步骤 5：冠顶 Kh（st 形式的稳定度修正）、冠顶风速 uh、z0+d 处风速 uz0。
    const double kh = ue::canopyTopKh(ustar, zr, h, d, inverseL);
    const double uh = std::max(.01, ustar / kappa *
        (std::log((h - d) / z0) - ue::psim(ue::zeta(h - d, inverseL)) + ue::psim(ue::zeta(z0, inverseL))));
    const double uz0 = uh * std::exp(n * ((z0 + d) / h - 1));
    // 步骤 6：冠层内 rac（冠层顶到 z0+d）与 rws（z0+d 到土面 0.01 m）。
    const auto profile = [&](double y) { return std::log(std::tanh(n * y / (2 * h))); };
    const double scale = h * std::sinh(n) / (n * kh);
    const double rac = scale * (profile(h) - profile(z0 + d));
    const double rws = scale * (profile(z0 + d) - profile(.01));
    // 步骤 7：阻抗网络（规范 §1.10）：共同路径 above；叶按单片叶面积，土壤按地面面积。
    // 2026-12-09 方法选项（决定 #6）：network = scope 时为 SCOPE (LAI+1) 网络（共用库 canopy*Resistance 分派，ground 同原式）。
    const double above = rai + rar + rac;
    const double leaf = std::max(1.0, ue::canopyLeafResistancePerLeaf(network, above, area, leafWidth, uz0));
    const double soilCanopy = std::max(1.0, ue::canopySoilResistance(network, above, area, rws, 10.0));
    if (!std::isfinite(leaf + soilCanopy)) throw std::runtime_error("Nonfinite FacetEB aerodynamic resistance");
    // 步骤 8：稀疏植被过渡（st smoothstep(LAI/0.5)）。
    const double x = std::clamp(area / 0.5, 0.0, 1.0), weight = x * x * (3.0 - 2.0 * x);
    Aerodynamics result;
    result.leafResistance = static_cast<float>(leaf);
    result.soilResistance = static_cast<float>(weight * soilCanopy + (1.0 - weight) * rBare);
    result.frictionVelocity = weight * ustar + (1.0 - weight) * ustarBare;
    result.displacement = weight * d;
    result.roughness = std::exp(weight * std::log(std::max(z0, 1.0e-5)) + (1.0 - weight) * std::log(z0Bare));
    result.effectiveHeight = weight * (z - d) + (1.0 - weight) * zBare;
    return result;
}
// 2026-12-08 公式统一（规范 §1.3）：删除 Kondo & Ishida (1997) 地面自由对流（groundFreeConductance /
// groundExchange）。低风与对流时的交换增强改为所有组分统一的 Deardorff w* 有效风速 U_eff = hypot(U, w*)
// （stream::unified::convectiveVelocity / effectiveWind，由调用方用场景平均显热计算后作为 wind 传入）。

// 模块：逆 Obukhov 长度 1/L = -κ g H / (ρ cp T u*^3)（m-1）；ζ = (z-d)/L 先限幅到 [-5, 1] 再换算回 1/L。
// 2026-12-08 公式统一（规范 §1.1）：改为调用共用库 stream::unified::inverseObukhov（同式）。
inline double inverseObukhov(double sensibleHeat, double rho, double temperature, const Aerodynamics& a) {
    return stream::unified::inverseObukhov(sensibleHeat, rho, temperature, a.frictionVelocity, a.effectiveHeight);
}

// 模块：DOE-2 外表面对流换热（规范 §1.7）。faces = 1：单个换热面（墙板外侧、水面以外的一面物体），
// cosTilt 为该面法向与竖直向上夹角的余弦；faces = 2：薄壳两面（法向余弦 ±cosTilt）之和。
// deltaT = T_surf − T_air；wind 为面心高度的局地风（≥ 0.05）；roughness 为 R_f；exposure 风向未知时取平均。
// 返回总导热 h（W m-2 K-1）与显热对温度的斜率 d(h·ΔT)/dT = h + ΔT·dh/dΔT（TARP h_n ∝ |ΔT|^⅓）。
struct ConvectionExchange { double coefficient, slope; };
// 按 DOE-2 组合自然与强迫对流，返回求解温度所需的换热信息。
inline ConvectionExchange doe2Exchange(double deltaT, double cosTilt, double wind, double roughness, int faces,
                                       int exposure = stream::unified::kExposureAverage, bool urbanRoof = false) {
    namespace ue = stream::unified;
    // A2-5：与 ue::doe2Convection 用同一规则清洗 R_f，避免非法 R_f 时 h 与斜率 dh/dT 不一致。
    const double rf = std::isfinite(roughness) && roughness > 0.0 ? roughness : ue::kRoughnessMediumRough;
    ConvectionExchange out{0.0, 0.0};
    for (int face = 0; face < std::max(1, std::min(faces, 2)); ++face) {
        const double c = face == 0 ? cosTilt : -cosTilt;
        // 2026-12-08 参数统一：只将城市水平屋面的朝上侧视为迎风；与 ue_urbanExposure 同一浮点容差。
        const int sideExposure = urbanRoof && c >= 1.0f - 1.0e-6f ? ue::kExposureWindward : exposure;
        const double h = ue::doe2Convection(deltaT, c, wind, rf, sideExposure);
        // dh/dΔT·ΔT = dh/dh_n · h_n/3（h_n ∝ |ΔT|^⅓；平均暴露按两种强迫项分别求导后平均）。
        const double hn = ue::tarpNaturalConvection(deltaT, c);
        double dhdhn = 0.0;
        const auto partial = [&](int e) {
            const double f = ue::doe2ForcedTerm(wind, e);
            const double root = std::sqrt(hn * hn + f * f);
            return 1.0 + rf * ((root > 0 ? hn / root : 0.0) - 1.0);
        };
        if (sideExposure == ue::kExposureAverage) dhdhn = 0.5 * (partial(ue::kExposureWindward) + partial(ue::kExposureLeeward));
        else dhdhn = partial(sideExposure);
        out.coefficient += h;
        out.slope += h + dhdhn * hn / 3.0;
    }
    return out;
}
// 模块：叶片求根的未收敛诊断计数（进程内全局，原子计数，可在多线程求解中安全累加）。
// 只统计、不改变任何求解结果：temperatureRoot / coupledLeaf 在未满足收敛条件而退出时各加 1，
// 由 facetrtcore.cpp 在每次运行开始时清零、结束时写入日志与 faceteb_run.json 的 solverDiagnostics。
struct SolverDiagnostics {
    std::atomic<std::uint64_t> temperatureRootCalls{0};        // temperatureRoot 调用次数
    std::atomic<std::uint64_t> temperatureRootUnconverged{0};  // 其中未收敛退出的次数（括号收窄到容差仍不满足修正条件，或 32 次用完）
    std::atomic<std::uint64_t> coupledLeafCalls{0};            // coupledLeaf 调用次数
    std::atomic<std::uint64_t> coupledLeafUnconverged{0};      // 其中 24 次 ln r_s 二分用完仍未满足容差的次数
    // 在新统计区间开始前清零温度及叶片耦合求解计数。
    void reset() {
        temperatureRootCalls = 0; temperatureRootUnconverged = 0;
        coupledLeafCalls = 0; coupledLeafUnconverged = 0;
    }
};
// 提供共享求根诊断计数器，便于汇总各次调用的失败统计。
inline SolverDiagnostics& solverDiagnostics() {
    static SolverDiagnostics diagnostics;
    return diagnostics;
}

// 模块：叶片温度与气孔阻抗的耦合求解。leafThermalToleranceK 为叶温内层求根容差（K）。
inline constexpr double leafThermalToleranceK = 0.01;
// Fixed-resistance thermal equation is monotone; safeguard Newton by its bracket.
// 说明：括号固定为 [surfaceTemperatureMinK, surfaceTemperatureMaxK] = [175, 380] K（2026-11-28 前为 [220, 360]）。
// 真实根在括号外时会被钳在边界；
// 32 次未收敛或括号收窄到容差仍不满足修正条件时返回当前值（求解结果保持不变）。这些情形现在会计入
// solverDiagnostics().temperatureRootUnconverged，由调用方在日志与 faceteb_run.json 中报告。
template<class Energy>
double temperatureRoot(double initial, Energy&& evaluate) {
    solverDiagnostics().temperatureRootCalls.fetch_add(1, std::memory_order_relaxed);
    // 步骤 1：在固定括号内从 initial 起步。
    double lower = surfaceTemperatureMinK, upper = surfaceTemperatureMaxK, temperature = std::clamp(initial, lower, upper);
    for (int i = 0; i < 32; ++i) {
        const auto value = evaluate(temperature); // residual, minus its temperature derivative
        if (!std::isfinite(value[0] + value[1])) throw std::runtime_error("Nonfinite leaf thermal equation");
        // 步骤 2：牛顿修正量；斜率下限取 1 W m-2 K-1，防止导数接近 0 时步长过大。
        const double correction = value[0] / std::max(1.0, value[1]);
        // Apply the already computed sub-tolerance correction before exit.
        // Otherwise roundoff across the exit boundary causes a ~0.01 K jump.
        // No additional evaluation or iteration is needed.
        if (std::abs(correction) <= leafThermalToleranceK)
            return std::clamp(temperature + correction, lower, upper);
        // 步骤 3：括号已窄于容差仍未满足修正条件时停止（按未收敛计数，见上方说明）。
        if (upper - lower <= leafThermalToleranceK) break;
        // 步骤 4：残差为正说明根在更高温度，据此收紧括号；牛顿试探点落在括号外则改用二分。
        if (value[0] > 0) lower = temperature; else upper = temperature;
        const double trial = temperature + value[0] / std::max(1.0, value[1]);
        temperature = trial > lower && trial < upper ? trial : .5 * (lower + upper);
    }
    // 只有 break 或 32 次用完才会走到这里（正常收敛已在循环内返回）：计为未收敛。
    solverDiagnostics().temperatureRootUnconverged.fetch_add(1, std::memory_order_relaxed);
    return temperature;
}
// 叶片状态：叶温（K）与气孔阻抗 r_s（s m-1）。
struct LeafState { double temperature, resistance; };
inline constexpr int leafStomatalMaxIterations = 24;
inline constexpr double leafStomatalLogTolerance = 0.01;
// 模块：叶温-气孔阻抗耦合。外层在 ln r_s 上二分（范围 1–625000 s m-1，最多 24 次）；
// 每个试探 r_s 先由 thermal(r) 解能量平衡得叶温 T，再由 physiology(T, r) 给出目标阻抗，
// 比较 ln r_s 与 ln target 决定缩小哪一侧。
// Eliminate temperature through energy balance, then solve the stomatal equation.
// Reversing this order avoids branch jumps in humidity-only roots at fixed T.
template<class Thermal, class Physiology>
LeafState coupledLeaf(Thermal&& thermal, Physiology&& physiology) {
    solverDiagnostics().coupledLeafCalls.fetch_add(1, std::memory_order_relaxed);
    // 步骤 1：在 ln r_s 空间设括号。
    double lower = std::log(1.0), upper = std::log(625000.0);
    for (int i = 0; i < leafStomatalMaxIterations; ++i) {
        const double middle = .5 * (lower + upper), resistance = std::exp(middle);
        // 步骤 2：同一 r_s 下先解叶温，再求生理模型的目标阻抗。
        const double temperature = thermal(resistance), target = physiology(temperature, resistance);
        if (!(target > 0) || !std::isfinite(target)) throw std::runtime_error("Invalid joint stomatal resistance");
        // This trial already solves the thermal equation at the same resistance.
        if (std::abs(middle - std::log(target)) <= leafStomatalLogTolerance)
            return {temperature, resistance};
        // 步骤 3：试探值大于目标则缩小上界，否则抬高下界。
        if (middle > std::log(target)) upper = middle; else lower = middle;
    }
    // 步骤 4：达最大迭代次数仍未满足容差时，取括号中点并重新解叶温（结果不变，仅计入未收敛诊断计数）。
    solverDiagnostics().coupledLeafUnconverged.fetch_add(1, std::memory_order_relaxed);
    const double resistance = std::exp(.5 * (lower + upper));
    return {thermal(resistance), resistance};
}

// 模块：固定叶温下求气孔阻抗 r_s。输入：光合模型 model（给出目标阻抗）、叶内饱和水汽压 saturation、
// 环境水汽压 ambient（须与 saturation 和光合模型输入使用同一压力单位）、叶边界层阻抗（s m-1）。
// 做 24 次 ln r_s 二分，不早停，结果与迭代历史无关。
// Solve r_s = r_bio(T, e_leaf(r_s)) in log resistance, without iteration-history
// dependence. The caller supplies the selected photosynthesis model.
template<class Model>
double stomatalRoot(Model&& model, double saturation, double ambient, double boundaryResistance) {
    double lower = std::log(1.0), upper = std::log(625000.0);
    for (int i = 0; i < 24; ++i) {
        const double middle = (lower + upper) / 2;
        const double resistance = std::exp(middle);
        // 叶表面水汽压：叶内饱和值经气孔与边界层串联向环境扩散后在叶表面处的值。
        const double vapor = ambient + (saturation - ambient) * boundaryResistance / (boundaryResistance + resistance);
        const double target = model(vapor);
        if (!(target > 0) || !std::isfinite(target)) throw std::runtime_error("Invalid coupled stomatal resistance");
        // 试探 r_s 大于目标则缩小上界，否则抬高下界。
        if (middle > std::log(target)) upper = middle; else lower = middle;
    }
    return std::exp((lower + upper) / 2);
}
} // namespace facetphysics
