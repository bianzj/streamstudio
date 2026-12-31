// ==========================================================================
// 文件：shared/physics/urban_aerodynamics.h（FacetEB / VoxelEB 城市街谷交换）
// 2026-12-08 公式统一（规范 §1.6、§1.7、§1.3；docs/param-audit/formula-spec.md）：
//   - 城市 d、z0 由 Masson 2000 的 d = 2h/3、z0 = min(h/10, 5) 改为 Macdonald et al. (1998) 交错阵列
//     （共用库 macdonaldDisplacement / macdonaldRoughness），λp、λf 有几何就用，否则 λf = λp，λp 推不出时 0.3；
//   - 屋顶风按对数廓线到屋顶高度、街谷风 U_can = (2/π)·e^{−h/4W}·U_top（Masson 式，用 Macdonald d、z0）；
//   - 墙、屋面的换热系数不再用 Rowley 11.8 + 4.2U，改为 DOE-2（由调用方按面元/体元的 ΔT、朝向、局地风求）；
//   - 路面走对数律 + Kanda 2007 kB⁻¹（TEB 2002 做法），参考高度 h/2，z0 = 0.05 m，风为 U_can；
//   - Masson 的街谷局地 w* 删除：所有组分共用 Deardorff w*（场景平均 H），调用方把它并入参考风 U_eff 后传入。
// ==========================================================================
#pragma once

#include "unified_exchange.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace urban {

struct Canyon {
    double buildingHeight{};
    double streetWidth{};
    // 2026-12-08 公式统一（规范 §1.6）：可选 λp（建筑平面面积指数）与 λf（迎风面积指数），< 0 表示未给出。
    double planAreaIndex{-1.0};
    double frontalAreaIndex{-1.0};
    // 2026-12-09 方法选项（决定 #3）：control.urbanRoughnessMethod（macdonald | ruleOfThumb），城市 d、z0 的方法。
    stream::unified::UrbanRoughnessMethod roughnessMethod{stream::unified::UrbanRoughnessMethod::macdonald};
    // 2026-12-30：urbanAerodynamics.auto = true 且未给建筑高度、街宽：由场景建筑几何推算；没有建筑时不启用街谷。
    bool automatic{false};

    // 只有建筑高度与街宽均为正时才启用街谷交换。
    explicit operator bool() const { return buildingHeight > 0 && streetWidth > 0; }
};

// 校验高度和街宽；无效的面积指数按未提供处理，留给几何估算。
inline Canyon canyonGeometry(double height, double width, double planAreaIndex = -1.0, double frontalAreaIndex = -1.0) {
    if (!std::isfinite(height) || !std::isfinite(width) || height <= 0 || width <= 0)
        throw std::runtime_error("Urban aerodynamics needs positive buildingHeight and streetWidth in metres");
    // 健壮优先：λp、λf 非有限或越界时视为未给出（不报错）。
    if (!(std::isfinite(planAreaIndex) && planAreaIndex > 0.0 && planAreaIndex < 1.0)) planAreaIndex = -1.0;
    if (!(std::isfinite(frontalAreaIndex) && frontalAreaIndex > 0.0)) frontalAreaIndex = -1.0;
    return {height, width, planAreaIndex, frontalAreaIndex, stream::unified::UrbanRoughnessMethod::macdonald};
}

// 规范 §1.6：λp 推不出来时的回退值。
inline constexpr double kFallbackPlanAreaIndex = 0.3;

// 自动街谷的初始值：高度与街宽留 0，等场景建筑几何分类后由 automaticCanyon 填写。
inline Canyon automaticCanyonRequest(double planAreaIndex = -1.0, double frontalAreaIndex = -1.0) {
    Canyon canyon = canyonGeometry(1.0, 1.0, planAreaIndex, frontalAreaIndex);
    canyon.buildingHeight = canyon.streetWidth = 0.0;
    canyon.automatic = true;
    return canyon;
}

// 由建筑几何推算街谷：h 为屋顶平均高度，街宽按 TEB 的街谷几何 h/W = λw / (2(1 − λp))，λw 为墙面积与场景面积之比。
// 没有建筑、几何无效或参考高度不高于 h 时返回未启用的街谷（统一风），reason 给出原因。
inline Canyon automaticCanyon(Canyon canyon, double meanHeight, double planIndex, double wallIndex,
                              double referenceHeight, const char*& reason) {
    reason = nullptr;
    canyon.buildingHeight = canyon.streetWidth = 0.0;
    if (!(meanHeight > 0.0 && planIndex > 0.0 && wallIndex > 0.0) || !std::isfinite(meanHeight + planIndex + wallIndex)) {
        reason = "no building walls and roofs in the scene";
        return canyon;
    }
    if (!(referenceHeight > meanHeight)) {
        reason = "meteo.z is not above the mean roof height";
        return canyon;
    }
    canyon.buildingHeight = meanHeight;
    canyon.streetWidth = 2.0 * meanHeight * (1.0 - std::clamp(planIndex, 0.01, 0.95)) / wallIndex;
    return canyon;
}
// 路面（TEB）动量粗糙度。
inline constexpr double kRoadRoughness = 0.05;

struct AreaIndices {
    double plan{kFallbackPlanAreaIndex}, frontal{kFallbackPlanAreaIndex};
    const char* planSource{"fallback"};
    const char* frontalSource{"planAreaIndex"};
};

// Average over x/z wind directions and count only one of each opposing pair.
inline double frontalProjection(double area, double nx, double nz) {
    return 0.25 * area * (std::abs(nx) + std::abs(nz));
}

// Footprint counts are unique columns. Projected and domain areas must share units.
inline AreaIndices resolveAreaIndices(const Canyon& canyon, double roofColumns, double columns,
                                      double projected, double domain) {
    AreaIndices result;
    if (canyon.planAreaIndex > 0.0) {
        result.plan = canyon.planAreaIndex;
        result.planSource = "project";
    } else if (roofColumns > 0.0 && columns > 0.0) {
        result.plan = std::clamp(roofColumns / columns, 0.01, 0.95);
        result.planSource = "geometry";
    }
    if (canyon.frontalAreaIndex > 0.0) {
        result.frontal = canyon.frontalAreaIndex;
        result.frontalSource = "project";
    } else if (projected > 0.0 && domain > 0.0 && std::isfinite(projected / domain)) {
        result.frontal = projected / domain;
        result.frontalSource = "geometry";
    } else result.frontal = result.plan;
    return result;
}

struct Exchange {
    double roofWind{};          // 屋顶高度风，m s-1（屋面 DOE-2 的 V）
    double canyonWind{};        // U_can，m s-1（街谷墙 DOE-2 的 V，路面对数律的风）
    double outlet{};            // 街谷顶向上的交换系数（每单位街道平面面积），W m-2 K-1
    double road{};              // 路面换热系数 ρcp/ra_road，W m-2 K-1
    double frictionVelocity{};  // u*，m s-1
    double displacement{}, roughness{}, planAreaIndex{}, frontalAreaIndex{};
};

// 输入：街谷几何、已统一解析的 λp/λf、参考高度 z（m）、
// 有效风速 U_eff（m s-1，已并入 Deardorff w*）、ρcp、1/L、空气运动黏度 ν（m2 s-1）。
inline Exchange macdonaldExchange(Canyon canyon, const AreaIndices& indices,
                                  double referenceHeight, double wind, double rhoCp,
                                  double inverseObukhov = 0.0, double viscosity = -1.0,
                                  double roadKbOverride = 0.0) {
    namespace ue = stream::unified;
    const double h = canyon.buildingHeight;
    if (!(referenceHeight > h))
        throw std::runtime_error("Urban aerodynamics needs meteo.z above the mean roof height");
    Exchange out;
    out.planAreaIndex = indices.plan;
    out.frontalAreaIndex = indices.frontal;
    // 2026-12-09 方法选项（决定 #3）：d、z0 按 canyon.roughnessMethod 分派（macdonald 与原式逐位相同；ruleOfThumb =
    // Grimmond & Oke 1999 d = 0.7h、z0 = 0.1h，不用 λp、λf）。
    const auto rough = ue::urbanDisplacementRoughness(canyon.roughnessMethod, h, out.planAreaIndex, out.frontalAreaIndex);
    out.displacement = rough.displacement;
    out.roughness = rough.z0m;
    const double u = std::max(wind, ue::kMinWind);
    out.roofWind = ue::roofWind(u, referenceHeight, h, out.displacement, out.roughness, inverseObukhov);
    out.canyonWind = ue::massonCanyonWind(u, referenceHeight, h, canyon.streetWidth, out.displacement,
                                          out.roughness, inverseObukhov);
    out.frictionVelocity = ue::frictionVelocity(u, referenceHeight - out.displacement, out.roughness, inverseObukhov);
    // 街谷顶交换：动量型整体阻抗（z0h = z0，同原 Masson ρcp κ u*/ln((z−d)/z0)）。
    out.outlet = rhoCp / ue::bulkResistance(referenceHeight - out.displacement, out.roughness, 0.0, u, inverseObukhov);
    // 路面：对数律 + Kanda kB⁻¹，参考高度 h/2（下限 1.01 m 由 bulkResistance 保证），风为 U_can，街谷内按中性。
    const double nu = viscosity > 0.0 ? viscosity : ue::airKinematicViscosity(-1.0, -1.0);
    const double roadHeight = 0.5 * h;
    const double roadUstar = ue::frictionVelocity(out.canyonWind, roadHeight, kRoadRoughness, 0.0);
    // 2026-12-08 参数统一：同 PixelEB，路面使用已解析的 constant 覆盖或 Kanda（不依赖显热），不改变街谷顶阻抗。
    const double roadKb = ue::heatRoughnessKb(ue::kKbKanda2007, kRoadRoughness, roadUstar,
                                              0.0, rhoCp / ue::kCpAir, nu, roadKbOverride);
    out.road = rhoCp / ue::bulkResistance(roadHeight, kRoadRoughness, roadKb, out.canyonWind, 0.0);
    return out;
}

// 街谷空气温度闭合：Σ A_i g_i (T_i − T_can) = A_road·outlet·(T_can − T_ref)。
// conductanceArea = Σ A_i g_i（W K-1），conductanceAreaTemperature = Σ A_i g_i T_i。
inline double canyonAirTemperature(double outlet, double air, double roadArea,
                                   double conductanceArea, double conductanceAreaTemperature) {
    const double top = roadArea * outlet;
    const double total = top + conductanceArea;
    return total > 0 ? (top * air + conductanceAreaTemperature) / total : air;
}

} // namespace urban
