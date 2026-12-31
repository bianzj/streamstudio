"""VoxelEB aerodynamic profiles on resolved voxel and column geometry.

2026-12-08 公式统一（规范 §1.1–1.10、§1.19、§1.23）：MOST 路径调用共用公式库 :mod:`streamjax.physics.unified_exchange`
（与 fe、st 相同的 ψ、φ*、rar、Kh、u*、bulkResistance、kB⁻¹、阻抗网络与阵风 U_eff）；体素特有的只是几何
（参考高度余量、冠层/林下层选择、局地空气闭合）。

* MOST 缺省开（``method.stabilityCorrection = true``，2026-12-09 由 ``ve.method.stability_correction`` 改名）。显式关掉 MOST 的旧工程（B11）只改 1/L 的来源（XML 的 L，
  0 < |L| < 500 m，其余中性），ψ、φ*、Kh 与 MOST 同为共用库（同 aeresist.comp；原 legacy ψ 已删除）。
* 叶片每面 = 2 × (LAI·above + 70√(w/u))（删除 2(LAI+1)(…)）；土壤 = above + rws + rbs（删除 (LAI+1)），
  冠下土壤按 smoothstep(LAI/0.5) 过渡到裸地（u*、有效高度同）。
* 裸地 z0h = z0·e^(−kB)：自然土壤 Yang 2008、城市路面 Kanda 2007（原 z0h = z0）。
* 城市 d、z0：Macdonald et al. 1998（λp = ``plan_area_index``，缺省 0.3；λf = ``frontal_area_index``，缺省 λp），
  z0 ≤ 5 m（原 d = 2h/3、z0 = max(h/10, z0)、zr = 2h）。
* 水面：z − d = max(z_ref, 2)，Charnock z0m + Brutsaert 光滑面 kB⁻¹（可为负）+ bulkResistance（§1.19；原与裸地 /
  冠下土壤同一分支）。
* 建筑/暴露固体：DOE-2（原 8.3 + 4.1U）；枝干：Churchill–Bernstein 圆柱（原 scale·(18 + 8U)），裸地柱中也一样。
"""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from streamjax.aero.resistance import bare_heat_roughness_kb, canopy_core, raupach
from streamjax.core.settings import resolve
from streamjax.physics import unified_exchange as ue

X = jnp


class VoxelAeroOptions(NamedTuple):
    """Column overrides resolved before the aerodynamic calculation.

    Heights, leaf widths and spacing are in m, local wind in m s⁻¹ and the legacy Obukhov length in m. Understory
    fields describe an optional lower layer. ``plan_area_index`` / ``frontal_area_index`` are the urban λp / λf
    (``control.urbanAerodynamics.planAreaIndex`` / ``frontalAreaIndex``; λp defaults to 0.3, λf to λp).
    """
    urban: jnp.ndarray = False
    building_height: jnp.ndarray = 0.0
    legacy_length: jnp.ndarray = 0.0
    local_exchange: jnp.ndarray = False
    local_wind: jnp.ndarray | None = None
    vertical_spacing: jnp.ndarray | None = None
    understory_height: jnp.ndarray | None = None
    understory_lai: jnp.ndarray | None = None
    understory_leaf_width: jnp.ndarray | None = None
    plan_area_index: jnp.ndarray | None = None
    frontal_area_index: jnp.ndarray | None = None
    # 2026-12-08 公式统一收尾（规范 §1.7、§1.10）：体元中心离地高度（m，引擎 aeresist.comp heightAboveGround =
    # max((voxelId.y + 0.5)·scale, 0.01)），给出时城市行道树叶处风与固体面心局地风按廓线换到该高度；None：行道树取
    # 冠高 ``height``，固体沿用参考风（旧行为）。urban_role：2 街谷墙、3 屋面（V 取 canyon_wind / roof_wind，m s⁻¹）。
    height_above_ground: jnp.ndarray | None = None
    urban_role: jnp.ndarray | None = None
    canyon_wind: jnp.ndarray | None = None
    roof_wind: jnp.ndarray | None = None


URBAN_PLAN_AREA_DEFAULT = 0.3   # 规范 §1.6：没有 λp 时的回退


class VoxelBulk(NamedTuple):
    """Bulk resistance in s m⁻¹, friction velocity in m s⁻¹ and effective height in m."""
    resistance: jnp.ndarray
    friction_velocity: jnp.ndarray
    effective_height: jnp.ndarray


class VoxelAero(NamedTuple):
    """Per-face resistances, column profile diagnostics and stability report masks."""
    leaf_resistance: jnp.ndarray
    soil_resistance: jnp.ndarray
    water_resistance: jnp.ndarray
    friction_velocity: jnp.ndarray
    effective_height: jnp.ndarray
    canopy_wind: jnp.ndarray
    uses_canopy: jnp.ndarray
    soil_reports: jnp.ndarray
    water_reports: jnp.ndarray
    # 2026-12-08 公式统一收尾（规范 §1.7）：固体面心局地风 V（m s⁻¹，aeresist.comp solidLocalWind / 城市分支）；
    # None = 未给体元离地高度（固体沿用调用处的风）
    solid_wind: jnp.ndarray | None = None


def _legacy_inverse(length, s):
    """Convert finite-length legacy stability to 1/L using the neutral cutoff."""
    enabled = (length != 0.0) & (jnp.abs(length) < s["param.aero.legacy_neutral_abs_l"])
    return jnp.where(enabled, 1.0 / jnp.where(enabled, length, 1.0), 0.0)


def _inverse_length(inverse, options, most, scene_enabled, s):
    """Select the scene stability estimate or the configured legacy length by column."""
    legacy = _legacy_inverse(jnp.asarray(options.legacy_length), s)
    active = jnp.asarray(most if scene_enabled is None else scene_enabled, dtype=bool) & most
    return jnp.where(active, inverse, legacy), active


def _reference_height(z, height, s):
    """Keep the measurement height above the native obstacle clearance in m."""
    clearance = jnp.maximum(s["param.aero.reference_height_margin_min"],
                            s["param.aero.reference_height_margin_factor"] * height)
    return jnp.maximum(z, height + clearance)


def _valid_resistance(value, s):
    """Replace non-finite and below-floor resistance with the legacy fallback."""
    valid = jnp.isfinite(value) & (value >= s["param.aero.raa_min"])
    return jnp.where(valid, value, s["param.aero.raa_fallback"])


# 按配置的城市形态方案计算位移高度和粗糙度。
def _urban_geometry(building, options, s):
    lp = URBAN_PLAN_AREA_DEFAULT if options.plan_area_index is None else jnp.asarray(options.plan_area_index)
    lf = -1.0 if options.frontal_area_index is None else jnp.asarray(options.frontal_area_index)
    h = jnp.maximum(building, ue.C.urban_height_min)
    # 2026-12-09 方法选项（决定 #3）：urbanRoughnessMethod（macdonald 推荐；ruleOfThumb = GO99 d = 0.7h、z0 = 0.1h）
    return ue.urban_displacement_roughness(s["method.urbanRoughnessMethod"], h, lp, lf, xp=X)


def _bulk(zref, wind, height, roughness, inverse, most, options, kb_override, air, s):
    """Bare (Yang kB⁻¹) or urban (Macdonald d, z0; Kanda kB⁻¹) bulk profile."""
    city = jnp.asarray(options.urban, dtype=bool)
    building = jnp.maximum(jnp.asarray(options.building_height), 0.0)
    z = _reference_height(zref, jnp.where(city, building, height), s)
    d_city, z0_city = _urban_geometry(building, options, s)
    z0 = jnp.where(city, z0_city, roughness)
    d = jnp.where(city, d_city, 0.0)
    effective = z - d
    ustar = ue.friction_velocity(wind, effective, z0, inverse, xp=X)
    kb = jnp.where(city, bare_heat_roughness_kb(z0, ustar, air, kb_override, scheme=ue.KB_KANDA2007, settings=s,
                                                variant="ve"),
                   bare_heat_roughness_kb(z0, ustar, air, kb_override, settings=s, variant="ve"))
    # 2026-12-08 公式统一（规范 §1.1、§1.23）：MOST 与显式关闭 MOST 的旧工程用同一组 ψ（ue），差别只在 1/L 的来源
    # （旧工程取 XML 的 L，见 _inverse_length），同 aeresist.comp；原 legacy ψ（|L| ≥ 500 视为中性、不夹 ζ）已删除
    resistance = ue.bulk_resistance(effective, z0, kb, wind, inverse, xp=X)
    return VoxelBulk(_valid_resistance(resistance, s), ustar, effective)


def _water(zref, wind, inverse, s, air=None):
    """Open water ra: z − d = max(zref, 2), Charnock z0m, Brutsaert smooth-surface kB⁻¹ (may be negative),
    bulkResistance (§1.19; aeresist.comp waterRaa)."""
    from streamjax.aero.resistance import water_resistance

    t, p = (288.15, 1013.25) if air is None else (air.temperature, air.pressure)
    return _valid_resistance(water_resistance(wind, zref, inverse, t, p), s)


def voxel_bulk(reference_height, wind, inverse_l=0.0, *, roughness=None, options=None, most=None,
               scene_enabled=None, gust_speed=None, heat_roughness_kb=None, air=None, variant="ve",
               settings=None) -> VoxelBulk:
    """Evaluate the bare or urban VoxelEB logarithmic profile (unified bulkResistance)."""
    s = resolve(variant, settings, ("ve",), "voxel_bulk")
    options = VoxelAeroOptions() if options is None else options
    most = s["method.stabilityCorrection"] if most is None else most
    z0 = s["param.raupach.bare_roughness"] if roughness is None else roughness
    inverse, _ = _inverse_length(inverse_l, options, most, scene_enabled, s)
    u = ue.effective_wind(jnp.maximum(wind, s["param.aero.wind_min"]), 0.0 if gust_speed is None else gust_speed, xp=X)
    return _bulk(reference_height, u, 0.0, z0, inverse, most, options, heat_roughness_kb, air, s)


def _canopy_profile(zref, wind, h, lai, width, inverse, most, options, s):
    """Canopy resistance paths per face, optionally through an understory."""
    z = _reference_height(zref, h, s)
    kappa = ue.C.karman
    # 2026-12-08 公式统一：MOST 开/关同一套（ue 的 ψ、φ*、Kh），旧工程只换 1/L 来源（aeresist.comp）
    core = canopy_core(z, wind, h, lai, inverse, s)
    d, z0, ustar, above, rws, leaf_speed, uh = (core.displacement, core.roughness, core.friction_velocity,
                                                core.above, core.soil_profile, core.leaf_wind, core.canopy_wind)
    kh = core.diffusivity
    bare = s["param.raupach.bare_roughness"]
    rbs = s["param.raupach.soil_boundary_resistance"]
    # 2026-12-09 方法选项（决定 #6）：canopyResistanceNetwork（ground 推荐；scope = SCOPE (LAI+1)，ue.canopy_*）
    network = s["method.canopyResistanceNetwork"]
    leaf = 2.0 * ue.canopy_leaf_resistance_per_leaf(network, above, lai, width, leaf_speed, xp=X)     # per face
    soil = ue.canopy_soil_resistance(network, above, lai, rws, rbs, xp=X)
    if options.understory_height is not None:
        n = s["param.aero.cd"] * lai / (2.0 * kappa * kappa)
        scale = h * jnp.sinh(n) / (n * kh)
        integral = lambda y: jnp.log(jnp.tanh(n * y / (2.0 * h)))
        lower_h = jnp.asarray(options.understory_height)
        lower_lai = lai if options.understory_lai is None else jnp.asarray(options.understory_lai)
        lower_width = width if options.understory_leaf_width is None else jnp.asarray(options.understory_leaf_width)
        valid = (lower_lai > 0.0) & (lower_width >= 0.0)
        d_low, z0_low = raupach(lower_h, jnp.where(valid, lower_lai, 1.0), s)
        d_low = jnp.maximum(d_low, bare)
        z0_low = jnp.maximum(z0_low, bare)
        lower_path = scale * (integral(z0 + d) - integral(d_low + z0_low))
        lower_leaf = 2.0 * ue.canopy_leaf_resistance_per_leaf(network, above + lower_path, lai,
                                                              jnp.where(valid, lower_width, width), leaf_speed, xp=X)
        leaf = jnp.where(lower_h < h, jnp.where(valid, lower_leaf, s["param.aero.raa_fallback"]), leaf)
    return _valid_resistance(leaf, s), _valid_resistance(soil, s), ustar, z - d, uh


def voxel_aerodynamics(reference_height, wind, height, lai, leaf_width, inverse_l=0.0, *,
                       options=None, most=None, scene_enabled=None, gust_speed=None, heat_roughness_kb=None,
                       air=None, variant="ve", settings=None) -> VoxelAero:
    """Per-face leaf and ground resistance; MOST (default) or the explicit legacy shader choice.

    ``gust_speed`` is the Deardorff w* of the domain-mean H (previous iteration). Height, LAI and leaf width already
    represent the material overrides or selected overlying column.
    """
    s = resolve(variant, settings, ("ve",), "voxel_aerodynamics")
    options = VoxelAeroOptions() if options is None else options
    most = s["method.stabilityCorrection"] if most is None else most
    return _voxel_aerodynamics_ve(reference_height, wind, height, lai, leaf_width, inverse_l,
                                   options, most, scene_enabled, gust_speed, heat_roughness_kb, air, s)


def _voxel_aerodynamics_ve(zref, wind, height, lai, leaf_width, inverse_l, options, most, scene_enabled, gust_speed,
                           kb_override, air, s):
    """Select canopy, bare, water and local-air exchange paths for each voxel class."""
    height = jnp.asarray(height)
    wind0 = ue.effective_wind(jnp.maximum(wind, s["param.aero.wind_min"]), 0.0 if gust_speed is None else gust_speed,
                              xp=X)
    width = jnp.maximum(leaf_width, s["limit.leaf_width_min"])
    area = jnp.maximum(lai, s["param.aero.canopy_lai_min"])
    inverse, active = _inverse_length(inverse_l, options, most, scene_enabled, s)
    crown = (height > s["param.aero.vegetation_height_min"]) & ~jnp.asarray(options.urban, dtype=bool)
    base = _bulk(zref, wind0, jnp.where(crown, 0.0, height), s["param.raupach.bare_roughness"],
                 inverse, most, options, kb_override, air, s)
    leaf, soil, ustar, depth, uh = _canopy_profile(zref, wind0, jnp.where(crown, height, 1.0),
                                                  jnp.where(crown, area, 1.0), width, inverse, most, options, s)
    leaf = jnp.where(crown, leaf, base.resistance)
    # 2026-12-08 公式统一（规范 §1.4）：冠下土壤按 smoothstep(LAI/0.5) 在冠层网络与裸地之间过渡（u*、有效高度同），
    # 同 aeresist.comp / energyphysics.h / st；水面一律对数律 + Charnock（§1.19，原冠下水面走土壤路径）
    x = jnp.clip(area / s["param.aero.sparse_lai"], 0.0, 1.0)
    weight = jnp.where(crown, x * x * (3.0 - 2.0 * x), 0.0)
    ground = weight * soil + (1.0 - weight) * base.resistance
    water = _water(_reference_height(zref, 0.0, s), wind0, inverse, s, air)
    local = jnp.asarray(options.local_exchange, dtype=bool)
    speed = wind if options.local_wind is None else options.local_wind
    speed = jnp.maximum(speed, s["param.aero.wind_min"])
    minimum = s["param.aero.raa_min"]
    local_leaf = jnp.maximum(minimum, s["param.aero.local_leaf_boundary"] * jnp.sqrt(width / speed))
    half_cell = 0.0 if options.vertical_spacing is None else 0.5 * options.vertical_spacing
    ground_height = jnp.maximum(s["param.aero.local_soil_height_min"], half_cell)
    log_height = jnp.log(ground_height / s["param.raupach.bare_roughness"])
    local_soil = jnp.maximum(minimum, log_height ** 2 / (ue.C.karman ** 2 * speed))
    leaves = jnp.where(local, local_leaf, leaf)
    ground = jnp.where(local, local_soil, ground)
    ustar = weight * ustar + (1.0 - weight) * base.friction_velocity
    depth = weight * depth + (1.0 - weight) * base.effective_height

    # 2026-12-08 公式统一收尾（规范 §1.4、§1.7、§1.10）：城市（Macdonald）几何下的行道树与固体
    city = jnp.asarray(options.urban, dtype=bool)
    building = jnp.maximum(jnp.asarray(options.building_height), 0.0)
    d_city, z0_city = _urban_geometry(building, options, s)
    z_city = _reference_height(zref, building, s)
    above_ground = None if options.height_above_ground is None else jnp.maximum(
        jnp.asarray(options.height_above_ground), 0.01)
    # 行道树：公共路径为动量型城市整体阻抗（kB⁻¹ = 0：规范 §1.4 的 kB⁻¹ 只用于裸土/不透水面/水面的整体阻抗，植被
    # 公共路径与 st 冠层网络 rai + rar + rac 一样不含 kB⁻¹；城市地面仍用 Kanda），叶片按单片叶面积 + 叶边界层、每面 ×2，
    # 叶处风为 U_eff 按城市廓线换到体元高度（aeresist.comp:313-320）
    leaf_height = jnp.where(height > 0.0, height, z_city) if above_ground is None else above_ground
    tree_wind = ue.wind_at_height(wind0, z_city - d_city, leaf_height - d_city, z0_city, inverse, xp=X)
    tree_above = ue.bulk_resistance(z_city - d_city, z0_city, 0.0, wind0, inverse, xp=X)
    street_tree = _valid_resistance(2.0 * ue.leaf_path_resistance_per_leaf(tree_above, area, width, tree_wind, xp=X), s)
    leaves = jnp.where(city & ~local, street_tree, leaves)

    solid_wind = None
    if above_ground is not None:
        # 固体面心局地风（aeresist.comp solidLocalWind）：流场打开时用贴面风；冠内指数廓线 uh·e^{n(z/h − 1)}；
        # 冠上 / 裸地对数廓线；城市：街谷墙 U_can、屋面屋顶风，其余按城市廓线
        h_c = jnp.where(crown, height, 1.0)
        z_c = _reference_height(zref, h_c, s)
        d_c, z0_c = raupach(h_c, jnp.where(crown, area, 1.0), s)
        n = s["param.aero.cd"] * jnp.where(crown, area, 1.0) / (2.0 * ue.C.karman ** 2)
        inside = crown & (above_ground < h_c)
        canopy_v = jnp.maximum(uh * jnp.exp(n * (above_ground / h_c - 1.0)), ue.C.min_wind)
        log_v = ue.wind_at_height(wind0, z_c - d_c, above_ground - d_c, z0_c, inverse, xp=X)
        z_bare = _reference_height(zref, 0.0, s)       # max(zref, 2)
        bare_v = ue.wind_at_height(wind0, z_bare, above_ground, s["param.raupach.bare_roughness"], inverse, xp=X)
        rural = jnp.where(crown, jnp.where(inside, canopy_v, log_v), bare_v)
        if options.local_wind is not None:          # 流场打开：贴面解析风（只用于非城市分支，同 aeresist.comp）
            rural = jnp.asarray(options.local_wind)
        urban_v = ue.wind_at_height(wind0, z_city - d_city, above_ground - d_city, z0_city, inverse, xp=X)
        if options.urban_role is not None:
            role = jnp.asarray(options.urban_role)
            if options.canyon_wind is not None:
                urban_v = jnp.where(role == 2, options.canyon_wind, urban_v)
            if options.roof_wind is not None:
                urban_v = jnp.where(role == 3, options.roof_wind, urban_v)
        solid_wind = jnp.maximum(jnp.where(city, urban_v, rural), ue.C.min_wind)
    fields = [leaves, ground, water, ustar, depth, jnp.where(crown, uh, wind0), crown, active & ~local, active]
    if solid_wind is not None:
        fields.append(solid_wind)
    return VoxelAero(*jnp.broadcast_arrays(*fields))


def solid_roughness(thermal_class):
    """DOE-2 R_f of a VoxelEB solid (fluid_coupling.glsl voxelDoe2Coefficient): ship hull (thermalClass 2) metal 1.11,
    otherwise MediumRough 1.52."""
    return jnp.where(jnp.asarray(thermal_class) == 2, ue.C.roughness_smooth, ue.C.roughness_medium_rough)


def voxel_doe2_exchange(delta_t, cos_tilt, wind, roughness, scale, *, variant="ve", settings=None):
    """Per-state DOE-2 sensible coefficient h (W m⁻² K⁻¹) and slope d(h·ΔT)/dT of a VoxelEB solid surface
    (fluid_coupling.glsl voxelDoe2Coefficient): h = max(scale, 0.1)·DOE-2(ΔT, cosΣ, V, R_f), slope adds
    dh/dh_n·h_n/3 (h_n ∝ |ΔT|^⅓). ΔT = T_surf − T_ref (K); V ≥ 0.05."""
    s = resolve(variant, settings, ("ve",), "voxel_doe2_exchange")
    from streamjax.aero.resistance import doe2

    k = jnp.maximum(scale, s["param.aero.branch_convection_scale_min"])
    v = jnp.maximum(wind, ue.C.min_wind)
    rf = jnp.asarray(roughness)
    h = doe2(delta_t, cos_tilt, v, rf)
    hn = ue.tarp_natural_convection(delta_t, cos_tilt, xp=X)

    # 求混合换热对自然对流项的局部响应，避免在零模长处相除。
    def part(side):
        forced = ue.doe2_forced_term(v, side, xp=X)
        root = jnp.sqrt(hn * hn + forced * forced)
        return 1.0 + rf * (jnp.where(root > 0.0, hn / jnp.where(root > 0.0, root, 1.0), 0.0) - 1.0)

    slope = k * (h + 0.5 * (part(ue.EXPOSURE_WINDWARD) + part(ue.EXPOSURE_LEEWARD)) * hn / 3.0)
    good = jnp.isfinite(h) & (h > 0.0)
    return jnp.where(good, k * h, 1.0), jnp.where(good, slope, 1.0)


def _forced_conductance_ve(local_wind, scale, faces, branch, canopy_wind, s, *, delta_t=0.0, cos_tilt=0.0,
                           roughness=None, diameter=None, viscosity=None):
    """Exposed solid conductance (W m⁻² K⁻¹): DOE-2 for planes, Churchill–Bernstein for woody branches (§1.7, §1.8),
    both times max(convectiveScale, 0.1) (aeresist.comp solidExchangeRaa / voxelDoe2Coefficient).

    V is the local wind at the face (:class:`VoxelAero` ``solid_wind``); ``canopy_wind`` is kept for the call
    signature. ``roughness`` is R_f (:func:`solid_roughness`).
    """
    speed = jnp.maximum(local_wind, s["param.aero.wind_min"])
    rf = ue.C.roughness_medium_rough if roughness is None else roughness
    from streamjax.aero.resistance import doe2

    k = jnp.maximum(scale, s["param.aero.branch_convection_scale_min"])
    plane = k * doe2(delta_t, cos_tilt, speed, rf, ue.EXPOSURE_AVERAGE)
    nu = ue.air_kinematic_viscosity(288.15, 101325.0, xp=X) if viscosity is None else viscosity
    d = ue.C.cylinder_diameter_default if diameter is None else diameter
    woody = k * ue.cylinder_convection(speed, d, nu, xp=X)
    return jnp.maximum(s["param.aero.forced_conductance_min"], jnp.where(branch, woody, plane)) * faces


def voxel_object_resistance(aero: VoxelAero, local_wind, rho, *, branch=False, scale=1.0, delta_t=0.0, cos_tilt=0.0,
                            roughness=None, viscosity=None, variant="ve", settings=None):
    """Solid's resistance before external urban, wall, or immersed-hull overrides (DOE-2 at the given ΔT; the
    time march re-evaluates DOE-2 per state through ``VoxelForcing.solid_wind``)."""
    s = resolve(variant, settings, ("ve",), "voxel_object_resistance")
    conductance = _forced_conductance_ve(local_wind, scale, 1.0, branch, aero.canopy_wind, s,
                                         delta_t=delta_t, cos_tilt=cos_tilt, roughness=roughness, viscosity=viscosity)
    # 2026-12-08 公式统一（规范 §1.7）：裸地柱中的固体也走 DOE-2 / 圆柱式（aeresist.comp solidExchangeRaa；原取裸地 ra）
    return _valid_resistance(rho * s["const.cp_air"] / conductance, s)
