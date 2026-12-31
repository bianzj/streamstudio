"""Aerodynamic resistances (``aero.resistance.canopy``, ``aero.resistance.bulk``, ``aero.resistance.forced_object``), JAX.

2026-12-08 公式统一（规范 §1.1–1.10、§1.23；docs/param-audit/formula-spec.md）：fe / ve / st 的冠层与裸地交换一律
调用共用公式库 :mod:`streamjax.physics.unified_exchange`（``ue``），variant 只保留几何差异：

* 稳定度：``ue.psim/psih``，ζ ∈ [−5, 1]（§1.1）；粗糙子层 rar 与冠顶 Kh 用 st 形式（Garratt φ*，§1.2）。原 fe/ve 的
  φH 中点积分（``control.roughness_sublayer_points``）已删除。
* 阵风：U_eff = hypot(max(U, 0.05), w*)，w* = Deardorff (zi = 1000 m)（§1.3），三个引擎都接受 ``gust_speed``。
  fe/ve 的 Kondo–Ishida 地面自由对流（原 ``free_convection`` / ``free_conductance``）已删除。
* 裸地 kB⁻¹：Yang et al. 2008（§1.4），``heat_roughness_kb > 0`` 为显式覆盖（energy.heatRoughnessKb / 地类表）；
  整体阻抗 ``ue.bulk_resistance``（§1.5）。fe/ve 原来 z0h = z0。
* 阻抗网络（§1.10）：地面面积串联网络，土壤 r = above + rws + rbs；叶片 st（地面面积）above + 70/LAI·√(w/u)，
  fe（每片叶面积）LAI·above + 70√(w/u)，ve 每面 = 2×(LAI·above + 70√(w/u))。删除 SCOPE 的 (LAI+1) 放大。
* 非叶固体（§1.7、§1.8）：DOE-2（TARP 自然对流 + 强迫项，R_f 缺省 1.52），枝干 Churchill–Bernstein 圆柱。

几何差异（保留）：fe 参考高度 z = max(zref, h + max(2, h/2))、裸地 z = max(2, zref) − 0.01、LAI ≤ 0.01 稀疏切换；
st z = max(zref, h + 0.1)、LAI < 0.5 smoothstep 过渡、每段阻抗上限 400；ve 见 :mod:`streamjax.aero.voxel`。
"""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from streamjax.core.settings import resolve
from streamjax.physics import unified_exchange as ue

X = jnp


def _scope(s) -> bool:
    """2026-12-09 方法选项（决定 #6）：canopyResistanceNetwork = scope（未知取值经库回退 ground）。"""
    return ue.parse_option("canopyResistanceNetwork", s["method.canopyResistanceNetwork"])[0] == ue.CANOPY_SCOPE


class Aero(NamedTuple):
    """FacetEB leaf and soil resistances with friction velocity and displaced height."""
    leaf_resistance: jnp.ndarray
    soil_resistance: jnp.ndarray
    friction_velocity: jnp.ndarray
    effective_height: jnp.ndarray


class StreamAero(NamedTuple):
    """STREAM resistances and the geometry used by its stability calculation.

    Resistances use ground-area units (s m⁻¹), friction velocity is in m s⁻¹,
    and effective height, displacement and roughness are in m. Canopy weight
    blends the ground path and selected diagnostics with the bare-soil profile.
    """
    leaf_resistance: jnp.ndarray
    soil_resistance: jnp.ndarray
    friction_velocity: jnp.ndarray
    effective_height: jnp.ndarray
    displacement: jnp.ndarray
    roughness: jnp.ndarray
    canopy_weight: jnp.ndarray
    stability_limited: jnp.ndarray


class ExchangeAir(NamedTuple):
    """Air state for kB⁻¹ (Yang 2008): sensible heat H (W m⁻², the same mean as for 1/L), density (kg m⁻³),
    temperature (K) and pressure (hPa)."""
    sensible_heat: jnp.ndarray = 0.0
    density: jnp.ndarray | None = None
    temperature: jnp.ndarray = 288.15
    pressure: jnp.ndarray = 1013.25


# 取出显热通量并配齐空气密度和运动黏度。
def _air_terms(air: ExchangeAir | None, s):
    air = ExchangeAir() if air is None else air
    t = jnp.asarray(air.temperature)
    p = jnp.asarray(air.pressure)
    rho = p * 100.0 / (s["const.gas_constant_dry_air"] * t) if air.density is None else jnp.asarray(air.density)
    nu = ue.air_kinematic_viscosity(t, p * 100.0, xp=X)
    return jnp.asarray(air.sensible_heat), rho, nu


def bare_heat_roughness_kb(z0m, ustar, air: ExchangeAir | None = None, override=None, *, scheme=ue.KB_YANG2008,
                           settings=None, variant="st"):
    """kB⁻¹ of a bare / impervious / water surface (规范 §1.4). ``override > 0`` is an explicit override."""
    s = resolve(variant, settings, ("fe", "ve", "st"), "bare_heat_roughness_kb")
    h, rho, nu = _air_terms(air, s)
    if isinstance(scheme, int):
        if scheme == ue.KB_KANDA2007:
            kb = ue.kb_kanda2007(z0m, ustar, nu, xp=X)
        elif scheme == ue.KB_BRUTSAERT_SMOOTH:
            kb = ue.kb_brutsaert_smooth(z0m, ustar, nu, xp=X)
        else:
            kb = ue.kb_yang2008(z0m, ustar, h, rho, nu, xp=X)
    else:   # traced / per-pixel scheme code (StreamSurface.heat_roughness_scheme)
        code = jnp.asarray(scheme)
        kb = jnp.where(code == ue.KB_KANDA2007, ue.kb_kanda2007(z0m, ustar, nu, xp=X),
                       jnp.where(code == ue.KB_BRUTSAERT_SMOOTH, ue.kb_brutsaert_smooth(z0m, ustar, nu, xp=X),
                                 ue.kb_yang2008(z0m, ustar, h, rho, nu, xp=X)))
    if override is None:
        # 2026-12-09 方法选项（决定 #2）：没有逐像元覆盖时取 param.aero.heat_roughness_kb（> 0 = heatRoughnessMethod
        # constant，由 io 写入；fe/ve 的工程 control.heatRoughnessKb 走这里）
        override = s["param.aero.heat_roughness_kb"]
        if not override > 0.0:
            return kb
    override = jnp.asarray(override)
    return jnp.where(override > 0.0, override, kb)


# ----------------------------------------------------------------------------------------------- shared canopy core
class CanopyCore(NamedTuple):
    """Vegetated-column pieces shared by fe, ve and st (ground-area network, 规范 §1.2, §1.10)."""
    displacement: jnp.ndarray
    roughness: jnp.ndarray
    sublayer_top: jnp.ndarray
    friction_velocity: jnp.ndarray
    above: jnp.ndarray          # rai + rar + rac (s m⁻¹)
    soil_profile: jnp.ndarray   # rws (s m⁻¹)
    leaf_wind: jnp.ndarray      # u at z0 + d (m s⁻¹)
    canopy_wind: jnp.ndarray    # u at h (m s⁻¹)
    diffusivity: jnp.ndarray    # Kh at canopy top (m² s⁻¹)


def raupach(height, lai, s):
    """Raupach (1994) displacement and momentum roughness (m)."""
    kappa = ue.C.karman
    sq = jnp.sqrt(jnp.maximum(s["param.raupach.cd1"] * lai / 2.0, 1.0e-8))
    g1 = jnp.maximum(jnp.maximum(s["param.raupach.cssoil"] + s["param.raupach.cr"] * lai / 2.0, 1.0e-8) ** -0.5,
                     s["param.raupach.g1_min"])
    d = height * (1.0 + jnp.expm1(-sq) / sq)
    z0 = jnp.maximum((height - d) * jnp.exp(-kappa * g1 + s["param.raupach.psicor"]), ue.C.bulk_z0_min)
    return d, z0


def _log_tanh(value):
    """log(tanh(v/2)) = log((e^v − 1)/(e^v + 1)) with its large-argument tail (st energy.cpp)."""
    arg = jnp.maximum(value, 1.0e-8)
    large = arg > 50.0
    e = jnp.exp(jnp.minimum(arg, 50.0))
    return jnp.where(large, jnp.log1p(-2.0 * jnp.exp(-jnp.where(large, arg, 50.0))), jnp.log((e - 1.0) / (e + 1.0)))


def canopy_core(z, wind, height, lai, inverse_l, s) -> CanopyCore:
    """Canopy exchange pieces at reference height ``z`` (m, above ground) and effective wind (m s⁻¹)."""
    kappa = ue.C.karman
    h = height
    d, z0 = raupach(h, lai, s)
    zr = s["param.raupach.roughness_sublayer_factor"] * h
    ustar = ue.friction_velocity(wind, z - d, z0, inverse_l, xp=X)
    above_sublayer = z > zr
    zr_s = jnp.where(above_sublayer, zr, z - 0.5 * (z - d))
    psih = lambda zz: ue.psih(ue.zeta(zz, inverse_l, xp=X), xp=X)
    rai = (jnp.log(jnp.maximum((z - d) / jnp.maximum(zr_s - d, 1.0e-6), 1.0)) - psih(z - d) + psih(zr_s - d)) / (kappa * ustar)
    rai = jnp.where(above_sublayer, rai, 0.0)
    rar = ue.roughness_sublayer_resistance(ustar, zr, h, d, inverse_l, xp=X)
    kh = ue.canopy_top_kh(ustar, zr, h, d, inverse_l, xp=X)
    uh = jnp.maximum(ue.wind_at_height(wind, z - d, h - d, z0, inverse_l, xp=X), ue.C.wind_floor)
    n = s["param.aero.cd"] * lai / (2.0 * kappa * kappa)
    decaying = n > 1.0e-12
    decay = jnp.where(decaying, n, 1.0)
    scale = h * jnp.sinh(decay) / (decay * kh)
    at_roughness = _log_tanh(decay * (z0 + d) / h)
    rac = jnp.where(decaying, scale * (_log_tanh(decay) - at_roughness), 0.0)
    rws = jnp.where(decaying, scale * (at_roughness - _log_tanh(decay * s["param.raupach.bare_roughness"] / h)), 0.0)
    uz0 = jnp.maximum(uh * jnp.exp(n * ((z0 + d) / h - 1.0)), ue.C.wind_floor)
    return CanopyCore(d, z0, zr, ustar, rai + rar + rac, rws, uz0, uh, kh)


# ----------------------------------------------------------------------------------------------- canopy entry
def canopy(reference_height, wind, height, lai, leaf_width, inverse_l=0.0, *,
           variant="fe", settings=None, gust_speed=None, heat_roughness_kb=None, air=None,
           freeze_stability_profile=False, voxel_options=None, most=None, scene_enabled=None,
           heat_roughness_scheme=ue.KB_YANG2008):
    """Leaf/soil resistances (s m-1), u* (m s-1), and reference geometry (m).

    ``gust_speed`` is the Deardorff w* (m s⁻¹, :func:`gust`) of the scene-mean H of the previous iteration (all
    variants). ``heat_roughness_kb > 0`` overrides the Yang (2008) bare-soil kB⁻¹; ``air`` (:class:`ExchangeAir`)
    supplies H, ρ, T, p for Yang. ``heat_roughness_scheme`` (STREAM; may be a per-pixel array) selects the bare-surface
    kB⁻¹ by class surface: Yang (soil/snow/ice), Kanda (impervious), Brutsaert (water) (规范 §1.4). FacetEB returns leaf resistance per one-sided leaf area, STREAM per ground area
    (effective_height = undisplaced z), VoxelEB per leaf face.
    """
    s = resolve(variant, settings, ("fe", "st", "ve"), "canopy")
    if variant == "ve":
        from streamjax.aero.voxel import voxel_aerodynamics

        if freeze_stability_profile:
            raise TypeError("canopy: freeze_stability_profile is supported for STREAM")
        return voxel_aerodynamics(reference_height, wind, height, lai, leaf_width, inverse_l,
                                   options=voxel_options, most=most, scene_enabled=scene_enabled, settings=s,
                                   gust_speed=gust_speed, heat_roughness_kb=heat_roughness_kb, air=air)
    if voxel_options is not None or most is not None or scene_enabled is not None:
        raise TypeError("canopy: voxel_options, most and scene_enabled are supported for VoxelEB")
    gust_speed = 0.0 if gust_speed is None else gust_speed
    if variant == "fe":
        if freeze_stability_profile:
            raise TypeError("canopy: freeze_stability_profile is supported for STREAM")
        return _canopy_fe(reference_height, wind, height, lai, leaf_width, inverse_l, gust_speed, heat_roughness_kb,
                          air, s)
    return _canopy_st(reference_height, wind, height, lai, leaf_width, inverse_l, gust_speed, heat_roughness_kb, air,
                      s, freeze_stability_profile, heat_roughness_scheme)


def _canopy_fe(reference_height, wind, height, lai, leaf_width, inverse_l, gust_speed, kb_override, air, s) -> Aero:
    """FacetEB columns (energyphysics.h aerodynamics): bare ground (z = max(2, zref), d = 0, z0 = 0.01, Yang kB⁻¹),
    canopy on the unified network, smoothstep(LAI/sparse_lai) transition of soil path, u* and effective height."""
    r_min, width_min = s["limit.aero_resistance_min"], s["limit.leaf_width_min"]
    h_veg, sparse_lai = s["param.aero.vegetation_height_min"], s["param.aero.sparse_lai"]
    margin_min, margin_factor = s["param.aero.reference_height_margin_min"], s["param.aero.reference_height_margin_factor"]
    z0_bare = s["param.raupach.bare_roughness"]

    # Arrays, never Python scalars (``~`` on a Python bool is bitwise).
    reference_height, wind, height, lai, leaf_width, inverse_l = (
        jnp.asarray(v, dtype=jnp.result_type(float)) for v in (reference_height, wind, height, lai, leaf_width, inverse_l))
    u = ue.effective_wind(jnp.maximum(s["param.aero.wind_min"], wind), gust_speed, xp=X)

    # ---- bare ground: bulk log profile with Yang kB⁻¹ (2026-12-08：z = max(2, zref)，原 max(2, zref) − 0.01、z0h = z0)
    zb = jnp.maximum(s["param.aero.bare_reference_height_min"], reference_height)
    ustar_b = ue.friction_velocity(u, zb, z0_bare, inverse_l, xp=X)
    kb = bare_heat_roughness_kb(z0_bare, ustar_b, air, kb_override, settings=s, variant="fe")
    raa_b = jnp.maximum(r_min, ue.bulk_resistance(zb, z0_bare, kb, u, inverse_l, xp=X))

    # ---- vegetated column (safe stand-ins keep the formulas finite when the column is bare)
    veg = (height > h_veg) & (lai > 0.0)
    h = jnp.where(veg, height, 1.0)
    area = jnp.where(veg, lai, 1.0)
    z = jnp.maximum(reference_height, h + jnp.maximum(margin_min, margin_factor * h))
    core = canopy_core(z, u, h, area, inverse_l, s)
    width = jnp.maximum(width_min, leaf_width)
    # 2026-12-09 方法选项（决定 #6）：canopyResistanceNetwork（ground 推荐；scope = SCOPE (LAI+1) 放大，ue.canopy_*）
    network = s["method.canopyResistanceNetwork"]
    leaf_v = jnp.maximum(r_min, ue.canopy_leaf_resistance_per_leaf(network, core.above, area, width, core.leaf_wind,
                                                                   xp=X))
    soil_v = jnp.maximum(r_min, ue.canopy_soil_resistance(network, core.above, area, core.soil_profile,
                                                          s["param.raupach.soil_boundary_resistance"], xp=X))

    # 2026-12-08 公式统一（规范 §1.4）：稀疏植被 smoothstep(LAI/0.5) 过渡（叶阻抗不混合；原 LAI ≤ 0.01 硬切换）
    x = jnp.clip(area / sparse_lai, 0.0, 1.0)
    weight = jnp.where(veg, x * x * (3.0 - 2.0 * x), 0.0)
    leaf_r = jnp.where(veg, leaf_v, raa_b)
    soil_r = weight * soil_v + (1.0 - weight) * raa_b
    ustar_o = weight * core.friction_velocity + (1.0 - weight) * ustar_b
    eff_h = weight * (z - core.displacement) + (1.0 - weight) * zb
    return Aero(leaf_r, soil_r, ustar_o, eff_h)


class FacetColumnProfile(NamedTuple):
    """FacetEB column log-profile geometry (m): z − d, displacement d and momentum roughness z0 (energyphysics.h
    ``Aerodynamics.effectiveHeight / displacement / roughness``)."""
    effective_height: jnp.ndarray
    displacement: jnp.ndarray
    roughness: jnp.ndarray


def facet_column_profile(reference_height, height, lai, *, variant="fe", settings=None) -> FacetColumnProfile:
    """Profile geometry of FacetEB columns, the same blend as :func:`_canopy_fe` (smoothstep(LAI/0.5) between the
    Raupach canopy and bare ground d = 0, z0 = 0.01 m; ln z0 blended). Wind- and 1/L-independent."""
    s = resolve(variant, settings, ("fe",), "facet_column_profile")
    h_veg, sparse_lai = s["param.aero.vegetation_height_min"], s["param.aero.sparse_lai"]
    margin_min, margin_factor = s["param.aero.reference_height_margin_min"], s["param.aero.reference_height_margin_factor"]
    z0_bare = s["param.raupach.bare_roughness"]
    reference_height, height, lai = (jnp.asarray(v, dtype=jnp.result_type(float)) for v in (reference_height, height, lai))
    zb = jnp.maximum(s["param.aero.bare_reference_height_min"], reference_height)
    veg = (height > h_veg) & (lai > 0.0)
    h = jnp.where(veg, height, 1.0)
    area = jnp.where(veg, lai, 1.0)
    z = jnp.maximum(reference_height, h + jnp.maximum(margin_min, margin_factor * h))
    d, z0 = raupach(h, area, s)
    x = jnp.clip(area / sparse_lai, 0.0, 1.0)
    weight = jnp.where(veg, x * x * (3.0 - 2.0 * x), 0.0)
    roughness = jnp.exp(weight * jnp.log(jnp.maximum(z0, ue.C.bulk_z0_min)) + (1.0 - weight) * jnp.log(z0_bare))
    return FacetColumnProfile(weight * (z - d) + (1.0 - weight) * zb, weight * d, roughness)


def object_wind(wind, gust_speed, profile: FacetColumnProfile, height_above_ground, inverse_l=0.0, *,
                variant="fe", settings=None):
    """2026-12-08 公式统一（规范 §1.7）：非叶物体面元的局地风 V（m s⁻¹）= 参考有效风 U_eff = hypot(max(U, 0.05), w*)
    按所在柱的 d、z0 与 1/L 的对数廓线换到面心离地高度（``ue.wind_at_height``，≥ 0.05），同 facetrtcore.cpp
    updateObjectExchange。``height_above_ground`` = 面心高度 − 柱地面高度（m）。"""
    resolve(variant, settings, ("fe",), "object_wind")
    u = ue.effective_wind(wind, gust_speed, xp=X)
    v = ue.wind_at_height(u, profile.effective_height, jnp.asarray(height_above_ground) - profile.displacement,
                          profile.roughness, inverse_l, xp=X)
    return jnp.maximum(v, ue.C.min_wind)


def bulk(reference_height, roughness, wind, inverse_l=0.0, *,
         profile_reference_height=None, heat_roughness_kb=None, voxel_options=None, most=None,
         scene_enabled=None, air=None, scheme=ue.KB_YANG2008, variant="st", settings=None):
    """Bare-ground bulk heat resistance (s m⁻¹), ``ue.bulk_resistance`` (规范 §1.5) for STREAM or VoxelEB.

    Supply wind including the gust. ``heat_roughness_kb > 0`` overrides the kB⁻¹ ``scheme`` (Yang 2008 by default,
    ``ue.KB_KANDA2007`` for impervious, ``ue.KB_BRUTSAERT_SMOOTH`` for water). ``profile_reference_height`` is kept
    for the call signature (the unified ζ clip replaces the former stable bound).
    """
    s = resolve(variant, settings, ("st", "ve"), "bulk")
    if variant == "ve":
        from streamjax.aero.voxel import voxel_bulk

        return voxel_bulk(reference_height, wind, inverse_l, roughness=roughness, options=voxel_options,
                          most=most, scene_enabled=scene_enabled, settings=s, heat_roughness_kb=heat_roughness_kb,
                          air=air).resistance
    if voxel_options is not None or most is not None or scene_enabled is not None:
        raise TypeError("bulk: voxel_options, most and scene_enabled are supported for VoxelEB")
    return _bulk_st(reference_height, roughness, wind, inverse_l, heat_roughness_kb, air, scheme, s)


# 按像元参考高度和粗糙度调用共享整体阻抗公式。
def _bulk_st(reference_height, roughness, wind, inverse_l, kb_override, air, scheme, s):
    u = jnp.maximum(wind, ue.C.min_wind)
    ustar = ue.friction_velocity(u, reference_height, roughness, inverse_l, xp=X)
    kb = bare_heat_roughness_kb(roughness, ustar, air, kb_override, scheme=scheme, settings=s)
    return ue.bulk_resistance(reference_height, roughness, kb, u, inverse_l, xp=X)


def _canopy_st(reference_height, wind, height, lai, leaf_width, inverse_l, gust_speed, kb_override, air, s,
               freeze_stability_profile=False, scheme=ue.KB_YANG2008) -> StreamAero:
    """STREAM: unified ground-area network with the smoothstep blend to bare soil for LAI < sparse_lai."""
    cap = s["param.aero.max_segment_resistance"]
    if cap <= 0.0:
        cap = jnp.inf
    resistance_floor = s["limit.aero_resistance_min"]
    bare_z0 = s["param.raupach.bare_roughness"]

    has_leaves = jnp.asarray(lai) > 0.0
    lai = jnp.maximum(lai, 0.0)
    area = jnp.where(has_leaves, lai, 1.0)
    h = jnp.maximum(height, s["param.aero.canopy_height_min"])
    z = jnp.maximum(reference_height, h + s["param.aero.reference_height_margin_min"])
    zr = s["param.raupach.roughness_sublayer_factor"] * h
    u_wind = ue.effective_wind(jnp.maximum(wind, max(s["param.aero.wind_min"], s["limit.forcing_wind_min"])),
                               gust_speed, xp=X)
    sparse = jnp.clip(lai / s["param.aero.sparse_lai"], 0.0, 1.0)
    weight = sparse * sparse * (3.0 - 2.0 * sparse)
    profile_height = z + weight * (jnp.maximum(z, zr) - z)
    limited = (inverse_l > 0.0) & (profile_height * inverse_l > ue.C.zeta_max)   # ζ clipped at the profile top

    bare_ustar = ue.friction_velocity(u_wind, z, bare_z0, inverse_l, xp=X)
    kb = bare_heat_roughness_kb(bare_z0, bare_ustar, air, kb_override, scheme=scheme, settings=s)
    bare_resistance = jnp.minimum(ue.bulk_resistance(z, bare_z0, kb, u_wind, inverse_l, xp=X), cap)

    core = canopy_core(z, u_wind, h, area, inverse_l, s)
    boundary = ue.canopy_leaf_boundary_resistance(leaf_width, core.leaf_wind, area, xp=X)
    above = jnp.minimum(core.above, cap)
    leaf = jnp.maximum(above + jnp.minimum(boundary, cap), resistance_floor)
    soil = jnp.maximum(above + jnp.minimum(core.soil_profile + s["param.raupach.soil_boundary_resistance"], cap),
                       resistance_floor)
    if _scope(s):
        # 2026-12-09 方法选项（决定 #6）：SCOPE (LAI+1) 网络（隐藏）：土 (LAI+1)(above + rws + rbs)，
        # 叶（地面面积）[(LAI+1)·above + 70√(w/u)]/LAI（ue.scope_*，同 C++ scopeLeafResistanceGround）
        below = jnp.minimum(core.soil_profile + s["param.raupach.soil_boundary_resistance"], cap)
        leaf = jnp.maximum(ue.scope_leaf_resistance_ground(above, area, leaf_width, core.leaf_wind, xp=X),
                           resistance_floor)
        soil = jnp.maximum(ue.scope_soil_resistance(above, area, below, 0.0, xp=X), resistance_floor)

    # Only the ground path and diagnostics blend toward bare soil for sparse foliage.
    soil = weight * soil + (1.0 - weight) * bare_resistance
    ustar = weight * core.friction_velocity + (1.0 - weight) * bare_ustar
    z0 = core.roughness
    z0_blend = jnp.exp(weight * jnp.log(z0) + (1.0 - weight) * jnp.log(bare_z0))
    z0 = jnp.where(weight == 1.0, z0, z0_blend)
    return StreamAero(jnp.where(has_leaves, leaf, 0.0), soil, ustar, z, weight * core.displacement,
                      jnp.where(has_leaves, z0, bare_z0), weight, limited)


def gust(sensible_heat, rho, temperature, *, variant="st", settings=None):
    """Deardorff convective velocity w* (m s-1) from the scene-mean sensible heat (W m-2), ``ue.convective_velocity``
    (规范 §1.3, zi = ``[common.param.unified] boundary_layer_height``). H ≤ 0 gives 0; all variants."""
    resolve(variant, settings, ("fe", "ve", "st"), "gust")
    return ue.convective_velocity(sensible_heat, rho, temperature, xp=X)


# ----------------------------------------------------------------------------------------------- non-leaf solids
def forced_object(wind, scale=1.0, faces=None, *, delta_t=0.0, cos_tilt=0.0, roughness=None,
                  exposure=ue.EXPOSURE_AVERAGE, variant="fe", branch=False, canopy_wind=None, diameter=None,
                  viscosity=None, settings=None):
    """Sensible conductance (W m-2 K-1) of a non-leaf solid (规范 §1.7, §1.8).

    DOE-2 (EnergyPlus default): h = h_n + R_f(√(h_n² + (aV^b)²) − h_n), TARP h_n from ``delta_t`` = T_surf − T_air
    (K) and ``cos_tilt`` (roof up 1, wall 0, facing down −1); R_f = ``roughness`` (default MediumRough 1.52; glass
    1.00, metal 1.11); exposure Average (no wind direction). ``wind`` V is the local wind at the face (fe: log profile
    to the face-centre height; ve: the flow cell next to the face). FacetEB multiplies by the exchanging ``faces``
    (2 for a thin shell, 1 for wall slabs and water) and the facet's convective ``scale``. VoxelEB ``branch=True``
    uses Churchill–Bernstein for a cylinder of ``diameter`` (default 0.1 m) times ``max(scale, 0.1)``.
    """
    s = resolve(variant, settings, ("fe", "ve"), "forced_object")
    if variant == "ve":
        from streamjax.aero.voxel import _forced_conductance_ve

        return _forced_conductance_ve(wind, scale, 1.0 if faces is None else faces, branch, canopy_wind, s,
                                      delta_t=delta_t, cos_tilt=cos_tilt, roughness=roughness, diameter=diameter,
                                      viscosity=viscosity)
    if faces is None:
        faces = s["param.aero.forced_convection_default_faces"]
    return faces * doe2(delta_t, cos_tilt, wind, roughness, exposure) * scale


def doe2(delta_t, cos_tilt, wind, roughness=None, exposure=ue.EXPOSURE_AVERAGE):
    """``ue.doe2_convection`` that also accepts a per-facet (traced) R_f array (the library takes a scalar R_f)."""
    if roughness is None or isinstance(roughness, (int, float)):
        return ue.doe2_convection(delta_t, cos_tilt, wind, roughness, exposure, xp=X)
    rf = jnp.asarray(roughness)
    rf = jnp.where(jnp.isfinite(rf) & (rf > 0.0), rf, ue.C.roughness_medium_rough)
    hn = ue.tarp_natural_convection(delta_t, cos_tilt, xp=X)

    # 以自然对流为基准，按粗糙度因子叠加强迫对流增量。
    def one(side):
        forced = ue.doe2_forced_term(wind, side, xp=X)
        return hn + rf * (jnp.sqrt(hn * hn + forced * forced) - hn)

    if exposure in (ue.EXPOSURE_WINDWARD, ue.EXPOSURE_LEEWARD):
        return one(exposure)
    return 0.5 * (one(ue.EXPOSURE_WINDWARD) + one(ue.EXPOSURE_LEEWARD))


def water_resistance(wind, reference_height, inverse_l=0.0, temperature=288.15, pressure=1013.25):
    """Open-water aerodynamic resistance ra (s m⁻¹), 规范 §1.19 (fe and ve): z − d = max(z_ref, 2) m, Charnock z0m
    (``ue.charnock_solve``), Brutsaert smooth-surface kB⁻¹ (may be negative, z0h ≤ ``water_z0h_max``),
    ``ue.bulk_resistance``. ``wind`` is the effective reference wind (m s⁻¹), pressure in hPa."""
    nu = ue.air_kinematic_viscosity(jnp.asarray(temperature), jnp.asarray(pressure) * 100.0, xp=X)
    z = jnp.maximum(jnp.asarray(reference_height), 2.0)
    u = jnp.maximum(jnp.asarray(wind), ue.C.min_wind)
    ustar, z0 = ue.charnock_solve(u, z, inverse_l, nu, xp=X)
    kb = ue.kb_brutsaert_smooth(z0, ustar, nu, xp=X)
    return ue.bulk_resistance(z, z0, kb, u, inverse_l, xp=X)


def water_conductance(wind, reference_height, rho_cp, temperature=288.15, pressure=1013.25, inverse_l=0.0):
    """ρcp/ra_water (W m⁻² K⁻¹) of an open-water facet (FacetEB, 规范 §1.19)."""
    return rho_cp / water_resistance(wind, reference_height, inverse_l, temperature, pressure)
