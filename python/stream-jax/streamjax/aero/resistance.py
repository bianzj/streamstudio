"""Aerodynamic resistances (``aero.resistance.canopy``, ``aero.resistance.bulk``, ``aero.resistance.free_convection``), JAX.

Entry functions:

* :func:`canopy`  ``aero.resistance.canopy@fe`` (+ the bare-ground ``aero.resistance.bulk@fe`` regime): leaf and soil
  aerodynamic resistances, friction velocity and effective height of a ground column (``facetphysics::aerodynamics``).
  Former ``diffinv.aero.aerodynamics``. Three regimes (bare ground / sparse foliage 0 < LAI <= sparse_lai / canopy),
  selected with ``jnp.where`` on *safe* inputs so unused branches never put a NaN into a gradient.
  G1 = U_h/u* follows ``param.aero.g1_form``: ``"inverse_sqrt"`` (default since the 2026-11-28 engine unification, Raupach
  1994 as SCOPE / TiRT / STREAM) is max(g1_min, (cssoil + cr·LAI/2)^(-1/2)); ``"sqrt"`` is the former stream-engine
  max(g1_min, sqrt(cssoil + cd·LAI/2)). ``cd`` is still the drag coefficient of the in-canopy wind decay n = cd·LAI/(2κ²).
* :func:`free_convection`  ``aero.resistance.free_convection@fe``: effective ground resistance and extra sensible-heat
  slope with Kondo & Ishida free convection (``facetphysics::groundExchange``). Former
  ``diffinv.aero.ground_exchange``. Helpers :func:`free_conductance`, :func:`free_conductance_extra_slope`.
* :func:`forced_object`  ``aero.resistance.forced_object@fe``: forced-convection conductance of non-leaf objects
  (``H:shader/faceteb/energy.comp:136``).

STREAM adds a separate canopy implementation, bare-ground bulk resistance, and convective gust speed. Settings: ``const.von_karman``, ``param.aero.*`` (cd, g1_form, wind and height thresholds),
``param.raupach.*`` (cd1, cr, cssoil, psicor, g1_min, roughness sublayer, leaf / soil boundary terms, bare roughness),
``limit.*`` floors, ``control.roughness_sublayer_points``, ``param.free_convection.*``, ``method.stability_correction``.
"""
from __future__ import annotations

from typing import NamedTuple

from jax import lax
import jax.numpy as jnp

from streamjax.aero.stability import _most_st, _phi_h_fe, _psi_h_fe, _psi_m_fe, _stable_inverse_st
from streamjax.core.settings import resolve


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


def canopy(reference_height, wind, height, lai, leaf_width, inverse_l=0.0, *,
           variant="fe", settings=None, gust_speed=None, heat_roughness_kb=None,
           freeze_stability_profile=False, voxel_options=None, most=None, scene_enabled=None):
    """Leaf/soil resistances (s m-1), u* (m s-1), and reference geometry (m).

    FacetEB selects the bare branch at the vegetation height and zero-LAI
    thresholds. At the sparse-LAI threshold, only the leaf path uses foliage.
    The neutral stability tangent is the stable-side derivative. The roughness
    sublayer transition, geometry and resistance floors, and MOST clips can
    have different slopes on either side.

    STREAM takes an optional convective gust speed and a bare-soil kB^-1
    override. Its canopy resistances follow the engine's ground-area convention
    and its effective_height is the undisplaced reference height z.
    VoxelEB accepts resolved column options and returns leaf resistance per face.
    """
    s = resolve(variant, settings, ("fe", "st", "ve"), "canopy")
    if variant == "ve":
        from streamjax.aero.voxel import voxel_aerodynamics

        if gust_speed is not None or heat_roughness_kb is not None or freeze_stability_profile:
            raise TypeError("canopy: gust_speed and heat_roughness_kb are supported for STREAM")
        return voxel_aerodynamics(reference_height, wind, height, lai, leaf_width, inverse_l,
                                   options=voxel_options, most=most, scene_enabled=scene_enabled, settings=s)
    if voxel_options is not None or most is not None or scene_enabled is not None:
        raise TypeError("canopy: voxel_options, most and scene_enabled are supported for VoxelEB")
    if variant == "fe":
        if gust_speed is not None or heat_roughness_kb is not None or freeze_stability_profile:
            raise TypeError("canopy: gust_speed and heat_roughness_kb are supported for STREAM")
        return _canopy_fe(reference_height, wind, height, lai, leaf_width, inverse_l, s)
    gust_speed = 0.0 if gust_speed is None else gust_speed
    kb = s["param.aero.heat_roughness_kb"] if heat_roughness_kb is None else heat_roughness_kb
    return _canopy_st(reference_height, wind, height, lai, leaf_width, inverse_l, gust_speed, kb, s, freeze_stability_profile)


def _canopy_fe(reference_height, wind, height, lai, leaf_width, inverse_l, s) -> Aero:
    """Evaluate the bare, sparse and closed-canopy FacetEB profiles by column."""
    psi_m = lambda z: _psi_m_fe(z, s)
    psi_h = lambda z: _psi_h_fe(z, s)
    phi_h = lambda z: _phi_h_fe(z, s)
    kappa, cd = s["const.von_karman"], s["param.aero.cd"]
    cd1, cssoil, psicor, g1_min = (s["param.raupach." + k] for k in ("cd1", "cssoil", "psicor", "g1_min"))
    cr, g1_form = s["param.raupach.cr"], s["param.aero.g1_form"]
    sublayer, leaf_coef = s["param.raupach.roughness_sublayer_factor"], s["param.raupach.leaf_boundary_coefficient"]
    soil_boundary, z0_bare = s["param.raupach.soil_boundary_resistance"], s["param.raupach.bare_roughness"]
    ustar_min, log_min = s["limit.friction_velocity_min"], s["limit.profile_log_min"]
    r_min, uh_min, width_min = s["limit.aero_resistance_min"], s["limit.canopy_wind_min"], s["limit.leaf_width_min"]
    h_veg, sparse_lai = s["param.aero.vegetation_height_min"], s["param.aero.sparse_lai"]
    margin_min, margin_factor = s["param.aero.reference_height_margin_min"], s["param.aero.reference_height_margin_factor"]
    points = s["control.roughness_sublayer_points"]

    # Arrays, never Python scalars: ``~`` on a Python bool is bitwise (``~True == -2``, truthy) and silently selected the
    # bare-ground regime for every scalar call.
    reference_height, wind, height, lai, leaf_width, inverse_l = (
        jnp.asarray(v, dtype=jnp.result_type(float)) for v in (reference_height, wind, height, lai, leaf_width, inverse_l))
    u = jnp.maximum(s["param.aero.wind_min"], wind)

    # ---- bare ground: log profile with stability correction (also the result for 0 < LAI <= sparse_lai except the leaf term)
    zb = jnp.maximum(s["param.aero.bare_reference_height_min"], reference_height) - z0_bare
    z0b = z0_bare
    momentum = jnp.log(zb / z0b) - psi_m(zb * inverse_l) + psi_m(z0b * inverse_l)
    heat = jnp.log(zb / z0b) - psi_h(zb * inverse_l) + psi_h(z0b * inverse_l)
    ustar_b = jnp.maximum(ustar_min, kappa * u / jnp.maximum(log_min, momentum))
    raa_b = jnp.maximum(r_min, heat / (kappa * ustar_b))

    # ---- vegetated column (safe stand-ins keep the formulas finite when the column is bare)
    veg = (height > h_veg) & (lai > 0.0)
    h = jnp.where(veg, height, 1.0)
    area = jnp.where(veg, lai, 1.0)
    z = jnp.maximum(reference_height, h + jnp.maximum(margin_min, margin_factor * h))
    sq = jnp.sqrt(cd1 * area / 2.0)
    if g1_form == "inverse_sqrt":                           # Raupach 1994, energyphysics.h:359 (2026-11-28 unification B1.8)
        g1 = jnp.maximum(g1_min, jnp.power(cssoil + cr * area / 2.0, -0.5))
    elif g1_form == "sqrt":                                 # the pre-2026-11-28 stream-engine form
        g1 = jnp.maximum(g1_min, jnp.sqrt(cssoil + cd * area / 2.0))
    else:
        raise ValueError(f"param.aero.g1_form must be 'inverse_sqrt' or 'sqrt', got {g1_form!r}")
    d = h * (1.0 + jnp.expm1(-sq) / sq)
    z0 = (h - d) * jnp.exp(-kappa * g1 + psicor)
    zr = sublayer * h
    n = cd * area / (2.0 * kappa * kappa)
    ustar = jnp.maximum(ustar_min, kappa * u / jnp.maximum(
        log_min, jnp.log((z - d) / z0) - psi_m((z - d) * inverse_l) + psi_m(z0 * inverse_l)))
    above = z > zr
    zr_s = jnp.where(above, zr, z + 1.0)                    # keeps log((z-d)/(zr-d)) finite when z <= zr
    rai = jnp.where(above, (jnp.log((z - d) / (zr_s - d)) - psi_h((z - d) * inverse_l) + psi_h((zr_s - d) * inverse_l))
                    / (kappa * ustar), 0.0)
    top = jnp.minimum(z, zr)
    rough = 0.0
    for k in range(points):                                 # midpoint rule over the roughness sublayer
        rough = rough + phi_h((h + (top - h) * (k + 0.5) / points - d) * inverse_l) / points
    rar = (top - h) / (zr - d) * rough / (kappa * ustar)
    kh = kappa * ustar * (zr - d) / phi_h((h - d) * inverse_l)
    uh = jnp.maximum(uh_min, ustar / kappa * (jnp.log((h - d) / z0) - psi_m((h - d) * inverse_l) + psi_m(z0 * inverse_l)))
    uz0 = uh * jnp.exp(n * ((z0 + d) / h - 1.0))
    profile = lambda y: jnp.log(jnp.tanh(n * y / (2.0 * h)))
    scale = h * jnp.sinh(n) / (n * kh)
    rac = scale * (profile(h) - profile(z0 + d))
    rws = scale * (profile(z0 + d) - profile(z0_bare))
    leaf_boundary = leaf_coef * jnp.sqrt(jnp.maximum(width_min, leaf_width) / uz0)
    raa = rai + rar + rac
    leaf_v = jnp.maximum(r_min, (area + 1.0) * raa + leaf_boundary)
    soil_v = jnp.maximum(r_min, (area + 1.0) * (raa + rws + soil_boundary))

    sparse = lai <= sparse_lai                              # regimes: bare (height<=h_veg or lai<=0), sparse, canopy
    bare_like = jnp.logical_or(jnp.logical_not(veg), sparse)
    leaf_r = jnp.where(veg, leaf_v, raa_b)                  # sparse foliage: leaf term from the canopy formulas
    soil_r = jnp.where(bare_like, raa_b, soil_v)
    ustar_o = jnp.where(bare_like, ustar_b, ustar)
    eff_h = jnp.where(bare_like, zb, z - d)
    return Aero(leaf_r, soil_r, ustar_o, eff_h)


def bulk(reference_height, roughness, wind, inverse_l=0.0, *,
         profile_reference_height=None, heat_roughness_kb=None, voxel_options=None, most=None,
         scene_enabled=None, variant="st", settings=None):
    """Return bare-ground bulk heat resistance in s m⁻¹ for STREAM or VoxelEB.

    Set profile_reference_height to the height used for MOST if it differs
    from the measurement height. Supply wind including gustiness if applicable.
    The STREAM canopy wrapper applies its resistance segment cap after this
    calculation. VoxelEB accepts resolved urban and legacy-stability options.
    """
    s = resolve(variant, settings, ("st", "ve"), "bulk")
    if variant == "ve":
        from streamjax.aero.voxel import voxel_bulk

        if profile_reference_height is not None or heat_roughness_kb is not None:
            raise TypeError("bulk: profile_reference_height and heat_roughness_kb are supported for STREAM")
        return voxel_bulk(reference_height, wind, inverse_l, roughness=roughness, options=voxel_options,
                          most=most, scene_enabled=scene_enabled, settings=s).resistance
    if voxel_options is not None or most is not None or scene_enabled is not None:
        raise TypeError("bulk: voxel_options, most and scene_enabled are supported for VoxelEB")
    profile_height = reference_height if profile_reference_height is None else profile_reference_height
    kb = s["param.aero.heat_roughness_kb"] if heat_roughness_kb is None else heat_roughness_kb
    return _bulk_st(reference_height, roughness, wind, inverse_l, profile_height, kb, s)


def _bulk_st(reference_height, roughness, wind, inverse_l, profile_height, kb, s):
    """Use heat and momentum roughness separately in the STREAM bulk profile."""
    z = jnp.maximum(reference_height, s["param.aero.bulk_reference_height_min"])
    z0 = jnp.clip(roughness, s["limit.aero_roughness_min"], z / 2.0)
    z0h = jnp.maximum(z0 * jnp.exp(-kb), s["limit.aero_heat_roughness_min"])
    wind = jnp.maximum(wind, s["param.aero.bulk_wind_min"])
    ref = _most_st(z, inverse_l, profile_height, profile_height, 0.0, s)
    rough = _most_st(z0, inverse_l, profile_height, profile_height, 0.0, s)
    heat_rough = _most_st(z0h, inverse_l, profile_height, profile_height, 0.0, s)
    momentum = jnp.log(z / z0) - ref.psi_m + rough.psi_m
    heat = jnp.log(z / z0h) - ref.psi_h + heat_rough.psi_h
    resistance = momentum * heat / (s["const.von_karman"] ** 2 * wind)
    return jnp.maximum(resistance, s["limit.aero_resistance_min"])


def _canopy_log_ratio_st(value, s):
    # The original expression and its large-argument limit from energy.cpp.
    arg = jnp.maximum(value, s["limit.canopy_log_argument_min"])
    asymptote = s["limit.canopy_log_argument_asymptote"]
    large = arg > asymptote
    exponential = jnp.exp(jnp.minimum(arg, asymptote))
    exact = jnp.log((exponential - 1.0) / (exponential + 1.0))
    tail = jnp.log1p(-2.0 * jnp.exp(-jnp.where(large, arg, asymptote)))
    return jnp.where(large, tail, exact)


def _canopy_st(reference_height, wind, height, lai, leaf_width, inverse_l, gust_speed, kb, s, freeze_stability_profile=False) -> StreamAero:
    """Assemble the STREAM resistance paths and blend the sparse ground profile."""
    kappa = s["const.von_karman"]
    cap = s["param.aero.max_segment_resistance"]
    if cap <= 0.0:
        cap = jnp.inf
    log_min = s["limit.profile_log_min"]
    ratio_min = s["limit.profile_log_ratio_min"]
    ustar_floor = s["limit.friction_velocity_min"]
    height_floor = s["limit.aero_height_difference_min"]
    resistance_floor = s["limit.aero_resistance_min"]
    wind_floor = s["limit.canopy_wind_min"]
    raupach_floor = s["limit.raupach_input_min"]
    bare_z0 = s["param.raupach.bare_roughness"]

    has_leaves = jnp.asarray(lai) > 0.0
    lai = jnp.maximum(lai, 0.0)
    area = jnp.where(has_leaves, lai, 1.0)
    h = jnp.maximum(height, s["param.aero.canopy_height_min"])
    z = jnp.maximum(reference_height, h + s["param.aero.reference_height_margin_min"])
    zr = s["param.raupach.roughness_sublayer_factor"] * h
    u_wind = jnp.maximum(wind, max(s["param.aero.wind_min"], s["limit.forcing_wind_min"]))
    u_wind = jnp.hypot(u_wind, gust_speed)
    sparse = jnp.clip(lai / s["param.aero.sparse_lai"], 0.0, 1.0)
    weight = sparse * sparse * (3.0 - 2.0 * sparse)
    profile_height = z + weight * (jnp.maximum(z, zr) - z)
    limited = (inverse_l > 0.0) & (profile_height * inverse_l > 1.0)

    most_reference = lax.stop_gradient(profile_height) if freeze_stability_profile else profile_height

    def similarity(height, displacement=0.0):
        """Evaluate similarity with the canopy's fixed reference and sublayer heights."""
        return _most_st(height, inverse_l, most_reference, zr, displacement, s)

    bare_ratio = z / bare_z0
    bare_ratio = jnp.where(has_leaves, jnp.maximum(bare_ratio, ratio_min), bare_ratio)
    bare_log = jnp.log(bare_ratio) - similarity(z).psi_m + similarity(bare_z0).psi_m
    bare_ustar = jnp.maximum(ustar_floor, kappa * u_wind / jnp.maximum(bare_log, log_min))
    bare_resistance = jnp.minimum(_bulk_st(z, bare_z0, u_wind, inverse_l, most_reference, kb, s), cap)

    sq = jnp.sqrt(jnp.maximum(s["param.raupach.cd1"] * area / 2.0, raupach_floor))
    drag = s["param.raupach.cssoil"] + s["param.raupach.cr"] * area / 2.0
    g1 = jnp.maximum(jnp.maximum(drag, raupach_floor) ** -0.5, s["param.raupach.g1_min"])
    d = h * (1.0 - (1.0 - jnp.exp(-sq)) / sq)
    z0 = jnp.maximum((h - d) * jnp.exp(-kappa * g1 + s["param.raupach.psicor"]), s["limit.aero_roughness_min"])
    momentum = jnp.log(jnp.maximum((z - d) / z0, ratio_min)) - similarity(z - d).psi_m + similarity(z0).psi_m
    ustar = jnp.maximum(ustar_floor, kappa * u_wind / jnp.maximum(momentum, log_min))

    kh_neutral = kappa * ustar * jnp.maximum(zr - d, height_floor)
    correction = 1.0 - s["param.aero.unstable_coeff"] * (h - d) * jnp.minimum(inverse_l, 0.0)
    kh_unstable = kh_neutral * jnp.sqrt(jnp.maximum(correction, s["limit.aero_unstable_diffusivity_inner_min"]))
    stable = _stable_inverse_st(jnp.maximum(inverse_l, 0.0), profile_height, s)
    kh_stable = kh_neutral / (1.0 + s["param.aero.stable_coeff"] * (h - d) * stable)
    kh = jnp.maximum(jnp.where(inverse_l < 0.0, kh_unstable, kh_stable), s["limit.aero_diffusivity_min"])

    canopy_wind = ustar / kappa * (jnp.log(jnp.maximum((h - d) / z0, ratio_min)) - similarity(h - d).psi_m)
    canopy_wind = jnp.maximum(canopy_wind, wind_floor)
    rai = (jnp.log(jnp.maximum((z - d) / jnp.maximum(zr - d, height_floor), ratio_min))
           - similarity(z - d).psi_h + similarity(zr - d).psi_h) / (kappa * ustar)
    rai = jnp.where(z > zr, rai, 0.0)
    rar = ((zr - h) / jnp.maximum(zr - d, height_floor)
           - similarity(zr, d).phstar + similarity(h, d).phstar) / (kappa * ustar)

    n = s["param.aero.cd"] * area / (2.0 * kappa * kappa)
    decaying = n > s["limit.canopy_decay_min"]
    decay = jnp.where(decaying, n, 1.0)
    profile_scale = h * jnp.sinh(decay) / (decay * kh)
    ratio_at_roughness = _canopy_log_ratio_st(decay * (z0 + d) / h, s)
    canopy_path = profile_scale * (_canopy_log_ratio_st(decay, s) - ratio_at_roughness)
    canopy_path = jnp.where(decaying, canopy_path, 0.0)
    soil_path = profile_scale * (ratio_at_roughness - _canopy_log_ratio_st(decay * bare_z0 / h, s))
    soil_path = jnp.where(decaying, soil_path, 0.0)

    leaf_wind = jnp.maximum(canopy_wind * jnp.exp(n * ((z0 + d) / h - 1.0)), wind_floor)
    boundary = s["param.raupach.leaf_boundary_coefficient"] / area
    boundary *= jnp.sqrt(jnp.maximum(leaf_width / leaf_wind, s["limit.leaf_width_wind_ratio_min"]))
    above = jnp.minimum(rai + rar + canopy_path, cap)
    soil_boundary = s["param.raupach.soil_boundary_resistance"]
    leaf = jnp.maximum(above + jnp.minimum(boundary, cap), resistance_floor)
    soil = jnp.maximum(above + jnp.minimum(soil_path + soil_boundary, cap), resistance_floor)

    # Only the ground path and diagnostics blend toward bare soil for sparse foliage.
    soil = weight * soil + (1.0 - weight) * bare_resistance
    ustar = weight * ustar + (1.0 - weight) * bare_ustar
    z0_blend = jnp.exp(weight * jnp.log(z0) + (1.0 - weight) * jnp.log(bare_z0))
    z0 = jnp.where(weight == 1.0, z0, z0_blend)
    return StreamAero(jnp.where(has_leaves, leaf, 0.0), soil, ustar, z, weight * d,
                      jnp.where(has_leaves, z0, bare_z0), weight, limited)


def gust(sensible_heat, rho, temperature, *, variant="st", settings=None):
    """Convective gust speed w* (m s-1) from scene sensible heat (W m-2).

    Zero or negative sensible heat gives no gust. Combine w* with the reference wind
    using hypot, as the STREAM canopy implementation does.
    """
    s = resolve(variant, settings, ("st",), "gust")
    positive = sensible_heat > 0.0
    heat = jnp.where(positive, sensible_heat, 1.0)
    scale = s["const.gravity"] * s["param.aero.gust_boundary_layer_height"]
    buoyancy = scale * heat / (rho * s["const.cp_air"] * temperature)
    return jnp.where(positive, jnp.cbrt(buoyancy), 0.0)


def free_conductance(excess, *, variant="fe", settings=None):
    """Kondo & Ishida free-convection conductance of a ground surface warmer than the air, m s-1 (excess = Ts - Ta in K)."""
    return _free_conductance_fe(excess, resolve(variant, settings, ("fe", "ve"), "free_conductance"))


def _free_conductance_fe(excess, s):
    """Evaluate the free-convection term on the clipped positive temperature excess."""
    coefficient, excess_max = s["param.free_convection.coefficient"], s["param.free_convection.excess_max"]
    x = jnp.clip(excess, 0.0, excess_max)
    return coefficient * x * jnp.power(x * x + 1.0, -1.0 / 3.0)


def free_conductance_extra_slope(excess, *, variant="fe", settings=None):
    """The engine's analytic d(g_free * excess)/d(excess) - g_free (m s-1). Compare ``grad(g * excess) - g``."""
    return _free_conductance_extra_slope_fe(excess, resolve(variant, settings, ("fe", "ve"), "free_conductance_extra_slope"))


def _free_conductance_extra_slope_fe(excess, s):
    """Use the analytic extra slope inside the native open temperature interval."""
    coefficient, excess_max = s["param.free_convection.coefficient"], s["param.free_convection.excess_max"]
    x = excess
    q = x * x + 1.0
    dg = coefficient * (jnp.power(q, -1.0 / 3.0) - (2.0 / 3.0) * x * x * jnp.power(q, -4.0 / 3.0))
    return jnp.where((excess > 0.0) & (excess < excess_max), x * dg, 0.0)


def free_convection(resistance, excess, stability_correction=None, *, variant="fe", applies=True, settings=None):
    """Effective ground resistance (s m-1) and the extra sensible-heat slope (m s-1), as ``facetphysics::groundExchange``.

    With stability correction the larger conductance is used. Otherwise the
    conductances are added in parallel. FacetEB takes a static boolean.
    VoxelEB accepts array-valued ``stability_correction`` and ``applies`` masks
    and applies its resistance floor before selecting a branch.
    FacetEB uses the forced-only tangent at zero excess or equal MOST conductance.
    At the upper excess clip the effective resistance has a clip tangent and
    the engine's analytic extra slope switches to zero.
    """
    s = resolve(variant, settings, ("fe", "ve"), "free_convection")
    if stability_correction is None:
        stability_correction = s["method.stability_correction"]
    if variant == "ve":
        base = jnp.maximum(resistance, s["param.aero.raa_min"])
        most, neutral = (_free_convection_fe(base, excess, branch, s) for branch in (True, False))
        effective = jnp.where(stability_correction, most[0], neutral[0])
        slope = jnp.where(stability_correction, most[1], neutral[1])
        return jnp.where(applies, effective, base), jnp.where(applies, slope, 0.0)
    return _free_convection_fe(resistance, excess, stability_correction, s)


def _free_convection_fe(resistance, excess, stability_correction, s):
    """Combine the forced and free paths and carry the active extra slope."""
    free = _free_conductance_fe(excess, s)
    slope = _free_conductance_extra_slope_fe(excess, s)
    has_free = free > 0.0
    if stability_correction:
        use_free = has_free & (free > 1.0 / resistance)
        return jnp.where(use_free, 1.0 / jnp.where(use_free, free, 1.0), resistance), jnp.where(use_free, slope, 0.0)
    return (jnp.where(has_free, 1.0 / (1.0 / resistance + free), resistance), jnp.where(has_free, slope, 0.0))


def forced_object(wind, scale=1.0, faces=None, *, variant="fe", branch=False, canopy_wind=None, settings=None):
    """Sensible conductance (W m-2 K-1) of a non-leaf object by forced convection, ``aero.resistance.forced_object@fe``
    (``H:shader/faceteb/energy.comp:136``): ``faces * (a + b sqrt(max(wind_min, U))) * scale``.

    ``faces`` is 1 for a water surface or a wall slab (``P[28]`` in (0.5, 1.5) or > 1.5; one exchanging face) and 2 for a thin shell. ``scale`` is the facet's
    convective scale (``P[3]``). ``a``, ``b``, ``wind_min`` are ``param.aero.forced_convection_a`` / ``_b`` / ``_wind_min``; only the
    ``"sqrt"`` form applies to FacetEB. VoxelEB uses resolved local wind and either a plane or woody branch.
    """
    s = resolve(variant, settings, ("fe", "ve"), "forced_object")
    if variant == "ve":
        from streamjax.aero.voxel import _forced_conductance_ve

        return _forced_conductance_ve(wind, scale, 1.0 if faces is None else faces, branch,
                                      wind if canopy_wind is None else canopy_wind, s)
    if faces is None:
        faces = s["param.aero.forced_convection_default_faces"]
    return _forced_object_fe(wind, scale, faces, s)


def _forced_object_fe(wind, scale, faces, s):
    """Apply the FacetEB square-root wind law to the exchanging faces."""
    if s["param.aero.forced_convection_form"] != "sqrt":
        raise NotImplementedError("forced_object: only the 'sqrt' form (FacetEB) is implemented")
    a, b, wmin = (s["param.aero.forced_convection_" + k] for k in ("a", "b", "wind_min"))
    return faces * (a + b * jnp.sqrt(jnp.maximum(wmin, wind))) * scale
