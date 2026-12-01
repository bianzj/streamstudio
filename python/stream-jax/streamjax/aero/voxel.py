"""VoxelEB aerodynamic profiles on resolved voxel and column geometry."""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from streamjax.aero.stability import _phi_h_fe, _psi_h_fe, _psi_m_fe
from streamjax.core.settings import resolve


class VoxelAeroOptions(NamedTuple):
    """Column overrides resolved before the aerodynamic calculation.

    Heights, leaf widths and spacing are in m, local wind in m s⁻¹ and the
    legacy Obukhov length in m. Understory fields describe an optional lower layer.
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


def _legacy_inverse(length, s):
    """Convert finite-length legacy stability to 1/L using the neutral cutoff."""
    enabled = (length != 0.0) & (jnp.abs(length) < s["param.aero.legacy_neutral_abs_l"])
    return jnp.where(enabled, 1.0 / jnp.where(enabled, length, 1.0), 0.0)


def _legacy_similarity(height, roughness_height, displacement, inverse, s):
    """Compute legacy momentum, heat and roughness-sublayer corrections."""
    zeta = height * inverse
    unstable = inverse < 0.0
    stable = inverse > 0.0
    x = (1.0 - 16.0 * jnp.where(unstable, zeta, 0.0)) ** 0.25
    x2 = x * x
    base = jnp.log((1.0 + x2) / 2.0)
    m = 2.0 * jnp.log((1.0 + x) / 2.0) + base - 2.0 * jnp.arctan(x) + s["param.aero.legacy_pid2"]
    distance = roughness_height - displacement
    safe_distance = jnp.where(distance != 0.0, distance, 1.0)
    sublayer = (height - displacement) / safe_distance * (x2 - 1.0) / (x2 + 1.0)
    sublayer = jnp.where(distance != 0.0, sublayer, jnp.nan)
    damping = jnp.where(stable, -5.0 * zeta, 0.0)
    return (jnp.where(unstable, m, damping), jnp.where(unstable, 2.0 * base, damping),
            jnp.where(unstable, sublayer, damping))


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


def _bulk_profile(z, wind, d, z0, zr, inverse, most, city, s):
    """Solve the displaced log profile, including the neutral urban fallback."""
    kappa = s["const.von_karman"]
    umin = s["limit.friction_velocity_min"]
    effective = z - d
    log_ratio = jnp.log(effective / z0)
    if most:
        momentum = _psi_m_fe(effective * inverse, s) - _psi_m_fe(z0 * inverse, s)
        heat = _psi_h_fe(effective * inverse, s)
        heat_low = _psi_h_fe(z0 * inverse, s)
    else:
        momentum, heat, _ = _legacy_similarity(effective, zr, d, inverse, s)
        _, city_heat, _ = _legacy_similarity(zr - d, zr, d, inverse, s)
        _, _, ground_heat = _legacy_similarity(zr, zr, d, inverse, s)
        heat_low = jnp.where(city, jnp.where(z < zr, heat, city_heat), ground_heat)
    difference = log_ratio - momentum
    if most:
        denominator = jnp.where(city, difference, jnp.maximum(difference, s["limit.profile_log_min"]))
    else:
        denominator = difference
    denominator = jnp.where(denominator != 0, denominator, 1.0)
    ustar = jnp.maximum(umin, kappa * wind / denominator)
    resistance = (log_ratio - heat + heat_low) / (kappa * ustar)
    city_fallback = city & ((difference <= 0.0) | ~jnp.isfinite(resistance) | (resistance < s["param.aero.raa_min"]))
    neutral_ustar = jnp.maximum(umin, kappa * wind / log_ratio)
    neutral_raa = jnp.maximum(s["param.aero.raa_min"], log_ratio / (kappa * neutral_ustar))
    value = jnp.where(city_fallback, neutral_raa, _valid_resistance(resistance, s))
    return VoxelBulk(value, jnp.where(city_fallback, neutral_ustar, ustar), effective)


def _bulk(zref, wind, height, roughness, inverse, most, options, s):
    """Choose bare or urban roughness and displacement before profile evaluation."""
    city = jnp.asarray(options.urban, dtype=bool)
    building = jnp.maximum(jnp.asarray(options.building_height), 0.0)
    z = _reference_height(zref, jnp.where(city, building, height), s)
    z0 = jnp.where(city, jnp.maximum(building * s["param.aero.urban_roughness_ratio"], roughness), roughness)
    d = jnp.where(city, building * s["param.aero.urban_displacement_fraction"], roughness)
    zr = jnp.where(city, building * s["param.aero.urban_sublayer_factor"], roughness)
    return _bulk_profile(z, wind, d, z0, zr, inverse, most, city, s)


def voxel_bulk(reference_height, wind, inverse_l=0.0, *, roughness=None, options=None, most=None,
               scene_enabled=None, variant="ve", settings=None) -> VoxelBulk:
    """Evaluate the bare or urban VoxelEB logarithmic profile.

    Supply reference height and roughness in m, wind in m s⁻¹ and inverse
    Obukhov length in m⁻¹. ``most`` selects the static implementation and
    ``scene_enabled`` gates use of the supplied inverse length.
    """
    s = resolve(variant, settings, ("ve",), "voxel_bulk")
    options = VoxelAeroOptions() if options is None else options
    most = s["method.stability_correction"] if most is None else most
    z0 = s["param.raupach.bare_roughness"] if roughness is None else roughness
    inverse, _ = _inverse_length(inverse_l, options, most, scene_enabled, s)
    return _bulk(reference_height, jnp.maximum(wind, s["param.aero.wind_min"]), 0.0, z0, inverse, most, options, s)


def _raupach(height, lai, s):
    """Calculate displacement and momentum roughness in m for positive LAI."""
    sq = jnp.sqrt(s["param.raupach.cd1"] * lai / 2.0)
    g1 = jnp.maximum(s["param.raupach.g1_min"],
                     (s["param.raupach.cssoil"] + s["param.raupach.cr"] * lai / 2.0) ** -0.5)
    d = height * (1.0 + jnp.expm1(-sq) / sq)
    return d, (height - d) * jnp.exp(-s["const.von_karman"] * g1 + s["param.raupach.psicor"])


def _canopy_profile(zref, wind, h, lai, width, inverse, most, options, s):
    """Integrate the canopy resistance paths, optionally through an understory."""
    z, (d, z0) = _reference_height(zref, h, s), _raupach(h, lai, s)
    zr = h * s["param.raupach.roughness_sublayer_factor"]
    top = jnp.minimum(z, zr)
    kappa = s["const.von_karman"]
    if most:
        psi_0 = _psi_m_fe(z0 * inverse, s)
        pm_z = _psi_m_fe((z - d) * inverse, s) - psi_0
        pm_h = _psi_m_fe((h - d) * inverse, s) - psi_0
        ph_z = _psi_h_fe((z - d) * inverse, s)
        ph_zr = _psi_h_fe((zr - d) * inverse, s)
        points = s["control.roughness_sublayer_points"]
        phi = sum(_phi_h_fe((h + (top - h) * (i + 0.5) / points - d) * inverse, s)
                  for i in range(points)) / points
        rough_term = (top - h) / (top - d) * phi
    else:
        pm_z, ph_z, _ = _legacy_similarity(z - d, zr, d, inverse, s)
        _, _, phs_h = _legacy_similarity(h, zr, d, inverse, s)
        _, ph_zr, _ = _legacy_similarity(zr - d, zr, d, inverse, s)
        _, _, phs_zr = _legacy_similarity(zr, zr, d, inverse, s)
        # The crown momentum terms are evaluated on h-d, unlike the sublayer correction.
        pm_h = _legacy_similarity(h - d, zr, d, inverse, s)[0]
        rough_term = (top - h) / (top - d) - phs_zr + phs_h

    momentum = jnp.log((z - d) / z0) - pm_z
    if most:
        momentum = jnp.maximum(momentum, s["limit.profile_log_min"])
    momentum = jnp.where(momentum != 0.0, momentum, 1.0)
    ustar = jnp.maximum(s["limit.friction_velocity_min"], kappa * wind / momentum)
    inertial = (jnp.log((z - d) / (zr - d)) - ph_z + ph_zr) / (kappa * ustar)
    above = jnp.where(z > zr, inertial, 0.0) + rough_term / (kappa * ustar)

    kh = kappa * ustar * (zr - d)
    if most:
        kh = kh / _phi_h_fe((h - d) * inverse, s)
    uh = jnp.maximum(s["limit.canopy_wind_min"], ustar / kappa * (jnp.log((h - d) / z0) - pm_h))
    n = s["param.aero.cd"] * lai / (2.0 * kappa * kappa)
    scale = h * jnp.sinh(n) / (n * kh)
    leaf_height = z0 + d
    leaf_speed = uh * jnp.exp(n * (leaf_height / h - 1.0))

    def integral(height):
        """Evaluate the dimensionless canopy-profile primitive at height in m."""
        return jnp.log(jnp.tanh(n * height / (2.0 * h)))

    leaf_integral = integral(leaf_height)
    mixed = scale * (integral(h) - leaf_integral)
    crown_path = above + mixed
    bare = s["param.raupach.bare_roughness"]
    soil_path = scale * (leaf_integral - integral(bare))
    leaf_coefficient = s["param.raupach.leaf_boundary_coefficient"] / lai
    leaf = 2.0 * (lai + 1.0) * (crown_path + leaf_coefficient * jnp.sqrt(width / leaf_speed))
    soil = (lai + 1.0) * (crown_path + soil_path + s["param.raupach.soil_boundary_resistance"])
    if options.understory_height is not None:
        lower_h = jnp.asarray(options.understory_height)
        lower_lai = lai if options.understory_lai is None else jnp.asarray(options.understory_lai)
        lower_width = width if options.understory_leaf_width is None else jnp.asarray(options.understory_leaf_width)
        valid = (lower_lai > 0.0) & (lower_width >= 0.0)
        d_low, _ = _raupach(lower_h, jnp.where(valid, lower_lai, 1.0), s)
        d_low = jnp.maximum(d_low, bare)
        g1_low = jnp.maximum(s["param.raupach.g1_min"],
                             (s["param.raupach.cssoil"] + s["param.raupach.cr"] * jnp.where(valid, lower_lai, 1.0) / 2.0) ** -0.5)
        z0_low = jnp.maximum((lower_h - d_low) * jnp.exp(-kappa * g1_low + s["param.raupach.psicor"]), bare)
        lower_path = scale * (leaf_integral - integral(d_low + z0_low))
        lower_leaf = 2.0 * (lai + 1.0) * (crown_path + lower_path + leaf_coefficient *
                                         jnp.sqrt(jnp.where(valid, lower_width, width) / leaf_speed))
        leaf = jnp.where(lower_h < h, jnp.where(valid, lower_leaf, s["param.aero.raa_fallback"]), leaf)
    return _valid_resistance(leaf, s), _valid_resistance(soil, s), ustar, z - d, uh


def voxel_aerodynamics(reference_height, wind, height, lai, leaf_width, inverse_l=0.0, *,
                       options=None, most=None, scene_enabled=None, variant="ve", settings=None) -> VoxelAero:
    """Per-face leaf and ground resistance with a static MOST or legacy shader choice.

    Height, LAI and leaf width already represent the material overrides or
    selected overlying column. Soil may use local air while water still uses
    the above-canopy profile; the report masks preserve that distinction.
    """
    s = resolve(variant, settings, ("ve",), "voxel_aerodynamics")
    options = VoxelAeroOptions() if options is None else options
    most = s["method.stability_correction"] if most is None else most
    return _voxel_aerodynamics_ve(reference_height, wind, height, lai, leaf_width, inverse_l,
                                   options, most, scene_enabled, s)


def _voxel_aerodynamics_ve(zref, wind, height, lai, leaf_width, inverse_l, options, most, scene_enabled, s):
    """Select canopy, bare and local-air exchange paths for each voxel class."""
    height = jnp.asarray(height)
    wind0 = jnp.maximum(wind, s["param.aero.wind_min"])
    width = jnp.maximum(leaf_width, s["limit.leaf_width_min"])
    area = jnp.maximum(lai, s["param.aero.canopy_lai_min"])
    inverse, active = _inverse_length(inverse_l, options, most, scene_enabled, s)
    crown = (height > s["param.aero.vegetation_height_min"]) & ~jnp.asarray(options.urban, dtype=bool)
    base = _bulk(zref, wind0, jnp.where(crown, 0.0, height), s["param.raupach.bare_roughness"],
                 inverse, most, options, s)
    leaf, soil, ustar, depth, uh = _canopy_profile(zref, wind0, jnp.where(crown, height, 1.0),
                                                  jnp.where(crown, area, 1.0), width, inverse, most, options, s)
    leaf = jnp.where(crown, leaf, base.resistance)
    water = jnp.where(crown, soil, base.resistance)
    local = jnp.asarray(options.local_exchange, dtype=bool)
    speed = wind if options.local_wind is None else options.local_wind
    speed = jnp.maximum(speed, s["param.aero.wind_min"])
    minimum = s["param.aero.raa_min"]
    local_leaf = jnp.maximum(minimum, s["param.aero.local_leaf_boundary"] * jnp.sqrt(width / speed))
    half_cell = 0.0 if options.vertical_spacing is None else 0.5 * options.vertical_spacing
    ground_height = jnp.maximum(s["param.aero.local_soil_height_min"], half_cell)
    log_height = jnp.log(ground_height / s["param.raupach.bare_roughness"])
    local_soil = jnp.maximum(minimum, log_height ** 2 / (s["const.von_karman"] ** 2 * speed))
    leaves = jnp.where(local, local_leaf, leaf)
    ground = jnp.where(local, local_soil, water)
    ustar = jnp.where(crown, ustar, base.friction_velocity)
    depth = jnp.where(crown, depth, base.effective_height)
    return VoxelAero(*jnp.broadcast_arrays(
        leaves, ground, water, ustar, depth, jnp.where(crown, uh, wind0), crown, active & ~local, active,
    ))


def _forced_conductance_ve(local_wind, scale, faces, branch, canopy_wind, s):
    """Compute the per-material forced conductance before the resistance conversion."""
    speed = jnp.maximum(jnp.maximum(local_wind, s["param.aero.wind_min"]), s["param.aero.forced_convection_wind_min"])
    adjusted = jnp.maximum(canopy_wind, s["param.aero.forced_canopy_wind_reference_factor"] * speed)
    plane = s["param.aero.forced_convection_a"] + s["param.aero.forced_convection_b"] * adjusted
    woody = jnp.maximum(scale, s["param.aero.branch_convection_scale_min"]) * (
        s["param.aero.branch_convection_a"] + s["param.aero.branch_convection_b"] * speed)
    return jnp.maximum(s["param.aero.forced_conductance_min"], jnp.where(branch, woody, plane)) * faces


def voxel_object_resistance(aero: VoxelAero, local_wind, rho, *, branch=False, scale=1.0,
                             variant="ve", settings=None):
    """Solid's resistance before external urban, wall, or immersed-hull overrides."""
    s = resolve(variant, settings, ("ve",), "voxel_object_resistance")
    conductance = _forced_conductance_ve(local_wind, scale, 1.0, branch, aero.canopy_wind, s)
    forced = _valid_resistance(rho * s["const.cp_air"] / conductance, s)
    return jnp.where(aero.uses_canopy, forced, aero.water_resistance)
