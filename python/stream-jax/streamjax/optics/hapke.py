"""Native-style Hapke angular emissivity and background optics."""
from functools import lru_cache
from typing import NamedTuple

import jax.numpy as jnp
from jax import lax
import numpy as np

from streamjax.core.settings import resolve
from streamjax.optics.soil import _soil_wet_weight


class HapkeTable(NamedTuple):
    """Compact STREAM angular lookup, stored by its dry and wet albedos."""
    roughness: jnp.ndarray
    dry_albedo: jnp.ndarray
    wet_albedo: jnp.ndarray


def _hapke_shape(mu, roughness, albedo, xp=jnp):
    """Compute directional emissivity shape from cosine, roughness and albedo."""
    base = xp.sqrt(1 - albedo)
    term = 2 * mu / roughness
    return base * (1 + term) / (1 + term * base)


def build_hapke_table(dry_emissivity, *, roughness=None, wet_emissivity=None, settings=None):
    """Solve both STREAM hemispherical anchors once for repeated angular lookups."""
    s = resolve("st", settings, ("st",), "build_hapke_table")
    if roughness is None:
        roughness = s["param.hapke.roughness"]
    minimum = s["param.hapke.hemispherical_min"]
    dry = jnp.clip(dry_emissivity, minimum, 1.0)
    gain, limit = s["param.soil_tir.emissivity_gain"], s["param.soil_tir.emissivity_max"]
    wet_default = jnp.minimum(dry + gain, limit)
    wet = wet_default if wet_emissivity is None else jnp.asarray(wet_emissivity)
    wet = jnp.where(jnp.isfinite(wet) & (wet >= 0.0), wet, wet_default)
    wet = jnp.maximum(dry, jnp.clip(wet, minimum, 1.0))
    k, dry, wet = jnp.broadcast_arrays(jnp.maximum(roughness, s["param.hapke.roughness_min"]), dry, wet)
    albedo = _albedo_st(k[..., None], jnp.stack((dry, wet), axis=-1), s)
    return HapkeTable(k, albedo[..., 0], albedo[..., 1])


def _albedo_st(roughness, target, s):
    """Solve the hemispherical target and attach its interior implicit derivative."""
    bands = s["param.hapke.hemispherical_bands"]
    maximum = s["param.hapke.albedo_max"]
    mu = (jnp.arange(bands) + 0.5) / bands
    weight = 2 * mu / bands
    minimum_mu = jnp.cos(jnp.deg2rad(s["param.hapke.calculation_zenith_max"]))
    mu = jnp.maximum(mu, minimum_mu)

    def average(k, w):
        """Integrate directional emissivity over the upper hemisphere."""
        return jnp.clip(jnp.sum(weight * _hapke_shape(mu, k[..., None], w[..., None]), axis=-1), 0.0, 1.0)

    def bisect(_, bracket):
        """Narrow the albedo bracket using the monotone hemispherical response."""
        low, high = bracket
        mid = (low + high) / 2
        below = average(roughness, mid) > target
        return jnp.where(below, mid, low), jnp.where(below, high, mid)

    low, high = lax.fori_loop(0, s["param.hapke.root_iterations"], bisect,
                             (jnp.zeros_like(target), jnp.full_like(target, maximum)))
    upper_target = average(roughness, jnp.zeros_like(target))
    lower_target = average(roughness, jnp.full_like(target, maximum))
    w = lax.stop_gradient(jnp.where(target < upper_target, (low + high) / 2, 0.0))

    # The bisection choices are discrete. Differentiate the solved hemispherical equation.
    base = jnp.sqrt(1 - w[..., None])
    term = 2 * mu / roughness[..., None]
    slope = -jnp.sum(weight * (1 + term) / (2 * base * (1 + term * base)**2), axis=-1)
    correction = (target - average(roughness, w)) / lax.stop_gradient(slope)
    tangent = jnp.where((target > lower_target) & (target < upper_target), correction, 0.0)
    return w + (tangent - lax.stop_gradient(tangent))


def hapke_at(table, view_zenith_deg, moisture=0.0, *, settings=None):
    """Interpolate directional STREAM emissivity for degrees and fractional moisture.

    The angle derivative follows the active table cell. The moisture
    derivative follows the dry or wet branch at the configured threshold.
    """
    s = resolve("st", settings, ("st",), "hapke_at")
    maximum = s["param.hapke.table_zenith_max"]
    n = s["param.hapke.angle_steps"]
    angle = jnp.where(jnp.isfinite(view_zenith_deg), view_zenith_deg, 0.0)
    position = jnp.clip(angle, 0.0, maximum) / maximum * n
    lower = jnp.minimum(jnp.floor(position), n - 1)
    fraction = position - lower
    first = maximum * lower / n
    last = maximum * (lower + 1) / n
    ceiling = s["param.hapke.calculation_zenith_max"]
    mu0, mu1 = (jnp.cos(jnp.deg2rad(jnp.minimum(angle, ceiling))) for angle in (first, last))

    def lookup(albedo):
        """Interpolate one dry or wet anchor over the active angular cell."""
        lower_value = jnp.clip(_hapke_shape(mu0, table.roughness, albedo), 0.0, 1.0)
        upper_value = jnp.clip(_hapke_shape(mu1, table.roughness, albedo), 0.0, 1.0)
        return (1 - fraction) * lower_value + fraction * upper_value

    dry, wet = lookup(table.dry_albedo), lookup(table.wet_albedo)
    moisture = jnp.clip(jnp.where(jnp.isfinite(moisture), moisture, 0.0), 0.0, 1.0)
    weight = _soil_wet_weight(moisture, s["param.soil_tir.dry_threshold"], s["param.soil_tir.moisture_scale"])
    return jnp.where(weight > 0.0, (1 - weight) * dry + weight * wet, dry)


def hapke(view_zenith_deg, dry_emissivity, *, roughness=None, moisture=0.0, wet_emissivity=None,
          strength=1.0, variant="st", settings=None):
    """Directional thermal emissivity for a local observation angle in degrees."""
    s = resolve(variant, settings, ("st", "fe"), "hapke")
    if variant == "fe":
        if roughness is not None or wet_emissivity is not None:
            raise ValueError("FacetEB Hapke uses its thermal roughness setting and a single emissivity")
        return _thermal_hapke_fe(dry_emissivity, jnp.cos(jnp.deg2rad(view_zenith_deg)), strength, _fe_params(s))
    table = build_hapke_table(dry_emissivity, roughness=roughness, wet_emissivity=wet_emissivity, settings=s)
    return hapke_at(table, view_zenith_deg, moisture, settings=s)


class _FacetHapkeParams(NamedTuple):
    """Hashable FacetEB quadrature and lookup settings kept on the host."""
    thermal_roughness: float
    albedo_min: float
    albedo_max: float
    cosine_min: float
    normalizer_min: float
    base_count: int
    cosine_count: int
    azimuth_count: int
    quadrature_nodes: int
    solar_base_max: float
    opposition_amplitude: float
    opposition_width: float
    cosine_sum_min: float
    gamma_squared_min: float


def _fe_params(s):
    """Select the settings that determine the FacetEB lookup tables."""
    return _FacetHapkeParams(*(s[f"param.hapke.{field}"] for field in _FacetHapkeParams._fields))


@lru_cache(maxsize=4)
def _unit_quadrature(count):
    """Map Gauss–Legendre nodes and weights to the unit interval."""
    nodes, weights = np.polynomial.legendre.leggauss(count)
    return (1 + nodes) / 2, weights / 2


@lru_cache(maxsize=4)
def _thermal_table_fe(p):
    """Precompute the hemispherical thermal normalizer over base emissivity."""
    base = np.linspace(0, 1, p.base_count, dtype=np.float32)
    mu, weight = _unit_quadrature(p.quadrature_nodes)
    albedo = np.clip(1 - base[:, None]**2, p.albedo_min, p.albedo_max)
    shape = _hapke_shape(mu.astype(np.float32), p.thermal_roughness, albedo, np)
    return np.sum(2 * mu * weight * shape, axis=-1).astype(np.float32)


def _lookup_coordinates(unit, count):
    """Return a lower cell index and fraction with bounded endpoints."""
    position = jnp.clip(unit, 0.0, 1.0) * (count - 1)
    lower = jnp.minimum(jnp.floor(position).astype(int), count - 2)
    return lower, position - lower


def _lookup_fe(table, unit):
    """Interpolate the first axis of a fixed FacetEB lookup table."""
    i, fraction = _lookup_coordinates(unit, table.shape[0])
    table = jnp.asarray(table)
    return (1 - fraction) * table[i] + fraction * table[i + 1]


def _thermal_hapke_fe(emissivity, cosine, strength, p):
    """Normalize directional emissivity and blend by the prescribed strength."""
    base = jnp.clip(emissivity, 0.0, 1.0)
    albedo = jnp.clip(1 - base**2, p.albedo_min, p.albedo_max)
    shape = _hapke_shape(jnp.clip(cosine, p.cosine_min, 1.0), p.thermal_roughness, albedo)
    mean = _lookup_fe(_thermal_table_fe(p), base)
    directional = jnp.clip(base * shape / jnp.maximum(mean, p.normalizer_min), 0.0, 1.0)
    return base + jnp.clip(strength, 0.0, 1.0) * (directional - base)


@lru_cache(maxsize=4)
def _solar_tables_fe(p):
    """Precompute directional and bihemispherical shortwave normalizers."""
    base = np.float32(p.solar_base_max) * np.arange(p.base_count, dtype=np.float32) / (p.base_count - 1)
    mu, weight = _unit_quadrature(p.quadrature_nodes)
    incident = np.concatenate((np.linspace(0.0, 1.0, p.cosine_count), mu))
    mu0 = np.clip(incident[:, None, None], p.cosine_min, 1.0)
    outgoing = mu[None, :, None]
    azimuth = np.pi * (np.arange(p.azimuth_count) + 0.5) / p.azimuth_count
    cos_phase = mu0 * outgoing + np.sqrt(1 - mu0**2) * np.sqrt(1 - outgoing**2) * np.cos(azimuth)
    phase = np.arccos(np.clip(cos_phase, -1.0, 1.0)).astype(np.float32)
    mu0, outgoing = mu0.astype(np.float32), np.maximum(outgoing, p.cosine_min).astype(np.float32)
    albedo = np.clip(4 * base / (1 + base)**2, p.albedo_min, p.albedo_max)[:, None, None, None]
    gamma = np.sqrt(np.maximum(1 - albedo, p.gamma_squared_min))

    def h(direction):
        """Evaluate the Hapke multiple-scattering factor for one direction cosine."""
        return (1 + 2 * direction) / (1 + 2 * direction * gamma)

    pi = np.float32(np.pi)
    opposition = p.opposition_amplitude / (1 + np.tan(phase / 2) / p.opposition_width)
    shape = albedo / (4 * pi) * mu0 / np.maximum(mu0 + outgoing, p.cosine_sum_min)
    factor = shape * (opposition + h(mu0) * h(outgoing))
    reference = albedo / (8 * pi) * h(1.0)**2
    brf = np.clip(base[:, None, None, None] * factor / mu0 / np.maximum(reference, p.normalizer_min), 0.0, 1.0)
    hemispherical = np.sum(2 * mu * weight * np.mean(brf, axis=-1, dtype=np.float64), axis=-1)
    directional = hemispherical[:, :p.cosine_count]
    bihemispherical = np.sum(2 * mu * weight * hemispherical[:, p.cosine_count:], axis=-1)
    return directional.astype(np.float32), bihemispherical.astype(np.float32)


def hapke_energy_reflectance(reflectance, cosine_incidence, direct, diffuse, strength, *, variant="fe", settings=None):
    """FacetEB's conserving albedo for the background energy-balance solve."""
    s = resolve(variant, settings, ("fe",), "hapke_energy_reflectance")
    p = _fe_params(s)
    if isinstance(strength, (float, int)) and strength <= 0:
        return jnp.clip(reflectance, 0.0, p.solar_base_max)
    return _hapke_energy_fe(reflectance, cosine_incidence, direct, diffuse, strength, p)


def _hapke_energy_fe(reflectance, cosine, direct, diffuse, strength, p):
    """Weight the beam and hemispherical albedos by incident irradiance."""
    base = jnp.clip(reflectance, 0.0, p.solar_base_max)
    directional, hemispherical = _solar_tables_fe(p)
    directional = jnp.asarray(directional)
    i, fx = _lookup_coordinates(base / p.solar_base_max, p.base_count)
    j, fy = _lookup_coordinates(cosine, p.cosine_count)
    lo = (1 - fy) * directional[i, j] + fy * directional[i, j + 1]
    hi = (1 - fy) * directional[i + 1, j] + fy * directional[i + 1, j + 1]
    beam = base * ((1 - fx) * lo + fx * hi) / jnp.maximum(_lookup_fe(hemispherical, base / p.solar_base_max),
                                                          p.normalizer_min)
    direct, diffuse = jnp.maximum(direct, 0.0), jnp.maximum(diffuse, 0.0)
    total = direct + diffuse
    mean = jnp.where(total > 0.0, (direct * beam + diffuse * base) / jnp.where(total > 0.0, total, 1.0), base)
    return base + jnp.clip(strength, 0.0, 1.0) * (jnp.clip(mean, 0.0, p.solar_base_max) - base)
