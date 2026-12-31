"""STREAM receiver-surface shortwave for a plane, statistical cone or ridge."""
from typing import NamedTuple

import jax.numpy as jnp

from streamjax.core.settings import resolve
from streamjax.forcing.shortwave_split import shortwave_split


class SurfaceShortwave(NamedTuple):
    """Horizontal and receiver irradiances in W/m². For a flat receiver the native tilt-specific
    diffuse fractions are zero.
    """
    horizontal: jnp.ndarray
    horizontal_diffuse_fraction: jnp.ndarray
    limited: jnp.ndarray
    tilted: jnp.ndarray
    global_shortwave: jnp.ndarray
    diffuse_share: jnp.ndarray
    cosine_incidence: jnp.ndarray


def slope_shortwave(horizontal, solar_zenith, solar_azimuth, day_of_year=0, *, configured=None, enforce_limit=None,
                    slope=0.0, aspect=0.0, cone_slope=0.0, cone_density=0.0,
                    ridge_slope=0.0, ridge_strike=0.0, ridge_density=0.0, ridge_end_fraction=0.0,
                    variant="st", settings=None):
    """Project interpolated horizontal forcing on a receiver surface.

    Angle inputs are degrees, azimuth and strikes clockwise from north. The
    engine gives a positive cone density priority over ridge density, followed
    by the plane. Densities are already validated footprint fractions.
    """
    s = resolve(variant, settings, ("st",), "slope_shortwave")
    return _slope_shortwave_st(horizontal, solar_zenith, solar_azimuth, day_of_year, configured, enforce_limit,
                               slope, aspect, cone_slope, cone_density, ridge_slope, ridge_strike, ridge_density,
                               ridge_end_fraction, s)


# 区分水平与倾斜接收面，整理直散分量及其限制标记。
def _slope_shortwave_st(horizontal, zenith, azimuth, day, configured, enforce_limit, slope, aspect, cone_slope,
                        cone_density, ridge_slope, ridge_strike, ridge_density, ridge_end_fraction, s):
    z, az = jnp.deg2rad(zenith), jnp.deg2rad(azimuth)
    mu = jnp.cos(z)
    sun_up = mu > 0.0
    horizontal = jnp.where(sun_up, jnp.maximum(0.0, horizontal), 0.0)
    slope, aspect = jnp.deg2rad(slope), jnp.deg2rad(aspect)
    cone, ridge = cone_density > 0.0, ridge_density > 0.0
    tilted = cone | ridge | (slope > s["limit.slope_tilt_min_rad"])
    split = shortwave_split(horizontal, zenith, day, configured=configured, enforce_limit=enforce_limit, settings=s)
    fd = split.diffuse

    sin_z_sq = 1.0 - mu * mu
    has_sin = sin_z_sq > 0.0
    sin_z = jnp.where(has_sin, jnp.sqrt(jnp.where(has_sin, sin_z_sq, 1.0)), 0.0)
    flat_cos = jnp.maximum(0.0, mu)
    plane = _beam_cosine(slope, az - aspect, mu, sin_z)
    plane_sky = _sky_view(slope)
    cone_mean, cone_sky = _cone(jnp.deg2rad(cone_slope), cone_density, mu, sin_z, s)
    ridge_mean, ridge_sky = _ridge(jnp.deg2rad(ridge_slope), jnp.deg2rad(ridge_strike) - az,
                                   ridge_density, ridge_end_fraction, mu, sin_z, s)
    mean_cos = jnp.where(cone, cone_mean, jnp.where(ridge, ridge_mean, plane))
    sky = jnp.where(cone, cone_sky, jnp.where(ridge, ridge_sky, plane_sky))

    direct = horizontal * (1.0 - fd) * mean_cos / jnp.where(sun_up, mu, 1.0)
    diffuse = horizontal * fd * sky
    total = direct + diffuse
    max_flux = s["param.terrain.max_surface_shortwave"]
    capped = total > max_flux
    scale = jnp.where(capped, max_flux / jnp.where(capped, total, 1.0), 1.0)
    direct = direct * scale
    diffuse = diffuse * scale
    total = direct + diffuse
    has_shortwave = total > 0.0
    share = jnp.where(has_shortwave, diffuse / jnp.where(has_shortwave, total, 1.0), 1.0)
    cosine = jnp.where(direct > 0.0, jnp.clip(mean_cos, 0.0, 1.0), 0.0)
    limited = tilted & (fd > split.requested + s["limit.terrain_diffuse_limit_tolerance"])
    return SurfaceShortwave(*jnp.broadcast_arrays(
        horizontal, jnp.where(tilted, fd, 0.0), limited, tilted, jnp.where(tilted, total, horizontal),
        jnp.where(tilted, share, 0.0), jnp.where(tilted, cosine, flat_cos),
    ))


# 将太阳方向投影到坡面法线，背光面取零。
def _beam_cosine(slope, relative_azimuth, mu, sin_z):
    return jnp.maximum(0.0, jnp.cos(slope) * mu + jnp.sin(slope) * sin_z * jnp.cos(relative_azimuth))


# 用坡度半角关系计算各向同性天空可见比例。
def _sky_view(slope):
    return 0.5 * (1.0 + jnp.cos(slope))


def _cone(slope, coverage, mu, sin_z, s):
    """Average the positive beam cosine over all cone azimuths and mix with the uncovered
    horizontal fraction.
    """
    a = jnp.cos(slope) * mu
    b = jnp.sin(slope) * sin_z
    has_amplitude = b > s["limit.terrain_cone_amplitude_min"]
    ratio = -a / jnp.where(has_amplitude, b, 1.0)
    partial = has_amplitude & (ratio > -1.0) & (ratio < 1.0)
    phi = jnp.arccos(jnp.where(partial, ratio, 0.0))
    integral = (a * phi + b * jnp.sin(phi)) / jnp.pi
    lit = jnp.where(ratio <= -1.0, a, jnp.where(partial, integral, 0.0))
    average = jnp.where(has_amplitude, lit, jnp.maximum(0.0, a))
    return coverage * average + (1.0 - coverage) * mu, coverage * _sky_view(slope) + (1.0 - coverage)


def _ridge(slope, relative_strike, coverage, ends, mu, sin_z, s):
    """Average the two ridge flanks and end faces, then mix with the uncovered horizontal
    fraction.
    """
    e = jnp.clip(ends, 0.0, s["param.terrain.ridge_end_fraction_max"])
    plus = _beam_cosine(slope, relative_strike + jnp.pi / 2.0, mu, sin_z)
    minus = _beam_cosine(slope, relative_strike - jnp.pi / 2.0, mu, sin_z)
    first_end = jnp.maximum(0.0, sin_z * jnp.cos(relative_strike))
    second_end = jnp.maximum(0.0, sin_z * jnp.cos(relative_strike + jnp.pi))
    average = 0.5 * ((1.0 - e) * (plus + minus) + e * (first_end + second_end))
    sky = (1.0 - e) * _sky_view(slope) + e * 0.5
    return coverage * average + (1.0 - coverage) * mu, coverage * sky + (1.0 - coverage)
