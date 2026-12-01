"""STREAM local thermal directions and projected-area shares."""
from typing import NamedTuple

import jax.numpy as jnp

from streamjax.core.settings import resolve


class TerrainViews(NamedTuple):
    """Local directional angles, projections and masks on the final subview axis."""
    sun_zenith_deg: jnp.ndarray
    view_zenith_deg: jnp.ndarray
    relative_azimuth_deg: jnp.ndarray
    projection: jnp.ndarray
    visible: jnp.ndarray
    clamp_low: jnp.ndarray


def terrain_view(sun_zenith_deg, sun_azimuth_deg, view_zenith_deg, view_azimuth_deg, *, mode="flat",
                 slope=None, aspect=None, coverage=None, end_fraction=0.0, variant="st", settings=None):
    """Return plane-local thermal directions and weights on the last, subview axis.

    Zeniths are measured from the vertical, and azimuths are clockwise from
    north, all in degrees. On a single/facet plane, aspect
    is the downslope direction; for a ridge it is the strike. Composite
    coverage and the end fraction are dimensionless. Visibility uses only the
    local facet normal and the view direction. Hidden facets have zero
    projection; a visited zero-projection facet still participates in native
    missing-component checks. The visibility threshold, angle singularities,
    azimuth wrapping, and projection clamps are piecewise branch boundaries.
    """
    s = resolve(variant, settings, ("st",), "terrain_view")
    sun, saa, view, vaa = jnp.broadcast_arrays(sun_zenith_deg, sun_azimuth_deg, view_zenith_deg, view_azimuth_deg)
    flat = _flat_view(sun, saa, view, vaa, s)
    if mode in ("none", "flat"):
        return flat
    if mode in ("single", "facet"):
        if slope is None or aspect is None:
            return flat
        local_sun, local_view, relative, cosine = _tilted_angles(sun, saa, view, vaa, slope, aspect, s)
        return _single(local_sun, local_view, relative, cosine > 0)
    if mode not in ("hill", "ridge"):
        raise ValueError(f"unsupported STREAM thermal terrain mode: {mode!r}")
    if slope is None:
        return flat
    if coverage is None or (mode == "ridge" and aspect is None):
        raise ValueError("thermal terrain requires coverage and a ridge strike for ridge mode")
    return _composite(sun, saa, view, vaa, mode, slope, aspect, coverage, end_fraction, s)


def _single(sun, view, relative, visible):
    """Represent a single plane with a length-one subview axis."""
    return TerrainViews(*(value[..., None] for value in (sun, view, relative, visible.astype(view.dtype),
                                                         visible, jnp.zeros_like(visible))))


def _flat_view(sun, saa, view, vaa, s):
    """Apply the native flat-view zenith limit and signed relative azimuth."""
    local_view = jnp.minimum(view, s["param.terrain.thermal_flat_view_max_deg"])
    relative = jnp.fmod(vaa - saa, 4 * s["param.geometry.horizon_deg"])
    return _single(sun, local_view, relative, jnp.ones_like(sun, dtype=bool))


def _cosine(zenith, azimuth, slope, aspect):
    """Return the dot product of two directions supplied in degrees."""
    zenith, azimuth, slope, aspect = map(jnp.deg2rad, (zenith, azimuth, slope, aspect))
    return jnp.cos(slope) * jnp.cos(zenith) + jnp.sin(slope) * jnp.sin(zenith) * jnp.cos(azimuth - aspect)


def _acosd(cosine):
    """Convert finite direction cosines to degrees with saturated endpoint values."""
    interior = (cosine > -1.0) & (cosine < 1.0)
    angle = jnp.rad2deg(jnp.arccos(jnp.where(interior, cosine, 0.0)))
    limit = jnp.where(cosine >= 1.0, 0.0, jnp.rad2deg(jnp.pi))
    return jnp.where(jnp.isfinite(cosine), jnp.where(interior, angle, limit), jnp.nan)


def _tilted_angles(sun, saa, view, vaa, slope, aspect, s):
    """Rotate to plane-local zeniths and derive the local relative azimuth."""
    cos_sun = _cosine(sun, saa, slope, aspect)
    cos_view = _cosine(view, vaa, slope, aspect)
    local_sun, local_view = _acosd(cos_sun), _acosd(cos_view)
    sun_rad, view_rad = map(jnp.deg2rad, (local_sun, local_view))
    denominator = jnp.sin(sun_rad) * jnp.sin(view_rad)
    valid = jnp.abs(denominator) > s["param.terrain.thermal_relative_sine_product_min"]
    horizontal = jnp.fmod(vaa - saa, 4 * s["param.geometry.horizon_deg"])
    dot = _cosine(sun, saa, view, vaa)
    cosine = (dot - jnp.cos(sun_rad) * jnp.cos(view_rad)) / jnp.where(valid, denominator, 1.0)
    relative = jnp.where(valid, _acosd(cosine), horizontal)
    return local_sun, local_view, relative, cos_view


def _composite(sun, saa, view, vaa, mode, slope, aspect, coverage, end, s):
    """Build visible hill or ridge facets and append the flat background."""
    if mode == "hill":
        sun, saa, view, vaa, slope, coverage = jnp.broadcast_arrays(sun, saa, view, vaa, slope, coverage)
    else:
        sun, saa, view, vaa, slope, coverage, aspect, end = jnp.broadcast_arrays(
            sun, saa, view, vaa, slope, coverage, aspect, end)
    horizon = s["param.geometry.horizon_deg"]
    coverage = jnp.clip(coverage, 0.0, 1.0)[..., None]
    slope = slope[..., None]
    if mode == "hill":
        count = s["param.terrain.thermal_hill_facets"]
        facet_aspect = jnp.arange(count) * (4 * horizon / count)
        facet_slope = slope
        fraction = 1 / count
    else:
        end = jnp.clip(end, 0.0, s["param.terrain.ridge_end_fraction_max"])
        facet_aspect = aspect[..., None] + jnp.asarray([horizon, -horizon, 0.0, 2 * horizon])
        facet_slope = jnp.where(jnp.arange(4) < 2, slope, horizon)
        fraction = jnp.stack((1 - end, 1 - end, end, end), axis=-1) * 0.5
    local_sun, local_view, relative, cosine = _tilted_angles(
        sun[..., None], saa[..., None], view[..., None], vaa[..., None], facet_slope, facet_aspect, s)
    visible = cosine > 0.0
    projection = jnp.where(visible, coverage * fraction * cosine, 0.0)
    flat = _flat_view(sun, saa, view, vaa, s)
    background = (1 - coverage) * jnp.cos(jnp.deg2rad(flat.view_zenith_deg))

    def with_background(facet, plane):
        """Append one flat background subview after the terrain facets."""
        return jnp.concatenate((facet, plane), axis=-1)

    return TerrainViews(with_background(local_sun, flat.sun_zenith_deg), with_background(local_view, flat.view_zenith_deg),
                        with_background(relative, flat.relative_azimuth_deg), with_background(projection, background),
                        with_background(visible, flat.visible), jnp.ones_like(with_background(visible, flat.visible)))
