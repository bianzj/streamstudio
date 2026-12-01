"""STREAM bidirectional reflectance and hom3 directional scattered light."""
from typing import NamedTuple

import jax.numpy as jnp

from streamjax.core.settings import resolve
from streamjax.geometry.exchange import exchange, split_beam
from streamjax.geometry.single_scatter import single_scatter
from streamjax.geometry.view_fractions import view_fractions
from streamjax.radiation.hom3 import _scattering_matrix, _solve_states


class OpticalMultiple(NamedTuple):
    """Directional BRF contributions by source (beam or sky) and receiver (canopy or soil)."""
    beam_canopy: jnp.ndarray
    beam_soil: jnp.ndarray
    sky_canopy: jnp.ndarray
    sky_soil: jnp.ndarray


def optical_multiple_scatter(lai, sun_zenith, view_zenith, leaf_reflectance, leaf_transmittance, soil_reflectance, *,
                             variant="st", settings=None):
    """Return directional beam orders ≥2 and all orders under hemispheric sky illumination.

    Both zenith angles are in degrees in the local plane coordinates.
    """
    s = resolve(variant, settings, ("st",), "optical_multiple_scatter")
    return _optical_multiple_st(lai, sun_zenith, view_zenith, leaf_reflectance, leaf_transmittance, soil_reflectance, s)


def _optical_multiple_st(lai, sun_zenith, view_zenith, rho, tau, soil, s):
    """Solve the two illumination cases with one exchange matrix."""
    nodes = exchange(lai, settings=s)
    active = jnp.asarray(lai) > 0.0
    rho = jnp.where(active, rho, 0.0)
    tau = jnp.where(active, tau, 0.0)
    soil = jnp.where(active, soil, 0.0)
    back, forward = (2.0 * rho + tau) / 3.0, (rho + 2.0 * tau) / 3.0
    scatter = _scattering_matrix(soil, back, forward)
    source = scatter[..., 1::2]
    sun = split_beam(nodes, sun_zenith, settings=s)
    view = split_beam(nodes, view_zenith, settings=s)
    sky = nodes.escape * nodes.capacity
    total = sky.sum(axis=-1, keepdims=True)
    normalized_sky = sky / jnp.where(total > 0.0, total, 1.0)
    rhs = jnp.einsum("...sn,...nk->...sk", source, jnp.stack(jnp.broadcast_arrays(sun, normalized_sky), axis=-1))
    radiance = _solve_states(nodes, scatter, rhs)
    beam = radiance[..., :3, 0] - rhs[..., :3, 0]
    sky = radiance[..., :3, 1]
    seen = jnp.pi * view * nodes.radiance[..., :3]
    beam = jnp.where(active[..., None], beam * seen, 0.0)
    sky = jnp.where(active[..., None], sky * seen, 0.0)
    return OpticalMultiple(beam[..., 1:].sum(axis=-1), beam[..., 0], sky[..., 1:].sum(axis=-1), sky[..., 0])


def optical(lai, sun_zenith, sun_azimuth, view_zenith, view_azimuth, leaf_reflectance, leaf_transmittance, soil_reflectance,
            diffuse_fraction, *, hotspot=None, sunlit=True, variant="st", settings=None):
    """Return top-of-canopy BRF for the supplied local solar and view directions in degrees."""
    s = resolve(variant, settings, ("st",), "optical")
    if hotspot is None:
        hotspot = s["param.class_defaults.hotspot"]
    return _optical_st(lai, sun_zenith, sun_azimuth, view_zenith, view_azimuth, leaf_reflectance, leaf_transmittance,
                       soil_reflectance, diffuse_fraction, hotspot, sunlit, s)


def _optical_st(lai, sun_zenith, sun_azimuth, view_zenith, view_azimuth, rho, tau, soil, diffuse, hotspot, sunlit, s):
    """Combine first-order beam scattering with diffuse and multiple-scattered light."""
    direct = jnp.where(sunlit, 1.0 - diffuse, 0.0)
    relative = jnp.abs(jnp.fmod(view_azimuth - sun_azimuth + 540.0, 360.0) - 180.0)
    fractions = view_fractions(lai, sun_zenith, view_zenith, relative, hotspot=hotspot, settings=s)
    limit = s["param.geometry.optical_scatter_zenith_max"]
    first = single_scatter(jnp.minimum(sun_zenith, limit), jnp.minimum(view_zenith, limit), relative, settings=s)
    first_leaf = (first.sob * rho + first.sof * tau) / jnp.maximum(first.ko, s["param.geometry.optical_scatter_ko_min"])
    single = direct * (first_leaf * fractions.leaf_sunlit + soil * fractions.soil_sunlit)
    multiple = _optical_multiple_st(lai, sun_zenith, view_zenith, rho, tau, soil, s)
    beam_active = (direct > 0.0) & (sun_zenith < s["param.geometry.horizon_deg"])
    beam = jnp.where(beam_active, direct * (multiple.beam_canopy + multiple.beam_soil), 0.0)
    sky = jnp.where(diffuse > 0.0, diffuse * (multiple.sky_canopy + multiple.sky_soil), 0.0)
    bare = (direct + diffuse) * soil
    return jnp.where(lai > s["param.geometry.optical_min_lai"], single + beam + sky, bare)
