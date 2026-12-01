"""STREAM's directional monochromatic thermal observation of single or composite terrain."""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from streamjax.core.settings import resolve
from streamjax.geometry.exchange import _exchange_st, _split_beam_st
from streamjax.geometry.leaf_angle import _beam_zenith_rad
from streamjax.geometry.view_fractions import _view_fractions_st
from streamjax.obs.planck import _inverse_planck_st, _planck_st
from streamjax.obs.reflected_sky import _reflected_sky_st
from streamjax.optics.hapke import hapke_at
from streamjax.radiation.hom3 import _scattering_matrix, _solve_states


class ThermalObservation(NamedTuple):
    """Brightness and effective surface temperature in K, with a pixel-level mask."""
    brightness_temperature: jnp.ndarray
    surface_temperature: jnp.ndarray
    valid: jnp.ndarray


def multiple_scatter(lai, leaf_emissivity, soil_emissivity, view_zenith_deg, sun_zenith_deg, *,
                     variant="st", settings=None):
    """Return four dimensionless directional emissivity increments from hom3."""
    s = resolve(variant, settings, ("st",), "multiple_scatter")
    return _multiple_scatter_st(_exchange_st(lai, s), leaf_emissivity, soil_emissivity,
                                view_zenith_deg, sun_zenith_deg, s)


def _multiple_scatter_st(nodes, leaf_emissivity, soil_emissivity, view_zenith_deg, sun_zenith_deg, s):
    """Send four thermal component sources through the directional hom3 exchange."""
    leaf_capacity = nodes.capacity[..., 1]
    view = _split_beam_st(leaf_capacity, view_zenith_deg, s)
    sun = _split_beam_st(leaf_capacity, sun_zenith_deg, s)
    projection = s["param.class_defaults.leaf_projection"]
    cosine = jnp.maximum(jnp.cos(_beam_zenith_rad(sun_zenith_deg, s)), s["param.geometry.cosine_min"])
    leaf_area = nodes.capacity[..., 1:] / (4 * projection)
    illuminated = (projection / cosine)[..., None] * leaf_area
    sunlit = jnp.where(leaf_area > 0, sun[..., 1:] / jnp.where(leaf_area > 0, illuminated, 1.0), 0.0)
    sunlit = jnp.clip(sunlit, 0.0, 1.0)
    leaf_emissivity, soil_emissivity, soil_sunlit = jnp.broadcast_arrays(leaf_emissivity, soil_emissivity, sun[..., 0])
    soil = soil_emissivity[..., None] * jnp.stack((soil_sunlit, 1 - soil_sunlit), axis=-1)
    leaves = leaf_emissivity[..., None, None] * jnp.stack((sunlit, 1 - sunlit), axis=-1)
    soil_sources = jnp.concatenate((soil, jnp.zeros_like(soil)), axis=-1)
    leaf_sources = jnp.concatenate((jnp.zeros_like(leaves), leaves), axis=-1)
    sources = jnp.concatenate((soil_sources[..., None, :], leaf_sources), axis=-2)
    power = jnp.pi * nodes.capacity[..., :, None] * sources
    leaf_power = 0.5 * power[..., 1:, :]
    emitted = jnp.concatenate((power[..., :1, :], leaf_power, leaf_power), axis=-2)

    leaf_reflectance = 1 - leaf_emissivity
    scatter = _scattering_matrix(1 - soil_emissivity, 2 * leaf_reflectance / 3, leaf_reflectance / 3)
    outgoing = _solve_states(nodes, scatter, emitted)
    seen = view * nodes.radiance[..., :3]
    return jnp.sum(seen[..., :, None] * (outgoing - emitted)[..., :3, :], axis=-2)


def thermal(temperatures, lai, sun_zenith_deg, view_zenith_deg, relative_azimuth_deg, leaf_emissivity, soil_emissivity,
            wavelengths_nm, *, soil_reference_emissivity=None, hotspot=None, sky_longwave=0.0, views=None, hapke=False,
            hapke_table=None, soil_moisture=0.0, variant="st", settings=None):
    """Return canopy-top BT, emission-normalised LST [K], and a pixel-valid mask.

    Components are sunlit soil, shaded soil, sunlit leaf, shaded leaf.
    Zeniths and relative azimuth are plane-local degrees. Directional soil
    emissivity is resolved by the caller. Pass the class soil emissivity
    for retrieval normalisation, or omit it for directional normalisation.
    Temperature components and wavelengths occupy their respective last axes.
    With ``views`` from ``terrain_view``, the three angle arguments may be None.
    Soil emissivity then broadcasts to the subview axis. Set hapke=True for
    directional Hapke values, which the native composite path clips.
    Alternatively, pass soil_emissivity=None and supply hapke_table and
    soil_moisture to evaluate the physical emissivity at each local view angle.
    """
    s = resolve(variant, settings, ("st",), "thermal")
    if hotspot is None:
        hotspot = s["param.class_defaults.hotspot"]
    if hapke_table is not None:
        if soil_emissivity is not None:
            raise ValueError("supply either soil_emissivity or hapke_table")
        if views is None:
            soil_emissivity = hapke_at(hapke_table, view_zenith_deg, soil_moisture, settings=s)
        else:
            directions = jnp.where(views.visible, views.view_zenith_deg, 0.0)
            soil_emissivity = hapke_at(jax.tree.map(_subview, hapke_table), directions,
                                      _subview(soil_moisture), settings=s)
        hapke = True
    elif soil_emissivity is None:
        raise ValueError("thermal requires soil_emissivity or a Hapke table")
    temperatures = jnp.asarray(temperatures)
    wavelengths = jnp.atleast_1d(jnp.asarray(wavelengths_nm))
    if views is not None:
        return _thermal_views_st(temperatures, lai, leaf_emissivity, soil_emissivity, wavelengths,
                                 soil_reference_emissivity, hotspot, sky_longwave, views, hapke, s)
    emitted, effective, reflected, missing = _thermal_terms_st(
        temperatures, lai, sun_zenith_deg, view_zenith_deg, relative_azimuth_deg, leaf_emissivity,
        soil_emissivity, wavelengths, soil_reference_emissivity, hotspot, jnp.asarray(sky_longwave), s,
    )
    return _temperature_products(emitted, effective, reflected, wavelengths, ~missing, s)


def _thermal_weights_st(nodes, lai, sun, view, azimuth, leaf_emissivity, soil_emissivity, hotspot, s):
    """Combine direct and scattered emissivity and merge sunlit weights at night."""
    fractions = jnp.stack(_view_fractions_st(lai, sun, view, azimuth, hotspot, s), axis=-1)
    leaf, soil = jnp.broadcast_arrays(leaf_emissivity, soil_emissivity)
    direct = fractions * jnp.stack((soil, soil, leaf, leaf), axis=-1)
    scatter = _multiple_scatter_st(nodes, leaf, soil, view, sun, s)
    weights = jnp.maximum(direct + jnp.where(jnp.asarray(lai)[..., None] > 0, scatter, 0.0), 0.0)
    wss, wsh, wcs, wch = jnp.moveaxis(weights, -1, 0)
    zero = jnp.zeros_like(wss)
    dark_weights = jnp.stack((zero, wsh + wss, zero, wch + wcs), axis=-1)
    return jnp.where((jnp.asarray(sun) < s["param.geometry.horizon_deg"])[..., None], weights, dark_weights)


def _thermal_terms_st(temperatures, lai, sun, view, azimuth, leaf, soil, wavelengths, reference_soil, hotspot, sky, s):
    """Return emitted spectrum, normalization emissivity, reflected sky and missing mask."""
    nodes = _exchange_st(lai, s)
    weights = _thermal_weights_st(nodes, lai, sun, view, azimuth, leaf, soil, hotspot, s)
    reference = weights if reference_soil is None else _thermal_weights_st(
        nodes, lai, sun, view, azimuth, leaf, reference_soil, hotspot, s)
    finite = jnp.isfinite(temperatures)
    missing = jnp.any(~finite & ((weights > 0) | (reference > 0)), axis=-1)
    emit = finite & (weights > 0) & (temperatures != 0)
    safe = jnp.where(emit, temperatures, s["const.kelvin"])
    blackbody = _planck_st(safe[..., :, None], wavelengths[..., None, :], s)
    emitted = jnp.sum(jnp.where(emit[..., :, None], weights[..., :, None] * blackbody, 0.0), axis=-2)
    effective = jnp.sum(jnp.where(finite & (reference > 0), reference, 0.0), axis=-1)
    directional = jnp.sum(jnp.where(finite, weights, 0.0), axis=-1)
    reflected = _reflected_sky_st(sky[..., None], directional[..., None], wavelengths, s)
    return emitted, effective, reflected, missing


def _temperature_products(emitted, effective, reflected, wavelengths, valid, s):
    """Invert the radiances and mask every band of an invalid pixel."""
    effective = jnp.clip(effective, s["limit.surface_temperature_emissivity_min"],
                         s["limit.surface_temperature_emissivity_max"])
    brightness = _inverse_planck_st(emitted + reflected, wavelengths, s)
    surface = _inverse_planck_st(emitted / effective[..., None], wavelengths, s)
    valid = valid & jnp.all(emitted > 0, axis=-1)
    return ThermalObservation(jnp.where(valid[..., None], brightness, jnp.nan),
                              jnp.where(valid[..., None], surface, jnp.nan), valid)


def _subview(value):
    """Append a singleton subview axis to a scalar or per-pixel parameter."""
    return jnp.asarray(value)[..., None]


def _thermal_views_st(temperatures, lai, leaf, soil, wavelengths, reference_soil, hotspot, sky, views, hapke, s):
    """Average projected-area radiance across visible terrain before Planck inversion."""
    if hapke:
        soil = jnp.where(views.clamp_low, jnp.clip(soil, s["limit.emissivity_min"], s["limit.emissivity_max"]), soil)
    local_angles = tuple(jnp.where(views.visible, angle, 0.0) for angle in views[:3])
    reference = None if reference_soil is None else _subview(reference_soil)
    emitted, effective, reflected, missing = _thermal_terms_st(
        temperatures[..., None, :], _subview(lai), *local_angles, _subview(leaf), soil, wavelengths[..., None, :],
        reference, _subview(hotspot), _subview(sky), s,
    )
    projection = jnp.where(views.visible, views.projection, 0.0)
    area = jnp.sum(projection, axis=-1)
    weights = projection / jnp.where(area > 0, area, 1.0)[..., None]

    def mean_spectrum(value):
        """Reduce the subview axis while keeping the wavelength axis."""
        return jnp.sum(jnp.where(weights[..., None] > 0, value * weights[..., None], 0.0), axis=-2)

    effective = jnp.sum(jnp.where(weights > 0, effective * weights, 0.0), axis=-1)
    valid = (area > 0) & ~jnp.any(views.visible & missing, axis=-1)
    return _temperature_products(mean_spectrum(emitted), effective, mean_spectrum(reflected), wavelengths, valid, s)
