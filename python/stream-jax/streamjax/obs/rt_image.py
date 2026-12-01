"""Shared optional atmospheric correction of FacetRT and VoxelRT images."""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from streamjax.core.settings import default_settings
from streamjax.geometry.camera import view_angles
from streamjax.obs.atmosphere import AtmosphereLUT, atmosphere
from streamjax.obs.planck import inverse_planck


class SensorAtmosphere(NamedTuple):
    """Prescribed sensor path with altitude in m and optional LUT water and visibility."""
    altitude_m: jnp.ndarray
    lut: AtmosphereLUT | None
    water_vapor_cm: jnp.ndarray | None = None
    visibility_km: jnp.ndarray | None = None
    enabled: bool = True


def at_sensor(image, wavelength_nm, directions, path: SensorAtmosphere, *, settings=None):
    """Correct surface radiance and BRF for the prescribed sensor path.

    Input images have bands on the last axis. Sensor altitude is relative
    to the LUT's ground reference. Brightness temperature is recalculated
    from corrected radiance on thermal bands. Correction applies wherever
    the renderer sets ``image.mask``, which can include configured sky or
    background pixels.
    """
    s = default_settings("fe") if settings is None else settings
    wave = jnp.atleast_1d(jnp.asarray(wavelength_nm))
    if wave.ndim != 1 or wave.size != image.radiance.shape[-1]:
        raise ValueError("sensor wavelengths must match the image bands")
    angles = view_angles(directions)
    surface_hit = jnp.asarray(image.mask)[..., None]
    zenith = jnp.broadcast_to(angles.zenith_deg, image.radiance.shape[:-1])[..., None]

    def spectral_axis(value):
        """Give a per-ray input a singleton wavelength dimension for broadcasting."""
        return None if value is None else jnp.asarray(value)[..., None]

    options = dict(lut=path.lut, water_vapor_cm=spectral_axis(path.water_vapor_cm),
                   visibility_km=spectral_axis(path.visibility_km), enabled=path.enabled, settings=s)
    arguments = (wave, spectral_axis(path.altitude_m), zenith)
    radiance = atmosphere(image.radiance, *arguments, **options)
    brf = atmosphere(image.brf, *arguments, **options)
    thermal = wave > s["param.spectral.material_tir_start_nm"]
    brightness = inverse_planck(radiance, wave, variant="hs", settings=s)
    return image._replace(radiance=jnp.where(surface_hit, radiance, image.radiance),
                          brf=jnp.where(surface_hit & ~thermal, brf, image.brf),
                          brightness_temperature=jnp.where(surface_hit & thermal, brightness,
                                                           image.brightness_temperature))
