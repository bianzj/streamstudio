"""STREAM's reflected-sky term for monochromatic thermal observations."""
from __future__ import annotations

import jax.numpy as jnp

from streamjax.core.settings import resolve
from streamjax.obs.planck import _planck_st


def reflected_sky(sky_longwave, effective_emissivity, wavelength_nm, *, variant="st", settings=None):
    """Return reflected sky radiance [W m⁻² sr⁻¹ µm⁻¹].

    The input downwelling longwave flux is in W m⁻². Effective emissivity
    is the sum of the physical directional emission weights.
    """
    s = resolve(variant, settings, ("st",), "reflected_sky")
    return _reflected_sky_st(sky_longwave, effective_emissivity, wavelength_nm, s)


def _reflected_sky_st(sky_longwave, effective_emissivity, wavelength_nm, s):
    """Convert broadband sky flux to an effective blackbody and reflect its spectrum."""
    sky_longwave = jnp.asarray(sky_longwave)
    valid = jnp.isfinite(sky_longwave) & (sky_longwave > 0.0)
    safe_longwave = jnp.where(valid, sky_longwave, jnp.ones_like(sky_longwave))
    sky_temperature = (safe_longwave / s["const.stefan_boltzmann"]) ** 0.25
    sky_radiance = jnp.where(valid, _planck_st(sky_temperature, wavelength_nm, s), 0.0)
    reflectivity = jnp.clip(1.0 - effective_emissivity,
                            s["limit.thermal_reflectivity_min"], s["limit.thermal_reflectivity_max"])
    return reflectivity * sky_radiance
