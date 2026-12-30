"""Monochromatic Planck radiance and brightness temperature (obs.planck)."""
from __future__ import annotations

import jax.numpy as jnp

from streamjax.core.settings import default_settings, resolve


def planck(temperature, wavelength_nm, *, variant="st", settings=None):
    """Return blackbody spectral radiance [W m⁻² sr⁻¹ µm⁻¹] at temperature [K].

    stream-engine applies the wavelength and temperature floors of its host operator.
    """
    if variant == "hs" and settings is None:
        settings = default_settings("fe")
    s = resolve(variant, settings, ("st", "hs"), "planck")
    if variant == "hs":
        temperature = jnp.fmax(temperature, s["limit.planck_temperature_min"])
        wavelength_nm = jnp.fmax(wavelength_nm, s["limit.planck_wavelength_min_nm"])
    return _planck_st(temperature, wavelength_nm, s)


def _planck_st(temperature, wavelength_nm, s):
    """Convert nm to µm and evaluate central or Wien-tail radiance."""
    wavelength_um = jnp.asarray(wavelength_nm) / 1000.0
    exponent = s["const.planck_c2"] / (wavelength_um * temperature)
    tail = exponent > 64.0
    central_wavelength = jnp.where(tail, 1.0, wavelength_um)
    central = (s["const.planck_c1"] / central_wavelength**5
               / jnp.expm1(jnp.where(tail, 1.0, exponent)))
    # Evaluate the entire product in the Wien tail before exponentiating.
    tail_wavelength = jnp.where(tail, wavelength_um, 1.0)
    log_radiance = (jnp.log(s["const.planck_c1"]) - 5.0 * jnp.log(jnp.abs(tail_wavelength))
                    - jnp.where(tail, exponent, 1.0))
    return jnp.where(tail, jnp.sign(tail_wavelength) * jnp.exp(log_radiance), central)


def inverse_planck(radiance, wavelength_nm, *, variant="st", settings=None):
    """Return brightness temperature [K].

    STREAM marks nonpositive and NaN radiance with NaN. The stream-engine host
    operator uses zero for nonpositive or nonfinite radiance.
    """
    if variant == "hs" and settings is None:
        settings = default_settings("fe")
    s = resolve(variant, settings, ("st", "hs"), "inverse_planck")
    if variant == "hs":
        wavelength_um = jnp.fmax(wavelength_nm, s["limit.planck_wavelength_min_nm"]) / 1000.0
        valid = jnp.isfinite(radiance) & (jnp.asarray(radiance) > 0.0)
        safe_radiance = jnp.where(valid, radiance, 1.0)
        # Keep the direct arithmetic in its safe range and use log space
        # when the wavelength power or radiance ratio could overflow.
        log_wave5 = 5.0 * jnp.log(wavelength_um)
        log_ratio = jnp.log(s["const.planck_c1"]) - jnp.log(safe_radiance) - log_wave5
        central = (jnp.abs(log_ratio) < 64.0) & (log_wave5 < 64.0)
        central_wave = jnp.where(central, wavelength_um, 1.0)
        central_radiance = jnp.where(central, safe_radiance, 1.0)
        direct = jnp.log1p(s["const.planck_c1"] / (central_radiance * central_wave**5))
        denominator = jnp.where(central, direct, jnp.logaddexp(0.0, log_ratio))
        valid = valid & (denominator > 0.0)
        temperature = s["const.planck_c2"] / (wavelength_um * jnp.where(valid, denominator, 1.0))
        return jnp.where(valid, temperature, 0.0)
    return _inverse_planck_st(radiance, wavelength_nm, s)


def _inverse_planck_st(radiance, wavelength_nm, s):
    """Invert the STREAM Planck expression for finite positive radiance."""
    wavelength_um = jnp.asarray(wavelength_nm) / 1000.0
    radiance = jnp.asarray(radiance)
    valid = jnp.isfinite(radiance) & (radiance > 0.0) & jnp.isfinite(wavelength_um) & (wavelength_um > 0.0)
    safe_radiance = jnp.where(valid, radiance, jnp.ones_like(radiance))
    safe_wave = jnp.where(valid, wavelength_um, jnp.ones_like(wavelength_um))
    log_wave5 = 5.0 * jnp.log(safe_wave)
    log_ratio = jnp.log(s["const.planck_c1"]) - jnp.log(safe_radiance) - log_wave5
    central = (jnp.abs(log_ratio) < 64.0) & (jnp.abs(log_wave5) < 64.0)
    central_wave = jnp.where(central, safe_wave, 1.0)
    central_radiance = jnp.where(central, safe_radiance, 1.0)
    direct = jnp.log1p(s["const.planck_c1"] / (central_radiance * central_wave**5))
    denominator = jnp.where(central, direct, jnp.logaddexp(0.0, log_ratio))
    valid = valid & (denominator > 0.0)
    temperature = s["const.planck_c2"] / (safe_wave * jnp.where(valid, denominator, 1.0))
    return jnp.where(valid, temperature, jnp.nan)
