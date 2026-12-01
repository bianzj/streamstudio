"""Downwelling longwave forcing and the configured clear-sky fallbacks."""
import jax.numpy as jnp

from streamjax.core.settings import resolve


def sky_longwave(measured, temperature=None, *, vapor_pressure=None, method=None, variant="fe", settings=None):
    """Use a positive measured flux or compute the fallback in W m⁻².

    For FacetEB, temperature is the configured equivalent sky temperature (K).
    For STREAM, use air temperature (K) and vapour pressure (hPa) for Brutsaert,
    or the supplied air-temperature proxy (K) for Swinbank.
    """
    s = resolve(variant, settings, ("fe", "st"), "sky_longwave")
    present = jnp.asarray(measured) > 0.0
    if variant == "fe":
        if method not in (None, "blackbody"):
            raise ValueError("FacetEB sky_longwave uses the blackbody fallback")
        return jnp.where(present, measured, _sky_longwave_fe(temperature, present, s))
    if temperature is None:
        raise TypeError("STREAM sky_longwave requires a fallback temperature")
    return _sky_longwave_st(measured, temperature, vapor_pressure, present, method, s)


def _sky_longwave_fe(temperature, present, s):
    if temperature is None:
        temperature = s["param.radiation.sky_temperature"]
    active_temperature = jnp.where(present, s["param.radiation.sky_temperature"], temperature)
    bounded = jnp.clip(active_temperature, s["limit.sky_temperature_min"], s["limit.sky_temperature_max"])
    return s["const.stefan_boltzmann"] * bounded ** 4


def _sky_longwave_st(measured, temperature, vapor_pressure, present, method, s):
    """Evaluate the configured clear-sky formula where the measured flux is absent. Use finite
    placeholder
    inputs in the inactive branch so gradients of valid measured fluxes stay independent of the
    fallback.
    """
    safe_temperature = jnp.where(present, s["const.kelvin"], temperature)
    if method in (None, "brutsaert"):
        if vapor_pressure is None:
            raise TypeError("Brutsaert sky_longwave requires vapor_pressure")
        minimum = s["limit.brutsaert_vapor_pressure_min"]
        vapor = jnp.maximum(jnp.where(present, minimum, vapor_pressure), minimum)
        emissivity = s["param.sky.brutsaert_coefficient"] * (vapor / safe_temperature) ** s["param.sky.brutsaert_exponent"]
        fallback = emissivity * s["const.stefan_boltzmann"] * safe_temperature ** 4
    elif method == "swinbank":
        valid = jnp.isfinite(safe_temperature) & (safe_temperature > s["limit.swinbank_temperature_min"])
        bounded = jnp.where(valid, safe_temperature, 0.0)
        fallback = jnp.where(valid, s["param.sky.swinbank_coefficient"] * bounded ** 6, jnp.nan)
    else:
        raise ValueError("STREAM sky_longwave method must be 'brutsaert' or 'swinbank'")
    return jnp.where(present, measured, fallback)
