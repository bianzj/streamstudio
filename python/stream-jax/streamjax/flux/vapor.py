"""Tetens saturation vapour pressure [hPa] and engine slope [hPa K⁻¹].

VoxelEB and STREAM use the supplied temperature. FacetEB clips its surface
temperature to the energy-balance limits.
"""
from __future__ import annotations

import jax.numpy as jnp

from streamjax.core.settings import VARIANTS, resolve


def saturation(temperature, *, variant="fe", settings=None):
    """Return saturation vapour pressure [hPa] for temperature [K]."""
    s = resolve(variant, settings, VARIANTS, "saturation")
    if variant in ("ve", "st"):
        return _saturation_st(temperature, s)
    return _saturation(temperature, s)


def _celsius(temperature, s):
    """Convert to Celsius and restrict the input to FacetEB's temperature interval."""
    kelvin = s["const.kelvin"]
    return jnp.clip(temperature - kelvin, s["limit.temperature_min"] - kelvin, s["limit.temperature_max"] - kelvin)


def _tetens(celsius, s):
    """Evaluate the Tetens expression in hPa at a temperature in Celsius."""
    a, b, c0 = s["param.vapor.tetens_a"], s["param.vapor.tetens_b"], s["param.vapor.tetens_c0"]
    return a * jnp.power(10.0, b * celsius / (c0 + celsius))


def _saturation(temperature, s):
    return _tetens(_celsius(temperature, s), s)


def _saturation_st(temperature, s):
    return _tetens(temperature - s["const.kelvin"], s)


def saturation_slope_engine(temperature, *, variant="fe", settings=None):
    """Return the native saturation slope in hPa K⁻¹, including its ln(10) approximation.

    For FacetEB the slope formula is evaluated at the clipped temperature.
    Autodiff through :func:`saturation` also differentiates the clipping.
    """
    s = resolve(variant, settings, VARIANTS, "saturation_slope_engine")
    if variant in ("ve", "st"):
        return _saturation_slope_engine_st(temperature, s)
    return _saturation_slope_engine(temperature, s)


def _tetens_slope_engine(celsius, s):
    b, c0, ln10 = s["param.vapor.tetens_b"], s["param.vapor.tetens_c0"], s["param.vapor.slope_ln10"]
    return _tetens(celsius, s) * ln10 * b * c0 / (c0 + celsius) ** 2


def _saturation_slope_engine(temperature, s):
    return _tetens_slope_engine(_celsius(temperature, s), s)


def _saturation_slope_engine_st(temperature, s):
    return _tetens_slope_engine(temperature - s["const.kelvin"], s)
