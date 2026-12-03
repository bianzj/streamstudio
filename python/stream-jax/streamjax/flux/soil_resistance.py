"""Soil surface resistance (flux.soil_resistance), in s m^-1."""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from streamjax.core.settings import default_settings, resolve


def soil_resistance(moisture, saturated_moisture=None, *, method=None, fixed_resistance=None,
                    reference_moisture=None, variant="st", settings=None):
    """Return soil resistance in s m⁻¹ from the engine's moisture rule.

    STREAM uses ``constant`` or ``sellers``. stream-engine uses the material
    resistance and can rescale it by the reference-to-local moisture ratio.
    FacetEB defaults to the unscaled material resistance.
    """
    if settings is None and variant == "hs":
        settings = default_settings("fe")
    s = resolve(variant, settings, ("hs", "fe", "ve", "st"), "soil_resistance")
    if variant != "st":
        if fixed_resistance is None or (variant != "fe" and reference_moisture is None):
            raise TypeError("stream-engine soil resistance needs the reference material inputs")
        reference = moisture if reference_moisture is None else reference_moisture
        scale = (variant != "fe") if method is None else method == "voxel"
        return histream_soil_surface(moisture, reference, fixed_resistance, scale=scale, settings=s).resistance
    method = s["method.soil_resistance"] if method is None else method
    return _soil_resistance_st(moisture, saturated_moisture, method, fixed_resistance, s)


class HiStreamSoilSurface(NamedTuple):
    """Resistance in s m⁻¹, effective volumetric moisture and dry-soil mask."""

    resistance: jnp.ndarray
    moisture: jnp.ndarray
    dry: jnp.ndarray


def histream_soil_surface(moisture, reference_moisture, fixed_resistance, *, scale=True, settings=None):
    """Resolve local soil moisture and the native dry-soil mask.

    A negative local value selects the material reference. Reference values
    above one are interpreted as percentages, while local moisture is a
    volumetric fraction.
    """
    s = default_settings("fe") if settings is None else settings
    reference = jnp.where(jnp.asarray(reference_moisture) > 1.0, jnp.asarray(reference_moisture) / 100.0,
                          reference_moisture)
    local = jnp.asarray(moisture)
    has_local = local >= 0.0
    effective = jnp.where(has_local, local, reference)
    floor = s["param.soil.resistance_moisture_floor"]
    scaled = fixed_resistance * jnp.maximum(reference, floor) / jnp.maximum(effective, floor)
    resistance = jnp.where(scale & has_local, scaled, fixed_resistance)
    return HiStreamSoilSurface(resistance, effective, effective < s["param.soil.dry_moisture"])


def _soil_resistance_st(moisture, saturated_moisture, method, fixed_resistance, s):
    """Use the fixed value or the exponential Sellers wetness parameterization."""
    if method == "constant":
        fixed = s["param.soil.fixed_resistance"] if fixed_resistance is None else fixed_resistance
        return jnp.zeros_like(moisture) + jnp.maximum(fixed, 0.0)
    if method == "sellers":
        saturated = s["param.class_defaults.saturated_moisture"] if saturated_moisture is None else saturated_moisture
        wetness = jnp.clip(moisture / jnp.maximum(saturated, s["limit.soil_saturated_moisture_min"]), 0.0, 1.0)
        return jnp.exp(s["param.soil.sellers_a"] - s["param.soil.sellers_b"] * wetness)
    raise ValueError(f"soil_resistance: unknown method {method!r}; use 'constant' or 'sellers'")

