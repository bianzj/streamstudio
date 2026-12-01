"""VoxelEB surface gas feedback from the last accepted physiology state."""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from streamjax.core.settings import check_variant


class SurfaceState(NamedTuple):
    """Leaf-surface gas state with vapour pressure in hPa and CO₂ in ppm."""

    vapor_pressure: jnp.ndarray
    co2_ppm: jnp.ndarray


def surface_state(ambient_vapor_pressure, saturation_vapor_pressure, ambient_co2_ppm, intercellular_co2_ppm,
                  aero_resistance, surface_resistance, *, variant="ve", settings=None) -> SurfaceState:
    """Partition the gradients between aerodynamic and surface resistance.

    Surface resistance is per face. Invalid resistances select the ambient
    values for both gases. A non-finite intercellular CO₂ value selects
    ambient CO₂ independently of the vapour calculation.
    """
    check_variant(variant, ("ve",), "surface_state")
    valid_resistance = jnp.isfinite(surface_resistance) & jnp.isfinite(aero_resistance)
    resistance = aero_resistance + surface_resistance
    valid_resistance &= resistance > 0.0
    share = jnp.where(valid_resistance, aero_resistance, 0.0) / jnp.where(valid_resistance, resistance, 1.0)
    saturation = jnp.where(valid_resistance, saturation_vapor_pressure, ambient_vapor_pressure)
    es = ambient_vapor_pressure + (saturation - ambient_vapor_pressure) * share
    valid_ci = jnp.isfinite(intercellular_co2_ppm)
    ci = jnp.where(valid_ci, intercellular_co2_ppm, ambient_co2_ppm)
    return SurfaceState(es, ambient_co2_ppm - (ambient_co2_ppm - ci) * share)
