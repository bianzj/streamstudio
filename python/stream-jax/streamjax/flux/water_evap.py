"""Open-water evaporation (``flux.water_evap``), JAX.

Entry function: :func:`water_evap` (``flux.water_evap@fe``, ``H:src/facetrt/facetrtcore.cpp:7714-7724``; former
``diffinv.surface.water_latent``): saturated vapour at the mixed-layer temperature, aerodynamic resistance rho cp / h of the
upper face, surface resistance rss, times the coefficient. Settings: ``const.cp_air``, ``limit.conductance_min`` and the
latent-heat keys of :mod:`streamjax.flux.latent`.
"""
from __future__ import annotations

import jax.numpy as jnp

from streamjax.core.settings import resolve
from streamjax.flux.latent import _latent_fe, _latent_slope_engine_fe, _latent_slope_engine_ve, _latent_ve


def water_evap(temperature, air_density, air_pressure, vapor_pressure, sensible_conductance, surface_resistance, coefficient, *,
               aero_resistance=None, variant="fe", settings=None):
    """Return water latent heat in W m⁻² and the native slope in W m⁻² K⁻¹.

    The mixed-layer temperature is in K. VoxelEB accepts an explicit
    aerodynamic resistance in s m⁻¹ and bounds its evaporation coefficient
    to [0, 1]. FacetEB derives the resistance from the sensible conductance.
    """
    s = resolve(variant, settings, ("fe", "ve"), "water_evap")
    if variant == "ve":
        resistance = air_density * s["const.cp_air"] / sensible_conductance if aero_resistance is None else aero_resistance
        coefficient = jnp.clip(coefficient, 0.0, 1.0)
        surface_resistance = jnp.maximum(surface_resistance, 0.0)
        le = _latent_ve(temperature, air_density, air_pressure, vapor_pressure, resistance, surface_resistance, s)
        slope = _latent_slope_engine_ve(temperature, air_density, air_pressure, resistance, surface_resistance, s,
                                        vapor_pressure=vapor_pressure)
        return coefficient * le, coefficient * slope
    resistance = air_density * s["const.cp_air"] / jnp.maximum(s["limit.conductance_min"], sensible_conductance)
    le = coefficient * _latent_fe(temperature, air_density, air_pressure, vapor_pressure, resistance, surface_resistance, s)
    slope = coefficient * _latent_slope_engine_fe(temperature, air_density, air_pressure, vapor_pressure, resistance,
                                                  surface_resistance, s)
    return le, slope
