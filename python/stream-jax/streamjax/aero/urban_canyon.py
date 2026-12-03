"""Shared stream-engine canyon exchange (src/base/urban_aerodynamics.h)."""
from __future__ import annotations

import math
from typing import NamedTuple

import jax.numpy as jnp

from streamjax.core.settings import default_settings, resolve


class Canyon(NamedTuple):
    """Mean building height and street width, both in m."""
    building_height: jnp.ndarray
    street_width: jnp.ndarray


class Exchange(NamedTuple):
    """Roof, wall/road, and outlet conductances (W m-2 K-1), with Ucan and u* (m s-1)."""
    roof: jnp.ndarray
    surface: jnp.ndarray
    outlet: jnp.ndarray
    canyon_wind: jnp.ndarray
    friction_velocity: jnp.ndarray


def canyon_geometry(building_height, street_width) -> Canyon:
    """Validate one static geometry on the host before calling the JAX kernels."""
    if not (math.isfinite(building_height) and math.isfinite(street_width) and building_height > 0 and street_width > 0):
        raise ValueError("urban aerodynamics needs positive, finite building height and street width")
    return Canyon(building_height, street_width)


def _settings(variant, settings, name):
    return resolve(variant, default_settings("fe") if settings is None else settings, ("hs",), name)


def urban_canyon(canyon: Canyon, reference_height, wind, rho_cp, *, variant="hs", settings=None) -> Exchange:
    """Neutral Masson exchange for fixed geometry, reference wind, and moist-air volumetric heat capacity.

    The reference height is above the ground datum and must exceed building
    height. Invalid geometry or height gives NaNs in a traced array kernel.
    """
    s = _settings(variant, settings, "urban_canyon")
    return _urban_canyon_hs(canyon, reference_height, wind, rho_cp, s)


def _urban_canyon_hs(canyon, reference_height, wind, rho_cp, s):
    """Evaluate the roof log-law and in-canyon exchange on valid geometry."""
    h, width = canyon
    valid = jnp.isfinite(h) & jnp.isfinite(width) & (h > 0) & (width > 0) & (reference_height > h)
    z_roof = s["param.urban.roof_roughness"]
    z_floor = s["param.urban.roof_min_height_roughness_factor"] * z_roof
    h = jnp.where(valid, h, 1.0)
    width = jnp.where(valid, width, 1.0)
    z_above = jnp.maximum(jnp.where(valid, reference_height - h, z_floor), z_floor)
    displacement_to_roof = h / s["param.urban.displacement_height_divisor"]
    z0 = jnp.minimum(h / s["param.urban.town_roughness_height_divisor"], s["param.urban.town_roughness_max"])
    log_town = jnp.log((z_above + displacement_to_roof) / z0)
    log_roof = jnp.log(z_above / z_roof)
    speed = jnp.maximum(wind, 0.0)
    kappa = s["const.von_karman"]
    u_star = kappa * speed / log_town
    urban_decay = jnp.exp(-h / (s["param.urban.canyon_wind_width_factor"] * width))
    u_can = (2.0 / math.pi) * speed * urban_decay * jnp.log(displacement_to_roof / z0) / log_town
    roof = rho_cp * kappa * kappa * speed / (log_roof * log_roof)
    outlet = rho_cp * kappa * u_star / log_town
    neutral = Exchange(roof, 0.0, outlet, u_can, u_star)
    surface = _surface_coefficient_hs(neutral, 0.0, s)
    return Exchange(*(jnp.where(valid, x, jnp.nan) for x in (roof, surface, outlet, u_can, u_star)))


def convective_velocity(kinematic_heat_flux, canyon_temperature, building_height, *, variant="hs", settings=None):
    """Buoyancy velocity w* in m s-1 for upward sensible heat flux (K m s-1) and canyon temperature (K)."""
    s = _settings(variant, settings, "convective_velocity")
    return _convective_velocity_hs(kinematic_heat_flux, canyon_temperature, building_height, s)


def _convective_velocity_hs(kinematic_heat_flux, canyon_temperature, building_height, s):
    """Use the upward buoyancy branch for positive heat flux and temperature."""
    active = (kinematic_heat_flux > 0) & (canyon_temperature > 0)
    t = jnp.where(active, canyon_temperature, 1.0)
    term = s["const.gravity"] / t * kinematic_heat_flux * building_height
    return jnp.where(active, jnp.cbrt(jnp.where(active, term, 1.0)), 0.0)


def surface_coefficient(exchange: Exchange, convective_velocity_value, *, variant="hs", settings=None):
    """Wall/road sensible exchange coefficient after adding canyon buoyancy."""
    s = _settings(variant, settings, "surface_coefficient")
    return _surface_coefficient_hs(exchange, convective_velocity_value, s)


def _surface_coefficient_hs(exchange, convective_velocity_value, s):
    """Combine canyon wind, friction and buoyancy in the Rowley coefficient."""
    u_can = exchange.canyon_wind
    effective_u = exchange.friction_velocity + convective_velocity_value
    calm = (u_can == 0.0) & (effective_u == 0.0)
    norm = jnp.hypot(u_can, jnp.where(calm, 1.0, effective_u))
    return s["param.urban.rowley_intercept"] + s["param.urban.rowley_wind_slope"] * jnp.where(calm, 0.0, norm)


def canyon_air_temperature(exchange: Exchange, air, road_area, surface_area, area_temperature, *, variant="hs",
                           settings=None):
    """Close canyon air's sensible balance with area_temperature = sum(A_i T_i)."""
    _settings(variant, settings, "canyon_air_temperature")
    return _canyon_air_temperature_hs(exchange, air, road_area, surface_area, area_temperature)


def _canyon_air_temperature_hs(exchange, air, road_area, surface_area, area_temperature):
    """Balance area-weighted sensible exchange and fall back to ambient in calm air."""
    outlet = road_area * exchange.outlet
    total = outlet + surface_area * exchange.surface
    positive = total > 0.0
    mixed = (outlet * air + exchange.surface * area_temperature) / jnp.where(positive, total, 1.0)
    return jnp.where(positive, mixed, air)
