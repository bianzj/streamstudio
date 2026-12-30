"""Latent heat flux (``flux.latent``), JAX.

Entry functions: :func:`latent` (LE in W m-2; former ``diffinv.leaf.latent_heat_flux``) and :func:`latent_slope_engine`
(the engine's Newton slope; former ``latent_heat_flux_derivative_engine``).
Source: ``H:shader/faceteb/energy_math.glsl:73-83`` and ``S:physics/energy.cpp:489-494,605-609``.

Settings: ``const.kelvin``, ``const.vapor_mass_ratio``, ``param.vapor.latent_heat_0c`` / ``latent_heat_slope``
(lambda = (latent_heat_0c/1e6 - (-latent_heat_slope/1e6)·c)·1e6, the engine's operand order; both quotients are exact),
``limit.pressure_min``, ``limit.latent_resistance_min``.

2026-12-08 公式统一（规范 §1.15）：三个引擎都允许凝露（负潜热，fe 原 max(0, es − e)）；凝露时（e_a ≥ es(T)）绕过表面/
气孔阻抗，只用空气动力阻抗（与 ``ue.vapour_resistance`` 同式）。
"""
from __future__ import annotations

import jax.numpy as jnp

from streamjax.core.settings import resolve
from streamjax.flux.vapor import _saturation, _saturation_slope_engine, _saturation_slope_engine_st, _saturation_st


def _path(aero_resistance, surface_resistance, vapor_pressure, saturation):
    """Vapour path: ra + rs, or ra alone under condensation (e_a ≥ es, 规范 §1.15)."""
    return jnp.where(vapor_pressure >= saturation, aero_resistance, aero_resistance + surface_resistance)


def _lambda_terms(s):
    """(2.501, 0.002361) as the engine writes them: lambda = (2.501 - 0.002361 c) 1e6. Exact divisions of the settings."""
    return s["param.vapor.latent_heat_0c"] / 1.0e6, -s["param.vapor.latent_heat_slope"] / 1.0e6


def latent(temperature, air_density, air_pressure, vapor_pressure, aero_resistance, surface_resistance, *, variant="fe",
           settings=None):
    """Return latent heat flux in W m⁻², positive for evaporation.

    Temperature is in K, density in kg m⁻³, both pressures in hPa and
    resistances in s m⁻¹. VoxelEB takes surface resistance per leaf face.
    Condensation (negative LE) is allowed in every variant and bypasses the surface resistance.
    """
    s = resolve(variant, settings, ("fe", "ve", "st"), "latent")
    if variant == "st":
        return _latent_st(temperature, air_density, air_pressure, vapor_pressure, aero_resistance, surface_resistance, s)
    if variant == "ve":
        return _latent_ve(temperature, air_density, air_pressure, vapor_pressure, aero_resistance, surface_resistance, s)
    return _latent_fe(temperature, air_density, air_pressure, vapor_pressure, aero_resistance, surface_resistance, s)


def _latent_fe(temperature, air_density, air_pressure, vapor_pressure, aero_resistance, surface_resistance, s):
    """Apply the FacetEB vapour deficit, pressure and resistance floors."""
    l0, l1 = _lambda_terms(s)
    ratio, p_min, r_min = s["const.vapor_mass_ratio"], s["limit.pressure_min"], s["limit.latent_resistance_min"]
    c = temperature - s["const.kelvin"]
    lam = (l0 - l1 * c) * 1.0e6
    es = _saturation(temperature, s)
    deficit = ratio * (es - vapor_pressure) / jnp.maximum(p_min, air_pressure)
    return air_density * lam * deficit / jnp.maximum(r_min, _path(aero_resistance, surface_resistance, vapor_pressure, es))


def latent_slope_engine(temperature, air_density, air_pressure, vapor_pressure, aero_resistance, surface_resistance, *,
                        variant="fe", settings=None):
    """Return the native Newton slope of latent heat flux (W m⁻² K⁻¹).

    VoxelEB and STREAM use only the saturation-pressure term in this slope.
    Autodiff of :func:`latent` uses the actual forward expression and its
    active branches.
    """
    s = resolve(variant, settings, ("fe", "ve", "st"), "latent_slope_engine")
    if variant == "st":
        return _latent_slope_engine_st(temperature, air_density, air_pressure, aero_resistance, surface_resistance, s,
                                       vapor_pressure=vapor_pressure)
    if variant == "ve":
        return _latent_slope_engine_ve(temperature, air_density, air_pressure, aero_resistance, surface_resistance, s,
                                       vapor_pressure=vapor_pressure)
    return _latent_slope_engine_fe(temperature, air_density, air_pressure, vapor_pressure, aero_resistance,
                                   surface_resistance, s)


def _latent_slope_engine_fe(temperature, air_density, air_pressure, vapor_pressure, aero_resistance, surface_resistance, s):
    """Use the FacetEB slope formula and clamp the result to zero."""
    l0, l1 = _lambda_terms(s)
    ratio, p_min, r_min = s["const.vapor_mass_ratio"], s["limit.pressure_min"], s["limit.latent_resistance_min"]
    c = temperature - s["const.kelvin"]
    es = _saturation(temperature, s)
    slope = _saturation_slope_engine(temperature, s)
    lam = (l0 - l1 * c) * 1.0e6
    deficit = ratio * (es - vapor_pressure) / jnp.maximum(p_min, air_pressure)
    d = air_density / jnp.maximum(r_min, _path(aero_resistance, surface_resistance, vapor_pressure, es)) * (
        s["param.vapor.latent_heat_slope"] * deficit + lam * ratio * slope / jnp.maximum(p_min, air_pressure))
    return jnp.maximum(0.0, d)


def _latent_ve(temperature, air_density, air_pressure, vapor_pressure, aero_resistance, surface_resistance, s):
    """Compute signed VoxelEB flux from the supplied per-face resistances."""
    l0, l1 = _lambda_terms(s)
    lam = (l0 - l1 * (temperature - s["const.kelvin"])) * 1.0e6
    e_to_q = s["const.vapor_mass_ratio"] / air_pressure
    es = _saturation_st(temperature, s)
    return air_density * lam * e_to_q * (es - vapor_pressure) / _path(aero_resistance, surface_resistance, vapor_pressure, es)


def _latent_slope_engine_ve(temperature, air_density, air_pressure, aero_resistance, surface_resistance, s, *,
                            vapor_pressure=None):
    """Use the VoxelEB Newton slope with its per-face resistance floor."""
    l0, l1 = _lambda_terms(s)
    lam = (l0 - l1 * (temperature - s["const.kelvin"])) * 1.0e6
    e_to_q = s["const.vapor_mass_ratio"] / air_pressure
    rs = jnp.maximum(0.0, surface_resistance)
    path = aero_resistance + rs if vapor_pressure is None else _path(aero_resistance, rs, vapor_pressure,
                                                                     _saturation_st(temperature, s))
    resistance = jnp.maximum(s["param.aero.raa_min"], path)
    return air_density * lam * e_to_q * jnp.maximum(0.0, _saturation_slope_engine_st(temperature, s)) / resistance


def _latent_st(temperature, air_density, air_pressure, vapor_pressure, aero_resistance, surface_resistance, s):
    """Compute signed STREAM flux after applying its pressure and resistance floors."""
    l0, l1 = _lambda_terms(s)
    lam = (l0 - l1 * (temperature - s["const.kelvin"])) * 1.0e6
    e_to_q = s["const.vapor_mass_ratio"] / jnp.maximum(air_pressure, s["limit.pressure_min"])
    es = _saturation_st(temperature, s)
    q_surface = es * e_to_q
    q_air = vapor_pressure * e_to_q
    ra = jnp.maximum(aero_resistance, s["limit.ra_min"])
    rs = jnp.maximum(surface_resistance, 0.0)
    return air_density / _path(ra, rs, vapor_pressure, es) * lam * (q_surface - q_air)


def _latent_slope_engine_st(temperature, air_density, air_pressure, aero_resistance, surface_resistance, s, *,
                            vapor_pressure=None):
    """Evaluate the STREAM Newton slope at the bounded temperature."""
    t = jnp.clip(temperature, s["limit.temperature_min"], s["limit.temperature_max"])
    l0, l1 = _lambda_terms(s)
    lam = (l0 - l1 * (t - s["const.kelvin"])) * 1.0e6
    e_to_q = s["const.vapor_mass_ratio"] / jnp.maximum(air_pressure, s["limit.pressure_min"])
    ra = jnp.maximum(aero_resistance, s["limit.ra_min"])
    rs = jnp.maximum(surface_resistance, 0.0)
    path = ra + rs if vapor_pressure is None else _path(ra, rs, vapor_pressure, _saturation_st(t, s))
    return air_density * lam * e_to_q * _saturation_slope_engine_st(t, s) / path
