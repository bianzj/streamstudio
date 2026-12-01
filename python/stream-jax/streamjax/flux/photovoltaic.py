"""Photovoltaic power (``flux.photovoltaic``), JAX.

Entry function: :func:`photovoltaic` (``flux.photovoltaic@fe``, ``H:src/facetrt/facetrtcore.cpp:7701-7712``; same name in
``diffinv.surface``): PV electrical power (W m-2) and the engine's slope dP/dT. Efficiency
eta = eta25 (1 + gamma (T - T_ref)), ``T_ref = param.photovoltaic.reference_temperature`` (298.15 K); effective incident =
front + bifaciality * back; power clamped to [0, absorbed shortwave]. The slope is nonzero only while the power is not clamped.
"""
from __future__ import annotations

import jax.numpy as jnp

from streamjax.core.settings import resolve


def photovoltaic(eta25, gamma, bifaciality, incident_front, incident_back, temperature, absorbed_front, absorbed_back, is_pv=True,
                 *, variant="fe", settings=None):
    """Return extracted electrical power in W m⁻² and its slope in W m⁻² K⁻¹.

    Use K for temperature, K⁻¹ for ``gamma``, and W m⁻² for face irradiance.
    The native slope vanishes on the clipping bounds and outside PV material.
    """
    s = resolve(variant, settings, ("fe",), "photovoltaic")
    effective = incident_front + bifaciality * incident_back
    eta = eta25 * (1.0 + gamma * (temperature - s["param.photovoltaic.reference_temperature"]))
    available = absorbed_front + absorbed_back
    raw = eta * effective
    power = jnp.where(is_pv, jnp.clip(raw, 0.0, jnp.maximum(0.0, available)), 0.0)
    slope = jnp.where(is_pv & (raw > 0) & (raw < available), eta25 * gamma * effective, 0.0)
    return power, slope
