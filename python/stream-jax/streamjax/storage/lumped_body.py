"""Lumped internal heat body (``storage.lumped_body``), JAX.

solveLumpedCore in models/engine/shared/physics/lumpedthermal.h advances the
internal reservoir by backward Euler. The mean applied power over the time step
equals the heater power times the fraction of the step in the heating window.
"""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from streamjax.core.settings import check_variant


class LumpedStep(NamedTuple):
    """Core temperature (K) and whole-body powers (W). Conducted and air_loss
    are positive out of the core, and storage is positive when the core warms.
    """

    temperature: jnp.ndarray
    power: jnp.ndarray
    conducted: jnp.ndarray
    air_loss: jnp.ndarray
    storage: jnp.ndarray
    residual: jnp.ndarray


def lumped_body(capacity, conductance, air_conductance, power, start, stop, previous_k, skin_k, air_k, dt, previous_seconds, *,
                variant="fe", settings=None) -> LumpedStep:
    """One backward-Euler step of the lumped body; returns the temperature and the energy terms (and their residual)."""
    check_variant(variant, ("fe",), "lumped_body")
    return _lumped_body_fe(capacity, conductance, air_conductance, power, start, stop, previous_k, skin_k, air_k, dt,
                           previous_seconds)


# 同时给出集中热容体的导热、空气散热、储热和能量差额。
def _lumped_body_fe(capacity, conductance, air_conductance, power, start, stop, previous_k, skin_k, air_k, dt, previous_seconds):
    overlap = jnp.maximum(0.0, jnp.minimum(previous_seconds + dt, stop) - jnp.maximum(previous_seconds, start))
    p = power * overlap / dt
    storage = capacity / dt
    t = (storage * previous_k + p + conductance * skin_k + air_conductance * air_k) / (storage + conductance + air_conductance)
    conducted = conductance * (t - skin_k)
    air_loss = air_conductance * (t - air_k)
    stored = storage * (t - previous_k)
    return LumpedStep(t, p, conducted, air_loss, stored, p - conducted - air_loss - stored)
