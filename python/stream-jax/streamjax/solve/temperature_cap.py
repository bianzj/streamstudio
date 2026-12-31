"""STREAM ice/snow temperature limit and excess-energy melt sink."""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from streamjax.core.settings import check_variant


# 同时记录融化后的能量残差、融化耗能和限温标志。
class Melt(NamedTuple):
    residual: jnp.ndarray
    melt_flux: jnp.ndarray
    limited: jnp.ndarray


def limit_temperature(temperature, cap):
    """Apply a positive melting point (K); a nonpositive cap disables the limit."""
    return jnp.where(cap > 0.0, jnp.minimum(temperature, cap), temperature)


def temperature_cap(temperature, residual, cap, *, variant="st") -> Melt:
    """Partition surplus energy (W m^-2) into melt on a component at its temperature cap."""
    check_variant(variant, ("st",), "temperature_cap")
    limited = (cap > 0.0) & (temperature >= cap) & (residual > 0.0)
    melt = jnp.where(limited, residual, 0.0)
    return Melt(jnp.where(limited, 0.0, residual), melt, limited)

