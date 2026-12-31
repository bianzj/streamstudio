"""Sunlit-shaded state transfer (``storage.sunlit_transfer``), JAX.

The transfer weights follow sunlitStateTransfer and applySunlitStateTransfer
in models/engine/shared/physics/energyphysics.h. For two states of the same
material, mixing preserves the area-weighted
temperature and hence the heat content at common areal heat capacity.
"""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from streamjax.core.settings import check_variant


# 标识需更新的光照状态以及保留与转入的份额。
class SunlitTransfer(NamedTuple):
    target: jnp.ndarray   # -1 nothing moves, 0 the sunlit state receives, 1 the shaded state receives
    keep: jnp.ndarray
    take: jnp.ndarray


def sunlit_transfer(p_old, p_new, *, variant="fe", settings=None) -> SunlitTransfer:
    """Area-conserving transfer between the sunlit (0) and shaded (1) state of one surface when its sunlit part changes.

    The receiving state becomes ``keep * own + take * donor``. The donor keeps
    its temperature over its reduced area. target = -1 means identity. FacetEB
    also returns identity for nonfinite fractions. VoxelEB reserves a negative
    old fraction for an uninitialized history.
    """
    check_variant(variant, ("fe", "ve"), "sunlit_transfer")
    p_old = jnp.asarray(p_old, dtype=float)
    p_new = jnp.asarray(p_new, dtype=float)
    po, pn = jnp.clip(p_old, 0.0, 1.0), jnp.clip(p_new, 0.0, 1.0)
    valid = (p_old != p_new) & jnp.isfinite(p_old) & jnp.isfinite(p_new) & (po != pn)
    if variant == "ve":
        valid = (p_old >= 0.0) & (p_old != p_new) & (po != pn)
    to_shade = pn < po
    moved = jnp.abs(po - pn)
    resident = jnp.where(to_shade, 1.0 - po, po)
    den = jnp.where(valid, resident + moved, 1.0)
    target = jnp.where(valid, jnp.where(to_shade, 1, 0), -1)
    keep = jnp.where(valid, resident / den, 1.0)
    take = jnp.where(valid, moved / den, 0.0)
    return SunlitTransfer(target, keep, take)


def apply(t: SunlitTransfer, sunlit, shaded, *, variant="fe", settings=None):
    """Return the new ``(sunlit, shaded)`` pair after the transfer ``t``."""
    check_variant(variant, ("fe", "ve"), "apply")
    new_sun = jnp.where(t.target == 0, t.keep * sunlit + t.take * shaded, sunlit)
    new_shade = jnp.where(t.target == 1, t.keep * shaded + t.take * sunlit, shaded)
    return new_sun, new_shade


def sunlit_mean(p_old, sunlit, shaded, *, variant="fe", settings=None):
    """Replace both states by their mean at the supplied sunlit fraction."""
    check_variant(variant, ("fe", "ve"), "sunlit_mean")
    mean = p_old * sunlit + (1.0 - p_old) * shaded
    return mean, mean
