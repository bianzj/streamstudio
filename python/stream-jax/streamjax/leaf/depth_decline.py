"""Photosynthetic parameters through the canopy (``leaf.depth_decline``), JAX.

Entry function: :func:`depth_decline` ``vcmax25 * exp(kv * clip(rel_depth, -1, 0))`` - the exponential decline of Vcmax25
with relative canopy depth used by both photosynthesis models of FacetEB (``H:src/facetrt/leafbiochemistry.h``; formerly
inlined twice in ``diffinv/leaf.py``). ``rel_depth`` is defined on [-1, 0] (0 = canopy top); the clip is that definition,
not an engine setting. FacetEB and VoxelEB use this same attenuation. VoxelEB computes the normalized depth
from each voxel centre and the canopy height (biochemical.comp:251–261).
"""
from __future__ import annotations

import jax.numpy as jnp

from streamjax.core.settings import check_variant


def depth_decline(vcmax25, kv, rel_depth, *, variant="fe", settings=None):
    """Vcmax25 at relative depth ``rel_depth`` (<= 0) for the decline coefficient ``kv``."""
    check_variant(variant, ("fe", "ve"), "depth_decline")
    return _depth_decline(vcmax25, kv, rel_depth)


# 将相对深度限制在负一到零之间，再对 Vcmax25 施加指数衰减。
def _depth_decline(vcmax25, kv, rel_depth):
    return vcmax25 * jnp.exp(kv * jnp.clip(rel_depth, -1.0, 0.0))


def voxel_relative_depth(voxel_center_height, canopy_height, *, variant="ve"):
    """Return normalized depth in [-1, 0] from heights in m above the grid origin.

    Zero denotes the canopy top or an absent canopy. Minus one denotes the
    grid origin or below it.
    """
    check_variant(variant, ("ve",), "voxel_relative_depth")
    canopy_height = jnp.asarray(canopy_height)
    present = canopy_height > 0.0
    safe_height = jnp.where(present, canopy_height, 1.0)
    relative = -(canopy_height - voxel_center_height) / safe_height
    return jnp.clip(jnp.where(present, relative, 0.0), -1.0, 0.0)
