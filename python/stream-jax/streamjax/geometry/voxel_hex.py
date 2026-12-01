"""Axial extinction and inter-cell gap correlations for prepared HEX voxels."""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp


class VoxelHex(NamedTuple):
    """Native model-10 fields on an x/y/z grid.

    Density is leaf area per cubic metre. The three axial coefficients
    multiply density to give extinction per metre. Shared-face correlations
    are ordered x−, x+, y−, y+, z−, z+. A zero density leaves the ordinary
    voxel material in use.
    """

    density: jnp.ndarray
    axis_q: jnp.ndarray
    face_beta: jnp.ndarray | None = None


def voxel_hex_from_masks(density, coverage, side):
    """Build HEX fields from three aligned projected occupancy masks per cell.

    Coverage is boolean [x, y, z, axis, row, col]. The masks for facing
    neighbours use the same projection coordinates. The cubic cell side is
    in metres. Empty cells must have zero density.
    """
    density = jnp.asarray(density, dtype=jnp.result_type(density, jnp.float32))
    masks = jnp.asarray(coverage, dtype=bool)
    if density.ndim != 3 or masks.ndim != 6 or masks.shape[:4] != (*density.shape, 3) or not all(masks.shape):
        raise ValueError("HEX requires a 3D density grid and three nonempty projection masks per cell")
    cells = density > 0.
    gaps = jnp.mean(~masks, axis=(-1, -2), dtype=density.dtype)
    floor = .5 / (masks.shape[-2] * masks.shape[-1])
    measure = density[..., None] * jnp.asarray(side, dtype=density.dtype)
    axis_q = -jnp.log(jnp.maximum(gaps, floor)) / jnp.where(measure > 0., measure, 1.)
    axis_q = jnp.where(measure > 0., axis_q, 0.)
    faces = []
    for axis in range(3):
        gap = gaps[..., axis]
        projected = masks[..., axis, :, :]
        coordinate = jnp.indices(density.shape, sparse=True)[axis]
        for step in (-1, 1):
            neighbour_gap = jnp.roll(gap, -step, axis=axis)
            joint = jnp.mean(~(projected | jnp.roll(projected, -step, axis=axis)),
                             axis=(-1, -2), dtype=density.dtype)
            positive = (gap > 0.) & (neighbour_gap > 0.)
            upper = jnp.where(positive, jnp.minimum(gap, neighbour_gap), 1.)
            bound = jnp.minimum(upper, jnp.maximum(floor**2, gap + neighbour_gap - 1.))
            ratio = jnp.clip(joint, bound, upper) / jnp.where(positive, gap * neighbour_gap, 1.)
            inside = (coordinate + step >= 0) & (coordinate + step < density.shape[axis])
            valid = inside & positive & cells & jnp.roll(cells, -step, axis=axis)
            faces.append(jnp.where(valid, jnp.log(ratio), 0.))
    return VoxelHex(jnp.maximum(density, 0.), axis_q, jnp.stack(faces, axis=-1))


def axial_extinction(density, axis_q, direction):
    """Evaluate model-10 extinction [m⁻¹] with normalized absolute XYZ direction weights."""
    weights = jnp.abs(direction)
    weights = weights / jnp.maximum(jnp.sum(weights, axis=-1, keepdims=True), 1e-12)
    return density * jnp.sum(axis_q * weights, axis=-1)
