"""stream-engine model-5 HEX hierarchy transmission for prepared, fixed-topology cells."""

from operator import index
from typing import NamedTuple

from jax import lax
import jax.numpy as jnp


class VoxelHexLOD(NamedTuple):
    """Select a precomputed hierarchy per physical voxel, with -1 for ordinary cells.

    Each entry in levels has axes (root, child_x, child_y, child_z, field).
    Hierarchy selection is discrete; the selected extinction values enter AD.
    """

    root_index: jnp.ndarray
    levels: tuple[jnp.ndarray, ...]
    cone: tuple[float, float] | None = None  # base width, slope in grid coordinates


def cone_segment_diameter(start, end, origin, axis, base_diameter, half_angle):
    """Cone width in voxel units at a segment midpoint, with half angle in radians."""
    midpoint = 0.5 * (jnp.asarray(start) + jnp.asarray(end))
    axis = jnp.asarray(axis)
    distance = jnp.maximum(jnp.dot(midpoint - jnp.asarray(origin), axis / jnp.linalg.norm(axis)), 0.0)
    return base_diameter + distance * (2.0 * jnp.tan(half_angle))


def _level_transmission(cells, start, end, parent_min, side):
    """Native HierarchyTransmission DDA. Parallel rays use half-open cell bounds."""
    n = cells.shape[0]
    delta = end - start
    moving = jnp.abs(delta) >= 1.0e-12
    denominator = jnp.where(moving, delta, 1.0)
    a = (parent_min - start) / denominator
    b = (parent_min + 1.0 - start) / denominator
    entry = jnp.maximum(0.0, jnp.max(jnp.where(moving, jnp.minimum(a, b), 0.0)))
    exit_at = jnp.minimum(1.0, jnp.min(jnp.where(moving, jnp.maximum(a, b), 1.0)))
    inside_parallel = moving | ((start >= parent_min) & (start < parent_min + 1.0))
    intersects = jnp.all(inside_parallel) & (exit_at > entry) & jnp.any(moving)
    sign = jnp.sign(delta)
    cell = jnp.floor((start + entry * delta - parent_min) * n + sign * 1.0e-5).astype(jnp.int32)
    cell = jnp.clip(cell, 0, n - 1)
    boundary = parent_min + (cell + (delta > 0)) / jnp.asarray(n, start.dtype)
    next_boundary = jnp.where(moving, (boundary - start) / denominator, 1.0e30)
    stride = jnp.where(moving, 1.0 / (n * jnp.abs(denominator)), 1.0e30)
    weights = jnp.abs(delta) / jnp.maximum(jnp.abs(delta).sum(), 1.0e-12)
    # A stationary segment has zero depth; keep the inactive length differentiable.
    distance = jnp.sqrt(jnp.where(jnp.any(moving), jnp.dot(delta, delta), 1.0)) * jnp.maximum(side, 0.0)

    # 跨越下一子网格边界并累计路径光学厚度。
    def advance(visit, state):
        cell, next_boundary, t, optical_depth, live = state
        next_t = jnp.minimum(exit_at, next_boundary.min())
        valid = live & jnp.all((cell >= 0) & (cell < n))
        k = cells[cell[0], cell[1], cell[2], :3]
        depth = jnp.maximum(next_t - t, 0.0) * distance * jnp.dot(weights, k)
        optical_depth += jnp.where(valid, depth, 0.0)
        live = valid & (next_t < exit_at)
        crossing = live & (next_boundary <= next_t + 1.0e-7)
        cell += jnp.where(crossing, sign.astype(jnp.int32), 0)
        next_boundary += jnp.where(crossing, stride, 0.0)
        return cell, next_boundary, next_t, optical_depth, live

    initial = (cell, next_boundary, entry, jnp.zeros((), start.dtype), intersects)
    _, _, _, depth, _ = lax.fori_loop(0, 3*n + 3, advance, initial)
    return jnp.exp(-jnp.maximum(depth, 0.0))


def hierarchy_transmission(levels, start, end, parent_min, scene_scale, *, cone_diameter=None):
    """Clip a segment to a unit parent voxel and integrate its model-5 child extinction.

    Each level is [n,n,n,3 or 4] in the native x,y,z order. Child ax/ay/az
    are absolute extinction per metre. The optional fourth field is native rho.
    Positions and the optional cone diameter are in grid units. scene_scale
    is the parent voxel side in metres. An omitted diameter uses the finest
    level. Cone LOD mixes transmissions directly.
    """
    levels = tuple(jnp.asarray(level) for level in levels)
    if not 1 <= len(levels) <= 6:
        raise ValueError("HEX LOD requires between one and six levels")
    for depth, level in enumerate(levels):
        if level.ndim != 4 or level.shape[:3] != (2**depth,)*3 or level.shape[-1] not in (3, 4):
            raise ValueError("HEX LOD subdivisions must double from one with 3 or 4 fields per cell")
    dtype = jnp.result_type(*(level.dtype for level in levels), jnp.asarray(start),
                            jnp.asarray(end), jnp.asarray(scene_scale), 1.0)
    args = tuple(jnp.asarray(v, dtype) for v in (start, end, parent_min, scene_scale))
    if any(v.shape != (3,) for v in args[:3]) or args[3].ndim:
        raise ValueError("HEX segment endpoints and parent minimum must be xyz vectors with scalar scene scale")
    if cone_diameter is None or len(levels) == 1:
        return _level_transmission(levels[-1], *args)

    # 将当前层单元和路径参数绑定为延迟求值的透射率分支。
    def integration(cells):
        return lambda: _level_transmission(cells, *args)

    branches = tuple(integration(level) for level in levels)
    max_depth = len(levels) - 1
    depth = jnp.clip(-jnp.log2(jnp.maximum(cone_diameter, 1.0e-12)), 0.0, max_depth)
    coarse = jnp.floor(depth).astype(jnp.int32)
    fraction = depth - coarse
    coarse_t = lax.switch(coarse, branches)
    return lax.cond((coarse < max_depth) & (fraction >= 1.0e-6),
                    lambda: coarse_t + fraction * (lax.switch(coarse + 1, branches) - coarse_t),
                    lambda: coarse_t)


def overlap_log_ratio(first, second, axis, side):
    """Finest-level neighbouring face beta from native hexprojection::overlapLogRatio."""
    first, second = jnp.asarray(first), jnp.asarray(second)
    axis = index(axis)
    if (axis not in (0, 1, 2) or first.shape != second.shape or first.ndim != 4
            or len(set(first.shape[:3])) != 1 or first.shape[0] < 1 or first.shape[-1] not in (3, 4)):
        raise ValueError("HEX neighbour cells need matching cubic grids and an xyz axis")
    length = side / first.shape[0]
    trans_a = jnp.exp(-jnp.sum(first[..., axis] * length, axis=axis))
    trans_b = jnp.exp(-jnp.sum(second[..., axis] * length, axis=axis))
    gap_a, gap_b = trans_a.mean(), trans_b.mean()
    valid = (gap_a >= 1.e-12) & (gap_b >= 1.e-12)
    joint = jnp.maximum((trans_a * trans_b).mean(), 1.e-30)
    beta = jnp.log(joint) - jnp.log(jnp.where(valid, gap_a, 1.0)) - jnp.log(jnp.where(valid, gap_b, 1.0))
    return jnp.where(valid, beta, 0.0)
