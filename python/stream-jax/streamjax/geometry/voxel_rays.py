"""Metric ray segments through an axis-aligned voxel grid with optional repeats."""
from __future__ import annotations

from math import prod
from operator import index
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax


class VoxelPaths(NamedTuple):
    """Fixed-size segments ordered from ray entry to exit."""

    indices: jnp.ndarray
    linear_indices: jnp.ndarray
    lengths: jnp.ndarray
    entry: jnp.ndarray
    exit: jnp.ndarray
    valid: jnp.ndarray
    truncated: jnp.ndarray

    @property
    def midpoints(self):
        """Ray distances at the centers of the segments, in metres."""
        return self.entry + 0.5 * self.lengths


# 返回归一化方向以及有限且非零的有效标记。
def _unit_direction(direction):
    finite = jnp.all(jnp.isfinite(direction), axis=-1)
    direction = jnp.where(finite[..., None], direction, 0.0)
    scale = jnp.max(jnp.abs(direction), axis=-1)
    nonzero = scale > 0.0
    scaled = direction / jnp.where(nonzero, scale, 1.0)[..., None]
    squared = jnp.sum(scaled * scaled, axis=-1)
    norm = jnp.sqrt(jnp.where(nonzero, squared, 1.0))
    return scaled / norm[..., None], finite & nonzero


# 求射线的盒内区间、入射面和轴平行约束。
def _box_interval(origin, direction, moving, box_size, bounded, near, far):
    safe_direction = jnp.where(moving, direction, 1.0)
    low_face = -origin / safe_direction
    high_face = (box_size - origin) / safe_direction
    crosses = moving & bounded
    first_face = jnp.where(crosses, jnp.minimum(low_face, high_face), -jnp.inf)
    last_face = jnp.where(crosses, jnp.maximum(low_face, high_face), jnp.inf)
    parallel_inside = jnp.all(~bounded | moving | ((origin >= 0.0) & (origin < box_size)), axis=-1)
    start = jnp.maximum(jnp.max(first_face, axis=-1), near)
    stop = jnp.minimum(jnp.min(last_face, axis=-1), far)
    return start, stop, first_face, parallel_inside


def voxel_paths(origins, directions, grid_shape, grid_origin, spacing, *, max_steps=None,
                t_min=0.0, t_max=None, periodic_axes=(False, False, False)) -> VoxelPaths:
    """Walk broadcastable world-space ``[..., 3]`` rays in a regular grid.

    Coordinates and indices are ``x, y, z``, with ``y`` up. ``grid_origin`` is
    the low corner of cell zero. ``spacing`` is a cell width in metres or a
    vector of three widths. Directions need not be unit vectors. Distances
    and near/far clipping limits are in metres along the normalized ray.

    A ray parallel to a grid face belongs to the cell on the positive side
    of that face. A ray starting on a face and crossing it starts in the cell
    it enters. Edge and corner crossings advance all tied axes together.
    Tangent contacts and zero or nonfinite rays give no segments. Derivatives
    of entry, exit and length apply within a fixed cell sequence. Cell IDs,
    face ties and validity masks change discretely at crossings.

    The output has ``[..., step, 3]`` coordinates and ``[..., step]`` fields.
    Flat indices address arrays stored as ``[x, y, z]`` in C order. Invalid
    slots have index ``-1``, zero length and zero distances. ``truncated``
    indicates a positive interval left after filling the output capacity.
    ``grid_shape`` and ``max_steps`` are static under JIT. By default the
    capacity is the sum of the three grid dimensions minus two.

    Static ``periodic_axes`` repeats the selected axes, typically ``(True,
    False, True)``. Wrapped indices still address the original grid. Distances
    remain continuous across copies. Supply a finite ``t_max`` or an explicit
    ``max_steps`` for repeated grids. When only ``t_max`` is given, the default
    static capacity still applies and ``truncated`` reports any remaining path.
    """
    grid_shape = tuple(index(size) for size in grid_shape)
    if len(grid_shape) != 3 or min(grid_shape) < 1:
        raise ValueError("grid_shape must contain three positive dimensions")
    periodic_axes = tuple(bool(periodic) for periodic in periodic_axes)
    if len(periodic_axes) != 3:
        raise ValueError("periodic_axes must contain three x, y, z flags")
    repeats = any(periodic_axes)
    if repeats and max_steps is None and t_max is None:
        raise ValueError("periodic rays require a far clip or an explicit step capacity")
    steps = sum(grid_shape) - 2 if max_steps is None else index(max_steps)
    if steps < 0:
        raise ValueError("max_steps must be nonnegative")
    cell_count = prod(grid_shape)
    largest_index = max(cell_count - 1, max(grid_shape) + (steps if repeats else 0))
    wide_indices = largest_index > jnp.iinfo(jnp.int32).max
    index_dtype = jnp.int64 if wide_indices and jax.config.x64_enabled else jnp.int32
    if largest_index > jnp.iinfo(index_dtype).max:
        raise ValueError("the grid's flat indices require JAX 64-bit support")

    origins, directions, grid_origin, spacing = map(jnp.asarray, (origins, directions, grid_origin, spacing))
    near = jnp.asarray(t_min)
    far = jnp.asarray(jnp.inf if t_max is None else t_max)
    if origins.shape[-1:] != (3,) or directions.shape[-1:] != (3,):
        raise ValueError("ray origins and directions must end with three coordinates")
    if grid_origin.shape != (3,) or spacing.shape not in ((), (3,)):
        raise ValueError("grid_origin must have three coordinates and spacing must be scalar or length three")
    dtype = jnp.result_type(origins, directions, grid_origin, spacing, near, far, float)
    batch = jnp.broadcast_shapes(origins.shape[:-1], directions.shape[:-1], near.shape, far.shape)
    ray_shape = batch + (3,)
    origins = jnp.broadcast_to(origins.astype(dtype), ray_shape)
    directions = jnp.broadcast_to(directions.astype(dtype), ray_shape)
    spacing = jnp.broadcast_to(spacing.astype(dtype), (3,))
    near, far = jnp.broadcast_to(near.astype(dtype), batch), jnp.broadcast_to(far.astype(dtype), batch)

    bounds = jnp.asarray(grid_shape, dtype=index_dtype)
    periodic = jnp.asarray(periodic_axes)
    bounded = ~periodic
    box_size = bounds.astype(dtype)
    spacing_valid = jnp.isfinite(spacing) & (spacing > 0.0)
    grid_valid = jnp.all(spacing_valid & jnp.isfinite(grid_origin))
    safe_spacing = jnp.where(spacing_valid, spacing, 1.0)
    safe_origin = jnp.where(jnp.isfinite(grid_origin), grid_origin, 0.0)
    world_finite = jnp.all(jnp.isfinite(origins), axis=-1)
    origins = jnp.where(world_finite[..., None], origins, 0.0)
    origin = (origins - safe_origin) / safe_spacing
    origin_finite = jnp.all(jnp.isfinite(origin), axis=-1)
    origin = jnp.where(origin_finite[..., None], origin, 0.0)

    unit, direction_valid = _unit_direction(directions)
    velocity = unit / safe_spacing
    moving = velocity != 0.0
    velocity_valid = jnp.all(jnp.isfinite(velocity), axis=-1)
    velocity = jnp.where(velocity_valid[..., None], velocity, 0.0)
    moving = moving & velocity_valid[..., None]
    start, stop, first_face, parallel_inside = _box_interval(origin, velocity, moving, box_size, bounded, near, far)
    hit = (grid_valid & world_finite & origin_finite & direction_valid & velocity_valid & parallel_inside
           & jnp.isfinite(start) & (stop > start))
    start = jnp.where(hit, start, 0.0)

    positive = velocity > 0.0
    step_direction = positive.astype(index_dtype) - (velocity < 0.0).astype(index_dtype)
    safe_velocity = jnp.where(moving, velocity, 1.0)
    # Snap the entry face itself. Use distances from that point for DDA so a
    # large distance from the observer does not amplify ties inside the grid.
    advance = start[..., None] * velocity
    entry_point = origin + advance
    entry_face = jnp.where(positive, 0.0, box_size)
    entry_point = jnp.where(hit[..., None] & moving & (first_face == start[..., None]), entry_face, entry_point)
    clipped = jnp.clip(entry_point, 0.0, box_size)
    if repeats:
        wrapped = jnp.mod(jnp.mod(origin, box_size) + jnp.mod(advance, box_size), box_size)
        entry_point = jnp.where(periodic, wrapped, clipped)
    else:
        entry_point = clipped
    cell = jnp.where(velocity < 0.0, jnp.ceil(entry_point) - 1.0, jnp.floor(entry_point)).astype(index_dtype)

    # 只对不允许周期重复的轴执行边界检查。
    def inside(coord):
        return jnp.all(periodic | ((coord >= 0) & (coord < bounds)), axis=-1)

    far_face = jnp.where(positive, box_size, 0.0)
    box_length = jnp.min(jnp.where(moving & bounded, (far_face - entry_point) / safe_velocity, jnp.inf), axis=-1)
    limit = jnp.where(hit, jnp.minimum(box_length, far - start), 0.0)
    active = hit & inside(cell) & (limit > 0.0)
    if steps == 0:
        shape = batch + (0,)
        empty = jnp.zeros(shape, dtype=dtype)
        return VoxelPaths(jnp.empty(shape + (3,), dtype=index_dtype), jnp.empty(shape, dtype=index_dtype),
                          empty, empty, empty, jnp.empty(shape, dtype=bool), active)

    offsets = positive.astype(index_dtype)
    tie_epsilon = 4.0 * jnp.finfo(dtype).eps
    spacing_min = jnp.min(safe_spacing)
    ny, nz = grid_shape[1:]

    # 推进到下一体元，同时输出当前段长度、入口和出口信息。
    def step(carry, _):
        cell, position, active = carry
        crossing = jnp.where(moving, ((cell + offsets).astype(dtype) - entry_point) / safe_velocity, jnp.inf)
        face = jnp.min(crossing, axis=-1)
        end = jnp.maximum(position, jnp.minimum(face, limit))
        segment = jnp.where(active, end - position, 0.0)
        valid = active & (segment > 0.0)
        lookup = jnp.where(periodic, cell % bounds, cell) if repeats else cell
        coords = jnp.where(valid[..., None], lookup, -1)
        x, y, z = (lookup[..., axis] for axis in range(3))
        flat = jnp.where(valid, (x * ny + y) * nz + z, -1)
        enter = jnp.where(valid, start + position, 0.0)
        leave = jnp.where(valid, start + end, 0.0)

        continue_ray = active & (end < limit)
        nearest = jnp.where(continue_ray, face, 0.0)
        tolerance = tie_epsilon * jnp.maximum(jnp.abs(nearest), spacing_min)
        crossed = continue_ray[..., None] & moving & (crossing <= (nearest + tolerance)[..., None])
        next_cell = cell + jnp.where(crossed, step_direction, 0)
        next_active = continue_ray & inside(next_cell)
        return (next_cell, end, next_active), (coords, flat, segment, enter, leave, valid)

    (_, _, truncated), outputs = lax.scan(step, (cell, jnp.zeros(batch, dtype=dtype), active), None, length=steps)
    coords, *scalars = outputs
    return VoxelPaths(jnp.moveaxis(coords, 0, -2), *(jnp.moveaxis(values, 0, -1) for values in scalars), truncated)


voxel_rays = voxel_paths
