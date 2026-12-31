"""Resolve VoxelEB leaf planes, generated building faces and the final escape flight."""
from typing import NamedTuple

import jax.numpy as jnp
from jax import lax

from .voxel_rt import _backing_cell, resolve_surface_index


class ProxyWeights(NamedTuple):
    """Per-event source IDs and attenuation weights, followed by the final flight to the boundary."""
    volume_id: object
    volume: object
    surface_id: object
    surface: object
    surface_normal: object
    tail: object
    last_leaf: object
    escape: object
    volume_support: object


# 将代理面查询映射到线性索引并返回有效标记。
def _lookup(grid, point):
    index = jnp.floor(point).astype(jnp.int32)
    valid = jnp.all((index >= 0) & (index < jnp.asarray(grid.shape)), axis=-1)
    index = jnp.clip(index, 0, jnp.asarray(grid.shape) - 1)
    flat = (index[..., 0] * grid.shape[1] + index[..., 1]) * grid.shape[2] + index[..., 2]
    return flat, valid


def _exterior_hit(cells, start, slope, near):
    """Nearest still-instanced OBJ plane after leaving the finite-domain lookup."""
    centres = cells + 0.5
    direction = jnp.where(slope != 0., slope, 1.)
    distance = (centres - start) / direction
    point = start + distance[..., None] * slope
    allowed = (jnp.abs(slope) > 1.e-9) & (distance > near) & jnp.all(jnp.abs(point-centres[:, None, :]) <= .5, axis=-1)
    values = jnp.where(allowed, distance, jnp.inf)
    index = jnp.argmin(values)
    return jnp.min(values), index % 3


def proxy_weights(prepared, receiver, origin, direction, track, cells, depth, *, skip_own):
    """Gather volume and opaque sources at 0.05 cell behind/ahead of each hit.

    IDs index the prepared state table. Hit selection and plane ordering are
    discrete. Extinction derivatives propagate through the selected segments.
    The shortwave gather skips the receiver's own surface; longwave includes it.
    """
    grid = prepared.grid
    ray_start = (origin - grid.origin) / grid.spacing
    slope = direction / grid.spacing
    moving = jnp.abs(slope) > 1.e-9
    extent = jnp.asarray(grid.shape)
    mid = track.indices + 0.5
    span = jnp.maximum(track.lengths, 1.e-20)
    to_plane = (mid - ray_start) / jnp.where(moving, slope, 1.)
    # The SW gather starts at 1e-5 voxel units. Its LW counterpart uses .01.
    near = (1.e-5 if skip_own else .01) * jnp.min(grid.spacing)
    # Distances are in metres. OBJ leaf BLASes contain three crossed planes;
    # native primitive foliage supplies the face at the end of a cell instead.
    active = grid.active[cells] & track.valid
    leaf = active & ~grid.opaque[cells]
    midplane = prepared.leaf_midplanes[cells] if prepared.leaf_midplanes is not None else jnp.zeros_like(leaf)
    planes = (leaf & midplane)[:, None] & moving & (to_plane >= track.entry[:, None]) & (to_plane <= track.exit[:, None])
    owners = track.indices
    entered = jnp.where(slope > 0., owners, owners + 1.)
    entry_times = jnp.where(moving, (entered - ray_start) / jnp.where(moving, slope, 1.), -jnp.inf)
    face_axis = jnp.argmax(entry_times, axis=-1)
    opaque = grid.opaque[cells] & active
    first_solid = opaque & ~jnp.concatenate((jnp.zeros_like(opaque[:1]), opaque[:-1]))
    if grid.first_face is not None:
        backing = _backing_cell(grid, cells)
        generated = opaque & (grid.first_face[backing] >= 0)
        previous_generated = jnp.concatenate((jnp.zeros_like(generated[:1]), generated[:-1]))
        # Native generated walls retain their internal grid planes. The top
        # layer has its roof mesh one cell above the final occupied layer.
        has_entry_plane = (face_axis != 1) | (slope[1] > 0.) | previous_generated
        # The side wall also produces an intersection on exit into air. Its
        # 0.05-cell forward lookup can land in soil at a building foot.
        exiting_wall = previous_generated & track.valid & ((face_axis != 1) | opaque)
        first_solid = (first_solid & ~generated) | (generated & has_entry_plane) | exiting_wall
    edge = first_solid | (leaf & ~midplane)
    edge_time = jnp.where(first_solid, track.entry, track.exit)
    times = jnp.column_stack((jnp.where(planes, to_plane, jnp.inf), jnp.where(edge, edge_time, jnp.inf)))
    axes = jnp.column_stack((jnp.broadcast_to(jnp.arange(3), to_plane.shape), face_axis))
    # Sort within each DDA segment. The segments themselves arrive in order.
    order = jnp.argsort(times, axis=-1)
    times = jnp.take_along_axis(times, order, axis=1)
    axes = jnp.take_along_axis(axes, order, axis=1)
    tau_end = jnp.cumsum(depth)
    fraction = jnp.clip((jnp.where(jnp.isfinite(times), times, track.exit[:,None])-track.entry[:, None])/span[:, None], 0., 1.)
    event_tau = ((tau_end-depth)[:,None] + fraction*depth[:,None]).ravel()
    times, axes = times.ravel(), axes.ravel()
    physical_tile = jnp.floor_divide(owners, extent) * extent
    shift = jnp.repeat(physical_tile * jnp.array([1,0,1]), 4, axis=0)
    if prepared.exterior_leaf_cells is not None and not prepared.periodic_traversals:
        ghost, axis = _exterior_hit(prepared.exterior_leaf_cells, ray_start, slope, near)
        times = jnp.r_[times, ghost]
        axes = jnp.r_[axes, axis]
        shift = jnp.vstack((shift, jnp.zeros(3, dtype=shift.dtype)))
        event_tau = jnp.r_[event_tau, tau_end[-1]]

    # 只在接受命中时更新最近的交点时刻。
    def accept(last, time):
        hit = jnp.isfinite(time) & (time - last >= near)
        return jnp.where(hit, time, last), hit

    _, hit = lax.scan(accept, jnp.asarray(0., dtype=times.dtype), times)
    positions = ray_start + jnp.where(hit, times, 0.)[:,None]*slope - shift
    behind, in_back = _lookup(grid, positions - .05 * direction)
    ahead, in_front = _lookup(grid, positions + .05 * direction)
    normal = jnp.eye(3, dtype=direction.dtype)[axes] * -jnp.sign(direction[axes, None])
    mesh_normal = normal
    if grid.first_face is not None:
        between_walls = in_back & in_front & (grid.first_face[behind] >= 0) & (grid.first_face[ahead] >= 0)
        # Internal triangles retain their mesh winding. The scattering BRDF
        # faces the receiver, but state lookup uses the original hit normal.
        winding = jnp.eye(3, dtype=direction.dtype)[axes] * jnp.asarray((-1., 1., 1.), dtype=direction.dtype)
        mesh_normal = jnp.where(between_walls[:, None], winding, normal)
    ahead = resolve_surface_index(grid, ahead, mesh_normal)
    surface = in_front & grid.opaque[ahead] & hit
    if skip_own:
        if grid.first_face is None:
            surface &= ahead != receiver
        else:
            receiver_is_roof = prepared.face_id[receiver] == 5
            same_instance = (prepared.face_id[ahead] == 5) == receiver_is_roof
            surface &= (_backing_cell(grid, ahead) != _backing_cell(grid, receiver)) | ~same_instance
    # A geometrical hit outside the sparse medium still starts a new flight.
    last_tau = lax.associative_scan(jnp.maximum, jnp.where(hit, event_tau, 0.))
    before = jnp.concatenate((jnp.zeros_like(last_tau[:1]), last_tau[:-1]))
    volume = hit & in_back & grid.active[behind] & ~grid.opaque[behind]
    interaction = jnp.where(volume, jnp.maximum(event_tau - before, 0.), 0.)
    accumulated = jnp.cumsum(interaction)
    throughput = jnp.exp(-accumulated)
    cutoff = volume & (throughput < .01)
    finished = (jnp.cumsum((cutoff | surface).astype(jnp.int32)) - (cutoff | surface)) > 0
    surface &= ~finished & ~cutoff
    incident = jnp.exp(-(accumulated-interaction))
    volume_weight = jnp.where(finished, 0., incident * -jnp.expm1(-interaction))
    surface_weight = jnp.where(surface, throughput, 0.)
    to_boundary = jnp.where(jnp.any(surface | cutoff) | track.truncated, 0., throughput[-1])
    remainder = jnp.maximum(tau_end-jnp.maximum(tau_end-depth, last_tau[-1]), 0.)
    tail_end = jnp.cumsum(remainder)
    tail = to_boundary*jnp.exp(-(tail_end-remainder)) * -jnp.expm1(-remainder)
    last = jnp.max(jnp.where(volume & ~finished, jnp.arange(volume.size), -1))
    last_leaf = jnp.where(last >= 0, behind[jnp.maximum(last, 0)], receiver)
    return ProxyWeights(behind, volume_weight, ahead, surface_weight, normal[jnp.argmax(surface_weight)],
                        tail, last_leaf, to_boundary*jnp.exp(-tail_end[-1]), volume & ~finished)
