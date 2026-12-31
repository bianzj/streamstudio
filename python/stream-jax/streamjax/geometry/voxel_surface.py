"""Optional sparse per-cell surface triangles for VoxelRT camera paths."""
from __future__ import annotations

from collections.abc import Mapping
from math import prod
from operator import index
from typing import NamedTuple

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

from streamjax.geometry.triangle_rays import _intersections, triangle_geometry


class VoxelSurfaceMesh(NamedTuple):
    """World triangles with per-facet material IDs and sparse cell lookup.

    Cell and facet indices are zero-based. `cell_row == -1` keeps the
    original box for that cell. A mapped row with no faces is an empty
    detailed surface cell. Material -1 uses the cell's base material.
    """
    vertices: jax.Array
    material_id: jax.Array
    cell_row: jax.Array
    row_facets: jax.Array


def prepare_voxel_surfaces(vertices, material_id, cell_faces: Mapping, grid_shape, *, max_entries=8_000_000):
    """Pack sparse voxel-to-triangle lists in C-order x/y/z.

    Each triangle can be listed in every cell it intersects. This also
    accepts the sparse cell lists from an upstream voxel geometry exporter.
    """
    shape = tuple(index(v) for v in grid_shape)
    if len(shape) != 3 or min(shape) < 1:
        raise ValueError("voxel surface grid must have three positive axes")
    vertices = np.asarray(vertices)
    if vertices.ndim != 3 or vertices.shape[1:] != (3, 3) or not len(vertices) or not np.isfinite(vertices).all():
        raise ValueError("voxel surface vertices need nonempty finite [facet, vertex, xyz]")
    material = np.broadcast_to(np.asarray(material_id), (len(vertices),))
    if not np.issubdtype(material.dtype, np.integer) or np.any(material < -1) or np.any(material > np.iinfo(np.int32).max):
        raise ValueError("voxel surface materials must be integer IDs or -1")
    row = np.full(prod(shape), -1, dtype=np.int32)
    records = []
    for cell, faces in cell_faces.items():
        cell = np.ravel_multi_index(cell, shape) if isinstance(cell, tuple) else index(cell)
        if not 0 <= cell < row.size or row[cell] != -1:
            raise ValueError(f"invalid or duplicate voxel surface cell {cell}")
        facets = tuple(dict.fromkeys(map(index, faces)))
        if any(facet < 0 or facet >= len(vertices) for facet in facets):
            raise ValueError(f"voxel surface cell {cell} refers to an unavailable triangle")
        row[cell] = len(records)
        records.append(facets)
    width = max(1, max((len(faces) for faces in records), default=0))
    if max_entries is not None and max(1, len(records)) * width > max_entries:
        raise ValueError("voxel surface candidate table exceeds max_entries")
    candidates = np.full((max(1, len(records)), width), -1, dtype=np.int32)
    for i, faces in enumerate(records):
        candidates[i, :len(faces)] = faces
    return VoxelSurfaceMesh(jnp.asarray(vertices), jnp.asarray(material, dtype=jnp.int32), jnp.asarray(row),
                            jnp.asarray(candidates))


def load_voxel_surfaces(path, grid_shape, *, max_entries=8_000_000):
    """Read decoded sparse voxel surfaces in an NPZ exchange file.

    Fields are vertices, material_id, cells, offsets and facets. The
    offsets delimit each cell's slice of the concatenated facet IDs.
    """
    with np.load(path, allow_pickle=False) as source:
        vertices, material, cells, offsets, facets = (
            source[key] for key in ("vertices", "material_id", "cells", "offsets", "facets"))
    if (cells.ndim != 1 or facets.ndim != 1 or offsets.shape != (len(cells) + 1,)
            or not np.issubdtype(offsets.dtype, np.integer) or offsets[0] != 0
            or offsets[-1] != len(facets) or np.any(offsets[1:] < offsets[:-1])):
        raise ValueError("invalid sparse voxel surface offsets")
    cell_faces = {index(cell): facets[left:right] for cell, left, right in zip(cells, offsets[:-1], offsets[1:], strict=True)}
    if len(cell_faces) != len(cells):
        raise ValueError("voxel surface exchange contains duplicate cells")
    return prepare_voxel_surfaces(vertices, material, cell_faces, grid_shape, max_entries=max_entries)


def voxel_surface_hits(mesh, track, grid_shape, grid_origin, spacing, origin, direction, material_count,
                       periodic_axes, epsilon, normals):
    """Return four arrays indexed by segment for one normalized world ray.

    The first mask marks cells with mapped geometry. The second marks actual
    triangle hits there. Material ID and ray-facing normal apply at hits only.
    A hit material of -1 inherits the backing voxel material.
    """
    flat = jnp.maximum(track.linear_indices, 0)
    rows = mesh.cell_row[flat]
    detailed = track.valid & (rows >= 0)
    # Use segment-local origins to keep the near-face comparison accurate.
    start = origin + track.entry[:, None] * direction
    midpoint = origin + track.midpoints[:, None] * direction
    center = grid_origin + (track.indices + 0.5) * spacing
    period = jnp.asarray(grid_shape) * spacing
    translation = jnp.where(jnp.asarray(periodic_axes), jnp.rint((midpoint - center) / period) * period, 0.0)
    local = start - translation
    tolerance = epsilon * jnp.maximum(jnp.max(spacing), track.lengths)
    capacity = mesh.row_facets.shape[1]
    width = min(16, capacity)
    blocks = (capacity + width - 1) // width
    i = jnp.arange(flat.size)

    # 比较当前候选与最近表面，连同距离一起更新面号和朝向。
    def visit(block, accepted):
        slot = block * width + jnp.arange(width)
        ids = mesh.row_facets[jnp.maximum(rows, 0)[:, None], jnp.minimum(slot, capacity - 1)]
        ids_safe = jnp.maximum(ids, 0)
        triangles = mesh.vertices[ids_safe].astype(local.dtype)
        anchor = triangles[..., 0, :]
        t, _, front, hit = _intersections(anchor, triangles[..., 1, :] - anchor, triangles[..., 2, :] - anchor,
                                            local[:, None, :], direction, epsilon)
        mat = mesh.material_id[ids_safe]
        hit &= detailed[:, None] & (ids >= 0) & (slot < capacity) & (mat >= -1) & (mat < material_count)
        hit &= (t >= -tolerance[:, None]) & (t <= (track.lengths + tolerance)[:, None])
        distance = jnp.where(hit, t, jnp.inf)
        candidate = jnp.argmin(distance, axis=-1)
        new_dist = distance[i, candidate]
        old_dist, old_face, old_front = accepted
        take = new_dist < old_dist
        return (jnp.where(take, new_dist, old_dist), jnp.where(take, ids_safe[i, candidate], old_face),
                jnp.where(take, front[i, candidate], old_front))

    misses = (jnp.full_like(track.lengths, jnp.inf), jnp.zeros_like(i, dtype=mesh.row_facets.dtype),
              jnp.ones_like(detailed))
    distance, face, front = lax.fori_loop(0, blocks, visit, misses)
    normal = normals[face] * jnp.where(front[:, None], 1.0, -1.0)
    return detailed, jnp.isfinite(distance), mesh.material_id[face], normal


def voxel_surface_normals(mesh, dtype):
    """Return one unit winding normal per triangle; degenerate faces have zero normal."""
    return triangle_geometry(jnp.asarray(mesh.vertices, dtype=dtype)).normal
