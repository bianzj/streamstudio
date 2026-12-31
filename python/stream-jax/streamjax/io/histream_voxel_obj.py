"""Place stream-engine local OBJ voxelization in a finite world grid."""
from __future__ import annotations

from itertools import product

import numpy as np


def _local_indices(points, cells, lower, shape, sorted_keys, order):
    """Resolve sparse local integer coordinates to rows in the mesh's area/normal table."""
    inside = np.all((points >= lower) & (points < lower + shape), axis=-1)
    keys = np.ravel_multi_index((points - lower).T, shape, mode="clip")
    found = np.minimum(np.searchsorted(sorted_keys, keys), len(cells) - 1)
    return np.where(inside & (sorted_keys[found] == keys), order[found], -1)


# 返回旋转后入选的世界体元坐标及其局部索引。
def _rotated_cells(cells, instance, grid_shift, world_shape, solid):
    lower = cells.min(axis=0)
    shape = cells.max(axis=0) + 1 - lower
    keys = np.ravel_multi_index((cells - lower).T, shape)
    order = np.argsort(keys)
    sorted_keys = keys[order]
    corners = lower + np.asarray(list(product((0, 1), repeat=3))) * shape
    mapped = instance.scale * (corners @ instance.rotation.T)
    # Native diagonal repairs may originate up to one cell outside the scene.
    first = np.maximum(np.floor(mapped.min(axis=0)).astype(int), -grid_shift - 1)
    stop = np.minimum(np.ceil(mapped.max(axis=0)).astype(int), world_shape - grid_shift + 1)
    if np.any(first >= stop):
        return np.empty((0, 3), dtype=int), np.empty(0, dtype=int)

    # 用预排序的键将局部坐标映射回 OBJ 单元。
    def lookup(points):
        local = np.floor((points @ instance.rotation) / instance.scale).astype(int)
        return _local_indices(local, cells, lower, shape, sorted_keys, order)

    picked_layers, index_layers = [], []
    # Native world iteration is y,z,x, which also sets repair tie order.
    x, z = np.meshgrid(np.arange(first[0], stop[0]), np.arange(first[2], stop[2]))
    for y in range(first[1], stop[1]):
        world = np.column_stack((x.ravel(), np.full(x.size, y), z.ravel()))
        matches = lookup(world + 0.5)
        valid = matches >= 0
        picked_layers.append(world[valid])
        index_layers.append(matches[valid])
    picked = np.concatenate(picked_layers)
    indices = np.concatenate(index_layers)
    if not solid or not len(picked):
        return picked, indices
    picked, indices = list(map(tuple, picked)), list(indices)
    occupied = set(picked)
    offsets = np.asarray(list(product((.25, .75), repeat=3)))[:, ::-1]
    for origin, origin_index in zip(picked.copy(), indices.copy(), strict=True):
        for a, b in ((0, 1), (0, 2), (1, 2)):
            for signs in range(4):
                first_step, second_step = np.zeros(3, int), np.zeros(3, int)
                first_step[a] = -1 if signs & 1 else 1
                second_step[b] = -1 if signs & 2 else 1
                side_a = tuple(origin + first_step)
                side_b = tuple(origin + second_step)
                if (tuple(origin + first_step + second_step) not in occupied or
                        side_a in occupied or side_b in occupied):
                    continue
                samples = [lookup(np.asarray(side) + offsets) for side in (side_a, side_b)]
                hits = [rows[rows >= 0] for rows in samples]
                chosen = int(len(hits[1]) > len(hits[0]))
                new_cell = (side_a, side_b)[chosen]
                picked.append(new_cell)
                indices.append(hits[chosen][0] if len(hits[chosen]) else origin_index)
                occupied.add(new_cell)
    return np.asarray(picked, dtype=int).reshape(-1, 3), np.asarray(indices, dtype=int)


def exterior_obj_cells(cells, instances, grid_origin, shape, spacing):
    """Return integer world-grid cells outside the lookup domain for partly clipped, translation-only
    foliage instances.
    """
    exterior = []
    for instance in instances:
        if instance.scale != 1 or not np.array_equal(instance.rotation, np.eye(3)):
            continue
        shift = np.rint((instance.origin - grid_origin) / spacing).astype(int)
        positioned = cells + shift
        keep = np.all((positioned >= (0, 1, 0)) & (positioned < shape), axis=1)
        # A fully clipped placement has no geometry in the native TLAS.
        if keep.any() and not keep.all():
            exterior.append(positioned[~keep])
    return np.unique(np.concatenate(exterior), axis=0) if exterior else np.empty((0, 3), dtype=int)


def place_obj_voxels(cells, areas, normals, instances, grid_origin, shape, spacing, solid):
    """Place sparse local XYZ cells in the project grid. Return flat physical indices, accumulated area
    contributions and normals.
    """
    world_cells, world_areas, world_normals = [], [], []
    for instance in instances:
        shift = np.rint((instance.origin - grid_origin) / spacing).astype(int)
        if instance.scale == 1 and np.array_equal(instance.rotation, np.eye(3)):
            positions = cells + shift
            rows = np.arange(len(cells))
        else:
            offsets, rows = _rotated_cells(cells, instance, shift, np.asarray(shape), solid)
            positions = offsets + shift
        # The extra bottom layer belongs to the background terrain. Native OBJ
        # placement is clipped to voxel IDs with height >= 0.
        keep = np.all((positions >= (0, 1, 0)) & (positions < shape), axis=1)
        positions, rows = positions[keep], rows[keep]
        world_cells.append(np.ravel_multi_index(positions.T, shape))
        world_areas.append(areas[rows] / max(instance.scale, 1.e-6))
        world_normals.append(normals[rows] @ instance.rotation.T)
    # An overlap keeps the normal of the first instance and adds leaf density.
    unique, first, inverse = np.unique(np.concatenate(world_cells), return_index=True, return_inverse=True)
    return (unique, np.bincount(inverse, weights=np.concatenate(world_areas), minlength=len(unique)),
            np.concatenate(world_normals)[first])
