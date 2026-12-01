"""Prepare fixed-resolution HEX extinction for world-space OBJ foliage."""
from __future__ import annotations

from itertools import product
from typing import NamedTuple

import numpy as np

from streamjax.geometry.voxel_hex import VoxelHex
from streamjax.geometry.voxel_hex_lod import VoxelHexLOD
from streamjax.io.histream_geometry import clip_polygon


class HexMaterialMix(NamedTuple):
    """Original material slots and the native integer weights for each mix."""

    slots: np.ndarray
    primary_count: np.ndarray


def _projected_mask(polygon, sample_n):
    """Rasterize one cell-local convex projection at sample centres. Pack the coverage bits for exact
    mask unions.
    """
    low = np.maximum(0, np.ceil(polygon.min(axis=0) * sample_n - .5).astype(int))
    high = np.minimum(sample_n - 1, np.floor(polygon.max(axis=0) * sample_n - .5).astype(int))
    if np.any(low > high):
        return 0
    u, v = [(np.arange(start, stop + 1, dtype=np.float32) + .5) / sample_n
            for start, stop in zip(low, high)]
    points = np.stack(np.meshgrid(u, v), axis=-1)
    edges = np.roll(polygon, -1, axis=0) - polygon
    offset = points[..., None, :] - polygon
    cross = edges[:, 0] * offset[..., 1] - edges[:, 1] * offset[..., 0]
    positive, negative = np.any(cross > 1e-7, axis=-1), np.any(cross < -1e-7, axis=-1)
    result = np.zeros((sample_n, sample_n), dtype=bool)
    result[low[1]:high[1] + 1, low[0]:high[0] + 1] = positive ^ negative
    return int.from_bytes(np.packbits(result, bitorder="little").tobytes(), "little")


def prepare_hex_foliage(triangles, active, origin, side, *, sample_n=64):
    """Return leaf area density, axial extinction factors and shared-face beta.

    Triangles already have their instance transforms. The active grid defines
    the regular occupancy cells that accept foliage. Projection masks are
    sparse over those cells and combined before evaluating the log gaps.
    """
    return prepare_hex_scene(((0, triangles, None),), active, origin, side, sample_n=sample_n)[0]


def prepare_hex_scene(parts, active, origin, side, *, sample_n=64):
    """Aggregate geometry and category coverage before selecting the native top two."""
    active = np.asarray(active, dtype=bool)
    if active.ndim != 3 or side <= 0 or sample_n <= 0:
        raise ValueError("HEX foliage requires a 3D occupancy grid, positive cell size and sampling resolution")
    density = np.zeros(active.shape, dtype=np.float64)
    masks = {}
    categories = {}
    cap = np.asarray(active.shape) - 1
    origin = np.asarray(origin, dtype=np.float32)
    shape = active.shape
    for category, triangles, eligible in parts:
        eligible = None if eligible is None else set(map(int, eligible))
        for triangle in (np.asarray(triangles, dtype=np.float32) - origin) / np.float32(side):
            lower = np.maximum(0, np.floor(triangle.min(axis=0)).astype(int))
            upper = np.minimum(cap, np.floor(triangle.max(axis=0)).astype(int))
            for cell in product(*(range(lo, hi + 1) for lo, hi in zip(lower, upper))):
                if not active[cell]:
                    continue
                if eligible is not None and np.ravel_multi_index(cell, shape) not in eligible:
                    continue
                corner = np.asarray(cell, dtype=np.float32)
                polygon = clip_polygon(triangle, corner, corner + 1.) - corner
                if len(polygon) < 3:
                    continue
                area_axes = .5 * np.abs(np.cross(polygon[1:-1] - polygon[0], polygon[2:] - polygon[0]).sum(axis=0))
                area = np.linalg.norm(area_axes)
                if area <= 0.:
                    continue
                density[cell] += area / side
                angles = masks.setdefault(cell, [0, 0, 0])
                per_cell = categories.setdefault(cell, {})
                category_masks, projected_area = per_cell.setdefault(category, ([0, 0, 0], np.zeros(3)))
                projected_area += area_axes
                for axis, plane in enumerate(((1, 2), (0, 2), (0, 1))):
                    mask = _projected_mask(np.clip(polygon[:, plane], 0., 1.), sample_n)
                    angles[axis] |= mask
                    category_masks[axis] |= mask

    axis_q = np.zeros((*active.shape, 3), dtype=np.float32)
    faces = np.zeros((*active.shape, 6), dtype=np.float32)
    samples = sample_n**2
    floor = .5 / samples
    gaps = {cell: np.asarray([1. - mask.bit_count() / samples for mask in planes]) for cell, planes in masks.items()}
    for cell, gap in gaps.items():
        axis_q[cell] = -np.log(np.maximum(gap, floor)) / (density[cell] * side)
        for axis in range(3):
            neighbour = tuple(value + (axis == axis_id) for axis_id, value in enumerate(cell))
            if neighbour not in gaps or gap[axis] <= 0. or gaps[neighbour][axis] <= 0.:
                continue
            first, second = gap[axis], gaps[neighbour][axis]
            blocked = (masks[cell][axis] | masks[neighbour][axis]).bit_count()
            joint = np.clip(1. - blocked / samples, max(floor**2, first + second - 1.), min(first, second))
            beta = np.log(joint / (first * second))
            faces[cell][2 * axis + 1] = beta
            faces[neighbour][2 * axis] = beta
    mix_indices = np.full(shape, -1, dtype=np.int32)
    mixtures = {}
    for cell in sorted(categories):
        records = categories[cell]
        if len(records) == 1:
            continue
        coverage = np.asarray([[mask.bit_count() for mask in planes] for planes, _ in records.values()],
                              dtype=np.float64)
        total = coverage.sum(axis=0)
        union = (1. - gaps[cell]) * samples
        contributions = np.sum(coverage * union / np.where(total > 0., total, 1.), axis=1)
        if contributions.sum() <= 1e-12:
            contributions = np.asarray([area.sum() for _, area in records.values()])
        if contributions.sum() <= 1e-12:
            contributions = np.ones(len(records))
        order = np.argsort(-contributions, kind="stable")[:2]
        first, second = (tuple(records)[i] for i in order)
        count = int(np.floor(1024 * contributions[order[0]] / contributions[order].sum() + .5))
        mix_indices[cell] = mixtures.setdefault((first, second, count), len(mixtures))
    mixes = None
    if mixtures:
        definitions = np.asarray(tuple(mixtures), dtype=np.int32)
        mixes = HexMaterialMix(definitions[:, :2], definitions[:, 2])
    return VoxelHex(density.astype(np.float32), axis_q, faces), mix_indices, mixes


def load_hex_lod(path, medium, side, cone=None):
    """Read native HEX_LOD_V1. Map file (north, up, east) to grid (north, up + 1, east)
    for the synthetic ground layer. Each level stores [root, x, y, z, 4] axial extinction and
    density.
    """
    with open(path, encoding="utf-8-sig") as source:
        fields = (value for line in source for value in line.split())
        magic, cell_size, count, roots = (next(fields, "") for _ in range(4))
        cell_size, count, roots = float(cell_size), int(count), int(roots)
        hex_cells = medium.density > 0.
        if (magic != "HEX_LOD_V1" or not np.isfinite(cell_size) or abs(cell_size - side) > 1e-5
                or not 1 <= count <= 6 or roots != np.count_nonzero(hex_cells) or not 1 <= roots <= 100_000):
            raise ValueError("invalid HEX_LOD_V1 header, root count or cubic cell size")
        sizes = tuple(int(next(fields, "0")) for _ in range(count))
        if sizes != tuple(2**level for level in range(count)) or roots * sum(n**3 for n in sizes) >= 16_000_000:
            raise ValueError("HEX LOD subdivisions must double from 1 and fit the native index capacity")

        shape = medium.density.shape
        root_index = np.full(shape, -1, dtype=np.int32)
        tables = tuple(np.empty((roots, n, n, n, 4), dtype=np.float32) for n in sizes)
        for row in range(roots):
            north, up, east = (int(next(fields, "")) for _ in range(3))
            # JAX represents the solid ground in an extra first vertical cell.
            cell = north, up + 1, east
            if (any(not 0 <= value < limit for value, limit in zip(cell, shape, strict=True))
                    or not hex_cells[cell] or root_index[cell] >= 0):
                raise ValueError("HEX LOD root is duplicate or absent in prepared geometry")
            root_index[cell] = row
            for table, n in zip(tables, sizes, strict=True):
                data = np.fromiter((float(next(fields, "nan")) for _ in range(4 * n**3)), np.float32, count=4 * n**3)
                if not np.isfinite(data).all() or np.any(data < 0.):
                    raise ValueError("invalid HEX LOD child density or extinction")
                table[row] = data.reshape(n, n, n, 4)
        if next(fields, None) is not None:
            raise ValueError("unexpected trailing HEX LOD data")

    finest = tables[-1]
    faces = np.zeros((*shape, 6), dtype=np.float32)
    cells = np.argwhere(hex_cells)
    for axis in range(3):
        ray_gap = np.exp(-np.sum(finest[..., axis], axis=axis + 1, dtype=np.float64) * (side / sizes[-1]))
        gap = ray_gap.mean(axis=(1, 2))
        upper = cells.copy()
        upper[:, axis] += 1
        inside = upper[:, axis] < shape[axis]
        before, after = cells[inside].T, upper[inside].T
        mapped = root_index[tuple(after)] >= 0
        before, after = tuple(before[:, mapped]), tuple(after[:, mapped])
        first, second = root_index[before], root_index[after]
        valid = (gap[first] >= 1e-12) & (gap[second] >= 1e-12)
        joint = np.maximum(np.mean(ray_gap[first] * ray_gap[second], axis=(1, 2)), 1e-30)
        beta = np.log(joint) - np.log(np.where(valid, gap[first], 1.)) - np.log(np.where(valid, gap[second], 1.))
        faces[(*before, 2*axis + 1)] = np.where(valid, beta, 0.)
        faces[(*after, 2*axis)] = np.where(valid, beta, 0.)
    density = np.zeros_like(medium.density)
    density[hex_cells] = tables[0][root_index[hex_cells], 0, 0, 0, 3]
    axial = np.zeros_like(medium.axis_q)
    axial[hex_cells] = tables[0][root_index[hex_cells], 0, 0, 0, :3]
    return VoxelHexLOD(root_index, tables, cone), VoxelHex(density, axial, faces)
