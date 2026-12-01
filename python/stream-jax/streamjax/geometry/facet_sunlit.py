"""Orthographic raster sampling of direct sunlight for prepared FacetEB scenes."""

from __future__ import annotations

import numpy as np


def projected_sunlit(vertices, direction, raster_size, jitter, radius_scale, radius_min, occluders=None):
    """Host preprocessing matching the native direct visibility projection.

    The regular subpixel offsets tile one finer raster. Stripes bound memory
    independently of its height. When supplied, occluders starts with the
    input triangles in their original order, followed by any periodic copies.
    The result has shape (central facet, 2) in winding-front, back order.
    The lower index wins equal depth. This NumPy visibility pass fixes the
    illuminated fractions before the differentiable energy solve.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    triangles = vertices if occluders is None else np.asarray(occluders, dtype=np.float64)
    if raster_size < 1 or jitter < 1:
        raise ValueError("sun raster size and jitter count must be positive")
    view = np.asarray(direction, dtype=np.float64)
    norm = np.linalg.norm(view)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("the sun direction must be a finite nonzero vector")
    view = view / norm
    size = raster_size * jitter
    axis = [0.0, 0.0, 1.0] if abs(view[2]) < 0.9 else [0.0, 1.0, 0.0]
    right = np.cross(axis, view)
    right /= np.linalg.norm(right)
    vertical = np.cross(view, right)
    lo, hi = vertices.min(axis=(0, 1)), vertices.max(axis=(0, 1))
    radius = max(radius_min, 0.5 * np.linalg.norm(hi - lo) * radius_scale)
    relative = triangles - (lo + hi) * 0.5
    xy = (relative @ np.stack((right, vertical), axis=-1) / radius + 1.0) * (0.5 * size)
    depth = relative @ view
    first, second = xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]
    determinant = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    lower = np.maximum(0, np.ceil(xy.min(axis=1) - 0.5)).astype(int)
    upper = np.minimum(size, np.floor(xy.max(axis=1) - 0.5) + 1).astype(int)
    n = len(vertices)
    total = np.zeros(n, dtype=np.int64)
    visible = np.zeros_like(total)
    for row in range(0, size, 128):
        end = min(row + 128, size)
        closest = np.full((end - row, size), -np.inf)
        winner = np.full((end - row, size), len(triangles), dtype=np.int32)
        touched = (
            (upper[:, 1] > row) & (lower[:, 1] < end) & (upper[:, 0] > lower[:, 0]) & (determinant != 0.0)
        )
        for f in np.flatnonzero(touched):
            x0, x1 = lower[f, 0], upper[f, 0]
            y0, y1 = max(row, lower[f, 1]), min(end, upper[f, 1])
            dx = np.arange(x0, x1) + 0.5 - xy[f, 0, 0]
            dy = np.arange(y0, y1)[:, None] + 0.5 - xy[f, 0, 1]
            u = (dx * second[f, 1] - dy * second[f, 0]) / determinant[f]
            v = (dy * first[f, 0] - dx * first[f, 1]) / determinant[f]
            hit = (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0)
            if f < n:
                total[f] += np.count_nonzero(hit)
            z = depth[f, 0] + u * (depth[f, 1] - depth[f, 0]) + v * (depth[f, 2] - depth[f, 0])
            front = closest[y0 - row : y1 - row, x0:x1]
            wins = hit & (z > front)
            np.copyto(front, z, where=wins)
            np.copyto(winner[y0 - row : y1 - row, x0:x1], f, where=wins)
        visible += np.bincount(winner[winner < n], minlength=n)

    known = total > 0
    fractions = np.divide(visible, total, out=np.zeros(n), where=known)
    # Native fillUnsampledSunlit uses arithmetic means over 1 m centroid cells.
    cells = np.floor(vertices.mean(axis=1)).astype(np.int64)
    if not np.all(known):
        from collections import defaultdict
        from itertools import product

        counts = defaultdict(int)
        sums = defaultdict(float)
        for cell, value in zip(cells[known], fractions[known]):
            key = tuple(cell)
            counts[key] += 1
            sums[key] += value
        global_mean = fractions[known].mean() if np.any(known) else 1.0
        offsets = np.asarray(list(product((-1, 0, 1), repeat=3)))
        for f in np.flatnonzero(~known):
            key = tuple(cells[f])
            if counts[key]:
                fractions[f] = sums[key] / counts[key]
            else:
                neighbors = [tuple(x) for x in cells[f] + offsets]
                num = sum(counts[k] for k in neighbors)
                fractions[f] = sum(sums[k] for k in neighbors) / num if num else global_mean
    return np.stack(
        (np.where(determinant[:n] > 0.0, fractions, 0.0), np.where(determinant[:n] < 0.0, fractions, 0.0)),
        axis=-1,
    ).astype(np.float32)
