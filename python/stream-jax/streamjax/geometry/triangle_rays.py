"""Batched triangle intersection with optional fixed-geometry BVH acceleration."""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax


# 三角形的重心、法线和面积按面元对应。
class TriangleGeometry(NamedTuple):
    centroid: jnp.ndarray
    normal: jnp.ndarray
    area: jnp.ndarray


class TriangleHit(NamedTuple):
    """One result per input ray, with barycentric weights in triangle vertex order."""
    facet: jnp.ndarray
    distance: jnp.ndarray
    barycentric: jnp.ndarray
    front: jnp.ndarray


class TriangleBVH(NamedTuple):
    """Preorder bounding boxes, subtree escape indices and padded primitive IDs (-1)."""
    bounds_min: jnp.ndarray
    bounds_max: jnp.ndarray
    escape: jnp.ndarray
    primitives: jnp.ndarray


# 校验每个三角形恰含三个三维顶点。
def _check_triangles(vertices):
    if vertices.ndim != 3 or vertices.shape[1:] != (3, 3):
        raise ValueError("triangle vertices must have shape [facet, vertex, xyz] with three vertices")


def triangle_geometry(vertices) -> TriangleGeometry:
    """Centroids, unit winding normals and one-sided areas in world coordinates."""
    triangles = jnp.asarray(vertices)
    triangles = triangles.astype(jnp.result_type(triangles, 1.0))
    _check_triangles(triangles)
    cross = jnp.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    magnitude = jnp.linalg.norm(cross, axis=-1)
    normal = cross / jnp.where(magnitude > 0.0, magnitude, 1.0)[:, None]
    return TriangleGeometry(triangles.mean(axis=1), normal, 0.5 * magnitude)


def build_triangle_bvh(vertices, *, leaf_size=8) -> TriangleBVH:
    """Prepare a stackless median-split BVH on the host for a fixed triangle mesh.

    Rebuild after changing positions. Visibility itself is discrete. Shading
    parameters and the selected triangle's intersection remain JAX quantities.
    """
    triangles = np.asarray(vertices)
    _check_triangles(triangles)
    if leaf_size < 1:
        raise ValueError("BVH leaf_size must be positive")
    dtype = np.result_type(triangles.dtype, np.float32)
    triangles = triangles.astype(dtype, copy=False)
    if not np.all(np.isfinite(triangles)):
        raise ValueError("triangle coordinates must be finite")
    lo, hi = triangles.min(axis=1), triangles.max(axis=1)
    center = lo + 0.5 * (hi - lo)
    minimum, maximum, escape, leaves = [], [], [], []

    # 递归加入子树并记录可跳过整棵子树的后继位置。
    def add(indices):
        node = len(escape)
        minimum.append(lo[indices].min(axis=0))
        maximum.append(hi[indices].max(axis=0))
        escape.append(0)
        elements = np.full(leaf_size, -1, dtype=np.int32)
        leaves.append(elements)
        if len(indices) <= leaf_size:
            elements[:len(indices)] = indices
        else:
            axis = int(np.argmax(np.ptp(center[indices], axis=0)))
            middle = len(indices) // 2
            order = np.argpartition(center[indices, axis], middle)
            ordered = indices[order]
            add(ordered[:middle])
            add(ordered[middle:])
        escape[node] = len(escape)

    if len(triangles):
        add(np.arange(len(triangles), dtype=np.int32))
    lower = jnp.asarray(np.asarray(minimum, dtype=dtype).reshape(-1, 3))
    upper = jnp.asarray(np.asarray(maximum, dtype=dtype).reshape(-1, 3))
    return TriangleBVH(lower, upper, jnp.asarray(escape, dtype=jnp.int32),
                       jnp.asarray(np.asarray(leaves, dtype=np.int32).reshape(-1, leaf_size)))


# 批量返回交点距离、重心坐标、朝向和有效掩码。
def _intersections(first, edge1, edge2, origin, direction, epsilon):
    cross = jnp.cross(direction, edge2)
    determinant = jnp.sum(edge1 * cross, axis=-1)
    valid = jnp.abs(determinant) > epsilon
    reciprocal = 1.0 / jnp.where(valid, determinant, 1.0)
    delta = origin - first
    u = jnp.sum(delta * cross, axis=-1) * reciprocal
    cross = jnp.cross(delta, edge1)
    v = jnp.sum(direction * cross, axis=-1) * reciprocal
    distance = jnp.sum(edge2 * cross, axis=-1) * reciprocal
    barycentric = jnp.stack((1.0 - u - v, u, v), axis=-1)
    valid &= jnp.all(barycentric >= -epsilon, axis=-1)
    return distance, barycentric, determinant > 0.0, valid


# 仅在候选更优时同步替换距离和面元编号。
def _nearest(first, edge1, edge2, indices, origin, direction, minimum, maximum, ignore, epsilon, best, nearest):
    distances, _, _, hit = _intersections(first, edge1, edge2, origin, direction, epsilon)
    hit &= (indices >= 0) & (indices != ignore) & (distances >= minimum) & (distances <= maximum)
    distances = jnp.where(hit, distances, jnp.inf)
    distance = jnp.min(distances)
    facet = jnp.min(jnp.where(hit & (distances == distance), indices, jnp.iinfo(jnp.int32).max))
    update = jnp.isfinite(distance) & ((nearest < 0) | (distance < best) | ((distance == best) & (facet < nearest)))
    return jnp.where(update, distance, best), jnp.where(update, facet, nearest)


# 为固定分块的三角形数组构造最近命中查询。
def _dense_lookup(first, edge1, edge2, block_size, epsilon):
    count = first.shape[0]
    blocks = (count + block_size - 1) // block_size
    shape = (blocks, block_size, 3)
    pad = [(0, blocks * block_size - count), (0, 0)]
    a, b, c = (jnp.pad(x, pad).reshape(shape) for x in (first, edge1, edge2))
    index = jnp.arange(blocks * block_size, dtype=jnp.int32).reshape(blocks, block_size)
    index = jnp.where(index < count, index, -1)

    # 逐块扫描并返回最近面元编号，未命中保留 −1。
    def lookup(origin, direction, t_min, t_max, ignore):
        # 将本块的命中候选与当前最优距离比较。
        def visit(block, state):
            return _nearest(a[block], b[block], c[block], index[block], origin, direction,
                            t_min, t_max, ignore, epsilon, *state)
        return lax.fori_loop(0, blocks, visit, (t_max, jnp.int32(-1)))[1]

    return lookup


# 检查包围盒区间是否与有效射线段重叠。
def _box_hit(origin, direction, lo, hi, minimum, maximum, epsilon):
    parallel = direction == 0.0
    inv_direction = 1.0 / jnp.where(parallel, 1.0, direction)
    first = (lo - epsilon - origin) * inv_direction
    last = (hi + epsilon - origin) * inv_direction
    near = jnp.max(jnp.where(parallel, -jnp.inf, jnp.minimum(first, last)))
    far = jnp.min(jnp.where(parallel, jnp.inf, jnp.maximum(first, last)))
    contained = jnp.all(~parallel | ((origin >= lo - epsilon) & (origin <= hi + epsilon)))
    return contained & (jnp.maximum(near, minimum) <= jnp.minimum(far, maximum))


# 为固定 BVH 构造按节点跳转的查询函数。
def _bvh_lookup(first, edge1, edge2, bvh, epsilon):
    count = bvh.escape.size

    # 沿 BVH 遍历到末尾并提取最近面元编号。
    def lookup(origin, direction, t_min, t_max, ignore):
        # 根据包围盒和叶节点结果选择下一访问位置。
        def visit(state):
            node, best, nearest = state
            indices = bvh.primitives[node]
            hit_box = _box_hit(origin, direction, bvh.bounds_min[node], bvh.bounds_max[node], t_min, best, epsilon)
            is_leaf = indices[0] >= 0

            # 将当前最近距离作为叶内相交搜索上界。
            def hit_leaf():
                safe = jnp.maximum(indices, 0)
                return _nearest(first[safe], edge1[safe], edge2[safe], indices, origin, direction, t_min,
                                jnp.minimum(t_max, best), ignore, epsilon, best, nearest)

            result = lax.cond(hit_box & is_leaf, hit_leaf, lambda: (best, nearest))
            following = jnp.where(hit_box & ~is_leaf, node + 1, bvh.escape[node])
            return following, *result

        return lax.while_loop(lambda state: state[0] < count, visit, (jnp.int32(0), t_max, jnp.int32(-1)))[2]

    return lookup


def trace_triangles(vertices, origins, directions, *, ignore_facet=-1, t_min=1e-6, t_max=jnp.inf,
                    epsilon=1e-9, block_size=128, ray_batch_size=64, bvh=None) -> TriangleHit:
    """Find the closest two-sided intersection for an arbitrary array of rays.

    Directions are normalized internally. Distances, `t_min` and `t_max`
    are in world length units and may broadcast over rays. A miss has index
    -1, infinite distance and zero barycentric weights. `front` indicates
    arrival on the side specified by vertex winding. Coincident hits choose
    the smallest facet index. Gradients of the intersection are piecewise,
    with the hit identity held fixed by JAX.
    """
    vertices, origins, directions = map(jnp.asarray, (vertices, origins, directions))
    _check_triangles(vertices)
    if origins.ndim == 0 or origins.shape[-1] != 3 or directions.ndim == 0 or directions.shape[-1] != 3:
        raise ValueError("ray origins and directions must end in xyz")
    if block_size < 1 or ray_batch_size < 1:
        raise ValueError("triangle block and ray batch sizes must be positive")
    dtype = jnp.result_type(vertices, origins, directions, 1.0)
    lo = jnp.asarray(0.0 if t_min is None else t_min, dtype=dtype)
    hi = jnp.asarray(jnp.inf if t_max is None else t_max, dtype=dtype)
    ignore = jnp.asarray(ignore_facet, dtype=jnp.int32)
    shape = jnp.broadcast_shapes(origins.shape[:-1], directions.shape[:-1], lo.shape, hi.shape, ignore.shape)
    origins, directions = (jnp.broadcast_to(value.astype(dtype), shape + (3,)) for value in (origins, directions))
    vertices = vertices.astype(dtype)
    if not vertices.shape[0] or not origins.size:
        return TriangleHit(jnp.full(shape, -1, dtype=jnp.int32), jnp.full(shape, jnp.inf, dtype=dtype),
                           jnp.zeros(shape + (3,), dtype=dtype), jnp.zeros(shape, dtype=bool))
    first = vertices[:, 0]
    edge1, edge2 = vertices[:, 1] - first, vertices[:, 2] - first
    length = jnp.linalg.norm(directions, axis=-1, keepdims=True)
    directions = directions / jnp.where(length > 0.0, length, 1.0)
    lo, hi, ignore = (jnp.broadcast_to(value, shape) for value in (lo, hi, ignore))
    vertices_for_hit = tuple(map(lax.stop_gradient, (first, edge1, edge2)))
    lookup = (_dense_lookup(*vertices_for_hit, min(block_size, vertices.shape[0]), epsilon)
              if bvh is None else _bvh_lookup(*vertices_for_hit, bvh, epsilon))

    # 将单条射线参数转交给选定的查找器。
    def find(args):
        return lookup(*args)

    flat = (origins.reshape(-1, 3), directions.reshape(-1, 3), lo.reshape(-1), hi.reshape(-1), ignore.reshape(-1))
    indices = lax.map(find, tuple(map(lax.stop_gradient, flat)),
                      batch_size=min(ray_batch_size, flat[0].shape[0])).reshape(shape)
    safe = jnp.maximum(indices, 0)
    distances, barycentric, front, _ = _intersections(first[safe], edge1[safe], edge2[safe], origins, directions, epsilon)
    hit = indices >= 0
    return TriangleHit(indices, jnp.where(hit, distances, jnp.inf),
                       jnp.where(hit[..., None], barycentric, 0.0), front & hit)
