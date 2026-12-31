"""Explicit, process-local diffuse transport plans for repeated voxel solves.

Build outside jit. Pass the plan as an array argument to a compiled solve, not
as a static argument or a large closed-over constant. No global scene cache.
"""
from dataclasses import dataclass
from functools import partial
import hashlib
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from streamjax.core.settings import resolve
from streamjax.geometry.voxel_rays import VoxelPaths


# 按接收行和方向保存体元索引、路段信息及可选光学厚度。
class DiffusePaths(NamedTuple):
    row: jnp.ndarray
    linear: jnp.ndarray
    lengths: jnp.ndarray
    entry: jnp.ndarray
    exit: jnp.ndarray
    truncated: jnp.ndarray
    depth: jnp.ndarray | None

    # 从缓存重建单条路径，并按保存情况附上光学厚度。
    def ray(self, receiver, angle, shape):
        row = self.row[receiver]
        # 在同一行号和角度位置取各路径字段。
        def select(x):
            return x[row, angle]

        linear = select(self.linear)
        valid = linear >= 0
        xyz = jnp.stack(jnp.unravel_index(jnp.maximum(linear, 0), shape), axis=-1)
        track = VoxelPaths(jnp.where(valid[:, None], xyz, -1), linear, select(self.lengths),
                           select(self.entry), select(self.exit), valid, select(self.truncated))
        return track, None if self.depth is None else select(self.depth)


# 关联漫射路径、长波缓存与几何及光学有效性标识。
@partial(jax.tree_util.register_dataclass, data_fields=('paths', 'longwave', 'receivers'),
         meta_fields=('geometry_key', 'optical_key', 'status'))
@dataclass(frozen=True, eq=False)
class VoxelTransport:
    paths: DiffusePaths | None
    longwave: object
    receivers: jnp.ndarray | None
    geometry_key: bytes | None
    optical_key: bytes | None
    status: str

    # 按树叶数组的字节数汇总计划存储量。
    @property
    def nbytes(self):
        return sum(a.nbytes for a in jax.tree.leaves(self))


def _digest(*values):
    """Fingerprint concrete inputs only. Never stop gradients to obtain a key."""
    digest = hashlib.sha256()
    leaves, structure = jax.tree.flatten(values)
    digest.update(str(structure).encode())
    for leaf in leaves:
        if isinstance(leaf, jax.core.Tracer):
            return None
        a = np.asarray(leaf)
        digest.update(repr((a.dtype.str, a.shape)).encode())
        digest.update(a.tobytes())
    return digest.digest()


# 分别生成几何键与光学键以支持分层失效。
def _keys(scene, optics, wavelength_nm, directions, weights, max_steps, s, fixed):
    from .voxel_eb import VoxelEBOptics
    eb = isinstance(optics, VoxelEBOptics)
    mat = optics.shortwave if eb else optics
    dtype = jnp.result_type(jnp.asarray(mat.reflectance), jnp.asarray(mat.transmittance),
                            jnp.asarray(wavelength_nm), jnp.float32)
    faces = None if scene.face_states is None else scene.face_states[:3]
    geometry = _digest(eb, str(dtype), jax.config.x64_enabled, np.shape(mat.reflectance)[0],
                       scene.material_id, scene.grid_origin, scene.spacing, scene.normal, scene.opaque,
                       scene.face_id, faces, scene.building, scene.voxel_index_origin, scene.diffuse_rotation_shift,
                       scene.leaf_midplanes, scene.exterior_leaf_cells, directions, max_steps,
                       s['param.voxel_rt.diffuse_directions'], s['param.voxel_rt.golden_angle'])
    optical = None
    if fixed and geometry is not None:
        optical = _digest(scene.lad, scene.medium_extinction, mat.leaf_projection, mat.lidf, mat.lidf_valid,
                          weights, repr(sorted(s.flat().items())))
    return geometry, optical


def match_transport(plan, scene, optics, wavelength_nm, directions, weights, max_steps, s, periodic=0):
    """Return the safe subset, or None to run ordinary tracing on a miss."""
    if (plan is None or plan.paths is None or periodic or scene.hex_lod is not None or
            scene.hex_medium is not None or scene.diffuse_rotation_shift is not None):
        return None
    geometry, optical = _keys(scene, optics, wavelength_nm, directions, weights, max_steps, s,
                              plan.optical_key is not None)
    if geometry is None or geometry != plan.geometry_key:
        return None
    if optical is None or optical != plan.optical_key:
        return VoxelTransport(plan.paths._replace(depth=None), None, None, geometry, None, 'geometry')
    return plan


def prepare_voxel_transport(scene, optics, wavelength_nm, *, diffuse_directions=None, direction_weights=None,
                            max_steps=None, solar_periodic_traversals=0, fixed_extinction=False,
                            budget_bytes=None, settings=None):
    """Build once for VoxelOptics (RT) or VoxelEBOptics (EB), outside transforms.

    Only diffuse DDA paths are stored by default. With fixed_extinction=True,
    also store optical depths and, for EB, a complete grey exchange table if
    it fits. Source spectra, temperatures and illumination are never cached.
    An unsupported scene or insufficient budget yields a disabled plan.
    """
    from .voxel_rt import (_angular_set, _batched_map, _path, _path_capacity, _prepare, _ray_batches,
                           VoxelIllumination)
    from .voxel_eb import VoxelEBLight, VoxelEBOptics, _longwave_budget, _longwave_cache, _prepare_radiation

    # 构造不持有缓存且附带禁用原因的计划。
    def disabled(reason):
        return VoxelTransport(None, None, None, None, None, reason)

    s = resolve('ve', settings, ('ve',), 'prepare_voxel_transport')
    budget = _longwave_budget(s) if budget_bytes is None else int(budget_bytes)
    if budget <= 0:
        return disabled('disabled')
    if (solar_periodic_traversals or scene.hex_medium is not None or scene.hex_lod is not None or
            scene.diffuse_rotation_shift is not None):
        return disabled('unsupported-geometry')
    key, optical = _keys(scene, optics, wavelength_nm, diffuse_directions, direction_weights, max_steps, s,
                         fixed_extinction)
    if key is None or (fixed_extinction and optical is None):
        return disabled('dynamic-input')
    p = s.section('param.voxel_rt')
    eb = isinstance(optics, VoxelEBOptics)
    sun = jnp.array([0., 1., 0.])
    if eb:
        prepared = _prepare_radiation(scene, optics, VoxelEBLight(sun, 0., 0., 0.), wavelength_nm,
                                      diffuse_directions, direction_weights, max_steps, s, geometry_only=True)
        grid, angular = prepared.grid, prepared.angular
    else:
        grid, mat, _, _ = _prepare(scene, optics, VoxelIllumination(sun, 0., 0.), wavelength_nm, s,
                                   thermal_emission=False)
        angular = _angular_set(mat, diffuse_directions, direction_weights, p, s)
    directions, _, projections = angular
    # Keep a full-grid row lookup even if the solve chooses a different receiver layout.
    receivers = grid.receiver_indices
    if receivers is None:
        receivers = jnp.arange(grid.active.size, dtype=jnp.int32)
    steps = _path_capacity(grid, max_steps)
    size = grid.lad.dtype.itemsize
    angles = directions.shape[0]
    n = receivers.size
    index_size = 8 if grid.active.size > np.iinfo(np.int32).max else 4
    required = grid.active.size * 4 + n * angles * (steps * (index_size + 3 * size) + 1)
    if steps <= 0 or required > budget or index_size > 4:
        return disabled('over-budget' if required > budget else 'unsupported-grid')
    store_depth = fixed_extinction and required + n * angles * steps * size <= budget
    rows, width = _ray_batches(p, n, steps, 1, size, angles)

    # 按行批次生成接收点路径记录。
    def build(ids, origins, dirs, projs):
        # 对单个接收点按方向分批追踪。
        def receiver(inputs):
            i, origin = inputs

            # 记录路段索引、长度、入口出口与截断状态，按需缓存厚度。
            def trace(sample):
                direction, projection = sample
                track, _, _, _, depth = _path(grid, origin, direction, projection, i, max_steps)
                return (track.linear_indices, track.lengths, track.entry, track.exit, track.truncated,
                        depth if store_depth else None)
            return _batched_map(trace, (dirs, projs), width)
        return _batched_map(receiver, (ids, origins), rows)

    row = jnp.zeros(grid.active.size, jnp.int32).at[receivers].set(jnp.arange(n, dtype=jnp.int32))
    paths = DiffusePaths(row, *jax.jit(build)(receivers, grid.receivers[receivers], directions, projections))
    remaining = budget - sum(a.nbytes for a in jax.tree.leaves(paths)) - receivers.nbytes
    table = None
    if eb and store_depth and remaining > 0:
        # 在剩余预算内建立长波交换缓存。
        def exchange(data, ids):
            rad = prepared._replace(grid=grid._replace(diffuse_paths=data))
            return _longwave_cache(rad, max_steps, s, ids, budget_limit=remaining)
        table = jax.jit(exchange)(paths, receivers)
    status = 'geometry+depth+longwave' if table is not None else ('geometry+depth' if store_depth else 'geometry')
    return VoxelTransport(paths, table, receivers if table is not None else None, key,
                          optical if store_depth else None, status)
