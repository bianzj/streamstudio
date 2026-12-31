"""Differentiable regular-grid VoxelRT transport and directional observations."""
from __future__ import annotations

import os
from operator import index
from typing import NamedTuple

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

from streamjax.core.settings import resolve
from streamjax.geometry.leaf_angle import voxel_projection
from streamjax.geometry.voxel_hex import VoxelHex, axial_extinction
from streamjax.geometry.voxel_hex_lod import VoxelHexLOD, hierarchy_transmission
from streamjax.geometry.voxel_directions import voxel_rt_diffuse_set
from streamjax.geometry.voxel_rays import voxel_paths
from streamjax.geometry.voxel_surface import VoxelSurfaceMesh, voxel_surface_hits, voxel_surface_normals
from streamjax.obs.planck import inverse_planck, planck
from streamjax.radiation.voxel_periodic import periodic_solar_segments
from streamjax.radiation.voxel_transport import DiffusePaths, match_transport
from streamjax.obs.rt_image import SensorAtmosphere, at_sensor
from streamjax.physics import unified_exchange as ue


FACE_NORMALS = ((0., 0., 0.), (0., 0., 1.), (0., 0., -1.), (-1., 0., 0.), (1., 0., 0.), (0., 1., 0.))


# Conservative scratch estimate for ray intermediates, not a hard limit on total device memory.
_MAP_BYTES_PER_STEP_BAND = 700.0


def _map_batch(p, count, steps, bands, itemsize=4, *, retained_bytes=0):
    """Elements per parallel batch for a per-cell or per-pixel map; 0 keeps the sequential map."""
    p = p or {}
    batch = int(os.environ.get("STREAMJAX_MAP_BATCH", p.get("map_batch", 2048)))
    if batch <= 0 or count <= 1:
        return 0
    budget = float(p.get("map_batch_bytes", 8.0e9))
    per_element = _MAP_BYTES_PER_STEP_BAND * max(1, int(steps)) * (int(bands) + 8) * int(itemsize)
    per_element += retained_bytes
    return max(1, min(batch, int(count), int(budget // per_element)))


def _batched_map(fn, xs, batch):
    """``lax.map`` over the leading axis, ``batch`` elements at a time in parallel (vmap within a batch)."""
    if batch <= 0:
        return lax.map(fn, xs)
    if batch == jax.tree.leaves(xs)[0].shape[0]:
        return jax.vmap(fn)(xs)
    return lax.map(fn, xs, batch_size=batch)


def _gpu_headroom():
    """Best-effort allocator headroom at trace time, not physical free VRAM."""
    device = jax.config.jax_default_device or jax.local_devices()[0]
    if getattr(device, 'platform', None) != 'gpu':
        return None
    try:
        stats = device.memory_stats() or {}
    except (AttributeError, NotImplementedError, RuntimeError):
        return None
    limit = stats.get('bytes_limit')
    if not limit:
        return None
    return max(0, int(limit) - int(stats.get('bytes_in_use', 0)))


def _ray_batches(p, count, steps, bands, itemsize, angles, *, retained_bytes=0, complex_geometry=False):
    """Static receiver/direction tile. Keep serial directions for CPU, HEX and tiny memory budgets."""
    p = p or {}
    outer = _map_batch(p, count, steps, bands, itemsize, retained_bytes=retained_bytes)
    requested = int(p.get('direction_batch', -1))
    if requested in (0, 1) or not outer or angles < 2 or complex_geometry:
        return outer, 0
    headroom = _gpu_headroom()
    if requested < 0 and headroom is None:
        return outer, 0
    budget = int(p.get('map_batch_bytes', 8e9))
    if headroom is not None:
        budget = min(budget, headroom // 8)
    # A vectorized tile materializes one ray's intermediates, not the entire
    # direction scan. Bound concurrent rays independently of the outer map.
    scratch = max(1, steps) * (bands + 8) * itemsize * 64
    width = min(angles, 64 if requested < 0 else requested, max(0, budget - retained_bytes) // scratch)
    if width < 2:
        return max(1, min(outer, budget // (scratch + retained_bytes))), 0
    rows = min(outer, 32768 // width, budget // (width * scratch + retained_bytes))
    return max(1, rows), width


def _angular_sum(fn, samples, zero, width):
    """Trace directions together, keeping the serial quadrature summation order."""
    if width:
        values = _batched_map(jax.checkpoint(fn), samples, width)
        return lax.scan(lambda total, x: (total + x, None), zero, values)[0]
    return lax.scan(jax.checkpoint(lambda total, x: (total + fn(x), None)), zero, samples)[0]


def _map_receivers(fn, grid, values, settings, steps, bands, *, retained_bytes=0, batch=None):
    """Skip statically empty receivers without changing ray or source indexing."""
    cells = grid.receiver_indices
    if cells is None:
        cells = jnp.arange(grid.material_id.size)
    else:
        values = values[cells]
    if batch is None:
        batch = _map_batch(settings, cells.size, steps, bands, grid.lad.dtype.itemsize, retained_bytes=retained_bytes)
    result = _batched_map(jax.checkpoint(fn), (cells, values), batch)
    if grid.receiver_indices is None:
        return result

    # 按有序且唯一的单元索引把稀疏结果写回完整网格。
    def restore(field):
        full = jnp.zeros((grid.material_id.size, *field.shape[1:]), dtype=field.dtype)
        return full.at[cells].set(field, indices_are_sorted=True, unique_indices=True)

    return jax.tree.map(restore, result)


class VoxelFaceStates(NamedTuple):
    """Independent surface rows for sparse generated building cells.

    The five columns select +Z, -Z, -X, +X and the roof, respectively.
    Cells are C-flat grid indices. Temperatures are in kelvins.
    """

    cells: jnp.ndarray
    material_id: jnp.ndarray
    active: jnp.ndarray
    temperature_sunlit: jnp.ndarray
    temperature_shaded: jnp.ndarray


class VoxelScene(NamedTuple):
    """Prepared x/y/z grid, with +y up and positions/spacing in metres.

    ``material_id`` has shape (Nx, Ny, Nz); -1 denotes empty space. Other
    scalar cell fields broadcast to that shape. LAD is one-sided m² m⁻³.
    Nonnegative ``medium_extinction`` [m⁻¹] selects a participating medium.
    A negative value selects turbid foliage. Opaque cells end the ray at
    their first entry and use outward normals, defaulting to +y. For face
    scenes, radiation arrays use flat voxel order followed by the five
    face rows for each entry in ``face_states.cells``.
    """

    material_id: jnp.ndarray
    grid_origin: jnp.ndarray
    spacing: jnp.ndarray
    lad: jnp.ndarray
    opaque: jnp.ndarray
    temperature_sunlit: jnp.ndarray
    temperature_shaded: jnp.ndarray
    normal: jnp.ndarray | None = None
    medium_extinction: jnp.ndarray | None = None
    hotspot_size: jnp.ndarray | None = None
    canopy_lai: jnp.ndarray | None = None
    face_id: jnp.ndarray | None = None     # native VoxelLink face, 0 center, 1..5 exposed faces
    building: jnp.ndarray | None = None    # building cells that use the native solar-origin rules
    diffuse_rotation_shift: int | None = None  # None legacy, otherwise log2 of shared block size
    voxel_index_origin: jnp.ndarray | None = None  # native integer ID at array index (0,0,0)
    leaf_midplanes: jnp.ndarray | None = None  # regular OBJ foliage uses native crossed midplanes
    hex_medium: VoxelHex | None = None
    hex_lod: VoxelHexLOD | None = None
    face_states: VoxelFaceStates | None = None
    exterior_leaf_cells: jnp.ndarray | None = None


class VoxelOptics(NamedTuple):
    """Material-by-band rho/tau and optional leaf or participating-medium properties."""

    reflectance: jnp.ndarray
    transmittance: jnp.ndarray
    leaf_projection: jnp.ndarray | None = None
    lidf: jnp.ndarray | None = None
    lidf_valid: jnp.ndarray | None = None
    scattering_albedo: jnp.ndarray | None = None
    asymmetry: jnp.ndarray | None = None
    emission_scale: jnp.ndarray | None = None
    surface: VoxelSurfaceOptics | None = None


class VoxelSurfaceOptics(NamedTuple):
    """Per-material angular strength and water model (0 nonwater, 1 Lambert, 2 Cox–Munk)."""

    angular_strength: jnp.ndarray | None = None
    water_model: jnp.ndarray | None = None
    refractive_index: jnp.ndarray | None = None
    slope_variance: jnp.ndarray | None = None
    diffuse_fraction: jnp.ndarray | None = None


class VoxelIllumination(NamedTuple):
    """Direction toward the sun and spectral DNI/DHI [W m⁻² µm⁻¹].

    Sky longwave can be supplied as a spectral radiance or derived from an
    isotropic sky temperature. Values broadcast to the wavelength axis.
    """

    sun_direction: jnp.ndarray
    direct_normal: jnp.ndarray
    diffuse_horizontal: jnp.ndarray
    sky_temperature: jnp.ndarray | None = None
    sky_longwave_radiance: jnp.ndarray | None = None


class VoxelRadiationField(NamedTuple):
    """Incident fields on the physical grid or packed building state axis."""

    solar_visibility: jnp.ndarray
    diffuse_radiance: jnp.ndarray
    absorbed_volume: jnp.ndarray
    absorbed_surface: jnp.ndarray


class VoxelRTImage(NamedTuple):
    """Band-last spectral radiance, BRF and brightness temperature with geometric coverage."""
    radiance: jnp.ndarray
    brf: jnp.ndarray
    brightness_temperature: jnp.ndarray
    mask: jnp.ndarray
    coverage: jnp.ndarray
    hit_surface: jnp.ndarray
    truncated: jnp.ndarray


# 记录网格尺度、单元材料与活动性、几何和介质属性。
class _Grid(NamedTuple):
    shape: tuple[int, int, int]
    origin: jnp.ndarray
    spacing: jnp.ndarray
    material_id: jnp.ndarray
    active: jnp.ndarray
    lad: jnp.ndarray
    opaque: jnp.ndarray
    normal: jnp.ndarray
    medium: jnp.ndarray
    medium_extinction: jnp.ndarray
    hotspot_size: jnp.ndarray
    canopy_lai: jnp.ndarray | None
    emit_sun: jnp.ndarray
    emit_shade: jnp.ndarray
    receivers: jnp.ndarray
    hex_medium: VoxelHex | None
    hex_lod: VoxelHexLOD | None
    state_cells: jnp.ndarray | None = None
    first_face: jnp.ndarray | None = None
    exterior_leaf_cells: jnp.ndarray | None = None
    voxel_index_origin: jnp.ndarray | None = None
    rotation_shift: int | None = None
    face_id: jnp.ndarray | None = None
    receiver_indices: jnp.ndarray | None = None
    diffuse_paths: DiffusePaths | None = None


# 汇总材料光谱、叶角分布、介质散射及表面模型。
class _Materials(NamedTuple):
    rho: jnp.ndarray
    tau: jnp.ndarray
    projection: jnp.ndarray
    lidf: jnp.ndarray | None
    lidf_valid: jnp.ndarray | None
    medium_albedo: jnp.ndarray
    g: jnp.ndarray
    emission_scale: jnp.ndarray
    surface: VoxelSurfaceOptics | None


# 存储太阳方向、光束、天空、参考辐照和热波段标志。
class _Light(NamedTuple):
    sun: jnp.ndarray
    direct: jnp.ndarray
    sky: jnp.ndarray
    reference: jnp.ndarray
    thermal: jnp.ndarray


# 同时保留路径辐亮度、逃逸量、命中和截断标志。
class _RayTransport(NamedTuple):
    radiance: jnp.ndarray
    escape: jnp.ndarray
    hit: jnp.ndarray
    truncated: jnp.ndarray


# 返回归一化方向及其有效性。
def _unit(direction):
    value = jnp.asarray(direction)
    finite = jnp.all(jnp.isfinite(value), axis=-1)
    value = jnp.where(finite[..., None], value, 0.0)
    squared_norm = jnp.sum(value * value, axis=-1)
    valid = finite & (squared_norm > 0.0)
    norm = jnp.sqrt(jnp.where(valid, squared_norm, 1.0))
    return value / norm[..., None], valid


# 非正输入返回零，避免无效平方根参与求导。
def _sqrt_nonnegative(value):
    positive = value > 0.0
    return jnp.where(positive, jnp.sqrt(jnp.where(positive, value, 1.0)), 0.0)


# 余弦端点直接取零或 π，内部使用反余弦。
def _angle_from_cosine(value):
    interior = (value > -1.0) & (value < 1.0)
    angle = jnp.arccos(jnp.where(interior, value, 0.0))
    return jnp.where(interior, angle, jnp.where(value < 0.0, jnp.pi, 0.0))


# 按不对称因子计算归一化介质相函数。
def _medium_phase(cosine, asymmetry, p):
    g = jnp.clip(asymmetry, -p["phase_asymmetry_max"], p["phase_asymmetry_max"])
    cosine = jnp.clip(cosine, -1.0, 1.0)
    denominator = jnp.maximum(1.0 + g**2 - 2.0 * g * cosine, p["phase_denominator_min"])
    return (1.0 - g**2) / (4.0 * jnp.pi * denominator**1.5)


# 整理网格与材料，并把太阳直射投影为水平参考辐照。
def _prepare(scene, optics, illumination, wavelength_nm, s, *, thermal_emission=True):
    wave = jnp.atleast_1d(jnp.asarray(wavelength_nm))
    ids = jnp.asarray(scene.material_id, dtype=jnp.int32)
    rho, tau = map(jnp.asarray, (optics.reflectance, optics.transmittance))
    if (ids.ndim != 3 or any(size == 0 for size in ids.shape) or wave.ndim != 1 or not wave.size
            or rho.ndim != 2 or not rho.shape[0] or rho.shape[-1] != wave.size or tau.shape != rho.shape):
        raise ValueError("VoxelRT needs a nonempty 3D material grid, a wavelength axis and matching material spectra")
    shape = ids.shape
    count = rho.shape[0]
    dtype = jnp.result_type(rho, tau, wave, jnp.float32)
    wave = wave.astype(dtype)
    grid_origin = jnp.broadcast_to(jnp.asarray(scene.grid_origin, dtype=dtype), (3,))
    spacing = jnp.broadcast_to(jnp.asarray(scene.spacing, dtype=dtype), (3,))
    grid_valid = jnp.all(jnp.isfinite(grid_origin) & jnp.isfinite(spacing) & (spacing > 0.0))
    grid_origin = jnp.where(grid_valid, grid_origin, 0.0)
    spacing = jnp.where(grid_valid, spacing, 1.0)
    active = (((ids >= 0) & (ids < count)).ravel() & grid_valid)
    ids = jnp.clip(ids.ravel(), 0, count - 1)

    # 应用缺省值后将字段广播到网格并展平。
    def cells(value, fallback=0.0):
        return jnp.broadcast_to(jnp.asarray(fallback if value is None else value, dtype=dtype), shape).ravel()

    # 按材料数量展开共用或逐材质参数。
    def materials(value, fallback):
        return jnp.broadcast_to(jnp.asarray(fallback if value is None else value, dtype=dtype), (count,))

    opaque = cells(scene.opaque).astype(bool) & active
    medium_extinction = cells(scene.medium_extinction, -1.0)
    medium = (medium_extinction >= 0.0) & ~opaque & active
    lad = jnp.where(active & ~opaque & ~medium, jnp.maximum(cells(scene.lad), 0.0), 0.0)
    hex_medium = scene.hex_medium
    hex_lod = scene.hex_lod
    if hex_lod is not None:
        root = jnp.asarray(hex_lod.root_index, dtype=jnp.int32)
        if root.shape != shape:
            raise ValueError("HEX LOD root indices must match the voxel grid")
        levels = tuple(jnp.asarray(table, dtype=dtype) for table in hex_lod.levels)
        hex_lod = hex_lod._replace(root_index=root.ravel(), levels=levels)
    if hex_medium is not None:
        density = jnp.where(active & ~opaque & ~medium, jnp.maximum(cells(hex_medium.density), 0.0), 0.0)
        axis_q = jnp.broadcast_to(jnp.asarray(hex_medium.axis_q, dtype=dtype), (*shape, 3)).reshape((-1, 3))
        beta = hex_medium.face_beta
        if beta is not None:
            beta = jnp.broadcast_to(jnp.asarray(beta, dtype=dtype), (*shape, 6)).reshape((-1, 6))
        hex_medium = VoxelHex(density, jnp.maximum(axis_q, 0.0), beta)
        is_hex = density > 0.0 if hex_lod is None else hex_lod.root_index >= 0
        lad = jnp.where(is_hex, density, lad)
    up = jnp.asarray((0.0, 1.0, 0.0), dtype=dtype)
    normal = up if scene.normal is None else jnp.asarray(scene.normal, dtype=dtype)
    normal, valid = _unit(jnp.broadcast_to(normal, (*shape, 3)).reshape((-1, 3)))
    normal = jnp.where(valid[:, None], normal, up)
    ijk = jnp.moveaxis(jnp.indices(shape, dtype=dtype), 0, -1).reshape((-1, 3))
    centers = grid_origin + (ijk + 0.5) * spacing
    face_distance = 0.5 / jnp.max(jnp.abs(normal) / spacing, axis=-1)
    receivers = centers + jnp.where(opaque[:, None], face_distance[:, None] * normal, 0.0)

    thermal = wave > s["param.spectral.material_tir_start_nm"]
    allow_solar = wave < s["param.voxel_rt.thermal_solar_max_nm"]
    sun, _ = _unit(jnp.asarray(illumination.sun_direction, dtype=dtype))
    if sun.shape != (3,):
        raise ValueError("VoxelRT uses one sun direction for the scene")
    sun_up = sun[1] >= s["param.voxel_rt.solar_cosine_min"]
    direct = jnp.broadcast_to(jnp.asarray(illumination.direct_normal, dtype=dtype), wave.shape)
    diffuse = jnp.broadcast_to(jnp.asarray(illumination.diffuse_horizontal, dtype=dtype), wave.shape)
    direct = jnp.where(sun_up & allow_solar, jnp.maximum(direct, 0.0), 0.0)
    diffuse = jnp.where(allow_solar, jnp.maximum(diffuse, 0.0), 0.0)
    sky_longwave = illumination.sky_longwave_radiance
    if sky_longwave is None:
        sky_t = s["param.voxel_rt.sky_temperature"] if illumination.sky_temperature is None else illumination.sky_temperature
        sky_longwave = planck(sky_t, wave, variant="hs", settings=s)
    sky = diffuse / jnp.pi + jnp.where(thermal, jnp.asarray(sky_longwave, dtype=dtype), 0.0)

    # 仅在热波段按温度和波长计算普朗克辐射。
    def emission(temperature, mask):
        if not thermal_emission:
            return jnp.zeros((mask.size, 1), dtype=dtype)
        temperature = jnp.where(mask, jnp.asarray(temperature, dtype=dtype), s["const.kelvin"])
        return jnp.where(thermal, planck(temperature[:, None], wave, variant="hs", settings=s), 0.0)

    rho = jnp.clip(rho, 0.0, 1.0).astype(dtype)
    tau = jnp.clip(tau, 0.0, 1.0 - rho).astype(dtype)
    albedo = optics.scattering_albedo
    if albedo is None:
        albedo = jnp.zeros_like(rho)
    else:
        albedo = jnp.asarray(albedo, dtype=dtype)
        if albedo.ndim == 1 and albedo.shape == (count,):
            albedo = albedo[:, None]
        albedo = jnp.clip(jnp.broadcast_to(albedo, rho.shape), 0.0, 1.0)
    lidf = None if optics.lidf is None else jnp.asarray(optics.lidf, dtype=dtype)
    surface = optics.surface
    if surface is not None:
        p = s.section("param.voxel_rt")
        surface = VoxelSurfaceOptics(
            jnp.clip(materials(surface.angular_strength, 0.0), 0.0, 1.0),
            materials(surface.water_model, 0).astype(jnp.int32),
            materials(surface.refractive_index, p["water_refractive_index"]),
            materials(surface.slope_variance, p["water_slope_variance"]),
            jnp.clip(materials(surface.diffuse_fraction, p["water_diffuse_fraction"]), 0.0, 1.0),
        )
    mat = _Materials(rho, tau, materials(optics.leaf_projection, s["param.geometry.leaf_projection"]),
                     lidf, optics.lidf_valid, albedo, materials(optics.asymmetry, 0.0),
                     materials(optics.emission_scale, 1.0), surface)
    grid = _Grid(shape, grid_origin, spacing, ids, active, lad, opaque, normal, medium,
                 jnp.maximum(medium_extinction, 0.0), cells(scene.hotspot_size),
                 None if scene.canopy_lai is None else cells(scene.canopy_lai),
                 emission(cells(scene.temperature_sunlit), active), emission(cells(scene.temperature_shaded), active),
                 receivers, hex_medium, hex_lod, exterior_leaf_cells=scene.exterior_leaf_cells,
                 voxel_index_origin=scene.voxel_index_origin, rotation_shift=scene.diffuse_rotation_shift,
                 face_id=None if scene.face_id is None else jnp.asarray(scene.face_id).ravel())
    faces = scene.face_states
    if faces is not None:
        parent = jnp.asarray(faces.cells, dtype=jnp.int32)
        if parent.ndim != 1 or any(jnp.shape(field) != (parent.size, 5) for field in faces[1:]):
            raise ValueError("voxel building faces need five material, validity and temperature entries per cell")
        child = jnp.repeat(jnp.clip(parent, 0, ids.size - 1), 5)
        face_ids = jnp.asarray(faces.material_id, dtype=jnp.int32).ravel()
        enabled = jnp.asarray(faces.active, dtype=bool).ravel()
        enabled &= ((face_ids >= 0) & (face_ids < count) & opaque[child]
                    & jnp.repeat((parent >= 0) & (parent < ids.size), 5))
        face_normals = jnp.tile(jnp.asarray(FACE_NORMALS[1:], dtype=dtype), (parent.size, 1))
        face_positions = centers[child] + .5 * spacing * face_normals
        first = jnp.full(ids.size, -1, dtype=jnp.int32)
        first = first.at[jnp.where((parent >= 0) & (parent < ids.size), parent, ids.size)].set(
            ids.size + 5 * jnp.arange(parent.size, dtype=jnp.int32), mode="drop")

        # 在单元字段末尾追加额外状态。
        def extend(field, tail=None):
            if field is None:
                return None
            if tail is None:
                tail = jnp.zeros((child.size, *field.shape[1:]), dtype=field.dtype)
            return jnp.concatenate((field, tail), axis=0)

        grid = grid._replace(
            material_id=extend(ids, jnp.clip(face_ids, 0, count - 1)), active=extend(active, enabled),
            lad=extend(lad), opaque=extend(opaque, enabled), normal=extend(normal, face_normals),
            medium=extend(medium), medium_extinction=extend(grid.medium_extinction),
            hotspot_size=extend(grid.hotspot_size), canopy_lai=extend(grid.canopy_lai),
            emit_sun=extend(grid.emit_sun, emission(jnp.ravel(faces.temperature_sunlit), enabled)),
            emit_shade=extend(grid.emit_shade, emission(jnp.ravel(faces.temperature_shaded), enabled)),
            receivers=extend(receivers, face_positions), first_face=first,
            state_cells=extend(jnp.arange(ids.size, dtype=jnp.int32), child),
        )
    # Project loaders supply NumPy IDs. Never read a device array back or use
    # data-dependent shapes on a traced grid. Faces retain their own active mask.
    if isinstance(scene.material_id, np.ndarray) and s.get("param.voxel_rt.compact_receivers", True):
        host_ids = np.asarray(scene.material_id, dtype=np.int32).ravel()
        occupied = np.flatnonzero((host_ids >= 0) & (host_ids < count))
        if 0 < occupied.size < ids.size:
            if faces is not None:
                occupied = np.concatenate((occupied, np.arange(ids.size, grid.material_id.size)))
            grid = grid._replace(receiver_indices=jnp.asarray(occupied, dtype=jnp.int32))
    return grid, mat, _Light(sun, direct, sky, direct * jnp.maximum(sun[1], 0.0) + diffuse, thermal), wave


def _voxel_state_shape(grid):
    """Use (x, y, z) for ordinary fields or a packed state vector when cells own multiple faces."""
    return grid.shape if grid.state_cells is None else grid.material_id.shape


def _backing_cell(grid, state):
    """Map a packed radiating state to its parent voxel's C-order flat index."""
    if grid.state_cells is None:
        return state
    return jnp.where(state >= 0, grid.state_cells[jnp.maximum(state, 0)], state)


def resolve_surface_index(grid, cells, normal):
    """Select the native generated-building face row for an intersected voxel."""
    if grid.first_face is None:
        return cells
    delta = jnp.abs(normal)
    x, y, z = jnp.moveaxis(normal, -1, 0)
    ax, ay, az = jnp.moveaxis(delta, -1, 0)
    face = jnp.where(ay >= jnp.maximum(ax, az), 4,
                     jnp.where(ax >= az, jnp.where(x >= 0., 3, 2), jnp.where(z >= 0., 0, 1)))
    first = grid.first_face[jnp.maximum(cells, 0)]
    state = jnp.maximum(first + face, 0)
    return jnp.where((cells >= 0) & (first >= 0) & grid.active[state], state, cells)


# 实体命中按法线解析到表面状态，其他保留体元索引。
def _surface_face_states(grid, track, cells, solid, origin, direction):
    if grid.first_face is None:
        return cells
    slope = direction / grid.spacing
    position = (origin - grid.origin) / grid.spacing
    parent = jnp.floor(position + track.midpoints[:, None] * slope)
    hit = position + track.entry[:, None] * slope - parent
    entering = jnp.where(slope < 0., 1., 0.)
    gap = jnp.where(slope != 0., jnp.abs(hit - entering), jnp.inf)
    # Match the native normal tie order, vertical then north/south then east/west.
    axis = jnp.asarray((1, 0, 2))[jnp.argmin(gap[:, (1, 0, 2)], axis=-1)]
    normal = jax.nn.one_hot(axis, 3, dtype=direction.dtype) * (-jnp.sign(slope))
    return jnp.where(solid, resolve_surface_index(grid, cells, normal), cells)


# 由叶倾角参数求指定方向的叶片投影并限制下界。
def _projection(materials, direction, s):
    return jnp.maximum(voxel_projection(direction, materials.lidf, materials.projection,
                                       lidf_valid=materials.lidf_valid, settings=s), 0.0)


# 将上半球方向与其反方向逐对交错排列。
def _diffuse_directions(count, p, dtype):
    if count < 2 or count % 2:
        raise ValueError("VoxelRT diffuse direction count must be positive and even")
    pair = jnp.arange(count // 2, dtype=dtype)
    mu = (pair + 0.5) / (count // 2)
    phi = pair * p["golden_angle"]
    horizontal = jnp.sqrt(1.0 - mu**2)
    up = jnp.stack((horizontal * jnp.cos(phi), mu, horizontal * jnp.sin(phi)), axis=-1)
    return jnp.stack((up, -up), axis=1).reshape((count, 3))


# 根据密度是否为正选择模型 10 或常规消光。
def _leaf_extinction(grid, cells, direction, projection):
    standard = grid.lad[cells] * projection[grid.material_id[cells]]
    if grid.hex_medium is None:
        return standard
    backing = _backing_cell(grid, cells)
    density = grid.hex_medium.density[backing]
    model10 = axial_extinction(density, grid.hex_medium.axis_q[backing], direction)
    if grid.hex_lod is not None:
        model5 = model10 * projection[grid.material_id[cells]]
        return jnp.where(grid.hex_lod.root_index[backing] >= 0, model5, standard)
    return jnp.where(density > 0.0, model10, standard)


# 计算相邻 HEX 路段重叠订正，首段补零。
def _hex_overlap(grid, track, cells, direction):
    if grid.hex_medium is None or grid.hex_medium.face_beta is None or grid.hex_lod is not None:
        return 0.0
    active = grid.hex_medium.density > 0.0
    near_hex = track.valid & active[cells]
    step = track.indices[1:] - track.indices[:-1]
    axis = jnp.argmax(jnp.abs(step), axis=-1)
    sign = jnp.take_along_axis(step, axis[:, None], axis=-1).squeeze(-1)
    face = 2 * axis + (sign < 0)
    beta = grid.hex_medium.face_beta[cells[1:], face]
    leading = (jnp.abs(direction) / grid.spacing)[axis]
    previous_span = jnp.minimum(track.lengths[:-1] * leading, 1.0)
    current_span = jnp.minimum(track.lengths[1:] * leading, 1.0)
    shared = (near_hex[1:] & near_hex[:-1] & (jnp.sum(jnp.abs(step), axis=-1) == 1)
              & (jnp.abs(track.entry[1:] - track.exit[:-1]) < .002 * jnp.min(grid.spacing)))
    correction = jnp.where(shared, beta * previous_span * current_span, 0.0)
    return jnp.concatenate((jnp.zeros_like(track.lengths[:1]), correction))


# 积分 HEX 路径并保留逐段光学厚度。
def _hex_optical_depth(grid, track, cells, solid, origin, direction, cone):
    hierarchy = grid.hex_lod
    entry, exit_at = track.entry, track.exit
    ray_start = (origin - grid.origin) / grid.spacing
    slope = direction / grid.spacing
    roots = hierarchy.root_index[cells]

    # The RT acceleration structure contains three crossed centre planes per
    # leaf voxel. A ray contributes at those hits and at an adjacent solid
    # surface, not merely by crossing a leaf cell boundary.
    next_solid = jnp.concatenate((solid[1:], jnp.zeros_like(solid[:1])))
    moving = jnp.abs(slope) > 1.e-12
    safe_slope = jnp.where(moving, slope, 1.0)
    ghost = jnp.asarray(jnp.inf, ray_start.dtype)
    if grid.exterior_leaf_cells is not None:
        from .voxel_proxy import _exterior_hit
        ghost, _ = _exterior_hit(grid.exterior_leaf_cells, ray_start, slope, .001*grid.spacing[1])
    ghost_back = jnp.floor(ray_start + slope * jnp.where(jnp.isfinite(ghost), ghost, 0.) - .05*direction)

    # 只有有效且存在根节点的路段进入层次积分。
    def integrate(previous, segment):
        root, cell, enter, leave, valid, terminates = segment

        # 按事件次序更新上次命中信息与累计厚度。
        def active(_):
            parent = jnp.floor(ray_start + slope * (.5 * (enter + leave)))
            crossings = (parent + .5 - ray_start) / safe_slope
            crossings = jnp.sort(jnp.where(moving & (crossings >= enter) & (crossings <= leave),
                                           crossings, jnp.inf))
            # A clipped OBJ proxy can still hit just outside the sparse grid.
            # Native assigns the flight to the record 0.05 units behind it.
            exterior = jnp.where(jnp.all(parent == ghost_back), ghost, jnp.inf)
            events = jnp.sort(jnp.r_[crossings, jnp.where(terminates, leave, jnp.inf), exterior])
            levels = tuple(table[root] for table in hierarchy.levels)

            # 跳过无效事件，保留当前积分状态。
            def hit(state, t):
                flight, depth = state
                last, old_parent, old_end, old_span, follows = flight
                # ClosestHitPeriodic uses tMin=0.001 in voxel coordinates.
                live = jnp.isfinite(t) & (t - last > .001 * grid.spacing[1])

                # 加上裁剪后区间的厚度，记录末端供后续去重。
                def append(_):
                    start = ray_start + slope * last
                    end = ray_start + slope * t
                    diameter = None if cone is None else cone[0] + cone[1]*(last+t)*.5/grid.spacing[1]
                    trans = hierarchy_transmission(levels, start, end, parent, grid.spacing[1], cone_diameter=diameter)
                    local_depth = -jnp.log(jnp.maximum(trans, 1.e-30))
                    # Native neighbor correlation applies at adjoining clipped
                    # flight endpoints, including two successive hits in one ray.
                    begin = jnp.maximum(enter, last)
                    finish = jnp.minimum(leave, t)
                    clipped_start = ray_start + slope*begin
                    clipped_end = ray_start + slope*finish
                    span = jnp.abs(clipped_end-clipped_start)
                    if grid.hex_medium.face_beta is not None:
                        step = parent-old_parent
                        adjacent = jnp.sum(jnp.abs(step)) == 1.
                        contiguous = jnp.sum((clipped_start-old_end)**2) < .002**2
                        axis = jnp.argmax(jnp.abs(step))
                        face = 2*axis+(step[axis] < 0.)
                        exposure = jnp.clip(old_span[axis],0.,1.) * jnp.clip(span[axis],0.,1.)
                        beta = grid.hex_medium.face_beta[cell,face]
                        correction = jnp.where(follows & adjacent & contiguous & (finish > begin), beta*exposure, 0.)
                        local_depth = jnp.maximum(local_depth-correction,0.)
                    return (t, parent, clipped_end, span, finish > begin), depth + local_depth

                return lax.cond(live, append, lambda _: state, None), None
            return lax.scan(hit, (previous, jnp.zeros_like(previous[0])), events)[0]

        return lax.cond(valid & (root >= 0), active, lambda _: (previous, jnp.zeros_like(previous[0])), None)

    empty = jnp.zeros_like(ray_start)
    initial = (jnp.zeros((), grid.lad.dtype), empty, empty, empty, jnp.asarray(False))
    final, depths = lax.scan(integrate, initial, (roots, cells, entry, exit_at, track.valid, next_solid))
    return final[0], depths


def _path_capacity(grid, max_steps, periodic=False):
    """Use the same static DDA bound for allocation and batching."""
    bound = sum(grid.shape) - 2
    if max_steps is None:
        return bound
    return index(max_steps) if periodic else min(index(max_steps), bound)


# 生成路径信息，按需附带通向天空的尾段厚度。
def _path(grid, origin, direction, projection, skip, max_steps, periodic_axes=(False, False, False), t_max=None,
          cone=None, with_sky_tail=False, angle_index=None):
    if max_steps is not None:
        max_steps = _path_capacity(grid, max_steps, any(periodic_axes))
    cached_depth = None
    if angle_index is not None and grid.diffuse_paths is not None:
        track, cached_depth = grid.diffuse_paths.ray(skip, angle_index, grid.shape)
    else:
        track = voxel_paths(origin, direction, grid.shape, grid.origin, grid.spacing, max_steps=max_steps,
                            periodic_axes=periodic_axes, t_max=t_max)
    cells = jnp.maximum(track.linear_indices, 0)
    solid = track.valid & grid.opaque[cells] & (cells != _backing_cell(grid, skip))
    if grid.hex_lod is not None:
        front = (origin - grid.origin + track.entry[:, None]*direction) / grid.spacing + .05*direction
        if not any(periodic_axes):
            # getVoxelIdSemi samples the front and back of each physical hit.
            solid &= jnp.all((front >= 0.) & (front < jnp.asarray(grid.shape)), axis=-1)
    if grid.first_face is not None:
        # Native face receivers start on a shared proxy plane. The first
        # geometric hit is beyond the ray-query near distance, even if the
        # launch boundary also lies on another opaque cell.
        near = .01 * jnp.min(grid.spacing)
        launch_on_proxy = (skip >= grid.first_face.size) | ((skip >= 0) & (grid.first_face[cells] >= 0))
        solid &= ~launch_on_proxy | (track.entry >= near)
    if cached_depth is not None:
        cells = _surface_face_states(grid, track, cells, solid, origin, direction)
        result = track, cells, grid.material_id[cells], solid, cached_depth
        return (*result, jnp.zeros((), cached_depth.dtype)) if with_sky_tail else result
    extinction = jnp.where(grid.medium[cells], grid.medium_extinction[cells],
                           _leaf_extinction(grid, cells, direction, projection))
    depth = extinction * track.lengths
    tail_depth = jnp.zeros((), depth.dtype)
    if grid.hex_lod is not None:
        last, hex_depth = _hex_optical_depth(grid, track, cells, solid, origin, direction, cone)
        is_root = grid.hex_lod.root_index[cells] >= 0
        if with_sky_tail:
            remainder = jnp.maximum(track.exit - jnp.maximum(track.entry, last), 0.0)
            tail_depth = (jnp.where(track.valid & is_root, remainder, 0.0) * extinction).sum()
        depth = jnp.where(is_root, hex_depth, depth)
    depth = jnp.maximum(depth - _hex_overlap(grid, track, cells, direction), 0.0)
    depth = jnp.where(track.valid & ~grid.opaque[cells], depth, 0.0)
    cells = _surface_face_states(grid, track, cells, solid, origin, direction)
    result = track, cells, grid.material_id[cells], solid, depth
    return (*result, tail_depth) if with_sky_tail else result


# 批量计算接收单元沿太阳方向的可见比例。
def _solar_visibility(grid, mat, light, max_steps, s, *, cutoff=None, side_origins=None, use_side=None,
                      periodic_traversals=0, leaf_midplanes=None):
    projection = _projection(mat, light.sun, s)

    # 无效太阳采样点贡献为零。
    def solar(receiver):
        cell, origin = receiver

        # 实体遮挡时全暗，否则用路径和尾段光学厚度计算透过率。
        def visible(origin):
            if periodic_traversals:
                # Each native closest-hit query starts a new crossing budget at
                # its previous hit. Empty copies consume it; leaf proxy hits renew it.
                track, cells, _, solid, depth, tail_depth = _path(grid, origin, light.sun, projection, -1, max_steps,
                                                       periodic_axes=(True, False, True), with_sky_tail=True)
                solid, depth = periodic_solar_segments(grid, origin, light.sun, _backing_cell(grid, cell), track,
                                                       _backing_cell(grid, cells), solid, depth,
                                                       leaf_midplanes, periodic_traversals)
            else:
                _, _, _, solid, depth, tail_depth = _path(grid, origin, light.sun, projection, cell, max_steps,
                                                          with_sky_tail=True)
            if cutoff is not None and depth.size:
                # The shader first tests the cell entered at a crossing for
                # occlusion, then tests the transmission through the cell left.
                transmission = jnp.exp(-jnp.cumsum(depth))
                entered_solid = jnp.concatenate((solid[1:], jnp.zeros_like(solid[:1])))
                blocked = solid | entered_solid
                stop = blocked | (transmission <= cutoff)
                first = jnp.argmax(stop)
                return jnp.where(jnp.any(stop), jnp.where(blocked[first], 0., transmission[first]),
                                 transmission[-1] * jnp.exp(-tail_depth))
            return jnp.where(jnp.any(solid), 0.0, jnp.exp(-jnp.sum(depth) - tail_depth))

        valid = grid.active[cell] & (light.sun[1] >= s["param.voxel_rt.solar_cosine_min"])
        # 允许侧向起点时，取侧面与顶部可见率的较大值。
        def sample(_):
            top = visible(origin)
            if side_origins is None:
                return top
            return lax.cond(use_side[cell], lambda: jnp.maximum(top, visible(side_origins[cell])), lambda: top)

        return lax.cond(valid, sample, lambda _: jnp.asarray(0.0, dtype=grid.lad.dtype), None)

    steps = _path_capacity(grid, max_steps, periodic_traversals)
    return _map_receivers(solar, grid, grid.receivers, s.section("param.voxel_rt"), steps, 1)


def _leaf_phase(mat, sun, toward_scene, s):
    """Ross phase coefficients for unit directions, optionally using Verhoef's LIDF classes."""
    cosine = jnp.clip(jnp.dot(sun, toward_scene), -1.0, 1.0)
    angle = _angle_from_cosine(cosine)
    gamma = (_sqrt_nonnegative(1.0 - cosine**2) - angle * cosine) / (3.0 * jnp.pi)
    scale = 2.0 * jnp.maximum(mat.projection, 0.0)
    gamma_r, gamma_t = scale * gamma, scale * (gamma + cosine / 3.0)
    if mat.lidf is None:
        return gamma_r, gamma_t

    observer = -toward_scene
    sy, oy = jnp.abs(sun[1]), jnp.where(sun[1] < 0.0, -observer[1], observer[1])
    ssun = _sqrt_nonnegative(1.0 - sy**2)
    sobs = _sqrt_nonnegative(1.0 - oy**2)
    azimuth_dot = sun[0] * observer[0] + sun[2] * observer[2]
    limit = s["limit.lidf_projection_sine_min"]
    azimuth = (ssun > limit) & (sobs > limit)
    cos_psi = jnp.clip(jnp.where(azimuth, azimuth_dot / jnp.where(azimuth, ssun * sobs, 1.0), 1.0), -1.0, 1.0)
    psi = _angle_from_cosine(cos_psi)
    inclination = jnp.deg2rad(jnp.asarray(s["param.geometry.lidf_class_centers_deg"]))
    cs, co = jnp.cos(inclination) * sy, jnp.cos(inclination) * oy
    ss, so = jnp.sin(inclination) * ssun, jnp.sin(inclination) * sobs

    # 根据是否发生翻转选出交角及对应振幅。
    def flipping_angle(mean, amplitude, fallback_beta, fallback_amplitude):
        cosine = -mean / jnp.where(amplitude > limit, amplitude, 1.0)
        flips = (amplitude > limit) & (jnp.abs(cosine) < 1.0)
        beta = jnp.arccos(jnp.where(flips, cosine, 0.0))
        return jnp.where(flips, beta, fallback_beta), jnp.where(flips, amplitude, fallback_amplitude)

    bs, ds = flipping_angle(cs, ss, jnp.pi, cs)
    bo, do = flipping_angle(co, so, jnp.where(oy <= 0.0, 0.0, jnp.pi), jnp.where(oy <= 0.0, -co, co))
    first, last = jnp.abs(bs - bo), jnp.pi - jnp.abs(bs + bo - jnp.pi)
    b1, b2, b3 = jnp.minimum(first, psi), jnp.clip(psi, first, last), jnp.maximum(last, psi)
    base = 2.0 * cs * co + ss * so * cos_psi
    term = jnp.sin(b2) * (2.0 * ds * do + ss * so * jnp.cos(b1) * jnp.cos(b3))
    denominator = 2.0 * jnp.pi**2
    reflected = jnp.maximum(((jnp.pi - b2) * base + term) / denominator, 0.0)
    transmitted = jnp.maximum((-b2 * base + term) / denominator, 0.0)
    frequency = jnp.maximum(mat.lidf, 0.0)
    valid = True if mat.lidf_valid is None else jnp.asarray(mat.lidf_valid, dtype=bool)
    return (jnp.where(valid, jnp.sum(frequency * reflected, axis=-1), gamma_r),
            jnp.where(valid, jnp.sum(frequency * transmitted, axis=-1), gamma_t))


def _sun_seen(grid, light, mat, cells, projection, solar, view_depth, direction, p, s, *, camera_solid=None):
    """Conditional Kuusk gap given visible matter at the segment midpoint."""
    away = -direction
    floor = p["hotspot_extinction_min"]
    min_cosine = p["hotspot_zenith_cosine_min"]
    sun_y, view_y = jnp.maximum(light.sun[1], min_cosine), jnp.maximum(away[1], min_cosine)
    difference = light.sun / sun_y - away / view_y
    separation = _sqrt_nonnegative(difference[0] ** 2 + difference[2] ** 2)
    sun_extinction = _leaf_extinction(grid, cells, light.sun, _projection(mat, light.sun, s))
    view_extinction = _leaf_extinction(grid, cells, direction, projection)
    if camera_solid is not None:
        gs = jnp.maximum(_projection(mat, light.sun, s)[grid.material_id[cells]], floor)
        gv = jnp.maximum(projection[grid.material_id[cells]], floor)
        solar_density = jnp.maximum(sun_extinction / gs, floor)
        view_density = jnp.maximum(view_extinction / gv, floor)
        density = _sqrt_nonnegative(solar_density * view_density)
        solar_depth = -jnp.log(jnp.maximum(solar, floor))
        sun_path = solar_depth / (gs*jnp.where(camera_solid, density, solar_density))
        view_path = view_depth / (gv*jnp.where(camera_solid, density, view_density))
        size = jnp.maximum(grid.hotspot_size[cells], 1.e-4)
        distance = separation * _sqrt_nonnegative(sun_path*sun_y*view_path*view_y) / size
        correlated = jnp.where(distance <= .1, 1.-.5*distance,
                               -jnp.expm1(-distance) / jnp.maximum(distance, floor))
        overlap = _sqrt_nonnegative(sun_path*view_path*gs*gv)*correlated
        conditional = jnp.exp(jnp.minimum((overlap-gs*sun_path-gv*view_path)*density+view_depth,
                                           jnp.minimum(0., view_depth-solar_depth)))
        # A surface reached directly has the default canopy parameters and no view flight.
        conditional = jnp.where(camera_solid & (view_depth == 0.), solar, conditional)
        return jnp.where((solar < .0001) | (view_depth > -jnp.log(.0001)), 0., conditional)
    use = (grid.hotspot_size[cells] > 0.0) & ~grid.medium[cells] & (solar > floor)
    solar_depth = -jnp.log(jnp.where(use, jnp.minimum(solar, 1.0), 1.0))
    depth_s = solar_depth * sun_y / jnp.maximum(sun_extinction, floor)
    depth_v = view_depth * view_y / jnp.maximum(view_extinction, floor)
    size = jnp.maximum(grid.hotspot_size[cells], p["hotspot_min_size_m"])
    distance = separation * _sqrt_nonnegative(depth_s * depth_v) / size
    correlated = -jnp.expm1(-distance) / jnp.where(distance > 0.0, distance, 1.0)
    correlated = jnp.where(distance > 0.0, correlated, 1.0)
    overlap = correlated * _sqrt_nonnegative(solar_depth * view_depth)
    conditional = jnp.exp(jnp.minimum(-solar_depth + overlap, jnp.minimum(0.0, view_depth - solar_depth)))
    return jnp.where(use, conditional, solar)


# 将再碰撞概率换算为后续各阶的几何级数增益。
def _recollision(grid, cells, albedo, p):
    lai = grid.canopy_lai[cells]
    positive = lai > 0.0
    optical = jnp.where(positive, jnp.where(positive, lai, 1.0) ** p["recollision_power"], 0.0)
    recollision = -p["recollision_amplitude"] * jnp.expm1(-p["recollision_rate"] * optical)
    q = jnp.minimum(recollision[:, None] * albedo, p["recollision_max"])
    q = jnp.where(grid.medium[cells, None], 0.0, q)
    return q / (1.0 - q)


# 将方向翻至指定半球并返回非负投影余弦。
def _hemisphere(direction, normals):
    dot = jnp.sum(direction * normals, axis=-1, keepdims=True)
    return jnp.where(dot >= 0.0, direction, -direction), jnp.abs(dot)


# 取两个偏振分量反射功率的平均值。
def _water_fresnel(cosine, refractive_index, p):
    cosine = jnp.clip(cosine, 0.0, 1.0)
    index_water = jnp.maximum(refractive_index, p["water_refractive_index_min"])
    transmitted = jnp.sqrt(1.0 - (1.0 - cosine**2) / index_water**2)
    minimum = p["surface_normalizer_min"]
    s_pol = (cosine - index_water * transmitted) / jnp.maximum(cosine + index_water * transmitted, minimum)
    p_pol = (index_water * cosine - transmitted) / jnp.maximum(index_water * cosine + transmitted, minimum)
    return 0.5 * (s_pol**2 + p_pol**2)


def _surface_brdf(surface, rho, normals, incoming, outgoing, p):
    """Shader weight π·BRDF relative to an already projected beam."""
    incoming, cosine_in = _hemisphere(incoming, normals)
    outgoing, cosine_out = _hemisphere(outgoing, normals)
    cosine_in = jnp.maximum(cosine_in, p["surface_cosine_min"])
    cosine_out = jnp.maximum(cosine_out, p["surface_cosine_min"])
    cosine_phase = jnp.clip(jnp.sum(incoming * outgoing, axis=-1, keepdims=True), -1.0, 1.0)
    hs = p["hapke_opposition_width"] * _sqrt_nonnegative(1.0 + cosine_phase)
    opposition = p["hapke_opposition_amplitude"] * hs / (hs + _sqrt_nonnegative(1.0 - cosine_phase))
    base = jnp.minimum(rho, p["hapke_albedo_max"])
    albedo = jnp.clip(4.0 * base / (1.0 + base)**2, p["hapke_albedo_min"], p["hapke_albedo_max"])
    gamma = jnp.sqrt(1.0 - albedo)

    # 按方向余弦求表面多次散射修正。
    def h(cosine):
        return (1.0 + 2.0 * cosine) / (1.0 + 2.0 * cosine * gamma)

    irradiance_scale = albedo / (4.0 * jnp.pi)
    directional = irradiance_scale * (opposition + h(cosine_in) * h(cosine_out)) / (cosine_in + cosine_out)
    reference = 0.5 * irradiance_scale * h(1.0)**2
    hapke = jnp.clip(base * directional / jnp.maximum(reference, p["surface_normalizer_min"]),
                     0.0, p["hapke_reflection_max"])
    hapke = rho + surface.angular_strength[:, None] * (hapke - rho)

    half, valid = _unit(incoming + outgoing)
    half = jnp.where(valid[:, None], half, normals)
    cosine_half = jnp.maximum(jnp.sum(half * normals, axis=-1, keepdims=True), p["surface_cosine_min"])
    variance = jnp.where(surface.slope_variance > 0.0, surface.slope_variance, p["water_slope_variance"])
    variance = jnp.maximum(variance[:, None], p["water_slope_variance_min"])
    tangent_squared = jnp.maximum(1.0 - cosine_half**2, 0.0) / cosine_half**2
    distribution = jnp.exp(-tangent_squared / variance) / (variance * cosine_half**4)
    fresnel = _water_fresnel(jnp.sum(incoming * half, axis=-1, keepdims=True), surface.refractive_index[:, None], p)
    water = surface.diffuse_fraction[:, None] * rho + fresnel * distribution / (4.0 * cosine_in * cosine_out)
    water = jnp.clip(water, 0.0, p["water_reflection_max"])
    model = surface.water_model[:, None]
    return jnp.where(model == 0, hapke, jnp.where(model == 2, water, rho))


# 按表面编号选择 Hapke、水面或给定热反射率。
def _surface_thermal(surface, rho, tau, normals, outgoing, p):
    cosine = jnp.maximum(_hemisphere(outgoing, normals)[1], p["surface_cosine_min"])
    base = jnp.clip(1.0 - rho - tau, 0.0, 1.0)
    albedo = jnp.clip(1.0 - base**2, p["hapke_albedo_min"], p["hapke_albedo_max"])
    gamma = jnp.sqrt(1.0 - albedo)

    # 构造热表面模型的角度响应因子。
    def h(mu):
        term = 2.0 * mu / p["hapke_thermal_roughness"]
        return gamma * (1.0 + term) / (1.0 + term * gamma)

    directional = jnp.clip(base * h(cosine) / jnp.maximum(h(1.0), p["surface_normalizer_min"]), 0.0, 1.0)
    emissivity = base + surface.angular_strength[:, None] * (directional - base)
    hapke = jnp.clip(1.0 - tau - emissivity, 0.0, 1.0)
    diffuse_fraction = surface.diffuse_fraction[:, None]
    fresnel = _water_fresnel(cosine, surface.refractive_index[:, None], p)
    water = (1.0 - diffuse_fraction) * fresnel + diffuse_fraction * rho
    model = surface.water_model[:, None]
    return jnp.where(model == 0, hapke, jnp.where(model == 2, water, rho))


def _segment_weights(depth, solid):
    """Partition unit incident power into volume absorption/scattering, opaque hits and escape."""
    summed_depth = jnp.cumsum(depth)
    unblocked = jnp.cumsum(solid.astype(jnp.int32)) - solid.astype(jnp.int32) == 0
    prefix = jnp.where(unblocked, jnp.exp(-summed_depth + depth), 0.0)
    volume_weight = prefix * -jnp.expm1(-depth)
    surface_weight = jnp.where(solid, prefix, 0.0)
    hit = jnp.any(solid)
    escape = jnp.where(hit, 0.0, jnp.exp(-jnp.sum(depth)))
    return volume_weight, surface_weight, escape, hit, summed_depth


# 沿网格积分并报告辐亮度、逃逸量、命中和截断状态。
def _trace(grid, mat, light, solar, environment, origin, direction, projection, skip, max_steps, p, s, *,
           primary, background, use_hotspot=False, tail=False, periodic_axes=(False, False, False), t_max=None,
           surface_mesh=None, surface_normals=None, hex_cone=None, attenuate_sky=False, camera_direction=None,
           angle_index=None):
    track, cells, material, solid, depth, tail_depth = _path(
        grid, origin, direction, projection, skip, max_steps, periodic_axes=periodic_axes,
        t_max=t_max, cone=hex_cone, with_sky_tail=True, angle_index=angle_index)
    normal = grid.normal[cells]
    if surface_mesh is not None:
        detailed, facet_hit, surface_material, surface_normal = voxel_surface_hits(
            surface_mesh, track, grid.shape, grid.origin, grid.spacing, origin, direction, mat.rho.shape[0],
            periodic_axes, p["surface_intersection_epsilon"], surface_normals)
        solid = jnp.where(detailed, facet_hit, solid)
        material = jnp.where(facet_hit & (surface_material >= 0), surface_material, material)
        normal = jnp.where(facet_hit[:, None], surface_normal, normal)
        # A mapped cell represents a surface. Apply opaque termination only
        # at the resolved intersection and avoid counting its box as a volume.
        depth = jnp.where(detailed, 0.0, depth)
    volume_weight, surface_weight, escape, hit, summed_depth = _segment_weights(depth, solid)

    rho, tau = mat.rho[material], mat.tau[material]
    medium = grid.medium[cells, None]
    albedo = jnp.where(medium, mat.medium_albedo[material], jnp.minimum(rho + tau, 1.0))
    incident = environment[cells]
    volume_source = albedo * incident
    emission_thermal, diffuse_reflectance = 1.0 - rho - tau, rho
    surface = None
    if mat.surface is not None:
        surface = jax.tree.map(lambda value: value[material], mat.surface)
        reflected_thermal = _surface_thermal(surface, rho, tau, normal, -direction, p)
        diffuse_reflectance = jnp.where(light.thermal, reflected_thermal,
                                         _surface_brdf(surface, rho, normal, normal, -direction, p))
        emission_thermal = jnp.clip(1.0 - reflected_thermal - tau, 0.0, 1.0)
    surface_source = diffuse_reflectance * incident
    if tail and grid.canopy_lai is not None:
        volume_source = volume_source * (1.0 + _recollision(grid, cells, albedo, p))

    if primary:
        normal_incidence = jnp.maximum(normal @ light.sun, 0.0)
        visible_sun = solar[cells]
        leaf_sun = visible_sun
        if use_hotspot and depth.size:
            # The last foliage segment supplies the hotspot geometry for a
            # solid seen through the canopy, as in the native camera pass.
            segment = jnp.arange(cells.size)
            last_leaf = lax.cummax(jnp.where((depth > 0.0) & ~medium[:, 0], segment, -1), axis=0)
            hotspot_cells = jnp.where(solid & (last_leaf >= 0), cells[jnp.maximum(last_leaf, 0)], cells)
            view_direction = direction if camera_direction is None else camera_direction
            view_depth = summed_depth - (1.0 if camera_direction is not None else 0.5) * depth
            leaf_sun = _sun_seen(grid, light, mat, hotspot_cells, projection, visible_sun, view_depth,
                                  view_direction, p, s, camera_solid=solid if camera_direction is not None else None)
        surface_sun = jnp.where(normal_incidence > 0.0, leaf_sun, 0.0)
        emitted = grid.emit_shade[cells]
        insolation = grid.emit_sun[cells] - emitted
        leaf_emission = emitted + leaf_sun[:, None] * insolation
        medium_emission = (emitted + 0.5 * insolation) * mat.emission_scale[material, None]
        volume_source = volume_source + (1.0 - albedo) * jnp.where(medium, medium_emission, leaf_emission)
        surface_source = surface_source + emission_thermal * (emitted + surface_sun[:, None] * insolation)

        gamma_r, gamma_t = _leaf_phase(mat, light.sun, direction if camera_direction is None else camera_direction, s)
        gamma = jnp.maximum(gamma_r[material, None] * rho + gamma_t[material, None] * tau, 0.0)
        leaf_g = jnp.maximum(projection[material], p["hotspot_extinction_min"])
        hg = _medium_phase(jnp.dot(light.sun, direction), mat.g[material], p)
        leaf_direct = leaf_sun[:, None] * gamma / (jnp.pi * leaf_g[:, None])
        medium_direct = (visible_sun * hg)[:, None] * albedo
        volume_source = volume_source + light.direct * jnp.where(medium, medium_direct, leaf_direct)
        direct_reflectance = rho
        if surface is not None:
            direct_reflectance = _surface_brdf(surface, rho, normal, light.sun, -direction, p)
        surface_source = surface_source + direct_reflectance * light.direct * (surface_sun * normal_incidence / jnp.pi)[:, None]

    radiance = jnp.sum(volume_weight[:, None] * volume_source + surface_weight[:, None] * surface_source, axis=0)
    truncated = track.truncated & ~hit
    if t_max is not None:
        # The DDA flag detects an exhausted segment capacity. A deliberate far
        # cut may also leave an unresolved interior path, without using every slot.
        far = jnp.where(jnp.isfinite(t_max), t_max, 0.0)
        endpoint = (origin + far * direction - grid.origin) / grid.spacing
        bounds = jnp.asarray(grid.shape, dtype=endpoint.dtype)
        continues = ((endpoint > 0.0) | ((endpoint == 0.0) & (direction >= 0.0))) & (
            (endpoint < bounds) | ((endpoint == bounds) & (direction < 0.0)))
        periodic = jnp.asarray(periodic_axes, dtype=bool)
        endpoint_in_scene = jnp.all(periodic | continues)
        last_exit = jnp.max(track.exit, initial=0.0)
        tolerance = 4 * jnp.finfo(depth.dtype).eps * jnp.maximum(1.0, far)
        clipped = ~hit & (far > 0.0) & jnp.any(track.valid) & endpoint_in_scene & (jnp.abs(last_exit - far) <= tolerance)
        truncated = truncated | clipped
    sky_escape = escape * jnp.exp(-tail_depth) if attenuate_sky else escape
    radiance = radiance + jnp.where(truncated, 0.0, sky_escape) * background
    return _RayTransport(radiance, escape, hit, truncated)


# 组合求积方向、权重及方向投影。
def _angular_set(mat, directions, direction_weights, p, s):
    if directions is None:
        directions = _diffuse_directions(p["diffuse_directions"], p, mat.rho.dtype)
    directions = jnp.asarray(directions, dtype=mat.rho.dtype)
    if directions.ndim != 2 or directions.shape[-1] != 3 or not directions.shape[0]:
        raise ValueError("VoxelRT diffuse directions must have shape (n, 3)")
    directions, valid = _unit(directions)
    weights = jnp.ones(directions.shape[0], dtype=mat.rho.dtype)
    if direction_weights is not None:
        weights = jnp.broadcast_to(jnp.asarray(direction_weights, dtype=mat.rho.dtype), weights.shape)
    weights = jnp.where(valid & jnp.isfinite(weights), jnp.maximum(weights, 0.0), 0.0)
    projections = jax.vmap(lambda direction: _projection(mat, direction, s))(directions)
    return directions, weights, projections


# 按接收单元归一化角度权重，避免零权重相除。
def _receiver_weights(grid, cell, angular):
    directions, weights, projections = angular
    cosine = jnp.maximum(directions @ grid.normal[cell], 0.0)
    leaf = projections[:, grid.material_id[cell]]
    angular_weight = weights * jnp.where(grid.opaque[cell], cosine, jnp.where(grid.medium[cell], 1.0, leaf))
    total = jnp.sum(angular_weight)
    return angular_weight / jnp.where(total > 0.0, total, 1.0)


# 按接收位置分批完成一轮入射积分。
def _sweep(grid, mat, light, solar, previous, angular, max_steps, p, s, *, primary, tail=False,
           native_sets=False, order=1):
    zero = jnp.zeros_like(light.direct)
    steps = _path_capacity(grid, max_steps)
    count = grid.material_id.size if grid.receiver_indices is None else grid.receiver_indices.size
    batch, width = _ray_batches(p, count, steps, light.direct.size, mat.rho.dtype.itemsize, angular[0].shape[0],
                                complex_geometry=grid.hex_lod is not None or grid.hex_medium is not None)

    # 不活动单元直接返回零贡献。
    def receiver(cell_and_origin):
        cell, origin = cell_and_origin

        # 按角度批宽累计各采样方向的贡献。
        def integrate(sample_set):
            directions, weights, projections = angular
            if native_sets:
                backing = _backing_cell(grid, cell)
                voxel_id = jnp.stack(jnp.unravel_index(backing, grid.shape)) + grid.voxel_index_origin
                face = 0 if grid.face_id is None else grid.face_id[backing]
                if grid.first_face is not None:
                    face = jnp.where(cell < grid.first_face.size, face, cell-grid.first_face[backing]+1)
                directions = voxel_rt_diffuse_set(directions, voxel_id, face, order, sample_set, grid.rotation_shift)
                if grid.rotation_shift is not None:
                    projections = jax.vmap(lambda direction: _projection(mat, direction, s))(directions)
            angular_weight = _receiver_weights(grid, cell, (directions, weights, projections))

            # 跳过没有积分权重的方向。
            def contribution(sample):
                angle, direction, projection, weight = sample

                # 将单条路径的辐亮度乘以方向权重。
                def transport(_):
                    background = jnp.where(direction[1] > 0.0, light.sky, zero) if primary else zero
                    result = _trace(grid, mat, light, solar, previous, origin, direction, projection, cell,
                                    max_steps, p, s, primary=primary, background=background, tail=tail,
                                    attenuate_sky=True, angle_index=angle)
                    return weight * result.radiance

                return lax.cond(weight > 0.0, transport, lambda _: zero, None)

            samples = (jnp.arange(directions.shape[0]), directions, projections, angular_weight)
            return _angular_sum(contribution, samples, zero, width)

        # 从首组方向开始汇集接收体元的入射量。
        def gather(_):
            if native_sets:
                return lax.fori_loop(0, 5, lambda i, total: total + integrate(i), zero) / 5.0
            return integrate(0)
        return lax.cond(grid.active[cell], gather, lambda _: zero, None)

    return _map_receivers(receiver, grid, grid.receivers, p, steps, light.direct.size, batch=batch)


# 给出太阳可见性及多阶散射累计场。
def _radiation_fields(grid, mat, light, angular, collision_orders, max_steps, p, s, *, native_sets=False):
    # The hierarchy path uses the five per-receiver sets from the native GPU
    # project. Other prepared media retain their configured direction budget.
    native_sets = native_sets and grid.voxel_index_origin is not None and grid.hex_lod is not None
    solar = _solar_visibility(grid, mat, light, max_steps, s)
    zero = jnp.zeros((grid.material_id.size, light.direct.size), dtype=mat.rho.dtype)
    orders = index(p["collision_orders"] if collision_orders is None else collision_orders)
    if orders < 0:
        raise ValueError("VoxelRT collision_orders must be nonnegative")
    if not orders:
        return solar, zero
    first = _sweep(grid, mat, light, solar, zero, angular, max_steps, p, s, primary=True, native_sets=native_sets)
    if orders == 1:
        return solar, first

    # 传递本阶场，并将其加到此前的累积场。
    def scatter(i, carry):
        previous, cumulative = carry
        current = _sweep(grid, mat, light, solar, previous, angular, max_steps, p, s, primary=False,
                         native_sets=native_sets, order=i+1)
        return current, cumulative + current

    if grid.canopy_lai is None:
        _, cumulative = lax.fori_loop(1, orders, scatter, (first, first))
    else:
        previous, cumulative = lax.fori_loop(1, orders - 1, scatter, (first, first))
        cumulative += _sweep(grid, mat, light, solar, previous, angular, max_steps, p, s, primary=False, tail=True,
                             native_sets=native_sets, order=orders)
    return solar, cumulative


def voxel_radiation(scene: VoxelScene, optics: VoxelOptics, illumination: VoxelIllumination, wavelength_nm, *,
                    collision_orders=None, diffuse_directions=None, direction_weights=None, max_steps=None,
                    settings=None, transport=None) -> VoxelRadiationField:
    """Compute the cell-centered illumination field and spectral absorption.

    The diffuse field is a receiver-weighted radiance. Absorption arrays are
    gross (before emission), in W m⁻³ µm⁻¹ for foliage and participating media
    and W m⁻² µm⁻¹ for opaque surfaces. Positive collision order counts include
    the sky/first-collision sweep. Supply matching settings if reusing the field.
    """
    s = resolve("ve", settings, ("ve",), "voxel_radiation")
    p = s.section("param.voxel_rt")
    grid, materials, light, wave = _prepare(scene, optics, illumination, wavelength_nm, s)
    plan = match_transport(transport, scene, optics, wavelength_nm, diffuse_directions, direction_weights, max_steps, s)
    if plan is not None:
        grid = grid._replace(diffuse_paths=plan.paths)
    angular = _angular_set(materials, diffuse_directions, direction_weights, p, s)
    solar, diffuse = _radiation_fields(grid, materials, light, angular, collision_orders, max_steps, p, s,
                                       native_sets=diffuse_directions is None)

    ids = grid.material_id
    rho, tau = materials.rho[ids], materials.tau[ids]
    medium_albedo = materials.medium_albedo[ids]
    cells = jnp.arange(ids.size)
    sun_extinction = _leaf_extinction(grid, cells, light.sun, _projection(materials, light.sun, s))
    directions, weights, projections = angular
    solid_angle_normalizer = jnp.sum(weights)
    if grid.hex_medium is None:
        weighted_extinction = grid.lad * (weights @ projections)[ids]
    else:
        extinctions = jax.vmap(lambda direction, projection: _leaf_extinction(grid, cells, direction, projection))(
            directions, projections)
        weighted_extinction = weights @ extinctions
    mean_extinction = weighted_extinction / jnp.where(solid_angle_normalizer > 0.0, solid_angle_normalizer, 1.0)
    direct = solar[:, None] * light.direct
    sphere = 4.0 * jnp.pi * diffuse
    leaf_absorption = (1.0 - rho - tau) * (
        sun_extinction[:, None] * direct + mean_extinction[:, None] * sphere)
    medium_absorption = grid.medium_extinction[:, None] * (1.0 - medium_albedo) * (direct + sphere)
    volume = jnp.where(grid.medium[:, None], medium_absorption, leaf_absorption)
    incidence = jnp.maximum(grid.normal @ light.sun, 0.0)
    surface = jnp.where(grid.opaque[:, None], (1.0 - rho - tau) * (
        incidence[:, None] * direct + jnp.pi * diffuse), 0.0)
    state_shape = _voxel_state_shape(grid)
    spectral_shape = (*state_shape, wave.size)
    return VoxelRadiationField(solar.reshape(state_shape), diffuse.reshape(spectral_shape),
                               volume.reshape(spectral_shape), surface.reshape(spectral_shape))


def _surface_camera_field(scene, grid, solar, incident):
    """Five by five native tent reconstruction over matching soil or water neighbors."""
    ids = scene.material_id
    n = ids.size
    ids = jnp.asarray(ids)
    shape = ids.shape
    ground = grid.opaque[:n].reshape(shape)
    if scene.building is not None:
        ground &= ~jnp.asarray(scene.building, dtype=bool)
    visibility = solar[:n].reshape(shape)
    values = incident[:n].reshape(*shape, -1)
    accum = jnp.zeros_like(values)
    weights = jnp.zeros_like(visibility)
    x, _, z = jnp.indices(shape)
    for dx in range(-2, 3):
        for dz in range(-2, 3):
            # 沿水平两轴循环平移，取得周期邻域的场值。
            def neighbor(field):
                return jnp.roll(field, (-dx,-dz), axis=(0,2))
            valid = ((x+dx >= 0) & (x+dx < shape[0]) & (z+dz >= 0) & (z+dz < shape[2])
                     & ground & neighbor(ground) & (ids == neighbor(ids))
                     & (jnp.abs(visibility - neighbor(visibility)) <= .05))
            weight = (3-abs(dx))*(3-abs(dz))*valid
            accum += weight[..., None]*neighbor(values)
            weights += weight
    filtered = jnp.where(ground[...,None], accum / jnp.maximum(weights,1.)[...,None], values)
    return incident.at[:n].set(filtered.reshape(n,-1))


def voxel_rt(scene: VoxelScene, optics: VoxelOptics, illumination: VoxelIllumination, wavelength_nm, rays, *,
             field: VoxelRadiationField | None = None, collision_orders=None, diffuse_directions=None,
             direction_weights=None, max_steps=None, periodic_axes=(False, False, False), max_distance=None,
             include_sky=False, background_radiance=None, sample_axis=None, coverage_normalized=False,
             sensor_atmosphere: SensorAtmosphere | None = None, surface_mesh: VoxelSurfaceMesh | None = None,
             settings=None, camera_direction=None, thermal_environment_temperature=None,
             initial_samples=None, sky_angular_model=None, sky_air_temperature=None, transport=None) -> VoxelRTImage:
    """Trace a RayBundle or `(origins, directions)` ending in an xyz axis.

    Radiance is [W m⁻² sr⁻¹ µm⁻¹]; BRF is πL over horizontal spectral
    irradiance. Thermal bands return brightness temperature [K]. Coverage
    is the fraction intercepted by the scene, whereas the mask also checks
    ray validity, opacity or finite path completion, and finite radiance.
    A configured camera can provide its central direction toward the scene for
    the native leaf phase and hotspot calculation. When initial_samples is
    supplied, trailing samples fill pixels below the native coverage threshold.
    Sky background can be included separately, and ``sensor_atmosphere``
    adds the observational path correction. A precomputed ``field`` is
    reusable across sensor positions for the same scene and illumination.
    ``sample_axis`` may group a trailing or interior axis of prebuilt subpixel
    rays. ``coverage_normalized`` selects the native covered-area convention
    for scene radiance. Periodic axes and metric far clipping affect camera
    rays only, as in the native transport. An optional sparse `surface_mesh`
    replaces mapped surface boxes for the camera ray, selecting the hit
    triangle's material and normal. Incident radiation and temperature use
    the backing scene state, including separate generated-building faces.
    Grid shape and tracing options are static.
    ``thermal_environment_temperature`` supplies the final VoxelEB per-state
    longwave environment in kelvins when rendering an accepted EB solution.
    ``sky_angular_model`` (None → ``method.skyAngularModel``; 2026-12-09 方法选项（决定 #5）) distributes the thermal
    sky pixels by direction when "angular" (Unsworth & Monteith 1975, normalized to the same L↓ = σT_sky⁴; the
    factor L(θ)/(L↓/π) of the engines' sky_angular.glsl), using ``sky_air_temperature`` [K] (VoxelEB final node air
    temperature; None = RT, reference hemispherical emissivity). "isotropic" leaves the image unchanged.
    """
    s = resolve("ve", settings, ("ve",), "voxel_rt")
    p = s.section("param.voxel_rt")
    grid, materials, light, wave = _prepare(scene, optics, illumination, wavelength_nm, s)
    if surface_mesh is not None:
        if (surface_mesh.cell_row.shape != (grid.shape[0] * grid.shape[1] * grid.shape[2],) or surface_mesh.row_facets.ndim != 2
                or min(surface_mesh.row_facets.shape) < 1):
            raise ValueError("VoxelRT detailed surfaces must match the scene grid")
        normals = voxel_surface_normals(surface_mesh, grid.lad.dtype)
    else:
        normals = None
    state_shape = _voxel_state_shape(grid)
    spectral_shape = (*state_shape, wave.size)
    if field is None:
        plan = match_transport(transport, scene, optics, wavelength_nm, diffuse_directions, direction_weights, max_steps, s)
        if plan is not None:
            grid = grid._replace(diffuse_paths=plan.paths)
        angular = _angular_set(materials, diffuse_directions, direction_weights, p, s)
        if thermal_environment_temperature is None:
            solar, incident = _radiation_fields(grid, materials, light, angular, collision_orders, max_steps, p, s,
                                                native_sets=diffuse_directions is None)
        else:
            environment_t = jnp.asarray(thermal_environment_temperature, dtype=materials.rho.dtype)
            if environment_t.shape != state_shape:
                raise ValueError("thermal environment temperatures must match the voxel states")
            # The final VoxelEB camera reflects its broadband thermal solution.
            # Retain the spectral solar field, including the solar component of MWIR.
            solar_grid = grid._replace(emit_sun=jnp.zeros_like(grid.emit_sun), emit_shade=jnp.zeros_like(grid.emit_shade))
            diffuse_solar = (light.reference - light.direct * jnp.maximum(light.sun[1], 0.)) / jnp.pi
            solar, incident = _radiation_fields(solar_grid, materials, light._replace(sky=diffuse_solar),
                                                angular, collision_orders, max_steps, p, s,
                                                native_sets=diffuse_directions is None)
            environment_lw = planck(environment_t.reshape(-1, 1), wave, variant="hs", settings=s)
            incident = incident + jnp.where(light.thermal, environment_lw, 0.)
    else:
        if thermal_environment_temperature is not None:
            raise ValueError("supply a complete radiation field or EB thermal environment temperatures")
        solar = jnp.asarray(field.solar_visibility, dtype=materials.rho.dtype)
        incident = jnp.asarray(field.diffuse_radiance, dtype=materials.rho.dtype)
        if solar.shape != state_shape or incident.shape != spectral_shape:
            raise ValueError("VoxelRT field and scene must share the grid and spectral shapes")
        solar, incident = solar.ravel(), incident.reshape((-1, wave.size))

    origins, directions = rays if not hasattr(rays, "origins") else (rays.origins, rays.directions)
    origins, directions = (jnp.asarray(value, dtype=materials.rho.dtype) for value in (origins, directions))
    if not origins.ndim or not directions.ndim or origins.shape[-1] != 3 or directions.shape[-1] != 3:
        raise ValueError("VoxelRT origins and directions must have a trailing xyz axis")
    origins, directions = jnp.broadcast_arrays(origins, directions)
    directions, valid = _unit(directions)
    valid &= jnp.all(jnp.isfinite(origins), axis=-1)
    pixel_shape = origins.shape[:-1]
    zero = jnp.zeros_like(light.direct)
    if camera_direction is not None and thermal_environment_temperature is None:
        incident = _surface_camera_field(scene, grid, solar, incident)
    background = light.sky if include_sky else zero
    explicit_background = background_radiance is not None
    if coverage_normalized and (include_sky or explicit_background):
        raise ValueError("VoxelRT covered-area radiance requires a scene-only background")
    if explicit_background:
        background = jnp.asarray(background_radiance, dtype=zero.dtype)
    background = jnp.broadcast_to(background, (*pixel_shape, wave.size)).reshape((-1, wave.size))
    max_distance = None if max_distance is None else jnp.asarray(max_distance, dtype=zero.dtype)
    if max_distance is not None and max_distance.ndim:
        raise ValueError("VoxelRT max_distance is a single ray length [m]")
    # 2026-12-09 方法选项（决定 #5）：skyAngularModel = angular 时天空像元的热红外项乘方向因子 L(θ)/(L↓/π)
    # （共用库 ue.sky_angular_radiance，L↓ = σT_sky⁴，同 C++ sky_angular.glsl）；isotropic（推荐）不变
    sky_model, _, _ = ue.parse_option("skyAngularModel", s["method.skyAngularModel"] if sky_angular_model is None
                                      else sky_angular_model)
    angular_sky = sky_model == ue.SKY_ANGULAR and include_sky and not explicit_background
    if angular_sky:
        sky_t = p["sky_temperature"] if illumination.sky_temperature is None else illumination.sky_temperature
        sky_lw = ue.sky_longwave(jnp.asarray(sky_t, dtype=zero.dtype), xp=jnp)
        sky_ta = None if sky_air_temperature is None else jnp.asarray(sky_air_temperature, dtype=zero.dtype)
        sky_thermal = illumination.sky_longwave_radiance
        if sky_thermal is None:
            sky_thermal = planck(sky_t, wave, variant="hs", settings=s)
        sky_thermal = jnp.where(light.thermal, jnp.broadcast_to(jnp.asarray(sky_thermal, dtype=zero.dtype), wave.shape), 0.)

    # 仅有天空长波时才对热天空项施加方向订正。
    def directional_sky(direction, values):
        if not angular_sky:
            return values
        safe = jnp.where(sky_lw > 0., sky_lw, 1.)
        factor = ue.sky_angular_radiance(safe, direction[1], ue.SKY_ANGULAR, sky_ta, xp=jnp) / (safe / ue.C.pi)
        return values + jnp.where(sky_lw > 0., factor - 1., 0.) * sky_thermal

    # 只渲染有效相机射线，其他填入缺测值。
    def camera(sample):
        origin, direction, ray_valid, background = sample

        # 沿相机视线执行主射线追踪。
        def render(_):
            projection = _projection(materials, direction, s)
            sky = background if explicit_background else jnp.where(direction[1] > 0.0,
                                                                   directional_sky(direction, background), zero)
            return _trace(grid, materials, light, solar, incident, origin, direction, projection, -1, max_steps,
                          p, s, primary=True, background=sky, use_hotspot=True, periodic_axes=periodic_axes,
                          t_max=max_distance, surface_mesh=surface_mesh, surface_normals=normals,
                          hex_cone=None if grid.hex_lod is None else grid.hex_lod.cone, camera_direction=camera_direction)

        missing = _RayTransport(zero, jnp.ones((), dtype=zero.dtype), jnp.asarray(False), jnp.asarray(False))
        return lax.cond(ray_valid, render, lambda _: missing, None)

    inputs = origins.reshape((-1, 3)), directions.reshape((-1, 3)), valid.ravel(), background
    camera_steps = _path_capacity(grid, max_steps, any(periodic_axes))
    samples = _batched_map(jax.checkpoint(camera), inputs,
                           _map_batch(p, inputs[0].shape[0], camera_steps, wave.size, zero.dtype.itemsize))
    radiance = samples.radiance.reshape((*pixel_shape, wave.size))
    truncated = samples.truncated.reshape(pixel_shape)
    coverage = (1.0 - samples.escape).reshape(pixel_shape)
    hit = samples.hit.reshape(pixel_shape)
    if sample_axis is not None:
        axis = index(sample_axis)
        if not -len(pixel_shape) <= axis < len(pixel_shape) or not pixel_shape[axis]:
            raise ValueError("VoxelRT sample_axis must select a nonempty ray axis before xyz")
        axis %= len(pixel_shape)
        if initial_samples is not None:
            initial = index(initial_samples)
            if not 0 < initial < pixel_shape[axis]:
                raise ValueError("initial_samples requires initial and fallback rays on the subpixel axis")
            sample_shape = [1] * valid.ndim
            sample_shape[axis] = pixel_shape[axis]
            first = (jnp.arange(pixel_shape[axis]) < initial).reshape(sample_shape)
            initial_weight = jnp.where(first & valid, coverage, 0.).sum(axis=axis, keepdims=True)
            initial_valid = jnp.maximum((first & valid).sum(axis=axis, keepdims=True), 1)
            keep = first | (initial_weight <= p["image_coverage_min"] * initial_valid)
            radiance = jnp.where(keep[..., None], radiance, 0.0)
            coverage = jnp.where(keep, coverage, 0.0)
            valid, truncated, hit = (x & keep for x in (valid, truncated, hit))
        count = jnp.maximum(jnp.sum(valid, axis=axis), 1)
        first_ray = jnp.argmax(valid, axis=axis, keepdims=True)[..., None]
        directions = jnp.take_along_axis(directions, first_ray, axis=axis).squeeze(axis)
        radiance = jnp.sum(radiance, axis=axis) / count[..., None]
        coverage = jnp.sum(coverage, axis=axis) / count
        valid, truncated, hit = (jnp.any(values, axis=axis) for values in (valid, truncated, hit))
    coverage_min = p["image_coverage_min"] if coverage_normalized else 0.0
    covered = coverage > coverage_min
    if coverage_normalized:
        radiance = jnp.where(covered[..., None], radiance / jnp.where(covered, coverage, 1.0)[..., None], 0.0)
    mask = valid & ~truncated & covered & jnp.all(jnp.isfinite(radiance), axis=-1)
    referenced = light.reference > 0.0
    brf = jnp.pi * radiance / jnp.where(referenced, light.reference, 1.0)
    brf = jnp.where(~light.thermal & referenced & valid[..., None] & ~truncated[..., None], brf, jnp.nan)
    brightness = inverse_planck(radiance, wave, variant="hs", settings=s)
    brightness = jnp.where(light.thermal & (radiance > 0.0) & valid[..., None] & ~truncated[..., None], brightness, jnp.nan)
    image = VoxelRTImage(radiance, brf, brightness, mask, coverage, hit, truncated)
    if sensor_atmosphere is None or sensor_atmosphere.lut is None:
        return image
    return _sensor_path(image, wave, directions, sensor_atmosphere, s)


# 传感器订正后将各产品恢复到原图像形状。
def _sensor_path(image, wave, directions, atmosphere, s):
    shape = image.mask.shape
    count = image.mask.size
    flat = jax.tree.map(lambda value: value.reshape((count, *value.shape[len(shape):])), image)

    # 将可选参数广播到像素形状后展平，缺省项不变。
    def flatten(value):
        return None if value is None else jnp.broadcast_to(jnp.asarray(value), shape).reshape((count,))

    # 按波长、方向和查找表将像素辐射换算至传感器端。
    def correct(inputs):
        pixel, direction, altitude, water, visibility, enabled = inputs
        lookup = atmosphere._replace(altitude_m=altitude, water_vapor_cm=water, visibility_km=visibility, enabled=enabled)
        safe_direction = jnp.where(pixel.mask, direction, jnp.asarray((0.0, -1.0, 0.0), dtype=direction.dtype))
        return at_sensor(pixel, wave, safe_direction, lookup, settings=s)

    pixels = _batched_map(jax.checkpoint(correct), (
        flat, directions.reshape((count, 3)), flatten(atmosphere.altitude_m), flatten(atmosphere.water_vapor_cm),
        flatten(atmosphere.visibility_km), flatten(atmosphere.enabled),
    ), _map_batch(s.section("param.voxel_rt"), count, 1, wave.size, image.radiance.dtype.itemsize))
    return jax.tree.map(lambda value, original: value.reshape(original.shape), pixels, image)
