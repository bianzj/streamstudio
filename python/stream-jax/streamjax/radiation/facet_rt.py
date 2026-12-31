"""FacetRT transport and sensor products for an explicit triangle mesh."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from streamjax.core.settings import resolve
from streamjax.geometry.triangle_rays import build_triangle_bvh, trace_triangles, triangle_geometry
from streamjax.obs.planck import inverse_planck, planck
from streamjax.optics.hapke import (
    _fe_params, _lookup_coordinates, _lookup_fe, _solar_tables_fe, _thermal_hapke_fe,
)
from streamjax.radiation.facet_graph import (
    INACTIVE_SIDE, FacetGraph, Transfer, _transfer, facet_areas_from_vertices, load_facet_graph, make_facet_graph,
)


class FacetRTMaterial(NamedTuple):
    """Optical fields broadcast to [band, facet]. Temperatures may vary by side."""
    reflectance: object = None
    transmittance: object = None
    tir_reflectance: object = None
    tir_transmittance: object = None
    temperature_sunlit: object = None
    temperature_shaded: object = None
    texture_factor: object = 1.0
    background_hapke_strength: object = 0.0


class FacetRTLight(NamedTuple):
    """Direction points to the sun; optical forcing fields broadcast over bands."""
    sun_direction: object = None
    beam_normal: object = None
    sky_diffuse: object = None
    sky_temperature: object = None
    broadband_beam_normal: object = None
    broadband_sky_diffuse: object = None
    shortwave_irradiance: object = None
    mwir_beam: object = None
    mwir_sky: object = None


class FacetRTSpectrum(NamedTuple):
    """Transport fields indexed by (band, facet, side); state_radiance adds (sunlit, shaded)."""
    wavelength_nm: jax.Array
    thermal: jax.Array
    sun_direction: jax.Array
    sunlit_fraction: jax.Array
    reference_irradiance: jax.Array
    sky_radiance: jax.Array
    surface_radiance: jax.Array
    state_radiance: jax.Array
    transfer: Transfer


class FacetRTImage(NamedTuple):
    """Band-last sensor products plus per-ray first-hit side, lighting and metric distance."""
    radiance: jax.Array
    brf: jax.Array
    brightness_temperature: jax.Array
    mask: jax.Array
    facet: jax.Array
    side: jax.Array
    sunlit: jax.Array
    distance: jax.Array


class FacetRTResult(NamedTuple):
    """Fixed visibility graph, spectral solution and sensor-space first-hit products."""
    graph: FacetGraph
    spectrum: FacetRTSpectrum
    image: FacetRTImage


# 将顶点坐标提升为可用于连续计算的浮点类型。
def _vertices(vertices):
    vertices = jnp.asarray(vertices)
    if vertices.ndim != 3 or vertices.shape[1:] != (3, 3) or not len(vertices):
        raise ValueError("vertices must contain one or more triangles with shape [facet, 3, 3]")
    return vertices.astype(jnp.result_type(vertices, 1.0))


# 准备固定几何的包围体层次结构。
def _fixed_bvh(vertices, bvh):
    if bvh is None and not isinstance(vertices, jax.core.Tracer):
        return build_triangle_bvh(vertices)
    return bvh


# 归一化向量，零长度时保留原值。
def _unit(vector):
    squared = jnp.sum(vector * vector, axis=-1, keepdims=True)
    return vector / jnp.sqrt(jnp.where(squared > 0.0, squared, 1.0))


# 将光源方向转换为单位向量。
def _sun_direction(light, config):
    if light.sun_direction is None:
        zenith = jnp.deg2rad(config["solar_zenith_deg"])
        azimuth = jnp.deg2rad(config["solar_azimuth_deg"])
        return jnp.stack((jnp.sin(zenith) * jnp.cos(azimuth), jnp.cos(zenith),
                          jnp.sin(zenith) * jnp.sin(azimuth)))
    direction = jnp.asarray(light.sun_direction)
    if direction.shape != (3,):
        raise ValueError("sun_direction must be a single y-up vector of shape [3]")
    return _unit(direction)


# 在视平面上按行列偏移生成投影射线起点。
def _projection_rays(view, center, radius, depth_center, depth_radius, pixel_ids, raster_size):
    axis = np.array([0, 0, 1] if abs(view[2]) < 0.9 else [0, 1, 0])
    right = np.cross(axis, view)
    right /= np.linalg.norm(right)
    up = np.cross(view, right)
    cx = (2.0 * (pixel_ids % raster_size + 0.5) / raster_size - 1.0) * radius
    cy = (2.0 * (pixel_ids // raster_size + 0.5) / raster_size - 1.0) * radius
    depth = np.dot(depth_center - center, view) + depth_radius
    return center + depth * view + cx[:, None] * right + cy[:, None] * up


def periodic_triangles(vertices, offsets):
    """Return the central mesh followed by translated replicas in input order."""
    vertices = _vertices(vertices)
    offsets = jnp.asarray(offsets, dtype=vertices.dtype)
    if offsets.ndim != 2 or offsets.shape[1] != 3:
        raise ValueError("periodic offsets must have shape [replica, 3]")
    replicas = vertices[None, ...] + offsets[:, None, None, :]
    return jnp.concatenate((vertices, replicas.reshape(-1, 3, 3)), axis=0)


# 整理遮挡用三角形及其加速结构。
def _occlusion_scene(vertices, occlusion_vertices, bvh, occlusion_bvh):
    if occlusion_vertices is None:
        return vertices, bvh
    obscurers = _vertices(occlusion_vertices)
    if len(obscurers) % len(vertices) != 0:
        raise ValueError("occlusion geometry must start with the central mesh and contain full replicas")
    return obscurers, occlusion_bvh


# 用中心和半径描述投影覆盖范围。
def _bounds(vertices, config):
    minimum, maximum = vertices.min(axis=(0, 1)), vertices.max(axis=(0, 1))
    span = maximum - minimum
    center = minimum + span * 0.5
    radius = max(0.5 * np.linalg.norm(span) * config["projection_radius_scale"],
                 config["projection_radius_min"])
    return center, radius


def build_visibility_graph(vertices, *, is_ground=None, raster_size=64, directions_count=None,
                           ray_batch_size=2048, max_layers=None, ray_epsilon=1e-6, bvh=None,
                           occlusion_vertices=None, occlusion_bvh=None, settings=None) -> FacetGraph:
    """Build reciprocal CSR visibility by depth-sorting orthographic hemisphere samples.

    Construction is a host preprocessing step. Each ray traverses one triangle
    layer at a time. Graph memory is proportional to samples per batch plus the
    occupied CSR entries. A native graph may be loaded with load_facet_graph.
    """
    settings = resolve("fe", settings, ("fe",), "build_visibility_graph")
    config = settings.section("param.facet_rt")
    vertices = _vertices(vertices)
    obscurers, obscurer_bvh = _occlusion_scene(vertices, occlusion_vertices, bvh, occlusion_bvh)
    host_vertices, host_obscurers = np.asarray(vertices), np.asarray(obscurers)
    if not np.isfinite(host_obscurers).all():
        raise ValueError("vertices must be finite")
    if raster_size is None:
        raster_size = config["native_raster_size"]
    if directions_count is None:
        directions_count = config["hemisphere_directions"]
    facets = len(vertices)
    max_layers = len(obscurers) if max_layers is None else min(max_layers, len(obscurers))
    if min(raster_size, directions_count, ray_batch_size, max_layers) < 1 or ray_epsilon < 0.0:
        raise ValueError("sampling sizes must be positive and ray_epsilon must be nonnegative")

    sides = 2 * facets
    ground_facets = np.zeros(facets, dtype=bool) if is_ground is None else np.broadcast_to(is_ground, (facets,))
    ground_facets = np.flatnonzero(ground_facets)
    geometry = triangle_geometry(vertices)
    up = 2 * ground_facets + (np.asarray(geometry.normal)[ground_facets, 1] < 0.0)

    center, radius = _bounds(host_vertices, config)
    depth_center, depth_radius = _bounds(host_obscurers, config)

    y = (np.arange(directions_count) + 0.5) / directions_count
    azimuth = np.arange(directions_count) * config["golden_angle"]
    horizontal = np.sqrt(1.0 - y * y)
    views = np.stack((horizontal * np.cos(azimuth), y, horizontal * np.sin(azimuth)), axis=-1)

    denominator = np.zeros(sides, dtype=np.uint64)
    sky = np.zeros_like(denominator)
    ground = np.zeros_like(denominator)
    edges = Counter()
    obscurer_bvh = _fixed_bvh(obscurers, obscurer_bvh)

    # 从当前近裁剪距离继续查找下一层遮挡。
    @jax.jit
    def layer(origins, direction, near):
        return trace_triangles(obscurers, origins, direction, t_min=near, bvh=obscurer_bvh)

    dtype = host_vertices.dtype
    pixel_count = raster_size * raster_size
    for view in views:
        direction = jnp.asarray(-view, dtype=vertices.dtype)
        for begin in range(0, pixel_count, ray_batch_size):
            pixels = np.arange(begin, min(begin + ray_batch_size, pixel_count))
            projection = _projection_rays(view, center, radius, depth_center, depth_radius, pixels, raster_size)
            origins = jnp.asarray(projection, dtype=vertices.dtype)
            near = np.zeros(len(pixels), dtype=dtype)
            previous = np.full(len(pixels), -1, dtype=np.int64)
            previous_central = np.zeros(len(pixels), dtype=bool)
            for depth in range(max_layers + 1):
                hit = layer(origins, direction, near)
                facet = np.asarray(hit.facet)
                valid = facet >= 0
                if not np.any(valid):
                    break
                if depth == max_layers:
                    raise ValueError("visibility ray exceeded max_layers")
                hit_facet = facet[valid].astype(np.int64)
                camera_side = 2 * (hit_facet % facets) + ~np.asarray(hit.front)[valid]
                central = hit_facet < facets
                np.add.at(denominator, camera_side[central], 2)
                np.add.at(denominator, camera_side[central] ^ 1, 2)
                if depth == 0:
                    np.add.at(sky, camera_side[central], 2)
                else:
                    exited = (~valid) & previous_central
                    np.add.at(ground, previous[exited] ^ 1, 2)
                    a, b = previous[valid] ^ 1, camera_side
                    weight = previous_central[valid].astype(np.int64) + central
                    edge = (weight > 0) & (a != b)
                    packed = (np.minimum(a, b) * sides + np.maximum(a, b))[edge]
                    keys, inverse = np.unique(packed, return_inverse=True)
                    counts = np.zeros(len(keys), dtype=np.int64)
                    np.add.at(counts, inverse, weight[edge])
                    edges.update({int(key): int(count) for key, count in zip(keys, counts)})
                previous.fill(-1)
                previous[valid] = camera_side
                previous_central.fill(False)
                previous_central[valid] = central
                distance = np.asarray(hit.distance)
                next_near = np.maximum(distance + ray_epsilon, np.nextafter(distance, np.inf))
                near = np.where(valid, next_near, np.inf)
            remaining = previous[previous_central]
            np.add.at(ground, remaining ^ 1, 2)

    down = up ^ 1
    denominator[down] = 0
    sky[down] = 0
    ground[down] = INACTIVE_SIDE
    rows = np.zeros(sides + 1, dtype=np.int64)
    neighbor = np.empty(2 * len(edges), dtype=np.int64)
    edge_count = np.empty_like(neighbor)
    entries = []
    for key, count in edges.items():
        a, b = divmod(key, sides)
        entries.extend(((a, b, count), (b, a, count)))
    entries.sort()
    for index, (row, col, count) in enumerate(entries):
        rows[row + 1] += 1
        neighbor[index], edge_count[index] = col, count
    return make_facet_graph(denominator, sky, ground, np.cumsum(rows), neighbor, edge_count,
                            ground_sides=up, ground_areas=np.asarray(geometry.area)[ground_facets])


def sample_sunlit(vertices, sun_direction, *, samples_per_axis=None, ray_batch_size=8192,
                  t_min=1e-6, bvh=None, occlusion_vertices=None, occlusion_bvh=None, settings=None):
    """Estimate the visible area fraction of the sun-facing side of each triangle."""
    s = resolve("fe", settings, ("fe",), "sample_sunlit")
    samples_per_axis = (s["param.facet_rt.solar_subpixel_count"]
                        if samples_per_axis is None else samples_per_axis)
    if samples_per_axis < 1 or ray_batch_size < 1:
        raise ValueError("solar sampling sizes must be positive")
    vertices = _vertices(vertices)
    obscurers, obscurer_bvh = _occlusion_scene(vertices, occlusion_vertices, bvh, occlusion_bvh)
    sun_direction = _unit(jnp.asarray(sun_direction, dtype=vertices.dtype))
    if sun_direction.shape != (3,):
        raise ValueError("sun_direction must be a single y-up vector of shape [3]")
    normals = triangle_geometry(vertices).normal
    cosine = _dot(normals, sun_direction)
    positive = (sun_direction[1] > 0.0) & (cosine != 0.0)
    square = (jnp.arange(samples_per_axis, dtype=vertices.dtype) + 0.5) / samples_per_axis
    u, v = jnp.meshgrid(jnp.sqrt(square), square, indexing="ij")
    weights = jnp.stack((1.0 - u, u * (1.0 - v), u * v), axis=-1).reshape(-1, 3)

    samples = weights.shape[0]
    flat_count = len(vertices) * samples
    fractions = jnp.zeros(len(vertices), dtype=vertices.dtype)
    for start in range(0, flat_count, ray_batch_size):
        index = jnp.arange(start, min(start + ray_batch_size, flat_count))
        facet = index // samples
        points = jnp.sum(vertices[facet] * weights[index % samples, :, None], axis=-2)
        blocker = trace_triangles(obscurers, points, sun_direction, ignore_facet=facet,
                                  t_min=t_min, bvh=obscurer_bvh)
        fractions = fractions.at[facet].add((blocker.facet < 0).astype(vertices.dtype))
    fractions = jnp.where(positive, fractions / samples, 0.0)
    return jnp.stack((jnp.where(cosine > 0.0, fractions, 0.0),
                      jnp.where(cosine < 0.0, fractions, 0.0)), axis=-1)


# 沿最后一个坐标轴收缩向量分量。
def _dot(a, b):
    return jnp.sum(a * b, axis=-1)


# 缺省时使用备用值，否则转换成 JAX 数组。
def _given(value, fallback):
    return fallback if value is None else jnp.asarray(value)


# 把显式值或缺省值扩展到目标形状。
def _defaults(shape, value, fallback):
    return jnp.broadcast_to(_given(value, fallback), shape)


def mwir_solar_shape(wavelength_nm, *, settings=None):
    """Native 2.5–6 µm reflected solar spectral shape, per micrometer."""
    s = resolve("fe", settings, ("fe",), "mwir_solar_shape")
    config = s.section("param.facet_rt")
    wavelength = jnp.asarray(wavelength_nm)
    wavelength = wavelength.astype(jnp.result_type(wavelength, 1.0))
    minimum = config["thermal_wavelength_nm"]
    shape = jnp.asarray(config["mwir_solar_shape"], dtype=wavelength.dtype)
    knots = minimum + jnp.arange(shape.size) * config["mwir_solar_spacing_nm"]
    within_range = (wavelength > minimum) & (wavelength < config["mwir_solar_max_nm"])
    return jnp.where(within_range, jnp.interp(wavelength, knots, shape), 0.0)


# 区分热与光学波段，给出直射、天空和水平参考量。
def _light_fields(wavelength, sun, light, config, settings):
    bands = wavelength.shape
    cosine = jnp.maximum(sun[1], 0.0)
    broadband_direct = _given(light.broadband_beam_normal, config["beam_normal"])
    broadband_diffuse = _given(light.broadband_sky_diffuse, config["sky_diffuse"])
    direct = _defaults(bands, light.beam_normal, broadband_direct)
    direct = jnp.where(cosine > 0.0, direct, 0.0)
    diffuse = _defaults(bands, light.sky_diffuse, broadband_diffuse)
    total = _given(light.shortwave_irradiance, 0.0)
    total = jnp.where(total > 0.0, total, config["beam_normal"] * cosine + config["sky_diffuse"])
    reference = broadband_direct * cosine + broadband_diffuse
    minimum = config["thermal_wavelength_nm"]
    mwir = mwir_solar_shape(wavelength, settings=settings)
    valid = (cosine > 0.0) & (reference > settings["limit.facet_rt_mwir_reference_min"])
    scale = jnp.where(valid, total * mwir / (jnp.pi * jnp.where(valid, reference, 1.0)), 0.0)
    thermal = wavelength > minimum
    mwir_beam = _defaults(bands, light.mwir_beam, scale * broadband_direct)
    mwir_sky = _defaults(bands, light.mwir_sky, scale * broadband_diffuse * config["mwir_sky_ratio"])
    beam = jnp.where(thermal, mwir_beam, direct)
    sky_temperature = _given(light.sky_temperature, config["sky_temperature"])
    sky_thermal = planck(sky_temperature, wavelength, variant="hs", settings=settings) + mwir_sky
    return thermal, beam, jnp.where(thermal, sky_thermal, diffuse), direct * cosine + diffuse


# 对纹理上下两行的采样值做纵向插值。
def _texture_sample(texture, material, u, v):
    height, width = texture.shape[1:]
    x = (u - jnp.floor(u)) * width - 0.5
    y = (v - jnp.floor(v)) * height - 0.5
    floor_x, floor_y = jnp.floor(x), jnp.floor(y)
    x0, y0 = floor_x.astype(jnp.int32) % width, floor_y.astype(jnp.int32) % height
    x1, y1 = (x0 + 1) % width, (y0 + 1) % height
    dx, dy = x - floor_x, y - floor_y
    top = (1.0 - dx) * texture[material, y0, x0] + dx * texture[material, y0, x1]
    bottom = (1.0 - dx) * texture[material, y1, x0] + dx * texture[material, y1, x1]
    return (1.0 - dy) * top + dy * bottom


def reflectance_texture_factor(vertices, deviations, material_index, reflectance, transmittance=0.0, *,
                               repeat_size=1.0, strength=0.0, relative_std=0.0, settings=None):
    """Map normalized linear-luminance textures to mean-preserving per-facet factors.

    Input deviations have shape [material, row, column], or [row, column] for
    one material. Include all optical or energy bands in reflectance and
    transmittance ([band, material]) that must satisfy conservation.
    """
    s = resolve("fe", settings, ("fe",), "reflectance_texture_factor")
    vertices = _vertices(vertices)
    texture = jnp.asarray(deviations)
    texture = texture[None, ...] if texture.ndim == 2 else texture
    if texture.ndim != 3 or min(texture.shape) == 0:
        raise ValueError("texture deviations must have shape [material, row, column]")
    materials = texture.shape[0]
    material = jnp.broadcast_to(jnp.asarray(material_index, dtype=jnp.int32), (len(vertices),))
    valid = (material >= 0) & (material < materials)
    material = jnp.where(valid, material, 0)
    strength = jnp.broadcast_to(jnp.asarray(strength), (materials,))
    relative_std = jnp.broadcast_to(jnp.asarray(relative_std), (materials,))
    geometry = triangle_geometry(vertices)
    active = valid & ((strength[material] > 0.0) | (relative_std[material] > 0.0))
    area = jnp.where(active, geometry.area, 0.0)
    repeat = jnp.broadcast_to(jnp.asarray(repeat_size), (materials,))
    repeat = jnp.maximum(repeat[material], s["limit.facet_rt_texture_repeat_min"])
    north, up, east = (geometry.centroid / repeat[:, None]).T
    nx, ny, nz = jnp.abs(geometry.normal).T
    sample = (
        nx * _texture_sample(texture, material, east, -up)
        + ny * _texture_sample(texture, material, east, -north)
        + nz * _texture_sample(texture, material, north, -up)
    ) / jnp.maximum(nx + ny + nz, s["limit.facet_rt_texture_normal_min"])

    mass = jax.ops.segment_sum(area, material, num_segments=materials)
    safe_mass = jnp.where(mass > 0.0, mass, 1.0)
    mean = jax.ops.segment_sum(area * sample, material, num_segments=materials) / safe_mass
    deviation = jnp.where(area > 0.0, sample - mean[material], 0.0)
    variance = jax.ops.segment_sum(area * deviation**2, material, num_segments=materials) / safe_mass
    minimum = jax.ops.segment_min(deviation, material, num_segments=materials)
    maximum = jax.ops.segment_max(deviation, material, num_segments=materials)
    varies = variance > s["limit.facet_rt_texture_variance_min"]
    target = relative_std / jnp.sqrt(jnp.where(varies, variance, 1.0))
    scale = jnp.where(relative_std > 0.0, jnp.where(varies, target, 0.0), jnp.clip(strength, 0.0, 1.0))
    negative = minimum < 0.0
    cap = s["param.facet_rt.texture_deviation_cap"]
    scale = jnp.minimum(scale, jnp.where(negative, cap / jnp.where(negative, -minimum, 1.0), jnp.inf))

    rho, tau = jnp.broadcast_arrays(jnp.asarray(reflectance), jnp.asarray(transmittance))
    if rho.ndim > 2:
        raise ValueError("texture spectral properties must broadcast to [band, material]")
    bands = rho.shape[0] if rho.ndim == 2 else 1
    rho = jnp.clip(jnp.broadcast_to(rho, (bands, materials)), 0.0, 1.0)
    tau = jnp.clip(jnp.broadcast_to(tau, (bands, materials)), 0.0, 1.0 - rho)
    finite_cap = rho > s["limit.facet_rt_texture_material_rho_min"]
    factor_cap = jnp.min(jnp.where(finite_cap, (1.0 - tau) / jnp.where(finite_cap, rho, 1.0), jnp.inf), axis=0)
    bounded = (maximum > 0.0) & jnp.isfinite(factor_cap)
    available = jnp.where(bounded, jnp.maximum(factor_cap - 1.0, 0.0), 0.0)
    conservative = available / jnp.where(bounded, maximum, 1.0)
    scale = jnp.minimum(scale, jnp.where(bounded, conservative, jnp.inf))
    return 1.0 + jnp.maximum(scale[material], 0.0) * deviation


# 在方向查找表相邻记录间线性插值。
def _directional_table(base, cosine, table, p):
    table = jnp.asarray(table)
    i, x = _lookup_coordinates(base / p.solar_base_max, p.base_count)
    j, y = _lookup_coordinates(cosine, p.cosine_count)
    low = (1.0 - y) * table[i, j] + y * table[i, j + 1]
    high = (1.0 - y) * table[i + 1, j] + y * table[i + 1, j + 1]
    return (1.0 - x) * low + x * high


def _background_optics(reflectance, transmittance, thermal, normal, sun, ground, strength, settings):
    """Return conserving diffuse/beam albedo and the native nadir image factors."""
    eps = 1.0 - reflectance - transmittance
    p = _fe_params(settings)
    base = jnp.minimum(reflectance, p.solar_base_max)
    rho = jnp.where(ground & ~thermal, base, reflectance)
    if isinstance(strength, (float, int)) and strength <= 0.0:
        return rho, rho, rho, jnp.ones_like(rho), eps

    strength = jnp.asarray(strength)[..., None]
    blend = jnp.where(ground, jnp.clip(strength, 0.0, 1.0), 0.0)
    incoming = _dot(normal, sun)
    mu0 = jnp.maximum(jnp.abs(incoming), p.cosine_min)[:, None]
    mu = jnp.maximum(jnp.abs(normal[:, 1]), p.cosine_min)[:, None]
    folded = jnp.where(incoming < 0.0, -1.0, 1.0) * jnp.where(normal[:, 1] < 0.0, -1.0, 1.0)
    phase_cosine = jnp.clip(folded * sun[1], -1.0, 1.0)[:, None]
    sin_squared = 1.0 - phase_cosine
    positive = sin_squared > 0.0
    half_sine = jnp.where(positive, jnp.sqrt(jnp.where(positive, sin_squared, 1.0)), 0.0)
    cos_squared = 1.0 + phase_cosine
    positive = cos_squared > 0.0
    half_cosine = jnp.where(positive, jnp.sqrt(jnp.where(positive, cos_squared, 1.0)), 0.0)
    opposition = p.opposition_amplitude * half_cosine / (half_cosine + half_sine / p.opposition_width)
    albedo = jnp.clip(4.0 * base / (1.0 + base) ** 2, p.albedo_min, p.albedo_max)
    gamma = jnp.sqrt(jnp.maximum(1.0 - albedo, p.gamma_squared_min))

    # 按方向余弦评价 Hapke 多次散射的 H 函数。
    def h(cosine):
        return (1.0 + 2.0 * cosine) / (1.0 + 2.0 * cosine * gamma)

    directional = albedo / (4.0 * jnp.pi) * mu0 / jnp.maximum(mu0 + mu, p.cosine_sum_min)
    directional *= opposition + h(mu0) * h(mu)
    nadir = albedo / (8.0 * jnp.pi) * h(1.0) ** 2
    factor = jnp.clip(base * directional / mu0 / jnp.maximum(nadir, p.normalizer_min), 0.0, 1.0)
    table, mean_table = _solar_tables_fe(p)
    mean = jnp.maximum(_lookup_fe(mean_table, base / p.solar_base_max), p.normalizer_min)
    beam = jnp.clip(base * _directional_table(base, mu0, table, p) / mean, 0.0, p.solar_base_max)
    diffuse_image = base * _directional_table(base, mu, table, p) / mean
    beam = jnp.where(thermal, rho, rho + blend * (beam - rho))
    image_eps = jnp.where(thermal, _thermal_hapke_fe(eps, mu, blend, p), eps)
    thermal_image = jnp.clip(1.0 - transmittance - image_eps, 0.0, 1.0)
    optical_image = rho + blend * (factor * base / mean - rho)
    image_beam = jnp.where(thermal, thermal_image, optical_image)
    image_diffuse = jnp.where(thermal, thermal_image, rho + blend * (diffuse_image - rho))
    valid_rho = rho > 0.0
    diffuse_scale = jnp.where(valid_rho, image_diffuse / jnp.where(valid_rho, rho, 1.0), 1.0)
    return rho, beam, image_beam, diffuse_scale, image_eps


# 将输入展开为每个面元两侧各一个数值。
def _side_values(values, fallback, facets):
    value = _given(values, fallback)
    if jnp.ndim(value) <= 1:
        value = jnp.broadcast_to(value, (facets,))[:, None]
    return jnp.broadcast_to(value, (facets, 2))


def solve_spectrum(graph, vertices, wavelengths_nm, material: FacetRTMaterial, light: FacetRTLight, *,
                   is_ground=None, sunlit=None, thermal_sunlit=None, samples_per_axis=None, bvh=None,
                   occlusion_vertices=None, occlusion_bvh=None, iterations=None, initial=None,
                   mode="exact", settings=None) -> FacetRTSpectrum:
    """Solve spectral reflection, transmission and Planck emission on a fixed graph."""
    s = resolve("fe", settings, ("fe",), "solve_spectrum")
    config = s.section("param.facet_rt")
    vertices = _vertices(vertices)
    wavelengths = jnp.atleast_1d(jnp.asarray(wavelengths_nm))
    wavelengths = wavelengths.astype(jnp.result_type(wavelengths, 1.0))
    if wavelengths.ndim != 1 or not wavelengths.size:
        raise ValueError("at least one wavelength in nanometers is required")
    facets = len(vertices)
    sides = 2 * facets
    if graph.denominator.shape != (sides,):
        raise ValueError("the graph must have two sides for each triangle")

    ground = (jnp.any(graph.ground_count.reshape(facets, 2) == INACTIVE_SIDE, axis=-1)
              if is_ground is None else jnp.broadcast_to(jnp.asarray(is_ground, dtype=bool), (facets,)))
    sun = _sun_direction(light, config)
    normal = triangle_geometry(vertices).normal
    cosine = _dot(normal, sun)
    side_cosines = jnp.maximum(jnp.stack((cosine, -cosine), axis=-1), 0.0)
    if sunlit is None:
        sunlit = sample_sunlit(vertices, sun, samples_per_axis=samples_per_axis, bvh=bvh,
                               occlusion_vertices=occlusion_vertices, occlusion_bvh=occlusion_bvh, settings=s)
    sunlit = jnp.clip(jnp.asarray(sunlit).reshape(facets, 2), 0.0, 1.0)
    thermal, beam, sky, reference = _light_fields(wavelengths, sun, light, config, s)

    shape = wavelengths.size, facets
    o_rho = _defaults(shape, material.reflectance,
                      jnp.where(ground, s["param.spectral.ground_reflectance_fallback"],
                                s["param.spectral.leaf_reflectance_fallback"]))
    o_tau = _defaults(shape, material.transmittance,
                      jnp.where(ground, s["param.spectral.ground_transmittance_fallback"],
                                s["param.spectral.leaf_transmittance_fallback"]))
    default_tir = jnp.where(ground, config["ground_tir_reflectance"], config["object_tir_reflectance"])
    t_rho = _side_values(material.tir_reflectance, default_tir, facets)
    t_tau = _side_values(material.tir_transmittance, 0.0, facets)
    is_thermal = thermal[:, None, None]
    textured = o_rho * jnp.asarray(material.texture_factor)
    rho = jnp.clip(jnp.where(is_thermal, t_rho, textured[..., None]), 0.0, 1.0)
    tau = jnp.clip(jnp.where(is_thermal, t_tau, o_tau[..., None]), 0.0, 1.0 - rho)
    rho, beam_rho, image_rho, diffuse_scale, image_eps = _background_optics(
        rho, tau, is_thermal, normal, sun, ground[:, None], material.background_hapke_strength, s
    )
    eps = 1.0 - rho - tau

    default_lit = jnp.where(ground, config["ground_temperature_sunlit"], config["object_temperature_sunlit"])
    default_shade = jnp.where(ground, config["ground_temperature_shaded"], config["object_temperature_shaded"])
    lit_temperature = _side_values(material.temperature_sunlit, default_lit, facets)
    shade_temperature = _side_values(material.temperature_shaded, default_shade, facets)
    lit_blackbody = jnp.where(thermal[:, None, None],
                             planck(lit_temperature, wavelengths[:, None, None], variant="hs", settings=s), 0.0)
    shade_blackbody = jnp.where(thermal[:, None, None],
                               planck(shade_temperature, wavelengths[:, None, None], variant="hs", settings=s), 0.0)
    illuminated = jnp.sum(sunlit, axis=-1, keepdims=True) if thermal_sunlit is None else _side_values(
        thermal_sunlit, 0.0, facets
    )
    illuminated = jnp.clip(illuminated, 0.0, 1.0)
    emission = eps * (illuminated * lit_blackbody + (1.0 - illuminated) * shade_blackbody)
    full_beam = beam[:, None, None] * side_cosines
    direct = full_beam * sunlit
    source = emission + (beam_rho - rho) * direct

    if iterations is None:
        key = "radiosity_exact_max_iterations" if mode == "exact" else "shortwave_radiosity_max_iterations"
        iterations = s["control." + key]
    # Spectral bands mix emission and reflection in one linear system.
    transfer = _transfer(graph, rho.reshape(-1, sides), tau.reshape(-1, sides), source.reshape(-1, sides),
                         direct.reshape(-1, sides), sky, initial, iterations, None, mode, s, None, iterations)
    radiosity = transfer.radiosity.reshape(-1, facets, 2)
    shared = radiosity - rho * direct - tau * direct[..., ::-1] - source
    diffuse = diffuse_scale * shared
    lit = diffuse + image_rho * full_beam + tau * full_beam[..., ::-1] + image_eps * lit_blackbody
    shade = diffuse + image_eps * shade_blackbody
    factor = jnp.where(thermal, 1.0, 1.0 / jnp.pi)
    state_radiance = jnp.maximum(jnp.stack((lit, shade), axis=-1), 0.0) * factor[:, None, None, None]
    surface_radiance = jnp.maximum(radiosity, 0.0) * factor[:, None, None]
    return FacetRTSpectrum(wavelengths, thermal, sun, sunlit, reference, sky * factor,
                           surface_radiance, state_radiance, transfer)


def render_rays(vertices, spectrum: FacetRTSpectrum, origins, directions, *, t_min=1e-6,
                t_max=jnp.inf, shadow_t_min=1e-6, bvh=None, occlusion_vertices=None,
                occlusion_bvh=None, settings=None) -> FacetRTImage:
    """Gather first-hit radiance, optical BRF and thermal BT with bands last."""
    s = resolve("fe", settings, ("fe",), "render_rays")
    vertices = _vertices(vertices)
    hit = trace_triangles(vertices, origins, directions, t_min=t_min, t_max=t_max, bvh=bvh)
    valid = hit.facet >= 0
    facet = jnp.maximum(hit.facet, 0)
    side = (~hit.front).astype(jnp.int32)
    # Reuse the triangle's barycentric point. It also works for non-unit view rays.
    barycentric = jnp.where(valid[..., None], hit.barycentric, 0.0)
    point = jnp.sum(vertices[facet] * barycentric[..., None], axis=-2)
    obscurers, obscurer_bvh = _occlusion_scene(vertices, occlusion_vertices, bvh, occlusion_bvh)
    light = trace_triangles(obscurers, point, spectrum.sun_direction, ignore_facet=facet,
                            t_min=shadow_t_min, bvh=obscurer_bvh)
    facing = jnp.abs(_dot(triangle_geometry(vertices).normal[facet], spectrum.sun_direction)) > 0.0
    sunlit = valid & facing & (spectrum.sun_direction[1] > 0.0) & (light.facet == -1)
    state = jnp.where(sunlit, 0, 1)
    surface = jnp.moveaxis(spectrum.state_radiance[:, facet, side, state], 0, -1)
    radiance = jnp.where(valid[..., None], surface, spectrum.sky_radiance)
    reference = spectrum.reference_irradiance
    minimum = s["limit.facet_rt_brf_reference_min"]
    finite_reference = reference > minimum
    brf = jnp.pi * radiance / jnp.where(finite_reference, reference, 1.0)
    brf = jnp.where(valid[..., None] & finite_reference & ~spectrum.thermal, brf, 0.0)
    brightness = inverse_planck(radiance, spectrum.wavelength_nm, variant="hs", settings=s)
    brightness = jnp.where(spectrum.thermal, brightness, 0.0)
    return FacetRTImage(radiance, brf, brightness, valid, hit.facet, jnp.where(valid, side, -1),
                        sunlit, hit.distance)


def facet_rt(vertices, wavelengths_nm, material: FacetRTMaterial, light: FacetRTLight, origins, directions, *,
             graph=None, bvh=None, is_ground=None, sunlit=None, raster_size=64, directions_count=None,
             samples_per_axis=None, iterations=None, mode="exact", periodic_offsets=None,
             occlusion_bvh=None, settings=None) -> FacetRTResult:
    """Run FacetRT. Pass a prebuilt graph for JIT, inversion or a native large scene."""
    vertices = _vertices(vertices)
    bvh = _fixed_bvh(vertices, bvh)
    occlusion = None if periodic_offsets is None else periodic_triangles(vertices, periodic_offsets)
    if occlusion is not None:
        occlusion_bvh = _fixed_bvh(occlusion, occlusion_bvh)
    if isinstance(graph, (str, Path)):
        graph = load_facet_graph(graph, facet_areas=facet_areas_from_vertices(vertices))
    if graph is None:
        graph = build_visibility_graph(vertices, is_ground=is_ground, raster_size=raster_size,
                                       directions_count=directions_count, bvh=bvh, occlusion_vertices=occlusion,
                                       occlusion_bvh=occlusion_bvh, settings=settings)
    spectrum = solve_spectrum(graph, vertices, wavelengths_nm, material, light, is_ground=is_ground,
                              sunlit=sunlit, samples_per_axis=samples_per_axis, bvh=bvh,
                              occlusion_vertices=occlusion, occlusion_bvh=occlusion_bvh,
                              iterations=iterations, mode=mode, settings=settings)
    image = render_rays(vertices, spectrum, origins, directions, bvh=bvh, occlusion_vertices=occlusion,
                        occlusion_bvh=occlusion_bvh, settings=settings)
    return FacetRTResult(graph, spectrum, image)

