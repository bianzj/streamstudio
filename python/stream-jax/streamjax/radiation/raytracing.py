"""Spectral RayTracing on a triangle scene with differentiable path weights."""
from __future__ import annotations

from operator import index
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from streamjax.core.settings import resolve
from streamjax.geometry.triangle_rays import build_triangle_bvh, trace_triangles, triangle_geometry
from streamjax.obs.planck import inverse_planck, planck
from streamjax.obs.rt_image import SensorAtmosphere, at_sensor
from streamjax.optics.hapke import _fe_params, _hapke_shape
from streamjax.radiation.facet_rt import FacetRTLight, _light_fields, _side_values, _sun_direction, periodic_triangles
from streamjax.radiation.raytracing_sampling import adaptive_counts, concentric_cosine, sobol_pair, sobol_seed, tile_mean


class RayTracingScene(NamedTuple):
    """World triangles and one material ID per triangle.

    Temperatures are in K, scalar or per triangle and oriented side.
    Normals can be face normals or vertex normals. Periodic offsets are
    finite replicas and exclude the untranslated mesh.
    """
    vertices: jax.Array
    material_id: jax.Array
    temperature_sunlit: jax.Array | None = None
    temperature_shaded: jax.Array | None = None
    shading_normals: jax.Array | None = None
    texture_factor: jax.Array = 1.0
    periodic_offsets: jax.Array | None = None
    background_hapke_strength: jax.Array | None = None


class RayTracingOptics(NamedTuple):
    """Spectral material fields on [material, band], or broadcast to it.

    Per-material constants use shape [material, 1].
    """
    reflectance: jax.Array
    transmittance: jax.Array = 0.0
    specular_fraction: jax.Array = 0.0
    specular_roughness: jax.Array = 0.25
    background_hapke_strength: jax.Array = 0.0


class RayTracingSampling(NamedTuple):
    """Production budget, accepted samples, scout attempts, edge attempts and rejected paths."""

    requested: jax.Array
    used: jax.Array
    scout: jax.Array
    fallback: jax.Array
    dropped: jax.Array


class RayTracingImage(NamedTuple):
    """Sensor products and the nominal path error before optional atmosphere."""

    radiance: jax.Array
    brf: jax.Array
    brightness_temperature: jax.Array
    mask: jax.Array
    coverage: jax.Array
    facet: jax.Array
    distance: jax.Array
    standard_error: jax.Array
    sampling: RayTracingSampling | None = None


# 按材料存储反透射谱、镜面权重、粗糙度和 Hapke 参数。
class _Optics(NamedTuple):
    rho: jax.Array
    tau: jax.Array
    specular: jax.Array
    roughness: jax.Array
    hapke: jax.Array


# 绑定三角形、着色属性、材料索引、两种温度状态和 BVH。
class _Mesh(NamedTuple):
    vertices: jax.Array
    normals: jax.Array
    shading: jax.Array | None
    material: jax.Array
    sunlit: jax.Array
    shaded: jax.Array
    texture: jax.Array
    hapke: jax.Array | None
    bvh: object


# 记录波长、热波段标记及太阳和天空边界源。
class _Illumination(NamedTuple):
    wavelength: jax.Array
    thermal: jax.Array
    sun: jax.Array
    beam: jax.Array
    sky_scattered: jax.Array
    sky_thermal: jax.Array
    reference: jax.Array


class _Path(NamedTuple):
    """One ray with bandwise throughput and accumulated radiance, carried between bounces."""
    origin: jax.Array
    direction: jax.Array
    ignore: jax.Array
    throughput: jax.Array
    radiance: jax.Array
    active: jax.Array


# 跟踪样本一二阶和、有效计数及命中几何。
class _SampleStats(NamedTuple):
    total: jax.Array
    squared: jax.Array
    used: jax.Array
    hits: jax.Array
    dropped: jax.Array
    facet: jax.Array
    distance: jax.Array
    direction: jax.Array


# 沿三维分量轴求点积。
def _dot(a, b):
    return jnp.sum(a * b, axis=-1)


# 返回单位方向和有效标记，退化方向使用备用向量。
def _unit(vector, fallback):
    finite = jnp.all(jnp.isfinite(vector), axis=-1)
    vector = jnp.where(finite[..., None], vector, 0.0)
    scale = jnp.max(jnp.abs(vector), axis=-1)
    valid = finite & (scale > 0.0)
    scaled = vector / jnp.where(valid, scale, 1.0)[..., None]
    length = jnp.sqrt(jnp.where(valid, _dot(scaled, scaled), 1.0))
    return jnp.where(valid[..., None], scaled / length[..., None], fallback), valid


# 把场景输入编排为追踪所需的网格、材料与光源。
def _prepare(scene, optics, wavelengths, light, bvh, s):
    config = s.section("param.facet_rt")
    vertices = jnp.asarray(scene.vertices)
    wave = jnp.atleast_1d(jnp.asarray(wavelengths))
    rho = jnp.asarray(optics.reflectance)
    if vertices.ndim != 3 or vertices.shape[1:] != (3, 3) or not vertices.shape[0]:
        raise ValueError("RayTracing requires a nonempty array of [triangle, vertex, xyz]")
    if wave.ndim != 1 or not wave.size or rho.ndim != 2 or not rho.shape[0] or rho.shape[-1] != wave.size:
        raise ValueError("RayTracing needs matching wavelengths and [material, wavelength] reflectance")
    dtype = jnp.result_type(vertices, wave, rho, 1.0)
    vertices, wave, rho = (value.astype(dtype) for value in (vertices, wave, rho))
    normals = triangle_geometry(vertices).normal
    shading = None if scene.shading_normals is None else jnp.asarray(scene.shading_normals, dtype=dtype)
    if shading is not None and shading.shape not in (normals.shape, vertices.shape):
        raise ValueError("shading normals must be [triangle, xyz] or [triangle, vertex, xyz]")
    ids = jnp.asarray(scene.material_id, dtype=jnp.int32)
    count = len(vertices)
    if ids.shape != (count,):
        raise ValueError("each triangle needs one RayTracing material ID")
    temperature_sun = _side_values(scene.temperature_sunlit, config["object_temperature_sunlit"], count).astype(dtype)
    temperature_shade = _side_values(scene.temperature_shaded, config["object_temperature_shaded"], count).astype(dtype)
    texture = jnp.broadcast_to(jnp.asarray(scene.texture_factor, dtype=dtype), (count,))
    hapke = None
    if scene.background_hapke_strength is not None:
        hapke = jnp.clip(jnp.broadcast_to(jnp.asarray(scene.background_hapke_strength, dtype=dtype), (count,)), 0.0, 1.0)
    if scene.periodic_offsets is not None:
        vertices = periodic_triangles(vertices, scene.periodic_offsets)
    if bvh is None and not isinstance(vertices, jax.core.Tracer):
        bvh = build_triangle_bvh(vertices)
    mesh = _Mesh(vertices, normals, shading, ids, temperature_sun, temperature_shade, texture, hapke, bvh)

    # 将光谱属性扩展到反射率表的形状和精度。
    def spectral(values):
        return jnp.broadcast_to(jnp.asarray(values, dtype=dtype), rho.shape)

    rho = jnp.clip(rho, 0.0, 1.0)
    tau = jnp.clip(spectral(optics.transmittance), 0.0, 1.0 - rho)
    material = _Optics(rho, tau, jnp.clip(spectral(optics.specular_fraction), 0.0, 1.0),
                       spectral(optics.specular_roughness), jnp.clip(spectral(optics.background_hapke_strength), 0.0, 1.0))
    sun = _sun_direction(light, config).astype(dtype)
    thermal, beam, sky, reference = _light_fields(wave, sun, light, config, s)
    beam, sky, reference = (value.astype(dtype) for value in (beam, sky, reference))
    # The FacetRT MWIR source is already in radiance units. The path
    # estimator uses beam-normal spectral irradiance before applying π·BRDF.
    beam = jnp.where(thermal, jnp.pi * beam, beam)
    sky_temperature = config["sky_temperature"] if light.sky_temperature is None else light.sky_temperature
    sky_temperature = jnp.asarray(sky_temperature, dtype=dtype)
    sky_thermal = jnp.where(thermal, planck(sky_temperature, wave, variant="hs", settings=s), 0.0)
    sky_scattered = jnp.where(thermal, jnp.maximum(0.0, sky - sky_thermal), sky / jnp.pi)
    illumination = _Illumination(wave, thermal, sun, beam, sky_scattered, sky_thermal, reference)
    return mesh, material, illumination


# 忽略出发面元，未遇其他遮挡才允许光源可见。
def _shadow(mesh, position, normal, direction, ignore, offset):
    side = jnp.where(_dot(normal, direction) >= 0.0, 1.0, -1.0)
    point = position + side * offset * normal
    return trace_triangles(mesh.vertices, point, direction, ignore_facet=ignore,
                           t_min=offset, bvh=mesh.bvh).facet < 0


# 在极坐标与同心圆映射间选择余弦半球采样方式。
def _cosine_sample(normal, uniforms, quasi=False):
    pole = jnp.where(jnp.abs(normal[1]) < 0.95, jnp.asarray((0.0, 1.0, 0.0), dtype=normal.dtype),
                     jnp.asarray((0.0, 0.0, 1.0), dtype=normal.dtype))
    tangent, _ = _unit(jnp.cross(pole, normal), pole)
    bitangent = jnp.cross(normal, tangent)
    # 从半径和方位角构造局地半球方向。
    def polar():
        radius = jnp.sqrt(uniforms[0])
        azimuth = 2.0 * jnp.pi * uniforms[1]
        return radius * (jnp.cos(azimuth) * tangent + jnp.sin(azimuth) * bitangent) + jnp.sqrt(1.0 - uniforms[0]) * normal

    # 将同心圆采样坐标变换到世界空间的切线基。
    def concentric():
        x, y, z = concentric_cosine(uniforms)
        return x * tangent + y * bitangent + z * normal

    return polar() if quasi is False else lax.cond(quasi, concentric, polar)


# 相对天底方向归一化发射率形状并按强度混合。
def _emissivity(rho, tau, view, normal, strength, p):
    base = jnp.clip(1.0 - rho - tau, 0.0, 1.0)
    albedo = jnp.clip(1.0 - base**2, p.albedo_min, p.albedo_max)
    mu = jnp.maximum(jnp.abs(_dot(normal, view)), p.cosine_min)
    shape = _hapke_shape(mu, p.thermal_roughness, albedo)
    nadir = _hapke_shape(1.0, p.thermal_roughness, albedo)
    return base + strength * (jnp.clip(base * shape / jnp.maximum(nadir, p.normalizer_min), 0.0, 1.0) - base)


# 非正输入直接返回零，避免在无效分支对根号求导。
def _positive_sqrt(value):
    positive = value > 0.0
    return jnp.where(positive, jnp.sqrt(jnp.where(positive, value, 1.0)), 0.0)


# 根据镜面项是否开启选择 Phong 或漫反射结果。
def _reflection(rho, material, incoming, outgoing, normal, config, p):
    cosine_in = jnp.maximum(_dot(normal, incoming), p.cosine_min)
    cosine_out = jnp.maximum(_dot(normal, outgoing), p.cosine_min)
    cosine_phase = jnp.clip(_dot(incoming, outgoing), -1.0, 1.0)
    a = p.opposition_width * _positive_sqrt(1.0 + cosine_phase)
    opposition = p.opposition_amplitude * a / (a + _positive_sqrt(1.0 - cosine_phase))
    base = jnp.minimum(rho, p.solar_base_max)
    albedo = jnp.clip(4.0 * base / (1.0 + base)**2, p.albedo_min, p.albedo_max)
    gamma = jnp.sqrt(jnp.maximum(1.0 - albedo, p.gamma_squared_min))

    # 由方向余弦计算多次散射修正项。
    def h(mu):
        return (1.0 + 2.0 * mu) / (1.0 + 2.0 * mu * gamma)

    factor = albedo / (4.0 * jnp.pi)
    kernel = factor * (opposition + h(cosine_in) * h(cosine_out)) / jnp.maximum(cosine_in + cosine_out, p.cosine_sum_min)
    reference = factor * 0.5 * h(1.0)**2
    hapke = jnp.clip(base * kernel / jnp.maximum(reference, p.normalizer_min), 0.0, config["hapke_reflection_max"])
    diffuse = rho + material.hapke * (hapke - rho)

    alpha = jnp.clip(material.roughness, config["specular_roughness_min"], 1.0)
    exponent = 2.0 / alpha**2 - 2.0
    reflected = 2.0 * cosine_in * normal - incoming
    cosine = jnp.clip(_dot(reflected, outgoing), 0.0, 1.0)
    lobe = jnp.where(cosine > 0.0, 0.5 * (exponent + 2.0) * jnp.where(cosine > 0.0, cosine, 1.0)**exponent, 0.0)
    phong = rho * (1.0 + material.specular * (lobe - 1.0))
    return jnp.where(material.specular > 0.0, phong, diffuse)


# 按出入射半球关系选择反射或透射权重。
def _scattering(rho, material, incoming, outgoing, normal, config, p):
    mu = _dot(normal, incoming)
    reflected = _reflection(rho, material, jnp.where(mu >= 0.0, incoming, -incoming), outgoing, normal, config, p)
    return jnp.where(mu >= 0.0, reflected, material.tau)


# 更新路径权重和累计辐亮度，沿几何法线偏移下一起点。
def _vertex(mesh, all_material, illumination, path, hit, uniforms, quasi, config, p, s):
    facet = hit.facet % mesh.normals.shape[0]
    original_normal = mesh.normals[facet]
    geometric = jnp.where(hit.front, original_normal, -original_normal)
    if mesh.shading is None:
        normal = geometric
    else:
        normal = mesh.shading[facet]
        if mesh.shading.ndim == 3:
            normal = jnp.sum(normal * hit.barycentric[:, None], axis=0)
        normal, _ = _unit(normal, geometric)
        normal = jnp.where(_dot(normal, geometric) >= 0.0, normal, -normal)
        normal = jnp.where(_dot(normal, -path.direction) > 0.0, normal, geometric)
    position = jnp.sum(mesh.vertices[hit.facet] * hit.barycentric[:, None], axis=0)
    material_id = mesh.material[facet]
    valid_material = (material_id >= 0) & (material_id < all_material.rho.shape[0])
    material = jax.tree.map(lambda value: value[jnp.clip(material_id, 0, all_material.rho.shape[0] - 1)], all_material)
    if mesh.hapke is not None:
        material = material._replace(hapke=mesh.hapke[facet])
    rho = jnp.where(illumination.thermal, material.rho, material.rho * mesh.texture[facet])
    rho = jnp.clip(rho, 0.0, 1.0 - material.tau)
    outgoing = -path.direction
    offset = config["ray_offset"]
    up = illumination.sun[1] > 0.0
    sunlit = lax.cond(up, lambda: _shadow(mesh, position, geometric, illumination.sun, hit.facet, offset),
                     lambda: jnp.asarray(False))
    sun_mu = jnp.abs(_dot(normal, illumination.sun))
    direct = illumination.beam * jnp.where(sunlit, sun_mu / jnp.pi, 0.0)
    direct *= _scattering(rho, material, illumination.sun, outgoing, normal, config, p)
    side = jnp.where(hit.front, 0, 1)
    temperature = jnp.where(sunlit, mesh.sunlit[facet, side], mesh.shaded[facet, side])
    emitted = planck(temperature, illumination.wavelength, variant="hs", settings=s)
    emitted *= _emissivity(rho, material.tau, outgoing, normal, material.hapke, p)
    emitted = jnp.where(illumination.thermal, emitted, 0.0)

    sky_direction = _cosine_sample(normal, uniforms[:2], quasi)
    sky_direction = jnp.where(sky_direction[1] >= 0.0, sky_direction, -sky_direction)
    sky_visible = lax.cond(jnp.any(illumination.sky_scattered > 0.0),
                           lambda: _shadow(mesh, position, geometric, sky_direction, hit.facet, offset),
                           lambda: jnp.asarray(False))
    sky = illumination.sky_scattered * _scattering(rho, material, sky_direction, outgoing, normal, config, p)
    radiance = path.radiance + jnp.where(valid_material, path.throughput * (
        direct + emitted + jnp.where(sky_visible, sky, 0.0)), 0.0)

    # Use a fixed spectral proposal for both directions. This keeps a path
    # available to the tangent even when a band's transmission is zero.
    probability = config["reflection_sample_probability"]
    reflect = uniforms[4] < probability
    sampled = _cosine_sample(normal, uniforms[2:4], quasi)
    direction = jnp.where(reflect, sampled, -sampled)
    weight = jnp.where(reflect, _reflection(rho, material, sampled, outgoing, normal, config, p) / probability,
                       material.tau / (1.0 - probability))
    advance_side = jnp.where(_dot(geometric, direction) >= 0.0, 1.0, -1.0)
    return _Path(position + advance_side * offset * geometric, direction, hit.facet,
                 path.throughput * weight, radiance, valid_material)


# 在深度预算内跟踪单条路径并取累计辐亮度。
def _sample_path(mesh, material, illumination, origin, direction, primary, random_key, depth, config, p, s,
                 qmc_seed=None, sample_index=0):
    dtype = illumination.wavelength.dtype
    uniforms = jax.random.uniform(random_key, (depth, 6), dtype=dtype)
    qmc_depth = 0 if qmc_seed is None else min(depth, config["sobol_vertex_depth"])
    if qmc_depth:
        pair_ids = jnp.arange(1, 3 * qmc_depth + 1, dtype=jnp.uint32)
        points = sobol_pair(sample_index, pair_ids, qmc_seed, dtype=dtype).reshape(qmc_depth, 3, 2)
        choices = points[:, 2, ::-1]
        paired = jnp.concatenate((points[:, 0], points[:, 1], choices), axis=-1)
        uniforms = uniforms.at[:qmc_depth].set(paired)
    initial = _Path(origin, direction, jnp.int32(-1), jnp.ones_like(illumination.wavelength),
                    jnp.zeros_like(illumination.wavelength), jnp.asarray(True))

    # 只对仍活动的路径执行下一跳。
    def bounce(i, state):
        # 按生存概率决定继续追踪还是终止路径。
        def advance():
            roulette = i >= config["roulette_from_depth"]
            maximum = lax.stop_gradient(jnp.max(state.throughput))
            survive = jnp.where(roulette, jnp.clip(maximum, config["roulette_min_probability"], 1.0), 1.0)

            # 根据是否命中面元选择顶点散射或逃逸处理。
            def trace():
                current = state._replace(throughput=state.throughput / survive)
                hit = lax.cond(i == 0, lambda: primary,
                               lambda: trace_triangles(mesh.vertices, current.origin, current.direction,
                                                       ignore_facet=current.ignore, t_min=config["ray_offset"], bvh=mesh.bvh))

                # 将天空热辐射按剩余权重加入路径并终止。
                def escape():
                    return current._replace(radiance=current.radiance + current.throughput * illumination.sky_thermal,
                                            active=jnp.asarray(False))

                return lax.cond(hit.facet >= 0,
                                lambda: _vertex(mesh, material, illumination, current, hit, uniforms[i],
                                                i < qmc_depth if qmc_depth else False, config, p, s),
                                escape)

            return lax.cond(uniforms[i, 5] < survive, trace, lambda: state._replace(active=jnp.asarray(False)))

        return lax.cond(state.active, advance, lambda: state)

    return lax.fori_loop(0, depth, bounce, initial).radiance


# 合成样本的辐亮度、误差、覆盖率和命中元数据。
def _aggregate(radiance, error, hit, valid, directions, facets, distance, sample_axis):
    if sample_axis is None:
        return radiance, error, hit.astype(radiance.dtype), valid, directions, facets, distance
    axis = index(sample_axis)
    if not -hit.ndim <= axis < hit.ndim or not hit.shape[axis]:
        raise ValueError("sample_axis must identify a nonempty subpixel axis")
    axis %= hit.ndim
    count = jnp.maximum(jnp.sum(valid, axis=axis), 1)
    radiance = jnp.sum(radiance, axis=axis) / count[..., None]
    error = _positive_sqrt(jnp.sum(error**2, axis=axis)) / count[..., None]
    coverage = jnp.sum(hit, axis=axis) / count
    first_valid = jnp.argmax(valid, axis=axis, keepdims=True)
    first_hit = jnp.argmax(hit, axis=axis, keepdims=True)
    directions = jnp.take_along_axis(directions, first_valid[..., None], axis=axis).squeeze(axis)
    facet = jnp.take_along_axis(facets, first_hit, axis=axis).squeeze(axis)
    distance = jnp.take_along_axis(distance, first_hit, axis=axis).squeeze(axis)
    return radiance, error, coverage, jnp.any(valid, axis=axis), directions, facet, distance


# 从预采样统计分配自适应评分，空样本使用配置值。
def _scout_score(stats, count, config):
    safe_count = jnp.maximum(stats.used, 1)
    mean = stats.total / safe_count[..., None]
    residual = jnp.maximum(stats.squared - mean * stats.total, 0.0)
    variance = residual / jnp.maximum(stats.used - 1, 1)[..., None]
    informative = (stats.used[..., None] >= 2) & (mean > config["adaptive_relative_mean_min"])
    relative = variance / jnp.where(informative, mean, 1.0)**2
    mean_relative = jnp.sum(jnp.where(informative, relative, 0.0), axis=-1) / jnp.maximum(jnp.sum(informative, axis=-1), 1)
    missed = 1.0 - stats.used / count
    score = _positive_sqrt(mean_relative + missed * (1.0 - missed))
    return jnp.where(stats.used > 0, score, config["adaptive_empty_score"])


def raytracing(scene: RayTracingScene, optics: RayTracingOptics, wavelength_nm, rays, *,
               light: FacetRTLight | None = None, bvh=None, key=None, samples=None, max_depth=None,
               sample_axis=None, include_sky=False, background_radiance=None, coverage_normalized=False,
               sensor_atmosphere: SensorAtmosphere | None = None, ray_batch_size=16, sampler=None, adaptive=None,
               adaptive_scout_fraction=None, adaptive_tile=None, qmc_frame=None, ray_sampler=None,
               settings=None) -> RayTracingImage:
    """Trace a multi-band RayTracing image from a prepared triangle scene.

    Use a fixed PRNG key to compare nearby parameter values. Optical,
    temperature and continuous shading derivatives follow the sampled paths.
    Hit identities and visibility changes are discrete. Bands are last,
    wavelengths are in nm and spectral radiance is per µm.

    ``sampler="sobol"`` uses the native scrambled pairs for shallow vertices.
    ``ray_sampler(flat_pixel, jitter_xy)`` optionally samples a ray from each
    center ray's pixel. It enables subpixel jitter and the edge recovery grid.
    Prepared rays without a callback keep their geometry and sample direction
    pairs only. The legacy path RNG and deeper Sobol bounces use JAX PRNG.

    Adaptive sampling allocates a bounded production count from an independent
    scout pass, using ``samples`` as the nominal production average. The
    discrete allocation is fixed in the derivative. Sampling metadata reports
    attempts and finite contributions; a grouped prepared-ray image sums the
    counts of its areas. ``standard_error`` assumes independent paths and is
    a sample-dispersion diagnostic when using Sobol or the edge fallback.
    The sample budget, depth cap, sampler, adaptive controls and callback are
    static inputs when tracing with JIT.
    """
    s = resolve("fe", settings, ("fe",), "raytracing")
    config = s.section("param.raytracing")
    samples = index(config["samples"] if samples is None else samples)
    depth = index(config["max_depth"] if max_depth is None else max_depth)
    sampler = config["sampler"] if sampler is None else sampler
    adaptive = config["adaptive"] if adaptive is None else adaptive
    tile = index(config["adaptive_tile"] if adaptive_tile is None else adaptive_tile)
    use_sobol = sampler == "sobol"
    if sampler not in ("legacy", "random", "sobol"):
        raise ValueError("RayTracing sampler must be 'legacy' or 'sobol'")
    if samples < 1 or not 1 <= depth <= config["max_depth_limit"] or ray_batch_size < 1:
        raise ValueError("RayTracing requires positive samples, batch size and a supported path depth")
    if tile < 1:
        raise ValueError("RayTracing adaptive tiles must have positive width")
    if not 0.0 < config["reflection_sample_probability"] < 1.0:
        raise ValueError("the RayTracing spectral sampling probability must be between zero and one")
    if coverage_normalized and (include_sky or background_radiance is not None):
        raise ValueError("covered-area RayTracing radiance requires a scene-only background")
    key = jax.random.key(0) if key is None else key
    frame = jnp.sum(jax.random.key_data(key), dtype=jnp.uint32) if qmc_frame is None else jnp.asarray(qmc_frame).astype(jnp.uint32)
    mesh, material, illumination = _prepare(scene, optics, wavelength_nm, FacetRTLight() if light is None else light, bvh, s)
    dtype = illumination.wavelength.dtype
    origins, directions = (jnp.asarray(v, dtype=dtype) for v in rays)
    if origins.shape[-1:] != (3,) or directions.shape[-1:] != (3,):
        raise ValueError("RayTracing rays must end in xyz")
    origins, directions = jnp.broadcast_arrays(origins, directions)
    shape = origins.shape[:-1]
    if ray_sampler is not None and sample_axis is not None:
        raise ValueError("camera jitter expects one center ray per pixel")
    if sample_axis is not None:
        axis = index(sample_axis)
        if not -len(shape) <= axis < len(shape) or not shape[axis]:
            raise ValueError("sample_axis must identify a nonempty subpixel axis")
        sample_axis = axis % len(shape)
    directions, valid = _unit(directions, jnp.asarray((0.0, -1.0, 0.0), dtype=dtype))
    valid &= jnp.all(jnp.isfinite(origins), axis=-1)
    origins = jnp.where(valid[..., None], origins, 0.0)
    primary = trace_triangles(mesh.vertices, origins, directions, t_min=config["ray_offset"], bvh=mesh.bvh)
    first_facet = jnp.where(valid, primary.facet, -1)
    hit = first_facet >= 0
    first_material = mesh.material[jnp.maximum(first_facet, 0) % mesh.normals.shape[0]]
    valid &= ~hit | ((first_material >= 0) & (first_material < material.rho.shape[0]))
    hit &= valid
    first_facet = jnp.where(hit, first_facet, -1)
    bands = illumination.wavelength.size
    clear = jnp.zeros_like(illumination.wavelength)
    sky = jnp.where(illumination.thermal, illumination.sky_thermal, illumination.sky_scattered) if include_sky else clear
    bg = sky if background_radiance is None else jnp.asarray(background_radiance, dtype=dtype)
    bg = jnp.broadcast_to(bg, shape + (bands,))
    ambient = background_radiance is not None or include_sky
    p = _fe_params(s)
    grid = index(config["edge_fallback_grid"]) if ray_sampler is not None else 0
    zero = jnp.int32(0)
    missing = jnp.asarray(jnp.inf, dtype=dtype)
    default_direction = jnp.asarray((0.0, -1.0, 0.0), dtype=dtype)

    # 按单条相机射线的预算累计采样并记录补采量。
    def sample_ray(inputs, *, scout, cap):
        pixel, origin, direction, camera_hit, covered, camera_valid, background, requested = inputs
        pass_key = jax.random.fold_in(key, 0x9E3779B9) if scout else key
        first_key = jax.random.fold_in(pass_key, pixel)
        qmc_seed = sobol_seed(pixel, frame, scout=scout) if use_sobol else None
        initial = _SampleStats(clear, clear, zero, zero, zero, jnp.int32(-1), missing, direction)

        # 将一次路径值及其平方、计数并入样本统计。
        def draw(i, stats, forced_jitter=None):
            sample_key = jax.random.fold_in(first_key, i)
            start, ray, nearest, surface, valid_ray = origin, direction, camera_hit, covered, camera_valid
            if ray_sampler is not None:
                if forced_jitter is not None:
                    jitter = forced_jitter
                elif use_sobol:
                    jitter = sobol_pair(i, 0, qmc_seed, dtype=dtype)
                else:
                    jitter_key = jax.random.fold_in(sample_key, 0xA341316C)
                    jitter = jnp.where(i == 0, 0.5, jax.random.uniform(jitter_key, (2,), dtype=dtype))
                start, ray = (jnp.asarray(value, dtype=dtype) for value in ray_sampler(pixel, jitter))
                ray, valid_ray = _unit(ray, default_direction)
                valid_ray &= jnp.all(jnp.isfinite(start))
                nearest = trace_triangles(mesh.vertices, jnp.where(valid_ray, start, 0.0), ray,
                                          t_min=config["ray_offset"], bvh=mesh.bvh)
                hit_material = mesh.material[jnp.maximum(nearest.facet, 0) % mesh.normals.shape[0]]
                surface = nearest.facet >= 0
                valid_ray &= ~surface | ((hit_material >= 0) & (hit_material < material.rho.shape[0]))
                surface &= valid_ray
            value = lax.cond(surface, lambda: _sample_path(mesh, material, illumination, start, ray, nearest,
                                                          sample_key, depth, config, p, s, qmc_seed, i),
                             lambda: background)
            attempted = valid_ray & (surface | ambient)
            finite = jnp.all(jnp.isfinite(value))
            accepted = attempted & finite
            sampled_hit = accepted & surface
            new_hit = sampled_hit & (stats.facet < 0)
            value = jnp.where(accepted, value, 0.0)
            return _SampleStats(stats.total + value, stats.squared + value**2,
                                stats.used + accepted.astype(jnp.int32), stats.hits + sampled_hit.astype(jnp.int32),
                                stats.dropped + (attempted & ~finite).astype(jnp.int32),
                                jnp.where(new_hit, nearest.facet, stats.facet),
                                jnp.where(new_hit, nearest.distance, stats.distance), jnp.where(new_hit, ray, stats.direction))

        # 仅当序号低于请求数量时增加样本。
        def add(i, stats):
            return lax.cond(i < requested, lambda: draw(i, stats), lambda: stats)

        stats = lax.fori_loop(0, cap, jax.checkpoint(add), initial)
        if not scout and grid:
            # 在网格上补采边缘样本并报告额外开销。
            def recover():
                # 用边缘抖动位置采样，序号接在原始请求之后。
                def edge(i, current):
                    jitter = (jnp.asarray((i % grid, i // grid), dtype=dtype) + 0.5) / grid
                    return draw(requested + i, current, jitter)

                return lax.fori_loop(0, grid * grid, jax.checkpoint(edge), stats), jnp.int32(grid * grid)

            return lax.cond(stats.used == 0, recover, lambda: (stats, zero))
        return stats, zero

    flat_origins, flat_directions = origins.reshape(-1, 3), directions.reshape(-1, 3)
    count = flat_origins.shape[0]
    if count:
        first = jax.tree.map(lambda value: value.reshape((count,) + value.shape[len(shape):]), primary)
        inputs = (jnp.arange(count, dtype=jnp.uint32), flat_origins, flat_directions, first,
                  hit.reshape(-1), valid.reshape(-1), bg.reshape(-1, bands))
        scout_count = 0
        requested = jnp.full((count,), samples, dtype=jnp.int32)
        cap = samples
        if adaptive:
            scout_fraction = config["adaptive_scout_fraction"] if adaptive_scout_fraction is None else adaptive_scout_fraction
            fraction = min(1.0, max(config["adaptive_scout_fraction_min"], float(scout_fraction)))
            scout_count = min(samples, max(config["adaptive_scout_min"], int(fraction * samples + 0.5)))
            pilot, _ = lax.map(jax.checkpoint(lambda args: sample_ray(args, scout=True, cap=scout_count)),
                               (*inputs, jnp.full_like(requested, scout_count)), batch_size=min(count, ray_batch_size))
            score = lax.stop_gradient(_scout_score(pilot, scout_count, config)).reshape(shape)
            if sample_axis is not None:
                score = jnp.mean(score, axis=sample_axis)
            if tile > 1:
                if score.ndim != 2:
                    raise ValueError("adaptive tiling needs a row-column raster")
                score = tile_mean(score, tile)
            if sample_axis is not None:
                score = jnp.broadcast_to(jnp.expand_dims(score, sample_axis), shape)
            cap = index(config["adaptive_max_factor"]) * samples
            minimum = min(cap, max(config["adaptive_min_count"], samples // config["adaptive_min_divisor"]))
            requested = adaptive_counts(score.reshape(-1), samples, minimum, cap,
                                        iterations=config["adaptive_bisection_steps"], scale_max=config["adaptive_scale_max"])
        # A mapped scalar loop preserves the per-ray branch for an adaptive budget.
        batching = None if adaptive else min(count, ray_batch_size)
        stats, fallback = lax.map(jax.checkpoint(lambda args: sample_ray(args, scout=False, cap=cap)),
                                  (*inputs, requested), batch_size=batching)
        used = jnp.maximum(stats.used, 1)[..., None]
        mean = stats.total / used
        variance = (stats.squared - mean * stats.total) / jnp.maximum(stats.used - 1, 1)[..., None] / used
        radiance = jnp.where(stats.used[..., None] > 0, mean, inputs[-1])
        error = _positive_sqrt(variance)
        sampling = RayTracingSampling(requested, stats.used, jnp.full_like(requested, scout_count), fallback, stats.dropped)
        sampling = jax.tree.map(lambda value: value.reshape(shape), sampling)
        if ray_sampler is not None:
            valid = (stats.used > 0).reshape(shape)
            hit = (stats.hits / jnp.maximum(requested + fallback, 1)).reshape(shape)
            first_facet, distance = stats.facet.reshape(shape), stats.distance.reshape(shape)
            directions = stats.direction.reshape(shape + (3,))
        else:
            radiance = jnp.where(hit.reshape(-1, 1), radiance, inputs[-1])
            error = jnp.where(hit.reshape(-1, 1), error, 0.0)
            valid &= ~hit | (stats.used.reshape(shape) > 0)
            hit &= valid
            distance = jnp.where(hit, primary.distance, jnp.inf)
    else:
        radiance = error = jnp.empty((0, bands), dtype=dtype)
        empty = jnp.empty(shape, dtype=jnp.int32)
        sampling = RayTracingSampling(empty, empty, empty, empty, empty)
        distance = jnp.where(hit, primary.distance, jnp.inf)
    radiance, error = (value.reshape(shape + (bands,)) for value in (radiance, error))
    radiance = jnp.where(valid[..., None], radiance, 0.0)
    radiance, error, coverage, valid, directions, facets, distance = _aggregate(
        radiance, error, hit, valid, directions, first_facet, distance, sample_axis)
    if sample_axis is not None:
        sampling = jax.tree.map(lambda value: jnp.sum(value, axis=sample_axis), sampling)
    if coverage_normalized and ray_sampler is None:
        scale = jnp.where(coverage > 0.0, coverage, 1.0)[..., None]
        radiance, error = radiance / scale, error / scale
    mask = valid & (ambient | (coverage > 0.0)) & jnp.all(jnp.isfinite(radiance), axis=-1)
    reference = illumination.reference
    lit = reference > s["limit.facet_rt_brf_reference_min"]
    brf = jnp.pi * radiance / jnp.where(lit, reference, 1.0)
    brf = jnp.where(mask[..., None] & lit & ~illumination.thermal, brf, 0.0)
    bt = inverse_planck(radiance, illumination.wavelength, variant="hs", settings=s)
    bt = jnp.where(mask[..., None] & illumination.thermal, bt, 0.0)
    facets = jnp.where(facets >= 0, facets % mesh.normals.shape[0], -1)
    image = RayTracingImage(radiance, brf, bt, mask, coverage, facets, distance, error, sampling)
    if sensor_atmosphere is not None:
        image = at_sensor(image, illumination.wavelength, directions, sensor_atmosphere, settings=s)
    return image
