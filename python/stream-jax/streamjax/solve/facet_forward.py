"""Prepared-triangle FacetEB energy and spectral sensor forward model."""
from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from streamjax.core.settings import resolve
from streamjax.forcing.air_state import air_state
from streamjax.forcing.sky_longwave import sky_longwave, sky_temperature
from streamjax.forcing.spectral_bins import facet_window_irradiance, spectral_bins
from streamjax.geometry.triangle_rays import TriangleBVH, build_triangle_bvh, triangle_geometry
from streamjax.optics.window_average import facet_window_optics
from streamjax.radiation.facet_graph import INACTIVE_SIDE, FacetGraph, facet_areas_from_vertices, load_facet_graph
from streamjax.radiation.facet_rt import (
    FacetRTImage,
    FacetRTLight,
    FacetRTMaterial,
    FacetRTSpectrum,
    build_visibility_graph,
    mwir_solar_shape,
    periodic_triangles,
    render_rays,
    sample_sunlit,
    solve_spectrum,
)
from streamjax.radiation.facet_shortwave import (
    FacetShortwaveResult,
    apply_shortwave,
    facet_shortwave,
    thermal_sunlit_fraction,
)
from streamjax.solve.facet_canyon import FacetUrbanBoundary
from streamjax.solve.facet_coupling import FacetBatch, facet_tir_optics, side_fractions
from streamjax.solve.facet_time_march import (
    ColumnBoundary,
    FacetNode,
    FacetState,
    FacetStep,
    SoilStorage,
    WallStorage,
    facet_time_march,
)
from streamjax.solve.node_balance import Air, GroundEnv


# 绑定场景三角形、可见性图、地面侧别和遮挡加速结构。
class FacetForwardScene(NamedTuple):
    vertices: jax.Array
    graph: FacetGraph
    is_ground: jax.Array
    normal: jax.Array
    ground_upward_side: jax.Array
    bvh: TriangleBVH | None
    occlusion_vertices: jax.Array | None = None
    occlusion_bvh: TriangleBVH | None = None


class FacetForwardMaterial(NamedTuple):
    """Shortwave input spectra end in sample. Image optics use bands first."""
    image: FacetRTMaterial = FacetRTMaterial()
    shortwave_reflectance: object = None
    shortwave_transmittance: object = None
    energy_reflectance: object = None
    energy_transmittance: object = None
    material_index: object = None


class FacetWeatherAir(NamedTuple):
    """Uniform node air temperature in K, pressure and vapour pressure in hPa."""
    temperature: object
    pressure: object
    vapor_pressure: object
    wind: object = None


# 保存单一气象时刻的面元批次、步长和太阳天空驱动。
class FacetForwardNode(NamedTuple):
    batches: tuple[FacetBatch, ...]
    dt: object
    sun_direction: object
    shortwave_down: object
    direct_spectrum: object = None
    diffuse_spectrum: object = None
    direct_fraction: object = None
    longwave_down: object = 0.0
    sky_temperature: object = None
    sunlit: object = None
    boundary: ColumnBoundary | None = None
    storage: tuple[SoilStorage | WallStorage | None, ...] | None = None
    air: FacetWeatherAir | None = None
    image_material: FacetRTMaterial | None = None
    canyon: FacetUrbanBoundary | None = None


# 按观测波长、射线起点和方向定义传感器。
class FacetSensor(NamedTuple):
    wavelengths_nm: object
    origins: object
    directions: object


class FacetForwardStep(NamedTuple):
    """One accepted node. sunlit is the geometric face fraction; thermal_sunlit
    is the fraction supplied to the two-state energy and thermal imaging models.
    """

    energy: FacetStep
    shortwave: FacetShortwaveResult
    sunlit: jax.Array
    thermal_sunlit: jax.Array
    spectrum: FacetRTSpectrum | None
    image: FacetRTImage | None


# 保留末状态及各时刻的正向输出。
class FacetForwardResult(NamedTuple):
    state: FacetState
    steps: tuple[FacetForwardStep, ...]


# 记录太阳方向、直散谱、法向转换和损失份额。
class _Solar(NamedTuple):
    direction: jax.Array
    shortwave: jax.Array
    direct: jax.Array
    diffuse: jax.Array
    direct_fraction: jax.Array
    to_normal: jax.Array
    lost: jax.Array


def prepare_facet_scene(vertices, *, is_ground=None, graph=None, bvh=None, periodic_offsets=None,
                        occlusion_bvh=None, raster_size=64, directions_count=None,
                        build_bvh=True, settings=None) -> FacetForwardScene:
    """Prepare reusable graph, side indices and ray acceleration for a fixed mesh."""
    s = resolve("fe", settings, ("fe",), "prepare_facet_scene")
    vertices = jnp.asarray(vertices)
    vertices = vertices.astype(jnp.result_type(vertices, 1.0))
    if not vertices.size or vertices.ndim != 3 or vertices.shape[1:] != (3, 3):
        raise ValueError("the FacetEB scene needs nonempty vertices with shape [facet, 3, 3]")
    facets = len(vertices)
    ground = None if is_ground is None else jnp.broadcast_to(jnp.asarray(is_ground, dtype=bool), (facets,))
    geometry = triangle_geometry(vertices)
    if bvh is None and build_bvh:
        bvh = build_triangle_bvh(vertices)
    occlusion = None if periodic_offsets is None else periodic_triangles(vertices, periodic_offsets)
    if occlusion is not None and occlusion_bvh is None and build_bvh:
        occlusion_bvh = build_triangle_bvh(occlusion)

    if isinstance(graph, (str, Path)):
        graph = load_facet_graph(graph, facet_areas=facet_areas_from_vertices(vertices))
    if graph is None:
        graph = build_visibility_graph(
            vertices, is_ground=ground, raster_size=raster_size, directions_count=directions_count,
            bvh=bvh, occlusion_vertices=occlusion, occlusion_bvh=occlusion_bvh, settings=s,
        )
    if graph.denominator.shape != (2 * facets,):
        raise ValueError("the graph must have two sides per triangle in vertex order")
    inactive = graph.ground_count.reshape(facets, 2) == INACTIVE_SIDE
    graph_ground = jnp.any(inactive, axis=-1)
    if ground is not None and not np.array_equal(np.asarray(ground), np.asarray(graph_ground)):
        raise ValueError("is_ground must agree with the inactive backs in the supplied FacetEB graph")
    upward = (geometry.normal[:, 1] < 0.0).astype(jnp.int32)
    graph_upward = inactive[:, 0].astype(jnp.int32)
    if np.any(np.asarray(graph_ground & (upward != graph_upward))):
        raise ValueError("graph ground side orientation must match the triangle winding")
    return FacetForwardScene(vertices, graph, graph_ground, geometry.normal, upward, bvh, occlusion, occlusion_bvh)


def prepare_facet_canyon(scene, canyon, roles, reference_height, wind, air_density, air_temperature, *, heat_side=None,
                         air_pressure=None):
    """Prepare a canyon from per-facet urban roles and the same scene geometry."""
    if heat_side is None:
        heat_side = jnp.where(scene.is_ground, scene.ground_upward_side, 0)
    geometry = triangle_geometry(scene.vertices)
    return FacetUrbanBoundary(canyon, jnp.asarray(roles), geometry.area, jnp.asarray(heat_side),
                              reference_height, wind, air_density, air_temperature, air_pressure=air_pressure)


# 将谱形按给定份额归一化，积分非正时使用平坦谱。
def _spectrum(values, fraction, count):
    flat = jnp.full((count,), fraction / ((count - 1) / 1000.0))
    if values is None:
        return flat
    values = jnp.asarray(values)
    if values.shape != (count,):
        raise ValueError(f"the FacetEB solar profile must have {count} samples on the 1 nm grid")
    values = jnp.where(jnp.isfinite(values), jnp.maximum(values, 0.0), 0.0)
    integral = (jnp.sum(values[1:]) + jnp.sum(values[:-1])) / 2000.0
    positive = jnp.isfinite(integral) & (integral > 0.0)
    return jnp.where(positive, values * (fraction / jnp.where(positive, integral, 1.0)), flat)


# 组装太阳驱动、谱窗及照明，记录未保留份额。
def _solar(node, width, s):
    start, end = s["param.spectral.first_nm"], s["param.spectral.last_nm"]
    count = end - start + 1
    fraction = s["param.spectral.default_direct_fraction"] if node.direct_fraction is None else node.direct_fraction
    fraction = jnp.clip(fraction, 0.0, 1.0)
    direct = _spectrum(node.direct_spectrum, fraction, count)
    diffuse = _spectrum(node.diffuse_spectrum, 1.0 - fraction, count)
    direction = jnp.asarray(node.sun_direction)
    if direction.shape != (3,):
        raise ValueError("the FacetEB sun direction must be one y-up vector")
    squared_norm = jnp.sum(direction * direction)
    direction = direction / jnp.sqrt(jnp.where(squared_norm > 0.0, squared_norm, 1.0))
    shortwave = jnp.maximum(node.shortwave_down, 0.0)
    bins = spectral_bins(direct, diffuse, width=width, variant="fe", settings=s)
    illumination = facet_window_irradiance(bins, shortwave, direction[1], settings=s)
    horizontal = shortwave * bins.direct_total
    nonzero = horizontal > 0.0
    to_normal = jnp.where(nonzero, jnp.sum(illumination.direct_normal) / jnp.where(nonzero, horizontal, 1.0), 0.0)
    kept = jnp.clip(to_normal * jnp.maximum(direction[1], 0.0), 0.0, 1.0)
    return _Solar(direction, shortwave, direct, diffuse, bins.direct_total, to_normal, 1.0 - kept), bins, illumination


# 为二维光谱数组补上用于广播的中间轴。
def _spectra(values, facets):
    if values is None:
        return None
    values = jnp.atleast_1d(jnp.asarray(values))
    if values.ndim > 2 or (values.ndim == 2 and values.shape[0] not in (1, facets)):
        raise ValueError("energy optical properties must have shape [sample] or [facet, sample]")
    return values[:, None, :] if values.ndim == 2 else values


# 为逐侧数组补充波段轴，标量保持可广播。
def _side_properties(values):
    return values if isinstance(values, (float, int)) else jnp.asarray(values)[..., None]


# 沿用参考密度、气压和气温，水汽压限制为非负。
def _fixed_air(weather, s):
    ref = air_state(weather.temperature, weather.pressure, weather.vapor_pressure, variant="fe", settings=s)
    return Air(ref.density, ref.pressure, jnp.fmax(0.0, weather.vapor_pressure), ref.temperature)


# 将新边界值广播到原字段形状。
def _fit(value, previous):
    return jnp.broadcast_to(value, jnp.shape(previous))


def _attach_boundary(scene, batch, air, wind):
    """Attach the node air and the reference wind. With a column boundary that carries
    ``facet_height_above_ground`` the coupling replaces an object's wind by the column-profile V at its face centre
    (water: U_eff and the column 1/L; urban walls / roofs: U_can / roof wind) on every stability update (规范 §1.7)."""
    ids = batch.indices
    back = scene.ground_upward_side[ids] ^ 1

    # 把参考空气与风速同步写入物体算例。
    def update(case):
        if isinstance(case, GroundEnv):
            previous = jnp.asarray(case.back_side)
            if previous.ndim > 1:
                previous = previous[:, 0]
            side = jnp.where(scene.is_ground[ids], back, jnp.broadcast_to(previous, ids.shape))
            ref = case.air if air is None else Air(*map(_fit, air, case.air))
            return case._replace(back_side=side, air=ref)

        body = case.body
        ref = body.air if air is None else Air(*map(_fit, air, body.air))
        speed = body.wind if wind is None else _fit(wind, body.wind)
        return case._replace(body=body._replace(air=ref, wind=speed))

    return batch._replace(sunlit=update(batch.sunlit), shaded=update(batch.shaded))


# 生成时间推进节点，并保留短波、太阳和街谷数据。
def _prepare_node(scene, node, material, width, samples_per_axis, shortwave_mode, shortwave_iterations, s):
    solar, bins, illumination = _solar(node, width, s)
    facets = len(scene.vertices)
    if node.sunlit is None:
        raw = sample_sunlit(
            scene.vertices, solar.direction, samples_per_axis=samples_per_axis, bvh=scene.bvh,
            occlusion_vertices=scene.occlusion_vertices, occlusion_bvh=scene.occlusion_bvh, settings=s,
        )
    else:
        raw = jnp.clip(side_fractions(node.sunlit, facets), 0.0, 1.0)
    is_object = ~scene.is_ground
    fraction = thermal_sunlit_fraction(raw, is_object, scene.ground_upward_side)
    cosine = jnp.sum(scene.normal * solar.direction, axis=-1)
    cosine = jnp.stack((cosine, -cosine), axis=-1)
    indexed = material.material_index is not None
    energy_rho = material.energy_reflectance if indexed else _spectra(material.energy_reflectance, facets)
    energy_tau = material.energy_transmittance if indexed else _spectra(material.energy_transmittance, facets)
    optics = facet_window_optics(
        _spectra(material.shortwave_reflectance, facets), _spectra(material.shortwave_transmittance, facets),
        solar.direct + solar.diffuse, cosine_incidence=cosine, sunlit_fraction=raw,
        direct_normal=illumination.direct_normal, diffuse=illumination.diffuse_horizontal,
        energy_reflectance=energy_rho, energy_transmittance=energy_tau, windows=bins.windows,
        material_index=material.material_index,
        is_object=is_object[:, None], texture_factor=_side_properties(material.image.texture_factor),
        hapke_strength=_side_properties(material.image.background_hapke_strength), settings=s,
    )
    shortwave = facet_shortwave(scene.graph, optics, illumination, bins, fraction,
                               iterations=shortwave_iterations, mode=shortwave_mode, settings=s)

    air, wind, boundary, canyon = None, None, node.boundary, node.canyon
    if node.air is not None:
        air = _fixed_air(node.air, s)
        wind = node.air.wind
        if boundary is not None:
            boundary = boundary._replace(
                wind=boundary.wind if wind is None else _fit(wind, boundary.wind),
                air_density=_fit(air.density, boundary.air_density),
                air_temperature=_fit(air.reference_temperature, boundary.air_temperature),
            )
        if canyon is not None:
            canyon = canyon._replace(
                wind=canyon.wind if wind is None else _fit(wind, canyon.wind),
                air_density=_fit(air.density, canyon.air_density),
                air_temperature=_fit(air.reference_temperature, canyon.air_temperature),
                air_pressure=air.pressure,
            )
    batches = tuple(_attach_boundary(scene, batch, air, wind) for batch in node.batches)
    batches = apply_shortwave(batches, shortwave)
    # 2026-12-08 公式统一（规范 §1.11）：缺测 L↓ 时用户 skyTemperature（RT）或 Prata/Swinbank 晴空回退（原固定 250 K）
    if node.sky_temperature is not None or node.air is None:
        sky = sky_longwave(node.longwave_down,
                           s["param.facet_rt.sky_temperature"] if node.sky_temperature is None else node.sky_temperature,
                           variant="fe", settings=s)
    else:
        sky = sky_longwave(node.longwave_down, vapor_pressure=node.air.vapor_pressure,
                           air_temperature=node.air.temperature, variant="fe", settings=s)
    return FacetNode(batches, fraction, sky, node.dt, boundary, node.storage), raw, shortwave, solar, canyon


# 将水平直射转换为法向光束并组合相机光源。
def _image_light(wavelength, solar, sky_temperature, s):
    offset = wavelength - s["param.spectral.first_nm"]
    sample = jnp.clip(jnp.floor(offset + 0.5).astype(jnp.int32), 0, solar.direct.size - 1)
    direct_horizontal = solar.shortwave * solar.direct[sample]
    diffuse = solar.shortwave * solar.diffuse[sample] + direct_horizontal * solar.lost
    mwir = mwir_solar_shape(wavelength, settings=s)
    fraction = jnp.clip(solar.direct_fraction, 0.0, 1.0)
    mwir_direct = solar.shortwave * fraction * mwir
    mwir_diffuse = solar.shortwave * (1.0 - fraction) * mwir * s["param.facet_rt.mwir_sky_ratio"]
    return FacetRTLight(
        sun_direction=solar.direction,
        beam_normal=direct_horizontal * solar.to_normal,
        sky_diffuse=diffuse,
        sky_temperature=s["param.facet_rt.sky_temperature"] if sky_temperature is None else sky_temperature,
        shortwave_irradiance=solar.shortwave,
        mwir_beam=mwir_direct * solar.to_normal / jnp.pi,
        mwir_sky=(mwir_diffuse + mwir_direct * solar.lost) / jnp.pi,
    )


# 把成像光学量整理为波段优先布局。
def _image_optics(explicit, energy, broadband, wavelengths, s, material_index=None):
    if explicit is not None:
        return explicit
    if energy is not None and jnp.atleast_1d(jnp.asarray(energy)).shape[-1]:
        values = jnp.atleast_1d(jnp.asarray(energy))
        offset = wavelengths - s["param.spectral.first_nm"]
        sample = jnp.floor(offset + 0.5).astype(jnp.int32)
    elif broadband is not None and jnp.atleast_1d(jnp.asarray(broadband)).shape[-1]:
        values = jnp.atleast_1d(jnp.asarray(broadband))
        sample = jnp.arange(wavelengths.size)
    else:
        return None
    values = values[..., jnp.clip(sample, 0, values.shape[-1] - 1)]
    if material_index is not None and values.ndim == 2 and energy is not None:
        values = values[jnp.asarray(material_index)]
    return values[:, None] if values.ndim == 1 else jnp.moveaxis(values, -1, 0)


# 同时返回传感器光谱和成像结果。
def _sensor_output(scene, node, forcing, raw, solar, temperatures, material, sensor, iterations, mode, s):
    wavelength = jnp.atleast_1d(jnp.asarray(sensor.wavelengths_nm))
    wavelength = wavelength.astype(jnp.result_type(wavelength, 1.0))
    base = material.image if node.image_material is None else node.image_material
    rho, tau = facet_tir_optics(forcing.batches, len(scene.vertices))
    image_material = base._replace(
        reflectance=_image_optics(base.reflectance, material.energy_reflectance,
                                  material.shortwave_reflectance, wavelength, s, material.material_index),
        transmittance=_image_optics(base.transmittance, material.energy_transmittance,
                                    material.shortwave_transmittance, wavelength, s, material.material_index),
        tir_reflectance=rho if base.tir_reflectance is None else base.tir_reflectance,
        tir_transmittance=tau if base.tir_transmittance is None else base.tir_transmittance,
        temperature_sunlit=temperatures[0],
        temperature_shaded=temperatures[1],
    )
    # 2026-12-08 公式统一（规范 §1.11）：反射天空 T_sky = (L↓/σ)^¼，L↓ 与能量平衡同一值（原固定 250 K）
    sky_t = node.sky_temperature if node.sky_temperature is not None else sky_temperature(forcing.sky)
    light = _image_light(wavelength, solar, sky_t, s)
    spectrum = solve_spectrum(
        scene.graph, scene.vertices, wavelength, image_material, light, is_ground=scene.is_ground,
        sunlit=raw, thermal_sunlit=forcing.sunlit_fraction, iterations=iterations, mode=mode, settings=s,
    )
    image = render_rays(
        scene.vertices, spectrum, sensor.origins, sensor.directions, bvh=scene.bvh,
        occlusion_vertices=scene.occlusion_vertices, occlusion_bvh=scene.occlusion_bvh, settings=s,
    )
    return spectrum, image


def facet_forward(scene: FacetForwardScene, nodes, material: FacetForwardMaterial = FacetForwardMaterial(),
                  sensor: FacetSensor | None = None, initial_state: FacetState | None = None, *,
                  storage=None, window_width=None, samples_per_axis=None, history_mode=None, leaf_method=None,
                  mode="exact", iterations=None, relaxation=None, shortwave_iterations=None, spectral_iterations=None,
                  canyon_iterations=None, settings=None) -> FacetForwardResult:
    """Advance prepared FacetEB nodes and optionally render multi-band sensor images."""
    s = resolve("fe", settings, ("fe",), "facet_forward")
    nodes = tuple(nodes)
    prepared = tuple(
        _prepare_node(scene, node, material, window_width, samples_per_axis, mode, shortwave_iterations, s)
        for node in nodes
    )
    march = facet_time_march(
        scene.graph, (forcing for forcing, _, _, _, _ in prepared), initial_state, storage=storage,
        history_mode=history_mode, leaf_method=leaf_method, mode=mode, iterations=iterations, relaxation=relaxation,
        canyons=(canyon for _, _, _, _, canyon in prepared), canyon_iterations=canyon_iterations, settings=s,
    )
    output = []
    for node, (forcing, raw, shortwave, solar, _), energy in zip(nodes, prepared, march.steps):
        spectrum = image = None
        if sensor is not None:
            spectrum, image = _sensor_output(scene, node, forcing, raw, solar, energy.energy.temperature,
                                             material, sensor, spectral_iterations, mode, s)
        output.append(FacetForwardStep(energy, shortwave, raw, forcing.sunlit_fraction, spectrum, image))
    return FacetForwardResult(march.state, tuple(output))

