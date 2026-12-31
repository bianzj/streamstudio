"""stream-engine RT project configuration on prepared mesh or volume geometry."""
from __future__ import annotations

import json
import os
from operator import index
from pathlib import Path
import re
import warnings
from tempfile import NamedTemporaryFile
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from streamjax.core.method_options import method as _method
from streamjax.core.settings import default_settings
from streamjax.geometry.camera import direction_from_angles, orthographic_rays, perspective_rays
from streamjax.geometry.triangle_rays import build_triangle_bvh
from streamjax.geometry.voxel_surface import load_voxel_surfaces
from streamjax.io.histream_geometry import PreparedTriangles, asset_path as _asset, load_project_mesh, prepare_triangles
from streamjax.io.histream_hex import load_hex_lod
from streamjax.io.histream_views import HiStreamView, project_views
from streamjax.io.histream_voxels import PreparedVoxels, prepare_voxels
from streamjax.obs.atmosphere import atmosphere_state, load_atmosphere_lut
from streamjax.obs.planck import inverse_planck, planck
from streamjax.obs.rt_image import SensorAtmosphere, at_sensor
from streamjax.optics.liberty import LIBERTY_PARAMETER_NAMES, liberty_default_parameters, make_liberty_tables
from streamjax.optics.material import HiStreamMaterial, resolve_spectral_material
from streamjax.optics.tables import make_tables
from streamjax.radiation.facet_rt import FacetRTLight, FacetRTMaterial, _light_fields, periodic_triangles, render_rays
from streamjax.radiation.raytracing import RayTracingOptics, RayTracingScene
from streamjax.radiation.raytracing_sampling import orthographic_camera_sampler, perspective_camera_sampler, voxel_camera_samples
from streamjax.radiation.voxel_rt import VoxelIllumination, VoxelOptics, VoxelScene, voxel_radiation
from streamjax.rt import facet_rt, raytracing, voxel_rt


# 将渲染模式和波长轴与图像一起返回。
class RTProjectImage(NamedTuple):
    mode: str
    wavelength_nm: jnp.ndarray
    image: object


# 用帧号及视角标识对应的渲染结果。
class RTProjectFrame(NamedTuple):
    index: int
    view: HiStreamView
    result: RTProjectImage


# 把单值或序列统一为浮点列表，空输入得到空列表。
def _numbers(value):
    if isinstance(value, str):
        return [float(part) for part in re.split(r"[,;\s]+", value.strip()) if part]
    if isinstance(value, (list, tuple)):
        return [number for item in value for number in _numbers(item)]
    return [] if value is None else [float(value)]


# 缺省或空字符串沿用默认值，其余转为浮点数。
def _value(record, key, default):
    value = record.get(key)
    return default if value is None or value == "" else float(value)


def _bands(sensor):
    """Return sorted unique sensor wavelengths in nm and the original custom band list used for
    spectral bindings.
    """
    custom = [value for value in _numbers(sensor.get("bands")) if np.isfinite(value) and value > 0.0]
    merged = list(custom)
    if sensor.get("continuousBands"):
        first = _value(sensor, "bandStart", 400)
        last = _value(sensor, "bandEnd", 2500)
        step = _value(sensor, "bandStep", 10)
        if not np.isfinite([first, last, step]).all() or step <= 0 or first <= 0 or last < first:
            raise ValueError("invalid stream-engine continuous wavelength range")
        count = int(np.floor((last - first) / step + 1e-9)) + 1
        capacity = max(800 - len(set(map(_nm, custom))), 0)
        merged.extend(first + np.arange(min(count, capacity)) * step)
        if count < capacity and abs(first + (count - 1) * step - last) > 1e-6:
            merged.append(last)
    bands = sorted(set(map(_nm, merged)))[:800]
    return jnp.asarray(bands or [10500.0]), custom


def _nm(value):
    """Convert native wavelengths at or below 50 from µm to nm. Larger values are interpreted as nm.
    """
    return round(value * 1000 if value <= 50.0 else value, 6)


# 生成相机射线和可供后续采样的回调。
def _camera(sensor, scene, control, samples_per_axis, *, jitter=False):
    resolution = (max(1, int(_value(sensor, "y", 512))), max(1, int(_value(sensor, "x", 512))))
    width, depth = _value(scene, "x", 60.0), _value(scene, "y", 60.0)
    altitude = max(0.01, _value(sensor, "height", 3000.0))
    zenith = np.clip(_value(sensor, "vza", 0.0), 0.0, 89.999)
    azimuth = _value(sensor, "vaa", 0.0)
    outgoing = direction_from_angles(zenith, azimuth)
    projection = sensor.get("projection", "parallel")
    origin = jnp.asarray((_value(scene, "offsetX", 0.0), _value(scene, "offsetZ", 0.0), _value(scene, "offsetY", 0.0)))
    if projection == "perspective":
        if sensor.get("cruiseEnabled") or control.get("uavTraverse"):
            raise ValueError("select a stream-engine cruise view_index, render the view sequence or supply a RayBundle")
        eye = origin + jnp.array((_value(sensor, "positionX", 0.5 * width), altitude, _value(sensor, "positionY", 0.5 * depth)))
        fov = np.clip(_value(sensor, "fov", 60.0), 0.1, 120.0)
        # The native perspective camera keeps the horizon level, with north
        # (+X) as image up when looking straight down.
        up = (1., 0., 0.) if zenith < 1e-6 * 180. / np.pi else (0., 1., 0.)
        sampler = perspective_camera_sampler(eye, eye - outgoing, resolution, fov, up=up) if jitter else None
        return perspective_rays(eye, eye - outgoing, resolution, fov, up=up,
                                samples_per_axis=samples_per_axis), sampler
    if projection != "parallel" or sensor.get("principalPlane") or sensor.get("hemisphere"):
        raise ValueError("select a stream-engine view_index, render the view sequence or supply a RayBundle")
    center = origin + jnp.array((0.5 * width, 0.0, 0.5 * depth))
    radius = float(np.linalg.norm([width, depth, _value(scene, "height", 30.0)]))
    # Native writeOrthImage maps viewing rays back to a ground grid with
    # east (+Z) across columns and north (+X) toward the first row.
    up = jnp.array((1., 0., 0.))
    nadir_target = center - jnp.array((0., 1., 0.))
    offset = max(altitude, radius / np.cos(np.deg2rad(zenith))) * outgoing
    ground = orthographic_rays(center, nadir_target, resolution, depth, width, up=up,
                               samples_per_axis=samples_per_axis)
    rays = ground._replace(origins=ground.origins + offset, directions=jnp.broadcast_to(-outgoing, ground.origins.shape))
    if not jitter:
        return rays, None
    sample_ground = orthographic_camera_sampler(center, nadir_target, resolution, depth, width, up=up)

    # 平移采样起点并将反向出射方向广播至各条射线。
    def sampler(pixel, uv):
        sample = sample_ground(pixel, uv)
        return sample._replace(origins=sample.origins + offset,
                               directions=jnp.broadcast_to(-outgoing, sample.origins.shape))

    return rays, sampler


# 按波长顺序同步排列导入的反射与透射光谱。
def _imported_spectrum(path):
    rows = [_numbers(line.split("#", 1)[0]) for line in path.read_text(encoding="utf-8-sig").splitlines()]
    rows = [row for row in rows if row]
    if len(rows) not in (2, 3) or len(rows[0]) < 2 or len({len(row) for row in rows}) != 1:
        raise ValueError(f"invalid stream-engine spectrum file {path}")
    wavelengths, reflectance = (np.asarray(row) for row in rows[:2])
    wavelengths = np.where(wavelengths <= 50.0, wavelengths * 1000.0, wavelengths)
    order = np.argsort(wavelengths)
    wavelengths = wavelengths[order]
    if not np.all(np.isfinite(wavelengths)) or np.any(np.diff(wavelengths) <= 0.0):
        raise ValueError(f"invalid wavelengths in {path}")
    transmittance = np.zeros_like(reflectance) if len(rows) == 2 else np.asarray(rows[2])
    return tuple(map(jnp.asarray, (wavelengths, reflectance[order], transmittance[order])))


# 将材料定义转成类型标记和光谱属性。
def _material(record, custom_wavelengths, base, assets_root, specular_enabled):
    model = (record.get("model") or "custom").lower()
    kind = {"file": "imported", "prospect": "prospect", "liberty": "liberty", "bsm": "bsm"}.get(model, "custom")
    params = record.get("params") or {}
    reflectance = _numbers(record.get("reflectance", 0.2))
    transmittance = _numbers(record.get("transmittance", 0.0))
    source = list(map(_nm, custom_wavelengths))
    parameters = None
    if kind == "prospect":
        names = (("N", 1.5), ("Cab", 40), ("Cw", 0.01), ("Cdm", 0.01), ("Cs", 0))
        parameters = [_value(params, name, default) for name, default in names]
    elif kind == "liberty":
        defaults = np.asarray(liberty_default_parameters(dtype=jnp.float32))
        parameters = [_value(params, name, float(default))
                      for name, default in zip(LIBERTY_PARAMETER_NAMES, defaults, strict=True)]
        diameter, air_space, thickness = parameters[:3]
        if (not np.all(np.isfinite(parameters)) or min(parameters) < 0.0 or diameter <= 0.0 or
                not 0.0 < air_space <= 0.5 or not 1.0 <= thickness <= 10.0):
            raise ValueError("invalid stream-engine LIBERTY needle parameters")
    elif kind == "bsm":
        names = (("BSMBrightness", 0.25), ("BSMlat", 25), ("BSMlon", 45), ("SMC", 0.25))
        parameters = [_value(params, name, default) for name, default in names]
    elif kind == "imported":
        name = record.get("fileName")
        if not name:
            raise ValueError("an imported stream-engine spectrum requires fileName")
        source, reflectance, transmittance = _imported_spectrum(_asset(name, base, assets_root))
    else:
        if not source:
            source = [550.0]
        order = np.argsort(source)

        # 检查材料字段与所需光谱排列的对应关系。
        def aligned(values):
            values = np.asarray(values)
            if len(values) == len(source):
                return values[order]
            if len(values) > 1:
                raise ValueError("custom stream-engine spectra need one value per custom wave or one constant")
            return values

        reflectance, transmittance = aligned(reflectance), aligned(transmittance)
        source = np.asarray(source)[order]
    specular = record.get("specular") or {}
    return kind, HiStreamMaterial(
        wavelengths_nm=jnp.asarray(source), reflectance=jnp.asarray(reflectance), transmittance=jnp.asarray(transmittance),
        parameters=None if parameters is None else jnp.asarray(parameters),
        # 2026-12-08 参数统一：refTir 回退 0.05 → 0.025（叶片热红外发射率 0.975，镜像 fileio_json.cpp / facetrtcore.cpp）
        tir_reflectance=_value(record, "refTir", 0.025), tir_transmittance=_value(record, "tauTir", 0),
        wet_tir_reflectance=_value(record, "refTirWet", -1),
        specular_enabled=specular_enabled and bool(specular.get("enabled")),
        specular_fraction=np.clip(_value(specular, "fraction", 0.5), 0.0, 1.0),
        specular_roughness=np.clip(_value(specular, "roughness", 0.25), 0.05, 1.0),
    )


# 按材料名称顺序逐字段堆叠四组光学参数。
def _spectra(names, config, wavelengths, custom, base, assets_root, tables, settings, overrides=()):
    by_name = {item["name"]: item for item in (*config.get("spectra", ()), *overrides)}
    options = config.get("control") or {}
    records = {}
    liberty_tables = None
    for name in dict.fromkeys(names):
        if name not in by_name:
            raise ValueError(f"unknown stream-engine spectrum {name!r}")
        kind, material = _material(by_name[name], custom, base, assets_root, options.get("specularEnabled", True))
        if kind in ("prospect", "bsm") and tables is None:
            tables = make_tables(settings=settings)
        if kind == "liberty" and liberty_tables is None:
            liberty_tables = make_liberty_tables()
        records[name] = resolve_spectral_material(material, wavelengths, kind=kind, table=tables, settings=settings,
                                                   liberty_tables=liberty_tables)
    return tuple(jnp.stack([records[name][field] for name in names]) for field in range(4))


# 把混合后的体元光学量写回对应槽位。
def _voxel_spectra(geometry, config, wavelengths, custom, base, assets_root, tables, settings):
    spectra = _spectra(geometry.spectrum_names, config, wavelengths, custom, base, assets_root, tables, settings)
    mixes = geometry.hex_mixes
    if mixes is None:
        return spectra
    first, second = mixes.slots.T
    weight = jnp.asarray(mixes.primary_count[:, None], dtype=spectra[0].dtype) / 1024.
    rho, tau, specular, roughness = spectra
    rho_mix = jnp.clip(weight * rho[first] + (1. - weight) * rho[second], 0., 1.)
    tau_mix = jnp.clip(weight * tau[first] + (1. - weight) * tau[second], 0., 1. - rho_mix)
    slots = slice(-len(first), None)
    return (rho.at[slots].set(rho_mix), tau.at[slots].set(tau_mix),
            specular.at[slots].set(0.), roughness.at[slots].set(.25))


# 按材质顺序读取物体温度，缺项使用对应状态的默认值。
def _temperatures(geometry, config, settings):
    defaults = settings.section("param.facet_rt")
    names = geometry.thermal_names
    if names is None:
        ground = jnp.broadcast_to(geometry.is_ground, (len(geometry.vertices),))
        return tuple(jnp.where(ground, defaults["ground_temperature_" + tag], defaults["object_temperature_" + tag])
                     for tag in ("sunlit", "shaded"))
    if len(names) != len(geometry.vertices):
        raise ValueError("one stream-engine thermal name is required per triangle")
    definitions = {item["name"]: item for item in config.get("thermals", [])}
    if any(name not in definitions for name in names):
        raise ValueError("prepared triangle references an unknown stream-engine thermal material")
    return tuple(jnp.asarray([_value(definitions[name], key, defaults["object_temperature_" + tag])
                              for name in names]) for tag, key in
                 (("sunlit", "sunlitTemperature"), ("shaded", "shadedTemperature")))


def _aggregate_facets(image, wavelengths, settings):
    """Average subpixel radiance before inverting Planck to BT. Copy discrete hit labels from the first
    hit sample.
    """
    radiance = jnp.mean(image.radiance, axis=-2)
    brf = jnp.mean(image.brf, axis=-2)
    thermal = wavelengths > settings["param.facet_rt.thermal_wavelength_nm"]
    brightness = jnp.where(thermal, inverse_planck(radiance, wavelengths, variant="hs", settings=settings), 0.0)
    first_hit = jnp.argmax(image.mask, axis=-1, keepdims=True)

    # 沿路径末轴提取首个命中位置的值。
    def first(values):
        return jnp.take_along_axis(values, first_hit, axis=-1)[..., 0]

    return image._replace(radiance=radiance, brf=brf, brightness_temperature=brightness,
                          mask=jnp.any(image.mask, axis=-1), facet=first(image.facet), side=first(image.side),
                          sunlit=first(image.sunlit), distance=first(image.distance))


_ENGINE_MODES = {"facetrt": "eFacetRT", "faceteb": "eFacetEB", "voxelrt": "eVoxelRT",
                 "voxeleb": "eVoxelEB", "raytracing": "eRaytracing"}


# 所有三维格式先走同一单位边界；兼容转换只针对没有单位标记的旧材料和光谱。
def _project_config(project, mode=None):
    selected, config = _project_section(project, mode)
    legacy = "soilMoistureUnit" not in config
    if not legacy and config["soilMoistureUnit"] != "m3/m3":
        raise ValueError("configuration.soilMoistureUnit must be m3/m3")
    converted = dict(config, soilMoistureUnit="m3/m3")
    for section, keys in (("spectra", ("SMC",)), ("materials", ("SMC", "Satwater"))):
        if not config.get(section):
            continue
        records = list(config[section])
        for index_, record in enumerate(records):
            params = dict(record.get("params") or {})
            for key in keys:
                if params.get(key) is None:
                    continue
                label = f"configuration.{section}[{index_}].params.{key}"
                raw = params[key]
                if isinstance(raw, bool):
                    raise ValueError(f"{label} must be a volumetric fraction in [0, 1] m3/m3")
                value = float(raw)
                if legacy and 1.0 < value <= 100.0:
                    warnings.warn(f"Legacy {label}: converted {value}% to {value / 100.0} m3/m3", UserWarning, stacklevel=2)
                    value /= 100.0
                if not 0.0 <= value <= 1.0:
                    raise ValueError(f"{label} must be a volumetric fraction in [0, 1] m3/m3")
                params[key] = value
            if params:
                records[index_] = dict(record, params=params)
        converted[section] = records
    # 气象配置从不接受百分数，旧工程也不得按阈值换算。
    meteo = config.get("meteo") or {}
    for key in ("SatWater", "sm"):
        value = meteo.get(key)
        if value is not None and (isinstance(value, bool) or not 0.0 <= float(value) <= 1.0):
            raise ValueError(f"configuration.meteo.{key} must be in [0, 1] m3/m3")
    return selected, converted


# 识别引擎或工作台工程格式并拒绝其他 JSON。
def _project_section(project, mode=None):
    if not isinstance(project, dict):
        raise ValueError("expected a stream-engine project JSON object")
    # 场景工程与引擎输入同名（stream-engine-project），按结构区分：引擎输入有 modes、没有 configuration。
    project_format = project.get("format", "stream-engine-project")
    if project_format == "stream-engine-project" and "configuration" not in project:
        version, modes = project.get("schemaVersion"), project.get("modes")
        if type(version) is not int or version != 1 or not isinstance(modes, dict):
            raise ValueError("expected a stream-engine-project version 1 with a modes object")
        selected = project.get("mode") if mode is None else next(
            (key for key, legacy in _ENGINE_MODES.items() if mode in (key, legacy)), None)
        if not isinstance(selected, str) or selected not in _ENGINE_MODES:
            raise ValueError("the engine project needs a stream-engine solver mode")
        entry = modes.get(selected)
        config = entry.get("configuration") if isinstance(entry, dict) else None
        if not isinstance(config, dict):
            raise ValueError(f"the engine project needs an object at modes.{selected}.configuration")
        return _ENGINE_MODES[selected], config
    if project_format in ("stream-engine-project", "stream-engine-scene", "histream-project"):
        return project.get("mode") if mode is None else mode, project["configuration"]
    if project_format == "stream-studio-project":
        engines = project.get("engines") or {}
        engine = engines.get("scene", engines.get("histream"))
        if not engine:
            raise ValueError("the StreamStudio project needs a stream-engine engine configuration")
        shared = project.get("shared") or {}
        observation = shared.get("observation") or {}
        sensor = {**(engine.get("sensor") or {}), **{key: observation[key] for key in ("vza", "vaa") if key in observation}}
        location = shared.get("location") or {}
        terrain = location.get("dem") or {}
        scene = dict(engine.get("scene") or {})
        if terrain.get("file"):
            scene["demFile"] = terrain["file"]
            scene["demBand"] = terrain.get("band") or 1
        meteo = dict(engine.get("meteo") or {})
        meteo.update({key: location[key] for key in ("latitude", "longitude", "timezone") if key in location})
        if (shared.get("time") or {}).get("year") is not None:
            meteo["year"] = shared["time"]["year"]
        return engine.get("mode") if mode is None else mode, {
            **engine, "sensor": sensor, "scene": scene, "light": shared.get("sky"),
            "atmosphere": shared.get("atmosphere"), "meteo": meteo,
        }
    raise ValueError("expected a stream-engine or StreamStudio project JSON file")


# 按渲染模式准备体元或三角形几何。
def _geometry(project_path, config, mode, assets_root, ground_resolution, max_voxel_cells, settings):
    if mode not in ("eFacetRT", "eVoxelRT", "eRaytracing", "eFacetEB", "eVoxelEB"):
        raise ValueError("project mode has no stream-engine geometry adapter")
    voxel = mode in ("eVoxelRT", "eVoxelEB")
    band = int((config.get("scene") or {}).get("demBand") or 1)
    mesh = load_project_mesh(config, project_path.parent, assets_root, voxel=voxel, dem_band=band,
                             ground_resolution=ground_resolution)
    if voxel:
        voxel_settings = default_settings("ve") if settings is None else settings
        prepared = prepare_voxels(mesh, config, max_cells=max_voxel_cells, settings=voxel_settings)
        control = config.get("control") or {}
        lod_table = control.get("hexLodTable") or os.environ.get("STREAM_ENGINE_HEX_LOD_TABLE", os.environ.get("HISTREAM_HEX_LOD_TABLE"))
        cone_mode = control.get("hexCone") or os.environ.get("STREAM_ENGINE_HEX_CONE", os.environ.get("HISTREAM_HEX_CONE"))
        if cone_mode and (cone_mode != "lod" or lod_table is None):
            raise ValueError("HEX cone mode must be 'lod' and requires a HEX_LOD_V1 table")
        if lod_table is None:
            return prepared
        if prepared.scene.hex_medium is None:
            raise ValueError("HEX LOD tables require prepared heterogeneous foliage")
        cone = None
        if cone_mode:
            sensor = config.get("sensor") or {}
            perspective = sensor.get("projection") == "perspective"
            rows = max(1, int(_value(sensor, "y", 512)))
            fov = np.clip(_value(sensor, "fov", 60.), .1, 120.) if perspective else .5
            diameter = 2. * np.tan(np.deg2rad(.5 * fov)) / rows
            extent = mesh.extent / mesh.spacing
            focal = max(1., float(np.linalg.norm(extent)))
            if not perspective:
                columns = max(1, int(_value(sensor, "x", 512)))
                focal = max(extent[0], extent[2] * rows / columns) / (rows * diameter)
            cone = (diameter, diameter / focal)
        hierarchy, medium = load_hex_lod(_asset(lod_table, project_path.parent, assets_root),
                                        prepared.scene.hex_medium, mesh.spacing, cone)
        lad = np.where(hierarchy.root_index >= 0, medium.density, prepared.scene.lad)
        return prepared._replace(scene=prepared.scene._replace(hex_lod=hierarchy, hex_medium=medium, lad=lad))
    return prepare_triangles(mesh, config, raytracing=mode == "eRaytracing")


def prepare_project_geometry(path, *, mode=None, assets_root=None, ground_resolution=256, max_voxel_cells=5_000_000,
                             settings=None) -> PreparedTriangles | PreparedVoxels:
    """Read scene assets once for reuse in repeated RT renders or as EB geometry."""
    project_path = Path(path)
    mode, config = _project_config(json.loads(project_path.read_text(encoding="utf-8-sig")), mode)
    return _geometry(project_path, config, mode, assets_root, ground_resolution,
                     max_voxel_cells, settings)


# 解析工程路径和模式，并返回对应配置及几何。
def _select_rt_project(path, mode, geometry, assets_root, ground_resolution, max_voxel_cells, settings):
    path = Path(path)
    mode, config = _project_config(json.loads(path.read_text(encoding="utf-8-sig")), mode)
    if mode not in ("eFacetRT", "eVoxelRT", "eRaytracing"):
        raise ValueError("project RT mode must be eFacetRT, eVoxelRT or eRaytracing")
    if geometry is None:
        geometry = _geometry(path, config, mode, assets_root, ground_resolution, max_voxel_cells, settings)
    expected = PreparedVoxels if mode == "eVoxelRT" else PreparedTriangles
    if not isinstance(geometry, expected):
        raise TypeError("use PreparedVoxels for VoxelRT and PreparedTriangles for mesh modes")
    return path, mode, config, geometry


# 从工程的传感器和控制选项展开观测视角。
def _views(config):
    return project_views(config.get("sensor") or {}, config.get("scene") or {},
                         config.get("control") or {}, config.get("light") or {})


# 为单个视角覆写传感器配置，避免再次展开航线。
def _view_config(config, view):
    sensor = dict(config.get("sensor") or {}, vza=view.zenith_deg, vaa=view.azimuth_deg,
                  principalPlane=False, hemisphere=False, cruiseEnabled=False)
    if view.position is not None:
        sensor.update(zip(("positionX", "height", "positionY"), view.position))
    return dict(config, sensor=sensor, control=dict(config.get("control") or {}, uavTraverse=False))


# 将可用的体元表面网格交给渲染选项并按需缓存。
def _voxel_surface_input(options, shape, base, assets_root, cache):
    mesh = options.get("surface_mesh")
    nano = options.pop("nanovdb_grid", None)
    links = options.pop("voxel_links", None)
    if nano is not None or links is not None:
        if nano is None or links is None or mesh is not None:
            raise ValueError("supply nanovdb_grid with voxel_links, or supply surface_mesh")
        origin = options.pop("nanovdb_index_origin", (0, 0, 0))
        grid_index = options.pop("nanovdb_grid_index", 0)
        if cache is not None and "voxel_surfaces" in cache:
            mesh = cache["voxel_surfaces"]
        else:
            from streamjax.io.histream_nanovdb import load_histream_nanovdb_surfaces

            mesh = load_histream_nanovdb_surfaces(_asset(nano, base, assets_root), _asset(links, base, assets_root),
                                                  shape, index_origin=origin, grid_index=grid_index)
    elif isinstance(mesh, (str, os.PathLike)):
        mesh = (cache["voxel_surfaces"] if cache is not None and "voxel_surfaces" in cache
                else load_voxel_surfaces(_asset(mesh, base, assets_root), shape))
    if mesh is not None:
        if cache is not None:
            cache["voxel_surfaces"] = mesh
        options["surface_mesh"] = mesh


def render_histream_rt(path, geometry: PreparedTriangles | PreparedVoxels | None = None, *, mode=None, rays=None, tables=None,
                       assets_root=None, samples_per_axis=None, spectral_dni=None, spectral_dhi=None,
                       sensor_atmosphere=None, settings=None, ground_resolution=256, max_voxel_cells=5_000_000,
                       view_index=None, **render_options) -> RTProjectImage:
    """Render a stream-engine JSON configuration using project assets or supplied world geometry.

    Select a configured multi-look or cruise frame with `view_index`, or
    use `render_histream_rt_views` for the sequence. Explicit rays remain
    useful for external cameras.
    Configured VoxelRT cameras use the project's sample count and four-by-four
    edge recovery. Supply samples_per_axis for a regular subpixel grid.
    Supply absolute spectral DNI/DHI for absolute shortwave radiance.
    """
    path, mode, config, geometry = _select_rt_project(path, mode, geometry, assets_root, ground_resolution,
                                                      max_voxel_cells, settings)
    if view_index is not None:
        view_index = index(view_index)
        views = _views(config)
        config = _view_config(config, views[view_index])
        view_index %= len(views)
    return _render_rt_config(path, mode, config, geometry, rays=rays, tables=tables, assets_root=assets_root,
                             samples_per_axis=samples_per_axis, spectral_dni=spectral_dni, spectral_dhi=spectral_dhi,
                             sensor_atmosphere=sensor_atmosphere, settings=settings, view_index=view_index,
                             **render_options)


def render_histream_rt_views(path, geometry: PreparedTriangles | PreparedVoxels | None = None, *, mode=None,
                             view_indices=None, assets_root=None, ground_resolution=256, max_voxel_cells=5_000_000,
                             settings=None, **render_options):
    """Yield configured views in order, reusing the scene and its radiative field."""
    if "rays" in render_options or "ray_sampler" in render_options:
        raise ValueError("configured view sequences generate their own camera rays")
    path, mode, config, geometry = _select_rt_project(path, mode, geometry, assets_root, ground_resolution,
                                                      max_voxel_cells, settings)
    views = _views(config)
    selection = range(len(views)) if view_indices is None else tuple(map(index, view_indices))
    cache = {}
    for number in selection:
        view = views[number]
        number = number % len(views)
        result = _render_rt_config(path, mode, _view_config(config, view), geometry, assets_root=assets_root,
                                   settings=settings, view_index=number, cache=cache, **render_options)
        yield RTProjectFrame(number, view, result)


# 分派相应辐射传输路径，返回波长、模式与图像。
def _render_rt_config(project_path, mode, config, geometry, *, rays=None, tables=None, assets_root=None,
                      samples_per_axis=None, spectral_dni=None, spectral_dhi=None, sensor_atmosphere=None,
                      settings=None, view_index=None, cache=None, **render_options):
    sensor, light_config = config.get("sensor") or {}, config.get("light") or {}
    control = config.get("control") or {}
    s = default_settings("fe") if settings is None or mode == "eVoxelRT" else settings
    wavelengths, custom = _bands(sensor)
    voxel_samples = rays is None and mode == "eVoxelRT" and samples_per_axis is None
    samples_per_axis = 1 if samples_per_axis is None else samples_per_axis
    grouped = rays is None and (samples_per_axis > 1 or voxel_samples)
    options = dict(render_options)
    if mode == "eRaytracing":
        sampler = control.get("sampler", "sobol")
        options.setdefault("sampler", sampler if sampler in ("sobol", "legacy") else "sobol")
        options.setdefault("adaptive", bool(control.get("adaptiveSampling", False)))
    if rays is None:
        jitter = (mode == "eRaytracing" and (options["sampler"] == "sobol" or options["adaptive"])
                  and not grouped and "ray_sampler" not in options)
        rays, camera_sampler = _camera(sensor, config.get("scene") or {}, control, samples_per_axis,
                                       jitter=jitter or voxel_samples)
        if voxel_samples:
            count = int(np.clip(_value(control, "samples", 32), 1, 1024))
            shape = rays.origins.shape[:2]
            pixels, offsets = voxel_camera_samples(shape, count, view_index or 0)
            fallback = (jnp.stack(jnp.meshgrid(jnp.arange(4), jnp.arange(4)), axis=-1)
                        .reshape(16, 2).astype(offsets.dtype) + .5) / 4.
            offsets = jnp.concatenate((offsets, jnp.broadcast_to(fallback, (*shape, 16, 2))), axis=-2)
            rays = camera_sampler(pixels, offsets)
            options["initial_samples"] = count
            options.setdefault("camera_direction", -direction_from_angles(
                _value(sensor, "vza", 0.0), _value(sensor, "vaa", 0.0)))
        elif camera_sampler is not None:
            options["ray_sampler"] = camera_sampler
    sun = direction_from_angles(_value(light_config, "zenith", 30), _value(light_config, "azimuth", 135))
    fraction = np.clip(_value(light_config, "direct", 0.8), 0.0, 1.0)
    sky_temperature = _value(light_config, "skyTemperature", 250.0)
    spectral_dni = None if spectral_dni is None else jnp.asarray(spectral_dni)
    spectral_dhi = None if spectral_dhi is None else jnp.asarray(spectral_dhi)
    light = FacetRTLight(sun_direction=sun, beam_normal=fraction if spectral_dni is None else spectral_dni,
                        sky_diffuse=1.0 - fraction if spectral_dhi is None else spectral_dhi,
                        sky_temperature=sky_temperature, broadband_beam_normal=fraction,
                        broadband_sky_diffuse=1.0 - fraction,
                        shortwave_irradiance=np.clip(_value(light_config, "shortwaveIrradiance", 0.0), 0.0, 2000.0),
                        mwir_beam=None if spectral_dni is None else spectral_dni / jnp.pi,
                        mwir_sky=None if spectral_dhi is None else spectral_dhi / jnp.pi)
    atmosphere = config.get("atmosphere") or {}
    if sensor_atmosphere is None and atmosphere.get("enabled"):
        path = atmosphere.get("lutFile") or "assets/atmosphere/simple_modtran_lut.bin"
        lut = None if cache is None else cache.get("atmosphere")
        if lut is None:
            lut = load_atmosphere_lut(_asset(path, project_path.parent, assets_root),
                                      model=atmosphere.get("model") or "midlatitude-summer",
                                      aerosol=atmosphere.get("aerosol") or "rural")
        if lut is None:
            raise ValueError("the enabled stream-engine atmosphere LUT or model pair is unavailable")
        if cache is not None:
            cache["atmosphere"] = lut
        # 2026-12-15：水汽 / 能见度范围全项目统一（0–20 g cm⁻²、0.5–200 km，原 0.5–5、10–50），见 obs.atmosphere.atmosphere_state
        sensor_atmosphere = SensorAtmosphere(_value(sensor, "height", 3000.0), lut, *atmosphere_state(atmosphere))

    if isinstance(geometry, PreparedVoxels) and geometry.optics is not None:
        voxel_optics = geometry.optics
    else:
        voxel = isinstance(geometry, PreparedVoxels)
        names = geometry.spectrum_names if voxel else tuple(dict.fromkeys(geometry.spectrum_names))
        if not names:
            raise ValueError("prepared geometry requires valid spectrum names")
        overrides = () if voxel else geometry.spectrum_overrides
        materials = None if cache is None else cache.get("materials")
        if materials is None:
            if voxel:
                materials = _voxel_spectra(geometry, config, wavelengths, custom, project_path.parent, assets_root, tables, s)
            else:
                materials = _spectra(names, config, wavelengths, custom, project_path.parent, assets_root, tables, s, overrides)
            if cache is not None:
                cache["materials"] = materials
        rho, tau, specular, roughness = materials
        if voxel:
            voxel_optics = None if cache is None else cache.get("voxel_optics")
            if voxel_optics is None:
                voxel_optics = (VoxelOptics(rho, tau) if geometry.material_fields is None
                                else geometry.material_fields.optics(rho, tau, settings))
                if cache is not None:
                    cache["voxel_optics"] = voxel_optics

    if isinstance(geometry, PreparedVoxels):
        defaults = s.section("param.facet_rt")
        thermal, beam, sky, _ = _light_fields(wavelengths, sun, light, defaults, s)
        thermal_sky = planck(sky_temperature, wavelengths, variant="hs", settings=s)
        beam = jnp.where(thermal, jnp.pi * beam, beam)
        sky = jnp.where(thermal, jnp.pi * jnp.maximum(0.0, sky - thermal_sky), sky)
        illumination = VoxelIllumination(sun, beam, sky, sky_temperature)
        if grouped:
            options.setdefault("sample_axis", -1)
        options.setdefault("collision_orders", int(np.clip(_value(control, "voxelCollisionOrders", 2), 2, 5)))
        options.setdefault("max_steps", 128 * int(np.clip(_value(control, "depth", 4), 1, 16)))
        options.setdefault("include_sky", bool(control.get("skyboxEnabled")))
        # 2026-12-09 方法选项（决定 #5）：control.skyAngularModel（isotropic 推荐 | angular：天空像元按方向分配，
        # RT 无气温 → 参考半球发射率；同 voxelrt voxelrad_image.comp）
        options.setdefault("sky_angular_model", _method("skyAngularModel", control.get("skyAngularModel"),
                                                        default=s["method.skyAngularModel"], where="VoxelRT control."))
        options.setdefault("coverage_normalized", not options["include_sky"] and options.get("background_radiance") is None)
        options.setdefault("periodic_axes", geometry.periodic_axes)
        _voxel_surface_input(options, np.shape(geometry.scene.material_id), project_path.parent, assets_root, cache)
        if cache is not None and options.get("field") is None:
            if "voxel_field" not in cache:
                field_options = {key: options[key] for key in ("collision_orders", "max_steps", "diffuse_directions",
                                                               "direction_weights", "transport") if key in options}
                field = voxel_radiation(geometry.scene, voxel_optics, illumination, wavelengths,
                                        settings=settings, **field_options)
                cache["voxel_field"] = field._replace(absorbed_volume=None, absorbed_surface=None)
            options["field"] = cache["voxel_field"]
        image = voxel_rt(geometry.scene, voxel_optics, illumination, wavelengths, rays,
                         sensor_atmosphere=sensor_atmosphere, settings=settings, **options)
    else:
        # 2026-12-09 方法选项（决定 #5）：面元图像的天空项不按方向分配（引擎 FacetRT 同样警告无效果）：angular → 警告
        _method("skyAngularModel", control.get("skyAngularModel"), default=s["method.skyAngularModel"],
                where="FacetRT control.", implemented=("isotropic",))
        if len(geometry.spectrum_names) != len(geometry.vertices):
            raise ValueError("one stream-engine spectrum name is required per triangle")
        mesh_fields = None if cache is None else cache.get("mesh_fields")
        if mesh_fields is None:
            indices = {name: i for i, name in enumerate(names)}
            material_id = jnp.asarray([indices[name] for name in geometry.spectrum_names], dtype=jnp.int32)
            mesh_fields = (material_id, *_temperatures(geometry, config, s))
            if cache is not None:
                cache["mesh_fields"] = mesh_fields
        material_id, sunlit, shaded = mesh_fields
        if mode == "eRaytracing":
            scene = RayTracingScene(geometry.vertices, material_id, sunlit, shaded, geometry.shading_normals,
                                    geometry.texture_factor, geometry.periodic_offsets, geometry.hapke_strength)
            opts = RayTracingOptics(rho, tau, specular, roughness)
            if grouped:
                options.setdefault("sample_axis", -1)
            if "key" not in options:
                seed = int(_value(control, "seed", 0))
                key = jax.random.key(seed)
                options["key"] = key if not view_index else jax.random.fold_in(key, view_index)
                options.setdefault("qmc_frame", (seed + (view_index or 0)) & 0xFFFFFFFF)
            if "raytracingDepth" in control:
                depth_limit = s["param.raytracing.max_depth_limit"]
                options.setdefault("max_depth", int(np.clip(_value(control, "raytracingDepth", 16), 1, depth_limit)))
            if "samples" in control:
                options.setdefault("samples", int(np.clip(_value(control, "samples", 32), 1, 1024)))
            options.setdefault("include_sky", bool(control.get("skyboxEnabled")))
            if cache is not None and options.get("bvh") is None:
                if "ray_bvh" not in cache:
                    vertices = scene.vertices if scene.periodic_offsets is None else periodic_triangles(
                        scene.vertices, scene.periodic_offsets)
                    cache["ray_bvh"] = build_triangle_bvh(vertices)
                options["bvh"] = cache["ray_bvh"]
            image = raytracing(scene, opts, wavelengths, rays, light=light, sensor_atmosphere=sensor_atmosphere,
                               settings=s, **options)
        else:
            image = _render_facets(geometry, wavelengths, rho, tau, material_id, sunlit, shaded, light, rays,
                                   sensor_atmosphere, options, s, cache)
            if grouped:
                image = _aggregate_facets(image, wavelengths, s)
    return RTProjectImage(mode, wavelengths, image)


# 运行面元渲染并仅提取传感器图像。
def _render_facets(geometry, wavelengths, rho, tau, material_id, sunlit, shaded, light, rays, atmosphere, options, s, cache):
    vertices = geometry.vertices
    if cache is not None and "facet_spectrum" in cache:
        spectrum, bvh, occlusion, occlusion_bvh = cache["facet_spectrum"]
        image = render_rays(vertices, spectrum, *rays, bvh=bvh, occlusion_vertices=occlusion,
                            occlusion_bvh=occlusion_bvh, settings=s)
        return image if atmosphere is None else at_sensor(image, wavelengths, rays[1], atmosphere, settings=s)

    thermal = np.flatnonzero(np.asarray(wavelengths) > s["param.spectral.material_tir_start_nm"])
    tir_rho = None if not len(thermal) else rho[material_id, int(thermal[0])]
    tir_tau = None if not len(thermal) else tau[material_id, int(thermal[0])]
    material = FacetRTMaterial(rho[material_id].T, tau[material_id].T, tir_rho, tir_tau, sunlit, shaded,
                               geometry.texture_factor, geometry.hapke_strength)
    options["mode"] = options.pop("transport_mode", "exact")
    options.setdefault("is_ground", geometry.is_ground)
    offsets = options.setdefault("periodic_offsets", geometry.periodic_offsets)
    if cache is not None:
        occlusion = None if offsets is None else periodic_triangles(vertices, offsets)
        if options.get("bvh") is None:
            options["bvh"] = build_triangle_bvh(vertices)
        if occlusion is not None and options.get("occlusion_bvh") is None:
            options["occlusion_bvh"] = build_triangle_bvh(occlusion)
    result = facet_rt(vertices, wavelengths, material, light, rays, sensor_atmosphere=atmosphere, settings=s, **options)
    if cache is not None:
        cache["facet_spectrum"] = result.spectrum, options["bvh"], occlusion, options.get("occlusion_bvh")
    return result.image


def write_rt_geotiff(path, result: RTProjectImage, *, product="radiance", transform=None, crs=None, overwrite=False):
    """Write a band-last RT image. Supply a transform/CRS for a georeferenced product."""
    import rasterio

    attributes = {"radiance": "W m-2 sr-1 µm-1", "brf": "1", "brightness_temperature": "K"}
    if product not in attributes:
        raise ValueError("RT product must be radiance, brf or brightness_temperature")
    target = Path(path)
    if target.exists() and not overwrite:
        raise FileExistsError(target)
    band_last = np.asarray(getattr(result.image, product), dtype=np.float32)
    mask = np.asarray(result.image.mask, dtype=bool)
    wavelengths = np.asarray(result.wavelength_nm)
    if band_last.ndim != 3 or band_last.shape[-1] != wavelengths.size or mask.shape != band_last.shape[:-1]:
        raise ValueError("RT raster products must have shape [height, width, wavelength]")
    metadata = dict(driver="GTiff", height=band_last.shape[0], width=band_last.shape[1], count=wavelengths.size,
                    dtype="float32", nodata=np.nan)
    if transform is not None:
        metadata["transform"] = transform
    if crs is not None:
        metadata["crs"] = crs
    band_first = np.moveaxis(np.where(mask[..., None], band_last, np.nan), -1, 0)
    with NamedTemporaryFile(dir=target.parent, suffix=".tif", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with rasterio.open(temporary, "w", **metadata) as dataset:
            dataset.write(band_first)
            dataset.update_tags(engine="JAX", mode=result.mode, product=product, unit=attributes[product])
            for band, wavelength in enumerate(wavelengths, 1):
                dataset.set_band_description(band, f"{product} {wavelength:g} nm")
        if overwrite:
            os.replace(temporary, target)
        else:
            os.link(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
