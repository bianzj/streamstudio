"""Render local STREAM raster projects with the JAX observation and EB operators."""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
import json
from operator import index
import os
from pathlib import Path
from typing import NamedTuple
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from streamjax.core.method_options import (heat_roughness as _heat_roughness, method as _method, stream_project_methods,
                                           with_methods)
from streamjax.core.settings import Settings, resolve
from streamjax.forcing.sky_longwave import sky_longwave, sky_longwave_for_view
from streamjax.forcing.shortwave_split import shortwave_split
from streamjax.forcing.solar_position import _date_to_j2000, _spa_angles
from streamjax.physics import unified_exchange as ue
from streamjax.inv.operator import ForwardOperator, Quantity
from streamjax.inv.stream import (COMPONENTS, ENERGY_CONTROLS, EnergyOperator, assimilate, component_operator, energy_background, energy_operator,
                                  retrieve_components, retrieve_lst, thermal_samples)
from streamjax.io.stream_assimilation import DEFAULT_ADOPT_REJECT_BITS, allocate_products, analysis_products, read_assimilation
from streamjax.io.stream_energy_products import FLUX_NAMES, FLUX_UNITS, FORCING_NAMES, FORCING_UNITS, flux_products
from streamjax.io.stream_inversion import lsct_products, lst_products, window_samples
from streamjax.io.stream_raster import StreamGrid, dem_orientation, geographic_coordinates, input_path, read_bands, read_field, reference_grid, write_raster
from streamjax.leaf.photosynthesis import stream_leaf_params
from streamjax.obs.terrain_view import terrain_view
from streamjax.obs.thermal import thermal
from streamjax.optics.hapke import build_hapke_table
from streamjax.optics.liberty import liberty_default_parameters, make_liberty_tables
from streamjax.optics.material import resolve_material
from streamjax.optics.soil import tir
from streamjax.optics.tables import make_tables
from streamjax.solve.stream_forward import StreamLight, StreamObservation, _optical_brf, stream_forward
from streamjax.solve.stream_node_balance import StreamForcing, stream_surface
from streamjax.solve.time_march import SpinupSchedule


_COMPONENT_KEYS = ("soilSunlit", "soilShaded", "leafSunlit", "leafShaded")
_COMPONENT_NAMES = ("sunlit soil", "shaded soil", "sunlit leaf", "shaded leaf")


@dataclass(frozen=True)
class PreparedStreamProject:
    """Host paths, resolved input configuration, UTC overpass and raster processing window."""
    path: Path
    scene: dict
    overpass: datetime
    grid: StreamGrid
    data_dir: Path
    classes_path: Path
    output_dir: Path


class PreparedStreamForcing(NamedTuple):
    """EB forcing on a schedule, already interpolated and corrected to the receiver.

    Scalars and shared arrays use the schedule's last time axis. Pixel arrays
    start with the full reference grid or processing window dimensions. The
    two solar spectra have their native 1 nm spectral axis and are shared.
    Temperature is K, pressure and vapor pressure hPa, wind m/s, downwelling
    fluxes W/m², and soil moisture is a fraction. ``optical_diffuse_fraction``
    and ``horizontal_shortwave`` are the horizontal overpass values when
    the energy inputs are slope-local.
    """

    schedule: SpinupSchedule
    forcing: StreamForcing
    light: StreamLight
    soil_moisture: np.ndarray | None = None
    water_temperature: np.ndarray | None = None
    optical_diffuse_fraction: np.ndarray | None = None
    hourly_temperatures: np.ndarray | None = None
    initial_air_temperature: np.ndarray | None = None
    horizontal_shortwave: np.ndarray | None = None


class StreamRasterProduct(NamedTuple):
    """One processing-window array [row, column, band] with matching band labels and units."""
    values: np.ndarray
    bands: tuple[str, ...]
    units: tuple[str, ...]


@dataclass(frozen=True)
class StreamRasterProducts:
    project: PreparedStreamProject
    products: dict[str, StreamRasterProduct]
    metadata: dict[str, str]


def _unified_scene(project):
    """Resolve shared and engine-specific inputs as in unifiedToStreamScene."""
    engine = (project.get("engines") or {}).get("stream")
    if not engine or engine.get("enabled") is False:
        raise ValueError("the unified project has no enabled STREAM engine")
    shared = project.get("shared") or {}
    location, time, observation = (shared.get(key) or {} for key in ("location", "time", "observation"))
    surface, view = (dict(engine.get(key) or {}) for key in ("surface", "view"))

    def raster_or_constant(field, value):
        field = field or {}
        if field.get("file") and field.get("mode") != "value":
            return field
        return {"value": value} if value is not None else field

    local_dem = surface.get("dem") or {}
    shared_dem = location.get("dem") or {}
    if local_dem.get("value") is None and shared_dem.get("file"):
        surface["dem"] = shared_dem
    for key in ("latitude", "longitude"):
        surface[key] = raster_or_constant(surface.get(key), location.get(key))
    for key in ("vza", "vaa"):
        view[key] = raster_or_constant(view.get(key), observation.get(key, 0.0))
    return {**engine, "name": engine.get("name") or project.get("name"), "surface": surface, "view": view,
            "locationSource": engine.get("locationSource", "georef"),
            "overpass": time.get("overpass") or engine.get("overpass"),
            "displayTimezone": location.get("timezone", engine.get("displayTimezone", 8))}


def prepare_stream_project(path, *, data_dir=None, classes_path=None, output_dir=None, region=None):
    """Open a native seproject.json, STREAM v2 config/project or unified Studio v1 project."""
    path = Path(path).resolve()
    if path.is_dir():
        path = next((path / name for name in ("seproject.json", "stream-project.json", "project.json") if (path / name).is_file()),
                    path / "project.json")
    document = json.loads(path.read_text(encoding="utf-8-sig"))
    kind = document.get("kind")
    if document.get("format") == "stream-engine-project" and type(document.get("schemaVersion")) is int and document["schemaVersion"] == 1:
        mode = document.get("mode")
        if mode not in ("pixelrt", "pixeleb"):
            raise ValueError("STREAM seproject requires mode pixelrt or pixeleb")
        selected = (document.get("modes") or {}).get(mode)
        if not isinstance(selected, dict):
            raise ValueError(f"STREAM seproject requires an object at modes.{mode}")
        if selected.get("kind", "stream-image-config") != "stream-image-config" or selected.get("schemaVersion", 2) != 2:
            raise ValueError("unsupported native pixel configuration")
        temperature_mode = "rt" if mode == "pixelrt" else "eb"
        temperature = selected.get("temperature") or {}
        if temperature.get("mode", temperature_mode) != temperature_mode:
            raise ValueError(f"temperature.mode conflicts with modes.{mode}")
        scene = {**selected, "temperature": {**temperature, "mode": temperature_mode},
                 "outputDir": selected.get("outputDir", f"output/{mode}")}
    elif document.get("format") == "stream-studio-project" and document.get("schemaVersion") == 1:
        scene = _unified_scene(document)
    elif document.get("schemaVersion") == 2 and kind in ("stream-image-project", "stream-image-config"):
        scene = document["scene"] if kind == "stream-image-project" else document
    else:
        raise ValueError("expected a native pixel seproject, STREAM v2 or enabled StreamStudio unified v1 project")
    timestamp = scene.get("overpass")
    if not isinstance(timestamp, str) or not timestamp.endswith("Z"):
        raise ValueError("STREAM overpass must be a UTC timestamp ending in Z")
    overpass = datetime.fromisoformat(timestamp[:-1] + "+00:00").astimezone(timezone.utc)
    type_field = scene["surface"]["type"]
    if not type_field.get("file") or type_field.get("mode") == "value":
        raise ValueError("STREAM requires an IGBP reference raster")
    grid = reference_grid(input_path(type_field["file"], path.parent), scene.get("region") if region is None else region)
    assets = data_dir if data_dir is not None else scene.get("dataDir", scene.get("dataRoot", os.environ.get("STREAM_DATA_DIR")))
    if assets is None:
        raise ValueError("supply data_dir containing the STREAM optical tables or set STREAM_DATA_DIR")
    assets = input_path(assets, path.parent)
    if classes_path is None:
        candidates = (assets / "classes.json", assets.parent / "classes" / "classes.json")
        classes_path = next((item for item in candidates if item.is_file()), candidates[0])
    else:
        classes_path = input_path(classes_path, path.parent)
    destination = (scene.get("outputDir") or scene.get("outputRoot") or "output") if output_dir is None else output_dir
    return PreparedStreamProject(path, scene, overpass, grid, assets, classes_path, input_path(destination, path.parent))


def geometric_solar_angles(overpass, latitude, longitude, elevation=None):
    """Native geometric SPA zenith and azimuth, at the nearest UTC second."""
    timestamp = overpass.timestamp()
    whole_second = np.copysign(np.floor(abs(timestamp) + 0.5), timestamp)
    utc = datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=float(whole_second))
    seconds = (utc.hour * 60 + utc.minute) * 60 + utc.second
    days = _date_to_j2000(utc, seconds, 0.0)
    return _spa_angles(days, latitude, longitude, 0.0 if elevation is None else elevation,
                       69.0, 0.0, 15.0, 0.0, xp=np)


def _band_spec(scene, key):
    """Return band names, centres and FWHM in nm. STREAM config uses µm for thermal bands and nm for
    optical bands.
    """
    record = scene.get(key) or {}
    if not record.get("enabled", False):
        return (), None, None
    bands = tuple(record.get("bands", ()))
    scale, low, high = (1000.0, 3.0, 20.0) if key == "thermal" else (1.0, 400.0, 2400.0)
    if not bands or len(bands) > 64 or any(not low <= float(item["center"]) <= high for item in bands):
        raise ValueError(f"invalid STREAM {key} band centers")
    width = np.asarray([float(item.get("fwhm", 0.0)) for item in bands])
    if not np.all(np.isfinite(width) & (width >= 0.0)):
        raise ValueError(f"invalid STREAM {key} bandwidth")
    names = tuple(str(item.get("name") or f"B{i}") for i, item in enumerate(bands, 1))
    return names, jnp.asarray([scale * float(item["center"]) for item in bands]), jnp.asarray(
        scale * width)


def _deep_soil_temperature(energy, s):
    """2026-12-09 方法选项（决定 #7）：soilHeatMethod = depth 且 soilBottomBoundary = fixedTemperature 时 3 m 底温：
    energy.deepSoilTemperature（K，给了就用）；StreamJAX 的已准备强迫没有 ERA5 stl4，缺省保持起转初始剖面的底温并警告。"""
    if s["method.soilHeatMethod"] != "depth" or s["method.soilBottomBoundary"] != "fixedTemperature":
        return float("nan")
    value = energy.get("deepSoilTemperature")
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = float("nan")
    if np.isfinite(number) and 175.0 <= number <= 380.0:
        return number
    warnings.warn(f"soilBottomBoundary = fixedTemperature without a valid temperature.energy.deepSoilTemperature "
                  f"({value!r}; ERA5 stl4 is not part of the prepared StreamJAX forcing): the 3 m boundary keeps the "
                  "spin-up initial profile temperature", UserWarning, stacklevel=3)
    return float("nan")


def _fixed_diffuse_fraction(energy, s):
    """diffuseSplit = fixed 的漫射比例 temperature.energy.diffuseFraction（缺省 0.2）；不在 [0, 1] → 缺省并警告
    （−1 为旧的 Erbs 别名，不是比例）。2026-12-09 方法选项（决定 #12）。"""
    default = s["param.shortwave_split.diffuse_fraction"]
    value = energy.get("diffuseFraction", default)
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = np.nan
    if 0.0 <= number <= 1.0:
        return number
    warnings.warn(f"temperature.energy.diffuseFraction = {value!r} is not a fraction in [0, 1] (Erbs needs EB "
                  f"shortwave forcing); using {default}", UserWarning, stacklevel=3)
    return default


def _settings(settings, overrides):
    values = settings.flat()
    origins = {key: settings.origin(key) for key in values}
    values.update(overrides)
    origins.update(dict.fromkeys(overrides, "stream-project"))
    return Settings("st", values, origins)


def _class_material(item, soils, atmosphere, aero, energy, eb, s):
    kind = item.get("surface", "vegetation")
    ground = {**soils, **(item.get("ground") or {})}
    canopy, optics, photo = (item.get(key) or {} for key in ("canopy", "leaf", "photosynthesis"))
    ground_surface = ground.get("surface", "water" if kind == "water" else "soil")
    soil = ground_surface == "soil"
    c = s.section("param.class_defaults")
    settings = {"param.class_defaults.leaf_projection": float(canopy.get("leafProjection", c["leaf_projection"]))}
    for key, name in (("cd", "aero.cd"), ("cd1", "raupach.cd1"), ("cr", "raupach.cr"), ("psicor", "raupach.psicor"),
                      ("cssoil", "raupach.cssoil"), ("soilBoundaryResistance", "raupach.soil_boundary_resistance")):
        if key in aero:
            settings[f"param.{name}"] = float(aero[key])
    if "o2" in atmosphere:
        settings["param.leaf.o2_permil"] = float(atmosphere["o2"])
    if eb:
        # 2026-12-03 (engine 2.2.0): sellers / moisture by default; a value without a method keeps "constant" (config.cpp).
        # 2026-12-08: without energy.soilResistance the method comes from the class table (soil.resistance, default
        # sellers; a class ground block with surfaceResistance is constant), as the engine now does (pixeleb.cpp).
        given = energy.get("soilResistance") or {}
        own_ground = item.get("ground") or {}
        class_method = ("constant" if "surfaceResistance" in own_ground or soils.get("resistance", "sellers") == "constant"
                        else "sellers")
        # 2026-12-09 方法选项（决定 #8、#9）：新键 energy.soilResistanceMethod / soilThermalMethod 优先；旧键
        # soilResistance.method（只写 value → constant）/ soilThermal（moisture = johansen）只作别名；无效取值回退推荐值并警告
        if "method" in given:
            old_method = given["method"]
        elif "value" in given:
            old_method = "constant"
        else:
            old_method = None
        resistance = (_method("soilResistanceMethod", energy.get("soilResistanceMethod"), old_method,
                              default=class_method, where="temperature.energy.") if soil else "constant")
        thermal = (_method("soilThermalMethod", energy.get("soilThermalMethod"), energy.get("soilThermal"),
                           default=s["method.soilThermalMethod"], where="temperature.energy.") if soil else "constant")
        settings.update({"method.soilResistanceMethod": resistance, "method.soilThermalMethod": thermal,
                         "method.temperature_method": energy.get("temperatureMethod", "robust")})
        if soil and energy.get("leafWaterStress", "moisture") == "moisture":
            # The engine's leaf water stress beta(theta) has no JAX counterpart yet; the class `stress` is used alone.
            warnings.warn("leafWaterStress=moisture (engine default since 2026-12-03) is not implemented in StreamJAX; "
                          "leaf stress uses the class value only, so leaf temperatures of dry pixels differ from the engine",
                          stacklevel=2)
        for key, name in (("maxIterations", "control.max_iterations"), ("minWindSpeed", "param.aero.wind_min"),
                          ("maxAerodynamicResistance", "param.aero.max_segment_resistance"),
                          ("soilHeatFraction", "param.soil.ratio")):
            if key in energy:
                settings[name] = energy[key]
    s = _settings(s, settings)
    pathway = {"C3": 3, "C4": 4}.get(photo.get("pathway"), 0)
    defaults = stream_leaf_params(pathway=pathway, settings=s)
    # 2026-12-08 参数统一：地类缺 photosynthesis.vcmax 时，C3 / C4 回退 class_defaults.vcmax25（60），光合途径 none 仍为 0（无气孔），
    # 与引擎 classes.cpp 一致（原一律回退 0）。
    vcmax_fallback = defaults.vcmax25 if pathway in (3, 4) else 0.0
    leaf = defaults._replace(vcmax25=float(photo.get("vcmax", vcmax_fallback)), ball_berry_slope=float(photo.get("ballBerrySlope", defaults.ball_berry_slope)),
                             g0_mol=float(energy.get("stomatalG0", defaults.g0_mol)),
                             respiration_ratio=float(photo.get("respiration", defaults.respiration_ratio)),
                             stress=float(photo.get("stress", defaults.stress)),
                             temperature_correction=bool(photo.get("temperatureCorrection", True)),
                             temperature_params=tuple(photo.get("temperature", defaults.temperature_params)))
    dry = float(energy.get("soilEmissivity", ground.get("emissivity", c["soil_emissivity"])) if soil else
                ground.get("emissivity", c["soil_emissivity"]))
    # Class ground: the class block over the soil block, volumetricCapacity before thermalInertia (classes.cpp readGround).
    def capacity_of(obj, conductivity, fallback):
        if "volumetricCapacity" in obj:
            return float(obj["volumetricCapacity"])
        if float(obj.get("thermalInertia", 0.0)) > 0.0:
            return float(obj["thermalInertia"]) ** 2 / max(conductivity, 1e-6)
        return fallback
    own = item.get("ground") or {}
    soil_conduct = float(soils.get("conductivity", c["soil_conductivity"]))
    soil_capacity = capacity_of(soils, soil_conduct, c["soil_volumetric_capacity"])
    conduct = float(own.get("conductivity", soil_conduct))
    capacity = capacity_of(own, conduct, soil_capacity)
    if eb and soil:
        # 2026-12-08: the run configuration overrides the class values only when it gives them (pixeleb.cpp).
        conduct = float(energy.get("soilConductivity", conduct))
        capacity = float(energy.get("soilVolumetricCapacity", capacity))
    # 2026-12-09 方法选项（决定 #2）：energy.heatRoughnessMethod（formula 推荐 | constant）。constant 的值：
    # energy.heatRoughnessKb > 地类表旧覆盖 ground.heatRoughnessKb > 地类常数表 ground.heatRoughnessKbConstant
    # （classes.json，formula 时不用）> ln 10；上限 25（夹并警告，原 > 20 报错）。无方法键时正数 kB 即 constant（旧工程）
    kb_name, kb = _heat_roughness(energy.get("heatRoughnessMethod"),
                                  energy.get("heatRoughnessKb", ground.get("heatRoughnessKb")),
                                  class_constant=ground.get("heatRoughnessKbConstant"),
                                  default=s["method.heatRoughnessMethod"], where="temperature.energy.")
    # 2026-12-08 参数统一：叶片宽带热红外发射率取地类 1 − reflTir − transTir（回退 reflTir 0.025、transTir 0 → 0.975），
    # EB 原先用 toml emissivity_broadband 0.985；energy.leafEmissivity 写了才覆盖，并同时作用于 EB 与热红外成像 / 反演发射率（与引擎一致）。
    emissivity = float(np.clip(1.0 - float(optics.get("reflTir", 0.025)) - float(optics.get("transTir", 0.0)),
                               s["limit.emissivity_min"], s["limit.emissivity_max"]))
    if energy.get("leafEmissivity") is not None:
        emissivity = float(np.clip(float(energy["leafEmissivity"]), s["limit.emissivity_min"], s["limit.emissivity_max"]))
    surface = stream_surface(settings=s)._replace(
        height=float(canopy.get("height", c["canopy_height"])), leaf_width=float(canopy.get("leafWidth", c["leaf_width"])),
        leaf_emissivity=emissivity, soil_emissivity=dry,
        saturated_moisture=float(ground.get("saturatedMoisture", c["saturated_moisture"])), leaf=leaf,
        temperature_cap=s["limit.ice_temperature_cap"] if ground_surface in ("snow", "ice", "glacier") and energy.get("iceMelt", True) else 0.0,
        reference_height=float(energy.get("referenceHeight", atmosphere.get("referenceHeight", c["reference_height"]))),
        co2=float(atmosphere.get("co2", s["param.leaf.co2_ppm"])),
        # 2026-12-08 公式统一（规范 §1.4）：kB⁻¹ ≤ 0 表示用 Yang (2008) 公式；energy.heatRoughnessKb 或地类表
        # ground.heatRoughnessKb > 0 为显式覆盖（内置地类不再给 kB）
        heat_roughness_kb=kb, conductivity=conduct, volumetric_capacity=capacity,
        heat_roughness_scheme=(0 if ground.get("surface", "soil") in ("soil", "snow", "ice", "glacier") else
                               2 if ground.get("surface") == "water" else 1),   # classes.cpp readGround
        fixed_soil_resistance=float((energy.get("soilResistance") or {}).get("value", ground.get("surfaceResistance", s["param.soil.fixed_resistance"]))
                                    if soil else ground.get("surfaceResistance", s["param.soil.fixed_resistance"])), is_soil=soil,
        deep_soil_temperature=_deep_soil_temperature(energy, s) if eb else float("nan"))
    leaf_optics = jnp.asarray([float(optics.get(key, value)) for key, value in zip(
        ("n", "cab", "cw", "cdm", "cs"), (1.5, 40.0, 0.015, 0.005, 0.0), strict=True)])
    return (surface, leaf_optics, emissivity, float(canopy.get("hotspot", c["hotspot"])),
            float(ground.get("reflectance", c["flat_ground_reflectance"])), s)


def _pixel_values(values, grid, *, trailing=0):
    """Broadcast a shared value or slice a full reference raster to the process window, preserving
    trailing data axes.
    """
    values = np.asarray(values)
    tails = values.shape[-trailing:] if trailing else ()
    if values.ndim >= 2 + trailing and values.shape[:2] == (grid.height, grid.width):
        values = values[grid.slices]
    return np.broadcast_to(values, grid.shape + tails)


def _take_chunks(selected, solve, leaves, chunk_size, gather=None):
    """Trace once per class and apply fixed-size chunks, padding the last chunk."""
    if not len(selected):
        return
    width = min(chunk_size, len(selected))
    compiled = jax.jit(jax.vmap(solve))
    for begin in range(0, len(selected), width):
        ids = selected[begin:begin + width]
        work = np.pad(ids, (0, width - len(ids)), mode="edge")
        inputs = tuple(value[work] for value in leaves)
        if gather is not None:
            inputs += (gather(work),)
        result = jax.device_get(compiled(*inputs))
        yield ids, jax.tree.map(lambda value: np.asarray(value[:len(ids)]), result)


def _flat(values, grid):
    return np.asarray(values).reshape((grid.shape[0] * grid.shape[1],) + np.shape(values)[2:])


def _components(project, required):
    """Read four component temperatures in K, ordered sunlit soil, shaded soil, sunlit leaf, shaded
    leaf.
    """
    temperature = project.scene.get("temperature") or {}
    record = dict(temperature.get("components") or {})
    legacy_package = (temperature.get("componentsPackage") or {}).get("file")
    if legacy_package and not record.get("file"):
        record["file"] = legacy_package
    if record.get("source") == "package" or record.get("file"):
        filename = input_path(record["file"], project.path.parent)
        values = read_bands(filename, project.grid, "component temperature package", bands=(1, 2, 3, 4))
    else:
        fields = tuple(record.get(key) for key in _COMPONENT_KEYS)
        missing = tuple(field is None or (not field.get("file") and field.get("value") is None) for field in fields)
        if not required and all(missing):
            return np.full(project.grid.shape + (4,), np.nan)
        hour = project.overpass.hour + project.overpass.minute / 60.0 + project.overpass.second / 3600.0
        hour_band = min(23, int(hour + 0.5)) + 1
        values = np.stack(tuple(read_field(field, project.grid, project.path.parent, key, hour_band=hour_band)
                                for key, field in zip(_COMPONENT_KEYS, fields, strict=True)), axis=-1)
    # 2026-12-08 参数统一：组分温度输入合理性检查 150–400 K（原 100–400）
    return np.where((values >= 150.0) & (values <= 400.0), values, np.nan)


def _layout(project, read, solar_angles):
    scene, grid = project.scene, project.grid
    surface, view = scene["surface"], scene.get("view") or {}
    elevation = read(surface.get("dem"), "DEM", default=0.0)
    source = scene.get("locationSource")
    fields_present = surface.get("latitude") is not None or surface.get("longitude") is not None
    if source == "input" or (source is None and fields_present):
        lat = read(surface.get("latitude"), "latitude")
        lon = read(surface.get("longitude"), "longitude")
    else:
        lat, lon = geographic_coordinates(grid)
    original_lon = lon
    lon = np.where((lon >= -360.0) & (lon <= 360.0), (lon + 180.0) % 360.0 - 180.0, lon)
    location = np.isfinite(lat) & np.isfinite(original_lon) & (np.abs(lat) <= 90.0) & (np.abs(lon) <= 180.0)
    if solar_angles is None:
        solar_angles = geometric_solar_angles
    angles = solar_angles(project.overpass, lat, lon, np.where(np.isfinite(elevation), elevation, 0.0)) if callable(solar_angles) else solar_angles
    sza, saa = (_pixel_values(value, grid) for value in angles)
    vza, vaa = (read(view.get(key), key, default=0.0) for key in ("vza", "vaa"))
    geometry = (sza, saa, vza, vaa)
    terrain = surface.get("terrain") or {}
    terrain_mode = terrain.get("mode", "none")
    # 2026-12-08: the engine accepts per-pixel vegetation parameters (surface.cab / cw / cdm / leafN / vcmax /
    # vegetationHeight) and a user class table (scene.classTable). StreamJAX keeps the built-in class parameters; the
    # engine's own inversion and assimilation operators do the same, so only say so.
    ignored = [key for key in ("cab", "cw", "cdm", "leafN", "vcmax", "vegetationHeight") if surface.get(key)]
    if ignored or scene.get("classTable"):
        warnings.warn("per-pixel vegetation parameters (" + ", ".join(ignored or ["-"]) + ") and scene.classTable are not "
                      "used by StreamJAX; the built-in class parameters are used, as in the engine's inversion and assimilation",
                      stacklevel=2)
    if terrain_mode in ("facet", "composite"):
        slope, aspect = dem_orientation(surface.get("dem"), grid, project.path.parent, lat)
        return geometry, (slope, aspect, np.zeros(grid.shape)), "facet", 0.0, location
    if terrain_mode == "cones":
        # 2026-12-06: the engine's statistical cone terrain (TiRT terrain_type 2) has no StreamJAX counterpart. The engine's
        # inversion / assimilation treat cones as flat terrain, so do the same here and say so instead of failing.
        warnings.warn('terrain mode "cones" (statistical cone terrain) is not implemented in StreamJAX; '
                      "treated as flat terrain, as the engine does for inversion and assimilation", stacklevel=2)
        return geometry, (np.zeros(grid.shape), np.zeros(grid.shape), np.zeros(grid.shape)), "flat", 0.0, location
    if terrain_mode not in ("none", "flat", "single", "hill", "ridge"):
        raise ValueError(f"unknown STREAM terrain mode {terrain_mode!r}")
    slope = read(terrain.get("slope"), "terrain slope", default=None if terrain_mode in ("single", "hill", "ridge") else 0.0)
    aspect = read(terrain.get("aspect"), "terrain aspect", default=None if terrain_mode in ("single", "ridge") else 0.0)
    coverage = read(terrain.get("density"), "terrain density", default=None if terrain_mode in ("hill", "ridge") else 0.0)
    return geometry, (slope, aspect, coverage), terrain_mode, float(terrain.get("endFraction", 0.0)), location


def _user_moisture(values, s=None):
    """土壤体积含水量输入规则（用户栅格与强迫 swvl1 路径共用，与引擎 config.h kSoilMoistureMin/Max 一致）：
    大于 1 按百分数 ÷100，再截到 st.limit.soil_moisture_min/max（0.05–0.55）；非有限值保持 NaN。"""
    s = s if s is not None else resolve("st", None, ("st",), "_user_moisture")
    values = np.asarray(values, dtype=float)
    fraction = np.where(values > 1.0, values / 100.0, values)
    return np.where(np.isfinite(values), np.clip(fraction, s["limit.soil_moisture_min"], s["limit.soil_moisture_max"]), np.nan)


def _weather(prepared, grid, overpass):
    """Align prepared weather on [row, column, node] and obtain the separate overpass forcing fields.
    """
    if prepared is None:
        raise ValueError("STREAM EB projects need PreparedStreamForcing with interpolated node data")
    count = len(prepared.schedule.times)
    times = np.asarray(prepared.schedule.times, dtype=float)
    steps = np.asarray(prepared.schedule.intervals, dtype=float)
    if (not count or steps.shape != (count,) or not np.all(np.isfinite(times)) or not np.all(np.isfinite(steps))
            or not np.all(steps > 0.0) or not np.all(np.diff(times) > 0.0)
            or abs(float(times[-1]) - overpass.timestamp()) > 0.5):
        raise ValueError("prepared STREAM schedule must increase to the project overpass with positive steps")

    def time_series(values):
        values = np.asarray(values)
        if values.shape in (grid.shape, (grid.height, grid.width)):
            values = values[..., None]
        if values.ndim == 0:
            values = np.broadcast_to(values, (count,))
        full = _pixel_values(values, grid, trailing=1)
        return np.broadcast_to(full, grid.shape + (count,))

    forcing = tuple(time_series(value) for value in prepared.forcing[:-1])
    light = tuple(time_series(value) for value in (prepared.light.sw_down, prepared.light.diffuse_fraction))
    air = forcing[0][..., 0] if prepared.initial_air_temperature is None else _pixel_values(prepared.initial_air_temperature, grid)
    hourly = np.empty(grid.shape + (0,)) if prepared.hourly_temperatures is None else _pixel_values(
        prepared.hourly_temperatures, grid, trailing=1)
    skin = forcing[0][..., -1] if prepared.water_temperature is None else _pixel_values(prepared.water_temperature, grid)
    horizontal = light[1][..., -1] if prepared.optical_diffuse_fraction is None else _pixel_values(prepared.optical_diffuse_fraction, grid)
    # Reflectance sees an unobstructed horizontal hemisphere even when EB receives tilted shortwave.
    return forcing + light, air, hourly, skin, horizontal


def _fill_longwave(weather, s):
    """2026-12-09 方法选项（决定 #4）：已准备强迫里缺测（非有限或 ≤ 0）的向下长波按 temperature.energy.longwaveFallback
    补齐（prata 推荐 | brutsaert | swinbank；无水汽压时 prata / brutsaert 退到 Swinbank；共用库
    ue.clear_sky_longwave_method，同 C++ forcing_resample.cpp 的晴空参数化，不含云）并警告。longwaveFallback = none：
    缺长波时报错（st 原义，forcing_metadata.cpp applyLongwaveFallback）。气温也缺的节点保持缺测（像元照旧不推进）。"""
    down = np.asarray(weather[4], dtype=float)
    missing = ~(np.isfinite(down) & (down > 0.0)) & np.isfinite(weather[0])
    if not np.any(missing):
        return weather
    name = s["method.longwaveFallback"]
    if name == ue.LONGWAVE_NONE:
        raise ValueError("prepared STREAM forcing has nodes without downwelling longwave and temperature.energy."
                         "longwaveFallback = none (error when longwave is missing); supply longwave data or set "
                         "longwaveFallback to prata (recommended) / brutsaert / swinbank")
    estimate, _ = ue.clear_sky_longwave_method(name, np.asarray(weather[1], dtype=float),
                                               np.asarray(weather[0], dtype=float), xp=np)
    warnings.warn(f"{int(np.count_nonzero(missing))} STREAM forcing node value(s) without downwelling longwave; "
                  f"clear-sky estimate used (longwaveFallback = {name}; no clouds)", UserWarning, stacklevel=3)
    return weather[:4] + (np.where(missing, estimate, down),) + weather[5:]


def _inversion_config(scene, geometry, read, s=None):
    config = scene.get("inversion") or {}
    target = config.get("target", "none")
    if target == "none":
        return target, config, None
    if target not in ("lst", "lsct"):
        raise ValueError("STREAM inversion target must be none, lst or lsct")
    # 2026-12-08 参数统一：缺省 window 3、prior sd 5 / correlation 0.25、观测 σ 按类型（lst 1 K、brightness 0.5 K），
    # 都取 defaults.toml [st.param.inversion]（原写死 window 1、correlation 0、σ 0.5）。
    p = (s if s is not None else resolve("st", None, ("st",), "_inversion_config")).section("param.inversion")
    if index(config.get("window", p["window"])) not in (1, 3, 5, 7, 9):
        raise ValueError("STREAM inversion window must be odd, between 1 and 9")
    prior = config.get("prior") or {}
    if (not 0.1 <= float(prior.get("sd", p["prior_sd"])) <= 100
            or not 0 <= float(prior.get("correlation", p["prior_correlation"])) <= 0.95):
        raise ValueError("STREAM inversion prior needs sd in [0.1, 100] K and correlation in [0, 0.95]")
    if not 0 <= float(config.get("emissivitySd", 0.01)) <= 0.1 or not 1 <= index(config.get("maxIterations", 20)) <= 100:
        raise ValueError("STREAM inversion needs emissivitySd in [0, 0.1] and maxIterations in [1, 100]")
    observations = tuple(config.get("observations", ()))
    if not observations or len(observations) > 32:
        raise ValueError("STREAM thermal inversion needs observations")
    wavelength = np.asarray([float(item["wavelength"]) * 1000.0 for item in observations])
    if not np.all((wavelength >= 3000.0) & (wavelength <= 20000.0)):
        raise ValueError("STREAM inversion wavelengths must be specified in 3–20 µm")
    kind = tuple(item.get("kind", "brightness") for item in observations)
    if any(item not in ("brightness", "lst") for item in kind):
        raise ValueError("STREAM inversion observations must be brightness or lst")
    mask_map = read(config.get("mask"), "inversion cloud mask", default=0.0)
    values = np.stack(tuple(read(item.get("value"), "inversion temperature observation") for item in observations), axis=-1)
    zenith = np.stack(tuple(geometry[2] if item.get("vza") is None else read(item["vza"], "inversion VZA")
                            for item in observations), axis=-1)
    azimuth = np.stack(tuple(geometry[3] if item.get("vaa") is None else read(item["vaa"], "inversion VAA")
                             for item in observations), axis=-1)
    cloudy = np.isfinite(mask_map) & (mask_map != 0.0)
    valid = (~cloudy[...,None]) & np.isfinite(zenith) & (zenith >= 0.0) & (zenith < 90.0) & np.isfinite(azimuth)
    sigma = np.asarray([float(item["sigma"]) if item.get("sigma") is not None
                        else float(p["sigma_lst"] if kind_ == "lst" else p["sigma_brightness"])
                        for item, kind_ in zip(observations, kind, strict=True)])
    if not np.all((sigma > 0) & (sigma <= 10)):
        raise ValueError("STREAM thermal observation sigma must be in (0,10] K")
    instrument = (jnp.asarray(wavelength), jnp.asarray([item == "lst" for item in kind]),
                  jnp.asarray(sigma))
    return target, config, (instrument, (values, zenith, azimuth, valid), cloudy)


def render_stream_project(project, *, prepared_forcing=None, solar_angles=None, mode="engine", batch_size=128, settings=None):
    """Render a prepared STREAM project and return band-last arrays for its window.

    ``solar_angles`` accepts a precomputed (SZA, SAA) pair or a vectorized
    callable ``(overpass, latitude, longitude, elevation) -> (SZA, SAA)``.
    The default computes geometric SPA at the pixel elevation. Thermal bands
    use their monochromatic center wavelengths. Optical bands use Gaussian FWHM.
    """
    if not isinstance(project, PreparedStreamProject):
        raise TypeError("call prepare_stream_project before rendering")
    batch_size = index(batch_size)
    if batch_size < 1 or mode not in ("engine", "exact"):
        raise ValueError("STREAM needs a positive batch size and mode='engine' or 'exact'")
    s = resolve("st", settings, ("st",), "render_stream_project")
    grid, scene = project.grid, project.scene
    fields = scene["surface"]
    needle_leaf_model = fields.get("needleLeafModel", "Prospect")
    if not isinstance(needle_leaf_model, str) or needle_leaf_model not in ("Prospect", "Liberty"):
        raise ValueError("surface.needleLeafModel must be 'Prospect' or 'Liberty'")
    temperature = scene.get("temperature") or {}
    energy = temperature.get("energy") or {}
    temperature_mode = temperature.get("mode", "rt")
    if temperature_mode not in ("rt", "eb"):
        raise ValueError("STREAM temperature.mode must be 'rt' or 'eb'")
    eb = temperature_mode == "eb"
    assimilation = scene.get("assimilation") or {}
    assimilation_kind = assimilation.get("observation", "none") if assimilation.get("mode", "assimilate") == "assimilate" else "none"
    joint = assimilation.get("joint", False)
    if joint:
        if not eb:
            raise ValueError("joint assimilation requires a PixelEB background")
        if assimilation_kind == "none" or not assimilation.get("data") or not assimilation.get("optical"):
            raise ValueError("joint assimilation requires thermal and optical observation rasters")
    if eb and prepared_forcing is None:
        raise ValueError("STREAM EB projects need PreparedStreamForcing with interpolated node data")
    if eb and energy.get("scheme", "tirt") not in ("tirt", "tirt-analytic"):
        raise NotImplementedError("the STREAM EB adapter uses the TiRT energy balance")
    # 2026-12-09 方法选项（决定 #1、#3–#7、#10–#13）：temperature.energy 的方法键（新键优先，旧键/旧值只作别名，无效或
    # 未实现取值回退推荐值并警告，不再抛异常）→ 设置覆盖；地类相关的 #2、#8、#9 在 _class_material 里解析
    s = with_methods(s, stream_project_methods(energy, s))
    if energy.get("surfaceTemperatureNormalisation", "retrieval") not in ("retrieval", "directional"):
        raise ValueError("surfaceTemperatureNormalisation must be retrieval or directional")

    def read(field, label, *, default=None):
        return read_field(field, grid, project.path.parent, label, default=default)

    classes = json.loads(project.classes_path.read_text(encoding="utf-8-sig"))
    if classes.get("kind") != "stream-classes" or classes.get("schemaVersion") != 1:
        raise ValueError("expected STREAM classes.json version 1")
    soils, atmosphere, aero = (classes.get(key) or {} for key in ("soil", "atmosphere", "aerodynamics"))
    moisture_default = float(soils.get("defaultMoisture", s["param.class_defaults.default_soil_moisture"]))
    raw_class = code = read(fields["type"], "IGBP class")
    code_ok = np.isfinite(code) & (code > -0.5) & (code < 255.5)
    code = np.where(code_ok, np.floor(np.where(code_ok, code, 0.0) + 0.5), -1).astype(np.int16)
    lai = read(fields.get("lai"), "LAI")
    geometry, terrain, terrain_mode, end_fraction, location = _layout(project, read, solar_angles)
    optical_names, wave_optical, optical_width = _band_spec(scene, "optical")
    thermal_names, wave_thermal, _ = _band_spec(scene, "thermal")
    inversion, inversion_options, inverse_inputs = _inversion_config(scene, geometry, read, s)
    prior_sd = inversion_options.get("prior") or {}
    analysis_fields = None if assimilation_kind == "none" else read_assimilation(project, assimilation, len(thermal_names), len(optical_names), geometry)
    adopt_reject_bits = int(assimilation.get("adoptRejectBits", DEFAULT_ADOPT_REJECT_BITS)) if analysis_fields is not None else DEFAULT_ADOPT_REJECT_BITS
    if analysis_fields is not None and inverse_inputs is not None:
        raise ValueError("STREAM inversion and assimilation are mutually exclusive")
    optical_analysis = analysis_fields is not None and bool(assimilation.get("optical"))
    count = grid.shape[0] * grid.shape[1]
    products = {}

    def allocate(name, bands, unit):
        bands = tuple(bands)
        units = tuple(unit for _ in bands) if isinstance(unit, str) else tuple(unit)
        values = np.full((count, len(bands)), np.nan, dtype=np.float32)
        if bands:
            products[name] = StreamRasterProduct(values, bands, units)
        return values

    solar_output = allocate("solar_geometry", ("solar zenith", "solar azimuth"), "degree")
    component_output = allocate("components", _COMPONENT_NAMES, "K") if eb or thermal_names or inversion == "lsct" or analysis_fields is not None else None
    brightness = allocate("tir_brightness_temperature", thermal_names, "K")
    lst = allocate("tir_surface_temperature", thermal_names, "K")
    brf = allocate("optical_reflectance", optical_names, "1")
    quality = allocate("eb_quality", ("converged", "implicit derivative valid", "stability converged", "bracket fallback"), "1") if eb else None
    if inversion != "none":
        names = ("isothermal LST",) if inversion == "lst" else _COMPONENT_NAMES
        fit_temperature = allocate(inversion, names, "K")
        fit_sd = allocate(f"{inversion}_uncertainty", names, "K")
        fit_quality = allocate(f"{inversion}_diagnostics", ("valid", "converged", "rms", "observations used", "out of range"),
                               ("1", "1", "K", "1", "1"))
        if inversion == "lst":
            inverse_bands = (allocate("lst_qa", ("quality flags","residual RMS","observations used","effective emissivity"),
                                      ("1","K","1","1")),)
        else:
            inverse_bands = (allocate("lsct_qa", ("quality flags","residual RMS","degrees of freedom for signal","observations used",
                                                   "iterations","MAP cost at background","MAP cost at analysis"), ("1","K","1","1","1","1","1")),
                             allocate("lsct_fractions", _COMPONENT_NAMES,"1"), allocate("lsct_radiance_fractions",_COMPONENT_NAMES,"1"))

    analysis_output = allocate_products(allocate, eb, optical_analysis, joint=joint) if analysis_fields is not None else ()
    soil = soils.get("optics") or {}
    configured_brightness = float(fields.get("soilBrightness", -1.0))
    soil_optics = jnp.asarray((configured_brightness if configured_brightness > 0 else soil.get("brightness", 0.25),
                              soil.get("latitude", 25.0), soil.get("longitude", 45.0)))
    if eb or optical_names:
        tables = make_tables(project.data_dir / "optipar_new.csv", variant="st", settings=s)
        spectral_count = s["param.spectral.last_nm"] - s["param.spectral.first_nm"] + 1
        if eb:
            spectra = tuple(jnp.asarray(values) for values in prepared_forcing.light[2:])
        else:
            spectra = tuple(jnp.asarray(np.loadtxt(project.data_dir / name, dtype=float)[:spectral_count])
                            for name in ("Esun_.dat", "Esky_.dat"))
        if any(item.shape != (spectral_count,) for item in spectra):
            raise ValueError("STREAM solar spectra need one value per native 1 nm sample")
    else:
        tables = spectra = None
    if eb:
        weather, air, hourly, skin, horizontal = _weather(prepared_forcing, grid, project.overpass)
        weather = _fill_longwave(weather, s)
        node_attempts = np.zeros(len(prepared_forcing.schedule.times), dtype=np.int64)
        node_failures = np.zeros_like(node_attempts)
        max_unconverged = float(energy.get("maxUnconvergedFraction", 0.5))
        if not 0.01 <= max_unconverged <= 1.:
            raise ValueError("STREAM maxUnconvergedFraction must be in [0.01, 1]")
        valid_weather = np.logical_and.reduce([np.isfinite(weather[k]) for k in (0,1,2,3,4,7)])
        # A pixel with unavailable forcing at an earlier node has no state to advance.
        can_advance = np.logical_and.accumulate(valid_weather, axis=-1).reshape(-1, node_attempts.size)
        if prepared_forcing.horizontal_shortwave is not None:
            horizontal_sw = _pixel_values(prepared_forcing.horizontal_shortwave, grid)
        elif terrain_mode in ("flat", "none"):
            horizontal_sw = weather[7][..., -1]
        else:
            horizontal_sw = np.where(terrain[0] == 0., weather[7][..., -1], np.nan)
        original_moisture = (temperature.get("soilMoisture") or {}).get("source", "era5")
        if original_moisture == "era5":
            if prepared_forcing.soil_moisture is None:
                raise ValueError("prepared STREAM forcing must supply overpass soil moisture for the project’s ERA5 source")
            # 2026-12-08 参数统一：强迫 swvl1 路径与用户栅格同一规则（>1 按百分数，截断 0.05–0.55），与引擎一致（原未截断）
            raw_moisture = _user_moisture(_pixel_values(prepared_forcing.soil_moisture, grid), s)
        elif original_moisture == "user":
            raw_moisture = _user_moisture(read(fields.get("soilMoisture"), "soil moisture", default=moisture_default), s)
        else:
            raise ValueError("STREAM soil moisture source must be era5 or user")
        initial = np.broadcast_to(np.where(valid_weather[..., -1], skin, np.nan)[..., None], grid.shape + (4,))
        auto_sky = weather[4][..., -1]
        last_forcing = np.stack((*[item[..., -1] for item in weather[:4]], horizontal_sw, auto_sky, raw_moisture), axis=-1)
        forcing_output = allocate("eb_forcing", FORCING_NAMES, FORCING_UNITS)
        # 2026-12-09 方法选项（决定 #12）：diffuseSplit = erbs（推荐，缺字段也是 erbs；原缺省固定 0.2）→ 内部哨兵 −1；
        # fixed → diffuseFraction（缺省 0.2）
        configured = -1.0 if s["method.diffuseSplit"] == "erbs" else _fixed_diffuse_fraction(energy, s)
        split = shortwave_split(horizontal_sw, geometry[0], project.overpass.timetuple().tm_yday,
                                configured=configured, enforce_limit=energy.get("enforceSolarLimit", True), settings=s)
        partition_limited = np.where(np.isfinite(horizontal_sw), np.asarray(split.diffuse > split.requested + 1e-12), np.nan)
        has_ice = energy.get("iceMelt", True) and any(
            item.get("surface", "vegetation") == "vegetation" and (item.get("ground") or {}).get("surface") in ("snow", "ice", "glacier")
            and np.any(code == item["code"]) for item in classes["classes"])
        flux_output = allocate("eb_fluxes", FLUX_NAMES + (("ice melt heat flux",) if has_ice else ()),
                               FLUX_UNITS + (("W m-2",) if has_ice else ()))
    else:
        raw_moisture = _user_moisture(read(fields.get("soilMoisture"), "soil moisture", default=moisture_default), s)
        initial = _components(project, bool(thermal_names or inversion == "lsct" or analysis_fields is not None))
        if analysis_output:
            # Native RT analysis rasters start as complete copies of the supplied background.
            analysis_output[0][:] = analysis_output[1][:] = initial.reshape(-1,4)
        # RT 模式没有短波输入：始终用固定比例 diffuseFraction（引擎同）；无效值回退 0.2 并警告（2026-12-09，原抛异常）
        horizontal = np.full(grid.shape, _fixed_diffuse_fraction(energy, s))
        proxy = initial[..., 3]
        proxy = np.where(np.isfinite(proxy), proxy, initial[..., 1])
        proxy = np.where(np.isfinite(proxy), proxy, initial[..., 0])
        auto_sky = np.asarray(sky_longwave(0.0, proxy, method="swinbank", variant="st", settings=s))

    sky_input = scene.get("skyLongwave") or {}
    if sky_input.get("mode") == "none":
        sky = np.zeros(grid.shape)
        allow_sky_proxy = False
    elif sky_input.get("file") or sky_input.get("value") is not None:
        sky = read(sky_input, "reflected-sky longwave")
        allow_sky_proxy = False
    else:
        sky = auto_sky
        allow_sky_proxy = not eb
    # 2026-12-09 方法选项（决定 #5）：skyAngularModel = angular 的反射天空项按观测方向修正，半球发射率用过境时刻气温
    # （EB 强迫；RT 没有气温 → NaN = 参考值，同 C++ image.cpp）。逐像元 (L↓, 气温) 成对传入，isotropic 时只用 L↓（不变）
    sky_air = weather[0][..., -1] if eb else np.full(grid.shape, np.nan)
    sky = np.stack(np.broadcast_arrays(np.asarray(sky, dtype=float), np.asarray(sky_air, dtype=float)), axis=-1)
    wet = energy.get("soilEmissivityWet")
    if wet is not None and float(wet) < 0:
        wet = None
    use_hapke = s["method.soilEmissivityModel"] == "hapke"
    roughness = float(energy.get("soilEmissivityK", s["param.hapke.roughness"]))
    normalize = energy.get("surfaceTemperatureNormalisation", "retrieval") == "retrieval"
    bin_width = index(energy.get("spectralBinNm", s["param.spectral.bin_nm"]))
    condition = location & np.isfinite(geometry[0]) & np.isfinite(geometry[1])
    common = (lai, raw_moisture, *geometry, *terrain, sky, horizontal, initial)
    metadata = {"project": str(project.path), "temperature_mode": temperature_mode,
                "jax_solver": mode, "overpass_utc": project.overpass.isoformat(),
                "sun_geometry": "geometric-SPA" if solar_angles is None else "supplied",
                "thermal_spectral_sampling": "monochromatic band centers"}
    if eb:
        metadata["forcing"] = "prepared receiver time series"
        metadata["optical_diffuse_fraction"] = ("prepared horizontal" if prepared_forcing.optical_diffuse_fraction is not None
                                                else "last prepared receiver fraction")
        metadata["water_temperature"] = "prepared skin" if prepared_forcing.water_temperature is not None else "prepared overpass air"
        metadata["horizontal_shortwave"] = ("prepared overpass horizontal" if prepared_forcing.horizontal_shortwave is not None
                                            else "prepared receiver for flat pixels")

    sun_z, sun_a, view_z, view_a = geometry
    imaging_view = (np.isfinite(view_z) & (view_z >= 0.0) & (view_z < 90.0)
                    & np.isfinite(view_a) & (np.abs(view_a) <= 360.0))
    eligible_lai = np.isfinite(lai) & (lai >= 0.0) & (lai <= s["param.class_defaults.lai_max"])
    needle_defaults = needle_tables = None
    for item in classes["classes"]:
        kind = item.get("surface", "vegetation")
        igbp = int(item["code"])
        usable = condition & (code == igbp) & ((kind != "vegetation") | eligible_lai)
        solar_pixels = usable & imaging_view
        solar_output[solar_pixels.ravel()] = np.stack((sun_z[solar_pixels], sun_a[solar_pixels]), axis=-1)
        if analysis_output and kind == "vegetation":
            analysis_output[3][(code == igbp).ravel(), 0] = 1
        if kind == "fill":
            continue
        if inverse_inputs is not None:
            missing = (code == igbp) & ~usable
            inverse_bands[0][missing.ravel(),0] = np.where(inverse_inputs[2][missing], 2, 1)
        water = kind == "water"
        if eb:
            forcing_valid = usable & np.all(np.isfinite(last_forcing[..., [0,1,2,3,5]]), axis=-1) & np.isfinite(weather[7][...,-1])
            forcing_output[forcing_valid.ravel()] = last_forcing[forcing_valid]
        selected = np.flatnonzero(usable)
        if not selected.size:
            continue
        surface, leaf_optics, imaging_e, hotspot, ground_r, cls = _class_material(item, soils, atmosphere, aero, energy, eb, s)
        liberty_tables = None
        if tables is not None and needle_leaf_model == "Liberty" and kind == "vegetation" and igbp in (1, 3):
            if needle_tables is None:
                needle_tables = make_liberty_tables(dtype=tables.wl.dtype)
                needle_defaults = liberty_default_parameters(dtype=tables.wl.dtype)
            leaf_optics, liberty_tables = needle_defaults, needle_tables
        ground_kind = "soil" if surface.is_soil else "flat"
        use_table = surface.is_soil and use_hapke and bool(thermal_names or inverse_inputs is not None or assimilation_kind != "none")
        hapke = build_hapke_table(surface.soil_emissivity, roughness=roughness, wet_emissivity=wet, settings=cls) if use_table else None
        local_eb = eb and not water
        leaves = common + ((*weather, air, hourly, partition_limited) if local_eb else ())
        if inverse_inputs is not None:
            leaves += (inverse_inputs[2],)
        analyze = analysis_fields is not None and kind == "vegetation"
        if analyze:
            leaves += analysis_fields
        leaves = tuple(_flat(value, grid) for value in leaves)
        instrument = None if inverse_inputs is None else inverse_inputs[0]
        gather = None
        if instrument is not None:
            wavelength, is_lst, sigma = instrument
            def prepare_rows(area, moisture, sun_z, sun_a, slope, aspect, density, down, values, obs_z, obs_a, mask):
                area = jnp.where(water | ~jnp.isfinite(area), 0., area)
                m = jnp.where(jnp.isfinite(moisture), jnp.clip(moisture, 0., 1.), moisture_default)
                soil = None if hapke is not None else surface.soil_emissivity
                if hapke is None and surface.is_soil:
                    soil = tir(m, dry_emissivity=soil, wet_emissivity=wet, variant="st", settings=cls)
                in_range = jnp.isfinite(values) & (values >= 150.) & (values <= 400.)
                down, down_air = down[0], down[1]
                if allow_sky_proxy:
                    proxy = jnp.sum(jnp.where(in_range, values, 0.)) / jnp.maximum(jnp.sum(in_range), 1)
                    down = jnp.where(jnp.isfinite(down), down, sky_longwave(0., proxy, method="swinbank", variant="st",settings=cls))
                # 2026-12-09 方法选项（决定 #5）：逐样本观测天顶角的反射天空（isotropic 原样；C++ inversion.cpp）
                down = sky_longwave_for_view(down, jnp.where(mask, obs_z, 0.), air_temperature=down_air, settings=cls)
                views = terrain_view(sun_z,sun_a,jnp.where(mask,obs_z,0.),jnp.where(mask,obs_a,0.),mode=terrain_mode,
                                     slope=slope,aspect=aspect,coverage=density,end_fraction=end_fraction,settings=cls)
                rows = thermal_samples(wavelength, area, imaging_e, soil, views=views,
                                       soil_reference_emissivity=surface.soil_emissivity if normalize else None, sky_longwave=down,
                                       is_lst=is_lst, hotspot=hotspot, hapke_table=hapke, soil_moisture=m, settings=cls)
                return rows, values, mask & in_range & rows.valid
            fields_for_rows = (lai, raw_moisture, sun_z, sun_a, *terrain, sky, *inverse_inputs[1])
            chunks = _take_chunks(selected, prepare_rows, tuple(_flat(v,grid) for v in fields_for_rows), batch_size)
            window = inversion_options.get("window", s["param.inversion.window"]) if inversion == "lsct" else 1
            gather = window_samples(selected, raw_class, window, chunks)

        def solve(leaf_area, moisture, sza, saa, vza, vaa, slope, aspect, density, down, fd, initial_t, *extra):
            down, down_air = down[0], down[1]   # 2026-12-09 方法选项（决定 #5）：(L↓, 过境气温)
            if analyze:
                obs_y, obs_sigma, obs_qa, obs_cov, obs_z, obs_a = extra[-6:]
                extra = extra[:-6]
            valid_view = jnp.isfinite(vza) & (vza >= 0.0) & (vza < 90.0) & jnp.isfinite(vaa) & (jnp.abs(vaa) <= 360.0)
            view_z, view_a = jnp.where(valid_view, vza, 0.0), jnp.where(valid_view, vaa, 0.0)
            leaf_area = jnp.asarray(0.0) if water else leaf_area
            m = jnp.where(jnp.isfinite(moisture), jnp.clip(moisture, 0.0, 1.0), moisture_default)
            imaging = StreamObservation(sza, saa, view_z, view_a, optical_centers_nm=wave_optical,
                                        optical_fwhm_nm=0.0 if optical_width is None else optical_width,
                                        optical_diffuse_fraction=fd, hotspot=hotspot)
            empty = jnp.empty((0,))
            background_fluxes = node_converged = empty
            reflectance = empty
            flags = jnp.full((4,), jnp.nan)
            if local_eb:
                forcing = StreamForcing(*extra[:7], dt=0.0)
                light = StreamLight(extra[7], extra[8], *spectra)
                candidate = surface._replace(lai=leaf_area, soil_moisture=m)
                result = stream_forward(prepared_forcing.schedule, candidate, forcing, light, tables, leaf_optics, imaging,
                                        soil_optics=soil_optics, ground_kind=ground_kind, ground_reflectance=ground_r,
                                        wet_soil_emissivity=wet, hourly_temperatures=extra[10],
                                        initial_air_temperature=extra[9], bin_width=bin_width, mode=mode, settings=cls,
                                        liberty_tables=liberty_tables)
                initial_t = result.temperature
                initial_t = initial_t.at[2:].set(jnp.where(leaf_area > 0., initial_t[2:], jnp.nan))
                diagnostic = result.nodes.diagnostics
                node_converged = diagnostic.converged
                background_fluxes = flux_products(result, candidate, forcing, extra[11], has_ice, cls)
                flags = jnp.asarray((diagnostic.converged[-1], diagnostic.implicit_valid[-1],
                                     diagnostic.stability_converged[-1], diagnostic.fallback_used[-1]), dtype=float)
                reflectance = empty if result.brf is None else result.brf
            elif optical_names:
                reflectance = jnp.full(wave_optical.shape, jnp.nan)
                if not water:
                    material = resolve_material(leaf_optics, soil_optics, tables, ground_kind=ground_kind,
                                                ground_reflectance=ground_r, soil_moisture=m, width=1, mode=mode,
                                                settings=cls, liberty_tables=liberty_tables)
                    reflectance = _optical_brf(imaging, leaf_area, material, spectra[0] + spectra[1], fd, cls)
                    if surface.is_soil:
                        reflectance = jnp.where(jnp.isfinite(moisture), reflectance, jnp.nan)
            soil_emissivity = (tir(m, dry_emissivity=surface.soil_emissivity, wet_emissivity=wet, variant="st", settings=cls)
                               if surface.is_soil and hapke is None else surface.soil_emissivity)
            physical_soil = None if hapke is not None else soil_emissivity
            components = initial_t
            retrieved, uncertainty, fit = empty, empty, empty
            inversion_bands = ()
            if instrument is not None:
                cloudy, (rows, values, mask) = extra[-2:]
                options = dict(sigma=sigma, mask=mask, max_iterations=inversion_options.get("maxIterations"),
                               tolerance=inversion_options.get("tolerance"), settings=cls)
                if inversion == "lst":
                    output = retrieve_lst(rows, values, emissivity_sd=inversion_options.get("emissivitySd"), **options)
                    retrieved, uncertainty = jnp.atleast_1d(output.temperature), jnp.atleast_1d(output.standard_deviation)
                    fit = jnp.asarray((output.valid, output.converged, output.residual_rms, output.observations_used, output.out_of_range), dtype=float)
                    inversion_bands = lst_products(output, cloudy)
                else:
                    output = retrieve_components(rows, values, initial_t, prior_sd=prior_sd.get("sd"),
                                                 prior_correlation=prior_sd.get("correlation"), **options)
                    retrieved = jnp.where(output.valid & output.fit.active_controls, output.temperature, jnp.nan)
                    uncertainty = jnp.where(output.valid, output.standard_deviation, jnp.nan)
                    components = jnp.where(output.valid, output.temperature, initial_t)
                    fit = jnp.asarray((output.valid, output.fit.converged, output.residual_rms,
                                       output.fit.observations_used, output.out_of_range), dtype=float)
                    inversion_bands = lsct_products(output,initial_t,rows,mask,cloudy,cls)
            analysis_bands = ()
            if analyze:
                base_waves = (wave_thermal if assimilation_kind == "brightness" else
                              jnp.asarray([assimilation.get("lstWavelengthUm", s["param.assimilation.lst_wavelength_nm"] / 1000.0)*1000.]))
                thermal_count = obs_y.size - (len(optical_names) if optical_analysis else 0)
                thermal_quantities = tuple(Quantity(f"{assimilation_kind}[{i}]", "K") for i in range(thermal_count))
                optical_quantities = tuple(Quantity(f"reflectance[{i}]", "1") for i in range(len(optical_names))) if optical_analysis else ()
                quantities = thermal_quantities + optical_quantities
                obs_angles_valid = jnp.isfinite(obs_z) & (obs_z >= 0) & (obs_z < 90) & jnp.isfinite(obs_a) & (jnp.abs(obs_a) <= 360)
                views = terrain_view(sza, saa, jnp.repeat(jnp.where(obs_angles_valid, obs_z, 0), base_waves.size),
                                     jnp.repeat(jnp.where(obs_angles_valid, obs_a, 0), base_waves.size), mode=terrain_mode,
                                     slope=slope, aspect=aspect, coverage=density, end_fraction=end_fraction, settings=cls)
                direction_valid = jnp.repeat(obs_angles_valid, base_waves.size) & jnp.any(views.visible, axis=-1)
                # 2026-12-09 方法选项（决定 #5）：逐观测方向的反射天空（isotropic 原样；C++ assimilation.cpp）
                obs_sky = sky_longwave_for_view(down, jnp.repeat(jnp.where(obs_angles_valid, obs_z, 0), base_waves.size),
                                                air_temperature=down_air, settings=cls)
                usable = jnp.ones((thermal_count,), dtype=bool) if assimilation_kind == "components" else direction_valid
                if optical_analysis:
                    usable = jnp.concatenate((usable, jnp.full((len(optical_names),), sza < 90.)))
                primary_count = 4 if assimilation_kind == "components" else base_waves.size
                opts = dict(sigma=obs_sigma, qa=obs_qa, mask=valid_view & usable,
                            observation_covariance=obs_cov.reshape((primary_count, primary_count)) if obs_cov.size else None,
                            reject_qa_bits=assimilation.get("rejectQaBits", 895), joint=joint, settings=cls)
                prior_lai, prior_m = leaf_area, m

                def thermal_prediction(temperature, area, humidity):
                    if assimilation_kind == "components":
                        return temperature
                    soil = physical_soil
                    if surface.is_soil and hapke is None and local_eb:
                        soil = tir(humidity, dry_emissivity=surface.soil_emissivity, wet_emissivity=wet, variant="st", settings=cls)
                    rows = thermal_samples(jnp.tile(base_waves, obs_z.size), area, imaging_e, soil, views=views,
                                           soil_reference_emissivity=surface.soil_emissivity if normalize else None,
                                           sky_longwave=obs_sky, is_lst=assimilation_kind == "lst", hotspot=hotspot,
                                           hapke_table=hapke, soil_moisture=humidity, settings=cls)
                    return component_operator(rows, settings=cls).forward(temperature)

                state = None
                if local_eb:
                    base = energy_operator(prepared_forcing.schedule, candidate, forcing, light, tables, leaf_optics,
                                           imaging, history="trajectory", linearization="native_frozen",
                                           channels=("components","reflectance") if optical_analysis else ("components",),
                                           soil_optics=soil_optics, ground_kind=ground_kind, ground_reflectance=ground_r,
                                           wet_soil_emissivity=wet, initial_air_temperature=extra[9], hourly_temperatures=extra[10],
                                           bin_width=bin_width, settings=cls, liberty_tables=liberty_tables)
                    def predict(control):
                        solved = base.predict_state(control)
                        yhat = thermal_prediction(solved.temperature, control[2], control[0])
                        if optical_analysis:
                            yhat = jnp.concatenate((yhat, solved.brf))
                        diag = solved.nodes.diagnostics
                        return jnp.where(jnp.all(diag.implicit_valid & diag.converged), yhat, jnp.nan)
                    op = EnergyOperator(ENERGY_CONTROLS, quantities, predict, gradient="autodiff", predict_state=base.predict_state)
                    prior = energy_background(candidate, settings=cls)
                    analysis = assimilate(op, obs_y, prior, vcmax_active=(prior_lai > 0) &
                                          ((candidate.leaf.pathway == 3) | (candidate.leaf.pathway == 4)), **opts)
                    state = op.predict_state(analysis.fit.analysis)
                else:
                    def predict(control):
                        area = control[4] if optical_analysis else prior_lai
                        yhat = thermal_prediction(control[:4], area, prior_m)
                        if optical_analysis:
                            optical = _optical_brf(imaging, area, material, spectra[0]+spectra[1], fd, cls)
                            yhat = jnp.concatenate((yhat, optical))
                        return yhat
                    parameters = COMPONENTS + (ENERGY_CONTROLS[-1],) if optical_analysis else COMPONENTS
                    op = ForwardOperator(parameters, quantities, predict, gradient="autodiff")
                    prior = jnp.concatenate((components, prior_lai[None])) if optical_analysis else components
                    analysis = assimilate(op, obs_y, prior, **opts)
                class_controls = jnp.asarray((prior_m, surface.leaf.vcmax25, prior_lai))
                components, analysis_bands, accepted = analysis_products(
                    op, analysis, prior, components, obs_y, valid_view, eb=local_eb, settings=cls,
                    state=state, optical_count=len(optical_quantities), surface_controls=class_controls,
                    adopt_reject_bits=adopt_reject_bits, joint=joint)
                if local_eb:
                    m = jnp.where(accepted, analysis.fit.analysis[0], prior_m)
                    if surface.is_soil and hapke is None:
                        physical_soil = tir(m, dry_emissivity=surface.soil_emissivity, wet_emissivity=wet, variant="st", settings=cls)
                if optical_analysis:
                    leaf_area = jnp.where(accepted, analysis.fit.analysis[-1], prior_lai)
                if optical_names and (optical_analysis or local_eb):
                    analyzed_material = resolve_material(leaf_optics, soil_optics, tables, ground_kind=ground_kind,
                                                         ground_reflectance=ground_r, soil_moisture=m, width=1,
                                                         mode=mode, settings=cls, liberty_tables=liberty_tables)
                    revised = _optical_brf(imaging, leaf_area, analyzed_material, spectra[0]+spectra[1], fd, cls)
                    reflectance = jnp.where(accepted, revised, reflectance)
            bt, direct_lst = empty, empty
            if thermal_names:
                views = terrain_view(sza, saa, view_z, view_a, mode=terrain_mode, slope=slope, aspect=aspect, coverage=density,
                                     end_fraction=end_fraction, settings=cls)
                output = thermal(components, leaf_area, None, None, None, imaging_e, physical_soil, wave_thermal,
                                 soil_reference_emissivity=surface.soil_emissivity if normalize else None, hotspot=hotspot,
                                 sky_longwave=sky_longwave_for_view(down, view_z, air_temperature=down_air, settings=cls),
                                 views=views, hapke_table=hapke, soil_moisture=m, settings=cls)
                bt, direct_lst = output.brightness_temperature, output.surface_temperature
            return (initial_t if eb else components, jnp.where(valid_view, bt, jnp.nan), jnp.where(valid_view, direct_lst, jnp.nan),
                    jnp.where(valid_view, reflectance, jnp.nan), flags, retrieved, uncertainty, fit, analysis_bands,
                    inversion_bands, background_fluxes, node_converged)

        for ids, results in _take_chunks(selected, solve, leaves, batch_size, gather):
            temps, bt, direct, optical, flags, retrieved, uncertainty, diagnostic, analyzed, inverted, background_fluxes, converged = results
            for output, bands in zip(analysis_output, analyzed):
                output[ids] = bands
            if component_output is not None:
                component_output[ids] = temps
            if eb and analysis_output and not analyze:
                analysis_output[0][ids] = analysis_output[1][ids] = temps
            brightness[ids], lst[ids], brf[ids] = bt, direct, optical
            if quality is not None:
                quality[ids] = flags
            if local_eb:
                flux_output[ids] = background_fluxes
                attempted = can_advance[ids]
                node_attempts += attempted.sum(axis=0)
                node_failures += (attempted & ~converged).sum(axis=0)
            if inversion != "none":
                fit_temperature[ids], fit_sd[ids], fit_quality[ids] = retrieved, uncertainty, diagnostic
                for output, bands in zip(inverse_bands, inverted):
                    output[ids] = bands

    if eb:
        failures = node_failures / np.maximum(node_attempts, 1)
        exceeded = np.flatnonzero(failures > max_unconverged)
        # 2026-12-05：与 C++（pixeleb.cpp，2026-12-01 起）一致——未收敛比例超过上限只标注为 warning 并保留整景结果，
        # 不再抛异常丢掉全部产品。超限节点记在 metadata["exceeded_nodes"]。
        if exceeded.size:
            node = int(exceeded[0])
            warnings.warn(f"STREAM EB node {node} has {node_failures[node]}/{node_attempts[node]} unconverged pixels "
                          f"(limit {max_unconverged:g}); results are kept and flagged", RuntimeWarning, stacklevel=2)
            metadata["exceeded_nodes"] = ",".join(str(int(item)) for item in exceeded)
        metadata["convergence_status"] = "warning" if exceeded.size or np.any(failures >= 0.01) else "passed"
        metadata["max_node_unconverged_fraction"] = str(float(failures.max()))
    shaped = {name: item._replace(values=item.values.reshape(grid.shape + (len(item.bands),))) for name, item in products.items()}
    return StreamRasterProducts(project, shaped, metadata)


def write_stream_geotiffs(result: StreamRasterProducts, output_dir=None, *, crop=False, overwrite=False):
    """Write native-named products on the full reference grid or the selected window."""
    output = result.project.output_dir if output_dir is None else input_path(output_dir, result.project.path.parent)
    targets = {name: output / f"{name}.tif" for name in result.products}
    if not overwrite:
        for target in targets.values():
            if target.exists():
                raise FileExistsError(target)
    def rt_background(block_grid):
        return _components(replace(result.project, grid=block_grid), True)

    paths = {}
    for name, product in result.products.items():
        preserve = result.metadata["temperature_mode"] == "rt" and name in ("analysis_components","background_components")
        paths[name] = write_raster(targets[name], result.project.grid, product.values, product.bands, units=product.units,
                                   crop=crop, overwrite=overwrite, tags=result.metadata, background=rt_background if preserve else None)
    return paths


def run_stream_project(path, *, data_dir=None, classes_path=None, output_dir=None, region=None, crop=False,
                       overwrite=False, **render_options):
    """Prepare, render and write a local STREAM project. Return the output paths."""
    project = prepare_stream_project(path, data_dir=data_dir, classes_path=classes_path, output_dir=output_dir, region=region)
    return write_stream_geotiffs(render_stream_project(project, **render_options), crop=crop, overwrite=overwrite)
