"""stream-engine FacetEB project files to prepared JAX energy and sensor inputs."""
from __future__ import annotations

import warnings
import json
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from streamjax.aero.urban_canyon import canyon_geometry
from streamjax.core.method_options import (deep_soil_temperature, histream_project_methods, method as _method,
                                           soil_heat_method, with_methods)
from streamjax.flux.soil_resistance import histream_soil_surface
from streamjax.core.settings import resolve
from streamjax.forcing.air_state import air_state
from streamjax.geometry.facet_sunlit import projected_sunlit
from streamjax.geometry.triangle_rays import triangle_geometry
from streamjax.io.histream_geometry import ProjectMesh, asset_path, load_project_mesh, prepare_triangles
from streamjax.io.histream_rt import _aggregate_facets, _bands, _camera, _numbers, _project_config, _spectra, _value
from streamjax.io.histream_weather import load_histream_solar_spectra, load_histream_weather
from streamjax.leaf.photosynthesis import LeafParams
from streamjax.obs.atmosphere import atmosphere_state, load_atmosphere_lut
from streamjax.obs.rt_image import SensorAtmosphere, at_sensor
from streamjax.physics import unified_exchange as ue
from streamjax.radiation.facet_graph import INACTIVE_SIDE
from streamjax.radiation.facet_rt import FacetRTMaterial, reflectance_texture_factor
from streamjax.solve.facet_canyon import UrbanRole
from streamjax.solve.facet_coupling import pack_facets
from streamjax.solve.facet_forward import (
    FacetForwardMaterial,
    FacetForwardNode,
    FacetForwardScene,
    FacetSensor,
    FacetWeatherAir,
    facet_forward,
    prepare_facet_canyon,
    prepare_facet_scene,
)
from streamjax.solve.facet_stability import column_structure, stability_side
from streamjax.solve.facet_time_march import ColumnBoundary, FacetState, SoilStorage, WallStorage
from streamjax.solve.node_balance import Air, GroundEnv, LeafFacet, ObjectEnv, PhotovoltaicSpec, ShellEnv, SideRadiation, WallEnv
from streamjax.storage.soil import thermal_props
from streamjax.storage.wall import make_slab


# 将场景、气象节点、材质、传感器和迭代选项封装为可运行工程。
class PreparedFacetEBProject(NamedTuple):
    scene: FacetForwardScene
    nodes: tuple[FacetForwardNode, ...]
    material: FacetForwardMaterial
    sensor: FacetSensor | None
    leaf_method: int
    window_width: int
    coupling_iterations: int
    temperature_relaxation: float
    aggregate_camera_samples: bool
    sensor_atmosphere: SensorAtmosphere | None = None
    # 2026-12-09 方法选项：工程方法键解析后的设置覆盖（method.*、param.aero.heat_roughness_kb），run 时并入 settings
    method_settings: dict | None = None


# 记录材料名、物理分支、叶宽及是否有显式定义。
class _Material(NamedTuple):
    name: str
    params: dict
    model: str
    leaf_width: float
    defined: bool


# 维护面元到气柱的映射及面积、换热侧和相对高度。
class _ColumnLayout(NamedTuple):
    columns: object
    facet_column: jax.Array
    facet_area: jax.Array
    heat_side: jax.Array
    rel_depth: jax.Array
    lower: np.ndarray
    shape: tuple[int, int]
    size: float
    height_above_ground: jax.Array | None = None


# 由网格部件绑定的材质确定计算分支和叶宽。
def _material_kind(part, records, canopies):
    record = records.get(part.material) or {}
    params = record.get("params") or {}
    kind = (record.get("type") or part.kind).casefold()
    model = (record.get("energyModel") or "").casefold()
    if kind in ("ship", "vehicle", "fire", "fog") or params.get("lumpedThermal") is not None:
        raise ValueError(f"FacetEB material {part.material!r} needs prepared energy records for {kind} or lumped thermal coupling")
    if part.ground:
        if kind == "water" or model == "photovoltaic":
            raise ValueError("FacetEB background is a soil boundary; define water or photovoltaics as explicit scene objects")
        branch = "ground"
    elif model == "photovoltaic":
        branch = "pv"
    elif kind == "water":
        branch = "water"
    elif kind == "vegetation" and model != "wood" and (record or "wood" not in part.material.casefold()):
        branch = "leaf"
    elif model != "membrane" and str(params.get("wallMode", "")).casefold() in ("wall", "1"):
        branch = "wall"
    else:
        branch = "shell"
    canopy = canopies.get(part.canopy) or {}
    width = max(0.001, _value(canopy, "leafwidth", 0.1))
    return _Material(part.material, params, branch, width, bool(record))


# 按 sRGB 分段传递函数还原线性强度。
def _linear_srgb(data):
    data = np.clip(data, 0.0, 1.0)
    return np.where(data <= 0.04045, data / 12.92, ((data + 0.055) / 1.055) ** 2.4)


def _texture_deviation(path):
    """Read texture luminance on the host, centre valid pixels and scale their largest absolute
    deviation to one.
    """
    import rasterio
    from rasterio.enums import ColorInterp

    with rasterio.open(path) as source:
        if min(source.width, source.height) < 2:
            raise ValueError(f"FacetEB reflectance texture {path} must be at least 2 × 2")
        roles = source.colorinterp
        if roles[0] == ColorInterp.palette:
            palette = source.colormap(1)
            band = source.read(1, masked=True)
            indices = np.asarray(band, dtype=np.int64)
            lut = np.full((max(palette) + 1, 3), np.nan)
            for index, color in palette.items():
                lut[index] = color[:3]
            valid = (~np.ma.getmaskarray(band)) & (indices >= 0) & (indices < len(lut))
            rgb = lut[np.clip(indices, 0, len(lut) - 1)] / 255.0
            linear = np.moveaxis(_linear_srgb(np.where(valid[..., None], rgb, np.nan)), -1, 0)
        else:
            colors = [i for i, role in enumerate(roles, 1) if role != ColorInterp.alpha]
            if not colors:
                raise ValueError(f"FacetEB reflectance texture {path} has no color bands")
            rgb_roles = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
            bands = [roles.index(role) + 1 for role in rgb_roles] if all(role in roles for role in rgb_roles) else (
                colors[:3] if len(colors) >= 3 else [colors[0]] * 3
            )
            dtype = source.dtypes[bands[0] - 1]
            scale = 255.0 if dtype == "uint8" else 65535.0 if dtype == "uint16" else 1.0
            linear = source.read(bands, masked=True, out_dtype="float32").filled(np.nan) / scale
            if dtype == "uint8" or (dtype == "uint16" and source.driver == "PNG"):
                linear = _linear_srgb(linear)
    luminance = np.einsum("i,ijk->jk", np.array([0.2126, 0.7152, 0.0722]), linear)
    valid = np.isfinite(luminance)
    if not valid.any():
        raise ValueError(f"FacetEB reflectance texture {path} has no valid pixels")
    deviation = np.where(valid, luminance - luminance[valid].mean(), 0.0)
    span = np.max(np.abs(deviation))
    if span <= 1.0e-6:
        raise ValueError(f"FacetEB reflectance texture {path} is effectively constant")
    return jnp.asarray(deviation / span, dtype=jnp.float32)


# 计算纹理对材料光学量的调制因子。
def _texture_factors(config, geometry, names, slots, rho, tau, project_path, assets_root, s):
    definitions = {item["name"]: item for item in config.get("spectra", ())}
    factor = jnp.ones((len(geometry.vertices),), dtype=jnp.float32)
    for index, name in enumerate(names):
        texture = definitions[name].get("physicalTexture") or {}
        if not texture.get("enabled"):
            continue
        filename = texture.get("fileName")
        if not filename:
            raise ValueError(f"FacetEB spectrum {name!r} enables a physical texture without fileName")
        deviations = _texture_deviation(asset_path(filename, project_path.parent, assets_root))
        facets = np.flatnonzero(slots == index)
        values = reflectance_texture_factor(
            jnp.asarray(geometry.vertices)[facets], deviations, 0, rho[index, :, None], tau[index, :, None],
            repeat_size=_value(texture, "repeatSize", 2.0), strength=_value(texture, "strength", 0.2),
            relative_std=_value(texture, "relativeStd", 0.0), settings=s,
        )
        factor = factor.at[facets].set(values)
    return factor


# 打包材料光谱，并按槽位提取长波反射率与透射率。
def _optical_material(project_path, config, geometry, wavelengths, custom, assets_root, tables, texture_factor, s):
    names = tuple(dict.fromkeys(geometry.spectrum_names))
    index = {name: k for k, name in enumerate(names)}
    slots = np.fromiter((index[name] for name in geometry.spectrum_names), dtype=np.int32)
    solar = jnp.arange(s["param.spectral.first_nm"], s["param.spectral.last_nm"] + 1, dtype=float)
    thermal_probe = jnp.asarray([s["param.facet_rt.thermal_wavelength_nm"] + 1.0], dtype=solar.dtype)
    bands = jnp.concatenate((solar, wavelengths, thermal_probe))
    rho, tau, _, _ = _spectra(names, config, bands, custom, project_path.parent, assets_root, tables, s)
    if texture_factor is None:
        texture_factor = _texture_factors(config, geometry, names, slots, rho[:, :-1], tau[:, :-1],
                                          project_path, assets_root, s)
    count = solar.size
    image = FacetRTMaterial(
        reflectance=None if not wavelengths.size else rho[slots, count:-1].T,
        transmittance=None if not wavelengths.size else tau[slots, count:-1].T,
        texture_factor=texture_factor, background_hapke_strength=geometry.hapke_strength,
    )
    material = FacetForwardMaterial(image, energy_reflectance=rho[:, :count], energy_transmittance=tau[:, :count],
                                    material_index=jnp.asarray(slots))
    return material, np.asarray(rho[:, -1])[slots], np.asarray(tau[:, -1])[slots], np.asarray(tau[:, :count])


# 根据场景几何建立气柱、换热侧和相对深度索引。
def _column_layout(scene, is_leaf, leaf_width, s):
    geometry = triangle_geometry(scene.vertices)
    vertices = np.asarray(scene.vertices)
    lower = vertices.min(axis=(0, 1))
    span = np.maximum(vertices.max(axis=(0, 1)) - lower, 1.0e-3)
    size = max(1.0, max(span[0], span[2]) / 256.0)
    nx, nz = np.maximum(1, np.ceil(span[[0, 2]] / size).astype(int))
    center = jnp.asarray(geometry.centroid)
    ix = jnp.clip(((center[:, 0] - lower[0]) / size).astype(jnp.int32), 0, nx - 1)
    iz = jnp.clip(((center[:, 2] - lower[2]) / size).astype(jnp.int32), 0, nz - 1)
    idx = iz * nx + ix
    top = jnp.max(scene.vertices[..., 1], axis=-1)
    count = nx * nz
    area = jnp.full((count,), size * size, dtype=geometry.area.dtype)
    columns = column_structure(geometry.area, idx, center[:, 1], top, leaf_width, is_leaf, scene.is_ground,
                               area, lower[1], num_columns=count, settings=s)
    heights = columns.height[idx]
    leaf_tops = jax.ops.segment_max(jnp.where(is_leaf, top, -jnp.inf), idx, num_segments=count)[idx]
    active = is_leaf & (heights > 0.0)
    rel_depth = jnp.where(active, (center[:, 1] - jnp.where(active, leaf_tops, center[:, 1]))
                          / jnp.where(active, heights, 1.0), 0.0)
    # 2026-12-08 公式统一收尾（规范 §1.7）：面心离所在柱地面的高度（柱地面 = 柱内地面面元最低形心，无则场景最低点，
    # 同 column_structure / facetrtcore.cpp column.ground），供物体 V 的廓线换算
    min_ground = jax.ops.segment_min(jnp.where(scene.is_ground, center[:, 1], jnp.inf), idx, num_segments=count)
    column_ground = jnp.where(jnp.isfinite(min_ground), min_ground, lower[1])
    above_ground = center[:, 1] - column_ground[idx]
    return _ColumnLayout(columns, idx, geometry.area, stability_side(scene.is_ground, scene.normal[:, 1]),
                         rel_depth, lower, (int(nx), int(nz)), size, above_ground)


# 为街谷耦合标注各面元的城市表面角色。
def _urban_roles(scene, layout, is_leaf, is_building):
    ground = np.asarray(scene.is_ground)
    normal = np.asarray(scene.normal)
    wall = is_building & ~ground & (np.abs(normal[:, 1]) < 0.7071)
    roof = is_building & ~ground & ~wall
    roles = np.full((len(ground),), UrbanRole.OTHER, dtype=np.int32)
    roles[roof], roles[wall], roles[is_leaf] = UrbanRole.ROOF, UrbanRole.WALL, UrbanRole.CANOPY
    nx, nz = layout.shape
    cells = np.zeros((nz, nx), dtype=bool)
    origin = layout.lower[[0, 2]]
    length = layout.size
    for triangle in np.asarray(scene.vertices)[roof][:, :, [0, 2]]:
        grid = (triangle - origin) / length
        first = np.clip(np.floor(grid.min(axis=0)).astype(int), 0, np.asarray((nx, nz)) - 1)
        last = np.clip(np.floor(grid.max(axis=0)).astype(int), 0, np.asarray((nx, nz)) - 1)
        x, z = np.meshgrid(np.arange(first[0], last[0] + 1) + 0.5, np.arange(first[1], last[1] + 1) + 0.5)
        points = np.stack((x, z), axis=-1)
        delta = points[..., None, :] - grid
        edges = np.roll(grid, -1, axis=0) - grid
        sign = edges[:, 0] * delta[..., 1] - edges[:, 1] * delta[..., 0]
        inside = np.all(sign >= 0.0, axis=-1) | np.all(sign <= 0.0, axis=-1)
        cells[first[1]:last[1] + 1, first[0]:last[0] + 1] |= inside
    index = np.asarray(layout.facet_column)
    street = ground & ~cells.ravel()[index]
    roles[street] = np.where(np.asarray(layout.columns.lai)[index[street]] <= 0.01, UrbanRole.ROAD, UrbanRole.CANOPY)
    return jnp.asarray(roles)


# 将工程中的光合路径和生理参数转换为叶模型输入。
def _leaf_params(params):
    defaults = LeafParams()
    tparam = _numbers(params.get("Tparam")) or defaults.tparam
    if len(tparam) != 5:
        raise ValueError("FacetEB leaf Tparam needs five values")
    return LeafParams(
        c4=_value(params, "Type", 3) > 3.5,
        vcmax25=max(0.0, _value(params, "Vcmax", defaults.vcmax25)),
        ball_berry_slope=max(0.0, _value(params, "m", defaults.ball_berry_slope)),
        ball_berry0=max(0.0, _value(params, "BallBerry", defaults.ball_berry0)),
        rd_param=max(0.0, _value(params, "Rdparam", defaults.rd_param)),
        kv=max(0.0, _value(params, "kV", defaults.kv)),
        stress=np.clip(_value(params, "stressfactor", 1.0), 0.0, 1.0),
        temp_corr=float(_value(params, "Tcor", 1.0) > 0.5), tparam=tuple(tparam),  # 2026-12-08 参数统一：缺 Tcor 回退 0 → 1（镜像 facetrtcore.cpp）
        annual_temperature=_value(params, "Tyear", defaults.annual_temperature),
        beta=_value(params, "beta", defaults.beta), qls=_value(params, "qLs", defaults.qls),
        sustained_npq=_value(params, "kNPQs", defaults.sustained_npq),
    )


def _wall_slab(params, s):
    """Convert project layers to thickness (m), conductivity (W m⁻¹ K⁻¹) and volumetric heat capacity
    (J m⁻³ K⁻¹).
    """
    # 2026-12-08 参数统一：单层墙缺字段回退改为城市 T5 同一套（镜像 facetrtcore.cpp）：厚度 0.2 → 0.5 m、导热率 1.4 → 1.5、
    # 体积热容 2300×880 → 1000×1000 = 1.0e6 J m-3 K-1、室内温度 22 → 24 ℃（297.15 K）；室内换热系数 8 不变。
    rows = params.get("layers") or [{
        "thickness": _value(params, "thickness", 0.5), "lambda": _value(params, "lambdas", 1.5),
        "rho": _value(params, "rhos", 1000.0), "cp": _value(params, "cs", 1000.0),
    }]
    layers = np.asarray([[_value(row, key, 0.0) for key in ("thickness", "lambda", "rho", "cp")] for row in rows])
    # 2026-12-08 公式统一（规范 §1.18）：室内换热系数缺省 8 → 7.69（ISO 6946 Rsi = 0.13，facetrtcore.cpp 同）
    # 2026-12-09 方法选项（决定 #14）：缺省取共用库常数 indoor_convection（原重复键 param.wall.indoor_coefficient_default）
    coefficient = _value(params, "indoorHeatTransferCoefficient", s["param.unified.indoor_convection"])
    indoor = _value(params, "indoorTemperature", 24.0) + s["const.kelvin"]
    if (len(rows) > s["param.soil.wall_max_layers"] or not np.isfinite(layers).all()
            or np.any(layers <= 0.0) or not np.isfinite(indoor) or coefficient <= 0.0):
        raise ValueError("FacetEB wall layers require positive thickness, conductivity, density, heat capacity and indoor coefficient")
    return make_slab(layers[:, 0], layers[:, 1], layers[:, 2] * layers[:, 3], indoor, coefficient, settings=s)


def _water_seed(params, weather, s):
    """Resolve the first water temperature in K. A fixed project value is supplied in degrees Celsius.
    """
    mode = params.get("initialTemperatureMode") or "firstAir"
    ambient = np.clip(weather[0].air_temperature, 220.0, 340.0)
    if mode == "firstAir":
        return ambient
    if mode == "fixed":
        temperature = _value(params, "initialTemperature", 20.0) + s["const.kelvin"]
        if not 223.0 < temperature < 373.0:
            raise ValueError("FacetEB fixed water initial temperature must lie in (223, 373) K")
        return temperature
    if mode == "dailyMeanAir":
        stop = weather[0].time + 86400.0 * (1.0 - 1.0e-4)
        return np.clip(np.mean([node.air_temperature for node in weather if node.time < stop]), 220.0, 340.0)
    raise ValueError(f"unknown FacetEB water initialTemperatureMode {mode!r}")


def _sky_view(graph):
    """Return one sky fraction per facet side from native angular hit counts."""
    denominator = np.asarray(graph.denominator).reshape(-1, 2)
    ground = np.asarray(graph.ground_count).reshape(-1, 2)
    active_ground = np.where(ground == INACTIVE_SIDE, 0, ground)
    sky = np.asarray(graph.sky_count).reshape(-1, 2)
    if not graph.ground_side.size:
        sky = sky.astype(float) + active_ground
    return np.where(denominator > 0, sky / np.maximum(denominator, 1), 1.0)


# 按部件组装能量批次、储热批次和大气数据。
def _part_batches(mesh, types, scene, layout, tir_rho, tir_tau, energy_tau, wave_slots, weather, control, s):
    first = weather[0]
    air_t = np.clip(first.air_temperature, 220.0, 340.0)
    soil_t = first.soil_temperature if first.soil_temperature is not None and 150.0 <= first.soil_temperature <= 400.0 else air_t
    atm = air_state(first.air_temperature, first.pressure, first.vapor_pressure, variant="fe", settings=s)
    air = Air(atm.density, atm.pressure, first.vapor_pressure, atm.temperature)
    sky_view = _sky_view(scene.graph) if any(material.model == "wall" for material in types) else None
    batches, storage = [], []
    start = 0
    for part, material in zip(mesh.parts, types, strict=True):
        indices = np.arange(start, start + len(part.triangles), dtype=np.int32)
        start += len(part.triangles)
        if not len(indices):
            continue
        params, model = material.params, material.model
        rho, tau = tir_rho[indices[0]], tir_tau[indices[0]]
        radiation = SideRadiation(0.0, 0.0, rho, tau, 0.0)
        solar_storage = None
        if model == "ground":
            # 2026-12-09 方法选项（决定 #10）：control.soilHeatMethod（surface 推荐）；旧 control.soilTemperatureMethod、
            # 材质 params.method（0/1/2）只作别名
            method = ue.option_code("soilHeatMethod", soil_heat_method(control, params, default=s["method.soilHeatMethod"]))
            if not material.defined:
                method = 1
            moisture = _value(params, "SMC", 0.25)
            # 2026-12-08 参数统一：缺字段回退 rss 2000 / 120 → 200、rhos 1800 → 1100（cs×rhos = 1.298e6），镜像 facetrtcore.cpp
            resistance = max(0.0, _value(params, "rss", 200.0))
            conductivity = max(1.0e-3, _value(params, "lambdas", 1.55))
            capacity = max(1.0, _value(params, "cs", 1180.0)) * max(1.0, _value(params, "rhos", 1100.0))
            # 同 facetrtcore.cpp soilSet：θs = Satwater（缺省 0.45 m³/m³，
            # 夹 [0.05, 1]）；rssMethod 缺省 "sellers"（"constant" 用材质 rss），删除 θ < 0.03 时 LE = 0 的干土截断；
            # thermalMethod 缺省 "johansen"（λ、c·ρ 取 Johansen；"constant" 用材质 lambdas、cs·rhos）
            saturated = _value(params, "Satwater", s["param.soil.saturated_moisture_default"])
            saturated = float(np.clip(saturated, 0.05, 1.0))
            # 2026-12-09 方法选项（决定 #8、#9）：材质 params.soilResistanceMethod / soilThermalMethod（旧 rssMethod /
            # thermalMethod 只作别名），无效取值回退推荐值并警告
            rss_method = _method("soilResistanceMethod", params.get("soilResistanceMethod"), params.get("rssMethod"),
                                 default=s["method.soilResistanceMethod"], where=f"material {material.name!r} params.")
            resistance = float(histream_soil_surface(moisture, moisture, resistance, method=rss_method, settings=s,
                                                     saturated_moisture=saturated).resistance)
            if _method("soilThermalMethod", params.get("soilThermalMethod"), params.get("thermalMethod"),
                       default=s["method.soilThermalMethod"], where=f"material {material.name!r} params.") == "johansen":
                johansen = thermal_props(saturated, moisture, variant="fe", settings=s)
                conductivity, capacity = float(johansen.conductivity), float(johansen.volumetric_capacity)
            memory = control.get("soilInertiaHistory", "truncated") == "full"
            # 2026-12-09 方法选项（决定 #7）：soilBottomBoundary = fixedTemperature 时深层土柱底取材质 Tsoil（°C，缺省 25；
            # 无效 → 起始地表温度并警告，同 opt-hs）；zeroFlux 时 None（底温只作初值 = 起始地表温度）
            bottom = None
            if method == 2 and s["method.soilBottomBoundary"] == "fixedTemperature":
                bottom = deep_soil_temperature(params.get("Tsoil"), s["const.kelvin"], None,
                                               where=f"FacetEB material {material.name!r}: ")
            solar_storage = None if method == 0 else SoilStorage(method, conductivity, capacity, memory, bottom)
            seed = GroundEnv(soil_t, radiation, air, 1.0, resistance, soil_method=method)
        else:
            temperature = _water_seed(params, weather, s) if model == "water" else air_t
            pv = PhotovoltaicSpec(model == "pv", _value(params, "eta25", 0.22), _value(params, "gamma", -0.0035),
                                  _value(params, "bifaciality", 0.0))
            convective_scale = _value(params, "convectiveScale", 1.0)
            if model == "pv":
                if (not 0.0 <= pv.eta25 <= 0.5 or not -0.02 <= pv.gamma <= 0.0
                        or not 0.0 <= pv.bifaciality <= 1.0 or not convective_scale > 0.0
                        or tau > 1.0e-6 or np.any(energy_tau[wave_slots[indices[0]]] > 1.0e-6)):
                    raise ValueError(f"invalid FacetEB photovoltaic parameters or transmittance for {material.name!r}")
            # 2026-12-08 公式统一（规范 §1.7、§1.19）：DOE-2 R_f 按材料（光伏玻璃 1.00、其余 MediumRough 1.52，
            # 材质 roughnessMultiplier > 0 覆盖）；水面对数律参考高度取气象参考高度（核内再取 ≥ 2 m）
            rough = _value(params, "roughnessMultiplier", 0.0)
            # roughnessOf：光伏（玻璃）1.00；船体/吃水线（金属）1.11；其余 1.52（船、车辆材质本适配器不支持）
            hull = (_value(params, "shipSpeed", 0.0) > 0.0 or "waterlineHeight" in params
                    or str(params.get("waterlineSource", "")).strip() == "water")
            rough = rough if rough > 0.0 else (1.0 if model == "pv" else 1.11 if hull and model != "water" else 1.52)
            ref_height = float(getattr(first, "reference_height", 2.0) or 2.0)
            body = ObjectEnv(temperature, temperature, radiation, air, first.wind, convective_scale=convective_scale, pv=pv,
                             roughness=rough, reference_height=ref_height)
            defaults = {"leaf": 1000.0 if material.defined else 60000.0, "pv": 12000.0}
            default_capacity = defaults.get(model, 60000.0)
            if model == "water":
                water_capacity = _value(params, "heatCapacity", s["param.water.volumetric_heat_capacity"])
                depth = max(0.01, _value(params, "mixingDepth", s["param.water.mixing_depth"]))
                default_capacity = water_capacity * depth
            capacity = _value(params, "heatCapacityPerArea", default_capacity)
            if model == "pv" and capacity < 0.0:
                raise ValueError(f"FacetEB photovoltaic capacity must be nonnegative for {material.name!r}")
            if model == "leaf":
                seed = LeafFacet(_leaf_params(params), body, 1.0, 0.0, 0.0, first.co2_ppm, capacity, first.dt)
            else:
                seed = ShellEnv(body, capacity, first.dt, water=model == "water",
                                surface_resistance=max(0.0, _value(params, "rss", 0.0)),
                                evaporation_coefficient=np.clip(_value(params, "evaporationCoefficient", 1.0), 0.0, 1.0))
        if model == "wall":
            # Native treats a facet with sky on both faces as a thin shell.
            enclosed = np.min(sky_view[indices], axis=-1) < 0.02
            if np.any(enclosed):
                ids = indices[enclosed]
                slab = _wall_slab(params, s)
                wall = WallEnv(seed.body, 0, 0.0, 0.0)
                batches.append(_batch(wall, ids, scene, layout, np.argmax(sky_view[ids], axis=-1)))
                storage.append(WallStorage(slab))
            indices = indices[~enclosed]
        if len(indices):
            batches.append(_batch(seed, indices, scene, layout))
            storage.append(solar_storage)
    return tuple(batches), tuple(storage), atm


# 用相同初始算例填充日照与阴影分支并附上索引。
def _batch(seed, indices, scene, layout, outdoor_side=None):
    packed, = pack_facets((seed,), (seed,))
    ids = jnp.asarray(indices)
    case = jax.tree.map(lambda value: jnp.broadcast_to(value, (len(indices),) + value.shape[1:]), packed.sunlit)
    if isinstance(case, GroundEnv):
        case = case._replace(back_side=scene.ground_upward_side[ids] ^ 1)
    elif isinstance(case, LeafFacet):
        case = case._replace(rel_depth=layout.rel_depth[ids])
    elif isinstance(case, WallEnv):
        case = case._replace(outdoor_side=jnp.asarray(outdoor_side, dtype=jnp.int32))
    # 2026-12-08 公式统一（规范 §1.7）：DOE-2/TARP 的 cosΣ 取面元法向 y 分量（水面 |ny|；墙板按外侧取号），同 facetrtcore.cpp
    ny = jnp.asarray(scene.normal)[ids, 1]
    if isinstance(case, ShellEnv):
        cos_tilt = jnp.where(jnp.asarray(case.water) != 0, jnp.abs(ny), ny)
        case = case._replace(body=case.body._replace(cos_tilt=cos_tilt.astype(jnp.asarray(case.body.cos_tilt).dtype)))
    elif isinstance(case, WallEnv):
        cos_tilt = jnp.where(jnp.asarray(case.outdoor_side) == 0, ny, -ny)
        case = case._replace(body=case.body._replace(cos_tilt=cos_tilt.astype(jnp.asarray(case.body.cos_tilt).dtype)))
    return packed._replace(indices=ids, sunlit=case, shaded=case)


# 将当前节点的气象条件同步到批次两种光照状态。
def _node_batches(batches, co2):
    # 只替换叶片算例的 CO₂ 浓度，其他表面原样返回。
    def weather(case):
        return case._replace(co2=jnp.full_like(case.co2, co2)) if isinstance(case, LeafFacet) else case
    return tuple(batch._replace(sunlit=weather(batch.sunlit), shaded=weather(batch.shaded)) for batch in batches)


# 组合传感器高度、大气查找表和大气状态。
def _camera_atmosphere(config, sensor, project_path, assets_root):
    atmosphere = config.get("atmosphere") or {}
    if not atmosphere.get("enabled"):
        return None
    source = atmosphere.get("lutFile") or "assets/atmosphere/simple_modtran_lut.bin"
    lut = load_atmosphere_lut(
        asset_path(source, project_path.parent, assets_root),
        model=atmosphere.get("model") or "midlatitude-summer", aerosol=atmosphere.get("aerosol") or "rural",
    )
    if lut is None:
        raise ValueError("the enabled stream-engine atmosphere LUT or model pair is unavailable")
    # 2026-12-15：水汽 / 能见度范围全项目统一（0–20 g cm⁻²、0.5–200 km，原 0.5–5、10–50），定义在 defaults.toml
    # [common.param.atmosphere]，由 obs.atmosphere.atmosphere_state 截断并告警
    return SensorAtmosphere(_value(sensor, "height", 3000.0), lut, *atmosphere_state(atmosphere))


def prepare_facet_eb_project(path, *, mesh: ProjectMesh | None = None, graph=None, assets_root=None,
                             weather_path=None, step_seconds=None, image=False, rays=None, tables=None,
                             ground_resolution=256, raster_size=64, directions_count=None, samples_per_axis=1,
                             texture_factor=None, sensor_atmosphere=None, sun_raster_size="native",
                             settings=None) -> PreparedFacetEBProject:
    """Prepare project weather and native projected shadows. Set sun_raster_size=None for dynamic per-facet sampling."""
    s = resolve("fe", settings, ("fe",), "prepare_facet_eb_project")
    path = Path(path)
    mode, config = _project_config(json.loads(path.read_text(encoding="utf-8-sig")))
    if mode != "eFacetEB":
        raise ValueError("prepare_facet_eb_project needs an eFacetEB stream-engine configuration")
    control, sensor_config, scene_config = (config.get(key) or {} for key in ("control", "sensor", "scene"))
    # 2026-12-09 方法选项（决定 #1–#7、#10–#13）：工程方法键（新键优先，旧键只作别名）→ 设置覆盖；本函数与 run 都用它
    method_settings = histream_project_methods(config, s, engine="FacetEB")
    s = with_methods(s, method_settings)
    if sun_raster_size == "native":
        large = max(_value(scene_config, "x", 0.), _value(scene_config, "y", 0.)) >= 1000.
        sun_raster_size = 2048 if large else s["param.facet_rt.native_raster_size"]
    if mesh is None:
        for obj in (config.get("objects") or {}).get("items", ()):
            if (obj.get("type") or "").casefold() in ("fire", "fog") or obj.get("medium") is not None:
                raise ValueError(f"FacetEB project object {obj.get('name', '')!r} needs a prepared medium scene")
        mesh = load_project_mesh(config, path.parent, assets_root, dem_band=int(scene_config.get("demBand") or 1),
                                 ground_resolution=ground_resolution)
    geometry = prepare_triangles(mesh, config)
    if not len(geometry.vertices):
        raise ValueError("FacetEB project produced no triangles")
    weather = load_histream_weather(config, path, assets_root, weather_path=weather_path,
                                    step_seconds=step_seconds, settings=s)
    if not weather:
        raise ValueError("FacetEB needs at least one weather node")
    records = {record["name"]: record for record in config.get("materials", ())}
    canopies = {record["name"]: record for record in config.get("canopies", ())}
    part_material = tuple(_material_kind(part, records, canopies) for part in mesh.parts)
    scene = prepare_facet_scene(
        geometry.vertices, is_ground=geometry.is_ground, graph=graph, periodic_offsets=geometry.periodic_offsets,
        raster_size=raster_size, directions_count=directions_count, settings=s,
    )
    wavelengths, custom = _bands(sensor_config)
    sensor = None
    grouped_camera = False
    if image or rays is not None:
        grouped_camera = rays is None and samples_per_axis > 1
        if rays is None:
            rays, _ = _camera(sensor_config, scene_config, control, samples_per_axis)
        sensor = FacetSensor(wavelengths, rays.origins, rays.directions)
        if sensor_atmosphere is None:
            sensor_atmosphere = _camera_atmosphere(config, sensor_config, path, assets_root)
    else:
        sensor_atmosphere = None
    image_waves = wavelengths if sensor is not None else wavelengths[:0]
    material, tir_rho, tir_tau, energy_tau = _optical_material(
        path, config, geometry, image_waves, custom, assets_root, tables, texture_factor, s,
    )
    lengths = [len(part.triangles) for part in mesh.parts]
    is_leaf = np.repeat([record.model == "leaf" for record in part_material], lengths)
    leaf_widths = np.repeat([record.leaf_width for record in part_material], lengths)
    layout = _column_layout(scene, is_leaf, leaf_widths, s)
    batches, storage, atm = _part_batches(
        mesh, part_material, scene, layout, tir_rho, tir_tau, energy_tau, np.asarray(material.material_index),
        weather, control, s,
    )
    urban = control.get("urbanAerodynamics") or {}
    canyon, roles = None, None
    urban_height = _value(urban, "buildingHeight", 0.0)
    street_width = _value(urban, "streetWidth", 0.0)
    if urban.get("auto") and not (urban_height > 0.0 and street_width > 0.0):
        warnings.warn("urbanAerodynamics.auto is not implemented here: uniform wind is used, also for buildings", stacklevel=2)
    if urban_height > 0.0 and street_width > 0.0:
        # 2026-12-08 公式统一（规范 §1.6）：Macdonald 用 λp / λf；可选键 planAreaIndex / frontalAreaIndex，缺省 λp = 0.3、λf = λp
        canyon = canyon_geometry(urban_height, street_width, urban.get("planAreaIndex"), urban.get("frontalAreaIndex"))
        building = np.repeat([part.kind.casefold() == "building" and record.model in ("wall", "shell")
                              for part, record in zip(mesh.parts, part_material, strict=True)], lengths)
        roles = _urban_roles(scene, layout, is_leaf, building)

    incident = load_histream_solar_spectra(path, assets_root)
    direct = diffuse = None
    if incident is not None:
        sample = np.arange(s["param.spectral.first_nm"], s["param.spectral.last_nm"] + 1)
        direct = np.interp(sample, incident.wavelength_nm, incident.direct)
        diffuse = np.interp(sample, incident.wavelength_nm, incident.diffuse)
    light = config.get("light") or {}
    # 2026-12-08 公式统一（规范 §1.11、§1.23）：没有 skyTemperature 时不再用固定 250 K，L↓ 缺测按 Prata/Swinbank 回退；
    # MOST 缺省开（method.stability_correction）
    sky_temperature = (np.clip(_value(light, "skyTemperature", 0.0), s["limit.sky_temperature_min"],
                               s["limit.sky_temperature_max"]) if "skyTemperature" in light else None)
    use_most = bool(s["method.stabilityCorrection"])
    nodes = []
    for value in weather:
        height = max(0.5, value.reference_height)
        air = FacetWeatherAir(value.air_temperature, value.pressure, value.vapor_pressure, value.wind)
        boundary = ColumnBoundary(layout.columns, layout.facet_column, layout.heat_side, layout.facet_area,
                                  height, value.wind, atm.density, value.air_temperature, enabled=use_most,
                                  facet_height_above_ground=layout.height_above_ground)
        urban_node = None
        if canyon is not None:
            if height <= canyon.building_height:
                raise ValueError("FacetEB urban reference height must exceed building height")
            urban_node = prepare_facet_canyon(scene, canyon, roles, height, value.wind, atm.density,
                                              value.air_temperature, heat_side=layout.heat_side,
                                              air_pressure=value.pressure)
        sunlit = None
        if sun_raster_size is not None:
            raster = s.section("param.facet_rt")
            sunlit = projected_sunlit(scene.vertices, value.sun_direction, sun_raster_size,
                                      raster["solar_subpixel_count"], raster["projection_radius_scale"],
                                      raster["projection_radius_min"], scene.occlusion_vertices)
        nodes.append(FacetForwardNode(
            batches=_node_batches(batches, value.co2_ppm), dt=value.dt, sun_direction=value.sun_direction,
            shortwave_down=value.shortwave_down, direct_spectrum=direct, diffuse_spectrum=diffuse,
            direct_fraction=value.direct_fraction, longwave_down=0.0 if value.longwave_down is None else value.longwave_down,
            sky_temperature=sky_temperature, boundary=boundary, storage=storage, air=air, canyon=urban_node,
            sunlit=sunlit,
        ))
    method = ue.option_code("photosynthesisModel", s["method.photosynthesisModel"])   # 2026-12-09（决定 #11）
    width = int(np.clip(_value(control, "spectralAccelerationWidth", s["param.spectral.bin_nm"]), 1, 1000))
    iterations = max(1, int(_value(control, "couplingIterations", s["control.max_iterations"])))
    relaxation = float(np.clip(_value(control, "temperatureRelaxation", 0.8),
                               s["limit.temperature_relaxation_min"], s["limit.temperature_relaxation_max"]))
    return PreparedFacetEBProject(scene, tuple(nodes), material, sensor, method, width, iterations, relaxation,
                                  grouped_camera, sensor_atmosphere, method_settings)


def run_facet_eb_project(project, *, initial_state: FacetState | None = None, start=None, stop=None,
                         settings=None, prepare_options=None, **forward_options):
    """Run a project or reuse a prepared scene, with optional continuation and node slicing."""
    s = resolve("fe", settings, ("fe",), "run_facet_eb_project")
    if isinstance(project, PreparedFacetEBProject):
        prepared = project
    else:
        options = dict(prepare_options or {})
        if forward_options.get("samples_per_axis") is not None:
            options.setdefault("sun_raster_size", None)
        prepared = prepare_facet_eb_project(project, settings=s, **options)
    # 2026-12-09 方法选项：工程方法键的设置覆盖（prepare 时解析）
    s = with_methods(s, prepared.method_settings or {})
    options = dict(forward_options)
    options.setdefault("leaf_method", prepared.leaf_method)
    options.setdefault("window_width", prepared.window_width)
    options.setdefault("iterations", prepared.coupling_iterations)
    options.setdefault("relaxation", prepared.temperature_relaxation)
    result = facet_forward(prepared.scene, prepared.nodes[slice(start, stop)], prepared.material,
                           prepared.sensor, initial_state, settings=s, **options)
    if prepared.sensor_atmosphere is not None or prepared.aggregate_camera_samples:
        sensor = prepared.sensor
        waves = sensor.wavelengths_nm

        # 将相机图像写入当前步骤结果，保留其他输出。
        def camera(step):
            image = step.image
            if prepared.sensor_atmosphere is not None:
                image = at_sensor(image, waves, sensor.directions, prepared.sensor_atmosphere, settings=s)
            if prepared.aggregate_camera_samples:
                image = _aggregate_facets(image, waves, s)
            return step._replace(image=image)

        result = result._replace(steps=tuple(map(camera, result.steps)))
    return result
