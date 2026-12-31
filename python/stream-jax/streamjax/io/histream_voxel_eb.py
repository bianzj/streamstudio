"""Prepare and run the JAX VoxelEB forward path from ordinary stream-engine JSON projects."""
from __future__ import annotations

import warnings
import json
import os
from pathlib import Path
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from streamjax.aero.voxel import VoxelAeroOptions
from streamjax.core.settings import Settings, default_settings
from streamjax.forcing.air_state import air_state
from streamjax.forcing.terrain_profile import histream_terrain_parameters, terrain_profile
from streamjax.forcing.voxel_fluid import (
    VoxelFluidDomain, VoxelFluidPhysics, VoxelFluidWeather, fluid_substep_plan, fluid_velocity_scale,
    prepare_voxel_fluid_domain,
)
from streamjax.io.histream_geometry import asset_path
from streamjax.forcing.sky_longwave import sky_longwave
from streamjax.core.method_options import (deep_soil_temperature, histream_project_methods, method as _method,
                                           soil_heat_method, with_methods)
from streamjax.io.histream_rt import _bands, _camera, _numbers, _project_config, _value, _voxel_spectra, prepare_project_geometry
from streamjax.io.histream_voxels import PreparedVoxels
from streamjax.io.histream_weather import load_histream_solar_spectra, load_histream_weather
from streamjax.leaf.depth_decline import voxel_relative_depth
from streamjax.leaf.photosynthesis import LeafParams
from streamjax.obs.atmosphere import atmosphere_state, load_atmosphere_lut
from streamjax.obs.band_response import incident_shortwave_coefficients
from streamjax.obs.rt_image import SensorAtmosphere
from streamjax.physics import unified_exchange as ue
from streamjax.storage.soil import thermal_props
from streamjax.radiation.facet_rt import mwir_solar_shape
from streamjax.radiation.voxel_eb import VoxelEBLight, VoxelEBOptics
from streamjax.radiation.voxel_rt import VoxelIllumination, VoxelOptics
from streamjax.solve.voxel_forward import VoxelForwardNode, VoxelForwardObservation, voxel_forward
from streamjax.solve.voxel_node import VoxelForcing, VoxelSurface
from streamjax.solve.voxel_time_march import VoxelAeroInput, VoxelGroup, VoxelTimeState, initial_voxel_state


class PreparedVoxelEBProject(NamedTuple):
    """Prepared geometry, energy groups, forcing, restart and run options."""

    geometry: PreparedVoxels
    groups: tuple[VoxelGroup, ...]
    group_cells: tuple[jnp.ndarray, ...]
    optics: VoxelEBOptics
    wavelength_nm: jnp.ndarray
    nodes: tuple[VoxelForwardNode, ...]
    initial_state: VoxelTimeState
    observation: VoxelForwardObservation | None
    fluid_domain: VoxelFluidDomain | None
    fluid_physics: VoxelFluidPhysics | None
    fluid_substeps: tuple[int, ...]
    settings: Settings
    forward_options: dict


# 记录各组的冠层结构、换热尺度、土壤和近地环境参数。
class _GroupProfile(NamedTuple):
    height: object
    lai: object
    leaf_width: object
    branch: bool
    convective_scale: float
    soil_moisture: object
    co2_excess: object
    # 2026-12-08 公式统一收尾（规范 §1.7、§1.10）：体元中心离地高度（m）与固体换热面 cosΣ
    height_above_ground: object = None
    cos_tilt: object = 1.0


# 材料与气象节点均须为体积分数。旧工程只在 _project_config 读入时迁移。
def _soil_fraction(value):
    if not 0.0 <= value <= 1.0:
        raise ValueError("soil moisture must be a volumetric fraction in [0, 1] m3/m3")
    return value


def _cos_tilt(scene, bindings, rows, ids):
    """cosΣ of the exchanging face of each state row (fluid_coupling.glsl voxelSurfaceCosTilt): faces 1–4 are
    facades (0), face 5 the top (1); a centre voxel (face 0) has no stored mesh normal here and takes the
    engine's fallback 1 (horizontal, facing up). Generated face rows follow the regular cells, five per parent."""
    rows = np.asarray(rows)
    regular = rows < ids.size
    if scene.face_id is not None:
        face = np.broadcast_to(np.asarray(scene.face_id), ids.shape).ravel()[np.minimum(rows, ids.size - 1)]
    else:
        slot = np.maximum(ids.ravel()[np.minimum(rows, ids.size - 1)], 0)
        face = np.where(np.asarray(bindings.ground)[slot], 5, 0)
    face = np.where(regular, face, (rows - ids.size) % 5 + 1)
    return np.where((face >= 1) & (face <= 4), 0.0, 1.0)


# 根据材料绑定判断体元的物理类别。
def _material_kind(binding_kind, model, name, record, canopy):
    binding = binding_kind.casefold()
    defined = str(record.get("type") or binding).casefold()
    energy = str(model or record.get("energyModel") or "").casefold()
    if binding in ("fire", "fog", "ship") or defined in ("fire", "fog", "ship") or energy == "ship":
        raise NotImplementedError(f"VoxelEB project binding {name!r} uses fire, fog or ship energy physics")
    wood = energy == "wood" or name in ("tree_branch_wood", "tree_trunk_wood")
    if wood:
        return "building", True
    if binding in ("human", "vehicle", "building"):
        return "building", False
    if binding == "vegetation" and defined == "building":
        return "building", False
    if binding not in ("vegetation", "soil", "water"):
        raise ValueError(f"unknown VoxelEB project material type {binding_kind!r} at {name!r}")
    if defined not in (binding, ""):
        raise ValueError(f"VoxelEB geometry type {binding_kind!r} does not match material {name!r} ({defined!r})")
    if binding == "vegetation" and canopy.get("structureType", "canopy").casefold() != "canopy":
        raise NotImplementedError(f"VoxelEB vegetation {name!r} needs a turbid canopy or an explicit wood material")
    return binding, False


# 将光合途径和气孔模型参数转换为叶片记录。
def _leaf(params):
    pathway = int(_value(params, "Type", 3))
    if pathway not in (3, 4):
        raise NotImplementedError("the prepared VoxelEB leaf budget requires a C3 or C4 pathway")
    defaults = (0.2, 0.3, 288.0, 313.0, 328.0)
    values = tuple(_numbers(params.get("Tparam")))[:5]
    tparam = values + defaults[len(values):]
    # 2026-12-08 参数统一：缺字段回退 Vcmax 80 → 60、m 9 → 8、Tcor 0 → 1（镜像 fileio_json.cpp 新回退值，与 FacetEB、classes.json 一致）
    return LeafParams(pathway == 4, vcmax25=_value(params, "Vcmax", 60.0),
                      ball_berry_slope=_value(params, "m", 8.0), ball_berry0=_value(params, "BallBerry", 0.01),
                      rd_param=_value(params, "Rdparam", 0.015), kv=_value(params, "kV", 0.6396),
                      stress=_value(params, "stressfactor", 1.0), temp_corr=_value(params, "Tcor", 1.0),
                      tparam=tparam, annual_temperature=_value(params, "Tyear", 25.0), beta=_value(params, "beta", 0.507),
                      qls=_value(params, "qLs", 1.0), sustained_npq=_value(params, "kNPQs", 0.0))


# 从工程定义整理地形剖面选项。
def _terrain_parameters(config, s):
    record = (config.get("scene") or {}).get("terrainEnvironment") or {}
    p = histream_terrain_parameters(settings=s)
    mapping = {
        "reference_height": "referenceHeight", "lapse_rate_per_m": "temperatureLapseRate",
        "vapor_scale_height": "vaporScaleHeight", "drainage_height": "drainageHeight",
        "soil_dry": "soilDry", "soil_valley": "soilValley", "soil_scale_height": "soilScaleHeight",
        "co2_valley_excess": "co2ValleyExcess", "co2_scale_height": "co2ScaleHeight",
    }
    p = p._replace(air_enabled=bool(record.get("airEnabled", p.air_enabled)),
                   soil_enabled=bool(record.get("soilEnabled", p.soil_enabled)),
                   **{field: _value(record, key, getattr(p, field)) for field, key in mapping.items()})
    numeric = np.asarray(p[2:])
    if (not np.isfinite(numeric).all() or min(p.vapor_scale_height, p.soil_scale_height, p.co2_scale_height) <= 0
            or not 0.0 <= p.soil_dry <= p.soil_valley <= 1.0 or p.co2_valley_excess < 0):
        raise ValueError("invalid stream-engine terrain environment scales or moisture range")
    return p


def _rotation_shift(control, default_shift=None):
    """Resolve project and process options like voxelflags::resolve."""
    rotation = control.get("voxelDirectionRotation", "legacy" if default_shift is None else "rot")
    if rotation not in ("legacy", "rot"):
        raise ValueError("voxelDirectionRotation must be legacy or rot")
    rotated = rotation == "rot"
    override = os.environ.get("HISTREAM_VOXEL_DIRROT","").lower()
    if override in ("legacy","off","0","false","fixed"):
        rotated = False
    elif override in ("rot","rot-all"):
        rotated = True
    edge = int(control.get("voxelDirectionRotationBlock", 1 << (default_shift or 0)))
    override = os.environ.get("HISTREAM_VOXEL_DIRROT_BLOCK","")
    if override:
        try:
            edge = int(override)
        except ValueError:
            edge = 0
    return max(1,min(16,edge)).bit_length()-1 if rotated else None


def _column_profiles(scene, canopies, canopy_names):
    """Return canopy height, overlying LAI and maximum overlying leaf width in C-flat physical cell
    order.
    """
    ids = np.asarray(scene.material_id)
    dy = float(np.broadcast_to(scene.spacing, (3,))[1])
    lad = np.broadcast_to(scene.lad, ids.shape)
    y = np.arange(ids.shape[1])[None, :, None]
    leaf = (ids >= 0) & ~np.broadcast_to(scene.opaque, ids.shape)
    width = np.asarray([_value(canopies.get(name, {}), "leafwidth", 0.1) for name in canopy_names])
    widths = np.where(leaf, width[np.maximum(ids, 0)], 0.0)

    # 将竖向累积量错开一层以排除当前体元，顶层补零。
    def above(values, operation):
        accumulated = operation(values[:, ::-1, :], axis=1)[:, ::-1, :]
        return np.pad(accumulated[:, 1:, :], ((0, 0), (0, 1), (0, 0)))

    lai = above(np.where(leaf, lad * dy, 0.0), np.cumsum)
    top = np.max(np.where(leaf, y, -1), axis=1, keepdims=True)
    height = np.where(lai > 0.01, (top - y) * dy, 0.0)
    return tuple(value.ravel() for value in (height, lai, above(widths, np.maximum.accumulate)))


def _group_specs(geometry, config, initial_air, initial_soil, terrain, emissivity, s):
    """Build fixed host membership for each energy material. Regular voxel rows use C-flat XYZ
    IDs.
    Generated faces follow them as five rows per parent, with sunlit and shaded temperatures in
    K.
    """
    scene, b = geometry.scene, geometry.bindings
    if b is None:
        raise ValueError("VoxelEB requires PreparedVoxels with project material and canopy bindings")
    ids = np.asarray(scene.material_id)
    shape = ids.shape
    exposed = np.asarray(b.surface_mask, dtype=bool).ravel()
    site = config.get("scene") or {}
    controls = config.get("control") or {}
    fluid = config.get("fluid") or {}
    materials = {record["name"]: record for record in config.get("materials", ())}
    canopies = {record["name"]: record for record in config.get("canopies", ())}
    if any(len(values) != len(geometry.spectrum_names) for values in b[:-1]) or exposed.size != ids.size:
        raise ValueError("VoxelEB binding arrays must align with the scene and spectrum slots")
    if np.any(ids >= len(b.kinds)):
        raise ValueError("VoxelEB grid contains an unknown material slot")
    if scene.medium_extinction is not None and np.any(np.asarray(scene.medium_extinction) >= 0):
        raise NotImplementedError("prescribed fire and fog need the lower-level voxel_forward entry")
    if bool((controls.get("urbanAerodynamics") or {}).get("buildingHeight")):
        raise NotImplementedError("the automatic VoxelEB entry excludes the native urban-canyon air closure")
    if (controls.get("urbanAerodynamics") or {}).get("auto"):
        warnings.warn("urbanAerodynamics.auto is not implemented here: uniform wind is used, also for buildings", stacklevel=2)
    if site.get("terrain") and not (site.get("demFile") or site.get("dem")):
        raise ValueError("stream-engine terrain is enabled without an available DEM")
    depth = float(np.broadcast_to(scene.spacing, (3,))[1])
    columns = _column_profiles(scene, canopies, b.canopy_names)
    energy_type = [None] * len(b.kinds)
    temp = np.where(ids >= 0, initial_air, 0.0).astype(np.float32)
    faces = scene.face_states
    flat_ids = ids.ravel()
    state_cells = np.arange(ids.size, dtype=np.int32)
    state_temperature = temp.ravel()
    if faces is not None:
        parent = np.asarray(faces.cells, dtype=np.int32)
        if parent.ndim != 1 or any(np.shape(field) != (parent.size, 5) for field in faces[1:]):
            raise ValueError("VoxelEB building cells require five face states per parent")
        if (np.any((parent < 0) | (parent >= ids.size)) or np.unique(parent).size != parent.size
                or not np.broadcast_to(scene.opaque, shape).ravel()[parent].all()):
            raise ValueError("VoxelEB building face parents must be distinct opaque cell indices")
        active_faces = np.asarray(faces.active, dtype=bool).ravel()
        face_ids = np.asarray(faces.material_id, dtype=np.int32).ravel()
        if np.any(active_faces & ((face_ids < 0) | (face_ids >= len(b.kinds)))):
            raise ValueError("VoxelEB active building face has an unknown material slot")
        exposed = exposed.copy()
        exposed[parent] = False
        exposed = np.concatenate((exposed, active_faces))
        flat_ids = np.concatenate((flat_ids, np.where(active_faces, face_ids, -1)))
        state_cells = np.concatenate((state_cells, np.repeat(parent, 5)))
        state_temperature = np.concatenate((state_temperature, np.full(parent.size * 5, initial_air, dtype=np.float32)))
    groups, indices, profiles, seeds = [], [], [], []
    surface_cells = np.flatnonzero(exposed & (flat_ids >= 0)).astype(np.int32)
    ordered = surface_cells[np.argsort(flat_ids[surface_cells], kind="stable")]
    boundaries = np.searchsorted(flat_ids[ordered], np.arange(len(b.kinds) + 1))
    # 2026-12-09 方法选项（决定 #11）：control.photosynthesisModel（旧 vegetationTemperatureMethod 0/1 只作别名，
    # prepare_voxel_eb_project 已解析进 settings）
    veg_method = ue.option_code("photosynthesisModel", s["method.photosynthesisModel"])
    local_air_height = (0.5 * max(0.1, _value(fluid, "voxelSize", depth)) if fluid.get("localExchange") else 2.0)
    for slot in np.unique(flat_ids[flat_ids >= 0]):
        name = b.material_names[slot]
        if name and name not in materials:
            raise ValueError(f"unknown stream-engine energy material {name!r}")
        record = materials.get(name, {})
        params = record.get("params") or {}
        canopy = canopies.get(b.canopy_names[slot], {})
        kind, wood = _material_kind(b.kinds[slot], b.energy_models[slot], name, record, canopy)
        energy_type[slot] = kind
        selected = ordered[boundaries[slot]:boundaries[slot + 1]]
        if not selected.size:
            continue
        cell = state_cells[selected]
        iy = np.unravel_index(cell, shape)[1]
        height_m = np.maximum((iy - 0.5) * depth, 0.0)
        ground_height = np.maximum(iy * depth, 0.0)
        air_height = ground_height + local_air_height if kind == "soil" else height_m
        if kind == "soil":
            state_temperature[selected] = initial_soil
        elif terrain.air_enabled:
            local = initial_air - terrain.lapse_rate_per_m * (air_height - terrain.reference_height)
            state_temperature[selected] = local
        seed = jnp.asarray(state_temperature[selected])
        seeds.append(jnp.stack((seed, seed), axis=-1))

        co2 = terrain.co2_valley_excess * np.exp(-height_m / terrain.co2_scale_height)
        soil_moisture = None
        foliage_height = _value(canopy, "hc", 2.0)
        foliage_width = max(_value(canopy, "leafwidth", 0.1), 0.0001)
        foliage_lai = max(_value(canopy, "lai", 3.0), 0.001)
        aerodynamics = (tuple(value[cell] for value in columns) if kind in ("soil", "water")
                        else (max(foliage_height, 0.05), foliage_lai, foliage_width))
        surface = VoxelSurface(emissivity[slot])
        group = VoxelGroup(kind, surface, ground_mask=kind in ("soil", "water"))
        if kind == "vegetation":
            relative = voxel_relative_depth(jnp.asarray(height_m), foliage_height)
            surface = surface._replace(leaf=_leaf(params), rel_depth=relative)
            group = group._replace(surface=surface, leaf_method=veg_method)
        elif kind == "water":
            surface = surface._replace(surface_resistance=_value(params, "rss", 0.0),
                                       evaporation_coefficient=_value(params, "evaporationCoefficient", 1.0))
            group = group._replace(surface=surface,
                                   water_volumetric_heat_capacity=_value(params, "heatCapacity", s["param.water.volumetric_heat_capacity"]),
                                   water_mixing_depth=_value(params, "mixingDepth", s["param.water.mixing_depth"]))
        else:
            # 2026-12-09 方法选项（决定 #10）：control.soilHeatMethod（surface 推荐）；旧 control.soilTemperatureMethod、
            # 材质 params.method（0/1/2）只作别名
            method = 1 if wood else ue.option_code(
                "soilHeatMethod", soil_heat_method(controls, params, default=s["method.soilHeatMethod"]))
            # 旧 moisture 别名仅属于木质材料，与原生 fileio_json.cpp 的分支一致。
            reference_moisture = _soil_fraction(_value(params, "SMC", _value(params, "moisture", 0.0) if wood else 0.25))
            saturation = _value(params, "Satwater", 0.0 if wood else 0.45)
            if not 0.0 <= saturation <= 1.0:
                raise ValueError(f"stream-engine material {name!r} Satwater must be a volumetric fraction")
            if terrain.soil_enabled and kind == "soil":
                profile = terrain_profile(initial_air, 100000.0, air_height, variant="hs", profile=terrain,
                                          soil_saturation=saturation, ground_height=ground_height, settings=s)
                soil_moisture = profile.soil_moisture
            deep_c = _value(params, "Tsoil", 25.0)
            deep = deep_c + s["const.kelvin"] if kind == "soil" and -100.0 < deep_c < 100.0 else seed
            # 2026-12-09 方法选项（决定 #7）：soilBottomBoundary = fixedTemperature → 3 m 底 Dirichlet = 材质 Tsoil（°C，
            # > 150 按 K；无效 → 起始地表温度并警告，同 opt-hs）；zeroFlux 时 Tsoil 只作初始剖面的底温（原行为）
            if kind == "soil" and method == 2 and s["method.soilBottomBoundary"] == "fixedTemperature":
                deep = deep_soil_temperature(params.get("Tsoil"), s["const.kelvin"], seed,
                                             where=f"VoxelEB material {name!r}: ")
            # 2026-12-08 参数统一：土壤缺字段回退 rss 2000 → 200、rhos 1800 → 1100（cs×rhos = 1.298e6），镜像 fileio_json.cpp
            # 2026-12-08 公式统一（规范 §1.14、§1.16）：同 fileio_json.cpp / fluid_coupling.glsl：材质 rssMethod 缺省
            # "sellers"（rss = Sellers(θ, θs)，θs = Satwater 夹 [0.05, 1]），"constant" 用材质 rss；土壤 thermalMethod
            # 缺省 "johansen"（λ = Johansen k，cs 保持、rhos = C/cs）。2026-12-08 公式统一收尾：Johansen 在时间推进中按
            # 局部含水量求（VoxelGroup.johansen → voxel_history.prepare_history，同 localSoilThermal）；这里的参考含水量值
            # 只作初值 / 缺测回退。
            # 2026-12-09 方法选项（决定 #8、#9）：材质 params.soilResistanceMethod / soilThermalMethod（旧 rssMethod /
            # thermalMethod 只作别名），无效取值回退推荐值并警告
            where = f"material {name!r} params."
            constant_rss = _method("soilResistanceMethod", params.get("soilResistanceMethod"), params.get("rssMethod"),
                                   default=s["method.soilResistanceMethod"], where=where) == "constant"
            theta_s = float(np.clip(saturation, 0.05, 1.0))
            specific_heat = _value(params, "cs", _value(params, "specificHeat", 1700.0 if wood else 1180.0))
            density = _value(params, "rhos", _value(params, "density", 600.0 if wood else 1100.0))
            conductivity = _value(params, "lambdas", _value(params, "thermalConductivity", 0.15 if wood else 1.55))
            use_johansen = kind == "soil" and _method(
                "soilThermalMethod", params.get("soilThermalMethod"), params.get("thermalMethod"),
                default=s["method.soilThermalMethod"], where=where) == "johansen"
            if use_johansen:
                johansen = thermal_props(theta_s, reference_moisture, variant="ve", settings=s)
                conductivity = float(johansen.conductivity)
                density = float(johansen.volumetric_capacity) / max(specific_heat, 1.0)
            surface = surface._replace(surface_resistance=_value(params, "rss", 1.0e9 if wood else 200.0),
                                       soil_reference_moisture=reference_moisture,
                                       saturated_moisture=theta_s,
                                       sellers=bool(kind == "soil" and not constant_rss))
            group = group._replace(surface=surface, soil_method=method,
                                   full_history=not wood and method == 1 and controls.get("soilInertiaHistory") == "full",
                                   specific_heat=specific_heat, density=density, conductivity=conductivity,
                                   bottom_temperature=deep, saturated_moisture=saturation, johansen=use_johansen)
        scale = max(0.1, _value(params, "convectiveScale", 1.5 if name == "tree_branch_wood" else 1.2)) if wood else 1.0
        groups.append(group)
        indices.append(jnp.asarray(selected))
        profiles.append(_GroupProfile(*aerodynamics, wood, scale, soil_moisture, co2,
                                      np.maximum(height_m, 0.01), _cos_tilt(scene, b, selected, ids)))
    if not groups:
        raise ValueError("VoxelEB needs at least one exposed energy cell")
    temp = state_temperature[:ids.size].reshape(shape)
    interior_soil = (ids >= 0) & np.asarray([value == "soil" for value in energy_type])[np.maximum(ids, 0)]
    temp[interior_soil] = initial_soil
    slot = np.maximum(ids,0)
    face_id = scene.face_id
    if face_id is None:
        face_id = np.where((ids>=0) & np.asarray(b.ground)[slot],5,0).astype(np.int32)
    building = scene.building
    if building is None and "building" in energy_type:
        building = (ids>=0) & np.asarray([value=="building" for value in energy_type])[slot]
    if faces is not None:
        face_temp = jnp.asarray(state_temperature[ids.size:].reshape(np.shape(faces.material_id)))
        faces = faces._replace(temperature_sunlit=face_temp, temperature_shaded=face_temp)
    initialized_scene = scene._replace(temperature_sunlit=jnp.asarray(temp), temperature_shaded=jnp.asarray(temp),
                                       face_id=face_id, building=building, face_states=faces,
                                       diffuse_rotation_shift=_rotation_shift(controls, scene.diffuse_rotation_shift))
    return initialized_scene, tuple(groups), tuple(indices), tuple(profiles), tuple(energy_type), tuple(seeds)


def _fluid_domain(scene, energy_type, wood_slots, config, cap):
    """Map radiative voxels onto the fluid lattice. Each surface link points back to a flat physical
    radiative cell.
    """
    site, options = config.get("scene") or {}, config.get("fluid") or {}
    ids = np.asarray(scene.material_id)
    size = np.broadcast_to(np.asarray(scene.spacing, dtype=float), (3,))
    cell_size = max(0.1, _value(options, "voxelSize", float(size[0])))
    origin = np.asarray(scene.grid_origin, dtype=float).copy()
    origin[1] += size[1]
    extent = np.asarray((_value(site, "x", ids.shape[0] * size[0]),
                         _value(site, "height", (ids.shape[1] - 1) * size[1]),
                         _value(site, "y", ids.shape[2] * size[2])))
    extent[1] = max(extent[1], _value(options, "outputHeight", 2.0) + 0.5 * cell_size)
    shape = tuple(np.maximum(np.ceil(extent / cell_size).astype(int), 1))
    if cap is not None and int(np.prod(shape, dtype=object)) > cap:
        raise ValueError(f"stream-engine fluid grid {shape} exceeds max_fluid_cells={cap:,}")
    kind = np.zeros(shape, dtype=np.int32)
    lad = np.zeros(shape, dtype=np.float32)
    link = np.full(shape, -1, dtype=np.int32)
    top = np.full((shape[0], shape[2]), -1, dtype=np.int32)
    top_link = np.full_like(top, -1)
    opaque = np.broadcast_to(scene.opaque, ids.shape).ravel()
    src_lad = np.broadcast_to(scene.lad, ids.shape).ravel()
    flat_ids = ids.ravel()
    for flat in np.flatnonzero(flat_ids >= 0):
        src = np.asarray(np.unravel_index(flat, ids.shape))
        low = src * size - (0.0, size[1], 0.0)
        high = low + size
        first = np.maximum(np.floor(low / cell_size + 1.0e-7).astype(int), 0)
        last = np.minimum(np.ceil(high / cell_size - 1.0e-7).astype(int) - 1, np.asarray(shape) - 1)
        index = tuple(slice(a, b + 1) for a, b in zip(first, last))
        if np.any(last[[0, 2]] < first[[0, 2]]):
            continue
        if high[1] <= 0:
            bottom = (index[0], 0, index[2])
            target = link[bottom]
            target[target < 0] = flat
            continue
        if last[1] < first[1]:
            continue
        solid = bool(opaque[flat])
        slot = flat_ids[flat]
        occupied = kind[index]
        target_lad, target_link = lad[index], link[index]
        if solid:
            occupied[...] = 1
            target_lad[...] = 0.0
            target_link[...] = flat
            if energy_type[slot] == "building" and slot not in wood_slots:
                columns = (index[0], index[2])
                up = top[columns]
                newer = last[1] >= up
                surface = top_link[columns]
                surface[newer] = flat
                up[newer] = last[1]
        else:
            open_cells = occupied != 1
            occupied[open_cells] = 2
            target_lad[open_cells] = np.maximum(target_lad[open_cells], src_lad[flat])
            target_link[open_cells] = flat
    fill = np.arange(shape[1])[None, :, None] <= top[:, None, :]
    kind[fill], lad[fill] = 1, 0.0
    link[fill] = np.broadcast_to(top_link[:, None, :], shape)[fill]
    return prepare_voxel_fluid_domain(kind, spacing=cell_size, origin=origin, lad=lad, surface_index=link)


# 为每个气象步确定流体子步数和对应时间步长。
def _fluid_options(scene, energy_type, wood_slots, config, rows, limit, override, s):
    fluid = config.get("fluid") or {}
    if not fluid.get("enabled"):
        return None, None, (0,) * len(rows), (None,) * len(rows)
    p = s.section("param.fluid")
    dt = max(0.1, _value(fluid, "timeStep", p["time_step"]))
    physics = VoxelFluidPhysics(dt, max(0.0, _value(fluid, "buoyancy", p["buoyancy"])),
                               max(0.0, _value(fluid, "dragCoefficient", p["drag_coefficient"])),
                               max(0.0, _value(fluid, "thermalCoupling", p["thermal_coupling"])),
                               max(0.0, _value(fluid, "diffusivity", p["diffusivity"])),
                               max(0.0, _value(fluid, "smokeEmission", p["smoke_emission"])),
                               max(0.1, _value(fluid, "maxVelocity", p["max_velocity"])))
    domain = _fluid_domain(scene, energy_type, wood_slots, config, limit)
    if override is None:
        scale = float(fluid_velocity_scale(max(row.wind for row in rows), physics.max_velocity, settings=s))
        plan = tuple(fluid_substep_plan(row.dt, domain.kind.shape, row.wind, scale, scalar_time_step=dt, settings=s)
                     for row in rows)
        return domain, physics, tuple(step.substeps for step in plan), tuple(step.time_step for step in plan)
    if isinstance(override, (tuple, list)):
        steps = tuple(map(int, override))
    else:
        steps = (int(override),) * len(rows)
    if len(steps) != len(rows) or min(steps) < 0:
        raise ValueError("fluid_substeps needs a nonnegative count per weather node")
    return domain, physics, steps, tuple(row.dt / count if count else dt for row, count in zip(rows, steps, strict=True))


# 按共同尺度归一化直射与散射光谱。
def _solar_shapes(spectra, s):
    wavelengths = jnp.asarray(spectra.wavelength_nm)
    coefficients = incident_shortwave_coefficients(spectra.direct, spectra.diffuse, 0.5,
                                                  wavelength_nm=wavelengths, settings=s)
    scale = 0.5 * s["param.spectral.shortwave_coefficient_scale"]
    return wavelengths, coefficients.direct / scale, coefficients.diffuse / scale


def _sky_flux(row, light, s):
    """Return downwelling longwave irradiance in W/m² from the measurement or the configured blackbody
    sky.
    """
    if row.longwave_down is not None:
        return row.longwave_down
    # 2026-12-08 公式统一（规范 §1.11）：没有 Rli 时不报错也不用固定 250 K：用户 skyTemperature（RT）即 σT⁴，
    # 否则 Prata（有水汽压）/ Swinbank 晴空回退
    if "skyTemperature" in (light or {}):
        return s["const.stefan_boltzmann"] * _value(light, "skyTemperature", 0.0) ** 4
    vapor = getattr(row, "vapor_pressure", None)
    # 2026-12-09 方法选项（决定 #4）：回退公式按 method.longwaveFallback（prata 推荐 / brutsaert / swinbank；none → prata
    # 并警告，见 forcing.sky_longwave）
    return float(sky_longwave(jnp.nan, vapor_pressure=vapor, air_temperature=row.air_temperature, variant="ve",
                              settings=s))


# 将逐时气象和辐射输入封装为有序节点。
def _nodes(rows, profiles, groups, spectral_direct, spectral_diffuse, terrain, fluid_domain, fluid_steps,
           config, radiative_spacing, s):
    light = config.get("light") or {}
    local_exchange = bool((config.get("fluid") or {}).get("localExchange"))
    # Runtime cell centres are measured from the optical grid corner one
    # radiative cell below the host's weather datum.
    runtime_terrain = terrain._replace(reference_height=terrain.reference_height + radiative_spacing)
    result = []
    for row, time_step in zip(rows, fluid_steps, strict=True):
        air = air_state(row.air_temperature, row.pressure, row.vapor_pressure, variant="ve", settings=s)
        direct = row.shortwave_down * row.direct_fraction
        sky = _sky_flux(row, light, s)
        radiative = VoxelEBLight(row.sun_direction, direct * spectral_direct,
                                 (row.shortwave_down - direct) * spectral_diffuse, sky, row.air_temperature)
        forcing, aero = [], []
        for group, profile in zip(groups, profiles, strict=True):
            moisture = profile.soil_moisture
            if moisture is None:
                moisture = -1.0 if row.soil_moisture is None or group.material != "soil" else _soil_fraction(row.soil_moisture)
            forcing.append(VoxelForcing(row.air_temperature, row.vapor_pressure, air.pressure, air.density,
                                        row.co2_ppm + profile.co2_excess, s["param.aero.raa_fallback"], 0.0, moisture))
            local = local_exchange and group.material in ("soil", "vegetation")
            width = np.maximum(profile.leaf_width, 0.0001)
            aero.append(VoxelAeroInput(row.reference_height, row.wind, profile.height, profile.lai, width,
                                       VoxelAeroOptions(local_exchange=local,
                                                        vertical_spacing=radiative_spacing if fluid_domain is None else fluid_domain.spacing,
                                                        height_above_ground=profile.height_above_ground),
                                       branch=profile.branch, convective_scale=profile.convective_scale,
                                       thermal_class=1 if profile.branch else 0, cos_tilt=profile.cos_tilt))
        weather = None
        if fluid_domain is not None:
            angle = np.deg2rad(row.wind_direction)
            wind = jnp.asarray((row.wind * np.sin(angle), 0.0, row.wind * np.cos(angle)))
            weather = VoxelFluidWeather(wind, row.air_temperature, row.vapor_pressure, terrain if terrain.air_enabled else None)
        result.append(VoxelForwardNode(row.dt, tuple(forcing), radiative, tuple(aero), row.air_temperature, air.density,
                                       row.time, terrain_profile=runtime_terrain if terrain.air_enabled else None,
                                       fluid_weather=weather, fluid_time_step=time_step))
    return tuple(result)


# 组合波段、光学、光源、射线及传感器大气状态。
def _observation(config, project_path, assets_root, geometry, shapes, density_shapes, row, waves, custom,
                 tables, rays, samples_per_axis, sensor_atmosphere, s):
    sensor, site, control = (config.get(key) or {} for key in ("sensor", "scene", "control"))
    if rays is None:
        rays, _ = _camera(sensor, site, control, samples_per_axis)
    rho, tau, _, _ = _voxel_spectra(geometry, config, waves, custom, project_path.parent,
                                    assets_root, tables, s)
    optic = VoxelOptics(rho, tau) if geometry.material_fields is None else geometry.material_fields.optics(rho, tau, s)
    sky = config.get("light") or {}
    cutoff = s["param.voxel_rt.solar_cosine_min"]
    cosine = float(row.sun_direction[1])
    direct_horizontal = row.shortwave_down * row.direct_fraction
    diffuse_horizontal = row.shortwave_down - direct_horizontal
    if cosine <= cutoff:
        diffuse_horizontal += direct_horizontal
        direct_horizontal = 0.0
    beam = direct_horizontal / max(cosine, cutoff)
    # VNIR input shapes are densities per nm. VoxelRT's spectral radiance
    # convention is per micrometre. The shared MWIR spectrum already uses it.
    density_sun, density_sky = (jnp.interp(waves, shapes, v, left=0.0, right=0.0) * 1000
                                for v in density_shapes)
    fe = default_settings("fe")
    mwir = jnp.where(cosine > 0.0, mwir_solar_shape(waves, settings=fe), 0.0)
    thermal = waves > s["param.spectral.material_tir_start_nm"]
    density_sun = jnp.where(thermal, mwir, density_sun)
    density_sky = jnp.where(thermal, mwir * fe["param.facet_rt.mwir_sky_ratio"], density_sky)
    sky_temperature = (_sky_flux(row, sky, s) / s["const.stefan_boltzmann"])**0.25
    illumination = VoxelIllumination(row.sun_direction, beam * density_sun, diffuse_horizontal * density_sky,
                                     sky_temperature=sky_temperature)
    atmo = config.get("atmosphere") or {}
    if sensor_atmosphere is None and atmo.get("enabled"):
        path = atmo.get("lutFile") or "assets/atmosphere/simple_modtran_lut.bin"
        lut = load_atmosphere_lut(asset_path(path, project_path.parent, assets_root), model=atmo.get("model"),
                                  aerosol=atmo.get("aerosol"), settings=s)
        if lut is None:
            raise ValueError("the enabled stream-engine atmosphere LUT or model pair is unavailable")
        # 2026-12-15：水汽 / 能见度与其他入口同一范围（0–20 g cm⁻²、0.5–200 km，原先未限幅），见 atmosphere_state
        sensor_atmosphere = SensorAtmosphere(_value(sensor, "height", 3000.0), lut, *atmosphere_state(atmo, settings=s))
    return VoxelForwardObservation(waves, optic, illumination, rays, sensor_atmosphere)


def prepare_voxel_eb_project(path, *, geometry: PreparedVoxels | None = None, assets_root=None, weather_path=None,
                             step_seconds=None, solar_spectra=None, tables=None, image=None, rays=None,
                             samples_per_axis=1, sensor_atmosphere=None, fluid_substeps=None, ground_resolution=256,
                             max_voxel_cells=5_000_000, max_fluid_cells=5_000_000, settings=None) -> PreparedVoxelEBProject:
    """Read a stream-engine or StreamStudio eVoxelEB JSON and prepare the JAX inputs.

    Weather and incident spectra use the project's local or bundled assets.
    A ``PreparedVoxels`` override must retain the project bindings. A fluid
    subsection with ``enabled`` prepares an independently spaced LBM grid.
    The image is optional and uses the last selected weather node. The native
    urban-canyon air closure, ship special balances, and automatic fire/fog
    voxelization are outside this adapter. Thermals resolve from the selected
    weather window and soil initialization. Material thermal presets remain
    available to the independent RT project path.
    """
    path = Path(path).resolve()
    project_mode, config = _project_config(json.loads(path.read_text(encoding="utf-8-sig")))
    if project_mode != "eVoxelEB":
        raise ValueError("prepare_voxel_eb_project requires eVoxelEB mode")
    s = default_settings("ve") if settings is None else settings
    if s.engine != "ve":
        raise ValueError("a VoxelEB project needs settings for the ve engine")
    # 2026-12-09 方法选项（决定 #1–#7、#10–#13）：工程方法键（新键优先，旧键只作别名）→ 设置覆盖；prepared.settings
    # 带着它们，run 时同样生效
    s = with_methods(s, histream_project_methods(config, s, engine="VoxelEB"))
    if geometry is None:
        geometry = prepare_project_geometry(path, assets_root=assets_root, ground_resolution=ground_resolution,
                                             max_voxel_cells=max_voxel_cells, settings=s)
    if not isinstance(geometry, PreparedVoxels) or geometry.bindings is None:
        raise TypeError("VoxelEB project geometry needs a PreparedVoxels grid with its project bindings")
    rows = load_histream_weather(config, path, assets_root, weather_path=weather_path, step_seconds=step_seconds, settings=s)
    if not rows:
        raise ValueError("stream-engine VoxelEB needs weather nodes in the requested interval")
    spectra = load_histream_solar_spectra(path, assets_root, required=True) if solar_spectra is None else solar_spectra
    wavelengths, shortwave_direct, shortwave_diffuse = _solar_shapes(spectra, s)
    sensor, control, fluid, meteo = (config.get(key) or {} for key in ("sensor", "control", "fluid", "meteo"))
    waves, custom = _bands(sensor)
    fixed_wavelengths = jnp.concatenate((wavelengths, jnp.asarray((10500.0,))))
    rho, tau, _, _ = _voxel_spectra(geometry, config, fixed_wavelengths, custom,
                                    path.parent, assets_root, tables, s)
    shortwave = (VoxelOptics(rho[:, :-1], tau[:, :-1]) if geometry.material_fields is None
                 else geometry.material_fields.optics(rho[:, :-1], tau[:, :-1], s))
    optics = VoxelEBOptics(shortwave, rho[:, -1], tau[:, -1])
    emissivity = np.asarray(1.0 - rho[:, -1] - tau[:, -1])
    first = rows[0]
    air_celsius = first.air_temperature - s["const.kelvin"]
    initial_air = first.air_temperature if -100.0 < air_celsius < 100.0 else 298.15
    initial_soil = first.soil_temperature if first.soil_temperature is not None else _value(meteo, "Tsold", 300.0)
    terrain = _terrain_parameters(config, s)
    scene, groups, cells, profiles, kinds, temps = _group_specs(geometry, config, initial_air, initial_soil, terrain, emissivity, s)
    geometry = geometry._replace(scene=scene)
    flat_ids = np.asarray(scene.material_id).ravel()
    if scene.face_states is not None:
        flat_ids = np.concatenate((flat_ids, np.asarray(scene.face_states.material_id).ravel()))
    wood_slots = {flat_ids[int(c[0])] for c, profile in zip(cells, profiles, strict=True) if profile.branch}
    domain, physics, substeps, time_steps = _fluid_options(scene, kinds, wood_slots, config, rows, max_fluid_cells,
                                                           fluid_substeps, s)
    radiative_spacing = float(np.broadcast_to(scene.spacing, (3,))[1])
    nodes = _nodes(rows, profiles, groups, shortwave_direct, shortwave_diffuse, terrain,
                   domain, time_steps, config, radiative_spacing, s)
    initial = initial_voxel_state(temps, groups, settings=s)
    observation = None
    image_options = {}
    render = bool(sensor.get("image", False) or rays is not None) if image is None else image
    if render:
        raw_wave = jnp.asarray(spectra.wavelength_nm)
        density_shapes = tuple(jnp.asarray(x) / jnp.trapezoid(jnp.asarray(x), raw_wave)
                               for x in (spectra.direct, spectra.diffuse))
        observation = _observation(config, path, assets_root, geometry, raw_wave, density_shapes, rows[-1], waves,
                                   custom, tables, rays, samples_per_axis, sensor_atmosphere, s)
        image_options = dict(collision_orders=int(np.clip(_value(control, "voxelCollisionOrders", 2), 2, 5)),
                             periodic_axes=geometry.periodic_axes, include_sky=bool(control.get("skyboxEnabled")))
        # 2026-12-09 方法选项（决定 #5）：skyAngularModel = angular 的天空像元半球发射率用末节点气温（同 voxelrad_image.comp）
        image_options["sky_air_temperature"] = float(rows[-1].air_temperature)
        if rays is None and samples_per_axis > 1:
            image_options["sample_axis"] = -1
    options = dict(mode="engine", observation=observation, image_options=image_options,
                   scattering_orders=int(np.clip(_value(control, "shortwaveScatteringOrders", 1), 1, 3)),
                   spectral_packet_size=int(np.clip(_value(control, "spectralAccelerationWidth", 100), 1, 1000)),
                   max_steps=int(np.clip(_value(control, "radiationMaxSteps", 64), 1, 4096)),
                   stability=bool(s["method.stabilityCorrection"]),
                   local_exchange=bool(fluid.get("localExchange", False)))
    legacy_count = control.get("periodicNeighborCount", 8) if control.get("periodicBoundary") else 0
    traversals = int(np.clip(control.get("periodicTraversalCount", legacy_count), 0, 20))
    if traversals:
        direction = np.stack([np.abs(np.asarray(node.light.sun_direction)) for node in nodes])
        # A monotone ray crosses at most one cell plane per metre/spacing
        # along each axis. Budget to the top at the shallowest configured sun.
        horizontal = np.sum(direction[:, (0, 2)], axis=1) / np.maximum(direction[:, 1], .01)
        options["solar_periodic_traversals"] = traversals
        options["solar_max_steps"] = int(np.ceil((scene.material_id.shape[1] + 2) * (1. + np.max(horizontal)))) + 3
    return PreparedVoxelEBProject(geometry, groups, cells, optics, wavelengths, nodes, initial,
                                  observation, domain, physics, substeps, s, options)


def prepare_voxel_eb_transport(project: PreparedVoxelEBProject, *, fixed_extinction=False, budget_bytes=None,
                               diffuse_directions=None, direction_weights=None, max_steps=None):
    """Build an optional reusable plan for run_voxel_eb_project(..., transport=plan).

    Keep the project topology concrete, and pass the plan as an argument to
    jit. When overriding quadrature or steps, pass the same options to run.
    """
    from streamjax.radiation.voxel_transport import prepare_voxel_transport
    options = project.forward_options
    return prepare_voxel_transport(
        project.geometry.scene, project.optics, project.wavelength_nm, settings=project.settings,
        diffuse_directions=diffuse_directions, direction_weights=direction_weights,
        max_steps=options.get('max_steps') if max_steps is None else max_steps,
        solar_periodic_traversals=options.get('solar_periodic_traversals', 0),
        fixed_extinction=fixed_extinction, budget_bytes=budget_bytes)


def run_voxel_eb_project(project, *, prepare_options=None, **forward_options):
    """Run a JSON path or reusable prepared project through the VoxelEB JAX solver.

    For a path, ``prepare_options`` contains keyword arguments of
    :func:`prepare_voxel_eb_project`. Forward solver options can override
    stability, iteration mode, raster options or the fluid restart state.
    Results remain in memory and can be exported independently.
    """
    if isinstance(project, PreparedVoxelEBProject):
        if prepare_options:
            raise ValueError("prepare_options applies only to a stream-engine project path")
        prepared = project
    else:
        prepared = prepare_voxel_eb_project(project, **({} if prepare_options is None else prepare_options))
    options = {**prepared.forward_options, "fluid_domain": prepared.fluid_domain,
               "fluid_physics": prepared.fluid_physics, "fluid_substeps": prepared.fluid_substeps,
               "settings": prepared.settings}
    if "image_options" in forward_options:
        options["image_options"] = {**options["image_options"], **(forward_options.pop("image_options") or {})}
    options.update(forward_options)
    initial = options.pop("initial_state", prepared.initial_state)
    return voxel_forward(initial, prepared.groups, prepared.group_cells, prepared.geometry.scene, prepared.optics,
                         prepared.wavelength_nm, prepared.nodes, **options)
