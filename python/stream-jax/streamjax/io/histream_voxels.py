"""Convert project mesh surfaces and DEM to a regular VoxelRT scene."""
from __future__ import annotations

from itertools import product
from typing import NamedTuple

import numpy as np

from streamjax.geometry.leaf_angle import voxel_leaf_metadata
from streamjax.io.histream_geometry import clip_polygon, terrain_height
from streamjax.io.histream_hex import HexMaterialMix, prepare_hex_scene
from streamjax.io.histream_voxel_obj import exterior_obj_cells, place_obj_voxels
from streamjax.radiation.voxel_rt import VoxelFaceStates, VoxelOptics, VoxelScene, VoxelSurfaceOptics


# 按材料保存投影系数、叶倾角参数、类别和表面描述。
class _MaterialFields(NamedTuple):
    g: np.ndarray
    lidf_a: np.ndarray
    lidf_b: np.ndarray
    kind: np.ndarray
    surface: VoxelSurfaceOptics

    # 把叶角分布与反射、透射和表面属性组合为体元光学输入。
    def optics(self, rho, tau, settings=None):
        leaves = voxel_leaf_metadata(self.lidf_a, self.lidf_b, self.g, structure_type=self.kind, settings=settings)
        return VoxelOptics(rho, tau, leaves.constant_g, leaves.lidf, leaves.lidf_valid, surface=self.surface)


class PreparedVoxelBindings(NamedTuple):
    """Material and canopy names are indexed by spectrum slot. The XYZ surface mask selects physical
    cells for energy balance.
    """

    kinds: tuple[str, ...]
    material_names: tuple[str, ...]
    canopy_names: tuple[str, ...]
    thermal_names: tuple[str, ...]
    energy_models: tuple[str, ...]
    ground: tuple[bool, ...]
    surface_mask: np.ndarray


class PreparedVoxels(NamedTuple):
    """A VoxelScene and the project spectrum in each material slot."""
    scene: VoxelScene
    spectrum_names: tuple[str, ...]
    optics: VoxelOptics | None = None
    material_fields: _MaterialFields | None = None
    periodic_axes: tuple[bool, bool, bool] = (False, False, False)
    bindings: PreparedVoxelBindings | None = None
    hex_mixes: HexMaterialMix | None = None


# 以首顶点为扇心累加叉积，取模长一半为面积。
def _polygon_area(polygon):
    if len(polygon) < 3:
        return 0.0
    return 0.5 * np.linalg.norm(np.sum(np.cross(polygon[1:-1] - polygon[0], polygon[2:] - polygon[0]), axis=0))


def _surface_cells(triangles, grid_origin, shape, spacing, solid):
    """Clip triangles into cubic cells. Return C-flat cell IDs, summed areas in m² and area-weighted
    unit normals.
    """
    geometrical_normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    magnitude = np.linalg.norm(geometrical_normal, axis=-1)
    normals = geometrical_normal / np.where(magnitude > 0.0, magnitude, 1.0)[:, None]
    triangles = (triangles - grid_origin) / spacing
    if solid:
        # Give a face on a grid plane to the cell behind its outward normal.
        triangles = triangles - normals[:, None, :] * 1.0e-7
    lower = np.floor(np.min(triangles, axis=1)).astype(int)
    upper = np.floor(np.max(triangles, axis=1)).astype(int)
    intersects = np.all((lower < shape) & (upper >= 0), axis=1) & (magnitude > 0.0)
    lower, upper = np.maximum(lower, 0), np.minimum(upper, np.array(shape) - 1)
    single = intersects & np.all(lower == upper, axis=1)
    cells = [np.ravel_multi_index(lower[single].T, shape)]
    areas = [0.5 * magnitude[single]]
    directions = [normals[single]]
    cells_crossed, areas_crossed, normals_crossed = [], [], []
    for i in np.flatnonzero(intersects & ~single):
        ranges = [range(lo, hi + 1) for lo, hi in zip(lower[i], upper[i])]
        for cell in product(*ranges):
            corner = np.asarray(cell)
            area = _polygon_area(clip_polygon(triangles[i], corner, corner + 1)) * spacing**2
            if area > 0.0:
                cells_crossed.append(cell)
                areas_crossed.append(area)
                normals_crossed.append(normals[i])
    if cells_crossed:
        cells.append(np.ravel_multi_index(np.asarray(cells_crossed).T, shape))
        areas.append(np.asarray(areas_crossed))
        directions.append(np.asarray(normals_crossed))
    cells, inverse = np.unique(np.concatenate(cells), return_inverse=True)
    area = np.concatenate(areas)
    normal_sum = np.zeros((len(cells), 3))
    np.add.at(normal_sum, inverse, area[:, None] * np.concatenate(directions))
    area = np.bincount(inverse, weights=area, minlength=len(cells))
    magnitude = np.linalg.norm(normal_sum, axis=-1)
    normals = np.where((magnitude > 0.0)[:, None], normal_sum / np.where(magnitude > 0.0, magnitude, 1.0)[:, None],
                       (0.0, 0.0, 0.0))
    return cells, area, normals


# 生成地面占据格、顶面与展平的法线数组。
def _ground_cells(mesh, shape):
    spacing = mesh.spacing
    left, front = np.arange(shape[0]) * spacing, np.arange(shape[2]) * spacing
    x = (left + np.minimum(left + spacing, mesh.extent[0])) / 2
    z = (front + np.minimum(front + spacing, mesh.extent[2])) / 2
    x, z = np.meshgrid(x, z, indexing="ij")
    surface = terrain_height(mesh.terrain, x, z, np.maximum(mesh.extent, 1.)).astype(np.float32)
    # Native ground links are horizontal top faces at floor(h/step)-1.
    # The prepared grid has one extra row under the native Y=0 plane.
    y = np.clip(np.floor(surface / np.float32(spacing)).astype(int), 0, shape[1] - 1)
    normal = np.broadcast_to((0., 1., 0.), x.shape + (3,))
    i, k = np.indices(y.shape)
    # Fill below terrain so lateral rays cannot enter ground between steep columns.
    inside = np.arange(shape[1])[None, :, None] <= y[:, None, :]
    cells = np.flatnonzero(inside)
    top = np.ravel_multi_index((i, y, k), shape).ravel()
    return cells, top, normal.reshape(-1, 3)


# 收集已放置 OBJ 的体元、面积、法线和外表面信息。
def _placed_obj_cells(part, grid_origin, shape, spacing, threshold, solid):
    triangles = part.local_triangles
    lower = np.floor(triangles.min(axis=(0, 1)) / spacing).astype(int)
    upper = np.floor(triangles.max(axis=(0, 1)) / spacing).astype(int)
    local_shape = upper - lower + 1
    # Native voxelizeObjSurface floors the triangle bounds, including planar
    # solids on integer faces, before applying its coverage threshold.
    cells, areas, normals = _surface_cells(triangles, spacing * lower, local_shape, spacing, False)
    keep = (areas / spacing**2 > 1.e-8) & (np.minimum(1., areas / spacing**2) + 1.e-6 >= threshold)
    if not np.any(keep):
        return np.empty(0, dtype=int), np.empty(0), np.empty((0, 3)), np.empty((0, 3), dtype=int)
    xyz = np.stack(np.unravel_index(cells[keep], local_shape), axis=-1) + lower
    cells, areas, normals = place_obj_voxels(xyz, areas[keep], normals[keep], part.voxel_instances,
                                            grid_origin, shape, spacing, solid)
    if part.kind.lower() in ("soil", "water"):
        normals = np.where(normals[:, 1:2] < 0, -normals, normals)
    exterior = (np.empty((0, 3), dtype=int) if solid else
                exterior_obj_cells(xyz, part.voxel_instances, grid_origin, shape, spacing))
    return cells, areas, normals, exterior


# 合并各基本体新增的单元及方向数据。
def _primitive_cells(primitives, grid_origin, shape, spacing):
    additions, directions = [], []
    for center, half_size, rotation, ellipsoid in primitives:
        bounds = np.abs(rotation) @ half_size
        lower = np.maximum(np.floor((center - bounds - grid_origin) / spacing).astype(int), 0)
        upper = np.minimum(np.floor((center + bounds - grid_origin) / spacing).astype(int), np.asarray(shape) - 1)
        if np.any(lower > upper):
            continue
        cells = np.stack(np.meshgrid(*(np.arange(lo, hi + 1) for lo, hi in zip(lower, upper)), indexing="ij"), axis=-1)
        cells = cells.reshape(-1, 3)
        local = (grid_origin + (cells + 0.5) * spacing - center) @ rotation
        unit = local / half_size
        if ellipsoid:
            keep = np.sum(unit**2, axis=-1) <= 1.0
            normal = unit[keep] / half_size
        else:
            keep = np.all(np.abs(unit) <= 1.0, axis=-1)
            values = unit[keep]
            face = np.argmax(np.abs(values), axis=-1)
            normal = np.zeros_like(values)
            normal[np.arange(len(face)), face] = np.where(values[np.arange(len(face)), face] < 0, -1.0, 1.0)
        magnitude = np.linalg.norm(normal, axis=-1, keepdims=True)
        normal = np.where(magnitude > 0.0, normal / np.where(magnitude > 0.0, magnitude, 1.0), (0, 1, 0))
        additions.append(np.ravel_multi_index(cells[keep].T, shape))
        directions.append(normal @ rotation.T)
    if not additions:
        return np.empty(0, dtype=int), np.empty((0, 3))
    return np.concatenate(additions), np.concatenate(directions)


# 缺少指定温度时保留调用方给定的回退值。
def _temperature(record, key, fallback):
    value = record.get(key)
    return fallback if value is None else float(value)


def _energy_surface(ids, opaque, shape, ground_top, ground_slot):
    """Mark exposed physical cells for energy groups, including the top terrain cell in each column.
    """
    solids = opaque.reshape(shape)
    outside = np.zeros(shape, dtype=bool)
    for axis in range(3):
        lower, upper = [slice(None)] * 3, [slice(None)] * 3
        lower[axis], upper[axis] = slice(None, -1), slice(1, None)
        outside[tuple(lower)] |= ~solids[tuple(upper)]
        outside[tuple(upper)] |= ~solids[tuple(lower)]
        lower[axis], upper[axis] = 0, -1
        outside[tuple(lower)] = True
        outside[tuple(upper)] = True
    visible = (ids >= 0) & (~opaque | outside.ravel()) & (ids != ground_slot)
    visible[ground_top] |= ids[ground_top] == ground_slot
    return visible.reshape(shape)


def prepare_voxels(mesh, config, *, max_cells, settings):
    """Rasterize world triangles by clipped area and fill the DEM ground columns."""
    spacing = mesh.spacing
    grid_origin = mesh.origin - np.array((0.0, spacing, 0.0))
    terrain_height_max = 0.0 if mesh.terrain is None else float(np.max(mesh.terrain))
    extent = mesh.extent.copy()
    extent[1] = max(extent[1], terrain_height_max) + spacing
    # Flat background emits every partially covered cell. DEM construction
    # truncates both horizontal counts, with at least one column and row.
    counts = np.ceil(extent / spacing).astype(int)
    if mesh.terrain is not None:
        counts[[0, 2]] = np.floor(extent[[0, 2]] / spacing).astype(int)
    shape = tuple(np.maximum(counts, 1))
    count = int(np.prod(shape, dtype=object))
    if max_cells is not None and count > max_cells:
        raise ValueError(f"project needs {count:,} VoxelRT cells at spacing {spacing:g} m, exceeding max_voxel_cells={max_cells:,}")

    canopy = {item["name"]: item for item in config.get("canopies", ())}
    thermal = {item["name"]: item for item in config.get("thermals", ())}
    materials = {item["name"]: item for item in config.get("materials", ())}
    ids = np.full(count, -1, dtype=np.int32)
    area = np.zeros(count, dtype=np.float32)
    opaque = np.zeros(count, dtype=bool)
    normals = np.broadcast_to(np.array([0, 1, 0], dtype=np.float32), (count, 3)).copy()
    lad, sun, shade, lai, hotspot = (np.zeros(count, dtype=np.float32) for _ in range(5))
    g, lidf_a, lidf_b, kinds, angular, water_model, index, variance, diffuse = ([] for _ in range(9))
    ground = mesh.parts[-1]
    solid_ground, ground_top, ground_normal = _ground_cells(mesh, shape)
    area_threshold = np.clip(float((config.get("scene") or {}).get("voxelFillThreshold", 0.05)), 0.0, 1.0)
    defaults = settings.section("param.voxel_rt")
    midpoint_slots = []
    generated_cells, exterior_leaves = [], []
    wall_slots = np.array([bool(part.building_boxes) for part in mesh.parts])
    slot_temperatures = []
    use_hex = bool((config.get("control") or {}).get("heterogeneousVoxel"))
    hex_parts, hex_categories = [], {}
    for material_id, part in enumerate(mesh.parts):
        structure = canopy.get(part.canopy, {})
        material = materials.get(part.material, {})
        energy_model = (part.energy_model or material.get("energyModel") or "").casefold()
        wood = energy_model == "wood" or part.material in ("tree_branch_wood", "tree_trunk_wood")
        defined_solid = (material.get("type") or "").casefold() in ("building", "human", "vehicle", "ship")
        foliage = (not wood and not defined_solid and part.kind.lower() == "vegetation"
                   and structure.get("structureType", "canopy") == "canopy")
        midpoint_slots.append(foliage and not part.primitives and not part.ground)
        g.append(float(structure.get("G", 0.5)))
        lidf_a.append(float(structure.get("LIDFa", -0.35)))
        lidf_b.append(float(structure.get("LIDFb", -0.15)))
        kinds.append(0 if foliage else 1)
        angular.append(part.hapke)
        params = material.get("params") or {}
        water = part.kind.lower() == "water"
        brdf = params.get("brdfModel", 1)
        water_model.append((1 if brdf in (0, "0", "Lambert", "lambert") else 2) if water else 0)
        index.append(float(params.get("refractiveIndex", defaults["water_refractive_index"])))
        input_variance = float(params.get("slopeVariance", 0.0))
        variance.append(input_variance if input_variance > 0 else defaults["water_slope_variance"])
        diffuse.append(float(params.get("diffuseFraction", defaults["water_diffuse_fraction"])))
        temperature = thermal.get(part.thermal, {})
        sunlit = _temperature(temperature, "sunlitTemperature", 305.0)
        shaded = _temperature(temperature, "shadedTemperature", 295.0)
        slot_temperatures.append((sunlit, shaded))
        if part.ground:
            if generated_cells and mesh.terrain is not None:
                # Only the native DEM top is an occupied link. Keep generated
                # face rows below an intersecting slope when filling ray blockers.
                occupied_wall = (ids[solid_ground] >= 0) & wall_slots[np.maximum(ids[solid_ground], 0)]
                solid_ground = solid_ground[~occupied_wall | np.isin(solid_ground, ground_top)]
            ids[solid_ground], opaque[solid_ground] = material_id, True
            sun[solid_ground], shade[solid_ground] = sunlit, shaded
            normals[solid_ground] = (0.0, 1.0, 0.0)
            normals[ground_top] = ground_normal
            lad[solid_ground], lai[solid_ground], hotspot[solid_ground] = 0.0, 0.0, 0.0
            continue
        if part.building_boxes is not None:
            for lower, upper in part.building_boxes:
                # Array Y=0 is reserved for ground at native height index -1.
                axes = [np.arange(lo, hi) for lo, hi in zip(lower, upper, strict=True)]
                axes[1] += 1
                xyz = np.meshgrid(*axes, indexing="ij", sparse=True)
                cells = np.ravel_multi_index(xyz, shape).ravel()
                cells = cells[ids[cells] < 0]
                ids[cells], opaque[cells], area[cells] = material_id, True, spacing**2
                sun[cells], shade[cells] = sunlit, shaded
                generated_cells.append(cells)
            continue
        solid = not foliage
        if part.voxel_instances:
            cells, covered_area, face_normal, exterior = _placed_obj_cells(part, grid_origin, shape, spacing,
                                                                         area_threshold, solid)
            if exterior.size:
                exterior_leaves.append(exterior)
        else:
            cells, covered_area, face_normal = _surface_cells(part.triangles, grid_origin, shape, spacing, solid)
            eligible = np.minimum(1.0, covered_area / spacing**2) + 1.e-6 >= area_threshold
            cells, covered_area, face_normal = cells[eligible], covered_area[eligible], face_normal[eligible]
        if use_hex and midpoint_slots[-1]:
            category = hex_categories.setdefault((part.kind.lower(), part.spectrum, part.thermal), material_id)
            hex_parts.append((category, part.triangles, cells))
        if part.primitives:
            interior, interior_normal = _primitive_cells(part.primitives, grid_origin, shape, spacing)
            combined = np.concatenate((cells, interior))
            cells, first = np.unique(combined, return_index=True)
            covered_area = np.concatenate((covered_area, np.full(len(interior), spacing**2)))[first]
            face_normal = np.concatenate((face_normal, interior_normal))[first]
        if part.voxel_instances:
            # Native OBJ write order defines material ownership. A later OBJ
            # with geometrical LAD contributes area to an already occupied cell.
            replace = ids[cells] < 0
            if part.geometry_lad:
                lad[cells[~replace]] += covered_area[~replace] / spacing**3
        else:
            replace = ((ids[cells] < 0) | (~opaque[cells] & solid)
                       | ((opaque[cells] == solid) & (covered_area > area[cells])))
            replace &= (ids[cells] < 0) | ~wall_slots[np.maximum(ids[cells], 0)]
        cells = cells[replace]
        chosen_area = covered_area[replace]
        ids[cells], area[cells], opaque[cells] = material_id, chosen_area, solid
        normals[cells] = face_normal[replace]
        sun[cells], shade[cells] = sunlit, shaded
        lad[cells] = (chosen_area / spacing**3 if part.geometry_lad else max(0.0, float(structure.get("density", 1.0)))) if foliage else 0.0
        lai[cells] = float(structure.get("lai", 3.0)) if foliage else 0.0
        hotspot[cells] = float(structure.get("hspot", 0.2)) if foliage else 0.0

    midplanes = ((ids >= 0) & np.asarray(midpoint_slots)[np.maximum(ids, 0)]).reshape(shape)
    parts = list(mesh.parts)
    hex_medium, mixes = None, None
    if hex_parts and midplanes.any():
        hex_medium, mix_id, mixes = prepare_hex_scene(hex_parts, midplanes, grid_origin, spacing)
        midplanes = midplanes & (hex_medium.density <= 0.)
        occupied_hex = hex_medium.density.ravel() > 0.
        lad[occupied_hex] = hex_medium.density.ravel()[occupied_hex]
        if mixes is not None:
            base_slots = len(parts)
            temperature_fields = (("sunlitTemperature", 305.), ("shadedTemperature", 295.))
            for number, ((primary, secondary), count) in enumerate(zip(mixes.slots, mixes.primary_count, strict=True)):
                prototype, other = mesh.parts[primary], mesh.parts[secondary]
                parts.append(prototype)
                for field in (g, lidf_a, lidf_b, kinds, angular, water_model, index, variance, diffuse):
                    field.append(field[primary])
                mask = mix_id.ravel() == number
                ids[mask] = base_slots + number
                weight = count / 1024.
                for target, (key, default) in zip((sun, shade), temperature_fields, strict=True):
                    first = _temperature(thermal.get(prototype.thermal, {}), key, default)
                    second = _temperature(thermal.get(other.thermal, {}), key, default)
                    target[mask] = weight * first + (1. - weight) * second
    face_states = building_mask = None
    if generated_cells:
        cells = np.unique(np.concatenate(generated_cells))
        # Other geometry (especially DEM ground) can own the final occupied cell.
        cells = cells[np.isin(ids[cells], np.flatnonzero(wall_slots))]
        if cells.size:
            slots = np.broadcast_to(ids[cells, None], (cells.size, 5)).copy()
            slots[:, -1] += 1
            temperatures = np.asarray(slot_temperatures, dtype=np.float32)[slots]
            face_states = VoxelFaceStates(cells.astype(np.int32), slots, np.ones(slots.shape, dtype=bool),
                                         temperatures[..., 0], temperatures[..., 1])
            building_mask = np.zeros(shape, dtype=bool)
            building_mask.ravel()[cells] = True
    scene = VoxelScene(ids.reshape(shape), grid_origin, spacing, lad.reshape(shape), opaque.reshape(shape),
                       sun.reshape(shape), shade.reshape(shape), normals.reshape(shape + (3,)),
                       hotspot_size=hotspot.reshape(shape), canopy_lai=lai.reshape(shape),
                       voxel_index_origin=np.array([0, -1, 0], dtype=np.int32),
                       leaf_midplanes=midplanes if midplanes.any() else None, hex_medium=hex_medium,
                       face_states=face_states, building=building_mask,
                       exterior_leaf_cells=np.unique(np.concatenate(exterior_leaves), axis=0) if exterior_leaves else None)
    surface = VoxelSurfaceOptics(np.asarray(angular), np.asarray(water_model), np.asarray(index), np.asarray(variance), np.asarray(diffuse))
    fields = _MaterialFields(np.asarray(g), np.asarray(lidf_a), np.asarray(lidf_b), np.asarray(kinds), surface)
    periodic = mesh.periodic_offsets is not None
    bindings = PreparedVoxelBindings(
        tuple(part.kind for part in parts), tuple(part.material for part in parts),
        tuple(part.canopy for part in parts), tuple(part.thermal for part in parts),
        tuple(part.energy_model for part in parts), tuple(part.ground for part in parts),
        _energy_surface(ids, opaque, shape, ground_top, len(mesh.parts) - 1),
    )
    return PreparedVoxels(scene, tuple(part.spectrum for part in parts), material_fields=fields,
                          periodic_axes=(periodic, False, periodic), bindings=bindings, hex_mixes=mixes)
