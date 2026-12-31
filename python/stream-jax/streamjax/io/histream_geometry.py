"""Load world-space stream-engine geometry from project assets on the host."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np

from streamjax.core.method_options import soil_emissivity_model


class PreparedTriangles(NamedTuple):
    """World triangles and matching project spectrum and temperature names."""
    vertices: object
    spectrum_names: tuple[str, ...]
    thermal_names: tuple[str, ...] | None = None
    is_ground: object = False
    shading_normals: object = None
    texture_factor: object = 1.0
    hapke_strength: object = 0.0
    periodic_offsets: object = None
    spectrum_overrides: tuple[dict, ...] = ()


# 以中心、半尺寸和旋转描述体元化的基本体。
class Primitive(NamedTuple):
    center: np.ndarray
    half_size: np.ndarray
    rotation: np.ndarray
    ellipsoid: bool


# 记录 OBJ 实例的平移、旋转和缩放。
class VoxelOBJInstance(NamedTuple):
    origin: np.ndarray
    rotation: np.ndarray
    scale: float


# 绑定部件三角网格、材料、光学与能量属性。
class MeshPart(NamedTuple):
    triangles: np.ndarray
    normals: np.ndarray
    spectrum: str
    thermal: str
    kind: str
    canopy: str
    hapke: float = 0.0
    geometry_lad: bool = False
    specular: bool | None = None
    ground: bool = False
    material: str = ""
    primitives: tuple[Primitive, ...] = ()
    energy_model: str = ""
    local_triangles: np.ndarray | None = None
    voxel_instances: tuple[VoxelOBJInstance, ...] = ()
    # Native generated buildings use adjacent wall and roof slots. Only the
    # wall slot supplies boxes; each box is a pair of exclusive XYZ bounds.
    building_boxes: tuple[tuple[np.ndarray, np.ndarray], ...] | None = None


# 汇总世界网格部件、场景边界、地形和周期偏移。
@dataclass
class ProjectMesh:
    parts: tuple[MeshPart, ...]
    origin: np.ndarray
    extent: np.ndarray
    spacing: float
    terrain: np.ndarray | None
    periodic_offsets: np.ndarray | None


def asset_path(value, base, assets_root):
    """Resolve an absolute, project-relative or bundled stream-engine asset path."""
    target = Path(value)
    if target.is_absolute():
        return target
    local = base / target
    if local.exists() or assets_root is None:
        return local
    root = Path(assets_root)
    fallback = root / target
    if target.parts and target.parts[0] == "assets" and root.name == "assets" and not fallback.exists():
        return root.joinpath(*target.parts[1:])
    return fallback


def scene_box(scene):
    """Convert project offsets (X, Z, Y) and dimensions (x, height, y) to north/up/east coordinates in
    metres.
    """
    origin = np.array([scene.get(key) or 0.0 for key in ("offsetX", "offsetZ", "offsetY")], dtype=float)
    extent = np.array([scene.get(key, default) for key, default in (("x", 60), ("height", 15), ("y", 60))], dtype=float)
    spacing = float(scene.get("voxel") or 1.0)
    if (not np.isfinite(origin).all() or not np.isfinite(extent).all() or not np.isfinite(spacing)
            or np.any(extent[[0, 2]] <= 0.0) or extent[1] < 0.0 or spacing <= 0.0):
        raise ValueError("invalid stream-engine scene dimensions, origin or voxel spacing")
    return origin, extent, spacing


# 将轴选择转换为几何数组索引。
def _axis_index(token, size):
    index = int(token)
    index = index - 1 if index > 0 else size + index if index < 0 else -1
    if not 0 <= index < size:
        raise ValueError("OBJ face refers to an unavailable vertex or normal")
    return index


# 用边向量叉积求单位法线，退化三角形保留零向量。
def _normal(triangles):
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    magnitude = np.linalg.norm(cross, axis=-1)
    return cross / np.where(magnitude > 0.0, magnitude, 1.0)[:, None]


def read_obj(path):
    """Read grouped Wavefront triangles and optional per-corner shading normals."""
    points, normals = [], []
    faces, face_normals, groups = [], [], []
    group = ""
    continued = ""
    with Path(path).open(encoding="utf-8-sig", errors="replace") as source:
        for number, row in enumerate(source, 1):
            row = continued + row.partition("#")[0].strip()
            if row.endswith("\\"):
                continued = row[:-1] + " "
                continue
            continued = ""
            fields = row.split()
            if not fields:
                continue
            tag, *data = fields
            try:
                if tag in ("v", "vn"):
                    point = tuple(float(value) for value in data[:3])
                    if len(point) != 3 or not np.isfinite(point).all():
                        raise ValueError("expected a finite xyz coordinate")
                    (points if tag == "v" else normals).append(point)
                elif tag in ("g", "o"):
                    group = " ".join(data)
                elif tag == "f":
                    if len(data) < 3:
                        raise ValueError("expected at least three face corners")
                    corners = [token.split("/") for token in data]
                    vertices = [_axis_index(corner[0], len(points)) for corner in corners]
                    shading = [_axis_index(corner[2], len(normals)) if len(corner) > 2 and corner[2] else -1
                               for corner in corners]
                    for index in range(1, len(corners) - 1):
                        faces.append((vertices[0], vertices[index], vertices[index + 1]))
                        face_normals.append((shading[0], shading[index], shading[index + 1]))
                        groups.append(group)
            except (ValueError, IndexError) as error:
                raise ValueError(f"{path}:{number}: {error}") from error
    if not faces:
        raise ValueError(f"OBJ {path} has no polygon faces")
    triangles = np.asarray(points, dtype=np.float32)[np.asarray(faces)]
    geometric = _normal(triangles)
    indices = np.asarray(face_normals)
    shading = np.broadcast_to(geometric[:, None, :], triangles.shape).copy()
    valid = indices >= 0
    if np.any(valid):
        shading[valid] = np.asarray(normals)[indices[valid]]
    return triangles, shading, np.asarray(groups)


# 生成箱体的面片、逐顶点法线和空材质标记。
def _cube(dimensions):
    length, width, height = dimensions
    x, z = length * 0.5, width * 0.5
    points = np.array([(-x, 0, -z), (x, 0, -z), (x, 0, z), (-x, 0, z),
                       (-x, height, -z), (x, height, -z), (x, height, z), (-x, height, z)])
    indices = [(0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6),
               (0, 4, 5), (0, 5, 1), (1, 5, 6), (1, 6, 2),
               (2, 6, 7), (2, 7, 3), (3, 7, 4), (3, 4, 0)]
    triangles = points[np.asarray(indices)]
    return triangles, np.broadcast_to(_normal(triangles)[:, None, :], triangles.shape), np.repeat("", len(triangles))


# 将椭球离散为三角网格，并复制各面法线至顶点。
def _ellipsoid(dimensions, segments=24, rings=12):
    length, width, height = dimensions
    latitude = np.arange(1, rings) * (np.pi / rings)
    longitude = np.arange(segments) * (2 * np.pi / segments)
    theta, phi = np.meshgrid(latitude, longitude, indexing="ij")
    radial = np.sin(theta)
    belt = np.stack((0.5 * length * radial * np.cos(phi), 0.5 * height * (1 - np.cos(theta)),
                     0.5 * width * radial * np.sin(phi)), axis=-1).reshape(-1, 3)
    vertices = np.concatenate((belt, [[0.0, 0.0, 0.0], [0.0, height, 0.0]]))
    lower, upper = len(belt), len(belt) + 1
    faces = []
    for i in range(segments):
        following = (i + 1) % segments
        faces.append((lower, i, following))
        for level in range(rings - 2):
            a, b = level * segments + i, level * segments + following
            faces.extend(((a, b, a + segments), (b, b + segments, a + segments)))
        last = (rings - 2) * segments
        faces.append((upper, last + following, last + i))
    triangles = vertices[np.asarray(faces)]
    outward = np.sum(_normal(triangles) * (np.mean(triangles, axis=1) - [0.0, 0.5 * height, 0.0]), axis=-1) > 0
    triangles[~outward] = triangles[~outward][:, [0, 2, 1]]
    return triangles, np.broadcast_to(_normal(triangles)[:, None, :], triangles.shape), np.repeat("", len(triangles))


def _read_dem(path, band):
    """Read a 1-based raster band and subtract its lowest valid elevation. Missing pixels take the
    minimum height.
    """
    import rasterio

    with rasterio.open(path) as source:
        values = source.read(band, masked=True).astype(np.float32).filled(np.nan)
    valid = np.isfinite(values)
    if min(values.shape) < 2 or not np.any(valid):
        raise ValueError(f"DEM {path} needs a 2 × 2 or larger elevation grid with valid data")
    minimum = np.min(values[valid])
    return np.where(valid, values - minimum, 0.0)


def terrain_height(terrain, north, east, extent):
    """Bilinearly interpolate DEM height at local north/east positions in metres, clamping to the scene
    edges.
    """
    if terrain is None:
        return np.zeros(np.broadcast_shapes(np.shape(north), np.shape(east)))
    rows, columns = terrain.shape
    # The first raster row is the north edge, and the first column is the west edge.
    i = (1.0 - np.clip(north / extent[0], 0.0, 1.0)) * (rows - 1)
    j = np.clip(east / extent[2], 0.0, 1.0) * (columns - 1)
    i0, j0 = i.astype(int), j.astype(int)
    i1, j1 = np.minimum(i0 + 1, rows - 1), np.minimum(j0 + 1, columns - 1)
    di, dj = i - i0, j - j0
    return ((1 - di) * ((1 - dj) * terrain[i0, j0] + dj * terrain[i0, j1])
            + di * ((1 - dj) * terrain[i1, j0] + dj * terrain[i1, j1]))


# 解析实例放置参数，缺省时置于场景水平中心。
def _placements(item, extent, base, assets_root, *, voxel_obj=False, building=False):
    name = item.get("positionFile")
    if building and not name:
        return []
    distribution = item.get("distribution") or {}
    if name:
        data = asset_path(name, base, assets_root).read_text(encoding="utf-8-sig")
    else:
        data = distribution.get("points") if distribution.get("mode") == "manual" else ""
    explicit = []
    for line in (data or "").splitlines():
        if line.lstrip().startswith("//"):
            continue
        fields = line.partition("#")[0].replace(",", " ").split()
        if building and fields and not 3 <= len(fields) <= 5:
            raise ValueError(f"invalid building position row in {name}")
        if len(fields) < 3:
            continue
        try:
            point = tuple(float(value) for value in fields[:5])
        except ValueError:
            if building:
                raise ValueError(f"invalid building position row in {name}")
            continue
        point += (1.0, 0.0)[len(point) - 3:]
        if np.isfinite(point).all() and point[3] > 0.0:
            explicit.append(point)
        elif building:
            raise ValueError(f"invalid building position or scale in {name}")
    if explicit:
        return explicit
    if building:
        raise ValueError(f"empty building position file {name}")
    if not name and distribution.get("mode", "single") not in ("single", "manual"):
        raise ValueError(f"{item.get('name', 'object')} needs its generated stream-engine position file")
    if voxel_obj:
        return [(0.0, 0.0, 0.0, 1.0, 0.0)]
    return [(extent[0] * 0.5, extent[2] * 0.5, 0.0, 1.0, 0.0)]


# 将体元建筑定义拆成可加入场景的网格部件。
def _voxel_building(item, base, assets_root, terrain, extent, spacing):
    bindings = item.get("meshes") or (item,)
    if len(bindings) > 2:
        raise ValueError("generated building needs one binding or a wall/roof pair")
    dimensions = np.asarray(item.get("dimensions", ()), dtype=np.float32)
    sizes = np.ones(3, np.float32)
    sizes[:min(3, dimensions.size)] = dimensions[:3]
    counts = np.maximum(1, np.ceil(np.where(sizes > 0., sizes, 1.) / np.float32(spacing) - np.float32(1.e-6))).astype(int)
    # Project dimensions map to length, height, width. createTriCube_wall
    # emits five links per cell below the final layer; a roof mesh adds no cells.
    counts[1] -= 1
    domain = np.array([int(extent[0] / spacing), max(1, int(np.ceil(extent[1] / max(.01,spacing)))),
                       int(extent[2] / spacing)])
    boxes = []
    for x, z, y, _, _ in _placements(item, extent, base, assets_root, building=True):
        elevation = terrain_height(terrain, x, z, np.maximum(extent,1.))
        shift = (np.asarray([x, y + elevation, z], dtype=np.float32) / np.float32(spacing)).astype(int)
        lower = np.maximum(shift, 0)
        upper = np.minimum(shift + counts, domain)
        if np.all(upper > lower):
            boxes.append((lower, upper))
    parts = []
    empty = np.empty((0,3,3), dtype=np.float32)
    for i, binding in enumerate((bindings[0], bindings[-1])):
        parts.append(MeshPart(empty, empty, binding.get("spectralName") or item.get("spectralName") or "soil",
                              binding.get("thermalName") or item.get("thermalName") or "soil_temperature",
                              "Building", binding.get("canopyName") or item.get("canopyName") or "rigid_body",
                              material=binding.get("materialName") or item.get("materialName") or "soilset",
                              energy_model=binding.get("energyModel") or item.get("energyModel") or "",
                              building_boxes=tuple(boxes) if i == 0 else ()))
    return parts


def clip_polygon(vertices, minimum, maximum):
    """Clip xyz or xyz+attributes polygon vertices to an axis-aligned box."""
    polygon = vertices
    for axis in range(3):
        for bound, positive in ((minimum[axis], True), (maximum[axis], False)):
            if not len(polygon):
                return polygon
            inside = polygon[:, axis] >= bound if positive else polygon[:, axis] <= bound
            if np.all(inside):
                continue
            result = []
            for i, point in enumerate(polygon):
                previous = polygon[i - 1]
                if inside[i] != inside[i - 1]:
                    t = (bound - previous[axis]) / (point[axis] - previous[axis])
                    result.append(previous + t * (point - previous))
                if inside[i]:
                    result.append(point)
            polygon = np.asarray(result).reshape(-1, vertices.shape[-1])
    return polygon


# 按同一有效掩码筛选三角形及其法线。
def _clip_mesh(vertices, normals, minimum, maximum):
    below = vertices < minimum
    above = vertices > maximum
    inside = ~np.any(below | above, axis=(1, 2))
    outside = np.any(np.all(below, axis=1) | np.all(above, axis=1), axis=1)
    clipped_v, clipped_n = [vertices[inside]], [normals[inside]]
    for triangle, shading in zip(vertices[~inside & ~outside], normals[~inside & ~outside]):
        polygon = clip_polygon(np.concatenate((triangle, shading), axis=-1), minimum, maximum)
        for i in range(1, len(polygon) - 1):
            corners = polygon[np.array([0, i, i + 1])]
            clipped_v.append(corners[None, :, :3])
            clipped_n.append(corners[None, :, 3:])
    vertices = np.concatenate(clipped_v)
    normals = np.concatenate(clipped_n)
    valid = np.any(_normal(vertices) != 0.0, axis=-1)
    return vertices[valid], normals[valid]


# 生成地面三角形并将面法线扩展到各顶点。
def _ground(origin, extent, spacing, terrain, max_resolution):
    columns, rows = np.clip(np.ceil(extent[[0, 2]] / spacing).astype(int), 1, max_resolution)
    # appendProjectGround numbers cells by z row then x column. Preserve
    # those facet IDs when consuming a native CSR graph or process record.
    x, z = np.meshgrid(np.linspace(0, extent[0], columns + 1), np.linspace(0, extent[2], rows + 1))
    height = terrain_height(terrain, x, z, extent)
    points = np.stack((x, height - 0.01, z), axis=-1) + origin
    a, b, c, d = points[:-1, :-1], points[:-1, 1:], points[1:, 1:], points[1:, :-1]
    triangles = np.stack((np.stack((a, c, b), axis=-2), np.stack((a, d, c), axis=-2)), axis=-3).reshape(-1, 3, 3)
    triangles = triangles.astype(np.float32, copy=False)
    return triangles, np.broadcast_to(_normal(triangles)[:, None, :], triangles.shape)


# 区分显式关闭镜面反射和未提供配置。
def _specular(binding):
    if "specularEnabled" in binding:
        return bool(binding["specularEnabled"])
    specular = binding.get("specular")
    return bool(specular.get("enabled")) if specular is not None else None


# 按水平场景尺寸把周期瓦片编号转换为世界偏移。
def _offsets(control, extent):
    count = control.get("periodicTraversalCount")
    if count is None:
        count = control.get("periodicNeighborCount", 8) if control.get("periodicBoundary") else 0
    count = int(count)
    if count <= 0:
        return None
    tiles = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1),
             (-2, 0), (2, 0), (0, -2), (0, 2), (-2, -1), (-2, 1), (2, -1), (2, 1),
             (-1, -2), (1, -2), (-1, 2), (1, 2)]
    ring = next((size for size in (4, 8, 12, 20) if size >= count), len(tiles))
    return np.array([(x * extent[0], 0.0, z * extent[2]) for x, z in tiles[:ring]])


def load_project_mesh(config, base, assets_root=None, *, voxel=False, dem_band=1, ground_resolution=256):
    """Assemble instances, bindings, clipping, and DEM into a common scene."""
    scene = config.get("scene") or {}
    origin, extent, spacing = scene_box(scene)
    if ground_resolution < 1:
        raise ValueError("ground_resolution must be positive")
    terrain = None
    if scene.get("terrain") and scene.get("demFile"):
        terrain = _read_dem(asset_path(scene["demFile"], base, assets_root), dem_band)
    objects = (config.get("objects") or {}).get("items", [])
    meshes, parts = {}, []
    for item in objects:
        kind = item.get("type") or "Vegetation"
        if kind.lower() in ("fire", "fog") or item.get("medium") is not None:
            if voxel:
                raise ValueError("fire and fog projects require a prepared VoxelScene with medium fields")
            continue
        model = item.get("fileName")
        if voxel and not model and kind.lower() == "building":
            parts.extend(_voxel_building(item, base, assets_root, terrain, extent, spacing))
            continue
        ellipsoid = item.get("shape") == "ellipsoid"
        dims = None
        if model:
            path = asset_path(model, base, assets_root)
            if path.suffix.lower() != ".obj":
                raise ValueError(f"{path} requires explicit prepared geometry")
            if path not in meshes:
                meshes[path] = read_obj(path)
            triangles, normals, groups = meshes[path]
        else:
            dims = np.asarray(item.get("dimensions", (1.0, 1.0, 1.0)), dtype=float)
            if dims.shape != (3,) or not np.isfinite(dims).all() or np.any(dims <= 0.0):
                raise ValueError(f"invalid dimensions for {item.get('name', 'object')}")
            triangles, normals, groups = _ellipsoid(dims) if ellipsoid else _cube(dims)
        placements = _placements(item, extent, base, assets_root, voxel_obj=voxel and bool(model))
        bindings = item.get("meshes") or (item,)
        group_index = {str(binding.get("name", "")).casefold(): i for i, binding in reversed(tuple(enumerate(bindings)))}
        mapping = np.array([group_index.get(group.casefold(), 0) for group in groups])
        for index, binding in enumerate(bindings):
            faces, shading = triangles[mapping == index], normals[mapping == index]
            if not len(faces):
                continue
            placed_faces, placed_normals, primitives, voxel_instances = [], [], [], []
            for x, z, elevation, scale, angle in placements:
                c, s = np.cos(np.deg2rad(-angle)), np.sin(np.deg2rad(-angle))
                rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
                terrain_offset = terrain_height(terrain, x, z, extent)
                if voxel and model:
                    x, elevation, z = np.floor(np.array([x, elevation, z]) / spacing) * spacing
                    terrain_offset = np.floor(terrain_offset / spacing + 0.5) * spacing
                elevation += terrain_offset
                if voxel and model:
                    voxel_instances.append(VoxelOBJInstance(origin + (x, elevation, z), rotation, scale))
                vertices = scale * (faces @ rotation.T) + origin + (x, elevation, z)
                placed, oriented = _clip_mesh(vertices, shading @ rotation.T, origin, origin + extent)
                placed_faces.append(placed.astype(np.float32, copy=False))
                placed_normals.append(oriented.astype(np.float32, copy=False))
                if dims is not None:
                    half_size = 0.5 * scale * dims[[0, 2, 1]]
                    center = origin + (x, elevation + half_size[1], z)
                    primitives.append(Primitive(center, half_size, rotation, ellipsoid))
            part = MeshPart(np.concatenate(placed_faces), np.concatenate(placed_normals),
                            binding.get("spectralName") or item.get("spectralName") or "soil",
                            binding.get("thermalName") or item.get("thermalName") or "soil_temperature",
                            binding.get("type") or kind, binding.get("canopyName") or item.get("canopyName")
                            or ("canopy_default" if kind.lower() == "vegetation" else "rigid_body"),
                            geometry_lad=bool(model) and item.get("leafDensitySource") == "geometry",
                            specular=_specular(binding), material=binding.get("materialName") or item.get("materialName") or "",
                            primitives=tuple(primitives), energy_model=binding.get("energyModel") or item.get("energyModel") or "",
                            local_triangles=faces if voxel_instances else None, voxel_instances=tuple(voxel_instances))
            if len(part.triangles) or (voxel and (part.primitives or part.voxel_instances)):
                parts.append(part)

    background = scene.get("background") or {}
    # VoxelRT samples the heightfield on its own column centers.
    if voxel:
        ground = shading = np.empty((0, 3, 3))
    else:
        ground, shading = _ground(origin, extent, spacing, terrain, ground_resolution)
    angular = np.clip(float(background.get("angularEffectStrength", 0.5)), 0.0, 1.0)
    # 2026-12-09 方法选项（决定 #13）：scene.background.soilEmissivityModel（hapke 推荐 = 缺省，原缺省“关”）；旧键
    # heterogeneityEnabled（true = hapke、false = constant）/ backgroundHeterogeneity（Hapke / None）只作别名。
    # hapke 用隐藏强度 angularEffectStrength（缺省 0.5，opt-hs 定），constant → 0
    hapke = soil_emissivity_model(background, scene) == "hapke"
    parts.append(MeshPart(ground, shading, background.get("spectralName") or "soil",
                          background.get("thermalName") or "soil_temperature",
                          background.get("materialType") or "Soil", "rigid_body",
                          angular if hapke else 0.0,
                          specular=_specular(background), ground=True, material=background.get("materialName") or "soilset"))
    return ProjectMesh(tuple(parts), origin, extent, spacing, terrain, _offsets(config.get("control") or {}, extent))


def prepare_triangles(mesh, config, *, raytracing=False):
    """Flatten mesh parts into facet order, repeating their optical and thermal binding names once per
    triangle.
    """
    spectra = {record["name"]: record for record in config.get("spectra", ())}
    names, temperatures, overrides = [], [], []
    for i, part in enumerate(mesh.parts):
        name = part.spectrum
        if raytracing and part.specular is not None and name in spectra:
            record = spectra[name]
            specular = record.get("specular") or {}
            if bool(specular.get("enabled")) != part.specular:
                name = f"__jax_surface_{i}"
                while name in spectra:
                    name += "_"
                override = {**record, "name": name, "specular": {**specular, "enabled": part.specular}}
                spectra[name] = override
                overrides.append(override)
        names.extend([name] * len(part.triangles))
        temperatures.extend([part.thermal] * len(part.triangles))
    triangles = np.concatenate([part.triangles for part in mesh.parts])
    normals = np.concatenate([part.normals for part in mesh.parts])
    is_ground = np.concatenate([np.full(len(part.triangles), part.ground, dtype=bool) for part in mesh.parts])
    hapke = np.concatenate([np.full(len(part.triangles), part.hapke, dtype=np.float32) for part in mesh.parts])
    return PreparedTriangles(triangles, tuple(names), tuple(temperatures), is_ground, normals, 1.0, hapke,
                             mesh.periodic_offsets, tuple(overrides))
