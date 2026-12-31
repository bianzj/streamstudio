"""VoxelEB local-air coupling and fixed-schedule D3Q19 fluid updates."""
from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from streamjax.core.settings import resolve
from streamjax.flux.vapor import _tetens
from streamjax.forcing.terrain_profile import HiStreamTerrainParameters


class VoxelAirGrid(NamedTuple):
    """External or evolving x/y/z atmospheric fields, in K, hPa and m s-1."""
    temperature: object
    vapor_pressure: object
    velocity: object
    spacing: object = 1.0
    origin: object = 0.0
    kind: object = 0


class LocalAir(NamedTuple):
    """Collocated air temperature (K), vapour pressure (hPa) and wind speed (m/s)."""
    temperature: jax.Array
    vapor_pressure: jax.Array
    wind: jax.Array


class VoxelFluidDomain(NamedTuple):
    """Prepared fluid cells. Kind is 0 air, 1 solid, 2 foliage, 3 fire or 4 fog."""
    kind: object
    spacing: object = 1.0
    origin: object = 0.0
    lad: object = 0.0
    surface_index: object = -1
    fixed_temperature: object = 0.0


# 记录流场背景风、温度、水汽和地形条件。
class VoxelFluidWeather(NamedTuple):
    wind: object  # Cartesian velocity [x, y, z], m s-1
    temperature: object
    vapor_pressure: object
    terrain: HiStreamTerrainParameters | None = None


# 收集推进步长、浮力、阻力、扩散与限速等参数。
class VoxelFluidPhysics(NamedTuple):
    time_step: object = None
    buoyancy: object = None
    drag_coefficient: object = None
    thermal_coupling: object = None
    diffusivity: object = None
    smoke_emission: object = None
    max_velocity: object = None


class VoxelFluidState(NamedTuple):
    """Lattice populations [X,Y,Z,19] and density in lattice units. Velocity [X,Y,Z,3] is in m/s,
    temperature in K and vapour pressure in hPa.
    """
    population: jax.Array
    density: jax.Array
    velocity: jax.Array
    temperature: jax.Array
    vapor_pressure: jax.Array
    smoke: jax.Array
    velocity_scale: jax.Array


_C = (
    (0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1),
    (1, 1, 0), (-1, -1, 0), (1, -1, 0), (-1, 1, 0),
    (1, 0, 1), (-1, 0, -1), (1, 0, -1), (-1, 0, 1),
    (0, 1, 1), (0, -1, -1), (0, 1, -1), (0, -1, 1),
)
_OPPOSITE = (0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17)
_W = (1.0 / 3.0,) + (1.0 / 18.0,) * 6 + (1.0 / 36.0,) * 12
_CORNERS = tuple((x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1))


# 计算向量模长，零向量避开平方根在原点的奇异导数。
def _norm(vector):
    squared = jnp.sum(vector * vector, axis=-1)
    positive = squared > 0.0
    return jnp.where(positive, jnp.sqrt(jnp.where(positive, squared, 1.0)), squared)


# 只缩放超限向量，保持原有方向。
def _limit_speed(vector, limit):
    speed = _norm(vector)
    active = speed > limit
    return vector * jnp.where(active, limit / jnp.where(active, speed, 1.0), 1.0)[..., None]


# 用末轴的三维坐标批量采样网格。
def _gather(grid, coords):
    return grid[coords[..., 0], coords[..., 1], coords[..., 2]]


# 逐轴检查坐标是否在网格半开区间内。
def _valid_coords(coords, shape):
    return jnp.all((coords >= 0) & (coords < shape), axis=-1)


# 将网格间距扩展为三轴并应用最小间距。
def _spacing(value, s):
    return jnp.maximum(jnp.broadcast_to(jnp.asarray(value), (3,)), s["limit.fluid_spacing_min"])


# 用局地温度计算水汽压的饱和上限。
def _saturation(temperature, s):
    limit = s["param.terrain.saturation_celsius_limit"]
    celsius = jnp.clip(temperature - s["const.kelvin"], -limit, limit)
    return _tetens(celsius, s)


# 仅在地形空气订正启用时按高差修正背景气温。
def _background_temperature(temperature, height, terrain):
    if terrain is None:
        return jnp.broadcast_arrays(temperature, height)[0]
    shift = height - terrain.reference_height
    return temperature - jnp.where(terrain.air_enabled, terrain.lapse_rate_per_m * shift, 0.0)


# 地形订正后的水汽压限制在零与局地饱和值之间。
def _background_vapor(vapor, height, temperature, terrain, s):
    if terrain is None:
        return jnp.broadcast_arrays(vapor, height)[0]
    shift = height - terrain.reference_height
    scale = jnp.maximum(terrain.vapor_scale_height, s["param.terrain.shader_vapor_scale_min"])
    limit = s["param.terrain.vapor_exponent_limit"]
    value = vapor * jnp.exp(jnp.clip(-shift / scale, -limit, limit))
    return jnp.where(terrain.air_enabled, jnp.clip(value, 0.0, _saturation(temperature, s)), vapor)


# 将标量场广播至网格，速度场另保留三分量轴。
def _fields(grid):
    temperature, vapor, velocity, kind = map(jnp.asarray, (grid.temperature, grid.vapor_pressure, grid.velocity, grid.kind))
    if not velocity.ndim or velocity.shape[-1] != 3:
        raise ValueError("air-grid velocity must have a Cartesian vector on the last axis")
    shape = jnp.broadcast_shapes(temperature.shape, vapor.shape, velocity.shape[:-1], kind.shape)
    if len(shape) != 3 or not all(shape):
        raise ValueError("air-grid fields must broadcast to a nonempty x/y/z grid")
    return (jnp.broadcast_to(temperature, shape), jnp.broadcast_to(vapor, shape),
            jnp.broadcast_to(velocity, shape + (3,)), jnp.broadcast_to(kind, shape))


def sample_local_air(position, background_temperature, background_vapor, background_wind, *,
                     grid: VoxelAirGrid | None = None, terrain=None, height=None, sample_vapor=None,
                     settings=None) -> LocalAir:
    """Sample the centre cell, then applicable face neighbours, with weather fallbacks.

    Positions are world-space voxel centres. Height defaults to world y
    minus the fluid origin. Below-grid centres can be placed on the first
    fluid layer by the caller. Pressures in this interface are in hPa.
    By default, grid vapor is sampled only with the terrain air profile
    enabled. External grids may opt in with ``sample_vapor=True``.
    """
    s = resolve("ve", settings, ("ve",), "sample_local_air")
    position = jnp.asarray(position)
    if position.ndim == 0 or position.shape[-1] != 3:
        raise ValueError("local-air positions must have a Cartesian coordinate axis")
    origin = 0.0 if grid is None else jnp.broadcast_to(jnp.asarray(grid.origin), (3,))
    relative = position - origin
    height = relative[..., 1] if height is None else jnp.asarray(height)
    air_temperature = _background_temperature(background_temperature, height, terrain)
    if grid is None:
        vapor = _background_vapor(background_vapor, height, air_temperature, terrain, s)
        return LocalAir(*jnp.broadcast_arrays(air_temperature, vapor, background_wind))
    if sample_vapor is None:
        sample_vapor = False if terrain is None else terrain.air_enabled

    temperature, vapor, velocity, kind = _fields(grid)
    dims = jnp.asarray(kind.shape)
    cell = jnp.floor(relative / _spacing(grid.spacing, s)).astype(jnp.int32)
    finite_position = jnp.all(jnp.isfinite(position), axis=-1)
    inside = _valid_coords(cell, dims) & finite_position
    centre = jnp.clip(cell, 0, dims - 1)
    solid = _gather(kind, centre) == 1
    adjacent = cell[..., None, :] + jnp.asarray(_C[1:7])
    valid = _valid_coords(adjacent, dims) & finite_position[..., None]
    adjacent = jnp.clip(adjacent, 0, dims - 1)
    clear = valid & (_gather(kind, adjacent) != 1)

    # 邻居有效时取均值，否则保留回退值。
    def neighbour_value(field, fallback, nonnegative=False):
        values = _gather(field, adjacent)
        valid_values = clear & jnp.isfinite(values)
        if nonnegative:
            valid_values &= values >= 0.0
        count = jnp.sum(valid_values, axis=-1)
        total = jnp.sum(jnp.where(valid_values, values, 0.0), axis=-1)
        return jnp.where(count > 0, total / jnp.maximum(count, 1), fallback)

    center_temperature = _gather(temperature, centre)
    temperatures = jnp.where(jnp.isfinite(center_temperature), center_temperature, air_temperature)
    air_temperature = jnp.where(inside, jnp.where(solid, neighbour_value(temperature, air_temperature), temperatures),
                                air_temperature)
    finite_velocity = jnp.all(jnp.isfinite(velocity), axis=-1)
    speed = _norm(jnp.where(finite_velocity[..., None], velocity, 0.0))
    speed = jnp.where(finite_velocity, speed, jnp.nan)
    center_speed = _gather(speed, centre)
    wind = jnp.where(jnp.isfinite(center_speed), center_speed, background_wind)
    wind = jnp.where(inside, jnp.where(solid, neighbour_value(speed, background_wind), wind), background_wind)

    fallback = _background_vapor(background_vapor, height, air_temperature, terrain, s)
    center_vapor = _gather(vapor, centre)
    valid_vapor = inside & ~solid & jnp.isfinite(center_vapor) & (center_vapor >= 0.0)
    local = jnp.where(valid_vapor, center_vapor, neighbour_value(vapor, -1.0, nonnegative=True))
    vapor_pressure = jnp.where(jnp.asarray(sample_vapor) & (local >= 0.0),
                               jnp.minimum(local, _saturation(air_temperature, s)), fallback)
    return LocalAir(air_temperature, vapor_pressure, wind)


def fluid_air_grid(domain: VoxelFluidDomain, state: VoxelFluidState) -> VoxelAirGrid:
    """Expose the current physical velocity and scalar fields for sampling on this domain’s XYZ
    grid.
    """
    return VoxelAirGrid(state.temperature, state.vapor_pressure, state.velocity, domain.spacing, domain.origin, domain.kind)


# 逐字段用默认配置补齐未指定的流体参数。
def _physics(values, s):
    values = VoxelFluidPhysics() if values is None else values
    return VoxelFluidPhysics(*(s["param.fluid." + key] if value is None else value
                               for key, value in zip(values._fields, values, strict=True)))


def fluid_velocity_scale(maximum_wind, maximum_velocity=None, *, settings=None):
    """Choose one m/s-to-lattice scale for all nodes in a prepared run."""
    s = resolve("ve", settings, ("ve",), "fluid_velocity_scale")
    maximum_velocity = s["param.fluid.max_velocity"] if maximum_velocity is None else maximum_velocity
    wind_scale = maximum_wind / s["param.fluid.inlet_lattice_velocity_limit"]
    velocity_scale = jnp.maximum(maximum_velocity, s["limit.fluid_speed_min"]) / s["param.fluid.lattice_velocity_limit"]
    return jnp.maximum(1.0, jnp.maximum(wind_scale, velocity_scale))


class VoxelFluidSchedule(NamedTuple):
    """Static number of substeps and scalar integration time in seconds per substep."""
    substeps: int
    time_step: float


def fluid_substep_plan(interval, grid_shape, wind_speed, velocity_scale, *, scalar_time_step=None, settings=None):
    """Plan the native node duration and one-domain-crossing budget on the host.

    Supply the returned substeps as a static integer to the JAX solver.
    """
    s = resolve("ve", settings, ("ve",), "fluid_substep_plan")
    if len(grid_shape) != 3 or min(grid_shape) < 1:
        raise ValueError("fluid grid_shape must be three positive dimensions")
    dt = s["param.fluid.time_step"] if scalar_time_step is None else scalar_time_step
    interval = max(float(interval), s["limit.fluid_interval_min"])
    scalar_steps = max(1, math.ceil(interval / max(float(dt), s["limit.fluid_time_step_min"])))
    flow_steps = 1
    if wind_speed > s["limit.fluid_crossing_wind_min"]:
        speed = float(wind_speed) / max(float(velocity_scale), 1.0)
        crossing = max(grid_shape[0], grid_shape[2]) / max(speed, s["limit.fluid_lattice_speed_min"])
        flow_steps = min(s["control.fluid_crossing_substeps_cap"], math.ceil(crossing))
    substeps = max(scalar_steps, flow_steps)
    return VoxelFluidSchedule(substeps, interval / substeps)


# 整理单元类别及其配套物理场以供格点推进。
def _domain_arrays(domain):
    kind = jnp.asarray(domain.kind)
    if kind.ndim != 3 or not kind.size:
        raise ValueError("fluid domain kind needs a nonempty x/y/z grid")
    fields = tuple(jnp.broadcast_to(jnp.asarray(value), kind.shape)
                   for value in (domain.lad, domain.surface_index, domain.fixed_temperature))
    return kind, *fields


def prepare_voxel_fluid_domain(kind, *, spacing=1.0, origin=0.0, lad=0.0, surface_index=-1,
                               fixed_temperature=0.0, expose_surfaces=True) -> VoxelFluidDomain:
    """Expose linked solid temperatures to adjacent air cells, as in buffer.cpp."""
    domain = VoxelFluidDomain(kind, spacing, origin, lad, surface_index, fixed_temperature)
    kinds, _, links, _ = _domain_arrays(domain)
    if not expose_surfaces:
        return domain._replace(kind=kinds)
    links = links.astype(jnp.int32)
    dims = jnp.asarray(kinds.shape)
    coords = jnp.moveaxis(jnp.indices(kinds.shape), 0, -1)
    neighbours = coords[..., None, :] + jnp.asarray(_C[1:7])
    valid = _valid_coords(neighbours, dims)
    nearest = jnp.clip(neighbours, 0, dims - 1)
    candidates = _gather(links, nearest)
    valid &= (_gather(kinds, nearest) == 1) & (candidates >= 0)
    x, y, z = jnp.moveaxis(nearest, -1, 0)
    order = x + dims[0] * (z + dims[2] * y)
    winner = jnp.argmin(jnp.where(valid, order, kinds.size), axis=-1)
    linked = jnp.take_along_axis(candidates, winner[..., None], axis=-1)[..., 0]
    expose = (kinds == 0) & (links < 0) & jnp.any(valid, axis=-1)
    return domain._replace(kind=kinds, surface_index=jnp.where(expose, linked, links))


def voxel_fluid_domain_from_scene(scene, *, kind=None, medium_kind=4, surface_index=None,
                                  fixed_temperature=0.0, expose_surfaces=True) -> VoxelFluidDomain:
    """Prepare a fluid domain on the same grid as a radiative VoxelScene.

    Empty cells are air, opaque cells are solid and other occupied cells are
    foliage or participating media. Medium cells default to fog. Supply a
    kind grid for a different classification or a medium_kind grid for fire.
    """
    material_id = jnp.asarray(scene.material_id)
    if material_id.ndim != 3 or not material_id.size:
        raise ValueError("VoxelScene material_id must be a nonempty x/y/z grid")
    shape = material_id.shape
    occupied = material_id >= 0
    if kind is None:
        opaque = jnp.broadcast_to(jnp.asarray(scene.opaque, dtype=bool), shape)
        medium = False if scene.medium_extinction is None else jnp.asarray(scene.medium_extinction) >= 0.0
        occupied_kind = jnp.where(opaque, 1, jnp.where(medium, medium_kind, 2))
        kind = jnp.where(occupied, occupied_kind, 0)
    else:
        kind = jnp.broadcast_to(jnp.asarray(kind), shape)
    if surface_index is None:
        ordered = jnp.arange(material_id.size, dtype=jnp.int32).reshape(shape)
        surface_index = jnp.where(occupied, ordered, -1)
    return prepare_voxel_fluid_domain(
        kind, spacing=scene.spacing, origin=scene.grid_origin, lad=scene.lad,
        surface_index=surface_index, fixed_temperature=fixed_temperature, expose_surfaces=expose_surfaces,
    )


# 按离散方向权重和局地速度构造 D3Q19 平衡分布。
def _equilibrium(density, velocity, directions, weights):
    cu = jnp.einsum("...d,qd->...q", velocity, directions)
    uu = jnp.sum(velocity * velocity, axis=-1, keepdims=True)
    return weights * density[..., None] * (1.0 + 3.0 * cu + 4.5 * cu**2 - 1.5 * uu)


# 将环境温度和水汽压扩展到流体域。
def _ambient_weather(weather, kind, spacing, s):
    wind = jnp.asarray(weather.wind)
    if wind.shape != (3,):
        raise ValueError("fluid weather wind must be one Cartesian vector")
    height = (jnp.arange(kind.shape[1])[None, :, None] + 0.5) * spacing[1]
    temperature = _background_temperature(weather.temperature, height, weather.terrain)
    vapor = _background_vapor(weather.vapor_pressure, height, temperature, weather.terrain, s)
    return wind, jnp.broadcast_to(temperature, kind.shape), jnp.broadcast_to(vapor, kind.shape)


def initialize_voxel_fluid(domain: VoxelFluidDomain, weather: VoxelFluidWeather, *, velocity_scale=None,
                           physics=None, settings=None) -> VoxelFluidState:
    """Initialize uniform wind populations and the optional terrain scalar profile."""
    s = resolve("ve", settings, ("ve",), "initialize_voxel_fluid")
    p = _physics(physics, s)
    kind, _, _, _ = _domain_arrays(domain)
    wind, temperature, vapor = _ambient_weather(weather, kind, _spacing(domain.spacing, s), s)
    scale = fluid_velocity_scale(_norm(wind), p.max_velocity, settings=s) if velocity_scale is None else velocity_scale
    dtype = jnp.result_type(wind, temperature, vapor, 1.0)
    scale = jnp.maximum(jnp.asarray(scale, dtype=dtype), 1.0)
    maximum = s["param.fluid.lattice_velocity_limit"]
    inlet = _limit_speed(wind.astype(dtype) / scale, maximum)
    velocity = jnp.where((kind == 1)[..., None], 0.0, inlet)
    density = jnp.ones(kind.shape, dtype=dtype)
    population = _equilibrium(density, velocity, jnp.asarray(_C, dtype=dtype), jnp.asarray(_W, dtype=dtype))
    return VoxelFluidState(population, density, velocity * scale, temperature.astype(dtype), vapor.astype(dtype),
                           jnp.zeros_like(density), scale)


# 归一化水平法线，退化向量不做除零运算。
def _horizontal_normal(coords, dims, outside, dtype):
    low = coords < 0 if outside else coords == 0
    high = coords >= dims if outside else coords == dims - 1
    normal = (high.astype(dtype) - low.astype(dtype))[..., jnp.asarray((0, 2))]
    length = _norm(normal)
    return normal / jnp.where(length > 0.0, length, 1.0)[..., None]


def _pull(population, kind, coords, wind, inlet_velocity, c, weights, boundary_tol):
    """Stream one D3Q19 lattice step using bounce-back at solid cells and wind-dependent side
    boundaries.
    """
    dims = jnp.asarray(kind.shape)
    inlet_population = _equilibrium(jnp.ones((), population.dtype), inlet_velocity, c, weights)
    wind_horizontal = wind[jnp.asarray((0, 2))]

    # 按上游格点是否存在选择域内或外部边界值。
    def direction(values):
        index, opposite, offset = values
        source = coords - offset
        present = _valid_coords(source, dims)
        nearest = jnp.clip(source, 0, dims - 1)
        bounce = population[..., opposite]
        inside = jnp.where(_gather(kind, nearest) == 1, bounce, _gather(population[..., index], nearest))
        normal = _horizontal_normal(source, dims, outside=True, dtype=population.dtype)
        flow = jnp.sum(normal * wind_horizontal, axis=-1)
        side = jnp.where(flow < -boundary_tol, inlet_population[index],
                         jnp.where(flow > boundary_tol, population[..., index], bounce))
        exterior = jnp.where(source[..., 1] < 0, bounce,
                             jnp.where(source[..., 1] >= dims[1], population[..., index], side))
        return jnp.where(present, inside, exterior)

    directions = jnp.arange(len(_C))
    pulled = lax.map(direction, (directions, jnp.asarray(_OPPOSITE), jnp.asarray(_C)))
    return jnp.moveaxis(pulled, 0, -1)


def _sample_scalar(scalar, departure, kind, masked, s):
    """Trilinearly sample transported scalars at fractional cell coordinates, renormalizing
    eligible corner weights.
    """
    dims = jnp.asarray(kind.shape)
    departure = jnp.clip(departure, 0.0, dims - 1)
    lower = jnp.floor(departure).astype(jnp.int32)
    fraction = departure - lower
    corners = jnp.asarray(_CORNERS, dtype=jnp.int32)

    # 累计插值贡献和相应权重。
    def gather(i, accum):
        values, total = accum
        offset = corners[i]
        point = jnp.minimum(lower + offset, dims - 1)
        weight = jnp.prod(jnp.where(offset != 0, fraction, 1.0 - fraction), axis=-1)
        weight = jnp.where(masked & (_gather(kind, point) == 1), 0.0, weight)
        sample = _gather(scalar, point)
        values += weight[..., None] * jnp.where(weight[..., None] > 0.0, sample, 0.0)
        return values, total + weight

    value, weight = lax.fori_loop(0, len(_CORNERS), gather,
                                 (jnp.zeros_like(scalar), jnp.zeros_like(scalar[..., 0])))
    valid = weight > s["tol.fluid_interpolation_weight"]
    return jnp.where(valid[..., None], value / jnp.where(valid, weight, 1.0)[..., None], 0.0)


# 将平流结果向邻域均值扩散，无有效邻居则保持原值。
def _diffuse(scalar, advected, coords, kind, fraction):
    dims = jnp.asarray(kind.shape)
    offsets = jnp.asarray(_C[1:7])

    # 累计有效邻域的场值和计数。
    def gather(i, accum):
        values, count = accum
        point = coords + offsets[i]
        present = _valid_coords(point, dims)
        point = jnp.clip(point, 0, dims - 1)
        active = present & (_gather(kind, point) != 1)
        values += jnp.where(active[..., None], _gather(scalar, point), 0.0)
        return values, count + active

    sums, count = lax.fori_loop(0, 6, gather, (jnp.zeros_like(scalar), jnp.zeros_like(scalar[..., 0])))
    mean = sums / jnp.maximum(count, 1.0)[..., None]
    return jnp.where((count > 0.0)[..., None], advected + fraction * (mean - advected), advected)


def _surface_values(temperature, link, s):
    """Gather equal-weight sunlit/shaded temperatures in K by C-flat surface link, with a separate
    validity mask.
    """
    if temperature is None:
        return jnp.zeros_like(link, dtype=float), jnp.zeros_like(link, dtype=bool)
    values = jnp.asarray(temperature)
    if values.ndim == 0 or values.shape[-1] != 2 or not values.size:
        raise ValueError("linked surface temperatures require a final axis (sunlit, shaded)")
    values = jnp.mean(values, axis=-1).reshape(-1)
    present = (link >= 0) & (link < values.size)
    t = values[jnp.clip(link, 0, values.size - 1)]
    valid = (present & jnp.isfinite(t) & (t >= s["limit.fluid_temperature_min"])
             & (t <= s["limit.fluid_surface_temperature_max"]))
    return jnp.where(valid, t, 0.0), valid


def _fluid_step(state, kind, lad, fixed, coords, spacing, ambient, background_t, background_vapor,
                terrain, surface_t, surface_present, p, dt, s):
    """Advance lattice populations by one streaming/collision step. The physical dt (s) controls
    scalar advection,
    diffusion, surface heat exchange and emission during that step.
    """
    dtype = state.population.dtype
    c, weight = jnp.asarray(_C, dtype=dtype), jnp.asarray(_W, dtype=dtype)
    solid = kind == 1
    scale = jnp.maximum(state.velocity_scale, 1.0)
    speed_floor = s["limit.fluid_lattice_speed_min"]
    lattice_max = s["param.fluid.lattice_velocity_limit"]
    boundary_tol = s["tol.fluid_boundary_wind"]
    inlet_velocity = _limit_speed(ambient / scale, lattice_max)
    populations = _pull(state.population, kind, coords, ambient, inlet_velocity, c, weight, boundary_tol)
    density = jnp.sum(populations, axis=-1)
    valid = (jnp.isfinite(density) & (density >= s["limit.fluid_density_min"])
             & (density <= s["limit.fluid_density_max"]))
    density = jnp.where(valid, density, 1.0)
    reset = _equilibrium(jnp.ones((), dtype=dtype), inlet_velocity, c, weight)
    populations = jnp.where(valid[..., None], populations, reset)
    momentum = jnp.einsum("...q,qd->...d", populations, c)
    velocity = momentum / density[..., None]
    physical = _limit_speed(velocity, lattice_max) * scale

    air_enabled = False if terrain is None else terrain.air_enabled
    soil_enabled = False if terrain is None else terrain.soil_enabled
    previous = jnp.stack((state.temperature, state.smoke, state.vapor_pressure), axis=-1)
    departure = coords - physical * dt / spacing
    scalar = _sample_scalar(previous, departure, kind, jnp.asarray(air_enabled) | soil_enabled, s)
    sample_t = scalar[..., 0]
    valid_scalar = jnp.isfinite(sample_t) & (sample_t >= s["limit.fluid_temperature_min"])
    scalar = jnp.where(valid_scalar[..., None], scalar, previous)
    minimum = s["limit.fluid_spacing_min"]
    diffusion = jnp.clip(p.diffusivity * dt / jnp.maximum(jnp.min(spacing)**2, minimum),
                         0.0, s["param.fluid.diffusion_limit"])
    scalar = _diffuse(previous, scalar, coords, kind, diffusion)
    temperature, smoke, vapor = scalar[..., 0], scalar[..., 1], scalar[..., 2]
    exchange = -jnp.expm1(-jnp.maximum(p.thermal_coupling, 0.0) * dt / s["param.fluid.surface_exchange_seconds"])
    temperature += jnp.where(surface_present, exchange * (surface_t - temperature), 0.0)
    fire, fog = kind == 3, kind == 4
    temperature = jnp.where(fire, jnp.maximum(temperature, s["param.fluid.fire_temperature"]), temperature)
    temperature = jnp.where((fire | fog) & (fixed > 0.0) & jnp.isfinite(fixed), fixed, temperature)
    smoke = jnp.where(fire, smoke + jnp.maximum(p.smoke_emission, 0.0) * dt,
                      jnp.where(fog, jnp.maximum(smoke, s["param.fluid.fog_smoke_floor"]), smoke))

    normal = _horizontal_normal(coords, jnp.asarray(kind.shape), outside=False, dtype=dtype)
    horizontal = jnp.asarray((0, 2))
    boundary_flow = jnp.sum(normal * ambient[horizontal], axis=-1)
    inlet = boundary_flow < -boundary_tol
    outlet = boundary_flow > boundary_tol
    temperature = jnp.where(inlet, background_t, temperature)
    smoke = jnp.where(inlet, 0.0, jnp.clip(smoke, 0.0, 1.0))
    vapor = jnp.where(inlet, background_vapor, vapor)
    vapor = jnp.where(air_enabled, jnp.clip(vapor, 0.0, _saturation(temperature, s)), vapor)

    buoyancy = jnp.maximum(p.buoyancy, 0.0) * (temperature - background_t)
    acceleration = jnp.stack((jnp.zeros_like(buoyancy), buoyancy, jnp.zeros_like(buoyancy)), axis=-1)
    drag = jnp.where(kind == 2, jnp.maximum(p.drag_coefficient, 0.0) * jnp.maximum(lad, 0.0) * _norm(physical), 0.0)
    acceleration -= drag[..., None] * physical
    acceleration *= spacing / scale**2
    acceleration = _limit_speed(acceleration, s["param.fluid.acceleration_fraction"] * jnp.maximum(lattice_max, speed_floor))
    velocity = _limit_speed(velocity + 0.5 * acceleration, lattice_max)
    boundary_normal = jnp.stack((normal[..., 0], jnp.zeros_like(normal[..., 0]), normal[..., 1]), axis=-1)
    normal_speed = jnp.sum(velocity * boundary_normal, axis=-1)
    velocity -= jnp.where(outlet, 0.0, normal_speed)[..., None] * boundary_normal
    velocity = jnp.where(inlet[..., None], inlet_velocity, velocity)
    density = jnp.where(inlet | solid, 1.0, density)
    physical = _limit_speed(velocity * scale, jnp.maximum(p.max_velocity, s["limit.fluid_speed_min"]))
    velocity = physical / scale

    lattice_viscosity = jnp.maximum(p.diffusivity, 0.0) / jnp.maximum(scale * spacing[0], minimum)
    tau = jnp.clip(0.5 + 3.0 * lattice_viscosity, s["limit.fluid_tau_min"], s["limit.fluid_tau_max"])
    omega = 1.0 / tau
    force = density[..., None] * acceleration
    cu = jnp.einsum("...d,qd->...q", velocity, c)
    cf = jnp.einsum("...d,qd->...q", force, c)
    uf = jnp.sum(velocity * force, axis=-1, keepdims=True)
    forcing = weight * (1.0 - 0.5 * omega) * (3.0 * (cf - uf) + 9.0 * cu * cf)
    equilibrium = _equilibrium(density, velocity, c, weight)
    population = populations - omega * (populations - equilibrium) + forcing
    population = jnp.where(inlet[..., None], equilibrium, population)
    population = jnp.where(solid[..., None], weight, population)
    physical = jnp.where(solid[..., None], 0.0, physical)
    temperature = jnp.where(solid, jnp.where(surface_present, surface_t, state.temperature), temperature)
    vapor = jnp.where(solid, state.vapor_pressure, vapor)
    smoke = jnp.where(solid, state.smoke, smoke)
    return VoxelFluidState(population, density, physical, temperature, vapor, smoke, state.velocity_scale)


def advance_voxel_fluid(domain: VoxelFluidDomain, state: VoxelFluidState, weather: VoxelFluidWeather, *,
                        substeps=1, time_step=None, physics=None, surface_temperature=None,
                        settings=None) -> VoxelFluidState:
    """Advance a static number of D3Q19 BGK/Guo and scalar-transport steps.

    Domain surface_index entries address the C-flat x/y/z surface grid.
    Accepted energy temperatures have a final two-state axis. The unchanged
    velocity scale makes the returned populations a valid continuation state.
    """
    s = resolve("ve", settings, ("ve",), "advance_voxel_fluid")
    if substeps < 0:
        raise ValueError("fluid substeps must be nonnegative")
    p = _physics(physics, s)
    kind, lad, link, fixed = _domain_arrays(domain)
    if state.population.shape != kind.shape + (len(_C),):
        raise ValueError("fluid populations must match the domain with a final D3Q19 axis")
    dtype = state.population.dtype
    p = jax.tree.map(lambda value: jnp.asarray(value, dtype=dtype), p)
    spacing = _spacing(domain.spacing, s).astype(dtype)
    coords = jnp.moveaxis(jnp.indices(kind.shape), 0, -1)
    ambient, background_t, background_vapor = _ambient_weather(weather, kind, spacing, s)
    ambient, background_t, background_vapor = tuple(x.astype(dtype) for x in (ambient, background_t, background_vapor))
    step = p.time_step if time_step is None else time_step
    dt = jnp.maximum(jnp.asarray(step, dtype=dtype), s["limit.fluid_time_step_min"])
    surface_t, present = _surface_values(surface_temperature, link.astype(jnp.int32), s)
    surface_t = surface_t.astype(dtype)
    lad, fixed = lad.astype(dtype), fixed.astype(dtype)

    # 固定环境场与网格几何，推进一次流场状态。
    def update(_, current):
        return _fluid_step(current, kind, lad, fixed, coords, spacing, ambient, background_t, background_vapor,
                           weather.terrain, surface_t, present, p, dt, s)

    return lax.fori_loop(0, substeps, update, state)

