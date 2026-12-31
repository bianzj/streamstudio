"""End-to-end VoxelEB radiation/energy evolution on a prepared grid."""
from __future__ import annotations

from math import prod
from operator import index
from typing import NamedTuple

import jax
import jax.numpy as jnp

from streamjax.aero.voxel import VoxelAeroOptions
from streamjax.core.settings import resolve
from streamjax.radiation.net import _blackbody_exitance_ve
from streamjax.forcing.terrain_profile import HiStreamTerrainParameters
from streamjax.forcing.voxel_fluid import (
    VoxelAirGrid,
    VoxelFluidDomain,
    VoxelFluidPhysics,
    VoxelFluidState,
    VoxelFluidWeather,
    advance_voxel_fluid,
    fluid_air_grid,
    fluid_velocity_scale,
    initialize_voxel_fluid,
    sample_local_air,
)
from streamjax.geometry.camera import RayBundle
from streamjax.obs.rt_image import SensorAtmosphere
from streamjax.radiation.voxel_eb import (
    VoxelEBLight, VoxelEBOptics, VoxelEBShortwave, _longwave, _longwave_cache, _prepare_radiation, _scene_temperature,
    _shortwave,
)
from streamjax.radiation.voxel_rt import FACE_NORMALS, VoxelIllumination, VoxelOptics, VoxelRTImage, VoxelScene, voxel_rt
from streamjax.solve.voxel_node import VoxelForcing
from streamjax.solve.voxel_time_march import VoxelAeroInput, VoxelNode, VoxelTimeMarch, VoxelTimeState, advance_voxel_node


class VoxelForwardNode(NamedTuple):
    """Prepared weather, illumination and optional aerodynamic profiles at one node."""

    dt: jnp.ndarray
    forcing: tuple[VoxelForcing, ...]
    light: VoxelEBLight
    aerodynamics: tuple[VoxelAeroInput | None, ...] | None = None
    scene_temperature: jnp.ndarray | None = None
    scene_density: jnp.ndarray | None = None
    time: jnp.ndarray | None = None
    air_grid: VoxelAirGrid | None = None
    terrain_profile: HiStreamTerrainParameters | None = None
    fluid_weather: VoxelFluidWeather | None = None
    sample_grid_vapor: jnp.ndarray | None = None
    fluid_time_step: jnp.ndarray | None = None


class VoxelForwardObservation(NamedTuple):
    """Sensor-band optics and illumination for optional imaging of the accepted state."""

    wavelength_nm: jnp.ndarray
    optics: VoxelOptics
    illumination: VoxelIllumination
    rays: RayBundle
    sensor_atmosphere: SensorAtmosphere | None = None


# 汇总能量演化、体元场景、短波及图像。
class VoxelForwardResult(NamedTuple):
    march: VoxelTimeMarch
    scene: VoxelScene
    shortwave: VoxelEBShortwave | None
    image: VoxelRTImage | None


# 在体元正向输出之外保留流体末状态。
class VoxelFluidForwardResult(NamedTuple):
    march: VoxelTimeMarch
    scene: VoxelScene
    shortwave: VoxelEBShortwave | None
    image: VoxelRTImage | None
    fluid_state: VoxelFluidState


# 按分组整理展平网格中的单元索引。
def _flat_cells(group_cells, history, cell_count):
    result = []
    for values, previous in zip(group_cells, history, strict=True):
        values = jnp.asarray(values)
        if not jnp.issubdtype(values.dtype, jnp.integer) or values.shape != previous.temperature.shape[:-1]:
            raise ValueError("VoxelEB group_cells must contain a flat integer index per group member")
        result.append(jnp.where((values >= 0) & (values < cell_count), values, cell_count))
    return tuple(result)


# 把展平的状态温度恢复为模板网格形状。
def _temperature_grid(template, cells, temperatures):
    flat = template.reshape((-1, 2))
    for index, temperature in zip(cells, temperatures, strict=True):
        flat = flat.at[index].set(temperature, mode="drop")
    return flat.reshape(template.shape)


def _accepted_scene(scene, temperature):
    """Publish flat cell pairs and appended face-state pairs. Only valid parent
    indices may receive a roof temperature in the physical grid.
    """
    if scene.face_states is None:
        return scene._replace(temperature_sunlit=temperature[..., 0], temperature_shaded=temperature[..., 1])
    shape = jnp.shape(scene.material_id)
    count = prod(shape)
    states = scene.face_states
    updated = temperature[count:].reshape((*jnp.shape(states.material_id), 2))
    parents = jnp.asarray(states.cells)
    valid = (parents >= 0) & (parents < count)
    clipped = jnp.clip(parents, 0, count - 1)
    # The fluid grid and cell inspection still use one surface pair per XYZ.
    # The roof, where available, provides its upward-facing surface boundary.
    base = temperature[:count].at[jnp.where(valid, parents, count)].set(
        jnp.where(states.active[:, -1, None], updated[:, -1], temperature[clipped]), mode="drop")
    return scene._replace(temperature_sunlit=base[:, 0].reshape(shape), temperature_shaded=base[:, 1].reshape(shape),
                          face_states=states._replace(temperature_sunlit=updated[..., 0],
                                                     temperature_shaded=updated[..., 1]))


# 由风速平方求模，静风处避免平方根的奇异导数。
def _wind_speed(wind):
    wind = jnp.asarray(wind)
    speed_squared = jnp.sum(wind * wind, axis=-1)
    positive = speed_squared > 0.0
    return jnp.where(positive, jnp.sqrt(jnp.where(positive, speed_squared, 1.0)), 0.0)


# 采样局地空气并按需同步更新气动剖面。
def _sample_air(scene, shape, cells, forcing, profiles, grid, terrain, weather, sample_vapor, local_exchange, s):
    if grid is None and terrain is None and local_exchange is None:
        return forcing, profiles
    count = prod(shape)
    origin = jnp.broadcast_to(jnp.asarray(scene.grid_origin), (3,))
    spacing = jnp.broadcast_to(jnp.asarray(scene.spacing), (3,))
    states = scene.face_states
    backing = None if states is None else jnp.concatenate((jnp.arange(count), jnp.repeat(states.cells, 5)))
    cases, updated = [], []
    aerodynamic = (None,) * len(forcing) if profiles is None else profiles
    for cell, case, profile in zip(cells, forcing, aerodynamic, strict=True):
        size = count if backing is None else backing.size
        valid = cell < size
        physical = cell if backing is None else backing[jnp.minimum(cell, size - 1)]
        valid &= (physical >= 0) & (physical < count)
        coords = jnp.stack(jnp.unravel_index(jnp.clip(physical, 0, count - 1), shape), axis=-1)
        height = (coords[..., 1] + 0.5) * spacing[1]
        position = origin + (coords + 0.5) * spacing
        if backing is not None:
            face = jnp.where(cell >= count, (cell - count) % 5 + 1, 0)
            position += .5 * spacing * jnp.asarray(FACE_NORMALS, dtype=spacing.dtype)[face]
        background_t, background_v = case.temperature, case.vapor_pressure
        reference_wind = 0.0 if profile is None else profile.wind
        background_wind = reference_wind
        if weather is not None:
            background_t, background_v = weather.temperature, weather.vapor_pressure
            background_wind = _wind_speed(weather.wind)
        air = sample_local_air(position, background_t, background_v, background_wind, grid=grid,
                               terrain=terrain, height=height, sample_vapor=sample_vapor, settings=s)
        if grid is not None or terrain is not None:
            case = case._replace(temperature=jnp.where(valid, air.temperature, case.temperature),
                                 vapor_pressure=jnp.where(valid, air.vapor_pressure, case.vapor_pressure))
        if local_exchange is True:
            case = case._replace(most=False)
        cases.append(case)
        if profile is not None:
            options = VoxelAeroOptions() if profile.options is None else profile.options
            local_wind = options.local_wind
            vertical_spacing = options.vertical_spacing
            if grid is not None:
                fallback = background_wind if local_wind is None else local_wind
                local_wind = jnp.where(valid, air.wind, fallback)
                if vertical_spacing is None:
                    vertical_spacing = jnp.broadcast_to(jnp.asarray(grid.spacing), (3,))[1]
            options = options._replace(
                local_wind=local_wind, vertical_spacing=vertical_spacing,
                local_exchange=options.local_exchange if local_exchange is None else local_exchange,
            )
            wind = profile.wind if weather is None else jnp.broadcast_to(background_wind, jnp.shape(profile.wind))
            profile = profile._replace(wind=wind, options=options)
        updated.append(profile)
    return tuple(cases), None if profiles is None else tuple(updated)


def _plan_longwave(prepared, max_steps, s, receivers, need_image):
    """Return the table, its row IDs and whether it covers the camera environment.

    Build directly in canonical grid order when feasible. Equal counts alone
    do not prove that a group index list covers every active surface.
    """
    if prepared.exchange_table is not None:
        return prepared.exchange_table, prepared.exchange_receivers, True
    if need_image and receivers is not None:
        complete = prepared.grid.receiver_indices
        count = prepared.grid.material_id.size if complete is None else complete.size
        # Don't trace a much larger environment on every iteration just for one image.
        if count <= receivers.size * 1.25:
            table = _longwave_cache(prepared, max_steps, s, complete)
            if table is not None:
                return table, complete, True
    table = _longwave_cache(prepared, max_steps, s, receivers)
    return table, receivers, receivers is None and table is not None


def voxel_forward(initial_state: VoxelTimeState, groups, group_cells, scene: VoxelScene, optics: VoxelEBOptics,
                  wavelength_nm, nodes, *, scattering_orders=None, diffuse_directions=None, direction_weights=None,
                  max_steps=None, spectral_packet_size=None, voxel_scale=None, domain_columns=None,
                  solar_periodic_traversals=0, solar_max_steps=None,
                  mode="exact", iterations=None, stability=None, local_exchange=None,
                  fluid_domain: VoxelFluidDomain | None = None, fluid_state: VoxelFluidState | None = None,
                  fluid_physics: VoxelFluidPhysics | None = None, fluid_substeps=1,
                  observation: VoxelForwardObservation | None = None, image_options=None,
                  settings=None, transport=None) -> VoxelForwardResult | VoxelFluidForwardResult:
    """March coupled VoxelEB energy balances and optionally render the final scene.

    Each group owns distinct states in C-flat x/y/z order, followed by
    five independent rows for every prepared building voxel. Group
    ordering matches the restart, forcing and aerodynamic inputs. Cells
    outside the modeled groups retain the scene's prescribed temperatures.
    The driver resolves one shortwave/PAR grid and sunlit fraction per node.
    It then refreshes grey LW at every temperature pass using the accepted
    node's fixed geometry, gaps and shortwave. Emissivity and LAD are read
    from the radiation scene so that emission and absorption share an area
    and material convention. Temperatures and the entire coupled iteration
    retain JAX derivatives under the fixed-schedule ``exact`` mode. A node
    can prescribe an air grid or advance a common LBM domain from the most
    recently accepted surface temperatures.
    """
    s = resolve("ve", settings, ("ve",), "voxel_forward")
    if local_exchange is not None:
        local_exchange = bool(local_exchange)
    groups = tuple(groups)
    if not groups or len(groups) != len(initial_state.history) or len(groups) != len(initial_state.resistance):
        raise ValueError("VoxelEB restart state must align with a nonempty group list")
    ids = jnp.asarray(scene.material_id)
    if ids.ndim != 3 or not ids.size:
        raise ValueError("VoxelEB forward needs a nonempty 3D scene")
    shape = ids.shape
    dtype = initial_state.history[0].temperature.dtype
    template = jnp.asarray(_scene_temperature(scene, shape), dtype=dtype)
    cells = _flat_cells(group_cells, initial_state.history, template.size // 2)
    temperature = _temperature_grid(template, cells, tuple(history.temperature for history in initial_state.history))
    if voxel_scale is None:
        voxel_scale = jnp.broadcast_to(jnp.asarray(scene.spacing), (3,))[1]
    if domain_columns is None:
        domain_columns = shape[0] * shape[2]

    nodes = tuple(nodes)
    if fluid_state is not None and fluid_domain is None:
        raise ValueError("a VoxelEB fluid restart requires its fluid domain")
    substeps = (0,) * len(nodes)
    if fluid_domain is not None:
        if isinstance(fluid_substeps, (list, tuple)):
            substeps = tuple(map(index, fluid_substeps))
            if len(substeps) != len(nodes):
                raise ValueError("fluid substeps must align with VoxelEB nodes")
        else:
            substeps = (index(fluid_substeps),) * len(nodes)
        if any(case.fluid_weather is None or case.air_grid is not None for case in nodes):
            raise ValueError("LBM nodes need fluid_weather and use the evolved air grid")
        if fluid_state is None:
            if not nodes:
                raise ValueError("fluid initialization requires a weather node")
            maximum_wind = jnp.max(jnp.stack([_wind_speed(case.fluid_weather.wind) for case in nodes]))
            maximum_velocity = None if fluid_physics is None else fluid_physics.max_velocity
            scale = fluid_velocity_scale(maximum_wind, maximum_velocity, settings=s)
            fluid_state = initialize_voxel_fluid(fluid_domain, nodes[0].fluid_weather, velocity_scale=scale,
                                                 physics=fluid_physics, settings=s)

    # The coupled solver reads only group receivers. Keep all cells as emitters;
    # unmodelled cells can still provide prescribed temperatures. The final
    # camera, unlike the iteration, may require a complete environment map.
    receiver_count = sum(cell.size for cell in cells)
    receivers = None
    if 0 < receiver_count < template.size // 2:
        receivers = jnp.concatenate(tuple(cell.ravel() for cell in cells))
    options = {} if image_options is None else dict(image_options)
    need_environment = (observation is not None and options.get('field') is None and
                        'thermal_environment_temperature' not in options)
    state, steps, shortwave = initial_state, [], None
    for node_index, (case, fluid_steps) in enumerate(zip(nodes, substeps, strict=True)):
        air_grid = case.air_grid
        terrain = case.terrain_profile
        sample_vapor = case.sample_grid_vapor
        if fluid_domain is not None:
            surface = temperature
            if scene.face_states is not None:
                accepted = _accepted_scene(scene, temperature)
                surface = jnp.stack((accepted.temperature_sunlit, accepted.temperature_shaded), axis=-1)
            fluid_state = advance_voxel_fluid(
                fluid_domain, fluid_state, case.fluid_weather, substeps=fluid_steps, time_step=case.fluid_time_step,
                physics=fluid_physics, surface_temperature=surface, settings=s,
            )
            air_grid = fluid_air_grid(fluid_domain, fluid_state)
            if terrain is None:
                terrain = case.fluid_weather.terrain
            if sample_vapor is None:
                sample_vapor = False if terrain is None else terrain.air_enabled
        if sample_vapor is None:
            sample_vapor = True
        prepared = _prepare_radiation(scene, optics, case.light, wavelength_nm,
                                      diffuse_directions, direction_weights, max_steps, s,
                                      solar_periodic_traversals=solar_periodic_traversals, solar_max_steps=solar_max_steps,
                                      transport=transport)
        shortwave = _shortwave(prepared, optics, scattering_orders, max_steps, s, spectral_packet_size)
        # Geometry, extinction, diffuse quadrature and rotation are fixed for
        # this call. Weather and solar visibility affect the sources, not paths.
        if node_index == 0:
            lw_cache, receivers, image_covered = _plan_longwave(prepared, max_steps, s, receivers, need_environment)
        radiations = tuple(jax.tree.map(lambda value: jnp.take(value.ravel(), cell, mode="fill"), shortwave.radiation)
                           for cell in cells)
        forcing = tuple(cond._replace(sunlit_fraction=jnp.take(prepared.sunlit, cell, mode="fill"))
                        for cell, cond in zip(cells, case.forcing, strict=True))
        forcing, aerodynamics = _sample_air(
            scene, shape, cells, forcing, case.aerodynamics, air_grid, terrain, case.fluid_weather,
            sample_vapor, local_exchange, s,
        )
        energy_groups = tuple(group._replace(
            lad=jnp.take(prepared.grid.lad, cell, mode="fill"),
            surface=group.surface._replace(emissivity=jnp.take(prepared.emissivity, cell, mode="fill")))
            for cell, group in zip(cells, groups, strict=True))
        node = VoxelNode(case.dt, forcing, radiations, aerodynamics,
                         case.scene_temperature, case.scene_density, case.time)

        # 按各组单元编号把吸收长波填回辐射输入。
        def update_longwave(temperatures, incoming, _):
            trial = _temperature_grid(template, cells, temperatures)
            absorbed = _longwave(prepared, trial, max_steps, s, cache=lw_cache, receivers=receivers).ravel()
            return tuple(rad._replace(diffuse_longwave=jnp.take(absorbed, cell, mode="fill"))
                         for cell, rad in zip(cells, incoming, strict=True))

        state, step = advance_voxel_node(state, energy_groups, node, voxel_scale=voxel_scale,
                                         domain_columns=domain_columns, radiation_update=update_longwave, mode=mode,
                                         iterations=iterations, stability=False if local_exchange is True else stability,
                                         settings=s)
        steps.append(step)
        temperature = _temperature_grid(template, cells, step.temperature)

    accepted_scene = _accepted_scene(scene, temperature)
    image = None
    if observation is not None:
        options.setdefault("max_steps", max_steps)
        options.setdefault("sensor_atmosphere", observation.sensor_atmosphere)
        if nodes and need_environment:
            absorbed = _longwave(prepared, temperature, max_steps, s, cache=lw_cache if image_covered else None,
                                 receivers=receivers if image_covered else None)
            emissivity = prepared.emissivity.reshape(absorbed.shape)
            resolved = emissivity > 1.e-3
            incident = jnp.where(resolved, absorbed / jnp.where(resolved, emissivity, 1.), prepared.sky_longwave)
            vegetation = (~prepared.grid.opaque & ~prepared.grid.medium).reshape(absorbed.shape)
            per_face = jnp.where(vegetation, incident * 0.5, incident)
            environment = (jnp.where(per_face > 0., per_face, 1.) / _blackbody_exitance_ve(1., s)) ** 0.25
            options["thermal_environment_temperature"] = jnp.where(per_face > 0., environment, 0.)
        image = voxel_rt(accepted_scene, observation.optics, observation.illumination,
                         observation.wavelength_nm, observation.rays, settings=s, **options)
    output = VoxelTimeMarch(state, tuple(steps)), accepted_scene, shortwave, image
    if fluid_state is not None:
        return VoxelFluidForwardResult(*output, fluid_state)
    return VoxelForwardResult(*output)
