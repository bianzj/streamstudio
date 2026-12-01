"""VoxelEB transient node driver on prepared geometry, radiation and forcing."""
from __future__ import annotations

from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from streamjax.aero.voxel import VoxelAeroOptions, voxel_aerodynamics, voxel_object_resistance
from streamjax.core.settings import resolve
from streamjax.solve.voxel_node import (
    VoxelForcing, VoxelIteration, VoxelRadiation, VoxelSolution, VoxelSurface, energy_pass, initial_iteration,
)
from streamjax.solve.voxel_stability import VoxelStabilityStep, stability_step
from streamjax.storage.voxel_history import VoxelHistory, commit_history, initialize_history, prepare_history


class VoxelGroup(NamedTuple):
    """A fixed group of voxels with a common material kind and storage method."""

    material: str
    surface: VoxelSurface
    soil_method: int = 0
    leaf_method: int | None = None
    full_history: bool = False
    specific_heat: jnp.ndarray | None = None
    density: jnp.ndarray | None = None
    conductivity: jnp.ndarray | None = None
    bottom_temperature: jnp.ndarray | None = None
    saturated_moisture: jnp.ndarray | None = None
    water_volumetric_heat_capacity: jnp.ndarray | None = None
    water_mixing_depth: jnp.ndarray | None = None
    lad: jnp.ndarray = 0.0
    ground_mask: jnp.ndarray = True


def _flatten_group(group):
    return (group.surface, *group[5:]), (group.material, group.soil_method, group.leaf_method, group.full_history)


def _unflatten_group(auxiliary, children):
    material, soil_method, leaf_method, full_history = auxiliary
    surface, *properties = children
    return VoxelGroup(material, surface, soil_method, leaf_method, full_history, *properties)


jax.tree_util.register_pytree_node(VoxelGroup, _flatten_group, _unflatten_group)


class VoxelAeroInput(NamedTuple):
    """A group's resolved profile geometry and wind for this node."""

    reference_height: jnp.ndarray
    wind: jnp.ndarray
    height: jnp.ndarray
    lai: jnp.ndarray
    leaf_width: jnp.ndarray
    options: VoxelAeroOptions | None = None
    branch: jnp.ndarray = False
    convective_scale: jnp.ndarray = 1.0


class VoxelNode(NamedTuple):
    """One timestamp. Forcing, radiation and profiles align with the fixed groups."""

    dt: jnp.ndarray
    forcing: tuple[VoxelForcing, ...]
    radiation: tuple[VoxelRadiation, ...]
    aerodynamics: tuple[VoxelAeroInput | None, ...] | None = None
    scene_temperature: jnp.ndarray | None = None
    scene_density: jnp.ndarray | None = None
    time: jnp.ndarray | None = None


class VoxelTimeState(NamedTuple):
    """Resume state after a node accepts its temperatures and thermal histories."""

    history: tuple[VoxelHistory, ...]
    resistance: tuple[jnp.ndarray, ...]


class VoxelStep(NamedTuple):
    """Accepted temperatures and refreshed energy diagnostics, in group order."""

    solutions: tuple[VoxelSolution, ...]
    stability: VoxelStabilityStep | None
    iterations: jnp.ndarray
    unconverged_states: jnp.ndarray
    converged: jnp.ndarray

    @property
    def temperature(self):
        return tuple(solution.temperature for solution in self.solutions)

    @property
    def flux(self):
        return tuple(solution.flux for solution in self.solutions)

    @property
    def residual(self):
        return tuple(flux.residual for flux in self.flux)


class VoxelTimeMarch(NamedTuple):
    state: VoxelTimeState
    steps: tuple[VoxelStep, ...]


class _SceneAero(NamedTuple):
    friction_velocity: jnp.ndarray
    effective_height: jnp.ndarray


class _Boundary(NamedTuple):
    forcing: tuple[VoxelForcing, ...]
    ground_aero: _SceneAero
    ground_mask: jnp.ndarray


class _Iteration(NamedTuple):
    states: tuple[VoxelIteration, ...]
    inverse_l: jnp.ndarray
    boundary: _Boundary
    iterations: jnp.ndarray
    done: jnp.ndarray


def initial_voxel_state(temperature, groups, *, variant="ve", settings=None) -> VoxelTimeState:
    """Initialize one ``[voxel, 2]`` array of sunlit and shaded K per group."""
    s = resolve(variant, settings, ("ve",), "initial_voxel_state")
    histories, resistances = [], []
    for values, group in zip(temperature, groups, strict=True):
        values = jnp.asarray(values, dtype=jnp.result_type(float))
        if values.ndim != 2 or values.shape[-1] != 2:
            raise ValueError("one VoxelEB group needs [voxel, 2] initial temperatures")
        bottom = group.bottom_temperature if group.material == "soil" and group.soil_method == 2 else None
        histories.append(initialize_history(values, full_history=group.full_history, bottom_temperature=bottom,
                                            variant=variant, settings=s))
        resistances.append(jnp.full_like(values, s["param.leaf.rs_start"]))
    return VoxelTimeState(tuple(histories), tuple(resistances))


def _prepare_storage(history, group, forcing, dt, s):
    surface = group.surface
    moisture = jnp.where(forcing.soil_moisture < 0, surface.soil_reference_moisture, forcing.soil_moisture)
    return prepare_history(
        history, forcing.sunlit_fraction, dt, material=group.material, soil_method=group.soil_method,
        specific_heat=group.specific_heat, density=group.density, conductivity=group.conductivity,
        bottom_temperature=group.bottom_temperature, moisture=moisture, saturated_moisture=group.saturated_moisture,
        reference_moisture=surface.soil_reference_moisture, water_volumetric_heat_capacity=group.water_volumetric_heat_capacity,
        water_mixing_depth=group.water_mixing_depth, settings=s,
    )


def _aero_boundary(groups, node, histories, inverse_l, most, s):
    profiles = (None,) * len(groups) if node.aerodynamics is None else node.aerodynamics
    forcing, friction, height, masks = [], [], [], []
    for group, case, inputs, history in zip(groups, node.forcing, profiles, histories, strict=True):
        shape = history.temperature.shape[:-1]
        if inputs is None:
            forcing.append(case if node.aerodynamics is None else case._replace(most=jnp.asarray(most)))
            friction.append(jnp.zeros(shape, dtype=history.temperature.dtype))
            height.append(jnp.zeros(shape, dtype=history.temperature.dtype))
            masks.append(jnp.zeros(shape, dtype=bool))
            continue
        profile = voxel_aerodynamics(inputs.reference_height, inputs.wind, inputs.height, inputs.lai,
                                     inputs.leaf_width, inverse_l, options=inputs.options, most=most,
                                     scene_enabled=most, settings=s)
        if group.material == "vegetation":
            resistance, reports = profile.leaf_resistance, False
        elif group.material == "soil":
            resistance, reports = profile.soil_resistance, profile.soil_reports
        elif group.material == "water":
            resistance, reports = profile.water_resistance, profile.water_reports
        else:
            wind = inputs.wind if inputs.options is None or inputs.options.local_wind is None else inputs.options.local_wind
            density = case.density if node.scene_density is None else node.scene_density
            resistance = voxel_object_resistance(profile, wind, density, branch=inputs.branch,
                                                 scale=inputs.convective_scale, settings=s)
            reports = False
        resistance = jnp.broadcast_to(resistance, shape)
        forcing.append(case._replace(aero_resistance=resistance, most=jnp.asarray(most)))
        friction.append(jnp.broadcast_to(profile.friction_velocity, shape).astype(history.temperature.dtype))
        height.append(jnp.broadcast_to(profile.effective_height, shape).astype(history.temperature.dtype))
        masks.append(jnp.broadcast_to(reports & jnp.asarray(group.ground_mask, dtype=bool), shape))
    return _Boundary(tuple(forcing), _SceneAero(jnp.concatenate(friction), jnp.concatenate(height)), jnp.concatenate(masks))


def _boundary(groups, node, histories, inverse_l, enabled, s):
    candidate = _aero_boundary(groups, node, histories, inverse_l, enabled, s)
    if not enabled:
        return candidate
    ground = candidate.ground_aero
    available = jnp.any(candidate.ground_mask & jnp.isfinite(ground.friction_velocity) &
                        jnp.isfinite(ground.effective_height))
    return lax.cond(available, lambda: candidate,
                    lambda: _aero_boundary(groups, node, histories, jnp.zeros_like(inverse_l), False, s))


def _energy_passes(states, groups, forcing, radiation, storage, iteration, mode, advance, update_physiology, s):
    results = tuple(energy_pass(state, group.surface, case, radiosity, thermal, material=group.material,
                                leaf_method=group.leaf_method, iteration=iteration, mode=mode, advance=advance,
                                update_physiology=update_physiology, settings=s)
                    for state, group, case, radiosity, thermal in zip(states, groups, forcing, radiation, storage, strict=True))
    return tuple(result[0] for result in results), tuple(result[1] for result in results)


def _closed_states(flux, s):
    return jnp.isfinite(flux.residual) & (jnp.abs(flux.residual) <= s["tol.energy_residual"])


def _unconverged(fluxes, s):
    return sum(jnp.sum(~_closed_states(flux, s)) for flux in fluxes)


def advance_voxel_node(state, groups, node, *, voxel_scale=None, domain_columns=None,
                       radiation_update: Callable | None = None, mode="engine", iterations=None, stability=None,
                       variant="ve", settings=None):
    """Advance every group's energy budget together and commit each history once.

    ``radiation_update(temperatures, node.radiation, node)`` can refresh the
    coupled longwave from the current tuple of group temperatures. Without a
    callback, the node uses its prescribed radiation. Enabling scene MOST
    requires profile inputs, scene air temperature and density, and the grid's
    cell scale and horizontal column count. Groups with prescribed resistance
    may have ``None`` in the corresponding profile slot.

    Engine mode applies the native iteration floor, physiology cutoff and
    convergence checks. Exact mode differentiates through a fixed schedule
    with physiology updates and unquantized scene reductions.
    """
    s = resolve(variant, settings, ("ve",), "advance_voxel_node")
    if mode not in ("engine", "exact"):
        raise ValueError(f"unknown VoxelEB time-march mode {mode!r}")
    groups = tuple(groups)
    if not groups:
        raise ValueError("VoxelEB time marching requires at least one group")
    iteration_budget = s["control.max_iterations" if mode == "engine" else "control.exact_iterations"]
    iteration_budget = iteration_budget if iterations is None else iterations
    if iteration_budget < 1:
        raise ValueError("the VoxelEB iteration budget must be positive")
    enabled = s["method.stability_correction"] if stability is None else stability
    if enabled and any(value is None for value in (node.aerodynamics, node.scene_temperature, node.scene_density,
                                                    voxel_scale, domain_columns)):
        raise ValueError("scene MOST requires profiles, scene meteorology, voxel scale and domain columns")

    histories = state.history
    storage = tuple(_prepare_storage(old, group, case, node.dt, s)
                    for old, group, case in zip(histories, groups, node.forcing, strict=True))
    states = tuple(initial_iteration(old.temperature, case, previous_resistance=resistance, settings=s)
                   for old, case, resistance in zip(histories, node.forcing, state.resistance, strict=True))
    inverse_l = jnp.zeros((), dtype=histories[0].temperature.dtype)
    boundary = _boundary(groups, node, histories, inverse_l, enabled, s)
    initial = _Iteration(states, inverse_l, boundary, jnp.int32(0), jnp.asarray(False))
    physiology_iterations = s["control.physiology_update_iterations"]

    if enabled:
        light = jnp.concatenate(tuple(jnp.broadcast_to(case.sunlit_fraction, old.temperature.shape[:-1])
                                      for case, old in zip(node.forcing, histories, strict=True)))
        lad = jnp.concatenate(tuple(jnp.broadcast_to(group.lad, old.temperature.shape[:-1])
                                     for group, old in zip(groups, histories, strict=True)))
        vegetation = jnp.concatenate(tuple(jnp.full(old.temperature.shape[:-1], group.material == "vegetation")
                                            for group, old in zip(groups, histories, strict=True)))

        def diagnose_stability(estimate, flow, fluxes, advance):
            sensible = jnp.concatenate(tuple(flux.sensible for flux in fluxes), axis=0)
            return stability_step(estimate, sensible, light, lad, vegetation, voxel_scale, domain_columns,
                                  flow.ground_aero, flow.ground_mask, node.scene_density, node.scene_temperature,
                                  mode=mode, enabled=True, advance=advance, settings=s)

    def evaluate(current, iteration, advance):
        temperatures = tuple(iterate.temperature for iterate in current.states)
        radiation = (node.radiation if radiation_update is None else
                     radiation_update(temperatures, node.radiation, node))

        update_physiology = (mode == "exact") | (iteration < physiology_iterations)
        return _energy_passes(current.states, groups, current.boundary.forcing, radiation, storage, iteration,
                              mode, advance, update_physiology, s)

    def iterate(index, current):
        def active_pass():
            updated, fluxes = evaluate(current, index, True)
            inverse, flow, stable = current.inverse_l, current.boundary, jnp.asarray(True)
            if enabled:
                diagnosis = diagnose_stability(inverse, flow, fluxes, True)
                inverse, stable = diagnosis.inverse_l.astype(inverse.dtype), diagnosis.converged
                flow = lax.cond(inverse != current.inverse_l,
                                lambda: _boundary(groups, node, histories, inverse, enabled, s),
                                lambda: flow)
            complete = (index + 1 >= s["control.min_iterations"]) & (
                _unconverged(fluxes, s) <= s["tol.unconverged_states"]) & stable
            return _Iteration(updated, inverse, flow, jnp.int32(index + 1), complete)

        if mode == "exact":
            return active_pass()
        return lax.cond(current.done, lambda: current, active_pass)

    last = lax.fori_loop(0, iteration_budget, iterate, initial)
    # Reevaluate radiation and fluxes at the accepted temperatures. This pass
    # leaves temperature fixed and supplies the single history commit below.
    finalized, fluxes = evaluate(last, last.iterations, False)
    scene = diagnose_stability(last.inverse_l, last.boundary, fluxes, False) if enabled else None
    committed = tuple(commit_history(thermal, iterate.temperature, case.temperature)
                      for thermal, iterate, case in zip(storage, finalized, node.forcing, strict=True))
    next_state = VoxelTimeState(committed, tuple(iterate.resistance for iterate in finalized))
    outside = _unconverged(fluxes, s)
    converged = (outside <= s["tol.unconverged_states"]) & (True if scene is None else scene.converged)
    solutions = tuple(VoxelSolution(history.temperature, flux, iterate.resistance, iterate.gas, iterate.photosynthesis,
                                    last.iterations, jnp.all(_closed_states(flux, s), axis=-1))
                      for history, iterate, flux in zip(committed, finalized, fluxes, strict=True))
    return next_state, VoxelStep(solutions, scene, last.iterations, outside, converged)


def voxel_time_march(initial_state, groups, nodes, *, voxel_scale=None, domain_columns=None, radiation_update=None,
                     mode="engine", iterations=None, stability=None, variant="ve", settings=None) -> VoxelTimeMarch:
    """Advance a finite sequence of prepared nodes and return the restart state."""
    s = resolve(variant, settings, ("ve",), "voxel_time_march")
    groups = tuple(groups)
    state, steps = initial_state, []
    for node in nodes:
        state, step = advance_voxel_node(state, groups, node, voxel_scale=voxel_scale, domain_columns=domain_columns,
                                        radiation_update=radiation_update, mode=mode, iterations=iterations,
                                        stability=stability, variant=variant, settings=s)
        steps.append(step)
    return VoxelTimeMarch(state, tuple(steps))


time_march = voxel_time_march
