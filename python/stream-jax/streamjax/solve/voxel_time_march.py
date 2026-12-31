"""VoxelEB transient node driver on prepared geometry, radiation and forcing."""
from __future__ import annotations

from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from streamjax.aero.voxel import VoxelAeroOptions, solid_roughness, voxel_aerodynamics, voxel_object_resistance
from streamjax.core.settings import resolve
from streamjax.solve.voxel_node import (
    VoxelForcing, VoxelIteration, VoxelRadiation, VoxelSolution, VoxelSurface, energy_pass, initial_iteration,
)
from streamjax.solve.voxel_stability import VoxelStabilityStep, _scene_heat, stability_step
from streamjax.physics import unified_exchange as ue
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
    # 2026-12-08 公式统一收尾（规范 §1.16）：土壤 thermalMethod = johansen 时 λ、c·ρ 按局部含水量求（localSoilThermal）
    johansen: jnp.ndarray = False


# 为 JAX 变换分离数组字段与固定材料、方法选项。
def _flatten_group(group):
    return (group.surface, *group[5:]), (group.material, group.soil_method, group.leaf_method, group.full_history)


# 以固定方法选项和数组子节点重建体元分组。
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
    # 2026-12-08 公式统一收尾（规范 §1.7）：固体 thermalClass（2 = 船体，R_f 1.11；其余 1.52）与换热面 cosΣ
    # （faceId 1–4 立面 0、5 顶面 1，其余面元法线 y；未知取 1）
    thermal_class: jnp.ndarray = 0
    cos_tilt: jnp.ndarray = 1.0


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

    # 按组提取解中的温度字段。
    @property
    def temperature(self):
        return tuple(solution.temperature for solution in self.solutions)

    # 按组保留完整能量通量。
    @property
    def flux(self):
        return tuple(solution.flux for solution in self.solutions)

    # 按组抽取通量记录中的能量偏差。
    @property
    def residual(self):
        return tuple(flux.residual for flux in self.flux)


# 记录体元末状态和各时间步结果。
class VoxelTimeMarch(NamedTuple):
    state: VoxelTimeState
    steps: tuple[VoxelStep, ...]


# 传递场景摩擦速度及有效高度。
class _SceneAero(NamedTuple):
    friction_velocity: jnp.ndarray
    effective_height: jnp.ndarray


# 将分组强迫与地面气动量、掩码关联。
class _Boundary(NamedTuple):
    forcing: tuple[VoxelForcing, ...]
    ground_aero: _SceneAero
    ground_mask: jnp.ndarray


# 跟踪分组状态、稳定度、气动边界和停止标志。
class _Iteration(NamedTuple):
    states: tuple[VoxelIteration, ...]
    inverse_l: jnp.ndarray
    boundary: _Boundary
    iterations: jnp.ndarray
    done: jnp.ndarray
    gust: jnp.ndarray = 0.0   # 2026-12-08 公式统一（规范 §1.3）：域平均显热的 Deardorff w*（上一次诊断）


def initial_voxel_state(temperature, groups, *, variant="ve", settings=None) -> VoxelTimeState:
    """Initialize one ``[voxel, 2]`` array of sunlit and shaded K per group."""
    s = resolve(variant, settings, ("ve",), "initial_voxel_state")
    histories, resistances = [], []
    for values, group in zip(temperature, groups, strict=True):
        values = jnp.asarray(values, dtype=jnp.result_type(float))
        if values.ndim != 2 or values.shape[-1] != 2:
            raise ValueError("one VoxelEB group needs [voxel, 2] initial temperatures")
        # 2026-12-08 公式统一（规范 §1.17）：方法 2 土柱（土壤与建筑都可选）有 18 个节点，不再与 8 个历史节点同数，
        # 所以建筑的方法 2 也要按土柱初始化（原来只看 soil，旧 8 节点土柱与历史节点数恰好相同）
        column = group.material in ("soil", "building") and group.soil_method == 2
        bottom = None
        if column:
            bottom = group.bottom_temperature if group.bottom_temperature is not None else values[..., 0]
        histories.append(initialize_history(values, full_history=group.full_history, bottom_temperature=bottom,
                                            variant=variant, settings=s))
        resistances.append(jnp.full_like(values, s["param.leaf.rs_start"]))
    return VoxelTimeState(tuple(histories), tuple(resistances))


# 按新日照份额和步长从历史构造当步储热响应。
def _prepare_storage(history, group, forcing, dt, s):
    surface = group.surface
    moisture = jnp.where(forcing.soil_moisture < 0, surface.soil_reference_moisture, forcing.soil_moisture)
    return prepare_history(
        history, forcing.sunlit_fraction, dt, material=group.material, soil_method=group.soil_method,
        specific_heat=group.specific_heat, density=group.density, conductivity=group.conductivity,
        bottom_temperature=group.bottom_temperature, moisture=moisture, saturated_moisture=group.saturated_moisture,
        reference_moisture=surface.soil_reference_moisture, water_volumetric_heat_capacity=group.water_volumetric_heat_capacity,
        water_mixing_depth=group.water_mixing_depth, johansen=group.johansen, settings=s,
    )


# 组合各组气象强迫并拼接地面气动样本。
def _aero_boundary(groups, node, histories, inverse_l, most, s, gust=0.0):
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
                                     scene_enabled=most, gust_speed=gust, settings=s)
        if group.material == "vegetation":
            resistance, reports = profile.leaf_resistance, False
        elif group.material == "soil":
            resistance, reports = profile.soil_resistance, profile.soil_reports
        elif group.material == "water":
            resistance, reports = profile.water_resistance, profile.water_reports
        else:
            wind = inputs.wind if inputs.options is None or inputs.options.local_wind is None else inputs.options.local_wind
            if profile.solid_wind is not None:
                wind = profile.solid_wind       # 面心局地风（aeresist.comp solidLocalWind / 城市分支）
            density = case.density if node.scene_density is None else node.scene_density
            rough = solid_roughness(inputs.thermal_class)
            resistance = voxel_object_resistance(profile, wind, density, branch=inputs.branch,
                                                 scale=inputs.convective_scale, cos_tilt=inputs.cos_tilt,
                                                 roughness=rough, settings=s)
            reports = False
            if profile.solid_wind is not None and group.material == "building":
                # DOE-2 逐状态 ΔT（枝干为圆柱式常数，不走 DOE-2）
                plane = ~jnp.broadcast_to(jnp.asarray(inputs.branch, dtype=bool), shape)
                case = case._replace(solid_wind=jnp.where(plane, jnp.broadcast_to(wind, shape), 0.0),
                                     cos_tilt=jnp.broadcast_to(jnp.asarray(inputs.cos_tilt, dtype=float), shape),
                                     roughness=jnp.broadcast_to(rough, shape),
                                     convective_scale=jnp.broadcast_to(jnp.asarray(inputs.convective_scale,
                                                                                   dtype=float), shape))
        resistance = jnp.broadcast_to(resistance, shape)
        forcing.append(case._replace(aero_resistance=resistance, most=jnp.asarray(most)))
        friction.append(jnp.broadcast_to(profile.friction_velocity, shape).astype(history.temperature.dtype))
        height.append(jnp.broadcast_to(profile.effective_height, shape).astype(history.temperature.dtype))
        masks.append(jnp.broadcast_to(reports & jnp.asarray(group.ground_mask, dtype=bool), shape))
    return _Boundary(tuple(forcing), _SceneAero(jnp.concatenate(friction), jnp.concatenate(height)), jnp.concatenate(masks))


# 气动边界不可用时以零逆长度重新构造。
def _boundary(groups, node, histories, inverse_l, enabled, s, gust=0.0):
    candidate = _aero_boundary(groups, node, histories, inverse_l, enabled, s, gust)
    if not enabled:
        return candidate
    ground = candidate.ground_aero
    available = jnp.any(candidate.ground_mask & jnp.isfinite(ground.friction_velocity) &
                        jnp.isfinite(ground.effective_height))
    return lax.cond(available, lambda: candidate,
                    lambda: _aero_boundary(groups, node, histories, jnp.zeros_like(inverse_l), False, s, gust))


# 对各组执行能量计算，再按结果类型分别归集。
def _energy_passes(states, groups, forcing, radiation, storage, iteration, mode, advance, update_physiology, s):
    results = tuple(energy_pass(state, group.surface, case, radiosity, thermal, material=group.material,
                                leaf_method=group.leaf_method, iteration=iteration, mode=mode, advance=advance,
                                update_physiology=update_physiology, settings=s)
                    for state, group, case, radiosity, thermal in zip(states, groups, forcing, radiation, storage, strict=True))
    return tuple(result[0] for result in results), tuple(result[1] for result in results)


# 逐状态判断能量残差有限且在容差内。
def _closed_states(flux, s):
    return jnp.isfinite(flux.residual) & (jnp.abs(flux.residual) <= s["tol.energy_residual"])


# 跨组累计未满足能量闭合的状态数。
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
    enabled = s["method.stabilityCorrection"] if stability is None else stability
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
    initial = _Iteration(states, inverse_l, boundary, jnp.int32(0), jnp.asarray(False), jnp.zeros_like(inverse_l))
    physiology_iterations = s["control.physiology_update_iterations"]

    # 2026-12-08 公式统一（规范 §1.3）：w* 不论 MOST 开关，每轮按域平均显热更新（0.5 欠松弛，|Δw*| ≤ 0.05 m/s 视为收敛），
    # 同 command.cpp；需要剖面输入、场景气象、体素尺度与列数，缺任何一个时 w* = 0
    gust_ready = not any(value is None for value in (node.aerodynamics, node.scene_temperature, node.scene_density,
                                                     voxel_scale, domain_columns))
    if enabled or gust_ready:
        light = jnp.concatenate(tuple(jnp.broadcast_to(case.sunlit_fraction, old.temperature.shape[:-1])
                                      for case, old in zip(node.forcing, histories, strict=True)))
        lad = jnp.concatenate(tuple(jnp.broadcast_to(group.lad, old.temperature.shape[:-1])
                                     for group, old in zip(groups, histories, strict=True)))
        vegetation = jnp.concatenate(tuple(jnp.full(old.temperature.shape[:-1], group.material == "vegetation")
                                            for group, old in zip(groups, histories, strict=True)))

        # 以场景显热、密度和气温计算对流速度目标。
        def gust_target(fluxes):
            sensible = jnp.concatenate(tuple(flux.sensible for flux in fluxes), axis=0)
            heat = _scene_heat(sensible, light, lad, vegetation, voxel_scale, domain_columns, mode, s)
            return ue.convective_velocity(heat, node.scene_density, node.scene_temperature, xp=jnp)

    if enabled:
        # 用分组显热及地面样本评估场景稳定度。
        def diagnose_stability(estimate, flow, fluxes, advance):
            sensible = jnp.concatenate(tuple(flux.sensible for flux in fluxes), axis=0)
            return stability_step(estimate, sensible, light, lad, vegetation, voxel_scale, domain_columns,
                                  flow.ground_aero, flow.ground_mask, node.scene_density, node.scene_temperature,
                                  mode=mode, enabled=True, advance=advance, settings=s)

    # 按本轮边界和辐射条件评价分组能量平衡。
    def evaluate(current, iteration, advance):
        temperatures = tuple(iterate.temperature for iterate in current.states)
        radiation = (node.radiation if radiation_update is None else
                     radiation_update(temperatures, node.radiation, node))

        update_physiology = (mode == "exact") | (iteration < physiology_iterations)
        return _energy_passes(current.states, groups, current.boundary.forcing, radiation, storage, iteration,
                              mode, advance, update_physiology, s)

    # 已完成的迭代状态不再推进。
    def iterate(index, current):
        # 更新热状态、逆长度、气动边界和阵风，并记录完成标志。
        def active_pass():
            updated, fluxes = evaluate(current, index, True)
            inverse, flow, stable, gust = current.inverse_l, current.boundary, jnp.asarray(True), current.gust
            if enabled:
                diagnosis = diagnose_stability(inverse, flow, fluxes, True)
                inverse, stable = diagnosis.inverse_l.astype(inverse.dtype), diagnosis.converged
            if gust_ready:
                # 2026-12-08 公式统一（规范 §1.3）：aero 用域平均 H 的 w*（U_eff = hypot(U, w*)），与 1/L 同步更新
                target = jnp.asarray(gust_target(fluxes), dtype=inverse.dtype)
                stable = stable & (jnp.abs(target - current.gust) <= 0.05)
                gust = current.gust + s["control.stability_relaxation"] * (target - current.gust)
            if enabled or gust_ready:
                flow = lax.cond((inverse != current.inverse_l) | (gust != current.gust),
                                lambda: _boundary(groups, node, histories, inverse, enabled, s, gust),
                                lambda: flow)
            complete = (index + 1 >= s["control.min_iterations"]) & (
                _unconverged(fluxes, s) <= s["tol.unconverged_states"]) & stable
            return _Iteration(updated, inverse, flow, jnp.int32(index + 1), complete, gust)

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
