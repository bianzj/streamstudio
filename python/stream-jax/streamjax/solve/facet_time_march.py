"""Transient FacetEB balances with explicit thermal state between nodes."""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from streamjax.core.settings import resolve
from streamjax.solve.facet_canyon import canyon_engine_sweep, couple_canyon, urban_object_mask
from streamjax.solve.facet_coupling import CoupledFacets, FacetBatch, couple, couple_with_stability, side_fractions
from streamjax.solve.facet_stability import FacetColumns, FacetStabilityStep
from streamjax.solve.implicit_jacobian import SoilColumnInputs
from streamjax.solve.node_balance import GroundEnv, LeafFacet, ShellEnv, WallEnv
from streamjax.storage.facet_history import (
    FacetHistory,
    FacetStorage,
    commit_history,
    initialize_history,
    prepare_history,
    remap_temperature,
    soil_storage,
    wall_storage,
)
from streamjax.storage.wall import WallSlab


class SoilStorage(NamedTuple):
    """One soil method per batch; material properties may vary by facet and side."""
    method: int
    conductivity: jnp.ndarray
    volumetric_capacity: jnp.ndarray
    use_memory: bool | None = None
    # 2026-12-09 方法选项（决定 #7）：soilBottomBoundary = fixedTemperature 的深层土柱底温（K）；None = 起始地表温度
    bottom_temperature: jnp.ndarray | None = None

class WallStorage(NamedTuple):
    """One wall layer layout and material per batch."""
    slab: WallSlab
    inner_source: jnp.ndarray = 0.0


# 记录面元与气柱映射、换热侧及参考气象边界。
class ColumnBoundary(NamedTuple):
    columns: FacetColumns
    facet_column: jnp.ndarray
    heat_side: jnp.ndarray
    facet_area: jnp.ndarray
    reference_height: jnp.ndarray
    wind: jnp.ndarray
    air_density: jnp.ndarray
    air_temperature: jnp.ndarray
    enabled: bool | None = None
    leaf_aero_mask: jnp.ndarray = True
    ground_aero_mask: jnp.ndarray = True
    # 2026-12-08 公式统一收尾（规范 §1.7）：面心高度 − 所在柱地面高度（m，每面元一个）。给出时非叶物体的 V 按柱廓线
    # 换到面心高度、水面用所在柱 1/L（facetrtcore.cpp updateObjectExchange）；None 保留输入的物体风。
    facet_height_above_ground: jnp.ndarray | None = None


class FacetNode(NamedTuple):
    """One prepared timestamp with absorbed shortwave and the atmospheric boundary."""
    batches: tuple[FacetBatch, ...]
    sunlit_fraction: jnp.ndarray
    sky: jnp.ndarray
    dt: jnp.ndarray
    boundary: ColumnBoundary | None = None
    storage: tuple[SoilStorage | WallStorage | None, ...] | None = None


class FacetState(NamedTuple):
    """Restart state. The scene stores (sunlit, shaded) first. Storage groups
    put this axis after facet and any geometric side, before samples or layers.
    """

    temperature: jnp.ndarray        # [state, facet, side]
    sunlit_fraction: jnp.ndarray    # [facet, side]
    history: tuple[FacetHistory | None, ...]
    inverse_l: jnp.ndarray | None
    first_node: bool


class PreparedFacetNode(NamedTuple):
    """History and affine responses shared by all trial temperatures at one timestamp."""

    batches: tuple[FacetBatch, ...]
    temperature: jnp.ndarray
    sunlit_fraction: jnp.ndarray
    history: tuple[FacetHistory | None, ...]
    responses: tuple[FacetStorage | None, ...]
    soil_columns: tuple[tuple[SoilColumnInputs, SoilColumnInputs] | None, ...]


# 成对保存本步能量状态和稳定度结果。
class FacetStep(NamedTuple):
    energy: CoupledFacets
    stability: FacetStabilityStep | None


# 汇总时间推进后的状态与逐步结果。
class FacetTimeMarch(NamedTuple):
    state: FacetState
    steps: tuple[FacetStep, ...]


# 为各物理批次整理对应储热分组。
def _storage_groups(batches, storage):
    groups = (None,) * len(batches) if storage is None else tuple(storage)
    if len(groups) != len(batches):
        raise ValueError("storage must be aligned with the facet batches")
    return groups


# 将温度等边界量扩展为批量双侧布局。
def _batched_sides(value, count):
    value = jnp.asarray(value)
    if value.shape == (count,):
        value = value[:, None]
    return jnp.broadcast_to(value, (count, 2))


def _mirror_ground(values, back_side):
    """Use the temperature of the active side for a passive ground back side."""
    if back_side.ndim > 1:
        back_side = back_side[:, 0]
    return jnp.where(jnp.arange(2) == back_side[..., None], values[..., ::-1], values)


def initial_facet_state(graph, node, *, storage=None, temperature=None, inverse_l=None, settings=None) -> FacetState:
    """Seed surface temperatures, profiles and column stability at the first node."""
    s = resolve("fe", settings, ("fe",), "initial_facet_state")
    fraction = side_fractions(node.sunlit_fraction, graph.denominator.size // 2)
    if temperature is None:
        temperature = jnp.zeros((2,) + fraction.shape, dtype=jnp.result_type(float))
        for batch in node.batches:
            # 从各类初始算例提取两侧温度种子。
            def seed(case):
                if isinstance(case, GroundEnv):
                    values = _batched_sides(case.temperature, batch.indices.size)
                    return _mirror_ground(values, jnp.asarray(case.back_side))
                return _batched_sides(case.body.temperature, batch.indices.size)

            temperature = temperature.at[:, batch.indices].set(jnp.stack((seed(batch.sunlit), seed(batch.shaded))))
    temperature = jnp.asarray(temperature)
    if temperature.shape != (2,) + fraction.shape:
        raise ValueError("FacetEB initial temperature needs shape [2, facet, 2]")

    states = []
    storage = node.storage if node.storage is not None else storage
    for batch, model in zip(node.batches, _storage_groups(node.batches, storage)):
        t = jnp.moveaxis(temperature[:, batch.indices], 0, -1)
        p = fraction[batch.indices]
        if isinstance(model, SoilStorage) and isinstance(batch.sunlit, GroundEnv):
            states.append(initialize_history(t, p, soil_method=model.method, use_memory=model.use_memory,
                                             bottom_temperature=model.bottom_temperature, settings=s))
        elif isinstance(model, WallStorage) and isinstance(batch.sunlit, WallEnv):
            states.append(initialize_history(t[:, 0], p[:, 0], wall_slab=model.slab, settings=s))
        elif model is None:
            states.append(None)
        else:
            raise TypeError("soil and wall storage must be aligned with their facet batch types")
    return FacetState(temperature, fraction, tuple(states), inverse_l, True)


def prepare_facet_node(graph, node, state, *, storage=None, history_mode=None, settings=None) -> PreparedFacetNode:
    """Apply illumination remapping and supply the affine storage terms for this node."""
    s = resolve("fe", settings, ("fe",), "prepare_facet_node")
    fraction = side_fractions(node.sunlit_fraction, graph.denominator.size // 2)
    t_pair = remap_temperature(jnp.moveaxis(state.temperature, 0, -1), state.sunlit_fraction, fraction,
                               mode=history_mode, first_node=state.first_node, settings=s)
    temperature = jnp.moveaxis(t_pair, -1, 0)
    if len(state.history) != len(node.batches):
        raise ValueError("facet batch order and thermal storage layout must stay fixed across nodes")

    storage = node.storage if node.storage is not None else storage
    batches, histories, responses, columns = [], [], [], []
    for batch, previous, model in zip(node.batches, state.history, _storage_groups(node.batches, storage)):
        idx = batch.indices
        pair = temperature[:, idx]
        response = column = prepared = None
        if isinstance(model, SoilStorage):
            if previous is None:
                raise ValueError("soil storage requires an initialized history")
            prepared = prepare_history(previous, fraction[idx], node.dt, mode=history_mode,
                                       first_node=state.first_node, settings=s)
            conductivity = _batched_sides(model.conductivity, idx.size)
            capacity = _batched_sides(model.volumetric_capacity, idx.size)
            response = soil_storage(prepared, conductivity, capacity, node.dt, settings=s)
            if model.method == 2:
                column = tuple(SoilColumnInputs(prepared.soil_profile[..., which, :], prepared.soil_bottom,
                                               conductivity, capacity, _batched_sides(node.dt, idx.size))
                               for which in range(2))
        elif isinstance(model, WallStorage):
            if previous is None:
                raise ValueError("wall storage requires an initialized profile")
            prepared = prepare_history(previous, fraction[idx, 0], node.dt, mode=history_mode,
                                       first_node=state.first_node, settings=s)
            response = wall_storage(prepared, model.slab, node.dt, model.inner_source, settings=s)
        elif previous is not None:
            raise ValueError("node storage model must match the layout of the supplied state")

        if isinstance(batch.sunlit, GroundEnv):
            pair = jnp.stack((_mirror_ground(pair[0], jnp.asarray(batch.sunlit.back_side)),
                              _mirror_ground(pair[1], jnp.asarray(batch.shaded.back_side))))
        else:
            pair = jnp.broadcast_to(pair[..., :1], pair.shape)
        temperature = temperature.at[:, idx].set(pair)

        # 按算例类别接入对应时间步的边界条件。
        def set_boundary(case, which):
            if isinstance(case, GroundEnv):
                case = case._replace(temperature=pair[which])
                if isinstance(model, SoilStorage):
                    case = case._replace(soil_method=jnp.full_like(response.slope[..., which], model.method, dtype=int),
                                         storage_slope=response.slope[..., which],
                                         storage_offset=response.offset[..., which])
                return case
            previous_temperature = pair[which, :, 0]
            case = case._replace(body=case.body._replace(temperature=previous_temperature,
                                                         previous_temperature=previous_temperature))
            if isinstance(case, (ShellEnv, LeafFacet)):
                return case._replace(dt=jnp.broadcast_to(node.dt, previous_temperature.shape))
            if isinstance(model, WallStorage):
                slope = response.slope[..., which]
                offset = response.offset[..., which] + slope * previous_temperature
                return case._replace(storage_slope=slope, storage_offset=offset)
            return case

        batches.append(batch._replace(sunlit=set_boundary(batch.sunlit, 0), shaded=set_boundary(batch.shaded, 1)))
        histories.append(prepared)
        responses.append(response)
        columns.append(column)
    return PreparedFacetNode(tuple(batches), temperature, fraction, tuple(histories), tuple(responses), tuple(columns))


def facet_time_march(graph, nodes, initial_state=None, *, storage=None, history_mode=None, leaf_method=None,
                     mode="engine", iterations=None, relaxation=None, canyons=None, canyon_iterations=None,
                     settings=None) -> FacetTimeMarch:
    """Advance a fixed facet layout through a sequence of forcing nodes.

    The static batch partition can separate ground methods and wall materials.
    A column boundary updates canopy and soil resistances within each node.
    Supplied boundary inputs are carried by the node records. Optional
    canyons align with nodes and close a varying urban sensible boundary.
    The returned state can resume at the next node.
    """
    s = resolve("fe", settings, ("fe",), "facet_time_march")
    nodes = tuple(nodes)
    if initial_state is None and not nodes:
        raise ValueError("at least one FacetEB node is required to initialize a march")
    state = initial_facet_state(graph, nodes[0], storage=storage, settings=s) if initial_state is None else initial_state
    canyons = (None,) * len(nodes) if canyons is None else tuple(canyons)
    if len(canyons) != len(nodes):
        raise ValueError("urban boundaries must align with forcing nodes")
    steps = []
    for node, canyon in zip(nodes, canyons):
        prepared = prepare_facet_node(graph, node, state, storage=storage, history_mode=history_mode, settings=s)
        boundary = node.boundary
        object_mask = True if canyon is None else urban_object_mask(canyon.role)
        if canyon is not None and boundary is not None and canyon.footprint_area is None:
            # 场景平均显热（w*）的占地面积 = 各柱面积之和（facetrtcore.cpp columnSize²·columns）
            canyon = canyon._replace(footprint_area=jnp.sum(jnp.asarray(boundary.columns.area)))

        # 返回节点能量与稳定度，并传递下一步所需的逆长度。
        def evaluate(batches, temperature, inverse_l, gust=None):
            options = dict(leaf_method=leaf_method, mode=mode, iterations=iterations, relaxation=relaxation,
                           initial_temperature=temperature, settings=s)
            if boundary is None:
                energy = couple(graph, batches, prepared.sunlit_fraction, node.sky, **options)
                return energy, None, inverse_l
            inverse_l = jnp.zeros_like(boundary.columns.height) if inverse_l is None else inverse_l
            energy, stability = couple_with_stability(
                graph, batches, prepared.sunlit_fraction, node.sky, boundary.columns, boundary.facet_column,
                boundary.heat_side, boundary.facet_area, boundary.reference_height, boundary.wind, boundary.air_density,
                boundary.air_temperature, inverse_l, enabled=boundary.enabled, leaf_aero_mask=boundary.leaf_aero_mask,
                ground_aero_mask=boundary.ground_aero_mask,
                facet_height_above_ground=boundary.facet_height_above_ground, object_wind_mask=object_mask,
                gust_speed=gust, **options)
            return energy, stability, stability.inverse_l

        if canyon is None:
            energy, stability, inverse_l = evaluate(prepared.batches, prepared.temperature, state.inverse_l)
        else:
            sweep = None
            count = canyon_iterations
            inverse_l = state.inverse_l
            if mode == "engine":
                sweep = canyon_engine_sweep(graph, prepared, node, leaf_method, relaxation, s, role=canyon.role)
                budget = s["control.max_iterations"] if iterations is None else iterations
                count = budget if count is None else min(count, budget)
                if inverse_l is None and boundary is not None:
                    inverse_l = jnp.zeros_like(boundary.columns.height)
            energy, stability, inverse_l = couple_canyon(
                canyon, prepared.batches, prepared.sunlit_fraction, prepared.temperature, inverse_l, evaluate,
                iterations=count, sweep=sweep, settings=s,
            )

        histories = []
        for batch, previous, response in zip(prepared.batches, prepared.history, prepared.responses):
            if previous is None:
                histories.append(None)
                continue
            solved = jnp.moveaxis(energy.temperature[:, batch.indices], 0, -1)
            if isinstance(batch.sunlit, GroundEnv):
                histories.append(commit_history(previous, solved, soil=response))
            else:
                histories.append(commit_history(previous, solved[:, 0], wall=response))
        state = FacetState(energy.temperature, prepared.sunlit_fraction, tuple(histories), inverse_l, False)
        steps.append(FacetStep(energy, stability))
    return FacetTimeMarch(state, tuple(steps))
