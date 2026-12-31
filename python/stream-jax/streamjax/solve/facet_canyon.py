"""Optional Masson canyon boundary for a prepared FacetEB mesh.

2026-12-08 公式统一收尾（规范 §1.3、§1.6、§1.7；同 facetrtcore.cpp updateUrbanExchange / updateObjectExchange /
updateUrbanAir）：

* w* 只有一个：场景 Deardorff w*，H 为所有面元（代表面，受光比例混合）显热按面积求和、除以场景占地面积
  （``footprint_area``，有柱边界时 = 各柱面积之和），参考气温取环境气温，0.5 欠松弛（``control.stability_relaxation``）。
  街谷交换（屋顶风、U_can、街谷顶 outlet、路面）由参考有效风 U_eff = hypot(max(U, 0.05), w*) 求得；
  冠层柱的 aero（叶/土壤阻抗）与非城市物体的局地风也用这个 w*（原冠层柱 aero 不含 w*）。
* 墙、屋面：不再用统一的覆盖系数，按各自面元的 DOE-2（ΔT、cosΣ、R_f、convectiveScale、面数）求，V 分别为 U_can
  与屋顶风；墙的参考温度为街谷气温，屋面为环境气温。
* 街谷气温：Σ A_i g_i (T_i − T_can) = A_road·outlet·(T_can − T_a)，g_i 为各墙面元在上一街谷气温下的 DOE-2 系数
  （路面为 ρcp/ra_road），收敛只看街谷气温变化（tol.urban_air_temperature）。
"""
from __future__ import annotations

from enum import IntEnum
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from streamjax.aero.resistance import canopy, doe2
from streamjax.aero.urban_canyon import Canyon, convective_velocity, urban_canyon
from streamjax.core.settings import resolve
from streamjax.physics import unified_exchange as ue
from streamjax.solve.facet_coupling import (
    CoupledFacets, _energy_converged, _evaluate_facets, _prepare, _with_column_resistances, column_object_winds,
)
from streamjax.solve.facet_stability import select_sensible_side, stability_step
from streamjax.solve.node_balance import GroundEnv, LeafFacet, ShellEnv, WallEnv


# 区分街谷内参与换热的各类城市表面。
class UrbanRole(IntEnum):
    OTHER = 0
    ROAD = 1
    WALL = 2
    ROOF = 3
    CANOPY = 4


class FacetUrbanBoundary(NamedTuple):
    """Canyon inputs. ``footprint_area`` (m²) is the scene footprint of the scene-mean H for w* (None: road area /
    (1 − λp)); ``air_pressure`` (hPa, None = 1013.25) sets ν for the road kB⁻¹."""
    canyon: Canyon
    role: jax.Array
    facet_area: jax.Array
    heat_side: jax.Array
    reference_height: jax.Array
    wind: jax.Array
    air_density: jax.Array
    air_temperature: jax.Array
    footprint_area: jax.Array | None = None
    air_pressure: jax.Array | None = None


# 将街谷空气状态、换热系数与能量和稳定度解一同传递。
class _CanyonStep(NamedTuple):
    air: jax.Array
    coefficient: jax.Array
    energy: object
    stability: object
    inverse_l: jax.Array | None


def urban_object_mask(role):
    """Object facets whose wind follows the column profile (urban walls and roofs use the canyon / roof wind)."""
    role = jnp.asarray(role)
    return (role != UrbanRole.WALL) & (role != UrbanRole.ROOF)


# 扩展掩码维度后只替换选中的场值。
def _mask_field(field, mask, value):
    field = jnp.asarray(field)
    if field.ndim == 0:
        field = jnp.broadcast_to(field, mask.shape)
    shape = mask.shape + (1,) * (field.ndim - 1)
    value = jnp.broadcast_to(value, mask.shape).reshape(shape)
    return jnp.where(mask.reshape(shape), value, field).astype(jnp.result_type(field, float))


# 仅更新掩码选中的参考气温。
def _replace_air(air, mask, temperature):
    return air._replace(reference_temperature=_mask_field(air.reference_temperature, mask, temperature))


# 按街谷角色选择街谷内或外部空气边界。
def _replace_boundary(case, role, canyon_air, ambient_air, exchange):
    canopy_role = role == UrbanRole.CANOPY
    if isinstance(case, GroundEnv):
        road = role == UrbanRole.ROAD
        # 路面：对数律 + Kanda kB⁻¹（风 U_can），参考温度为街谷气温
        return case._replace(
            air=_replace_air(case.air, road | canopy_role, canyon_air),
            sensible_override=_mask_field(case.sensible_override, road, exchange.road),
        )

    body = case.body
    if isinstance(case, LeafFacet):
        return case._replace(body=body._replace(air=_replace_air(body.air, canopy_role, canyon_air)))
    wall = role == UrbanRole.WALL
    roof = role == UrbanRole.ROOF
    urban = wall | roof
    # 墙 / 屋面：逐面元 DOE-2（V = U_can / 屋顶风），不用覆盖系数
    wind = jnp.maximum(jnp.where(wall, exchange.canyon_wind, exchange.roof_wind), ue.C.min_wind)
    return case._replace(body=body._replace(
        air=_replace_air(body.air, urban, jnp.where(wall, canyon_air, ambient_air)),
        sensible_override=_mask_field(body.sensible_override, urban, 0.0),
        wind=_mask_field(body.wind, urban, wind),
    ))


# 将街谷边界条件应用到各面元批次。
def _canyon_batches(batches, role, canyon_air, ambient_air, exchange):
    # 同步替换向阳与阴影算例的城市边界。
    def update(batch):
        options = role[batch.indices], canyon_air, ambient_air, exchange
        return batch._replace(sunlit=_replace_boundary(batch.sunlit, *options),
                              shaded=_replace_boundary(batch.shaded, *options))
    return tuple(map(update, batches))


# 整理屋面风、街谷风和出口、路面交换项。
class _UrbanExchange(NamedTuple):
    roof_wind: jax.Array
    canyon_wind: jax.Array
    outlet: jax.Array
    road: jax.Array


def _object_properties(batches, count, dtype):
    """Per-facet DOE-2 inputs of non-leaf objects: cosΣ, R_f, convectiveScale and exchanging faces."""
    cos = jnp.zeros((count,), dtype)
    rough = jnp.full((count,), ue.C.roughness_medium_rough, dtype)
    scale = jnp.ones((count,), dtype)
    faces = jnp.full((count,), 2.0, dtype)
    for batch in batches:
        case = batch.sunlit
        if not isinstance(case, (ShellEnv, WallEnv)):
            continue
        idx = batch.indices
        fit = lambda value: jnp.broadcast_to(jnp.asarray(value, dtype=dtype), idx.shape)
        cos = cos.at[idx].set(fit(case.body.cos_tilt))
        rough = rough.at[idx].set(fit(case.body.roughness))
        scale = scale.at[idx].set(fit(case.body.convective_scale))
        single = jnp.ones(idx.shape, bool) if isinstance(case, WallEnv) else fit(case.water) != 0
        faces = faces.at[idx].set(jnp.where(single, 1.0, 2.0).astype(dtype))
    return cos, rough, scale, faces


def couple_canyon(boundary, batches, sunlit_fraction, temperature, inverse_l, evaluate, *,
                  iterations=None, sweep=None, settings=None):
    """Wrap one prepared FacetEB node in the native canyon sensible-heat closure.

    evaluate(batches, start_temperature, start_inverse_l, gust) solves a fixed canyon boundary at the scene w*
    ``gust`` and returns energy, optional column stability and 1/L.
    """
    s = resolve("fe", settings, ("fe",), "couple_canyon")
    count = s["control.urban_feedback_iterations"] if iterations is None else iterations
    if count < 0:
        raise ValueError("urban iterations must be nonnegative")
    dtype = temperature.dtype
    role = jnp.asarray(boundary.role)
    area = jnp.asarray(boundary.facet_area, dtype=dtype)
    side = jnp.asarray(boundary.heat_side, dtype=jnp.int32)
    if role.shape != temperature.shape[1:2] or area.shape != role.shape or side.shape != role.shape:
        raise ValueError("urban role, face area and heat side need one entry per facet")
    road = role == UrbanRole.ROAD
    wall = role == UrbanRole.WALL
    road_weight = jnp.where(road, area, 0.0)
    wall_weight = jnp.where(wall, area, 0.0)
    road_area = jnp.sum(road_weight)
    rho = jnp.asarray(boundary.air_density, dtype=dtype)
    rho_cp = rho * s["const.cp_air"]
    ambient = jnp.asarray(boundary.air_temperature, dtype=dtype)
    pressure = 1013.25 if boundary.air_pressure is None else boundary.air_pressure
    viscosity = ue.air_kinematic_viscosity(ambient, jnp.asarray(pressure, dtype=dtype) * 100.0, xp=jnp)
    canyon = boundary.canyon
    facet = jnp.arange(role.size)
    lit = sunlit_fraction[facet, side]
    cos, rough, scale, faces = _object_properties(batches, role.size, dtype)
    if boundary.footprint_area is None:
        plan_fraction = 0.3 if canyon.plan_area_index is None else canyon.plan_area_index
        footprint = road_area / jnp.maximum(1.0 - plan_fraction, 1.0e-3)
    else:
        footprint = jnp.asarray(boundary.footprint_area, dtype=dtype)

    # 按指定精度取出当前街谷交换量。
    def exchange_at(wstar):
        u_eff = ue.effective_wind(boundary.wind, wstar, xp=jnp)
        ex = urban_canyon(canyon, boundary.reference_height, u_eff, rho_cp, viscosity=viscosity, settings=s)
        return _UrbanExchange(*(jnp.asarray(value, dtype=dtype)
                                for value in (ex.roof_wind, ex.canyon_wind, ex.outlet, ex.road)))

    # 在当前边界下求解能量和稳定度并保留街谷状态。
    def solve(air, wstar, start, inverse):
        active = _canyon_batches(batches, role, air, ambient, exchange_at(wstar))
        return _CanyonStep(air, wstar, *evaluate(active, start, inverse, wstar))

    # 给出新气温、对流速度和气温闭合偏差。
    def boundary_update(temperatures, sensible, old_air, old_wstar):
        lit_t, shaded_t = temperatures[:, facet, side]
        mixed_temperature = lit * lit_t + (1.0 - lit) * shaded_t
        ex = exchange_at(old_wstar)
        # 各墙面元在上一街谷气温下的 DOE-2 系数（含 convectiveScale、面数）
        g = scale * faces * doe2(mixed_temperature - old_air, cos, jnp.maximum(ex.canyon_wind, ue.C.min_wind), rough)
        conductance = jnp.where(road, ex.road, jnp.where(wall, g, 0.0))
        weight = road_weight + wall_weight
        top = road_area * ex.outlet
        total = top + jnp.sum(weight * conductance)
        mixed = (top * ambient + jnp.sum(weight * conductance * mixed_temperature)) / jnp.where(total > 0.0, total, 1.0)
        air = jnp.where(total > 0.0, mixed, ambient)
        mean_h = jnp.where(footprint > 0.0, jnp.sum(area * sensible) / jnp.where(footprint > 0.0, footprint, 1.0), 0.0)
        proposed = convective_velocity(mean_h, rho, ambient, settings=s)
        wstar = old_wstar + s["control.stability_relaxation"] * (proposed - old_wstar)
        air_defect = jnp.abs(air - old_air) / s["tol.urban_air_temperature"]
        return air.astype(dtype), wstar.astype(dtype), air_defect

    # 按受光比例混合两种状态指定侧的显热。
    def heating(first, second):
        return lit * first.flux.h[facet, side] + (1.0 - lit) * second.flux.h[facet, side]

    zero_gust = jnp.zeros((), dtype)
    if sweep is not None:
        # 在候选温度和稳定度下执行一次耦合扫描。
        def evaluate_at(t, inv, warm, air, wstar, advance):
            active = _canyon_batches(batches, role, air, ambient, exchange_at(wstar))
            return sweep(active, t, inv, warm, advance, wstar)

        # facetrtcore seeds the canyon with this node's remapped temperatures
        # and a zero sensible-heat buffer. Each subsequent update uses the new
        # temperatures together with the flux just evaluated at the old state.
        initial_air, initial_w, initial_defect = boundary_update(temperature, jnp.zeros_like(area), ambient, zero_gust)
        start = (temperature, inverse_l, initial_air, initial_w, initial_defect, jnp.zeros((), dtype),
                 evaluate_at(temperature, inverse_l, None, initial_air, initial_w, True))

        # 同步推进温度、稳定度及街谷边界并记录最大温差。
        def advance(state):
            t, inv, air, wstar, _, _, (lw, first, second, stability) = state
            new_t = jnp.stack((first.temperature, second.temperature)).astype(t.dtype)
            new_inv = inv if stability is None else stability.inverse_l.astype(inv.dtype)
            new_air, new_w, defect = boundary_update(new_t, heating(first, second), air, wstar)
            fields = evaluate_at(new_t, new_inv, lw.radiosity, new_air, new_w, True)
            return new_t, new_inv, new_air, new_w, defect, jnp.max(jnp.abs(new_t - t)), fields

        # 达到停止条件后保持整个迭代状态。
        def engine_step(_, state):
            _, first, second, _ = state[-1]
            stop = (state[4] <= 1.0) & _energy_converged(first, second, s)
            return lax.cond(stop, lambda x: x, advance, state)

        t, inv, air, wstar, defect, step, fields = lax.fori_loop(0, count, engine_step, start)
        lw, first, second, stability = evaluate_at(t, inv, fields[0].radiosity, air, wstar, False)
        good = (defect <= 1.0) & _energy_converged(first, second, s)
        result = CoupledFacets(t, lw, first._replace(temperature=t[0]), second._replace(temperature=t[1]), step, good)
        if stability is not None:
            stability = stability._replace(convective_velocity=wstar)
        return result, stability, inv

    # 以街谷气温和对流速度的不动点偏差构造方程。
    def residual(x):
        state = solve(x[0], x[1], temperature, inverse_l)
        heat = heating(state.energy.sunlit, state.energy.shaded)
        air, wstar, _ = boundary_update(state.energy.temperature, heat, x[0], x[1])
        return x - jnp.stack((air, wstar))

    initial = jnp.stack((ambient, zero_gust))
    tol = jnp.maximum(s["tol.coupling_exact"], 4 * jnp.finfo(dtype).eps * jnp.max(jnp.abs(initial)))

    # 迭代到停止条件满足并提取不动点。
    def fixed_point(fn, x):
        # 更新猜测并重算该点的方程值。
        def step(state):
            i, current, defect = state
            new = current - defect
            return i + 1, new, fn(new)
        stop = lambda state: (state[0] < count) & (jnp.max(jnp.abs(state[2])) > tol)
        return lax.while_loop(stop, step, (0, x, fn(x)))[1]

    # 解线性系统得到街谷耦合的切向响应。
    def tangent(matvec, b):
        matrix = jax.vmap(matvec)(jnp.eye(2, dtype=dtype)).T
        return jnp.linalg.solve(matrix, b)

    x = lax.custom_root(residual, initial, fixed_point, tangent)
    result = solve(x[0], x[1], temperature, inverse_l)
    heat = heating(result.energy.sunlit, result.energy.shaded)
    air, wstar, _ = boundary_update(result.energy.temperature, heat, x[0], x[1])
    converged = result.energy.converged & (jnp.max(jnp.abs(x - jnp.stack((air, wstar)))) <= tol)
    result = jax.tree.map(lambda v: jnp.where(converged, v, lax.stop_gradient(v)), result)
    return result.energy._replace(converged=converged), result.stability, result.inverse_l


def canyon_engine_sweep(graph, prepared, node, leaf_method, relaxation, settings, role=None):
    """Build a single energy evaluation for synchronized canyon, temperature and column updates.

    The returned ``evaluate(records, t, inverse_l, warm, advance, gust)`` uses the scene w* ``gust`` for the column
    aero and the object winds (urban walls and roofs, ``role``, keep the canyon / roof wind).
    """
    fraction = prepared.sunlit_fraction
    indices, rho, tau, _ = _prepare(prepared.batches, len(fraction), prepared.temperature)
    boundary = node.boundary
    if boundary is not None:
        enabled = jnp.asarray(settings["method.stabilityCorrection"] if boundary.enabled is None else boundary.enabled)
        masks = tuple(jnp.broadcast_to(jnp.asarray(mask, bool), (len(fraction),))
                      for mask in (boundary.leaf_aero_mask, boundary.ground_aero_mask))
        object_mask = True if role is None else urban_object_mask(role)

    # 返回长波、两种光照状态及稳定度诊断。
    def evaluate(records, t, inv, warm, advance, gust=0.0):
        if boundary is not None:
            cols = boundary.columns
            # 2026-12-08 公式统一收尾（规范 §1.3）：街谷路径的冠层柱 aero 也用场景 w*（引擎 effectiveWind()）
            aero = canopy(boundary.reference_height, boundary.wind, cols.height, cols.lai, cols.leaf_width,
                          inv, gust_speed=jnp.asarray(gust)[..., None], settings=settings)
            objects = None
            if boundary.facet_height_above_ground is not None:
                objects = column_object_winds(cols, boundary.facet_column, boundary.facet_height_above_ground,
                                              boundary.reference_height, boundary.wind, gust, inv, object_mask,
                                              settings=settings)
            records = _with_column_resistances(records, boundary.facet_column, aero, *masks, enabled, objects)
        lw, first, second = _evaluate_facets(graph, records, indices, rho, tau, fraction.ravel(), node.sky,
                                             t, warm, "engine", leaf_method, relaxation, settings)
        stability = None
        if boundary is not None:
            sensible = jnp.stack((first.flux.h, second.flux.h), axis=-1)
            heat, part = select_sensible_side(sensible, fraction, boundary.heat_side)
            stability = stability_step(inv, heat, part, boundary.facet_area, boundary.facet_column, cols,
                                       boundary.reference_height, boundary.wind, boundary.air_density,
                                       boundary.air_temperature, current_aero=aero, enabled=enabled,
                                       advance=advance, gust_speed=gust, settings=settings)
        return lw, first, second, stability

    return evaluate
