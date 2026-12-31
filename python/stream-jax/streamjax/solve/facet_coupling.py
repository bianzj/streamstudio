"""Fixed-graph longwave coupling of FacetEB's sunlit and shaded node balances."""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from streamjax.aero.resistance import FacetColumnProfile, canopy, facet_column_profile, object_wind
from streamjax.core.settings import resolve
from streamjax.physics import unified_exchange as ue
from streamjax.radiation.facet_graph import Transfer, _solve_linear, longwave_transfer
from streamjax.solve.facet_stability import FacetColumns, FacetStabilityStep, select_sensible_side, stability_step
from streamjax.solve.node_balance import GroundEnv, LeafFacet, NodeResult, ShellEnv, WallEnv, ground, leaf_flux, shell, wall
from streamjax.solve.relaxation import relaxation as temperature_relaxation


class FacetBatch(NamedTuple):
    """Facet indices and matching F2 records with a leading batch-member axis.

    Each batch has one F2 class and, for leaves, one static photosynthetic
    pathway. pack_facets builds a disjoint partition in scene order. Callers
    constructing batches directly must supply a permutation of all facet
    indices across the batches; the traced solver checks only their total size.
    """
    indices: jnp.ndarray
    sunlit: GroundEnv | LeafFacet | ShellEnv | WallEnv
    shaded: GroundEnv | LeafFacet | ShellEnv | WallEnv


class CoupledFacets(NamedTuple):
    """Two-state temperatures, longwave transfer, side fluxes and convergence."""
    temperature: jnp.ndarray                  # [state, facet, side]
    radiation: Transfer                       # [oriented side]
    sunlit: NodeResult                         # [facet, side]
    shaded: NodeResult
    maximum_step: jnp.ndarray
    converged: jnp.ndarray


_KERNELS = {GroundEnv: ground, LeafFacet: leaf_flux, ShellEnv: shell, WallEnv: wall}


def pack_facets(sunlit, shaded) -> tuple[FacetBatch, ...]:
    """Group two host sequences, using engine facet order as the scatter index."""
    if len(sunlit) != len(shaded):
        raise ValueError("expected sunlit and shaded records for the same facets")
    groups = {}
    for index, (lit, shade) in enumerate(zip(sunlit, shaded)):
        kind = type(lit)
        if kind is not type(shade) or kind not in _KERNELS:
            raise TypeError("sunlit and shaded records must use the same F2 facet class")
        c4 = lit.params.c4 if kind is LeafFacet else None
        if kind is LeafFacet and c4 != shade.params.c4:
            raise ValueError("a facet must use the same leaf pathway in both states")
        groups.setdefault((kind, c4), []).append((index, _normalize(lit), _normalize(shade)))

    result = []
    for entries in groups.values():
        index, left, right = zip(*entries)
        first = jax.tree.map(lambda *x: jnp.stack(x), *left)
        second = jax.tree.map(lambda *x: jnp.stack(x), *right)
        result.append(FacetBatch(jnp.asarray(index, dtype=jnp.int32), first, second))
    return tuple(result)


# 将单值或两侧输入统一为长度二的侧轴。
def _as_sides(x):
    return jnp.broadcast_to(x, (2,))


# 按耦合求解器要求整理算例的物体字段。
def _normalize(case):
    if isinstance(case, GroundEnv):
        return jax.tree.map(_as_sides, case)._replace(back_side=case.back_side)
    body = case.body._replace(radiation=jax.tree.map(_as_sides, case.body.radiation))
    if isinstance(case, LeafFacet):
        return case._replace(body=body, state_par=_as_sides(case.state_par))
    return case._replace(body=body)


# 兼容地表直接持有和物体嵌套持有的辐射记录。
def _radiation(case):
    return case.radiation if isinstance(case, GroundEnv) else case.body.radiation


# 按两侧布局取出算例温度。
def _temperature(case):
    value = case.temperature if isinstance(case, GroundEnv) else case.body.temperature
    return _as_sides(value)


# 按全局索引将各批次结果逐字段还原。
def _scatter(indices, group_values):
    # 先合并各组，再按原面元编号写回。
    def field(*parts):
        flat = jnp.concatenate(parts)
        return jnp.zeros_like(flat).at[indices].set(flat)
    return jax.tree.map(field, *group_values)


# 按批次顺序拼接面元编号。
def _facet_indices(batches, facets):
    if not batches or sum(batch.indices.size for batch in batches) != facets:
        raise ValueError("batches must cover the graph's facets")
    return jnp.concatenate([batch.indices for batch in batches])


# 从向阳算例取热红外属性并按场景顺序还原。
def _tir_optics(indices, batches):
    # 分别提取两侧的热反射率和透射率。
    def optics(case):
        rad = _radiation(case)
        return _as_sides(rad.rho_tir), _as_sides(rad.tau_tir)

    return _scatter(indices, [jax.vmap(optics)(batch.sunlit) for batch in batches])


def facet_tir_optics(batches, facets):
    """Return per-side reflectance and transmittance in the graph's facet order."""
    return _tir_optics(_facet_indices(batches, facets), batches)


# 准备面元编号、展平的热光学量及初始温度。
def _prepare(batches, facets, initial_temperature):
    indices = _facet_indices(batches, facets)
    rho, tau = _tir_optics(indices, batches)
    if initial_temperature is None:
        start = jnp.stack((
            _scatter(indices, [jax.vmap(_temperature)(batch.sunlit) for batch in batches]),
            _scatter(indices, [jax.vmap(_temperature)(batch.shaded) for batch in batches]),
        ))
    else:
        start = jnp.asarray(initial_temperature)
        if start.shape != (2, facets, 2):
            raise ValueError("initial_temperature requires shape (2, facets, 2)")
    dtype = jnp.result_type(start, rho, tau, jnp.asarray(1.0).dtype)
    return indices, rho.reshape(-1), tau.reshape(-1), start.astype(dtype)


# 把当前耦合边界写回局地算例。
def _boundary(case, temperature, incident):
    if isinstance(case, GroundEnv):
        return case._replace(temperature=temperature, radiation=case.radiation._replace(lw_in=incident))
    body = case.body._replace(temperature=temperature[0], radiation=case.body.radiation._replace(lw_in=incident))
    return case._replace(body=body)


# 按物理类别计算节点结果并恢复全局顺序。
def _evaluate_state(batches, indices, temperature, incident, which, mode, method, relax, s):
    groups = []
    for batch in batches:
        cases = batch.sunlit if which == 0 else batch.shaded
        kernel = _KERNELS[type(cases)]

        # 以当前求解模式及松弛参数调用单节点内核。
        def one(case, t, longwave):
            case = _boundary(case, t, longwave)
            if isinstance(case, LeafFacet):
                return kernel(case, method=method, mode=mode, relax=relax, settings=s)
            return kernel(case, mode=mode, relax=relax, settings=s)

        groups.append(jax.vmap(one)(cases, temperature[batch.indices], incident[batch.indices]))
    return _scatter(indices, groups)


# 同时检查失败比例、无效值及等效温差。
def _energy_converged(sunlit, shaded, s):
    r = jnp.stack((sunlit.residual, shaded.residual))
    d = jnp.stack((sunlit.response, shaded.response))
    invalid = ~jnp.isfinite(r) | ~jnp.isfinite(d)
    violated = invalid | (jnp.abs(r) >= s["tol.energy_residual"])
    fraction = jnp.mean(jnp.any(violated, axis=(0, 2)))
    equivalent = jnp.max(jnp.abs(r) / jnp.maximum(s["limit.newton_denominator_min"], d))
    return ((fraction < s["tol.failing_facet_fraction"]) & ~jnp.any(invalid)
            & (equivalent <= s["tol.equivalent_temperature"]))


def side_fractions(sunlit_fraction, facets):
    """Return [facet, side] from a scalar, one value per facet, or a facet-major pair per facet.

    The flat pair form has length 2 * facets, with side 0 followed by side 1.
    A vector of length facets always supplies one value shared by that facet's sides.
    """
    fraction = jnp.asarray(sunlit_fraction)
    if fraction.shape == (facets,):
        fraction = fraction[:, None]
    elif fraction.shape == (2 * facets,):
        fraction = fraction.reshape((facets, 2))
    elif fraction.ndim and fraction.shape != (facets, 2):
        raise ValueError("sunlit fractions must be scalar or shaped (facets,), (2 * facets,), or (facets, 2)")
    return jnp.broadcast_to(fraction, (facets, 2))


# 确定允许的辐射与温度耦合迭代次数。
def _coupling_budget(mode, iterations, s):
    if mode not in ("engine", "exact"):
        raise ValueError(f"unknown FacetEB coupling mode {mode!r}")
    key = "control.max_iterations" if mode == "engine" else "control.coupling_exact_max_iterations"
    count = s[key] if iterations is None else iterations
    if count < 0:
        raise ValueError("coupling iterations must be nonnegative")
    return count


# 更新长波后分别求向阳和阴影能量平衡。
def _evaluate_facets(graph, batches, indices, rho, tau, fraction, sky, t, warm, mode, leaf_method, relaxation, s):
    lw = longwave_transfer(graph, rho, tau, t[0].reshape(-1), t[1].reshape(-1), fraction, sky,
                           initial=warm, mode=mode, settings=s)
    incident = lw.incident.reshape(t.shape[1:])
    first = _evaluate_state(batches, indices, t[0], incident, 0, mode, leaf_method, relaxation, s)
    second = _evaluate_state(batches, indices, t[1], incident, 1, mode, leaf_method, relaxation, s)
    return lw, first, second


def couple(graph, batches, sunlit_fraction, sky, *, leaf_method=None, mode="engine", iterations=None, relaxation=None,
           initial_temperature=None, initial_radiosity=None, stop_when_converged=True,
           variant="fe", settings=None) -> CoupledFacets:
    """Couple longwave transfer and temperature at fixed shortwave, gas and history inputs.

    Input batches contain pre-resolved aerodynamic and urban boundary
    coefficients. The engine scheme alternates Jacobi and damped F2 updates.
    The exact scheme attaches the implicit derivative of the joint fixed point,
    and can be used inside a separate host boundary feedback loop. Iteration
    counts are static. Disable stop_when_converged for fixed-budget engine
    replays such as G2a.
    """
    s = resolve(variant, settings, ("fe",), "couple")
    count = _coupling_budget(mode, iterations, s)
    facets = graph.denominator.size // 2
    indices, rho, tau, start = _prepare(batches, facets, initial_temperature)
    fraction = side_fractions(sunlit_fraction, facets).reshape(-1)

    # 用当前温度与长波初值评价整组面元。
    def evaluate(t, warm):
        return _evaluate_facets(graph, batches, indices, rho, tau, fraction, sky, t, warm,
                                mode, leaf_method, relaxation, s)

    if mode == "engine":
        return _couple_engine(evaluate, start, initial_radiosity, count, stop_when_converged, s)
    damping = temperature_relaxation(relaxation, settings=s)
    return _couple_exact(evaluate, start, initial_radiosity, count, damping, s)


# 按引擎迭代规则组装温度、辐射和双状态诊断。
def _couple_engine(evaluate, start, initial_radiosity, count, stop_when_converged, s):
    radiation, lit, shade = evaluate(start, initial_radiosity)
    state = start, radiation, lit, shade, jnp.zeros((), start.dtype)

    # 按迭代控制条件决定是否继续耦合。
    def step(_, state):
        # 记录候选温度和相对上一轮的最大变化。
        def update(current):
            t, lw, first, second, _ = current
            proposed = jnp.stack((first.temperature, second.temperature)).astype(t.dtype)
            result = evaluate(proposed, lw.radiosity)
            return proposed, *result, jnp.max(jnp.abs(proposed - t))

        if stop_when_converged:
            return lax.cond(_energy_converged(state[2], state[3], s), lambda current: current, update, state)
        return update(state)

    temperature, radiation, _, _, step = lax.fori_loop(0, count, step, state)
    radiation, lit, shade = evaluate(temperature, radiation.radiosity)
    good = _energy_converged(lit, shade, s)
    return CoupledFacets(temperature, radiation, lit._replace(temperature=temperature[0]),
                         shade._replace(temperature=temperature[1]), step, good)


# 将前向根查找与隐式切向系统关联起来。
def _implicit_coupling_root(residual, initial, count, damping, s):
    tolerance = s["tol.coupling_exact"]

    # 在给定初值上迭代并返回最终根。
    def solve(function, start):
        # 剩余预算充足且最大偏差超限时继续。
        def active(state):
            i, _, delta = state
            return (i < count) & (jnp.max(jnp.abs(delta)) > tolerance)

        # 推进不动点并重新计算偏差。
        def update(state):
            i, t, delta = state
            new = t - damping * delta
            return i + 1, new, function(new)

        return lax.while_loop(active, update, (jnp.int32(0), start, function(start)))[1]

    # 向正向与伴随求导提供相应的线性求解。
    def tangent_solve(matvec, rhs):
        # 从零初值按切向容差和迭代上限求解。
        def linear_solve(operator, value):
            return _solve_linear(operator, value, jnp.zeros_like(value),
                                 s["control.coupling_tangent_max_iterations"], s["tol.coupling_tangent"], damping)[0]
        return lax.custom_linear_solve(matvec, rhs, linear_solve, transpose_solve=linear_solve)

    return lax.custom_root(residual, initial, solve, tangent_solve)


# 根据精确耦合根组装场景解与一致性诊断。
def _couple_exact(evaluate, initial, warm, count, damping, s):
    # 比较候选温度和两类光照算例给出的温度。
    def residual(t):
        _, first, second = evaluate(t, warm)
        return t - jnp.stack((first.temperature, second.temperature)).astype(t.dtype)

    t = _implicit_coupling_root(residual, initial, count, damping, s)
    radiation, lit, shade = evaluate(t, warm)
    final = jnp.stack((lit.temperature, shade.temperature))
    discrepancy = jnp.max(jnp.abs(t - final))
    good = ((discrepancy <= s["tol.coupling_exact"]) & radiation.converged
            & jnp.all(lit.converged) & jnp.all(shade.converged))
    solution = jax.tree.map(lambda x: jnp.where(good, x, lax.stop_gradient(x)), (t, radiation, lit, shade))
    return CoupledFacets(*solution, discrepancy, good)

# 按适用的表面类型替换空气动力阻抗。
def _replace_resistances(case, leaf_ra, soil_ra, leaf_mask, ground_mask, enabled, objects=None):
    # 只替换掩码覆盖的条目，同时兼容尾部维度。
    def insert(field, values, mask):
        field = jnp.asarray(field)
        if field.ndim == 0:
            field = jnp.broadcast_to(field, mask.shape)
        trailing = (1,) * (field.ndim - 1)
        return jnp.where(mask.reshape((-1, *trailing)), values.reshape((-1, *trailing)), field)

    if isinstance(case, LeafFacet):
        ra = insert(case.leaf_aero_resistance, leaf_ra, leaf_mask)
        return case._replace(leaf_aero_resistance=ra)
    if isinstance(case, GroundEnv):
        ra = insert(case.aero_resistance, soil_ra, ground_mask)
        use_most = insert(case.stability_correction, jnp.broadcast_to(enabled, ground_mask.shape), ground_mask)
        return case._replace(aero_resistance=ra, stability_correction=use_most)
    if objects is not None and isinstance(case, (ShellEnv, WallEnv)):
        # 2026-12-08 公式统一收尾（规范 §1.7、§1.19）：非叶物体 V = 柱廓线换到面心高度的局地风，水面为参考有效风 U_eff；
        # 水面 ψ 用所在柱的 1/L（facetrtcore.cpp updateObjectExchange）
        local, reference, inverse, mask = objects
        water = jnp.broadcast_to(jnp.asarray(case.water if isinstance(case, ShellEnv) else False) != 0, mask.shape)
        body = case.body
        wind = insert(body.wind, jnp.where(water, reference, local).astype(jnp.result_type(body.wind, float)), mask)
        inverse_l = insert(body.inverse_l, inverse.astype(jnp.result_type(body.inverse_l, float)), mask)
        return case._replace(body=body._replace(wind=wind, inverse_l=inverse_l))
    return case


def _with_column_resistances(batches, facet_column, aero, leaf_mask, ground_mask, enabled, objects=None):
    """Insert column leaf/soil resistances; ``objects`` = per-facet (V at the face, U_eff, column 1/L, mask) for
    non-leaf objects (None keeps the supplied object wind)."""
    updated = []
    for batch in batches:
        indices = batch.indices
        column = facet_column[indices]
        la = aero.leaf_resistance[column]
        ga = aero.soil_resistance[column]
        local = None if objects is None else tuple(jnp.broadcast_to(value, facet_column.shape)[indices]
                                                    for value in objects)
        options = (la, ga, leaf_mask[indices], ground_mask[indices], enabled, local)
        updated.append(batch._replace(sunlit=_replace_resistances(batch.sunlit, *options),
                                      shaded=_replace_resistances(batch.shaded, *options)))
    return tuple(updated)


def column_object_winds(columns: FacetColumns, facet_column, height_above_ground, reference_height, wind, gust,
                        inverse_l, mask=True, *, settings=None):
    """Per-facet (V, U_eff, column 1/L, mask) for :func:`_with_column_resistances` (规范 §1.7, §1.19).

    ``height_above_ground`` is the facet-centroid height above its column ground (m); ``mask`` marks the object
    facets whose wind follows the column profile (urban walls and roofs use the canyon/roof wind instead).
    """
    profile = facet_column_profile(reference_height, columns.height, columns.lai, settings=settings)
    column = jnp.asarray(facet_column, dtype=jnp.int32)
    per_facet = FacetColumnProfile(*(jnp.asarray(value)[..., column] for value in profile))
    inverse = jnp.broadcast_to(jnp.asarray(inverse_l), jnp.shape(columns.height))[..., column]
    local = object_wind(wind, gust, per_facet, height_above_ground, inverse, settings=settings)
    reference = jnp.broadcast_to(ue.effective_wind(wind, gust, xp=jnp), local.shape)
    return local, reference, inverse, jnp.broadcast_to(jnp.asarray(mask, dtype=bool), local.shape)


def couple_with_stability(graph, batches, sunlit_fraction, sky, columns: FacetColumns, facet_column, heat_side,
                          facet_area, reference_height, wind, rho, air_temperature, initial_inverse_l,
                          *, enabled=None, leaf_aero_mask=True, ground_aero_mask=True, leaf_method=None,
                          mode="engine", iterations=None, relaxation=None, initial_temperature=None,
                          initial_radiosity=None, stop_when_converged=True, facet_height_above_ground=None,
                          object_wind_mask=True, gust_speed=None, variant="fe",
                          settings=None) -> tuple[CoupledFacets, FacetStabilityStep]:
    """Couple two-state facet temperatures, fixed-graph longwave and column stability.

    Facet metadata use graph facet order. Heat_side is the representative
    orientation (0 or 1) for each facet; the area must be in m². Column fields
    and 1/L use their common column order. The two masks allow individual
    leaf/ground facets to retain supplied resistance. Urban references and
    sensible-coefficient overrides remain attached to the inputs.

    ``facet_height_above_ground`` (m, one per facet) enables the engine's object wind: non-leaf objects selected by
    ``object_wind_mask`` take V from their column profile at the face-centre height, water the reference U_eff and
    the column 1/L (规范 §1.7, §1.19). ``gust_speed`` fixes the scene w* (the canyon closure supplies it); otherwise
    w* is iterated here from the scene-mean H.
    """
    s = resolve(variant, settings, ("fe",), "couple_with_stability")
    count = _coupling_budget(mode, iterations, s)
    facets = graph.denominator.size // 2
    indices, rt, tau, start = _prepare(batches, facets, initial_temperature)
    fraction = side_fractions(sunlit_fraction, facets)
    facet_column = jnp.asarray(facet_column, dtype=jnp.int32)
    heat_side = jnp.asarray(heat_side)
    if facet_column.shape != (facets,) or heat_side.shape != (facets,) or jnp.shape(facet_area) != (facets,):
        raise ValueError("facet_column, heat_side and facet_area must have one entry per facet")
    if jnp.ndim(columns.area) != 1 or not jnp.size(columns.area):
        raise ValueError("column footprint areas must be a nonempty column vector")
    if facet_height_above_ground is not None and jnp.shape(facet_height_above_ground) != (facets,):
        raise ValueError("facet_height_above_ground must have one entry per facet")
    l0 = jnp.broadcast_to(jnp.asarray(initial_inverse_l, dtype=start.dtype), jnp.shape(columns.area))
    leaf_mask, ground_mask = (jnp.broadcast_to(jnp.asarray(mask, dtype=bool), (facets,))
                              for mask in (leaf_aero_mask, ground_aero_mask))
    enabled = jnp.asarray(s["method.stabilityCorrection"] if enabled is None else enabled, dtype=bool)
    fixed_gust = gust_speed

    # 同时评价长波、两套节点平衡和气柱稳定度。
    def evaluate(t, inverse_l, warm, *, advance, gust=0.0):
        if fixed_gust is not None:
            gust = fixed_gust
        # 2026-12-08 公式统一（规范 §1.3）：aero 用上一次求值的场景 w*（U_eff = hypot(U, w*)）
        aero = canopy(reference_height, wind, columns.height, columns.lai, columns.leaf_width, inverse_l,
                      gust_speed=jnp.asarray(gust)[..., None], settings=s)
        objects = None
        if facet_height_above_ground is not None:
            objects = column_object_winds(columns, facet_column, facet_height_above_ground, reference_height, wind,
                                          gust, inverse_l, object_wind_mask, settings=s)
        active = _with_column_resistances(batches, facet_column, aero, leaf_mask, ground_mask, enabled, objects)
        lw, first, second = _evaluate_facets(graph, active, indices, rt, tau, fraction.reshape(-1), sky, t, warm,
                                             mode, leaf_method, relaxation, s)
        sensible = jnp.stack((first.flux.h, second.flux.h), axis=-1)
        heat, sunlit = select_sensible_side(sensible, fraction, heat_side)
        stability = stability_step(inverse_l, heat, sunlit, facet_area, facet_column, columns, reference_height,
                                   wind, rho, air_temperature, current_aero=aero, enabled=enabled,
                                   advance=advance, gust_speed=gust, settings=s)
        if fixed_gust is not None:
            stability = stability._replace(convective_velocity=jnp.asarray(fixed_gust, dtype=jnp.result_type(float)))
        return lw, first, second, stability

    if mode == "engine":
        return _stability_engine(evaluate, start, l0, initial_radiosity, count, stop_when_converged, s)
    damping = temperature_relaxation(relaxation, settings=s)
    return _stability_exact(evaluate, start, l0, initial_radiosity, count, damping, reference_height, enabled, s,
                            solve_gust=fixed_gust is None)


# 按引擎流程返回面元与稳定度的耦合结果。
def _stability_engine(evaluate, start, l0, warm, count, stop_when_converged, s):
    state = (start, l0, *evaluate(start, l0, warm, advance=True), jnp.zeros((), start.dtype))

    # 按外层控制条件决定是否更新稳定度。
    def iteration(_, state):
        # 同步更新温度和逆奥布霍夫长度，记录最大温差。
        def update(current):
            t, inverse_l, lw, sunlit, shaded, next_stability, _ = current
            next_t = jnp.stack((sunlit.temperature, shaded.temperature)).astype(t.dtype)
            next_inverse = next_stability.inverse_l.astype(inverse_l.dtype)
            radiation, first, second, stability = evaluate(next_t, next_inverse, lw.radiosity, advance=True,
                                                           gust=next_stability.convective_velocity)
            return next_t, next_inverse, radiation, first, second, stability, jnp.max(jnp.abs(next_t - t))

        if stop_when_converged:
            return lax.cond(_energy_converged(state[3], state[4], s), lambda current: current, update, state)
        return update(state)

    t, inverse_l, radiation, _, _, last, change = lax.fori_loop(0, count, iteration, state)
    lw, lit, shade, stability = evaluate(t, inverse_l, radiation.radiosity, advance=False,
                                         gust=last.convective_velocity)
    good = _energy_converged(lit, shade, s)
    coupled = CoupledFacets(t, lw, lit._replace(temperature=t[0]), shade._replace(temperature=t[1]), change, good)
    return coupled, stability


# 恢复联合根中的面元状态并单独报告稳定度。
def _stability_exact(evaluate, start, l0, warm, count, temperature_damping, reference_height, enabled, s,
                     solve_gust=True):
    # 2026-12-08 公式统一（规范 §1.3）：场景 w* 作为第三组未知量（w* − w*(H 场景平均) = 0）与 T、1/L 联立；
    # 街谷闭合给定 w* 时（solve_gust=False）只解 T、1/L
    length = jnp.asarray(reference_height, dtype=start.dtype)
    nt, nl = start.size, l0.size
    ng = 1 if solve_gust else 0
    initial = jnp.concatenate((start.reshape(-1), l0 * length, jnp.zeros((ng,), start.dtype)))
    damping = jnp.concatenate((jnp.full((nt,), temperature_damping, dtype=start.dtype),
                               jnp.full_like(l0, s["control.stability_relaxation"]),
                               jnp.full((ng,), s["control.stability_relaxation"], dtype=start.dtype)))

    # 将拼接向量还原为温度、逆长度和阵风坐标。
    def unpack(x):
        gust = x[nt + nl] if solve_gust else 0.0
        return x[:nt].reshape(start.shape), x[nt:nt + nl] / length, gust

    # 把温度、稳定度和阵风偏差拼接为联合方程。
    def defect(t, inverse_l, gust, lit, shade, stability):
        proposed = jnp.stack((lit.temperature, shade.temperature)).astype(t.dtype)
        d_temperature = (t - proposed).reshape(-1)
        target = jnp.where(enabled, stability.target_inverse_l, l0)
        d_stability = (inverse_l - target).astype(t.dtype) * length
        if not solve_gust:
            return jnp.concatenate((d_temperature, d_stability))
        d_gust = jnp.reshape(gust - stability.convective_velocity, (1,)).astype(t.dtype)
        return jnp.concatenate((d_temperature, d_stability, d_gust))

    # 根据当前双状态解计算联合系统的残差。
    def residual(x):
        t, inverse_l, gust = unpack(x)
        _, lit, shade, stability = evaluate(t, inverse_l, warm, advance=False, gust=gust)
        return defect(t, inverse_l, gust, lit, shade, stability)

    exact = _implicit_coupling_root(residual, initial, count, damping, s)
    t, inverse_l, gust = unpack(exact)
    lw, lit, shade, stability = evaluate(t, inverse_l, warm, advance=False, gust=gust)
    difference = jnp.abs(defect(t, inverse_l, gust, lit, shade, stability))
    good = (jnp.max(difference) <= s["tol.coupling_exact"]) & lw.converged & jnp.all(lit.converged) & jnp.all(shade.converged)
    solution = jax.tree.map(lambda x: jnp.where(good, x, lax.stop_gradient(x)), (t, lw, lit, shade, stability))
    return CoupledFacets(*solution[:4], jnp.max(difference[:nt]), good), solution[4]

