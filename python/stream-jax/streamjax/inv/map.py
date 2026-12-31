"""Bounded JAX Gauss–Newton MAP for a local STREAM observation vector."""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from streamjax.core.settings import resolve
from streamjax.inv.errors import observation_precision
from streamjax.inv.operator import ForwardOperator


class MapResult(NamedTuple):
    """Posterior for one fit. Residual is observation minus prediction in observation units.
    Covariance uses physical control units and DFS is the effective number of constrained controls.
    """
    analysis: jnp.ndarray
    prediction: jnp.ndarray
    residual: jnp.ndarray
    covariance: jnp.ndarray
    dfs: jnp.ndarray
    background_cost: jnp.ndarray
    cost: jnp.ndarray
    observations_used: jnp.ndarray
    active_controls: jnp.ndarray
    iterations: jnp.ndarray
    converged: jnp.ndarray
    valid: jnp.ndarray
    stalled: jnp.ndarray
    updated: jnp.ndarray
    ill_conditioned: jnp.ndarray
    step_failed: jnp.ndarray
    at_bound: jnp.ndarray


# 保存控制向量、当前代价、迭代次数和各类停止原因。
class _Iterate(NamedTuple):
    control: jnp.ndarray
    cost: jnp.ndarray
    iterations: jnp.ndarray
    updated: jnp.ndarray
    converged: jnp.ndarray
    stalled: jnp.ndarray
    ill_conditioned: jnp.ndarray
    step_failed: jnp.ndarray


def _precision(covariance, active, settings):
    """Invert the active covariance block while retaining fixed-size arrays for JIT."""
    mask = active[:, None] & active[None, :]
    restricted = jnp.where(mask, covariance, 0.0) + jnp.diag((~active).astype(covariance.dtype))
    precision = observation_precision(restricted, settings=settings)
    return jnp.where(mask & precision.valid, precision.matrix, 0.0), precision.valid


def _box_step(hessian, gradient, control, lower, upper, unrestricted):
    """Minimize the local quadratic over feasible displacements from control."""
    low, high = lower - control, upper - control
    feasible = jnp.all((unrestricted >= low) & (unrestricted <= high))

    # 比较约束步与备用步的收益，防止未解完的约束子问题拖累下降。
    def constrained():
        n = control.size
        fixed = low == high
        dual_tolerance = 32 * jnp.finfo(control.dtype).eps * jnp.maximum(1., jnp.max(jnp.abs(gradient)))

        # 已完成的活动集保持不动，否则再细化一步。
        def refine(_, state):
            step, held, done = state

            # 先检查是否越界，未越界才检查约束乘子。
            def advance():
                free = ~held
                reduced = jnp.where(free[:, None] & free[None, :], hessian, 0.) + jnp.diag(held.astype(control.dtype))
                residual = gradient - hessian @ step
                direction = jnp.linalg.solve(reduced, jnp.where(free, residual, 0.))
                next_step = step + direction
                above = (direction > 0.) & (next_step > high)
                below = (direction < 0.) & (next_step < low)
                crosses = above | below
                bound = jnp.where(above, high, low)
                distance = jnp.where(crosses, bound - step, 0.)
                fractions = jnp.where(crosses, distance / jnp.where(crosses, direction, 1.), jnp.inf)
                blocker = jnp.argmin(fractions)

                # 把阻挡方向的变量固定到边界并加入活动集。
                def bind():
                    point = jnp.clip(step + jnp.minimum(fractions[blocker], 1.) * direction, low, high)
                    value = jnp.where(crosses[blocker], bound[blocker], point[blocker])
                    return point.at[blocker].set(value), held.at[blocker].set(True), done

                # 根据乘子判定是否收敛或释放一项约束。
                def check_multipliers():
                    point = jnp.clip(next_step, low, high)
                    dual = gradient - hessian @ point
                    violation = jnp.where(held & ~fixed, jnp.where(point <= low, dual, -dual), 0.)
                    release = jnp.argmax(violation)
                    satisfied = violation[release] <= dual_tolerance
                    return point, held.at[release].set(held[release] & satisfied), satisfied

                return lax.cond(jnp.any(crosses), bind, check_multipliers)

            return lax.cond(done, lambda: state, advance)

        step, _, done = lax.fori_loop(0, 4 * n, refine, (jnp.zeros_like(control), fixed, jnp.asarray(False)))
        # Keep a feasible descent direction even if the working-set iteration hits its budget.
        projected = jnp.clip(gradient / jnp.maximum(jnp.diag(hessian), jnp.finfo(control.dtype).tiny), low, high)
        curvature = projected @ hessian @ projected
        fraction = jnp.clip((gradient @ projected) / jnp.where(curvature > 0., curvature, 1.), 0., 1.)
        fallback = fraction * projected
        gain = 2. * (gradient @ step) - step @ hessian @ step
        fallback_gain = 2. * (gradient @ fallback) - fallback @ hessian @ fallback
        return jnp.where(done | (gain >= fallback_gain), step, fallback)

    return lax.cond(feasible, lambda: unrestricted, constrained)


# 整理观测、误差精度和有效掩码，隔离缺测样本。
def _observation_error(y, mask, sigma, covariance, correlated, settings):
    has_sigma = sigma is not None
    if not has_sigma and covariance is None:
        raise ValueError("supply standard deviations or an observation covariance")
    sigma = jnp.ones_like(y) if sigma is None else jnp.broadcast_to(jnp.asarray(sigma, dtype=y.dtype), y.shape)
    mask = jnp.broadcast_to(mask, y.shape) & jnp.isfinite(y) & jnp.isfinite(sigma) & (sigma > 0.0)
    variance = jnp.where(mask, sigma, 1.0) ** 2
    diagonal = jnp.where(mask, 1.0 / variance, 0.0)
    clean_y = jnp.where(mask, y, 0.0)
    if covariance is None:
        valid = jnp.all(jnp.isfinite(variance) & jnp.isfinite(diagonal))
        return clean_y, diagonal, None, mask, valid
    covariance = jnp.asarray(covariance, dtype=y.dtype)
    size = covariance.shape[0] if covariance.ndim == 2 else 0
    if not 0 < size <= y.size or covariance.shape != (size, size) or (size != y.size and not has_sigma):
        raise ValueError("observation covariance must cover a leading square block; remaining rows need sigmas")
    if correlated is not None:
        use = jnp.broadcast_to(jnp.asarray(correlated, dtype=bool), y.shape)[:size]
        covariance = jnp.where(use[:, None] & use[None, :], covariance, jnp.diag(variance[:size]))
    precision, valid = _precision(covariance, mask[:size], settings)
    valid &= jnp.all(jnp.isfinite(variance[size:]) & jnp.isfinite(diagonal[size:]))
    return clean_y, diagonal, precision, mask, valid


def bounded_map(operator: ForwardOperator, observations, background, background_covariance, lower, upper, *,
                sigma=None, observation_covariance=None, observation_mask=True, correlated=None,
                active_controls=True, max_iterations=None, step_tolerance=None, step_scale=None,
                variant="st", settings=None) -> MapResult:
    """Fit one pixel or shared-component window. Batch independent fits with ``jax.vmap``.

    Arrays contain one value per operator observation or control. A full
    covariance supersedes the diagonal errors unless ``correlated`` selects a
    block. A smaller leading covariance block leaves the remaining rows at
    their independent errors. Masked rows are excluded before inversion.
    Inactive controls retain the given background. The returned covariance
    uses original parameter units with zeros for inactive controls. Validity,
    convergence, and other stops are reported independently.
    """
    s = resolve(variant, settings, ("st",), "bounded_map")
    if operator.gradient == "none":
        raise ValueError("MAP requires an autodifferentiable or supplied observation Jacobian")
    dtype = jnp.result_type(jnp.asarray(observations), jnp.asarray(background), float)
    y, xb = jnp.asarray(observations, dtype=dtype), jnp.asarray(background, dtype=dtype)
    if y.ndim != 1 or xb.ndim != 1 or not xb.size:
        raise ValueError("MAP needs one observation vector and one nonempty control vector")
    if xb.size != len(operator.parameters) or y.size != len(operator.observations):
        raise ValueError("control and observation lengths must match the forward operator")
    n, m = xb.size, y.size
    covariance = jnp.asarray(background_covariance, dtype=dtype)
    if covariance.shape != (n, n):
        raise ValueError("background covariance must match the control vector")
    lower, upper = (jnp.broadcast_to(jnp.asarray(value, dtype=dtype), xb.shape) for value in (lower, upper))
    active = jnp.broadcast_to(jnp.asarray(active_controls, dtype=bool), xb.shape)
    if not m:
        no = jnp.asarray(False)
        scalar_nan = jnp.asarray(jnp.nan, dtype=dtype)
        zero = jnp.int32(0)
        return MapResult(xb, y, y, jnp.full((n, n), jnp.nan, dtype=dtype), scalar_nan, scalar_nan, scalar_nan,
                         zero, active, zero, no, no, no, no, no, no, jnp.zeros_like(active))
    center = jnp.where(active & jnp.isfinite(xb), xb, 0.0)
    covariance_diagonal = jnp.diag(covariance)
    sd = jnp.sqrt(jnp.where(active & (covariance_diagonal > 0.0), covariance_diagonal, 1.0))
    normal_covariance = covariance / sd[:, None] / sd[None, :]
    background_precision, background_valid = _precision(normal_covariance, active, s)
    limit_valid = jnp.all(~active | (jnp.isfinite(xb) & (lower <= xb) & (xb <= upper)))
    low = jnp.where(active & limit_valid, (lower - center) / sd, 0.0)
    high = jnp.where(active & limit_valid, (upper - center) / sd, 0.0)
    if step_scale is None:
        step_scale = sd
    step_scale = jnp.broadcast_to(jnp.asarray(step_scale, dtype=dtype), xb.shape)
    scale_valid = jnp.all(~active | (jnp.isfinite(step_scale) & (step_scale > 0.0)))
    step_scale = jnp.where(active & scale_valid, step_scale, 1.0)

    y, independent_precision, block_precision, mask, data_valid = _observation_error(
        y, jnp.asarray(observation_mask, dtype=bool), sigma, observation_covariance, correlated, s)
    count = jnp.sum(mask)
    system_valid = background_valid & data_valid & limit_valid & scale_valid & (count > 0) & jnp.any(active)
    budget = s["control.retrieval_max_iterations"] if max_iterations is None else max_iterations
    tolerance = s["tol.assimilation_relative_step"] if step_tolerance is None else step_tolerance
    fractions = jnp.asarray(s["control.map_backtracking"], dtype=dtype)
    active_matrix = active[:, None] & active[None, :]

    # 将标准化控制量还原为物理参数，非活动参数保留背景值。
    def parameters(control):
        return jnp.where(active, center + sd * control, xb)

    # 屏蔽不用的观测行，防止无效预测混入残差。
    def predict(control):
        prediction = jnp.asarray(operator.forward(parameters(control)), dtype=dtype)
        if prediction.shape != (m,):
            raise ValueError("forward prediction must return the declared observation vector")
        return jnp.where(mask, prediction, 0.0)

    # 同时返回预测、雅可比和模型有效性。
    def model(control):
        if operator.gradient == "autodiff":
            # 将同一预测作为求导输出和附带值，避免重复前向。
            def with_value(values):
                prediction = predict(values)
                return prediction, prediction

            jacobian, prediction = jax.jacrev(with_value, has_aux=True)(control)
        else:
            prediction = predict(control)
            jacobian = jnp.asarray(operator.evaluate_jacobian(parameters(control)), dtype=dtype) * sd
        jacobian = jnp.where(mask[:, None] & active[None, :], jacobian, 0.0)
        valid = jnp.all(jnp.isfinite(prediction)) & jnp.all(jnp.isfinite(jacobian))
        return prediction, jacobian, valid

    # 分块应用观测精度，保留尾部按对角项计算的结果。
    def apply_precision(values):
        size = 0 if block_precision is None else block_precision.shape[0]
        weights = independent_precision[size:]
        tail = (weights if values.ndim == 1 else weights[:, None]) * values[size:]
        return tail if block_precision is None else jnp.concatenate((block_precision @ values[:size], tail))

    # 将观测残差与背景偏离的加权二次型相加。
    def objective(control, prediction):
        residual = y - prediction
        return residual @ apply_precision(residual) + control @ background_precision @ control

    zero = jnp.zeros(n, dtype=dtype)
    invalid_prediction = jnp.full_like(y, jnp.nan)
    initial_prediction = lax.cond(system_valid, lambda: predict(zero), lambda: invalid_prediction)
    background_cost = objective(zero, initial_prediction)
    ready = system_valid & jnp.isfinite(background_cost)
    no = jnp.asarray(False)
    initial = _Iterate(zero, background_cost, jnp.int32(0), no, no, no, ~background_valid | ~data_valid, no)

    # 在当前点形成局部曲率、后验和正定性诊断。
    def local_system(control):
        prediction, jacobian, model_valid = model(control)
        hessian = background_precision + jacobian.T @ apply_precision(jacobian)
        hessian = 0.5 * (hessian + hessian.T)
        posterior, positive = _precision(hessian, active, s)
        return prediction, jacobian, model_valid, hessian, posterior, positive

    # 仅在准备就绪且未停止时推进 MAP 状态。
    def step(_, state):
        # 记录选中的控制量、代价和本次迭代的接受状态。
        def advance():
            control = state.control
            prediction, jacobian, model_valid, hessian, posterior, positive = local_system(control)
            gradient = jacobian.T @ apply_precision(y - prediction) - background_precision @ control
            unconstrained = posterior @ gradient
            system_ok = model_valid & positive & jnp.all(jnp.isfinite(unconstrained))
            change = lax.cond(system_ok, lambda: _box_step(hessian, gradient, control, low, high, unconstrained),
                              lambda: zero)
            projected = jnp.clip(control + gradient / jnp.where(active, jnp.diag(hessian), 1.), low, high) - control
            small = jnp.max(jnp.maximum(jnp.abs(change), jnp.abs(projected)) * sd / step_scale) < tolerance
            linear_valid = system_ok & jnp.all(jnp.isfinite(change))

            # 依次尝试候选步长比例并携带已接受的结果。
            def search():
                # 一旦接受候选就跳过剩余评估。
                def trial(i, carry):
                    current, cost, accepted, evaluated = carry

                    # 保留降低代价的候选并记录是否得到过有限评价。
                    def assess():
                        candidate = jnp.clip(control + fractions[i] * change, low, high)
                        candidate_cost = objective(candidate, predict(candidate))
                        finite = jnp.isfinite(candidate_cost)
                        tol_cost = jnp.maximum(jnp.asarray(s["tol.map_cost_decrease"], dtype=cost.dtype),
                                               16.0 * jnp.finfo(cost.dtype).eps)
                        allowance = tol_cost * (1.0 + jnp.abs(cost))
                        better = finite & (candidate_cost < cost - jnp.where(small, 0., allowance))
                        return (jnp.where(better, candidate, current), jnp.where(better, candidate_cost, cost),
                                better, evaluated | finite)

                    return lax.cond(accepted, lambda: carry, assess)

                return lax.fori_loop(0, fractions.size, trial, (control, state.cost, no, no))

            selected, cost, accepted, evaluated = lax.cond(
                linear_valid, search, lambda: (control, state.cost, no, no))
            converged = linear_valid & small & evaluated
            stalled = linear_valid & ~small & evaluated & ~accepted
            failed = ~model_valid | (linear_valid & ~evaluated)
            return _Iterate(selected, cost, state.iterations + 1,
                            state.updated | (accepted & jnp.any(selected != control)), converged, stalled,
                            model_valid & ~linear_valid, failed)

        done = state.converged | state.stalled | state.ill_conditioned | state.step_failed
        return lax.cond(ready & ~done, advance, lambda: state)

    state = lax.fori_loop(0, budget, step, initial)
    final = lax.cond(ready, lambda: local_system(state.control),
                     lambda: (invalid_prediction, jnp.zeros((m, n), dtype=dtype), no,
                              jnp.zeros((n, n), dtype=dtype),
                              jnp.zeros((n, n), dtype=dtype), no))
    prediction, _, model_valid, _, posterior, positive = final
    valid = ready & model_valid & positive
    posterior = jnp.where(active_matrix, posterior, 0.0)
    dfs = jnp.clip(jnp.sum(active) - jnp.trace(posterior @ background_precision), 0.0, jnp.sum(active))
    at_bound = active & ((state.control <= low) | (state.control >= high))
    return MapResult(parameters(state.control), jnp.where(mask & ready, prediction, jnp.nan),
                     jnp.where(mask & ready, y - prediction, jnp.nan),
                     jnp.where(valid, posterior * sd[:, None] * sd[None, :], jnp.nan),
                     jnp.where(valid, dfs, jnp.nan), background_cost, state.cost, count, active,
                     state.iterations, state.converged & valid, valid, state.stalled, state.updated,
                     state.ill_conditioned | (ready & model_valid & ~positive),
                     state.step_failed | (system_valid & (~ready | ~model_valid)), at_bound)
