"""Exact STREAM local root and implicit tangent in the solver's six coordinates."""
from __future__ import annotations

from typing import NamedTuple
import warnings

import jax
import jax.numpy as jnp
from jax import lax


# 保存六维根坐标、迭代次数和收敛标志。
class ExactRoot(NamedTuple):
    coordinates: jnp.ndarray
    iterations: jnp.ndarray
    converged: jnp.ndarray


def _effective_tolerance(tolerance, dtype):
    """Tolerance the dtype can actually reach (2026-12-05, review G3).

    The exact mode asks for 1e-10; without ``jax_enable_x64`` the arrays are float32, rounding alone keeps the scaled
    residual around 1e-7 and every pixel used to fail silently (QA = 8, no message). Raise the tolerance to 64 ulp of
    the working dtype and warn once instead.
    """
    floor = 64.0 * float(jnp.finfo(dtype).eps)
    if tolerance < floor:
        global _WARNED_PRECISION
        if not _WARNED_PRECISION:
            warnings.warn(f"STREAM exact solve runs in {jnp.dtype(dtype).name}; tolerance {tolerance:g} relaxed to {floor:.2e} "
                          "(enable jax_enable_x64 for the full precision)", RuntimeWarning, stacklevel=3)
            _WARNED_PRECISION = True
        return floor
    return tolerance


_WARNED_PRECISION = False


def solve_exact(function, initial, scales, *, max_iterations, backtracking_steps, tolerance) -> ExactRoot:
    """Solve one coordinate vector using the max norm of function(point) / scales.

    Backtracking accepts the first finite, strictly smaller norm. A rejected
    search keeps the prior point and stops. All three outputs are detached;
    implicit_coordinates attaches the chosen tangent after the caller checks validity.
    """
    tolerance = _effective_tolerance(tolerance, jnp.asarray(initial).dtype)
    evaluate = lambda point: function(point) / scales
    differentiate = jax.jacfwd(evaluate)

    # 用最大绝对分量衡量方程偏差。
    def norm(values):
        return jnp.max(jnp.abs(values))

    # 迭代需仍有进展、残差超限且未耗尽步数。
    def continue_solving(carry):
        _, values, iteration, changed = carry
        return (iteration < max_iterations) & changed & (norm(values) > tolerance)

    # 返回搜索后的候选、偏差和接受状态。
    def step(carry):
        point, values, iteration, _ = carry
        matrix = differentiate(point)
        direction = jnp.linalg.solve(matrix, -values)
        initial_norm = norm(values)

        # 已有候选通过时不再尝试更短步长。
        def try_step(index, search):
            # 仅当试探点改善偏差时替换当前点。
            def attempt(_):
                proposal = point + (0.5 ** index) * direction
                trial = evaluate(proposal)
                improved = jnp.all(jnp.isfinite(trial)) & (norm(trial) < initial_norm)
                return (jnp.where(improved, proposal, point), jnp.where(improved, trial, values), improved)

            return lax.cond(search[2], lambda _: search, attempt, operand=None)

        candidate, reported, accepted = lax.fori_loop(0, backtracking_steps, try_step, (point, values, jnp.asarray(False)))
        return candidate, reported, iteration + 1, accepted

    initial = lax.stop_gradient(initial)
    point, values, count, _ = lax.while_loop(continue_solving, step,
                                            (initial, evaluate(initial), jnp.asarray(0), jnp.asarray(True)))
    closed = jnp.all(jnp.isfinite(values)) & (norm(values) <= tolerance)
    return ExactRoot(lax.stop_gradient(point), lax.stop_gradient(count), lax.stop_gradient(closed))


# 同时给出解坐标与隐式求导有效性。
class ImplicitSolution(NamedTuple):
    coordinates: jnp.ndarray
    valid: jnp.ndarray


# 对切向系统做行列缩放并判定是否适于求解。
def _linear_system(matrix, frozen, tolerance):
    ones = jnp.ones_like(matrix[:, 0])
    if frozen:
        # LU's partial pivots are those tested by STREAM's Gauss–Jordan elimination.
        lu, _, _ = lax.linalg.lu(matrix)
        diagonal = jnp.abs(jnp.diag(lu))
        admissible = jnp.all(jnp.isfinite(diagonal) & (diagonal > tolerance))
        return matrix, ones, ones, admissible

    # Remove row and column units before measuring the reciprocal condition number.
    row_max = jnp.max(jnp.abs(matrix), axis=1)
    row_scale = jnp.where(row_max > 0.0, row_max, 1.0)
    rows = matrix / row_scale[:, None]
    column_max = jnp.max(jnp.abs(rows), axis=0)
    column_scale = jnp.where(column_max > 0.0, column_max, 1.0)
    scaled = rows / column_scale[None, :]
    singular_values = jnp.linalg.svd(scaled, compute_uv=False)
    admissible = jnp.all(jnp.isfinite(singular_values)) & (singular_values[-1] > tolerance * singular_values[0])
    return scaled, row_scale, column_scale, admissible


def implicit_coordinates(function, root, valid=True, *, frozen, tolerance) -> ImplicitSolution:
    """Return the root value with its local implicit derivative, in both AD modes.

    For the frozen variant, tolerance is the absolute native partial-pivot floor
    in the residual's own units. For the joint variant it is the threshold on
    sigma_min / sigma_max after row and column equilibration by their max norms.
    """
    root = lax.stop_gradient(root)

    # 只对全部有限的雅可比继续检查条件。
    def attach(_):
        jacobian = lax.stop_gradient(jax.jacfwd(function)(root))

        # 不满足线性求解条件时跳过隐式修正。
        def condition(_):
            balanced, row_scale, column_scale, admissible = _linear_system(jacobian, frozen, tolerance)

            # 利用停止梯度抵消前向修正，只保留隐式导数。
            def tangent(_):
                correction = jnp.linalg.solve(balanced, function(root) / row_scale) / column_scale
                usable = jnp.all(jnp.isfinite(correction))
                update = jnp.where(usable, correction, 0.0)
                return ImplicitSolution(root - (update - lax.stop_gradient(update)), usable)

            return lax.cond(admissible, tangent, skipped, operand=None)

        return lax.cond(jnp.all(jnp.isfinite(jacobian)), condition, skipped, operand=None)

    # 保留已有根值并明确标记导数不可用。
    def skipped(_):
        return ImplicitSolution(root, jnp.asarray(False))

    return lax.cond(lax.stop_gradient(valid), attach, skipped, operand=None)

