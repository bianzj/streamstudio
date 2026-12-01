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


def _observation_error(y, mask, sigma, covariance, correlated, settings):
    if sigma is None and covariance is None:
        raise ValueError("supply standard deviations or an observation covariance")
    sigma = jnp.ones_like(y) if sigma is None else jnp.broadcast_to(jnp.asarray(sigma, dtype=y.dtype), y.shape)
    mask = jnp.broadcast_to(mask, y.shape) & jnp.isfinite(y) & jnp.isfinite(sigma) & (sigma > 0.0)
    if covariance is None:
        variance = jnp.where(mask, sigma, 1.0) ** 2
        precision = jnp.where(mask, 1.0 / variance, 0.0)
        valid = jnp.all(jnp.isfinite(variance) & jnp.isfinite(precision))
        return jnp.where(mask, y, 0.0), precision, mask, valid
    diagonal = jnp.diag(jnp.where(mask, sigma, 1.0) ** 2)
    covariance = jnp.asarray(covariance, dtype=y.dtype)
    if covariance.shape != diagonal.shape:
        raise ValueError("observation covariance must match the observation vector")
    if correlated is not None:
        use = jnp.broadcast_to(jnp.asarray(correlated, dtype=bool), y.shape)
        covariance = jnp.where(use[:, None] & use[None, :], covariance, diagonal)
    precision, valid = _precision(covariance, mask, settings)
    return jnp.where(mask, y, 0.0), precision, mask, valid


def bounded_map(operator: ForwardOperator, observations, background, background_covariance, lower, upper, *,
                sigma=None, observation_covariance=None, observation_mask=True, correlated=None,
                active_controls=True, max_iterations=None, step_tolerance=None, step_scale=None,
                variant="st", settings=None) -> MapResult:
    """Fit one pixel or shared-component window. Batch independent fits with ``jax.vmap``.

    Arrays contain one value per operator observation or control. A full
    covariance supersedes the diagonal errors unless ``correlated`` selects a
    block. The covariance of a masked block is restricted before inversion.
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

    y, data_precision, mask, data_valid = _observation_error(
        y, jnp.asarray(observation_mask, dtype=bool), sigma, observation_covariance, correlated, s)
    count = jnp.sum(mask)
    system_valid = background_valid & data_valid & limit_valid & scale_valid & (count > 0) & jnp.any(active)
    budget = s["control.retrieval_max_iterations"] if max_iterations is None else max_iterations
    tolerance = s["tol.assimilation_relative_step"] if step_tolerance is None else step_tolerance
    fractions = jnp.asarray(s["control.map_backtracking"], dtype=dtype)
    active_matrix = active[:, None] & active[None, :]

    def parameters(control):
        return jnp.where(active, center + sd * control, xb)

    def predict(control):
        prediction = jnp.asarray(operator.forward(parameters(control)), dtype=dtype)
        if prediction.shape != (m,):
            raise ValueError("forward prediction must return the declared observation vector")
        return jnp.where(mask, prediction, 0.0)

    def model(control):
        if operator.gradient == "autodiff":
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

    def apply_precision(values):
        if observation_covariance is None:
            return (data_precision if values.ndim == 1 else data_precision[:, None]) * values
        return data_precision @ values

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

    def local_system(control):
        prediction, jacobian, model_valid = model(control)
        hessian = background_precision + jacobian.T @ apply_precision(jacobian)
        posterior, positive = _precision(hessian, active, s)
        return prediction, jacobian, model_valid, posterior, positive

    def step(_, state):
        def advance():
            control = state.control
            prediction, jacobian, model_valid, posterior, positive = local_system(control)
            gradient = jacobian.T @ apply_precision(y - prediction) - background_precision @ control
            goal = jnp.clip(control + posterior @ gradient, low, high)
            change = goal - control
            small = jnp.max(jnp.abs(change) * sd / step_scale) < tolerance
            linear_valid = model_valid & positive & jnp.all(jnp.isfinite(goal))

            def search():
                def trial(i, carry):
                    current, cost, accepted, evaluated = carry

                    def assess():
                        candidate = control + fractions[i] * change
                        candidate_cost = objective(candidate, predict(candidate))
                        finite = jnp.isfinite(candidate_cost)
                        allowance = s["tol.map_cost_decrease"] * (1.0 + jnp.abs(cost))
                        better = finite & jnp.where(small, candidate_cost <= cost, candidate_cost < cost - allowance)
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
                            model_valid & (~positive | ~jnp.all(jnp.isfinite(goal))), failed)

        done = state.converged | state.stalled | state.ill_conditioned | state.step_failed
        return lax.cond(ready & ~done, advance, lambda: state)

    state = lax.fori_loop(0, budget, step, initial)
    final = lax.cond(ready, lambda: local_system(state.control),
                     lambda: (invalid_prediction, jnp.zeros((m, n), dtype=dtype), no,
                              jnp.zeros((n, n), dtype=dtype), no))
    prediction, _, model_valid, posterior, positive = final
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
