"""Observation precision for a finite, positive-definite STREAM covariance."""
from typing import NamedTuple

import jax.numpy as jnp
from jax.scipy.linalg import cho_solve

from streamjax.core.settings import resolve


class ObservationPrecision(NamedTuple):
    """For covariance [..., M, M], matrix has the same shape and valid has shape [...]. Invalid
    matrices yield NaNs.
    """
    matrix: jnp.ndarray
    valid: jnp.ndarray


def observation_precision(covariance, *, variant="st", settings=None):
    """Return the inverse and a validity flag per matrix, including on batched/JIT paths."""
    s = resolve(variant, settings, ("st",), "observation_precision")
    covariance = jnp.asarray(covariance)
    if covariance.ndim < 2 or covariance.shape[-1] != covariance.shape[-2]:
        raise ValueError("Observation covariance must have square trailing dimensions")
    return _observation_precision_st(covariance, s["tol.observation_covariance_symmetry"])


# 对有效协方差求精度矩阵，同时输出有效标志并将无效项置为 NaN。
def _observation_precision_st(covariance, tolerance):
    transpose = jnp.swapaxes(covariance, -1, -2)
    tol = jnp.maximum(jnp.asarray(tolerance, dtype=covariance.dtype), 64.0 * jnp.finfo(covariance.dtype).eps)
    scale = jnp.maximum(1.0, jnp.maximum(jnp.abs(covariance), jnp.abs(transpose)))
    finite_and_symmetric = jnp.all(jnp.isfinite(covariance) & (jnp.abs(covariance - transpose) <= tol * scale),
                                  axis=(-2, -1))
    eye = jnp.eye(covariance.shape[-1], dtype=covariance.dtype)
    # STREAM uses the accepted lower triangle for the factorization.
    lower = jnp.tril(covariance, k=-1)
    symmetric = jnp.tril(covariance) + jnp.swapaxes(lower, -1, -2)
    safe_covariance = jnp.where(finite_and_symmetric[..., None, None], symmetric, eye)
    factor = jnp.linalg.cholesky(safe_covariance)
    positive = jnp.all(jnp.isfinite(factor), axis=(-2, -1))
    safe_factor = jnp.where(positive[..., None, None], factor, eye)
    precision = cho_solve((safe_factor, True), jnp.broadcast_to(eye, safe_factor.shape))
    valid = finite_and_symmetric & positive & jnp.all(jnp.isfinite(precision), axis=(-2, -1))
    return ObservationPrecision(jnp.where(valid[..., None, None], precision, jnp.nan), valid)
