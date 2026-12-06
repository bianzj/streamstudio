"""Bounded component-temperature MAP with explicit covariance and provenance.

Radiance: W m-2 sr-1 um-1, wavelength: um, temperatures: K.
The posterior is a local, unconstrained Gaussian approximation; active bounds
and observations that cannot resolve every component are flagged LOW_SUPPORT.
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import least_squares

from streamcore.quality import QualityFlag
from streamcore.radiometry import C2_UM_K, planck_radiance


@dataclass(frozen=True)
class ComponentMapResult:
    temperature_k: np.ndarray
    posterior_covariance_k2: np.ndarray
    uncertainty_k: np.ndarray
    degrees_of_freedom: np.ndarray
    observation_rank: np.ndarray
    condition_number: np.ndarray
    observations_used: np.ndarray
    iterations: np.ndarray  # residual evaluations, not optimizer iterations
    converged: np.ndarray
    bound_active: np.ndarray
    residual_rms: np.ndarray
    innovation_before: np.ndarray
    innovation_after: np.ndarray
    quality_flag: np.ndarray
    observation_source_ids: tuple[str, ...] = ()
    background_source_ids: tuple[str, ...] = ()
    wavelength_um: float = np.nan


def _cholesky(covariance, name):
    if (not np.isfinite(covariance).all() or
            not np.allclose(covariance, covariance.T, rtol=1e-10, atol=1e-12)):
        raise ValueError(f"{name} covariance must be finite and symmetric")
    try:
        return np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"{name} covariance must be positive definite") from exc


def _source_ids(values):
    if isinstance(values, str):
        raise ValueError("source IDs must be a sequence of nonempty strings")
    values = tuple(values)
    if any(not isinstance(v, str) or not v.strip() for v in values):
        raise ValueError("source IDs must be a sequence of nonempty strings")
    return {v.strip() for v in values}


def retrieve_components_map(
    observed_radiance, effective_weights, wavelength_um, *,
    background_temperature_k, background_covariance_k2,
    observation_uncertainty=None, observation_covariance=None,
    valid_temperature_range_k=(200., 380.), max_evaluations=100,
    observation_source_ids=(), background_source_ids=(),
):
    """Solve a temperature-domain MAP independently over leading spatial axes.

    Shapes: y (..., observation), W (..., observation, component), xb
    (..., component), B (..., component, component), R (..., observation,
    observation). B and R may be shared or broadcast over the spatial axes.
    R is in radiance units squared; alternative sigma is in radiance units.
    An observation-derived background sharing declared source IDs is rejected:
    this solver assumes background and measurement errors are independent.
    Omitted sigma means an explicitly assumed 1 radiance-unit standard deviation.
    """
    observation_sources = _source_ids(observation_source_ids)
    background_sources = _source_ids(background_source_ids)
    if observation_sources & background_sources:
        raise ValueError("background and observation source IDs overlap")
    wavelength = float(wavelength_um)
    low, high = valid_temperature_range_k
    if not np.isfinite(wavelength) or wavelength <= 0:
        raise ValueError("wavelength_um must be finite and positive")
    if not (np.isfinite(low) and np.isfinite(high) and 0 < low < high):
        raise ValueError("temperature bounds must be finite, positive and increasing")
    if isinstance(max_evaluations, bool) or int(max_evaluations) != max_evaluations or max_evaluations < 1:
        raise ValueError("max_evaluations must be a positive integer")
    y, w = np.asarray(observed_radiance, float), np.asarray(effective_weights, float)
    if w.ndim < 2 or y.shape != w.shape[:-1]:
        raise ValueError("weights must have shape (..., observation, component)")
    shape, nobs, nc = y.shape[:-1], w.shape[-2], w.shape[-1]
    if nc < 1 or nobs < 1:
        raise ValueError("at least one observation and component are required")
    xb = np.broadcast_to(np.asarray(background_temperature_k, float), shape + (nc,))
    b = np.broadcast_to(np.asarray(background_covariance_k2, float), shape + (nc, nc))
    if not np.isfinite(xb).all() or np.any((xb < low) | (xb > high)):
        raise ValueError("background temperatures must be finite and within bounds")
    if observation_covariance is not None and observation_uncertainty is not None:
        raise ValueError("supply observation covariance or uncertainty, not both")
    r = (None if observation_covariance is None else
         np.broadcast_to(np.asarray(observation_covariance, float), shape + (nobs, nobs)))
    sigma = np.broadcast_to(np.asarray(1. if observation_uncertainty is None else
                                      observation_uncertainty, float), y.shape)
    count = int(np.prod(shape)) if shape else 1
    temps = np.full((count, nc), np.nan)
    covariance = np.full((count, nc, nc), np.nan)
    dfs, condition, rms = (np.full(count, np.nan) for _ in range(3))
    rank, used, evaluations = (np.zeros(count, dtype=int) for _ in range(3))
    converged = np.zeros(count, dtype=bool)
    active = np.zeros((count, nc), dtype=bool)
    before, after = (np.full((count, nobs), np.nan) for _ in range(2))
    flags = np.zeros(count, dtype=np.uint16)
    flat_r = None if r is None else r.reshape(count, nobs, nobs)
    for p, (yp, wp, bp, prior, errors) in enumerate(zip(
            y.reshape(count, nobs), w.reshape(count, nobs, nc),
            b.reshape(count, nc, nc), xb.reshape(count, nc), sigma.reshape(count, nobs))):
        lb = _cholesky(bp, "background")
        valid = np.isfinite(yp) & np.isfinite(wp).all(axis=1) & (wp >= 0).all(axis=1)
        if flat_r is None:
            valid &= np.isfinite(errors) & (errors > 0)
            rp = np.diag(errors[valid]**2)
        else:
            _cholesky(flat_r[p], "observation")
            rp = flat_r[p][np.ix_(valid, valid)]
        used[p] = int(valid.sum())
        if not used[p]:
            flags[p] |= int(QualityFlag.INPUT_INVALID | QualityFlag.RETRIEVAL_FAILED)
            continue
        lr = _cholesky(rp, "observation")
        matrix, target = wp[valid], yp[valid]
        whitening = solve_triangular(lr, np.eye(used[p]), lower=True)
        prior_whitening = solve_triangular(lb, np.eye(nc), lower=True)
        design = whitening @ matrix
        rank[p] = np.linalg.matrix_rank(design)
        condition[p] = np.linalg.cond(design) if rank[p] == nc else np.inf
        if rank[p] < nc:
            flags[p] |= int(QualityFlag.LOW_SUPPORT | QualityFlag.ILL_CONDITIONED)
        elif condition[p] > 1e6:
            flags[p] |= int(QualityFlag.ILL_CONDITIONED | QualityFlag.LOW_SUPPORT)

        def residual(t):
            return np.concatenate((whitening @ (matrix @ planck_radiance(wavelength, t) - target),
                                   prior_whitening @ (t - prior)))

        def jacobian(t):
            z = C2_UM_K / (wavelength * t)
            slope = planck_radiance(wavelength, t) * z / t / (-np.expm1(-z))
            return np.vstack((design * slope, prior_whitening))

        result = least_squares(residual, prior, jac=jacobian, bounds=(low, high),
                               max_nfev=int(max_evaluations), ftol=1e-10, xtol=1e-10, gtol=1e-10)
        evaluations[p], converged[p] = result.nfev, result.success
        if not result.success or not np.isfinite(result.x).all():
            flags[p] |= int(QualityFlag.RETRIEVAL_FAILED)
            continue
        j = jacobian(result.x)
        try:
            covariance[p] = np.linalg.solve(j.T @ j, np.eye(nc))
        except np.linalg.LinAlgError:
            flags[p] |= int(QualityFlag.ILL_CONDITIONED | QualityFlag.RETRIEVAL_FAILED)
            converged[p] = False
            continue
        temps[p] = result.x
        active[p] = result.active_mask != 0
        dfs[p] = np.clip(nc - np.trace(covariance[p] @ (prior_whitening.T @ prior_whitening)), 0., nc)
        if active[p].any() or dfs[p] < .2:
            flags[p] |= int(QualityFlag.LOW_SUPPORT)
        before[p, valid] = target - matrix @ planck_radiance(wavelength, prior)
        after[p, valid] = target - matrix @ planck_radiance(wavelength, result.x)
        rms[p] = np.sqrt(np.mean(after[p, valid]**2))
    return ComponentMapResult(
        temps.reshape(shape + (nc,)), covariance.reshape(shape + (nc, nc)),
        np.sqrt(np.diagonal(covariance, axis1=-2, axis2=-1)).reshape(shape + (nc,)),
        dfs.reshape(shape), rank.reshape(shape), condition.reshape(shape), used.reshape(shape),
        evaluations.reshape(shape), converged.reshape(shape), active.reshape(shape + (nc,)),
        rms.reshape(shape), before.reshape(y.shape), after.reshape(y.shape), flags.reshape(shape),
        tuple(sorted(observation_sources)), tuple(sorted(background_sources)), wavelength)


# GDAL is loaded only when a raster bundle is actually requested.
from streamcore.stream_exchange import export_component_map_for_stream  # noqa: E402,F401
