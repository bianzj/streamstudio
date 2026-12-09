"""Compiled batch evaluation of the existing 5×5 SLSTR2 scene algorithms."""

import math

import numpy as np
from streamcore.optional import optional_attr; njit = optional_attr('numba', 'njit', 'SLSTR 批量组分温度的 numba 加速；缺失时退回纯 Python（结果相同，较慢）', fallback='passthrough_decorator')

from streamcore.radiometry import planck_c1, planck_c2
from streamsensors.slstr import slstr_lsct2_v2_0 as v20
from streamsensors.slstr import slstr_lsct2_v2_1 as v21
from streamsensors.slstr import slstr_lsct2_v2_2 as v22


STATUSES = ("insufficient_observations", "ill_conditioned", "nonphysical", "accepted",
            "high_fit_rmse", "high_component_sd", "solver_failure")
INSUFFICIENT, ILL_CONDITIONED, NONPHYSICAL, ACCEPTED, HIGH_RMSE, HIGH_SD, FAILURE = range(len(STATUSES))
RADIUS = v20.WINDOW_RADIUS
MIN_PAIRS = v20.MIN_WINDOW_PAIRS
MAX_CONDITION = v20.MAX_WINDOW_CONDITION
TEMP_MIN, TEMP_MAX = v20.TEMPERATURE_RANGE_K
NUM_MIN, NUM_MAX = v22.NUMERICAL_TEMPERATURE_RANGE_K
GAP_MIN = v22.TEMPERATURE_GAP_K[0] + v22.BOUND_MARGIN_K
GAP_MAX = v22.TEMPERATURE_GAP_K[1] - v22.BOUND_MARGIN_K
C1 = planck_c1 * 10000.0 / v20.WL**5
C2 = planck_c2 / v20.WL
# 2026-12-08 参数统一：Planck 常数改为 CODATA 2018、v20.WL 改为 10.5 µm。numba 把 C1、C2 冻结进 cache=True 的磁盘缓存，
# 缓存按本文件的修改时间失效——本注释即用于让旧缓存（TiRT 常数、10.8 µm）失效。


@njit(cache=True)
def _radiance(temp):
    return C1 / math.expm1(C2 / temp)


@njit(cache=True)
def _temperature(radiance):
    return C2 / math.log1p(C1 / radiance) if radiance > 0.0 else np.nan


@njit(cache=True)
def _slope(temp):
    return (_radiance(temp + 0.01) - _radiance(temp - 0.01)) / 0.02


@njit(cache=True)
def _inverse(a, b, c):
    determinant = a * c - b * b
    return c / determinant, -b / determinant, a / determinant


@njit(cache=True)
def _add(moment, weights, radiance):
    a, b = weights
    moment[0] += a * a
    moment[1] += a * b
    moment[2] += b * b
    moment[3] += a * radiance
    moment[4] += b * radiance
    moment[5] += radiance * radiance


@njit(cache=True)
def _window_fit(moment, samples):
    a, b, c, rhs0, rhs1, y2 = moment
    largest = (a + c + math.hypot(a - c, 2.0 * b)) / 2.0
    determinant = a * c - b * b
    good_condition = determinant > 0.0 and largest**2 <= MAX_CONDITION**2 * determinant
    if determinant <= 1e-12 * largest**2:
        # Do not invert a numerically rank-one Gram matrix just to report its residual.
        explained = rhs0**2 / a if a >= c and a > 0.0 else (rhs1**2 / c if c > 0.0 else 0.0)
        return False, np.nan, np.nan, math.sqrt(max(y2 - explained, 0.0) / samples), 0.0, 0.0, 0.0
    i00, i01, i11 = _inverse(a, b, c)
    mean0 = i00 * rhs0 + i01 * rhs1
    mean1 = i01 * rhs0 + i11 * rhs1
    rmse = math.sqrt(max(y2 - (mean0 * rhs0 + mean1 * rhs1), 0.0) / samples)
    return good_condition, mean0, mean1, rmse, i00, i01, i11


@njit(cache=True)
def _accepted(ts, tv, rmse, center_slope, variance_s, variance_v, max_rmse, max_sd):
    if not (TEMP_MIN <= ts <= TEMP_MAX and TEMP_MIN <= tv <= TEMP_MAX):
        return NONPHYSICAL
    if not np.isfinite(rmse) or rmse > max_rmse * center_slope:
        return HIGH_RMSE
    if not (np.isfinite(variance_s) and np.isfinite(variance_v) and variance_s >= 0 and variance_v >= 0):
        return HIGH_SD
    if math.sqrt(variance_s) > max_sd * _slope(ts) or math.sqrt(variance_v) > max_sd * _slope(tv):
        return HIGH_SD
    return ACCEPTED


@njit(cache=True)
def _boundary_score(vegetation, gap, mean0, mean1, p00, p01, p11):
    ds = _radiance(vegetation + gap) - mean0
    dv = _radiance(vegetation) - mean1
    return p00 * ds * ds + 2.0 * p01 * ds * dv + p11 * dv * dv


@njit(cache=True)
def _bounded_center(ts, tv, mean0, mean1, c00, c01, c11):
    """Minimize the same radiance MAP objective along the active gap boundary."""
    gap = GAP_MIN if ts - tv < GAP_MIN else GAP_MAX
    p00, p01, p11 = _inverse(c00, c01, c11)
    lower = max(NUM_MIN, NUM_MIN - gap)
    upper = min(NUM_MAX, NUM_MAX - gap)
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    left = upper - ratio * (upper - lower)
    right = lower + ratio * (upper - lower)
    score_left = _boundary_score(left, gap, mean0, mean1, p00, p01, p11)
    score_right = _boundary_score(right, gap, mean0, mean1, p00, p01, p11)
    for _ in range(50):
        if score_left <= score_right:
            upper, right, score_right = right, left, score_left
            left = upper - ratio * (upper - lower)
            score_left = _boundary_score(left, gap, mean0, mean1, p00, p01, p11)
        else:
            lower, left, score_left = left, right, score_right
            right = lower + ratio * (upper - lower)
            score_right = _boundary_score(right, gap, mean0, mean1, p00, p01, p11)
    vegetation = (lower + upper) / 2.0
    return vegetation + gap, vegetation


@njit(cache=True)
def _solve(radiance, weights, valid, native, lst, rows, cols, enabled, max_rmse, max_sd):
    status = np.full((3, len(rows)), INSUFFICIENT, dtype=np.int8)
    temp = np.zeros((3, 2, len(rows)), dtype=np.float32)
    residual = np.full((2, len(rows)), np.nan)
    bound_active = np.zeros(len(rows), dtype=np.bool_)
    fallback = np.zeros((len(rows), 6))

    included_moment = np.empty(6)
    held_out_moment = np.empty(6)
    seen = np.empty((2 * RADIUS + 1)**2, dtype=np.int64)
    for index in range(len(rows)):
        row, col = rows[index], cols[index]
        included_moment[:] = 0.0
        held_out_moment[:] = 0.0
        pairs, neighbors, unique_nadir = 0, 0, 0
        for rr in range(row - RADIUS, row + RADIUS + 1):
            for cc in range(col - RADIUS, col + RADIUS + 1):
                if not valid[rr, cc]:
                    continue
                if enabled[0]:
                    pairs += 1
                    for view in range(2):
                        _add(included_moment, weights[rr, cc, view], radiance[rr, cc, view])
                if rr == row and cc == col:
                    continue
                if enabled[1] or enabled[2]:
                    neighbors += 1
                    _add(held_out_moment, weights[rr, cc, 1], radiance[rr, cc, 1])
                    native_id = native[rr, cc]
                    if native_id == native[row, col]:
                        continue
                    previous = 0
                    while previous < unique_nadir and seen[previous] != native_id:
                        previous += 1
                    if previous == unique_nadir:
                        seen[unique_nadir] = native_id
                        unique_nadir += 1
                        _add(held_out_moment, weights[rr, cc, 0], radiance[rr, cc, 0])

        center_slope = _slope((lst[row, col, 0] + lst[row, col, 1]) / 2.0)
        if enabled[0] and pairs >= MIN_PAIRS:
            samples = 2 * pairs
            well, mean0, mean1, rmse, i00, _, i11 = _window_fit(included_moment, samples)
            residual[0, index] = rmse
            status[0, index] = ILL_CONDITIONED
            if well:
                ts, tv = _temperature(mean0), _temperature(mean1)
                noise = max(rmse * math.sqrt(samples / (samples - 2)), center_slope)
                status[0, index] = _accepted(ts, tv, rmse, center_slope,
                                             noise**2 * i00, noise**2 * i11, max_rmse, max_sd)
                if status[0, index] == ACCEPTED:
                    temp[0, 0, index], temp[0, 1, index] = ts, tv

        if neighbors < MIN_PAIRS or unique_nadir < 2:
            continue
        samples = neighbors + unique_nadir
        well, mean0, mean1, rmse, i00, i01, i11 = _window_fit(held_out_moment, samples)
        residual[1, index] = rmse
        status[1:3, index] = ILL_CONDITIONED
        if not well:
            continue
        ts, tv = _temperature(mean0), _temperature(mean1)
        if not (TEMP_MIN <= ts <= TEMP_MAX and TEMP_MIN <= tv <= TEMP_MAX):
            status[1:3, index] = NONPHYSICAL
            continue

        noise = max(rmse * math.sqrt(samples / (samples - 2)), v21.OBSERVATION_NOISE_FLOOR_K * center_slope)
        noise_variance = noise**2
        rs = v21.CENTER_REPRESENTATIVENESS_SD_K * _slope(ts)
        rv = v21.CENTER_REPRESENTATIVENESS_SD_K * _slope(tv)
        p00, p01, p11 = _inverse(noise_variance * i00 + rs**2,
                                  noise_variance * i01, noise_variance * i11 + rv**2)
        n0, n1 = weights[row, col, 0]
        o0, o1 = weights[row, col, 1]
        yn, yo = radiance[row, col]
        c00, c01, c11 = _inverse(p00 + (n0**2 + o0**2) / noise_variance,
                                  p01 + (n0 * n1 + o0 * o1) / noise_variance,
                                  p11 + (n1**2 + o1**2) / noise_variance)
        b0 = p00 * mean0 + p01 * mean1 + (n0 * yn + o0 * yo) / noise_variance
        b1 = p01 * mean0 + p11 * mean1 + (n1 * yn + o1 * yo) / noise_variance
        post0, post1 = c00 * b0 + c01 * b1, c01 * b0 + c11 * b1
        ts, tv = _temperature(post0), _temperature(post1)
        if enabled[1]:
            status[1, index] = _accepted(ts, tv, rmse, center_slope, c00, c11, max_rmse, max_sd)
            if status[1, index] == ACCEPTED:
                temp[1, 0, index], temp[1, 1, index] = ts, tv
        if enabled[2]:
            if not (GAP_MIN <= ts - tv <= GAP_MAX):
                bound_active[index] = True
                if not (NUM_MIN <= ts <= NUM_MAX and NUM_MIN <= tv <= NUM_MAX):
                    status[2, index] = FAILURE
                    fallback[index] = post0, post1, c00, c01, c11, center_slope
                    continue
                ts, tv = _bounded_center(ts, tv, post0, post1, c00, c01, c11)
            status[2, index] = _accepted(ts, tv, rmse, center_slope, c00, c11, max_rmse, max_sd)
            if status[2, index] == ACCEPTED:
                temp[2, 0, index], temp[2, 1, index] = ts, tv
    return status, temp, residual, bound_active, fallback


def fit_swath(radiance, weights, valid, nadir, lst, versions, quality_limits):
    """Use the compiled kernel while retaining the scene product and QA contract."""
    interior = valid[RADIUS:-RADIUS, RADIUS:-RADIUS]
    rows, cols = (indices + RADIUS for indices in np.nonzero(interior))
    native = nadir[0].astype(np.int64) * (int(np.max(nadir[1])) + 1) + nadir[1]
    methods = ("2.0", "2.1", "2.2")
    enabled = tuple(method in versions for method in methods)
    status, temperatures, residual, bounded, fallback = _solve(
        radiance, weights, valid, native, lst, rows, cols, enabled,
        quality_limits.max_fit_rmse_k, quality_limits.max_component_sd_k,
    )
    for index in np.flatnonzero(status[2] == FAILURE):
        mean0, mean1, c00, c01, c11, slope = fallback[index]
        solved = v21._finalize(v22.bounded_temperature, np.array([mean0, mean1]),
                               np.array([[c00, c01], [c01, c11]]),
                               residual[1, index], slope, quality_limits)
        status[2, index] = STATUSES.index(solved.status)
        if solved.status == "accepted":
            temperatures[2, :, index] = solved.temperature

    products = {}
    for index, (method, selected) in enumerate(zip(methods, enabled, strict=True)):
        if not selected:
            continue
        output = v20._WindowOutput(valid.shape, interior.size, rows.size, index == 2, quality_limits)
        counts = np.bincount(status[index], minlength=len(STATUSES))
        output.counts.update(zip(STATUSES, counts.tolist(), strict=True))
        output.counts["attempted"] = rows.size - int(counts[INSUFFICIENT])
        output.residual_rms = residual[int(index > 0)]
        output.accepted = status[index] == ACCEPTED
        output.temperature[:, rows, cols] = temperatures[index]
        temperature, qa = output.result()
        if index > 0:
            qa["center_representativeness_sd_k"] = v21.CENTER_REPRESENTATIVENESS_SD_K
            qa["observation_noise_floor_k"] = v21.OBSERVATION_NOISE_FLOOR_K
        if index == 2:
            qa["windows"]["temperature_bound_active"] = int(bounded.sum())
            v22.record_bound_qa(qa)
        products[method] = temperature, qa
    return products
