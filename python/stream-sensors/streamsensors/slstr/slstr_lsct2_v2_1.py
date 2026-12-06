"""SLSTR 2.1：留出中心的 5×5 窗口反演，加中心单点 MAP。

流程和模块
1. window_observations 留出中心观测，按原生近天底索引去重。
2. fit_swath 求邻域辐射、残差和窗口协方差，向中心传递窗口解。
3. center_map 将中心双视角观测与窗口信息联合更新，代表性误差 1 K。
4. free_temperature 转换最终温度并由 2.0 的 run_windows 汇总质量。
"""

import numpy as np

from streamsensors.slstr import slstr_lsct2_v2_0 as v20
from streamsensors.slstr.slstr_lsct2_v2_0 import planck_slope

CENTER_REPRESENTATIVENESS_SD_K = 1.0
OBSERVATION_NOISE_FLOOR_K = 1.0
CENTER = (v20.WINDOW_RADIUS, v20.WINDOW_RADIUS)


def window_observations(radiance, weights, valid, nadir):
    """提取独立邻域辐射行。中心原生近天底观测及其重复映射在此留出。"""
    included = valid.copy()
    included[CENTER] = False
    if np.count_nonzero(included) < v20.MIN_WINDOW_PAIRS:
        return None

    native_nadir = np.column_stack([indices[included] for indices in nadir])
    center_nadir = np.array([indices[CENTER] for indices in nadir])
    _, first = np.unique(native_nadir, axis=0, return_index=True)
    nadir_kept = first[np.any(native_nadir[first] != center_nadir, axis=1)]
    if nadir_kept.size < 2:
        return None

    # 只对近天底去重，保留同位置仍独立的后向观测。
    nadir_weights, oblique_weights = weights[included].transpose(1, 0, 2)
    nadir_radiance, oblique_radiance = radiance[included].T
    return (np.vstack((nadir_weights[nadir_kept], oblique_weights)),
            np.concatenate((nadir_radiance[nadir_kept], oblique_radiance)))


def center_map(mean, window_covariance, window_temperature, design, observed, noise_sd):
    """在辐射空间更新中心解并返回后验协方差，两条中心观测各计一次。"""
    representation_sd = CENTER_REPRESENTATIVENESS_SD_K * planck_slope(window_temperature)
    prior_covariance = window_covariance + np.diag(representation_sd ** 2)
    noise = np.eye(2) * noise_sd ** 2
    innovation_covariance = design @ prior_covariance @ design.T + noise
    gain = np.linalg.solve(innovation_covariance, design @ prior_covariance).T
    updated = mean + gain @ (observed - design @ mean)

    # Joseph 形式给出用于 2.2 约束目标的对称后验协方差。
    remaining = np.eye(2) - gain @ design
    covariance = remaining @ prior_covariance @ remaining.T + gain @ noise @ gain.T
    return updated, (covariance + covariance.T) / 2


def free_temperature(mean, covariance):
    """2.1 直接采用自由中心解。2.2 在同一位置使用带边界目标。"""
    return v20.temperatures_from_radiance(mean), False


def fit_swath(radiance, weights, valid, nadir, lst, *, finish=None, quality_limits=None):
    """按选定的终解方式运行两阶段反演。"""
    return fit_swath_variants(
        radiance, weights, valid, nadir, lst, (finish,), quality_limits=quality_limits,
    )[0]


def fit_swath_variants(radiance, weights, valid, nadir, lst, finishes, *, quality_limits=None):
    """窗口和中心 MAP 各求一次，再独立完成各版本的终解与质控。"""
    finalizers = tuple(free_temperature if finish is None else finish for finish in finishes)

    def solve(row, col, window):
        observations = window_observations(
            radiance[window], weights[window], valid[window],
            tuple(indices[window] for indices in nadir),
        )
        if observations is None:
            return (v20.WindowResult("insufficient_observations"),) * len(finalizers)
        matrix, observed = observations
        try:
            mean, _, rank, singular = np.linalg.lstsq(matrix, observed, rcond=None)
            residual = matrix @ mean - observed
            residual_rms = np.sqrt(np.mean(residual ** 2))
            if rank != 2 or singular[0] > singular[-1] * v20.MAX_WINDOW_CONDITION:
                return (v20.WindowResult("ill_conditioned", residual_rms=residual_rms),) * len(finalizers)
            window_temperature = v20.temperatures_from_radiance(mean)
            if not v20.temperatures_in_range(window_temperature):
                return (v20.WindowResult("nonphysical", residual_rms=residual_rms),) * len(finalizers)

            # 由邻域残差估计共同观测误差，最低按 1 K 等效温度误差计。
            residual_sd = np.sqrt((residual @ residual) / (len(observed) - 2))
            center_lst = np.asarray(lst[row, col], dtype=float).mean()
            center_slope = planck_slope(center_lst)
            noise_sd = max(residual_sd, OBSERVATION_NOISE_FLOOR_K * center_slope)
            window_covariance = noise_sd ** 2 * np.linalg.inv(matrix.T @ matrix)
            updated, covariance = center_map(
                mean, window_covariance, window_temperature, weights[row, col], radiance[row, col], noise_sd,
            )
        except np.linalg.LinAlgError:
            return (v20.WindowResult("solver_failure"),) * len(finalizers)

        return tuple(
            _finalize(finish, updated, covariance, residual_rms, center_slope, quality_limits)
            for finish in finalizers
        )

    products = v20.run_window_methods(
        valid, solve, tuple(finish is not None for finish in finishes), quality_limits=quality_limits,
    )
    for _, fit_qa in products:
        fit_qa["center_representativeness_sd_k"] = CENTER_REPRESENTATIVENESS_SD_K
        fit_qa["observation_noise_floor_k"] = OBSERVATION_NOISE_FLOOR_K
    return products


def _finalize(finish, updated, covariance, residual_rms, center_slope, quality_limits):
    """对一个方法独立验收，保留另一个方法仍有效的结果。"""
    try:
        temperature, bound_active = finish(updated, covariance)
    except np.linalg.LinAlgError:
        return v20.WindowResult("solver_failure")
    if temperature is None and bound_active:
        return v20.WindowResult("solver_failure", residual_rms=residual_rms, temperature_bound_active=True)
    if not v20.temperatures_in_range(temperature):
        return v20.WindowResult("nonphysical", residual_rms=residual_rms, temperature_bound_active=bound_active)
    status = "accepted"
    if quality_limits is not None:
        status = quality_limits.status(residual_rms, center_slope, covariance, temperature)
    return v20.WindowResult(status, temperature, residual_rms, bound_active)
