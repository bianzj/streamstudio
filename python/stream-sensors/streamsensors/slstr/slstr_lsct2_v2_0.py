"""SLSTR 2.0：5×5 窗口反演，输出土壤和植被温度。

流程和模块
1. 逐景输入由 slstr_lsct2_scene 配准和质控，组织为双视角辐射及权重。
2. fit_swath 在含中心的 5×5 窗口堆叠双视角方程，以最小二乘求组分辐射。
3. temperatures_from_radiance 和 temperatures_in_range 完成反 Planck 和温度验收。
4. run_windows 写入中心像元并汇总拟合质量，也为后续版本复用。
"""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.linalg import lstsq

from streamcore.radiometry import inv_planck, planck

WL = 10.5  # 2026-12-08 参数统一：LST 代表波长 10.8 → 10.5 µm（streamcore.unified_params.LST_WAVELENGTH_UM）
WINDOW_RADIUS = 2
MIN_WINDOW_PAIRS = 3
MAX_WINDOW_CONDITION = 30.0
TEMPERATURE_RANGE_K = (200.0, 380.0)


@dataclass(frozen=True)
class WindowResult:
    """记录一个目标像元的解、质量状态和窗口辐射残差。"""

    status: str
    temperature: np.ndarray | None = None
    residual_rms: float | None = None
    temperature_bound_active: bool = False


@dataclass(frozen=True)
class FitQualityLimits:
    """Optional screening of native pixels before any spatial resampling."""

    max_fit_rmse_k: float
    max_component_sd_k: float

    def __post_init__(self):
        if not all(np.isfinite(limit) and limit > 0 for limit in asdict(self).values()):
            raise ValueError("Fit quality limits must be positive and finite")

    def status(self, residual_rms, center_slope, covariance, temperatures):
        equivalent_rmse = residual_rms / center_slope
        if not np.isfinite(equivalent_rmse) or equivalent_rmse > self.max_fit_rmse_k:
            return "high_fit_rmse"
        variance = np.diag(covariance)
        if not np.all(np.isfinite(variance) & (variance >= 0.0)):
            return "high_component_sd"
        component_sd = np.sqrt(variance) / planck_slope(temperatures)
        if not np.all(np.isfinite(component_sd) & (component_sd <= self.max_component_sd_k)):
            return "high_component_sd"
        return "accepted"


def planck_slope(temperature):
    """Local derivative at the retrieval wavelength, in radiance per kelvin."""
    return (planck(WL, temperature + 0.01) - planck(WL, temperature - 0.01)) / 0.02


def temperatures_from_radiance(radiance):
    """将两组分的正辐射转换成温度，单位 K。"""
    if not np.all(np.isfinite(radiance) & (radiance > 0)):
        return None
    return inv_planck(WL, radiance)


def temperatures_in_range(temperature):
    """对两个组分使用共同的有效掩膜。"""
    low, high = TEMPERATURE_RANGE_K
    return temperature is not None and np.all(
        np.isfinite(temperature) & (temperature >= low) & (temperature <= high)
    )


def fit_swath(radiance, weights, valid, *, lst=None, quality_limits=None):
    """按当前双视角配对方式求 2.0，中心观测参与窗口拟合。"""
    if quality_limits is not None and lst is None:
        raise ValueError("Fit quality screening requires near-nadir and oblique LST")

    def solve(row, col, window):
        included = valid[window]
        if np.count_nonzero(included) < MIN_WINDOW_PAIRS:
            return WindowResult("insufficient_observations")
        # 每个有效位置按近天底、后向的顺序提供两条观测。
        matrix = weights[window][included].reshape(-1, 2)
        observed = radiance[window][included].reshape(-1)
        try:
            solution, _, rank, singular = lstsq(matrix, observed, check_finite=False)
        except np.linalg.LinAlgError:
            return WindowResult("solver_failure")
        if not np.all(np.isfinite(solution)):
            return WindowResult("solver_failure")
        residual_rms = np.sqrt(np.mean((matrix @ solution - observed) ** 2))
        if rank != 2 or singular[0] > singular[-1] * MAX_WINDOW_CONDITION:
            return WindowResult("ill_conditioned", residual_rms=residual_rms)

        temperature = temperatures_from_radiance(solution)
        if not temperatures_in_range(temperature):
            return WindowResult("nonphysical", residual_rms=residual_rms)
        status = "accepted"
        if quality_limits is not None:
            center_slope = planck_slope(float(np.mean(lst[row, col])))
            residual_sd = residual_rms * np.sqrt(len(observed) / (len(observed) - 2))
            # A 1 K radiance-equivalent noise floor avoids zero formal variance.
            noise_sd = max(residual_sd, center_slope)
            covariance = noise_sd**2 * np.linalg.inv(matrix.T @ matrix)
            status = quality_limits.status(residual_rms, center_slope, covariance, temperature)
        return WindowResult(status, temperature, residual_rms)

    return run_windows(valid, solve, quality_limits=quality_limits)


def run_windows(valid, solve, *, bounded=False, quality_limits=None):
    """遍历完整窗口并汇总质控。无效像元与条带边缘输出 0。"""
    return run_window_methods(
        valid, lambda row, col, window: (solve(row, col, window),), (bounded,),
        quality_limits=quality_limits,
    )[0]


def run_window_methods(valid, solve, bounded, *, quality_limits=None):
    """一次遍历中心像元，为每个方法分别保留温度和质控计数。"""
    radius = WINDOW_RADIUS
    interior = valid[radius:-radius, radius:-radius]
    rows, cols = np.nonzero(interior)
    outputs = [_WindowOutput(valid.shape, interior.size, rows.size, flag, quality_limits) for flag in bounded]

    for index, (row, col) in enumerate(zip(rows + radius, cols + radius)):
        window = (slice(row - radius, row + radius + 1), slice(col - radius, col + radius + 1))
        for output, fitted in zip(outputs, solve(row, col, window), strict=True):
            output.record(index, row, col, fitted)
    return tuple(output.result() for output in outputs)


class _WindowOutput:
    """为单个方法累积有效像元、残差和求解状态。"""

    def __init__(self, shape, interior_size, observations, bounded, quality_limits):
        self.temperature = np.zeros((2, *shape), dtype=np.float32)
        self.counts = dict(no_valid_center=interior_size - observations, insufficient_observations=0,
                           attempted=0, solver_failure=0, ill_conditioned=0, nonphysical=0, accepted=0)
        if bounded:
            self.counts["temperature_bound_active"] = 0
        self.quality_limits = quality_limits
        if quality_limits is not None:
            self.counts.update(high_fit_rmse=0, high_component_sd=0)
        self.residual_rms = np.full(observations, np.nan)
        self.accepted = np.zeros(observations, dtype=bool)

    def record(self, index, row, col, fitted):
        self.counts[fitted.status] += 1
        if fitted.status != "insufficient_observations":
            self.counts["attempted"] += 1
        if fitted.temperature_bound_active:
            self.counts["temperature_bound_active"] += 1
        if fitted.residual_rms is not None:
            self.residual_rms[index] = fitted.residual_rms
        if fitted.status == "accepted":
            self.temperature[:, row, col] = fitted.temperature
            self.accepted[index] = True

    def result(self):
        def summarize(samples):
            if not samples.size:
                return dict(count=0, mean=None, p95=None)
            return dict(count=samples.size, mean=float(samples.mean()), p95=float(np.percentile(samples, 95)))

        fit_qa = dict(
            windows=self.counts,
            residual_unit="W m-2 sr-1 um-1",
            residual_rms=dict(all_solvable=summarize(self.residual_rms[np.isfinite(self.residual_rms)]),
                              accepted=summarize(self.residual_rms[self.accepted])),
        )
        if self.quality_limits is not None:
            fit_qa["fit_quality_limits"] = asdict(self.quality_limits)
        return self.temperature, fit_qa
