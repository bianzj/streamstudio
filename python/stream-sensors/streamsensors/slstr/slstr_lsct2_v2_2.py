"""SLSTR 2.2：两阶段反演，并在中心单点应用温差硬边界。

流程和模块
1. slstr_lsct2_v2_1.fit_swath 运行邻域反演、1 K 代表性误差和中心单点 MAP。
2. bounded_temperature 检查 -4 K < Ts - Tv < 15 K。
3. 越界时在温度空间联合调整两组分，最小化相同的中心辐射 MAP 目标。
4. 沿用 2.1 的终解质量筛选，另记录触发温差边界的像元数。
"""

import numpy as np
from scipy.optimize import LinearConstraint, minimize

from streamcore.radiometry import planck
from streamsensors.slstr import slstr_lsct2_v2_0 as v20
from streamsensors.slstr import slstr_lsct2_v2_1 as v21

TEMPERATURE_GAP_K = (-4.0, 15.0)
BOUND_MARGIN_K = 0.001
NUMERICAL_TEMPERATURE_RANGE_K = (120.0, 550.0)


def fit_swath(radiance, weights, valid, nadir, lst, *, quality_limits=None):
    """复用与 2.1 相同的窗口和中心观测，以硬边界完成中心求解。"""
    result, fit_qa = v21.fit_swath(
        radiance, weights, valid, nadir, lst, finish=bounded_temperature, quality_limits=quality_limits,
    )
    record_bound_qa(fit_qa)
    return result, fit_qa


def record_bound_qa(fit_qa):
    """记录中心硬边界和数值裕度。"""
    fit_qa["temperature_gap_k"] = TEMPERATURE_GAP_K
    fit_qa["temperature_gap_margin_k"] = BOUND_MARGIN_K


def bounded_temperature(mean, covariance):
    """只在自由解越界时重求，两组分共同承担辐射残差。"""
    candidate = v20.temperatures_from_radiance(mean)
    lower = TEMPERATURE_GAP_K[0] + BOUND_MARGIN_K
    upper = TEMPERATURE_GAP_K[1] - BOUND_MARGIN_K
    if candidate is not None and lower <= candidate[0] - candidate[1] <= upper:
        return candidate, False

    precision = np.linalg.inv(covariance)
    scale = max(np.diag(precision).max() * v21.planck_slope(300.0) ** 2, 1e-12)

    def objective(temperature):
        # 以温度表达硬边界，以辐射残差和后验精度构造 MAP 目标。
        delta = planck(v20.WL, temperature) - mean
        direction = precision @ delta
        gradient = v21.planck_slope(temperature) * direction
        return 0.5 * (delta @ direction) / scale, gradient / scale

    initial_level = 300.0 if candidate is None else np.clip(candidate.mean(), 200.0, 400.0)
    result = minimize(
        objective, np.full(2, initial_level), jac=True, method="SLSQP",
        bounds=[NUMERICAL_TEMPERATURE_RANGE_K] * 2,
        constraints=[LinearConstraint([1.0, -1.0], lower, upper)],
        options={"ftol": 1e-12, "maxiter": 250},
    )
    tolerance = 0.02 * BOUND_MARGIN_K
    if result.success and lower - tolerance <= result.x[0] - result.x[1] <= upper + tolerance:
        return result.x, True
    return None, True
