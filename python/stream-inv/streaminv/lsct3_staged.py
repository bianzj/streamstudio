# -*- coding: utf-8 -*-
"""SLSTR3.2 三组分温度：阳照土壤优先的窗口分阶段反演 + 两个阶段的温差硬边界（StreamStudio 的三组分参考实现）。

本文件是 StreamStudio 自有模块，不是 tools/sync-ls4t.py 的同步文件：LS4T 的 base/ 目前没有 3.2 的模块，
求解核心取自 LS4T 的 EVO 研究案例脚本并整理成可按栅格调用的形式；LS4T 把 3.2 收进 base/ 后改为同步。

算法定义：C:/work/ls4t/docs/SLSTR_COMPONENT_RETRIEVAL_DRAFT.md（2026-11-23 稿，
SHA-256 261bf947de68978bc4e66a67eb22a1e1397b201ec067fc25e2ce09539a8bb69a）第二节（输入、配准、辐射方程）、
第四节第 3 条（混合土壤的 Planck 混合）、第五节（3.1 分阶段）、第六节（3.2 温差硬边界）、第七节（质量验收）。

来源脚本（整理时逐函数对照，数值与原脚本逐位一致，见 docs/python-tasks.md 的验证一节）：
  D:/cases/ls4t/evo-slstr3-window-joint-staged-bounds-2017-2018-20261123/compare_window_methods.py
      SHA-256 eb5b593b8c53451a09e09b714afc5d8c1e730a9539eeb9a61dfb845bca2766ef
      bounded_window（两个阶段的带边界求解）、compare_scene（中心筛选、触边判定）
  D:/cases/ls4t/evo-slstr3-window-center-bounds-2017-2018-20261123/compare_slstr3.py
      SHA-256 88f034e56a0e0dc39dd41b74be9c53b169db60e7a6fdce26cf615a792eaf1dc2
      window_rows（近天底按原生像元去重）、staged（样本数与秩检查、条件数）、packet（输出筛选）
  D:/cases/ls4t/evo-slstr-boundary-only-2017-2018/compare_boundary_only.py
      SHA-256 e6525b431eb7170b55098d591533d6e053476e50fafa634eca884c9b80ae4303
      constrained（SLSQP 带约束重求）、mixture（混合土壤温度及其梯度）、temperature、packet、validity
  C:/work/ls4t/cases/slstr/amazon/solve_lsct3.py（LS4T 提交 c1bb4c2 的工作树）
      SHA-256 a4296d451976f9a6e80e1e87245d74cb56f51a1fdb24fa8617b42655447000fd
      build_view（单视角的三组分辐射权重、表观辐射、阳照土壤面积份额）。EVO 案例脚本就是调用它来准备观测的；
      该文件里的求解器 solve_scene（软先验、AATSR 月气候偏移）是另一种方案，没有取用。

三个组分的顺序固定为：阳照土壤 T_ss、阴影土壤 T_sh、植被 T_v；混合土壤 T_s 由中心像元的阳照土壤面积份额
f_sun 按 Planck 混合派生：T_s = B⁻¹[f_sun·B(T_ss) + (1 − f_sun)·B(T_sh)]。

温差硬边界（开区间，数值求解在内侧留 0.001 K）：
    混合土壤 − 植被      −4 < T_s  − T_v  < 15 K
    阳照土壤 − 阴影土壤   0 < T_ss − T_sh < 20 K
    阴影土壤 − 植被     −10 < T_sh − T_v  < 10 K
阶段一令 T_sh = T_v = T_g，拟合 (T_ss, T_g)，约束前两条（第三条恒为 0）；阶段二固定 T_ss，拟合 (T_sh, T_v)，
三条同时生效。每个阶段先看自由解（无约束最小二乘），满足边界就直接采用，越界才在可行域内按同一辐射残差目标重求。
求解不收敛或终解不可行时该像元标为无效并计数，不向外抛出。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import LinearConstraint, NonlinearConstraint, minimize

from streamcore.radiometry import inv_planck, planck
from streamcore.unified_params import HOTSPOT as _UNIFIED_HOTSPOT
from streamcore.unified_params import LST_WAVELENGTH_UM as _UNIFIED_WAVELENGTH_UM
from streamcore.unified_params import PRODUCT_TEMPERATURE_RANGE_K as _UNIFIED_PRODUCT_RANGE_K
from streaminv.rt.gap import gap_probability_hom_analytical
from streaminv.rt.hom import component_emissivities
from streaminv.rt.proportion import proportion_bidirectional_hom_one

METHOD = "SLSTR3.2"
# 2026-12-08 参数统一（streamcore.unified_params）：代表波长 10.8 → 10.5 µm；热点参数 0.25 → 0.2（不知道地类时的回退值）；
# 终解有效域 (285, 400) → 产品有效域 (200, 380)；单视角输入 LST 基本有效范围 (200, 360) → (200, 380)。
# 与 EVO 案例脚本逐位对照时须显式传入原值（wavelength_um=10.8、hotspot=0.25、output_range_k=(285, 400)）。
DEFAULT_WAVELENGTH_UM = _UNIFIED_WAVELENGTH_UM
HOTSPOT = _UNIFIED_HOTSPOT          # 均质冠层热点参数（solve_lsct3.build_view 原为 0.25）
WINDOW_RADIUS = 2                   # 5×5 窗口，含中心
MIN_SAMPLES_VIEW = 8                # 去重后每个视角的独立有效样本下限（lsct3_model.MIN_SAMPLES_VIEW）
MIXED_GAP_K = (-4.0, 15.0)          # 混合土壤 − 植被
SUN_GAP_K = (0.0, 20.0)             # 阳照土壤 − 阴影土壤
SHADE_GAP_K = (-10.0, 10.0)         # 阴影土壤 − 植被
GAPS_K = (MIXED_GAP_K, SUN_GAP_K, SHADE_GAP_K)
GAP_NAMES = ("mixed_veg", "sun_shade", "shade_veg")
BOUND_MARGIN_K = 0.001              # 开区间的数值内缩量
TOUCH_TOLERANCE_K = 0.002           # 终解温差距端点不超过此值记为“触边”
NUMERICAL_TEMPERATURE_RANGE_K = (120.0, 550.0)  # 优化变量的数值范围，不是质量门槛
INPUT_LST_MIN_K = 285.0             # 两个视角的输入 LST 下限（草案第七节：EVO 白天，适用区域待审）
OUTPUT_RANGE_K = tuple(_UNIFIED_PRODUCT_RANGE_K)   # 四项终解的共同有效范围（产品有效域；原 (285, 400)）
INPUT_RANGE_K = tuple(_UNIFIED_PRODUCT_RANGE_K)    # 单视角输入温度的基本有效范围（build_view；原 (200, 360)）
LAI_RANGE = (0.05, 10.0)            # (下限, 上限]，下限不含

POOLED = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])   # 阶段一：阴影土壤与植被合并
REST = np.eye(3)[:, 1:]                                     # 阶段二：阴影土壤、植被

STATUSES = ("not_attempted", "ok", "insufficient_independent_observations", "rank_deficient",
            "optimizer_failed", "nonphysical", "outside_output_range", "solver_failure", "edge")
(NOT_ATTEMPTED, OK, INSUFFICIENT, RANK_DEFICIENT, OPTIMIZER_FAILED, NONPHYSICAL, OUTSIDE_RANGE, SOLVER_FAILURE,
 EDGE) = range(len(STATUSES))
# 触边位（touching 波段）：每条边界的下端、上端各一位
TOUCH_BITS = {f"{name}:{side}": 1 << (2 * i + j) for i, name in enumerate(GAP_NAMES) for j, side in enumerate(("lower", "upper"))}


class BoundedSolveError(RuntimeError):
    """带边界的窗口求解不收敛或终解不可行（案例脚本里的 RuntimeError / 初值断言）。"""


# ---------------------------------------------------------------------------
# 辐射换算（与案例脚本同一组函数：LS4T base.radiometry 的 planck / inv_planck）
# ---------------------------------------------------------------------------
# 将温度规范为数组，以波长在前的参数顺序调用共享辐射函数。
def _planck(wavelength_um, temperature):
    return planck(wavelength_um, np.asarray(temperature))


def planck_slope(wavelength_um, temperature):
    """Planck 函数对温度的局地导数（辐射 / K），中心差分 ±0.01 K。"""
    return (planck(wavelength_um, temperature + 0.01) - planck(wavelength_um, temperature - 0.01)) / 0.02


def temperatures_from_radiance(wavelength_um, radiance):
    """组分黑体辐射 → 温度；有非正或非有限值时返回 None。"""
    if not np.all(np.isfinite(radiance) & (radiance > 0)):
        return None
    return np.asarray(inv_planck(wavelength_um, radiance), dtype=float)


def mixture(wavelength_um, temperatures, fraction):
    """(T_ss, T_sh, T_v) 的混合土壤 − 植被温差及其对三个温度的梯度。"""
    x = _planck(wavelength_um, temperatures)
    mixed_radiance = fraction * x[0] + (1 - fraction) * x[1]
    mixed = float(inv_planck(wavelength_um, mixed_radiance))
    gradient = np.array([fraction * planck_slope(wavelength_um, temperatures[0]) / planck_slope(wavelength_um, mixed),
                         (1 - fraction) * planck_slope(wavelength_um, temperatures[1]) / planck_slope(wavelength_um, mixed), -1.0])
    return mixed - temperatures[2], gradient


def mixed_soil_temperature(wavelength_um, sunlit, shaded, fraction):
    """草案第四节第 3 条：按中心像元阳照土壤面积份额在辐射空间混合。"""
    return float(inv_planck(wavelength_um, fraction * _planck(wavelength_um, sunlit) + (1 - fraction) * _planck(wavelength_um, shaded)))


# ---------------------------------------------------------------------------
# 单视角的辐射模型（solve_lsct3.build_view 的计算部分）
# ---------------------------------------------------------------------------
# 将单视场组分权重、观测值和可用像元标记绑定到同一网格。
@dataclass
class View:
    weights: np.ndarray        # (行, 列, 3)：阳照土壤、阴影土壤、植被的有效辐射权重
    radiance: np.ndarray       # (行, 列)：表观辐射 W m-2 sr-1 um-1
    good: np.ndarray           # (行, 列) bool：几何、辅助量、温度与辐射模型都有效
    temperature: np.ndarray    # (行, 列)：输入温度 K（无效为 NaN），用于 285 K 输入筛选
    sun_fraction: np.ndarray   # (行, 列)：阳照土壤面积占全部土壤面积的比例 f_sun
    counts: dict = field(default_factory=dict)


def build_view(temperature, view_zenith, view_azimuth, solar_zenith, solar_azimuth, lai, soil_emissivity, leaf_emissivity, *,
               clear=None, wavelength_um=DEFAULT_WAVELENGTH_UM, observation="lst", hotspot=HOTSPOT, storage_dtype=None) -> View:
    """由一个视角的输入算三组分权重、表观辐射和阳照土壤份额。所有输入是同形状的二维数组（角度为度）。

    observation："lst" 表示输入是该视角的方向地表温度（已做大气与发射率校正），表观辐射 = B(LST)·ε_eff，
    ε_eff 为同一组 TiRT 四组分热权重之和（方向有效发射率；2026-12-14 起，原为 LS4T 半球覆盖度混合 + 5% 散射、上限 0.995），
    因此等温像元的反演温度等于输入温度；
    "brightness_temperature" 表示输入是地表出射亮温，表观辐射 = B(T_b)。
    clear：可用掩膜（True 为可用，等价于 LS4T 的“无云且土地覆盖有效”），缺省全部可用。
    storage_dtype：LS4T 的 build_view 把权重、辐射、份额存成 float32；与案例脚本逐位对照时传 np.float32，
    缺省 None 不做量化（按输入精度计算）。
    """
    if observation not in ("lst", "brightness_temperature"):
        raise ValueError("observation 须为 lst 或 brightness_temperature")
    tlst, vza, vaa, sza, saa, lai, es, ev = (np.asarray(a) for a in (temperature, view_zenith, view_azimuth, solar_zenith,
                                                                      solar_azimuth, lai, soil_emissivity, leaf_emissivity))
    shape = tlst.shape
    if tlst.ndim != 2 or any(a.shape != shape for a in (vza, vaa, sza, saa, lai, es, ev)):
        raise ValueError("build_view 的输入须为同形状的二维数组")
    clear = np.ones(shape, bool) if clear is None else np.asarray(clear, bool)
    with np.errstate(invalid="ignore"):
        geometry_ok = ((sza >= 0) & (sza < 90) & (vza >= 0) & (vza < 80) & (saa >= 0) & (saa <= 360) & (vaa >= 0) & (vaa <= 360))
        ancillary_ok = (lai > LAI_RANGE[0]) & (lai <= LAI_RANGE[1]) & (es > 0) & (es <= 1) & (ev > 0) & (ev <= 1)
        temperature_ok = (tlst >= INPUT_RANGE_K[0]) & (tlst <= INPUT_RANGE_K[1])
    valid = clear & geometry_ok & ancillary_ok & temperature_ok
    counts = {"samples": int(tlst.size), "masked": int(np.count_nonzero(~clear)), "invalid_geometry": int(np.count_nonzero(~geometry_ok)),
              "invalid_ancillaries": int(np.count_nonzero(~ancillary_ok)), "invalid_temperature": int(np.count_nonzero(~temperature_ok))}
    dtype = np.float64 if storage_dtype is None else storage_dtype
    out_temperature = np.where(np.isfinite(tlst), tlst, np.nan).astype(dtype)
    weights = np.zeros((*shape, 3), dtype)
    radiance_out = np.zeros(shape, dtype)
    good = np.zeros(shape, bool)
    sun_fraction = np.zeros(shape, dtype)
    if valid.any():
        r, c = np.nonzero(valid)
        lai, es, ev, vza, sza, saa, vaa, tlst = (a[valid] for a in (lai, es, ev, vza, sza, saa, vaa, tlst))
        sza = np.minimum(sza, 89.9)
        relative = np.abs(vaa - saa)
        eff = component_emissivities(lai, hotspot, es, ev, vza, sza, relative)
        weight = np.column_stack((eff[0], eff[1], eff[2] + eff[3]))
        if observation == "lst":
            # 2026-12-14（E1-1）：方向有效发射率取同一组 TiRT 四组分权重之和（与引擎、inv.split_window 同一口径），
            # 不再用 LS4T 的半球覆盖度近似 fvc = 1 − exp(−0.825·LAI·0.5) + 5% 散射、上限 0.995——
            # 那是第二套发射率关系，与上面的权重不自洽，等温像元会反演偏冷约 1–1.5 K。
            radiance = planck(wavelength_um, tlst) * weight.sum(axis=1)
        else:
            radiance = planck(wavelength_um, tlst)
        usable = np.isfinite(weight).all(1) & (weight >= -1e-6).all(1) & np.isfinite(radiance)
        ri, ci = r[usable], c[usable]
        weights[ri, ci] = weight[usable]
        radiance_out[ri, ci] = radiance[usable]
        good[ri, ci] = True
        sun_fraction[ri, ci] = np.clip(gap_probability_hom_analytical(lai[usable], sza[usable]), 0, 1)
    counts["invalid_rt"] = int(np.count_nonzero(valid) - np.count_nonzero(good))
    counts["good"] = int(np.count_nonzero(good))
    return View(weights, radiance_out, good, out_temperature, sun_fraction, counts)


def sun_proportions(lai, view_zenith, solar_zenith, relative_azimuth, hotspot=HOTSPOT):
    """诊断用：视场内阳照土壤、阴影土壤、阳照叶片、阴影叶片的可见面积比例（LS4T 均质冠层几何）。"""
    return proportion_bidirectional_hom_one(lai, hotspot, view_zenith, solar_zenith, relative_azimuth)


# ---------------------------------------------------------------------------
# 窗口观测（compare_slstr3.window_rows，hold_out=False：窗口含中心）
# ---------------------------------------------------------------------------
def window_rows(views, masks, window, native=None, distance=None):
    """取一个 5×5 窗口的独立观测行。views / masks 依次为近天底、斜视。

    近天底：同一个原生近天底像元被映射到窗口内多个位置时只留一行——中心优先，其余按配准距离从小到大；
    native 为 (原生行号, 原生列号) 两个整数数组（负值表示未配准），缺省表示输入已逐像元独立、不需要去重。
    斜视：窗口内全部有效位置。返回 (权重 n×3, 辐射 n, [近天底行数, 斜视行数])。
    """
    center = (WINDOW_RADIUS, WINDOW_RADIUS)
    weights, radiance, counts = [], [], []
    for index, (view, mask) in enumerate(zip(views, masks)):
        good = mask[window].copy()
        if index == 0 and native is not None:
            native_window = np.stack([native[0][window], native[1][window]], axis=-1)
            good &= (native_window >= 0).all(axis=-1)
            if distance is None:
                order_key = np.zeros(good.shape)
            else:
                order_key = np.asarray(distance[window], dtype=float)
                order_key = np.where(np.isfinite(order_key), order_key, np.inf)
            locations = np.argwhere(good)
            order = sorted(map(tuple, locations), key=lambda rc: (rc != center, order_key[rc]))
            unique = {}
            for rc in order:
                unique.setdefault(tuple(native_window[rc]), rc)
            good[:] = False
            for rc in unique.values():
                good[rc] = True
        counts.append(int(good.sum()))
        weights.append(view.weights[window][good])
        radiance.append(view.radiance[window][good])
    return np.vstack(weights).astype(float), np.concatenate(radiance).astype(float), counts


def window_support(w, counts, min_samples_view=MIN_SAMPLES_VIEW):
    """样本数与可辨识性检查（compare_slstr3.staged 的门槛部分）。返回 (状态, 条件数[三列, 阶段一, 阶段二])。"""
    if min(counts) < min_samples_view:
        return "insufficient_independent_observations", None
    pooled = np.column_stack((w[:, 0], w[:, 1] + w[:, 2]))
    remainder = w[:, 1:]
    designs = (w, pooled, remainder)
    singular = [np.linalg.svd(matrix, compute_uv=False) for matrix in designs]
    if any(s[-1] <= np.finfo(float).eps * max(matrix.shape) * s[0] for matrix, s in zip(designs, singular)):
        return "rank_deficient", None
    return "ok", [float(s[0] / s[-1]) for s in singular]


# ---------------------------------------------------------------------------
# 带边界的窗口求解（compare_boundary_only.constrained + compare_window_methods.bounded_window）
# ---------------------------------------------------------------------------
def constrained(wavelength_um, target, h, candidate, differences, *, mix, transform, start):
    """自由解 candidate 可行则原样返回；否则以 start 为初值，在温度空间用 SLSQP 最小化同一个辐射二次型。

    target：自由解（组分辐射）；h：正规矩阵 AᵀA；differences：[(系数, 区间, 常数项)] 线性温差约束；
    mix：中心像元的阳照土壤份额（混合土壤 − 植被的非线性约束）；transform：(映射, 偏移) 把优化变量还原成 (T_ss, T_sh, T_v)。
    返回 (温度, 是否重求)。不收敛或终解不可行时抛 BoundedSolveError。
    """
    mapping, offset = transform
    eps = BOUND_MARGIN_K
    scale = max(np.diag(h).max() * planck_slope(wavelength_um, 300.) ** 2, 1e-12)

    # 同时返回缩放后的辐亮度二次损失和对温度的解析梯度。
    def objective(t):
        x = _planck(wavelength_um, t) - target
        hx = h @ x
        return float(.5 * x @ hx / scale), planck_slope(wavelength_um, t) * hx / scale

    # 先恢复完整组分温度，再计算混合温差约束及其导数。
    def condition(t):
        return mixture(wavelength_um, mapping @ t + offset, mix)

    constraints = []
    for w, interval, off in differences:
        constraints.append(LinearConstraint(w, interval[0] + eps - off, interval[1] - eps - off))
    constraints.append(NonlinearConstraint(
        lambda t: condition(t)[0], MIXED_GAP_K[0] + eps, MIXED_GAP_K[1] - eps, jac=lambda t: condition(t)[1] @ mapping,
    ))

    # 检查数值是否严格落在扣除两端安全裕量后的开区间内。
    def inside(value, interval, margin):
        return interval[0] + margin < value < interval[1] - margin

    # 依次核对温度界限、线性温差与非线性混合温差，拒绝边界外解。
    def feasible(t):
        if t is None or not np.all((t > NUMERICAL_TEMPERATURE_RANGE_K[0]) & (t < NUMERICAL_TEMPERATURE_RANGE_K[1])):
            return False
        if not all(inside(float(w @ t + off), interval, eps * .98) for w, interval, off in differences):
            return False
        return inside(condition(t)[0], MIXED_GAP_K, eps * .98)

    if feasible(candidate):
        return candidate, False
    if not feasible(start):
        raise BoundedSolveError(f"infeasible initializer {np.asarray(start).tolist()}")
    result = minimize(objective, start, jac=True, method="SLSQP", bounds=[NUMERICAL_TEMPERATURE_RANGE_K] * len(target),
                      constraints=constraints, options={"ftol": 1e-12, "maxiter": 250})
    if not result.success or not feasible(result.x):
        raise BoundedSolveError(f"bounded optimization did not converge: {result.message}; {result.x.tolist()}")
    return result.x, True


def bounded_window(w, y, fraction, wavelength_um=DEFAULT_WAVELENGTH_UM):
    """一个窗口的两阶段带边界求解。w：n×3 权重，y：n 条表观辐射，fraction：中心像元阳照土壤份额。

    返回 (三组分黑体辐射 [阳照土壤, 阴影土壤, 植被], (阶段一是否重求, 阶段二是否重求))。
    """
    grouped = w @ POOLED
    group_fit = np.linalg.lstsq(grouped, y, rcond=None)[0]
    t_group_free = temperatures_from_radiance(wavelength_um, group_fit)
    t_group, refit1 = constrained(
        wavelength_um, group_fit, grouped.T @ grouped, t_group_free,
        [(np.array([1., -1.]), SUN_GAP_K, 0.)],
        mix=fraction, transform=(POOLED, np.zeros(3)), start=np.array([305., 300.]),
    )
    sun, shared = t_group
    rest = w[:, 1:]
    y_rest = y - w[:, 0] * _planck(wavelength_um, sun)
    rest_fit = np.linalg.lstsq(rest, y_rest, rcond=None)[0]
    t_rest_free = temperatures_from_radiance(wavelength_um, rest_fit)
    t_rest, refit2 = constrained(
        wavelength_um, rest_fit, rest.T @ rest, t_rest_free,
        [(np.array([-1., 0.]), SUN_GAP_K, sun), (np.array([1., -1.]), SHADE_GAP_K, 0.)],
        mix=fraction, transform=(REST, np.array([sun, 0., 0.])), start=np.array([shared, shared]),
    )
    return _planck(wavelength_um, [sun, *t_rest]), (refit1, refit2)


# ---------------------------------------------------------------------------
# 单窗口的完整流程与输出筛选（compare_window_methods.compare_scene + compare_slstr3.packet）
# ---------------------------------------------------------------------------
# 保存单个窗口的求解状态与组分估计，供整景输出和质量统计使用。
@dataclass
class WindowSolution:
    status: str
    sunlit_soil: float = np.nan
    shaded_soil: float = np.nan
    vegetation: float = np.nan
    mixed_soil: float = np.nan
    gaps: tuple = ()                    # (混合土壤−植被, 阳照−阴影, 阴影土壤−植被) K
    refit: tuple = (False, False)       # 两个阶段是否触发带约束重求
    touching: tuple = ()                # 触边项，如 "mixed_veg:upper"
    samples: tuple = (0, 0)             # 去重后近天底、斜视的独立样本数
    conditions: tuple = ()              # 条件数：三列、阶段一、阶段二
    radiance_rmse: float = np.nan       # 窗口辐射残差 RMS
    message: str = ""

    # 固定返回顺序为混合土壤、植被、阳照土壤、阴影土壤。
    @property
    def components(self):
        return self.mixed_soil, self.vegetation, self.sunlit_soil, self.shaded_soil


def retrieve_window(w, y, counts, fraction, *, wavelength_um=DEFAULT_WAVELENGTH_UM, output_range_k=OUTPUT_RANGE_K,
                    min_samples_view=MIN_SAMPLES_VIEW) -> WindowSolution:
    """对一个窗口的观测行求 3.2 解并做输出筛选。任何数值失败都变成状态，不抛出。"""
    counts = tuple(int(n) for n in counts)
    try:
        status, conditions = window_support(w, counts, min_samples_view)
    except np.linalg.LinAlgError as exc:
        return WindowSolution("solver_failure", samples=counts, message=f"LinAlgError: {exc}")
    if status != "ok":
        return WindowSolution(status, samples=counts)
    conditions = tuple(conditions)
    try:
        x, refit = bounded_window(w, y, fraction, wavelength_um)
    except BoundedSolveError as exc:
        return WindowSolution("optimizer_failed", samples=counts, conditions=conditions, message=str(exc))
    except (np.linalg.LinAlgError, FloatingPointError, ValueError, ZeroDivisionError) as exc:
        return WindowSolution("solver_failure", samples=counts, conditions=conditions, message=f"{type(exc).__name__}: {exc}")
    rmse = float(np.sqrt(np.mean((y - w @ x) ** 2)))
    t = temperatures_from_radiance(wavelength_um, x)
    if t is None or not np.isfinite(t).all():
        return WindowSolution("nonphysical", samples=counts, conditions=conditions, refit=tuple(refit), radiance_rmse=rmse)
    mix_gap, _ = mixture(wavelength_um, t, fraction)
    mixed = mix_gap + t[2]
    gaps = (float(mix_gap), float(t[0] - t[1]), float(t[1] - t[2]))
    low, high = output_range_k
    inside = not ((t < low).any() or (t > high).any()) and low <= mixed <= high
    touching = tuple(f"{name}:{side}" for name, gap, limits in zip(GAP_NAMES, gaps, GAPS_K)
                     for side, endpoint in zip(("lower", "upper"), limits) if abs(gap - endpoint) <= TOUCH_TOLERANCE_K)
    return WindowSolution("ok" if inside else "outside_output_range", float(t[0]), float(t[1]), float(t[2]), float(mixed),
                          gaps, tuple(bool(v) for v in refit), touching, counts, conditions, rmse)


# ---------------------------------------------------------------------------
# 整景：窗口解直接写入中心像元。两种执行方式，算法相同：
#   - 整景编译核 streaminv.lsct3_scene_kernel（numba，缺省）；
#   - 逐窗口 Python 循环 retrieve_scene_per_window（上面的函数逐个中心调用）：numba 不可用或整景核出错时的执行回退，
#     也是整景核的对照基准与少数窗口（编译的边界解自检不过等）的重算手段。
# ---------------------------------------------------------------------------
class SceneArrays:
    """整景反演的公共部分：中心像元的入选、输出数组、单个中心的参考求解、结果登记与计数。两种执行方式共用。"""

    # 检查双视场尺寸并建立可解中心掩膜，排除窗口越界的边缘。
    def __init__(self, nadir: View, oblique: View, native, input_min_k):
        shape = nadir.good.shape
        if oblique.good.shape != shape:
            raise ValueError("两个视角须在同一网格上")
        self.nadir, self.oblique, self.native, self.shape = nadir, oblique, native, shape
        rows, cols = shape
        radius = WINDOW_RADIUS
        with np.errstate(invalid="ignore"):
            warm = (nadir.temperature >= input_min_k) & (oblique.temperature >= input_min_k)
        self.masks = [nadir.good & warm, oblique.good & warm]
        self.eligible = self.masks[0] & self.masks[1]
        if native is not None:
            self.eligible &= (native[0] >= 0) & (native[1] >= 0)
        self.edge = np.ones(shape, bool)
        if rows > 2 * radius and cols > 2 * radius:
            self.edge[radius:-radius, radius:-radius] = False
        self.centers = np.argwhere(self.eligible & ~self.edge)

    # 按整景尺寸预分配温度、状态和诊断层，缺测数值以 NaN 初始化。
    def outputs(self) -> dict:
        rows, cols = self.shape
        status = np.zeros(self.shape, np.uint8)
        status[self.eligible & self.edge] = EDGE
        return {"temperature": np.full((4, rows, cols), np.nan), "status": status, "samples": np.zeros((2, rows, cols), np.uint16),
                "condition": np.full((3, rows, cols), np.nan), "radiance_rmse": np.full(self.shape, np.nan),
                "refit": np.zeros(self.shape, np.uint8), "touching": np.zeros(self.shape, np.uint8),
                "gaps": np.full((3, rows, cols), np.nan)}

    def solve_center(self, row, col, distance, wavelength_um, output_range_k, min_samples_view) -> WindowSolution:
        """一个中心像元的参考求解（window_rows → retrieve_window）。任何失败只记状态。"""
        radius = WINDOW_RADIUS
        window = (slice(row - radius, row + radius + 1), slice(col - radius, col + radius + 1))
        try:
            fraction = float(self.oblique.sun_fraction[row, col])
            if not (np.isfinite(fraction) and 0.0 <= fraction <= 1.0):
                raise ValueError(f"阳照土壤份额无效：{fraction}")
            w, y, counts = window_rows((self.nadir, self.oblique), self.masks, window, self.native, distance)
            return retrieve_window(w, y, counts, fraction, wavelength_um=wavelength_um, output_range_k=output_range_k,
                                   min_samples_view=min_samples_view)
        except Exception as exc:  # noqa: BLE001  单个窗口失败只记状态
            return WindowSolution("solver_failure", message=f"{type(exc).__name__}: {exc}")

    # 把单个窗口的解写回中心格点，同时累计失败原因。
    @staticmethod
    def record(out, row, col, solution: WindowSolution, messages: dict) -> None:
        out["status"][row, col] = STATUSES.index(solution.status)
        out["samples"][:, row, col] = solution.samples
        if solution.conditions:
            out["condition"][:, row, col] = solution.conditions
        out["radiance_rmse"][row, col] = solution.radiance_rmse
        out["refit"][row, col] = int(solution.refit[0]) | (int(solution.refit[1]) << 1)
        if solution.status == "ok":
            out["temperature"][:, row, col] = solution.components
            out["gaps"][:, row, col] = solution.gaps
            for tag in solution.touching:
                out["touching"][row, col] |= TOUCH_BITS[tag]
        if solution.message:
            key = f"{solution.status}: {solution.message[:160]}"
            messages[key] = messages.get(key, 0) + 1

    # 根据状态、重拟合和触界记录整理整景统计与算法配置。
    def finish(self, out, messages, wavelength_um, input_min_k, output_range_k, min_samples_view) -> dict:
        status, refit, touching = out["status"], out["refit"], out["touching"]
        accepted = status == OK
        counts = {name: int(np.count_nonzero(status == code)) for code, name in enumerate(STATUSES)}
        counts["eligible_centers"] = int(np.count_nonzero(self.eligible))
        counts["attempted"] = int(len(self.centers))
        counts["refit_stage1"] = int(np.count_nonzero(accepted & ((refit & 1) > 0)))
        counts["refit_stage2"] = int(np.count_nonzero(accepted & ((refit & 2) > 0)))
        counts["refit_either_stage"] = int(np.count_nonzero(accepted & (refit > 0)))
        counts["touching_bounds"] = {tag: int(np.count_nonzero(accepted & ((touching & bit) > 0))) for tag, bit in TOUCH_BITS.items()}
        out.update({
            "sun_fraction": np.where(self.oblique.good, self.oblique.sun_fraction, np.nan), "counts": counts, "messages": messages,
            "settings": {"method": METHOD, "wavelength_um": float(wavelength_um), "window": "centered_5x5_including_center",
                         "minimum_independent_rows_per_view": int(min_samples_view), "input_pair_floor_k": float(input_min_k),
                         "output_range_k": [float(v) for v in output_range_k],
                         "temperature_gaps_k": dict(zip(GAP_NAMES, GAPS_K)), "numerical_bound_margin_k": BOUND_MARGIN_K,
                         "touch_tolerance_k": TOUCH_TOLERANCE_K, "hotspot": HOTSPOT}})
        return out


def retrieve_scene_per_window(nadir: View, oblique: View, *, native=None, distance=None, wavelength_um=DEFAULT_WAVELENGTH_UM,
                              input_min_k=INPUT_LST_MIN_K, output_range_k=OUTPUT_RANGE_K, min_samples_view=MIN_SAMPLES_VIEW,
                              progress=None) -> dict:
    """逐中心像元的 Python 循环（参考执行方式）：每个窗口 window_rows → retrieve_window。返回值同 retrieve_scene。"""
    import time
    started = time.perf_counter()
    scene = SceneArrays(nadir, oblique, native, input_min_k)
    out = scene.outputs()
    messages: dict[str, int] = {}
    total = len(scene.centers)
    for index, (row, col) in enumerate(scene.centers):
        solution = scene.solve_center(row, col, distance, wavelength_um, output_range_k, min_samples_view)
        scene.record(out, row, col, solution, messages)
        if progress is not None and (index % 500 == 499 or index + 1 == total):
            progress(index + 1, total)
    result = scene.finish(out, messages, wavelength_um, input_min_k, output_range_k, min_samples_view)
    result["execution"] = {"path": "per-window", "attempted": int(total), "seconds": round(time.perf_counter() - started, 3)}
    return result


def retrieve_scene(nadir: View, oblique: View, *, native=None, distance=None, wavelength_um=DEFAULT_WAVELENGTH_UM,
                   input_min_k=INPUT_LST_MIN_K, output_range_k=OUTPUT_RANGE_K, min_samples_view=MIN_SAMPLES_VIEW,
                   progress=None) -> dict:
    """对整幅（已配准到斜视网格的）双视角观测做 3.2 反演。

    中心像元须两个视角都有效且输入温度都不低于 input_min_k；窗口内参与拟合的位置同样要求两个视角的输入温度都达标
    （input_pair_rule = both_views_at_or_above_minimum）。阳照土壤份额取斜视视角在中心像元的值。
    单个窗口的任何失败只记状态，不中止。返回各产品数组与计数：
      temperature (4, 行, 列)：混合土壤、植被、阳照土壤、阴影土壤（K，无效为 NaN，四项共用有效掩膜）；
      status (行, 列) uint8：STATUSES 的下标；samples (2, 行, 列)；condition (3, 行, 列)；radiance_rmse；
      refit (行, 列) uint8：1 = 阶段一重求，2 = 阶段二重求；touching (行, 列) uint8：TOUCH_BITS 的位；
      gaps (3, 行, 列)；sun_fraction (行, 列)；counts：各状态与各触边项的像元数；
      execution：执行方式。path = "scene-kernel"（整景编译核）或 "per-window-fallback"（整景核不可用或出错，
      退回逐窗口 Python 循环，这时另有 reason）；另有耗时与由 SLSQP 重算的窗口数。
    执行方式不是算法开关：两条路径是同一算法，调用方不能选择，只在整景核不能用时自动退回。
    """
    arguments = dict(native=native, distance=distance, wavelength_um=wavelength_um, input_min_k=input_min_k,
                     output_range_k=output_range_k, min_samples_view=min_samples_view, progress=progress)
    try:
        from streaminv import lsct3_scene_kernel as kernel
        if not kernel.AVAILABLE:
            raise kernel.KernelUnavailable("缺 numba")
        return kernel.retrieve_scene(nadir, oblique, **arguments)
    except Exception as exc:  # noqa: BLE001  整景核不可用、编译失败或运行出错：退回逐窗口求解
        reason = str(exc) if type(exc).__name__ == "KernelUnavailable" else f"{type(exc).__name__}: {exc}"
    result = retrieve_scene_per_window(nadir, oblique, **arguments)
    result["execution"].update(path="per-window-fallback", reason=reason, missingNumba=reason == "缺 numba")
    return result
