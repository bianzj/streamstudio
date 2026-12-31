# -*- coding: utf-8 -*-
"""SLSTR3.2 的整景编译核（numba）：streaminv.lsct3_staged 同一算法的整景执行方式（StreamStudio 自有模块）。

这不是另一个算法版本：算法定义、常数、门槛都取自 streaminv.lsct3_staged（运行时作为参数传进编译核，
核内不保存任何算法常数），逐窗口的 Python 实现保留为执行回退与对照基准。组织方式参考 LS4T 两组分的批处理核
streamsensors.slstr.slstr_lsct2_batch：编译的求解 + 少数窗口回退到 scipy。

编译核（_solve_centers，prange 并行，核内不抛异常，全部用状态码）对每个中心像元做：
  1. 5×5 窗口观测行：近天底按原生像元去重（中心优先，其余按配准距离从小到大，同距按行优先顺序），
     斜视取全部有效位置；行的排列顺序与 lsct3_staged.window_rows 相同。
  2. 每视角独立样本数门槛；三个设计矩阵（三列、阶段一合并、阶段二）的奇异值、秩判定与条件数。
  3. 两个阶段的无约束最小二乘（自由解）、可行性判定；自由解可行就直接采用。
  4. 自由解越界时的带约束重求（编译）：见 _stage_solve。
  5. 输出筛选、触边位图、窗口辐射残差。
线性代数不用 LAPACK：窗口矩阵最多 50×3，奇异值与最小二乘都用单边 Jacobi（Hestenes）旋转，
相对精度与 LAPACK 的 SVD 同级，没有外部库的线程安全与缓冲区数量问题，也不会抛异常。

带约束重求（_stage_solve）：两个阶段都是二维问题。目标函数在辐射空间是凸二次型，经逐坐标单调的 Planck 变换后
在温度空间只有一个驻点（自由解），所以自由解不可行时约束最优解一定在可行域边界上。做法：沿每条约束边
（线性温差边显式；混合土壤 − 植被的非线性边给定一个变量可显式解出另一个）扫描目标函数，找出每段可行边上的
局部极小（边内极小用解析导数二分求根，段端点即两条约束的交点用可行性二分定位），对每个候选点验 KKT 条件
（乘子非负），取目标函数最小者。编译解只在下列自检全部通过时采用：
  - 最优候选满足 KKT，并且按 lsct3_staged.constrained 的同一可行性判据（内缩 0.98 × 0.001 K）可行；
  - 可行域边界上只有这一个满足 KKT 的局部极小（唯一局部极小 = 全局极小，SLSQP 收敛时也只能到这一点）；
  - 没有候选落在数值温度上下限上，扫描过程没有数值异常。
任何一项不过，该窗口标为“交给参考实现”，由 lsct3_staged 的逐窗口 Python 函数（scipy SLSQP）整窗重算，
SLSQP 也失败的按原规则标 optimizer_failed。阳照土壤份额无效、观测含非有限值等异常窗口同样交给参考实现，
因此这些窗口的状态与消息文本和逐窗口路径完全相同。
"""
from __future__ import annotations

import math
import time

import numpy as np

from streamcore import optional
from streamcore.radiometry import planck_c1, planck_c2
from streaminv import lsct3_staged as s3

numba = optional.optional_module("numba", "SLSTR3.2 整景编译核；缺失时退回逐窗口求解（结果相同，耗时显著增加）")
AVAILABLE = bool(numba)
if AVAILABLE:
    njit, prange = numba.njit, numba.prange
else:  # 没有 numba：装饰器直通，函数仍可导入（retrieve_scene 不会走到这里的核）
    njit, prange = optional.FALLBACKS["passthrough_decorator"], range

# 参数数组 P 的下标（算法常数与辐射常数都在运行时传入，不冻结进编译缓存）
(I_C1, I_C2, I_WL, I_WL5, I_MIX_LO, I_MIX_HI, I_SUN_LO, I_SUN_HI, I_SHADE_LO, I_SHADE_HI, I_MARGIN, I_TOUCH,
 I_NUM_LO, I_NUM_HI, I_OUT_LO, I_OUT_HI, N_PARAMETERS) = range(17)

REFERENCE = 255                 # 内部状态：交给 lsct3_staged 的逐窗口参考实现
MAX_ROWS = 2 * (2 * s3.WINDOW_RADIUS + 1) ** 2
BLOCK = 256                     # prange 的分块（每块共用一组工作数组）
CHUNK = 1 << 18                 # 每次调用编译核处理的中心像元数（之间报告进度）
STAGE1_STEP_K = 0.5             # 阶段一沿约束边扫描的步长（数值温度范围内）
STAGE2_POINTS = 240             # 阶段二每条约束边的扫描点数（范围约 21 K）
FEASIBLE_SLACK_K = 1e-10        # 扫描时其它约束的容差（远小于可行性判据的 0.02 × 内缩量）
MAX_CANDIDATES = 32
# 交给参考实现的原因（info 数组；阶段一为 10 + 代码，阶段二为 20 + 代码）
REASONS = {0: "", 1: "no_boundary_candidate", 2: "best_candidate_fails_kkt", 3: "several_local_minima",
           4: "candidate_at_numerical_limit", 5: "scan_anomaly", 6: "final_point_not_feasible", 7: "too_many_candidates"}
INFO_BAD_FRACTION, INFO_NONFINITE, INFO_CHUNK_FAILED = 30, 31, 40


# ---------------------------------------------------------------------------
# 辐射换算：与 streamcore.radiometry.planck / inv_planck 相同的运算顺序
# ---------------------------------------------------------------------------
# 用预计算的波长五次方和辐射常数求单个温度对应的谱辐亮度。
@njit(cache=True)
def _b(t, P):
    return P[I_C1] / (P[I_WL5] * (math.exp(P[I_C2] / t / P[I_WL]) - 1.0)) * 10000.0


@njit(cache=True)
def _bd(t, P):
    """Planck 辐射及其对温度的解析导数。"""
    e = math.exp(P[I_C2] / t / P[I_WL])
    b = P[I_C1] / (P[I_WL5] * (e - 1.0)) * 10000.0
    return b, b * (P[I_C2] / P[I_WL]) / (t * t) * e / (e - 1.0)


# 用预打包的波长和辐射常数将辐亮度还原为亮温。
@njit(cache=True)
def _binv(r, P):
    return P[I_C2] / (P[I_WL] * math.log(P[I_C1] * 10000.0 / (r * P[I_WL5]) + 1.0))


# 按阳照比例混合两路辐亮度后反算温度，不能直接平均温度。
@njit(cache=True)
def _mixed(sunlit, shaded, fraction, P):
    return _binv(fraction * _b(sunlit, P) + (1.0 - fraction) * _b(shaded, P), P)


# ---------------------------------------------------------------------------
# 单边 Jacobi：奇异值与最小二乘
# ---------------------------------------------------------------------------
@njit(cache=True)
def _jacobi(a, n, p, v):
    """对 a[:n, :p] 做单边 Jacobi 旋转直到各列正交（a 被改写为 U·Σ），v[:p, :p] 累积右奇异向量。
    返回 (最大奇异值, 最小奇异值)。"""
    for i in range(p):
        for j in range(p):
            v[i, j] = 1.0 if i == j else 0.0
    tolerance = 2.220446049250313e-16 * math.sqrt(n)
    for _ in range(60):
        rotated = False
        for i in range(p - 1):
            for j in range(i + 1, p):
                alpha = 0.0
                beta = 0.0
                gamma = 0.0
                for k in range(n):
                    alpha += a[k, i] * a[k, i]
                    beta += a[k, j] * a[k, j]
                    gamma += a[k, i] * a[k, j]
                if gamma == 0.0 or alpha == 0.0 or beta == 0.0:
                    continue
                if abs(gamma) <= tolerance * math.sqrt(alpha) * math.sqrt(beta):
                    continue
                rotated = True
                zeta = (beta - alpha) / (2.0 * gamma)
                t = 1.0 / (abs(zeta) + math.sqrt(1.0 + zeta * zeta))
                if zeta < 0.0:
                    t = -t
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = c * t
                for k in range(n):
                    x = a[k, i]
                    a[k, i] = c * x - s * a[k, j]
                    a[k, j] = s * x + c * a[k, j]
                for k in range(p):
                    x = v[k, i]
                    v[k, i] = c * x - s * v[k, j]
                    v[k, j] = s * x + c * v[k, j]
        if not rotated:
            break
    largest = 0.0
    smallest = np.inf
    for j in range(p):
        norm = 0.0
        for k in range(n):
            norm += a[k, j] * a[k, j]
        norm = math.sqrt(norm)
        largest = max(largest, norm)
        smallest = min(smallest, norm)
    return largest, smallest


@njit(cache=True)
def _solve2(a, n, v, y):
    """用 _jacobi 处理过的两列矩阵（a = U·Σ，v）解最小二乘：x = V·Σ⁻¹·Uᵀy。"""
    z0 = 0.0
    z1 = 0.0
    n0 = 0.0
    n1 = 0.0
    for k in range(n):
        z0 += a[k, 0] * y[k]
        z1 += a[k, 1] * y[k]
        n0 += a[k, 0] * a[k, 0]
        n1 += a[k, 1] * a[k, 1]
    z0 /= n0
    z1 /= n1
    return v[0, 0] * z0 + v[0, 1] * z1, v[1, 0] * z0 + v[1, 1] * z1


# ---------------------------------------------------------------------------
# 约束（写成 c(u, v) ≥ 0）、约束边、目标函数
#   阶段一：u = T_ss，v = T_g（阴影土壤 = 植被）；约束 0/1 阳照−阴影下/上界，2/3 混合土壤−植被下/上界
#   阶段二：u = T_sh，v = T_v，s = 已定的 T_ss；约束 0/1 阳照−阴影，2/3 阴影土壤−植被，4/5 混合土壤−植被
# ---------------------------------------------------------------------------
# 按阶段与约束编号返回扣除安全裕量后的温差余量，负值表示违反该约束。
@njit(cache=True)
def _con(stage, m, u, v, s, f, P):
    e = P[I_MARGIN]
    if stage == 1:
        if m == 0:
            return (u - v) - (P[I_SUN_LO] + e)
        if m == 1:
            return (P[I_SUN_HI] - e) - (u - v)
        gap = _mixed(u, v, f, P) - v
        if m == 2:
            return gap - (P[I_MIX_LO] + e)
        return (P[I_MIX_HI] - e) - gap
    if m == 0:
        return (s - u) - (P[I_SUN_LO] + e)
    if m == 1:
        return (P[I_SUN_HI] - e) - (s - u)
    if m == 2:
        return (u - v) - (P[I_SHADE_LO] + e)
    if m == 3:
        return (P[I_SHADE_HI] - e) - (u - v)
    gap = _mixed(s, u, f, P) - v
    if m == 4:
        return gap - (P[I_MIX_LO] + e)
    return (P[I_MIX_HI] - e) - gap


# 按反演阶段和约束编号求温差梯度，混合项通过辐射斜率反传。
@njit(cache=True)
def _con_grad(stage, m, u, v, s, f, P):
    if stage == 1:
        if m == 0:
            return 1.0, -1.0
        if m == 1:
            return -1.0, 1.0
        mixed = _mixed(u, v, f, P)
        slope = _bd(mixed, P)[1]
        gu = f * _bd(u, P)[1] / slope
        gv = (1.0 - f) * _bd(v, P)[1] / slope - 1.0
        if m == 2:
            return gu, gv
        return -gu, -gv
    if m == 0:
        return -1.0, 0.0
    if m == 1:
        return 1.0, 0.0
    if m == 2:
        return 1.0, -1.0
    if m == 3:
        return -1.0, 1.0
    mixed = _mixed(s, u, f, P)
    gu = (1.0 - f) * _bd(u, P)[1] / _bd(mixed, P)[1]
    if m == 4:
        return gu, -1.0
    return -gu, 1.0


@njit(cache=True)
def _by_v(stage, m):
    """约束边的参数：阶段一全部用 v；阶段二的阳照−阴影边（u 为常数）用 v，其余用 u。"""
    return stage == 1 or m < 2


@njit(cache=True)
def _edge(stage, m, tau, s, f, P):
    """约束 m 取等号的边上参数为 tau 的点 (是否存在, u, v)。"""
    e = P[I_MARGIN]
    if stage == 1:
        v = tau
        if m == 0:
            return True, v + (P[I_SUN_LO] + e), v
        if m == 1:
            return True, v + (P[I_SUN_HI] - e), v
        gap = P[I_MIX_LO] + e if m == 2 else P[I_MIX_HI] - e
        if not f > 0.0:
            return False, np.nan, np.nan
        radiance = (_b(v + gap, P) - (1.0 - f) * _b(v, P)) / f
        if not (radiance > 0.0 and radiance < np.inf):
            return False, np.nan, np.nan
        return True, _binv(radiance, P), v
    if m == 0:
        return True, s - (P[I_SUN_LO] + e), tau
    if m == 1:
        return True, s - (P[I_SUN_HI] - e), tau
    u = tau
    if m == 2:
        return True, u, u - (P[I_SHADE_LO] + e)
    if m == 3:
        return True, u, u - (P[I_SHADE_HI] - e)
    gap = P[I_MIX_LO] + e if m == 4 else P[I_MIX_HI] - e
    return True, u, _mixed(s, u, f, P) - gap


@njit(cache=True)
def _edge_range(stage, m, s, P):
    """约束边的扫描范围 (起点, 终点, 段数)。阶段二两端各多出 0.5 K，使端点落在不可行一侧。"""
    low, high = P[I_NUM_LO], P[I_NUM_HI]
    if stage == 1:
        return low, high, int(math.ceil((high - low) / STAGE1_STEP_K))
    pad = 0.5
    if m < 2:
        u = s - (P[I_SUN_LO] + P[I_MARGIN]) if m == 0 else s - (P[I_SUN_HI] - P[I_MARGIN])
        a, b = u - P[I_SHADE_HI] - pad, u - P[I_SHADE_LO] + pad
    else:
        a, b = s - P[I_SUN_HI] - pad, s - P[I_SUN_LO] + pad
    return max(a, low), min(b, high), STAGE2_POINTS


@njit(cache=True)
def _blocker(stage, k, ncon, u, v, s, f, P):
    """边 k 上的点 (u, v) 是否满足其它约束与数值范围。返回 (不满足的约束个数, 其中一个的编号；数值范围记 100)。"""
    if not (u > P[I_NUM_LO] and u < P[I_NUM_HI] and v > P[I_NUM_LO] and v < P[I_NUM_HI]):
        return 1, 100
    count = 0
    which = -1
    for m in range(ncon):
        if m == k:
            continue
        if not _con(stage, m, u, v, s, f, P) >= -FEASIBLE_SLACK_K:
            count += 1
            which = m
    return count, which


# 以两个辐亮度偏差和对称二次型系数计算目标值。
@njit(cache=True)
def _objective(u, v, a0, a1, h00, h01, h11, P):
    x = _b(u, P) - a0
    y = _b(v, P) - a1
    return 0.5 * (h00 * x * x + 2.0 * h01 * x * y + h11 * y * y)


# 用普朗克导数将二次目标的辐亮度梯度转换到两个温度变量上。
@njit(cache=True)
def _gradient(u, v, a0, a1, h00, h01, h11, P):
    bu, du = _bd(u, P)
    bv, dv = _bd(v, P)
    x = bu - a0
    y = bv - a1
    return du * (h00 * x + h01 * y), dv * (h01 * x + h11 * y)


@njit(cache=True)
def _along(stage, k, tau, s, f, a0, a1, h00, h01, h11, P):
    """目标函数沿约束边 k 对参数 tau 的方向导数（只用其符号与零点）。"""
    ok, u, v = _edge(stage, k, tau, s, f, P)
    if not ok:
        return np.nan
    fu, fv = _gradient(u, v, a0, a1, h00, h01, h11, P)
    cu, cv = _con_grad(stage, k, u, v, s, f, P)
    pivot = cu if _by_v(stage, k) else -cv
    if not (pivot != 0.0):
        return np.nan
    sign = 1.0 if pivot > 0.0 else -1.0
    return (fu * (-cv) + fv * cu) * sign


@njit(cache=True)
def _run_end(stage, k, ncon, inside, outside, s, f, P):
    """可行段的端点：inside 可行、outside 不可行，二分到两者相邻。返回 (端点参数, 挡住它的约束编号；不唯一时为 -2)。"""
    for _ in range(80):
        middle = 0.5 * (inside + outside)
        if middle == inside or middle == outside:
            break
        ok, u, v = _edge(stage, k, middle, s, f, P)
        if ok and _blocker(stage, k, ncon, u, v, s, f, P)[0] == 0:
            inside = middle
        else:
            outside = middle
    ok, u, v = _edge(stage, k, outside, s, f, P)
    if not ok:
        return inside, -2
    count, which = _blocker(stage, k, ncon, u, v, s, f, P)
    return inside, (which if count == 1 else -2)


@njit(cache=True)
def _kkt(stage, k, j, u, v, s, f, a0, a1, h00, h01, h11, P):
    """候选点的 KKT 检查：∇f = λ_k∇c_k (+ λ_j∇c_j)，乘子非负。返回 1 满足、0 不满足、2 落在数值范围上、3 退化。"""
    if j >= 100:
        return 2
    fu, fv = _gradient(u, v, a0, a1, h00, h01, h11, P)
    size = math.hypot(fu, fv)
    if not size < np.inf:
        return 3
    if size == 0.0:
        return 1
    ku, kv = _con_grad(stage, k, u, v, s, f, P)
    knorm = math.hypot(ku, kv)
    if j < 0:
        multiplier = (fu * ku + fv * kv) / (knorm * knorm)
        residual = math.hypot(fu - multiplier * ku, fv - multiplier * kv)
        if not residual <= 1e-6 * size:
            return 3
        return 1 if multiplier * knorm >= -1e-7 * size else 0
    ju, jv = _con_grad(stage, j, u, v, s, f, P)
    jnorm = math.hypot(ju, jv)
    determinant = ku * jv - ju * kv
    if not abs(determinant) > 1e-9 * knorm * jnorm:
        return 3
    lk = (fu * jv - ju * fv) / determinant
    lj = (ku * fv - fu * kv) / determinant
    return 1 if (lk * knorm >= -1e-7 * size and lj * jnorm >= -1e-7 * size) else 0


@njit(cache=True)
def _feasible(stage, u, v, s, f, P):
    """lsct3_staged.constrained 里的 feasible：数值范围开区间、各温差在内缩 0.98 × margin 的开区间内。"""
    if not (u > P[I_NUM_LO] and u < P[I_NUM_HI] and v > P[I_NUM_LO] and v < P[I_NUM_HI]):
        return False
    m = P[I_MARGIN] * 0.98
    if stage == 1:
        gap = u - v + 0.0
        if not (P[I_SUN_LO] + m < gap and gap < P[I_SUN_HI] - m):
            return False
        mix = _mixed(u, v, f, P) - v
    else:
        gap = -u + s
        if not (P[I_SUN_LO] + m < gap and gap < P[I_SUN_HI] - m):
            return False
        gap = u - v + 0.0
        if not (P[I_SHADE_LO] + m < gap and gap < P[I_SHADE_HI] - m):
            return False
        mix = _mixed(s, u, f, P) - v
    return P[I_MIX_LO] + m < mix and mix < P[I_MIX_HI] - m


@njit(cache=True)
def _stage_solve(stage, a0, a1, h00, h01, h11, s, f, P, values):
    """自由解 (a0, a1)（组分辐射）不可行时的约束最优解。返回 (代码, u, v)：代码 0 采用，其余见 REASONS。"""
    ncon = 4 if stage == 1 else 6
    cu = np.empty(MAX_CANDIDATES)
    cv = np.empty(MAX_CANDIDATES)
    cf = np.empty(MAX_CANDIDATES)
    ck = np.empty(MAX_CANDIDATES, dtype=np.int64)
    count = 0
    for k in range(ncon):
        if stage == 1 and k == 2:
            continue  # 阶段一里 T_ss > T_g，混合土壤 ≥ T_g，混合土壤 − 植被的下界不会激活
        start, stop, segments = _edge_range(stage, k, s, P)
        if not (stop > start) or segments < 2:
            continue
        step = (stop - start) / segments
        for i in range(segments + 1):
            ok, u, v = _edge(stage, k, start + i * step, s, f, P)
            if ok and _blocker(stage, k, ncon, u, v, s, f, P)[0] == 0:
                values[i] = _objective(u, v, a0, a1, h00, h01, h11, P)
                if not values[i] < np.inf:
                    return 5, np.nan, np.nan
            else:
                values[i] = np.inf
        for i in range(segments + 1):
            here = values[i]
            if not here < np.inf:
                continue
            before = values[i - 1] if i > 0 else np.inf
            after = values[i + 1] if i < segments else np.inf
            if not (here < before or before == np.inf) or not here <= after:
                continue
            tau = start + i * step
            # 括住这个局部极小的区间：相邻格点可行就取格点，否则二分出可行段的端点
            left_end = before == np.inf
            right_end = after == np.inf
            left_block = -1
            right_block = -1
            if left_end:
                if i == 0:
                    return 5, np.nan, np.nan  # 扫描范围的起点应当不可行
                left, left_block = _run_end(stage, k, ncon, tau, tau - step, s, f, P)
            else:
                left = tau - step
            if right_end:
                if i == segments:
                    return 5, np.nan, np.nan
                right, right_block = _run_end(stage, k, ncon, tau, tau + step, s, f, P)
            else:
                right = tau + step
            slope_left = _along(stage, k, left, s, f, a0, a1, h00, h01, h11, P)
            slope_right = _along(stage, k, right, s, f, a0, a1, h00, h01, h11, P)
            if not (slope_left == slope_left and slope_right == slope_right):
                return 5, np.nan, np.nan
            found = False
            for side in range(3):
                second = -1
                if side == 0:
                    if not (left_end and slope_left >= 0.0):
                        continue
                    point, second = left, left_block
                elif side == 1:
                    if not (right_end and slope_right <= 0.0):
                        continue
                    point, second = right, right_block
                else:
                    if not (slope_left < 0.0 and slope_right > 0.0):
                        continue
                    low, high = left, right
                    for _ in range(200):
                        point = 0.5 * (low + high)
                        if point == low or point == high:
                            break
                        slope = _along(stage, k, point, s, f, a0, a1, h00, h01, h11, P)
                        if not slope == slope:
                            return 5, np.nan, np.nan
                        if slope < 0.0:
                            low = point
                        else:
                            high = point
                found = True
                if second == -2:
                    return 5, np.nan, np.nan
                if count == MAX_CANDIDATES:
                    return 7, np.nan, np.nan
                ok, u, v = _edge(stage, k, point, s, f, P)
                if not ok:
                    return 5, np.nan, np.nan
                cu[count], cv[count] = u, v
                cf[count] = _objective(u, v, a0, a1, h00, h01, h11, P)
                ck[count] = _kkt(stage, k, second, u, v, s, f, a0, a1, h00, h01, h11, P)
                count += 1
            if not found:
                return 5, np.nan, np.nan
    if count == 0:
        return 1, np.nan, np.nan
    best = 0
    for i in range(count):
        if ck[i] == 2:
            return 4, np.nan, np.nan
        if ck[i] == 3:
            return 5, np.nan, np.nan
        if cf[i] < cf[best]:
            best = i
    if ck[best] != 1:
        # 目标函数相同的同一点可能从两条边各找到一次，取其中满足 KKT 的
        for i in range(count):
            if ck[i] == 1 and cf[i] <= cf[best] and abs(cu[i] - cu[best]) <= 1e-6 and abs(cv[i] - cv[best]) <= 1e-6:
                best = i
                break
    if ck[best] != 1:
        return 2, np.nan, np.nan
    for i in range(count):
        if ck[i] == 1 and (abs(cu[i] - cu[best]) > 1e-6 or abs(cv[i] - cv[best]) > 1e-6):
            return 3, np.nan, np.nan
    if not _feasible(stage, cu[best], cv[best], s, f, P):
        return 6, np.nan, np.nan
    return 0, cu[best], cv[best]


# ---------------------------------------------------------------------------
# 整景循环
# ---------------------------------------------------------------------------
@njit(cache=True, parallel=True, nogil=True)
def _solve_centers(w0, y0, m0, w1, y1, m1, native, use_native, distance, use_distance, fraction, rows, cols, P,
                   min_samples, codes, status, samples, condition, rmse, refit, touching, temperature, gaps, info):
    """codes：状态码 [ok, insufficient, rank_deficient, nonphysical, outside_output_range]（lsct3_staged.STATUSES 的下标）。"""
    total = len(rows)
    blocks = (total + BLOCK - 1) // BLOCK
    radius = 2
    side = 2 * radius + 1
    cells = side * side
    center_cell = radius * side + radius
    epsilon = 2.220446049250313e-16
    for block in prange(blocks):
        w = np.empty((2 * cells, 3))
        y = np.empty(2 * cells)
        y_rest = np.empty(2 * cells)
        full = np.empty((2 * cells, 3))
        pooled = np.empty((2 * cells, 2))
        rest = np.empty((2 * cells, 2))
        v3 = np.empty((3, 3))
        v_pooled = np.empty((2, 2))
        v_rest = np.empty((2, 2))
        order = np.empty(cells, dtype=np.int64)
        keys = np.empty(cells)
        seen = np.empty(cells, dtype=np.int64)
        keep = np.empty(cells, dtype=np.bool_)
        values = np.empty(int(math.ceil((P[I_NUM_HI] - P[I_NUM_LO]) / STAGE1_STEP_K)) + STAGE2_POINTS + 8)
        for index in range(block * BLOCK, min(total, (block + 1) * BLOCK)):
            row, col = rows[index], cols[index]
            f = fraction[row, col]
            if not (f >= 0.0 and f <= 1.0):
                status[index] = REFERENCE
                info[index] = INFO_BAD_FRACTION
                continue
            # ---- 窗口观测行 ----
            n = 0
            if use_native:
                candidates = 0
                for cell in range(cells):
                    rr = row - radius + cell // side
                    cc = col - radius + cell % side
                    keep[cell] = False
                    if m0[rr, cc] and native[rr, cc] >= 0:
                        key = 0.0
                        if use_distance:
                            key = distance[rr, cc]
                            if not (key > -np.inf and key < np.inf):
                                key = np.inf
                        # 稳定插入排序：中心在前，其余按 key 升序，相同 key 保持行优先顺序
                        position = candidates
                        while position > 0:
                            previous = order[position - 1]
                            if cell == center_cell:
                                move = True
                            elif previous == center_cell:
                                move = False
                            else:
                                move = keys[position - 1] > key
                            if not move:
                                break
                            order[position] = previous
                            keys[position] = keys[position - 1]
                            position -= 1
                        order[position] = cell
                        keys[position] = key
                        candidates += 1
                known = 0
                for position in range(candidates):
                    cell = order[position]
                    identifier = native[row - radius + cell // side, col - radius + cell % side]
                    duplicate = False
                    for other in range(known):
                        if seen[other] == identifier:
                            duplicate = True
                            break
                    if not duplicate:
                        seen[known] = identifier
                        known += 1
                        keep[cell] = True
            else:
                for cell in range(cells):
                    keep[cell] = m0[row - radius + cell // side, col - radius + cell % side]
            finite = True
            for cell in range(cells):
                if keep[cell]:
                    rr = row - radius + cell // side
                    cc = col - radius + cell % side
                    for k in range(3):
                        w[n, k] = w0[rr, cc, k]
                    y[n] = y0[rr, cc]
                    n += 1
            n_nadir = n
            for cell in range(cells):
                rr = row - radius + cell // side
                cc = col - radius + cell % side
                if m1[rr, cc]:
                    for k in range(3):
                        w[n, k] = w1[rr, cc, k]
                    y[n] = y1[rr, cc]
                    n += 1
            n_oblique = n - n_nadir
            samples[index, 0] = n_nadir
            samples[index, 1] = n_oblique
            if min(n_nadir, n_oblique) < min_samples:
                status[index] = codes[1]
                continue
            # ---- 设计矩阵、秩与条件数 ----
            h00 = 0.0
            h01 = 0.0
            h11 = 0.0
            r00 = 0.0
            r01 = 0.0
            r11 = 0.0
            for k in range(n):
                a, b, c = w[k, 0], w[k, 1], w[k, 2]
                if not (a - a == 0.0 and b - b == 0.0 and c - c == 0.0 and y[k] - y[k] == 0.0):
                    finite = False
                full[k, 0], full[k, 1], full[k, 2] = a, b, c
                pooled[k, 0], pooled[k, 1] = a, b + c
                rest[k, 0], rest[k, 1] = b, c
                h00 += a * a
                h01 += a * (b + c)
                h11 += (b + c) * (b + c)
                r00 += b * b
                r01 += b * c
                r11 += c * c
            if not finite:
                status[index] = REFERENCE
                info[index] = INFO_NONFINITE
                continue
            s_full = _jacobi(full, n, 3, v3)
            s_pooled = _jacobi(pooled, n, 2, v_pooled)
            s_rest = _jacobi(rest, n, 2, v_rest)
            threshold = epsilon * n
            if (s_full[1] <= threshold * s_full[0] or s_pooled[1] <= threshold * s_pooled[0]
                    or s_rest[1] <= threshold * s_rest[0]):
                status[index] = codes[2]
                continue
            condition[index, 0] = s_full[0] / s_full[1]
            condition[index, 1] = s_pooled[0] / s_pooled[1]
            condition[index, 2] = s_rest[0] / s_rest[1]
            # ---- 阶段一：(T_ss, T_g) ----
            g0, g1 = _solve2(pooled, n, v_pooled, y)
            bits = 0
            sun = np.nan
            shared = np.nan
            free = False
            if g0 > 0.0 and g1 > 0.0 and g0 < np.inf and g1 < np.inf:
                sun, shared = _binv(g0, P), _binv(g1, P)
                free = _feasible(1, sun, shared, 0.0, f, P)
            if not free:
                code, sun, shared = _stage_solve(1, g0, g1, h00, h01, h11, 0.0, f, P, values)
                if code != 0:
                    status[index] = REFERENCE
                    info[index] = 10 + code
                    continue
                bits |= 1
            # ---- 阶段二：固定 T_ss，(T_sh, T_v) ----
            sun_radiance = _b(sun, P)
            for k in range(n):
                y_rest[k] = y[k] - w[k, 0] * sun_radiance
            q0, q1 = _solve2(rest, n, v_rest, y_rest)
            shaded = np.nan
            vegetation = np.nan
            free = False
            if q0 > 0.0 and q1 > 0.0 and q0 < np.inf and q1 < np.inf:
                shaded, vegetation = _binv(q0, P), _binv(q1, P)
                free = _feasible(2, shaded, vegetation, sun, f, P)
            if not free:
                code, shaded, vegetation = _stage_solve(2, q0, q1, r00, r01, r11, sun, f, P, values)
                if code != 0:
                    status[index] = REFERENCE
                    info[index] = 20 + code
                    continue
                bits |= 2
            # ---- 残差、输出筛选、触边 ----
            x0, x1, x2 = sun_radiance, _b(shaded, P), _b(vegetation, P)
            total_square = 0.0
            for k in range(n):
                difference = y[k] - (w[k, 0] * x0 + w[k, 1] * x1 + w[k, 2] * x2)
                total_square += difference * difference
            rmse[index] = math.sqrt(total_square / n)
            refit[index] = bits
            info[index] = bits
            t0, t1, t2 = _binv(x0, P), _binv(x1, P), _binv(x2, P)
            if not (t0 - t0 == 0.0 and t1 - t1 == 0.0 and t2 - t2 == 0.0):
                status[index] = codes[3]
                continue
            mix_gap = _mixed(t0, t1, f, P) - t2
            mixed = mix_gap + t2
            low, high = P[I_OUT_LO], P[I_OUT_HI]
            inside = (not (t0 < low or t1 < low or t2 < low or t0 > high or t1 > high or t2 > high)
                      and low <= mixed and mixed <= high)
            if not inside:
                status[index] = codes[4]
                continue
            status[index] = codes[0]
            temperature[index, 0], temperature[index, 1] = mixed, t2
            temperature[index, 2], temperature[index, 3] = t0, t1
            gaps[index, 0], gaps[index, 1], gaps[index, 2] = mix_gap, t0 - t1, t1 - t2
            touch = 0
            tolerance = P[I_TOUCH]
            if abs(mix_gap - P[I_MIX_LO]) <= tolerance:
                touch |= 1
            if abs(mix_gap - P[I_MIX_HI]) <= tolerance:
                touch |= 2
            if abs(t0 - t1 - P[I_SUN_LO]) <= tolerance:
                touch |= 4
            if abs(t0 - t1 - P[I_SUN_HI]) <= tolerance:
                touch |= 8
            if abs(t1 - t2 - P[I_SHADE_LO]) <= tolerance:
                touch |= 16
            if abs(t1 - t2 - P[I_SHADE_HI]) <= tolerance:
                touch |= 32
            touching[index] = touch


# ---------------------------------------------------------------------------
# Python 一侧
# ---------------------------------------------------------------------------
class KernelUnavailable(RuntimeError):
    """整景编译核不能用（没有 numba、编译失败、自检不过）。"""


def parameters(wavelength_um, output_range_k) -> np.ndarray:
    """把 lsct3_staged 的常数与本次运行的波长、输出范围装进参数数组。"""
    P = np.empty(N_PARAMETERS)
    wavelength = float(wavelength_um)
    P[I_C1], P[I_C2], P[I_WL], P[I_WL5] = planck_c1, planck_c2, wavelength, float(np.power(np.float64(wavelength), 5))
    P[I_MIX_LO], P[I_MIX_HI] = s3.MIXED_GAP_K
    P[I_SUN_LO], P[I_SUN_HI] = s3.SUN_GAP_K
    P[I_SHADE_LO], P[I_SHADE_HI] = s3.SHADE_GAP_K
    P[I_MARGIN], P[I_TOUCH] = s3.BOUND_MARGIN_K, s3.TOUCH_TOLERANCE_K
    P[I_NUM_LO], P[I_NUM_HI] = s3.NUMERICAL_TEMPERATURE_RANGE_K
    P[I_OUT_LO], P[I_OUT_HI] = (float(v) for v in output_range_k)
    return P


def _check_constants():
    """编译核按 lsct3_staged 现在的约定写成：5×5 窗口、触边位的次序、阶段一的初值可行。约定变了就不用核。"""
    expected = {f"{name}:{side}": 1 << (2 * i + j) for i, name in enumerate(("mixed_veg", "sun_shade", "shade_veg"))
                for j, side in enumerate(("lower", "upper"))}
    if s3.WINDOW_RADIUS != 2 or s3.TOUCH_BITS != expected or s3.GAP_NAMES != ("mixed_veg", "sun_shade", "shade_veg"):
        raise KernelUnavailable("lsct3_staged 的窗口或触边位约定与整景核不一致")
    low, high = s3.NUMERICAL_TEMPERATURE_RANGE_K
    if not (100.0 < low < high and s3.SUN_GAP_K[0] >= 0.0 and s3.BOUND_MARGIN_K > 0.0):
        raise KernelUnavailable("lsct3_staged 的边界常数超出整景核的适用前提")


_SELF_TEST: dict = {}
_KERNEL: dict = {"function": None, "serialReason": ""}


def _kernel():
    """当前使用的编译核：缺省是并行的 _solve_centers；并行线程层不可用时换成同一函数的非并行编译（见 self_test）。"""
    return _KERNEL["function"] or _solve_centers


# 用固定种子构造小幅双视场数据和参数，供整景核自检复现。
def _self_test_run(wavelength_um):
    rng = np.random.default_rng(32)
    shape = (9, 11)
    rows, cols = np.indices(shape)
    views = []
    truth = np.array([[316.0, 302.0, 302.0], [338.0, 300.0, 303.0]])[(cols >= 6).astype(int)]
    radiance = s3._planck(wavelength_um, truth)
    for index in range(2):
        sunlit = rng.uniform(0.05, 0.30, shape)
        shaded = rng.uniform(0.05, 0.25, shape)
        weights = np.stack([sunlit, shaded, 0.97 - sunlit - shaded], axis=-1)
        views.append(s3.View(weights, np.sum(weights * radiance, axis=-1), np.ones(shape, bool), np.full(shape, 300.0),
                             np.full(shape, 0.4)))
    native = (rows, cols // 2)   # 近天底按每两列重复映射，带配准距离：去重规则也在自检范围内
    distance = rng.uniform(0.0, 1.0, shape)
    arguments = dict(native=native, distance=distance, wavelength_um=wavelength_um, input_min_k=200.0, output_range_k=(200.0, 400.0))
    return views, arguments


def self_test(wavelength_um=s3.DEFAULT_WAVELENGTH_UM) -> dict:
    """首次使用时编译（或读缓存）并用一个小算例核对：编译核与逐窗口参考实现的状态与温度一致。

    返回 {"seconds": 首次调用耗时（含编译或读缓存）, "threadingLayer": ..., "threads": ...}；不一致时抛 KernelUnavailable。
    并行线程层（tbb / omp / workqueue）都不可用时，改用同一函数的非并行编译（不用磁盘缓存），任务照常完成。
    """
    key = float(wavelength_um)
    if key in _SELF_TEST:
        return _SELF_TEST[key]
    if not AVAILABLE:
        raise KernelUnavailable("缺 numba")
    _check_constants()
    started = time.perf_counter()
    views, arguments = _self_test_run(wavelength_um)
    try:
        fast = _retrieve(views[0], views[1], **arguments)
    except Exception as parallel_error:  # noqa: BLE001  并行编译或线程层失败：试非并行编译
        try:
            _KERNEL["function"] = numba.njit(nogil=True)(_solve_centers.py_func)
            _KERNEL["serialReason"] = f"{type(parallel_error).__name__}: {str(parallel_error)[:200]}"
            fast = _retrieve(views[0], views[1], **arguments)
        except Exception as exc:  # noqa: BLE001
            _KERNEL["function"] = None
            raise KernelUnavailable(f"整景核自检运行失败：{type(exc).__name__}: {exc}") from exc
    seconds = time.perf_counter() - started
    slow = s3.retrieve_scene_per_window(views[0], views[1], **arguments)
    compared = slow["status"] != s3.OPTIMIZER_FAILED     # SLSQP 自己不收敛的窗口不作为判据
    same = (np.array_equal(fast["status"][compared], slow["status"][compared]) and np.array_equal(fast["samples"], slow["samples"])
            and np.array_equal(fast["refit"][compared], slow["refit"][compared])
            and np.array_equal(fast["touching"][compared], slow["touching"][compared]))
    both = np.isfinite(fast["temperature"]) & np.isfinite(slow["temperature"])
    worst = float(np.max(np.abs(fast["temperature"][both] - slow["temperature"][both]))) if both.any() else np.nan
    if not same or not both.any() or not worst < 1e-3 or fast["counts"]["refit_either_stage"] == 0:
        raise KernelUnavailable(f"整景核自检与逐窗口参考实现不一致（状态相同={same}，温度最大差={worst}）")
    if _KERNEL["function"] is not None:
        layer, threads = f"无（并行线程层不可用：{_KERNEL['serialReason']}；改用非并行编译）", 1
    else:
        threads = int(numba.get_num_threads())
        try:
            layer = numba.threading_layer()
        except Exception:  # noqa: BLE001
            layer = "unknown"
    _SELF_TEST[key] = {"seconds": round(seconds, 3), "threadingLayer": layer, "threads": threads,
                       "numba": numba.__version__, "selfTestMaxDifferenceK": worst}
    return _SELF_TEST[key]


# 组织整景输入、分块求解与结果汇总，并记录分块错误。
def _retrieve(nadir, oblique, *, native=None, distance=None, wavelength_um=s3.DEFAULT_WAVELENGTH_UM,
              input_min_k=s3.INPUT_LST_MIN_K, output_range_k=s3.OUTPUT_RANGE_K, min_samples_view=s3.MIN_SAMPLES_VIEW,
              progress=None) -> dict:
    scene = s3.SceneArrays(nadir, oblique, native, input_min_k)
    rows = np.ascontiguousarray(scene.centers[:, 0], dtype=np.int64)
    cols = np.ascontiguousarray(scene.centers[:, 1], dtype=np.int64)
    total = len(rows)
    shape = scene.shape
    contiguous = lambda array, dtype: np.ascontiguousarray(array, dtype=dtype)  # noqa: E731
    w0, y0, m0 = contiguous(nadir.weights, np.float64), contiguous(nadir.radiance, np.float64), contiguous(scene.masks[0], np.bool_)
    w1, y1, m1 = contiguous(oblique.weights, np.float64), contiguous(oblique.radiance, np.float64), contiguous(scene.masks[1], np.bool_)
    fraction = contiguous(oblique.sun_fraction, np.float64)
    if native is None:
        identifier, use_native = np.zeros((1, 1), np.int64), False
    else:
        native_row, native_col = (np.asarray(a).astype(np.int64) for a in native)
        ok = (native_row >= 0) & (native_col >= 0)
        width = int(native_col.max()) + 1 if ok.any() else 1
        identifier, use_native = contiguous(np.where(ok, native_row * width + native_col, -1), np.int64), True
    if distance is None or native is None:
        key, use_distance = np.zeros((1, 1)), False
    else:
        key, use_distance = contiguous(np.asarray(distance, dtype=float), np.float64), True
    P = parameters(wavelength_um, output_range_k)
    codes = np.array([s3.OK, s3.INSUFFICIENT, s3.RANK_DEFICIENT, s3.NONPHYSICAL, s3.OUTSIDE_RANGE], np.uint8)
    status = np.zeros(total, np.uint8)
    samples = np.zeros((total, 2), np.uint16)
    condition = np.full((total, 3), np.nan)
    rmse = np.full(total, np.nan)
    refit = np.zeros(total, np.uint8)
    touching = np.zeros(total, np.uint8)
    temperature = np.full((total, 4), np.nan)
    gaps = np.full((total, 3), np.nan)
    info = np.zeros(total, np.uint8)
    solve = _kernel()
    chunk_errors: dict[str, int] = {}
    started = time.perf_counter()
    for first in range(0, total, CHUNK):
        last = min(total, first + CHUNK)
        try:
            solve(w0, y0, m0, w1, y1, m1, identifier, use_native, key, use_distance, fraction, rows[first:last], cols[first:last],
                  P, int(min_samples_view), codes, status[first:last], samples[first:last], condition[first:last],
                  rmse[first:last], refit[first:last], touching[first:last], temperature[first:last], gaps[first:last],
                  info[first:last])
        except Exception as exc:  # noqa: BLE001  这一批中心改由逐窗口参考实现计算，其余照常
            text = f"{type(exc).__name__}: {str(exc)[:160]}"
            chunk_errors[text] = chunk_errors.get(text, 0) + (last - first)
            status[first:last] = REFERENCE
            info[first:last] = INFO_CHUNK_FAILED
        if progress is not None:
            progress(last, total)
    if chunk_errors and sum(chunk_errors.values()) >= total > 0:
        raise KernelUnavailable("整景核运行出错：" + "；".join(chunk_errors))
    kernel_seconds = time.perf_counter() - started
    out = scene.outputs()
    r, c = rows, cols
    out["status"][r, c] = status
    out["samples"][:, r, c] = samples.T
    out["condition"][:, r, c] = condition.T
    out["radiance_rmse"][r, c] = rmse
    out["refit"][r, c] = refit
    out["touching"][r, c] = touching
    out["temperature"][:, r, c] = temperature.T
    out["gaps"][:, r, c] = gaps.T
    # 交给参考实现的窗口：逐窗口 Python 函数整窗重算（状态、消息与逐窗口路径完全相同）
    started = time.perf_counter()
    pending = np.flatnonzero(status == REFERENCE)
    reasons: dict[str, int] = {}
    for code in np.unique(info[pending]):
        code = int(code)
        if code == INFO_BAD_FRACTION:
            name = "invalid_sun_fraction"
        elif code == INFO_NONFINITE:
            name = "nonfinite_observation"
        elif code == INFO_CHUNK_FAILED:
            name = "kernel_chunk_failed"
        else:
            name = f"stage{code // 10}:{REASONS.get(code % 10, 'unknown')}"
        reasons[name] = int(np.count_nonzero(info[pending] == code))
    messages: dict[str, int] = {}
    for number, index in enumerate(pending):
        row, col = int(rows[index]), int(cols[index])
        for name in ("samples", "condition", "temperature", "gaps"):
            out[name][:, row, col] = 0 if name == "samples" else np.nan
        out["radiance_rmse"][row, col] = np.nan
        out["refit"][row, col] = out["touching"][row, col] = 0
        solution = scene.solve_center(row, col, distance, wavelength_um, output_range_k, min_samples_view)
        scene.record(out, row, col, solution, messages)
        if progress is not None and (number % 200 == 199 or number + 1 == len(pending)):
            progress(total, total, f"其中 {number + 1}/{len(pending)} 个窗口由 SLSQP 重求")
    reference_seconds = time.perf_counter() - started
    done = status != REFERENCE
    result = scene.finish(out, messages, wavelength_um, input_min_k, output_range_k, min_samples_view)
    result["execution"] = {
        "path": "scene-kernel", "attempted": int(total), "kernelSeconds": round(kernel_seconds, 3),
        "referenceSeconds": round(reference_seconds, 3),
        "compiledBoundedWindows": int(np.count_nonzero(done & (info > 0))),
        "compiledBoundedStage1": int(np.count_nonzero(done & ((info & 1) > 0))),
        "compiledBoundedStage2": int(np.count_nonzero(done & ((info & 2) > 0))),
        "referenceWindows": int(len(pending)), "referenceReasons": reasons, "chunkErrors": chunk_errors,
    }
    return result


def retrieve_scene(nadir, oblique, **arguments) -> dict:
    """整景核求解。核不可用或自检不过时抛 KernelUnavailable（调用方退回逐窗口路径）。"""
    check = self_test(arguments.get("wavelength_um", s3.DEFAULT_WAVELENGTH_UM))
    result = _retrieve(nadir, oblique, **arguments)
    result["execution"].update(prepareSeconds=check["seconds"], threadingLayer=check["threadingLayer"], threads=check["threads"],
                               numba=check["numba"])
    return result
