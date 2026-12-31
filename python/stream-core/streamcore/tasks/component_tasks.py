# -*- coding: utf-8 -*-
"""组分温度任务的适配层（2026-12-06，单一参考原则）：每项能力只有一个参考实现，任务不带版本或方法开关。

- inv.lsct2：两组分（土壤、植被），算法是 LS4T 的 SLSTR2.2——留出中心的 5×5 窗口拟合 → 中心双视角 MAP，
  中心 MAP 中施加 −4 < Ts − Tv < 15 K 的硬边界。求解用同步来的 LS4T 代码（算法代码未改）：整景交给 LS4T 的 numba
  批处理核 streamsensors.slstr.slstr_lsct2_batch._solve；观测辐射与两组分权重由 LS4T 的 slstr_lsct2_scene._view_radiance 计算。
- inv.lsct3：三组分（阳照土壤、阴影土壤、植被），算法是 SLSTR3.2——阳照土壤优先的窗口分阶段反演，两个阶段都施加
  三条温差硬边界，另出由中心像元阳照土壤份额按 Planck 混合派生的混合土壤温度。实现在 streaminv.lsct3_staged
  （StreamStudio 自有模块，取自 LS4T 的 EVO 案例脚本；LS4T base/ 暂无 3.2 模块），整景由 streaminv.lsct3_scene_kernel 的
  numba 编译核计算。

执行方式（2026-12-06 起整景计算）：两个任务都先用整景编译核；numba 不可用、核的自检不过或运行出错时自动退回原来的
逐像元 / 逐窗口 Python 路径（inv.lsct2：逐中心调用 LS4T 标量函数 slstr_lsct2_v2_2.fit_swath；inv.lsct3：
lsct3_staged.retrieve_scene_per_window），并在 summary.degraded 里写明（scene-kernel-unavailable），
result.executionPath 给出实际走的路径（scene-kernel / per-pixel-fallback / per-window-fallback），result.execution 给出耗时等。
回退是同一算法的另一种执行方式，不是版本，请求里没有对应的参数。

输入是双视角（近天底 + 斜视）的方向地表温度或地表出射亮温，两种给法：
  1. 已配准：全部栅格在同一网格上（斜视网格）。近天底被重采样后同一原生像元会出现在多个格点上，可另给
     nadirNativeRow / nadirNativeCol（原生近天底行列号）用于去重，matchDistance（km）用于剔除配准过远的格点。
  2. 条带（SLSTR 景直接进）：给 latitude / longitude（斜视网格）与 nadirLatitude / nadirLongitude（近天底原生网格），
     这时各输入里的“近天底”一项在近天底原生网格上，任务用 LS4T 的 streamsensors.slstr.swath.nadir_to_oblique
     按实际地理位置把近天底像元配到斜视网格（距离上限 maxMatchDistanceKm，缺省 2 km）。

健壮性：单个像元 / 窗口求解失败只置质量位并计数，不中止；可选输入缺失时用缺省值并写进 summary.degraded；
带约束求解不收敛的像元标为无效并计数；整景核不可用时退回逐像元 / 逐窗口路径并标注。
"""
from __future__ import annotations

import contextlib

import numpy as np

from ..geotiff import InputError, RasterReader

LSCT2_STATUSES = ("not_attempted", "accepted", "insufficient_observations", "ill_conditioned", "nonphysical", "solver_failure",
                  "pixel_failed", "edge")
LSCT2_CODE = {name: code for code, name in enumerate(LSCT2_STATUSES)}
LS4T_WAVELENGTH_UM = 10.5  # LS4T 两组分代码里写成模块常数的反演波长（slstr_lsct2_v2_0.WL）；2026-12-08 参数统一：10.8 → 10.5


# ---------------------------------------------------------------------------
# 双视角输入
# ---------------------------------------------------------------------------
class DualViewInputs:
    """把请求里的双视角输入读到输出网格（斜视网格）上；条带给法时做近天底 → 斜视的地理配准。"""

    # 约定输入顺序为近天底、斜视，输出网格由斜视温度定义。
    def __init__(self, ctx):
        self.ctx = ctx
        p = ctx.parameters
        temperature = ctx.inputs.get("temperature")
        if not isinstance(temperature, list) or len(temperature) != 2:
            raise InputError("temperature 须为两个元素的数组：[近天底, 斜视]")
        self._cache = {}
        # 斜视温度定义输出网格
        self._cache[("temperature", 1)] = ctx.array(ctx.reader.read("temperature[1]", temperature[1]))
        if ctx.grid is None:
            raise InputError("temperature[1]（斜视视角）须为栅格，它定义输出网格")
        shape = ctx.grid.shape
        geolocation = ("latitude", "longitude", "nadirLatitude", "nadirLongitude")
        given = [name for name in geolocation if ctx.has(name)]
        self.swath = len(given) == len(geolocation)
        if given and not self.swath:
            raise InputError(f"条带给法需要同时给出 {list(geolocation)}，现在只有 {given}")
        limit = float(p["maxMatchDistanceKm"])
        self.matched = np.ones(shape, bool)
        self.native = None
        self.distance = None
        if self.swath:
            from streamsensors.slstr.swath import nadir_to_oblique
            lat_o, lon_o = ctx.array(ctx.field("latitude")), ctx.array(ctx.field("longitude"))
            self.nadir_reader = RasterReader(ctx.base_dir)
            lat_n = self.nadir_reader.read("nadirLatitude", ctx.inputs["nadirLatitude"]).array
            lon_n = self.nadir_reader.read("nadirLongitude", ctx.inputs["nadirLongitude"]).array
            if lat_n is None or lon_n is None:
                raise InputError("nadirLatitude、nadirLongitude 须为近天底原生网格上的栅格")
            rows, cols, distance = nadir_to_oblique(lat_n, lon_n, lat_o, lon_o, max_distance_km=limit)
            self.matched = np.isfinite(distance)
            self._gather = (rows[self.matched], cols[self.matched])
            self.native = (np.where(self.matched, rows, -1).astype(np.int64), np.where(self.matched, cols, -1).astype(np.int64))
            self.distance = np.where(self.matched, distance, np.nan)
            ctx.result["registration"] = {"mode": "swath (LS4T nadir_to_oblique)", "maxMatchDistanceKm": limit,
                                          "nadirGrid": list(lat_n.shape), "matchedPixels": int(self.matched.sum()),
                                          "distinctNadirPixels": int(np.unique(rows[self.matched].astype(np.int64) * lat_n.shape[1]
                                                                               + cols[self.matched]).size)}
        else:
            has_row, has_col = ctx.has("nadirNativeRow"), ctx.has("nadirNativeCol")
            if has_row != has_col:
                raise InputError("nadirNativeRow 与 nadirNativeCol 须同时给出")
            if has_row:
                native = []
                for name in ("nadirNativeRow", "nadirNativeCol"):
                    values = ctx.array(ctx.field(name))
                    native.append(np.where(np.isfinite(values), np.round(values), -1).astype(np.int64))
                self.native = tuple(native)
                self.matched &= (self.native[0] >= 0) & (self.native[1] >= 0)
            if ctx.has("matchDistance"):
                distance = ctx.array(ctx.field("matchDistance"))
                with np.errstate(invalid="ignore"):
                    self.matched &= np.isfinite(distance) & (distance >= 0) & (distance <= limit)
                self.distance = distance
            ctx.result["registration"] = {"mode": "co-registered rasters", "nativeNadirIndex": bool(has_row),
                                          "matchDistance": ctx.has("matchDistance"), "maxMatchDistanceKm": limit,
                                          "matchedPixels": int(self.matched.sum())}
            if not has_row:
                ctx.result["registration"]["note"] = "没有给原生近天底行列号：按每个格点都是独立的近天底观测处理，不做去重"

    # 条带模式将近天底样本映射到斜视网格，其余字段按任务网格读取。
    def _read(self, name, index, item):
        ctx = self.ctx
        label = f"{name}[{index}]"
        if self.swath and index == 0:
            value = self.nadir_reader.read(label, item)
            if value.array is None:
                return np.full(ctx.grid.shape, float(value.scalar))
            out = np.full(ctx.grid.shape, np.nan)
            out[self.matched] = value.array[self._gather]
            return out
        return ctx.array(ctx.reader.read(label, item))

    def view(self, name, index, *, required=False, default=None):
        """读输入 name 在视角 index（0 近天底，1 斜视）上的数组；输入可为两个元素的数组或两个视角共用的一个字段。"""
        ctx = self.ctx
        if not ctx.has(name):
            if required:
                raise InputError(f"缺少输入 {name}")
            return None if default is None else np.full(ctx.grid.shape, float(default))
        value = ctx.inputs[name]
        if isinstance(value, list):
            if len(value) != 2:
                raise InputError(f"输入 {name} 给数组时须为两个元素：[近天底, 斜视]")
            key, item = (name, index), value[index]
        else:
            key, item = (name, "shared"), value
        if key not in self._cache:
            self._cache[key] = self._read(name, index if isinstance(value, list) else 1, item)
        return self._cache[key]

    # 按近天底、斜视顺序返回同一物理量的两个视图。
    def pair(self, name, **kwargs):
        return self.view(name, 0, **kwargs), self.view(name, 1, **kwargs)

    def clear_masks(self):
        """各视角的可用掩膜（True 可用）与“被掩膜标为云/无效”的位置。没有 mask 输入时全部可用。"""
        shape = self.ctx.grid.shape
        clear, flagged = [], []
        for index in (0, 1):
            mask = self.view("mask", index)
            if mask is None:
                clear.append(np.ones(shape, bool))
                flagged.append(np.zeros(shape, bool))
            else:
                clear.append(np.isfinite(mask) & (mask == 0))
                flagged.append(np.isfinite(mask) & (mask != 0))
        return clear, flagged

    # 把独立近天底读取器的告警汇入任务上下文。
    def finish(self):
        if self.swath:
            for text in self.nadir_reader.warnings:
                self.ctx.warn(text)


# 分别解析土壤和叶片发射率，未提供时使用相应缺省值。
def _emissivities(ctx, views):
    p = ctx.parameters
    missing = [name for name in ("emissivitySoil", "emissivityLeaf") if not ctx.has(name)]
    if missing:
        ctx.degrade("component-emissivity-default",
                    f"缺少 {'、'.join(missing)}，按缺省值（土壤 {p['defaultEmissivitySoil']}、叶片 {p['defaultEmissivityLeaf']}）计算")
    soil = views.pair("emissivitySoil", default=p["defaultEmissivitySoil"])
    leaf = views.pair("emissivityLeaf", default=p["defaultEmissivityLeaf"])
    return soil, leaf


# 优先返回原生近天底行列号，缺失时以当前格点索引代表独立观测。
def _nadir_index(views, shape):
    if views.native is not None:
        return views.native
    return tuple(np.indices(shape))


# ---------------------------------------------------------------------------
# inv.lsct2：SLSTR2.2（LS4T 代码）
# 执行方式（同一算法，不是版本开关）：
#   - 整景编译核：LS4T 的批处理核 streamsensors.slstr.slstr_lsct2_batch._solve（numba）一次处理整幅，
#     按 LS4T 自己的 slstr_lsct2_batch.fit_swath 的同样步骤调用，只是保留逐像元的状态码与“边界是否激活”；
#   - 逐像元：每个中心像元的 5×5 子块调一次 LS4T 的标量函数 slstr_lsct2_v2_2.fit_swath。numba 不可用、
#     整景核自检不过或运行出错时的执行回退，也是整景核里个别数值异常像元的重算手段。
# ---------------------------------------------------------------------------
@contextlib.contextmanager
def ls4t_lsct2_modules(wavelength_um: float):
    """取 LS4T 两组分模块。LS4T 把反演波长写成模块常数 WL（v2_0 定义、scene 里有一份拷贝；2026-12-08 起为 10.5 μm），
    算法函数在调用时读它；要用别的波长时在任务运行期间临时替换这两个常数，结束后恢复，算法代码不动。

    批处理核 slstr_lsct2_batch 在导入时就用 v20.WL 算好 Planck 常数 C1、C2（numba 编译时再冻结进机器码、
    cache=True 还会落盘），所以它必须在替换波长之前导入——这里先导入它，保证它的常数与磁盘缓存永远对应 LS4T_WAVELENGTH_UM；
    其它波长由 lsct2_scene_kernel 另行处理。"""
    try:  # 先于波长替换导入（见上）；导入失败（缺库以外的问题，如缓存目录不可写）只影响整景核，任务退回逐像元
        from streamsensors.slstr import slstr_lsct2_batch  # noqa: F401
    except Exception:  # noqa: BLE001
        pass
    from streamsensors.slstr import slstr_lsct2_scene as scene
    from streamsensors.slstr import slstr_lsct2_v2_0 as v20
    from streamsensors.slstr import slstr_lsct2_v2_1 as v21
    from streamsensors.slstr import slstr_lsct2_v2_2 as v22
    saved = (v20.WL, scene.WL)
    v20.WL = scene.WL = float(wavelength_um)
    try:
        yield scene, v20, v21, v22
    finally:
        v20.WL, scene.WL = saved


class SceneKernelUnavailable(RuntimeError):
    """整景编译核不能用（没有 numba、常数核对或自检不过）。"""


_LSCT2_KERNELS: dict = {}       # 波长 → (_solve, 说明)
LSCT2_KERNEL_CHUNK = 1 << 18    # 每次调用编译核处理的中心像元数（之间报告进度）


def _lsct2_specialized_solve(batch, wavelength_um: float):
    """按给定波长重新编译 LS4T 批处理核（不改 LS4T 文件，不用磁盘缓存）。

    numba 把模块全局量当编译期常数，批处理核里的 C1、C2 是导入时按 LS4T_WAVELENGTH_UM 算好的；换波长时临时改 v20.WL 对它无效。
    做法：取各编译函数的原始 Python 函数（Dispatcher.py_func），连同一份把 C1、C2 换成新波长的模块全局字典，
    重新 njit（cache=False，避免与 LS4T_WAVELENGTH_UM 的磁盘缓存混用）。函数体仍是 LS4T 的原代码。"""
    import types

    import numba

    from streamcore.radiometry import planck_c1, planck_c2
    namespace = dict(vars(batch))
    namespace["C1"] = planck_c1 * 10000.0 / wavelength_um ** 5
    namespace["C2"] = planck_c2 / wavelength_um
    compiled = [name for name, value in vars(batch).items() if hasattr(value, "py_func")]
    for name in compiled:
        original = vars(batch)[name].py_func
        function = types.FunctionType(original.__code__, namespace, original.__name__, original.__defaults__, original.__closure__)
        namespace[name] = numba.njit(function)
    return namespace["_solve"]


def lsct2_scene_kernel(wavelength_um: float, modules) -> tuple:
    """返回 (LS4T 批处理核的 _solve, 说明)。须在 ls4t_lsct2_modules(wavelength_um) 的上下文里调用。

    LS4T_WAVELENGTH_UM（10.5 μm）直接用 LS4T 的核（磁盘缓存有效）；其它波长用 _lsct2_specialized_solve 重编译的核。首次取得时做自检：
    一个小合成场上，可行区整景核与 LS4T 标量函数 v22.fit_swath 都接受并还原真值、越界区整景核的解贴在温差上界、
    两者都接受处温度差 < 0.01 K——核的常数不对（包括误用了别的波长的缓存）时自检不过，任务退回逐像元求解。"""
    import sys
    import time

    key = float(wavelength_um)
    if key in _LSCT2_KERNELS:
        return _LSCT2_KERNELS[key]
    started = time.perf_counter()
    batch = sys.modules.get("streamsensors.slstr.slstr_lsct2_batch")   # 只用 ls4t_lsct2_modules 在替换波长前导入的那一份
    if batch is None:
        raise SceneKernelUnavailable("LS4T 批处理核 slstr_lsct2_batch 未能导入")
    if not hasattr(batch._solve, "py_func"):
        raise SceneKernelUnavailable("缺 numba")
    from streamcore.radiometry import planck_c1, planck_c2
    if batch.C1 != planck_c1 * 10000.0 / LS4T_WAVELENGTH_UM ** 5 or batch.C2 != planck_c2 / LS4T_WAVELENGTH_UM:
        raise SceneKernelUnavailable(f"LS4T 批处理核的 Planck 常数不是按 {LS4T_WAVELENGTH_UM} μm 算的（定义有变，或导入时波长常数被替换）")
    try:
        if key == LS4T_WAVELENGTH_UM:
            solve, mode = batch._solve, "LS4T slstr_lsct2_batch._solve（磁盘缓存）"
        else:
            solve, mode = _lsct2_specialized_solve(batch, key), f"LS4T slstr_lsct2_batch 的原函数按 {key} μm 重新编译（不用磁盘缓存）"
        worst = _lsct2_kernel_self_test(solve, modules, key)
    except SceneKernelUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001  编译失败等
        raise SceneKernelUnavailable(f"整景核准备失败：{type(exc).__name__}: {exc}") from exc
    import numba
    _LSCT2_KERNELS[key] = (solve, {"kernel": mode, "prepareSeconds": round(time.perf_counter() - started, 3), "numba": numba.__version__,
                                   "selfTestMaxDifferenceK": worst})
    return _LSCT2_KERNELS[key]


# 对照标量实现与可行域真值检查整景核，超出容差即拒绝使用。
def _lsct2_kernel_self_test(solve, modules, wavelength_um: float) -> float:
    from streamcore.radiometry import planck
    _, v20, _, v22 = modules
    if v20.WL != wavelength_um:
        raise SceneKernelUnavailable("自检须在 ls4t_lsct2_modules 的上下文里进行")
    rng = np.random.default_rng(22)
    shape = (8, 12)
    cols = np.indices(shape)[1]
    truth = np.array([[310.0, 300.0], [326.0, 300.0]])[(cols >= 6).astype(int)]     # 左半可行，右半温差 26 K 越界
    soil_weight = rng.uniform(0.09, 0.43, size=(*shape, 2))
    weights = np.stack((soil_weight, 0.98 - soil_weight), axis=-1)
    radiance = np.sum(weights * planck(wavelength_um, truth)[:, :, None, :], axis=-1)
    valid = np.ones(shape, bool)
    nadir = tuple(np.indices(shape))
    lst = np.full((*shape, 2), 300.0)
    fast = retrieve_lsct2_scene(radiance, weights, valid, nadir, lst, modules=modules, solve=solve)
    expected, _ = v22.fit_swath(radiance, weights, valid, nadir, lst)
    accepted = fast["status"] == LSCT2_CODE["accepted"]
    both = accepted & (expected[0] > 0)
    retrieved = fast["temperature"].astype(float)
    worst = float(np.max(np.abs(retrieved - expected)[:, both])) if both.any() else np.nan
    exact = float(np.max(np.abs(retrieved[:, 2:-2, 2:4] - np.array([310.0, 300.0])[:, None, None])))
    gap = (retrieved[0] - retrieved[1])[2:-2, 8:10]
    upper = v22.TEMPERATURE_GAP_K[1] - v22.BOUND_MARGIN_K
    # 可行区（左）：两条路径都接受并还原真值；越界区（右）：整景核的解贴在温差上界；两条路径都接受处温度一致
    if (not accepted[2:-2, 2:4].all() or not (expected[0] > 0)[2:-2, 2:4].all() or not exact < 0.01 or not worst < 0.01
            or not fast["boundActive"][2:-2, 8:10].all() or not np.all(np.abs(gap - upper) < 1e-3)):
        raise SceneKernelUnavailable(f"整景核自检与 LS4T 标量函数不一致（温度最大差 {worst} K，可行区与真值差 {exact} K）")
    return worst


# 分配输出与诊断数组，只把窗口完整且有效的中心列入求解队列。
def _lsct2_outputs(valid, radius):
    rows, cols = valid.shape
    interior = np.zeros((rows, cols), bool)
    if rows > 2 * radius and cols > 2 * radius:
        interior[radius:-radius, radius:-radius] = True
    status = np.zeros((rows, cols), np.uint8)
    status[valid & ~interior] = LSCT2_CODE["edge"]
    windows = dict(no_valid_center=int(np.count_nonzero(interior & ~valid)), insufficient_observations=0, attempted=0, solver_failure=0,
                   ill_conditioned=0, nonphysical=0, accepted=0, temperature_bound_active=0)
    out = {"temperature": np.zeros((2, rows, cols), np.float32), "status": status, "residual": np.full((rows, cols), np.nan),
           "boundActive": np.zeros((rows, cols), np.uint8), "windows": windows, "failures": {}}
    return out, np.argwhere(valid & interior)


_LSCT2_WINDOW_STATUSES = ("insufficient_observations", "solver_failure", "ill_conditioned", "nonphysical", "accepted")


def _lsct2_pixel(out, row, col, radiance, weights, valid, nadir, lst, v22, radius) -> None:
    """一个中心像元的参考求解：把它的 5×5 子块交给 LS4T 的标量函数 v22.fit_swath。抛错只置 pixel_failed。"""
    sub = (slice(row - radius, row + radius + 1), slice(col - radius, col + radius + 1))
    sub_nadir = tuple(indices[sub] for indices in nadir)
    try:
        result, qa = v22.fit_swath(radiance[sub], weights[sub], valid[sub], sub_nadir, lst[sub])
        counts = qa["windows"]
        name = next(key for key in _LSCT2_WINDOW_STATUSES if counts.get(key))
        for key in out["windows"]:
            if key != "no_valid_center":
                out["windows"][key] += int(counts.get(key, 0))
        out["status"][row, col] = LSCT2_CODE[name]
        out["boundActive"][row, col] = int(counts.get("temperature_bound_active", 0))
        value = qa["residual_rms"]["all_solvable"]["mean"]
        out["residual"][row, col] = np.nan if value is None else value
        out["temperature"][:, row, col] = result[:, radius, radius] if name == "accepted" else 0.0
    except Exception as exc:  # noqa: BLE001  单个像元失败只置质量位
        out["status"][row, col] = LSCT2_CODE["pixel_failed"]
        out["temperature"][:, row, col] = 0.0
        out["residual"][row, col] = np.nan
        out["boundActive"][row, col] = 0
        key = f"{type(exc).__name__}: {str(exc)[:160]}"
        out["failures"][key] = out["failures"].get(key, 0) + 1


def retrieve_lsct2_per_pixel(radiance, weights, valid, nadir, lst, *, modules, progress=None) -> dict:
    """逐中心像元把 5×5 子块交给 LS4T 的 v22.fit_swath（参考执行方式）。

    每个像元的解、求解状态、窗口残差和“温差边界是否激活”都直接来自 LS4T 的标量函数（与整幅调用 fit_swath 逐像元相同），
    单个像元抛错只影响它自己。参数与 LS4T 相同：radiance (行, 列, 2)、weights (行, 列, 2, 2)（视角 × [土壤, 植被]）、
    valid (行, 列)、nadir (原生行号, 原生列号)、lst (行, 列, 2)。"""
    import time
    started = time.perf_counter()
    _, v20, _, v22 = modules
    radius = v20.WINDOW_RADIUS
    out, centers = _lsct2_outputs(valid, radius)
    total = len(centers)
    for index, (row, col) in enumerate(centers):
        _lsct2_pixel(out, row, col, radiance, weights, valid, nadir, lst, v22, radius)
        if progress is not None and (index % 500 == 499 or index + 1 == total):
            progress(index + 1, total)
    out["execution"] = {"path": "per-pixel", "attempted": int(total), "seconds": round(time.perf_counter() - started, 3)}
    return out


def retrieve_lsct2_scene(radiance, weights, valid, nadir, lst, *, modules, solve, progress=None) -> dict:
    """整幅交给 LS4T 批处理核 _solve（只启用 2.2），步骤与 LS4T 的 slstr_lsct2_batch.fit_swath 相同：

    编译核给出每个中心的状态、温度、窗口残差和“边界是否激活”；编译的边界解不适用的像元（FAILURE：自由解超出数值温度
    范围或不能换算成温度）用 LS4T 的 v21._finalize(v22.bounded_temperature, …)（scipy SLSQP）完成。区别只有两处：
    保留逐像元状态（fit_swath 只返回计数），不做拟合质量筛选（任务与标量路径一样不设 fit-quality 门槛：两个上限传 +inf；
    +inf 下仍被判为 high_fit_rmse / high_component_sd 的像元说明残差或方差不是有限数，交给标量函数重算）。
    某一批中心在编译核里出错时，这批中心改由标量函数逐像元计算，其余照常。"""
    import time

    from streamsensors.slstr import slstr_lsct2_batch as batch
    _, v20, v21, v22 = modules
    radius = v20.WINDOW_RADIUS
    out, centers = _lsct2_outputs(valid, radius)
    total = len(centers)
    radiance, weights, lst = (np.ascontiguousarray(a, dtype=np.float64) for a in (radiance, weights, lst))
    valid = np.ascontiguousarray(valid, dtype=np.bool_)
    native_row, native_col = (np.asarray(a).astype(np.int64) for a in nadir)
    native = np.ascontiguousarray(native_row * (int(np.max(native_col)) + 1) + native_col)     # 与 batch.fit_swath 相同
    rows = np.ascontiguousarray(centers[:, 0], dtype=np.int64)
    cols = np.ascontiguousarray(centers[:, 1], dtype=np.int64)
    names = {batch.INSUFFICIENT: "insufficient_observations", batch.ILL_CONDITIONED: "ill_conditioned", batch.NONPHYSICAL: "nonphysical",
             batch.ACCEPTED: "accepted", batch.FAILURE: "solver_failure"}
    windows = out["windows"]
    pending, scipy_finished, chunk_errors = [], 0, {}
    kernel_seconds = 0.0
    for first in range(0, total, LSCT2_KERNEL_CHUNK):
        last = min(total, first + LSCT2_KERNEL_CHUNK)
        r, c = rows[first:last], cols[first:last]
        started = time.perf_counter()
        try:
            status, temperature, residual, bounded, fallback = solve(radiance, weights, valid, native, lst, r, c,
                                                                     (False, False, True), np.inf, np.inf)
        except Exception as exc:  # noqa: BLE001  这一批改由标量函数逐像元计算
            key = f"{type(exc).__name__}: {str(exc)[:160]}"
            chunk_errors[key] = chunk_errors.get(key, 0) + (last - first)
            pending.extend(range(first, last))
            continue
        finally:
            kernel_seconds += time.perf_counter() - started
        code = status[2].astype(np.int64)
        temperature = temperature[2]
        bound_active = bounded.astype(np.uint8)
        local = np.full(last - first, LSCT2_CODE["not_attempted"], np.uint8)
        for index in np.flatnonzero(code == batch.FAILURE):      # 与 batch.fit_swath 相同的 scipy 回退
            mean0, mean1, c00, c01, c11, slope = fallback[index]
            try:
                solved = v21._finalize(v22.bounded_temperature, np.array([mean0, mean1]), np.array([[c00, c01], [c01, c11]]),
                                       residual[1, index], slope, None)
                code[index] = batch.STATUSES.index(solved.status)
                if solved.status == "accepted":
                    temperature[:, index] = solved.temperature
                scipy_finished += 1
            except Exception:  # noqa: BLE001  交给标量函数（它自己的异常处理与计数）
                code[index] = -1
        for value, name in names.items():
            selected = code == value
            local[selected] = LSCT2_CODE[name]
            windows[name] += int(np.count_nonzero(selected))
        known = np.isin(code, list(names))
        pending.extend((first + np.flatnonzero(~known)).tolist())
        accepted = code == batch.ACCEPTED
        out["status"][r[known], c[known]] = local[known]
        out["temperature"][:, r[accepted], c[accepted]] = temperature[:, accepted]
        out["residual"][r[known], c[known]] = residual[1][known]
        out["boundActive"][r[known], c[known]] = bound_active[known]
        windows["temperature_bound_active"] += int(np.count_nonzero(bound_active[known]))
        if progress is not None:
            progress(last, total)
    windows["attempted"] = sum(windows[name] for name in ("solver_failure", "ill_conditioned", "nonphysical", "accepted"))
    started = time.perf_counter()
    for number, index in enumerate(pending):
        _lsct2_pixel(out, int(rows[index]), int(cols[index]), radiance, weights, valid, nadir, lst, v22, radius)
        if progress is not None and (number % 500 == 499 or number + 1 == len(pending)):
            progress(total, total, f"其中 {number + 1}/{len(pending)} 个像元由标量函数重算")
    out["execution"] = {"path": "scene-kernel", "attempted": int(total), "kernelSeconds": round(kernel_seconds, 3),
                        "referenceSeconds": round(time.perf_counter() - started, 3), "scipyBoundedPixels": int(scipy_finished),
                        "referencePixels": len(pending), "chunkErrors": chunk_errors}
    return out


def retrieve_lsct2(radiance, weights, valid, nadir, lst, *, modules, wavelength_um=LS4T_WAVELENGTH_UM, progress=None) -> dict:
    """对整幅配准后的双视角观测做 SLSTR2.2 反演：先用整景编译核，核不可用或出错时退回逐像元求解。

    返回 temperature (2, 行, 列) float32（无效为 0）、status、residual（留出中心的窗口辐射残差）、boundActive、
    windows（与 LS4T fit_qa["windows"] 同格式的计数）、failures、execution（执行方式：path = "scene-kernel" 或
    "per-pixel-fallback" 及原因、耗时）。执行方式不是算法开关，调用方不能选择。"""
    try:
        solve, description = lsct2_scene_kernel(wavelength_um, modules)
        out = retrieve_lsct2_scene(radiance, weights, valid, nadir, lst, modules=modules, solve=solve, progress=progress)
        execution = out["execution"]
        execution.update(description)
        if execution["chunkErrors"] and execution["referencePixels"] >= execution["attempted"] > 0:
            # 每一批都在编译核里出错：结果已全部由标量函数逐像元算出，如实标成回退
            execution.update(path="per-pixel-fallback", reason="整景核运行出错：" + "；".join(execution["chunkErrors"]), missingNumba=False)
        return out
    except Exception as exc:  # noqa: BLE001  整景核不可用、编译失败或运行出错：退回逐像元求解
        reason = str(exc) if isinstance(exc, SceneKernelUnavailable) else f"{type(exc).__name__}: {exc}"
    out = retrieve_lsct2_per_pixel(radiance, weights, valid, nadir, lst, modules=modules, progress=progress)
    out["execution"].update(path="per-pixel-fallback", reason=reason, missingNumba=reason == "缺 numba")
    return out


def _report_execution(ctx, execution: dict, unit: str, reference: str) -> None:
    """把执行方式写进 result（executionPath、execution）；退回逐像元 / 逐窗口时写 degraded。"""
    ctx.result["executionPath"] = execution["path"]
    ctx.result["execution"] = execution
    if execution["path"] != "scene-kernel":
        if execution.get("missingNumba"):
            message = f"缺 numba，整景核不可用，已退回{unit}求解，耗时显著增加；安装 numba 后可恢复整景计算"
        else:
            message = f"整景核不可用（{execution.get('reason', '')}），已退回{unit}求解，耗时显著增加"
        ctx.degrade("scene-kernel-unavailable", message)
    elif execution.get("chunkErrors"):
        ctx.degrade("scene-kernel-partial", f"整景核有 {sum(execution['chunkErrors'].values())} 个中心像元所在的批次运行出错，"
                    f"这些像元已改由{reference}计算，其余照常：" + "；".join(list(execution["chunkErrors"])[:3]))


# 从双视角温度反演土壤和植被温度，分别统计失败与未收敛像元。
def lsct2(ctx):
    from streamcore.quality import QualityFlag
    from streamcore.radiometry import planck

    p = ctx.parameters
    wavelength = float(p["wavelengthUm"])
    ctx.progress(2, "读取双视角输入")
    views = DualViewInputs(ctx)
    shape = ctx.grid.shape
    lst_n, lst_o = views.pair("temperature", required=True)
    vza_n, vza_o = views.pair("viewZenith", required=True)
    lai_n, lai_o = views.pair("lai", required=True)
    (soil_n, soil_o), (leaf_n, leaf_o) = _emissivities(ctx, views)
    clear, flagged = views.clear_masks()
    views.finish()
    ctx.progress(8, "计算观测辐射与两组分权重")
    with ls4t_lsct2_modules(wavelength) as modules:
        scene, v20, v21, v22 = modules
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            rad_n, w_n = scene._view_radiance(lst_n, vza_n, lai_n, soil_n, leaf_n)
            rad_o, w_o = scene._view_radiance(lst_o, vza_o, lai_o, soil_o, leaf_o)
            if p["observationType"] == "brightness_temperature":
                # 输入是地表出射亮温：表观辐射就是 B(T_b)，不再乘有效发射率；权重仍由 LS4T 的两组分模型给出
                rad_n = np.where(np.isfinite(rad_n), planck(wavelength, lst_n), np.nan)
                rad_o = np.where(np.isfinite(rad_o), planck(wavelength, lst_o), np.nan)
        usable = (np.isfinite(rad_n) & (rad_n > 0) & np.isfinite(rad_o) & (rad_o > 0)
                  & np.isfinite(w_n).all(axis=-1) & np.isfinite(w_o).all(axis=-1))
        valid = usable & clear[0] & clear[1] & views.matched
        radiance = np.stack((rad_n, rad_o), axis=-1)
        weights = np.stack((w_n, w_o), axis=-2)
        lst = np.stack((lst_n, lst_o), axis=-1)
        nadir = _nadir_index(views, shape)
        ctx.progress(12, "SLSTR2.2：窗口拟合与中心 MAP")
        out = retrieve_lsct2(radiance, weights, valid, nadir, lst, modules=modules, wavelength_um=wavelength,
                             progress=lambda done, total, note="": ctx.progress(
                                 12 + 78 * done / max(total, 1), f"SLSTR2.2：{done}/{total} 个中心像元" + (f"（{note}）" if note else "")))
        settings = {"method": "SLSTR2.2", "wavelength_um": v20.WL, "window": "5x5, center held out", "min_window_pairs": v20.MIN_WINDOW_PAIRS,
                    "min_independent_nadir": 2, "max_window_condition": v20.MAX_WINDOW_CONDITION, "temperature_range_k": list(v20.TEMPERATURE_RANGE_K),
                    "temperature_gap_k": list(v22.TEMPERATURE_GAP_K), "temperature_gap_margin_k": v22.BOUND_MARGIN_K,
                    "center_representativeness_sd_k": v21.CENTER_REPRESENTATIVENESS_SD_K, "observation_noise_floor_k": v21.OBSERVATION_NOISE_FLOOR_K,
                    "lai_min": scene.LAI_MIN}
    _report_execution(ctx, out["execution"], "逐像元", "LS4T 标量函数")
    if wavelength != LS4T_WAVELENGTH_UM:
        ctx.result["wavelengthNote"] = (f"LS4T 两组分代码的波长常数为 {LS4T_WAVELENGTH_UM} μm，本次运行期间临时替换为 {wavelength} μm；"
                                        "整景编译核按该波长重新编译（不用磁盘缓存，每次运行多花几秒编译）")

    status = out["status"]
    accepted = status == LSCT2_CODE["accepted"]
    components = np.where(accepted, out["temperature"].astype(np.float64), np.nan)
    flags = np.zeros(shape, np.uint16)
    flags[~valid] |= np.uint16(QualityFlag.INPUT_INVALID)
    flags[flagged[0] | flagged[1]] |= np.uint16(QualityFlag.CLOUD)
    for name, flag in (("edge", QualityFlag.LOW_SUPPORT), ("insufficient_observations", QualityFlag.LOW_SUPPORT),
                       ("ill_conditioned", QualityFlag.ILL_CONDITIONED), ("nonphysical", QualityFlag.OUT_OF_RANGE),
                       ("solver_failure", QualityFlag.RETRIEVAL_FAILED), ("pixel_failed", QualityFlag.RETRIEVAL_FAILED)):
        flags[status == LSCT2_CODE[name]] |= np.uint16(flag)
    failed = int(np.count_nonzero(status == LSCT2_CODE["pixel_failed"]))
    if failed:
        ctx.degrade("pixels-failed", f"{failed} 个像元的求解抛出异常，已置 RETRIEVAL_FAILED 质量位，其余结果照常输出："
                    + "；".join(f"{text}（{count} 个）" for text, count in list(out["failures"].items())[:3]))
    unconverged = int(np.count_nonzero(status == LSCT2_CODE["solver_failure"]))
    if unconverged:
        ctx.warn(f"{unconverged} 个像元的求解失败（含带边界的中心求解不收敛），已标为无效")

    ctx.progress(92, "写出组分温度")
    ctx.write("components.tif", [components[0], components[1]], ["soil_temperature_k", "vegetation_temperature_k"],
              "两组分温度 K（SLSTR2.2：留出中心的窗口拟合 + 中心 MAP + 温差硬边界）")
    ctx.write("quality.tif", [flags], ["quality_flag"], "LS4T 质量位（见 summary.quality.flags）", dtype="uint16")
    # 诊断波段在两种执行方式下相同：整景核不保留的中间量（留出中心的窗口解、观测行数、独立近天底数、条件数）不输出
    diagnostics = [out["residual"], out["boundActive"].astype(float), status.astype(float)]
    names = ["window_residual_rms_radiance", "temperature_bound_active", "status_code"]
    if views.distance is not None:
        diagnostics.append(views.distance)
        names.append("nadir_match_distance_km")
    ctx.write("diagnostics.tif", diagnostics, names, "诊断：留出中心的窗口辐射残差、温差边界是否激活、求解状态码（见 summary.result.statusCodes）")
    ctx.record_quality(flags, valid=accepted)
    ctx.result.update({
        "method": "SLSTR2.2", "algorithm": "LS4T streamsensors.slstr：整景编译核 slstr_lsct2_batch._solve，回退 slstr_lsct2_v2_2.fit_swath（同步代码未改）",
        "components": ["soil", "vegetation"], "observationType": p["observationType"], "settings": settings,
        "fitQa": {"windows": out["windows"]}, "statusCodes": {str(code): name for code, name in enumerate(LSCT2_STATUSES)},
        "statusCounts": {name: int(np.count_nonzero(status == code)) for code, name in enumerate(LSCT2_STATUSES)},
        "validPixels": int(valid.sum()), "retrievedPixels": int(accepted.sum()),
        "boundActivePixels": int(np.count_nonzero(out["boundActive"] > 0)),
        "boundActiveAccepted": int(np.count_nonzero(accepted & (out["boundActive"] > 0))),
        "failedPixels": failed, "unconvergedPixels": unconverged,
    })


# ---------------------------------------------------------------------------
# inv.lsct3：SLSTR3.2（streaminv.lsct3_staged；整景编译核 streaminv.lsct3_scene_kernel）
# ---------------------------------------------------------------------------
# 将双视角观测交给分阶段三组分反演，汇总温度、质量与窗口诊断。
def lsct3(ctx):
    from streamcore.quality import QualityFlag
    from streaminv import lsct3_staged as s3

    p = ctx.parameters
    wavelength = float(p["wavelengthUm"])
    ctx.progress(2, "读取双视角输入")
    views = DualViewInputs(ctx)
    shape = ctx.grid.shape
    temperature = views.pair("temperature", required=True)
    vza = views.pair("viewZenith", required=True)
    sza = views.pair("solarZenith", required=True)
    lai = views.pair("lai", required=True)
    if ctx.has("viewAzimuth") and ctx.has("solarAzimuth"):
        vaa, saa = views.pair("viewAzimuth"), views.pair("solarAzimuth")
    else:
        ctx.degrade("relative-azimuth-default", "缺少观测方位角或太阳方位角，按相对方位角 90° 计算（影响阳照/阴影土壤的可见比例）")
        vaa = (np.full(shape, 90.0), np.full(shape, 90.0))
        saa = (np.zeros(shape), np.zeros(shape))
    soil, leaf = _emissivities(ctx, views)
    clear, flagged = views.clear_masks()
    views.finish()
    ctx.progress(8, "计算观测辐射与三组分权重")
    built = []
    for index in (0, 1):
        built.append(s3.build_view(temperature[index], vza[index], np.mod(vaa[index], 360.0), sza[index], np.mod(saa[index], 360.0),
                                   lai[index], soil[index], leaf[index], clear=clear[index] & views.matched,
                                   wavelength_um=wavelength, observation=p["observationType"]))
    low, high = (float(v) for v in p["validRangeK"])
    if not low < high:
        raise InputError("validRangeK 须为 [下限, 上限] 且下限小于上限")
    ctx.progress(12, "SLSTR3.2：窗口分阶段反演")
    out = s3.retrieve_scene(built[0], built[1], native=views.native, distance=views.distance, wavelength_um=wavelength,
                            input_min_k=float(p["inputMinimumK"]), output_range_k=(low, high),
                            progress=lambda done, total, note="": ctx.progress(
                                12 + 78 * done / max(total, 1), f"SLSTR3.2：{done}/{total} 个中心像元" + (f"（{note}）" if note else "")))
    _report_execution(ctx, out["execution"], "逐窗口", "逐窗口参考实现")
    status = out["status"]
    accepted = status == s3.OK
    mixed, vegetation, sunlit, shaded = out["temperature"]
    good = built[0].good & built[1].good
    with np.errstate(invalid="ignore"):
        cold = good & ((built[0].temperature < float(p["inputMinimumK"])) | (built[1].temperature < float(p["inputMinimumK"])))
    flags = np.zeros(shape, np.uint16)
    flags[~good] |= np.uint16(QualityFlag.INPUT_INVALID)
    flags[flagged[0] | flagged[1]] |= np.uint16(QualityFlag.CLOUD)
    flags[cold] |= np.uint16(QualityFlag.OUT_OF_RANGE)
    for code, flag in ((s3.EDGE, QualityFlag.LOW_SUPPORT), (s3.INSUFFICIENT, QualityFlag.LOW_SUPPORT),
                       (s3.RANK_DEFICIENT, QualityFlag.ILL_CONDITIONED), (s3.OPTIMIZER_FAILED, QualityFlag.RETRIEVAL_FAILED),
                       (s3.NONPHYSICAL, QualityFlag.OUT_OF_RANGE), (s3.OUTSIDE_RANGE, QualityFlag.OUT_OF_RANGE),
                       (s3.SOLVER_FAILURE, QualityFlag.RETRIEVAL_FAILED)):
        flags[status == code] |= np.uint16(flag)
    counts = out["counts"]
    if counts["solver_failure"]:
        ctx.degrade("pixels-failed", f"{counts['solver_failure']} 个窗口的求解抛出异常，已置 RETRIEVAL_FAILED 质量位，其余结果照常输出："
                    + "；".join(f"{text}（{count} 个）" for text, count in list(out["messages"].items())[:3]))
    if counts["optimizer_failed"]:
        ctx.warn(f"{counts['optimizer_failed']} 个窗口的带约束求解不收敛或终解不可行，已标为无效")

    ctx.progress(92, "写出组分温度")
    ctx.write("components.tif", [sunlit, shaded, vegetation], ["sunlit_soil_temperature_k", "shaded_soil_temperature_k", "vegetation_temperature_k"],
              "三组分温度 K（SLSTR3.2：阳照土壤优先的窗口分阶段反演 + 温差硬边界）")
    ctx.write("mixed_soil.tif", [mixed], ["mixed_soil_temperature_k"],
              "派生的混合土壤温度 K：按中心像元阳照土壤面积份额对阳照、阴影土壤做 Planck 混合")
    ctx.write("quality.tif", [flags], ["quality_flag"], "LS4T 质量位（见 summary.quality.flags）", dtype="uint16")
    diagnostics = [out["samples"][0].astype(float), out["samples"][1].astype(float), out["condition"][0], out["condition"][1], out["condition"][2],
                   out["radiance_rmse"], out["refit"].astype(float), out["touching"].astype(float), out["sun_fraction"],
                   out["gaps"][0], out["gaps"][1], out["gaps"][2], status.astype(float)]
    names = ["independent_samples_nadir", "independent_samples_oblique", "condition_three_columns", "condition_stage1", "condition_stage2",
             "window_residual_rms_radiance", "bounded_refit_stage_bits", "touching_bound_bits", "sunlit_soil_fraction",
             "gap_mixed_soil_minus_vegetation_k", "gap_sunlit_minus_shaded_soil_k", "gap_shaded_soil_minus_vegetation_k", "status_code"]
    if views.distance is not None:
        diagnostics.append(views.distance)
        names.append("nadir_match_distance_km")
    ctx.write("diagnostics.tif", diagnostics, names, "诊断：去重后各视角独立样本数、条件数（三列、阶段一、阶段二）、窗口辐射残差、"
              "两个阶段是否触发带约束重求（位 1、2）、触边项（见 summary.result.touchingBits）、阳照土壤份额、终解温差、求解状态码")
    ctx.record_quality(flags, valid=accepted)
    ctx.result.update({
        "method": "SLSTR3.2", "algorithm": "streaminv.lsct3_staged（StreamStudio 模块，取自 LS4T EVO 案例脚本 compare_window_methods.py）；整景编译核 streaminv.lsct3_scene_kernel",
        "components": ["sunlit_soil", "shaded_soil", "vegetation"], "derived": ["mixed_soil"], "observationType": p["observationType"],
        "settings": out["settings"], "statusCodes": {str(code): name for code, name in enumerate(s3.STATUSES)},
        "statusCounts": {name: counts[name] for name in s3.STATUSES}, "touchingBits": {tag: bit for tag, bit in s3.TOUCH_BITS.items()},
        "boundRefits": {"stage1": counts["refit_stage1"], "stage2": counts["refit_stage2"], "eitherStage": counts["refit_either_stage"]},
        "touchingBounds": counts["touching_bounds"], "inputCounts": {"nadir": built[0].counts, "oblique": built[1].counts},
        "eligibleCenters": counts["eligible_centers"], "retrievedPixels": int(accepted.sum()),
        "failedPixels": counts["solver_failure"], "unconvergedPixels": counts["optimizer_failed"],
    })
