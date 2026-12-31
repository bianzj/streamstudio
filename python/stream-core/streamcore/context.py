# -*- coding: utf-8 -*-
"""任务运行上下文：进度、告警、降级、产品登记与结果摘要（StreamStudio 自有）。

进度按引擎的格式输出到 stdout：``STREAM\\tprogress\\t<百分比>\\t<阶段>``，服务端任务队列原样解析；
告警行以“警告：”开头，服务端显示为 warning。结果摘要 summary.json 的字段见 docs/python-tasks.md。
"""
from __future__ import annotations

import datetime as _dt
import json
import math
import platform
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from . import optional
from .geotiff import FieldValue, Grid, InputError, RasterReader, statistics, write_geotiff

SUMMARY_FILE = "summary.json"


# 立即刷新进度行；上游已关闭输出流时不中断计算。
def emit(line: str) -> None:
    try:
        print(line, flush=True)
    except (OSError, ValueError):  # stdout 已关闭时不影响计算
        pass


# 递归转换容器中的日期和数值，使结果可写入 JSON。
def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (_dt.date, _dt.datetime)):
        return value.isoformat()
    return value


_DIST_NAMES = {
    "sklearn": ("scikit-learn", "sklearn"),
    "gdal": ("GDAL", "gdal"),
}


def _installed_version(name: str):
    """不导入库就查版本（避免仅为写摘要去导入 jax / scipy / sklearn / numba）；未安装或已被停用时为 None。"""
    if optional.disabled(name):
        return None
    module = sys.modules.get(name)
    if module is not None:
        return None if isinstance(module, optional.MissingModule) else getattr(module, "__version__", None)
    try:
        from importlib import metadata
        for dist_name in _DIST_NAMES.get(name, (name,)):
            try:
                return metadata.version(dist_name)
            except metadata.PackageNotFoundError:
                continue
        return None
    except Exception:  # noqa: BLE001
        return None


# 汇总 Python 和计算库版本，供任务摘要记录运行环境。
def library_versions() -> dict:
    versions = {"python": platform.python_version()}
    for name in ("numpy", "scipy", "sklearn", "h5py", "netCDF4", "jax", "numba"):
        versions[name] = _installed_version(name)
    gdal_mod = sys.modules.get("osgeo.gdal")
    if gdal_mod is not None:
        versions["gdal"] = getattr(gdal_mod, "__version__", None)
    else:
        versions["gdal"] = _installed_version("gdal")
    return versions


# 统一管理一次请求的输入网格、产物、质量统计和执行诊断。
class TaskContext:
    # 相对路径优先以请求指定的基目录为准，未指定时使用请求所在目录或当前目录。
    def __init__(self, request: dict, spec, request_path: Path | None):
        self.request = request
        self.spec = spec
        self.request_path = request_path
        base = request.get("baseDir") or (request_path.parent if request_path else Path.cwd())
        self.base_dir = Path(base)
        self.output_dir = Path(request["outputDir"])
        if not self.output_dir.is_absolute():
            self.output_dir = (self.base_dir / self.output_dir).resolve()
        self.inputs = request.get("inputs") or {}
        self.parameters = spec.parameter_values(request.get("parameters") or {})
        self.reader = RasterReader(self.base_dir)
        self.warnings: list[str] = []
        self.degraded: list[dict] = []
        self.errors: list[str] = []
        self.products: list[dict] = []
        self.result: dict = {}
        self.quality: dict = {}
        self.executor = "python"
        self.started = time.time()
        self.started_at = _dt.datetime.now().astimezone().isoformat(timespec="seconds")

    # ---------- 进度与日志 ----------
    # 按进度协议输出阶段和一位小数的百分比，越界值限制到 0–100。
    def progress(self, percent: float, stage: str) -> None:
        emit(f"STREAM\tprogress\t{max(0.0, min(100.0, float(percent))):.1f}\t{stage}")

    # 将任意消息转成文本交给任务输出通道。
    def log(self, text: str) -> None:
        emit(str(text))

    # 按完整文本去重，同一告警只记录并输出一次。
    def warn(self, text: str) -> None:
        if text not in self.warnings:
            self.warnings.append(text)
            emit("警告：" + text)

    # 按原因码登记降级，避免逐像元产生重复消息。
    def degrade(self, code: str, message: str) -> None:
        if not any(item["code"] == code for item in self.degraded):
            self.degraded.append({"code": code, "message": message})
            emit("警告：" + message)

    # ---------- 输入 ----------
    # 直接返回当前读取器建立的参考网格，尚未读到栅格时可为空。
    @property
    def grid(self) -> Grid | None:
        return self.reader.grid

    # 仅将未提供、空字典或空列表视为缺失，不丢弃数值零。
    def has(self, name: str) -> bool:
        value = self.inputs.get(name)
        return value is not None and value != {} and value != []

    def field(self, name: str, *, required: bool = False, default=None):
        """读一个输入；缺失时：required 抛 InputError，否则返回 default 构造的常数字段或 None。"""
        if not self.has(name):
            if required:
                raise InputError(f"缺少输入 {name}")
            return None if default is None else FieldValue(scalar=float(default), source="default")
        return self.reader.read(name, self.inputs[name])

    # 逐项解析字段列表，错误标签保留输入名和元素序号。
    def field_list(self, name: str, *, required: bool = False) -> list:
        value = self.inputs.get(name)
        if value is None or value == []:
            if required:
                raise InputError(f"缺少输入 {name}（列表）")
            return []
        if not isinstance(value, list):
            value = [value]
        return [self.reader.read(f"{name}[{i}]", item) for i, item in enumerate(value)]

    # 将字段或缺省标量展开到参考网格；无网格时拒绝猜测尺寸。
    def array(self, value: FieldValue | None, default: float = math.nan) -> np.ndarray:
        if self.grid is None:
            raise InputError("至少需要一个栅格输入来确定网格")
        if value is None:
            return np.full(self.grid.shape, default, dtype=np.float64)
        return value.resolve(self.grid)

    def read_all(self, names: list[str]) -> None:
        """先读一遍给定输入，确定参考网格（第一个栅格）。"""
        for name in names:
            if self.has(name):
                value = self.inputs[name]
                items = value if isinstance(value, list) else [value]
                for index, item in enumerate(items):
                    if isinstance(item, dict) and item.get("file"):
                        self.reader.read(name if len(items) == 1 else f"{name}[{index}]", item)
                        return

    # ---------- 分块的容错计算 ----------
    def blocks(self, rows: int, compute, on_fail, *, block_rows: int = 64, label: str = "计算", start: float = 20, end: float = 90):
        """按行块调用 compute(r0, r1)；某块出错时逐行重试，单行仍失败则 on_fail(r0, r1, exc) 并继续。"""
        failed_rows = 0
        block_rows = max(1, int(block_rows))
        for r0 in range(0, rows, block_rows):
            r1 = min(rows, r0 + block_rows)
            try:
                compute(r0, r1)
            except Exception as exc:  # noqa: BLE001
                self.warn(f"{label}在第 {r0}–{r1 - 1} 行出错（{type(exc).__name__}: {exc}），改为逐行计算")
                for row in range(r0, r1):
                    try:
                        compute(row, row + 1)
                    except Exception as row_exc:  # noqa: BLE001
                        on_fail(row, row + 1, row_exc)
                        failed_rows += 1
            self.progress(start + (end - start) * r1 / max(rows, 1), f"{label}：{r1}/{rows} 行")
        if failed_rows:
            self.degrade("rows-failed", f"{label}有 {failed_rows} 行计算失败，这些像元已置 RETRIEVAL_FAILED 质量位，其余结果照常输出")
        return failed_rows

    # ---------- 输出 ----------
    def write(self, file_name: str, bands, names, description: str, *, dtype: str = "float32", stats: bool = True,
              grid: Grid | None = None) -> Path:
        """写一个产品。grid 缺省为参考网格（第一个栅格输入）；降尺度等输出在另一网格上的任务显式给出。"""
        path = write_geotiff(self.output_dir / file_name, list(bands), list(names), grid or self.grid,
                             dtype=dtype, metadata={"STREAM_TASK": self.spec.name, "STREAM_EXECUTOR": self.executor})
        if path.suffix == ".npy" and file_name.endswith(".tif"):
            self.degrade("no-gdal-output", "没有可用的 GDAL，产品改写为 .npy（无地理信息）")
        entry = {"file": path.name, "bands": list(names), "description": description, "dtype": dtype}
        if stats and dtype.startswith("float"):
            entry["statistics"] = {name: statistics(band) for name, band in zip(names, bands)}
        self.products.append(entry)
        return path

    # 逐位统计质量标志，另用显式掩膜或默认拒绝位计算可用像元数。
    def record_quality(self, flags: np.ndarray, *, valid: np.ndarray | None = None) -> None:
        from .quality import QualityFlag, usable
        flags = np.asarray(flags, dtype=np.uint16)
        counts = {flag.name: int(np.count_nonzero(flags & np.uint16(flag))) for flag in QualityFlag if flag.value}
        self.quality = {
            "flags": {str(int(flag.value)): flag.name for flag in QualityFlag if flag.value},
            "counts": {key: value for key, value in counts.items() if value},
            "pixels": int(flags.size),
            "usable": int(np.count_nonzero(usable(flags) if valid is None else valid)),
        }

    # 汇入读取阶段的告警，再生成可序列化的任务摘要。
    def summary(self, status: str) -> dict:
        # E1-3：把共用栅格读取器的告警（如地理变换不一致、未知字段）合并到任务告警，避免静默丢失。
        for text in self.reader.warnings:
            self.warn(text)
        return _json_safe({
            "kind": "stream-python-result",
            "schemaVersion": 1,
            "task": self.spec.name,
            "title": self.spec.title,
            "status": status,
            "executor": self.executor,
            "degraded": self.degraded,
            "warnings": self.warnings,
            "errors": self.errors,
            "products": self.products,
            "quality": self.quality,
            "result": self.result,
            "grid": self.grid.describe() if self.grid else None,
            "parameters": self.parameters,
            "inputs": self.inputs,
            "optionalMissing": dict(optional.MISSING),
            "runtime": {**library_versions(), "executable": sys.executable},
            "startedAt": self.started_at,
            "finishedAt": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "elapsedSeconds": round(time.time() - self.started, 3),
        })

    # 先写临时文件再替换正式摘要，避免消费者读到半份 JSON。
    def write_summary(self, status: str) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / SUMMARY_FILE
        temporary = path.with_name(f".{path.name}.tmp")
        temporary.write_text(json.dumps(self.summary(status), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
        return path


# 为用户可见的摘要保留异常类型和消息。
def failure_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


# 截取格式化堆栈的末尾片段，保留最靠近异常的信息。
def traceback_tail(exc: BaseException, lines: int = 6) -> str:
    return "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)[-lines:])
