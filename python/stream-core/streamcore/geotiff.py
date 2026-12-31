# -*- coding: utf-8 -*-
"""任务调度用的栅格读写（StreamStudio 自有，不来自 LS4T）。

输入字段的写法与引擎的 STREAM 工程一致：``{"file": 路径, "band": 1}`` 或 ``{"value": 数值}``，
也接受裸数值。可选键：``scale``、``offset``、``nodata``（覆盖文件里的无效值）。
- 第一个栅格输入定义参考网格（尺寸、地理变换、投影）；其他栅格尺寸必须一致，地理变换不一致只告警。
- 文件里的无效值、掩膜和非有限值都变成 NaN。
- 支持 .tif/.tiff/.img 等 GDAL 能读的格式；没有 GDAL 时退回读 .npy（二维数组），并在摘要里标注。
- 输出为 GeoTIFF：浮点产品 float32、无效值 NaN；质量位 uint16。
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


class InputError(ValueError):
    """请求里的输入有问题（找不到文件、波段越界、尺寸不符等）。"""


def gdal_module():
    """返回 osgeo.gdal；不可用时返回 None（调用方决定降级还是报错）。"""
    try:
        from osgeo import gdal  # noqa: WPS433
    except Exception:  # GDAL 缺失或 DLL 加载失败
        return None
    gdal.UseExceptions()
    return gdal


# 记录栅格尺寸、空间变换和来源，允许没有投影的数组输入。
@dataclass
class Grid:
    rows: int
    columns: int
    transform: tuple | None = None
    projection: str = ""
    source: str = ""

    # 返回 NumPy 顺序的行数、列数。
    @property
    def shape(self):
        return (self.rows, self.columns)

    # 为摘要展开网格参数，只报告是否存在投影而不嵌入投影全文。
    def describe(self) -> dict:
        return {"rows": self.rows, "columns": self.columns, "transform": list(self.transform) if self.transform else None,
                "hasProjection": bool(self.projection), "source": self.source}


# 保留原始栅格或常数，推迟到网格确定后再展开。
@dataclass
class FieldValue:
    array: np.ndarray | None = None  # 二维数组（栅格）或 None
    scalar: float | None = None       # 常数
    source: str = ""

    # 数组直接复用；常数按目标网格填充为双精度数组。
    def resolve(self, grid: Grid) -> np.ndarray:
        if self.array is not None:
            return self.array
        return np.full(grid.shape, float(self.scalar), dtype=np.float64)


# 在同一任务内解析字段，并记录参考网格和兼容性诊断。
@dataclass
class RasterReader:
    base_dir: Path
    warnings: list = field(default_factory=list)
    degraded: list = field(default_factory=list)
    grid: Grid | None = None

    # 按任务基目录解析相对输入路径。
    def _path(self, value) -> Path:
        path = Path(str(value))
        if not path.is_absolute():
            path = (self.base_dir / path)
        return path.resolve()

    def read(self, name: str, spec) -> FieldValue:
        """读一个输入字段；栅格的第一个决定参考网格。"""
        if isinstance(spec, bool):
            raise InputError(f"输入 {name} 不能是布尔值")
        if isinstance(spec, (int, float)):
            if not math.isfinite(float(spec)):
                raise InputError(f"输入 {name} 的数值不是有限数")
            return FieldValue(scalar=float(spec), source="value")
        if not isinstance(spec, dict):
            raise InputError(f"输入 {name} 须为 {{file, band}}、{{value}} 或数值")
        unknown = set(spec) - {"file", "band", "value", "scale", "offset", "nodata"}
        if unknown:
            self.warnings.append(f"输入 {name} 有未识别的键 {sorted(unknown)}，已忽略")
        if "value" in spec and spec.get("file") in (None, ""):
            try:
                value = float(spec["value"])
            except (TypeError, ValueError):
                raise InputError(f"输入 {name} 的 value 不是数值") from None
            if not math.isfinite(value):
                raise InputError(f"输入 {name} 的 value 不是有限数")
            return FieldValue(scalar=value, source="value")
        if not spec.get("file"):
            raise InputError(f"输入 {name} 缺少 file 或 value")
        path = self._path(spec["file"])
        if not path.is_file():
            raise InputError(f"输入 {name} 的文件不存在：{path}")
        band = spec.get("band", 1)
        try:
            band = int(band)
        except (TypeError, ValueError):
            raise InputError(f"输入 {name} 的 band 须为整数") from None
        array, grid = self._read_file(name, path, band, spec.get("nodata"))
        scale, offset = spec.get("scale"), spec.get("offset")
        if scale is not None:
            array = array * float(scale)
        if offset is not None:
            array = array + float(offset)
        if self.grid is None:
            self.grid = grid
        elif grid.shape != self.grid.shape:
            raise InputError(f"输入 {name}（{path.name}）的尺寸 {grid.shape} 与参考网格 {self.grid.shape}（{self.grid.source}）不一致；请先重采样到同一网格")
        elif grid.transform and self.grid.transform and not np.allclose(grid.transform, self.grid.transform, rtol=0,
                                                                       atol=1e-7 * max(abs(self.grid.transform[1]), 1e-12)):
            self.warnings.append(f"输入 {name}（{path.name}）的地理变换与参考网格不同，按像元行列对齐处理")
        return FieldValue(array=array, source=f"{path}#{band}")

    # 读取指定波段并返回数组和网格；波段从 1 起算，无效值统一为 NaN。
    def _read_file(self, name, path: Path, band: int, nodata_override):
        if path.suffix.lower() == ".npy":
            array = np.asarray(np.load(path, allow_pickle=False), dtype=np.float64)
            if array.ndim == 3:
                if not 1 <= band <= array.shape[0]:
                    raise InputError(f"输入 {name} 的 band={band} 越界（{path.name} 有 {array.shape[0]} 层）")
                array = array[band - 1]
            if array.ndim != 2:
                raise InputError(f"输入 {name}（{path.name}）须为二维数组")
            if nodata_override is not None:
                array = np.where(array == float(nodata_override), np.nan, array)
            return np.where(np.isfinite(array), array, np.nan), Grid(array.shape[0], array.shape[1], source=str(path))
        gdal = gdal_module()
        if gdal is None:
            raise InputError(f"读取 {path.name} 需要 GDAL，但当前 Python 运行时没有可用的 GDAL；可改用 .npy 输入")
        try:
            dataset = gdal.Open(str(path), gdal.GA_ReadOnly)
        except RuntimeError as exc:
            raise InputError(f"输入 {name} 无法打开：{path}（{exc}）") from None
        if dataset is None:
            raise InputError(f"输入 {name} 无法打开：{path}")
        try:
            if not 1 <= band <= dataset.RasterCount:
                raise InputError(f"输入 {name} 的 band={band} 越界（{path.name} 有 {dataset.RasterCount} 个波段）")
            source = dataset.GetRasterBand(band)
            raw = np.asarray(source.ReadAsArray(), dtype=np.float64)
            valid = np.isfinite(raw)
            try:
                valid &= source.GetMaskBand().ReadAsArray() != 0
            except RuntimeError:
                pass
            nodata = source.GetNoDataValue() if nodata_override is None else float(nodata_override)
            if nodata is not None and not (isinstance(nodata, float) and math.isnan(nodata)):
                valid &= raw != nodata
            scale, offset = source.GetScale(), source.GetOffset()
            if scale not in (None, 1.0) or offset not in (None, 0.0):
                raw = raw * (1.0 if scale is None else scale) + (0.0 if offset is None else offset)
            transform = dataset.GetGeoTransform(can_return_null=True)
            grid = Grid(raw.shape[0], raw.shape[1], tuple(transform) if transform else None, dataset.GetProjection() or "", str(path))
            return np.where(valid, raw, np.nan), grid
        finally:
            dataset = None


def write_geotiff(path: str | Path, bands: list[np.ndarray], names: list[str], grid: Grid, *,
                  dtype: str = "float32", metadata: dict | None = None) -> Path:
    """写 GeoTIFF（先写临时文件再改名）。没有 GDAL 时改写 .npy 并返回实际路径。"""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    stack = [np.asarray(band) for band in bands]
    gdal = gdal_module()
    if gdal is None:
        fallback = destination.with_suffix(".npy")
        np.save(fallback, np.stack(stack).astype(np.float32 if dtype == "float32" else np.uint16))
        return fallback
    gdal_type = {"float32": gdal.GDT_Float32, "uint16": gdal.GDT_UInt16, "float64": gdal.GDT_Float64}[dtype]
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp.tif")
    dataset = gdal.GetDriverByName("GTiff").Create(str(temporary), int(grid.columns), int(grid.rows), len(stack), gdal_type,
                                                   options=["COMPRESS=DEFLATE", "TILED=YES", "BIGTIFF=IF_SAFER"])
    try:
        if grid.transform:
            dataset.SetGeoTransform(list(grid.transform))
        if grid.projection:
            dataset.SetProjection(grid.projection)
        for index, (band, name) in enumerate(zip(stack, names), start=1):
            target = dataset.GetRasterBand(index)
            target.SetDescription(name)
            if dtype.startswith("float"):
                target.SetNoDataValue(float("nan"))
                target.WriteArray(np.asarray(band, dtype=np.float64))
            else:
                target.WriteArray(np.asarray(np.nan_to_num(band, nan=0), dtype=np.uint16))
        if metadata:
            dataset.SetMetadata({str(k): str(v) for k, v in metadata.items()})
        dataset.FlushCache()
    finally:
        dataset = None
    os.replace(temporary, destination)
    return destination


# 仅对有限像元计算描述统计，避免缺测值污染均值和标准差。
def statistics(array: np.ndarray) -> dict:
    values = np.asarray(array, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if not finite.size:
        return {"valid": 0, "total": int(values.size)}
    return {"valid": int(finite.size), "total": int(values.size), "min": float(finite.min()), "max": float(finite.max()),
            "mean": float(finite.mean()), "std": float(finite.std())}


def self_test(directory: str | Path) -> dict:
    """status 接口用：真实写一个 2×2 GeoTIFF 再读回，确认 GDAL、投影数据可用。"""
    gdal = gdal_module()
    if gdal is None:
        return {"ok": False, "error": "GDAL 不可用"}
    try:
        from osgeo import osr
        reference = osr.SpatialReference()
        reference.ImportFromEPSG(4326)
        grid = Grid(2, 2, (100.0, 0.01, 0.0, 40.0, 0.0, -0.01), reference.ExportToWkt(), "self-test")
        path = write_geotiff(Path(directory) / "streamcore-self-test.tif", [np.array([[300.0, 301.0], [np.nan, 303.0]])], ["t"], grid)
        reader = RasterReader(Path(directory))
        value = reader.read("t", {"file": str(path)}).array
        os.remove(path)
        ok = bool(np.isnan(value[1, 0]) and abs(value[0, 1] - 301.0) < 1e-4)
        return {"ok": ok, "gdal": gdal.__version__, "epsg4326": True}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
