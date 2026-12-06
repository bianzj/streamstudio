# -*- coding: utf-8 -*-
"""传感器读取任务的适配层（P4，2026-12-06）。读取器来自 streamsensors（LS4T 各传感器目录、dual_thermal，未改）。

任务 sensors.read：读一景传感器数据（LS4T-DATA 产品，或各传感器的原始/预处理输入），把其中与观测同网格的二维字段
（亮温、观测天顶角、经纬度、云掩膜、可选的 LST 辅助量）写成一个多波段 GeoTIFF；给了辅助文件和分裂窗系数时，
对双热红外通道传感器（MODIS、VIIRS、AHI、ASTER）顺带用 LS4T 分裂窗算 LST。

格式 auto：先按 LS4T-DATA 产品读（read_data_product），失败再按原始/预处理输入读（read_native_product），两次都失败才报错。
原始格式读取另需的库：SLSTR 需要 netCDF4，AATSR 需要 pyepr、MSG 需要 satpy。它们只在读到该格式时才导入，不列入任务的必需库
（注册表 sensors.read 的 modules 只有各读取模块在导入时就要的 numpy、h5py）；缺失时读取失败，失败原因里写明缺什么。
"""
from __future__ import annotations

import dataclasses
import importlib
import inspect
from pathlib import Path

import numpy as np

from ..geotiff import Grid, InputError

SENSOR_MODULES = {
    "MODIS": "streamsensors.modis.modis_data",
    "VIIRS": "streamsensors.viirs.viirs_data",
    "AHI": "streamsensors.ahi.ahi_data",
    "ASTER": "streamsensors.aster.aster_data",
    "SLSTR": "streamsensors.slstr.slstr_data",
    "AATSR": "streamsensors.aatsr.aatsr_data",
    "MSG": "streamsensors.msg.msg_data",
}
DUAL_THERMAL = ("MODIS", "VIIRS", "AHI", "ASTER")


def _call(function, path, view):
    kwargs = {}
    if view and "view" in inspect.signature(function).parameters:
        kwargs["view"] = view
    return function(str(path), **kwargs)


def _resolve(ctx, value) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else (ctx.base_dir / path).resolve()


def read(ctx):
    p = ctx.parameters
    sensor = str(p["sensor"]).upper()
    module = importlib.import_module(SENSOR_MODULES[sensor])
    path = _resolve(ctx, p["file"])
    if not path.exists():
        raise InputError(f"传感器数据不存在：{path}")
    view = p.get("view")
    ctx.progress(5, f"读取 {sensor} 数据")
    attempts = []
    item, used = None, None
    order = {"auto": ("data", "native"), "data": ("data",), "native": ("native",)}[p["format"]]
    for kind in order:
        function = getattr(module, "read_data_product" if kind == "data" else "read_native_product", None)
        if function is None:
            attempts.append(f"{kind}: {sensor} 没有这种读取器")
            continue
        try:
            item = _call(function, path, view if kind == "native" else None)
            used = kind
            break
        except Exception as exc:  # noqa: BLE001  读取器可能抛 ValueError/KeyError/ImportError/OSError
            attempts.append(f"{kind}: {type(exc).__name__}: {exc}")
    if item is None:
        raise InputError(f"{sensor} 读取失败（{path.name}）：" + "；".join(attempts))
    if used == "native" and len(order) > 1:
        ctx.result["formatAttempts"] = attempts
    ctx.result.update({"sensor": sensor, "file": str(path), "format": used, "reader": f"{module.__name__}.{'read_data_product' if used == 'data' else 'read_native_product'}"})

    if p.get("auxiliary"):
        aux = _resolve(ctx, p["auxiliary"])
        try:
            item = module.add_lst_auxiliary(item, str(aux))
            ctx.result["auxiliary"] = str(aux)
        except Exception as exc:  # noqa: BLE001
            ctx.degrade("auxiliary-failed", f"LST 辅助文件 {aux.name} 不能用（{type(exc).__name__}: {exc}），只输出观测本身")

    ctx.progress(40, "整理字段")
    shape = np.asarray(item.bt1_k).shape if hasattr(item, "bt1_k") else None
    fields = dataclasses.fields(item)
    arrays, names, other = [], [], {}
    for f in fields:
        value = getattr(item, f.name)
        if isinstance(value, np.ndarray) and value.ndim == 2 and value.dtype.kind in "biuf":
            shape = shape or value.shape
            if value.shape == shape:
                arrays.append(np.asarray(value, dtype=np.float64))
                names.append(f.name)
                continue
            other[f.name] = f"array {value.shape}"
        elif isinstance(value, (str, int, float, bool)) or value is None:
            other[f.name] = value
        elif isinstance(value, np.ndarray):
            other[f.name] = f"array {value.shape}"
    if not arrays:
        raise InputError(f"{sensor} 数据里没有二维观测字段")
    ctx.reader.grid = Grid(shape[0], shape[1], None, "", str(path))
    ctx.progress(60, "写出观测")
    ctx.write("observation.tif", arrays, names, f"{sensor} 观测字段（{used} 读取）；网格为传感器原始行列，经纬度见 latitude/longitude 波段")
    ctx.result.update({"bands": names, "attributes": other, "shape": list(shape)})

    if p.get("coefficients"):
        if sensor not in DUAL_THERMAL:
            ctx.warn(f"{sensor} 的 LST 反演走各自的产品流程（streamsensors.{sensor.lower()}），sensors.read 只对双通道传感器顺带算 LST")
        elif not getattr(item, "has_lst_auxiliary", False):
            ctx.degrade("lst-skipped-no-auxiliary", "给了分裂窗系数但没有可用的 LST 辅助量（发射率、LAI、水汽），没有计算 LST")
        else:
            from streaminv.lst import DualChannelObservation, retrieve_dual_channel_lst
            from .inversion import load_split_window_coefficients
            ctx.progress(70, "分裂窗 LST")
            model = load_split_window_coefficients(ctx, p["coefficients"], p["validRangeK"])
            observation = DualChannelObservation(item.bt1_k, item.bt2_k, item.soil_emissivity_1, item.soil_emissivity_2,
                                                 item.vegetation_emissivity_1, item.vegetation_emissivity_2, item.lai, item.tcwv_cm,
                                                 item.view_zenith_deg, item.cloud_mask)
            result = retrieve_dual_channel_lst(observation, model)
            ctx.write("lst.tif", [result.temperature_k], ["land_surface_temperature_k"], f"{sensor} 分裂窗地表温度 K")
            ctx.write("quality.tif", [result.quality_flag], ["quality_flag"], "LS4T 质量位", dtype="uint16")
            ctx.record_quality(result.quality_flag, valid=np.isfinite(result.temperature_k))
            ctx.result.update({"lstMethod": "LS4T retrieve_dual_channel_lst", "retrievedPixels": int(np.isfinite(result.temperature_k).sum())})
    if not ctx.quality:
        cloud = np.asarray(getattr(item, "cloud_mask", None) if getattr(item, "cloud_mask", None) is not None else np.zeros(shape), dtype=bool)
        if cloud.shape != tuple(shape):
            cloud = np.zeros(shape, dtype=bool)
        flags = np.where(cloud, 2, 0).astype(np.uint16)  # 2 = QualityFlag.CLOUD
        ctx.record_quality(flags, valid=~cloud)
