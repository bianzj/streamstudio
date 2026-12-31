# -*- coding: utf-8 -*-
"""传感器读取任务的适配层（P4，2026-12-06）。读取器来自 streamsensors（LS4T 各传感器目录、dual_thermal，未改）。

任务 sensors.read：读一景传感器数据（LS4T-DATA 产品，或各传感器的原始/预处理输入），把其中与观测同网格的二维字段
（亮温、观测天顶角、经纬度、云掩膜、可选的 LST 辅助量）写成一个多波段 GeoTIFF；给了辅助文件和分裂窗系数时，
对双热红外通道传感器（MODIS、VIIRS、AHI、ASTER）顺带用 LS4T 分裂窗算 LST。
2026-12-14：顺带 LST 的发射率与 inv.split_window 共用 inversion.split_window_emissivity（TiRT 四组分，缺太阳几何时按常数并
标注降级；不再走 streaminv.lst.retrieve_dual_channel_lst 的 LS4T 旧发射率）；顺带 LST 出错只降级 lst-failed，观测照常输出；
读取器发出的告警（如 MSG 缺逐时次云掩膜时的阈值回退）转为任务的告警 / 降级。

格式 auto：先按 LS4T-DATA 产品读（read_data_product），失败再按原始/预处理输入读（read_native_product），两次都失败才报错。
原始格式读取另需的库：SLSTR 需要 netCDF4，AATSR 需要 pyepr、MSG 需要 satpy。它们只在读到该格式时才导入，不列入任务的必需库
（注册表 sensors.read 的 modules 只有各读取模块在导入时就要的 numpy、h5py）；缺失时读取失败，失败原因里写明缺什么。
"""
from __future__ import annotations

import dataclasses
import importlib
import inspect
import warnings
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


# 按读取器签名选择支持的附加参数，同时收集读取告警。
def _call(function, path, view, cloud_mask=None, static_file=None):
    kwargs = {}
    parameters = inspect.signature(function).parameters
    if view and "view" in parameters:
        kwargs["view"] = view
    if cloud_mask and "cloud_mask_file" in parameters:
        kwargs["cloud_mask_file"] = str(cloud_mask)
    if static_file and "static_file" in parameters:
        kwargs["static_file"] = str(static_file)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        item = function(str(path), **kwargs)
    return item, caught


def _forward_warnings(ctx, caught) -> None:
    """读取器的告警转给任务：带 degrade_code 的告警类（如 MSG 云掩膜阈值回退）记为降级，其余记为告警。"""
    for record in caught:
        code = getattr(record.category, "degrade_code", None)
        if code:
            ctx.degrade(code, str(record.message))
        elif issubclass(record.category, UserWarning):
            ctx.warn(str(record.message))


# 可选的太阳 / 观测几何（度）：先看数据对象的字段，再看 LST 辅助文件里的同名波段
GEOMETRY_NAMES = {
    "sza": ("solar_zenith_deg", "sza"),
    "saa": ("solar_azimuth_deg", "saa"),
    "vaa": ("view_azimuth_deg", "sensor_azimuth_deg", "vaa"),
}


# 读取可选辅助几何量，并广播到观测数组的形状。
def _optional_geometry(ctx, item, shape) -> dict:
    fields = {}
    aux = ctx.result.get("auxiliary")
    if aux:
        try:
            if Path(aux).suffix.lower() in {".tif", ".tiff"}:
                from streamcore.raster import read_raster
                fields, _ = read_raster(aux)
            else:
                with np.load(aux, allow_pickle=False) as bundle:
                    fields = {name: bundle[name] for name in bundle.files if any(name in names for names in GEOMETRY_NAMES.values())}
        except Exception as exc:  # noqa: BLE001  几何是可选项，读不到按缺失处理（随后标注降级）
            ctx.warn(f"读取辅助文件里的太阳/观测几何失败（{type(exc).__name__}: {exc}）")
            fields = {}
    geometry = {}
    for key, names in GEOMETRY_NAMES.items():
        value = next((getattr(item, name) for name in names if getattr(item, name, None) is not None), None)
        if value is None:
            value = next((fields[name] for name in names if name in fields), None)
        geometry[key] = None if value is None else np.broadcast_to(np.asarray(value, dtype=float), tuple(shape)).copy()
    return geometry


def _split_window_lst(ctx, p, item, sensor, shape) -> None:
    """顺带的分裂窗 LST：系数读取、发射率、反演与 inv.split_window 同一实现（E1-9，2026-12-14）。

    发射率走 inversion.split_window_emissivity（TiRT 四组分；缺太阳几何时按常数并写 degraded: emissivity-geometry-default），
    不再调用 streaminv.lst.retrieve_dual_channel_lst（其中的 1 − exp(−G·LAI/cosθ) + 散射项是 LS4T 旧口径，
    与 TiRT 四组分差 0.012–0.022，LST 约差 1 K）。先全部算完再写文件。
    """
    from .inversion import load_split_window_coefficients, split_window_emissivity
    ctx.progress(70, "分裂窗 LST")
    model = load_split_window_coefficients(ctx, p["coefficients"], p["validRangeK"])
    as_grid = lambda value: np.broadcast_to(np.asarray(value, dtype=float), tuple(shape))  # noqa: E731
    vza = as_grid(item.view_zenith_deg)
    e1, e2 = split_window_emissivity(
        ctx, (as_grid(item.soil_emissivity_1), as_grid(item.soil_emissivity_2)),
        (as_grid(item.vegetation_emissivity_1), as_grid(item.vegetation_emissivity_2)),
        as_grid(item.lai), vza, _optional_geometry(ctx, item, shape), tuple(shape))
    cloud = getattr(item, "cloud_mask", None)
    result = model.retrieve(item.bt1_k, item.bt2_k, e1, e2, item.tcwv_cm, vza,
                            cloud_mask=None if cloud is None else np.asarray(cloud, dtype=bool))
    ctx.write("lst.tif", [result.temperature_k], ["land_surface_temperature_k"], f"{sensor} 分裂窗地表温度 K")
    ctx.write("quality.tif", [result.quality_flag], ["quality_flag"], "LS4T 质量位", dtype="uint16")
    ctx.write("emissivity.tif", [e1, e2], ["effective_emissivity_short", "effective_emissivity_long"], "两个波段的有效发射率")
    ctx.record_quality(result.quality_flag, valid=np.isfinite(result.temperature_k))
    ctx.result.update({"lstMethod": "split-window (LS4T generalized, 8 features; emissivity shared with inv.split_window)",
                       "retrievedPixels": int(np.isfinite(result.temperature_k).sum())})


# 保留绝对路径，其他输入相对任务基目录解析。
def _resolve(ctx, value) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else (ctx.base_dir / path).resolve()


# 按传感器选择读取模块，将观测、几何和质量信息登记为任务输出。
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
    cloud_mask = _resolve(ctx, p["cloudMask"]) if p.get("cloudMask") else None
    static_file = _resolve(ctx, p["staticFile"]) if p.get("staticFile") else None
    if static_file is not None and not static_file.exists():
        raise InputError(f"静态几何文件不存在：{static_file}")
    for kind in order:
        function = getattr(module, "read_data_product" if kind == "data" else "read_native_product", None)
        if function is None:
            attempts.append(f"{kind}: {sensor} 没有这种读取器")
            continue
        try:
            native = kind == "native"
            item, caught = _call(function, path, view if native else None, cloud_mask if native else None,
                                 static_file if native else None)
            used = kind
            break
        except Exception as exc:  # noqa: BLE001  读取器可能抛 ValueError/KeyError/ImportError/OSError
            attempts.append(f"{kind}: {type(exc).__name__}: {exc}")
    if item is None:
        raise InputError(f"{sensor} 读取失败（{path.name}）：" + "；".join(attempts))
    _forward_warnings(ctx, caught)
    if cloud_mask is not None:
        if used == "native" and "cloud_mask_file" in inspect.signature(module.read_native_product).parameters:
            ctx.result["cloudMask"] = str(cloud_mask)
        else:
            ctx.warn(f"{sensor} 的{'LS4T-DATA 产品' if used == 'data' else '原始输入读取器'}不接收逐时次云掩膜文件，cloudMask 未使用")
    if used == "native" and len(order) > 1:
        ctx.result["formatAttempts"] = attempts
    if static_file is not None:
        if used == "native" and "static_file" in inspect.signature(module.read_native_product).parameters:
            ctx.result["staticFile"] = str(static_file)
        else:
            ctx.warn(f"{sensor} 的{'LS4T-DATA 产品' if used == 'data' else '原始输入读取器'}不接收静态几何文件，staticFile 未使用")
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
            # E1-8（2026-12-14）：顺带 LST 是可选附加产品，出错只降级，已写出的观测照常完成
            written = len(ctx.products)
            try:
                _split_window_lst(ctx, p, item, sensor, shape)
            except Exception as exc:  # noqa: BLE001  系数文件坏、数组不匹配、数值错误等
                del ctx.products[written:]  # 半途写出的 LST 产品不登记（文件若已落盘也不作为产品）
                for key in ("lstMethod", "retrievedPixels", "coefficientFormat", "emissivitySource", "emissivityHotspot"):
                    ctx.result.pop(key, None)
                ctx.degrade("lst-failed", f"顺带的分裂窗 LST 计算失败（{type(exc).__name__}: {exc}），只输出观测本身")
                ctx.quality = {}
    if not ctx.quality:
        cloud = np.asarray(getattr(item, "cloud_mask", None) if getattr(item, "cloud_mask", None) is not None else np.zeros(shape), dtype=bool)
        if cloud.shape != tuple(shape):
            cloud = np.zeros(shape, dtype=bool)
        flags = np.where(cloud, 2, 0).astype(np.uint16)  # 2 = QualityFlag.CLOUD
        ctx.record_quality(flags, valid=~cloud)
