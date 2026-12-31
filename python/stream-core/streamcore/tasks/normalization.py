# -*- coding: utf-8 -*-
"""归一化类任务的适配层（角度、时间；P4 起还有降尺度、传感器、空间聚合）。算法来自 streamnormal（LS4T，未改）。"""
from __future__ import annotations

import datetime as _dt

import numpy as np

from ..geotiff import InputError


def _input_quality(ctx, shape):
    """读可选的输入质量位，并按 LS4T 规则得到不可用像元。"""
    from streamcore.quality import usable
    from streamnormal._validation import quality_flags
    if not ctx.has("quality"):
        return np.zeros(shape, dtype=np.uint16)
    raw = ctx.array(ctx.field("quality"))
    return quality_flags(np.nan_to_num(raw, nan=0.0)) if np.isfinite(raw).any() else np.zeros(shape, dtype=np.uint16)


# 读取温度和质量层，不可用像元以 NaN 退出后续计算。
def _temperature(ctx):
    from streamcore.quality import QualityFlag, usable
    values = ctx.array(ctx.field("temperature", required=True))
    flags = _input_quality(ctx, values.shape)
    invalid = ~np.isfinite(values) | (values < 150) | (values > 400)
    flags[invalid] |= np.uint16(QualityFlag.INPUT_INVALID)
    return np.where(usable(flags), values, np.nan), flags


# 标记输入有效而结果缺失的像元，并登记成功和失败计数。
def _finish(ctx, values, result, flags, stage):
    from streamcore.quality import QualityFlag
    failed = np.isfinite(values) & ~np.isfinite(result)
    flags[failed] |= np.uint16(QualityFlag.NORMALIZATION_FAILED)
    ctx.progress(92, "写出归一化结果")
    ctx.write("temperature.tif", [result], ["temperature_k"], f"{stage}归一化后的地表温度 K")
    ctx.write("correction.tif", [result - values], ["correction_k"], "归一化订正量 K")
    ctx.write("quality.tif", [flags], ["quality_flag"], "LS4T 质量位", dtype="uint16")
    ctx.record_quality(flags, valid=np.isfinite(result))
    ctx.result.update({"normalizedPixels": int(np.isfinite(result).sum()), "failedPixels": int(failed.sum())})


# 优先沿末轴堆叠栅格；否则将定长参数向量广播到各像元。
def _list_or_param(ctx, input_name, param_name, count):
    if ctx.has(input_name):
        items = ctx.field_list(input_name)
        if len(items) != count:
            raise InputError(f"{input_name} 须给 {count} 个")
        return np.stack([ctx.array(item) for item in items], axis=-1)
    values = ctx.parameters.get(param_name)
    if values:
        if len(values) != count:
            raise InputError(f"{param_name} 须给 {count} 个数")
        return np.broadcast_to(np.asarray(values, float), ctx.grid.shape + (count,)).copy()
    return None


# 将观测温度归一到指定参考观测角与相对方位角。
def angle(ctx):
    from streamnormal.angle import normalize_directional

    p = ctx.parameters
    ctx.progress(5, "读取输入")
    values, flags = _temperature(ctx)
    vza = ctx.array(ctx.field("viewZenith", required=True))
    sza = ctx.array(ctx.field("solarZenith", required=True))
    if ctx.has("relativeAzimuth"):
        raa = ctx.array(ctx.field("relativeAzimuth"))
    elif ctx.has("viewAzimuth") and ctx.has("solarAzimuth"):
        difference = np.abs(ctx.array(ctx.field("viewAzimuth")) - ctx.array(ctx.field("solarAzimuth"))) % 360.0
        raa = np.where(difference > 180.0, 360.0 - difference, difference)
        ctx.result["relativeAzimuthSource"] = "|viewAzimuth - solarAzimuth| folded to [0, 180]"
    else:
        raa = np.zeros(ctx.grid.shape)
        ctx.degrade("relative-azimuth-default", "没有相对方位角（或观测、太阳方位角），按 0° 计算")
    coefficients = _list_or_param(ctx, "coefficients", "coefficientsK", 3)
    if coefficients is None:
        raise InputError("角度归一化需要三核系数：输入 coefficients（3 个）或参数 coefficientsK")
    ctx.progress(30, "角度归一化")
    result = normalize_directional(values, vza, sza, raa, coefficients,
                                   reference_view_zenith_deg=float(p["referenceViewZenith"]),
                                   reference_solar_zenith_deg=float(p["referenceSolarZenith"]),
                                   reference_relative_azimuth_deg=float(p["referenceRelativeAzimuth"]))
    ctx.result["reference"] = {"viewZenith": p["referenceViewZenith"], "solarZenith": p["referenceSolarZenith"],
                               "relativeAzimuth": p["referenceRelativeAzimuth"]}
    _finish(ctx, values, result, flags, "角度")


# 尝试由网格推导经度；无投影信息时明确提示坐标假设。
def _longitude(ctx):
    grid = ctx.grid
    if not grid.transform:
        return None
    geographic = False
    if grid.projection:
        try:
            from osgeo import osr
            reference = osr.SpatialReference()
            reference.ImportFromWkt(grid.projection)
            geographic = bool(reference.IsGeographic())
            if not geographic:
                # 投影坐标：把像元中心变换到经纬度
                target = osr.SpatialReference()
                target.ImportFromEPSG(4326)
                target.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
                reference.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
                transform = osr.CoordinateTransformation(reference, target)
                t = grid.transform
                columns, rows = np.meshgrid(np.arange(grid.columns) + 0.5, np.arange(grid.rows) + 0.5)
                x = t[0] + columns * t[1] + rows * t[2]
                y = t[3] + columns * t[4] + rows * t[5]
                points = transform.TransformPoints(np.column_stack([x.ravel(), y.ravel()]).tolist())
                return np.asarray([pt[0] for pt in points]).reshape(grid.shape)
        except Exception as exc:  # noqa: BLE001
            ctx.warn(f"无法由投影计算经度（{exc}）")
            return None
    t = grid.transform
    columns, rows = np.meshgrid(np.arange(grid.columns) + 0.5, np.arange(grid.rows) + 0.5)
    longitude = t[0] + columns * t[1] + rows * t[2]
    if not geographic:
        if np.nanmax(np.abs(longitude)) > 360:
            return None
        ctx.warn("网格没有投影信息，按地理坐标（经度）解释 x 坐标")
    return longitude


# 根据经度与观测时刻将温度归一至参考地方太阳时。
def time(ctx):
    from streamnormal.time import normalize_local_solar_time

    p = ctx.parameters
    ctx.progress(5, "读取输入")
    values, flags = _temperature(ctx)
    if ctx.has("localSolarTime"):
        hour = ctx.array(ctx.field("localSolarTime"))
    elif p.get("overpassUtc"):
        try:
            moment = _dt.datetime.fromisoformat(str(p["overpassUtc"]).replace("Z", "+00:00"))
        except ValueError:
            raise InputError(f"overpassUtc 不是 ISO 8601 时间：{p['overpassUtc']}") from None
        if moment.tzinfo is not None:
            moment = moment.astimezone(_dt.timezone.utc)
        longitude = _longitude(ctx)
        if longitude is None:
            raise InputError("没有 localSolarTime 输入，且无法由网格得到经度来计算地方太阳时")
        utc_hour = moment.hour + moment.minute / 60 + moment.second / 3600
        hour = (utc_hour + longitude / 15.0) % 24.0
        ctx.degrade("local-solar-time-from-longitude", "地方太阳时由过境 UTC 时间和像元经度近似计算（未计均时差）")
    else:
        raise InputError("时间归一化需要 localSolarTime 输入，或参数 overpassUtc（配合地理坐标网格）")
    amplitude = ctx.array(ctx.field("amplitude")) if ctx.has("amplitude") else (
        np.full(ctx.grid.shape, float(p["amplitudeK"])) if p.get("amplitudeK") is not None else None)
    peak = ctx.array(ctx.field("peakHour")) if ctx.has("peakHour") else (
        np.full(ctx.grid.shape, float(p["peakHour"])) if p.get("peakHour") is not None else None)
    if amplitude is None or peak is None:
        raise InputError("时间归一化需要日变化振幅（amplitude 输入或 amplitudeK 参数）和峰值时刻（peakHour 输入或参数）")
    ctx.progress(30, "时间归一化")
    result = normalize_local_solar_time(values, hour, amplitude, peak, reference_hour=float(p["referenceHour"]))
    ctx.result["referenceHour"] = p["referenceHour"]
    _finish(ctx, values, result, flags, "时间")


# ---------------------------------------------------------------------------
# 降尺度（P4，2026-12-06）：粗分辨率温度 + 细分辨率辅助变量 → 细分辨率温度，保持粗像元温度均值闭合
# ---------------------------------------------------------------------------
# 由仿射变换求栅格原点及对角点坐标；未定义空间变换时返回 None。
def _extent(grid):
    t = grid.transform
    if not t:
        return None
    return (t[0], t[3], t[0] + grid.columns * t[1] + grid.rows * t[2], t[3] + grid.columns * t[4] + grid.rows * t[5])


def downscale(ctx):
    """LS4T streamnormal.downscale（线性多变量回归或 TsHARP）。

    参考网格是粗网格（coarseTemperature），辅助变量在细网格上（各自一个读取器，细网格须是粗网格的整数倍细分）。
    训练失败（有效粗像元不足、辅助变量无空间变化）时退回“细像元直接取所在粗像元温度”，写进 degraded，不中止。
    """
    from streamcore.geotiff import RasterReader
    from streamcore.quality import QualityFlag
    from streamnormal._validation import quality_flags
    from streamnormal.downscale import downscale_temperature

    p = ctx.parameters
    ctx.progress(5, "读取粗分辨率温度")
    coarse = ctx.array(ctx.field("coarseTemperature", required=True))
    coarse_grid = ctx.grid
    coarse_q = quality_flags(np.nan_to_num(ctx.array(ctx.field("coarseQuality")), nan=0.0)) if ctx.has("coarseQuality") else 0
    ctx.progress(10, "读取细分辨率辅助变量")
    fine = RasterReader(ctx.base_dir)
    items = ctx.inputs.get("predictors")
    items = items if isinstance(items, list) else [items]
    predictors = []
    for index, item in enumerate(items):
        value = fine.read(f"predictors[{index}]", item)
        if value.array is None:
            raise InputError(f"predictors[{index}] 须为细网格上的栅格（常数没有空间变化，不能作降尺度的辅助变量）")
        predictors.append(value.array)
    fine_grid = fine.grid
    fine_q = 0
    if ctx.has("fineQuality"):
        raw = fine.read("fineQuality", ctx.inputs["fineQuality"])
        fine_q = quality_flags(np.nan_to_num(raw.resolve(fine_grid), nan=0.0))
    for text in fine.warnings:
        ctx.warn(text)
    rows, cols = coarse_grid.shape
    height, width = fine_grid.shape
    if height % rows or width % cols or (height, width) == (rows, cols) or height < rows or width < cols:
        raise InputError(f"细网格 {fine_grid.shape} 须是粗网格 {coarse_grid.shape} 的整数倍细分（请先把辅助变量重采样到嵌套网格）")
    a, b = _extent(coarse_grid), _extent(fine_grid)
    if a and b and not np.allclose(a, b, atol=1e-6 * max(abs(coarse_grid.transform[1]), 1e-9) * max(rows, cols)):
        ctx.warn(f"粗、细网格的范围不同（粗 {np.round(a, 6).tolist()}，细 {np.round(b, 6).tolist()}），按像元行列嵌套处理")
    stack = np.stack(predictors, axis=-1)
    method = p["method"]
    if method == "tsharp" and stack.shape[-1] != 1:
        raise InputError("TsHARP 只用一个 NDVI 辅助变量（predictors 只给一个）")
    ctx.progress(30, f"降尺度（{method}）")
    ry, rx = height // rows, width // cols
    try:
        result = downscale_temperature(coarse, stack, coarse_quality_flag=coarse_q, fine_quality_flag=fine_q,
                                       minimum_coverage=float(p["minimumCoverage"]), method=method)
        output, flags = result.temperature_k, result.quality_flag
        residual, coverage = result.coarse_residual_k, result.coarse_coverage
        ctx.result.update({"method": result.method, "coefficients": result.coefficients.tolist(),
                           "trainingRmseK": result.training_rmse_k, "trainingCount": result.training_count})
    except ValueError as exc:
        if not p["fallbackNearest"]:
            raise InputError(f"降尺度训练失败：{exc}") from None
        ctx.degrade("downscale-fallback-nearest", f"降尺度训练失败（{exc}），细像元直接取所在粗像元的温度（没有锐化）")
        output = np.repeat(np.repeat(coarse, ry, axis=0), rx, axis=1)
        flags = np.zeros(output.shape, dtype=np.uint16)
        flags[~np.isfinite(output)] |= np.uint16(QualityFlag.INPUT_INVALID)
        flags[np.isfinite(output)] |= np.uint16(QualityFlag.LOW_SUPPORT)
        residual = np.full(coarse.shape, np.nan)
        coverage = np.full(coarse.shape, np.nan)
        ctx.result.update({"method": "nearest (fallback)", "trainingError": str(exc)})
    ctx.progress(90, "写出降尺度结果")
    ctx.write("temperature.tif", [output], ["downscaled_temperature_k"], "降尺度后的地表温度 K（细网格）", grid=fine_grid)
    ctx.write("quality.tif", [flags], ["quality_flag"], "LS4T 质量位（细网格）", dtype="uint16", grid=fine_grid)
    ctx.write("coarse_diagnostics.tif", [residual, coverage], ["coarse_residual_k", "coarse_coverage"], "粗网格的回归残差与细像元覆盖率")
    ctx.record_quality(flags, valid=np.isfinite(output))
    ctx.result.update({"fineGrid": fine_grid.describe(), "factor": [ry, rx], "downscaledPixels": int(np.isfinite(output).sum())})
