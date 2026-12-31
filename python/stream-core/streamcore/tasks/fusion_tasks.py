# -*- coding: utf-8 -*-
"""融合与合成类任务的适配层（P4，2026-12-06）。算法来自 streamfusion（LS4T normalization/fusion.py、composite/，未改）。

- fusion.multisensor：多传感器 L3N 融合（fuse_l3n：逆方差加权、新息检验剔除离群传感器）；
- fusion.temporal：时间合成（temporal_composite：逐像元逆方差加权平均）；
- fusion.monthly：LST 与 LSCT2 配对的月合成（monthly_paired 的同一算术，用 GDAL 读写，随包运行时不需要 rasterio）。

健壮性：多时相 / 多传感器输入里个别文件坏掉（不存在、打不开、网格不一致）时跳过并写进 degraded，剩下的照常算；
不确定度缺失时用参数里的常数；有效输入少于要求时降低门槛并标注。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..geotiff import InputError


def _stacks(ctx, *, label: str):
    """读 temperature / uncertainty / quality 三个列表；坏掉的元素跳过并记录。返回 (温度, 不确定度, 质量位, 名字, 跳过)。"""
    from streamnormal._validation import quality_flags

    p = ctx.parameters
    temperatures = ctx.inputs.get("temperature")
    temperatures = temperatures if isinstance(temperatures, list) else [temperatures]
    uncertainties = ctx.inputs.get("uncertainty") or []
    qualities = ctx.inputs.get("quality") or []
    if uncertainties and len(uncertainties) != len(temperatures):
        raise InputError(f"uncertainty 须与 temperature 等长（{len(temperatures)} 个）")
    if qualities and len(qualities) != len(temperatures):
        raise InputError(f"quality 须与 temperature 等长（{len(temperatures)} 个）")
    names = list(p.get("names") or [])
    if names and len(names) != len(temperatures):
        raise InputError(f"names 须与 temperature 等长（{len(temperatures)} 个）")
    names = names or [f"{label}{i + 1}" for i in range(len(temperatures))]
    default_sigma = float(p["defaultUncertaintyK"])
    kept_t, kept_u, kept_q, kept_names, skipped = [], [], [], [], []
    for i, item in enumerate(temperatures):
        try:
            t = ctx.reader.read(f"temperature[{i}]", item)
            u = ctx.reader.read(f"uncertainty[{i}]", uncertainties[i]) if uncertainties else None
            q = ctx.reader.read(f"quality[{i}]", qualities[i]) if qualities else None
        except (InputError, ValueError, OSError, RuntimeError) as exc:
            skipped.append({"index": i, "name": names[i], "reason": str(exc)})
            ctx.warn(f"跳过第 {i + 1} 个输入（{names[i]}）：{exc}")
            continue
        kept_t.append(t)
        kept_u.append(u)
        kept_q.append(q)
        kept_names.append(names[i])
    if not kept_t:
        raise InputError("所有温度输入都不可用：" + "；".join(s["reason"] for s in skipped))
    if ctx.grid is None:
        raise InputError("至少需要一个温度栅格来确定网格")
    if skipped:
        ctx.degrade("inputs-skipped", f"{len(skipped)} 个输入不可用，已跳过（{', '.join(s['name'] for s in skipped)}），用其余 {len(kept_t)} 个计算")
    if not uncertainties:
        ctx.degrade("uncertainty-default", f"没有不确定度输入，各输入按 {default_sigma} K 等权处理")
    shape = ctx.grid.shape
    t_stack = np.stack([ctx.array(v) for v in kept_t])
    u_stack = np.stack([ctx.array(v) if v is not None else np.full(shape, default_sigma) for v in kept_u])
    bad_sigma = ~np.isfinite(u_stack) | (u_stack <= 0)
    if (bad_sigma & np.isfinite(t_stack)).any():
        ctx.warn(f"{int((bad_sigma & np.isfinite(t_stack)).sum())} 个像元的不确定度缺失或非正，改用 {default_sigma} K")
        u_stack = np.where(bad_sigma, default_sigma, u_stack)
    q_stack = np.stack([quality_flags(np.nan_to_num(ctx.array(v), nan=0.0)) if v is not None else np.zeros(shape, np.uint16) for v in kept_q])
    # 温度无效（NaN、超出 150–400 K）的像元按 LS4T 的约定置 INPUT_INVALID，不参与加权
    from streamcore.quality import QualityFlag
    invalid = ~np.isfinite(t_stack) | (t_stack < 150) | (t_stack > 400)
    q_stack[invalid] |= np.uint16(QualityFlag.INPUT_INVALID)
    t_stack = np.where(invalid, np.nan, t_stack)
    ctx.result.update({"inputs": kept_names, "skipped": skipped})
    return t_stack, u_stack, q_stack, kept_names


# 合并同一归一化配置下的多传感器温度，记录被拒绝和成功融合的像元。
def multisensor(ctx):
    from streamfusion.fusion import NormalizedField, fuse_l3n
    from streamnormal.profile import NormalizationProfile

    p = ctx.parameters
    ctx.progress(5, "读取各传感器的归一化温度")
    t, u, q, names = _stacks(ctx, label="sensor")
    if len({n.upper() for n in names}) != len(names):
        raise InputError(f"每个传感器只能给一景（names 有重复：{names}）")
    minimum = int(p["minimumSensors"])
    if minimum > len(names):
        ctx.degrade("minimum-sensors-reduced", f"可用传感器只有 {len(names)} 个，最少传感器数由 {minimum} 降为 {len(names)}")
        minimum = len(names)
    # 输入由调用者保证已归一化到同一参考（同一网格、同一参考几何与时刻）；这里用同一个 profile 表达这一约定
    profile = NormalizationProfile(str(p["profileName"]), "1", f"{ctx.grid.rows}x{ctx.grid.columns}", str(p["temporalInterval"]))
    fields = [NormalizedField(name, t[i], u[i], q[i], profile) for i, name in enumerate(names)]
    ctx.progress(40, "多传感器融合")
    result = fuse_l3n(fields, innovation_threshold_sigma=float(p["innovationThresholdSigma"]), minimum_sensors=minimum)
    ctx.progress(90, "写出融合结果")
    ctx.write("temperature.tif", [result.temperature_k], ["fused_temperature_k"], "多传感器融合温度 K")
    ctx.write("uncertainty.tif", [result.uncertainty_k], ["fused_uncertainty_k"], "融合温度 1σ K")
    ctx.write("contributing.tif", [result.contributing_sensors.astype(float)], ["contributing_sensors"], "参与融合的传感器数", stats=True)
    ctx.write("quality.tif", [result.quality_flag], ["quality_flag"], "LS4T 质量位（FUSION_REJECTED：有传感器被新息检验剔除）", dtype="uint16")
    ctx.record_quality(result.quality_flag, valid=np.isfinite(result.temperature_k))
    from streamcore.quality import QualityFlag
    ctx.result.update({"method": "inverse-variance weighting with innovation test (LS4T fuse_l3n)", "sensors": names,
                       "minimumSensors": minimum, "profileId": profile.profile_id,
                       "rejectedPixels": int(np.count_nonzero(result.quality_flag & np.uint16(QualityFlag.FUSION_REJECTED))),
                       "fusedPixels": int(np.isfinite(result.temperature_k).sum())})


# 按时间堆叠温度、质量和不确定度，执行合成并报告有效像元数。
def temporal(ctx):
    from streamfusion.composite.temporal import temporal_composite

    p = ctx.parameters
    ctx.progress(5, "读取各时相温度")
    t, u, q, names = _stacks(ctx, label="t")
    minimum = int(p["minimumObservations"])
    if minimum > len(names):
        ctx.degrade("minimum-observations-reduced", f"可用时相只有 {len(names)} 个，最少观测数由 {minimum} 降为 {len(names)}")
        minimum = len(names)
    ctx.progress(40, "时间合成")
    result = temporal_composite(t, u, q, minimum_observations=minimum)
    ctx.progress(90, "写出合成结果")
    ctx.write("temperature.tif", [result.temperature_k], ["composite_temperature_k"], "时间合成温度 K")
    ctx.write("uncertainty.tif", [result.uncertainty_k], ["composite_uncertainty_k"], "合成温度 1σ K")
    ctx.write("count.tif", [result.observation_count.astype(float)], ["observation_count"], "参与合成的时相数")
    ctx.write("quality.tif", [result.quality_flag], ["quality_flag"], "LS4T 质量位", dtype="uint16")
    ctx.record_quality(result.quality_flag, valid=np.isfinite(result.temperature_k))
    ctx.result.update({"method": "inverse-variance weighted mean (LS4T temporal_composite)", "times": names,
                       "minimumObservations": minimum, "compositePixels": int(np.isfinite(result.temperature_k).sum())})


def _read_raw(path: Path):
    """读整景所有波段的原始数值（不按 nodata 掩膜，与 rasterio 的 src.read() 相同），返回 (数组[波段, 行, 列], Grid)。"""
    from ..geotiff import Grid, gdal_module
    gdal = gdal_module()
    if gdal is None:
        raise InputError("月合成需要 GDAL 读取每日 GeoTIFF")
    try:
        dataset = gdal.Open(str(path))
    except RuntimeError as exc:
        raise InputError(f"无法打开 {path}（{exc}）") from None
    if dataset is None:
        raise InputError(f"无法打开 {path}")
    try:
        array = np.asarray(dataset.ReadAsArray())
        if array.ndim == 2:
            array = array[None]
        transform = dataset.GetGeoTransform(can_return_null=True)
        grid = Grid(dataset.RasterYSize, dataset.RasterXSize, tuple(transform) if transform else None, dataset.GetProjection() or "", str(path))
        return array, grid
    finally:
        dataset = None


def monthly(ctx):
    """LS4T monthly_paired 的同一算术：只在 LST 与 LSCT2 两组分同时有效的日子里求月平均。

    LS4T 原函数用 rasterio 读写（随包运行时不带 rasterio），这里用 GDAL 读同样的每日文件；个别日文件坏掉时跳过并标注。
    文件配对用 LS4T 的 collect_month（<daily>/lst/<年>/<YYYYMMDD>_lst_nadir_<view>_<tag>_0p01.tif 与
    <daily>/lsct/<年>/<YYYYMMDD>_lsct2_obliq_<view>_<tag>_0p01.tif）。
    """
    from streamfusion.composite.monthly_paired import LST_BAND_NAMES, collect_month

    p = ctx.parameters
    root = Path(str(p["dailyRoot"]))
    if not root.is_absolute():
        root = (ctx.base_dir / root).resolve()
    year, month, tag, view = int(p["year"]), int(p["month"]), str(p["tag"]), str(p["view"])
    ctx.progress(3, "查找配对的每日文件")
    try:
        pairs = collect_month(root, tag, year, month, view)
    except FileNotFoundError as exc:
        raise InputError(str(exc)) from None
    if not pairs:
        raise InputError(f"{year}-{month:02d} {view}：{root} 下没有成对的 LST / LSCT2 日文件（tag={tag}）")
    lst_sum = ts_sum = tv_sum = count = None
    used, skipped = [], []
    grid = None
    for index, pair in enumerate(pairs):
        try:
            lst_raw, lst_grid = _read_raw(pair["lst"])
            lsct, lsct_grid = _read_raw(pair["lsct"])
            if lsct.shape[0] < 2:
                raise InputError(f"{pair['lsct'].name} 须至少有 2 个波段（土壤、植被组分温度）")
            if lst_grid.shape != lsct_grid.shape or (grid is not None and lst_grid.shape != grid.shape):
                raise InputError(f"{pair['stamp']} 的 LST 与 LSCT2 网格不一致 {lst_grid.shape} / {lsct_grid.shape}")
        except (InputError, ValueError, OSError, RuntimeError) as exc:
            skipped.append({"stamp": pair["stamp"], "reason": str(exc)})
            ctx.warn(f"跳过 {pair['stamp']}：{exc}")
            continue
        grid = grid or lst_grid
        lst_raw = lst_raw[0]
        lst_valid = (lst_raw > 0) & (lst_raw < 65535)
        lsct_valid = (lsct[0] > 0) & np.isfinite(lsct[0]) & (lsct[1] > 0) & np.isfinite(lsct[1])
        both = lst_valid & lsct_valid
        ctx.progress(5 + 80 * (index + 1) / len(pairs), f"月合成：{index + 1}/{len(pairs)} 天")
        if not both.any():
            continue
        lst_k = np.where(both, lst_raw.astype("float32") / 100.0, 0.0)
        ts_k = np.where(both, lsct[0], 0.0)
        tv_k = np.where(both, lsct[1], 0.0)
        lst_sum = lst_k if lst_sum is None else lst_sum + lst_k
        ts_sum = ts_k if ts_sum is None else ts_sum + ts_k
        tv_sum = tv_k if tv_sum is None else tv_sum + tv_k
        count = both.astype("int16") if count is None else count + both.astype("int16")
        used.append(f"{pair['stamp']}_{pair['view']}")
    if skipped:
        ctx.degrade("days-skipped", f"{len(skipped)} 天的文件不可用，已跳过（{', '.join(s['stamp'] for s in skipped)}）")
    if count is None:
        raise InputError(f"{year}-{month:02d} {view}：没有 LST 与 LSCT2 同时有效的像元")
    ctx.reader.grid = grid
    divisor = np.maximum(count, 1)
    valid = count > 0
    bands = [np.where(valid, lst_sum / divisor, np.nan), np.where(valid, ts_sum / divisor, np.nan),
             np.where(valid, tv_sum / divisor, np.nan), count.astype("float32")]
    ctx.progress(90, "写出月合成")
    stem = f"{year}{month:02d}_monthly_paired_{tag}_{view}_0p01"
    ctx.write(f"{stem}.tif", bands, list(LST_BAND_NAMES), "LST / Ts / Tv 月平均（配对）与配对天数")
    ctx.record_quality(np.where(valid, 0, 256).astype(np.uint16), valid=valid)
    ctx.result.update({
        "method": "LS4T monthly_paired arithmetic (GDAL port)", "region_tag": tag, "year": year, "month": month, "view": view,
        "paired_acquisitions": len(used), "valid_pixels": int(valid.sum()),
        "observations_per_pixel_mean": float(count[valid].mean()) if valid.any() else 0.0,
        "mean_lst_k": float(bands[0][valid].mean()) if valid.any() else None,
        "mean_ts_k": float(bands[1][valid].mean()) if valid.any() else None,
        "mean_tv_k": float(bands[2][valid].mean()) if valid.any() else None,
        "acquisitions": used, "skipped": skipped})
