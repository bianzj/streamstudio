# -*- coding: utf-8 -*-
"""应用类任务的适配层（TVDI）。算法来自 streamapps（LS4T，未改）；干湿边拟合是 StreamStudio 补充。"""
from __future__ import annotations

import numpy as np


def estimate_edges(temperature, vegetation, bins=20, minimum_per_bin=10):
    """按植被指数分箱取每箱最高、最低温度，线性拟合干边与湿边。返回 ((a, b), (a, b), 诊断) 或 None。"""
    valid = np.isfinite(temperature) & np.isfinite(vegetation)
    if valid.sum() < bins * minimum_per_bin // 2:
        return None
    t, v = temperature[valid], vegetation[valid]
    low, high = np.percentile(v, [1, 99])
    if not high > low:
        return None
    edges = np.linspace(low, high, bins + 1)
    centres, dry, wet = [], [], []
    for i in range(bins):
        inside = (v >= edges[i]) & (v <= edges[i + 1])
        if inside.sum() >= minimum_per_bin:
            sample = t[inside]
            centres.append((edges[i] + edges[i + 1]) / 2)
            dry.append(np.percentile(sample, 99))
            wet.append(np.percentile(sample, 1))
    if len(centres) < 3:
        return None
    dry_fit = np.polyfit(centres, dry, 1)
    wet_fit = np.polyfit(centres, wet, 1)
    return (float(dry_fit[1]), float(dry_fit[0])), (float(wet_fit[1]), float(wet_fit[0])), {"usedBins": len(centres), "vegetationRange": [float(low), float(high)]}


# 读取温度与植被指数，结合干湿边计算 TVDI 并登记有效像元。
def tvdi(ctx):
    from streamapps.tvdi import DRY_EDGE_COEFFICIENTS, WET_EDGE_COEFFICIENTS, tvdi as compute_tvdi
    from streamcore.quality import QualityFlag, usable
    from streamnormal._validation import quality_flags

    p = ctx.parameters
    ctx.progress(5, "读取输入")
    temperature = ctx.array(ctx.field("temperature", required=True))
    vegetation = ctx.array(ctx.field("vegetationIndex", required=True))
    flags = np.zeros(ctx.grid.shape, dtype=np.uint16)
    if ctx.has("quality"):
        flags = quality_flags(np.nan_to_num(ctx.array(ctx.field("quality")), nan=0.0))
    invalid = ~np.isfinite(temperature) | ~np.isfinite(vegetation) | (temperature < 150) | (temperature > 400)
    flags[invalid] |= np.uint16(QualityFlag.INPUT_INVALID)
    temperature = np.where(usable(flags), temperature, np.nan)
    dry, wet = p.get("dryEdge"), p.get("wetEdge")
    if dry and wet:
        dry, wet = tuple(dry[:2]), tuple(wet[:2])
        ctx.result["edgeSource"] = "supplied"
    else:
        ctx.progress(30, "拟合干湿边")
        estimate = estimate_edges(temperature, vegetation, int(p["bins"]), int(p["minimumPerBin"]))
        if estimate is None or not estimate[0][0] > estimate[1][0] - 1e-9:
            dry, wet = DRY_EDGE_COEFFICIENTS, WET_EDGE_COEFFICIENTS
            ctx.degrade("tvdi-default-edges", f"有效像元不足以拟合干湿边，改用 LS4T 缺省干边 {dry}、湿边 {wet}")
            ctx.result["edgeSource"] = "LS4T default"
        else:
            dry, wet, diagnostics = estimate
            ctx.result.update({"edgeSource": "estimated from VI bins (1st/99th percentile per bin)", "edgeFit": diagnostics})
    ctx.progress(60, "计算 TVDI")
    result = compute_tvdi(temperature, vegetation, dry, wet)
    failed = np.isfinite(temperature) & ~np.isfinite(result)
    flags[failed] |= np.uint16(QualityFlag.RETRIEVAL_FAILED)
    ctx.result.update({"dryEdge": list(dry), "wetEdge": list(wet), "validPixels": int(np.isfinite(result).sum())})
    ctx.progress(90, "写出 TVDI")
    ctx.write("tvdi.tif", [result], ["tvdi"], "温度植被干旱指数（0 湿 – 1 干）")
    ctx.write("quality.tif", [flags], ["quality_flag"], "LS4T 质量位", dtype="uint16")
    ctx.record_quality(flags, valid=np.isfinite(result))
