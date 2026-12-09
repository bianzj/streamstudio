# -*- coding: utf-8 -*-
"""分裂窗任务的适配层：读输入 → 调 LS4T 算法（streaminv.lst，算法代码未改）→ 写产品与摘要。

组分温度任务（inv.lsct2、inv.lsct3）在 component_tasks.py。

健壮性约定（用户的“工业级”定义：中间出错也要有结果）：
- 可选输入缺失时用参数里的常数并写进 degraded；
- 按行块计算，某块出错时逐行重试，单行仍失败只置 RETRIEVAL_FAILED，其余照常输出；
- LS4T 自身的已知缺陷：2026-12-06 起在同步时修正（tools/sync-ls4t-map.json 的 intentionalFixes），见 docs/python-tasks.md。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..geotiff import InputError

# 旧版 SLSTR 系数表的节点（与 streamsensors.slstr.slstr_lst 和引擎 inversion.cpp 一致）
SLSTR_VIEW_ZENITH_NODES_DEG = [0, 3, 14.9, 38.6, 44.5, 51.2, 58, 65, 70, 75, 80]
SLSTR_WATER_VAPOUR_EDGES_CM = [0, 1.25, 2.25, 3.25, 4.25, 5.25, 100]


def load_split_window_coefficients(ctx, value, valid_range):
    from streaminv.calibration import legacy_split_window_model, load_split_window_model
    from streaminv.lst import SplitWindowModel

    path = Path(str(value))
    if not path.is_absolute():
        path = (ctx.base_dir / path).resolve()
    if not path.is_file():
        raise InputError(f"分裂窗系数文件不存在：{path}")
    if path.suffix.lower() == ".npz":
        model = load_split_window_model(path)
        ctx.result["coefficientFormat"] = "ls4t-npz"
        return model
    text = path.read_text(encoding="utf-8-sig", errors="replace").lstrip()
    if text.startswith("{"):
        document = json.loads(text)
        try:
            model = SplitWindowModel(np.asarray(document["viewZenithNodesDeg"], float), np.asarray(document["waterVapourEdgesCm"], float),
                                     np.asarray(document["coefficients"], float), tuple(valid_range))
        except KeyError as exc:
            raise InputError(f"分裂窗系数 JSON 缺少 {exc}；须有 viewZenithNodesDeg、waterVapourEdgesCm、coefficients") from None
        ctx.result["coefficientFormat"] = "engine-json"
        return model
    table = np.loadtxt(path, comments="#")
    model = legacy_split_window_model(table, np.asarray(SLSTR_VIEW_ZENITH_NODES_DEG, float), np.asarray(SLSTR_WATER_VAPOUR_EDGES_CM, float),
                                      coefficient_columns=slice(2, 10), valid_temperature_range_k=tuple(valid_range))
    ctx.result["coefficientFormat"] = "legacy-slstr-table"
    return model


def split_window(ctx):
    from streamcore.quality import QualityFlag
    from streaminv.lst import effective_emissivity, vegetation_fraction_from_lai

    p = ctx.parameters
    ctx.progress(2, "读取分裂窗系数")
    model = load_split_window_coefficients(ctx, p["coefficients"], p["validRangeK"])
    ctx.progress(5, "读取输入栅格")
    bt1 = ctx.array(ctx.field("btShort", required=True))
    bt2 = ctx.array(ctx.field("btLong", required=True))
    if ctx.has("waterVapour"):
        water = ctx.array(ctx.field("waterVapour"))
    else:
        water = np.full(ctx.grid.shape, float(p["defaultWaterVapourCm"]))
        ctx.degrade("water-vapour-default", f"没有水汽输入，全图按 {p['defaultWaterVapourCm']} cm 计算")
    if ctx.has("vza"):
        vza = ctx.array(ctx.field("vza"))
    else:
        vza = np.zeros(ctx.grid.shape)
        ctx.degrade("vza-default", "没有观测天顶角输入，全图按 0° 计算")
    mask = ctx.array(ctx.field("mask")) if ctx.has("mask") else None

    effective = ctx.has("emissivityShort") and ctx.has("emissivityLong")
    mixing_keys = ("soilEmissivityShort", "soilEmissivityLong", "lai")
    if effective:
        e1, e2 = ctx.array(ctx.field("emissivityShort")), ctx.array(ctx.field("emissivityLong"))
        ctx.result["emissivitySource"] = "supplied effective emissivity"
    elif all(ctx.has(key) for key in mixing_keys):
        soil1, soil2 = ctx.array(ctx.field("soilEmissivityShort")), ctx.array(ctx.field("soilEmissivityLong"))
        # 2026-12-08 参数统一：缺省叶片发射率 0.985 → 0.975（streamcore.unified_params.LEAF_EMISSIVITY，= classes.json 1 − reflTir）
        from streamcore.unified_params import LEAF_EMISSIVITY
        leaf1 = ctx.array(ctx.field("leafEmissivityShort", default=LEAF_EMISSIVITY))
        leaf2 = ctx.array(ctx.field("leafEmissivityLong", default=LEAF_EMISSIVITY))
        if not (ctx.has("leafEmissivityShort") and ctx.has("leafEmissivityLong")):
            ctx.degrade("leaf-emissivity-default", f"缺少叶片发射率，按 {LEAF_EMISSIVITY} 计算")
        fraction = vegetation_fraction_from_lai(ctx.array(ctx.field("lai")), vza)
        e1 = effective_emissivity(soil1, leaf1, fraction, scattering_factor=float(p["scatteringFactor"]))
        e2 = effective_emissivity(soil2, leaf2, fraction, scattering_factor=float(p["scatteringFactor"]))
        ctx.result["emissivitySource"] = "LS4T mixed-pixel emissivity from soil/leaf emissivity and LAI"
    else:
        e1 = np.full(ctx.grid.shape, float(p["defaultEmissivityShort"]))
        e2 = np.full(ctx.grid.shape, float(p["defaultEmissivityLong"]))
        ctx.degrade("emissivity-default", f"没有发射率输入（有效发射率或土壤/叶片发射率+LAI），按常数 {p['defaultEmissivityShort']}/{p['defaultEmissivityLong']} 计算")
        ctx.result["emissivitySource"] = "constant default"

    rows = ctx.grid.rows
    lst = np.full(ctx.grid.shape, np.nan)
    flags = np.zeros(ctx.grid.shape, dtype=np.uint16)

    def compute(r0, r1):
        cloud = None
        if mask is not None:
            block = mask[r0:r1]
            cloud = np.isfinite(block) & (block != 0)
        result = model.retrieve(bt1[r0:r1], bt2[r0:r1], e1[r0:r1], e2[r0:r1], water[r0:r1], vza[r0:r1], cloud_mask=cloud)
        lst[r0:r1] = result.temperature_k
        flags[r0:r1] = result.quality_flag
        if mask is not None:
            flags[r0:r1][~np.isfinite(mask[r0:r1])] |= np.uint16(QualityFlag.INPUT_INVALID)
            lst[r0:r1][~np.isfinite(mask[r0:r1])] = np.nan

    def fail(r0, r1, exc):
        flags[r0:r1] |= np.uint16(QualityFlag.RETRIEVAL_FAILED)

    ctx.blocks(rows, compute, fail, block_rows=256, label="分裂窗计算", start=10, end=90)
    ctx.progress(92, "写出地表温度与质量位")
    ctx.write("lst.tif", [lst], ["land_surface_temperature_k"], "地表温度 K")
    ctx.write("quality.tif", [flags], ["quality_flag"], "LS4T 质量位（见 summary.quality.flags）", dtype="uint16")
    ctx.write("emissivity.tif", [e1, e2], ["effective_emissivity_short", "effective_emissivity_long"], "两个波段的有效发射率")
    ctx.record_quality(flags, valid=np.isfinite(lst))
    ctx.result.update({"method": "split-window (LS4T generalized, 8 features)", "retrievedPixels": int(np.isfinite(lst).sum())})
