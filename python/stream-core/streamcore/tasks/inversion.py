# -*- coding: utf-8 -*-
"""分裂窗任务的适配层：读输入 → 调 LS4T 算法（streaminv.lst，算法代码未改）→ 写产品与摘要。

组分温度任务（inv.lsct2、inv.lsct3）在 component_tasks.py。

发射率：直接给两个波段的有效发射率时照用；给土壤/叶片发射率 + LAI 时，按引擎同一套
TiRT 四组分热权重（streaminv.rt.hom.component_emissivities）计算，需要 sza/saa/vaa；
缺太阳几何时按常数缺省并写进 degraded（2026-12-10，用户决定统一到引擎四分量）。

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


# 校验开尔文温度区间有两个有限且严格递增的端点。
def _validate_valid_range(valid_range) -> tuple[float, float]:
    try:
        items = list(valid_range)
    except TypeError:
        raise InputError(f"validRangeK 须为两个有限数值 [minK, maxK]，实际为：{valid_range!r}") from None
    if len(items) != 2:
        raise InputError(f"validRangeK 须为两个有限数值 [minK, maxK]，实际为：{valid_range!r}")
    try:
        low, high = float(items[0]), float(items[1])
    except (TypeError, ValueError):
        raise InputError(f"validRangeK 须为两个有限数值 [minK, maxK]，实际为：{valid_range!r}") from None
    if not (np.isfinite(low) and np.isfinite(high) and low < high):
        raise InputError(f"validRangeK 须满足有限且下界 < 上界，实际为：[{low}, {high}]")
    return (low, high)


# 识别系数文件格式，兼容旧版 SLSTR 表并记录实际使用的格式。
def load_split_window_coefficients(ctx, value, valid_range):
    from streaminv.calibration import legacy_split_window_model, load_split_window_model
    from streaminv.lst import SplitWindowModel

    checked_range = _validate_valid_range(valid_range)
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
                                     np.asarray(document["coefficients"], float), checked_range)
        except KeyError as exc:
            raise InputError(f"分裂窗系数 JSON 缺少 {exc}；须有 viewZenithNodesDeg、waterVapourEdgesCm、coefficients") from None
        ctx.result["coefficientFormat"] = "engine-json"
        return model
    table = np.loadtxt(path, comments="#")
    model = legacy_split_window_model(table, np.asarray(SLSTR_VIEW_ZENITH_NODES_DEG, float), np.asarray(SLSTR_WATER_VAPOUR_EDGES_CM, float),
                                      coefficient_columns=slice(2, 10), valid_temperature_range_k=checked_range)
    ctx.result["coefficientFormat"] = "legacy-slstr-table"
    return model


GEOMETRY_KEYS = ("sza", "saa", "vaa")


def split_window_emissivity(ctx, soil, leaf, lai, vza, geometry, shape):
    """分裂窗两个波段的混合像元有效发射率（inv.split_window 与 sensors.read 共用的唯一实现）。

    soil、leaf：(短波段, 长波段) 的土壤 / 叶片发射率；lai、vza：同网格数组；geometry：{"sza", "saa", "vaa"} → 数组或 None（度）；
    参数取 ctx.parameters 的 hotspot、defaultEmissivityShort、defaultEmissivityLong。返回 (e1, e2)。

    2026-12-10（用户决定）：用引擎同一套 TiRT 四组分热权重（streaminv.rt.hom.component_emissivities，
    顺序 soilSun / soilShade / leafSun / leafShade，四项和即方向有效发射率），不再用 LS4T 的 exp(−G·LAI/cosθ) 近似
    （streaminv.lst.effective_emissivity）——那会形成第二套发射率关系。缺太阳几何时四组分无法计算，按常数发射率并写
    degraded: emissivity-geometry-default（不静默换用第二套公式）。
    """
    p = ctx.parameters
    missing = [key for key in GEOMETRY_KEYS if geometry.get(key) is None]
    if not missing:
        from streaminv.rt.hom import component_emissivities
        hotspot = float(p["hotspot"])
        relative_azimuth = np.asarray(geometry["vaa"], float) - np.asarray(geometry["saa"], float)
        e1, e2 = (np.broadcast_to(np.sum(component_emissivities(lai, hotspot, s, l, vza, geometry["sza"], relative_azimuth), axis=0),
                                  shape).copy() for s, l in zip(soil, leaf))
        ctx.result["emissivitySource"] = "TiRT four-component thermal weights (same model as the engine)"
        ctx.result["emissivityHotspot"] = hotspot
        return e1, e2
    ctx.degrade("emissivity-geometry-default",
                f"缺少太阳/观测方位角输入（{'、'.join(missing)}），四组分发射率无法计算，按常数 {p['defaultEmissivityShort']}/{p['defaultEmissivityLong']} 计算")
    ctx.result["emissivitySource"] = "constant default (missing solar geometry)"
    return np.full(shape, float(p["defaultEmissivityShort"])), np.full(shape, float(p["defaultEmissivityLong"]))


# 按块执行广义分裂窗反演，输出温度、质量标志和成功像元数。
def split_window(ctx):
    from streamcore.quality import QualityFlag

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
        geometry = {key: ctx.array(ctx.field(key)) if ctx.has(key) else None for key in GEOMETRY_KEYS}
        e1, e2 = split_window_emissivity(ctx, (soil1, soil2), (leaf1, leaf2), ctx.array(ctx.field("lai")), vza, geometry, ctx.grid.shape)
    else:
        e1 = np.full(ctx.grid.shape, float(p["defaultEmissivityShort"]))
        e2 = np.full(ctx.grid.shape, float(p["defaultEmissivityLong"]))
        ctx.degrade("emissivity-default", f"没有发射率输入（有效发射率或土壤/叶片发射率+LAI），按常数 {p['defaultEmissivityShort']}/{p['defaultEmissivityLong']} 计算")
        ctx.result["emissivitySource"] = "constant default"

    rows = ctx.grid.rows
    lst = np.full(ctx.grid.shape, np.nan)
    flags = np.zeros(ctx.grid.shape, dtype=np.uint16)

    # 处理当前行块的云掩膜，掩膜缺失处标无效并清空温度。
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

    # 把失败行块标为反演失败，不清除已有质量位。
    def fail(r0, r1, exc):
        flags[r0:r1] |= np.uint16(QualityFlag.RETRIEVAL_FAILED)

    ctx.blocks(rows, compute, fail, block_rows=256, label="分裂窗计算", start=10, end=90)
    ctx.progress(92, "写出地表温度与质量位")
    ctx.write("lst.tif", [lst], ["land_surface_temperature_k"], "地表温度 K")
    ctx.write("quality.tif", [flags], ["quality_flag"], "LS4T 质量位（见 summary.quality.flags）", dtype="uint16")
    ctx.write("emissivity.tif", [e1, e2], ["effective_emissivity_short", "effective_emissivity_long"], "两个波段的有效发射率")
    ctx.record_quality(flags, valid=np.isfinite(lst))
    ctx.result.update({"method": "split-window (LS4T generalized, 8 features)", "retrievedPixels": int(np.isfinite(lst).sum())})
