# -*- coding: utf-8 -*-
"""STREAM 植被生长模块的任务适配层：growth.crop（作物分支）、growth.orchard（果园分支）与 growth.forest（森林分支，3-PG）。

算法在 python/stream-growth/streamgrowth；这里只做输入解析、降级登记与产品写出。
- growth.crop 点模式：逐日 CSV、给引擎的状态序列 stream_states.json；给了任一栅格输入（播种偏移、土壤、管理系数、掩膜等）时为栅格模式，
  逐像元计算，按输出日期写多波段 GeoTIFF。
- growth.orchard：点模式逐日 / 逐年 CSV；栅格模式按输出日期写 GeoTIFF。
- growth.forest：点模式逐月与逐日 CSV；给了任一栅格输入（林龄、株数、胸径、LAI、肥力、可用水、树种编号、掩膜等）时为栅格模式，
  逐像元计算（3-PG 向量化），月末状态按输出日期插值写 GeoTIFF。
三个分支的 stream_states.json（schemaVersion 3）共用一套逐日字段 COMMON_STATE_FIELDS。
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import math
import re

import numpy as np

from ..geotiff import InputError


# 解析可选 ISO 日期，格式错误时指出实际参数名。
def _date(text, name):
    if text in (None, ""):
        return None
    try:
        return dt.date.fromisoformat(str(text).strip()[:10])
    except ValueError:
        raise InputError(f"参数 {name} 须为日期 YYYY-MM-DD，得到 {text!r}") from None


# 将文件参数解析到任务基目录，按调用要求检查缺失值与文件存在性。
def _path(ctx, name, required=False):
    value = ctx.parameters.get(name)
    if not value:
        if required:
            raise InputError(f"缺少参数 {name}")
        return None
    from pathlib import Path
    path = Path(value)
    if not path.is_absolute():
        path = (ctx.base_dir / path).resolve()
    if required and not path.exists():
        raise InputError(f"{name} 指向的文件不存在：{path}")
    return path


# 将日期转成 ISO 文本，有限浮点数保留六位小数，非有限值转为空值。
def _clean(value):
    if isinstance(value, float):
        return round(value, 6) if math.isfinite(value) else None
    if isinstance(value, (dt.date, dt.datetime)):
        return value.isoformat()
    return value


# 写出带列名的表格，并登记产品列序与行数。
def _write_csv(ctx, name, rows, columns, description):
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    path = ctx.output_dir / name
    with path.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(columns)
        for row in rows:
            writer.writerow(["" if _clean(row.get(c)) is None else _clean(row.get(c)) for c in columns])
    ctx.products.append({"file": name, "description": description, "columns": list(columns), "rows": len(rows)})
    return path


# 写出结构化结果，并将文件名和用途登记到任务产品中。
def _write_json(ctx, name, payload, description):
    path = ctx.output_dir / name
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1, default=_clean) + "\n", encoding="utf-8")
    ctx.products.append({"file": name, "description": description})
    return path


# 把模型返回的逐项提示作为带原因码的降级记录。
def _note_all(ctx, notes):
    for code, message in notes:
        ctx.degrade(code, message)


# 三个分支共用的状态字段（stream_states.json schemaVersion 3；各分支另有自己的字段）
COMMON_STATE_FIELDS = {
    "date": "日期", "stage": "物候阶段键", "stageName": "物候阶段名称",
    "lai": "绿叶面积指数 m²/m²（地面尺度）→ PixelRT/PixelEB 的 LAI、三维植株 / 树冠叶面积",
    "laiSenescent": "枯叶面积指数（未脱落部分；森林为 0）", "canopyHeightM": "冠层（树）高 m",
    "cover": "植被覆盖度 0–1（作物：1 − e^(−0.5·GAI)；果园、森林：树冠投影覆盖度）",
    "soilMoisture": "根区体积含水量 m³/m³ → PixelEB 土壤水分（不计算水分时为 null，水田为饱和含水量）",
    "waterStress": "水分胁迫系数 0–1（1 为无胁迫；作物、果园为实际 / 潜在蒸腾，森林为 3-PG 的 fSW）",
    "cab": "叶绿素 a+b μg/cm²（PROSPECT Cab）", "vcmax25": "Vcmax25 μmol m⁻² s⁻¹ → 能量平衡光合",
    "cdm": "叶片干物质 g/cm²（PROSPECT Cdm）", "cw": "等效水厚 cm（PROSPECT Cw）", "prospectN": "PROSPECT 叶片结构参数 N",
}


def _common_state(row, height_key="canopy_height_m"):
    """从分支的逐日行（列名已统一）取出共用字段。"""
    return {"date": _clean(row["date"]), "stage": row["stage"], "stageName": row["stage_name"], "lai": _clean(row["lai"]),
            "laiSenescent": _clean(row["lai_senescent"]), "canopyHeightM": _clean(row[height_key]), "cover": _clean(row.get("cover")),
            "soilMoisture": _clean(row["soil_moisture"]), "waterStress": _clean(row["water_stress"]), "cab": _clean(row["cab"]),
            "vcmax25": _clean(row["vcmax25"]), "cdm": _clean(row["cdm"]), "cw": _clean(row["cw"]), "prospectN": _clean(row["prospect_n"])}


# ---------------------------------------------------------------------------
# 作物（STREAM 植被生长模块 · 作物分支）
# ---------------------------------------------------------------------------
_CROP_RASTER_INPUTS = ("sowingOffsetDays", "wiltingPoint", "fieldCapacity", "saturation", "rootingDepthCm", "initialWaterFraction",
                       "rueScale", "mask")
# 栅格模式输出的变量：(cropgrow 记录名, 文件名, 说明)
_CROP_RASTER_PRODUCTS = (
    ("lai", "lai.tif", "绿叶面积指数 m²/m²"),
    ("lai_dead", "lai_senescent.tif", "枯叶面积指数 m²/m²"),
    ("gai", "green_area_index.tif", "绿色面积指数（叶 + 半数茎、穗面积）"),
    ("cover", "cover.tif", "植被覆盖度 1 − e^(−0.5·GAI)"),
    ("height", "canopy_height.tif", "冠层高度 m"),
    ("sm", "soil_moisture.tif", "根区体积含水量 m³/m³"),
    ("dvs", "dvs.tif", "发育期 DVS（0 出苗、1 开花、2 成熟；播种-出苗为负）"),
    ("cab", "cab.tif", "叶绿素 a+b μg/cm²"),
    ("vcmax25", "vcmax25.tif", "Vcmax25 μmol m⁻² s⁻¹"),
    ("stage", "stage.tif", "状态码：0 未播种、1 播种-出苗、2 生长、3 成熟待收、4 已收获、5 计算失败"),
)


# 将日期、参数覆盖和可选扩展库整合成作物模拟配置。
def _crop_config(ctx):
    from streamgrowth.crop import CropConfig

    p = ctx.parameters
    start = _date(p.get("startDate"), "startDate")
    if start is None:
        raise InputError("缺少参数 startDate（播种或出苗 / 移栽日期）")
    overrides = {}
    override_file = _path(ctx, "cropParameterOverrides")
    if override_file:
        try:
            loaded = json.loads(override_file.read_text(encoding="utf-8-sig"))
            if not isinstance(loaded, dict):
                raise ValueError("须为 JSON 对象")
            overrides.update(loaded)
        except Exception as exc:  # noqa: BLE001
            ctx.degrade("crop-override-file", f"作物参数覆盖文件读不了（{type(exc).__name__}: {exc}），已忽略")
    for name, key in (("tsum1", "TSUM1"), ("tsum2", "TSUM2"), ("maxCanopyHeightM", "HMAX")):
        if p.get(name) is not None:
            overrides[key] = float(p[name])
    events = {}
    for item in p.get("irrigationEvents") or []:
        try:
            day, mm = str(item).replace("：", ":").replace("=", ":").split(":", 1)
            events[dt.date.fromisoformat(day.strip())] = float(mm)
        except ValueError:
            ctx.degrade("irrigation-event-invalid", f"灌溉事件 {item!r} 不是 “YYYY-MM-DD:毫米”，已忽略")
    library = _path(ctx, "cropLibrary")
    return CropConfig(
        crop=p["crop"], start_date=start, start_type=p.get("startType"), harvest_date=_date(p.get("harvestDate"), "harvestDate"),
        harvest_delay=int(p["harvestDelayDays"]), max_duration=int(p["maxDurationDays"]), latitude=float(p["latitude"]),
        longitude=float(p.get("longitude") or 0.0), elevation=float(p.get("elevation") or 0.0), soil_texture=p["soilTexture"],
        soil_overrides={"SMW": p.get("wiltingPoint"), "SMFCF": p.get("fieldCapacity"), "SM0": p.get("saturation")},
        rooting_depth_cm=float(p["rootingDepthCm"]), initial_water_fraction=float(p["initialWaterFraction"]),
        water_regime=p.get("waterRegime"), irrigation_events=events, auto_irrigation_threshold=float(p["autoIrrigationThreshold"]),
        rue_scale=float(p["rueScale"]), co2=float(p["co2"]), overrides=overrides, library_extra=str(library) if library else None)


# 读取逐日气象，根据空间输入选择单点或栅格模拟。
def crop(ctx):
    from streamgrowth.weather import WeatherError, read_daily

    p = ctx.parameters
    ctx.progress(5, "读取气象")
    weather_path = _path(ctx, "weather", required=True)
    try:
        daily = read_daily(weather_path, float(p["latitude"]))
    except WeatherError as exc:
        raise InputError(str(exc)) from None
    cfg = _crop_config(ctx)
    if any(ctx.has(name) for name in _CROP_RASTER_INPUTS):
        if p.get("stopDate") or p.get("checkpointIn"):
            raise InputError("stopDate 和 checkpointIn 仅适用于 growth.crop 点模式，不能用于栅格输入")
        return _crop_raster(ctx, daily, cfg, weather_path)
    return _crop_point(ctx, daily, cfg, weather_path)


# 运行单点作物并处理日末断点，区分主动截断与未达成熟。
def _crop_point(ctx, daily, cfg, weather_path):
    from streamgrowth import checkpoint
    from streamgrowth.crop import STATE_COLUMNS, run_point

    stop_date = _date(ctx.parameters.get("stopDate"), "stopDate")
    checkpoint_in = _path(ctx, "checkpointIn")
    ctx.progress(20, f"运行作物分支（{cfg.crop}）")
    try:
        result = run_point(daily, cfg, stop_date=stop_date, checkpoint_in=checkpoint_in)
    except ValueError as exc:
        raise InputError(str(exc)) from None
    _note_all(ctx, result.notes)
    ctx.progress(80, "写出结果")
    rows = result.rows
    dates = result.summary["key_dates"]
    _write_csv(ctx, "crop_daily.csv", rows, STATE_COLUMNS,
               "逐日作物状态：发育期、生育期、绿叶 / 枯叶 LAI、茎 / 穗面积指数、株高、根区含水量、水分胁迫、蒸腾与土壤蒸发、灌溉、"
               "各器官干重 kg/ha、叶绿素、Vcmax25、Cdm、Cw、PROSPECT N")
    states = [_common_state(r) | {"dvs": _clean(r["dvs"]), "stemAreaIndex": _clean(r["stem_area_index"]),
                                   "earAreaIndex": _clean(r["ear_area_index"])} for r in rows]
    _write_json(ctx, "stream_states.json", {
        "kind": "stream-growth-states", "schemaVersion": 3, "model": result.model, "branch": "crop", "crop": result.info["cropKey"],
        "timeStep": "day", "pathway": result.info["pathway"], "fields": {**COMMON_STATE_FIELDS, **STATE_FIELDS_CROP}, "keyDates": dates,
        "states": states},
        "给 STREAM 引擎的逐日状态序列（共用字段：LAI、枯叶 LAI、株高、覆盖度、土壤水分、水分胁迫、生育期、Cab、Vcmax25、Cdm、Cw、N；另有 DVS、茎 / 穗面积）")
    s = result.summary
    ctx.result.update({
        "model": result.model, "modelDetail": result.model_detail, "crop": result.info["cropKey"], "cropTitle": result.info["cropTitle"],
        "keyDates": dates, "matured": dates["maturity"] is not None, "yieldKgHa": s["yield_kg_ha"],
        "yieldStandardMoistureKgHa": s["yield_standard_moisture_kg_ha"], "standardMoisture": s["standard_moisture"],
        "aboveGroundBiomassKgHa": s["tagp_kg_ha"], "harvestIndex": s["harvest_index"], "laiMax": s["lai_max"], "product": s["product"],
        "transpirationTotalMm": s["transpiration_total_mm"], "soilEvaporationTotalMm": s["soil_evaporation_total_mm"],
        "irrigationTotalMm": s["irrigation_total_mm"], "rainTotalMm": s["rain_total_mm"], "days": len(rows),
        "simulatedPeriod": [rows[0]["date"], rows[-1]["date"]], "weather": str(weather_path),
        "waterRegime": result.info["waterRegime"], "startType": result.info["startType"], "soil": result.info["soil"],
        "pathway": result.info["pathway"], "parameters": result.info["parameters"],
        "notes": "株高、茎 / 穗面积、Cab、Vcmax25、Cw、PROSPECT N 是按发育期的经验关系；参数按华北 / 长江中下游的典型农时与产量量级标定，未与田间实测对比。",
    })
    if stop_date is not None or checkpoint_in is not None:
        ctx.result.update({"resumedFrom": result.resumed_from, "checkpointOut": None,
                           "cumulativePeriod": [cfg.start_date, rows[-1]["date"]]})
        if result.checkpoint is not None:
            name = f"crop_checkpoint_{rows[-1]['date']}.json"
            target = ctx.output_dir / name
            try:
                if checkpoint_in is not None and checkpoint_in.resolve() == target.resolve():
                    raise ValueError("输出与输入断点同名，请换输出目录")
                checkpoint.save(target, **result.checkpoint)
                ctx.products.append({"file": name, "description": "作物日末物理状态（供 checkpointIn 续算）"})
                ctx.result["checkpointOut"] = name
            except (OSError, TypeError, ValueError) as exc:
                ctx.degrade("checkpoint-write", f"断点写入失败（{exc}），已保留逐日结果")
    if dates["maturity"] is None and stop_date is None:
        ctx.warn("模拟期内作物没有到成熟（DVS < 2）：结果是截至最后一天的状态")


STATE_FIELDS_CROP = {
    "dvs": "发育期 DVS（0 出苗、1 开花、2 成熟；播种-出苗为负）", "stemAreaIndex": "茎面积指数（单面）→ 三维植株 stem",
    "earAreaIndex": "穗（荚、铃）面积指数 → 三维植株 ear",
}


# 压缩有效像元批量模拟，再把作物状态和物候事件映射回原网格。
def _crop_raster(ctx, daily, cfg, weather_path):
    import numpy as np
    from streamgrowth.crop import run_cells

    p = ctx.parameters
    ctx.progress(10, "读取栅格输入")
    ctx.read_all(list(_CROP_RASTER_INPUTS))
    if ctx.grid is None:
        raise InputError("栅格模式至少要一个 {file, band} 栅格输入来确定网格")
    shape = ctx.grid.shape
    arrays = {name: (ctx.array(ctx.field(name)) if ctx.has(name) else None) for name in _CROP_RASTER_INPUTS}
    valid = np.ones(shape, dtype=bool)
    if arrays["mask"] is not None:
        valid &= ~(np.nan_to_num(arrays["mask"], nan=1.0) != 0)
    n = int(valid.sum())
    if n == 0:
        raise InputError("掩膜之后没有有效像元")

    # 仅提取有效格点；未提供的可选字段保持为空。
    def cells(name):
        a = arrays[name]
        return None if a is None else a[valid]

    output_dates = []
    for item in p.get("outputDates") or []:
        d = _date(item, "outputDates")
        if d:
            output_dates.append(d)
    ctx.progress(20, f"运行作物分支（{n} 个像元）")
    try:
        out = run_cells(daily, cfg, n, start_offset=cells("sowingOffsetDays"), smw=cells("wiltingPoint"), smfc=cells("fieldCapacity"),
                        sm0=cells("saturation"), rooting_depth=cells("rootingDepthCm"), initial_water_fraction=cells("initialWaterFraction"),
                        rue_scale=cells("rueScale"), output_dates=output_dates or None, interval_days=int(p["outputIntervalDays"]))
    except ValueError as exc:
        raise InputError(str(exc)) from None
    _note_all(ctx, out["notes"])
    res = out["result"]
    rec = res["records"]
    dates = out["record_dates"]
    if not output_dates:  # 缺省输出间隔时去掉全部像元都已收获之后的日子
        active = [(np.isin(rec["stage"][i], (1, 2, 3))).any() for i in range(len(dates))]
        if any(active):
            keep = max(i for i, a in enumerate(active) if a) + 2
            dates = dates[:keep]
            rec = {k: v[:keep] for k, v in rec.items()}
    ctx.progress(75, "写出栅格")

    # 按有效掩膜还原空间位置，其他格点保留填充值。
    def to_grid(values, fill=np.nan):
        g = np.full(shape, fill, dtype=np.float64)
        g[valid] = values
        return g

    names = [d.isoformat() for d in dates]
    for key, file_name, description in _CROP_RASTER_PRODUCTS:
        ctx.write(file_name, [to_grid(rec[key][i]) for i in range(len(dates))], names, description)
    ev = res["events"]
    start0 = cfg.start_date

    # 把事件索引换算为相对起算日的天数；未发生的事件置 NaN。
    def event_grid(idx):
        days = np.where(idx >= 0, np.array([(daily.dates[i] - start0).days if i >= 0 else np.nan for i in idx], dtype=float), np.nan)
        return to_grid(days)

    ctx.write("key_dates.tif", [event_grid(ev[k]) for k in ("emergence", "anthesis", "maturity", "harvest")],
              ["emergence", "anthesis", "maturity", "harvest"], f"关键日期：距 startDate（{start0}）的天数，未发生为 NaN")
    moisture = float(out["params"].get("YIELD_MOISTURE", 0.13))
    yield_dm = res["yield"]
    bands = [to_grid(yield_dm), to_grid(yield_dm / (1 - moisture)), to_grid(res["final"]["tagp"]), to_grid(res["final"]["lai_max"])]
    band_names = ["yield_dry_kg_ha", f"yield_{int(round(moisture * 1000)) / 10:g}pct_moisture_kg_ha", "above_ground_kg_ha", "lai_max"]
    if out["params"].get("PRODUCT_FRACTION"):
        bands.append(to_grid(yield_dm / (1 - moisture) * float(out["params"]["PRODUCT_FRACTION"])))
        band_names.append("product_kg_ha")
    ctx.write("yield.tif", bands, band_names, "产量（干重、标准含水率）、地上生物量 kg/ha、最大 LAI；有产品比例时另加产品产量（如皮棉）")
    status = to_grid(np.where(res["failed"], 2.0, np.where(ev["maturity"] >= 0, 0.0, 1.0)), fill=255.0)
    ctx.write("status.tif", [status], ["status"], "0 成熟、1 模拟期内未成熟、2 计算失败、255 掩膜外", dtype="uint16", stats=False)
    means = []
    for i, d in enumerate(dates):
        row = {"date": d, "pixels_growing": int(np.isin(rec["stage"][i], (2, 3)).sum())}
        for key in ("lai", "lai_dead", "height", "sm", "dvs", "cab", "vcmax25"):
            v = rec[key][i]
            row[key] = float(np.nanmean(v)) if np.isfinite(v).any() else None
        means.append(row)
    _write_csv(ctx, "scene_mean.csv", means, ("date", "pixels_growing", "lai", "lai_dead", "height", "sm", "dvs", "cab", "vcmax25"),
               "各输出日期的全景平均（只算有效值）")
    finite_yield = yield_dm[np.isfinite(yield_dm)]
    ctx.result.update({
        "model": "STREAM", "mode": "raster", "crop": out["key"], "cropTitle": out["info"]["cropTitle"], "pixels": n,
        "outputDates": names, "waterRegime": out["regime"], "pathway": out["info"]["pathway"],
        "maturedPixels": int((ev["maturity"] >= 0).sum()), "failedPixels": int(res["failed"].sum()),
        "yieldKgHa": {"mean": float(finite_yield.mean()), "min": float(finite_yield.min()), "max": float(finite_yield.max())} if finite_yield.size else None,
        "weather": str(weather_path), "notes": "同一景共用一个站点的气象；像元之间的差别来自播种偏移、土壤、扎根深度、初始水分与管理系数。",
    })
    if int(res["failed"].sum()):
        ctx.warn(f"{int(res['failed'].sum())} 个像元计算失败（status.tif = 2），其余像元照常输出")
    if not (ev["maturity"] >= 0).any():
        ctx.warn("模拟期内没有像元到成熟")


# ---------------------------------------------------------------------------
# 森林（STREAM 植被生长模块 · 森林分支 3-PG）
# ---------------------------------------------------------------------------
FOREST_COLUMNS = (
    "year", "month", "age", "stems_ha", "dbh_cm", "height_m", "crown_width_m", "crown_length_m", "crown_base_m", "crown_cover", "lai",
    "basal_area_m2_ha", "volume_m3_ha", "biom_foliage", "biom_stem", "biom_root", "gpp", "npp", "evapotranspiration_mm",
    "transpiration_mm", "asw_mm", "f_t", "f_frost", "f_vpd", "f_sw", "f_age", "f_nutr", "f_phys", "self_thinning_stems",
    "mortality_stems", "litterfall", "foliage_debt",
)
FOREST_DAILY_COLUMNS = (
    "date", "stage", "stage_name", "lai", "lai_senescent", "canopy_height_m", "cover", "soil_moisture", "water_stress", "stems_ha", "dbh_cm",
    "crown_diameter_m", "crown_length_m", "crown_base_m", "volume_m3_ha", "above_ground_t_ha", "cab", "vcmax25", "cdm", "cw", "prospect_n",
)
_DAILY_TO_COLUMN = {"lai": "lai", "lai_senescent": "lai_senescent", "canopy_height": "canopy_height_m", "cover": "cover",
                    "soil_moisture": "soil_moisture", "water_stress": "water_stress", "stems": "stems_ha", "dbh": "dbh_cm",
                    "crown_diameter": "crown_diameter_m", "crown_length": "crown_length_m", "crown_base": "crown_base_m",
                    "volume": "volume_m3_ha", "above_ground": "above_ground_t_ha", "cab": "cab", "vcmax25": "vcmax25", "cdm": "cdm",
                    "cw": "cw", "prospect_n": "prospect_n"}
_FOREST_RASTER_INPUTS = ("standAge", "stemsPerHa", "dbhCm", "stemBiomass", "lai", "foliageBiomass", "rootBiomass", "fertility", "aswMaxMm",
                         "aswInitialMm", "wiltingPoint", "fieldCapacity", "speciesId", "mask")
_FOREST_RASTER_PRODUCTS = (
    ("lai", "lai.tif", "叶面积指数 m²/m²"),
    ("canopy_height", "canopy_height.tif", "平均树高 m"),
    ("cover", "cover.tif", "树冠投影覆盖度 0–1"),
    ("soil_moisture", "soil_moisture.tif", "根区体积含水量 m³/m³（由 3-PG 可用水换算，与作物分支同口径）"),
    ("stage", "stage.tif", "物候状态码：0 无叶期、1 展叶、2 有叶期（常绿树总是 2）、3 落叶、5 计算失败"),
    ("dbh", "dbh.tif", "平均胸径 cm"),
    ("stems", "stems.tif", "株数 株/ha"),
    ("crown_diameter", "crown_diameter.tif", "平均冠幅 m"),
    ("volume", "volume.tif", "材积 m³/ha"),
    ("cab", "cab.tif", "叶绿素 a+b μg/cm²"),
    ("vcmax25", "vcmax25.tif", "Vcmax25 μmol m⁻² s⁻¹"),
)
STATE_FIELDS_FOREST = {
    "stemsPerHa": "株数 / ha → 三维场景的树木数量", "dbhCm": "平均胸径 cm", "crownDiameterM": "平均冠幅 m", "crownLengthM": "平均活冠长 m",
    "crownBaseM": "枝下高 m", "volumeM3Ha": "材积 m³/ha", "aboveGroundTHa": "地上生物量（干 + 叶）t/ha",
}


# 识别逐日或逐月气象，准备林分模拟的月驱动并保留可用的日数据。
def _forest_weather(ctx):
    from streamgrowth.weather import WeatherError, is_monthly_table, read_daily, read_monthly, to_monthly

    p = ctx.parameters
    weather_path = _path(ctx, "weather", required=True)
    try:
        daily_weather = None
        if is_monthly_table(weather_path):
            monthly, step = read_monthly(weather_path), "month"
        else:
            daily_weather = read_daily(weather_path, float(p["latitude"]))
            monthly, step = to_monthly(daily_weather), "day→month"
    except WeatherError as exc:
        raise InputError(str(exc)) from None
    y0, y1 = p.get("startYear"), p.get("endYear")
    if y0 is not None or y1 is not None:
        import numpy as np
        keep = np.ones(len(monthly.year), dtype=bool)
        if y0 is not None:
            keep &= monthly.year >= int(y0)
        if y1 is not None:
            keep &= monthly.year <= int(y1)
        if keep.sum() < 2:
            raise InputError(f"startYear / endYear（{y0}–{y1}）里不足两个月的气象（气象为 {monthly.year[0]}–{monthly.year[-1]} 年）")
        for name in ("year", "month", "tmin", "tmax", "rain", "radiation", "frost_days", "co2", "tmean"):
            value = getattr(monthly, name)
            if value is not None:
                setattr(monthly, name, value[keep])
    if len(monthly.month) < 2:
        raise InputError("气象不足两个月，3-PG 至少要一个初始月加一个生长月")
    ctx._forest_daily_weather = daily_weather  # 逐日气象（逐月表时为 None）：落叶树逐日展叶 / 落叶用
    return monthly, step, weather_path


def forest_phenology(daily_weather, dates, latitude, params):
    """落叶树在各日期的 (叶量比例, 阶段名)；常绿树或没有逐日气象时返回 None（按月插值）。"""
    from streamgrowth import threepg

    if daily_weather is None or not threepg.is_deciduous(params):
        return None
    frac, names = threepg.leaf_phenology(daily_weather.dates, daily_weather.tmin, daily_weather.tmax, latitude, params)
    index = {d: i for i, d in enumerate(daily_weather.dates)}
    return [((frac[index[d]], names[index[d]]) if d in index else (np.nan, None)) for d in dates]


# 载入树种库并区分扩展库与单次模拟的参数覆盖。
def _forest_library(ctx, notes):
    from streamgrowth import threepg

    extra = _path(ctx, "speciesParameters")
    overrides, library_extra = None, None
    if extra:
        try:
            data = json.loads(extra.read_text(encoding="utf-8-sig"))
            if "species" in data:
                library_extra = data
            else:
                overrides = data.get("parameters", data)
        except Exception as exc:  # noqa: BLE001
            notes.append(("species-file-unreadable", f"树种参数文件读不了（{type(exc).__name__}: {exc}），改用内置参数"))
    return threepg.load_species_library(library_extra), overrides


# 根据树种功能型选择叶片性状；缺少分类时使用后备类型。
def _leaf_traits(library, key, ftype_param):
    ftype = library["species"][key].get("functionalType") or ftype_param or "evergreen-needleleaf"
    traits = library.get("functionalTypeTraits", {}).get(ftype, {"CABMAX": 45.0, "VCMAX25": 45.0, "CW_RATIO": 1.5, "PROSPECT_N": 1.8})
    return ftype, traits


# 从土壤质地表取得萎蔫点和田间持水量，未知质地回退至中等土。
def _soil_constants(ctx):
    from streamgrowth.soils import SOIL_TEXTURES

    p = ctx.parameters
    texture = SOIL_TEXTURES.get(p.get("soilTexture") or "medium", SOIL_TEXTURES["medium"])
    smw = float(p["wiltingPoint"]) if p.get("wiltingPoint") is not None else texture["SMW"]
    smfc = float(p["fieldCapacity"]) if p.get("fieldCapacity") is not None else texture["SMFCF"]
    if not smw < smfc:
        ctx.degrade("soil-invalid", f"凋萎点 {smw} 不小于田间持水量 {smfc}，土壤水分换算改用 medium 质地")
        smw, smfc = SOIL_TEXTURES["medium"]["SMW"], SOIL_TEXTURES["medium"]["SMFCF"]
    return smw, smfc


# 将林龄、密度、叶面积和各器官生物量组织为林分初值。
def _stand_args(p):
    return dict(age=float(p["standAge"]), stems=float(p["stemsPerHa"]), stem_biomass=p.get("stemBiomass"), dbh=p.get("dbhCm"),
                foliage_biomass=p.get("foliageBiomass"), lai=p.get("lai"), root_biomass=p.get("rootBiomass"))


# 整理纬度、肥力、水分约束和 CO₂ 等模拟环境参数。
def _sim_kwargs(p):
    return dict(latitude=float(p["latitude"]), fertility=float(p["fertility"]), asw_max=float(p["aswMaxMm"]), asw_min=float(p["aswMinMm"]),
                asw_initial=p.get("aswInitialMm"), soil_class=p["soilClass"], co2=float(p["co2"]), water_limited=bool(p["waterLimited"]))


# 准备森林气象驱动，并按是否给出空间字段选择模拟入口。
def forest(ctx):
    ctx.progress(5, "读取气象")
    monthly, step, weather_path = _forest_weather(ctx)
    if any(ctx.has(name) for name in _FOREST_RASTER_INPUTS):
        return _forest_raster(ctx, monthly, step, weather_path)
    return _forest_point(ctx, monthly, step, weather_path)


# 对单个林分运行 3-PG，标记非有限状态或株数归零导致的失败。
def _forest_point(ctx, monthly, step, weather_path):
    import datetime as _dt

    from streamgrowth import threepg

    p = ctx.parameters
    notes = []
    library, overrides = _forest_library(ctx, notes)
    key, params, source = threepg.resolve_species(library, p.get("species"), p.get("functionalType"), overrides, notes)
    age, stems, foliage, root, stem, stand_notes = threepg.initial_stand(params, 1, **_stand_args(p))
    kw = _sim_kwargs(p)
    ctx.progress(20, f"运行 3-PG（{library['species'][key]['title']}）")
    res = threepg.simulate(monthly, params, n=1, age=age, stems=stems, foliage=foliage, root=root, stem=stem, **kw)
    _note_all(ctx, notes + stand_notes + res["notes"])
    rows = threepg.rows_from(res, monthly)
    ctx.progress(70, "逐日对齐、写出结果")
    _write_csv(ctx, "forest_monthly.csv", rows, FOREST_COLUMNS,
               "逐月林分状态（3-PG）：株数、胸径、树高、冠幅、冠长、LAI、生物量 t/ha、GPP/NPP t/ha/月、蒸散 mm/月、土壤可用水 mm、修正因子")
    ftype, traits = _leaf_traits(library, key, p.get("functionalType"))
    smw, smfc = _soil_constants(ctx)
    ends = threepg.month_end_dates(monthly)
    days = [ends[0] + _dt.timedelta(days=i) for i in range((ends[-1] - ends[0]).days + 1)]
    plan = threepg.daily_plan(ends, days)
    pheno = forest_phenology(getattr(ctx, "_forest_daily_weather", None), days, kw["latitude"], params)
    if pheno is None and threepg.is_deciduous(params):
        ctx.degrade("forest-monthly-phenology", "气象是逐月表：落叶树的展叶、落叶按月插值（给逐日气象时按积温与日长逐日计算）")
    daily, stages = threepg.daily_states(res, monthly, params, traits, plan, smw=smw, smfc=smfc, asw_max=kw["asw_max"], phenology=pheno,
                                         water_limited=kw["water_limited"] and monthly.rain is not None)
    drows = []
    for i, d in enumerate(days):
        row = {"date": d, "stage": stages[i], "stage_name": threepg.STAGE_NAMES.get(stages[i], stages[i])}
        for k, col in _DAILY_TO_COLUMN.items():
            v = float(daily[k][i][0])
            row[col] = v if v == v else None
        drows.append(row)
    _write_csv(ctx, "forest_daily.csv", drows, FOREST_DAILY_COLUMNS,
               "逐日林分状态（月末状态按日插值，字段与作物 / 果园分支统一）：物候、LAI、树高、覆盖度、根区含水量、水分胁迫（fSW）、"
               "株数、胸径、冠幅、冠长、枝下高、材积、地上生物量、Cab、Vcmax25、Cdm、Cw、N")
    states = [_common_state(r, height_key="canopy_height_m") | {
        "stemsPerHa": _clean(r["stems_ha"]), "dbhCm": _clean(r["dbh_cm"]), "crownDiameterM": _clean(r["crown_diameter_m"]),
        "crownLengthM": _clean(r["crown_length_m"]), "crownBaseM": _clean(r["crown_base_m"]), "volumeM3Ha": _clean(r["volume_m3_ha"]),
        "aboveGroundTHa": _clean(r["above_ground_t_ha"])} for r in drows]
    _write_json(ctx, "stream_states.json", {
        "kind": "stream-growth-states", "schemaVersion": 3, "model": "3-PG", "branch": "forest", "species": key, "functionalType": ftype,
        "timeStep": "day", "fields": {**COMMON_STATE_FIELDS, **STATE_FIELDS_FOREST}, "states": states},
        "给 STREAM 引擎的逐日林分状态（与作物 / 果园分支同一套共用字段，另有株数、胸径、冠幅、冠长、枝下高、材积）")
    last = rows[-1]
    years = {}
    for r in rows[1:]:
        y = years.setdefault(r["year"], {"gpp": 0.0, "npp": 0.0, "et": 0.0, "months": 0})
        y["gpp"] += r.get("gpp") or 0.0
        y["npp"] += r.get("npp") or 0.0
        y["et"] += r.get("evapotranspiration_mm") or 0.0
        y["months"] += 1
    ctx.result.update({
        "model": "3-PG", "mode": "point", "modelDetail": "STREAM 植被生长模块 · 森林分支：3-PG（3-PGpjs 生理过程 + 3-PGmix 异速关系），StreamStudio 实现",
        "species": key, "functionalType": ftype, "leafTraits": traits,
        "speciesTitle": library["species"][key]["title"], "parameterSource": source, "weatherStep": step,
        "simulatedPeriod": [f"{rows[0]['year']}-{rows[0]['month']:02d}", f"{last['year']}-{last['month']:02d}"], "months": len(rows),
        "dailyPeriod": [days[0], days[-1]],
        "initial": {"age": float(age[0]), "stemsPerHa": float(stems[0]), "foliage": rows[0]["biom_foliage"], "stem": rows[0]["biom_stem"],
                    "root": rows[0]["biom_root"]},
        "final": {k: last[k] for k in ("age", "stems_ha", "dbh_cm", "height_m", "crown_width_m", "crown_length_m", "lai", "volume_m3_ha",
                                       "biom_stem", "biom_foliage", "biom_root")},
        "annual": [{"year": y, "gppTHa": round(v["gpp"], 4), "nppTHa": round(v["npp"], 4), "evapotranspirationMm": round(v["et"], 2),
                    "months": v["months"]} for y, v in sorted(years.items())],
        "soilMoistureConversion": {"wiltingPoint": smw, "fieldCapacity": smfc},
        "parameters": params, "weather": str(weather_path),
    })
    if res["failed"][0]:
        ctx.warn("林分在模拟中途出现非有限值或株数为 0，之后的状态无效")


# 整理、去重并排序森林模型需导出的日期。
def _forest_output_dates(ctx, ends, latitude):
    import datetime as _dt

    p = ctx.parameters
    dates = []
    for item in p.get("outputDates") or []:
        d = _date(item, "outputDates")
        if d is None:
            continue
        if d < ends[0] or d > ends[-1]:
            ctx.degrade("output-date-outside", f"输出日期 {d} 不在模拟时段（{ends[0]}–{ends[-1]}）内，已忽略")
            continue
        dates.append(d)
    if p.get("outputDates") and not dates:
        raise InputError("outputDates 里没有落在模拟时段内的日期")
    if not dates:  # 缺省：每年盛夏（北半球 7 月 1 日、南半球 1 月 1 日）加最后一个月末
        md = (7, 1) if latitude >= 0 else (1, 1)
        for y in range(ends[0].year, ends[-1].year + 1):
            d = _dt.date(y, *md)
            if ends[0] <= d <= ends[-1]:
                dates.append(d)
        if ends[-1] not in dates:
            dates.append(ends[-1])
    return sorted(set(dates))


# 按有效像元组织林分计算，单独标记失败像元而不丢弃其他结果。
def _forest_raster(ctx, monthly, step, weather_path):
    import numpy as np
    from streamgrowth import threepg

    p = ctx.parameters
    ctx.progress(10, "读取栅格输入")
    ctx.read_all(list(_FOREST_RASTER_INPUTS))
    if ctx.grid is None:
        raise InputError("栅格模式至少要一个 {file, band} 栅格输入来确定网格")
    shape = ctx.grid.shape
    arrays = {name: (ctx.array(ctx.field(name)) if ctx.has(name) else None) for name in _FOREST_RASTER_INPUTS}
    valid = np.ones(shape, dtype=bool)
    if arrays["mask"] is not None:
        valid &= ~(np.nan_to_num(arrays["mask"], nan=1.0) != 0)
    n = int(valid.sum())
    if n == 0:
        raise InputError("掩膜之后没有有效像元")

    # 将可选栅格压成有效像元向量，以指定缺省值替换非有限输入。
    def cells(name, default=np.nan):
        a = arrays[name]
        if a is None:
            return np.full(n, np.nan if default is None else float(default))
        v = a[valid].astype(float)
        return np.where(np.isfinite(v), v, np.nan if default is None else float(default))

    notes = []
    library, overrides = _forest_library(ctx, notes)
    default_key, _, _ = threepg.resolve_species(library, p.get("species"), p.get("functionalType"), overrides, notes)
    # 树种编号图：speciesCodes ["1:杉木", "2:马尾松", ...]；没有编号或编号不认识的像元用 species 参数
    codes = {}
    for item in p.get("speciesCodes") or []:
        try:
            code, name = str(item).replace("：", ":").replace("=", ":").split(":", 1)
            codes[int(float(code))] = name.strip()
        except ValueError:
            ctx.degrade("species-code-invalid", f"树种编号 {item!r} 不是 “编号:树种”，已忽略")
    species_of = np.full(n, default_key, dtype=object)
    if arrays["speciesId"] is not None:
        ids = cells("speciesId")
        unknown = 0
        for code in np.unique(ids[np.isfinite(ids)]).astype(int):
            name = codes.get(int(code))
            if name is None:
                unknown += int((ids == code).sum())
                continue
            sub_notes = []
            key, _, _ = threepg.resolve_species(library, name, p.get("functionalType"), overrides, sub_notes)
            notes.extend(sub_notes)
            species_of[ids == code] = key
        missing = int((~np.isfinite(ids)).sum()) + unknown
        if missing:
            notes.append(("species-id-default", f"{missing} 个像元的树种编号缺失或不在 speciesCodes 里，按 species 参数（{default_key}）计算"))
    elif codes:
        notes.append(("species-codes-unused", "给了 speciesCodes 但没有 speciesId 栅格，全部按 species 参数计算"))

    ends = threepg.month_end_dates(monthly)
    out_dates = _forest_output_dates(ctx, ends, float(p["latitude"]))
    plan = threepg.daily_plan(ends, out_dates)
    months = threepg.needed_months(plan)
    smw_c, smfc_c = _soil_constants(ctx)
    smw = cells("wiltingPoint", smw_c)
    smfc = cells("fieldCapacity", smfc_c)
    bad_soil = ~(smw < smfc)
    if bad_soil.any():
        notes.append(("soil-invalid-cells", f"{int(bad_soil.sum())} 个像元的凋萎点不小于田间持水量，土壤水分换算改用缺省质地"))
        smw, smfc = np.where(bad_soil, smw_c, smw), np.where(bad_soil, smfc_c, smfc)
    kw = _sim_kwargs(p)
    asw_max = np.maximum(cells("aswMaxMm", kw["asw_max"]), 1.0)
    fields = ("lai", "canopy_height", "cover", "soil_moisture", "stage", "dbh", "stems", "crown_diameter", "volume", "cab", "vcmax25")
    result = {k: np.full((len(out_dates), n), np.nan, dtype=np.float32) for k in fields}
    failed = np.zeros(n, dtype=bool)
    chunk = int(p["chunkPixels"])
    groups = [(key, np.flatnonzero(species_of == key)) for key in dict.fromkeys(species_of.tolist())]
    done = 0
    species_count = {}
    stand_counts = {}  # 起始林分缺省的像元数按代码汇总（各树种组合计）
    for key, idx in groups:
        _, params, _ = threepg.resolve_species(library, key, None, overrides, [])
        _, traits = _leaf_traits(library, key, p.get("functionalType"))
        species_count[key] = int(idx.size)
        for start in range(0, idx.size, chunk):
            sel = idx[start:start + chunk]
            m = sel.size
            stand_args = _stand_args(p)
            ages = np.where(np.isfinite(cells("standAge")[sel]), cells("standAge")[sel], stand_args["age"])
            stems = np.where(np.isfinite(cells("stemsPerHa")[sel]), cells("stemsPerHa")[sel], stand_args["stems"])

            # 在当前分组中取初值，缺失分量回退到标量配置。
            def pick(name, scalar):
                v = cells(name)[sel]
                return np.where(np.isfinite(v), v, np.nan if scalar is None else float(scalar))

            age, st, fol, rt, sm, stand_notes = threepg.initial_stand(
                params, m, age=np.clip(ages, 0.1, 500), stems=np.clip(stems, 1, 1e5), stem_biomass=pick("stemBiomass", stand_args["stem_biomass"]),
                dbh=pick("dbhCm", stand_args["dbh"]), foliage_biomass=pick("foliageBiomass", stand_args["foliage_biomass"]),
                lai=pick("lai", stand_args["lai"]), root_biomass=pick("rootBiomass", stand_args["root_biomass"]))
            notes.extend(x for x in stand_notes if not re.search(r"（\d+ 个像元）$", x[1]))
            for code, message in stand_notes:
                found = re.search(r"（(\d+) 个像元）$", message)
                if found:
                    base = message[:found.start()]
                    stand_counts[code] = (base, stand_counts.get(code, (base, 0))[1] + int(found.group(1)))
            res = threepg.simulate(monthly, params, n=m, latitude=kw["latitude"], age=age, stems=st, foliage=fol, root=rt, stem=sm,
                                   fertility=np.clip(pick("fertility", kw["fertility"]), 0, 1), asw_max=asw_max[sel], asw_min=kw["asw_min"],
                                   asw_initial=pick("aswInitialMm", kw["asw_initial"]), soil_class=kw["soil_class"], co2=kw["co2"],
                                   water_limited=kw["water_limited"], record_months=months, fields=threepg.DAILY_FIELDS_NEEDED)
            notes.extend(res["notes"])
            pheno = forest_phenology(getattr(ctx, "_forest_daily_weather", None), out_dates, kw["latitude"], params)
            daily, _ = threepg.daily_states(res, monthly, params, traits, plan, smw=smw[sel], smfc=smfc[sel], asw_max=asw_max[sel], phenology=pheno,
                                            water_limited=kw["water_limited"] and monthly.rain is not None)
            for k in fields:
                result[k][:, sel] = daily[k]
            failed[sel] = res["failed"]
            done += m
            ctx.progress(20 + 55 * done / n, f"3-PG：{done}/{n} 个像元")
    notes.extend((code, f"{base}（{count} 个像元）") for code, (base, count) in stand_counts.items())
    _note_all(ctx, notes)
    ctx.progress(80, "写出栅格")

    # 按有效掩膜恢复林分输出在原图中的空间位置。
    def to_grid(values, fill=np.nan):
        g = np.full(shape, fill, dtype=np.float64)
        g[valid] = values
        return g

    names = [d.isoformat() for d in out_dates]
    for k, file_name, description in _FOREST_RASTER_PRODUCTS:
        ctx.write(file_name, [to_grid(result[k][i]) for i in range(len(out_dates))], names, description)
    ctx.write("status.tif", [to_grid(np.where(failed, 2.0, 0.0), fill=255.0)], ["status"], "0 正常、2 计算失败、255 掩膜外",
              dtype="uint16", stats=False)
    means = []
    for i, d in enumerate(out_dates):
        row = {"date": d}
        for k in ("lai", "canopy_height", "cover", "soil_moisture", "dbh", "stems", "volume"):
            v = result[k][i]
            row[k] = float(np.nanmean(v)) if np.isfinite(v).any() else None
        means.append(row)
    _write_csv(ctx, "scene_mean.csv", means, ("date", "lai", "canopy_height", "cover", "soil_moisture", "dbh", "stems", "volume"),
               "各输出日期的全景平均（只算有效值）")
    ctx.result.update({
        "model": "3-PG", "mode": "raster", "pixels": n, "species": species_count, "outputDates": names, "weatherStep": step,
        "simulatedPeriod": [ends[0], ends[-1]], "failedPixels": int(failed.sum()), "weather": str(weather_path),
        "notes": "同一景共用一个站点的气象；像元之间的差别来自树种、林龄、株数、胸径 / 干重、LAI / 叶重、肥力与土壤可用水。输出是月末状态按日期插值。",
    })
    if failed.any():
        ctx.warn(f"{int(failed.sum())} 个像元计算失败（status.tif = 2），其余像元照常输出")


# ---------------------------------------------------------------------------
# 果园（STREAM 植被生长模块 · 果园分支）
# ---------------------------------------------------------------------------
_ORCHARD_RASTER_INPUTS = ("cover", "treeHeight", "crownDiameter", "wiltingPoint", "fieldCapacity", "saturation", "rootingDepthCm",
                          "initialWaterFraction", "rueScale", "mask")
_ORCHARD_RASTER_PRODUCTS = (
    ("lai", "lai.tif", "叶面积指数（地面尺度）m²/m²"),
    ("lai_dead", "lai_senescent.tif", "枯叶面积指数（未脱落部分）"),
    ("cover", "cover.tif", "树冠投影覆盖度 0–1"),
    ("height", "canopy_height.tif", "树高 m"),
    ("sm", "soil_moisture.tif", "根区体积含水量 m³/m³"),
    ("fruit_fresh", "fruit_fresh.tif", "树上鲜果重 kg/ha（采收后归零）"),
    ("cab", "cab.tif", "叶绿素 a+b μg/cm²"),
    ("vcmax25", "vcmax25.tif", "Vcmax25 μmol m⁻² s⁻¹"),
    ("stage", "stage.tif", "状态码：0 休眠、1 萌芽-盛花、2 果实发育、3 采收后、4 落叶、5 计算失败"),
)
STATE_FIELDS_ORCHARD = {
    "dvs": "果实发育期（0 萌芽、1 盛花、2 成熟）", "woodyAreaIndex": "枝干面积指数（地面尺度）", "treeHeightM": "树高 m（同 canopyHeightM）",
    "crownDiameterM": "冠幅 m", "fruitFreshKgHa": "树上鲜果重 kg/ha（三维果实可按此布置）",
}


# 将果园品种库、模拟日期与显式参数覆盖组装为运行配置。
def _orchard_config(ctx):
    from streamgrowth.orchard import OrchardConfig

    p = ctx.parameters
    overrides = {}
    override_file = _path(ctx, "orchardParameterOverrides")
    if override_file:
        try:
            loaded = json.loads(override_file.read_text(encoding="utf-8-sig"))
            if not isinstance(loaded, dict):
                raise ValueError("须为 JSON 对象")
            overrides.update(loaded)
        except Exception as exc:  # noqa: BLE001
            ctx.degrade("orchard-override-file", f"果树参数覆盖文件读不了（{type(exc).__name__}: {exc}），已忽略")
    for name, key in (("laiMax", "LAIMAX"),):
        if p.get(name) is not None:
            overrides[key] = float(p[name])
    events = {}
    for item in p.get("irrigationEvents") or []:
        try:
            day, mm = str(item).replace("：", ":").replace("=", ":").split(":", 1)
            events[dt.date.fromisoformat(day.strip())] = float(mm)
        except ValueError:
            ctx.degrade("irrigation-event-invalid", f"灌溉事件 {item!r} 不是 “YYYY-MM-DD:毫米”，已忽略")
    harvest = None
    if p.get("harvestDate"):
        try:
            month, day = (int(x) for x in str(p["harvestDate"]).strip().split("-")[-2:])
            harvest = (month, day)
            dt.date(2001, month, day)
        except ValueError:
            ctx.degrade("harvest-date-invalid", f"采收日 {p['harvestDate']!r} 不是 “MM-DD”，按成熟采收")
            harvest = None
    from streamgrowth.soils import SOIL_TEXTURES
    texture = SOIL_TEXTURES.get(p["soilTexture"], SOIL_TEXTURES["medium"])
    soil = {**texture, **{k: p.get(n) for k, n in (("SMW", "wiltingPoint"), ("SMFCF", "fieldCapacity"), ("SM0", "saturation")) if p.get(n) is not None}}
    library = _path(ctx, "orchardLibrary")
    return OrchardConfig(
        orchard=p["orchard"], latitude=float(p["latitude"]), elevation=float(p.get("elevation") or 0.0), soil=soil,
        rooting_depth_cm=float(p["rootingDepthCm"]), initial_water_fraction=float(p["initialWaterFraction"]), water_regime=p.get("waterRegime"),
        auto_irrigation_threshold=float(p["autoIrrigationThreshold"]), irrigation_events=events, cover=p.get("cover"),
        tree_height=p.get("treeHeightM"), crown_diameter=p.get("crownDiameterM"), harvest_date_md=harvest, rue_scale=float(p["rueScale"]),
        co2=float(p["co2"]), overrides=overrides, library_extra=str(library) if library else None)


# 准备逐日气象，按输入形态分派果园点模式或栅格模式。
def orchard(ctx):
    from streamgrowth.weather import WeatherError, read_daily

    p = ctx.parameters
    ctx.progress(5, "读取气象")
    weather_path = _path(ctx, "weather", required=True)
    try:
        daily = read_daily(weather_path, float(p["latitude"]))
    except WeatherError as exc:
        raise InputError(str(exc)) from None
    cfg = _orchard_config(ctx)
    if any(ctx.has(name) for name in _ORCHARD_RASTER_INPUTS):
        return _orchard_raster(ctx, daily, cfg, weather_path)
    return _orchard_point(ctx, daily, cfg, weather_path)


SEASON_COLUMNS = ("year", "budburst", "bloom", "maturity", "harvest", "leaffall", "dormancy", "fruit_fresh_kg_ha", "fruit_dm_kg_ha", "lai_max",
                  "production_kg_ha", "transpiration_mm", "irrigation_mm", "rain_mm")


# 输出单点果园逐日和季节结果，模拟期内未采收时发出提示。
def _orchard_point(ctx, daily, cfg, weather_path):
    from streamgrowth.orchard import DAILY_COLUMNS, run_point

    ctx.progress(20, f"运行果园分支（{cfg.orchard}）")
    rows, seasons, notes, info = run_point(daily, cfg)
    _note_all(ctx, notes)
    ctx.progress(80, "写出结果")
    _write_csv(ctx, "orchard_daily.csv", rows, DAILY_COLUMNS,
               "逐日果园状态：物候、叶面积、枝干面积、覆盖度、树高、冠幅、根区含水量、水分胁迫、蒸腾、生产量、树上果实干重与鲜重、Cab、Vcmax25、Cdm、Cw、N")
    _write_csv(ctx, "orchard_seasons.csv", seasons, SEASON_COLUMNS, "逐年：萌芽、盛花、成熟、采收、落叶、休眠日期与鲜果产量、最大 LAI、生产量、蒸腾、灌溉、降水")
    states = [_common_state(r, height_key="tree_height_m") | {
        "dvs": _clean(r["dvs"]), "woodyAreaIndex": _clean(r["woody_area_index"]), "treeHeightM": _clean(r["tree_height_m"]),
        "crownDiameterM": _clean(r["crown_diameter_m"]), "fruitFreshKgHa": _clean(r["fruit_fresh_kg_ha"])} for r in rows]
    _write_json(ctx, "stream_states.json", {
        "kind": "stream-growth-states", "schemaVersion": 3, "model": "STREAM", "branch": "orchard", "orchard": info["orchardKey"],
        "timeStep": "day", "leafHabit": info["leafHabit"], "fields": {**COMMON_STATE_FIELDS, **STATE_FIELDS_ORCHARD}, "seasons": seasons,
        "states": states},
        "给 STREAM 引擎的逐日果园状态（共用字段，另有 DVS、枝干面积、树高、冠幅、鲜果）")
    harvested = [s for s in seasons if s["harvest"]]
    ctx.result.update({
        "model": "STREAM", "modelDetail": "STREAM 植被生长模块 · 果园分支（积温物候、光能利用率、成行树冠截获、果实分配、根区水桶）",
        "orchard": info["orchardKey"], "orchardTitle": info["title"], "leafHabit": info["leafHabit"], "waterRegime": info["waterRegime"],
        "cover": info["coverFraction"], "laiMaxGround": info["laiMaxGround"], "woodyAreaIndex": info["woodyAreaIndex"],
        "seasons": seasons, "meanFruitFreshKgHa": (sum(s["fruit_fresh_kg_ha"] for s in harvested) / len(harvested)) if harvested else None,
        "days": len(rows), "simulatedPeriod": [rows[0]["date"], rows[-1]["date"]], "weather": str(weather_path), "soil": info["soil"],
        "parameters": info["parameters"],
        "notes": "木质结构（树高、冠幅、覆盖度、枝干面积）按经营水平给定、年内不变；参数按典型物候与单产量级标定，未与果园实测对比。",
    })
    if not harvested:
        ctx.warn("模拟期内没有一次采收（气象不足一个生长季或物候参数不合适）")


# 沿有效格点运行多季果园模型，输出空间结果与首个像元的季节摘要。
def _orchard_raster(ctx, daily, cfg, weather_path):
    import numpy as np
    from streamgrowth.orchard import prepare, season_dates, simulate_robust

    p = ctx.parameters
    ctx.progress(10, "读取栅格输入")
    ctx.read_all(list(_ORCHARD_RASTER_INPUTS))
    if ctx.grid is None:
        raise InputError("栅格模式至少要一个 {file, band} 栅格输入来确定网格")
    shape = ctx.grid.shape
    arrays = {name: (ctx.array(ctx.field(name)) if ctx.has(name) else None) for name in _ORCHARD_RASTER_INPUTS}
    valid = np.ones(shape, dtype=bool)
    if arrays["mask"] is not None:
        valid &= ~(np.nan_to_num(arrays["mask"], nan=1.0) != 0)
    n = int(valid.sum())
    if n == 0:
        raise InputError("掩膜之后没有有效像元")
    notes = []
    key, params, forcing, kwargs, soil = prepare(daily, cfg, notes)

    # 补齐缺测的果园参数并将数值限制在允许区间。
    def cells(name, default, lo, hi):
        a = arrays[name]
        v = np.full(n, float(default)) if a is None else np.where(np.isfinite(a[valid]), a[valid], float(default))
        return np.clip(v, lo, hi)

    kwargs.update(cover=cells("cover", kwargs["cover"] if kwargs["cover"] is not None else params["COVER"], 0.05, 1.0),
                  tree_height=cells("treeHeight", kwargs["tree_height"] if kwargs["tree_height"] is not None else params["TREE_HEIGHT"], 0.5, 15),
                  crown_diameter=cells("crownDiameter", kwargs["crown_diameter"] if kwargs["crown_diameter"] is not None else params["CROWN_DIAMETER"], 0.3, 15),
                  rooting_depth=cells("rootingDepthCm", cfg.rooting_depth_cm, 20, 400),
                  initial_water_fraction=cells("initialWaterFraction", cfg.initial_water_fraction, 0, 1),
                  rue_scale=cells("rueScale", cfg.rue_scale, 0, 3))
    smw, smfc, sm0 = cells("wiltingPoint", soil["SMW"], 0.01, 0.6), cells("fieldCapacity", soil["SMFCF"], 0.05, 0.7), cells("saturation", soil["SM0"], 0.1, 0.9)
    bad = ~((smw < smfc) & (smfc < sm0))
    if bad.any():
        notes.append(("soil-invalid-cells", f"{int(bad.sum())} 个像元的土壤水分常数不满足 凋萎点 < 田间持水量 < 饱和，改用缺省质地"))
        smw, smfc, sm0 = np.where(bad, soil["SMW"], smw), np.where(bad, soil["SMFCF"], smfc), np.where(bad, soil["SM0"], sm0)
    kwargs.update(smw=smw, smfc=smfc, sm0=sm0)
    record = []
    for item in p.get("outputDates") or []:
        d = _date(item, "outputDates")
        if d in daily.dates:
            record.append(daily.dates.index(d))
        elif d:
            notes.append(("output-date-outside", f"输出日期 {d} 不在气象时段内，已忽略"))
    if not record:
        if p.get("outputDates"):
            raise InputError("outputDates 里没有落在气象时段内的日期")
        record = list(range(0, len(daily.dates), max(1, int(p["outputIntervalDays"]))))
    ctx.progress(20, f"运行果园分支（{n} 个像元）")
    res, regime = simulate_robust(forcing, kwargs, n, notes, record_days=record,
                                  fields=tuple(k for k, _, _ in _ORCHARD_RASTER_PRODUCTS))
    _note_all(ctx, list(daily.notes) + notes)
    rec = res["records"]
    names = [daily.dates[t].isoformat() for t in res["record_index"]]
    ctx.progress(75, "写出栅格")

    # 把果园结果回填到有效格点，掩膜外保留填充值。
    def to_grid(values, fill=np.nan):
        g = np.full(shape, fill, dtype=np.float64)
        g[valid] = values
        return g

    for k, file_name, description in _ORCHARD_RASTER_PRODUCTS:
        ctx.write(file_name, [to_grid(rec[k][i]) for i in range(len(names))], names, description)
    years = [s["year"] for s in res["seasons"]]
    fruit_dm = float(params["FRUIT_DM"])
    ctx.write("fruit_yield.tif", [to_grid(s["fruit_dm"] / fruit_dm) for s in res["seasons"]], [str(y) for y in years],
              "逐年鲜果产量 kg/ha（当年没有采收为 NaN）")

    # 将已发生的物候事件转成年积日栅格，未发生处置 NaN。
    def doy_grid(idx):
        return to_grid(np.array([daily.dates[i].timetuple().tm_yday if i >= 0 else np.nan for i in idx], dtype=float))

    for event in ("bloom", "harvest"):
        ctx.write(f"{event}_doy.tif", [doy_grid(s[event]) for s in res["seasons"]], [str(y) for y in years], f"逐年{'盛花' if event == 'bloom' else '采收'}日（年内日序）")
    status = to_grid(np.where(res["failed"], 2.0, 0.0), fill=255.0)
    ctx.write("status.tif", [status], ["status"], "0 正常、2 计算失败、255 掩膜外", dtype="uint16", stats=False)
    point = season_dates(res["seasons"], daily.dates)
    ctx.result.update({
        "model": "STREAM", "mode": "raster", "orchard": key, "orchardTitle": params.get("title", key), "pixels": n, "outputDates": names,
        "waterRegime": regime, "failedPixels": int(res["failed"].sum()),
        "fruitFreshKgHaByYear": {str(s["year"]): (float(np.nanmean(s["fruit_dm"] / fruit_dm)) if np.isfinite(s["fruit_dm"]).any() else None)
                                 for s in res["seasons"]},
        "firstPixelSeasons": point, "weather": str(weather_path),
    })


# ---------------------------------------------------------------------------
# 整景（土地覆盖 → 各分支）与对接 STREAM 影像模拟工程
# ---------------------------------------------------------------------------
_SCENE_RASTER_INPUTS = ("landCover", "wiltingPoint", "fieldCapacity", "saturation", "rueScale", "standAge", "stemsPerHa", "dbhCm", "forestLai", "mask")
_SCENE_PRODUCTS = (
    ("lai", "lai.tif", "叶面积指数 m²/m²（像元平均）"),
    ("lai_senescent", "lai_senescent.tif", "枯叶面积指数"),
    ("canopy_height", "canopy_height.tif", "冠层（树）高 m"),
    ("cover", "cover.tif", "植被覆盖度 0–1"),
    ("soil_moisture", "soil_moisture.tif", "根区体积含水量 m³/m³（不模拟的像元取全景平均，水体取饱和）"),
    ("water_stress", "water_stress.tif", "水分胁迫系数 0–1（1 为无胁迫）"),
    ("cab", "cab.tif", "叶绿素 a+b μg/cm²"),
    ("vcmax25", "vcmax25.tif", "Vcmax25 μmol m⁻² s⁻¹"),
    ("stage", "stage.tif", "分支内的状态码（作物：0 未播种、1 播种-出苗、2 生长、3 成熟；果园：0 休眠…4 落叶；森林：0 无叶…3 落叶；草地：0 休眠、1 生长、2 枯黄）"),
)


def _scene_common(ctx, codes_raster_name, valid, arrays, out_dates, daily, latitude, elevation):
    """整景计算的公共部分：规则、土壤、森林起始林分；返回 (out, branch, counts, notes)。"""
    import numpy as np
    from streamgrowth import scene
    from streamgrowth.soils import SOIL_TEXTURES

    p = ctx.parameters
    notes = []
    rules = scene.class_rules(p.get("classMap"), notes)
    texture = dict(SOIL_TEXTURES.get(p.get("soilTexture") or "medium", SOIL_TEXTURES["medium"]))
    for key, name in (("SMW", "wiltingPoint"), ("SMFCF", "fieldCapacity"), ("SM0", "saturation")):
        if p.get(name) is not None:
            texture[key] = float(p[name])
    if not texture["SMW"] < texture["SMFCF"] < texture["SM0"]:
        notes.append(("soil-invalid", f"土壤水分常数不满足 凋萎点 < 田间持水量 < 饱和（{texture}），改用 medium 质地"))
        texture = dict(SOIL_TEXTURES["medium"])

    # 按整景有效掩膜提取浮点字段，不替缺失输入擅自设值。
    def cells(name):
        a = arrays.get(name)
        return None if a is None else a[valid].astype(float)

    codes = arrays[codes_raster_name][valid].astype(float)
    out, branch, counts = scene.run_scene(
        daily, codes, out_dates, latitude=latitude, elevation=elevation, co2=float(p["co2"]), rules=rules, soil=texture,
        cells={"smw": cells("wiltingPoint"), "smfc": cells("fieldCapacity"), "sm0": cells("saturation"), "rue_scale": cells("rueScale")},
        forest_init={"age": cells("standAge"), "stems": cells("stemsPerHa"), "dbh": cells("dbhCm"), "lai": cells("forestLai")},
        notes=notes, progress=lambda f, s: ctx.progress(20 + 55 * f, f"植被生长：{s}"))
    _ = np
    return out, branch, counts, notes, rules


# 检查输出日期是否落在气象覆盖期内，再去重排序。
def _scene_dates(ctx, daily, name="outputDates", required=True):
    dates = []
    for item in ctx.parameters.get(name) or []:
        d = _date(item, name)
        if d is None:
            continue
        if d not in daily.dates:
            ctx.degrade("output-date-outside", f"输出日期 {d} 不在气象时段（{daily.dates[0]}–{daily.dates[-1]}）内，已忽略")
            continue
        dates.append(d)
    if required and not dates:
        raise InputError(f"{name} 里没有落在气象时段内的日期")
    return sorted(set(dates))


# 按地类编码汇总像元数、分支规则和植被覆盖比例。
def _rule_table(rules, counts_by_code):
    rows = []
    for code in sorted(counts_by_code):
        rule = rules.get(code)
        rows.append({"code": code, "pixels": counts_by_code[code], "branch": rule.branch if rule else "none",
                     "type": rule.kind if rule else "", "vegetation_fraction": rule.fraction if rule else 1.0})
    return rows


# 按地类调度生长分支，并将各输出日的状态恢复为空间产品。
def scene_task(ctx):
    import numpy as np
    from streamgrowth.weather import WeatherError, read_daily

    p = ctx.parameters
    ctx.progress(5, "读取气象与栅格")
    weather_path = _path(ctx, "weather", required=True)
    try:
        daily = read_daily(weather_path, float(p["latitude"]))
    except WeatherError as exc:
        raise InputError(str(exc)) from None
    out_dates = _scene_dates(ctx, daily)
    ctx.read_all(list(_SCENE_RASTER_INPUTS))
    if not ctx.has("landCover") or ctx.grid is None:
        raise InputError("缺少土地覆盖栅格 landCover（IGBP 编码，或用 classMap 定义的编码）")
    shape = ctx.grid.shape
    arrays = {name: (ctx.array(ctx.field(name)) if ctx.has(name) else None) for name in _SCENE_RASTER_INPUTS}
    valid = np.isfinite(arrays["landCover"])
    if arrays["mask"] is not None:
        valid &= ~(np.nan_to_num(arrays["mask"], nan=1.0) != 0)
    if not valid.any():
        raise InputError("掩膜之后没有有效像元")
    out, branch, counts, notes, rules = _scene_common(ctx, "landCover", valid, arrays, out_dates, daily, float(p["latitude"]),
                                                      float(p.get("elevation") or 0.0))
    _note_all(ctx, list(daily.notes) + notes)
    ctx.progress(80, "写出栅格")

    # 将各生长分支合并后的向量放回整景有效像元。
    def to_grid(values, fill=np.nan):
        g = np.full(shape, fill, dtype=np.float64)
        g[valid] = values
        return g

    names = [d.isoformat() for d in out_dates]
    for key, file_name, description in _SCENE_PRODUCTS:
        ctx.write(file_name, [to_grid(out[key][i]) for i in range(len(out_dates))], names, description)
    ctx.write("branch.tif", [to_grid(branch, fill=255.0)], ["branch"], "分支：0 不模拟、1 作物、2 果园、3 森林、4 草地；255 无效 / 掩膜外",
              dtype="uint16", stats=False)
    codes = np.round(arrays["landCover"][valid]).astype(int)
    by_code = {int(c): int((codes == c).sum()) for c in np.unique(codes)}
    _write_csv(ctx, "class_rules.csv", _rule_table(rules, by_code), ("code", "pixels", "branch", "type", "vegetation_fraction"),
               "各土地覆盖代码的像元数与所用分支、类型、植被比例")
    means = []
    for code in sorted(by_code):
        sel = codes == code
        for i, d in enumerate(out_dates):
            row = {"code": code, "date": d}
            for key in ("lai", "canopy_height", "cover", "soil_moisture", "water_stress"):
                v = out[key][i][sel]
                row[key] = float(np.nanmean(v)) if np.isfinite(v).any() else None
            means.append(row)
    _write_csv(ctx, "class_mean.csv", means, ("code", "date", "lai", "canopy_height", "cover", "soil_moisture", "water_stress"),
               "各土地覆盖代码在各输出日期的平均值")
    ctx.result.update({"model": "STREAM", "mode": "scene", "pixels": int(valid.sum()), "branches": counts, "outputDates": names,
                       "weather": str(weather_path)})


def _project_paths_absolute(node, base):
    """把工程 scene 里相对工程目录的文件路径（file、pack、metadata 等字符串）换成绝对路径，便于把新工程写到别处。"""
    from pathlib import Path

    if isinstance(node, dict):
        for key, value in node.items():
            if isinstance(value, str) and key in ("file", "pack", "metadata", "path", "metadataFile") and value and not Path(value).is_absolute():
                candidate = (Path(base) / value)
                if candidate.exists():
                    node[key] = str(candidate.resolve())
            else:
                _project_paths_absolute(value, base)
    elif isinstance(node, list):
        for item in node:
            _project_paths_absolute(item, base)


# 把栅格中心转换为 WGS84 纬度、经度；无法定位时返回 None。
def _raster_latitude(path):
    try:
        from osgeo import gdal, osr
        ds = gdal.Open(str(path))
        gt = ds.GetGeoTransform()
        x = gt[0] + gt[1] * ds.RasterXSize / 2 + gt[2] * ds.RasterYSize / 2
        y = gt[3] + gt[4] * ds.RasterXSize / 2 + gt[5] * ds.RasterYSize / 2
        src = osr.SpatialReference()
        src.ImportFromWkt(ds.GetProjection())
        dst = osr.SpatialReference()
        dst.ImportFromEPSG(4326)
        dst.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        src.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        lon, lat, _ = osr.CoordinateTransformation(src, dst).TransformPoint(x, y)
        return float(lat), float(lon)
    except Exception:  # noqa: BLE001
        return None


def stream_task(ctx):
    """对接 STREAM 影像模拟：读 stream-image-project，按其地表类型栅格与过境日期生成 LAI、土壤水分栅格，写出新的影像工程。"""
    import copy
    from pathlib import Path

    import numpy as np
    from osgeo import gdal
    from streamgrowth.weather import WeatherError, read_daily

    p = ctx.parameters
    ctx.progress(3, "读取影像工程")
    project_path = _path(ctx, "project", required=True)
    if project_path.is_dir():
        for name in ("stream-project.json", "project.json"):
            if (project_path / name).exists():
                project_path = project_path / name
                break
    try:
        project = json.loads(project_path.read_text(encoding="utf-8-sig"))
    except Exception as exc:  # noqa: BLE001
        raise InputError(f"影像工程读不了：{project_path}（{type(exc).__name__}: {exc}）") from None
    if project.get("kind") != "stream-image-project":
        raise InputError(f"{project_path} 不是 STREAM 影像模拟工程（kind = stream-image-project）")
    scene_cfg = project.get("scene") or {}
    base = project_path.parent
    type_file = ((scene_cfg.get("surface") or {}).get("type") or {}).get("file")
    if not type_file:
        raise InputError("影像工程没有地表类型栅格 surface.type.file")
    type_path = (base / type_file) if not Path(type_file).is_absolute() else Path(type_file)
    if not type_path.exists():
        raise InputError(f"地表类型栅格不存在：{type_path}")
    latitude = p.get("latitude")
    location = _raster_latitude(type_path)
    if latitude is None:
        if location is None:
            raise InputError("地表类型栅格没有可用的地理参考，请给 latitude")
        latitude = location[0]
        ctx.degrade("latitude-from-raster", f"纬度取地表类型栅格中心 {latitude:.3f}°")
    latitude = float(latitude)
    overpass = str(scene_cfg.get("overpass") or "")
    if p.get("overpassDates"):
        dates = [_date(x, "overpassDates") for x in p["overpassDates"]]
    else:
        if not overpass:
            raise InputError("影像工程没有过境时刻 scene.overpass，请给 overpassDates")
        dates = [dt.date.fromisoformat(overpass[:10])]
    weather_path = _path(ctx, "weather", required=True)
    try:
        daily = read_daily(weather_path, latitude)
    except WeatherError as exc:
        raise InputError(str(exc)) from None
    out_dates = []
    for d in dates:
        if d in daily.dates:
            out_dates.append(d)
        else:
            ctx.degrade("overpass-outside-weather", f"过境日期 {d} 不在气象时段（{daily.dates[0]}–{daily.dates[-1]}）内，跳过")
    if not out_dates:
        raise InputError("没有过境日期落在气象时段内")
    if (out_dates[0] - daily.dates[0]).days < 300:
        ctx.degrade("weather-spinup-short", f"气象从 {daily.dates[0]} 开始，离第一个过境日不足 300 天：森林、草地、果园的起转不足一年，"
                                            "冬小麦等跨年作物可能没有完整的季节")
    ctx.progress(8, "读取地表类型")
    ds = gdal.Open(str(type_path))
    codes = ds.GetRasterBand(1).ReadAsArray().astype(float)
    nodata = ds.GetRasterBand(1).GetNoDataValue()
    if nodata is not None:
        codes[codes == nodata] = np.nan
    shape = codes.shape
    arrays = {"type": codes}
    ctx.read_all([name for name in _SCENE_RASTER_INPUTS if name not in ("landCover",)])
    for name in _SCENE_RASTER_INPUTS:
        if name != "landCover" and ctx.has(name):
            a = ctx.array(ctx.field(name))
            if a.shape != shape:
                ctx.degrade("raster-grid-mismatch", f"{name} 的网格 {a.shape} 与地表类型 {shape} 不同，已忽略")
                continue
            arrays[name] = a
    valid = np.isfinite(codes) & (np.round(np.nan_to_num(codes, nan=255)) != 255)
    if arrays.get("mask") is not None:
        valid &= ~(np.nan_to_num(arrays["mask"], nan=1.0) != 0)
    out, branch, counts, notes, rules = _scene_common(ctx, "type", valid, arrays, out_dates, daily, latitude,
                                                      float(p.get("elevation") or 0.0))
    _note_all(ctx, list(daily.notes) + notes)
    ctx.progress(80, "写出 LAI、土壤水分与影像工程")
    driver = gdal.GetDriverByName("GTiff")

    # 以 NaN 填充无效区域，写出单精度单层栅格并登记产品。
    def write_single(name, values, description):
        g = np.full(shape, np.nan, dtype=np.float32)
        g[valid] = values
        ctx.output_dir.mkdir(parents=True, exist_ok=True)
        path = ctx.output_dir / name
        out_ds = driver.Create(str(path), shape[1], shape[0], 1, gdal.GDT_Float32, options=["COMPRESS=DEFLATE", "TILED=YES"])
        out_ds.SetGeoTransform(ds.GetGeoTransform())
        out_ds.SetProjection(ds.GetProjection())
        band = out_ds.GetRasterBand(1)
        band.SetNoDataValue(float("nan"))
        band.WriteArray(g)
        band.SetDescription(description)
        out_ds = None
        ctx.products.append({"file": name, "description": description})
        return path

    original_lai = None
    lai_input = (scene_cfg.get("surface") or {}).get("lai") or {}
    if lai_input.get("file"):
        lp = (base / lai_input["file"]) if not Path(lai_input["file"]).is_absolute() else Path(lai_input["file"])
        if lp.exists():
            lds = gdal.Open(str(lp))
            original_lai = lds.GetRasterBand(1).ReadAsArray().astype(float)
            nd = lds.GetRasterBand(1).GetNoDataValue()
            if nd is not None:
                original_lai[original_lai == nd] = np.nan
            original_lai[(original_lai < 0) | (original_lai > 20)] = np.nan
            if original_lai.shape != shape:
                original_lai = None
    codes_valid = np.round(codes[valid]).astype(int)
    class_table_path = _path(ctx, "classTable")
    if class_table_path and not class_table_path.is_file():
        ctx.degrade("class-table-missing", f"地类参数文件 {class_table_path} 不存在，生成的工程不带 classTable（引擎沿用内置地类参数）")
        class_table_path = None
    projects, comparison = [], []
    for i, d in enumerate(out_dates):
        tag = d.strftime("%Y%m%d")
        lai_path = write_single(f"lai_{tag}.tif", np.nan_to_num(out["lai"][i], nan=0.0), f"植被生长模块 LAI {d}")
        sm = out["soil_moisture"][i]
        invalid_sm = np.isfinite(sm) & ((sm < 0) | (sm > 1))
        if np.any(invalid_sm):
            ctx.degrade("soil-moisture-invalid", f"{d} 有 {np.count_nonzero(invalid_sm)} 个根区含水量超出 [0,1] m³/m³，按缺测处理")
        sm = np.where(np.isfinite(sm) & ~invalid_sm, sm, np.nan)
        sm = np.where(np.isfinite(sm), sm, float(np.nanmean(sm)) if np.isfinite(sm).any() else 0.25)
        # 仅按 STREAM 的水分响应范围限幅，不在物理计算中推断单位。
        from streamcore.unified_params import SOIL_MOISTURE_RANGE
        sm_path = write_single(f"soil_moisture_{tag}.tif", np.clip(sm, *SOIL_MOISTURE_RANGE), f"植被生长模块根区土壤水分 m³/m³ {d}")
        # 植被参数栅格：不模拟的像元（branch 0）与无叶像元为 NaN，引擎对 NaN 按地类参数。
        simulated = branch > 0
        vegetation_paths = {}
        for key, engine_key, label in (("canopy_height", "vegetationHeight", "植被高度 m"), ("cab", "cab", "叶绿素 μg/cm²"),
                                       ("cw", "cw", "等效水厚 cm"), ("cdm", "cdm", "干物质 g/cm²"), ("vcmax25", "vcmax", "Vcmax25"),
                                       ("cover", None, "植被覆盖度")):
            values = np.where(simulated, out[key][i], np.nan)
            path = write_single(f"{key}_{tag}.tif", values, f"植被生长模块 {label} {d}")
            if engine_key:
                vegetation_paths[engine_key] = path
        new = copy.deepcopy(project)
        _project_paths_absolute(new.get("scene"), base)
        sc = new["scene"]
        sc.setdefault("surface", {})
        sc["surface"]["lai"] = {"file": str(lai_path)}
        sc["surface"]["soilMoisture"] = {"file": str(sm_path)}
        if p.get("vegetationParameters", True):
            for engine_key, path in vegetation_paths.items():
                sc["surface"][engine_key] = {"file": str(path)}
        if class_table_path:
            sc["classTable"] = {"file": str(class_table_path)}
        temperature = sc.get("temperature") or {}
        if temperature.get("mode") == "eb":
            pack_file = ((temperature.get("era5") or {}).get("pack"))
            try:
                period = json.loads(Path(pack_file).read_text(encoding="utf-8-sig")).get("period") or {} if pack_file else {}
                first = dt.date.fromisoformat(str(period.get("start", ""))[:10]) if period.get("start") else None
                last = dt.date.fromisoformat(str(period.get("end", ""))[:10]) if period.get("end") else None
            except Exception:  # noqa: BLE001
                first = last = None
            if first and last and not (first <= d <= last):
                ctx.degrade(f"forcing-outside-{tag}", f"{d}：工程的气象数据包只覆盖 {first}–{last}，能量平衡（EB）在这一天跑不了；"
                                                      "工程照常写出，运行前请换成覆盖该日的数据包，或改用 RT（已知组分温度）")
            temperature.setdefault("soilMoisture", {})
            temperature["soilMoisture"]["source"] = "user"
        sc["temperature"] = temperature
        time_part = overpass[10:] if len(overpass) > 10 else "T03:00:00Z"
        sc["overpass"] = d.isoformat() + time_part
        out_root = sc.get("outputRoot") or "output"
        sc["outputRoot"] = str((ctx.output_dir / f"stream_{tag}").resolve()) if not Path(out_root).is_absolute() else out_root
        new["name"] = f"{project.get('name', 'STREAM')} · 植被生长 {d}"
        new["description"] = (f"由植被生长模块（growth.stream）从 {project_path.name} 生成：LAI 与土壤水分"
                              + ("、叶片参数（Cab、Cw、Cdm）、Vcmax25 与植被高度" if p.get("vegetationParameters", True) else "")
                              + f"来自植被生长模块在 {d} 的状态（气象 {Path(weather_path).name}），其余设置不变。"
                              + (" EB 的土壤水分来源改为用户栅格。" if temperature.get("mode") == "eb" else ""))
        new["growth"] = {"task": "growth.stream", "date": d.isoformat(), "sourceProject": str(project_path), "weather": str(weather_path),
                         "branches": counts}
        target = ctx.output_dir / f"project_{tag}.json"
        target.write_text(json.dumps(new, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        ctx.products.append({"file": target.name, "description": f"STREAM 影像模拟工程（{d}，LAI 与土壤水分来自植被生长模块），可在影像工作台打开或直接运行"})
        projects.append(str(target))
        if original_lai is not None:
            orig = original_lai[valid]
            for code in np.unique(codes_valid):
                sel = codes_valid == code
                g, o = out["lai"][i][sel], orig[sel]
                comparison.append({"date": d, "code": int(code), "pixels": int(sel.sum()),
                                   "growth_lai": float(np.nanmean(g)) if np.isfinite(g).any() else None,
                                   "project_lai": float(np.nanmean(o)) if np.isfinite(o).any() else None})
    if comparison:
        _write_csv(ctx, "lai_vs_project.csv", comparison, ("date", "code", "pixels", "growth_lai", "project_lai"),
                   "各地类：植被生长模块 LAI 与原工程 LAI 的平均值对比")
    by_code = {int(c): int((codes_valid == c).sum()) for c in np.unique(codes_valid)}
    _write_csv(ctx, "class_rules.csv", _rule_table(rules, by_code), ("code", "pixels", "branch", "type", "vegetation_fraction"),
               "各地表类型代码的像元数与所用分支、类型、植被比例")
    ctx.result.update({"model": "STREAM", "mode": "stream-project", "sourceProject": str(project_path), "pixels": int(valid.sum()),
                       "branches": counts, "dates": [d.isoformat() for d in out_dates], "projects": projects, "latitude": latitude,
                       "weather": str(weather_path),
                       "vegetationParameters": bool(p.get("vegetationParameters", True)),
                       "classTable": str(class_table_path) if class_table_path else None,
                       "notes": "工程的 surface.cab / cw / cdm / vcmax / vegetationHeight 为逐像元植被参数（NaN 像元由引擎按地类参数）；"
                                "叶片结构参数 N 与其他参数按地类（可用 classTable 改）。"})


# ---------------------------------------------------------------------------
# 草地（STREAM 植被生长模块 · 草地分支）点模式；整景请用 growth.scene
# ---------------------------------------------------------------------------
GRASS_DAILY_COLUMNS = ("date", "stage", "stage_name", "lai", "lai_senescent", "woody_area_index", "cover", "canopy_height_m", "soil_moisture",
                       "water_stress", "transpiration_mm", "soil_evaporation_mm", "et0_mm", "irrigation_mm", "rain_mm", "production_kg_ha",
                       "agb_kg_ha", "green_biomass_kg_ha", "reserve_kg_ha", "cab", "vcmax25", "cdm", "cw", "prospect_n")
_GRASS_REC = {"lai": "lai", "lai_dead": "lai_senescent", "wai": "woody_area_index", "cover": "cover", "height": "canopy_height_m",
              "sm": "soil_moisture", "tranrf": "water_stress", "tra": "transpiration_mm", "evs": "soil_evaporation_mm", "et0": "et0_mm",
              "irrigation": "irrigation_mm", "rain": "rain_mm", "production": "production_kg_ha", "agb": "agb_kg_ha",
              "green_biomass": "green_biomass_kg_ha", "reserve": "reserve_kg_ha", "cab": "cab", "vcmax25": "vcmax25", "cdm": "cdm", "cw": "cw",
              "n_struct": "prospect_n"}
STATE_FIELDS_GRASS = {"woodyAreaIndex": "枝干面积指数（灌丛）", "agbKgHa": "地上生物量（绿叶 + 立枯物 + 木质）kg/ha"}


# 运行草地分支并报告起转期和无效状态对输出的影响。
def grass_task(ctx):
    import numpy as np
    from streamgrowth import grass
    from streamgrowth.cropgrow import DailyForcing
    from streamgrowth.soils import SOIL_TEXTURES
    from streamgrowth.weather import WeatherError, read_daily

    p = ctx.parameters
    ctx.progress(5, "读取气象")
    weather_path = _path(ctx, "weather", required=True)
    try:
        daily = read_daily(weather_path, float(p["latitude"]))
    except WeatherError as exc:
        raise InputError(str(exc)) from None
    notes = list(daily.notes)
    overrides = {}
    if p.get("grazing") is not None:
        overrides["GRAZE"] = float(p["grazing"])
    if p.get("mowIntervalDays") is not None:
        overrides["MOW_INTERVAL"] = int(p["mowIntervalDays"])
    override_file = _path(ctx, "grassParameterOverrides")
    if override_file:
        try:
            overrides.update(json.loads(override_file.read_text(encoding="utf-8-sig")))
        except Exception as exc:  # noqa: BLE001
            notes.append(("grass-override-file", f"草地参数覆盖文件读不了（{type(exc).__name__}: {exc}），已忽略"))
    key, params = grass.resolve(grass.load_library(), p["grass"], overrides, notes)
    texture = dict(SOIL_TEXTURES.get(p["soilTexture"], SOIL_TEXTURES["medium"]))
    for k, name in (("SMW", "wiltingPoint"), ("SMFCF", "fieldCapacity"), ("SM0", "saturation")):
        if p.get(name) is not None:
            texture[k] = float(p[name])
    if not texture["SMW"] < texture["SMFCF"] < texture["SM0"]:
        notes.append(("soil-invalid", "土壤水分常数不满足 凋萎点 < 田间持水量 < 饱和，改用 medium 质地"))
        texture = dict(SOIL_TEXTURES["medium"])
    regime = p.get("waterRegime") or params.get("WATER_REGIME", "rainfed")
    if regime == "rainfed" and daily.rain is None:
        notes.append(("no-rain-potential", "气象里没有降水，按无水分限制（potential）运行"))
        regime = "potential"
    mow = []
    for item in p.get("mowingDates") or []:
        try:
            month, day = (int(x) for x in str(item).strip().split("-")[-2:])
            mow.append(dt.date(2001, month, day).timetuple().tm_yday)
        except ValueError:
            notes.append(("mowing-date-invalid", f"刈割日 {item!r} 不是 “MM-DD”，已忽略"))
    setup = grass.GrassSetup(params=params, n=1, latitude=float(p["latitude"]), elevation=float(p.get("elevation") or 0.0), co2=float(p["co2"]),
                             water_regime=regime, smw=texture["SMW"], smfc=texture["SMFCF"], sm0=texture["SM0"],
                             rooting_depth=float(p["rootingDepthCm"]), initial_water_fraction=float(p["initialWaterFraction"]),
                             rue_scale=float(p["rueScale"]), mowing_doys=tuple(mow))
    ctx.progress(20, f"运行草地分支（{params.get('title', key)}）")
    try:
        res = grass.simulate(DailyForcing.from_weather(daily), setup, record_all=True)
    except Exception as exc:  # noqa: BLE001
        if regime == "potential":
            raise
        notes.append(("water-balance-failed", f"水量平衡计算出错（{type(exc).__name__}: {exc}），改按无水分限制运行"))
        setup.water_regime = regime = "potential"
        res = grass.simulate(DailyForcing.from_weather(daily), setup, record_all=True)
    _note_all(ctx, notes)
    rec = res["records"]
    rows = []
    for i, t in enumerate(res["record_index"]):
        code = int(rec["stage"][i][0]) if np.isfinite(rec["stage"][i][0]) else grass.FAILED
        row = {"date": daily.dates[t], "stage": grass.stage_name(code)[0], "stage_name": grass.stage_name(code)[1]}
        for rk, col in _GRASS_REC.items():
            v = float(rec[rk][i][0])
            row[col] = v if np.isfinite(v) else None
        rows.append(row)
    seasons = grass.season_dates(res["seasons"], daily.dates)
    ctx.progress(80, "写出结果")
    _write_csv(ctx, "grass_daily.csv", rows, GRASS_DAILY_COLUMNS,
               "逐日草地 / 灌丛状态：物候、绿叶 / 枯叶 LAI、枝干面积、覆盖度、草层高、根区含水量、水分胁迫、蒸腾与土壤蒸发、生产量、地上生物量、储藏库、Cab、Vcmax25、Cdm、Cw、N")
    _write_csv(ctx, "grass_seasons.csv", seasons, ("year", "greenup", "senescence", "dormancy", "lai_max", "agb_max_kg_ha", "production_kg_ha",
                                                   "transpiration_mm", "rain_mm"), "逐年：返青、枯黄、休眠日期，峰值 LAI 与地上生物量、生产量、蒸腾、降水")
    states = [_common_state(r) | {"woodyAreaIndex": _clean(r["woody_area_index"]), "agbKgHa": _clean(r["agb_kg_ha"])} for r in rows]
    _write_json(ctx, "stream_states.json", {
        "kind": "stream-growth-states", "schemaVersion": 3, "model": "STREAM", "branch": "grass", "grass": key, "timeStep": "day",
        "fields": {**COMMON_STATE_FIELDS, **STATE_FIELDS_GRASS}, "seasons": seasons, "states": states},
        "给 STREAM 引擎的逐日草地状态（共用字段，另有枝干面积、地上生物量）")
    ctx.result.update({
        "model": "STREAM", "modelDetail": "STREAM 植被生长模块 · 草地分支（积温返青、日长 / 霜冻枯黄、光能利用率、储藏库、立枯物、放牧 / 刈割、根区水桶）",
        "grass": key, "grassTitle": params.get("title", key), "waterRegime": regime, "seasons": seasons, "days": len(rows),
        "simulatedPeriod": [rows[0]["date"], rows[-1]["date"]], "weather": str(weather_path), "soil": texture, "parameters": params,
        "notes": "参数按典型物候与地上生物量量级标定，未与样地实测对比；第一年的储藏库是缺省初值，建议多跑一年起转。"})
    if res["failed"][0]:
        ctx.warn("计算中出现非有限值，之后的状态无效")
