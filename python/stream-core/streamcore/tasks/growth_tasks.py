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

from ..geotiff import InputError


def _date(text, name):
    if text in (None, ""):
        return None
    try:
        return dt.date.fromisoformat(str(text).strip()[:10])
    except ValueError:
        raise InputError(f"参数 {name} 须为日期 YYYY-MM-DD，得到 {text!r}") from None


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


def _clean(value):
    if isinstance(value, float):
        return round(value, 6) if math.isfinite(value) else None
    if isinstance(value, (dt.date, dt.datetime)):
        return value.isoformat()
    return value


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


def _write_json(ctx, name, payload, description):
    path = ctx.output_dir / name
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1, default=_clean) + "\n", encoding="utf-8")
    ctx.products.append({"file": name, "description": description})
    return path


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
        return _crop_raster(ctx, daily, cfg, weather_path)
    return _crop_point(ctx, daily, cfg, weather_path)


def _crop_point(ctx, daily, cfg, weather_path):
    from streamgrowth.crop import STATE_COLUMNS, run_point

    ctx.progress(20, f"运行作物分支（{cfg.crop}）")
    try:
        result = run_point(daily, cfg)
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
    if dates["maturity"] is None:
        ctx.warn("模拟期内作物没有到成熟（DVS < 2）：结果是截至最后一天的状态")


STATE_FIELDS_CROP = {
    "dvs": "发育期 DVS（0 出苗、1 开花、2 成熟；播种-出苗为负）", "stemAreaIndex": "茎面积指数（单面）→ 三维植株 stem",
    "earAreaIndex": "穗（荚、铃）面积指数 → 三维植株 ear",
}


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

    def to_grid(values, fill=np.nan):
        g = np.full(shape, fill, dtype=np.float64)
        g[valid] = values
        return g

    names = [d.isoformat() for d in dates]
    for key, file_name, description in _CROP_RASTER_PRODUCTS:
        ctx.write(file_name, [to_grid(rec[key][i]) for i in range(len(dates))], names, description)
    ev = res["events"]
    start0 = cfg.start_date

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


def _forest_weather(ctx):
    from streamgrowth.weather import WeatherError, is_monthly_table, read_daily, read_monthly, to_monthly

    p = ctx.parameters
    weather_path = _path(ctx, "weather", required=True)
    try:
        if is_monthly_table(weather_path):
            monthly, step = read_monthly(weather_path), "month"
        else:
            monthly, step = to_monthly(read_daily(weather_path, float(p["latitude"]))), "day→month"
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
    return monthly, step, weather_path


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


def _leaf_traits(library, key, ftype_param):
    ftype = library["species"][key].get("functionalType") or ftype_param or "evergreen-needleleaf"
    traits = library.get("functionalTypeTraits", {}).get(ftype, {"CABMAX": 45.0, "VCMAX25": 45.0, "CW_RATIO": 1.5, "PROSPECT_N": 1.8})
    return ftype, traits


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


def _stand_args(p):
    return dict(age=float(p["standAge"]), stems=float(p["stemsPerHa"]), stem_biomass=p.get("stemBiomass"), dbh=p.get("dbhCm"),
                foliage_biomass=p.get("foliageBiomass"), lai=p.get("lai"), root_biomass=p.get("rootBiomass"))


def _sim_kwargs(p):
    return dict(latitude=float(p["latitude"]), fertility=float(p["fertility"]), asw_max=float(p["aswMaxMm"]), asw_min=float(p["aswMinMm"]),
                asw_initial=p.get("aswInitialMm"), soil_class=p["soilClass"], co2=float(p["co2"]), water_limited=bool(p["waterLimited"]))


def forest(ctx):
    ctx.progress(5, "读取气象")
    monthly, step, weather_path = _forest_weather(ctx)
    if any(ctx.has(name) for name in _FOREST_RASTER_INPUTS):
        return _forest_raster(ctx, monthly, step, weather_path)
    return _forest_point(ctx, monthly, step, weather_path)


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
    daily, stages = threepg.daily_states(res, monthly, params, traits, plan, smw=smw, smfc=smfc, asw_max=kw["asw_max"],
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
            daily, _ = threepg.daily_states(res, monthly, params, traits, plan, smw=smw[sel], smfc=smfc[sel], asw_max=asw_max[sel],
                                            water_limited=kw["water_limited"] and monthly.rain is not None)
            for k in fields:
                result[k][:, sel] = daily[k]
            failed[sel] = res["failed"]
            done += m
            ctx.progress(20 + 55 * done / n, f"3-PG：{done}/{n} 个像元")
    notes.extend((code, f"{base}（{count} 个像元）") for code, (base, count) in stand_counts.items())
    _note_all(ctx, notes)
    ctx.progress(80, "写出栅格")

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
