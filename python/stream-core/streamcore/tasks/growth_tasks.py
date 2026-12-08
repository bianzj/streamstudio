# -*- coding: utf-8 -*-
"""STREAM 植被生长模块的任务适配层：growth.crop（作物分支）与 growth.forest（森林分支，3-PG）。

算法在 python/stream-growth/streamgrowth；这里只做输入解析、降级登记与产品写出。
- growth.crop 点模式：逐日 CSV、给引擎的状态序列 stream_states.json；给了任一栅格输入（播种偏移、土壤、管理系数、掩膜等）时为栅格模式，
  逐像元计算，按输出日期写多波段 GeoTIFF。
- growth.forest：林分尺度逐月 CSV 与 stream_states.json。
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import math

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
    states = [{"date": r["date"], "stage": r["stage"], "stageName": r["stage_name"], "dvs": r["dvs"], "lai": r["lai"],
               "laiSenescent": r["lai_senescent"], "stemAreaIndex": r["stem_area_index"], "earAreaIndex": r["ear_area_index"],
               "canopyHeightM": r["canopy_height_m"], "soilMoisture": r["soil_moisture"], "waterStress": r["water_stress"],
               "cab": r["cab"], "vcmax25": r["vcmax25"], "cdm": r["cdm"], "cw": r["cw"], "prospectN": r["prospect_n"]} for r in rows]
    _write_json(ctx, "stream_states.json", {
        "kind": "stream-growth-states", "schemaVersion": 2, "model": result.model, "crop": result.info["cropKey"], "timeStep": "day",
        "pathway": result.info["pathway"], "fields": STATE_FIELDS_CROP, "keyDates": dates, "states": states},
        "给 STREAM 引擎的逐日状态序列（LAI、枯叶 LAI、茎 / 穗面积、株高、土壤水分、生育期、Cab、Vcmax25、Cdm、Cw、N）")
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
    "lai": "绿叶面积指数 m²/m² → PixelRT/PixelEB 的 LAI、三维植株 leaf_green 面积",
    "laiSenescent": "枯叶面积指数（未脱落部分）→ 三维植株 leaf_senescent、像元光谱的枯叶比例",
    "stemAreaIndex": "茎面积指数（单面）→ 三维植株 stem", "earAreaIndex": "穗（花序）面积指数 → 三维植株 ear",
    "canopyHeightM": "冠层高度 m", "soilMoisture": "根区体积含水量 m³/m³ → PixelEB 土壤水分（无水分限制时为 null，水田为饱和含水量）",
    "waterStress": "实际 / 潜在蒸腾（1 为无胁迫）", "stage": "生育期（按 DVS 分段）→ 三维植株生长阶段",
    "cab": "叶绿素 a+b μg/cm²（PROSPECT Cab）", "vcmax25": "Vcmax25 μmol m⁻² s⁻¹ → 能量平衡光合",
    "cdm": "叶片干物质 g/cm²（= 1 / 比叶面积，PROSPECT Cdm）", "cw": "等效水厚 cm（PROSPECT Cw）", "prospectN": "PROSPECT 叶片结构参数 N",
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
# 森林
# ---------------------------------------------------------------------------
FOREST_COLUMNS = (
    "year", "month", "age", "stems_ha", "dbh_cm", "height_m", "crown_width_m", "crown_length_m", "crown_base_m", "crown_cover", "lai",
    "basal_area_m2_ha", "volume_m3_ha", "biom_foliage", "biom_stem", "biom_root", "gpp", "npp", "evapotranspiration_mm",
    "transpiration_mm", "asw_mm", "f_t", "f_frost", "f_vpd", "f_sw", "f_age", "f_nutr", "f_phys", "self_thinning_stems",
    "mortality_stems", "litterfall", "foliage_debt",
)


def forest(ctx):
    from streamgrowth import threepg
    from streamgrowth.weather import WeatherError, is_monthly_table, read_daily, read_monthly, to_monthly

    p = ctx.parameters
    ctx.progress(5, "读取气象")
    weather_path = _path(ctx, "weather", required=True)
    latitude = float(p["latitude"])
    try:
        if is_monthly_table(weather_path):
            monthly = read_monthly(weather_path)
            weather_step = "month"
        else:
            monthly = to_monthly(read_daily(weather_path, latitude))
            weather_step = "day→month"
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

    notes = []
    extra = _path(ctx, "speciesParameters")
    overrides = None
    library_extra = None
    if extra:
        try:
            data = json.loads(extra.read_text(encoding="utf-8-sig"))
            if "species" in data:
                library_extra = data
            else:
                overrides = data.get("parameters", data)
        except Exception as exc:  # noqa: BLE001
            notes.append(("species-file-unreadable", f"树种参数文件读不了（{type(exc).__name__}: {exc}），改用内置参数"))
    library = threepg.load_species_library(library_extra)
    key, params, source = threepg.resolve_species(library, p.get("species"), p.get("functionalType"), overrides, notes)

    age = float(p["standAge"])
    stems = float(p["stemsPerHa"])
    stem_mass = p.get("stemBiomass")
    if stem_mass is None and p.get("dbhCm"):
        stem_mass = params["aWS"] * float(p["dbhCm"]) ** params["nWS"] * stems / 1000.0
    if stem_mass is None:
        stem_mass = params["aWS"] * 10.0 ** params["nWS"] * stems / 1000.0
        notes.append(("stand-default-stem", "没有给干生物量 stemBiomass 或平均胸径 dbhCm，按平均胸径 10 cm 起算"))
    sla = threepg._age_curve(params["SLA1"], params["SLA0"], params["tSLA"], age)
    foliage = p.get("foliageBiomass")
    if foliage is None and p.get("lai") is not None:
        foliage = float(p["lai"]) / (sla * 0.1)
    if foliage is None:
        closure = 1.0 if params["fullCanAge"] <= 0 or age >= params["fullCanAge"] else (age + 0.01) / params["fullCanAge"]
        foliage = 3.0 * closure / (sla * 0.1)
        notes.append(("stand-default-foliage", f"没有给叶生物量或 LAI，按 LAI = 3 × 郁闭进度（{closure:.2f}）起算"))
    deciduous = int(params.get("leafgrow", 0)) != 0 or int(params.get("leaffall", 0)) != 0
    if deciduous and float(foliage) <= 0:
        closure = 1.0 if params["fullCanAge"] <= 0 or age >= params["fullCanAge"] else (age + 0.01) / params["fullCanAge"]
        foliage = 3.0 * closure / (sla * 0.1)
        notes.append(("stand-deciduous-foliage", "落叶树的起始叶量为 0 时来年不会展叶：按夏季 LAI = 3 × 郁闭进度起算（落叶树请给夏季叶量或 LAI）"))
    root = p.get("rootBiomass")
    if root is None:
        root = 0.25 * float(stem_mass)
        notes.append(("stand-default-root", "没有给根生物量 rootBiomass，按干生物量的 25% 起算"))
    stand = threepg.Stand(age=age, stems=stems, foliage=float(foliage), root=float(root), stem=float(stem_mass))
    site = threepg.Site(latitude=latitude, fertility=float(p["fertility"]), soil_class=p["soilClass"], asw_max=float(p["aswMaxMm"]),
                        asw_min=float(p["aswMinMm"]), asw_initial=p.get("aswInitialMm"), co2=float(p["co2"]),
                        water_limited=bool(p["waterLimited"]))
    ctx.progress(20, f"运行 3-PG（{library['species'][key]['title']}）")
    result = threepg.run_3pg(monthly, site, stand, params)
    _note_all(ctx, notes + result.notes)
    rows = result.rows
    ctx.progress(80, "写出结果")
    _write_csv(ctx, "forest_monthly.csv", rows, FOREST_COLUMNS,
               "逐月林分状态（3-PG）：株数、胸径、树高、冠幅、冠长、LAI、生物量 t/ha、GPP/NPP t/ha/月、蒸散 mm/月、土壤可用水 mm、修正因子")
    ftype = library["species"][key].get("functionalType") or p.get("functionalType") or "evergreen-needleleaf"
    traits = library.get("functionalTypeTraits", {}).get(ftype, {"CABMAX": 45.0, "VCMAX25": 45.0, "CW_RATIO": 1.5, "PROSPECT_N": 1.8})

    def leaf(r):
        if not r["lai"] or r["lai"] <= 0:  # 落叶树无叶期
            return {"cab": None, "vcmax25": None, "cdm": None, "cw": None, "prospectN": None}
        cdm = 1.0 / (r["sla"] * 10.0) if r.get("sla") else None
        return {"cab": traits["CABMAX"], "vcmax25": traits["VCMAX25"], "cdm": cdm,
                "cw": cdm * traits["CW_RATIO"] if cdm else None, "prospectN": traits["PROSPECT_N"]}

    states = [{"year": r["year"], "month": r["month"], "age": r["age"], "lai": r["lai"], "stemsPerHa": r["stems_ha"], "dbhCm": r["dbh_cm"],
               "heightM": r["height_m"], "crownDiameterM": r["crown_width_m"], "crownLengthM": r["crown_length_m"],
               "crownBaseM": r["crown_base_m"], "crownCover": r["crown_cover"],
               "relativeSoilWater": r["asw_mm"] / site.asw_max if site.asw_max else None, **leaf(r)} for r in rows]
    _write_json(ctx, "stream_states.json", {
        "kind": "stream-growth-states", "schemaVersion": 2, "model": "3-PG", "species": key, "functionalType": ftype, "timeStep": "month",
        "fields": {"lai": "林分 LAI m²/m² → PixelRT/PixelEB 的 LAI、三维树冠叶面积", "stemsPerHa": "株数 / ha → 三维场景的树木数量",
                   "heightM": "平均树高 m", "crownDiameterM": "平均冠幅 m", "crownLengthM": "平均活冠长 m", "crownBaseM": "枝下高 m",
                   "crownCover": "树冠投影覆盖度（株数 × 单株冠幅面积，上限 1）", "relativeSoilWater": "可用水 / 最大可用水（0–1）→ PixelEB 土壤水分的相对量",
                   "cab": "叶绿素 a+b μg/cm²（按功能型的典型值）", "vcmax25": "Vcmax25 μmol m⁻² s⁻¹（按功能型的典型值）",
                   "cdm": "叶片干物质 g/cm²（= 1 / 3-PG 比叶面积）", "cw": "等效水厚 cm（Cdm × 功能型含水比）", "prospectN": "PROSPECT 叶片结构参数 N"},
        "states": states}, "给 STREAM 引擎的逐月林分结构与叶片参数（LAI、株数、树高、冠幅、冠长、覆盖度、相对土壤水、Cab、Vcmax25、Cdm、Cw、N）")
    last = rows[-1]
    years = {}
    for r in rows[1:]:
        y = years.setdefault(r["year"], {"gpp": 0.0, "npp": 0.0, "et": 0.0, "months": 0})
        y["gpp"] += r.get("gpp") or 0.0
        y["npp"] += r.get("npp") or 0.0
        y["et"] += r.get("evapotranspiration_mm") or 0.0
        y["months"] += 1
    ctx.result.update({
        "model": "3-PG", "modelDetail": "STREAM 植被生长模块 · 森林分支：3-PG（3-PGpjs 生理过程 + 3-PGmix 异速关系），StreamStudio 实现", "species": key,
        "functionalType": ftype, "leafTraits": traits,
        "speciesTitle": library["species"][key]["title"], "parameterSource": source, "weatherStep": weather_step,
        "simulatedPeriod": [f"{rows[0]['year']}-{rows[0]['month']:02d}", f"{last['year']}-{last['month']:02d}"], "months": len(rows),
        "initial": {"age": age, "stemsPerHa": stems, "foliage": rows[0]["biom_foliage"], "stem": rows[0]["biom_stem"],
                    "root": rows[0]["biom_root"]},
        "final": {k: last[k] for k in ("age", "stems_ha", "dbh_cm", "height_m", "crown_width_m", "crown_length_m", "lai", "volume_m3_ha",
                                       "biom_stem", "biom_foliage", "biom_root")},
        "annual": [{"year": y, "gppTHa": round(v["gpp"], 4), "nppTHa": round(v["npp"], 4), "evapotranspirationMm": round(v["et"], 2),
                    "months": v["months"]} for y, v in sorted(years.items())],
        "parameters": params, "weather": str(weather_path),
    })


# ---------------------------------------------------------------------------
# 果园（STREAM 植被生长模块 · 果园分支）
# ---------------------------------------------------------------------------
_ORCHARD_RASTER_INPUTS = ("cover", "treeHeight", "crownDiameter", "wiltingPoint", "fieldCapacity", "saturation", "rootingDepthCm",
                          "initialWaterFraction", "rueScale", "mask")
_ORCHARD_RASTER_PRODUCTS = (
    ("lai", "lai.tif", "叶面积指数（地面尺度）m²/m²"),
    ("lai_dead", "lai_senescent.tif", "枯叶面积指数（未脱落部分）"),
    ("sm", "soil_moisture.tif", "根区体积含水量 m³/m³"),
    ("fruit_fresh", "fruit_fresh.tif", "树上鲜果重 kg/ha（采收后归零）"),
    ("cab", "cab.tif", "叶绿素 a+b μg/cm²"),
    ("vcmax25", "vcmax25.tif", "Vcmax25 μmol m⁻² s⁻¹"),
    ("stage", "stage.tif", "状态码：0 休眠、1 萌芽-盛花、2 果实发育、3 采收后、4 落叶、5 计算失败"),
)
STATE_FIELDS_ORCHARD = {
    "lai": "叶面积指数（地面尺度）→ PixelRT/PixelEB 的 LAI；树冠内 LAI = lai / cover", "laiSenescent": "枯叶面积指数（未脱落部分）",
    "woodyAreaIndex": "枝干面积指数（地面尺度）", "cover": "树冠投影覆盖度 → 三维果树数量与冠幅、像元的植被覆盖度",
    "treeHeightM": "树高 m", "crownDiameterM": "冠幅 m", "soilMoisture": "根区体积含水量 m³/m³", "waterStress": "实际 / 潜在蒸腾（1 为无胁迫）",
    "stage": "物候状态（休眠、萌芽-盛花、果实发育、采收后、落叶）", "fruitFreshKgHa": "树上鲜果重 kg/ha（三维果实可按此布置）",
    "cab": "叶绿素 a+b μg/cm²", "vcmax25": "Vcmax25 μmol m⁻² s⁻¹", "cdm": "叶片干物质 g/cm²（= 1 / 比叶面积）", "cw": "等效水厚 cm",
    "prospectN": "PROSPECT 叶片结构参数 N",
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
    states = [{"date": r["date"], "stage": r["stage"], "stageName": r["stage_name"], "dvs": r["dvs"], "lai": r["lai"], "laiSenescent": r["lai_senescent"],
               "woodyAreaIndex": r["woody_area_index"], "cover": r["cover"], "treeHeightM": r["tree_height_m"], "crownDiameterM": r["crown_diameter_m"],
               "soilMoisture": r["soil_moisture"], "waterStress": r["water_stress"], "fruitFreshKgHa": r["fruit_fresh_kg_ha"], "cab": r["cab"],
               "vcmax25": r["vcmax25"], "cdm": r["cdm"], "cw": r["cw"], "prospectN": r["prospect_n"]} for r in rows]
    _write_json(ctx, "stream_states.json", {
        "kind": "stream-growth-states", "schemaVersion": 2, "model": "STREAM-orchard", "orchard": info["orchardKey"], "timeStep": "day",
        "leafHabit": info["leafHabit"], "fields": STATE_FIELDS_ORCHARD, "seasons": seasons, "states": states},
        "给 STREAM 引擎的逐日果园状态（LAI、枝干面积、覆盖度、树高、冠幅、土壤水分、物候、鲜果、Cab、Vcmax25、Cdm、Cw、N）")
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
