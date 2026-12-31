# -*- coding: utf-8 -*-
"""作物生长入口：STREAM 植被生长模块作物分支（cropgrow）的点模式与栅格（逐像元）模式。

只做组装、降级与输出整理；算法在 cropgrow。降级顺序（健壮优先）：
1. 正常运行；2. 水量平衡出错时按无水分限制（potential）重跑并标注；3. 仍出错才失败。
个别格点出错只让该格点失败（cropgrow 内处理），其余格点照常输出。
"""
from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, field

import numpy as np

from . import checkpoint, cropgrow
from .atmosphere import ATMOSPHERE_CO2_PPM
from .soils import SOIL_TEXTURES

STATE_COLUMNS = (
    "date", "stage", "stage_name", "dvs", "lai", "lai_senescent", "stem_area_index", "ear_area_index", "green_area_index", "cover", "canopy_height_m",
    "soil_moisture", "water_stress", "rooting_depth_cm", "transpiration_mm", "soil_evaporation_mm", "et0_mm", "irrigation_mm", "rain_mm",
    "leaf_green_kg_ha", "leaf_dead_kg_ha", "stem_kg_ha", "storage_kg_ha", "root_kg_ha", "above_ground_kg_ha",
    "cab", "vcmax25", "cdm", "cw", "prospect_n",
)
_RECORD_TO_COLUMN = {
    "dvs": "dvs", "lai": "lai", "lai_dead": "lai_senescent", "sai": "stem_area_index", "eai": "ear_area_index", "gai": "green_area_index", "cover": "cover",
    "height": "canopy_height_m", "sm": "soil_moisture", "tranrf": "water_stress", "rd": "rooting_depth_cm", "tra": "transpiration_mm",
    "evs": "soil_evaporation_mm", "et0": "et0_mm", "irrigation": "irrigation_mm", "rain": "rain_mm", "wlvg": "leaf_green_kg_ha",
    "wlvd": "leaf_dead_kg_ha", "wst": "stem_kg_ha", "wso": "storage_kg_ha", "wrt": "root_kg_ha", "tagp": "above_ground_kg_ha",
    "cab": "cab", "vcmax25": "vcmax25", "cdm": "cdm", "cw": "cw", "n_struct": "prospect_n",
}


# 集中描述品种、农事日期、环境条件和可覆盖的模型参数。
@dataclass
class CropConfig:
    crop: str
    start_date: dt.date
    start_type: str | None = None  # sowing | emergence；None 按作物缺省（水稻为移栽 = emergence）
    harvest_date: dt.date | None = None
    harvest_delay: int = 3
    max_duration: int = 330
    latitude: float = 35.0
    longitude: float = 0.0
    elevation: float = 50.0
    soil_texture: str = "medium"
    soil_overrides: dict = field(default_factory=dict)  # SMW / SMFCF / SM0
    rooting_depth_cm: float = 120.0
    initial_water_fraction: float = 0.8
    water_regime: str | None = None  # rainfed | irrigated | paddy | potential；None 按作物缺省
    irrigation_events: dict = field(default_factory=dict)  # date -> mm
    auto_irrigation_threshold: float = 0.65
    rue_scale: float = 1.0
    co2: float = ATMOSPHERE_CO2_PPM  # 2026-12-08 参数统一：原 415，改为 classes.json atmosphere.co2（380）
    overrides: dict = field(default_factory=dict)
    library_extra: str | dict | None = None
    canopy_capacity: float | None = None
    root_observations: dict = field(default_factory=dict)


# 汇集模型标识、逐日状态与汇总信息，必要时附带可续算的日末断点。
@dataclass
class CropResult:
    model: str
    model_detail: str
    rows: list
    summary: dict
    notes: list = field(default_factory=list)  # [(code, message)]
    info: dict = field(default_factory=dict)
    resumed_from: dt.date | None = None
    checkpoint: dict | None = None


# 只接受能转换为有限浮点数的值，否则返回 None。
def _finite(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def prepare(daily, cfg: CropConfig, notes: list):
    """解析作物参数、土壤、水分管理与日期，返回 (作物键, 参数, 气象, CropSetup 的关键字参数)。"""
    library = cropgrow.load_crop_library(cfg.library_extra)
    key, params = cropgrow.resolve_crop(library, cfg.crop, cfg.overrides, notes)
    start_type = cfg.start_type or params.get("START_TYPE", "sowing")
    if cfg.start_date < daily.dates[0]:
        raise ValueError(f"气象数据从 {daily.dates[0]} 开始，晚于{('播种' if start_type == 'sowing' else '出苗 / 移栽')}日期 {cfg.start_date}")
    if cfg.start_date > daily.dates[-1] or (cfg.start_date == daily.dates[-1] and cfg.canopy_capacity is None):
        raise ValueError(f"气象数据（{daily.dates[0]}–{daily.dates[-1]}）不覆盖{('播种' if start_type == 'sowing' else '出苗 / 移栽')}日期 {cfg.start_date} 之后的时段")
    texture = SOIL_TEXTURES.get(cfg.soil_texture)
    if texture is None:
        notes.append(("soil-texture-unknown", f"未知土壤质地 {cfg.soil_texture}，按 medium"))
        texture = SOIL_TEXTURES["medium"]
    soil = {**texture, **{k: v for k, v in cfg.soil_overrides.items() if v is not None}}
    if not soil["SMW"] < soil["SMFCF"] < soil["SM0"]:
        notes.append(("soil-invalid", f"土壤水分常数不满足 凋萎点 < 田间持水量 < 饱和（{soil}），改用 medium 质地"))
        soil = dict(SOIL_TEXTURES["medium"])
    regime = cfg.water_regime or params.get("WATER_REGIME", "rainfed")
    if regime not in cropgrow.WATER_REGIMES:
        notes.append(("water-regime-unknown", f"未知水分管理 {regime}，按 rainfed"))
        regime = "rainfed"
    if regime == "rainfed" and daily.rain is None:
        notes.append(("no-rain-potential", "气象里没有降水，按无水分限制（potential）运行；土壤水分、水分胁迫不输出"))
        regime = "potential"
    if regime == "irrigated" and daily.rain is None:
        notes.append(("no-rain-irrigated", "气象里没有降水，按无降水计算，水分全靠自动灌溉补充"))
    events = {}
    for day, mm in (cfg.irrigation_events or {}).items():
        if cfg.canopy_capacity is not None and day > daily.dates[-1]:
            continue  # 滚动推进时未来管理事件留给预测段
        if day in daily.dates:
            events[daily.dates.index(day)] = events.get(daily.dates.index(day), 0.0) + float(mm)
        else:
            notes.append(("irrigation-outside", f"灌溉日期 {day} 不在气象时段内，已忽略"))
    if events and regime not in ("rainfed", "irrigated"):
        notes.append(("irrigation-ignored", f"水分管理为 {regime}，定时灌溉不起作用"))
    harvest_index = None
    if cfg.harvest_date:
        if cfg.canopy_capacity is not None and cfg.harvest_date > daily.dates[-1]:
            harvest_index = (cfg.harvest_date - daily.dates[0]).days
        elif cfg.harvest_date in daily.dates:
            harvest_index = daily.dates.index(cfg.harvest_date)
        else:
            notes.append(("harvest-outside", f"收获日期 {cfg.harvest_date} 不在气象时段内，按成熟后 {cfg.harvest_delay} 天收获"))
    available = (daily.dates[-1] - cfg.start_date).days
    if available < cfg.max_duration and cfg.canopy_capacity is None:
        notes.append(("weather-short", f"气象数据只到 {daily.dates[-1]}；生长季若未结束，结果是截至该日的状态"))
    kwargs = dict(params=params, start_type=start_type, harvest_index=harvest_index, harvest_delay=cfg.harvest_delay,
                  max_duration=cfg.max_duration, latitude=cfg.latitude, elevation=cfg.elevation, co2=cfg.co2, water_regime=regime,
                  smw=soil["SMW"], smfc=soil["SMFCF"], sm0=soil["SM0"], rooting_depth_soil=cfg.rooting_depth_cm,
                  initial_water_fraction=cfg.initial_water_fraction, rue_scale=cfg.rue_scale, irrigation_events=events,
                  auto_irrigation_threshold=cfg.auto_irrigation_threshold)
    return key, params, cropgrow.DailyForcing.from_weather(daily), kwargs, soil


def simulate_robust(forcing, kwargs: dict, n: int, start_index, notes: list, **record):
    """运行；水量平衡出错时按无水分限制重跑并标注。返回 (结果, 实际的水分管理)。"""
    try:
        return cropgrow.simulate(forcing, cropgrow.CropSetup(n=n, start_index=start_index, **kwargs), **record), kwargs["water_regime"]
    except Exception as exc:  # noqa: BLE001
        if kwargs["water_regime"] == "potential":
            raise
        notes.append(("water-balance-failed", f"水量平衡计算出错（{type(exc).__name__}: {exc}），改按无水分限制运行"))
        fallback = {**kwargs, "water_regime": "potential"}
        return cropgrow.simulate(forcing, cropgrow.CropSetup(n=n, start_index=start_index, **fallback), **record), "potential"


# 将事件索引还原为日期，负索引代表事件尚未发生。
def _dates(daily, index):
    return daily.dates[index] if index >= 0 else None


_POINT_MODEL = "growth.crop.point.v1"


# 为续算生成输入指纹，允许同一历史状态使用不同的未来驱动。
def _inputs_hash(forcing, cfg, key, kwargs, first, last):
    # 只冻结已发生的气象与灌溉；未来驱动可替换，也可从同一断点分叉。
    inputs = dict(kwargs, crop=key, longitude=cfg.longitude, startDate=cfg.start_date.isoformat())
    harvest = inputs.pop("harvest_index")
    inputs["harvestDate"] = None if harvest is None else cfg.harvest_date.isoformat()
    if "root_observations" in inputs:
        inputs["root_observations"] = {day.isoformat(): value for day, value in kwargs["root_observations"].items()
                                       if cfg.start_date <= day <= forcing.dates[last]}
    inputs["irrigation_events"] = {forcing.dates[i].isoformat(): mm for i, mm in kwargs["irrigation_events"].items() if first <= i <= last}
    inputs["weather"] = {k: None if v is None else v[first:last + 1].tolist()
                         for k, v in vars(forcing).items() if k != "dates"}
    return checkpoint.digest(inputs)


def run_point(daily, cfg: CropConfig, *, stop_date=None, checkpoint_in=None) -> CropResult:
    """stop_date 含当天；恢复时只输出新日期，摘要仍按整季累计。气象需覆盖播种日起的历史。"""
    notes = list(daily.notes)
    key, params, forcing, kwargs, soil = prepare(daily, cfg, notes)
    model = _POINT_MODEL
    if cfg.canopy_capacity is not None:
        model = "twin.crop.point.v1"
        accepted = {d: v for d, v in cfg.root_observations.items() if 0 <= v <= soil["SM0"]}
        if len(accepted) != len(cfg.root_observations):
            notes.append(("soil-observation-range", "根区含水量超出 0 至饱和范围，已跳过相应观测"))
        kwargs.update(canopy_capacity=cfg.canopy_capacity, root_observations=accepted)
    start_index = daily.dates.index(cfg.start_date)
    if stop_date is not None and stop_date < cfg.start_date:
        raise ValueError("stopDate 不能早于 startDate")
    if stop_date is not None and stop_date > daily.dates[-1]:
        notes.append(("stop-after-weather", f"气象只到 {daily.dates[-1]}，按可用日期推进"))
    stop = daily.dates.index(stop_date) if stop_date is not None and stop_date <= daily.dates[-1] else None
    options = dict(record_all=True, stop_index=stop, capture=stop_date is not None or checkpoint_in is not None)
    start = np.array([start_index])
    resumed_from = None
    result = None
    if checkpoint_in is not None:
        try:
            if isinstance(checkpoint_in, dict):  # 来自同进程已校验的历史或刚算出的实况，预测不依赖写盘成功
                if checkpoint_in.get("model") != model:
                    raise checkpoint.CheckpointError("模型不匹配")
                day, signature, state = checkpoint_in["day"], checkpoint_in["inputs_hash"], checkpoint_in["state"]
            else:
                day, signature, state = checkpoint.load(checkpoint_in, model=model)
            last = daily.dates.index(day)
            if day < cfg.start_date or signature != _inputs_hash(forcing, cfg, key, kwargs, start_index, last):
                raise checkpoint.CheckpointError("作物、配置或断点前的气象与灌溉不一致")
            setup = cropgrow.CropSetup(n=1, start_index=start, **kwargs)
            result = cropgrow.simulate(forcing, setup, restart=(last, state), **options)
            resumed_from = day
            regime = setup.water_regime
        except (OSError, ValueError, KeyError, TypeError, RecursionError, ArithmeticError) as exc:
            notes.append(("checkpoint-recomputed", f"断点不可用（{exc}），已从播种或出苗日重新计算"))
    if result is None:
        # 丢弃所有恢复状态再走原降级路径，避免混合两种水分管理的累计量。
        result, regime = simulate_robust(forcing, kwargs, 1, start, notes, **options)
    rec = result["records"]
    rows = []
    harvest = int(result["events"]["harvest"][0])
    for i, t in enumerate(result["record_index"]):
        if t < start_index:
            continue
        stage = int(rec["stage"][i][0]) if np.isfinite(rec["stage"][i][0]) else cropgrow.FAILED
        dvs = _finite(rec["dvs"][i][0])
        skey, sname = cropgrow.stage_name(params, stage, dvs if dvs is not None else 0.0)
        row = {"date": daily.dates[t], "stage": skey, "stage_name": sname}
        for rk, col in _RECORD_TO_COLUMN.items():
            row[col] = _finite(rec[rk][i][0])
        if result["canopy_rows"]:
            row.update({k: _finite(v) for k, v in result["canopy_rows"][i].items()})
            row["observed_root_moisture"] = kwargs["root_observations"].get(row["date"])
        rows.append(row)
        if harvest >= 0 and t >= harvest:
            break
    if not rows:
        raise RuntimeError("没有产生作物状态（气象不覆盖生长季）")
    ev = {k: _dates(daily, int(v[0])) for k, v in result["events"].items()}
    if result["failed"][0]:
        notes.append(("cell-failed", "计算中出现非有限值，作物在该日之后的状态无效"))
    yield_dm = _finite(result["yield"][0])
    tagp = float(result["tagp_max"][0])
    moisture = float(params.get("YIELD_MOISTURE", 0.13))
    summary = {
        "key_dates": {"emergence": ev["emergence"], "anthesis": ev["anthesis"], "maturity": ev["maturity"], "harvest": ev["harvest"]},
        "yield_kg_ha": yield_dm, "yield_standard_moisture_kg_ha": yield_dm / (1 - moisture) if yield_dm is not None else None,
        "standard_moisture": moisture, "tagp_kg_ha": tagp, "lai_max": _finite(result["final"]["lai_max"][0]),
        "harvest_index": (yield_dm / tagp) if (yield_dm and tagp) else None,
        "product": ({"name": params.get("PRODUCT_NAME", "产品"), "fraction": float(params["PRODUCT_FRACTION"]),
                     "yield_kg_ha": yield_dm / (1 - moisture) * float(params["PRODUCT_FRACTION"]) if yield_dm is not None else None}
                    if params.get("PRODUCT_FRACTION") else None),
        "transpiration_total_mm": _finite(result["totals"]["tra"][0]), "soil_evaporation_total_mm": _finite(result["totals"]["evs"][0]),
        "irrigation_total_mm": _finite(result["totals"]["irrigation"][0]), "rain_total_mm": _finite(result["totals"]["rain"][0]),
    }
    info = {"cropKey": key, "cropTitle": params.get("title", key), "pathway": params.get("PATHWAY"), "waterRegime": regime,
            "startType": kwargs["start_type"], "soil": soil, "co2Factor": result["fco2"], "parameters": params}
    saved = None
    if result["checkpoint"] is not None:
        try:
            signature = _inputs_hash(forcing, cfg, key, dict(kwargs, water_regime=regime), start_index, result["record_index"][-1])
            saved = dict(model=model, day=rows[-1]["date"], inputs_hash=signature, state=result["checkpoint"])
        except (TypeError, ValueError) as exc:
            notes.append(("checkpoint-skipped", f"无法计算断点输入指纹（{exc}），仅保留逐日结果"))
    return CropResult("STREAM", "STREAM 植被生长模块 · 作物分支（光能利用率 + WOFOST 物候与分配 + LINTUL 衰老）",
                      rows, summary, notes, info, resumed_from, saved)


def run_cells(daily, cfg: CropConfig, n: int, *, start_offset=None, smw=None, smfc=None, sm0=None, rooting_depth=None,
              initial_water_fraction=None, rue_scale=None, output_dates=None, interval_days: int = 10,
              fields=("stage", "dvs", "lai", "lai_dead", "gai", "cover", "height", "sm", "cab", "vcmax25")):
    """栅格（逐像元）模式：n 个格点共用气象，各格点可有不同的播种偏移（天）、土壤水分常数、可扎根深度、初始水分、管理系数。
    各数组里的 NaN 用 cfg 的缺省值。返回 dict：result（cropgrow.simulate 的结果）、record_dates、params、key、regime、notes、info。"""
    notes = list(daily.notes)
    key, params, forcing, kwargs, soil = prepare(daily, cfg, notes)
    base = daily.dates.index(cfg.start_date)
    last = len(daily.dates) - 1

    # 将可选输入扩展到全部有效像元，并为异常值提供后备值。
    def fill(values, default):
        if values is None:
            return np.full(n, float(default))
        v = np.asarray(values, dtype=float).reshape(-1)
        bad = ~np.isfinite(v)
        if bad.any():
            v = np.where(bad, float(default), v)
        return v

    offset = np.round(fill(start_offset, 0.0)).astype(int)
    start_index = base + offset
    clipped = (start_index < 0) | (start_index >= last)
    if clipped.any():
        notes.append(("sowing-offset-clipped", f"{int(clipped.sum())} 个像元的播种偏移超出气象时段，已按 startDate 处理"))
        start_index = np.where(clipped, base, start_index)
    cell_smw, cell_smfc, cell_sm0 = fill(smw, soil["SMW"]), fill(smfc, soil["SMFCF"]), fill(sm0, soil["SM0"])
    bad_soil = ~((cell_smw < cell_smfc) & (cell_smfc < cell_sm0))
    if bad_soil.any():
        notes.append(("soil-invalid-cells", f"{int(bad_soil.sum())} 个像元的土壤水分常数不满足 凋萎点 < 田间持水量 < 饱和，改用缺省质地"))
        cell_smw = np.where(bad_soil, soil["SMW"], cell_smw)
        cell_smfc = np.where(bad_soil, soil["SMFCF"], cell_smfc)
        cell_sm0 = np.where(bad_soil, soil["SM0"], cell_sm0)
    kwargs.update(smw=cell_smw, smfc=cell_smfc, sm0=cell_sm0,
                  rooting_depth_soil=np.clip(fill(rooting_depth, cfg.rooting_depth_cm), 10.0, 300.0),
                  initial_water_fraction=np.clip(fill(initial_water_fraction, cfg.initial_water_fraction), 0.0, 1.0),
                  rue_scale=np.clip(fill(rue_scale, cfg.rue_scale), 0.0, 3.0))
    if output_dates:
        record = []
        for day in output_dates:
            if day in daily.dates:
                record.append(daily.dates.index(day))
            else:
                notes.append(("output-date-outside", f"输出日期 {day} 不在气象时段内，已忽略"))
        if not record:
            raise ValueError("outputDates 里没有落在气象时段内的日期")
    else:
        end = min(last, int(start_index.max()) + int(cfg.max_duration))
        record = list(range(int(start_index.min()), end + 1, max(1, int(interval_days))))
    result, regime = simulate_robust(forcing, kwargs, n, start_index, notes, record_days=record, fields=fields)
    info = {"cropKey": key, "cropTitle": params.get("title", key), "pathway": params.get("PATHWAY"), "waterRegime": regime,
            "startType": kwargs["start_type"], "soil": soil, "co2Factor": result["fco2"]}
    return {"result": result, "record_dates": [daily.dates[t] for t in result["record_index"]], "params": params, "key": key,
            "regime": regime, "notes": notes, "info": info}
