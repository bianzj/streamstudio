# -*- coding: utf-8 -*-
"""STREAM 植被生长模块 · 草地分支（多年生草本与灌丛；StreamStudio 自有，2026-12-08）。

逐日、逐像元向量化（numpy），可连续多年；与作物、果园分支共用根区水桶（soilwater）与 FAO-56 参考蒸散。

| 部分 | 做法 |
|---|---|
| 物候 | 每年 1 月 1 日（南半球 7 月 1 日）起累计 > TBASE 的积温，到 GDD_GREEN 返青；8 月起（南半球 2 月起）日长短于 DL_SEN、或最低气温低于 T_SEN、或返青后积温超过 GDD_SEN_MAX 时进入枯黄；绿叶 LAI 低于 0.05 进入休眠 |
| 返青 | 根与储藏库（WRES）把一部分（FRES_GREEN）转成新叶，返青时 LAI = min(LAI_GREEN0, 储藏 × FRES_GREEN × SLA) |
| 碳来源 | 光能利用率：0.5 × 辐射 × (1 − e^(−K·LAI)) × RUE × 白天温度、CO2、水分修正 × 管理系数 |
| 分配 | 绿叶 FL、其余进根与储藏库；枯黄期全部进储藏库 |
| 衰老 | 叶片相对死亡率取发育老化 RDR_AGE、遮荫（LAI > LAICR）、水分胁迫 RDRWS、枯黄期 RDR_SEN 中的最大值；枯叶以 KDET 倒伏分解（立枯物影响遥感：枯叶 LAI） |
| 管理 | 放牧：每天取食绿叶的 GRAZE 比例；刈割：在给定日期把绿叶割到 LAI_CUT（城市草坪缺省每 15 天一次） |
| 灌丛 | 常绿部分 LAI_EVERGREEN（休眠期保留）、枝干面积 WAI、固定高度 HEIGHT_WOODY |
| 结构与生化（经验） | 草层高度 = HMAX × min(1, 地上生物量 / W_HMAX)^0.5（灌丛为固定高度）；覆盖度 = 1 − e^(−0.5·(LAI + 0.5·(枯叶 + 枝干)))；Cab、Vcmax25 随返青上升、随枯黄下降；Cdm = 1 / SLA；Cw = Cdm × CW_RATIO × 水分修正 |

状态码：0 休眠、1 返青-生长、2 枯黄、5 计算失败。单个格点出现非有限值只让该格点失败。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .atmosphere import ATMOSPHERE_CO2_PPM, day_length, et0_fao56
from .cropgrow import DailyForcing, afgen
from .soilwater import Bucket

DATA = Path(__file__).with_name("data") / "grass_parameters.json"
DORMANT, GROWING, SENESCING, FAILED = 0, 1, 2, 5
STAGE_NAMES = {DORMANT: ("dormant", "休眠"), GROWING: ("green-growth", "返青-生长"), SENESCING: ("senescence", "枯黄"),
               FAILED: ("failed", "计算失败")}


# 合并内置与外部草地类型库，同名外部条目优先。
def load_library(extra: str | dict | None = None) -> dict:
    library = json.loads(DATA.read_text(encoding="utf-8"))
    if extra:
        data = json.loads(Path(extra).read_text(encoding="utf-8-sig")) if isinstance(extra, (str, Path)) else extra
        library["grasses"].update(data.get("grasses") or {})
    return library


# 解析草地类型及参数覆盖，将无法采用的覆盖项记入提示。
def resolve(library: dict, name: str | None, overrides: dict | None, notes: list):
    items = library["grasses"]
    key = (name or "").strip().lower().replace(" ", "-").replace("_", "-")
    key = library.get("aliases", {}).get(key, key)
    if key not in items:
        notes.append(("grass-generic", f"草地 / 灌丛类型 {name} 没有标定参数，使用典型草原参数（已有：{', '.join(items)}）"))
        key = "grass-temperate"
    params = json.loads(json.dumps(items[key]))
    if overrides:
        applied, unknown = {}, []
        for k, v in overrides.items():
            if v is None:
                continue
            if k in params:
                params[k] = v
                applied[k] = v
            else:
                unknown.append(k)
        if applied:
            notes.append(("grass-overrides", "已覆盖草地参数：" + "，".join(f"{k} = {v}" for k, v in applied.items())))
        if unknown:
            notes.append(("grass-override-unknown", f"草地参数里没有 {', '.join(unknown)}，覆盖值已忽略"))
    return key, params


# 将草地参数、站点条件和灌溉规则绑定到一批像元。
@dataclass
class GrassSetup:
    params: dict
    n: int
    latitude: float = 40.0
    elevation: float = 50.0
    co2: float = ATMOSPHERE_CO2_PPM  # 2026-12-08 参数统一：原 415，改为 classes.json atmosphere.co2（380）
    water_regime: str = "rainfed"
    smw: np.ndarray | float = 0.10
    smfc: np.ndarray | float = 0.32
    sm0: np.ndarray | float = 0.43
    rooting_depth: np.ndarray | float = 100.0
    initial_water_fraction: np.ndarray | float = 0.8
    rue_scale: np.ndarray | float = 1.0
    grazing: np.ndarray | float | None = None  # 每天取食绿叶的比例；None 用参数 GRAZE
    mowing_doys: tuple = ()  # 刈割日（年内日序）；空时用参数 MOW_INTERVAL（> 0 时生长期每隔这么多天割一次）
    irrigation_events: dict = field(default_factory=dict)
    auto_irrigation_threshold: float = 0.5


RECORD_FIELDS = ("stage", "lai", "lai_dead", "wai", "cover", "height", "sm", "tranrf", "tra", "evs", "et0", "irrigation", "rain",
                 "production", "agb", "green_biomass", "reserve", "cab", "vcmax25", "cdm", "cw", "n_struct")


def simulate(forcing: DailyForcing, setup: GrassSetup, record_days=None, record_all: bool = False, fields=None):
    """运行草地分支（全部气象时段）。返回 records、record_index、seasons（逐年返青 / 枯黄 / 休眠日、峰值 LAI 与地上生物量、生产量）、totals、failed。"""
    p = setup.params
    n = setup.n
    ndays = len(forcing.dates)
    tmean = (forcing.tmin + forcing.tmax) / 2.0
    tday = 0.71 * forcing.tmax + 0.29 * forcing.tmin
    doy = np.array([d.timetuple().tm_yday for d in forcing.dates])
    et0_all = et0_fao56(forcing.tmin, forcing.tmax, forcing.radiation, forcing.vap, forcing.wind, doy, setup.latitude, setup.elevation)
    daylen = day_length(doy, setup.latitude, 0.0)
    rain_all = forcing.rain if forcing.rain is not None else np.zeros(ndays)
    south = setup.latitude < 0

    # 用默认值补齐缺省输入并生成可独立更新的像元向量。
    def arr(v, default=None):
        if v is None:
            v = default
        return np.broadcast_to(np.asarray(v, dtype=float), (n,)).astype(float).copy()

    smw, smfc, sm0 = arr(setup.smw), arr(setup.smfc), arr(setup.sm0)
    rdm = np.minimum(arr(setup.rooting_depth), float(p["RDMCR"]))
    water = Bucket(n, smw=smw, smfc=smfc, sm0=sm0, rd=rdm.copy(), rdm=rdm, initial_fraction=arr(setup.initial_water_fraction),
                   regime=setup.water_regime, sope=float(p.get("SOPE", 10.0)))
    rue_scale = arr(setup.rue_scale)
    graze = np.clip(arr(setup.grazing, p.get("GRAZE", 0.0)), 0.0, 0.2)
    sla = float(p["SLA"]) / 1e4  # m2/kg → ha/kg（LAI = W·SLA/1e4）
    lai_ever = float(p.get("LAI_EVERGREEN", 0.0))
    wai = float(p.get("WAI", 0.0))
    kd = float(p["K"])
    fco2 = 1.0 + float(p["CO2_BETA"]) * math.log(max(setup.co2, 100.0) / 360.0)
    mow_interval = int(p.get("MOW_INTERVAL", 0))
    mow_doys = set(int(d) for d in setup.mowing_doys)

    stage = np.full(n, DORMANT, dtype=np.int8)
    wg = np.full(n, lai_ever / sla if lai_ever > 0 else 0.0)  # 绿叶 kg/ha
    wd = np.zeros(n)  # 立枯物 kg/ha
    wres = np.full(n, float(p["WRES0"]))  # 根与储藏库 kg/ha
    gdd = np.zeros(n)
    gdd_green = np.zeros(n)  # 返青后的积温
    greened = np.zeros(n, dtype=bool)
    last_mow = np.full(n, -10 ** 6)
    failed = np.zeros(n, dtype=bool)
    seasons, current = [], None
    record_set = None if record_all else {int(i) for i in (record_days or []) if 0 <= int(i) < ndays}
    fields = tuple(fields) if fields else RECORD_FIELDS
    rec_index, records = [], {k: [] for k in fields}

    # 新年度重置返青、衰老、休眠日期和生产量、水量等累计值。
    def new_season(year):
        return {"year": year, "greenup": np.full(n, -1), "senescence": np.full(n, -1), "dormancy": np.full(n, -1),
                "lai_max": np.zeros(n), "agb_max": np.zeros(n), "production": np.zeros(n), "tra": np.zeros(n), "rain": np.zeros(n)}

    for t in range(ndays):
        day = forcing.dates[t]
        reset = (day.month == 7 and day.day == 1) if south else (day.month == 1 and day.day == 1)
        if reset or current is None:
            if current is not None:
                seasons.append(current)
            current = new_season(day.year if not south else (day.year if day.month >= 7 else day.year - 1))
            gdd[:] = 0.0
            greened[:] = False
        T, Td = tmean[t], tday[t]
        dteff = max(0.0, T - float(p["TBASE"]))
        gdd += dteff
        # ---------- 返青 ----------
        green = (~greened) & (stage == DORMANT) & (gdd >= float(p["GDD_GREEN"])) & ~failed
        if green.any():
            greened |= green
            current["greenup"][green] = t
            stage[green] = GROWING
            gdd_green[green] = 0.0
            target = float(p["LAI_GREEN0"]) / sla
            transfer = np.minimum(np.maximum(target - wg, 0.0), wres * float(p["FRES_GREEN"]))
            wg = np.where(green, wg + transfer, wg)
            wres = np.where(green, wres - transfer, wres)
        gdd_green = np.where(stage == GROWING, gdd_green + dteff, gdd_green)
        # ---------- 枯黄 ----------
        autumn = (32 <= doy[t] < 182) if south else (doy[t] >= 213)
        trigger = (stage == GROWING) & ((autumn & ((daylen[t] < float(p["DL_SEN"])) | (forcing.tmin[t] < float(p["T_SEN"]))))
                                        | (gdd_green >= float(p["GDD_SEN_MAX"])))
        if trigger.any():
            stage[trigger] = SENESCING
            current["senescence"][trigger] = t
        active = stage != DORMANT
        lai = wg * sla
        # ---------- 水分 ----------
        irr = water.irrigate(active, setup.auto_irrigation_threshold, setup.irrigation_events.get(t, 0.0))
        gai = lai + 0.5 * (wd * sla * float(p.get("DEAD_AREA", 0.5)) + wai)
        ekl = np.exp(-0.75 * kd * gai)
        tramx = float(p["CFET"]) * et0_all[t] * (1.0 - np.exp(-0.75 * kd * lai))
        evsmx = et0_all[t] * ekl
        tra, evs = water.fluxes(et0_all[t], tramx, evsmx, float(p["DEPNR"]), rain_all[t], irr)
        tranrf = np.where(tramx > 0, tra / np.maximum(tramx, 1e-12), 1.0)
        # ---------- 生产与分配 ----------
        f_t = float(afgen(p["RUETEMPTB"], Td))
        prod = np.where(stage == GROWING, float(p["RUE"]) * 0.5 * forcing.radiation[t] * (1.0 - np.exp(-kd * lai)) * f_t * tranrf
                        * rue_scale * fco2 * 10.0, 0.0)
        if lai_ever > 0:  # 常绿灌丛：休眠期常绿部分维持弱光合，只进储藏库
            prod = prod + np.where(stage != GROWING, float(p["RUE"]) * 0.5 * forcing.radiation[t] * (1.0 - np.exp(-kd * lai)) * f_t
                                   * tranrf * rue_scale * fco2 * 10.0 * 0.3, 0.0)
        fl = np.where(stage == GROWING, float(p["FL"]), 0.0)
        wg = wg + prod * fl
        wres = wres + prod * (1.0 - fl) * float(p["RES_EFF"]) - wres * float(p["RES_TURN"])
        # ---------- 衰老、放牧、刈割 ----------
        rdr_age = np.where(stage == GROWING, float(p["RDR_AGE"]), 0.0)
        lai_now = wg * sla
        rdr_shade = np.clip(0.03 * (lai_now - float(p["LAICR"])) / float(p["LAICR"]), 0.0, 0.03)
        rdr_ws = float(p["RDRWS"]) * (1.0 - tranrf) * (stage != DORMANT)
        rdr_sen = np.where(stage == SENESCING, float(p["RDR_SEN"]), 0.0)
        rdr = np.maximum.reduce([rdr_age, rdr_shade, rdr_ws, rdr_sen])
        floor = lai_ever / sla
        dead = np.maximum(wg - floor, 0.0) * rdr
        wg = wg - dead
        wd = wd * (1.0 - float(p["KDET"])) + dead
        grazed = np.where(stage == GROWING, np.maximum(wg - floor, 0.0) * graze, 0.0)
        wg = wg - grazed
        mow = np.zeros(n, dtype=bool)
        if mow_doys:
            mow = (stage == GROWING) & (doy[t] in mow_doys)
        elif mow_interval > 0:
            mow = (stage == GROWING) & (t - last_mow >= mow_interval) & (wg * sla > float(p["LAI_CUT"]) * 1.5)
        if mow.any():
            wg = np.where(mow, np.minimum(wg, float(p["LAI_CUT"]) / sla), wg)
            last_mow = np.where(mow, t, last_mow)
        # 休眠
        sleep = (stage == SENESCING) & (wg * sla < max(0.05, lai_ever + 0.05))
        if sleep.any():
            stage[sleep] = DORMANT
            current["dormancy"][sleep] = t
            wd = np.where(sleep, wd + np.maximum(wg - floor, 0.0), wd)
            wg = np.where(sleep, np.minimum(wg, floor), wg)
        water.update(rain_all[t], tra, evs, irr, np.zeros(n))
        lai = wg * sla
        agb = wg + wd + float(p.get("W_WOODY", 0.0))
        current["lai_max"] = np.maximum(current["lai_max"], lai)
        current["agb_max"] = np.maximum(current["agb_max"], wg + wd)
        current["production"] += prod
        current["tra"] += tra
        current["rain"] += rain_all[t]
        bad = ~(np.isfinite(wg) & np.isfinite(wd) & np.isfinite(wres) & np.isfinite(water.w_root)) & ~failed
        if bad.any():
            failed |= bad
            stage[bad] = FAILED
            wg[bad], wd[bad], wres[bad] = 0.0, 0.0, 0.0
            water.repair(bad)
        if record_all or (record_set is not None and t in record_set):
            rec_index.append(t)
            lai_dead = wd * sla * float(p.get("DEAD_AREA", 0.5))
            leafy = lai > 0
            maturity = np.where(stage == GROWING, np.clip(gdd_green / max(float(p["GDD_MATURE"]), 1.0), 0.0, 1.0), 1.0)
            sen_frac = np.where(stage == SENESCING, np.clip(lai_dead / np.maximum(lai + lai_dead, 1e-6), 0.0, 1.0), 0.0)
            leaf_state = (0.6 + 0.4 * maturity) * (1.0 - 0.7 * sen_frac)
            if p.get("HEIGHT_WOODY"):
                height = np.full(n, float(p["HEIGHT_WOODY"]))
            else:
                height = float(p["HMAX"]) * np.sqrt(np.clip((wg + wd) / float(p["W_HMAX"]), 0.0, 1.0))
            cdm = np.where(leafy, 1.0 / (float(p["SLA"]) * 10.0), np.nan)
            vals = {
                "stage": stage.astype(float), "lai": lai, "lai_dead": lai_dead, "wai": np.full(n, wai),
                "cover": 1.0 - np.exp(-0.5 * (lai + 0.5 * (lai_dead + wai))), "height": height, "sm": water.sm, "tranrf": tranrf,
                "tra": tra, "evs": evs, "et0": np.full(n, et0_all[t]), "irrigation": irr, "rain": np.full(n, rain_all[t]), "production": prod,
                "agb": agb, "green_biomass": wg, "reserve": wres,
                "cab": np.where(leafy, float(p["CABMAX"]) * leaf_state, np.nan),
                "vcmax25": np.where(leafy, float(p["VCMAX25"]) * leaf_state, np.nan), "cdm": cdm,
                "cw": cdm * float(p["CW_RATIO"]) * (0.75 + 0.25 * tranrf), "n_struct": np.where(leafy, float(p["PROSPECT_N"]), np.nan),
            }
            for k in fields:
                v = np.asarray(vals[k], dtype=np.float32).copy()
                v[failed] = np.nan
                records[k].append(v)
    if current is not None:
        seasons.append(current)
    return {"records": {k: np.array(v) for k, v in records.items()}, "record_index": rec_index, "seasons": seasons,
            "totals": water.totals, "failed": failed, "fco2": fco2}


# 将阶段码映射为标识和中文名称，越界时明确标为未知。
def stage_name(code: int) -> tuple[str, str]:
    return STAGE_NAMES.get(int(code), ("unknown", "未知"))


# 将各生长季的事件索引转换为日期，整理季节统计。
def season_dates(seasons, dates, i=0):
    out = []
    for s in seasons:
        row = {"year": s["year"]}
        for k in ("greenup", "senescence", "dormancy"):
            v = int(s[k][i])
            row[k] = dates[v] if v >= 0 else None
        row["lai_max"] = float(s["lai_max"][i])
        row["agb_max_kg_ha"] = float(s["agb_max"][i])
        row["production_kg_ha"] = float(s["production"][i])
        row["transpiration_mm"] = float(s["tra"][i])
        row["rain_mm"] = float(s["rain"][i])
        out.append(row)
    return out
