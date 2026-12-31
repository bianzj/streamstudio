# -*- coding: utf-8 -*-
"""STREAM 植被生长模块 · 果园分支（StreamStudio 自有，2026-12-08）。

多年生果树：木质结构（树高、冠幅、覆盖度、枝干面积）按经营水平给定、年内不变（整形修剪维持）；冠层与果实逐年循环。
逐日、逐像元向量化（numpy），可连续跑多年；与作物分支共用根区水桶（soilwater）与 FAO-56 参考蒸散。

| 部分 | 做法 |
|---|---|
| 物候 | 每年 1 月 1 日（南半球 7 月 1 日）起累计 > TBASE_BUD 的积温（有效温度上限 TEFFMX），达到 GDD_BUD 萌芽（常绿果树为春梢萌发）；萌芽后 DVS 0 → 1（盛花，积温 TSUM1）→ 2（果实成熟，TSUM2）；成熟即采收，但限定在 HARVEST_EARLIEST–HARVEST_LATEST（年内日序）之间，也可给固定采收日 |
| 叶面积 | 落叶果树：萌芽后按积温 GDD_LEAF 扩展到 LAIMAX，扩展受水分胁迫折减；9 月起日长短于 DL_FALL 或最低气温低于 T_FROST 时开始落叶（相对速率 RDR_FALL），LAI < 0.05 进入休眠。常绿果树：平时为 LAIMAX，春梢新叶按 GDD_LEAF 展开（LAI 暂时升到 (1 + LEAF_TURNOVER) × LAIMAX），盛花后 30 天内老叶按 LEAF_TURNOVER 脱落 |
| 碳来源 | 光能利用率：0.5 × 辐射 × 覆盖度 × (1 − e^(−K·LAI/覆盖度))（成行树冠的聚集）× RUE × 白天温度、CO2、水分修正 × 管理系数 |
| 果实 | 盛花后按 FRTB_FRUIT(DVS) 把当天干物质分给果实，按 CVO_REL 折算；成熟（DVS = 2）或给定采收日时采收；鲜果产量 = 果实干重 / FRUIT_DM |
| 水分 | 根区水桶（根深固定为可扎根深度），蒸腾随冠层（叶 + 枝干）而变；干旱加速落叶（RDRWS） |
| 生化（经验） | Cab、Vcmax25 随新叶成熟上升、随落叶下降；Cdm = 1 / 比叶面积；Cw = Cdm × CW_RATIO × 水分修正 |

状态码：0 休眠、1 萌芽-盛花、2 果实发育、3 采收后、4 落叶、5 计算失败。单个格点出现非有限值只让该格点失败。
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

DATA = Path(__file__).with_name("data") / "orchard_parameters.json"
DORMANT, LEAFING, FRUITING, POSTHARVEST, LEAFFALL, FAILED = 0, 1, 2, 3, 4, 5
STAGE_NAMES = {DORMANT: ("dormant", "休眠"), LEAFING: ("budburst-bloom", "萌芽-盛花"), FRUITING: ("fruit-growth", "果实发育"),
               POSTHARVEST: ("post-harvest", "采收后"), LEAFFALL: ("leaf-fall", "落叶"), FAILED: ("failed", "计算失败")}


# 在内置果园库上合并外部品种，允许替换同名条目。
def load_library(extra: str | dict | None = None) -> dict:
    library = json.loads(DATA.read_text(encoding="utf-8"))
    if extra:
        data = json.loads(Path(extra).read_text(encoding="utf-8-sig")) if isinstance(extra, (str, Path)) else extra
        library["orchards"].update(data.get("orchards") or {})
    return library


# 选择果园品种并应用有效覆盖，忽略的覆盖项会写入提示。
def resolve(library: dict, name: str | None, overrides: dict | None, notes: list):
    items = library["orchards"]
    key = (name or "").strip().lower().replace(" ", "-").replace("_", "-")
    key = library.get("aliases", {}).get(key, key)
    if key not in items:
        fallback = "generic-evergreen" if key in library.get("evergreen", []) else "generic-deciduous"
        notes.append(("orchard-generic", f"果树 {name} 没有标定参数，使用通用{'常绿' if 'evergreen' in fallback else '落叶'}果树参数"
                                         f"（已标定：{', '.join(k for k in items if not k.startswith('generic'))}）"))
        key = fallback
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
            notes.append(("orchard-overrides", "已覆盖果树参数：" + "，".join(f"{k} = {v}" for k, v in applied.items())))
        if unknown:
            notes.append(("orchard-override-unknown", f"果树参数里没有 {', '.join(unknown)}，覆盖值已忽略"))
    return key, params


# 集中保存果树参数、站点环境和一批像元的供水方案。
@dataclass
class OrchardSetup:
    params: dict
    n: int
    latitude: float = 35.0
    elevation: float = 50.0
    co2: float = ATMOSPHERE_CO2_PPM  # 2026-12-08 参数统一：原 415，改为 classes.json atmosphere.co2（380）
    water_regime: str = "rainfed"
    smw: np.ndarray | float = 0.10
    smfc: np.ndarray | float = 0.32
    sm0: np.ndarray | float = 0.43
    rooting_depth: np.ndarray | float = 200.0
    initial_water_fraction: np.ndarray | float = 0.8
    rue_scale: np.ndarray | float = 1.0
    cover: np.ndarray | float | None = None  # 树冠投影覆盖度；None 用参数 COVER
    tree_height: np.ndarray | float | None = None
    crown_diameter: np.ndarray | float | None = None
    harvest_doy: int | None = None  # 每年固定采收日（年内日序）；None 为成熟即采收
    irrigation_events: dict = field(default_factory=dict)  # 气象下标 -> mm
    auto_irrigation_threshold: float = 0.6


RECORD_FIELDS = ("stage", "dvs", "lai", "lai_dead", "wai", "cover", "height", "crown", "sm", "tranrf", "tra", "evs", "et0", "irrigation",
                 "rain", "production", "fruit_dm", "fruit_fresh", "cab", "vcmax25", "cdm", "cw", "n_struct")


def simulate(forcing: DailyForcing, setup: OrchardSetup, record_days=None, record_all: bool = False, fields=None):
    """运行果园分支（全部气象时段）。返回 records、record_index、seasons（逐年事件与产量）、totals、failed。"""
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

    # 将标量或给定数组广播成独立的逐像元输入向量。
    def arr(v, default=None):
        if v is None:
            v = default
        return np.broadcast_to(np.asarray(v, dtype=float), (n,)).copy()

    smw, smfc, sm0 = arr(setup.smw), arr(setup.smfc), arr(setup.sm0)
    cover = np.clip(arr(setup.cover, p["COVER"]), 0.05, 1.0)
    height = arr(setup.tree_height, p["TREE_HEIGHT"])
    crown = arr(setup.crown_diameter, p["CROWN_DIAMETER"])
    wai = float(p["WAI"]) * cover / float(p["COVER"])  # 枝干面积指数随覆盖度按比例
    rue_scale = arr(setup.rue_scale)
    rdm = np.minimum(arr(setup.rooting_depth), float(p["RDMCR"]))
    water = Bucket(n, smw=smw, smfc=smfc, sm0=sm0, rd=rdm.copy(), rdm=rdm, initial_fraction=arr(setup.initial_water_fraction),
                   regime=setup.water_regime, sope=float(p.get("SOPE", 10.0)))
    evergreen = p["LEAF_HABIT"] == "evergreen"
    laimax = float(p["LAIMAX"]) * cover / float(p["COVER"])  # 地面尺度的 LAI 随覆盖度按比例
    tb = float(p["TBASE_BUD"])
    kd = float(p["K"])
    kglob = 0.75 * kd
    fco2 = 1.0 + float(p["CO2_BETA"]) * math.log(max(setup.co2, 100.0) / 360.0)

    stage = np.full(n, POSTHARVEST if evergreen else DORMANT, dtype=np.int8)  # 常绿果树从有叶、无果开始
    gdd_year = np.zeros(n)
    budded = np.zeros(n, dtype=bool)
    dvs = np.full(n, np.nan)
    gdd_leaf = np.zeros(n)
    lai = laimax.copy() if evergreen else np.zeros(n)
    lai_dead = np.zeros(n)
    expand_factor = np.ones(n)  # 水分胁迫对叶面积扩展的累计折减（落叶果树）
    fruit = np.zeros(n)
    failed = np.zeros(n, dtype=bool)
    falling = np.zeros(n, dtype=bool)
    bloom_day = np.full(n, -1)
    seasons = []
    current = None
    record_set = None if record_all else {int(i) for i in (record_days or []) if 0 <= int(i) < ndays}
    fields = tuple(fields) if fields else RECORD_FIELDS
    rec_index, records = [], {k: [] for k in fields}

    # 重置本季各像元的物候事件、生产和水量记录。
    def new_season(year):
        return {"year": year, "budburst": np.full(n, -1), "bloom": np.full(n, -1), "maturity": np.full(n, -1), "harvest": np.full(n, -1),
                "leaffall": np.full(n, -1), "dormancy": np.full(n, -1), "fruit_dm": np.full(n, np.nan), "lai_max": np.zeros(n),
                "production": np.zeros(n), "tra": np.zeros(n), "irrigation": np.zeros(n), "rain": np.zeros(n)}

    # 按输出日记录冠层和果实状态，失败像元以缺测表示。
    def snapshot(t, tranrf, tra, evs, irr, prod):
        rec_index.append(t)
        leafy = lai > 0
        maturity = np.clip(np.where(evergreen, 1.0, gdd_leaf / float(p["GDD_LEAF"])), 0.0, 1.0)
        sen = np.where(falling, 1.0 - lai / np.maximum(laimax, 1e-6), 0.0)
        leaf_state = (0.6 + 0.4 * maturity) * (1.0 - 0.7 * np.clip(sen, 0.0, 1.0))
        cdm = np.where(leafy, 1.0 / (float(p["SLA"]) * 10.0), np.nan)
        vals = {
            "stage": stage.astype(float), "dvs": dvs.copy(), "lai": lai.copy(), "lai_dead": lai_dead.copy(), "wai": np.full(n, 0.0) + wai,
            "cover": cover, "height": height, "crown": crown, "sm": water.sm, "tranrf": tranrf, "tra": tra, "evs": evs,
            "et0": np.full(n, et0_all[t]), "irrigation": irr, "rain": np.full(n, rain_all[t]), "production": prod,
            "fruit_dm": fruit.copy(), "fruit_fresh": fruit / float(p["FRUIT_DM"]),
            "cab": np.where(leafy, float(p["CABMAX"]) * leaf_state, np.nan),
            "vcmax25": np.where(leafy, float(p["VCMAX25"]) * leaf_state, np.nan),
            "cdm": cdm, "cw": cdm * float(p["CW_RATIO"]) * (0.75 + 0.25 * tranrf), "n_struct": np.where(leafy, float(p["PROSPECT_N"]), np.nan),
        }
        for k in fields:
            v = np.asarray(vals[k], dtype=np.float32).copy()
            v[failed] = np.nan
            records[k].append(v)

    for t in range(ndays):
        day = forcing.dates[t]
        reset = (day.month == 7 and day.day == 1) if south else (day.month == 1 and day.day == 1)
        if reset or current is None:
            if current is not None:
                seasons.append(current)
            current = new_season(day.year if not south else (day.year if day.month >= 7 else day.year - 1))
            gdd_year[:] = 0.0
            budded[:] = False
        T, Td = tmean[t], tday[t]
        et0 = et0_all[t]
        dt_eff = min(max(0.0, T - tb), float(p.get("TEFFMX", 99.0)) - tb)
        gdd_year += dt_eff
        # ---------- 萌芽 ----------
        bud = (~budded) & (gdd_year >= float(p["GDD_BUD"])) & ~failed
        if bud.any():
            budded |= bud
            current["budburst"][bud] = t
            stage[bud] = LEAFING
            dvs[bud] = 0.0
            gdd_leaf[bud] = 0.0
            fruit[bud] = 0.0
            falling[bud] = False
            bloom_day[bud] = -1
            expand_factor[bud] = 1.0
            if not evergreen:
                lai[bud] = 0.02 * laimax[bud]
                lai_dead[bud] = 0.0
        active = (stage == LEAFING) | (stage == FRUITING) | (stage == POSTHARVEST) | (stage == LEAFFALL)
        # ---------- 水分 ----------
        irr = water.irrigate(active & (lai > 0), setup.auto_irrigation_threshold, setup.irrigation_events.get(t, 0.0))
        gai = lai + wai
        ekl = np.exp(-kglob * gai / cover) * cover + (1.0 - cover)
        tramx = float(p["CFET"]) * et0 * (1.0 - ekl) * np.where(lai > 0, lai / np.maximum(gai, 1e-6), 0.0)
        evsmx = et0 * ekl
        tra, evs = water.fluxes(et0, tramx, evsmx, float(p["DEPNR"]), rain_all[t], irr)
        tranrf = np.where(tramx > 0, tra / np.maximum(tramx, 1e-12), 1.0)
        # ---------- 生产 ----------
        fint = cover * (1.0 - np.exp(-kd * lai / cover))
        f_t = float(afgen(p["RUETEMPTB"], Td))
        prod = float(p["RUE"]) * 0.5 * forcing.radiation[t] * fint * f_t * tranrf * rue_scale * fco2 * 10.0  # kg DM ha-1 d-1
        d = np.where(np.isfinite(dvs), dvs, 0.0)
        fruiting = (stage == FRUITING)
        fruit += np.where(fruiting, prod * afgen(p["FRTB_FRUIT"], d) * float(p.get("CVO_REL", 1.0)), 0.0)
        # ---------- 物候 ----------
        grow = (stage == LEAFING) | (stage == FRUITING)
        dvr = np.where(d < 1.0, dt_eff / float(p["TSUM1"]), dt_eff / float(p["TSUM2"]))
        old = dvs.copy()
        dvs = np.where(grow, np.minimum(dvs + dvr, 2.0), dvs)
        bloom = grow & (old < 1.0) & (dvs >= 1.0)
        current["bloom"][bloom] = t
        bloom_day[bloom] = t
        stage[bloom] = FRUITING
        ripe = (stage == FRUITING) & (dvs >= 2.0) & (old < 2.0)
        current["maturity"][ripe] = t
        if setup.harvest_doy is not None:
            harvest_now = (stage == FRUITING) & (doy[t] >= setup.harvest_doy)
        else:  # 成熟即采收，但不早于 HARVEST_EARLIEST、不晚于 HARVEST_LATEST（年内日序；南半球按 7 月 1 日起算的日序）
            sdoy = (doy[t] - 181) % 365 + 1 if south else doy[t]
            harvest_now = (stage == FRUITING) & (((dvs >= 2.0) & (sdoy >= int(p.get("HARVEST_EARLIEST", 1))))
                                                 | (sdoy >= int(p.get("HARVEST_LATEST", 366))))
        if harvest_now.any():
            current["harvest"][harvest_now] = t
            current["fruit_dm"][harvest_now] = fruit[harvest_now]
            stage[harvest_now] = POSTHARVEST
            fruit[harvest_now] = 0.0
        # ---------- 叶面积 ----------
        gdd_leaf = np.where(budded, gdd_leaf + dt_eff, gdd_leaf)
        if evergreen:
            turn = float(p["LEAF_TURNOVER"])
            frac_new = np.clip(gdd_leaf / float(p["GDD_LEAF"]), 0.0, 1.0)
            since_bloom = np.where(bloom_day >= 0, t - bloom_day, -1)
            drop = np.where(budded & (since_bloom >= 0), np.clip(since_bloom / 30.0, 0.0, 1.0), 0.0)
            # 春梢：新叶按积温展开（LAI 暂时高于 LAIMAX），老叶在盛花后 30 天内脱落（比例 LEAF_TURNOVER），之后回到 LAIMAX
            lai_target = laimax * (1.0 - turn * drop + turn * frac_new)
            dlai_dead = np.where(budded & (since_bloom >= 0) & (since_bloom < 30), laimax * turn / 30.0, 0.0)
            lai = np.where(budded, np.minimum(lai_target, lai + laimax * turn * 0.05), lai)
            lai_dead = lai_dead * (1.0 - float(p["KDET"])) + dlai_dead
            stress_fall = lai * float(p["RDRWS"]) * (1.0 - tranrf)
            lai = lai - stress_fall
            lai_dead += stress_fall
        else:
            expanding = budded & ~falling & (lai > 0)
            expand_factor = np.where(expanding, expand_factor * (0.98 + 0.02 * tranrf), expand_factor)
            target = laimax * np.clip(gdd_leaf / float(p["GDD_LEAF"]), 0.0, 1.0) * expand_factor
            lai = np.where(expanding, np.maximum(lai, target), lai)
            # 落叶窗：北半球 9 月起（doy ≥ 244），南半球 3–6 月（60 ≤ doy < 182，与草地/森林一致，避免南半球春季展叶后立刻落叶）
            autumn = (60 <= doy[t] < 182) if south else (doy[t] >= 244)
            trigger = (lai > 0) & ~falling & autumn & (
                (daylen[t] < float(p["DL_FALL"])) | (forcing.tmin[t] < float(p["T_FROST"])))
            falling |= trigger
            current["leaffall"][trigger] = t
            stage[trigger & (stage != FRUITING)] = LEAFFALL
            rdr = np.where(falling, float(p["RDR_FALL"]), 0.0) + float(p["RDRWS"]) * (1.0 - tranrf) * (lai > 0)
            dl = lai * np.minimum(rdr, 1.0)
            lai = lai - dl
            lai_dead = lai_dead * (1.0 - float(p["KDET"])) + dl
            dormant = falling & (lai < 0.05) & (stage != FRUITING)
            current["dormancy"][dormant] = t
            lai = np.where(dormant, 0.0, lai)
            stage[dormant] = DORMANT
            falling &= ~dormant
            dvs = np.where(dormant, np.nan, dvs)
        water.update(rain_all[t], tra, evs, irr, np.zeros(n))
        current["lai_max"] = np.maximum(current["lai_max"], lai)
        current["production"] += prod
        current["tra"] += tra
        current["irrigation"] += irr
        current["rain"] += rain_all[t]
        bad = ~(np.isfinite(lai) & np.isfinite(fruit) & np.isfinite(water.w_root)) & ~failed
        if bad.any():
            failed |= bad
            stage[bad] = FAILED
            lai[bad] = 0.0
            fruit[bad] = 0.0
            water.repair(bad)
        if record_all or (record_set is not None and t in record_set):
            snapshot(t, tranrf, tra, evs, irr, prod)
    if current is not None:
        seasons.append(current)
    return {"records": {k: np.array(v) for k, v in records.items()}, "record_index": rec_index, "seasons": seasons,
            "totals": water.totals, "failed": failed, "fco2": fco2, "laimax_ground": laimax, "wai": wai}


# 返回阶段的稳定标识和中文名；无法识别时返回未知。
def stage_name(code: int) -> tuple[str, str]:
    return STAGE_NAMES.get(int(code), ("unknown", "未知"))


def season_dates(seasons, dates, i=0):
    """把逐年事件的气象下标换成日期（格点 i）。"""
    out = []
    for s in seasons:
        row = {"year": s["year"]}
        for k in ("budburst", "bloom", "maturity", "harvest", "leaffall", "dormancy"):
            v = int(s[k][i])
            row[k] = dates[v] if v >= 0 else None
        row["fruit_dm_kg_ha"] = float(s["fruit_dm"][i]) if np.isfinite(s["fruit_dm"][i]) else None
        row["lai_max"] = float(s["lai_max"][i])
        row["production_kg_ha"] = float(s["production"][i])
        row["transpiration_mm"] = float(s["tra"][i])
        row["irrigation_mm"] = float(s["irrigation"][i])
        row["rain_mm"] = float(s["rain"][i])
        out.append(row)
    return out


# ---------------------------------------------------------------------------
# 入口：点模式与栅格模式共用的组装（任务层调用）
# ---------------------------------------------------------------------------
# 保存单次果园模拟的品种、环境、管理参数及外部库选项。
@dataclass
class OrchardConfig:
    orchard: str
    latitude: float
    elevation: float = 50.0
    soil: dict = field(default_factory=dict)  # SMW / SMFCF / SM0
    rooting_depth_cm: float = 200.0
    initial_water_fraction: float = 0.8
    water_regime: str | None = None
    auto_irrigation_threshold: float = 0.6
    irrigation_events: dict = field(default_factory=dict)  # date -> mm
    cover: float | None = None
    tree_height: float | None = None
    crown_diameter: float | None = None
    harvest_date_md: tuple | None = None  # (月, 日)
    rue_scale: float = 1.0
    co2: float = ATMOSPHERE_CO2_PPM  # 2026-12-08 参数统一：原 415，改为 classes.json atmosphere.co2（380）
    overrides: dict = field(default_factory=dict)
    library_extra: str | dict | None = None


DAILY_COLUMNS = ("date", "stage", "stage_name", "dvs", "lai", "lai_senescent", "woody_area_index", "cover", "tree_height_m",
                 "crown_diameter_m", "soil_moisture", "water_stress", "transpiration_mm", "soil_evaporation_mm", "et0_mm", "irrigation_mm",
                 "rain_mm", "production_kg_ha", "fruit_dry_kg_ha", "fruit_fresh_kg_ha", "cab", "vcmax25", "cdm", "cw", "prospect_n")
_REC_TO_COL = {"dvs": "dvs", "lai": "lai", "lai_dead": "lai_senescent", "wai": "woody_area_index", "cover": "cover", "height": "tree_height_m",
               "crown": "crown_diameter_m", "sm": "soil_moisture", "tranrf": "water_stress", "tra": "transpiration_mm", "evs": "soil_evaporation_mm",
               "et0": "et0_mm", "irrigation": "irrigation_mm", "rain": "rain_mm", "production": "production_kg_ha", "fruit_dm": "fruit_dry_kg_ha",
               "fruit_fresh": "fruit_fresh_kg_ha", "cab": "cab", "vcmax25": "vcmax25", "cdm": "cdm", "cw": "cw", "n_struct": "prospect_n"}


# 结合逐日气象、土壤与品种库，整理模拟驱动和初始化参数。
def prepare(daily, cfg: OrchardConfig, notes: list):
    from .soilwater import WATER_REGIMES
    from .soils import SOIL_TEXTURES

    library = load_library(cfg.library_extra)
    key, params = resolve(library, cfg.orchard, cfg.overrides, notes)
    soil = {**SOIL_TEXTURES["medium"], **{k: v for k, v in cfg.soil.items() if v is not None}}
    if not soil["SMW"] < soil["SMFCF"] < soil["SM0"]:
        notes.append(("soil-invalid", f"土壤水分常数不满足 凋萎点 < 田间持水量 < 饱和（{soil}），改用 medium 质地"))
        soil = dict(SOIL_TEXTURES["medium"])
    regime = cfg.water_regime or params.get("WATER_REGIME", "rainfed")
    if regime not in WATER_REGIMES or regime == "paddy":
        notes.append(("water-regime-unknown", f"果园不支持水分管理 {regime}，按 rainfed"))
        regime = "rainfed"
    if regime == "rainfed" and daily.rain is None:
        notes.append(("no-rain-potential", "气象里没有降水，按无水分限制（potential）运行"))
        regime = "potential"
    events = {}
    for day, mm in (cfg.irrigation_events or {}).items():
        if day in daily.dates:
            events[daily.dates.index(day)] = events.get(daily.dates.index(day), 0.0) + float(mm)
        else:
            notes.append(("irrigation-outside", f"灌溉日期 {day} 不在气象时段内，已忽略"))
    if len(daily.dates) < 300:
        notes.append(("weather-short", "气象不足一年，萌芽、成熟、落叶可能不在模拟期内"))
    if daily.dates[0].timetuple().tm_yday > 32 and cfg.latitude >= 0:
        notes.append(("weather-midyear-start", f"气象从 {daily.dates[0]} 开始（不是 1 月初），第一年的积温不完整，萌芽可能偏晚"))
    harvest_doy = None
    if cfg.harvest_date_md:
        import datetime as _dt
        harvest_doy = _dt.date(2001, *cfg.harvest_date_md).timetuple().tm_yday
    kwargs = dict(params=params, latitude=cfg.latitude, elevation=cfg.elevation, co2=cfg.co2, water_regime=regime,
                  smw=soil["SMW"], smfc=soil["SMFCF"], sm0=soil["SM0"], rooting_depth=cfg.rooting_depth_cm,
                  initial_water_fraction=cfg.initial_water_fraction, rue_scale=cfg.rue_scale, cover=cfg.cover,
                  tree_height=cfg.tree_height, crown_diameter=cfg.crown_diameter, harvest_doy=harvest_doy,
                  irrigation_events=events, auto_irrigation_threshold=cfg.auto_irrigation_threshold)
    return key, params, DailyForcing.from_weather(daily), kwargs, soil


# 受水分约束的模拟异常时记录降级并重试潜在模式，已是潜在模式则抛出异常。
def simulate_robust(forcing, kwargs, n, notes, **record):
    try:
        return simulate(forcing, OrchardSetup(n=n, **kwargs), **record), kwargs["water_regime"]
    except Exception as exc:  # noqa: BLE001
        if kwargs["water_regime"] == "potential":
            raise
        notes.append(("water-balance-failed", f"水量平衡计算出错（{type(exc).__name__}: {exc}），改按无水分限制运行"))
        return simulate(forcing, OrchardSetup(n=n, **{**kwargs, "water_regime": "potential"}), **record), "potential"


# 运行单点果园，分别返回逐日记录、季节表、诊断和运行信息。
def run_point(daily, cfg: OrchardConfig):
    notes = list(daily.notes)
    key, params, forcing, kwargs, soil = prepare(daily, cfg, notes)
    res, regime = simulate_robust(forcing, kwargs, 1, notes, record_all=True)
    rec = res["records"]
    rows = []
    for i, t in enumerate(res["record_index"]):
        code = int(rec["stage"][i][0]) if np.isfinite(rec["stage"][i][0]) else FAILED
        row = {"date": daily.dates[t], "stage": stage_name(code)[0], "stage_name": stage_name(code)[1]}
        for rk, col in _REC_TO_COL.items():
            v = float(rec[rk][i][0])
            row[col] = v if np.isfinite(v) else None
        rows.append(row)
    seasons = season_dates(res["seasons"], daily.dates)
    for s in seasons:
        s["fruit_fresh_kg_ha"] = s["fruit_dm_kg_ha"] / float(params["FRUIT_DM"]) if s["fruit_dm_kg_ha"] is not None else None
    if res["failed"][0]:
        notes.append(("cell-failed", "计算中出现非有限值，该日之后的状态无效"))
    info = {"orchardKey": key, "title": params.get("title", key), "leafHabit": params["LEAF_HABIT"], "waterRegime": regime, "soil": soil,
            "coverFraction": float(kwargs["cover"] if kwargs["cover"] is not None else params["COVER"]),
            "laiMaxGround": float(res["laimax_ground"][0]), "woodyAreaIndex": float(np.asarray(res["wai"]).reshape(-1)[0]), "parameters": params}
    return rows, seasons, notes, info
