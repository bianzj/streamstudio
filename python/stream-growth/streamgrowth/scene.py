# -*- coding: utf-8 -*-
"""STREAM 植被生长模块 · 整景入口：按土地覆盖把像元分派到作物 / 果园 / 森林 / 草地分支，按输出日期给出统一字段（StreamStudio 自有，2026-12-08）。

土地覆盖缺省按 IGBP（与 STREAM 影像模拟的地表类型、stream-defined/classes.json 同一套编码）：

| IGBP | 地类 | 缺省分支与类型 |
|---|---|---|
| 1 | 常绿针叶林 | 森林 · 功能型常绿针叶（杉木参数） |
| 2 | 常绿阔叶林 | 森林 · 功能型常绿阔叶（桉树参数） |
| 3 | 落叶针叶林 | 森林 · 栎类参数（暂无落叶松参数） |
| 4 | 落叶阔叶林 | 森林 · 栎类 |
| 5 | 混交林 | 森林 · 栎类 |
| 6、7、8 | 郁闭 / 稀疏灌丛、木本稀树草原 | 草地分支 · 灌丛 |
| 9、10 | 稀树草原、草地 | 草地分支 · 典型草原 |
| 11 | 永久湿地 | 草地分支 · 湿地 |
| 12 | 农田 | 作物 · 冬小麦–夏玉米（华北一年两熟，播种日按气象年份） |
| 14 | 农田与自然植被镶嵌 | 作物 · 冬小麦–夏玉米，植被比例 0.6 |
| 13 | 城市 | 草地分支 · 城市草坪，绿地比例 0.3（STREAM 把城市按不透水地面 + 绿地冠层处理，LAI 是像元平均的绿地冠层） |
| 0、15、16、17、18、255 | 未分类、冰雪、裸地、水体、填充 | 不模拟（LAI 0；土壤水分取模拟像元的全景平均，水体取饱和） |

用 ``classMap`` 覆盖或新增：``"代码=分支:类型"``，作物可以写轮作 ``"12=crop:wheat@10-10,maize@06-15"``（月-日；跨年的季节按时间先后排）
或带年份 ``"12=crop:maize-spring@2019-05-01"``；``"20=orchard:apple"``、``"4=forest:杨树"``、``"10=grass:高寒草甸"``、``"16=none"``。
末尾 ``*比例`` 表示像元内植被所占比例（如 ``"13=grass:lawn*0.3"``），LAI、枯叶 LAI、覆盖度按它缩放，其他量不变。

输出字段（与各分支 stream_states 的共用字段一致）：lai、lai_senescent、canopy_height、cover、soil_moisture、water_stress、cab、vcmax25、cdm、cw，
另有 branch（0 不模拟、1 作物、2 果园、3 森林、4 草地）、stage（分支内的状态码）。单个分支或单个作物季出错时只让对应像元为 NaN 并标注，其余照常。
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import numpy as np

# 2026-12-08 参数统一：整景 CO2 缺省原 415，改为 classes.json atmosphere.co2（380）
from .atmosphere import ATMOSPHERE_CO2_PPM

BRANCH_CODES = {"none": 0, "crop": 1, "orchard": 2, "forest": 3, "grass": 4}
FIELDS = ("lai", "lai_senescent", "canopy_height", "cover", "soil_moisture", "water_stress", "cab", "vcmax25", "cdm", "cw", "stage")
DEFAULT_IGBP = {
    1: "forest:evergreen-needleleaf", 2: "forest:evergreen-broadleaf", 3: "forest:quercus-mongolica", 4: "forest:quercus-mongolica",
    5: "forest:quercus-mongolica", 6: "grass:shrub", 7: "grass:shrub", 8: "grass:shrub", 9: "grass:grass-temperate",
    10: "grass:grass-temperate", 11: "grass:wetland", 12: "crop:wheat@10-10,maize@06-15", 13: "grass:lawn*0.3",
    14: "crop:wheat@10-10,maize@06-15*0.6", 0: "none", 15: "none", 16: "none", 17: "none", 18: "none", 255: "none",
}
WATER_CODES = {17}


# 用地类编码关联生长分支、类型、作物季及植被覆盖比例。
@dataclass
class Rule:
    code: int
    branch: str
    kind: str = ""
    seasons: list = field(default_factory=list)  # 作物：[(作物, (月, 日) 或 date)]
    text: str = ""
    fraction: float = 1.0  # 像元内植被（绿地、农田）所占比例：LAI、枯叶 LAI、覆盖度按它缩放


# 解析地类规则文本；作物分支至少需要一个作物季。
def parse_rule(code: int, text: str) -> Rule:
    text = text.strip()
    if text.lower() in ("none", "无", "不模拟", ""):
        return Rule(code, "none", text=text)
    fraction = 1.0
    if "*" in text:
        text, _, frac = text.rpartition("*")
        fraction = float(frac)
        if not 0.0 <= fraction <= 1.0:
            raise ValueError(f"植被比例 {fraction} 须在 0–1")
    branch, _, kind = text.partition(":")
    branch = branch.strip().lower()
    aliases = {"作物": "crop", "果园": "orchard", "森林": "forest", "林地": "forest", "草地": "grass", "灌丛": "grass"}
    branch = aliases.get(branch, branch)
    if branch not in BRANCH_CODES:
        raise ValueError(f"分支 {branch} 不认识（crop / orchard / forest / grass / none）")
    rule = Rule(code, branch, kind.strip(), text=text, fraction=fraction)
    if branch == "crop":
        for part in rule.kind.split(","):
            if not part.strip():
                continue
            crop, _, when = part.partition("@")
            when = when.strip()
            if not when:
                raise ValueError(f"作物季 {part!r} 缺少播种日（写成 作物@MM-DD 或 作物@YYYY-MM-DD）")
            if len(when) == 5:
                month, day = (int(x) for x in when.split("-"))
                dt.date(2001, month, day)
                rule.seasons.append((crop.strip(), (month, day)))
            else:
                rule.seasons.append((crop.strip(), dt.date.fromisoformat(when)))
        if not rule.seasons:
            raise ValueError("作物规则没有作物季")
    return rule


def class_rules(items, notes: list) -> dict:
    """缺省 IGBP 规则 + classMap（["代码=分支:类型", ...]）。格式不对的条目忽略并标注。"""
    rules = {code: parse_rule(code, text) for code, text in DEFAULT_IGBP.items()}
    bad = []
    for item in items or []:
        try:
            code, _, text = str(item).replace("：", ":").partition("=")
            rules[int(float(code))] = parse_rule(int(float(code)), text)
        except (ValueError, TypeError) as exc:
            bad.append(f"{item!r}（{exc}）")
    if bad:
        notes.append(("class-map-invalid", f"classMap 有 {len(bad)} 条不能解析，已忽略（该代码沿用缺省规则）：" + "；".join(bad)))
    return rules


def crop_season_starts(seasons, daily_dates, out_dates):
    """把 (作物, 月-日) 展开成覆盖输出日期所需的具体播种日：每个输出日期往前找最近的、气象时段内能开始的季节（最多回看 400 天）。"""
    first, last = daily_dates[0], daily_dates[-1]
    starts = set()
    for when in out_dates:
        candidates = []
        for crop, md in seasons:
            if isinstance(md, dt.date):
                candidates.append((md, crop))
                continue
            for year in (when.year - 1, when.year):
                try:
                    candidates.append((dt.date(year, *md), crop))
                except ValueError:
                    pass
        candidates = sorted(c for c in candidates if first <= c[0] < last and c[0] <= when and (when - c[0]).days <= 400)
        if candidates:
            starts.add(candidates[-1])
    return sorted(starts)


# 补齐缺失土壤参数；萎蔫点、田间持水量、饱和量不递增时整组回退并计数。
def _soil(arrays, idx, default):
    smw = np.where(np.isfinite(arrays["smw"][idx]), arrays["smw"][idx], default["SMW"])
    smfc = np.where(np.isfinite(arrays["smfc"][idx]), arrays["smfc"][idx], default["SMFCF"])
    sm0 = np.where(np.isfinite(arrays["sm0"][idx]), arrays["sm0"][idx], default["SM0"])
    bad = ~((smw < smfc) & (smfc < sm0))
    return (np.where(bad, default["SMW"], smw), np.where(bad, default["SMFCF"], smfc), np.where(bad, default["SM0"], sm0), int(bad.sum()))


def run_scene(daily, codes, out_dates, *, latitude, elevation=50.0, co2=ATMOSPHERE_CO2_PPM, rules=None, soil=None, cells=None, forest_init=None,
              notes=None, progress=None):
    """整景计算。codes：每个像元的土地覆盖代码（n）；out_dates：输出日期（须在气象时段内）。
    soil：缺省土壤常数 {SMW, SMFCF, SM0}；cells：逐像元数组 {smw, smfc, sm0, rue_scale}（NaN 用缺省）；
    forest_init：森林起始林分 {age, stems, dbh, lai}（数组，NaN 用缺省 30 年、1000 株、胸径 18 cm、夏季 LAI 3.5）。
    返回 {字段: (日期数, n)}、branch（n）、counts（各分支像元数）。"""
    from . import crop as crop_mod
    from . import grass as grass_mod
    from . import orchard as orchard_mod
    from . import threepg
    from .cropgrow import DailyForcing
    from .soils import SOIL_TEXTURES
    from .weather import to_monthly

    notes = notes if notes is not None else []
    progress = progress or (lambda *_: None)
    rules = rules or class_rules(None, notes)
    soil = soil or dict(SOIL_TEXTURES["medium"])
    codes = np.asarray(codes)
    n = codes.size
    nd = len(out_dates)
    nan = np.full(n, np.nan)
    cells = {k: (np.asarray(cells[k], dtype=float) if cells and cells.get(k) is not None else nan) for k in ("smw", "smfc", "sm0", "rue_scale")}
    out = {k: np.full((nd, n), np.nan, dtype=np.float32) for k in FIELDS}
    branch = np.zeros(n, dtype=np.int16)
    int_codes = np.where(np.isfinite(codes), np.round(codes), -1).astype(int)
    day_index = {d: i for i, d in enumerate(daily.dates)}
    rec = [day_index[d] for d in out_dates]
    forcing = DailyForcing.from_weather(daily)
    counts = {}
    unknown = sorted(set(np.unique(int_codes).tolist()) - set(rules) - {-1})
    if unknown:
        notes.append(("class-unknown", f"土地覆盖代码 {unknown} 没有规则，按不模拟处理（可在 classMap 里补）"))
    groups = {}
    for code in np.unique(int_codes):
        rule = rules.get(int(code))
        key = (rule.branch, rule.kind, rule.fraction) if rule else ("none", "", 1.0)
        groups.setdefault(key, []).append(int(code))
    total = max(1, sum(int(np.isin(int_codes, cs).sum()) for (b, _, _), cs in groups.items() if b != "none"))
    done = 0

    # 按字段映射将当前分支的全部输出日写回对应像元。
    def put(idx, values, fields_map):
        for dst, src in fields_map.items():
            out[dst][:, idx] = values[src]

    for (br, kind, _frac), code_list in groups.items():
        idx = np.flatnonzero(np.isin(int_codes, code_list))
        if idx.size == 0:
            continue
        branch[idx] = BRANCH_CODES[br]
        counts[f"{br}:{kind}" if kind else br] = counts.get(f"{br}:{kind}" if kind else br, 0) + int(idx.size)
        m = idx.size
        smw, smfc, sm0, nbad = _soil(cells, idx, soil)
        if nbad:
            notes.append(("soil-invalid-cells", f"{nbad} 个像元的土壤水分常数不满足 凋萎点 < 田间持水量 < 饱和，改用缺省质地"))
        rue = np.where(np.isfinite(cells["rue_scale"][idx]), cells["rue_scale"][idx], 1.0)
        try:
            if br == "none":
                out["lai"][:, idx] = 0.0
                out["lai_senescent"][:, idx] = 0.0
                out["canopy_height"][:, idx] = 0.0
                out["cover"][:, idx] = 0.0
                out["stage"][:, idx] = 0.0
                continue
            if br == "crop":
                rule = rules[code_list[0]]
                starts = crop_season_starts(rule.seasons, daily.dates, out_dates)
                if not starts:
                    notes.append(("crop-no-season", f"地类 {code_list} 的作物季（{rule.kind}）在输出日期前没有能开始的季节，作物像元按休闲地（LAI 0）"))
                season_out = []
                for start, crop_name in starts:
                    cfg = crop_mod.CropConfig(crop=crop_name, start_date=start, latitude=latitude, elevation=elevation, co2=co2)
                    res = crop_mod.run_cells(daily, cfg, m, smw=smw, smfc=smfc, sm0=sm0, rue_scale=rue, output_dates=list(out_dates),
                                             fields=("stage", "lai", "lai_dead", "cover", "height", "sm", "tranrf", "cab", "vcmax25", "cdm", "cw"))
                    notes.extend(x for x in res["notes"] if x[0] not in ("weather-short",) and not x[0].startswith("weather-"))
                    pos = {d: i for i, d in enumerate(res["record_dates"])}
                    season_out.append((start, crop_name, res["result"]["records"], pos))
                lai = np.zeros((nd, m))
                vals = {k: np.full((nd, m), np.nan) for k in ("lai_senescent", "canopy_height", "cover", "soil_moisture", "water_stress", "cab",
                                                              "vcmax25", "cdm", "cw", "stage")}
                vals["lai_senescent"][:] = 0.0
                vals["canopy_height"][:] = 0.0
                vals["cover"][:] = 0.0
                vals["stage"][:] = 0.0
                for d, when in enumerate(out_dates):
                    for start, crop_name, records, pos in season_out:  # 后开始的季节覆盖先开始的
                        if start > when or when not in pos:
                            continue
                        j = pos[when]
                        st = records["stage"][j]
                        in_field = np.isin(st, (1, 2, 3))
                        sm = records["sm"][j]
                        vals["soil_moisture"][d] = np.where(np.isfinite(sm), sm, vals["soil_moisture"][d])
                        lai[d] = np.where(in_field, records["lai"][j], lai[d])
                        for dst, src in (("lai_senescent", "lai_dead"), ("canopy_height", "height"), ("cover", "cover"),
                                         ("water_stress", "tranrf"), ("cab", "cab"), ("vcmax25", "vcmax25"), ("cdm", "cdm"), ("cw", "cw")):
                            vals[dst][d] = np.where(in_field, records[src][j], vals[dst][d])
                        vals["stage"][d] = np.where(in_field, st, vals["stage"][d])
                out["lai"][:, idx] = lai
                for k, v in vals.items():
                    out[k][:, idx] = v
            elif br == "orchard":
                cfg = orchard_mod.OrchardConfig(orchard=kind, latitude=latitude, elevation=elevation, co2=co2)
                sub = []
                key, params, f2, kwargs, _ = orchard_mod.prepare(daily, cfg, sub)
                notes.extend(x for x in sub if not x[0].startswith("weather-"))
                kwargs.update(smw=smw, smfc=smfc, sm0=sm0, rue_scale=rue)
                res, _ = orchard_mod.simulate_robust(f2, kwargs, m, notes, record_days=rec,
                                                     fields=("stage", "lai", "lai_dead", "cover", "height", "sm", "tranrf", "cab", "vcmax25", "cdm", "cw"))
                r = res["records"]
                order = [res["record_index"].index(t) for t in rec]
                put(idx, {k: r[k][order] for k in r}, {"lai": "lai", "lai_senescent": "lai_dead", "canopy_height": "height", "cover": "cover",
                                                       "soil_moisture": "sm", "water_stress": "tranrf", "cab": "cab", "vcmax25": "vcmax25",
                                                       "cdm": "cdm", "cw": "cw", "stage": "stage"})
            elif br == "grass":
                sub = []
                key, params = grass_mod.resolve(grass_mod.load_library(), kind, None, sub)
                notes.extend(sub)
                regime = params.get("WATER_REGIME", "rainfed")
                if regime == "rainfed" and daily.rain is None:
                    regime = "potential"
                setup = grass_mod.GrassSetup(params=params, n=m, latitude=latitude, elevation=elevation, co2=co2, water_regime=regime,
                                             smw=smw, smfc=smfc, sm0=sm0, rue_scale=rue)
                res = grass_mod.simulate(forcing, setup, record_days=rec,
                                         fields=("stage", "lai", "lai_dead", "cover", "height", "sm", "tranrf", "cab", "vcmax25", "cdm", "cw"))
                r = res["records"]
                order = [res["record_index"].index(t) for t in rec]
                put(idx, {k: r[k][order] for k in r}, {"lai": "lai", "lai_senescent": "lai_dead", "canopy_height": "height", "cover": "cover",
                                                       "soil_moisture": "sm", "water_stress": "tranrf", "cab": "cab", "vcmax25": "vcmax25",
                                                       "cdm": "cdm", "cw": "cw", "stage": "stage"})
            elif br == "forest":
                lib = threepg.load_species_library()
                sub = []
                ftype = kind if kind in lib["functionalTypes"] else None
                key, params, _ = threepg.resolve_species(lib, None if ftype else kind, ftype, None, sub)
                notes.extend(sub)
                fi = forest_init or {}

                # 按当前林分索引提取输入，缺失或非有限的位置采用后备值。
                def pick(name, default):
                    v = np.asarray(fi.get(name), dtype=float)[idx] if fi.get(name) is not None else np.full(m, np.nan)
                    return np.where(np.isfinite(v), v, default)

                age, st, fol, rt, stm, stand_notes = threepg.initial_stand(params, m, age=np.clip(pick("age", 30.0), 0.1, 500),
                                                                           stems=np.clip(pick("stems", 1000.0), 1, 1e5),
                                                                           dbh=pick("dbh", 18.0), lai=pick("lai", 3.5))
                notes.extend(stand_notes)
                monthly = to_monthly(daily)
                ends = threepg.month_end_dates(monthly)
                plan = threepg.daily_plan(ends, list(out_dates))
                if any(p_ is None for p_ in plan):
                    notes.append(("forest-dates-outside", "部分输出日期不在森林逐月时段内（逐日气象首尾不足一个月），这些日期的森林像元为 NaN"))
                months = threepg.needed_months(plan)
                aswm = np.full(m, 150.0)
                res = threepg.simulate(monthly, params, n=m, latitude=latitude, age=age, stems=st, foliage=fol, root=rt, stem=stm,
                                       fertility=0.6, asw_max=aswm, co2=co2, water_limited=daily.rain is not None,
                                       record_months=months, fields=threepg.DAILY_FIELDS_NEEDED)
                traits = lib.get("functionalTypeTraits", {}).get(lib["species"][key].get("functionalType", "evergreen-needleleaf"),
                                                                 {"CABMAX": 45.0, "VCMAX25": 45.0, "CW_RATIO": 1.5, "PROSPECT_N": 1.8})
                pheno = None
                if threepg.is_deciduous(params):
                    frac, names = threepg.leaf_phenology(daily.dates, daily.tmin, daily.tmax, latitude, params)
                    pheno = [(frac[day_index[d]], names[day_index[d]]) for d in out_dates]
                d_, _ = threepg.daily_states(res, monthly, params, traits, plan, smw=smw, smfc=smfc, asw_max=aswm,
                                             water_limited=daily.rain is not None, phenology=pheno)
                put(idx, d_, {"lai": "lai", "lai_senescent": "lai_senescent", "canopy_height": "canopy_height", "cover": "cover",
                              "soil_moisture": "soil_moisture", "water_stress": "water_stress", "cab": "cab", "vcmax25": "vcmax25",
                              "cdm": "cdm", "cw": "cw", "stage": "stage"})
        except Exception as exc:  # noqa: BLE001  某个分支整体出错：这些像元为 NaN，其余照常
            notes.append(("branch-failed", f"{br}:{kind}（地类 {code_list}，{m} 个像元）计算出错（{type(exc).__name__}: {exc}），这些像元的结果为 NaN"))
            for k in FIELDS:
                out[k][:, idx] = np.nan
        frac = rules[code_list[0]].fraction if code_list[0] in rules else 1.0
        if br != "none" and frac != 1.0:
            for k in ("lai", "lai_senescent", "cover"):
                out[k][:, idx] *= frac
        done += m if br != "none" else 0
        progress(done / total, f"{br}:{kind}")
    # 不模拟的像元：土壤水分取模拟像元的全景平均，水体取饱和
    none_idx = branch == 0
    if none_idx.any():
        for d in range(nd):
            sim = out["soil_moisture"][d][~none_idx]
            mean = float(np.nanmean(sim)) if np.isfinite(sim).any() else float(soil["SMFCF"])
            out["soil_moisture"][d][none_idx] = mean
        water = np.isin(int_codes, list(WATER_CODES))
        out["soil_moisture"][:, water] = soil["SM0"]
    return out, branch, counts
