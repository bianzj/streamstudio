# -*- coding: utf-8 -*-
"""STREAM 植被生长模块 · 作物分支（StreamStudio 自有，2026-12-08）。

逐日、逐像元向量化（numpy），一次算 n 个格点；同一景的气象相同，格点之间可以有不同的播种日、土壤、管理水平。
按公开文献的方程编写，各部分来源：

| 部分 | 做法 | 依据 |
|---|---|---|
| 物候 | 播种-出苗积温；出苗后发育期 DVS（0 出苗、1 开花、2 成熟），开花前受日长、春化修正 | WOFOST 7.2（de Wit et al. 2019；Supit et al. 1994）|
| 碳来源 | 光能利用率：截获 PAR × RUE × 温度、CO2、水分修正 × 管理系数 | LINTUL（Spitters & Schapendonk 1990）、SAFY |
| 分配 | 按 DVS 的根 / 叶 / 茎 / 储藏器官分配表；水分胁迫时多分给根；开花后茎储备按 DVS 进度向籽粒转运；储藏器官按相对转化效率 CVO_REL 折算（油料、高蛋白籽粒 < 1） | WOFOST（CVO / CVL 之比）；转运同 LINTUL / CERES 类模型 |
| 叶面积 | 幼苗期积温驱动的指数扩展（受同化物限制），之后叶重 × 比叶面积 | WOFOST |
| 衰老 | 相对死亡率取发育老化、遮荫、水分胁迫三者最大值；枯叶以固定速率脱落 | LINTUL3 |
| 土壤水 | 根区水桶 + 根下土层；FAO-56 参考蒸散，蒸腾按 WOFOST 的临界含水量减少，土壤蒸发按距上次湿润天数的 √t 规律递减；灌溉（定时 / 自动）、水田 | WOFOST 经典水量平衡、FAO-56 |
| 结构与生化 | 株高按 DVS 的潜在曲线并受水分胁迫折减；茎面积 = 茎重 × 比茎面积，穗面积按 DVS；Cab、Vcmax25 按 DVS 的经验曲线，Cdm = 1/SLA，Cw = Cdm × 含水比 × 水分修正 | 经验关系（参数在作物参数文件里） |

时间约定：第 t 天的速率用第 t 天的气象和当天开始时的状态计算，积分后的状态记为第 t 天结束时的状态。
健壮性：某个格点出现非有限值时只把该格点标为失败（stage = FAILED），其余格点照常计算。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .atmosphere import ATMOSPHERE_CO2_PPM, day_length, et0_fao56
from .checkpoint import CheckpointError
from .soilwater import WATER_REGIMES, Bucket, CanopyWater  # noqa: F401  （WATER_REGIMES 供 crop.py 用）

DATA = Path(__file__).with_name("data") / "crop_parameters.json"

NOT_SOWN, SOWN, GROWING, MATURE, HARVESTED, FAILED = 0, 1, 2, 3, 4, 5
STAGE_CODES = {NOT_SOWN: "not-sown", SOWN: "sowing-emergence", GROWING: "growing", MATURE: "mature",
               HARVESTED: "harvested", FAILED: "failed"}


def afgen(table, x):
    """WOFOST 的 AFGEN 表插值：表为 [x1, y1, x2, y2, ...]，两端取端值。"""
    table = np.asarray(table, dtype=float)
    return np.interp(x, table[0::2], table[1::2])


# 读取内置作物参数，并用外部库中同名作物条目覆盖。
def load_crop_library(extra: str | dict | None = None) -> dict:
    library = json.loads(DATA.read_text(encoding="utf-8"))
    if extra:
        data = json.loads(Path(extra).read_text(encoding="utf-8-sig")) if isinstance(extra, (str, Path)) else extra
        library["crops"].update(data.get("crops") or {})
    return library


def resolve_crop(library: dict, name: str | None, overrides: dict | None, notes: list):
    """返回 (作物键, 参数 dict)。不认识的作物按 C3 / C4 通用参数并标注；overrides 覆盖同名参数，不认识的参数名忽略并标注。"""
    crops = library["crops"]
    key = (name or "").strip().lower().replace(" ", "-").replace("_", "-")
    key = library.get("aliases", {}).get(key, key)
    if key not in crops:
        fallback = "generic-c4" if key in library.get("c4Crops", []) else "generic-c3"
        notes.append(("crop-generic", f"作物 {name} 没有标定参数，使用通用 {'C4' if fallback.endswith('c4') else 'C3'} 作物参数"
                                      f"（已标定：{', '.join(k for k in crops if not k.startswith('generic'))}）"))
        key = fallback
    params = json.loads(json.dumps(crops[key]))  # 深拷贝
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
            notes.append(("crop-overrides", "已覆盖作物参数：" + "，".join(f"{k} = {v}" for k, v in applied.items())))
        if unknown:
            notes.append(("crop-override-unknown", f"作物参数里没有 {', '.join(unknown)}，覆盖值已忽略"))
    return key, params


# 将阶段码与发育进度映射为稳定标识和中文名称。
def stage_name(params: dict, stage: int, dvs: float) -> tuple[str, str]:
    if stage == NOT_SOWN:
        return "not-sown", "未播种"
    if stage == SOWN:
        return "sowing-emergence", "播种-出苗"
    if stage == HARVESTED:
        return "harvested", "已收获"
    if stage == FAILED:
        return "failed", "计算失败"
    if stage == MATURE:
        return "maturity", "成熟"
    key, name = params["stages"][0][1:]
    for lower, k, nm in params["stages"]:
        if dvs >= lower:
            key, name = k, nm
    return key, name


@dataclass
class DailyForcing:
    """一个站点的逐日气象（全部格点共用）。"""
    dates: list
    tmin: np.ndarray
    tmax: np.ndarray
    radiation: np.ndarray  # MJ m-2 d-1
    vap: np.ndarray  # hPa
    wind: np.ndarray  # m s-1, 2 m
    rain: np.ndarray | None  # mm d-1

    # 把气象记录转换为逐日数值数组，保留降水缺失的区别。
    @classmethod
    def from_weather(cls, w):
        return cls(w.dates, np.asarray(w.tmin, float), np.asarray(w.tmax, float), np.asarray(w.radiation, float),
                   np.asarray(w.vap, float), np.asarray(w.wind, float), None if w.rain is None else np.asarray(w.rain, float))


# 描述同批像元的作物参数、起始条件、农事安排与水分设置。
@dataclass
class CropSetup:
    params: dict
    n: int
    start_index: np.ndarray  # 每个格点的播种 / 出苗日在气象序列里的下标
    start_type: str = "sowing"  # sowing | emergence
    harvest_index: np.ndarray | None = None  # 收获日下标；None 时成熟后 harvest_delay 天收获
    harvest_delay: int = 3
    max_duration: int = 330
    latitude: float = 35.0
    elevation: float = 50.0
    co2: float = ATMOSPHERE_CO2_PPM  # 2026-12-08 参数统一：原 415，改为 classes.json atmosphere.co2（380）
    water_regime: str = "rainfed"
    smw: np.ndarray | float = 0.10  # 凋萎点
    smfc: np.ndarray | float = 0.32  # 田间持水量
    sm0: np.ndarray | float = 0.43  # 饱和
    rooting_depth_soil: np.ndarray | float = 120.0  # cm，土壤可扎根深度
    initial_water_fraction: np.ndarray | float = 0.8  # 初始可用水占田间可用水的比例
    rue_scale: np.ndarray | float = 1.0  # 管理 / 肥力系数（乘在 RUE 上）
    irrigation_events: dict = field(default_factory=dict)  # 气象下标 -> mm
    auto_irrigation_threshold: float = 0.65  # 自动灌溉：根区可用水比例低于它时灌到田间持水量
    infiltration_loss: float = 0.0  # 不入渗的降水比例
    canopy_capacity: float | None = None  # 仅孪生点模式，mm / 单位绿叶 LAI
    root_observations: dict = field(default_factory=dict)  # 日期 -> 日初根区体积含水量


RECORD_FIELDS = (
    "stage", "dvs", "lai", "lai_dead", "sai", "eai", "gai", "cover", "height", "sm", "tranrf", "rd", "tra", "evs", "et0", "irrigation", "rain",
    "wlvg", "wlvd", "wst", "wso", "wrt", "tagp", "cab", "vcmax25", "cdm", "cw", "n_struct", "gtotal",
)


def _restore_point(state, arrays, events, start, last):
    """按日末状态恢复，物候事件保存为播种日起的相对天数，气象文件前缀可变。"""
    if state.keys() != arrays.keys() | {"events"} or not isinstance(state["events"], dict) or state["events"].keys() != events.keys():
        raise CheckpointError("作物断点字段不匹配")
    if state["stage"] not in (SOWN, GROWING, MATURE):
        raise CheckpointError("该生长季已结束或状态无效")
    for name, target in arrays.items():
        value = state[name]
        if name == "dvs" and value is None and state["stage"] == SOWN:
            value = np.nan
        elif target.dtype.kind == "b":
            if type(value) is not bool:
                raise CheckpointError(f"断点 {name} 不是布尔值")
        elif type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise CheckpointError(f"断点 {name} 数值无效")
        elif target.dtype.kind == "i" and (type(value) is not int or value > np.iinfo(target.dtype).max):
            raise CheckpointError(f"断点 {name} 不是有效整数")
        target[0] = value
    if state["rd"] <= 0 or state["dslr"] < 1 or state["days_grown"] > last - start + 1:
        raise CheckpointError("断点根深、湿润天数或生长天数无效")
    for name, offset in state["events"].items():
        if type(offset) is not int or not -1 <= offset <= last - start or (name == "harvest" and offset != -1):
            raise CheckpointError(f"断点物候日期 {name} 无效")
        events[name][0] = start + offset if offset >= 0 else -1


def simulate(forcing: DailyForcing, setup: CropSetup, record_days=None, record_all: bool = False, fields=None,
             *, stop_index=None, restart=None, capture=False):
    """运行作物分支。

    record_days：要输出状态的气象下标列表（栅格模式）；record_all=True 时从最早的播种日起每天输出（点模式，n 通常为 1）。
    fields：只记录这些字段（缺省 RECORD_FIELDS 全部）；记录按 float32 保存，栅格模式只记需要的字段以省内存。
    返回 dict：records（{字段: 数组 (天数, n)}）、record_index（记录的气象下标）、events（各格点的出苗 / 开花 / 成熟 / 收获下标，未发生为 −1）、
    totals（累计蒸腾、土壤蒸发、灌溉、降水 mm）、yield（成熟时储藏器官干重 kg/ha，未成熟为 NaN）、failed（bool 数组）。
    """
    p = setup.params
    n = setup.n
    ndays = len(forcing.dates)
    tmean = (forcing.tmin + forcing.tmax) / 2.0
    tday = 0.71 * forcing.tmax + 0.29 * forcing.tmin  # 白天平均气温的常用近似
    doy = np.array([d.timetuple().tm_yday for d in forcing.dates])
    et0_all = et0_fao56(forcing.tmin, forcing.tmax, forcing.radiation, forcing.vap, forcing.wind, doy, setup.latitude, setup.elevation)
    daylp = day_length(doy, setup.latitude, -4.0)
    rain_all = forcing.rain if forcing.rain is not None else np.zeros(ndays)

    # 广播到每个像元后复制，避免原位更新改动输入或只读视图。
    def arr(v):
        return np.broadcast_to(np.asarray(v, dtype=float), (n,)).copy()

    smw, smfc, sm0 = arr(setup.smw), arr(setup.smfc), arr(setup.sm0)
    rdm = np.minimum(arr(setup.rooting_depth_soil), float(p["RDMCR"]))
    rue_scale = arr(setup.rue_scale)
    start = np.broadcast_to(np.asarray(setup.start_index, dtype=int), (n,)).copy()
    harvest = None if setup.harvest_index is None else np.broadcast_to(np.asarray(setup.harvest_index, dtype=int), (n,)).copy()
    regime = setup.water_regime

    # ---------- 状态 ----------
    stage = np.full(n, NOT_SOWN, dtype=np.int8)
    tsume = np.zeros(n)
    dvs = np.full(n, np.nan)
    vern = np.zeros(n)
    use_vern = int(p.get("IDSL", 0)) >= 2 and float(p.get("VERNSAT", 0)) > 0  # 与 WOFOST 相同：IDSL 0 只用温度，1 加日长，2 再加春化
    vernalised = np.zeros(n, dtype=bool) if use_vern else np.ones(n, dtype=bool)
    lai = np.zeros(n)
    lai_dead = np.zeros(n)
    lai_max = np.zeros(n)
    wlvg = np.zeros(n)
    wlvd = np.zeros(n)
    wst = np.zeros(n)
    wso = np.zeros(n)
    wrt = np.zeros(n)
    wst_anth = np.zeros(n)  # 开花时的茎重（茎储备转运用）
    height = np.zeros(n)
    rdi = float(p["RDI"])
    water = Bucket(n, smw=smw, smfc=smfc, sm0=sm0, rd=np.minimum(np.full(n, rdi), rdm), rdm=rdm,
                   initial_fraction=arr(setup.initial_water_fraction), regime=regime, sope=float(p.get("SOPE", 10.0)),
                   infiltration_loss=setup.infiltration_loss)
    events = {k: np.full(n, -1, dtype=int) for k in ("emergence", "anthesis", "maturity", "harvest")}
    failed = np.zeros(n, dtype=bool)
    days_grown = np.zeros(n, dtype=int)
    kd = float(p["K"])
    kglob = 0.75 * float(p.get("KDIF", kd))
    fco2 = 1.0 + float(p["CO2_BETA"]) * math.log(max(setup.co2, 100.0) / 360.0)

    t_first = int(np.clip(start.min(), 0, ndays - 1)) if n else 0
    t_last = min(ndays - 1, int(start.max()) + int(setup.max_duration) + 1 + max(0, int(setup.harvest_delay)))
    if harvest is not None:
        t_last = max(t_last, min(ndays - 1, int(harvest.max())))
    # 只有逐日单点任务使用断点；栅格任务仍按原窗口计算，包括指定的收获后输出日。
    point = record_all and n == 1
    if (capture or restart is not None or stop_index is not None) and not point:
        raise ValueError("作物断点只适用于逐日点模式")
    tagp_max = np.zeros(1) if point else None
    canopy = CanopyWater(setup.canopy_capacity) if point and water.on and setup.canopy_capacity is not None else None

    # 收集当前积分状态和水量账本，供单点断点保存或恢复。
    def point_arrays():
        # 部分积分变量每天重新绑定数组，保存时必须重新取引用。
        return dict(stage=stage, tsume=tsume, dvs=dvs, vern=vern, vernalised=vernalised,
                    lai=lai, lai_dead=lai_dead, lai_max=lai_max, wlvg=wlvg, wlvd=wlvd,
                    wst=wst, wso=wso, wrt=wrt, wst_anth=wst_anth, height=height,
                    days_grown=days_grown, tagp_max=tagp_max, rd=water.rd, w_root=water.w_root,
                    w_low=water.w_low, dslr=water.dslr, **water.totals,
                    **({"canopy_water_mm": canopy.store} if canopy else {}))

    if stop_index is not None:
        t_last = min(t_last, stop_index)
    if restart is not None:
        last, state = restart
        if not t_first <= last < t_last:
            raise CheckpointError("断点之后没有可推进的日期")
        _restore_point(state, point_arrays(), events, t_first, last)
        t_first = last + 1
    record_set = None if record_all else {int(i) for i in (record_days or []) if 0 <= int(i) < ndays}
    fields = tuple(fields) if fields else RECORD_FIELDS
    rec_index, records = [], {k: [] for k in fields}

    # 仅为本步出苗的像元分配初始生物量，登记首次出苗日。
    def emerge(mask):
        if not mask.any():
            return
        fr0 = afgen(p["FRTB"], 0.0)
        fl0, fs0 = afgen(p["FLTB"], 0.0), afgen(p["FSTB"], 0.0)
        tdwi = float(p["TDWI"])
        stage[mask] = GROWING
        dvs[mask] = 0.0
        wrt[mask] = tdwi * fr0
        wlvg[mask] = tdwi * (1 - fr0) * fl0
        wst[mask] = tdwi * (1 - fr0) * fs0
        wso[mask] = 0.0
        lai[mask] = wlvg[mask] * afgen(p["SLATB"], 0.0) / 1e4
        height[mask] = float(p["HMAX"]) * afgen(p["HTB"], 0.0)
        events["emergence"][mask & (events["emergence"] < 0)] = t

    # 保存指定日的输出切片，分开处理生长期和无效状态。
    def snapshot(t, tranrf, tra, evs, irr, gtotal):
        rec_index.append(t)
        growing_like = (stage == GROWING) | (stage == MATURE)
        d = np.where(np.isfinite(dvs), dvs, 0.0)
        sai = np.where(growing_like, wst * float(p["SSA"]) / 1e4, 0.0)
        eai = np.where(growing_like, float(p["EAIMAX"]) * afgen(p["EARTB"], d), 0.0)
        sla = afgen(p["SLATB"], d)
        cdm = np.where(growing_like, 1.0 / (sla * 10.0), np.nan)
        vals = {
            "stage": stage.astype(float), "dvs": np.where(growing_like, dvs, np.where(stage == SOWN, -1.0 + np.minimum(tsume / float(p["TSUMEM"]), 1.0), np.nan)),
            "lai": np.where(growing_like, lai, 0.0), "lai_dead": np.where(growing_like, lai_dead, 0.0), "sai": sai, "eai": eai,
            "gai": np.where(growing_like, lai + 0.5 * (sai + eai), 0.0),
            "cover": np.where(growing_like, 1.0 - np.exp(-0.5 * (lai + 0.5 * (sai + eai))), 0.0),  # 天顶方向的植被覆盖度（球形叶角）
            "height": np.where(growing_like, height, 0.0),
            "sm": water.sm,
            "tranrf": np.where(stage == GROWING, tranrf, np.nan), "rd": np.where(growing_like, water.rd, np.nan), "tra": tra, "evs": evs,
            "et0": np.full(n, et0_all[t]), "irrigation": irr, "rain": np.full(n, rain_all[t]),
            "wlvg": np.where(growing_like, wlvg, 0.0), "wlvd": np.where(growing_like, wlvd, 0.0), "wst": np.where(growing_like, wst, 0.0),
            "wso": np.where(growing_like, wso, 0.0), "wrt": np.where(growing_like, wrt, 0.0),
            "tagp": np.where(growing_like, wlvg + wlvd + wst + wso, 0.0),
            "cab": np.where(growing_like, float(p["CABMAX"]) * afgen(p["CABTB"], d), np.nan),
            "vcmax25": np.where(growing_like, float(p["VCMAX25"]) * afgen(p["VCMTB"], d), np.nan),
            "cdm": cdm, "cw": cdm * float(p["CW_RATIO"]) * (0.75 + 0.25 * np.where(np.isfinite(tranrf), tranrf, 1.0)),
            "n_struct": np.where(growing_like, 1.5 + 0.5 * np.clip(d - 1.0, 0.0, 1.0), np.nan), "gtotal": gtotal,
        }
        for k in fields:
            v = vals[k].astype(np.float32)
            v[failed] = np.nan
            records[k].append(v)

    for t in range(t_first, t_last + 1):
        T, Td = tmean[t], tday[t]
        et0 = et0_all[t]
        # ---------- 播种 / 出苗 ----------
        start_now = (stage == NOT_SOWN) & (start == t)
        if setup.start_type == "emergence":
            emerge(start_now)
        else:
            stage[start_now] = SOWN
        sown = stage == SOWN
        if sown.any():
            tsume[sown] += float(np.clip(T - float(p["TBASEM"]), 0.0, float(p["TEFFMX"]) - float(p["TBASEM"])))
            emerge(sown & (tsume >= float(p["TSUMEM"])))
        g = stage == GROWING
        in_season = (stage == SOWN) | g

        # ---------- 灌溉（用当天开始时的含水量判断） ----------
        if canopy:
            canopy.begin(water, setup.root_observations.get(forcing.dates[t]))
        irr = water.irrigate(in_season, setup.auto_irrigation_threshold, setup.irrigation_events.get(t, 0.0))

        # ---------- 冠层与水分 ----------
        d = np.where(g, dvs, 0.0)
        sai = np.where(g, wst * float(p["SSA"]) / 1e4, 0.0)
        eai = np.where(g, float(p["EAIMAX"]) * afgen(p["EARTB"], d), 0.0)
        gai = np.where(g, lai + 0.5 * (sai + eai), 0.0)
        ekl = np.exp(-kglob * gai)
        tramx = np.where(g, float(p["CFET"]) * et0 * (1.0 - ekl), 0.0)
        evsmx = et0 * ekl
        through = rain_all[t]
        if canopy:
            through, tramx = canopy.partition(through, np.where(g, lai, 0.0), tramx)
        tra, evs = water.fluxes(et0, tramx, evsmx, float(p["DEPNR"]), through, irr)
        tranrf = np.where(tramx > 0, tra / np.maximum(tramx, 1e-12), 1.0)

        # ---------- 生长速率 ----------
        par = 0.5 * forcing.radiation[t]
        fint = 1.0 - np.exp(-kd * gai)
        f_t = float(afgen(p["RUETEMPTB"], Td))
        rue = float(p["RUE"]) * afgen(p["RUEDVSTB"], d) * rue_scale * fco2
        gtotal = np.where(g, rue * par * fint * f_t * tranrf * 10.0, 0.0)  # kg DM ha-1 d-1
        fr = np.minimum(0.6, afgen(p["FRTB"], d) * np.maximum(1.0, 1.0 / (tranrf + 0.5)))
        fl, fs, fo = afgen(p["FLTB"], d), afgen(p["FSTB"], d), afgen(p["FOTB"], d)
        fsum = np.maximum(fl + fs + fo, 1e-9)
        above = gtotal * (1.0 - fr)
        glv, gst, gso, grt = above * fl / fsum, above * fs / fsum, above * fo / fsum * float(p.get("CVO_REL", 1.0)), gtotal * fr
        sla = afgen(p["SLATB"], d)
        glasol = glv * sla / 1e4
        dteff = max(0.0, T - float(p["TBASE"]))
        juvenile = g & (d < 0.2) & (lai < 0.75)
        glaiex = lai * float(p["RGRLAI"]) * dteff * tranrf
        gla = np.where(juvenile, np.minimum(glaiex, glasol), glasol)
        # 衰老（LINTUL3）：发育老化、遮荫、水分胁迫三者取大
        rdrdv = np.where(d >= float(p["DVSSEN"]), float(afgen(p["RDRTB"], T)), 0.0)
        laicr = float(p["LAICR"])
        rdrshd = np.clip(0.03 * (lai - laicr) / laicr, 0.0, 0.03)
        rdrws = float(p["RDRWS"]) * (1.0 - tranrf)
        rdr = np.where(g, np.maximum(np.maximum(rdrdv, rdrshd), rdrws), 0.0)
        dlai, dlv = lai * rdr, wlvg * rdr
        # 物候速率
        dtsum = float(afgen(p["DTSMTB"], T))
        if int(p.get("IDSL", 0)) >= 1:
            dvred = float(np.clip((daylp[t] - float(p["DLC"])) / (float(p["DLO"]) - float(p["DLC"])), 0.0, 1.0))
        else:
            dvred = 1.0
        vernfac = np.ones(n)
        if use_vern:
            pre = g & ~vernalised & (d < float(p["VERNDVS"]))
            vern[pre] += float(afgen(p["VERNRTB"], T))
            vernalised |= g & (vern >= float(p["VERNSAT"]))
            vernalised |= g & (d >= float(p["VERNDVS"]))  # 到 VERNDVS 仍未完成春化时视为完成（与 WOFOST 相同）
            frac = np.clip((vern - float(p["VERNBASE"])) / (float(p["VERNSAT"]) - float(p["VERNBASE"])), 0.0, 1.0)
            vernfac = np.where(vernalised, 1.0, frac)
        dvr = np.where(d < 1.0, dtsum / float(p["TSUM1"]) * dvred * vernfac, dtsum / float(p["TSUM2"]))

        # ---------- 积分 ----------
        dvs_old = dvs.copy()
        new = np.where(g, dvs + dvr, dvs)
        cross1 = g & (dvs_old < 1.0) & (new >= 1.0)
        new = np.where(cross1, 1.0, new)  # 开花当天 DVS 取 1（与 WOFOST 相同）
        events["anthesis"][cross1] = t
        wst_anth = np.where(cross1, wst, wst_anth)
        cross2 = g & (new >= 2.0)
        new = np.where(cross2, 2.0, new)
        dvs = new
        lai = np.where(g, np.maximum(lai + gla - dlai, 0.0), lai)
        lai_dead = np.where(g, lai_dead * (1.0 - float(p["KDET"])) + dlai, lai_dead)
        wlvg = np.where(g, np.maximum(wlvg + glv - dlv, 0.0), wlvg)
        wlvd = np.where(g, wlvd + dlv, wlvd)
        wst, wso, wrt = wst + np.where(g, gst, 0.0), wso + np.where(g, gso, 0.0), wrt + np.where(g, grt, 0.0)
        # 茎储备向籽粒转运：开花后到 DVSTRANS 之间，按 DVS 进度转运开花时茎重的 FTRANSL
        span = max(float(p["DVSTRANS"]) - 1.0, 1e-6)
        trans_mask = g & (dvs_old >= 1.0) & (dvs_old < float(p["DVSTRANS"]))
        trans = np.where(trans_mask, np.minimum(float(p["FTRANSL"]) * wst_anth * dvr / span, np.maximum(wst - 0.5 * wst_anth, 0.0)), 0.0)
        wst, wso = wst - trans, wso + trans
        hfrac_old = afgen(p["HTB"], np.where(np.isfinite(dvs_old), dvs_old, 0.0))
        hfrac_new = afgen(p["HTB"], np.where(np.isfinite(dvs), dvs, 0.0))
        height = np.where(g, height + float(p["HMAX"]) * np.maximum(hfrac_new - hfrac_old, 0.0) * (0.5 + 0.5 * tranrf), height)
        lai_max = np.maximum(lai_max, np.where(g, lai, 0.0))
        days_grown += g
        # 根
        drd = np.where(g & (d < float(p["DVSROOT"])), np.minimum(float(p["RRI"]), np.maximum(rdm - water.rd, 0.0)), 0.0)
        water.update(through, tra, evs, irr, drd)
        if canopy:
            canopy.finish(water, rain_all[t], irr, tra, evs)

        # 成熟、收获、超出最长生长期
        matured = cross2
        events["maturity"][matured] = t
        stage[matured] = MATURE
        too_long = (stage == GROWING) & (days_grown >= int(setup.max_duration))
        if harvest is not None:
            do_harvest = ((stage == GROWING) | (stage == MATURE)) & (t >= harvest)
        else:
            do_harvest = (stage == MATURE) & (t >= events["maturity"] + int(setup.harvest_delay)) & (events["maturity"] >= 0)
        do_harvest |= too_long
        events["harvest"][do_harvest] = t
        stage[do_harvest] = HARVESTED
        # 健壮性：非有限值只让该格点失败
        bad = ~(np.isfinite(lai) & np.isfinite(wso) & np.isfinite(water.w_root) & (np.isfinite(dvs) | (stage < GROWING) | (stage == HARVESTED)))
        bad &= ~failed
        if bad.any():
            failed |= bad
            stage[bad] = FAILED
            for a in (lai, lai_dead, wlvg, wlvd, wst, wso, wrt, height):
                a[bad] = 0.0
            dvs[bad] = np.nan
            water.repair(bad)

        if record_all and t >= int(start.min()):
            snapshot(t, tranrf, tra, evs, irr, gtotal)
        elif record_set is not None and t in record_set:
            snapshot(t, tranrf, tra, evs, irr, gtotal)

        if point:
            # 与逐日记录相同的 float32 口径；续算最后一段可能只含收获日。
            if "tagp" in records and not failed[0]:
                tagp_max[0] = max(tagp_max[0], records["tagp"][-1][0])
            if stage[0] == HARVESTED:
                break  # 水量累计、物候和逐日表都截止到收获当日

    checkpoint = None
    if capture and rec_index and stage[0] in (SOWN, GROWING, MATURE):
        checkpoint = {k: v[0].item() for k, v in point_arrays().items()}
        if stage[0] == SOWN:
            checkpoint["dvs"] = None  # 出苗前内部 DVS 为 NaN，出苗进度由 tsume 决定
        checkpoint["events"] = {k: int(v[0] - start[0]) if v[0] >= 0 else -1 for k, v in events.items()}

    # 在模拟窗口之外但要求输出的日子（如播种前）：补上空记录
    if record_set is not None:
        for t in sorted(record_set - set(rec_index)):
            rec_index.append(t)
            for k in fields:
                records[k].append(np.full(n, np.nan if k not in ("lai", "lai_dead", "height", "gai", "cover", "sai", "eai") else 0.0, dtype=np.float32))
        order = np.argsort(rec_index)
        rec_index = [rec_index[i] for i in order]
        records = {k: [v[i] for i in order] for k, v in records.items()}
    yield_dm = np.where(events["maturity"] >= 0, wso, np.nan)
    return {
        "records": {k: np.array(v) for k, v in records.items()},
        "record_index": rec_index,
        "checkpoint": checkpoint, "tagp_max": tagp_max,
        "canopy_rows": canopy.rows if canopy else None,
        "events": events,
        "totals": water.totals,
        "yield": yield_dm,
        "final": {"wso": wso, "tagp": wlvg + wlvd + wst + wso, "lai_max": lai_max, "height": height, "dvs": dvs, "stage": stage},
        "failed": failed,
        "fco2": fco2,
    }
