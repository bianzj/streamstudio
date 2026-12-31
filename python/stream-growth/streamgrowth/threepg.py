# -*- coding: utf-8 -*-
"""STREAM 植被生长模块 · 森林分支：3-PG 林分生长模型（单树种、同龄林；3-PGpjs 的光、蒸腾与生理修正，3-PGmix 的树高 / 冠幅 / 冠长异速关系）。

StreamStudio 自有实现，按公开文献的方程编写：Landsberg & Waring (1997) Forest Ecology and Management 95:209–228；
Sands & Landsberg (2002) FEM 163:273–292（3-PGpjs）；Forrester & Tang (2016) Ecological Modelling 319:233–254（3-PGmix 的异速关系）。
r3PG（Trotsiuk et al. 2020，GPL-3）只用作数值对照，代码不取自它。逐月步进，时间约定与 r3PG 相同：
第一个月输出初始状态，此后每个月用该月气象生长一次。核心 ``simulate`` 逐像元向量化（numpy，一次算 n 个林分，
共用同一份逐月气象、同一套树种参数）；``run_3pg`` 是单个林分的接口（n = 1）。

每月：
    年龄相关：SLA、枝皮比例 fracBB、木材密度、凋落速率 γF、年龄修正 fAge
    修正因子：fT（三基点）、fFrost = 1 − kF·霜冻日/月日数、fVPD = exp(−CoeffCond·VPD)、
             fSW = 1 / (1 + ((1 − ASW/ASWmax)/SWconst)^SWpower)、fNutr、fCO2；PhysMod = min(fVPD, fSW)·fAge
    生产：  截获 = 1 − exp(−k·LAI/冠层覆盖)，GPP = gDM_mol·molPAR_MJ·αCx·∏f · 辐射·截获·覆盖 / 100，NPP = Y·GPP
    水分：  Penman-Monteith 冠层蒸腾（冠层导度随 LAI 与 PhysMod），冠层截留；ASW 收支，蒸散受可用水限制时按比例缩减 GPP/NPP
    分配：  pR = pRx·pRn / (pRn + (pRx − pRn)·PhysMod·m)，pFS = a·D^n（由 pFS2、pFS20 定），pS = (1 − pR)/(1 + pFS)，pF = 1 − pR − pS
    损失：  叶凋落 γF·WF、根周转 γR·WR；落叶树在 leaffall 月叶全部凋落、在 leafgrow 月重新长出（新叶生物量记为 NPP 欠账，先从后续 NPP 扣还）
    死亡：  与密度无关的 γN；自疏（wSmax = wSx1000·(1000/N)^thinPower，牛顿迭代求死亡株数）
    结构：  D = (WS·1000/N / aWS)^(1/nWS)；H = aH·D^nHB·C^nHC；冠幅 = aK·D^nKB·H^nKH·C^nKC；冠长 = aHL·D^nHLB·LAI^nHLL·C^nHLC
            （C = 木材密度 × 断面积；单树种时相对高度为 1）
健壮性：某个像元出现非有限值或株数为 0 时只让该像元失败（记录为 NaN），其余像元照常计算。
"""
from __future__ import annotations

import calendar
import datetime as dt
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# 2026-12-08 参数统一：3-PG 的大气 CO2 缺省原 400，改为 classes.json atmosphere.co2（380）
from .atmosphere import ATMOSPHERE_CO2_PPM

DATA = Path(__file__).with_name("data") / "threepg_species.json"
SOIL_CLASSES = {  # 3-PG 的土壤类别 → (SWconst, SWpower)
    "sand": (0.7, 9.0), "sandy-loam": (0.6, 7.0), "clay-loam": (0.5, 5.0), "clay": (0.4, 3.0),
}
_MID_MONTH = [sum(calendar.mdays[1:m]) + 15 for m in range(1, 13)]  # 月中日序（与 r3PG 一致）
LN2 = math.log(2.0)


# 载入内置树种参数，允许补充或覆盖指定树种。
def load_species_library(extra: str | dict | None = None) -> dict:
    library = json.loads(DATA.read_text(encoding="utf-8"))
    if extra:
        data = json.loads(Path(extra).read_text(encoding="utf-8-sig")) if isinstance(extra, (str, Path)) else extra
        for key, value in (data.get("species") or {}).items():
            library["species"][key] = value
    return library


def resolve_species(library: dict, name: str | None, functional_type: str | None, overrides: dict | None, notes: list):
    """返回 (树种键, 参数 dict, 来源说明)。树种名可用中文或别名；不在库里时按功能型找通用参数（常绿针叶 → 杉木、落叶阔叶 → 栎类、
    常绿阔叶 → 桉树）；都没有时按杉木并标注。"""
    species = library["species"]
    key = (name or "").strip().lower().replace(" ", "-").replace("_", "-")
    key = library.get("aliases", {}).get(key, key)
    if key not in species:
        fallback = library["functionalTypes"].get(functional_type or "")
        if name:
            if fallback:
                notes.append(("species-functional-type", f"树种 {name} 没有 3-PG 参数，按功能型 {functional_type} 使用 {fallback} 的参数"))
            else:
                fallback = library["functionalTypes"]["evergreen-needleleaf"]
                notes.append(("species-default", f"树种 {name} 没有 3-PG 参数、也没有给功能型，使用 {fallback} 的参数"))
        elif not fallback:
            fallback = library["functionalTypes"]["evergreen-needleleaf"]
        key = fallback
    defaults = {k: v for k, v in library["species"]["eucalyptus-globulus"]["parameters"].items()}
    params = {**defaults, **species[key]["parameters"]}
    if overrides:
        unknown = [k for k in overrides if k not in params]
        if unknown:
            notes.append(("species-unknown-parameters", f"不认识的 3-PG 参数已忽略：{', '.join(unknown)}"))
        params.update({k: float(v) for k, v in overrides.items() if k in params})
    return key, params, species[key].get("source", "")


# 记录林龄、株数与叶、根、干三个生物量库。
@dataclass
class Stand:
    age: float  # 年
    stems: float  # 株 ha-1
    foliage: float  # t DM ha-1
    root: float
    stem: float  # 含枝、皮


# 描述站点、土壤、CO₂ 和是否启用水分限制等环境条件。
@dataclass
class Site:
    latitude: float
    fertility: float = 0.5
    soil_class: str = "clay-loam"  # sand | sandy-loam | clay-loam | clay | species
    asw_max: float = 150.0
    asw_min: float = 0.0
    asw_initial: float | None = None
    co2: float = ATMOSPHERE_CO2_PPM
    water_limited: bool = True


# 将林分时序与模拟产生的提示一并返回。
@dataclass
class ForestResult:
    rows: list
    notes: list = field(default_factory=list)


# 调用共享饱和水汽压公式，以 hPa 表示结果。
def _svp(t):
    # 2026-12-08 公式统一（规范 §1.21）：与引擎同式的 Tetens（atmosphere.saturation_vapour_pressure_hpa）
    from .atmosphere import saturation_vapour_pressure_hpa

    return float(saturation_vapour_pressure_hpa(t))


# 由纬度与太阳位置估算白昼占比，再换算为秒。
def day_length_seconds(latitude: float, month: int) -> float:
    s_lat, c_lat = math.sin(math.radians(latitude)), math.cos(math.radians(latitude))
    # 2026-12-08 公式统一（规范 §1.21）：赤纬用 NOAA 级数（与 st 引擎同式；原 3-PG 的 sinδ = 0.4·sin(0.0172(doy − 80))）
    from .atmosphere import solar_declination

    sin_dec = math.sin(float(solar_declination(_MID_MONTH[month - 1])))
    cos_h0 = -sin_dec * s_lat / (c_lat * math.sqrt(1 - sin_dec ** 2))
    if cos_h0 > 1:
        fraction = 0.0
    elif cos_h0 < -1:
        fraction = 1.0
    else:
        fraction = math.acos(cos_h0) / math.pi
    return 86400.0 * fraction


def _age_curve(final, initial, half_age, age, power=2.0):
    """3-PG 的年龄过渡函数：final + (initial − final)·exp(−ln2·(age/half)^power)。标量或数组。"""
    if half_age <= 0:
        return final + 0.0 * np.asarray(age, dtype=float)
    return final + (initial - final) * np.exp(-LN2 * (np.asarray(age, dtype=float) / half_age) ** power)


def _self_thinning(stems, stem_mass, p):
    """自疏：返回死亡株数（3-PG 的牛顿迭代，精度 1/1000 株每千株，最多 5 次；逐元素收敛）。"""
    n = stems / 1000.0
    x1 = 1000.0 * p["mS"] * stem_mass / stems
    active = np.ones(np.shape(stems), dtype=bool)
    for _ in range(5):
        x2 = p["wSx1000"] * n ** (1 - p["thinPower"])
        f = x2 - x1 * n - (1 - p["mS"]) * stem_mass
        df = (1 - p["thinPower"]) * x2 / n - x1
        dn = -f / df
        n = np.where(active, n + dn, n)
        n = np.where(active & (n <= 0), 1e-3, n)
        active = active & ~(np.abs(dn) <= 1e-3)
        if not active.any():
            break
    return np.maximum(0.0, stems - 1000.0 * n)


# 任一展叶或落叶月份非零即启用落叶树物候逻辑。
def is_deciduous(p) -> bool:
    return int(p.get("leafgrow", 0)) != 0 or int(p.get("leaffall", 0)) != 0


# 按展叶和落叶月判断是否有叶，兼容跨年的有叶期。
def is_leafy(month, p):
    grow, fall = int(p.get("leafgrow", 0)), int(p.get("leaffall", 0))
    if grow == 0 and fall == 0:
        return True
    if grow < fall:  # 北半球：grow ≤ 月 < fall 有叶
        return grow <= month < fall
    return month >= grow or month < fall  # 南半球


_is_leafy = is_leafy  # 旧名


def structure(stem, foliage, stems, p: dict, age, notes: list, warned: set) -> dict:
    """由生物量与株数算林分结构（标量或数组）。"""
    stems_ = np.maximum(stems, 1e-6)
    av_stem = stem * 1000.0 / stems_  # kg/株
    dbh = (av_stem / p["aWS"]) ** (1.0 / p["nWS"])
    basal_area = (dbh / 200.0) ** 2 * math.pi * stems_
    density = _age_curve(p["rhoMax"], p["rhoMin"], p["tRho"], age, 1.0)
    competition = density * basal_area
    sla = _age_curve(p["SLA1"], p["SLA0"], p["tSLA"], age)
    lai = foliage * sla * 0.1
    if p.get("aH", 0) > 0:
        height = p["aH"] * dbh ** p["nHB"] * (competition ** p["nHC"] if p.get("nHC", 0) else 1.0)
    else:
        height = 1.3 + 30.0 * (1.0 - np.exp(-0.035 * dbh)) ** 1.2
        if "height" not in warned:
            warned.add("height")
            notes.append(("height-empirical", "树种参数没有树高异速关系（aH = 0），树高按通用经验式 1.3 + 30·(1 − e^(−0.035·D))^1.2 估算"))
    age_arr = np.asarray(age, dtype=float)
    if p.get("fullCanAge", 0) <= 0:
        cover_age = np.ones_like(age_arr)
    else:
        cover_age = np.where(age_arr >= p["fullCanAge"], 1.0, (age_arr + 0.01) / p["fullCanAge"])
    if p.get("aK", 0) > 0:
        crown_width = p["aK"] * dbh ** p["nKB"] * height ** p.get("nKH", 0) * (competition ** p["nKC"] if p.get("nKC", 0) else 1.0)
    else:
        cover = 0.75 * cover_age  # 林内树冠覆盖度缺省 0.75
        crown_width = np.sqrt(4.0 * cover * 10000.0 / (math.pi * stems_))
        if "crown" not in warned:
            warned.add("crown")
            notes.append(("crown-from-cover", "树种参数没有冠幅异速关系（aK = 0），冠幅按林内树冠覆盖度 0.75 × 郁闭进度与株数反推"))
    if p.get("aHL", 0) > 0:
        if p.get("nHLL", 0):
            with np.errstate(divide="ignore", invalid="ignore"):
                lai_term = np.where(lai > 0, np.abs(lai) ** p["nHLL"], 1.0)
        else:
            lai_term = 1.0
        crown_length = p["aHL"] * dbh ** p["nHLB"] * lai_term * (competition ** p["nHLC"] if p.get("nHLC", 0) else 1.0)
    else:
        crown_length = 0.5 * height
        if "crownlength" not in warned:
            warned.add("crownlength")
            notes.append(("crown-length-empirical", "树种参数没有冠长异速关系（aHL = 0），冠长按树高的一半"))
    crown_length = np.minimum(crown_length, height)
    frac_bb = _age_curve(p["fracBB1"], p["fracBB0"], p["tBB"], age, 1.0)
    volume = stem * (1 - frac_bb) / density
    canopy_cover = np.minimum(1.0, stems_ * math.pi * (crown_width / 2) ** 2 / 10000.0)
    return {"dbh_cm": dbh, "basal_area_m2_ha": basal_area, "height_m": height, "crown_width_m": crown_width,
            "crown_length_m": crown_length, "crown_base_m": np.maximum(0.0, height - crown_length), "lai": lai, "sla": sla,
            "wood_density": density, "frac_bb": frac_bb, "volume_m3_ha": volume, "crown_cover": canopy_cover,
            "canopy_closure": cover_age, "competition": competition, "stem_mass_kg_tree": av_stem}


STATE_FIELDS = ("age", "stems_ha", "biom_foliage", "biom_root", "biom_stem", "asw_mm")
STRUCTURE_FIELDS = ("dbh_cm", "basal_area_m2_ha", "height_m", "crown_width_m", "crown_length_m", "crown_base_m", "lai", "sla", "wood_density",
                    "frac_bb", "volume_m3_ha", "crown_cover", "canopy_closure", "competition", "stem_mass_kg_tree")
FLUX_FIELDS = ("gpp", "npp", "evapotranspiration_mm", "transpiration_mm", "rain_interception_mm", "f_age", "f_t", "f_frost", "f_vpd",
               "f_sw", "f_nutr", "f_phys", "p_f", "p_s", "p_r", "litterfall", "mortality_stems", "self_thinning_stems",
               "transpiration_scale", "foliage_debt", "leafless")
ALL_FIELDS = STATE_FIELDS + STRUCTURE_FIELDS + FLUX_FIELDS


# 缺省时采用后备值，广播后复制成一维逐像元数组。
def _arr(value, n, default=None):
    if value is None:
        value = default
    return np.broadcast_to(np.asarray(value, dtype=float), (n,)).astype(float).copy()


def simulate(monthly, p: dict, *, n: int, latitude: float, age, stems, foliage, root, stem, fertility=0.5, asw_max=150.0,
             asw_min=0.0, asw_initial=None, soil_class="clay-loam", co2=ATMOSPHERE_CO2_PPM, water_limited=True, record_months=None, fields=None):
    """逐像元运行 3-PG（n 个林分共用同一份逐月气象与树种参数）。

    record_months：要记录的月份下标（None 为每个月都记录）；fields：只记录这些字段（缺省 ALL_FIELDS）。
    返回 dict：records（{字段: 数组 (记录数, n)}）、record_index（记录的月份下标）、notes、failed（bool 数组）。
    """
    p = dict(p)
    notes = list(monthly.notes)
    warned: set = set()
    fields = tuple(fields) if fields else ALL_FIELDS
    nmonth = len(monthly.month)
    record_set = None if record_months is None else {int(i) for i in record_months if 0 <= int(i) < nmonth}
    if soil_class in SOIL_CLASSES:
        sw_const, sw_power = SOIL_CLASSES[soil_class]
    else:
        sw_const, sw_power = p["SWconst"], p["SWpower"]
    age = _arr(age, n)
    stems = _arr(stems, n)
    foliage = _arr(foliage, n)
    root = _arr(root, n)
    stem = _arr(stem, n)
    asw_max = np.maximum(_arr(asw_max, n), 1.0)
    asw_min = np.minimum(np.maximum(_arr(asw_min, n), 0.0), asw_max)
    asw_init = _arr(asw_initial, n, np.nan)
    asw = np.where(np.isnan(asw_init), asw_max, np.minimum(np.maximum(asw_init, asw_min), asw_max))
    requested = bool(water_limited)
    water_limited = requested and monthly.rain is not None
    if requested and monthly.rain is None:
        notes.append(("no-rain-unlimited", "气象里没有降水，按土壤水分不受限制（fSW = 1）运行"))
    fert = np.minimum(np.maximum(_arr(fertility, n), 0.0), 1.0)
    f_nutr = np.ones(n) if p["fNn"] == 0 else 1 - (1 - p["fN0"]) * (1 - fert) ** p["fNn"]
    m = p["m0"] + (1 - p["m0"]) * fert
    fcalphax = p["fCalpha700"] / (2 - p["fCalpha700"])
    fcg0 = p["fCg700"] / (2 * p["fCg700"] - 1)
    pfs_power = math.log(p["pFS20"] / p["pFS2"]) / math.log(10.0)
    pfs_const = p["pFS2"] / 2 ** pfs_power
    k_gamma_f = 12 * math.log(1 + p["gammaF1"] / p["gammaF0"]) / p["tgammaF"] if p["tgammaF"] * p["gammaF1"] != 0 else 0.0
    deciduous = is_deciduous(p)
    debt = np.zeros(n)
    if deciduous and not is_leafy(int(monthly.month[0]), p):
        debt, foliage = foliage.copy(), np.zeros(n)
    failed = np.zeros(n, dtype=bool)
    nan = np.full(n, np.nan)
    rec_index, records = [], {k: [] for k in fields}

    # 按当前生物量更新林分结构并存档，同时返回本步叶面积指数。
    def record(index, extra, param_age):
        s = structure(stem, foliage, stems, p, param_age, notes, warned)
        if deciduous:
            s["lai"] = np.where(foliage <= 0, 0.0, s["lai"])
        if record_set is None or index in record_set:
            row = {"age": age, "stems_ha": stems, "biom_foliage": foliage, "biom_root": root, "biom_stem": stem, "asw_mm": asw, **s}
            rec_index.append(index)
            for k in fields:
                v = row.get(k, extra.get(k, nan))
                v = np.array(np.broadcast_to(v, (n,)), dtype=float)
                v[failed] = np.nan
                records[k].append(v)
        return s["lai"]

    zero = np.zeros(n)
    prev_lai = record(0, {"gpp": zero, "npp": zero, "evapotranspiration_mm": zero, "transpiration_mm": zero}, age)
    for i in range(1, nmonth):
        month, year = int(monthly.month[i]), int(monthly.year[i])
        days = calendar.mdays[month]  # 3-PG 约定：月日数不分闰年（2 月按 28 天）
        tmin, tmax = float(monthly.tmin[i]), float(monthly.tmax[i])
        tav = float(monthly.tmean[i]) if monthly.tmean is not None else (tmin + tmax) / 2
        rad = float(monthly.radiation[i])
        frost = float(monthly.frost_days[i])
        rain = float(monthly.rain[i]) if monthly.rain is not None else 0.0
        co2_i = float(monthly.co2[i]) if monthly.co2 is not None else float(co2)
        vpd = (_svp(tmax) - _svp(tmin)) / 2.0
        day_length = day_length_seconds(latitude, month)
        age_new = age + 1.0 / 12.0
        _ = year

        # 落叶树：落叶月叶全部凋落（记为欠账），无叶期不生长、不周转；展叶月按欠账重新长出，欠账从 NPP 扣还
        regrown = np.zeros(n, dtype=bool)
        if deciduous:
            if not is_leafy(month, p):
                leaf_loss = np.where(foliage > 0, foliage, 0.0)
                debt = debt + leaf_loss
                foliage = np.where(foliage > 0, 0.0, foliage)
                if water_limited:
                    asw = np.minimum(asw + rain, asw_max)
                age = age_new
                prev_lai = record(i, {"gpp": zero, "npp": zero, "evapotranspiration_mm": zero, "transpiration_mm": zero,
                                      "rain_interception_mm": zero, "litterfall": leaf_loss, "foliage_debt": debt,
                                      "leafless": np.ones(n)}, age_new - 1.0 / 12.0)
                continue
            regrown = (foliage <= 0) & (debt > 0)
            foliage = np.where(regrown, debt, foliage)

        with np.errstate(all="ignore"):
            age_start = age  # 年龄相关参数（SLA、密度、枝皮比例）用月初年龄（与 r3PG 一致）
            s = structure(stem, foliage, stems, p, age_start, notes, warned)
            # 生产用上月末的 LAI（上月的比叶面积）；本月刚展叶时用本月的比叶面积（与 r3PG 一致）
            lai = np.where(foliage > 0, np.where(regrown, s["lai"], prev_lai), 0.0)
            f_age = np.ones(n) if p["nAge"] == 0 else 1.0 / (1.0 + ((age / p["MaxAge"]) / p["rAge"]) ** p["nAge"])  # 月初年龄
            f_t = 0.0
            if p["Tmin"] < tav < p["Tmax"]:
                f_t = ((tav - p["Tmin"]) / (p["Topt"] - p["Tmin"])) * ((p["Tmax"] - tav) / (p["Tmax"] - p["Topt"])) ** \
                    ((p["Tmax"] - p["Topt"]) / (p["Topt"] - p["Tmin"]))
            f_frost = max(0.0, 1.0 - p["kF"] * frost / days)
            f_vpd = math.exp(-p["CoeffCond"] * vpd)
            f_sw = 1.0 / (1.0 + ((1.0 - asw / asw_max) / sw_const) ** sw_power) if water_limited else np.ones(n)
            f_calpha = fcalphax * co2_i / (350 * (fcalphax - 1) + co2_i)
            f_cg = fcg0 / (1 + (fcg0 - 1) * co2_i / 350)
            phys = np.minimum(f_vpd, f_sw) * f_age

            cover = s["canopy_closure"]
            interception = np.where(lai > 0, 1.0 - np.exp(-p["k"] * lai / cover), 0.0)
            rad_int = rad * days * interception * cover
            alpha_c = p["alphaCx"] * f_nutr * f_t * f_frost * f_calpha * phys
            gpp = p["gDM_mol"] * p["molPAR_MJ"] * alpha_c * rad_int / 100.0
            npp = gpp * p["Y"]

            # 水分
            net_rad = p["Qa"] + p["Qb"] * (rad * 1e6 / day_length) if day_length > 0 else 0.0
            conductance = (p["MinCond"] + (p["MaxCond"] - p["MinCond"]) * np.minimum(1.0, lai / p["LAIgcx"])) * phys * f_cg
            rho_air, lam, vpd_conv, e20 = 1.2, 2460000.0, 0.000622, 2.2
            def_term = rho_air * lam * (vpd_conv * vpd) * p["BLcond"]
            e_transp = conductance * (e20 * net_rad + def_term) / (conductance * (1 + e20) + p["BLcond"])
            transp = np.where((conductance > 0) & (day_length > 0) & (lai > 0), np.maximum(0.0, days * e_transp / lam * day_length), 0.0)
            if p["LAImaxIntcptn"] <= 0:
                intercept_fraction = np.where(lai > 0, p["MaxIntcptn"], 0.0)
            else:
                intercept_fraction = np.where(lai > 0, p["MaxIntcptn"] * np.minimum(1.0, lai / p["LAImaxIntcptn"]), 0.0)
            rain_intercepted = rain * intercept_fraction
            if water_limited:
                asw = asw + rain
                demand = transp + rain_intercepted
                evapotranspiration = np.minimum(asw, demand)
                asw = asw - evapotranspiration
                asw = np.minimum(asw, asw_max)
                asw = np.maximum(asw, asw_min)
                scale = np.where(demand > 0, evapotranspiration / demand, 1.0)
            else:
                evapotranspiration = transp + rain_intercepted
                scale = np.ones(n)
            gpp = gpp * scale
            npp = npp * scale

            # 落叶树的新叶欠账先从 NPP 扣还（npp 输出仍是扣还前的值）
            npp_available = npp
            if deciduous:
                pay = np.where(debt > 0, np.minimum(debt, npp), 0.0)
                debt = debt - pay
                npp_available = npp - pay

            dbh = s["dbh_cm"]
            pfs = pfs_const * dbh ** pfs_power
            p_r = p["pRx"] * p["pRn"] / (p["pRn"] + (p["pRx"] - p["pRn"]) * phys * m)
            p_s = (1 - p_r) / (1 + pfs)
            p_f = 1 - p_r - p_s
            if k_gamma_f:
                gamma_f = p["gammaF1"] * p["gammaF0"] / (p["gammaF0"] + (p["gammaF1"] - p["gammaF0"]) * np.exp(-k_gamma_f * age_start))
            else:
                gamma_f = p["gammaF1"]
            litter = gamma_f * foliage
            root_loss = p["gammaR"] * root
            foliage = foliage + npp_available * p_f - litter
            root = root + npp_available * p_r - root_loss
            stem = stem + npp_available * p_s

            # 死亡
            if p.get("tgammaN", 0) != 0:
                gamma_n = p["gammaN1"] + (p["gammaN0"] - p["gammaN1"]) * np.exp(-LN2 * (age_new / p["tgammaN"]) ** p["ngammaN"])
            else:
                gamma_n = np.full(n, float(p["gammaN1"]))
            dead_n = np.where(gamma_n > 0, gamma_n * stems / 12.0 / 100.0, 0.0)
            foliage, root, stem, stems = _remove_trees(foliage, root, stem, stems, dead_n, p)
            wsmax = p["wSx1000"] * (1000.0 / stems) ** p["thinPower"]
            need = stem * 1000.0 / stems > wsmax
            thin_n = np.zeros(n)
            if need.any():
                thin_n = np.where(need, _self_thinning(stems, stem, p), 0.0)
                foliage, root, stem, stems = _remove_trees(foliage, root, stem, stems, thin_n, p)
            age = age_new
            # 健壮性：非有限值或株数为 0 的像元失败，状态置为安全值、之后的记录为 NaN
            bad = ~(np.isfinite(foliage) & np.isfinite(root) & np.isfinite(stem) & np.isfinite(stems) & np.isfinite(asw)
                    & np.isfinite(debt) & (stems > 0)) & ~failed
            if bad.any():
                failed |= bad
                foliage[bad], root[bad], stem[bad], stems[bad], debt[bad] = 0.0, 0.0, 1e-3, 1.0, 0.0
                asw[bad] = asw_max[bad]
        prev_lai = record(i, {"gpp": gpp, "npp": npp, "evapotranspiration_mm": evapotranspiration, "transpiration_mm": transp * scale,
                              "rain_interception_mm": rain_intercepted, "f_age": f_age, "f_t": np.full(n, f_t),
                              "f_frost": np.full(n, f_frost), "f_vpd": np.full(n, f_vpd), "f_sw": f_sw, "f_nutr": f_nutr,
                              "f_phys": phys, "p_f": p_f, "p_s": p_s, "p_r": p_r, "litterfall": litter, "mortality_stems": dead_n,
                              "self_thinning_stems": thin_n, "transpiration_scale": scale, "foliage_debt": debt,
                              "leafless": np.zeros(n)}, age_start)
    return {"records": {k: np.array(v) for k, v in records.items()}, "record_index": rec_index, "notes": notes, "failed": failed}


# 在有存活株且发生死亡的像元中同步扣减株数和器官生物量。
def _remove_trees(foliage, root, stem, stems, dead, p):
    mask = (dead > 0) & (stems > 0)
    if not mask.any():
        return foliage, root, stem, stems
    dead = np.where(mask, np.minimum(dead, stems * 0.999), 0.0)
    safe = np.where(stems > 0, stems, 1.0)
    foliage = np.where(mask, foliage - p["mF"] * dead * foliage / safe, foliage)
    root = np.where(mask, root - p["mR"] * dead * root / safe, root)
    stem = np.where(mask, stem - p["mS"] * dead * stem / safe, stem)
    stems = np.where(mask, stems - dead, stems)
    return foliage, root, stem, stems


_FIRST_ROW_KEYS = {"gpp", "npp", "evapotranspiration_mm", "transpiration_mm"}
_LEAFLESS_KEYS = _FIRST_ROW_KEYS | {"rain_interception_mm", "litterfall", "foliage_debt", "leafless"}


def run_3pg(monthly, site: Site, stand: Stand, p: dict) -> ForestResult:
    """单个林分（n = 1）。返回逐月 rows（与旧逐点实现同样的键；某月不适用的量不出现在该行）。"""
    res = simulate(monthly, p, n=1, latitude=site.latitude, age=stand.age, stems=stand.stems, foliage=stand.foliage, root=stand.root,
                   stem=stand.stem, fertility=site.fertility, asw_max=site.asw_max, asw_min=site.asw_min,
                   asw_initial=site.asw_initial, soil_class=site.soil_class, co2=site.co2, water_limited=site.water_limited)
    return ForestResult(rows_from(res, monthly), res["notes"])


def rows_from(res, monthly, cell: int = 0) -> list:
    """把 simulate 的记录（每个月都记录时）换成格点 cell 的逐月 rows。"""
    rec = res["records"]
    rows = []
    for j, i in enumerate(res["record_index"]):
        row = {"year": int(monthly.year[i]), "month": int(monthly.month[i])}
        leafless = bool(rec["leafless"][j][cell] == 1.0)
        for k in ALL_FIELDS:
            if k in FLUX_FIELDS:
                if i == 0 and k not in _FIRST_ROW_KEYS:
                    continue
                if leafless and k not in _LEAFLESS_KEYS:
                    continue
                if k == "leafless":
                    if leafless:
                        row[k] = True
                    continue
            row[k] = float(rec[k][j][cell])
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# 起始林分（点模式与栅格模式共用；NaN 表示没有给）
# ---------------------------------------------------------------------------
def initial_stand(p: dict, n: int, *, age, stems, stem_biomass=None, dbh=None, foliage_biomass=None, lai=None, root_biomass=None):
    """由林龄、株数和可选的干重 / 胸径、叶重 / LAI、根重推出起始林分（数组）。返回 (age, stems, foliage, root, stem, notes)。"""
    notes = []

    # 将初始化参数展开到所有林分，以 NaN 标记未给定值。
    def a(v):
        return _arr(v, n, np.nan)

    age, stems = a(age), a(stems)
    suffix = (lambda k: f"（{k} 个像元）") if n > 1 else (lambda k: "")
    stem = a(stem_biomass)
    dbh = a(dbh)
    from_dbh = np.isnan(stem) & np.isfinite(dbh)
    stem = np.where(from_dbh, p["aWS"] * np.maximum(dbh, 0.1) ** p["nWS"] * stems / 1000.0, stem)
    miss = np.isnan(stem)
    if miss.any():
        stem = np.where(miss, p["aWS"] * 10.0 ** p["nWS"] * stems / 1000.0, stem)
        notes.append(("stand-default-stem", "没有给干生物量 stemBiomass 或平均胸径 dbhCm，按平均胸径 10 cm 起算" + suffix(int(miss.sum()))))
    sla = _age_curve(p["SLA1"], p["SLA0"], p["tSLA"], age)
    foliage = a(foliage_biomass)
    lai = a(lai)
    foliage = np.where(np.isnan(foliage) & np.isfinite(lai), lai / (sla * 0.1), foliage)
    if p.get("fullCanAge", 0) <= 0:
        closure = np.ones(n)
    else:
        closure = np.where(age >= p["fullCanAge"], 1.0, (age + 0.01) / p["fullCanAge"])
    miss = np.isnan(foliage)
    if miss.any():
        foliage = np.where(miss, 3.0 * closure / (sla * 0.1), foliage)
        text = f"按 LAI = 3 × 郁闭进度（{float(closure[miss][0]):.2f}）起算" if n == 1 else "按 LAI = 3 × 郁闭进度起算"
        notes.append(("stand-default-foliage", "没有给叶生物量或 LAI，" + text + suffix(int(miss.sum()))))
    if is_deciduous(p):
        zero = foliage <= 0
        if zero.any():
            foliage = np.where(zero, 3.0 * closure / (sla * 0.1), foliage)
            notes.append(("stand-deciduous-foliage", "落叶树的起始叶量为 0 时来年不会展叶：按夏季 LAI = 3 × 郁闭进度起算（落叶树请给夏季叶量或 LAI）"
                          + suffix(int(zero.sum()))))
    root = a(root_biomass)
    miss = np.isnan(root)
    if miss.any():
        root = np.where(miss, 0.25 * stem, root)
        notes.append(("stand-default-root", "没有给根生物量 rootBiomass，按干生物量的 25% 起算" + suffix(int(miss.sum()))))
    return age, stems, foliage, root, stem, notes


# ---------------------------------------------------------------------------
# 逐日对齐：月末状态按日插值；与作物 / 果园分支同一套字段
# ---------------------------------------------------------------------------
STAGE_CODES = {"leafless": 0, "leaf-out": 1, "leaf-on": 2, "leaf-fall": 3, "failed": 5}
STAGE_NAMES = {"leafless": "无叶期", "leaf-out": "展叶", "leaf-on": "有叶期", "leaf-fall": "落叶", "evergreen": "常绿", "failed": "计算失败"}


# 按实际历法为每个气象月份生成月末日期。
def month_end_dates(monthly):
    return [dt.date(int(y), int(mo), calendar.monthrange(int(y), int(mo))[1]) for y, mo in zip(monthly.year, monthly.month)]


# 区分常绿、展叶、落叶、有叶和无叶月份。
def stage_of_month(month: int, p: dict) -> str:
    if not is_deciduous(p):
        return "evergreen"
    if month == int(p.get("leafgrow", 0)):
        return "leaf-out"
    if month == int(p.get("leaffall", 0)):
        return "leaf-fall"
    return "leaf-on" if is_leafy(month, p) else "leafless"


# 将物候阶段转换为栅格编码，未知阶段沿用缺省码 2。
def stage_code(name: str) -> int:
    return STAGE_CODES.get(name, 2)


def soil_moisture(asw, asw_max, smw, smfc):
    """3-PG 的可用水 ASW 换成与作物分支同口径的根区体积含水量：SMW + (ASW / ASWmax)·(SMFC − SMW)。"""
    return smw + np.clip(asw / np.maximum(asw_max, 1e-6), 0.0, 1.0) * (smfc - smw)


def daily_plan(month_dates, out_dates):
    """每个输出日期的插值方案：(k0, k1, w, 所在月下标)；超出月末序列范围的日期返回 None。"""
    plan = []
    ords = np.array([d.toordinal() for d in month_dates])
    for d in out_dates:
        o = d.toordinal()
        if o < ords[0] or o > ords[-1]:
            plan.append(None)
            continue
        k1 = int(np.searchsorted(ords, o, side="left"))
        if ords[k1] == o:
            plan.append((k1, k1, 0.0, k1))
            continue
        k0 = k1 - 1
        w = (o - ords[k0]) / (ords[k1] - ords[k0])
        plan.append((k0, k1, w, k1))  # 所在月 = 下一个月末（同年同月）
    return plan


# 收集日期插值涉及的月索引，去重后按时间顺序排列。
def needed_months(plan):
    out = set()
    for item in plan:
        if item is not None:
            out.update((item[0], item[1], item[3]))
    return sorted(out)


DAILY_FIELDS_NEEDED = ("lai", "height_m", "crown_cover", "asw_mm", "f_sw", "leafless", "stems_ha", "dbh_cm", "crown_width_m",
                       "crown_length_m", "crown_base_m", "volume_m3_ha", "biom_stem", "biom_foliage", "sla", "foliage_debt")
LEAF_PHENOLOGY_DEFAULTS = {"GDD_LEAF_START": 120.0, "GDD_LEAF_FULL": 400.0, "TBASE_LEAF": 5.0, "DL_FALL": 11.0, "T_FALL": -2.0, "FALL_DAYS": 30.0}


def leaf_phenology(dates, tmin, tmax, latitude: float, p: dict):
    """落叶树的逐日叶量比例 0–1（逐日气象，2026-12-08）：每年 1 月 1 日（南半球 7 月 1 日）起累计 > TBASE_LEAF 的积温，
    GDD_LEAF_START 开始展叶、GDD_LEAF_FULL 展叶完成（线性）；9 月起（南半球 3 月起）日长短于 DL_FALL 或最低气温低于 T_FALL 时开始落叶，
    FALL_DAYS 天内落完。返回 (比例数组, 阶段名列表：leafless / leaf-out / leaf-on / leaf-fall)。常绿树返回 None。"""
    if not is_deciduous(p):
        return None
    q = {k: float(p.get(k, v)) for k, v in LEAF_PHENOLOGY_DEFAULTS.items()}
    from .atmosphere import day_length

    doy = np.array([d.timetuple().tm_yday for d in dates])
    daylen = day_length(doy, latitude, 0.0)
    tmean = (np.asarray(tmin) + np.asarray(tmax)) / 2.0
    south = latitude < 0
    frac = np.zeros(len(dates))
    names = []
    gdd, fall_start, prev = 0.0, None, 0.0
    for i, d in enumerate(dates):
        new_year = (d.month == 7 and d.day == 1) if south else (d.month == 1 and d.day == 1)
        if new_year or i == 0:
            gdd, fall_start = 0.0, None
        gdd += max(0.0, tmean[i] - q["TBASE_LEAF"])
        autumn = (d.month >= 3 and d.month < 7) if south else d.month >= 9
        if fall_start is None and autumn and prev > 0 and (daylen[i] < q["DL_FALL"] or tmin[i] < q["T_FALL"]):
            fall_start = i
        if fall_start is not None:
            f = max(0.0, 1.0 - (i - fall_start) / max(q["FALL_DAYS"], 1.0))
            name = "leaf-fall" if f > 0 else "leafless"
        else:
            f = float(np.clip((gdd - q["GDD_LEAF_START"]) / max(q["GDD_LEAF_FULL"] - q["GDD_LEAF_START"], 1.0), 0.0, 1.0))
            name = "leafless" if f <= 0 else ("leaf-on" if f >= 1 else "leaf-out")
        frac[i], prev = f, f
        names.append(name)
    return frac, names


def daily_states(res, monthly, p: dict, traits: dict, plan, *, smw, smfc, asw_max, water_limited: bool, phenology=None):
    """把逐月记录按日期插值成与作物 / 果园分支同一套字段的逐日状态。

    plan 来自 daily_plan（None 的日期给 NaN）。连续量（LAI、树高、覆盖度、土壤水、胸径、株数、材积……）在相邻两个月末之间线性插值；
    水分胁迫（fSW）取日期所在月。落叶树给了 phenology（每个输出日期的 (叶量比例, 阶段名)，来自 leaf_phenology）时，
    LAI = 夏季叶量（无叶期取 3-PG 记下的展叶欠账）按月插值 × 逐日叶量比例，展叶、落叶按日；没给时按月插值（展叶、落叶分摊在
    leafgrow / leaffall 那个月）、阶段取所在月。返回 (dict{字段: (日期数, n)}, 阶段名列表)。"""
    rec = res["records"]
    pos = {mi: j for j, mi in enumerate(res["record_index"])}
    n = int(np.asarray(res["failed"]).size)
    nd = len(plan)
    out = {k: np.full((nd, n), np.nan) for k in ("lai", "lai_senescent", "canopy_height", "cover", "soil_moisture", "water_stress",
                                                 "stems", "dbh", "crown_diameter", "crown_length", "crown_base", "volume", "above_ground",
                                                 "cab", "vcmax25", "cdm", "cw", "prospect_n", "stage")}
    stages = []
    smw = np.broadcast_to(np.asarray(smw, dtype=float), (n,))
    smfc = np.broadcast_to(np.asarray(smfc, dtype=float), (n,))
    asw_max = np.broadcast_to(np.asarray(asw_max, dtype=float), (n,))
    for d, item in enumerate(plan):
        if item is None:
            stages.append(None)
            continue
        k0, k1, w, km = item
        j0, j1, jm = pos[k0], pos[k1], pos[km]

        # 按目标日期的权重在两条月记录间线性插值。
        def lin(name):
            return (1.0 - w) * rec[name][j0] + w * rec[name][j1]

        if phenology is not None and is_deciduous(p):
            potential = {j: np.where(rec["leafless"][j] == 1.0, rec["foliage_debt"][j] * rec["sla"][j] * 0.1, rec["lai"][j]) for j in (j0, j1)}
            lai = ((1.0 - w) * potential[j0] + w * potential[j1]) * phenology[d][0]
        else:
            lai = lin("lai")
        out["lai"][d] = lai
        out["lai_senescent"][d] = np.where(np.isfinite(lai), 0.0, np.nan)
        out["canopy_height"][d] = lin("height_m")
        out["cover"][d] = lin("crown_cover")
        if water_limited:
            out["soil_moisture"][d] = soil_moisture(lin("asw_mm"), asw_max, smw, smfc)
        fsw = rec["f_sw"][jm]
        out["water_stress"][d] = np.where(rec["leafless"][jm] == 1.0, np.nan, fsw)
        for src, dst in (("stems_ha", "stems"), ("dbh_cm", "dbh"), ("crown_width_m", "crown_diameter"), ("crown_length_m", "crown_length"),
                         ("crown_base_m", "crown_base"), ("volume_m3_ha", "volume")):
            out[dst][d] = lin(src)
        out["above_ground"][d] = lin("biom_stem") + lin("biom_foliage")
        leafy = lai > 0
        cdm = 1.0 / (lin("sla") * 10.0)
        out["cab"][d] = np.where(leafy, traits["CABMAX"], np.nan)
        out["vcmax25"][d] = np.where(leafy, traits["VCMAX25"], np.nan)
        out["cdm"][d] = np.where(leafy, cdm, np.nan)
        out["cw"][d] = np.where(leafy, cdm * traits["CW_RATIO"], np.nan)
        out["prospect_n"][d] = np.where(leafy, traits["PROSPECT_N"], np.nan)
        name = phenology[d][1] if (phenology is not None and is_deciduous(p)) else stage_of_month(int(monthly.month[km]), p)
        stages.append(name)
        out["stage"][d] = np.where(np.isfinite(lai), stage_code(name), STAGE_CODES["failed"])
    return out, stages
