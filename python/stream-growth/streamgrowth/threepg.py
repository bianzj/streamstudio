# -*- coding: utf-8 -*-
"""3-PG 林分生长模型（单树种、同龄林；3-PGpjs 的光、蒸腾与生理修正，3-PGmix 的树高 / 冠幅 / 冠长异速关系）。

StreamStudio 自有实现，按公开文献的方程编写：Landsberg & Waring (1997) Forest Ecology and Management 95:209–228；
Sands & Landsberg (2002) FEM 163:273–292（3-PGpjs）；Forrester & Tang (2016) Ecological Modelling 319:233–254（3-PGmix 的异速关系）。
r3PG（Trotsiuk et al. 2020，GPL-3）只用作数值对照，代码不取自它。逐月步进，时间约定与 r3PG 相同：
第一个月输出初始状态，此后每个月用该月气象生长一次。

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
"""
from __future__ import annotations

import calendar
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

DATA = Path(__file__).with_name("data") / "threepg_species.json"
SOIL_CLASSES = {  # 3-PG 的土壤类别 → (SWconst, SWpower)
    "sand": (0.7, 9.0), "sandy-loam": (0.6, 7.0), "clay-loam": (0.5, 5.0), "clay": (0.4, 3.0),
}
_MID_MONTH = [sum(calendar.mdays[1:m]) + 15 for m in range(1, 13)]  # 月中日序（与 r3PG 一致）
LN2 = math.log(2.0)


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


@dataclass
class Stand:
    age: float  # 年
    stems: float  # 株 ha-1
    foliage: float  # t DM ha-1
    root: float
    stem: float  # 含枝、皮


@dataclass
class Site:
    latitude: float
    fertility: float = 0.5
    soil_class: str = "clay-loam"  # sand | sandy-loam | clay-loam | clay | species
    asw_max: float = 150.0
    asw_min: float = 0.0
    asw_initial: float | None = None
    co2: float = 400.0
    water_limited: bool = True


@dataclass
class ForestResult:
    rows: list
    notes: list = field(default_factory=list)


def _svp(t):
    return 6.1078 * math.exp(17.269 * t / (237.3 + t))


def day_length_seconds(latitude: float, month: int) -> float:
    s_lat, c_lat = math.sin(math.radians(latitude)), math.cos(math.radians(latitude))
    sin_dec = 0.4 * math.sin(0.0172 * (_MID_MONTH[month - 1] - 80))
    cos_h0 = -sin_dec * s_lat / (c_lat * math.sqrt(1 - sin_dec ** 2))
    if cos_h0 > 1:
        fraction = 0.0
    elif cos_h0 < -1:
        fraction = 1.0
    else:
        fraction = math.acos(cos_h0) / math.pi
    return 86400.0 * fraction


def _age_curve(final, initial, half_age, age, power=2.0):
    """3-PG 的年龄过渡函数：final + (initial − final)·exp(−ln2·(age/half)^power)。"""
    if half_age <= 0:
        return final
    return final + (initial - final) * math.exp(-LN2 * (age / half_age) ** power)


def _self_thinning(stems, stem_mass, p):
    """自疏：返回死亡株数（3-PG 的牛顿迭代，精度 1/1000 株每千株，最多 5 次）。"""
    n = stems / 1000.0
    x1 = 1000.0 * p["mS"] * stem_mass / stems
    for _ in range(5):
        x2 = p["wSx1000"] * n ** (1 - p["thinPower"])
        f = x2 - x1 * n - (1 - p["mS"]) * stem_mass
        df = (1 - p["thinPower"]) * x2 / n - x1
        dn = -f / df
        n += dn
        if n <= 0:
            n = 1e-3
        if abs(dn) <= 1e-3:
            break
    return max(0.0, stems - 1000.0 * n)


def _is_leafy(month, p):
    grow, fall = int(p.get("leafgrow", 0)), int(p.get("leaffall", 0))
    if grow == 0 and fall == 0:
        return True
    if grow < fall:  # 北半球：grow ≤ 月 < fall 有叶
        return grow <= month < fall
    return month >= grow or month < fall  # 南半球


def structure(stand: Stand, p: dict, age: float, notes: list, warned: set) -> dict:
    """由生物量与株数算林分结构。"""
    stems = max(stand.stems, 1e-6)
    av_stem = stand.stem * 1000.0 / stems  # kg/株
    dbh = (av_stem / p["aWS"]) ** (1.0 / p["nWS"])
    basal_area = (dbh / 200.0) ** 2 * math.pi * stems
    density = _age_curve(p["rhoMax"], p["rhoMin"], p["tRho"], age, 1.0)
    competition = density * basal_area
    sla = _age_curve(p["SLA1"], p["SLA0"], p["tSLA"], age)
    lai = stand.foliage * sla * 0.1
    if p.get("aH", 0) > 0:
        height = p["aH"] * dbh ** p["nHB"] * (competition ** p["nHC"] if p.get("nHC", 0) else 1.0)
    else:
        height = 1.3 + 30.0 * (1.0 - math.exp(-0.035 * dbh)) ** 1.2
        if "height" not in warned:
            warned.add("height")
            notes.append(("height-empirical", "树种参数没有树高异速关系（aH = 0），树高按通用经验式 1.3 + 30·(1 − e^(−0.035·D))^1.2 估算"))
    cover_age = 1.0 if p.get("fullCanAge", 0) <= 0 or age >= p["fullCanAge"] else (age + 0.01) / p["fullCanAge"]
    if p.get("aK", 0) > 0:
        crown_width = p["aK"] * dbh ** p["nKB"] * height ** p.get("nKH", 0) * (competition ** p["nKC"] if p.get("nKC", 0) else 1.0)
    else:
        cover = 0.75 * cover_age  # 林内树冠覆盖度缺省 0.75
        crown_width = math.sqrt(4.0 * cover * 10000.0 / (math.pi * stems))
        if "crown" not in warned:
            warned.add("crown")
            notes.append(("crown-from-cover", "树种参数没有冠幅异速关系（aK = 0），冠幅按林内树冠覆盖度 0.75 × 郁闭进度与株数反推"))
    if p.get("aHL", 0) > 0:
        crown_length = p["aHL"] * dbh ** p["nHLB"] * (lai ** p["nHLL"] if p.get("nHLL", 0) and lai > 0 else 1.0) * \
            (competition ** p["nHLC"] if p.get("nHLC", 0) else 1.0)
    else:
        crown_length = 0.5 * height
        if "crownlength" not in warned:
            warned.add("crownlength")
            notes.append(("crown-length-empirical", "树种参数没有冠长异速关系（aHL = 0），冠长按树高的一半"))
    crown_length = min(crown_length, height)
    frac_bb = _age_curve(p["fracBB1"], p["fracBB0"], p["tBB"], age, 1.0)
    volume = stand.stem * (1 - frac_bb) / density
    canopy_cover = min(1.0, stems * math.pi * (crown_width / 2) ** 2 / 10000.0)
    return {"dbh_cm": dbh, "basal_area_m2_ha": basal_area, "height_m": height, "crown_width_m": crown_width,
            "crown_length_m": crown_length, "crown_base_m": max(0.0, height - crown_length), "lai": lai, "sla": sla,
            "wood_density": density, "frac_bb": frac_bb, "volume_m3_ha": volume, "crown_cover": canopy_cover,
            "canopy_closure": cover_age, "competition": competition, "stem_mass_kg_tree": av_stem}


def run_3pg(monthly, site: Site, stand: Stand, p: dict) -> ForestResult:
    p = dict(p)
    notes = list(monthly.notes)
    warned: set = set()
    if site.soil_class in SOIL_CLASSES:
        sw_const, sw_power = SOIL_CLASSES[site.soil_class]
    else:
        sw_const, sw_power = p["SWconst"], p["SWpower"]
    asw_max = max(site.asw_max, 1.0)
    asw_min = min(max(site.asw_min, 0.0), asw_max)
    asw = asw_max if site.asw_initial is None else min(max(site.asw_initial, asw_min), asw_max)
    water_limited = site.water_limited and monthly.rain is not None
    if site.water_limited and monthly.rain is None:
        notes.append(("no-rain-unlimited", "气象里没有降水，按土壤水分不受限制（fSW = 1）运行"))
    fertility = min(max(site.fertility, 0.0), 1.0)
    f_nutr = 1.0 if p["fNn"] == 0 else 1 - (1 - p["fN0"]) * (1 - fertility) ** p["fNn"]
    m = p["m0"] + (1 - p["m0"]) * fertility
    fcalphax = p["fCalpha700"] / (2 - p["fCalpha700"])
    fcg0 = p["fCg700"] / (2 * p["fCg700"] - 1)
    pfs_power = math.log(p["pFS20"] / p["pFS2"]) / math.log(10.0)
    pfs_const = p["pFS2"] / 2 ** pfs_power
    k_gamma_f = 12 * math.log(1 + p["gammaF1"] / p["gammaF0"]) / p["tgammaF"] if p["tgammaF"] * p["gammaF1"] != 0 else 0.0
    deciduous = int(p.get("leafgrow", 0)) != 0 or int(p.get("leaffall", 0)) != 0
    debt = 0.0
    if deciduous and not _is_leafy(int(monthly.month[0]), p):
        debt, stand.foliage = stand.foliage, 0.0

    rows = []

    def record(index, extra, param_age=None):
        s = structure(stand, p, stand.age if param_age is None else param_age, notes, warned)
        if deciduous and stand.foliage <= 0:
            s["lai"] = 0.0
        row = {"year": int(monthly.year[index]), "month": int(monthly.month[index]), "age": stand.age, "stems_ha": stand.stems,
               "biom_foliage": stand.foliage, "biom_root": stand.root, "biom_stem": stand.stem, "asw_mm": asw, **s}
        row.update(extra)
        rows.append(row)

    record(0, {"gpp": 0.0, "npp": 0.0, "evapotranspiration_mm": 0.0, "transpiration_mm": 0.0})
    for i in range(1, len(monthly.month)):
        month, year = int(monthly.month[i]), int(monthly.year[i])
        days = calendar.mdays[month]  # 3-PG 约定：月日数不分闰年（2 月按 28 天）
        tmin, tmax = float(monthly.tmin[i]), float(monthly.tmax[i])
        tav = float(monthly.tmean[i]) if monthly.tmean is not None else (tmin + tmax) / 2
        rad = float(monthly.radiation[i])
        frost = float(monthly.frost_days[i])
        rain = float(monthly.rain[i]) if monthly.rain is not None else 0.0
        co2 = float(monthly.co2[i]) if monthly.co2 is not None else site.co2
        vpd = (_svp(tmax) - _svp(tmin)) / 2.0
        day_length = day_length_seconds(site.latitude, month)
        age = stand.age + 1.0 / 12.0

        # 落叶树：落叶月叶全部凋落（记为欠账），无叶期不生长、不周转；展叶月按欠账重新长出，欠账从 NPP 扣还
        leaf_loss = 0.0
        regrown = False
        if deciduous:
            if not _is_leafy(month, p):
                if stand.foliage > 0:
                    debt += stand.foliage
                    leaf_loss = stand.foliage
                    stand.foliage = 0.0
                if water_limited:
                    asw = min(asw + rain, asw_max)
                stand.age = age
                record(i, {"gpp": 0.0, "npp": 0.0, "evapotranspiration_mm": 0.0, "transpiration_mm": 0.0, "rain_interception_mm": 0.0,
                           "litterfall": leaf_loss, "foliage_debt": debt, "leafless": True}, param_age=age - 1.0 / 12.0)
                continue
            if stand.foliage <= 0 and debt > 0:
                stand.foliage = debt
                regrown = True

        age_start = stand.age  # 年龄相关参数（SLA、密度、枝皮比例）用月初年龄（与 r3PG 一致）
        s = structure(stand, p, age_start, notes, warned)
        # 生产用上月末的 LAI（上月的比叶面积）；本月刚展叶时用本月的比叶面积（与 r3PG 一致）
        lai = (s["lai"] if regrown else rows[-1]["lai"]) if stand.foliage > 0 else 0.0
        sla = s["sla"]
        f_age = 1.0 if p["nAge"] == 0 else 1.0 / (1.0 + ((stand.age / p["MaxAge"]) / p["rAge"]) ** p["nAge"])  # 月初年龄（与 r3PG 一致）
        f_t = 0.0
        if p["Tmin"] < tav < p["Tmax"]:
            f_t = ((tav - p["Tmin"]) / (p["Topt"] - p["Tmin"])) * ((p["Tmax"] - tav) / (p["Tmax"] - p["Topt"])) ** \
                ((p["Tmax"] - p["Topt"]) / (p["Topt"] - p["Tmin"]))
        f_frost = max(0.0, 1.0 - p["kF"] * frost / days)
        f_vpd = math.exp(-p["CoeffCond"] * vpd)
        f_sw = 1.0 / (1.0 + ((1.0 - asw / asw_max) / sw_const) ** sw_power) if water_limited else 1.0
        f_calpha = fcalphax * co2 / (350 * (fcalphax - 1) + co2)
        f_cg = fcg0 / (1 + (fcg0 - 1) * co2 / 350)
        phys = min(f_vpd, f_sw) * f_age

        cover = s["canopy_closure"]
        interception = 1.0 - math.exp(-p["k"] * lai / cover) if lai > 0 else 0.0
        rad_int = rad * days * interception * cover
        alpha_c = p["alphaCx"] * f_nutr * f_t * f_frost * f_calpha * phys
        gpp = p["gDM_mol"] * p["molPAR_MJ"] * alpha_c * rad_int / 100.0
        npp = gpp * p["Y"]

        # 水分
        net_rad = p["Qa"] + p["Qb"] * (rad * 1e6 / day_length) if day_length > 0 else 0.0
        conductance = (p["MinCond"] + (p["MaxCond"] - p["MinCond"]) * min(1.0, lai / p["LAIgcx"])) * phys * f_cg
        transp = 0.0
        if conductance > 0 and day_length > 0 and lai > 0:
            rho_air, lam, vpd_conv, e20 = 1.2, 2460000.0, 0.000622, 2.2
            def_term = rho_air * lam * (vpd_conv * vpd) * p["BLcond"]
            e_transp = conductance * (e20 * net_rad + def_term) / (conductance * (1 + e20) + p["BLcond"])
            transp = max(0.0, days * e_transp / lam * day_length)
        intercept_fraction = 0.0
        if lai > 0:
            intercept_fraction = p["MaxIntcptn"] if p["LAImaxIntcptn"] <= 0 else p["MaxIntcptn"] * min(1.0, lai / p["LAImaxIntcptn"])
        rain_intercepted = rain * intercept_fraction
        scale = 1.0
        if water_limited:
            asw += rain
            demand = transp + rain_intercepted
            evapotranspiration = min(asw, demand)
            asw -= evapotranspiration
            if asw > asw_max:
                asw = asw_max
            if asw < asw_min:
                asw = asw_min
            scale = evapotranspiration / demand if demand > 0 else 1.0
        else:
            evapotranspiration = transp + rain_intercepted
        gpp *= scale
        npp *= scale

        # 落叶树的新叶欠账先从 NPP 扣还（npp 输出仍是扣还前的值）
        npp_available = npp
        if deciduous and debt > 0:
            pay = min(debt, npp)
            debt -= pay
            npp_available = npp - pay

        dbh = s["dbh_cm"]
        pfs = pfs_const * dbh ** pfs_power
        p_r = p["pRx"] * p["pRn"] / (p["pRn"] + (p["pRx"] - p["pRn"]) * phys * m)
        p_s = (1 - p_r) / (1 + pfs)
        p_f = 1 - p_r - p_s
        gamma_f = p["gammaF1"] * p["gammaF0"] / (p["gammaF0"] + (p["gammaF1"] - p["gammaF0"]) * math.exp(-k_gamma_f * age_start)) \
            if k_gamma_f else p["gammaF1"]
        litter = gamma_f * stand.foliage
        root_loss = p["gammaR"] * stand.root
        stand.foliage += npp_available * p_f - litter
        stand.root += npp_available * p_r - root_loss
        stand.stem += npp_available * p_s

        # 死亡
        dead_n = 0.0
        if p.get("tgammaN", 0) != 0:
            gamma_n = p["gammaN1"] + (p["gammaN0"] - p["gammaN1"]) * math.exp(-LN2 * (age / p["tgammaN"]) ** p["ngammaN"])
        else:
            gamma_n = p["gammaN1"]
        if gamma_n > 0:
            dead_n = gamma_n * stand.stems / 12.0 / 100.0
            _remove_trees(stand, dead_n, p)
        thin_n = 0.0
        wsmax = p["wSx1000"] * (1000.0 / stand.stems) ** p["thinPower"]
        if stand.stem * 1000.0 / stand.stems > wsmax:
            thin_n = _self_thinning(stand.stems, stand.stem, p)
            _remove_trees(stand, thin_n, p)
        stand.age = age
        record(i, {"gpp": gpp, "npp": npp, "evapotranspiration_mm": evapotranspiration, "transpiration_mm": transp * scale,
                   "rain_interception_mm": rain_intercepted, "f_age": f_age, "f_t": f_t, "f_frost": f_frost, "f_vpd": f_vpd,
                   "f_sw": f_sw, "f_nutr": f_nutr, "f_phys": phys, "p_f": p_f, "p_s": p_s, "p_r": p_r,
                   "litterfall": litter + leaf_loss, "mortality_stems": dead_n, "self_thinning_stems": thin_n,
                   "transpiration_scale": scale, "foliage_debt": debt}, param_age=age_start)
    return ForestResult(rows, notes)


def _remove_trees(stand: Stand, dead: float, p: dict):
    if dead <= 0 or stand.stems <= 0:
        return
    dead = min(dead, stand.stems * 0.999)
    stand.foliage -= p["mF"] * dead * stand.foliage / stand.stems
    stand.root -= p["mR"] * dead * stand.root / stand.stems
    stand.stem -= p["mS"] * dead * stand.stem / stand.stems
    stand.stems -= dead
