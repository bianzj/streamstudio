# -*- coding: utf-8 -*-
"""生长模型的气象输入：读逐日 / 逐月 CSV、补缺、换算，逐日聚合成逐月（3-PG 用）。

逐日 CSV（第一行是表头，列名不分大小写，以 # 开头的行忽略）：

| 量 | 列名（任一） | 单位 | 缺失时 |
|---|---|---|---|
| 日期 | date / day / time（YYYY-MM-DD、YYYY/MM/DD 或 YYYYMMDD），或 year + doy 两列 | | 必需 |
| 最低、最高气温 | tmin / tmin_c / t_min，tmax / tmax_c / t_max | °C | 必需（可只给日均温 tmean，按日较差 10 °C 拆，标注降级） |
| 日均温 | tmean / tavg / temp | °C | 取 (tmin+tmax)/2 |
| 短波辐射 | radiation / srad / rad / irrad / ssrd（MJ m⁻² d⁻¹）；srad_wm2 / radiation_wm2（日均 W m⁻²） | | 按 Hargreaves 由气温日较差估算（标注降级） |
| 水汽压 | vap_hpa / vap（hPa）、vap_kpa / ea_kpa（kPa）；或 rh（%）、tdew（°C） | | 取露点 = 最低气温（标注降级） |
| 风速 | wind / wind2m / u2（2 m，m s⁻¹）；wind10m / u10（10 m，按对数廓线换到 2 m） | | 2 m s⁻¹（标注降级） |
| 降水 | rain / prcp / precip / precipitation / tp（mm d⁻¹） | | 视为没有降水数据：作物按潜在产量（无水分限制）运行，森林按土壤水不受限运行（标注降级） |

逐月 CSV（有 year、month 两列、没有 date 列时按逐月读）：tmin、tmax（月均 °C）、rain（月总 mm）、srad（月均日辐射 MJ m⁻² d⁻¹）、
frost_days（霜冻日数，可缺，缺时由月均最低气温估算）、co2（ppm，可缺）。

个别日期缺行或个别值缺失时线性插值补齐（首尾外推取最近值），补了多少写进 notes；有效值少于一半的量按“缺失”处理。
−999 / −9999 / 9999 这类缺测值与超出合理范围（PLAUSIBLE）的值按缺测处理。NASA POWER 下载的 CSV（“-END HEADER-”说明块、
YEAR + DOY、T2M_MAX / T2M_MIN / T2M / ALLSKY_SFC_SW_DWN / T2MDEW / WS2M / PRECTOTCORR 列）可直接读。
"""
from __future__ import annotations

import calendar
import csv
import datetime as dt
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .atmosphere import extraterrestrial_radiation

ALIASES = {
    "date": ("date", "day", "time", "datetime"),
    "year": ("year", "yr"),
    "month": ("month", "mon"),
    "doy": ("doy", "day_of_year", "jday"),
    "tmin": ("tmin", "tmin_c", "t_min", "tmn", "tmp_min", "min_temp", "t2m_min"),
    "tmax": ("tmax", "tmax_c", "t_max", "tmx", "tmp_max", "max_temp", "t2m_max"),
    "tmean": ("tmean", "tavg", "temp", "tmean_c", "tmp_ave", "t2m"),
    "radiation": ("radiation", "srad", "rad", "irrad", "ssrd", "radiation_mj", "srad_mj", "solar_rad", "rs", "allsky_sfc_sw_dwn"),
    "radiation_wm2": ("srad_wm2", "radiation_wm2", "rad_wm2", "swdown"),
    "vap_hpa": ("vap_hpa", "vap", "ea_hpa"),
    "vap_kpa": ("vap_kpa", "ea_kpa", "ea"),
    "rh": ("rh", "relhum", "rhum", "relative_humidity", "rh2m"),
    "tdew": ("tdew", "dewpoint", "d2m", "tdew_c", "t2mdew"),
    "wind": ("wind", "wind2m", "u2", "ws", "wind_speed", "ws2m"),
    "wind10": ("wind10m", "u10", "wind10", "ws10", "ws10m"),
    "rain": ("rain", "prcp", "precip", "precipitation", "tp", "pre", "rain_mm", "prectotcorr", "prectot"),
    "frost_days": ("frost_days", "frostdays", "frost"),
    "co2": ("co2",),
}


# 逐日量的合理范围（超出按缺测处理后插值）；露点也接受 K（> 150 时换算），辐射也接受 J、kJ m⁻² d⁻¹（换算后再限幅）
PLAUSIBLE = {"tmin": (-60, 60), "tmax": (-60, 60), "tmean": (-60, 60), "radiation": (0, 4.5e7), "radiation_wm2": (0, 500),
             "vap_hpa": (0, 200), "vap_kpa": (0, 20), "rh": (0, 100), "tdew": (-80, 340), "wind": (0, 60), "wind10": (0, 80),
             "rain": (0, 1000)}


# 区分气象格式或观测问题与下游生长计算异常。
class WeatherError(ValueError):
    pass


# 以日期对齐逐日气温、辐射等驱动，并保存来源和补缺提示。
@dataclass
class DailyWeather:
    dates: list
    tmin: np.ndarray
    tmax: np.ndarray
    radiation: np.ndarray  # MJ m-2 d-1
    vap: np.ndarray  # hPa
    wind: np.ndarray  # m s-1 at 2 m
    rain: np.ndarray | None  # mm d-1；None 表示没有降水数据
    notes: list = field(default_factory=list)  # [(code, message)]
    source: str = ""

    # 用每日最低与最高温度的算术平均近似日均温。
    @property
    def tmean(self):
        return (self.tmin + self.tmax) / 2.0


# 按年、月对齐林分驱动，保留可选的月均温观测。
@dataclass
class MonthlyWeather:
    year: np.ndarray
    month: np.ndarray
    tmin: np.ndarray
    tmax: np.ndarray
    rain: np.ndarray | None  # mm month-1
    radiation: np.ndarray  # MJ m-2 d-1（月均日辐射）
    frost_days: np.ndarray
    co2: np.ndarray | None = None
    notes: list = field(default_factory=list)
    source: str = ""
    tmean: np.ndarray | None = None  # 月均温；缺省 (tmin + tmax) / 2


# 去掉时间部分后尝试支持的日期格式，失败时报告原始值。
def _parse_date(text: str) -> dt.date:
    text = text.strip().split("T")[0].split(" ")[0]
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y%m%d", "%Y.%m.%d", "%d/%m/%Y"):
        try:
            return dt.datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    raise WeatherError(f"无法识别的日期：{text!r}")


# 将缺失、非法或约定的无效数值统一转为 NaN。
def _number(text, key: str | None = None):
    try:
        value = float(str(text).strip())
    except (TypeError, ValueError):
        return math.nan
    if not math.isfinite(value) or value <= -900:  # -999、-9999 等负缺测值
        return math.nan
    # 辐射列可为 J m⁻² d⁻¹（最高 ~4.5e7，如 ERA5 ssrd）或 kJ m⁻² d⁻¹，不能在单位换算前被 < 9000 截掉，
    # 由 PLAUSIBLE["radiation"] = (0, 4.5e7) 校验。其余气象量合理上限均远低于 9000，保留 9999 缺测拦截。
    if key != "radiation" and value >= 9000:
        return math.nan
    return value


# 读取可带 BOM 的气象表，返回表头、字段映射与数据行。
def _read_table(path: Path):
    text = path.read_text(encoding="utf-8-sig")
    if "-END HEADER-" in text:  # NASA POWER 的 CSV：说明块之后才是表
        text = text.split("-END HEADER-", 1)[1]
    lines = [line for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    if not lines:
        raise WeatherError(f"气象文件是空的：{path}")
    dialect = csv.Sniffer().sniff(lines[0], delimiters=",;\t ") if not ("," in lines[0]) else csv.excel
    rows = list(csv.reader(lines, dialect))
    header = [name.strip().lower() for name in rows[0]]
    columns = {}
    for key, names in ALIASES.items():
        for name in names:
            if name in header:
                columns[key] = header.index(name)
                break
    return header, columns, rows[1:]


def _fill(values: np.ndarray, label: str, notes: list, *, minimum_fraction=0.5):
    """线性插值补缺；有效值不足 minimum_fraction 时返回 None。"""
    finite = np.isfinite(values)
    if finite.sum() < max(1, minimum_fraction * values.size):
        return None
    if finite.all():
        return values
    index = np.arange(values.size)
    filled = np.interp(index, index[finite], values[finite])
    notes.append(("weather-gaps", f"气象 {label} 有 {int((~finite).sum())} 个缺测值，已线性插值补齐"))
    return filled


def saturation_vapour_pressure_hpa(t_c):
    """2026-12-08 公式统一（规范 §1.21）：与引擎同式的 Tetens，实现在 atmosphere.saturation_vapour_pressure_hpa。"""
    from .atmosphere import saturation_vapour_pressure_hpa as _tetens

    return _tetens(t_c)


def read_daily(path, latitude: float, *, since=None, until=None, min_days=10) -> DailyWeather:
    """时间窗在补缺与单位判别前应用，避免未来天气泄漏到实况。"""
    path = Path(path)
    header, columns, rows = _read_table(path)
    by_doy = "date" not in columns and "year" in columns and "doy" in columns
    if "date" not in columns and not by_doy:
        raise WeatherError(f"逐日气象文件缺少日期列（date，或 year + doy）：{path}；表头 {header}")
    records = {}
    for row in rows:
        try:
            if by_doy:
                day = dt.date(int(float(row[columns["year"]])), 1, 1) + dt.timedelta(days=int(float(row[columns["doy"]])) - 1)
            else:
                if len(row) <= columns["date"] or not row[columns["date"]].strip():
                    continue
                day = _parse_date(row[columns["date"]])
        except (ValueError, IndexError):
            continue
        if (since is not None and day < since) or (until is not None and day > until):
            continue
        records[day] = {key: _number(row[i], key) if i < len(row) else math.nan for key, i in columns.items()
                        if key not in ("date", "year", "month", "doy")}
    if len(records) < max(1, min_days):
        raise WeatherError(f"逐日气象文件有效行太少（{len(records)} 行）：{path}")
    first, last = min(records), max(records)
    dates = [first + dt.timedelta(days=i) for i in range((last - first).days + 1)]
    notes = []
    if len(dates) > len(records):
        notes.append(("weather-missing-days", f"气象文件缺 {len(dates) - len(records)} 天（{first}–{last}），已插值补齐"))

    # 提取日序列并屏蔽异常观测；整列不存在时返回 None。
    def column(key):
        if key not in columns:
            return None
        values = np.array([records.get(day, {}).get(key, math.nan) for day in dates], dtype=float)
        low, high = PLAUSIBLE.get(key, (-math.inf, math.inf))
        bad = np.isfinite(values) & ((values < low) | (values > high))
        if bad.any():
            notes.append(("weather-out-of-range", f"气象 {key} 有 {int(bad.sum())} 个值超出合理范围 [{low}, {high}]，按缺测处理"))
            values[bad] = math.nan
        return values

    tmin, tmax, tmean = column("tmin"), column("tmax"), column("tmean")
    tmin = _fill(tmin, "最低气温", notes) if tmin is not None else None
    tmax = _fill(tmax, "最高气温", notes) if tmax is not None else None
    tmean = _fill(tmean, "日均温", notes) if tmean is not None else None
    if tmin is None or tmax is None:
        if tmean is None:
            raise WeatherError("气象文件至少要有最低、最高气温（tmin、tmax）或日均温（tmean）")
        tmin, tmax = tmean - 5.0, tmean + 5.0
        notes.append(("weather-no-tminmax", "没有最低/最高气温，按日均温 ±5 °C 拆分"))
    tmin, tmax = np.minimum(tmin, tmax), np.maximum(tmin, tmax)
    doy = np.array([d.timetuple().tm_yday for d in dates])

    radiation = column("radiation")
    if radiation is None and "radiation_wm2" in columns:
        radiation = column("radiation_wm2") * 0.0864
    radiation = _fill(radiation, "辐射", notes) if radiation is not None else None
    if radiation is not None and np.nanmedian(radiation) > 1e5:  # J m-2 d-1（kJ 上限约 4.5e4，用 1e5 区分 J 与 kJ）
        radiation = radiation / 1e6
    elif radiation is not None and np.nanmedian(radiation) > 60:  # kJ m-2 d-1
        radiation = radiation / 1e3
    if radiation is None:
        ra = extraterrestrial_radiation(doy, latitude)
        radiation = 0.16 * np.sqrt(np.maximum(tmax - tmin, 0.0)) * ra
        notes.append(("weather-radiation-estimated", "没有辐射数据，按 Hargreaves 式（krs = 0.16）由气温日较差估算"))
    radiation = np.clip(radiation, 0.05, 39.0)

    vap = column("vap_hpa")
    if vap is not None:
        vap = _fill(vap, "水汽压", notes)
        if vap is not None and np.nanmedian(vap) < 6.0:  # 写成 vap 却是 kPa
            vap = vap * 10.0
            notes.append(("weather-vap-kpa", "水汽压列 vap 的数值像 kPa，已按 kPa 换成 hPa"))
    if vap is None and "vap_kpa" in columns:
        vap = _fill(column("vap_kpa"), "水汽压", notes)
        vap = vap * 10.0 if vap is not None else None
    if vap is None and "tdew" in columns:
        tdew = _fill(column("tdew"), "露点", notes)
        if tdew is not None and np.nanmedian(tdew) > 150:
            tdew = tdew - 273.15
        vap = saturation_vapour_pressure_hpa(tdew) if tdew is not None else None
    if vap is None and "rh" in columns:
        rh = _fill(column("rh"), "相对湿度", notes)
        if rh is not None:
            rh = rh * 100.0 if np.nanmax(rh) <= 1.0 else rh
            vap = np.clip(rh, 1, 100) / 100.0 * (saturation_vapour_pressure_hpa(tmin) + saturation_vapour_pressure_hpa(tmax)) / 2.0
    if vap is None:
        vap = saturation_vapour_pressure_hpa(tmin)
        notes.append(("weather-vap-estimated", "没有水汽压 / 露点 / 相对湿度，取露点 = 最低气温估算水汽压"))
    vap = np.clip(vap, 0.07, np.minimum(saturation_vapour_pressure_hpa(tmax), 199.0))

    wind = column("wind")
    wind = _fill(wind, "风速", notes) if wind is not None else None
    if wind is None and "wind10" in columns:
        wind10 = _fill(column("wind10"), "10 m 风速", notes)
        wind = wind10 * 4.87 / math.log(67.8 * 10 - 5.42) if wind10 is not None else None
    if wind is None:
        wind = np.full(len(dates), 2.0)
        notes.append(("weather-wind-default", "没有风速数据，按 2 m s⁻¹"))
    wind = np.clip(wind, 0.1, 30.0)

    rain = column("rain")
    rain = _fill(rain, "降水", notes) if rain is not None else None
    if rain is not None:
        rain = np.clip(rain, 0.0, 249.0)
    return DailyWeather(dates, tmin, tmax, radiation, vap, wind, rain, notes, source=str(path))


# 从月表构建按年月对齐的气象序列并保留来源路径。
def read_monthly(path) -> MonthlyWeather:
    path = Path(path)
    header, columns, rows = _read_table(path)
    if "year" not in columns or "month" not in columns:
        raise WeatherError(f"逐月气象文件须有 year、month 两列：{path}；表头 {header}")
    data = {}
    for row in rows:
        try:
            key = (int(float(row[columns["year"]])), int(float(row[columns["month"]])))
        except (ValueError, IndexError):
            continue
        data[key] = {k: _number(row[i], k) if i < len(row) else math.nan for k, i in columns.items() if k not in ("year", "month")}
    if not data:
        raise WeatherError(f"逐月气象文件没有有效行：{path}")
    (y0, m0), (y1, m1) = min(data), max(data)
    keys = []
    y, m = y0, m0
    while (y, m) <= (y1, m1):
        keys.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    notes = []
    if len(keys) > len(data):
        notes.append(("weather-missing-months", f"逐月气象缺 {len(keys) - len(data)} 个月，已插值补齐"))

    # 按已排序的年月键抽取指定列，缺失月份填 NaN。
    def column(name):
        if name not in columns:
            return None
        return np.array([data.get(k, {}).get(name, math.nan) for k in keys], dtype=float)

    tmin = _fill(column("tmin"), "月均最低气温", notes) if "tmin" in columns else None
    tmax = _fill(column("tmax"), "月均最高气温", notes) if "tmax" in columns else None
    if tmin is None or tmax is None:
        tmean = _fill(column("tmean"), "月均温", notes) if "tmean" in columns else None
        if tmean is None:
            raise WeatherError("逐月气象至少要有 tmin、tmax 或 tmean")
        tmin, tmax = tmean - 5.0, tmean + 5.0
        notes.append(("weather-no-tminmax", "没有月均最低/最高气温，按月均温 ±5 °C 拆分"))
    radiation = _fill(column("radiation"), "辐射", notes) if "radiation" in columns else None
    if radiation is not None and np.nanmedian(radiation) > 1e5:  # J m-2 d-1
        radiation = radiation / 1e6
    elif radiation is not None and np.nanmedian(radiation) > 60:  # kJ m-2 d-1
        radiation = radiation / 1e3
    years = np.array([k[0] for k in keys])
    months = np.array([k[1] for k in keys])
    if radiation is None:
        raise WeatherError("逐月气象缺少辐射（srad，月均日辐射 MJ m⁻² d⁻¹）")
    rain = _fill(column("rain"), "降水", notes) if "rain" in columns else None
    frost = _fill(column("frost_days"), "霜冻日数", notes) if "frost_days" in columns else None
    if frost is None:
        frost = estimate_frost_days(tmin, years, months)
        notes.append(("weather-frost-estimated", "没有霜冻日数，按月均最低气温（日间标准差 4 °C 的正态分布）估算"))
    co2 = _fill(column("co2"), "CO2", notes) if "co2" in columns else None
    tmean = _fill(column("tmean"), "月均温", notes) if "tmean" in columns else None
    return MonthlyWeather(years, months, tmin, tmax, rain, radiation, frost, co2, notes, source=str(path), tmean=tmean)


# 假设最低气温服从正态分布，以低于零度的概率乘当月天数估计霜日。
def estimate_frost_days(tmin, years, months, sd=4.0):
    days = np.array([calendar.monthrange(int(y), int(m))[1] for y, m in zip(years, months)], dtype=float)
    z = -np.asarray(tmin, dtype=float) / sd
    phi = 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2)))
    return days * phi


def to_monthly(daily: DailyWeather) -> MonthlyWeather:
    """逐日 → 逐月：气温、辐射取月均，降水求和，霜冻日数数 Tmin < 0 °C 的天。只保留数据覆盖 ≥ 20 天的月份。"""
    keys = sorted({(d.year, d.month) for d in daily.dates})
    out = {k: [] for k in ("year", "month", "tmin", "tmax", "rain", "radiation", "frost")}
    month_index = np.array([(d.year, d.month) for d in daily.dates])
    notes = list(daily.notes)
    dropped = 0
    for y, m in keys:
        mask = (month_index[:, 0] == y) & (month_index[:, 1] == m)
        n = int(mask.sum())
        if n < 20:
            dropped += 1
            continue
        days = calendar.monthrange(y, m)[1]
        out["year"].append(y)
        out["month"].append(m)
        out["tmin"].append(daily.tmin[mask].mean())
        out["tmax"].append(daily.tmax[mask].mean())
        out["radiation"].append(daily.radiation[mask].mean())
        out["frost"].append(float((daily.tmin[mask] < 0).sum()) * days / n)
        out["rain"].append(daily.rain[mask].sum() * days / n if daily.rain is not None else math.nan)
    if dropped:
        notes.append(("weather-partial-months", f"首尾 {dropped} 个月逐日数据不足 20 天，未计入逐月气象"))
    if not out["year"]:
        raise WeatherError("逐日气象不足一个完整月，不能聚合成逐月")
    rain = np.array(out["rain"]) if daily.rain is not None else None
    return MonthlyWeather(np.array(out["year"]), np.array(out["month"]), np.array(out["tmin"]), np.array(out["tmax"]), rain,
                          np.array(out["radiation"]), np.array(out["frost"]), None, notes, source=daily.source)


# 从字段映射判断输入是否采用年月分列的月表格式。
def is_monthly_table(path) -> bool:
    _, columns, _ = _read_table(Path(path))
    return "date" not in columns and "doy" not in columns and "year" in columns and "month" in columns
