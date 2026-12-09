# -*- coding: utf-8 -*-
"""天文与参考蒸散（StreamStudio 自有，按公开公式编写）。

- 日长：WOFOST/PCSE 的天文日长公式（太阳高度角 0° 为天文日长，−4° 为光周期日长，含民用晨昏）。
- 参考蒸散 ET0：FAO-56 Penman-Monteith（Allen et al. 1998, FAO Irrigation and Drainage Paper 56，式 6 及第 3 章各式）。
所有函数接受标量或 numpy 数组。

2026-12-08 公式统一（规范 §1.21，scratch/param-audit/formula-spec.md，A22）：
- 饱和水汽压：与引擎同式的 Tetens es = 6.107·10^(7.5c/(237.3 + c)) hPa（C++ unified_exchange.h
  saturationVapourPressure、StreamJAX ue.saturation_vapour_pressure）。stream-growth 不依赖 streamjax，本模块的
  :func:`saturation_vapour_pressure_hpa` 是本包唯一实现（weather.py、threepg.py 都调它）；原 FAO 0.6108·exp(17.27c/(c+237.3))
  与 6.1078·exp(17.269c/(237.3+c)) 已删除。
- 赤纬与日地距离：NOAA 分数年傅里叶级数赤纬与 Spencer (1971) 日地距离订正（与 st 引擎 pixel_forcing.cpp:44-64 和
  shared/physics/shortwave_split.h 同式，日均取正午 γ = 2π(doy − 1)/365）。原 Cooper 23.45° 式、FAO 0.409·sin 与
  1 + 0.033cos 已删除。FAO-56 ET0 其余部分保持标准方法（B9）。
"""
from __future__ import annotations

import math

import numpy as np

RAD = math.pi / 180.0


def _classes_co2(fallback: float = 380.0) -> float:
    """2026-12-08 参数统一：大气 CO2 缺省取 STREAM 地类表 classes.json 的 atmosphere.co2（与成像、引擎同一个值）。

    源码树里能读到 models/engine/resources/stream/classes.json 时用它；读不到（安装到别处、文件缺失或格式不对）时
    回退 380 ppm（classes.json 的值），不报错。CO2 施肥参考浓度 360 ppm 是另一个变量，不受影响。
    """
    import json
    from pathlib import Path

    try:
        path = Path(__file__).resolve().parents[3] / "models" / "engine" / "resources" / "stream" / "classes.json"
        value = float(json.loads(path.read_text(encoding="utf-8-sig"))["atmosphere"]["co2"])
        return value if 150.0 <= value <= 2000.0 else fallback
    except Exception:  # noqa: BLE001  读不到就用统一值
        return fallback


# 生长模块（作物、草地、果园、森林、整景）的大气 CO2 缺省 ppm；原为 415（作物 / 草地 / 果园 / 整景）与 400（3-PG）
ATMOSPHERE_CO2_PPM = _classes_co2()


# 与引擎同一组系数：S:pixeleb/forcing/pixel_forcing.cpp:55-56（NOAA）、shared/physics/shortwave_split.h:59-62（Spencer）
_NOAA_DECLINATION = (0.006918, -0.399912, 0.070257, -0.006758, 0.000907, -0.002697, 0.00148)
_SPENCER_DISTANCE = (1.000110, 0.034221, 0.001280, 0.000719, 0.000077)


def _fractional_year(doy):
    """γ = 2π(doy − 1)/365（正午，doy 限在 1..366）。"""
    return 2.0 * math.pi * (np.clip(np.asarray(doy, dtype=float), 1.0, 366.0) - 1.0) / 365.0


def solar_declination(doy):
    """太阳赤纬（rad），NOAA 分数年级数（与 st 引擎 noaaSun 同式）。"""
    g = _fractional_year(doy)
    a = _NOAA_DECLINATION
    return (a[0] + a[1] * np.cos(g) + a[2] * np.sin(g) + a[3] * np.cos(2 * g) + a[4] * np.sin(2 * g)
            + a[5] * np.cos(3 * g) + a[6] * np.sin(3 * g))


def inverse_relative_distance(doy):
    """日地距离订正 (r0/r)²（Spencer 1971，与引擎 orbitalFactor 同式），即 FAO-56 的 dr。"""
    g = _fractional_year(doy)
    a = _SPENCER_DISTANCE
    return a[0] + a[1] * np.cos(g) + a[2] * np.sin(g) + a[3] * np.cos(2 * g) + a[4] * np.sin(2 * g)


def saturation_vapour_pressure_hpa(t_c):
    """饱和水汽压 hPa（Tetens，与引擎同式：6.107·10^(7.5c/(237.3 + c))）。stream-growth 内唯一实现。"""
    t_c = np.asarray(t_c, dtype=float)
    return 6.107 * np.power(10.0, 7.5 * t_c / (237.3 + t_c))


def declination_terms(doy, latitude):
    """返回 (sin(lat)·sin(dec), cos(lat)·cos(dec))。"""
    dec = solar_declination(doy)
    lat = np.asarray(latitude, dtype=float) * RAD
    return np.sin(lat) * np.sin(dec), np.cos(lat) * np.cos(dec)


def day_length(doy, latitude, angle=0.0):
    """日长 h。angle = 0 为天文日长，−4 为光周期日长（WOFOST 的 DAYLP）。"""
    sinld, cosld = declination_terms(doy, latitude)
    arg = np.clip((-np.sin(angle * RAD) + sinld) / cosld, -1.0, 1.0)
    return 12.0 * (1.0 + 2.0 * np.arcsin(arg) / math.pi)


def extraterrestrial_radiation(doy, latitude):
    """日天文辐射 MJ m⁻² d⁻¹（FAO-56 式 21）。"""
    phi = np.asarray(latitude, dtype=float) * RAD
    j = np.asarray(doy, dtype=float)
    dr = inverse_relative_distance(j)
    delta = solar_declination(j)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(delta), -1.0, 1.0))
    return 24.0 * 60.0 / math.pi * 0.0820 * dr * (ws * np.sin(phi) * np.sin(delta) + np.cos(phi) * np.cos(delta) * np.sin(ws))


def svp_kpa(t_c):
    """饱和水汽压 kPa（同 :func:`saturation_vapour_pressure_hpa`）。"""
    return saturation_vapour_pressure_hpa(t_c) / 10.0


def et0_fao56(tmin, tmax, radiation, vap_hpa, wind2, doy, latitude, elevation):
    """FAO-56 Penman-Monteith 参考蒸散 mm d⁻¹（G = 0）。radiation MJ m⁻² d⁻¹，vap hPa，wind2 为 2 m 风速 m s⁻¹。"""
    tmin = np.asarray(tmin, dtype=float)
    tmax = np.asarray(tmax, dtype=float)
    tmean = (tmin + tmax) / 2.0
    # 斜率取同一 Tetens 的解析导数 es·ln10·7.5·237.3/(237.3 + c)²（FAO 4098·es/(c + 237.3)² 是其 exp 形式的导数）
    delta = svp_kpa(tmean) * math.log(10.0) * 7.5 * 237.3 / (tmean + 237.3) ** 2
    pressure = 101.3 * ((293.0 - 0.0065 * elevation) / 293.0) ** 5.26
    gamma = 0.000665 * pressure
    es = (svp_kpa(tmax) + svp_kpa(tmin)) / 2.0
    ea = np.minimum(np.asarray(vap_hpa, dtype=float) / 10.0, es)
    ra = extraterrestrial_radiation(doy, latitude)
    rso = (0.75 + 2e-5 * elevation) * ra
    rs = np.asarray(radiation, dtype=float)
    rns = 0.77 * rs
    ratio = np.clip(np.where(rso > 0, rs / np.maximum(rso, 1e-6), 0.5), 0.3, 1.0)
    rnl = 4.903e-9 * ((tmax + 273.16) ** 4 + (tmin + 273.16) ** 4) / 2.0 * (0.34 - 0.14 * np.sqrt(np.maximum(ea, 0.0))) * (1.35 * ratio - 0.35)
    rn = rns - rnl
    u2 = np.asarray(wind2, dtype=float)
    et0 = (0.408 * delta * rn + gamma * 900.0 / (tmean + 273.0) * u2 * (es - ea)) / (delta + gamma * (1.0 + 0.34 * u2))
    return np.maximum(et0, 0.0)
