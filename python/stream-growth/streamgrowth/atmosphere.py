# -*- coding: utf-8 -*-
"""天文与参考蒸散（StreamStudio 自有，按公开公式编写）。

- 日长：WOFOST/PCSE 的天文日长公式（太阳高度角 0° 为天文日长，−4° 为光周期日长，含民用晨昏）。
- 参考蒸散 ET0：FAO-56 Penman-Monteith（Allen et al. 1998, FAO Irrigation and Drainage Paper 56，式 6 及第 3 章各式）。
所有函数接受标量或 numpy 数组。
"""
from __future__ import annotations

import math

import numpy as np

RAD = math.pi / 180.0


def declination_terms(doy, latitude):
    """返回 (sin(lat)·sin(dec), cos(lat)·cos(dec))。"""
    doy = np.asarray(doy, dtype=float)
    dec = -np.arcsin(np.sin(23.45 * RAD) * np.cos(2.0 * math.pi * (doy + 10.0) / 365.0))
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
    dr = 1.0 + 0.033 * np.cos(2.0 * math.pi * j / 365.0)
    delta = 0.409 * np.sin(2.0 * math.pi * j / 365.0 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(delta), -1.0, 1.0))
    return 24.0 * 60.0 / math.pi * 0.0820 * dr * (ws * np.sin(phi) * np.sin(delta) + np.cos(phi) * np.cos(delta) * np.sin(ws))


def svp_kpa(t_c):
    t_c = np.asarray(t_c, dtype=float)
    return 0.6108 * np.exp(17.27 * t_c / (t_c + 237.3))


def et0_fao56(tmin, tmax, radiation, vap_hpa, wind2, doy, latitude, elevation):
    """FAO-56 Penman-Monteith 参考蒸散 mm d⁻¹（G = 0）。radiation MJ m⁻² d⁻¹，vap hPa，wind2 为 2 m 风速 m s⁻¹。"""
    tmin = np.asarray(tmin, dtype=float)
    tmax = np.asarray(tmax, dtype=float)
    tmean = (tmin + tmax) / 2.0
    delta = 4098.0 * svp_kpa(tmean) / (tmean + 237.3) ** 2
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
