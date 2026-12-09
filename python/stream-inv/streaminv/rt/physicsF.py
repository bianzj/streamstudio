"""Canopy radiative-transfer helpers: Planck forward and inverse."""


# ---------------------------------------------------------------------------
# SLSTR case dependencies, moved verbatim from the run project on 2026-09-16
# ---------------------------------------------------------------------------
import numpy as np


# 2026-12-08 参数统一：Planck 常数原为 TiRT 旧值 c1 = 11910.439340652、c2 = 14388.291040407，
# 改为引用 streamcore.radiometry 的 CODATA 2018 定义（planck_c1 = C1_UM/1e4，单位写法不变）。
from streamcore.radiometry import planck_c1 as _PLANCK_C1, planck_c2 as _PLANCK_C2


def planck(Ts,wavelength=10.5):  # 2026-12-08 参数统一：缺省代表波长 10.8 → 10.5 µm
    c1 = _PLANCK_C1
    c2 = _PLANCK_C2
    if not isinstance(Ts, np.ndarray):
        if (Ts < 100): Ts = Ts + 273.15
        wavelength = float(wavelength)
        Ts = float(Ts)
        rad = c1 / (np.power(wavelength, 5) * (np.exp(c2 / Ts / wavelength) - 1)) * 10000
    else:
        Ts[Ts < 100] = Ts[Ts < 100] + 273.15
        wavelength = float(wavelength)
        rad = c1 / (np.power(wavelength, 5) * (np.exp(c2 / Ts / wavelength) - 1)) * 10000
    return rad


def inv_planck(rad, wavelength= 10.5):  # 2026-12-08 参数统一：缺省代表波长 10.8 → 10.5 µm
    c1 = _PLANCK_C1 * 10000
    c2 = _PLANCK_C2
    temp = c1 / (rad * np.power((wavelength), 5)) + 1
    Ts = c2 / (wavelength * np.log(temp))
    return Ts

