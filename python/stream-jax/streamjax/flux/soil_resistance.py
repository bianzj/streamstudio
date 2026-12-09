"""Soil surface resistance (flux.soil_resistance), in s m^-1.

2026-12-08 公式统一（规范 §1.14）：三个引擎缺省都用 Sellers (1992) rss = exp(8.206 − 4.255·θ/θs)
（``ue.sellers_soil_resistance``，θs 为地类/材料饱和含水量）；常数 rss 仍是可选方法 ``"constant"``
（``method.soilResistanceMethod``，common 键；2026-12-09 方法选项（决定 #8）由 ``method.soil_resistance`` 改名，未知取值回退 sellers 并警告）。删除 fe 的常数材料 rss、ve 的 rss·θref/θ 缩放与 fe/ve 的干土截断
（θ < 0.03 时 LE = 0）；``HiStreamSoilSurface.dry`` 只为兼容保留，恒为 False。
"""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from streamjax.core.method_options import method as _method
from streamjax.core.settings import default_settings, resolve
from streamjax.physics import unified_exchange as ue


def soil_resistance(moisture, saturated_moisture=None, *, method=None, fixed_resistance=None,
                    reference_moisture=None, variant="st", settings=None):
    """Return soil resistance in s m⁻¹ (Sellers by default, ``method="constant"`` for the fixed value)."""
    if settings is None and variant == "hs":
        settings = default_settings("fe")
    s = resolve(variant, settings, ("hs", "fe", "ve", "st"), "soil_resistance")
    # 2026-12-09 方法选项（决定 #8）：键 soilResistanceMethod；未知取值回退推荐 sellers 并警告（原抛异常）
    method = _method("soilResistanceMethod", method, default=s["method.soilResistanceMethod"])
    if variant != "st":
        return histream_soil_surface(moisture, moisture if reference_moisture is None else reference_moisture,
                                     fixed_resistance, saturated_moisture=saturated_moisture, method=method,
                                     settings=s).resistance
    return _soil_resistance_st(moisture, saturated_moisture, method, fixed_resistance, s)


class HiStreamSoilSurface(NamedTuple):
    """Resistance in s m⁻¹, effective volumetric moisture and (always False) former dry-soil mask."""

    resistance: jnp.ndarray
    moisture: jnp.ndarray
    dry: jnp.ndarray


def _fraction(value):
    value = jnp.asarray(value)
    return jnp.where(value > 1.0, value / 100.0, value)


def histream_soil_surface(moisture, reference_moisture, fixed_resistance=None, *, scale=None,
                          saturated_moisture=None, method=None, settings=None):
    """Resolve local soil moisture (negative → the material reference; > 1 → percent) and the surface resistance.

    ``scale`` is accepted for the old call signature and ignored (the ve θref/θ scaling was removed).
    """
    s = default_settings("fe") if settings is None else settings
    method = _method("soilResistanceMethod", method, default=s["method.soilResistanceMethod"])
    reference = _fraction(reference_moisture)
    local = jnp.asarray(moisture)
    effective = jnp.where(local >= 0.0, _fraction(local), reference)
    if method == "constant":
        fixed = s["param.soil.fixed_resistance"] if fixed_resistance is None else fixed_resistance
        resistance = jnp.zeros_like(effective) + jnp.maximum(fixed, 0.0)
    elif method == "sellers":
        theta_s = s["param.soil.saturated_moisture_default"] if saturated_moisture is None else saturated_moisture
        resistance = ue.sellers_soil_resistance(effective, _fraction(theta_s), xp=jnp)
    else:
        raise ValueError(f"soil_resistance: unknown method {method!r}; use 'constant' or 'sellers'")
    return HiStreamSoilSurface(resistance, effective, jnp.zeros_like(effective, dtype=bool))


def _soil_resistance_st(moisture, saturated_moisture, method, fixed_resistance, s):
    """Use the fixed value or Sellers (ue.sellers_soil_resistance)."""
    if method == "constant":
        fixed = s["param.soil.fixed_resistance"] if fixed_resistance is None else fixed_resistance
        return jnp.zeros_like(moisture) + jnp.maximum(fixed, 0.0)
    if method == "sellers":
        saturated = s["param.class_defaults.saturated_moisture"] if saturated_moisture is None else saturated_moisture
        return ue.sellers_soil_resistance(moisture, saturated, xp=jnp)
    raise ValueError(f"soil_resistance: unknown method {method!r}; use 'constant' or 'sellers'")
