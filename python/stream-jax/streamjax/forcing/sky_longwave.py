"""Downwelling longwave forcing and the unified clear-sky fallback.

2026-12-08 公式统一（规范 §1.11）：缺测 L↓ 的晴空回退三引擎一种做法（``ue.clear_sky_longwave``）：有水汽压 e (hPa) 时
Prata (1996) ε = 1 − (1 + ξ)exp(−√(1.2 + 3ξ))，ξ = 46.5e/T；只有气温时 Swinbank L↓ = 5.31e-13·T⁶。
RT 模式（没有气象）用户给的 skyTemperature 即 L↓ = σT_sky⁴。fe 的固定 250 K 回退与 st 强迫的 Brutsaert
1.24(e/T)^⅐ 已删除（``fe.param.radiation.sky_temperature``、``st.param.sky.brutsaert_*`` 键已删）。
"""
import jax.numpy as jnp

from streamjax.core.settings import resolve
from streamjax.physics import unified_exchange as ue


def sky_longwave(measured, temperature=None, *, vapor_pressure=None, air_temperature=None, method=None, variant="fe",
                 settings=None):
    """Use a positive measured flux or the unified fallback (W m⁻²).

    ``temperature`` is an explicit sky temperature (RT mode, K): L↓ = σT⁴. Otherwise ``air_temperature`` (K; for
    STREAM the second positional argument is the air temperature or its proxy) with ``vapor_pressure`` (hPa; None or
    < 0 = missing → Swinbank) gives Prata / Swinbank. ``method="swinbank"`` forces Swinbank; ``"prata"`` (and the
    former ``"brutsaert"``) mean the unified clear-sky choice.
    """
    resolve(variant, settings, ("fe", "ve", "st"), "sky_longwave")
    if method not in (None, "prata", "brutsaert", "swinbank", "blackbody"):
        raise ValueError("sky_longwave method must be 'prata' or 'swinbank'")
    measured = jnp.asarray(measured)
    present = jnp.isfinite(measured) & (measured > 0.0)
    if variant != "st" and temperature is not None and air_temperature is None:
        fallback = ue.sky_longwave(temperature, xp=jnp)
        return jnp.where(present, measured, fallback)
    t_air = temperature if variant == "st" and air_temperature is None else air_temperature
    if t_air is None:
        raise TypeError("sky_longwave needs a sky temperature or an air temperature for the clear-sky fallback")
    safe_t = jnp.where(present, ue.C.kelvin, t_air)
    if method == "swinbank" or vapor_pressure is None:
        fallback = ue.swinbank_longwave(safe_t, xp=jnp)
    else:
        fallback = ue.clear_sky_longwave(jnp.where(present, -1.0, vapor_pressure), safe_t, xp=jnp)
    return jnp.where(present, measured, fallback)


def sky_temperature(longwave):
    """Effective sky temperature T_sky = (L↓/σ)^¼ (K), the same L↓ as the energy balance (规范 §1.11)."""
    return ue.sky_temperature(longwave, xp=jnp)
