"""Downwelling longwave forcing and the clear-sky fallback (``longwaveFallback``).

2026-12-08 公式统一（规范 §1.11）：缺测 L↓ 的晴空回退三引擎同一个库（``ue``）。RT 模式（没有气象）用户给的
skyTemperature 即 L↓ = σT_sky⁴。fe 的固定 250 K 回退已删除。

2026-12-09 方法选项（决定 #4）：回退公式是方法键 ``longwaveFallback``（``method.longwaveFallback``，三引擎同名同值同默认）：

* ``prata``（推荐）Prata (1996) ε = 1 − (1 + ξ)exp(−√(1.2 + 3ξ))，ξ = 46.5e/T；
* ``brutsaert``（备选）Brutsaert (1975) ε = 1.24(e/T)^⅐（e hPa；恢复 c9dd762 forcing_metadata.cpp:761 原式）；
* ``swinbank``（隐藏）Swinbank (1963) L↓ = 5.31e-13·T⁶；prata / brutsaert 没有水汽压时也退到它（警告）；
* ``none``（隐藏）：st 缺 L↓ 报错（调用处在本函数之前处理，见 stream_project）；fe/ve 视为 prata 并警告。

全部调用库函数 ``ue.clear_sky_longwave_method``；原 ``method="brutsaert"`` 实际算 Prata 的名不副实已改正。
"""
import warnings

import jax.numpy as jnp

from streamjax.core.method_options import method as _method
from streamjax.core.settings import resolve
from streamjax.physics import unified_exchange as ue


def sky_longwave(measured, temperature=None, *, vapor_pressure=None, air_temperature=None, method=None, variant="fe",
                 settings=None):
    """Use a positive measured flux or the clear-sky fallback (W m⁻²).

    ``temperature`` is an explicit sky temperature (RT mode, K): L↓ = σT⁴. Otherwise ``air_temperature`` (K; for
    STREAM the second positional argument is the air temperature or its proxy) with ``vapor_pressure`` (hPa; None or
    < 0 = missing → Swinbank) gives the ``longwaveFallback`` formula. ``method`` (None → ``method.longwaveFallback``)
    takes the canonical names, old aliases or integer codes; an unknown value falls back to prata with a warning.
    ``"blackbody"`` is accepted for the old signature (the explicit-sky-temperature branch).
    """
    s = resolve(variant, settings, ("fe", "ve", "st"), "sky_longwave")
    if method == "blackbody":
        method = None
    name = _method("longwaveFallback", method, default=s["method.longwaveFallback"], where=f"{variant} sky_longwave: ")
    if name == ue.LONGWAVE_NONE:
        warnings.warn(f"longwaveFallback = none is not available for {variant} here; using prata", UserWarning,
                      stacklevel=2)
        name = ue.LONGWAVE_PRATA
    measured = jnp.asarray(measured)
    present = jnp.isfinite(measured) & (measured > 0.0)
    if variant != "st" and temperature is not None and air_temperature is None:
        fallback = ue.sky_longwave(temperature, xp=jnp)
        return jnp.where(present, measured, fallback)
    t_air = temperature if variant == "st" and air_temperature is None else air_temperature
    if t_air is None:
        raise TypeError("sky_longwave needs a sky temperature or an air temperature for the clear-sky fallback")
    safe_t = jnp.where(present, ue.C.kelvin, t_air)
    if name == ue.LONGWAVE_SWINBANK or vapor_pressure is None:
        if name != ue.LONGWAVE_SWINBANK:
            warnings.warn(f"longwaveFallback = {name} needs the vapour pressure; using Swinbank", UserWarning,
                          stacklevel=2)
        fallback = ue.swinbank_longwave(safe_t, xp=jnp)
    else:
        fallback, _ = ue.clear_sky_longwave_method(name, jnp.where(present, -1.0, vapor_pressure), safe_t, xp=jnp)
    return jnp.where(present, measured, fallback)


def sky_longwave_for_view(longwave, view_zenith_deg, *, model=None, air_temperature=None, variant="st", settings=None):
    """Broadband sky flux (W m⁻²) whose equivalent temperature is the reflected-sky term of a view (π·L(θ)).

    2026-12-09 方法选项（决定 #5）：``skyAngularModel``（None → ``method.skyAngularModel``）。isotropic（推荐）返回
    ``longwave`` 本身（与原行为逐位相同）。angular：镜面方向（天顶角 = 观测天顶角，水平面）的天空辐亮度 L(θ)
    （共用库 ``ue.sky_angular_radiance``，Unsworth & Monteith 1975，归一到 ∫L cosθ dΩ = L↓）乘 π，即 C++
    ``skyTemperatureForView`` 的 (π·L(θ)/σ)^¼。``air_temperature``（K，过境时刻气温；None / ≤ 0 / NaN = 未知，用参考
    半球发射率 a + b/2）。只影响方向成像的反射天空项；能量平衡的 L↓ 不变。L↓ 无效或天顶角非有限时原样返回。
    """
    s = resolve(variant, settings, ("fe", "ve", "st"), "sky_longwave_for_view")
    name = _method("skyAngularModel", model, default=s["method.skyAngularModel"], where=f"{variant} reflected sky: ")
    if name != ue.SKY_ANGULAR:
        return longwave
    flux = jnp.asarray(longwave)
    zenith = jnp.asarray(view_zenith_deg)
    valid = jnp.isfinite(flux) & (flux > 0.0) & jnp.isfinite(zenith)
    cosine = jnp.cos(jnp.where(jnp.isfinite(zenith), zenith, 0.0) * (ue.C.pi / 180.0))
    air = None
    if air_temperature is not None:
        air = jnp.asarray(air_temperature)
        air = jnp.where(jnp.isfinite(air) & (air > 0.0), air, -1.0)
    radiance = ue.sky_angular_radiance(jnp.where(valid, flux, 1.0), cosine, ue.SKY_ANGULAR, air, xp=jnp)
    return jnp.where(valid, ue.C.pi * radiance, flux)


def sky_temperature(longwave):
    """Effective sky temperature T_sky = (L↓/σ)^¼ (K), the same L↓ as the energy balance (规范 §1.11)."""
    return ue.sky_temperature(longwave, xp=jnp)
