"""stream-engine and STREAM direct/diffuse partition of horizontal shortwave."""
from enum import IntEnum
from typing import NamedTuple

import jax.numpy as jnp

from streamjax.core.settings import default_settings, resolve


class ShortwaveSplit(NamedTuple):
    """STREAM requested and effective horizontal diffuse fractions, and the clear-sky DNI ceiling
    in W/m².
    """
    requested: jnp.ndarray
    diffuse: jnp.ndarray
    direct_normal_limit: jnp.ndarray


# 标识直散拆分所用的数据来源。
class ShortwaveSource(IntEnum):
    FIXED = 0
    MEASURED = 1
    ERBS = 2


class HiStreamShortwaveSplit(NamedTuple):
    """stream-engine horizontal direct fraction, dimensionless clearness index and integer source flag."""
    direct_fraction: jnp.ndarray
    clearness_index: jnp.ndarray
    source: jnp.ndarray

    # 以直射份额的补数表示散射份额。
    @property
    def diffuse(self):
        return 1.0 - self.direct_fraction


def shortwave_split(global_shortwave, solar_zenith, day_of_year=0, *, configured=None, enforce_limit=None,
                    mode=None, fixed_direct_fraction=None, measured_direct=jnp.nan, measured_diffuse=jnp.nan,
                    variant="st", settings=None):
    """Split global shortwave [W m⁻²] at a solar zenith in degrees.

    STREAM returns requested/effective diffuse fractions and the DNI limit.
    stream-engine returns the direct fraction, clearness index (-1 when unevaluated)
    and a ``ShortwaveSource`` code. Fixed mode takes the configured direct
    fraction. Erbs mode uses a valid measured horizontal direct/diffuse pair
    when available. ``mode`` is static when tracing.
    """
    if variant == "hs" and settings is None:
        settings = default_settings("fe")
    s = resolve(variant, settings, ("st", "hs"), "shortwave_split")
    if variant == "hs":
        if configured is not None or enforce_limit is not None:
            raise ValueError("stream-engine uses fixed_direct_fraction and has no direct-normal limit")
        # 2026-12-09 方法选项（决定 #12）：缺省取 method.diffuseSplit（erbs；原 param.shortwave_split.mode = "fixed"）
        mode = s["method.diffuseSplit"] if mode is None else mode
        return _shortwave_split_hs(global_shortwave, solar_zenith, day_of_year, mode,
                                   fixed_direct_fraction, measured_direct, measured_diffuse, s)
    if configured is None:
        # 2026-12-09 方法选项（决定 #12）：diffuseSplit = erbs（缺省）→ 内部哨兵 −1（Erbs）；fixed → diffuse_fraction（0.2）
        configured = (-1.0 if s["method.diffuseSplit"] == "erbs"
                      else s["param.shortwave_split.diffuse_fraction"])
    if enforce_limit is None:
        enforce_limit = s["param.shortwave_split.dni_limit"]
    return _shortwave_split_st(global_shortwave, solar_zenith, day_of_year, configured, enforce_limit, s)


def _orbital_factor(day_of_year, default_day, s):
    """Return the dimensionless Earth–Sun distance correction for a one-based day of year."""
    day = jnp.trunc(day_of_year)
    day = jnp.where(day > 0, jnp.minimum(day, s["param.shortwave_split.orbital_max_day"]),
                    default_day)
    gamma = 2.0 * jnp.pi * (day - 1) / s["param.shortwave_split.orbital_period_days"]
    a, b, c, d, e = s["param.shortwave_split.spencer_coefficients"]
    return a + b * jnp.cos(gamma) + c * jnp.sin(gamma) + d * jnp.cos(2 * gamma) + e * jnp.sin(2 * gamma)


# 按晴朗指数所在区间选择 Erbs 散射比例公式。
def _erbs_diffuse(kt, s):
    middle = jnp.polyval(jnp.asarray(s["param.shortwave_split.erbs_middle_coefficients"]), kt)
    low = 1.0 - s["param.shortwave_split.erbs_low_slope"] * jnp.maximum(kt, 0.0)
    return jnp.where(kt <= s["param.shortwave_split.erbs_kt_low"], low,
                     jnp.where(kt <= s["param.shortwave_split.erbs_kt_high"], middle,
                               s["param.shortwave_split.erbs_high_diffuse"]))


# 根据实测可用性和太阳位置选择直射份额。
def _shortwave_split_hs(shortwave, zenith, day, mode, fixed, direct, diffuse, s):
    shortwave, zenith, day = jnp.broadcast_arrays(*map(jnp.asarray, (shortwave, zenith, day)))
    if "".join(mode.split()).lower() != "erbs":
        if fixed is None:
            raise ValueError("stream-engine fixed mode requires fixed_direct_fraction")
        fixed, _ = jnp.broadcast_arrays(jnp.clip(fixed, 0.0, 1.0), shortwave)
        return HiStreamShortwaveSplit(fixed, jnp.full_like(fixed, -1.0),
                                     jnp.full(fixed.shape, ShortwaveSource.FIXED.value, dtype=jnp.int32))

    cosine = jnp.cos(jnp.deg2rad(zenith))
    sun_up = cosine > s["param.shortwave_split.all_diffuse_below_cos_sza"]
    extraterrestrial = s["param.shortwave_split.solar_constant_erbs"] * _orbital_factor(day, 1, s)
    positive = shortwave > 0.0
    kt = jnp.where(positive, shortwave, 0.0) / (extraterrestrial * jnp.where(sun_up, cosine, 1.0))
    erbs_direct = jnp.where(sun_up & positive, jnp.clip(1.0 - _erbs_diffuse(kt, s), 0.0, 1.0), 0.0)
    direct, diffuse = map(jnp.asarray, (direct, diffuse))
    measured = jnp.isfinite(direct) & jnp.isfinite(diffuse) & (direct >= 0.0) & (diffuse >= 0.0)
    direct = jnp.where(measured, direct, 0.0)
    total = direct + jnp.where(measured, diffuse, 0.0)
    valid_total = total > 0.0
    measured_direct = jnp.where(positive & valid_total, direct / jnp.where(valid_total, total, 1.0), 0.0)
    return HiStreamShortwaveSplit(
        jnp.where(measured, measured_direct, erbs_direct),
        jnp.where(sun_up, kt, jnp.where(measured, -1.0, 0.0)),
        jnp.broadcast_to(jnp.where(measured, ShortwaveSource.MEASURED.value, ShortwaveSource.ERBS.value),
                         jnp.broadcast_shapes(measured.shape, kt.shape)),
    )


# 组合像元请求值、散射量和法向辐照上限。
def _shortwave_split_st(global_shortwave, zenith, day, configured, enforce_limit, s):
    zenith = jnp.asarray(zenith)
    orbit = _orbital_factor(day, s["param.shortwave_split.orbital_default_day"], s)
    above = zenith < s["param.geometry.horizon_deg"]
    cosine = jnp.cos(jnp.deg2rad(zenith))
    kt = jnp.clip(global_shortwave / (s["param.shortwave_split.solar_constant_erbs"] * orbit *
                                      jnp.maximum(cosine, s["param.geometry.cosine_min"])),
                  0.0, s["param.shortwave_split.erbs_kt_max"])
    erbs = _erbs_diffuse(kt, s)
    low_sun = ~above | (cosine < s["param.shortwave_split.all_diffuse_below_cos_sza"])
    inferred = jnp.where(low_sun, 1.0, jnp.clip(erbs, 0.0, 1.0))
    requested = jnp.where((configured >= 0.0) & (configured <= 1.0), configured, inferred)

    safe_zenith = jnp.where(above, zenith, 0.0)
    air_mass = 1.0 / (jnp.cos(jnp.deg2rad(safe_zenith)) + s["param.shortwave_split.air_mass_coefficient"] *
                      (s["param.shortwave_split.air_mass_zenith_offset"] - safe_zenith) ** s["param.shortwave_split.air_mass_exponent"])
    limit = s["param.shortwave_split.solar_constant_dni"] * orbit * s["param.shortwave_split.meinel_transmission"] ** (
        air_mass ** s["param.shortwave_split.meinel_exponent"])
    normal_limit = jnp.where(above, limit, 0.0)
    positive = global_shortwave > 0.0
    safe_total = jnp.where(positive, global_shortwave, 1.0)
    admissible = jnp.maximum(requested, 1.0 - jnp.minimum(normal_limit * jnp.maximum(cosine, 0.0) / safe_total, 1.0))
    diffuse = jnp.where(positive & ~above, 1.0, jnp.where(positive & enforce_limit, admissible, requested))
    return ShortwaveSplit(*jnp.broadcast_arrays(requested, diffuse, normal_limit))
