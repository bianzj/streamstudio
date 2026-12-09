"""StreamStudio unified exchange formulas (module ``physics.unified_exchange``).

2026-12-08 公式统一（规范 §0、§1；scratch/param-audit/formula-spec.md）：同一物理关系在 st / fe / ve 与
C++ / GLSL / Python 里只有一种写法。本模块与

* C++  ``models/engine/shared/physics/unified_exchange.h``（``namespace stream::unified``）
* GLSL ``models/engine/shared/shader/histream/unified_exchange.glsl``（前缀 ``ue_``）

逐式对应（运算顺序也相同，以便 ``tests/unified`` 的测试向量在 1e-12 相对容差内一致）。

常数全部来自 ``settings/defaults.toml`` 的 ``[common.param.unified]``（:data:`C`）；改常数须同时改 C++/GLSL。

数组后端：每个函数都接受标量、numpy 数组或 jax 数组。``xp=None`` 时，参数里有 jax 数组（含 tracer）就用
``jax.numpy``，否则用 ``numpy``；未安装 JAX 时始终是 numpy（可在无 JAX 环境测试）。也可显式传 ``xp=np`` / ``xp=jnp``。
分支用 ``xp.where``；非有限/越界输入返回与 C++ 相同的回退值，不抛异常。

单位：K；ν 的气压为 Pa；水汽压 hPa；m s-1；m；s m-1；W m-2 K-1；Ball–Berry 导度 mol m-2 s-1、CO2 ppm、A µmol m-2 s-1。
"""
from __future__ import annotations

import functools
import math
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np

try:  # JAX is optional
    import jax
    import jax.numpy as jnp

    HAVE_JAX = True
except Exception:  # pragma: no cover - environment dependent
    jax = None
    jnp = None
    HAVE_JAX = False

__all__ = [
    "C", "load_constants", "HAVE_JAX",
    "KB_YANG2008", "KB_KANDA2007", "KB_BRUTSAERT_SMOOTH", "EXPOSURE_WINDWARD", "EXPOSURE_LEEWARD", "EXPOSURE_AVERAGE",
    "zeta", "psim", "psih", "phih", "inverse_obukhov",
    "phstar", "roughness_sublayer_resistance", "canopy_top_kh",
    "convective_velocity", "effective_wind",
    "air_kinematic_viscosity", "kb_yang2008", "kb_kanda2007", "kb_brutsaert_smooth", "heat_roughness_kb", "heat_roughness",
    "friction_velocity", "wind_at_height", "bulk_resistance",
    "frontal_area_index", "macdonald_displacement", "macdonald_roughness", "roof_wind", "masson_canyon_wind",
    "tarp_natural_convection", "doe2_forced_term", "doe2_convection",
    "cylinder_nusselt", "cylinder_convection",
    "leaf_boundary_resistance", "canopy_leaf_boundary_resistance", "soil_path_resistance",
    "leaf_path_resistance_ground", "leaf_path_resistance_per_leaf",
    "prata_emissivity", "prata_longwave", "swinbank_longwave", "clear_sky_longwave", "sky_temperature", "sky_longwave",
    "saturation_vapour_pressure", "leaf_surface_vapour_pressure", "leaf_surface_co2", "ball_berry_conductance",
    "ball_berry_stomatal_conductance", "ball_berry_ci_target", "ball_berry_bisect_update", "ball_berry_solve",
    "molar_to_velocity", "velocity_to_molar", "vapour_resistance",
    "sellers_soil_resistance", "johansen_soil_thermal", "soil_column_layers", "indoor_surface_flux",
    "charnock_roughness", "charnock_solve",
]

KB_YANG2008 = 0          # 自然土壤/裸地/冰雪
KB_KANDA2007 = 1         # 不透水面/屋面/路面/城市
KB_BRUTSAERT_SMOOTH = 2  # 水面
EXPOSURE_WINDWARD = 0
EXPOSURE_LEEWARD = 1
EXPOSURE_AVERAGE = 2


def load_constants(settings: Any = None) -> SimpleNamespace:
    """Constants of ``[common.param.unified]`` (from a ``core.settings.Settings`` or the default file)."""
    if settings is None:
        from ..core.settings import default_settings

        settings = default_settings("st")
    values = settings.section("param.unified")
    if not values:
        raise KeyError("defaults.toml has no [common.param.unified] section")
    return SimpleNamespace(**values)


C = load_constants()


# ---------------------------------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------------------------------
def _is_jax(value: Any) -> bool:
    return HAVE_JAX and isinstance(value, jax.Array)


def _pick(args: tuple, xp: Any) -> Any:
    if xp is not None:
        return xp
    return jnp if any(_is_jax(a) for a in args) else np


def _quiet(func: Callable) -> Callable:
    """Silence numpy warnings from the unselected branch of ``where`` (results never use it)."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        with np.errstate(all="ignore"):
            return func(*args, **kwargs)

    return wrapper


def _fin(xp, *values):
    out = xp.isfinite(values[0])
    for v in values[1:]:
        out = out & xp.isfinite(v)
    return out


def _arr(xp, value):
    return xp.asarray(value, dtype=xp.float64) if xp is np else xp.asarray(value)


# ---------------------------------------------------------------------------------------------------------------------
# §1.1 stability
# ---------------------------------------------------------------------------------------------------------------------
@_quiet
def zeta(z_minus_d, inverse_obukhov, *, xp=None):
    """ζ = (z − d)·(1/L) clipped to [−5, 1]; non-finite → 0."""
    xp = _pick((z_minus_d, inverse_obukhov), xp)
    z = _arr(xp, z_minus_d) * _arr(xp, inverse_obukhov)
    return xp.where(xp.isfinite(z), xp.clip(z, C.zeta_min, C.zeta_max), 0.0)


def _zclip(xp, zeta0):
    z = _arr(xp, zeta0)
    return xp.where(xp.isfinite(z), xp.clip(z, C.zeta_min, C.zeta_max), 0.0)


@_quiet
def psim(zeta0, *, xp=None):
    """ψm(ζ): Paulson (1970) unstable, −5ζ stable; ζ clipped to [−5, 1]; non-finite → 0."""
    xp = _pick((zeta0,), xp)
    z = _zclip(xp, zeta0)
    x = xp.power(1.0 - C.unstable_gamma * xp.minimum(z, 0.0), 0.25)
    unstable = 2.0 * xp.log((1.0 + x) / 2.0) + xp.log((1.0 + x * x) / 2.0) - 2.0 * xp.arctan(x) + C.pi / 2.0
    return xp.where(z >= 0.0, -C.stable_beta * z, unstable)


@_quiet
def psih(zeta0, *, xp=None):
    """ψh(ζ) = 2 ln((1 + x²)/2) unstable, −5ζ stable."""
    xp = _pick((zeta0,), xp)
    z = _zclip(xp, zeta0)
    x = xp.power(1.0 - C.unstable_gamma * xp.minimum(z, 0.0), 0.25)
    return xp.where(z >= 0.0, -C.stable_beta * z, 2.0 * xp.log((1.0 + x * x) / 2.0))


@_quiet
def phih(zeta0, *, xp=None):
    """φh(ζ): 1 + 5ζ stable, (1 − 16ζ)^−½ unstable; non-finite → 1."""
    xp = _pick((zeta0,), xp)
    raw = _arr(xp, zeta0)
    z = _zclip(xp, raw)
    out = xp.where(z >= 0.0, 1.0 + C.stable_beta * z, 1.0 / xp.sqrt(1.0 - C.unstable_gamma * xp.minimum(z, 0.0)))
    return xp.where(xp.isfinite(raw), out, 1.0)


@_quiet
def inverse_obukhov(sensible, density, air_temperature, ustar, z_minus_d, *, xp=None):
    """1/L = −κgH/(ρ cp T u*³) with ζ clipped to [−5, 1] at z − d; invalid → 0."""
    xp = _pick((sensible, density, air_temperature, ustar, z_minus_d), xp)
    h, rho, t, us, zd = (_arr(xp, v) for v in (sensible, density, air_temperature, ustar, z_minus_d))
    valid = _fin(xp, h, rho, t, us, zd) & (rho > 0.0) & (t > 0.0)
    u = xp.maximum(us, C.ustar_min)
    height = xp.maximum(zd, 1.0e-3)
    raw = -C.karman * C.gravity * h / (rho * C.cp_air * t * u * u * u)
    return xp.where(valid, xp.clip(raw * height, C.zeta_min, C.zeta_max) / height, 0.0)


# ---------------------------------------------------------------------------------------------------------------------
# §1.2 roughness sublayer (Garratt φ*, st form)
# ---------------------------------------------------------------------------------------------------------------------
@_quiet
def phstar(height, sublayer_top, displacement, inverse_obukhov_value, *, xp=None):
    """Garratt φ*(z) with ζ = z·(1/L) (height above ground, as st)."""
    xp = _pick((height, sublayer_top, displacement, inverse_obukhov_value), xp)
    z, zr, d = _arr(xp, height), _arr(xp, sublayer_top), _arr(xp, displacement)
    zt = zeta(z, inverse_obukhov_value, xp=xp)
    x = xp.power(1.0 - C.unstable_gamma * xp.minimum(zt, 0.0), 0.25)
    unstable = (z - d) / xp.maximum(zr - d, 1.0e-9) * ((x * x - 1.0) / (x * x + 1.0))
    return xp.where(zt < 0.0, unstable, -C.stable_beta * zt)


@_quiet
def roughness_sublayer_resistance(ustar, sublayer_top, canopy_height, displacement, inverse_obukhov_value, *, xp=None):
    """rar = [(zr − hc)/(zr − d) − φ*(zr) + φ*(hc)]/(κu*); invalid → 0."""
    xp = _pick((ustar, sublayer_top, canopy_height, displacement, inverse_obukhov_value), xp)
    us, zr, hc, d = (_arr(xp, v) for v in (ustar, sublayer_top, canopy_height, displacement))
    valid = _fin(xp, us, zr, hc, d)
    u = xp.maximum(us, C.ustar_min)
    out = 1.0 / (C.karman * u) * ((zr - hc) / xp.maximum(zr - d, 1.0e-6) -
                                  phstar(zr, zr, d, inverse_obukhov_value, xp=xp) +
                                  phstar(hc, zr, d, inverse_obukhov_value, xp=xp))
    return xp.where(valid, out, 0.0)


@_quiet
def canopy_top_kh(ustar, sublayer_top, canopy_height, displacement, inverse_obukhov_value, *, xp=None):
    """Kh = κu*(zr − d)·√(1 − 16ζh) (unstable) or /(1 + 5ζh) (stable); ≥ 1e-6."""
    xp = _pick((ustar, sublayer_top, canopy_height, displacement, inverse_obukhov_value), xp)
    us, zr, hc, d = (_arr(xp, v) for v in (ustar, sublayer_top, canopy_height, displacement))
    valid = _fin(xp, us, zr, hc, d)
    u = xp.maximum(us, C.ustar_min)
    kh = C.karman * u * xp.maximum(zr - d, 1.0e-6)
    zh = zeta(hc - d, inverse_obukhov_value, xp=xp)
    kh = xp.where(zh < 0.0, kh * xp.sqrt(xp.maximum(1.0 - C.unstable_gamma * zh, 1.0e-6)),
                  xp.where(zh > 0.0, kh / (1.0 + C.stable_beta * zh), kh))
    return xp.where(valid, xp.maximum(kh, 1.0e-6), 1.0e-6)


# ---------------------------------------------------------------------------------------------------------------------
# §1.3 Deardorff gust
# ---------------------------------------------------------------------------------------------------------------------
@_quiet
def convective_velocity(sensible, density, air_temperature, mixed_layer_height=None, *, xp=None):
    """w* = (g·zi·max(H, 0)/(ρ cp T))^⅓, zi = 1000 m; H ≤ 0 or invalid → 0."""
    xp = _pick((sensible, density, air_temperature), xp)
    zi = C.boundary_layer_height if mixed_layer_height is None else mixed_layer_height
    h, rho, t = (_arr(xp, v) for v in (sensible, density, air_temperature))
    valid = _fin(xp, h, rho, t) & (h > 0.0) & (rho > 0.0) & (t > 0.0) & bool(math.isfinite(zi))
    out = xp.cbrt(C.gravity * zi * h / (rho * C.cp_air * t))
    return xp.where(valid, out, 0.0)


@_quiet
def effective_wind(wind, wstar, *, xp=None):
    """U_eff = √(max(U, 0.05)² + w*²)."""
    xp = _pick((wind, wstar), xp)
    u0, w0 = _arr(xp, wind), _arr(xp, wstar)
    u = xp.where(xp.isfinite(u0), xp.maximum(u0, C.min_wind), C.min_wind)
    w = xp.where(xp.isfinite(w0), xp.maximum(w0, 0.0), 0.0)
    return xp.sqrt(u * u + w * w)


# ---------------------------------------------------------------------------------------------------------------------
# §1.4 viscosity and kB⁻¹
# ---------------------------------------------------------------------------------------------------------------------
def _nu_fallback() -> float:
    return C.nu0 * math.pow(C.nu_fallback_temperature / C.nu_temperature0, C.nu_exponent)


@_quiet
def air_kinematic_viscosity(air_temperature, pressure_pa, *, xp=None):
    """ν(T, p) = 1.327e-5·(101325/p)·(T/273.15)^1.81 (p in Pa); invalid → value at 288.15 K, 101325 Pa."""
    xp = _pick((air_temperature, pressure_pa), xp)
    t, p = _arr(xp, air_temperature), _arr(xp, pressure_pa)
    valid = _fin(xp, t, p) & (t > 0.0) & (p > 0.0)
    out = C.nu0 * (C.nu_pressure0 / p) * xp.power(t / C.nu_temperature0, C.nu_exponent)
    return xp.where(valid, out, _nu_fallback())


def _clamp_kb(xp, kb):
    return xp.where(xp.isfinite(kb), xp.clip(kb, C.kb_min, C.kb_max), C.kb_fallback)


@_quiet
def kb_yang2008(z0m, ustar, sensible, density, viscosity, *, xp=None):
    """Yang et al. (2008): z0h = (70ν/u*)·exp(−7.2 u*^½ |T*|^¼), T* = −H/(ρ cp u*); kB⁻¹ = ln(z0m/z0h) ∈ [0, 25]."""
    xp = _pick((z0m, ustar, sensible, density, viscosity), xp)
    z0, us, h, rho, nu = (_arr(xp, v) for v in (z0m, ustar, sensible, density, viscosity))
    valid = _fin(xp, z0, us, h, rho, nu) & (z0 > 0.0) & (rho > 0.0) & (nu > 0.0)
    u = xp.maximum(us, C.ustar_min_kb)
    tstar = -h / (rho * C.cp_air * u)
    z0h = C.yang_reynolds * nu / u * xp.exp(-C.yang_beta * xp.sqrt(u) * xp.power(xp.maximum(xp.abs(tstar), C.yang_tstar_min), 0.25))
    return xp.where(valid, _clamp_kb(xp, xp.log(z0 / z0h)), C.kb_fallback)


@_quiet
def kb_kanda2007(z0m, ustar, viscosity, *, xp=None):
    """Kanda et al. (2007): kB⁻¹ = 1.29·Re*^¼ − 2, Re* = u* z0m/ν; ∈ [0, 25]."""
    xp = _pick((z0m, ustar, viscosity), xp)
    z0, us, nu = (_arr(xp, v) for v in (z0m, ustar, viscosity))
    valid = _fin(xp, z0, us, nu) & (z0 > 0.0) & (nu > 0.0)
    u = xp.maximum(us, C.ustar_min_kb)
    reynolds = u * z0 / nu
    return xp.where(valid, _clamp_kb(xp, C.kanda_a * xp.power(reynolds, 0.25) - C.kanda_b), C.kb_fallback)


@_quiet
def kb_brutsaert_smooth(z0m, ustar, viscosity, *, xp=None):
    """Water (smooth surface) Brutsaert 1975/1982: z0h = min(30(ν/u*)·exp(−13.6κPr^⅔), 0.01 m); kB⁻¹ = ln(z0m/z0h) ≤ 25.

    2026-12-08 公式统一（规范 §4 水面，主代理决定）：水面 kB⁻¹ 允许为负（Charnock z0m 低风时小于光滑面 z0h），
    不夹下限；只保证 z0h 有限且 ≤ water_z0h_max = 0.01 m，上限仍为 kb_max。
    """
    xp = _pick((z0m, ustar, viscosity), xp)
    z0, us, nu = (_arr(xp, v) for v in (z0m, ustar, viscosity))
    valid = _fin(xp, z0, us, nu) & (z0 > 0.0) & (nu > 0.0)
    u = xp.maximum(us, C.ustar_min_kb)
    z0h = C.brutsaert_smooth_a * nu / u * math.exp(-C.brutsaert_smooth_b * C.karman * C.prandtl_air ** (2.0 / 3.0))
    z0h = xp.minimum(z0h, C.water_z0h_max)
    kb = xp.log(z0 / z0h)
    kb = xp.where(xp.isfinite(kb), xp.minimum(kb, C.kb_max), C.kb_fallback)
    return xp.where(valid, kb, C.kb_fallback)


def heat_roughness_kb(scheme, z0m, ustar, sensible, density, viscosity, override_kb=0.0, *, xp=None):
    """kB⁻¹ by scheme (KB_*); ``override_kb > 0`` is an explicit override (energy.heatRoughnessKb / classTable)."""
    xp = _pick((z0m, ustar, sensible, density, viscosity), xp)
    if math.isfinite(override_kb) and override_kb > 0.0:
        return xp.zeros_like(_arr(xp, z0m)) + override_kb
    if scheme == KB_KANDA2007:
        return kb_kanda2007(z0m, ustar, viscosity, xp=xp)
    if scheme == KB_BRUTSAERT_SMOOTH:
        return kb_brutsaert_smooth(z0m, ustar, viscosity, xp=xp)
    return kb_yang2008(z0m, ustar, sensible, density, viscosity, xp=xp)


@_quiet
def heat_roughness(z0m, kb, *, xp=None):
    """z0h = z0m·exp(−kB⁻¹) ≥ 1e-12."""
    xp = _pick((z0m, kb), xp)
    return xp.maximum(_arr(xp, z0m) * xp.exp(-_arr(xp, kb)), C.z0h_min)


# ---------------------------------------------------------------------------------------------------------------------
# §1.5 log profile and bulk resistance
# ---------------------------------------------------------------------------------------------------------------------
def _bulk_geometry(xp, z_minus_d, z0m, wind):
    zd, z0r, w = _arr(xp, z_minus_d), _arr(xp, z0m), _arr(xp, wind)
    height = xp.where(xp.isfinite(zd), xp.maximum(zd, C.bulk_height_min), C.bulk_height_min)
    z0 = xp.where(xp.isfinite(z0r), xp.clip(z0r, C.bulk_z0_min, height / 2.0), C.bulk_z0_min)
    u = xp.where(xp.isfinite(w), xp.maximum(w, C.min_wind), C.min_wind)
    return height, z0, u


@_quiet
def friction_velocity(wind, z_minus_d, z0m, inverse_obukhov_value, *, xp=None):
    """u* = κU/max(ln((z−d)/z0) − ψm + ψm0, 0.1) ≥ 0.001 (guards as bulk_resistance)."""
    xp = _pick((wind, z_minus_d, z0m, inverse_obukhov_value), xp)
    height, z0, u = _bulk_geometry(xp, z_minus_d, z0m, wind)
    momentum = (xp.log(height / z0) - psim(zeta(height, inverse_obukhov_value, xp=xp), xp=xp) +
                psim(zeta(z0, inverse_obukhov_value, xp=xp), xp=xp))
    return xp.maximum(C.karman * u / xp.maximum(momentum, C.log_min), C.ustar_min)


@_quiet
def wind_at_height(reference_wind, reference_minus_d, z_minus_d, z0m, inverse_obukhov_value, *, xp=None):
    """Log-profile wind at z − d from the reference wind at zref − d (≥ 0.01)."""
    xp = _pick((reference_wind, reference_minus_d, z_minus_d, z0m, inverse_obukhov_value), xp)
    ur, zr, zd, z0r = (_arr(xp, v) for v in (reference_wind, reference_minus_d, z_minus_d, z0m))
    valid = _fin(xp, zr, zd)
    uref = xp.where(xp.isfinite(ur), xp.maximum(ur, C.min_wind), C.min_wind)
    z0 = xp.where(xp.isfinite(z0r), xp.maximum(z0r, C.bulk_z0_min), C.bulk_z0_min)
    psi0 = psim(zeta(z0, inverse_obukhov_value, xp=xp), xp=xp)
    top = xp.log(xp.maximum(zd / z0, C.profile_ratio_min)) - psim(zeta(zd, inverse_obukhov_value, xp=xp), xp=xp) + psi0
    bottom = xp.log(xp.maximum(zr / z0, C.profile_ratio_min)) - psim(zeta(zr, inverse_obukhov_value, xp=xp), xp=xp) + psi0
    return xp.where(valid, xp.maximum(uref * top / xp.maximum(bottom, C.log_min), C.wind_floor), C.wind_floor)


@_quiet
def bulk_resistance(z_minus_d, z0m, kb, wind, inverse_obukhov_value, *, xp=None):
    """ra = [ln((z−d)/z0m) − ψm + ψm0]·[ln((z−d)/z0h) − ψh + ψh0]/(κ²U), z0h = z0m e^(−kB⁻¹) (st energy.cpp)."""
    xp = _pick((z_minus_d, z0m, kb, wind, inverse_obukhov_value), xp)
    height, z0, u = _bulk_geometry(xp, z_minus_d, z0m, wind)
    k0 = _arr(xp, kb)
    kbv = xp.where(xp.isfinite(k0), k0, C.kb_fallback)
    z0h = xp.maximum(z0 * xp.exp(-kbv), C.z0h_min)
    momentum = (xp.log(height / z0) - psim(zeta(height, inverse_obukhov_value, xp=xp), xp=xp) +
                psim(zeta(z0, inverse_obukhov_value, xp=xp), xp=xp))
    heat = (xp.log(height / z0h) - psih(zeta(height, inverse_obukhov_value, xp=xp), xp=xp) +
            psih(zeta(z0h, inverse_obukhov_value, xp=xp), xp=xp))
    return xp.maximum(xp.maximum(momentum, C.log_min) * xp.maximum(heat, C.log_min) / (C.karman * C.karman * u),
                      C.resistance_min)


# ---------------------------------------------------------------------------------------------------------------------
# §1.6 urban morphology
# ---------------------------------------------------------------------------------------------------------------------
@_quiet
def frontal_area_index(density, width, length, height, *, xp=None):
    """λf = density·h·(W + L)/2 (mean of two facades); invalid → −1 (unknown)."""
    xp = _pick((density, width, length, height), xp)
    n, w, l, h = (_arr(xp, v) for v in (density, width, length, height))
    valid = _fin(xp, n, w, l, h) & (n >= 0.0)
    return xp.where(valid, n * h * (xp.maximum(w, 0.0) + xp.maximum(l, 0.0)) / 2.0, -1.0)


def _urban_h_lp(xp, height, plan_area_index):
    h0, lp0 = _arr(xp, height), _arr(xp, plan_area_index)
    h = xp.where(xp.isfinite(h0), xp.maximum(h0, C.urban_height_min), C.urban_height_min)
    lp = xp.where(xp.isfinite(lp0), xp.clip(lp0, 0.0, C.lambda_p_max), 0.0)
    return h, lp


@_quiet
def macdonald_displacement(height, plan_area_index, *, xp=None):
    """Macdonald (1998): d = h·[1 + 4.43^(−λp)(λp − 1)]."""
    xp = _pick((height, plan_area_index), xp)
    h, lp = _urban_h_lp(xp, height, plan_area_index)
    return h * (1.0 + xp.power(C.macdonald_a, -lp) * (lp - 1.0))


@_quiet
def macdonald_roughness(height, plan_area_index, frontal_area, *, xp=None):
    """Macdonald (1998) z0 (β = 1, C_D = 1.2); λf < 0 → λf = λp; clipped to [0.01, 5] m."""
    xp = _pick((height, plan_area_index, frontal_area), xp)
    h, lp = _urban_h_lp(xp, height, plan_area_index)
    lf0 = _arr(xp, frontal_area)
    lf = xp.where(xp.isfinite(lf0) & (lf0 >= 0.0), lf0, lp)
    ratio = 1.0 - macdonald_displacement(h, lp, xp=xp) / h
    argument = 0.5 * C.macdonald_beta * (C.macdonald_cd / (C.karman * C.karman)) * ratio * lf
    safe = xp.where(argument > 0.0, argument, 1.0)
    z0 = xp.clip(h * ratio * xp.exp(-1.0 / xp.sqrt(safe)), C.urban_z0_min, C.urban_z0_max)
    return xp.where(argument > 0.0, z0, C.urban_z0_min)


def roof_wind(reference_wind, reference_height, height, displacement, z0m, inverse_obukhov_value, *, xp=None):
    """Wind at roof height h from the log profile (d, z0 from Macdonald)."""
    xp = _pick((reference_wind, reference_height, height, displacement, z0m, inverse_obukhov_value), xp)
    zr, h, d = _arr(xp, reference_height), _arr(xp, height), _arr(xp, displacement)
    return wind_at_height(reference_wind, zr - d, h - d, z0m, inverse_obukhov_value, xp=xp)


@_quiet
def masson_canyon_wind(reference_wind, reference_height, height, street_width, displacement, z0m, inverse_obukhov_value,
                       *, xp=None):
    """Masson (2000) U_can = (2/π)·exp(−h/(4W))·U_top with Macdonald d, z0."""
    xp = _pick((reference_wind, reference_height, height, street_width, displacement, z0m, inverse_obukhov_value), xp)
    top = roof_wind(reference_wind, reference_height, height, displacement, z0m, inverse_obukhov_value, xp=xp)
    w0, h0 = _arr(xp, street_width), _arr(xp, height)
    w = xp.where(xp.isfinite(w0), xp.maximum(w0, C.street_width_min), C.street_width_min)
    h = xp.where(xp.isfinite(h0), xp.maximum(h0, 0.0), 0.0)
    return (2.0 / C.pi) * xp.exp(-C.masson_decay * h / w) * top


# ---------------------------------------------------------------------------------------------------------------------
# §1.7 DOE-2 exterior convection
# ---------------------------------------------------------------------------------------------------------------------
@_quiet
def tarp_natural_convection(delta_t, cos_tilt, *, xp=None):
    """TARP h_n; ΔT = T_surf − T_air, cos_tilt: roof up 1, wall 0, facing down −1; ΔT = 0 → 0."""
    xp = _pick((delta_t, cos_tilt), xp)
    dt, c0 = _arr(xp, delta_t), _arr(xp, cos_tilt)
    valid = _fin(xp, dt, c0) & (dt != 0.0)
    c = xp.clip(c0, -1.0, 1.0)
    a = xp.cbrt(xp.abs(dt))
    unstable = ((dt > 0.0) & (c > 0.0)) | ((dt < 0.0) & (c < 0.0))
    stable = ((dt > 0.0) & (c < 0.0)) | ((dt < 0.0) & (c > 0.0))
    out = xp.where(unstable, C.tarp_unstable_a * a / (C.tarp_unstable_b - xp.abs(c)),
                   xp.where(stable, C.tarp_stable_a * a / (C.tarp_stable_b + xp.abs(c)), C.tarp_vertical * a))
    return xp.where(valid, out, 0.0)


@_quiet
def doe2_forced_term(wind, exposure, *, xp=None):
    """a·V^b (windward 3.26/0.89, leeward 3.55/0.617), V ≥ 0.05."""
    xp = _pick((wind,), xp)
    w = _arr(xp, wind)
    v = xp.where(xp.isfinite(w), xp.maximum(w, C.min_wind), C.min_wind)
    if exposure == EXPOSURE_LEEWARD:
        return C.doe2_leeward_a * xp.power(v, C.doe2_leeward_b)
    return C.doe2_windward_a * xp.power(v, C.doe2_windward_b)


@_quiet
def doe2_convection(delta_t, cos_tilt, wind, roughness_multiplier=None, exposure=EXPOSURE_AVERAGE, *, xp=None):
    """DOE-2 h_c = h_n + R_f(√(h_n² + (aV^b)²) − h_n); exposure average = mean of windward and leeward h_c."""
    xp = _pick((delta_t, cos_tilt, wind), xp)
    rf = roughness_multiplier
    if rf is None or not (math.isfinite(rf) and rf > 0.0):
        rf = C.roughness_medium_rough
    hn = tarp_natural_convection(delta_t, cos_tilt, xp=xp)

    def one(side):
        forced = doe2_forced_term(wind, side, xp=xp)
        return hn + rf * (xp.sqrt(hn * hn + forced * forced) - hn)

    if exposure == EXPOSURE_WINDWARD:
        return one(EXPOSURE_WINDWARD)
    if exposure == EXPOSURE_LEEWARD:
        return one(EXPOSURE_LEEWARD)
    return 0.5 * (one(EXPOSURE_WINDWARD) + one(EXPOSURE_LEEWARD))


# ---------------------------------------------------------------------------------------------------------------------
# §1.8 Churchill–Bernstein cylinder
# ---------------------------------------------------------------------------------------------------------------------
@_quiet
def cylinder_nusselt(reynolds, prandtl=None, *, xp=None):
    """Nu = 0.3 + 0.62Re^½Pr^⅓/[1+(0.4/Pr)^⅔]^¼·[1+(Re/282000)^⅝]^⅘; invalid Re → 0.3."""
    xp = _pick((reynolds,), xp)
    pr = prandtl if (prandtl is not None and math.isfinite(prandtl) and prandtl > 0.0) else C.prandtl_air
    re0 = _arr(xp, reynolds)
    valid = xp.isfinite(re0) & (re0 >= 0.0)
    re = xp.where(valid, re0, 0.0)
    out = (C.cb_a + C.cb_b * xp.sqrt(re) * float(np.cbrt(pr)) / (1.0 + (C.cb_c / pr) ** (2.0 / 3.0)) ** 0.25 *
           xp.power(1.0 + xp.power(re / C.cb_re, 0.625), 0.8))
    return xp.where(valid, out, C.cb_a)


@_quiet
def cylinder_convection(wind, diameter, viscosity, conductivity=None, prandtl=None, *, xp=None):
    """h = Nu·k_air/D with Re = V·D/ν; D invalid → 0.1 m."""
    xp = _pick((wind, diameter, viscosity), xp)
    k = C.air_conductivity if conductivity is None else conductivity
    w0, d0, n0 = _arr(xp, wind), _arr(xp, diameter), _arr(xp, viscosity)
    v = xp.where(xp.isfinite(w0), xp.maximum(w0, C.min_wind), C.min_wind)
    d = xp.where(xp.isfinite(d0) & (d0 > 0.0), xp.maximum(d0, C.cylinder_diameter_min), C.cylinder_diameter_default)
    nu = xp.where(xp.isfinite(n0) & (n0 > 0.0), n0, _nu_fallback())
    return cylinder_nusselt(v * d / nu, prandtl, xp=xp) * k / d


# ---------------------------------------------------------------------------------------------------------------------
# §1.9 leaf boundary layer, §1.10 resistance network
# ---------------------------------------------------------------------------------------------------------------------
@_quiet
def leaf_boundary_resistance(leaf_width, leaf_wind, *, xp=None):
    """rb = 70·√(w/u) per one-sided leaf area (both sides together); u ≥ 0.01."""
    xp = _pick((leaf_width, leaf_wind), xp)
    w0, u0 = _arr(xp, leaf_width), _arr(xp, leaf_wind)
    u = xp.where(xp.isfinite(u0), xp.maximum(u0, C.leaf_wind_min), C.leaf_wind_min)
    w = xp.where(xp.isfinite(w0), w0, 0.0)
    return C.leaf_boundary_coefficient * xp.sqrt(xp.maximum(w / u, C.leaf_ratio_min))


@_quiet
def canopy_leaf_boundary_resistance(leaf_width, leaf_wind, lai, *, xp=None):
    """Canopy (ground area) 70/LAI·√(w/u)."""
    xp = _pick((leaf_width, leaf_wind, lai), xp)
    a0 = _arr(xp, lai)
    area = xp.where(xp.isfinite(a0), xp.maximum(a0, C.lai_min), C.lai_min)
    return leaf_boundary_resistance(leaf_width, leaf_wind, xp=xp) / area


@_quiet
def soil_path_resistance(above, soil_profile, soil_boundary, *, xp=None):
    """r_soil = above + rws + rbs (ground area) ≥ 1e-3."""
    xp = _pick((above, soil_profile, soil_boundary), xp)
    return xp.maximum(_arr(xp, above) + _arr(xp, soil_profile) + _arr(xp, soil_boundary), C.resistance_min)


@_quiet
def leaf_path_resistance_ground(above, lai, leaf_width, leaf_wind, *, xp=None):
    """r_leaf = above + 70/LAI·√(w/u) (ground area, st) ≥ 1e-3."""
    xp = _pick((above, lai, leaf_width, leaf_wind), xp)
    return xp.maximum(_arr(xp, above) + canopy_leaf_boundary_resistance(leaf_width, leaf_wind, lai, xp=xp),
                      C.resistance_min)


@_quiet
def leaf_path_resistance_per_leaf(above, lai, leaf_width, leaf_wind, *, xp=None):
    """Per one-sided leaf area: LAI·above + 70·√(w/u) ≥ 1e-3 (fe facet leaves, ve per face)."""
    xp = _pick((above, lai, leaf_width, leaf_wind), xp)
    a0 = _arr(xp, lai)
    area = xp.where(xp.isfinite(a0), xp.maximum(a0, 0.0), 0.0)
    return xp.maximum(area * _arr(xp, above) + leaf_boundary_resistance(leaf_width, leaf_wind, xp=xp), C.resistance_min)


# ---------------------------------------------------------------------------------------------------------------------
# §1.11 clear-sky longwave
# ---------------------------------------------------------------------------------------------------------------------
@_quiet
def prata_emissivity(vapour_pressure, air_temperature, *, xp=None):
    """Prata (1996): ε = 1 − (1 + ξ)exp(−√(1.2 + 3ξ)), ξ = 46.5 e/T; invalid → 0.7."""
    xp = _pick((vapour_pressure, air_temperature), xp)
    e, t = _arr(xp, vapour_pressure), _arr(xp, air_temperature)
    valid = _fin(xp, e, t) & (t > 0.0)
    xi = C.prata_xi * xp.maximum(e, 0.0) / xp.where(valid, t, 1.0)
    return xp.where(valid, 1.0 - (1.0 + xi) * xp.exp(-xp.sqrt(C.prata_a + C.prata_b * xi)), 0.7)


@_quiet
def prata_longwave(vapour_pressure, air_temperature, *, xp=None):
    xp = _pick((vapour_pressure, air_temperature), xp)
    t0 = _arr(xp, air_temperature)
    t = xp.where(xp.isfinite(t0), t0, 0.0)
    return prata_emissivity(vapour_pressure, air_temperature, xp=xp) * C.sigma * (t * t * t * t)


@_quiet
def swinbank_longwave(air_temperature, *, xp=None):
    """Swinbank (1963): 5.31e-13·T⁶."""
    xp = _pick((air_temperature,), xp)
    t0 = _arr(xp, air_temperature)
    t = xp.where(xp.isfinite(t0), xp.maximum(t0, 0.0), 0.0)
    t2 = t * t
    return C.swinbank * (t2 * t2 * t2)


@_quiet
def clear_sky_longwave(vapour_pressure, air_temperature, *, xp=None):
    """Prata when e ≥ 0, Swinbank when e < 0 (missing)."""
    xp = _pick((vapour_pressure, air_temperature), xp)
    e = _arr(xp, vapour_pressure)
    has = xp.isfinite(e) & (e >= 0.0)
    return xp.where(has, prata_longwave(e, air_temperature, xp=xp), swinbank_longwave(air_temperature, xp=xp))


@_quiet
def sky_temperature(longwave, *, xp=None):
    """T_sky = (L↓/σ)^¼; L ≤ 0 → 0."""
    xp = _pick((longwave,), xp)
    l0 = _arr(xp, longwave)
    valid = xp.isfinite(l0) & (l0 > 0.0)
    return xp.where(valid, xp.power(xp.where(valid, l0, 0.0) / C.sigma, 0.25), 0.0)


@_quiet
def sky_longwave(sky_temperature_value, *, xp=None):
    """L↓ = σ T_sky⁴."""
    xp = _pick((sky_temperature_value,), xp)
    t0 = _arr(xp, sky_temperature_value)
    t = xp.where(xp.isfinite(t0), xp.maximum(t0, 0.0), 0.0)
    return C.sigma * (t * t * t * t)


# ---------------------------------------------------------------------------------------------------------------------
# §1.13 Ball–Berry, §1.15 condensation
# ---------------------------------------------------------------------------------------------------------------------
@_quiet
def saturation_vapour_pressure(kelvin, *, xp=None):
    """Tetens es (hPa) from K."""
    xp = _pick((kelvin,), xp)
    c = _arr(xp, kelvin) - C.kelvin
    return C.tetens_a * xp.power(10.0, C.tetens_b * c / (C.tetens_c + c))


@_quiet
def leaf_surface_vapour_pressure(gb, gs, ea, ei, *, xp=None):
    """e_s = (gb·ea + gs·ei)/(gb + gs)."""
    xp = _pick((gb, gs, ea, ei), xp)
    b = xp.maximum(_arr(xp, gb), C.conductance_min)
    s = xp.maximum(_arr(xp, gs), 0.0)
    return (b * xp.maximum(_arr(xp, ea), 0.0) + s * _arr(xp, ei)) / (b + s)


@_quiet
def leaf_surface_co2(ca, assimilation, gb, *, xp=None):
    """Cs = Ca − 1.37·A/gb (ppm) ≥ 1e-3."""
    xp = _pick((ca, assimilation, gb), xp)
    return xp.maximum(_arr(xp, ca) - C.boundary_co2_ratio * _arr(xp, assimilation) /
                      xp.maximum(_arr(xp, gb), C.conductance_min), C.cs_min)


@_quiet
def ball_berry_conductance(assimilation, cs, rhs, g0, slope, *, xp=None):
    """gs = g0 + m·A·RH_s/Cs (A ≤ 0 → g0)."""
    xp = _pick((assimilation, cs, rhs, g0, slope), xp)
    a = _arr(xp, assimilation)
    base = xp.maximum(_arr(xp, g0), 0.0)
    out = base + _arr(xp, slope) * a * xp.clip(_arr(xp, rhs), 0.0, 1.0) / xp.maximum(_arr(xp, cs), C.cs_min)
    return xp.where(a > 0.0, out, base)


@_quiet
def ball_berry_stomatal_conductance(assimilation, cs, gb, ea, ei, g0, slope, *, xp=None):
    """Ball–Berry gs consistent with leaf-surface humidity (positive root of the quadratic); ea ≥ ei → g0 + k."""
    xp = _pick((assimilation, cs, gb, ea, ei, g0, slope), xp)
    a = _arr(xp, assimilation)
    base = xp.maximum(_arr(xp, g0), 0.0)
    k = _arr(xp, slope) * a / xp.maximum(_arr(xp, cs), C.cs_min)
    b0 = xp.maximum(_arr(xp, gb), C.conductance_min)
    eiv = xp.maximum(_arr(xp, ei), C.vapour_min)
    eav = xp.maximum(_arr(xp, ea), 0.0)
    b = b0 - base - k
    c = -b0 * (base + k * eav / eiv)
    root = xp.sqrt(xp.maximum(b * b - 4.0 * c, 0.0))
    gs = xp.where(b > 0.0, -2.0 * c / (b + root), (-b + root) / 2.0)
    out = xp.where(eav < eiv, xp.maximum(gs, base), base + k)
    return xp.where((a > 0.0) & xp.isfinite(a), out, base)


@_quiet
def ball_berry_ci_target(assimilation, ca, gb, ea, ei, g0, slope, ci_min, *, xp=None):
    """Target Ci = max(Ci_min, Cs − 1.6A/gs); A ≤ 0: Cs − 1.6A/g0 (g0 > 0) or Cs."""
    xp = _pick((assimilation, ca, gb, ea, ei, g0, slope, ci_min), xp)
    a = _arr(xp, assimilation)
    cs = leaf_surface_co2(ca, a, gb, xp=xp)
    base = xp.maximum(_arr(xp, g0), 0.0)
    closed = xp.maximum(_arr(xp, ci_min),
                        xp.where(base > 0.0, cs - C.stomatal_co2_ratio * a / xp.where(base > 0.0, base, 1.0), cs))
    gs = ball_berry_stomatal_conductance(a, cs, gb, ea, ei, g0, slope, xp=xp)
    open_ = xp.maximum(_arr(xp, ci_min), cs - C.stomatal_co2_ratio * a / xp.maximum(gs, C.conductance_min))
    return xp.where(a > 0.0, open_, closed)


def ball_berry_bisect_update(ci, target, lower, upper, tolerance=None):
    """One bisection step (scalar): returns (converged, lower, upper)."""
    tol = C.ball_berry_tolerance if tolerance is None else tolerance
    if abs(ci - target) <= tol or upper - lower <= tol:
        return True, lower, upper
    if ci > target:
        return False, lower, ci
    return False, ci, upper


@_quiet
def ball_berry_solve(assimilation: Callable, ca, gb, ea, ei, g0, slope, ci_min_fraction=0.3, max_iterations=None,
                     tolerance=None, *, xp=None) -> dict:
    """Self-consistent Ball–Berry (st, fe, ve): bisection on Ci in [Ci_min, Ca] (40 steps, 1e-6 ppm; 2026-12-08 lead decision, was 24 / 0.01 ppm).

    ``assimilation(ci)`` returns A (µmol m-2 s-1) for Ci (ppm); it must accept arrays of the broadcast shape.
    Returns dict ci, cs, gs, a, es, rhs, iterations, converged, closed (arrays). Under JAX the converged Ci gets
    implicit-function derivatives (values unchanged), like the C++ Dual path.
    """
    xp = _pick((ca, gb, ea, ei, g0, slope), xp)
    nmax = C.ball_berry_max_iterations if max_iterations is None else max(int(max_iterations), 1)
    tol = C.ball_berry_tolerance if tolerance is None else tolerance
    ca0 = _arr(xp, ca)
    shape = np.broadcast_shapes(*(np.shape(v) for v in (ca, gb, ea, ei, g0, slope)))
    ca_v = xp.broadcast_to(xp.where(xp.isfinite(ca0), xp.maximum(ca0, C.cs_min), C.cs_min), shape)
    ci_min = ci_min_fraction * ca_v

    def a_of(ci):
        a = _arr(xp, assimilation(ci))
        return xp.where(xp.isfinite(a), a, 0.0)

    def target_of(a):
        return ball_berry_ci_target(a, ca_v, gb, ea, ei, g0, slope, ci_min, xp=xp)

    a_ca = a_of(ca_v)
    closed = ~(a_ca > 0.0)
    lower, upper = ci_min, ca_v
    ci = ca_v
    done = xp.zeros(shape, dtype=bool)
    iterations = xp.zeros(shape, dtype=xp.int32 if xp is not np else np.int64)
    for _ in range(nmax):
        active = ~done
        ci = xp.where(active, 0.5 * (lower + upper), ci)
        target = target_of(a_of(ci))
        iterations = iterations + active.astype(iterations.dtype)
        conv = (xp.abs(ci - target) <= tol) | (upper - lower <= tol)
        move = active & ~conv
        upper = xp.where(move & (ci > target), ci, upper)
        lower = xp.where(move & ~(ci > target), ci, lower)
        done = done | (active & conv)
    if xp is not np and HAVE_JAX:  # implicit derivative, values unchanged
        sg = jax.lax.stop_gradient
        ci_v = sg(ci)
        residual = ci_v - target_of(a_of(ci_v))
        step = xp.maximum(1.0e-6 * xp.abs(ci_v), 1.0e-6)
        plus = (ci_v + step) - sg(target_of(a_of(ci_v + step)))
        minus = (ci_v - step) - sg(target_of(a_of(ci_v - step)))
        slope_f = (plus - minus) / (2.0 * step)
        ok = xp.isfinite(slope_f) & (xp.abs(slope_f) > 1.0e-12)
        ci = xp.where(ok, ci_v - (residual - sg(residual)) / xp.where(ok, slope_f, 1.0), ci_v)
    ci = xp.where(closed, ca_v, ci)
    a = xp.where(closed, a_ca, a_of(ci))
    cs = leaf_surface_co2(ca_v, a, gb, xp=xp)
    gs = ball_berry_stomatal_conductance(a, cs, gb, ea, ei, g0, slope, xp=xp)
    gs = xp.where(a > 0.0, xp.maximum(gs, C.stomatal_co2_ratio * a / xp.maximum(cs - ci_min, C.cs_min)), gs)
    gs = xp.maximum(gs, 0.0)
    es = leaf_surface_vapour_pressure(gb, gs, ea, ei, xp=xp)
    rhs = xp.clip(es / xp.maximum(_arr(xp, ei), C.vapour_min), 0.0, 1.0)
    return {"ci": ci, "cs": cs, "gs": gs, "a": a, "es": es, "rhs": rhs,
            "iterations": xp.where(closed, 0, iterations), "converged": closed | done, "closed": closed}


@_quiet
def molar_to_velocity(molar, density, *, xp=None):
    xp = _pick((molar, density), xp)
    return _arr(xp, molar) * C.molar_mass_air / xp.maximum(_arr(xp, density), 1.0e-6)


@_quiet
def velocity_to_molar(velocity, density, *, xp=None):
    xp = _pick((velocity, density), xp)
    return _arr(xp, velocity) * xp.maximum(_arr(xp, density), 1.0e-6) / C.molar_mass_air


@_quiet
def vapour_resistance(ra, rs, ea, es_surface, *, xp=None):
    """Condensation (ea ≥ es_surf) bypasses rs: ra; otherwise ra + rs (≥ 1e-3)."""
    xp = _pick((ra, rs, ea, es_surface), xp)
    r = _arr(xp, ra)
    return xp.where(_arr(xp, ea) >= _arr(xp, es_surface), xp.maximum(r, C.resistance_min),
                    xp.maximum(r + xp.maximum(_arr(xp, rs), 0.0), C.resistance_min))


# ---------------------------------------------------------------------------------------------------------------------
# §1.14 Sellers, §1.16 Johansen, §1.17 soil column, §1.18 indoor, §1.19 Charnock
# ---------------------------------------------------------------------------------------------------------------------
@_quiet
def sellers_soil_resistance(moisture, saturated_moisture, *, xp=None):
    """Sellers (1992) rss = exp(8.206 − 4.255·θ/θs)."""
    xp = _pick((moisture, saturated_moisture), xp)
    s0, t0 = _arr(xp, saturated_moisture), _arr(xp, moisture)
    saturation = xp.where(xp.isfinite(s0), xp.maximum(s0, C.saturation_min), C.saturation_min)
    theta = xp.where(xp.isfinite(t0), t0, 0.0)
    return xp.exp(C.sellers_a - C.sellers_b * xp.clip(theta / saturation, 0.0, 1.0))


@_quiet
def johansen_soil_thermal(saturated_moisture, moisture, *, xp=None):
    """Johansen (coarse soil, st parameters; water 4.186e6): returns (conductivity, volumetric capacity)."""
    xp = _pick((saturated_moisture, moisture), xp)
    s0, t0 = _arr(xp, saturated_moisture), _arr(xp, moisture)
    porosity = xp.clip(xp.where(xp.isfinite(s0), s0, 0.45), C.johansen_porosity_min, C.johansen_porosity_max)
    theta = xp.where(xp.isfinite(t0), xp.clip(t0, 0.0, porosity), 0.0)
    bulk = (1.0 - porosity) * C.soil_solid_density
    dry = (C.johansen_dry_a * bulk + C.johansen_dry_b) / (C.soil_solid_density - C.johansen_dry_c * bulk)
    saturated = xp.power(C.soil_solid_conductivity, 1.0 - porosity) * xp.power(C.water_conductivity, porosity)
    saturation = theta / porosity
    kersten = xp.where(saturation > C.kersten_threshold,
                       xp.clip(C.kersten_slope * xp.log10(xp.maximum(saturation, 1.0e-300)) + 1.0, 0.0, 1.0), 0.0)
    conductivity = dry + kersten * (saturated - dry)
    capacity = (1.0 - porosity) * C.soil_solid_capacity + theta * C.water_capacity
    return conductivity, capacity


def soil_column_layers(top_layer=None, growth=None, depth=None) -> np.ndarray:
    """Layer thicknesses: 1 cm, ×1.3, to 3 m; remainder merged into the last layer when thinner (st columnLayers)."""
    top = C.column_top_layer if top_layer is None else top_layer
    g = C.column_growth if growth is None else growth
    dep = C.column_depth if depth is None else depth
    if not (top > 0.0 and g >= 1.0 and dep > 0.0 and math.isfinite(top + g + dep)):
        top, g, dep = C.column_top_layer, C.column_growth, C.column_depth
    layers: list[float] = []
    total, thickness = 0.0, top
    while total + thickness < dep - 1.0e-9:
        layers.append(thickness)
        total += thickness
        thickness *= g
    remainder = dep - total
    if layers and remainder < layers[-1]:
        layers[-1] += remainder
    else:
        layers.append(remainder)
    return np.asarray(layers, dtype=np.float64)


@_quiet
def indoor_surface_flux(inner_surface_temperature, indoor_temperature=None, *, xp=None):
    """q = h_in·(T_in_surface − T_indoor), h_in = 7.69 (Robin boundary)."""
    xp = _pick((inner_surface_temperature,), xp)
    ti = C.indoor_temperature if indoor_temperature is None else indoor_temperature
    return C.indoor_convection * (_arr(xp, inner_surface_temperature) - _arr(xp, ti))


@_quiet
def charnock_roughness(ustar, viscosity, *, xp=None):
    """Charnock z0 = 0.011u*²/g + 0.11ν/u*."""
    xp = _pick((ustar, viscosity), xp)
    u0, n0 = _arr(xp, ustar), _arr(xp, viscosity)
    u = xp.where(xp.isfinite(u0), xp.maximum(u0, C.ustar_min), C.ustar_min)
    nu = xp.where(xp.isfinite(n0) & (n0 > 0.0), n0, _nu_fallback())
    return C.charnock_alpha * u * u / C.gravity + C.charnock_smooth * nu / u


def charnock_solve(wind, z_minus_d, inverse_obukhov_value, viscosity, iterations=None, *, xp=None):
    """Fixed-point u* and Charnock z0 (start z0 = 1e-4, 8 iterations). Returns (ustar, z0m)."""
    xp = _pick((wind, z_minus_d, inverse_obukhov_value, viscosity), xp)
    n = C.charnock_iterations if iterations is None else max(int(iterations), 1)
    z0 = xp.zeros_like(_arr(xp, wind) + _arr(xp, z_minus_d)) + C.charnock_start_z0
    ustar = friction_velocity(wind, z_minus_d, z0, inverse_obukhov_value, xp=xp)
    for _ in range(n):
        ustar = friction_velocity(wind, z_minus_d, z0, inverse_obukhov_value, xp=xp)
        z0 = charnock_roughness(ustar, viscosity, xp=xp)
    return ustar, z0
