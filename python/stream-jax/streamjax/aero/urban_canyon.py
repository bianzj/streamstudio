"""Shared FacetEB / VoxelEB street-canyon exchange (``models/engine/shared/physics/urban_aerodynamics.h``).

2026-12-08 公式统一（规范 §1.3、§1.4、§1.6、§1.7；docs/param-audit/formula-spec.md），全部调用
:mod:`streamjax.physics.unified_exchange`：

* 城市形态：Macdonald et al. (1998) 交错阵列 d、z0（λp = ``Canyon.plan_area_index``，缺省 0.3；λf =
  ``frontal_area_index``，缺省 λp；z0 ≤ 5 m）。原 Masson d = 2h/3、z0 = min(h/10, 5) 与屋面 z0 = 0.15 已删除。
* 风：屋顶风按对数廓线到屋顶高度（``ue.roof_wind``）；街谷风 U_can = (2/π)·e^(−h/4W)·U_top（``ue.masson_canyon_wind``）。
* 墙：DOE-2（R_f 1.52，exposure Average，V = U_can（由 U_eff 求），立面 cosΣ = 0）；屋面：DOE-2（cosΣ = 1，V = 屋顶风）。
  原 TEB/Rowley 11.8 + 4.2·|U| 已删除。
* 路面：对数律 bulkResistance + Kanda (2007) kB⁻¹（TEB 2002 做法；路面 z0 = 0.05 m，参考高度为街谷半高，风为 U_can）。
* w*：统一 Deardorff w*（zi = 1000 m，场景平均 H），原 Masson 局地 w* = (g/T·Q0·h)^⅓ 已删除。
* 2026-12-08 公式统一收尾：FacetEB 街谷（:mod:`streamjax.solve.facet_canyon`）与引擎 macdonaldExchange 相同，把 w*
  先并入参考风（``wind`` = U_eff、``gust_speed`` = 0），墙/屋面按各面元 DOE-2（V = ``canyon_wind`` / ``roof_wind``）；
  街谷顶 outlet 改为 ρcp/bulkResistance(z − d, z0, kB⁻¹ = 0)（含 ψ，中性时与原 κu*/ln 相同）。``gust_speed`` 也按
  这种方式并入参考风（原 hypot(U_can, w*) 的第二种做法已删除）。
"""
from __future__ import annotations

import math
from typing import NamedTuple

import jax.numpy as jnp

from streamjax.core.settings import default_settings, resolve
from streamjax.physics import unified_exchange as ue

X = jnp
ROAD_ROUGHNESS = 0.05       # TEB (Masson 2000) road z0, m
PLAN_AREA_DEFAULT = 0.3     # 规范 §1.6：没有 λp 时的回退


class Canyon(NamedTuple):
    """Mean building height and street width (m), plan-area index λp and frontal-area index λf (None = default)."""
    building_height: jnp.ndarray
    street_width: jnp.ndarray
    plan_area_index: jnp.ndarray | None = None
    frontal_area_index: jnp.ndarray | None = None


class Exchange(NamedTuple):
    """Roof, wall, outlet and road conductances (W m-2 K-1), with Ucan, u* and the roof-height wind (m s-1).

    ``roof`` / ``surface`` are DOE-2 values at the given ΔT (diagnostic; FacetEB evaluates DOE-2 per facet with
    V = ``roof_wind`` / ``canyon_wind``)."""
    roof: jnp.ndarray
    surface: jnp.ndarray
    outlet: jnp.ndarray
    canyon_wind: jnp.ndarray
    friction_velocity: jnp.ndarray
    road: jnp.ndarray = 0.0
    roof_wind: jnp.ndarray = 0.0


def canyon_geometry(building_height, street_width, plan_area_index=None, frontal_area_index=None) -> Canyon:
    """Validate one static geometry on the host before calling the JAX kernels."""
    if not (math.isfinite(building_height) and math.isfinite(street_width) and building_height > 0 and street_width > 0):
        raise ValueError("urban aerodynamics needs positive, finite building height and street width")
    return Canyon(building_height, street_width, plan_area_index, frontal_area_index)


# 解析街谷共用变体；未指定设置时沿用面元默认值。
def _settings(variant, settings, name):
    return resolve(variant, default_settings("fe") if settings is None else settings, ("hs",), name)


def urban_canyon(canyon: Canyon, reference_height, wind, rho_cp, *, gust_speed=0.0, inverse_l=0.0, wall_delta_t=0.0,
                 roof_delta_t=0.0, viscosity=None, variant="hs", settings=None) -> Exchange:
    """Canyon exchange for fixed geometry, reference wind (m s⁻¹, at ``reference_height`` above the ground datum) and
    moist-air volumetric heat capacity. ``gust_speed`` is the Deardorff w* of the scene-mean H. Invalid geometry or
    a reference height not above the roofs gives NaNs in a traced array kernel. ``viscosity`` (m² s⁻¹) is ν(T, p) of
    the road kB⁻¹ (None: 288.15 K, 101325 Pa).

    FacetEB (facetrtcore.cpp macdonaldExchange) passes the effective wind U_eff = hypot(max(U, 0.05), w*) as ``wind``
    with ``gust_speed = 0``: the roof wind, U_can, outlet and road then all carry w*.
    """
    s = _settings(variant, settings, "urban_canyon")
    return _urban_canyon_hs(canyon, reference_height, wind, rho_cp, gust_speed, inverse_l, wall_delta_t, roof_delta_t, s,
                            viscosity)


def morphology(canyon: Canyon, method="macdonald"):
    """Displacement and roughness (m) of the canyon array by urbanRoughnessMethod (2026-12-09 方法选项（决定 #3）：
    macdonald = Macdonald (1998) λp/λf, recommended; ruleOfThumb = Grimmond & Oke (1999) d = 0.7h, z0 = 0.1h)."""
    h = jnp.asarray(canyon.building_height)
    lp = PLAN_AREA_DEFAULT if canyon.plan_area_index is None else canyon.plan_area_index
    lf = -1.0 if canyon.frontal_area_index is None else canyon.frontal_area_index
    return ue.urban_displacement_roughness(method, h, lp, lf, xp=X)


# 组装屋面、路面和墙面交换量；无效几何对应的结果标为 NaN。
def _urban_canyon_hs(canyon, reference_height, wind, rho_cp, gust_speed, inverse_l, wall_delta_t, roof_delta_t, s,
                     viscosity=None):
    h, width = canyon.building_height, canyon.street_width
    valid = jnp.isfinite(h) & jnp.isfinite(width) & (h > 0) & (width > 0) & (reference_height > h)
    h = jnp.where(valid, h, 1.0)
    width = jnp.where(valid, width, 1.0)
    zref = jnp.where(valid, reference_height, 2.0)
    d, z0 = morphology(canyon._replace(building_height=h), s["method.urbanRoughnessMethod"])
    # w* 先并入参考风（U_eff = hypot(max(U, 0.05), w*)），屋顶风、U_can、outlet、路面都由 U_eff 求（macdonaldExchange 同）
    speed = ue.effective_wind(wind, gust_speed, xp=X)
    u_star = ue.friction_velocity(speed, zref - d, z0, inverse_l, xp=X)
    u_roof = ue.roof_wind(speed, zref, h, d, z0, inverse_l, xp=X)
    u_can = ue.masson_canyon_wind(speed, zref, h, width, d, z0, inverse_l, xp=X)
    # 街谷顶交换：动量型整体阻抗（kB⁻¹ = 0，含 ψ），同 urban_aerodynamics.h macdonaldExchange
    outlet = rho_cp / ue.bulk_resistance(zref - d, z0, 0.0, speed, inverse_l, xp=X)
    roof = ue.doe2_convection(roof_delta_t, 1.0, u_roof, xp=X)
    neutral = Exchange(roof, 0.0, outlet, u_can, u_star, 0.0, u_roof)
    wall, road = _surface_coefficients(neutral, rho_cp, h, wall_delta_t, viscosity)
    return Exchange(*(jnp.where(valid, x, jnp.nan) for x in (roof, wall, outlet, u_can, u_star, road, u_roof)))


def _surface_coefficients(exchange, rho_cp, building_height, wall_delta_t=0.0, viscosity=None):
    """Wall DOE-2 (V = U_can, facade cosΣ = 0) and road (log law + Kanda kB⁻¹, wind U_can) conductances, W m⁻² K⁻¹.
    U_can already carries w* through the reference U_eff."""
    u_eff = jnp.maximum(exchange.canyon_wind, ue.C.min_wind)
    wall = ue.doe2_convection(wall_delta_t, 0.0, u_eff, xp=X)
    z = jnp.maximum(0.5 * building_height, ue.C.bulk_height_min)
    nu = ue.air_kinematic_viscosity(288.15, 101325.0, xp=X) if viscosity is None else viscosity
    ustar = ue.friction_velocity(u_eff, z, ROAD_ROUGHNESS, 0.0, xp=X)
    kb = ue.kb_kanda2007(ROAD_ROUGHNESS, ustar, nu, xp=X)
    road = rho_cp / ue.bulk_resistance(z, ROAD_ROUGHNESS, kb, u_eff, 0.0, xp=X)
    return wall, road


def convective_velocity(sensible_heat, air_density, air_temperature, *, variant="hs", settings=None):
    """Deardorff w* (m s⁻¹) of the scene-mean sensible heat (W m⁻²), ``ue.convective_velocity`` (规范 §1.3)."""
    _settings(variant, settings, "convective_velocity")
    return ue.convective_velocity(sensible_heat, air_density, air_temperature, xp=X)


def surface_coefficient(exchange: Exchange, convective_velocity_value=None, *, rho_cp=None, building_height=None,
                        wall_delta_t=0.0, variant="hs", settings=None):
    """(wall, road) sensible exchange coefficients (W m⁻² K⁻¹) of an :func:`urban_canyon` exchange.

    2026-12-08 公式统一收尾：w* 只通过 :func:`urban_canyon` 的参考有效风进入（引擎 macdonaldExchange）；原
    hypot(U_can, w*) 的第二种做法已删除，``convective_velocity_value`` 只为兼容保留、不再生效。"""
    _settings(variant, settings, "surface_coefficient")
    rho_cp = 1.2 * 1004.0 if rho_cp is None else rho_cp
    h = 10.0 if building_height is None else building_height
    return _surface_coefficients(exchange, rho_cp, h, wall_delta_t)


def canyon_air_temperature(exchange: Exchange, air, road_area, wall_area, road_area_temperature, wall_area_temperature,
                           *, variant="hs", settings=None):
    """Close the canyon air's sensible balance: outlet·A_road·T_air(ref) + h_road·ΣA_road T + h_wall·ΣA_wall T."""
    _settings(variant, settings, "canyon_air_temperature")
    outlet = road_area * exchange.outlet
    total = outlet + road_area * exchange.road + wall_area * exchange.surface
    positive = total > 0.0
    mixed = (outlet * air + exchange.road * road_area_temperature + exchange.surface * wall_area_temperature
             ) / jnp.where(positive, total, 1.0)
    return jnp.where(positive, mixed, air)
