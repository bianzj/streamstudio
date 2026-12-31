"""Net radiation (``radiation.net``), JAX.

Entry functions (``radiation.net@fe``; sources ``H:shader/faceteb/energy.comp:111-118``, ``:97-99``, ``H:src/facetrt/facetrtcore.cpp:7622-7640``):

* :func:`net`            Rn of one side (W m-2): ``sw_abs + eps lw_in - eps sigma clamp(T, 1, 1000)^4``, with
  ``eps = optics.longwave.emissivity``.
* :func:`object_net`     an object balances both sides together (``Rn_0 + Rn_1``), except a wall slab (outdoor side only); non-leaf
  objects are scaled by ``P[24]`` (``energy.comp:123,127,133``).
* :func:`emission_faces` faces entering the radiative Newton response: ``P[28] > 1.5`` (wall slab) 4, other objects 8, ground sides 4.
* :func:`slope`          the engine's Newton response of the radiation term, ``faces eps sigma T^3`` (T not clamped, as in the shader).

STREAM (``energy.cpp:473-507``) supplies absorbed longwave and broadband emissivity directly. The canopy adapter applies
LAI to absorbed fluxes and 2*LAI to the single-sided emission, yielding leaf fluxes per ground area.
"""
from __future__ import annotations

import jax.numpy as jnp

from streamjax.core.settings import resolve
from streamjax.optics.longwave import _bounded_emissivity


def net(sw_abs, lw_in, temperature, rho_tir=None, tau_tir=None, *, emissivity=None, lai=None, is_leaf=False,
        variant="fe", settings=None):
    """Net radiation in W m-2 using the selected engine's area convention.

    FacetEB takes incident longwave and material reflectance/transmittance for one side.
    STREAM takes absorbed longwave and emissivity. Pass LAI for a STREAM leaf component,
    providing absorbed fluxes per leaf area. The leaf result is per ground
    area and includes thermal emission from both faces. Omit LAI for soil.
    VoxelEB takes absorbed longwave and emits from two faces when is_leaf=True.
    """
    s = resolve(variant, settings, ("fe", "ve", "st"), "net")
    if variant == "fe":
        if rho_tir is None or tau_tir is None or emissivity is not None or lai is not None:
            raise TypeError("FacetEB net requires rho_tir and tau_tir")
        return _net_fe(sw_abs, lw_in, temperature, rho_tir, tau_tir, s)
    if variant == "ve":
        if emissivity is None:
            if rho_tir is None or tau_tir is None:
                raise TypeError("VoxelEB net needs emissivity or the material's rho_tir and tau_tir")
            emissivity = _bounded_emissivity(rho_tir, tau_tir, s)
        return _net_ve(sw_abs, lw_in, temperature, emissivity, is_leaf, s)
    if emissivity is None or rho_tir is not None or tau_tir is not None:
        raise TypeError("STREAM net requires absorbed longwave and emissivity")
    return _net_st(sw_abs, lw_in, temperature, emissivity, lai, s)


# 在吸收短波和有效入射长波中扣除面元热发射。
def _net_fe(sw_abs, lw_in, temperature, rho_tir, tau_tir, s):
    e = _bounded_emissivity(rho_tir, tau_tir, s)
    t = jnp.clip(temperature, s["limit.emission_temperature_min"], s["limit.emission_temperature_max"])
    return sw_abs + e * lw_in - e * s["const.stefan_boltzmann"] * t ** 4


# 按发射面数从体元吸收量中扣除热发射。
def _net_ve(sw_abs, lw_abs, temperature, emissivity, is_leaf, s):
    e = jnp.clip(emissivity, s["limit.emissivity_min"], s["limit.emissivity_max"])
    faces = jnp.where(is_leaf, 2.0, 1.0)
    return sw_abs + lw_abs - faces * e * _blackbody_exitance_ve(temperature, s)


# 以体元所用辐射系数计算黑体出射度。
def _blackbody_exitance_ve(temperature, s):
    # 2026-12-08 参数统一：VoxelEB 着色器 Stefen_Boltzmann 的 5.6704e-8 统一为 5.670374419e-8（CODATA 2018，与 SIGMASB 同值），
    # 这里相应去掉原先复刻 5.6704 的缩放 (5.6704 / 5.670374419)，直接用 const.stefan_boltzmann。
    emission_sigma = s["const.stefan_boltzmann"]
    return emission_sigma * temperature ** 4

def canopy_ground_fluxes(absorbed, emitted_one_side, lai):
    """Convert one leaf component's absorbed flux and single-face emission to ground area."""
    active_lai = jnp.maximum(lai, 0.0)
    active = active_lai > 0.0
    return active_lai * jnp.where(active, absorbed, 0.0), 2.0 * active_lai * jnp.where(active, emitted_one_side, 0.0)


# 按像元口径从入射总量扣除出射总量。
def _net_st(sw_abs, lw_abs, temperature, emissivity, lai, s):
    if lai is not None:
        temperature = jnp.where(jnp.asarray(lai) > 0.0, temperature, 0.0)
        emissivity = jnp.where(jnp.asarray(lai) > 0.0, emissivity, 0.0)
    incoming = sw_abs + lw_abs
    outgoing = emissivity * s["const.stefan_boltzmann"] * temperature ** 4
    if lai is not None:
        incoming, outgoing = canopy_ground_fluxes(incoming, outgoing, lai)
    return incoming - outgoing


def object_net(net_side0, net_side1, wall=False, outer_side=0, factor=1.0, *, variant="fe", settings=None):
    """Net radiation for one FacetEB object energy balance in W m⁻².

    Thin shells, leaves, water and photovoltaic facets sum both side fluxes.
    A wall slab uses the outdoor side selected by outer_side (0 or 1).
    The caller supplies the object's area factor, with 1 for leaves.
    """
    resolve(variant, settings, ("fe",), "object_net")
    return _object_net_fe(net_side0, net_side1, wall, outer_side, factor)


# 将净辐射按物体适用的面积因子换算。
def _object_net_fe(net_side0, net_side1, wall, outer_side, factor):
    rn = jnp.where(wall, jnp.where(outer_side == 1, net_side1, net_side0), net_side0 + net_side1)
    return rn * factor


def emission_faces(is_object, wall_slab=False, *, variant="fe", settings=None):
    """Shader's ``faces`` multiplier in the Newton response: 4 per participating side by default."""
    s = resolve(variant, settings, ("fe",), "emission_faces")
    return _emission_faces_fe(is_object, wall_slab, s)


# 根据是否计入背面选择单面或双面发射项。
def _emission_faces_fe(is_object, wall_slab, s):
    single = s["param.radiation.newton_single_face_factor"]
    double = s["param.radiation.newton_two_face_factor"]
    use_both = jnp.logical_and(is_object, jnp.logical_not(wall_slab))
    return jnp.where(use_both, double, single)


def slope(temperature, rho_tir, tau_tir, faces, *, variant="fe", settings=None):
    """The radiative part of the engine's Newton response: ``faces eps sigma T^3``."""
    s = resolve(variant, settings, ("fe",), "slope")
    return _slope_fe(temperature, rho_tir, tau_tir, faces, s)


# 组合面数、发射率和温度三次项供辐射响应计算。
def _slope_fe(temperature, rho_tir, tau_tir, faces, s):
    return faces * _bounded_emissivity(rho_tir, tau_tir, s) * s["const.stefan_boltzmann"] * temperature ** 3
