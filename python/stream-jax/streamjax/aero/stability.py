"""Monin-Obukhov stability (``aero.stability.most``, ``aero.stability.inverse_obukhov``), JAX.

Entry functions: :func:`psi_m`, :func:`psi_h`, :func:`phi_h` (``aero.stability.most``) and :func:`inverse_obukhov`.

2026-12-08 公式统一（规范 §1.1、§1.2，docs/param-audit/formula-spec.md）：三个引擎（fe / ve / st）的 ψm、ψh、φh、
1/L 与粗糙子层 φ* 一律调用共用公式库 :mod:`streamjax.physics.unified_exchange`（与 C++ ``unified_exchange.h``、
GLSL ``unified_exchange.glsl`` 逐式相同）：Paulson (1970) 不稳定、−5ζ 稳定，ζ 先夹到 [−5, 1]。
原 st 的 “稳定侧 −5·z·min(1/L, 1/z_ref)、不稳定侧不限幅” 与 fe/ve 的 ``param.aero.zeta_min/max`` 已删除，
常数见 ``[common.param.unified]``（zeta_min / zeta_max / unstable_gamma / stable_beta）。

ve 的 legacy 中性 ψ 管线（|L| ≥ 500 视为中性）只在显式关掉 MOST 时用于旧工程兼容，见 :mod:`streamjax.aero.voxel`。

Neutral kink: the stability functions are piecewise and their slope jumps at ζ = 0 (ψh: −5 stable, −8 unstable).
Autodiff at exactly neutral returns the stable-side slope.
"""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from streamjax.core.settings import resolve
from streamjax.physics import unified_exchange as ue


def _zeta(zeta, s=None):
    """Unified ζ clip [−5, 1] (规范 §1.1)."""
    return jnp.clip(zeta, ue.C.zeta_min, ue.C.zeta_max)


def psi_m(zeta, *, variant="fe", settings=None):
    """Paulson (unstable) / linear (stable) momentum stability function, ζ clipped to [−5, 1]."""
    resolve(variant, settings, ("fe", "ve", "st"), "psi_m")
    return _psi_m_fe(zeta)


# 用共享 MOST 公式求动量积分修正。
def _psi_m_fe(zeta, s=None):
    return ue.psim(zeta, xp=jnp)


def psi_h(zeta, *, variant="fe", settings=None):
    """Heat stability function, ζ clipped to [−5, 1]."""
    resolve(variant, settings, ("fe", "ve", "st"), "psi_h")
    return _psi_h_fe(zeta)


# 用共享 MOST 公式求热量积分修正。
def _psi_h_fe(zeta, s=None):
    return ue.psih(zeta, xp=jnp)


def phi_h(zeta, *, variant="fe", settings=None):
    """Dimensionless heat gradient, ζ clipped to [−5, 1]."""
    resolve(variant, settings, ("fe", "ve", "st"), "phi_h")
    return _phi_h_fe(zeta)


# 返回局部热量梯度函数，区别于积分修正 ψh。
def _phi_h_fe(zeta, s=None):
    return ue.phih(zeta, xp=jnp)


class Most(NamedTuple):
    """STREAM dimensionless momentum, heat and roughness-sublayer corrections."""
    psi_m: jnp.ndarray
    psi_h: jnp.ndarray
    phstar: jnp.ndarray


class VoxelMost(NamedTuple):
    """VoxelEB dimensionless momentum and heat corrections and local heat gradient."""
    psi_m: jnp.ndarray
    psi_h: jnp.ndarray
    phi_h: jnp.ndarray


def most(height, inverse_l, reference_height, displacement=0.0, *,
         roughness_reference_height=None, variant="st", settings=None) -> Most | VoxelMost:
    """Profile corrections at ``height`` (m) for inverse Obukhov length (m⁻¹).

    VoxelEB evaluates ζ = (height − displacement)·(1/L). STREAM evaluates ψ at ζ = height·(1/L) and the
    Garratt φ* with sublayer top ``roughness_reference_height`` (规范 §1.2). ``reference_height`` is kept for the
    call signature; the unified ζ clip replaces the former stable bound min(1/L, 1/z_ref).
    """
    s = resolve(variant, settings, ("st", "ve"), "most")
    if variant == "ve":
        zeta = (jnp.asarray(height) - displacement) * inverse_l
        return VoxelMost(_psi_m_fe(zeta), _psi_h_fe(zeta), _phi_h_fe(zeta))
    if roughness_reference_height is None:
        roughness_reference_height = reference_height
    return _most_st(height, inverse_l, reference_height, roughness_reference_height, displacement, s)


def _most_st(height, inverse_l, reference_height, roughness_reference_height, displacement, s=None) -> Most:
    """ψm, ψh at ζ = height·(1/L) and φ*(height) (Garratt, sublayer top ``roughness_reference_height``)."""
    zeta = ue.zeta(height, inverse_l, xp=jnp)
    phstar = ue.phstar(height, roughness_reference_height, displacement, inverse_l, xp=jnp)
    return Most(ue.psim(zeta, xp=jnp), ue.psih(zeta, xp=jnp), phstar)


def inverse_obukhov(sensible_heat, rho, temperature, aero, *, variant="fe", settings=None):
    """Inverse Obukhov length target (m⁻¹), 1/L = −κgH/(ρ cp T u*³) with ζ clipped to [−5, 1] at the aero's
    effective height (``ue.inverse_obukhov``; the same for fe, ve and st).

    FacetEB expects column-mean sensible heat, VoxelEB the domain mean and STREAM the scene mean.
    """
    resolve(variant, settings, ("fe", "st", "ve"), "inverse_obukhov")
    return ue.inverse_obukhov(sensible_heat, rho, temperature, aero.friction_velocity, aero.effective_height, xp=jnp)
