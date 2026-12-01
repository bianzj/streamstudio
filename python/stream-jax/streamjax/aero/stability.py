"""Monin-Obukhov stability (``aero.stability.most``, ``aero.stability.inverse_obukhov``), JAX.

Entry functions: :func:`psi_m`, :func:`psi_h`, :func:`phi_h` (``aero.stability.most@fe``, ``H:src/facetrt/energyphysics.h:299-310``)
and :func:`inverse_obukhov` (``H:src/facetrt/energyphysics.h:449-453``, ``S:physics/energy.cpp:738,750-753``).

STREAM uses most(height, inverse_l, reference_height) for its momentum, heat and sublayer corrections.

Neutral kink: the FacetEB stability functions are piecewise (linear for stable, Paulson for unstable) and their slope jumps at
zeta = 0: psi_h has slope -5 on the stable side and -8 on the unstable side. Autodiff at exactly neutral returns the
stable-side (right-hand) slope. Settings: ``param.aero.zeta_min`` / ``zeta_max`` (the ζ clamp [-5, 1]),
``const.von_karman``, ``const.gravity``, ``const.cp_air``. The Businger-Dyer / Paulson coefficients (16, 5, π/2) are the
formula of the fe variant and stay literal.
"""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from streamjax.core.settings import resolve


def _zeta(zeta, s):
    """Apply the configured bounds to the dimensionless stability coordinate."""
    return jnp.clip(zeta, s["param.aero.zeta_min"], s["param.aero.zeta_max"])


def psi_m(zeta, *, variant="fe", settings=None):
    """Paulson (unstable) / linear (stable) momentum stability function, zeta clamped to [zeta_min, zeta_max]."""
    return _psi_m_fe(zeta, resolve(variant, settings, ("fe", "ve"), "psi_m"))


def _psi_m_fe(zeta, s):
    z = _zeta(zeta, s)
    zu = jnp.where(z < 0.0, z, -1.0)                       # safe value in the stable branch
    x = jnp.power(1.0 - 16.0 * zu, 0.25)
    unstable = 2.0 * jnp.log((1.0 + x) / 2.0) + jnp.log((1.0 + x * x) / 2.0) - 2.0 * jnp.arctan(x) + 1.5707963267948966
    return jnp.where(z >= 0.0, -5.0 * z, unstable)


def psi_h(zeta, *, variant="fe", settings=None):
    """Heat stability function, zeta clamped to [zeta_min, zeta_max]."""
    return _psi_h_fe(zeta, resolve(variant, settings, ("fe", "ve"), "psi_h"))


def _psi_h_fe(zeta, s):
    z = _zeta(zeta, s)
    zu = jnp.where(z < 0.0, z, -1.0)
    return jnp.where(z >= 0.0, -5.0 * z, 2.0 * jnp.log((1.0 + jnp.sqrt(1.0 - 16.0 * zu)) / 2.0))


def phi_h(zeta, *, variant="fe", settings=None):
    """Dimensionless heat gradient, zeta clamped to [zeta_min, zeta_max]."""
    return _phi_h_fe(zeta, resolve(variant, settings, ("fe", "ve"), "phi_h"))


def _phi_h_fe(zeta, s):
    z = _zeta(zeta, s)
    zu = jnp.where(z < 0.0, z, -1.0)
    return jnp.where(z >= 0.0, 1.0 + 5.0 * z, 1.0 / jnp.sqrt(1.0 - 16.0 * zu))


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
    """STREAM profile corrections or VoxelEB momentum, heat and local gradient.

    Heights are in m and inverse length is in m⁻¹. VoxelEB uses
    ``(height - displacement) * inverse_l`` for all three terms.
    STREAM bounds stable inverse length using the profile reference height and
    accepts a separate roughness reference height for the unstable sublayer.
    """
    s = resolve(variant, settings, ("st", "ve"), "most")
    if variant == "ve":
        zeta = (jnp.asarray(height) - displacement) * inverse_l
        return VoxelMost(_psi_m_fe(zeta, s), _psi_h_fe(zeta, s), _phi_h_fe(zeta, s))
    if roughness_reference_height is None:
        roughness_reference_height = reference_height
    return _most_st(height, inverse_l, reference_height, roughness_reference_height, displacement, s)


def _stable_inverse_st(inverse_l, reference_height, s):
    """Bound stable inverse length using the STREAM reference height."""
    reference = jnp.maximum(reference_height, s["limit.profile_reference_height_min"])
    return jnp.minimum(inverse_l, 1.0 / reference)


def _most_st(height, inverse_l, reference_height, roughness_reference_height, displacement, s) -> Most:
    """Compute the STREAM profile and sublayer corrections on the active branch."""
    unstable = inverse_l < 0.0
    unstable_inverse = jnp.where(unstable, inverse_l, 0.0)
    inner = 1.0 - s["param.aero.unstable_coeff"] * height * unstable_inverse
    x = jnp.maximum(inner, s["param.aero.unstable_inner_floor"]) ** 0.25
    x2 = x * x
    log_heat = jnp.log((1.0 + x2) / 2.0)
    psi_m = 2.0 * jnp.log((1.0 + x) / 2.0) + log_heat - 2.0 * jnp.arctan(x) + jnp.pi / 2.0
    psi_h = 2.0 * log_heat
    sublayer_height = jnp.maximum(roughness_reference_height - displacement, s["limit.roughness_sublayer_height_min"])
    phstar = (height - displacement) / sublayer_height * ((x2 - 1.0) / (x2 + 1.0))
    stable = -s["param.aero.stable_coeff"] * jnp.maximum(height, 0.0) * _stable_inverse_st(inverse_l, reference_height, s)
    return Most(jnp.where(unstable, psi_m, stable), jnp.where(unstable, psi_h, stable),
                jnp.where(unstable, phstar, stable))


def inverse_obukhov(sensible_heat, rho, temperature, aero, *, variant="fe", settings=None):
    """Compute the inverse Obukhov length target in m-1.

    FacetEB and VoxelEB use friction velocity and effective height to bound
    the dimensionless stability coordinate. FacetEB expects column-mean
    sensible heat. STREAM expects scene-mean sensible heat and bounds inverse
    length in the later solver update.
    """
    s = resolve(variant, settings, ("fe", "st", "ve"), "inverse_obukhov")
    if variant == "fe":
        return _inverse_obukhov_fe(sensible_heat, rho, temperature, aero, s)
    if variant == "ve":
        speed = jnp.maximum(aero.friction_velocity, s["limit.friction_velocity_min"])
        height = jnp.maximum(aero.effective_height, s["limit.stability_height_min"])
        raw = (-s["const.von_karman"] * s["const.gravity"] * sensible_heat
               / (rho * s["const.cp_air"] * temperature * speed ** 3))
        return _zeta(raw * height, s) / height
    return _inverse_obukhov_st(sensible_heat, rho, temperature, aero.friction_velocity, s)


def _inverse_obukhov_fe(sensible_heat, rho, temperature, aero, s):
    """Clamp FacetEB stability at the displaced reference height."""
    kappa, g, cp = s["const.von_karman"], s["const.gravity"], s["const.cp_air"]
    raw = -kappa * g * sensible_heat / (rho * cp * temperature * aero.friction_velocity ** 3)
    return _zeta(raw * aero.effective_height, s) / aero.effective_height


def _inverse_obukhov_st(sensible_heat, rho, temperature, friction_velocity, s):
    """Form the STREAM target after flooring friction velocity."""
    ustar = jnp.maximum(friction_velocity, s["limit.obukhov_friction_velocity_min"])
    buoyancy = -s["const.von_karman"] * s["const.gravity"] / (rho * s["const.cp_air"] * temperature)
    return buoyancy * sensible_heat / ustar ** 3
