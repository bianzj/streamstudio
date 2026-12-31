"""Sensible heat flux (``flux.sensible``), JAX.

Entry functions (``flux.sensible@fe``; sources ``H:shader/faceteb/energy.comp:136-149``, ``H:src/facetrt/facetrtcore.cpp:7679-7689``):

* :func:`leaf_conductance`  leaf sensible conductance (W m-2 K-1) = rho cp scale / ra  (``ra`` = ``aero.resistance.canopy().leaf_resistance``).
* :func:`sensible`          H = G (T - Tref) (W m-2, positive away from the surface) and its slope dH/dT = G, which is what the engine's
  Newton step uses (``facetSensibleConductance``).

Non-leaf conductances are other modules: ground ``aero.resistance.free_convection``, objects ``aero.resistance.forced_object``,
water contact and city surfaces are inputs. Settings: ``const.cp_air``. STREAM uses the same flux with its own resistance floor. The leaf equation in
``solve.node_balance`` applies the same product inside its residual (it needs the conductance as an input of the Newton slope).
"""
from __future__ import annotations

import jax.numpy as jnp

from streamjax.core.settings import resolve


def leaf_conductance(air_density, leaf_resistance, scale=1.0, *, variant="fe", settings=None):
    """Convert air density and leaf resistance to conductance in W m⁻² K⁻¹.

    Density is in kg m⁻³ and resistance in s m⁻¹. STREAM and VoxelEB apply
    their own resistance floors.
    """
    s = resolve(variant, settings, ("fe", "ve", "st"), "leaf_conductance")
    if variant == "st":
        leaf_resistance = jnp.maximum(leaf_resistance, s["limit.ra_min"])
    elif variant == "ve":
        leaf_resistance = jnp.maximum(leaf_resistance, s["param.aero.raa_min"])
    return air_density * s["const.cp_air"] * scale / leaf_resistance


def sensible(temperature, reference, conductance, *, variant="fe", settings=None):
    """Return sensible heat in W m⁻² and its slope in W m⁻² K⁻¹.

    The flux is positive when the surface is warmer than its reference.
    """
    resolve(variant, settings, ("fe", "ve", "st"), "sensible")
    return _sensible_fe(temperature, reference, conductance)


# 用温差和热导算显热，同时返回牛顿更新所需的斜率。
def _sensible_fe(temperature, reference, conductance):
    return conductance * (temperature - reference), conductance
