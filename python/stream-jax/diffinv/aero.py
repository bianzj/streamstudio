"""Compatibility layer: the former ``diffinv.aero`` (Monin-Obukhov functions, canopy resistances, ground free convection).

The implementation moved to :mod:`streamjax.aero.stability` (``psi_m``, ``psi_h``, ``phi_h``, ``inverse_obukhov``) and
:mod:`streamjax.aero.resistance` (``canopy`` = ``aerodynamics``, ``free_convection`` = ``ground_exchange``,
``free_conductance`` = ``ground_free_conductance``). Old names and signatures, numbers unchanged.
"""
from __future__ import annotations

from streamjax.aero.resistance import Aero  # noqa: F401
from streamjax.aero.resistance import canopy as aerodynamics  # noqa: F401
from streamjax.aero.resistance import free_conductance as ground_free_conductance  # noqa: F401
from streamjax.aero.resistance import free_conductance_extra_slope as ground_free_conductance_extra_slope  # noqa: F401
from streamjax.aero.resistance import free_convection as ground_exchange  # noqa: F401
from streamjax.aero.stability import inverse_obukhov, phi_h, psi_h, psi_m  # noqa: F401
from streamjax.core.settings import default_settings

KAPPA, CD = default_settings("fe")["const.von_karman"], default_settings("fe")["param.aero.cd"]
