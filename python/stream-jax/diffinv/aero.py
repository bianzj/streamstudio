"""Compatibility layer: the former ``diffinv.aero`` (Monin-Obukhov functions, canopy resistances).

The implementation moved to :mod:`streamjax.aero.stability` (``psi_m``, ``psi_h``, ``phi_h``, ``inverse_obukhov``) and
:mod:`streamjax.aero.resistance` (``canopy`` = ``aerodynamics``).

2026-12-08 公式统一（规范 §1.3）：Kondo–Ishida 地面自由对流（``ground_exchange`` / ``ground_free_conductance`` /
``ground_free_conductance_extra_slope``）已删除；对流增强由 ``canopy(..., gust_speed=w*)`` 的 U_eff = hypot(U, w*) 计入。
"""
from __future__ import annotations

from streamjax.aero.resistance import Aero  # noqa: F401
from streamjax.aero.resistance import canopy as aerodynamics  # noqa: F401
from streamjax.aero.resistance import gust as convective_velocity  # noqa: F401
from streamjax.aero.stability import inverse_obukhov, phi_h, psi_h, psi_m  # noqa: F401
from streamjax.core.settings import default_settings

KAPPA, CD = default_settings("fe")["const.von_karman"], default_settings("fe")["param.aero.cd"]
