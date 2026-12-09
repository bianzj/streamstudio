"""Compatibility layer: the former ``diffinv.leaf`` (leaf physiology, vapour pressure, latent heat).

The implementation moved to :mod:`streamjax.leaf.photosynthesis` (``collatz``, ``farquhar``, ``LeafParams``),
:mod:`streamjax.leaf.depth_decline`, :mod:`streamjax.flux.vapor` (``saturation``) and :mod:`streamjax.flux.latent`
(``latent``). Old names and signatures, numbers follow the engine; ``farquhar(..., resistance_model="facet" | "voxeleb")`` maps to
``variant="fe" | "ve"``. Since the 2026-11-28 engine unification ``collatz_resistance`` and ``farquhar`` take a required
``air_density`` argument after ``co2``.
"""
from __future__ import annotations

from jax import lax

from streamjax.flux.latent import latent as latent_heat_flux  # noqa: F401
from streamjax.flux.latent import latent_slope_engine as latent_heat_flux_derivative_engine  # noqa: F401
from streamjax.flux.vapor import saturation as sat_vapor_pressure  # noqa: F401
from streamjax.flux.vapor import saturation_slope_engine as sat_vapor_pressure_slope_engine  # noqa: F401
from streamjax.leaf import photosynthesis as _photosynthesis
from streamjax.leaf.photosynthesis import CLOSED, LeafParams, _F, _Collatz, _quadratic_root, ball_berry  # noqa: F401
# 2026-12-08 公式统一（规范 §1.13）：_bisect_ci 已删除，Ci 由统一自洽 Ball–Berry（ball_berry）求解
from streamjax.leaf.photosynthesis import collatz as collatz_resistance  # noqa: F401

sg = lax.stop_gradient
RESISTANCE_MODELS = {"facet": "fe", "voxeleb": "ve"}


def farquhar(leaf: LeafParams, temperature, par, relative_humidity, pressure, rel_depth, co2, air_density, resistance_model="facet"):
    """Old signature of :func:`streamjax.leaf.photosynthesis.farquhar`: ``resistance_model`` "facet" -> ``variant="fe"``,
    "voxeleb" -> ``variant="ve"``. ``air_density`` (kg m-3, node moist air) is required since the 2026-11-28 engine
    unification: both engines convert the molar conductance with rho/M_air (the former R T / p and 1.2047/28.96 are gone)."""
    if resistance_model not in RESISTANCE_MODELS:
        raise ValueError(resistance_model)
    return _photosynthesis.farquhar(leaf, temperature, par, relative_humidity, pressure, rel_depth, co2, air_density,
                                    variant=RESISTANCE_MODELS[resistance_model])
