"""Compatibility layer: the former ``diffinv.leafbalance`` (leaf energy balance, temperature root, ln rs bisection).

The implementation moved to :mod:`streamjax.solve.node_balance` (``leaf`` = ``leaf_energy_balance``, ``LeafEnv``,
``LeafSolution``, ``thermal_residual``, ``physiology``), :mod:`streamjax.solve.leaf_root` (``leaf_root`` =
``temperature_root``) and :mod:`streamjax.solve.stomatal_bisect` (``stomatal_bisect`` = ``coupled_leaf``). Old names and
signatures, numbers unchanged.
"""
from __future__ import annotations

from jax import lax

from streamjax.core.settings import default_settings
from streamjax.solve import node_balance as _node_balance
from streamjax.solve.leaf_root import leaf_root as temperature_root  # noqa: F401
from streamjax.solve.node_balance import LeafEnv, LeafSolution, physiology, thermal_residual  # noqa: F401
from streamjax.solve.node_balance import leaf as leaf_energy_balance  # noqa: F401
from streamjax.solve.stomatal_bisect import stomatal_bisect as coupled_leaf  # noqa: F401

from . import leaf as L  # noqa: F401

STEFAN_BOLTZMANN = default_settings("fe")["const.stefan_boltzmann"]
sg = lax.stop_gradient


def _vapor_at_leaf_surface(env, t, r):
    """Use the FacetEB settings for the former leaf-surface vapour helper."""
    return _node_balance._vapor_at_leaf_surface(env, t, r, default_settings("fe"))
