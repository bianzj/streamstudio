"""Compatibility layer: the former ``diffinv.optics`` (leaf PROSPECT, BSM soil, soil TIR, optics tables).

The implementation moved to :mod:`streamjax.optics.tables`, :mod:`streamjax.optics.leaf` and :mod:`streamjax.optics.soil`;
this module only re-exports it under the old names (``fluspect`` = ``streamjax.optics.leaf.prospect``,
``soil_tir_reflectance`` = ``streamjax.optics.soil.tir``, ``_leaf`` = ``streamjax.optics.leaf._prospect_hs``). Numbers are
unchanged. The module constants are read from the fe engine settings; assigning ``PI_ENGINE`` here (as old scripts did)
still changes what :func:`make_tables` and :func:`calctav` use.
"""
from __future__ import annotations

import jax.numpy as jnp

from streamjax.core.settings import default_settings, load
from streamjax.optics import leaf as _leaf_module
from streamjax.optics import tables as _tables_module
from streamjax.optics.leaf import (  # noqa: F401
    FLUSPECT_NAMES, PIGMENT_FLOOR, PROSPECT_NAMES, _E1_CF_DEPTH, _E1_SERIES_TERMS, _e1_jvp, _e1_value, e1,
)
from streamjax.optics.leaf import _prospect_hs as _leaf  # noqa: F401
from streamjax.optics.leaf import prospect as fluspect
from streamjax.optics.leaf import prospect_batch as fluspect_batch
from streamjax.optics.leaf import prospect_bounds as fluspect_bounds
from streamjax.optics.soil import BSM_NAMES, bsm, bsm_batch, normalise_smc  # noqa: F401
from streamjax.optics.soil import tir as soil_tir_reflectance  # noqa: F401
from streamjax.optics.tables import N_WAVELENGTH, OpticsTables, load_optipar  # noqa: F401

_FE = default_settings("fe")
PI_ENGINE = _FE["const.pi_engine"]              # the engine uses this 7-digit value, not math.pi
SMC_PEAK = _FE["param.bsm.smc_peak"]            # SMCp in compo.cpp
WATER_FILM = _FE["param.bsm.water_film"]        # film in compo.cpp
SMC_DRY = _FE["param.soil_tir.dry_threshold"]   # kDryWaterContent
EMISSIVITY_GAIN = _FE["param.soil_tir.emissivity_gain"]
MAX_EMISSIVITY = _FE["param.soil_tir.emissivity_max"]

# Older names, same functions (the 5-parameter call is exactly the engine's leaf model).
prospect = fluspect
prospect_batch = fluspect_batch
prospect_bounds = fluspect_bounds


def _settings():
    """fe defaults, with ``const.pi_engine`` replaced if this module's ``PI_ENGINE`` was reassigned."""
    if PI_ENGINE == _FE["const.pi_engine"]:
        return _FE
    return load("fe", overrides={"const.pi_engine": float(PI_ENGINE)})


def calctav(alfa_deg: float, nr):
    """Old signature of :func:`streamjax.optics.leaf.calctav` (uses this module's ``PI_ENGINE``)."""
    return _leaf_module.calctav(alfa_deg, nr, settings=_settings())


def make_tables(optipar, dtype=jnp.float64) -> OpticsTables:
    """Old signature of :func:`streamjax.optics.tables.make_tables` (uses this module's ``PI_ENGINE``)."""
    return _tables_module.make_tables(optipar, dtype, settings=_settings())
