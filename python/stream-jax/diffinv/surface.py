"""Compatibility layer: the former ``diffinv.surface`` (soil method 1, open-water evaporation, photovoltaic).

The implementation moved to :mod:`streamjax.storage.soil` (``inertia``, ``inertia_series``, ``memory_modes``,
``storage_coefficient``), :mod:`streamjax.storage.history` (``roll_soil_history``), :mod:`streamjax.flux.water_evap`
(``water_evap`` = ``water_latent``) and :mod:`streamjax.flux.photovoltaic`. Old names, numbers unchanged.
"""
from __future__ import annotations

from streamjax.core.settings import default_settings
from streamjax.flux.photovoltaic import photovoltaic  # noqa: F401
from streamjax.flux.water_evap import water_evap as water_latent  # noqa: F401
from streamjax.storage.history import roll_soil_history  # noqa: F401
from streamjax.storage.soil import MemoryModes, _step_weights  # noqa: F401
from streamjax.storage.soil import inertia as soil_inertia_flux  # noqa: F401
from streamjax.storage.soil import inertia_series as soil_inertia_series  # noqa: F401
from streamjax.storage.soil import memory_modes as soil_memory_modes  # noqa: F401
from streamjax.storage.soil import storage_coefficient as soil_storage_coefficient  # noqa: F401

from . import leaf as L  # noqa: F401

_FE = default_settings("fe")
K_PI = _FE["const.pi_float32"]                 # facetrtcore.cpp:183, a float
SOIL_HISTORY = _FE["param.soil.history_nodes"]  # kSoilHistory
SOIL_MODES = _FE["param.soil.memory_modes"]     # kSoilMemoryModes
_STEP_WEIGHTS = _step_weights(SOIL_HISTORY)
