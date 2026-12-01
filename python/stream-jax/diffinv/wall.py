"""Compatibility layer: the former ``diffinv.wall`` (wall / roof column, sunlit-shaded state transfer).

The implementation moved to :mod:`streamjax.storage.wall` (``wall`` = ``wall_response``, ``make_slab``, ``WallSlab``) and
:mod:`streamjax.storage.sunlit_transfer` (``sunlit_transfer`` = ``sunlit_state_transfer``, ``apply`` =
``apply_sunlit_state_transfer``, ``sunlit_mean``). Old names, numbers unchanged.
"""
from __future__ import annotations

from streamjax.core.settings import default_settings
from streamjax.storage.sunlit_transfer import SunlitTransfer, sunlit_mean  # noqa: F401
from streamjax.storage.sunlit_transfer import apply as apply_sunlit_state_transfer  # noqa: F401
from streamjax.storage.sunlit_transfer import sunlit_transfer as sunlit_state_transfer  # noqa: F401
from streamjax.storage.wall import WallResponse, WallSlab, make_slab  # noqa: F401
from streamjax.storage.wall import wall as wall_response  # noqa: F401

WALL_EDGE_FRACTIONS = tuple(default_settings("fe")["param.soil.wall_edge_fractions"])
CELLS_PER_LAYER = len(WALL_EDGE_FRACTIONS) - 1
MAX_LAYERS = default_settings("fe")["param.soil.wall_max_layers"]
