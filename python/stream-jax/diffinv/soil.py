"""Compatibility layer: the former ``diffinv.soil`` (12-layer soil column, lumped body).

The implementation moved to :mod:`streamjax.storage.soil` (``column`` = ``soil_response``) and
:mod:`streamjax.storage.lumped_body` (``lumped_body`` = ``lumped_core``). Old names, numbers unchanged.
"""
from __future__ import annotations

from streamjax.core.settings import default_settings
from streamjax.storage.lumped_body import LumpedStep  # noqa: F401
from streamjax.storage.lumped_body import lumped_body as lumped_core  # noqa: F401
from streamjax.storage.soil import SoilResponse  # noqa: F401
from streamjax.storage.soil import column as soil_response  # noqa: F401

SOIL_EDGES = tuple(default_settings("fe")["param.soil.column_edges"])
SOIL_LAYERS = len(SOIL_EDGES) - 1
