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

from streamjax.storage.soil import column_edges as _column_edges  # noqa: E402

SOIL_EDGES = _column_edges()   # 2026-12-08 公式统一（规范 §1.17）：统一土柱（1 cm × 1.3 到 3 m，零通量）
SOIL_LAYERS = len(SOIL_EDGES) - 1
