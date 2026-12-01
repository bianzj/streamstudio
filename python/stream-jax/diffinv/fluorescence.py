"""Compatibility layer: the former ``diffinv.fluorescence`` (leaf fluorescence matrices, FLUSPECT-B).

The implementation moved to :mod:`streamjax.optics.leaf` (``fluorescence``, ``mesophyll``, ``FluorGrid``, ...); this
module re-exports it under the old names. Numbers are unchanged.
"""
from __future__ import annotations

from streamjax.core.settings import default_settings
from streamjax.optics.leaf import (  # noqa: F401
    FULL_GRID, LIGHT_GRID, SOURCES, FluorGrid, fluorescence, fluorescence_jit, mesophyll,
)
from streamjax.optics.tables import OpticsTables  # noqa: F401

from . import optics  # noqa: F401

WL0 = default_settings("fe")["param.spectral.first_nm"]     # first wavelength of the optipar axis (nm), 1 nm spacing
