"""Engine default settings - thin shell around :mod:`streamjax.core.settings` (module ``core.settings``).

The loader moved into the package; this file keeps the old import path (``import engine_settings``) and the command line:

    python settings/engine_settings.py check
    python settings/engine_settings.py show st [--user my.toml] [--set control.max_iterations=100]
    python settings/engine_settings.py diff fe st [--category tol]
    python settings/engine_settings.py where const.cp_air

The defaults file is still ``settings/defaults.toml`` next to this file. Standard library only (no JAX).
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from streamjax.core.settings import *  # noqa: E402,F401,F403
from streamjax.core.settings import (  # noqa: E402,F401
    CHAIN, DEFAULTS, ENGINES, LAYERS, MISSING, VARIANTS, Settings, SettingsError, check, check_variant, default_settings,
    diff, load, load_all, main, resolve, _apply, _flatten, _format, _kind, _parse_assignment, _read, _View,
)

if __name__ == "__main__":
    sys.exit(main())
