"""Locate the native optical assets relative to the StreamStudio checkout."""

from pathlib import Path

NATIVE_OPTICS = Path(__file__).resolve().parents[4] / "models" / "engine" / "shared" / "optics"
