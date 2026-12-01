"""Differentiable LIBERTY single-needle reflectance and transmittance."""

from pathlib import Path
import re
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from streamjax.optics._sources import NATIVE_OPTICS


LIBERTY_PARAMETER_NAMES = (
    "cellDiameter", "airSpace", "needleThickness", "baselineAbsorption", "albinoAbsorption",
    "chlorophyll", "water", "ligninCellulose", "nitrogen",
)


class LibertyTables(NamedTuple):
    """Wavelengths, absorption coefficients and fixed refractive interfaces."""

    wavelength_nm: jax.Array
    absorption: jax.Array
    outer_reflectance: jax.Array
    inner_reflectance: jax.Array


def liberty_default_parameters(native_optics=NATIVE_OPTICS, *, dtype=jnp.float64):
    """Read native float defaults in the parameter order accepted by ``liberty``."""
    header = (Path(native_optics) / "liberty.h").read_text(encoding="utf-8")
    block = re.search(r"\bstruct Parameters\s*\{(.*?)^\};", header, re.MULTILINE | re.DOTALL)
    if block is None:
        raise ValueError("LIBERTY Parameters is missing from the native header")
    defaults = dict(re.findall(r"\bfloat\s+(\w+)\s*\{([^{}]+)\}\s*;", block[1]))
    if any(name not in defaults for name in LIBERTY_PARAMETER_NAMES):
        raise ValueError("LIBERTY parameter defaults are missing from the native header")
    native = np.asarray([float(defaults[name].strip().removesuffix("f")) for name in LIBERTY_PARAMETER_NAMES],
                        dtype=np.float32)
    return jnp.asarray(native, dtype=dtype)


def make_liberty_tables(native_optics=NATIVE_OPTICS, *, dtype=jnp.float64):
    """Read the native coefficients once, outside the JAX trace."""
    directory = Path(native_optics)
    grid_header = (directory / "liberty.h").read_text(encoding="utf-8")
    coefficients = (directory / "liberty_coefficients.h").read_text(encoding="utf-8")
    grid = {name: int(value) for name, value in
            re.findall(r"\b(firstWavelength|wavelengthStep|sampleCount)\s*=\s*(\d+)\s*;", grid_header)}
    if len(grid) != 3:
        raise ValueError("LIBERTY wavelength grid is missing from the native header")
    count = grid["sampleCount"]
    entries = re.findall(r"AbsorptionCoefficients\{([^{}]+)\}", coefficients)
    absorption = np.asarray([[float(value) for value in row.split(",")] for row in entries])
    if absorption.shape != (count, 5) or not np.all(np.isfinite(absorption)) or np.any(absorption < 0):
        raise ValueError(f"Expected {count} rows of five nonnegative LIBERTY coefficients")

    index = np.arange(count)
    wavelength_nm = grid["firstWavelength"] + grid["wavelengthStep"] * index
    # Native Fresnel quadrature from liberty.cpp. The refractive index is fixed by wavelength.
    angle = np.deg2rad(np.arange(1., 91.))[None, :]
    nr = (1.4891 - 0.0005 * index)[:, None]
    refracted = np.arcsin(np.sin(angle) / nr)
    parallel = np.tan(angle - refracted) / np.tan(angle + refracted)
    perpendicular = np.sin(angle - refracted) / np.sin(angle + refracted)
    weight = np.sin(angle) * np.cos(angle) * np.pi / 180
    contribution = (parallel**2 + perpendicular**2) * weight
    outer = np.sum(contribution, axis=1)
    inner = 1 - nr[:, 0]**-2 + np.sum(np.where(angle <= np.arcsin(1 / nr), contribution, 0), axis=1)
    return LibertyTables(*(jnp.asarray(array, dtype=dtype) for array in (wavelength_nm, absorption, outer, inner)))


def _sqrt_nonnegative(value):
    """Use a finite zero tangent on the clamped side."""
    positive = value > 0
    return jnp.where(positive, jnp.sqrt(jnp.where(positive, value, 1.)), 0.)


def _sphere_transmission(optical_depth):
    """Use a small-depth expansion to avoid cancellation in mean transmission."""
    small = optical_depth < 1e-3
    depth = jnp.where(small, 1e-3, optical_depth)
    transmission = 2 * (-jnp.expm1(-depth) - depth * jnp.exp(-depth)) / depth**2
    x = jnp.where(small, optical_depth, 0.)
    limit = 1 + x * (-2 / 3 + x * (0.25 - x / 15))
    return jnp.where(small, limit, transmission)


def _stack(upper, lower):
    """Combine the reflectance and transmittance of two successive needle layers."""
    upper_r, upper_t = upper
    lower_r, lower_t = lower
    gap = 1 - upper_r * lower_r
    return upper_r + upper_t**2 * lower_r / gap, upper_t * lower_t / gap


def liberty(params, tables):
    """Return (reflectance, transmittance) on the native 5 nm grid.

    Order: cell diameter (micrometres), air space, needle thickness (cell layers),
    baseline absorption, albino absorption, chlorophyll (mg/m2), water,
    lignin plus cellulose, and nitrogen (last three in g/m2).
    Use the native physical domain: positive diameter, 0 < air space <= 0.5,
    thickness in [1, 10] and nonnegative absorption parameters. Thickness is
    differentiated within a layer interval. Integer-layer switches and active
    output clamps use the selected branch's tangent.
    """
    params = jnp.asarray(params)
    if params.shape != (9,):
        raise ValueError("LIBERTY expects one vector of nine needle parameters")
    diameter, air_space, thickness, baseline, albino, chlorophyll, water, lignin, nitrogen = params
    ka, kw, kb, kl, kn = tables.absorption.T
    optical_depth = diameter * (baseline + chlorophyll * ka + water * kw + albino * kb + lignin * kl + nitrogen * kn)
    mean_transmission = _sphere_transmission(optical_depth)
    exterior = tables.outer_reflectance
    interior = tables.inner_reflectance
    cell_transmission = (1 - interior) * mean_transmission / (1 - interior * mean_transmission)
    upward = air_space / (1 - cell_transmission + 2 * air_space * cell_transmission)
    surface = 2 * upward * exterior
    escaping = upward * (1 - surface) * cell_transmission
    reflection = surface + escaping

    quadratic = exterior + (1 - upward) * (1 - exterior) * cell_transmission
    linear = 1 + exterior * escaping
    infinite = 2 * reflection / (linear + _sqrt_nonnegative(linear**2 - 4 * quadratic * reflection))
    transmission = _sqrt_nonnegative((quadratic * infinite - exterior * escaping) * (1 - infinite * reflection))
    cell = reflection, transmission

    layers = jnp.floor(thickness)
    fraction = thickness - layers
    r2 = reflection**2
    scaled = 1 + transmission
    correction = 1 + (64 / 3) * fraction * (fraction - 0.5) * (fraction - 1) * 0.001
    safe_transmission = jnp.where(transmission > 0, transmission, 1.)
    t = jnp.where(transmission > 0, safe_transmission**(1 + fraction), 0.)
    t = t * (scaled**2 - r2)**(1 - fraction) / ((scaled**(2 * (1 - fraction)) - r2) * correction)
    b = 1 + r2 - transmission**2
    loss = 1 - t**2
    r = 2 * reflection * loss / (b + _sqrt_nonnegative(b**2 - 4 * r2 * loss))
    last = jnp.where(fraction > 0, r, reflection), jnp.where(fraction > 0, t, transmission)

    def add_layer(layer, current):
        """Add one whole cell layer if it falls below the current thickness."""
        return jax.lax.cond(layer < layers, lambda upper: _stack(upper, cell), lambda upper: upper, current)

    upper = jax.lax.fori_loop(1, 10, add_layer, (jnp.zeros_like(reflection), jnp.ones_like(transmission)))
    reflectance, transmittance = _stack(upper, last)
    reflectance = jnp.clip(reflectance, 0, 1)
    return reflectance, jnp.clip(transmittance, 0, 1 - reflectance)


def liberty_batch(params, tables):
    """Evaluate one needle parameter vector per row."""
    return jax.vmap(liberty, in_axes=(0, None))(params, tables)


def liberty_resampled(params, tables, wavelength_nm):
    """Linearly resample the native spectrum onto specified wavelengths."""
    reflectance, transmittance = liberty(params, tables)
    return (jnp.interp(wavelength_nm, tables.wavelength_nm, reflectance),
            jnp.interp(wavelength_nm, tables.wavelength_nm, transmittance))
