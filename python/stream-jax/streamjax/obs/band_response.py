"""Instrument wavelength handling and stream-engine incident spectral coefficients."""
from __future__ import annotations

import math
from typing import NamedTuple

import jax.numpy as jnp

from streamjax.core.settings import default_settings, resolve


class IncidentShortwaveCoefficients(NamedTuple):
    """Scaled stream-engine incidence coefficients with wavelength on the final axis."""
    direct: jnp.ndarray
    diffuse: jnp.ndarray


def band_response(center_nm, fwhm_nm=None, irradiance=None, *, kind="optical", variant="st", settings=None):
    """Return dense optical weights or TIR centre wavelengths [nm].

    STREAM optical irradiance is the direct plus diffuse reference spectrum on
    the native grid. Broad optical bands with zero support return NaN weights.
    stream-engine samples optical and thermal bands at their supplied center [nm].
    """
    if variant == "hs" and settings is None:
        settings = default_settings("fe")
    s = resolve(variant, settings, ("st", "hs"), "band_response")
    if kind not in ("optical", "thermal"):
        raise ValueError(f"unknown {variant} band kind: {kind!r}")
    if variant == "hs" or kind == "thermal":
        return jnp.asarray(center_nm)
    if irradiance is None or fwhm_nm is None:
        raise ValueError("optical band response requires FWHM and a reference irradiance spectrum")
    return _band_response_st(center_nm, fwhm_nm, irradiance, s)


def _band_response_st(center_nm, fwhm_nm, irradiance, s):
    """Make a nearest-bin mask or normalized irradiance-weighted Gaussian."""
    first = s["param.spectral.first_nm"]
    last = s["param.spectral.last_nm"]
    minimum_width = s["param.spectral.optical_monochromatic_fwhm_nm"]
    cutoff = s["param.spectral.optical_gaussian_cutoff_sigma"]
    center_nm, fwhm_nm = jnp.broadcast_arrays(center_nm, fwhm_nm)
    irradiance = jnp.asarray(irradiance)
    if irradiance.ndim == 0 or irradiance.shape[-1] != last - first + 1:
        raise ValueError("optical irradiance must match the native spectral grid")
    grid = jnp.arange(first, last + 1)
    narrow = fwhm_nm < minimum_width
    nearest = jnp.clip(jnp.floor(center_nm + 0.5), first, last)
    monochromatic = grid == nearest[..., None]

    width = jnp.where(narrow, minimum_width, fwhm_nm)
    sigma = width / (2 * math.sqrt(2 * math.log(2.0)))
    distance = (grid - center_nm[..., None]) / sigma[..., None]
    nonnegative = jnp.where(irradiance > 0.0, irradiance, 0.0)
    weights = jnp.where(jnp.abs(distance) <= cutoff, jnp.exp(-0.5 * distance**2) * nonnegative, 0.0)
    total = jnp.sum(weights, axis=-1, keepdims=True)
    valid = total > 0.0
    normalized = weights / jnp.where(valid, total, 1.0)
    gaussian = jnp.where(valid, normalized, jnp.nan)
    return jnp.where(narrow[..., None], monochromatic, gaussian)


def normalized_shortwave_coefficient(sample, integrated_shape, fraction, *, settings=None):
    """Convert one stream-engine spectral sample to the scaled incident coefficient.

    The integral spans the input spectral shape [nm]. A zero energy share
    returns zero, including when its integral is also zero. Invalid inputs
    return NaN so the operation can be traced in JAX.
    """
    s = default_settings("fe") if settings is None else settings
    return _normalized_shortwave_coefficient(sample, integrated_shape, fraction, s)


def _normalized_shortwave_coefficient(sample, integral, fraction, s):
    """Scale the sample-to-integral ratio by its share of broadband energy."""
    sample, integral, fraction = map(jnp.asarray, (sample, integral, fraction))
    nonzero = fraction != 0.0
    positive_integral = integral > 0.0
    valid = (jnp.isfinite(sample) & (sample >= 0.0) & jnp.isfinite(integral) & (integral >= 0.0)
             & jnp.isfinite(fraction) & (fraction >= 0.0) & (fraction <= 1.0)
             & (~nonzero | positive_integral))
    scale = s["param.spectral.shortwave_coefficient_scale"]
    ratio = jnp.where(valid, sample, 0.0) / jnp.where(positive_integral & valid, integral, 1.0)
    coefficient = jnp.where(nonzero, ratio * jnp.where(valid, fraction, 0.0) * scale, 0.0)
    return jnp.where(valid & (coefficient <= jnp.finfo(jnp.float32).max), coefficient, jnp.nan)


def incident_shortwave_coefficients(direct, diffuse, direct_fraction, *, wavelength_nm=None, settings=None):
    """Return stream-engine direct/diffuse GPU coefficients on the last spectral axis.

    Integrate each source with the trapezoid rule and half-weight its two end
    samples. The absent wavelength axis means the engine's 400–2400 nm grid.
    The direct energy fraction broadcasts over leading dimensions.
    """
    s = default_settings("fe") if settings is None else settings
    if wavelength_nm is None:
        wavelength_nm = jnp.arange(s["param.spectral.first_nm"], s["param.spectral.last_nm"] + 1)
    wavelength_nm = jnp.asarray(wavelength_nm)
    direct, diffuse = map(jnp.asarray, (direct, diffuse))
    if (wavelength_nm.ndim != 1 or wavelength_nm.size < 2 or not direct.ndim or not diffuse.ndim
            or direct.shape[-1] != wavelength_nm.size or diffuse.shape[-1] != wavelength_nm.size):
        raise ValueError("stream-engine incident spectra require a shared wavelength axis with at least two points")
    direct, diffuse = jnp.broadcast_arrays(direct, diffuse)
    index = jnp.arange(wavelength_nm.size)
    endpoint_weight = jnp.where((index == 0) | (index == wavelength_nm.size - 1), 0.5, 1.0)
    fraction = jnp.asarray(direct_fraction)[..., None]

    def coefficients(spectrum, energy_fraction):
        """Integrate one source and apply the native endpoint convention."""
        integral = jnp.trapezoid(spectrum, x=wavelength_nm, axis=-1)
        coeff = _normalized_shortwave_coefficient(spectrum, integral[..., None], energy_fraction, s)
        return endpoint_weight * coeff

    return IncidentShortwaveCoefficients(coefficients(direct, fraction), coefficients(diffuse, 1.0 - fraction))
