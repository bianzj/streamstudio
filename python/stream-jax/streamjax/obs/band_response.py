"""Instrument wavelength handling and stream-engine incident spectral coefficients."""
from __future__ import annotations

import math
from pathlib import Path
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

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
    # 2026-12-15：除 400–2400 nm（2001 点）外也接受 400–2500 nm 成像网格（2101 点，C++ kOpticalSpectralCount）
    if irradiance.ndim and irradiance.shape[-1] == s["param.spectral.optical_last_nm"] - first + 1:
        last = s["param.spectral.optical_last_nm"]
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
    # 2026-12-15：参考辐照度在整个响应范围内为 0（水汽强吸收带）时，与 C++ opticalWeights 一样回退纯高斯权重
    # （原先返回 NaN）；纯高斯也为空时取最近的单波长。有辐照度的波段结果不变。
    raw = jnp.where(jnp.abs(distance) <= cutoff, jnp.exp(-0.5 * distance**2), 0.0)
    raw_total = jnp.sum(raw, axis=-1, keepdims=True)
    raw_valid = raw_total > 0.0
    fallback = jnp.where(raw_valid, raw / jnp.where(raw_valid, raw_total, 1.0), monochromatic)
    gaussian = jnp.where(valid, normalized, fallback)
    return jnp.where(narrow[..., None], monochromatic, gaussian)


# ---------------------------------------------------------------------------------------------------------------------
# 2026-12-15：像元光学波段的外部实测光谱响应函数（srf）与 400–2500 nm 参考辐照度，同 C++ imaging/config.cpp:93-116
# （srf 读取）与 image.cpp:121-202（readSolarColumn、opticalWeights）。在宿主（NumPy）上按波段表一次算好权重矩阵。
# ---------------------------------------------------------------------------------------------------------------------
def parse_srf(srf):
    """Return the valid ``(wavelength_nm, weight)`` pairs of a band's ``srf`` entry, as C++ ``readBands``.

    Accepts ``[[wl, w], ...]`` or ``{"wavelengths": [...], "weights": [...]}``. Pairs with a non-finite or
    non-positive wavelength or a negative / non-finite weight are dropped; wavelengths ≤ 20 are µm (×1000).
    """
    pairs = []
    if isinstance(srf, (list, tuple)):
        candidates = [item[:2] for item in srf if isinstance(item, (list, tuple)) and len(item) >= 2]
    elif isinstance(srf, dict):
        wavelengths, weights = srf.get("wavelengths"), srf.get("weights")
        wavelengths = wavelengths if isinstance(wavelengths, (list, tuple)) else ()
        weights = weights if isinstance(weights, (list, tuple)) else ()
        candidates = list(zip(wavelengths, weights))
    else:
        candidates = []
    for wavelength, weight in candidates:
        try:
            wavelength, weight = float(wavelength), float(weight)
        except (TypeError, ValueError):
            continue
        if math.isfinite(wavelength) and math.isfinite(weight) and wavelength > 0.0 and weight >= 0.0:
            pairs.append((wavelength * 1000.0 if wavelength <= 20.0 else wavelength, weight))
    return pairs


def read_solar_column(path, minimum_count=None, *, settings=None):
    """Read ``Esun_.dat`` / ``Esky_.dat`` like C++ ``readSolarColumn``: float32 values, at least ``minimum_count``
    (the 2001-point 400–2400 nm grid), plus the 2500 nm sample (index 2001, or the 2400 nm value when absent)."""
    s = resolve("st", settings, ("st",), "read_solar_column")
    if minimum_count is None:
        minimum_count = s["param.spectral.last_nm"] - s["param.spectral.first_nm"] + 1
    values = []
    for token in Path(path).read_text(encoding="utf-8-sig").split():
        try:
            values.append(float(token))
        except ValueError:
            break                                   # std::istream >> double stops at the first non-number
    values = np.asarray(values, dtype=np.float64).astype(np.float32)
    if values.size < minimum_count:
        raise ValueError(f"solar spectrum {path} needs at least {minimum_count} values")
    at2500 = values[minimum_count] if values.size > minimum_count else values[minimum_count - 1]
    return values[:minimum_count], np.float32(at2500)


def optical_reference_irradiance(sun, sky, sun2500=None, sky2500=None, *, settings=None):
    """Esun + Esky on the 400–2500 nm imaging grid (float32), as C++ image.cpp:807-818.

    400–2400 nm is the sum of the two 2001-point columns; 2401–2500 nm is linear from the 2400 nm sum to
    max(0, Esun(2500) + Esky(2500)). Without the 2500 nm samples the tail stays at the 2400 nm value.
    """
    s = resolve("st", settings, ("st",), "optical_reference_irradiance")
    first, last = s["param.spectral.first_nm"], s["param.spectral.last_nm"]
    count = s["param.spectral.optical_last_nm"] - first + 1
    base = last - first + 1
    f = np.float32
    sun, sky = np.asarray(sun, dtype=f), np.asarray(sky, dtype=f)
    if sun.shape != (base,) or sky.shape != (base,):
        raise ValueError(f"optical reference irradiance needs {base} Esun / Esky values on the 1 nm grid")
    irradiance = np.zeros(count, dtype=f)
    irradiance[:base] = sun + sky
    irr2400 = irradiance[base - 1]
    irr2500 = irr2400 if sun2500 is None or sky2500 is None else max(f(0.0), f(sun2500) + f(sky2500))
    extra = count - base
    for step in range(1, extra + 1):
        u = f(step) / f(extra)
        irradiance[base - 1 + step] = irr2400 + (irr2500 - irr2400) * u
    return irradiance


def band_support_end_nm(band, *, settings=None):
    """Largest wavelength [nm] that can receive weight for one band (centre, FWHM, optional parsed ``srf`` pairs)."""
    s = resolve("st", settings, ("st",), "band_support_end_nm")
    srf = band.get("srf_pairs") or ()
    if len(srf) >= 2:
        return max(item[0] for item in srf)
    center, fwhm = float(band["center"]), float(band.get("fwhm", 0.0))
    if fwhm < s["param.spectral.optical_monochromatic_fwhm_nm"]:
        return math.floor(center + 0.5)
    sigma = fwhm / (2 * math.sqrt(2 * math.log(2.0)))
    return center + s["param.spectral.optical_gaussian_cutoff_sigma"] * sigma


def optical_band_weights(bands, irradiance, *, settings=None):
    """Dense band weights [band, wavelength] on the irradiance grid (from 400 nm, 1 nm), as C++ ``opticalWeights``.

    ``bands`` holds dicts with ``center`` [nm], ``fwhm`` [nm] and optional ``srf_pairs`` from :func:`parse_srf`.
    A measured response (≥ 2 points) is interpolated linearly inside its wavelength span and weighted by the
    reference irradiance; zero irradiance over the response falls back to the pure response. A response with
    fewer than two valid points, or none inside the grid, falls back to the Gaussian (FWHM < 1 nm:
    nearest wavelength) and is reported in the returned warnings. Returns ``(weights, warnings)``.
    """
    s = resolve("st", settings, ("st",), "optical_band_weights")
    first = s["param.spectral.first_nm"]
    minimum_width = s["param.spectral.optical_monochromatic_fwhm_nm"]
    cutoff = s["param.spectral.optical_gaussian_cutoff_sigma"]
    irradiance = np.maximum(np.asarray(irradiance, dtype=np.float32), np.float32(0.0)).astype(np.float64)
    count = irradiance.size
    grid = first + np.arange(count, dtype=np.float64)
    weights = np.zeros((len(bands), count), dtype=np.float64)
    notes = []
    for row, band in enumerate(bands):
        name = band.get("name", f"B{row + 1}")
        srf = sorted(band.get("srf_pairs") or (), key=lambda item: item[0])
        if band.get("srf_given") and len(srf) < 2:
            notes.append(f"optical band {name}: srf has fewer than two valid (wavelength, weight) points; Gaussian FWHM used")
        if len(srf) >= 2:
            x = np.asarray([item[0] for item in srf])
            y = np.asarray([item[1] for item in srf])
            inside = (grid >= x[0]) & (grid <= x[-1])
            # 与 C++ 游标插值同一区间：取首个 x_j ≥ λ 的点 j 与其前一点线性插值（零宽区间取左端值）
            upper = np.clip(np.searchsorted(x, grid, side="left"), 1, x.size - 1)
            x0, x1, y0, y1 = x[upper - 1], x[upper], y[upper - 1], y[upper]
            span = x1 - x0
            response = np.where(span > 0, y0 + (y1 - y0) * (grid - x0) / np.where(span > 0, span, 1.0), y0)
            response = np.where(inside & (response > 0.0), response, 0.0)
            weighted = response * irradiance
            if weighted.sum() > 0.0:
                weights[row] = weighted / weighted.sum()
                continue
            if response.sum() > 0.0:
                weights[row] = response / response.sum()
                continue
            notes.append(f"optical band {name}: srf has no positive response on the {first}–{first + count - 1} nm "
                         "grid; Gaussian FWHM used")
        center, fwhm = float(band["center"]), float(band.get("fwhm", 0.0))
        nearest = int(np.clip(math.floor(center + 0.5) - first, 0, count - 1))
        if fwhm < minimum_width:
            weights[row, nearest] = 1.0
            continue
        sigma = fwhm / (2 * math.sqrt(2 * math.log(2.0)))
        distance = (grid - center) / sigma
        gaussian = np.where(np.abs(distance) <= cutoff, np.exp(-0.5 * distance * distance), 0.0)
        weighted = gaussian * irradiance
        if weighted.sum() > 0.0:
            weights[row] = weighted / weighted.sum()
        elif gaussian.sum() > 0.0:
            weights[row] = gaussian / gaussian.sum()
        else:
            weights[row, nearest] = 1.0
    return weights, notes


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
