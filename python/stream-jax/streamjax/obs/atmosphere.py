"""stream-engine atmosphere LUT sampling and sensor-level observation corrections."""
from __future__ import annotations

from itertools import product
import math
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from streamjax.core.settings import default_settings, resolve
from streamjax.obs.planck import inverse_planck, planck


class AtmosphereCorrection(NamedTuple):
    """Dimensionless path transmittance and radiance in W m⁻² sr⁻¹ µm⁻¹."""
    transmittance: jnp.ndarray
    path_radiance: jnp.ndarray


class AtmosphereLUT(NamedTuple):
    """One model/aerosol pair on the native shared atmosphere axes.

    ``spectrum_index`` has a dimension per first four fields and holds -1
    for missing spectra. Wavelength, transmittance and path radiance are
    arrays of shape (spectra, wavelengths); short spectra repeat their endpoints.
    """

    water_vapor_cm: jnp.ndarray
    visibility_km: jnp.ndarray
    altitude_km: jnp.ndarray
    zenith_deg: jnp.ndarray
    spectrum_index: jnp.ndarray
    wavelength_nm: jnp.ndarray
    transmittance: jnp.ndarray
    path_radiance: jnp.ndarray


_CORNERS = tuple(product((0, 1), repeat=4))


def _grid_key(value):
    # Native keys round the float32 axis value in thousandths, away from zero at a tie.
    scaled = float(np.float32(value) * np.float32(1000))
    return int(math.copysign(math.floor(abs(scaled) + 0.5), scaled))


def load_atmosphere_lut(path, *, model=None, aerosol=None, settings=None) -> AtmosphereLUT | None:
    """Read a stream-engine v1 or v2 LUT on the host and select a static model/aerosol pair.

    The four axes use data from every combination in the file. The modeled
    spectra use only the selected pair, so absent corners keep the original
    sparse interpolation behavior. An unavailable LUT or pair returns None.
    """
    s = default_settings("fe") if settings is None else settings
    p = s.section("param.atmosphere")
    default_model, default_aerosol = p["model_default"], p["aerosol_default"]
    model = default_model if model is None else model
    aerosol = default_aerosol if aerosol is None else aerosol
    axes = tuple(set() for _ in range(4))
    spectra = {}
    version2 = False
    if not path:
        return None
    try:
        with Path(path).open(encoding="utf-8-sig") as stream:
            for line in stream:
                fields = line.replace(",", " ").split()
                if not fields or fields[0].startswith("#") or fields[0] == "visibility_km":
                    continue
                if fields[0] == "atmosphere_model":
                    version2 = True
                    continue
                try:
                    if version2:
                        row_model, row_aerosol = fields[:2]
                        water, vis, altitude, zenith, wavelength, tau, path_rad = map(np.float32, fields[2:9])
                    else:
                        row_model, row_aerosol = default_model, default_aerosol
                        water = np.float32(p["water_vapor_default"])
                        vis, altitude, zenith, wavelength, tau, path_rad = map(np.float32, fields[:6])
                except ValueError:
                    continue
                coordinates = (water, vis, altitude, zenith)
                if not np.isfinite((*coordinates, wavelength, tau, path_rad)).all():
                    continue
                for axis, value in zip(axes, coordinates):
                    axis.add(value)
                if row_model == model and row_aerosol == aerosol:
                    key = tuple(map(_grid_key, coordinates))
                    spectra.setdefault(key, []).append((wavelength, np.clip(tau, 0.0, 1.0), max(0.0, path_rad)))
    except OSError:
        return None
    if not spectra:
        return None

    axes = tuple(np.asarray(sorted(axis), dtype=np.float32) for axis in axes)
    identifiers = {key: i for i, key in enumerate(spectra)}
    index_grid = np.full(tuple(map(len, axes)), -1, dtype=np.int32)
    axis_keys = tuple(tuple(map(_grid_key, axis)) for axis in axes)
    for index in np.ndindex(index_grid.shape):
        key = tuple(keys[i] for keys, i in zip(axis_keys, index))
        index_grid[index] = identifiers.get(key, -1)

    samples = np.empty((len(spectra), max(map(len, spectra.values())), 3), dtype=np.float32)
    for current, spectrum in zip(samples, spectra.values()):
        entries = sorted(spectrum, key=lambda row: row[0])
        current[:len(entries)] = entries
        current[len(entries):] = entries[-1]
    return AtmosphereLUT(*map(jnp.asarray, (*axes, index_grid, *np.moveaxis(samples, -1, 0))))


def _axis_brackets(axis, value):
    """Find neighboring indices and the clamped interpolation fraction on one axis."""
    last = axis.size - 1
    upper = jnp.minimum(jnp.searchsorted(axis, value, side="right"), last)
    upper = jnp.where(value <= axis[0], 0, upper)
    lower = jnp.where(value >= axis[-1], last, jnp.maximum(upper - 1, 0))
    low, high = axis[lower], axis[upper]
    span = high - low
    fraction = jnp.where(span > 0, (value - low) / jnp.where(span > 0, span, 1.0), 0.0)
    return lower, upper, jnp.clip(fraction, 0.0, 1.0)


def _sample_atmosphere_lut(lut, wavelength_nm, altitude_km, zenith_deg, water_vapor_cm, visibility_km, enabled, s):
    """Combine wavelength interpolation with sparse four-dimensional corner weights."""
    wave, water, vis, alt, zen, active = jnp.broadcast_arrays(*map(jnp.asarray,
        (wavelength_nm, water_vapor_cm, visibility_km, altitude_km, zenith_deg, enabled)))
    dtype = jnp.result_type(wave, float)
    if lut is None:
        return AtmosphereCorrection(jnp.ones(wave.shape, dtype=dtype), jnp.zeros(wave.shape, dtype=dtype))
    active = (active.astype(bool) & (wave >= s["param.atmosphere.lut_wavelength_min_nm"])
              & (wave <= s["param.atmosphere.lut_wavelength_max_nm"]))
    corners = jnp.asarray(_CORNERS, dtype=bool)
    indices, weight = [], 1.0
    for axis, value, upper_corner in zip(lut[:4], (water, vis, alt, jnp.abs(zen)), corners.T):
        finite = jnp.isfinite(value)
        active = active & finite
        lower, upper, fraction = _axis_brackets(axis, jnp.where(finite, value, axis[0]))
        indices.append(jnp.where(upper_corner, upper[..., None], lower[..., None]))
        weight = weight * jnp.where(upper_corner, fraction[..., None], 1.0 - fraction[..., None])

    spectrum = lut.spectrum_index[tuple(indices)]
    present = active[..., None] & (spectrum >= 0)
    weight = jnp.where(present, weight, 0.0)
    wavelength = jnp.broadcast_to(jnp.where(active, wave, lut.wavelength_nm[0, 0])[..., None], spectrum.shape)

    def interpolate(index, target):
        """Interpolate the two spectra at one wavelength, including the native lower edge."""
        spectral_grid = lut.wavelength_nm[index]
        at_lower_edge = target <= spectral_grid[0]
        tau, path_rad = lut.transmittance[index], lut.path_radiance[index]
        # The native lower edge takes the first row even when that wavelength repeats.
        return (jnp.where(at_lower_edge, tau[0], jnp.interp(target, spectral_grid, tau)),
                jnp.where(at_lower_edge, path_rad[0], jnp.interp(target, spectral_grid, path_rad)))

    tau, path_rad = jax.vmap(interpolate)(jnp.maximum(spectrum, 0).ravel(), wavelength.ravel())
    total = jnp.sum(weight, axis=-1)
    normalizer = jnp.where(total > 0.0, total, 1.0)
    tau = jnp.sum(weight * tau.reshape(spectrum.shape), axis=-1) / normalizer
    path_rad = jnp.sum(weight * path_rad.reshape(spectrum.shape), axis=-1) / normalizer
    return AtmosphereCorrection(jnp.where(total > 0.0, jnp.clip(tau, 0.0, 1.0), 1.0), jnp.maximum(path_rad, 0.0))


def sample_atmosphere_lut(lut, wavelength_nm, sensor_altitude_km, view_zenith_deg, *, water_vapor_cm=None,
                          visibility_km=None, enabled=True, variant="hs", settings=None):
    """Interpolate wavelength and the four state axes, renormalizing available corners.

    Inputs broadcast. Altitude and visibility are in km, zenith in degrees,
    and water-vapour column depth in cm. Disabled or unsupported samples
    receive unit transmittance and zero path radiance.
    """
    if variant == "hs" and settings is None:
        settings = default_settings("fe")
    s = resolve(variant, settings, ("hs",), "sample_atmosphere_lut")
    water = s["param.atmosphere.water_vapor_default"] if water_vapor_cm is None else water_vapor_cm
    visibility = s["param.atmosphere.visibility_default"] if visibility_km is None else visibility_km
    return _sample_atmosphere_lut(lut, wavelength_nm, sensor_altitude_km, view_zenith_deg, water, visibility, enabled, s)


def atmosphere(value, wavelength_nm, sensor_altitude_m, view_zenith_deg, *, lut=None, water_vapor_cm=None,
               visibility_km=None, enabled=True, temperature_output=False, variant="hs", settings=None):
    """Map surface reflectance, spectral radiance or brightness temperature to the sensor.

    Sensor altitude is in m relative to the LUT ground datum. Shortwave
    reflection factors receive path attenuation. TIR
    radiance also receives path radiance, and TIR brightness temperatures are
    transformed through Planck. Zero and nonfinite inputs are passed through.
    ``temperature_output`` is a static output-kind switch.
    """
    if variant == "hs" and settings is None:
        settings = default_settings("fe")
    s = resolve(variant, settings, ("hs",), "atmosphere")
    value, wave = map(jnp.asarray, (value, wavelength_nm))
    correction = sample_atmosphere_lut(lut, wave, jnp.maximum(sensor_altitude_m, 0.0) / 1000.0, view_zenith_deg,
                                       water_vapor_cm=water_vapor_cm, visibility_km=visibility_km,
                                       enabled=enabled, variant=variant, settings=s)
    tir = wave > s["param.spectral.material_tir_start_nm"]
    active = jnp.asarray(enabled, dtype=bool) & jnp.isfinite(value) & (value != 0.0)
    safe_value = jnp.where(active, value, 1.0)
    shortwave = safe_value * correction.transmittance
    radiance = safe_value
    if temperature_output:
        radiance = planck(jnp.where(tir, safe_value, s["const.kelvin"]), wave, variant=variant, settings=s)
    thermal = radiance * correction.transmittance + correction.path_radiance
    if temperature_output:
        thermal = inverse_planck(thermal, wave, variant=variant, settings=s)
    return jnp.where(active, jnp.where(tir, thermal, shortwave), value)


def atmosphere_sky_output(wavelength_nm, sensor_altitude_m, sky_zenith_deg, *, lut=None, water_vapor_cm=None,
                          visibility_km=None, enabled=True, temperature_output=False, sky_temperature=None,
                          variant="hs", settings=None):
    """Return the native directional sky reflection factor, radiance, or brightness temperature."""
    if variant == "hs" and settings is None:
        settings = default_settings("fe")
    s = resolve(variant, settings, ("hs",), "atmosphere_sky_output")
    p = s.section("param.atmosphere")
    wave = jnp.asarray(wavelength_nm)
    visibility = p["visibility_default"] if visibility_km is None else visibility_km
    sky_temperature = p["sky_temperature_default"] if sky_temperature is None else sky_temperature
    correction = sample_atmosphere_lut(lut, wave, jnp.maximum(sensor_altitude_m, 0.0) / 1000.0, sky_zenith_deg,
                                       water_vapor_cm=water_vapor_cm, visibility_km=visibility,
                                       enabled=enabled, variant=variant, settings=s)
    zenith = jnp.clip(sky_zenith_deg, 0.0, p["sky_view_zenith_max"])
    cosine = jnp.cos(jnp.deg2rad(zenith))
    cosine_sw = jnp.maximum(cosine, p["sky_shortwave_cosine_min"])
    cosine_lw = jnp.maximum(cosine, p["sky_longwave_cosine_min"])
    tir_start = s["param.spectral.material_tir_start_nm"]
    wavelength_sw = jnp.clip(wave, p["lut_wavelength_min_nm"], tir_start)
    aerosol = jnp.clip(p["visibility_default"] / jnp.maximum(visibility, p["sky_visibility_min"]),
                       p["sky_aerosol_min"], p["sky_aerosol_max"])
    weight = (p["sky_spectral_reference_nm"] / wavelength_sw) ** p["sky_spectral_exponent"]
    weight = jnp.clip(weight, p["sky_spectral_weight_min"], p["sky_spectral_weight_max"])
    extinction = p["sky_shortwave_spectral_extinction"] * weight + p["sky_shortwave_aerosol_extinction"] * aerosol
    transmittance = jnp.where(enabled, correction.transmittance, jnp.exp(-extinction / cosine_sw))
    horizon = 1.0 + p["sky_horizon_boost"] * (1.0 - cosine_sw)
    shortwave = ((1.0 - transmittance) * p["sky_scattered_scale"] * weight + p["sky_aerosol_floor"] * aerosol) * horizon
    shortwave = jnp.clip(shortwave, p["sky_reflectance_min"], p["sky_reflectance_max"])

    zenith_emissivity = jnp.clip(1.0 - correction.transmittance, p["sky_zenith_emissivity_min"], p["sky_zenith_emissivity_max"])
    zenith_emissivity = jnp.where(jnp.asarray(enabled) & (correction.transmittance < p["sky_transmittance_threshold"]),
                                  zenith_emissivity, p["sky_zenith_emissivity_default"])
    atmospheric_fraction = jnp.clip(1.0 - (1.0 - zenith_emissivity) * cosine_lw, zenith_emissivity, 1.0)
    temperature = jnp.maximum(sky_temperature, p["sky_temperature_min"])
    sky_planck = planck(temperature, wave, variant=variant, settings=s) * atmospheric_fraction
    thermal = jnp.where(correction.path_radiance > 0.0, correction.path_radiance, sky_planck)
    if temperature_output:
        thermal = inverse_planck(thermal, wave, variant=variant, settings=s)
    return jnp.where(wave > tir_start, thermal, shortwave)
