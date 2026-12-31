"""stream-engine atmosphere LUT sampling and sensor-level observation corrections."""
from __future__ import annotations

from itertools import product
import math
from pathlib import Path
from typing import NamedTuple
import warnings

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


# 按绝对值四舍五入再恢复符号，得到大气查找表网格键。
def _grid_key(value):
    # Native keys round the float32 axis value in thousandths, away from zero at a tie.
    scaled = float(np.float32(value) * np.float32(1000))
    return int(math.copysign(math.floor(abs(scaled) + 0.5), scaled))


def _load_binary_atmosphere_lut(raw: bytes, model: str, aerosol: str) -> AtmosphereLUT | None:
    """Decode compact SMLUT001 binary LUT (little-endian float32 dense grid)."""
    import struct
    if len(raw) < 40 or raw[:8] != b"SMLUT001":
        return None
    n_models, n_aerosols, n_water, n_vis, n_alt, n_zen, n_wave, flags = struct.unpack_from("<8I", raw, 8)
    if flags != 0:
        return None
    offset = 40

    # 从二进制表中顺序解出字符串字段。
    def read_strings(count: int) -> list[str]:
        nonlocal offset
        items = []
        for _ in range(count):
            (length,) = struct.unpack_from("<H", raw, offset)
            offset += 2
            items.append(raw[offset:offset + length].decode("utf-8"))
            offset += length
        return items

    # 按表中布局读取浮点数据块。
    def read_floats(count: int) -> np.ndarray:
        nonlocal offset
        arr = np.frombuffer(raw, dtype="<f4", count=count, offset=offset).copy()
        offset += count * 4
        return arr

    models = read_strings(n_models)
    aerosols = read_strings(n_aerosols)
    water = read_floats(n_water)
    vis = read_floats(n_vis)
    alt = read_floats(n_alt)
    zen = read_floats(n_zen)
    wave = read_floats(n_wave)
    if model not in models or aerosol not in aerosols:
        return None
    m_idx = models.index(model)
    a_idx = aerosols.index(aerosol)
    per_pair = n_water * n_vis * n_alt * n_zen
    total_grid = n_models * n_aerosols * per_pair
    trans_all = read_floats(total_grid * n_wave).reshape(n_models, n_aerosols, per_pair, n_wave)
    path_all = read_floats(total_grid * n_wave).reshape(n_models, n_aerosols, per_pair, n_wave)
    trans = trans_all[m_idx, a_idx]
    path_rad = path_all[m_idx, a_idx]
    index_grid = np.arange(per_pair, dtype=np.int32).reshape(n_water, n_vis, n_alt, n_zen)
    wave_grid = np.broadcast_to(wave[None, :], (per_pair, n_wave)).copy()
    return AtmosphereLUT(*map(jnp.asarray, (water, vis, alt, zen, index_grid, wave_grid, trans, path_rad)))


def load_atmosphere_lut(path, *, model=None, aerosol=None, settings=None) -> AtmosphereLUT | None:
    """Read a stream-engine SMLUT001 binary or v1/v2 CSV LUT on the host and select a static model/aerosol pair.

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
    file_path = Path(path)
    if not file_path.exists() and file_path.suffix.lower() == ".csv":
        bin_fallback = file_path.with_suffix(".bin")
        if bin_fallback.exists():
            file_path = bin_fallback
    try:
        raw = file_path.read_bytes()
    except OSError:
        return None
    if raw[:8] == b"SMLUT001":
        # 2026-12-15：损坏/截断的二进制表按文档约定返回 None（原先抛 struct.error / ValueError）
        import struct
        try:
            return _load_binary_atmosphere_lut(raw, model, aerosol)
        except (ValueError, IndexError, UnicodeDecodeError, struct.error):
            return None
    for line in raw.decode("utf-8-sig").splitlines():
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
    # 2026-12-15：传感器高度先限到 ≥ 0（C++ atmosphere_lut_core.h sample：altitude = max(0, altitudeKm)）
    alt = jnp.maximum(alt, 0.0)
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
    tau = jnp.where(total > 0.0, jnp.clip(tau, 0.0, 1.0), 1.0)
    path_rad = jnp.maximum(path_rad, 0.0)
    # 2026-12-15：轴外处理，与 C++ 唯一实现 atmosphere_lut_core.h:352-367 同一公式（三维与像元共用）
    tau, path_rad = _off_axis(lut, tau, path_rad, alt, jnp.abs(zen), total > 0.0, s)
    return AtmosphereCorrection(tau, path_rad)


def _off_axis(lut, tau, path_rad, altitude, zenith, sampled, s):
    """Extrapolate beyond the LUT's largest zenith node and below its lowest altitude node (atmosphere_lut_core.h).

    Zenith above the last node z_max (< 85°): T = T_max^(cos z_max / cos min(z, 85°)) (air-mass scaling) and the path
    radiance scales by (1 − T)/(1 − T_max). Altitude below the first node a_min (> 0): linear along the path towards
    no atmosphere at 0 km, T = 1 − f(1 − T), L = f·L with f = altitude / a_min.
    """
    cap = s["param.atmosphere.zenith_extrapolation_max_deg"]
    z_max = lut.zenith_deg[-1]
    a_min = lut.altitude_km[0]
    finite_zenith = jnp.where(jnp.isfinite(zenith), zenith, 0.0)
    extrapolate = sampled & (finite_zenith > z_max) & (z_max < cap) & (tau > 0.0) & (tau < 1.0)
    safe_tau = jnp.where(extrapolate, tau, 0.5)
    ratio = jnp.cos(jnp.deg2rad(z_max)) / jnp.cos(jnp.deg2rad(jnp.minimum(jnp.where(extrapolate, finite_zenith, 0.0), cap)))
    stretched = safe_tau ** ratio
    path_rad = jnp.where(extrapolate, path_rad * (1.0 - stretched) / (1.0 - safe_tau), path_rad)
    tau = jnp.where(extrapolate, stretched, tau)
    finite_altitude = jnp.where(jnp.isfinite(altitude), altitude, a_min)
    low = sampled & (finite_altitude < a_min) & (a_min > 0.0)
    fraction = jnp.where(low, finite_altitude / jnp.where(a_min > 0.0, a_min, 1.0), 1.0)
    tau = jnp.where(low, 1.0 - fraction * (1.0 - tau), tau)
    path_rad = jnp.where(low, path_rad * fraction, path_rad)
    return tau, path_rad


def sample_atmosphere_lut(lut, wavelength_nm, sensor_altitude_km, view_zenith_deg, *, water_vapor_cm=None,
                          visibility_km=None, enabled=True, variant="hs", settings=None):
    """Interpolate wavelength and the four state axes, renormalizing available corners.

    Inputs broadcast. Altitude and visibility are in km, zenith in degrees,
    and water-vapour column depth in cm. Disabled or unsupported samples
    receive unit transmittance and zero path radiance.
    """
    if variant == "hs" and settings is None:
        settings = default_settings("fe")
    # 2026-12-15：像元 TOA（variant="st"）与三维共用同一采样（C++ atmosphere_lut_core.h 唯一实现）
    s = resolve(variant, settings, ("hs", "st"), "sample_atmosphere_lut")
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


# ---------------------------------------------------------------------------------------------------------------------
# 2026-12-15：大气参数取值范围（全项目统一）与像元引擎 TOA（PixelRT / PixelEB，C++ imaging/image.cpp “大气 TOA”段）
# ---------------------------------------------------------------------------------------------------------------------
def atmosphere_state(config, *, settings=None, where="atmosphere"):
    """Return ``(water_vapor_cm, visibility_km)`` from an ``atmosphere`` block, within the unified ranges.

    2026-12-15：waterVapor ∈ [param.atmosphere.water_vapor_min, _max]（0–20 g cm⁻²）、visibility ∈
    [visibility_min, visibility_max]（0.5–200 km），与 C++ config.cpp:842-843 的 std::clamp 及 JS 同值；
    范围外截断、非数值取缺省（2 g cm⁻²、23 km），都给出警告（健壮优先）。所有引擎入口只从这里取这两个量。
    """
    s = default_settings("st") if settings is None else settings
    p = s.section("param.atmosphere")
    config = config or {}
    result = []
    for key, default, low, high, unit in (
            ("waterVapor", p["water_vapor_default"], p["water_vapor_min"], p["water_vapor_max"], "g cm-2"),
            ("visibility", p["visibility_default"], p["visibility_min"], p["visibility_max"], "km")):
        raw = config.get(key)
        try:
            value = float(default if raw is None else raw)
        except (TypeError, ValueError):
            value = math.nan
        if isinstance(raw, bool) or not math.isfinite(value):
            warnings.warn(f"{where}.{key} = {raw!r} is not a number; using {default} {unit}", UserWarning, stacklevel=2)
            value = float(default)
        elif not low <= value <= high:
            clipped = min(max(value, low), high)
            warnings.warn(f"{where}.{key} = {value:g} {unit} is outside [{low:g}, {high:g}]; clamped to {clipped:g}",
                          UserWarning, stacklevel=2)
            value = clipped
        result.append(value)
    return tuple(result)


class PixelAtmosphereTables(NamedTuple):
    """Band transmittance / path radiance tabulated at integer zenith 0–90° (C++ image.cpp:2694-2757).

    ``optical_down`` uses the LUT's top altitude node (the whole column, solar path), ``optical_up`` and the
    thermal tables the sensor altitude. Optical tables are band-weighted means of T, clamped to [0, 1].
    ``thermal_covered`` is False for bands whose centre lies outside the LUT's 350–14000 nm.
    """
    optical_down: np.ndarray
    optical_up: np.ndarray
    thermal_transmittance: np.ndarray
    thermal_path_radiance: np.ndarray
    thermal_covered: np.ndarray
    upward_top_km: float


def pixel_atmosphere_tables(lut, optical_weights=None, thermal_wavelength_nm=(), *, sensor_altitude_m,
                            water_vapor_cm, visibility_km, settings=None, chunk=8) -> PixelAtmosphereTables:
    """Tabulate the pixel engine's per-band atmosphere at zenith 0, 1, …, 90° with :func:`sample_atmosphere_lut`.

    ``optical_weights`` [band, wavelength] are the normalized band weights on the 1 nm grid starting at
    ``param.spectral.first_nm``; T is averaged with them as in C++ (Σ w·T, clamped to [0, 1]). Thermal bands are
    monochromatic at their centre [nm]. The sensor altitude [m] sets the upward path; the downward (solar)
    optical path uses the top altitude node of the LUT. Water vapour and visibility should come from
    :func:`atmosphere_state`.
    """
    s = default_settings("st") if settings is None else settings
    if lut is None:
        raise ValueError("pixel atmosphere tables need a loaded LUT (load_atmosphere_lut returned None)")
    p = s.section("param.atmosphere")
    zenith = jnp.arange(91, dtype=float)
    up_km = max(0.0, float(sensor_altitude_m)) / 1000.0
    top_km = float(np.asarray(lut.altitude_km)[-1])

    sampler = jax.jit(lambda wave, altitude: _sample_atmosphere_lut(
        lut, wave[:, None], altitude, zenith[None, :], water_vapor_cm, visibility_km, True, s))

    def sample(wavelengths, altitude):
        """T and L_path [wavelength, zenith] in fixed-size chunks (one compilation)."""
        wavelengths = np.asarray(wavelengths, dtype=float)
        tau = np.empty((wavelengths.size, 91))
        path = np.empty((wavelengths.size, 91))
        for begin in range(0, wavelengths.size, chunk):
            part = wavelengths[begin:begin + chunk]
            padded = np.pad(part, (0, chunk - part.size), mode="edge")
            result = sampler(jnp.asarray(padded), altitude)
            tau[begin:begin + part.size] = np.asarray(result.transmittance)[:part.size]
            path[begin:begin + part.size] = np.asarray(result.path_radiance)[:part.size]
        return tau, path

    empty = np.zeros((0, 91))
    down = up = empty
    if optical_weights is not None and np.size(optical_weights):
        weights = np.asarray(optical_weights, dtype=float)
        used = np.flatnonzero(np.any(weights > 0.0, axis=0))
        wavelengths = s["param.spectral.first_nm"] + used
        t_up, _ = sample(wavelengths, up_km)
        t_down, _ = sample(wavelengths, top_km)
        up = np.clip(weights[:, used] @ t_up, 0.0, 1.0)
        down = np.clip(weights[:, used] @ t_down, 0.0, 1.0)
    thermal = np.asarray(thermal_wavelength_nm, dtype=float).reshape(-1)
    covered = (thermal >= p["lut_wavelength_min_nm"]) & (thermal <= p["lut_wavelength_max_nm"])
    t_thermal, l_thermal = sample(thermal, up_km) if thermal.size else (empty, empty)
    return PixelAtmosphereTables(down, up, t_thermal, l_thermal, covered, min(up_km, top_km))


def _interp_zenith(table, zenith):
    """C++ interpZenith: z = clamp(|zenith|, 0, 90), linear between integer-degree nodes. Returns [..., band]."""
    table = jnp.asarray(table)
    z = jnp.clip(jnp.abs(jnp.where(jnp.isfinite(zenith), zenith, 0.0)), 0.0, 90.0)
    lower = jnp.minimum(jnp.floor(z).astype(jnp.int32), 89)
    fraction = z - lower
    values = table[:, lower] * (1.0 - fraction) + table[:, lower + 1] * fraction
    return jnp.moveaxis(values, 0, -1)


def pixel_optical_toa(reflectance, sun_zenith_deg, view_zenith_deg, tables: PixelAtmosphereTables):
    """Approximate optical TOA reflectance [pixel, band] = TOC · T_down(SZA) · T_up(VZA) (C++ image.cpp:2714-2730).

    Only gaseous / extinction attenuation: the bundled LUT has no path reflectance or spherical albedo (the
    user-accepted approximation). NaN where the TOC value or either angle is not finite.
    """
    reflectance = jnp.asarray(reflectance)
    sun, view = jnp.asarray(sun_zenith_deg), jnp.asarray(view_zenith_deg)
    toa = reflectance * _interp_zenith(tables.optical_down, sun) * _interp_zenith(tables.optical_up, view)
    valid = jnp.isfinite(reflectance) & jnp.isfinite(sun)[..., None] & jnp.isfinite(view)[..., None]
    return jnp.where(valid, toa, jnp.nan)


def pixel_thermal_toa(brightness_temperature, view_zenith_deg, wavelength_nm, tables: PixelAtmosphereTables, *,
                      settings=None):
    """TOA brightness temperature [pixel, band] = invPlanck(B(T_toc)·T_up(VZA) + L_path(VZA)) (C++ image.cpp:2760-2779).

    Bands outside the LUT's 350–14000 nm, non-finite or non-positive TOC brightness and non-finite VZA give NaN.
    """
    s = default_settings("st") if settings is None else settings
    bt = jnp.asarray(brightness_temperature)
    view = jnp.asarray(view_zenith_deg)
    wave = jnp.asarray(wavelength_nm)
    valid = (jnp.isfinite(bt) & (bt > 0.0) & jnp.isfinite(view)[..., None] & jnp.asarray(tables.thermal_covered))
    radiance = planck(jnp.where(valid, bt, 300.0), wave, variant="st", settings=s)
    radiance = radiance * _interp_zenith(tables.thermal_transmittance, view) + _interp_zenith(tables.thermal_path_radiance, view)
    toa = inverse_planck(radiance, wave, variant="st", settings=s)
    return jnp.where(valid & jnp.isfinite(toa), toa, jnp.nan)
