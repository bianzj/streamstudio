"""Resolve stream-engine material samples and STREAM energy-balance spectra."""
from typing import NamedTuple

import jax.numpy as jnp

from streamjax.core.settings import default_settings, resolve
from streamjax.forcing.spectral_bins import SpectralWindows, _grid, bin_spectrum
from streamjax.optics.liberty import liberty, liberty_resampled
from streamjax.optics.prospect import prospect
from streamjax.optics.soil import bsm, normalise_smc, tir


class MaterialSpectra(NamedTuple):
    """STREAM optical fractions on the shared energy-balance spectral windows."""
    leaf_reflectance: jnp.ndarray
    leaf_transmittance: jnp.ndarray
    ground_reflectance: jnp.ndarray
    windows: SpectralWindows | None = None


class HiStreamMaterial(NamedTuple):
    """Inputs for one material, with optional sampled spectra and TIR properties."""
    wavelengths_nm: jnp.ndarray | None = None
    reflectance: jnp.ndarray | None = None
    transmittance: jnp.ndarray | None = None
    parameters: jnp.ndarray | None = None
    tir_reflectance: float | None = None
    tir_transmittance: float | None = None
    wet_tir_reflectance: float | None = None
    specular_enabled: bool = False
    specular_fraction: float | None = None
    specular_roughness: float | None = None


class ResolvedSpectralMaterial(NamedTuple):
    """Per-wavelength optical fractions and specular settings on the requested grid."""
    reflectance: jnp.ndarray
    transmittance: jnp.ndarray
    specular_fraction: jnp.ndarray
    specular_roughness: jnp.ndarray


def resolve_spectral_material(material: HiStreamMaterial, wavelength_nm, *, kind="custom", table=None,
                              variant="hs", settings=None, liberty_tables=None) -> ResolvedSpectralMaterial:
    """Resolve a stream-engine material's optical properties on the requested nm grid.

    ``custom`` and ``imported`` take prepared wavelength, reflectance and
    transmittance arrays, with increasing wavelengths. ``prospect`` takes
    [N, Cab, Cw, Cdm, Cs] and ``bsm`` takes [B, lat, lon, SMC], both with an
    optics table. ``liberty`` takes the nine needle parameters and its own table.
    BSM accepts fractional or legacy percent moisture. Above the configured
    TIR boundary, materials use their flat TIR properties. BSM additionally
    adjusts TIR reflectance for moisture.
    Treat the material kind and structure as static when tracing.
    """
    if variant == "hs" and settings is None:
        settings = default_settings("fe")
    s = resolve(variant, settings, ("hs",), "resolve_spectral_material")
    target = jnp.asarray(wavelength_nm)
    source, rho, tau = material.wavelengths_nm, material.reflectance, material.transmittance
    if kind == "liberty":
        if liberty_tables is None or material.parameters is None:
            raise ValueError("stream-engine LIBERTY requires parameters and optical tables")
        source = liberty_tables.wavelength_nm
        rho, tau = liberty(material.parameters, liberty_tables)
    elif kind in ("prospect", "bsm"):
        if table is None or material.parameters is None:
            raise ValueError(f"stream-engine {kind} material requires parameters and optical tables")
        params = jnp.asarray(material.parameters)
        params = params.astype(jnp.result_type(params, float))
        source = table.wl
        if kind == "prospect":
            if params.shape != (5,):
                raise ValueError("stream-engine PROSPECT requires [N, Cab, Cw, Cdm, Cs]")
            rho, tau = prospect(params, table, variant=variant, settings=s)
        else:
            if params.shape != (4,):
                raise ValueError("stream-engine BSM requires [B, lat, lon, SMC]")
            moisture = normalise_smc(params[3], variant=variant, settings=s)
            rho = bsm(params.at[3].set(moisture), table, variant=variant, settings=s)
            tau = jnp.zeros_like(rho)
    elif kind not in ("custom", "imported"):
        raise ValueError(f"Unknown stream-engine material kind: {kind!r}")

    default_rho = s["param.spectral.material_reflectance_default"]
    default_tau = s["param.spectral.material_transmittance_default"]
    rho = _resample_material(source, rho, target, default_rho)
    tau = jnp.minimum(_resample_material(source, tau, target, default_tau), 1.0 - rho)
    rho_tir = _bounded_material(material.tir_reflectance, s["param.spectral.material_tir_reflectance_default"])
    tau_tir = _bounded_material(material.tir_transmittance, default_tau)
    if kind == "bsm":
        wet = material.wet_tir_reflectance
        wet = -1.0 if wet is None else jnp.where(jnp.isfinite(wet), wet, -1.0)
        moisture = jnp.where(jnp.isfinite(params[3]), params[3], 0.0)
        rho_tir = tir(moisture, rho_tir, tau_tir, wet, variant=variant, settings=s)
    is_tir = target > s["param.spectral.material_tir_start_nm"]
    fraction = material.specular_fraction
    if fraction is None:
        fraction = s["param.spectral.material_specular_fraction_default"]
    default_roughness = s["param.spectral.material_specular_roughness_default"]
    roughness = default_roughness if material.specular_roughness is None else material.specular_roughness
    return ResolvedSpectralMaterial(
        jnp.where(is_tir, rho_tir, rho),
        jnp.where(is_tir, jnp.minimum(tau_tir, 1.0 - rho_tir), tau),
        jnp.where(~is_tir & jnp.asarray(material.specular_enabled), fraction, 0.0),
        jnp.where(is_tir, default_roughness, roughness),
    )


def _resample_material(source, values, target, fallback):
    """Interpolate the paired samples or fill the requested grid with the fallback."""
    if source is None or values is None:
        return jnp.full(target.shape, fallback, dtype=jnp.result_type(target, float))
    source, values = jnp.atleast_1d(jnp.asarray(source)), jnp.atleast_1d(jnp.asarray(values))
    if source.ndim != 1 or values.ndim != 1:
        raise ValueError("A stream-engine material spectrum must have a single wavelength axis")
    count = min(source.size, values.size)
    if count == 0:
        return jnp.full(target.shape, fallback, dtype=jnp.result_type(target, float))
    return _bounded_material(jnp.interp(target, source[:count], values[:count]), fallback)


def _bounded_material(value, fallback):
    """Use the fallback for missing values and bound finite optical fractions."""
    return fallback if value is None else jnp.clip(jnp.where(jnp.isfinite(value), value, fallback), 0.0, 1.0)


def resolve_material(leaf_params, soil_params, table, *, ground_kind="soil", ground_reflectance=None,
                     soil_moisture=None, width=None, mode="exact", variant="st", settings=None, liberty_tables=None):
    """Resolve one vegetation class's leaf and ground spectra on the shared solar bins.

    Leaf parameters are PROSPECT's ``[N, Cab, Cw, Cdm, Cs]`` unless ``liberty_tables``
    supplies the tables for the nine LIBERTY parameters. Keep this choice static when tracing.
    Soil parameters are ``[B, lat, lon]``.
    The engine mode uses the native moisture lookup step. Exact mode evaluates BSM at
    the continuous water content. A flat ground uses the class reflectance in every bin.
    The result carries the half-open wavelength windows for use with the matching solar bins.
    """
    s = resolve(variant, settings, ("st",), "resolve_material")
    if mode not in ("engine", "exact"):
        raise ValueError("Material mode must be 'engine' or 'exact'")
    first_nm, _, length, windows = _grid(width, s)
    if liberty_tables is None:
        rho, tau = prospect(jnp.asarray(leaf_params), table, variant=variant, settings=s)
    else:
        rho, tau = liberty_resampled(leaf_params, liberty_tables, first_nm + jnp.arange(length))
    rho = bin_spectrum(rho, width=width, variant=variant, settings=s)
    tau = bin_spectrum(tau, width=width, variant=variant, settings=s)
    if ground_kind == "flat":
        flat = s["param.class_defaults.flat_ground_reflectance"] if ground_reflectance is None else ground_reflectance
        return MaterialSpectra(rho, tau, jnp.full_like(rho, flat), windows)
    if ground_kind != "soil" or soil_params is None:
        raise ValueError("Ground kind must be 'flat' or 'soil' with soil parameters")
    default = s["param.class_defaults.default_soil_moisture"]
    moisture = default if soil_moisture is None else jnp.where(jnp.isfinite(soil_moisture), soil_moisture, default)
    if mode == "engine":
        steps = s["param.spectral.soil_moisture_steps"]
        scaled = jnp.clip(jnp.asarray(moisture, dtype=jnp.float32), 0.0, 1.0) * steps
        moisture = jnp.floor(scaled.astype(table.nr.dtype) + 0.5).astype(jnp.float32) / steps
    spectrum = bsm(jnp.stack((*soil_params, moisture)), table, variant=variant, settings=s)
    ground = bin_spectrum(spectrum, width=width, variant=variant, settings=s)
    return MaterialSpectra(rho, tau, ground, windows)


def optical_material(leaf_params, soil_params, optical_table, *, ground_kind="soil", ground_reflectance=None,
                     soil_moisture=None, width=None, mode="exact", variant="st", settings=None, liberty_tables=None):
    """2026-12-15：像元光学成像网格（400–2500 nm，1 nm）上的叶片与地面光谱，供多光谱 / 高光谱波段权重使用。

    与 :func:`resolve_material` 同样的叶片（PROSPECT 5 / 7 参数或 LIBERTY）、BSM 土壤（engine 模式按原生含水量档）
    与平地面规则，只是不分档、不截到 2400 nm：``optical_table`` 是 ``make_tables(..., optical_grid=True)`` 的外延表
    （C++ image.cpp 用 extendOptCoeffToOpticalGrid 后的系数）。``width`` 只为与 :func:`resolve_material` 同签名，不使用。
    """
    s = resolve(variant, settings, ("st",), "optical_material")
    if mode not in ("engine", "exact"):
        raise ValueError("Material mode must be 'engine' or 'exact'")
    first_nm = s["param.spectral.first_nm"]
    length = optical_table.nr.shape[-1]
    if liberty_tables is None:
        rho, tau = prospect(jnp.asarray(leaf_params), optical_table, variant=variant, settings=s)
    else:
        rho, tau = liberty_resampled(leaf_params, liberty_tables, first_nm + jnp.arange(length))
    if ground_kind == "flat":
        flat = s["param.class_defaults.flat_ground_reflectance"] if ground_reflectance is None else ground_reflectance
        return MaterialSpectra(rho, tau, jnp.full_like(rho, flat), None)
    if ground_kind != "soil" or soil_params is None:
        raise ValueError("Ground kind must be 'flat' or 'soil' with soil parameters")
    default = s["param.class_defaults.default_soil_moisture"]
    moisture = default if soil_moisture is None else jnp.where(jnp.isfinite(soil_moisture), soil_moisture, default)
    if mode == "engine":
        steps = s["param.spectral.soil_moisture_steps"]
        scaled = jnp.clip(jnp.asarray(moisture, dtype=jnp.float32), 0.0, 1.0) * steps
        moisture = jnp.floor(scaled.astype(optical_table.nr.dtype) + 0.5).astype(jnp.float32) / steps
    ground = bsm(jnp.stack((*soil_params, moisture)), optical_table, variant=variant, settings=s)
    return MaterialSpectra(rho, tau, ground, None)
