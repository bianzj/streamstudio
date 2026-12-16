"""Differentiable active-microwave (SAR backscatter sigma0) observation operator.

Matches ``models/engine/shared/imaging/physics/radar.h`` term-for-term (same constants, same
clamps) while remaining JAX-traceable and differentiable with respect to soil moisture, LAI,
roughness, Water Cloud Model parameters, water temperature and wind speed:

1. bare soil: Oh (2004) semi-empirical polarimetric model (VV / VH / HH);
2. vegetation: Water Cloud Model, sigma0_veg = A * cos(theta) * (1 - tau2),
   tau2 = exp(-2 * B * VWC / cos(theta)), VWC = min(LAI * vwc_per_lai, max_vwc);
3. open water: first-order Bragg (SPM) + low-incidence Cox-Munk quasi-specular term with the
   Klein & Swift (1977) pure-water Debye permittivity shared with the passive operator;
4. urban / impervious pixels: rough concrete dielectric surface + street-canyon dihedral uplift,
   optionally under a WCM green canopy.

Outputs are linear sigma0 (m^2 m^-2) plus dB (10 log10(max(sigma0, 1e-6))).
"""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from .microwave import DEFAULT_MAX_VWC, DEFAULT_ROUGHNESS_RMS_MM, DEFAULT_VWC_PER_LAI, fresnel_power_reflectivity

SPEED_OF_LIGHT_MS = 299792458.0
RADAR_FREQ_MIN_GHZ = 0.3
RADAR_FREQ_MAX_GHZ = 100.0  # 2026-12-15：与引擎 radar.h kRadarFreqMaxGHz 一致（>40 GHz 为外推）
RADAR_MAX_INCIDENCE_DEG = 75.0
RADAR_MIN_LINEAR = 1.0e-6

DEFAULT_RADAR_FREQ_GHZ = 5.405
DEFAULT_RADAR_RMS_MM = DEFAULT_ROUGHNESS_RMS_MM  # same soil RMS default as the passive operator (20 mm)
DEFAULT_WCM_A_CO = 0.25
DEFAULT_WCM_A_CROSS = 0.055
DEFAULT_WCM_B = 0.12
DEFAULT_RADAR_VWC_PER_LAI = DEFAULT_VWC_PER_LAI
DEFAULT_RADAR_MAX_VWC = DEFAULT_MAX_VWC
DEFAULT_WATER_WIND_MS = 4.0       # shared with the passive sea-surface operator (kDefaultWaterWindMs)
DEFAULT_WATER_SALINITY_PSU = 0.0  # kDefaultWaterSalinityPsu (inland fresh water; use 35 psu for the ocean)
VACUUM_PERMITTIVITY = 8.854e-12

BUILDING_PERMITTIVITY = 5.5 + 0.5j
URBAN_MIN_RMS_MM = 10.0
URBAN_SLOPE_VARIANCE = 0.12
URBAN_DIHEDRAL_VV = 0.18
URBAN_DIHEDRAL_HH = 0.25
URBAN_DIHEDRAL_VH = 0.04


class RadarObservation(NamedTuple):
    """Backscatter coefficients (linear and dB), two-way canopy transmissivity and VWC."""
    sigma0_vv: jnp.ndarray
    sigma0_vh: jnp.ndarray
    sigma0_hh: jnp.ndarray
    sigma0_vv_db: jnp.ndarray
    sigma0_vh_db: jnp.ndarray
    sigma0_hh_db: jnp.ndarray
    tau2: jnp.ndarray
    vwc: jnp.ndarray
    valid: jnp.ndarray


def linear_to_db(linear):
    return 10.0 * jnp.log10(jnp.maximum(linear, RADAR_MIN_LINEAR))


def radar_wavenumber(frequency_ghz):
    return 2.0 * jnp.pi * (jnp.asarray(frequency_ghz, dtype=jnp.float64) * 1.0e9) / SPEED_OF_LIGHT_MS


def cox_munk_slope_variance(wind_speed_ms):
    """Cox & Munk (1954) total mean-square sea-surface slope (``coxMunkSlopeVariance`` in microwave.h)."""
    return 0.003 + 5.12e-3 * jnp.clip(jnp.asarray(wind_speed_ms, dtype=jnp.float64), 0.0, 60.0)


def water_dielectric(frequency_ghz, water_temp_k=293.15, salinity_psu=DEFAULT_WATER_SALINITY_PSU):
    """Stogryn (1971) saline-water Debye permittivity (``waterDielectric`` in microwave.h).

    ``salinity_psu = 0`` reduces exactly to the pure-water model.
    """
    t = jnp.clip(jnp.asarray(water_temp_k, dtype=jnp.float64) - 273.15, -2.0, 60.0)
    s = jnp.clip(jnp.asarray(salinity_psu, dtype=jnp.float64), 0.0, 45.0)
    f_hz = jnp.asarray(frequency_ghz, dtype=jnp.float64) * 1.0e9
    e_inf = 4.9
    e_static = 87.74 - 0.4008 * t + 9.398e-4 * t * t - 1.410e-6 * t * t * t
    two_pi_tau = 1.1109e-10 - 3.824e-12 * t + 6.938e-14 * t * t - 5.096e-16 * t * t * t
    e_static = e_static * (1.0 + 1.613e-5 * t * s - 3.656e-3 * s + 3.210e-5 * s * s - 4.232e-7 * s * s * s)
    two_pi_tau = two_pi_tau * (1.0 + 2.282e-5 * t * s - 7.638e-4 * s - 7.760e-6 * s * s + 1.105e-8 * s * s * s)
    d = 25.0 - t
    phi = d * (2.033e-2 + 1.266e-4 * d + 2.464e-6 * d * d - s * (1.849e-5 - 2.551e-7 * d + 2.551e-8 * d * d))
    sigma25 = s * (0.18252 - 1.4619e-3 * s + 2.093e-5 * s * s - 1.282e-7 * s * s * s)
    sigma = jnp.maximum(sigma25 * jnp.exp(-phi), 0.0)
    omega_tau = two_pi_tau * f_hz
    delta = (e_static - e_inf) / (1.0 + omega_tau * omega_tau)
    ionic = sigma / (2.0 * jnp.pi * VACUUM_PERMITTIVITY * f_hz)
    return (e_inf + delta) + 1j * (delta * omega_tau + ionic)


def soil_backscatter(frequency_ghz, soil_moisture, incidence_deg, roughness_rms_mm=DEFAULT_RADAR_RMS_MM):
    """Oh (2004) bare-soil backscatter; returns linear (vv, vh, hh)."""
    sm = jnp.asarray(soil_moisture, dtype=jnp.float64)
    sm = jnp.where((sm > 1.0) & (sm <= 80.0), sm * 0.01, sm)
    deg = jnp.clip(jnp.asarray(incidence_deg, dtype=jnp.float64), 0.0, RADAR_MAX_INCIDENCE_DEG)
    rad = jnp.deg2rad(deg)
    cos_t = jnp.maximum(jnp.cos(rad), 1.0e-4)
    mv = jnp.clip(sm, 0.01, 0.60)
    ks = jnp.maximum(radar_wavenumber(frequency_ghz) * (jnp.asarray(roughness_rms_mm, dtype=jnp.float64) * 1.0e-3), 0.05)
    vh = 0.11 * mv ** 0.7 * cos_t ** 2.2 * (1.0 - jnp.exp(-0.32 * ks ** 1.8))
    q = 0.095 * (0.13 + jnp.sin(1.5 * rad)) ** 1.4 * (1.0 - jnp.exp(-1.3 * ks ** 0.9))
    p = 1.0 - (jnp.maximum(deg, 1.0e-4) / 90.0) ** (0.35 * mv ** -0.65) * jnp.exp(-0.4 * ks ** 1.4)
    vv = vh / jnp.maximum(q, 1.0e-6)
    hh = jnp.clip(p, 0.05, 1.0) * vv
    return jnp.maximum(vv, 0.0), jnp.maximum(vh, 0.0), jnp.maximum(hh, 0.0)


def water_backscatter(frequency_ghz, water_temp_k, incidence_deg, wind_speed_ms=DEFAULT_WATER_WIND_MS,
                      salinity_psu=DEFAULT_WATER_SALINITY_PSU):
    """Open-water Bragg (SPM) + Cox-Munk quasi-specular backscatter; returns linear (vv, vh, hh)."""
    deg = jnp.clip(jnp.asarray(incidence_deg, dtype=jnp.float64), 0.0, RADAR_MAX_INCIDENCE_DEG)
    rad = jnp.deg2rad(deg)
    cos_t = jnp.maximum(jnp.cos(rad), 1.0e-4)
    sin2 = jnp.sin(rad) ** 2
    wind = jnp.clip(jnp.asarray(wind_speed_ms, dtype=jnp.float64), 0.5, 30.0)
    eps = water_dielectric(frequency_ghz, water_temp_k, salinity_psu)
    sq = jnp.sqrt(eps - sin2)
    g_hh = (eps - 1.0) / ((cos_t + sq) * (cos_t + sq))
    g_vv = (eps - 1.0) * (eps * (1.0 + sin2) - sin2) / ((eps * cos_t + sq) * (eps * cos_t + sq))
    sin4 = jnp.maximum(sin2 * sin2, 1.0e-4)
    bragg_weight = sin2 / (sin2 + 0.02)
    alpha = 0.0025 * (wind / 4.0) ** 1.5
    scale = 0.25 * (cos_t ** 4 / sin4) * alpha * bragg_weight
    vv_bragg = scale * jnp.abs(g_vv) ** 2
    hh_bragg = scale * jnp.abs(g_hh) ** 2
    rh0, rv0 = fresnel_power_reflectivity(0.0, eps)
    r0 = 0.5 * (rh0 + rv0)
    slope_var = cox_munk_slope_variance(wind)  # total mean-square slope s²
    tan2 = sin2 / (cos_t * cos_t)
    spec = r0 / (slope_var * cos_t ** 4) * jnp.exp(-jnp.minimum(tan2 / slope_var, 80.0))
    vv = vv_bragg + spec
    hh = hh_bragg + spec
    vh = 0.02 * (0.5 * (vv_bragg + hh_bragg)) + 1.0e-4 * spec
    return jnp.maximum(vv, 0.0), jnp.maximum(vh, 0.0), jnp.maximum(hh, 0.0)


def dielectric_backscatter(permittivity, incidence_deg, frequency_ghz, roughness_rms_mm=5.0, slope_variance=0.08):
    """Rough dielectric (building / wood / metal) single-bounce backscatter; returns linear (vv, vh, hh)."""
    deg = jnp.clip(jnp.asarray(incidence_deg, dtype=jnp.float64), 0.0, RADAR_MAX_INCIDENCE_DEG)
    rad = jnp.deg2rad(deg)
    cos_t = jnp.maximum(jnp.cos(rad), 1.0e-4)
    rh, rv = fresnel_power_reflectivity(deg, permittivity)
    ks = jnp.maximum(radar_wavenumber(frequency_ghz) * (jnp.maximum(roughness_rms_mm, 0.0) * 1.0e-3), 0.0)
    rough = 1.0 - jnp.exp(-0.5 * ks * ks)
    s2 = jnp.maximum(slope_variance, 0.005)
    tan2 = jnp.sin(rad) ** 2 / (cos_t * cos_t)
    spec = jnp.exp(-jnp.minimum(tan2 / (2.0 * s2), 80.0)) / (2.0 * s2 * cos_t ** 4)
    diffuse = 0.35 * rough * cos_t ** 1.5
    vv = rv * (0.25 * spec + diffuse)
    hh = rh * (0.25 * spec + diffuse)
    vh = 0.08 * rough * 0.5 * (rv + rh) * cos_t ** 1.5
    return jnp.maximum(vv, 0.0), jnp.maximum(vh, 0.0), jnp.maximum(hh, 0.0)


def water_cloud(surface, lai, incidence_deg, *, wcm_a_co=DEFAULT_WCM_A_CO, wcm_a_cross=DEFAULT_WCM_A_CROSS,
                wcm_b=DEFAULT_WCM_B, vwc_per_lai=DEFAULT_RADAR_VWC_PER_LAI, max_vwc=DEFAULT_RADAR_MAX_VWC):
    """Water Cloud Model canopy over a surface (vv, vh, hh); returns (vv, vh, hh, tau2, vwc)."""
    vv_s, vh_s, hh_s = surface
    cos_t = jnp.maximum(jnp.cos(jnp.deg2rad(jnp.asarray(incidence_deg, dtype=jnp.float64))), 1.0e-4)
    vwc = jnp.minimum(jnp.asarray(lai, dtype=jnp.float64) * vwc_per_lai, max_vwc)
    tau2 = jnp.exp(-2.0 * wcm_b * vwc / cos_t)
    veg = cos_t * (1.0 - tau2)
    return (wcm_a_co * veg + tau2 * vv_s, wcm_a_cross * veg + tau2 * vh_s, wcm_a_co * veg + tau2 * hh_s, tau2, vwc)


def _observation(vv, vh, hh, tau2, vwc, valid):
    nan = jnp.nan
    return RadarObservation(
        sigma0_vv=jnp.where(valid, vv, nan),
        sigma0_vh=jnp.where(valid, vh, nan),
        sigma0_hh=jnp.where(valid, hh, nan),
        sigma0_vv_db=jnp.where(valid, linear_to_db(vv), nan),
        sigma0_vh_db=jnp.where(valid, linear_to_db(vh), nan),
        sigma0_hh_db=jnp.where(valid, linear_to_db(hh), nan),
        tau2=jnp.where(valid, tau2, nan),
        vwc=jnp.where(valid, vwc, nan),
        valid=valid,
    )


def radar_forward(
    soil_moisture,
    lai,
    incidence_deg,
    frequency_ghz=DEFAULT_RADAR_FREQ_GHZ,
    *,
    roughness_rms_mm=DEFAULT_RADAR_RMS_MM,
    wcm_a_co=DEFAULT_WCM_A_CO,
    wcm_a_cross=DEFAULT_WCM_A_CROSS,
    wcm_b=DEFAULT_WCM_B,
    vwc_per_lai=DEFAULT_RADAR_VWC_PER_LAI,
    max_vwc=DEFAULT_RADAR_MAX_VWC,
) -> RadarObservation:
    """Land (soil + vegetation) backscatter: Oh (2004) under a Water Cloud canopy (``radarLandForward``)."""
    sm = jnp.asarray(soil_moisture, dtype=jnp.float64)
    sm = jnp.where((sm > 1.0) & (sm <= 80.0), sm * 0.01, sm)
    lai_arr = jnp.asarray(lai, dtype=jnp.float64)
    inc = jnp.asarray(incidence_deg, dtype=jnp.float64)
    freq = jnp.asarray(frequency_ghz, dtype=jnp.float64)
    rms = jnp.asarray(roughness_rms_mm, dtype=jnp.float64)
    valid = (
        jnp.isfinite(sm) & (sm >= 0.0) & (sm <= 0.8)
        & jnp.isfinite(lai_arr) & (lai_arr >= 0.0) & (lai_arr <= 100.0)
        & jnp.isfinite(inc) & (inc >= 0.0) & (inc <= RADAR_MAX_INCIDENCE_DEG)
        & jnp.isfinite(freq) & (freq >= RADAR_FREQ_MIN_GHZ) & (freq <= RADAR_FREQ_MAX_GHZ)
        & jnp.isfinite(rms) & (rms >= 0.0) & (rms <= 10000.0)
    )
    sm_s = jnp.where(valid, sm, 0.2)
    lai_s = jnp.where(valid, lai_arr, 0.0)
    inc_s = jnp.where(valid, inc, 35.0)
    freq_s = jnp.where(valid, freq, DEFAULT_RADAR_FREQ_GHZ)
    rms_s = jnp.where(valid, rms, DEFAULT_RADAR_RMS_MM)
    soil = soil_backscatter(freq_s, sm_s, inc_s, rms_s)
    vv, vh, hh, tau2, vwc = water_cloud(soil, lai_s, inc_s, wcm_a_co=wcm_a_co, wcm_a_cross=wcm_a_cross,
                                        wcm_b=wcm_b, vwc_per_lai=vwc_per_lai, max_vwc=max_vwc)
    return _observation(vv, vh, hh, tau2, vwc, valid)


def radar_urban_forward(
    lai,
    incidence_deg,
    frequency_ghz=DEFAULT_RADAR_FREQ_GHZ,
    *,
    roughness_rms_mm=DEFAULT_RADAR_RMS_MM,
    wcm_a_co=DEFAULT_WCM_A_CO,
    wcm_a_cross=DEFAULT_WCM_A_CROSS,
    wcm_b=DEFAULT_WCM_B,
    vwc_per_lai=DEFAULT_RADAR_VWC_PER_LAI,
    max_vwc=DEFAULT_RADAR_MAX_VWC,
) -> RadarObservation:
    """Urban / impervious pixel backscatter (``radarUrbanForward``)."""
    inc = jnp.asarray(incidence_deg, dtype=jnp.float64)
    freq = jnp.asarray(frequency_ghz, dtype=jnp.float64)
    valid = (jnp.isfinite(inc) & (inc >= 0.0) & (inc <= RADAR_MAX_INCIDENCE_DEG)
             & jnp.isfinite(freq) & (freq >= RADAR_FREQ_MIN_GHZ) & (freq <= RADAR_FREQ_MAX_GHZ))
    inc_s = jnp.where(valid, inc, 35.0)
    freq_s = jnp.where(valid, freq, DEFAULT_RADAR_FREQ_GHZ)
    lai_arr = jnp.asarray(lai, dtype=jnp.float64)
    lai_s = jnp.where(jnp.isfinite(lai_arr), jnp.maximum(lai_arr, 0.0), 0.0)
    vv, vh, hh = dielectric_backscatter(BUILDING_PERMITTIVITY, inc_s, freq_s,
                                        jnp.maximum(roughness_rms_mm, URBAN_MIN_RMS_MM), URBAN_SLOPE_VARIANCE)
    cos_t = jnp.maximum(jnp.cos(jnp.deg2rad(inc_s)), 1.0e-4)
    base = (vv + URBAN_DIHEDRAL_VV * cos_t, vh + URBAN_DIHEDRAL_VH * cos_t, hh + URBAN_DIHEDRAL_HH * cos_t)
    vv, vh, hh, tau2, vwc = water_cloud(base, lai_s, inc_s, wcm_a_co=wcm_a_co, wcm_a_cross=wcm_a_cross,
                                        wcm_b=wcm_b, vwc_per_lai=vwc_per_lai, max_vwc=max_vwc)
    return _observation(vv, vh, hh, tau2, vwc, valid)


def radar_water_forward(water_temperature_k, incidence_deg, frequency_ghz=DEFAULT_RADAR_FREQ_GHZ,
                        wind_speed_ms=DEFAULT_WATER_WIND_MS, salinity_psu=DEFAULT_WATER_SALINITY_PSU) -> RadarObservation:
    """Open-water / sea backscatter (``radarWaterSurface``)."""
    tw = jnp.asarray(water_temperature_k, dtype=jnp.float64)
    inc = jnp.asarray(incidence_deg, dtype=jnp.float64)
    freq = jnp.asarray(frequency_ghz, dtype=jnp.float64)
    valid = (jnp.isfinite(tw) & (tw >= 250.0) & (tw <= 350.0)
             & jnp.isfinite(inc) & (inc >= 0.0) & (inc <= RADAR_MAX_INCIDENCE_DEG)
             & jnp.isfinite(freq) & (freq >= RADAR_FREQ_MIN_GHZ) & (freq <= RADAR_FREQ_MAX_GHZ))
    vv, vh, hh = water_backscatter(jnp.where(valid, freq, DEFAULT_RADAR_FREQ_GHZ), jnp.where(valid, tw, 293.15),
                                   jnp.where(valid, inc, 35.0), wind_speed_ms, salinity_psu)
    one = jnp.ones_like(vv)
    return _observation(vv, vh, hh, one, jnp.zeros_like(vv), valid)
