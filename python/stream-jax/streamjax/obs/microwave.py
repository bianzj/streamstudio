"""Differentiable passive-microwave land observation operator (Mironov -> Fresnel -> Q/H/N -> tau-omega).

Matches ``models/engine/shared/imaging/physics/microwave.h`` and ``stream_core/microwave.py``
(MWRTM-derived, MIT license) term-for-term while remaining JAX-traceable and differentiable
with respect to soil moisture, temperatures, LAI, roughness, clay fraction, omega, and b.
"""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp


DEFAULT_CLAY_FRACTION = 0.30
DEFAULT_ROUGHNESS_RMS_MM = 20.0
DEFAULT_CORRELATION_LENGTH_MM = 200.0
DEFAULT_OMEGA = 0.05
DEFAULT_B_FACTOR = 0.10
DEFAULT_VWC_PER_LAI = 0.50
DEFAULT_MAX_VWC = 5.0


class MicrowaveObservation(NamedTuple):
    """Passive microwave H/V brightness temperatures (K), rough emissivities, and VWC."""
    brightness_temperature_h: jnp.ndarray
    brightness_temperature_v: jnp.ndarray
    emissivity_h: jnp.ndarray
    emissivity_v: jnp.ndarray
    vwc: jnp.ndarray
    valid: jnp.ndarray


def qhn_q(frequency_ghz, q_override=None):
    """Return Q/H/N polarization mixing factor Q(f).

    Exact anchor values within +/-0.5 GHz of L (1.41), C (6.925), and X (10.65) GHz,
    with piecewise-linear interpolation and boundary clamping outside those windows.
    """
    if q_override is not None:
        return jnp.clip(jnp.asarray(q_override, dtype=jnp.float64), 0.0, 0.5)
    f = jnp.asarray(frequency_ghz, dtype=jnp.float64)
    interp = jnp.interp(f, jnp.array([1.41, 6.925, 10.65]), jnp.array([0.0327, 0.2783, 0.3143]))
    q = jnp.where(jnp.abs(f - 1.41) < 0.5, 0.0327, interp)
    q = jnp.where(jnp.abs(f - 6.925) < 0.5, 0.2783, q)
    q = jnp.where(jnp.abs(f - 10.65) < 0.5, 0.3143, q)
    return q


def mironov_dielectric(frequency_ghz, soil_moisture, clay_fraction=DEFAULT_CLAY_FRACTION):
    """Mironov et al. (2009) spectroscopic complex soil dielectric model."""
    f_hz = jnp.asarray(frequency_ghz, dtype=jnp.float64) * 1.0e9
    sm = jnp.asarray(soil_moisture, dtype=jnp.float64)
    clay = jnp.asarray(clay_fraction, dtype=jnp.float64)

    eps_winf = 4.9
    eps_0 = 8.854e-12
    nd = 1.634 - 0.539 * clay + 0.2748 * clay * clay
    kd = 0.03952 - 0.04038 * clay
    transition = 0.02863 + 0.30673 * clay

    def _water_nk(e0, tau, sigma):
        omega = 2.0 * jnp.pi * f_hz * tau
        delta = (e0 - eps_winf) / (1.0 + omega * omega)
        re = eps_winf + delta
        im = delta * omega + sigma / (2.0 * jnp.pi * eps_0 * f_hz)
        mag = jnp.hypot(re, im)
        return jnp.sqrt(0.5 * (mag + re)), jnp.sqrt(0.5 * (mag - re))

    nb, kb = _water_nk(
        79.8 - 85.4 * clay + 32.7 * clay * clay,
        1.062e-11 + 3.450e-12 * clay,
        0.3112 + 0.467 * clay,
    )
    nu, ku = _water_nk(100.0, 8.5e-12, 0.3631 + 1.217 * clay)
    bw = jnp.minimum(sm, transition)
    fw = jnp.maximum(sm - transition, 0.0)
    n = nd + (nb - 1.0) * bw + (nu - 1.0) * fw
    k = kd + kb * bw + ku * fw
    return (n * n - k * k) + 1j * (2.0 * n * k)


def fresnel_power_reflectivity(incidence_deg, permittivity):
    """Air-soil flat-interface Fresnel power reflectivities (Rh, Rv)."""
    rad = jnp.deg2rad(jnp.asarray(incidence_deg, dtype=jnp.float64))
    mu = jnp.cos(rad)
    root = jnp.sqrt(jnp.asarray(permittivity, dtype=jnp.complex128))
    sin_t = jnp.sin(rad) / root
    cos_t = jnp.sqrt(1.0 - sin_t * sin_t)
    rh = jnp.abs((mu - root * cos_t) / (mu + root * cos_t)) ** 2
    rv = jnp.abs((cos_t - root * mu) / (cos_t + root * mu)) ** 2
    return jnp.real(rh), jnp.real(rv)


def microwave_forward(
    soil_moisture,
    soil_temperature_k,
    canopy_temperature_k,
    lai,
    incidence_deg,
    frequency_ghz=1.41,
    *,
    clay_fraction=DEFAULT_CLAY_FRACTION,
    roughness_rms_mm=DEFAULT_ROUGHNESS_RMS_MM,
    correlation_length_mm=DEFAULT_CORRELATION_LENGTH_MM,
    omega=DEFAULT_OMEGA,
    b_factor=DEFAULT_B_FACTOR,
    vwc_per_lai=DEFAULT_VWC_PER_LAI,
    max_vwc=DEFAULT_MAX_VWC,
    q_override=None,
) -> MicrowaveObservation:
    """Evaluate passive microwave H/V brightness temperature and rough emissivity."""
    sm_raw = jnp.asarray(soil_moisture, dtype=jnp.float64)
    sm = jnp.where((sm_raw > 1.0) & (sm_raw <= 80.0), sm_raw * 0.01, sm_raw)
    ts = jnp.asarray(soil_temperature_k, dtype=jnp.float64)
    lai_arr = jnp.asarray(lai, dtype=jnp.float64)
    tc = jnp.where(lai_arr == 0.0, ts, jnp.asarray(canopy_temperature_k, dtype=jnp.float64))
    inc = jnp.asarray(incidence_deg, dtype=jnp.float64)
    freq = jnp.asarray(frequency_ghz, dtype=jnp.float64)
    clay = jnp.asarray(clay_fraction, dtype=jnp.float64)
    rms = jnp.asarray(roughness_rms_mm, dtype=jnp.float64)
    corr = jnp.asarray(correlation_length_mm, dtype=jnp.float64)
    w = jnp.asarray(omega, dtype=jnp.float64)
    b = jnp.asarray(b_factor, dtype=jnp.float64)
    vpl = jnp.asarray(vwc_per_lai, dtype=jnp.float64)
    vmax = jnp.asarray(max_vwc, dtype=jnp.float64)

    valid = (
        jnp.isfinite(sm) & (sm >= 0.0) & (sm <= 0.8)
        & jnp.isfinite(ts) & (ts >= 100.0) & (ts <= 400.0)
        & jnp.isfinite(tc) & (tc >= 100.0) & (tc <= 400.0)
        & jnp.isfinite(lai_arr) & (lai_arr >= 0.0) & (lai_arr <= 100.0)
        & jnp.isfinite(inc) & (inc >= 0.0) & (inc <= 70.0)
        & jnp.isfinite(freq) & (freq >= 0.5) & (freq <= 100.0)
        & jnp.isfinite(clay) & (clay >= 0.0) & (clay <= 1.0)
        & jnp.isfinite(rms) & (rms >= 0.0) & (rms <= 10000.0)
        & jnp.isfinite(corr) & (corr >= 0.001) & (corr <= 1000000.0)
        & jnp.isfinite(w) & (w >= 0.0) & (w <= 1.0)
        & jnp.isfinite(b) & (b >= 0.0) & (b <= 100.0)
        & jnp.isfinite(vpl) & (vpl >= 0.0) & (vpl <= 100.0)
        & jnp.isfinite(vmax) & (vmax >= 0.0) & (vmax <= 1000.0)
    )

    sm_safe = jnp.clip(jnp.where(valid, sm, 0.2), 0.0, 0.8)
    ts_safe = jnp.clip(jnp.where(valid, ts, 300.0), 100.0, 400.0)
    tc_safe = jnp.clip(jnp.where(valid, tc, 300.0), 100.0, 400.0)
    lai_safe = jnp.clip(jnp.where(valid, lai_arr, 0.0), 0.0, 100.0)
    inc_safe = jnp.clip(jnp.where(valid, inc, 40.0), 0.0, 70.0)
    freq_safe = jnp.clip(jnp.where(valid, freq, 1.41), 0.5, 100.0)
    clay_safe = jnp.clip(jnp.where(valid, clay, DEFAULT_CLAY_FRACTION), 0.0, 1.0)
    rms_safe = jnp.clip(jnp.where(valid, rms, DEFAULT_ROUGHNESS_RMS_MM), 0.0, 10000.0)
    corr_safe = jnp.clip(jnp.where(valid, corr, DEFAULT_CORRELATION_LENGTH_MM), 0.001, 1000000.0)

    q = qhn_q(freq_safe, q_override=q_override)
    mu = jnp.cos(jnp.deg2rad(inc_safe))
    eps = mironov_dielectric(freq_safe, sm_safe, clay_safe)
    rh, rv = fresnel_power_reflectivity(inc_safe, eps)
    h = 1.3972 * (rms_safe / corr_safe) ** 0.5879
    atten = jnp.exp(-h * mu * mu)
    eh = jnp.clip(1.0 - ((1.0 - q) * rh + q * rv) * atten, 0.0, 1.0)
    ev = jnp.clip(1.0 - ((1.0 - q) * rv + q * rh) * atten, 0.0, 1.0)
    vwc = jnp.minimum(lai_safe * vpl, vmax)
    gamma = jnp.exp(-b * vwc / mu)
    ve = (1.0 - w) * (1.0 - gamma)
    tb_h = (ve + ve * gamma * (1.0 - eh)) * tc_safe + eh * gamma * ts_safe
    tb_v = (ve + ve * gamma * (1.0 - ev)) * tc_safe + ev * gamma * ts_safe

    nan = jnp.nan
    return MicrowaveObservation(
        brightness_temperature_h=jnp.where(valid, tb_h, nan),
        brightness_temperature_v=jnp.where(valid, tb_v, nan),
        emissivity_h=jnp.where(valid, eh, nan),
        emissivity_v=jnp.where(valid, ev, nan),
        vwc=jnp.where(valid, vwc, nan),
        valid=valid,
    )
