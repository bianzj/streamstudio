"""Soil optics (``optics.soil.*``), JAX.

Entry functions:

* :func:`bsm`   ``optics.soil.bsm``: BSM soil reflectance (Brightness-Shape-Moisture, ``[B, lat, lon, SMC]``),
  ``H:src/base/compo.cpp:603-``. Batched: :func:`bsm_batch`.
* :func:`tir`   ``optics.soil.tir``: thermal-infrared reflectance of a BSM soil at a water content
  (``soiloptics::tirReflectance``, ``H:src/base/soil_tir_emissivity.h:54-90``). Former name
  ``diffinv.optics.soil_tir_reflectance``.
* :func:`normalise_smc`: the engine's SMC convention (values above 1 are percent, result clamped to [0, 1]).

``SMC`` is a fraction (0..1); lat / lon in degrees. Settings: ``const.pi_engine``, ``param.bsm.*`` (dry threshold, SMC peak),
``param.soil_tir.*`` and ``param.soil.tir_reflectance_default``.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from streamjax.core.settings import VARIANTS, check_variant, resolve

BSM_NAMES = ("B", "lat", "lon", "SMC")


def normalise_smc(smc, *, variant="fe", settings=None):
    """Engine convention: values above 1 are percent. Result is clamped to [0, 1]."""
    check_variant(variant, VARIANTS, "normalise_smc")
    smc = jnp.where(smc > 1.0, smc / 100.0, smc)
    return jnp.clip(smc, 0.0, 1.0)


def bsm(params, tab, *, variant="fe", settings=None):
    """BSM soil reflectance. ``params = [B, lat, lon, SMC]`` -> reflectance (nλ,).

    ``SMC`` is a volumetric fraction (values above 1 are percent). All engines use the SCOPE soilwat water-film
    mixture (k = 1..6 Poisson films, two-way film transmittance) with SMC clipped to [0.05, 0.55] (规范 §1.12).
    """
    s = resolve(variant, settings, VARIANTS, "bsm")
    # 2026-12-08 公式统一（规范 §1.12）：SCOPE soilwat（st optics.cpp）为唯一实现，fe/ve 不再用旧闭式（单程 tw、Radd 不含 tw）
    return _bsm_st(params, tab, s)


def _dry_spectrum(params, tab, pi_engine):
    """Resolve dry BSM reflectance from brightness and two shape angles in degrees."""
    B, lat, lon = params[0], params[1], params[2]
    rd = pi_engine / 180.0
    f1 = B * jnp.sin(lat * rd)
    f2 = B * jnp.cos(lat * rd) * jnp.sin(lon * rd)
    f3 = B * jnp.cos(lat * rd) * jnp.cos(lon * rd)
    return tab.gsv1 * f1 + tab.gsv2 * f2 + tab.gsv3 * f3


def _bsm_hs(params, tab, pi_engine, dry_threshold, smc_peak):
    """Former stream-engine closed form (one-way tw, Radd without tw). 2026-12-08 公式统一（规范 §1.12）后不再被
    :func:`bsm` 调用，只保留作旧结果对照。"""
    """Mix dry and wetted soil reflectance on the native stream-engine spectral grid."""
    rdry = _dry_spectrum(params, tab, pi_engine)
    smc = jnp.clip(params[3], 0.0, 1.0)
    mu = (smc - dry_threshold) / smc_peak
    wet = mu > 0
    mu_s = jnp.where(wet, mu, 1.0)                     # safe value for the dry branch

    rbac = 1 - (1 - rdry) * (rdry * tab.ratio_tav + 1 - rdry)
    radd = (1 - tab.rw) * (1 - tab.p) * rbac / (1 - tab.p * rbac)
    fdry = jnp.exp(-mu_s)
    fmul = (jnp.exp(tab.tw * mu_s) - 1) * fdry
    rwet = rdry * fdry + tab.rw * (1 - fdry) + radd * fmul
    return jnp.where(wet, rwet, rdry)


def _bsm_st(params, tab, s):
    """Sum STREAM's truncated film mixture over the shared solar grid."""
    dry = _dry_spectrum(params, tab, s["const.pi_engine"])
    dry_threshold = s["param.bsm.dry_threshold"]
    smc = jnp.where(params[3] > 1.0, params[3] / 100.0, params[3])
    moisture = jnp.clip(smc, dry_threshold, s["param.bsm.wet_threshold"])
    mu = (moisture - dry_threshold) / s["param.bsm.smc_peak"]
    back = 1.0 - (1.0 - dry) * (dry * tab.ratio_tav + 1.0 - dry)

    weight = jnp.exp(-mu)
    total = dry * weight
    for films in range(1, s["param.bsm.max_films"] + 1):
        weight = weight * (mu / films)
        transmittance = tab.tw ** (2 * films)
        round_trip = transmittance * back
        wet = tab.rw + (1.0 - tab.rw) * (1.0 - tab.p) * round_trip / (1.0 - tab.p * round_trip)
        total = total + weight * wet
    return jnp.where(mu <= 0.0, dry, total)


def bsm_batch(params, tab, *, variant="fe", settings=None):
    """Evaluate one BSM parameter vector per row, sharing tables and settings."""
    return jax.vmap(lambda row: bsm(row, tab, variant=variant, settings=settings))(params)


def tir(smc, refl_tir=None, tau_tir=None, refl_tir_wet=None, *, variant="fe", settings=None,
        dry_emissivity=None, wet_emissivity=None):
    """Moisture-adjusted soil TIR optics.

    stream-engine returns reflectance. The engine derives emissivity as
    ``1 - reflectance - transmittance``, so this is the link from
    the BSM water content to every temperature / thermal-radiance observation. ``smc`` follows the same
    convention as the engine (>1 means percent). ``refl_tir=None`` is ``param.soil.tir_reflectance_default`` (0.05);
    ``refl_tir_wet < 0`` means "dry emissivity + gain, capped". Differentiable in ``smc`` away from branch boundaries and flat below
    the dry threshold, like the visible part. STREAM takes ``dry_emissivity``
    and ``wet_emissivity`` and returns emissivity. STREAM SMC is a volumetric fraction.
    """
    s = resolve(variant, settings, VARIANTS, "tir")
    if variant == "st":
        if any(value is not None for value in (refl_tir, tau_tir, refl_tir_wet)):
            raise ValueError("STREAM tir expects dry_emissivity and wet_emissivity")
        return _tir_st(smc, dry_emissivity, wet_emissivity, s)
    if dry_emissivity is not None or wet_emissivity is not None:
        raise ValueError("stream-engine tir expects refl_tir, tau_tir and refl_tir_wet")
    tau_tir = 0.0 if tau_tir is None else tau_tir
    refl_tir_wet = -1.0 if refl_tir_wet is None else refl_tir_wet
    return _tir_hs(smc, refl_tir, tau_tir, refl_tir_wet, variant, s)


def _soil_wet_weight(smc, dry_threshold, moisture_scale):
    """Return the exponential wet-anchor weight above the dry threshold."""
    above = jnp.maximum(smc - dry_threshold, 0.0)
    return 1.0 - jnp.exp(-above / moisture_scale)


def _tir_hs(smc, refl_tir, tau_tir, refl_tir_wet, variant, s):
    """Blend the bounded dry and wet TIR reflectances for stream-engine."""
    dry_default = s["param.soil.tir_reflectance_default"]
    refl_tir = dry_default if refl_tir is None else refl_tir
    smc_dry, gain = s["param.soil_tir.dry_threshold"], s["param.soil_tir.emissivity_gain"]
    max_emissivity, scale = s["param.soil_tir.emissivity_max"], s["param.soil_tir.moisture_scale"]
    smc = normalise_smc(jnp.where(jnp.isfinite(smc), smc, 0.0), variant=variant, settings=s)
    dry = jnp.clip(jnp.where(jnp.isfinite(refl_tir), refl_tir, dry_default), 0.0, 1.0)
    tau = jnp.clip(jnp.where(jnp.isfinite(tau_tir), tau_tir, 0.0), 0.0, 1.0 - dry)
    dry_emissivity = 1.0 - dry - tau
    wet_default = 1.0 - jnp.minimum(dry_emissivity + gain, max_emissivity) - tau
    wet = jnp.where(jnp.isfinite(refl_tir_wet) & (jnp.asarray(refl_tir_wet) >= 0.0), refl_tir_wet, wet_default)
    wet = jnp.clip(wet, 0.0, 1.0 - tau)
    wet = jnp.minimum(wet, dry)                     # water can only lower the TIR reflectance
    weight = _soil_wet_weight(smc, smc_dry, scale)
    return dry + (wet - dry) * weight


def _tir_st(smc, dry_emissivity, wet_emissivity, s):
    """Blend STREAM's dry and wet TIR emissivities using fractional soil moisture."""
    default = s["param.class_defaults.soil_emissivity"]
    dry = default if dry_emissivity is None else dry_emissivity
    dry = jnp.clip(jnp.where(jnp.isfinite(dry), dry, default), 0.0, 1.0)
    gain, limit = s["param.soil_tir.emissivity_gain"], s["param.soil_tir.emissivity_max"]
    wet_default = jnp.minimum(dry + gain, limit)
    wet = wet_default if wet_emissivity is None else wet_emissivity
    wet = jnp.where(jnp.isfinite(wet) & (jnp.asarray(wet) >= 0.0), wet, wet_default)
    wet = jnp.maximum(dry, jnp.clip(wet, 0.0, 1.0))
    smc = jnp.clip(jnp.where(jnp.isfinite(smc), smc, 0.0), 0.0, 1.0)
    weight = _soil_wet_weight(smc, s["param.soil_tir.dry_threshold"], s["param.soil_tir.moisture_scale"])
    return jnp.clip(dry + (wet - dry) * weight, 0.0, 1.0)
