"""Longwave optics (``optics.longwave``), JAX.

Entry functions (``optics.longwave@fe``; sources ``H:shader/faceteb/energy.comp:79-86``, ``H:src/facetrt/facetrtcore.cpp:1855-1889``):

* :func:`emissivity`  eps = clip(1 - rho_tir - tau_tir, 0, 1), the longwave absorptivity that the whole energy balance uses.
* :func:`emission`    emitted longwave of a side, the radiosity source term: ``eps sigma (w Tsun^4 + (1 - w) Tshade^4)``, each
  temperature clamped to ``[limit.emission_temperature_min, limit.emission_temperature_max]`` (1 and 1000 K) before the fourth power.

Settings: ``const.stefan_boltzmann``, ``limit.emission_temperature_min`` / ``_max``,
``limit.emissivity_min`` / ``_max``. Kinks: the clip of ``emissivity`` and the
clamps of ``emission`` have zero one-sided slopes outside their ranges. stream-engine shares the hemispherical formula.
Its host emission path first bounds the individual reflectance and transmittance, as in ``makeEnergyLongwaveOptics``.
``emissivity(variant="st")`` uses the STREAM thermal imaging limits. Its energy balance takes the broadband leaf
emissivity as an independent input.
"""
from __future__ import annotations

import jax.numpy as jnp

from streamjax.core.settings import default_settings, resolve


def emissivity(rho_tir, tau_tir, *, variant="fe", settings=None):
    """Bound 1 - rho - tau to the selected engine's longwave emissivity interval."""
    if variant == "hs" and settings is None:
        settings = default_settings("fe")
    s = resolve(variant, settings, ("fe", "hs", "st"), "emissivity")
    return _bounded_emissivity(rho_tir, tau_tir, s)


# 由热红外反射率和透射率的余量求发射率并限幅。
def _bounded_emissivity(rho_tir, tau_tir, s):
    return jnp.clip(1.0 - rho_tir - tau_tir, s["limit.emissivity_min"], s["limit.emissivity_max"])


def emission(rho_tir, tau_tir, temperature_sunlit, temperature_shaded, sunlit_fraction, *, variant="fe", settings=None):
    """Emitted longwave (W m-2) of one side: eps sigma (w Tsun^4 + (1 - w) Tshade^4), temperatures clamped for the fourth power."""
    if variant == "hs" and settings is None:
        settings = default_settings("fe")
    s = resolve(variant, settings, ("fe", "hs"), "emission")
    if variant == "hs":
        rho_tir = jnp.clip(rho_tir, 0.0, 1.0)
        tau_tir = jnp.clip(tau_tir, 0.0, 1.0 - rho_tir)
    return _emission_fe(rho_tir, tau_tir, temperature_sunlit, temperature_shaded, sunlit_fraction, s)


def _emission_fe(rho_tir, tau_tir, temperature_sunlit, temperature_shaded, sunlit_fraction, s):
    """Weight the bounded sunlit and shaded blackbody exitances by area."""
    lo, hi = s["limit.emission_temperature_min"], s["limit.emission_temperature_max"]
    w = sunlit_fraction
    return (_bounded_emissivity(rho_tir, tau_tir, s) * s["const.stefan_boltzmann"]
            * (w * jnp.clip(temperature_sunlit, lo, hi) ** 4 + (1.0 - w) * jnp.clip(temperature_shaded, lo, hi) ** 4))
