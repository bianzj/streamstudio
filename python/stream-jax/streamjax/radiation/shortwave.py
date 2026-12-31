"""FacetEB spectral-window absorption and direct-beam conversion (facetrtcore.cpp:7337-7359,7557-7566)."""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from streamjax.core.settings import resolve


class ShortwaveAbsorption(NamedTuple):
    """Broadband W m-2 and PAR photon fluxes in µmol m-2 s-1, per single-side area."""
    incident_shortwave: jnp.ndarray
    transmitted_shortwave: jnp.ndarray
    absorbed_shortwave: jnp.ndarray
    incident_direct: jnp.ndarray
    absorbed_direct: jnp.ndarray
    incident_par_photons: jnp.ndarray
    absorbed_par_photons: jnp.ndarray
    absorbed_direct_par_photons: jnp.ndarray


class StateFlux(NamedTuple):
    """Point quantities for the lit and shaded portions of one side."""
    sunlit: jnp.ndarray
    shaded: jnp.ndarray


def absorption(incident, incident_direct, rho, tau, wavelength_nm, par_window, *, variant="fe",
               settings=None) -> ShortwaveAbsorption:
    """Accumulate integrated spectral windows along the final axis.

    Leading dimensions describe independent sides or batches. PAR windows are
    supplied explicitly because the engine splits spectral windows at 700 nm
    before the radiative transfer step. An empty last axis yields zero fluxes.
    """
    s = resolve(variant, settings, ("fe",), "absorption")
    return _absorption_fe(incident, incident_direct, rho, tau, wavelength_nm, par_window, s)


# 沿谱窗轴汇总各类面元短波吸收。
def _absorption_fe(incident, incident_direct, rho, tau, wavelength_nm, par_window, s):
    incident, incident_direct, rho, tau, wavelength_nm, par_window = jnp.broadcast_arrays(
        *(jnp.atleast_1d(jnp.asarray(x)) for x in (incident, incident_direct, rho, tau, wavelength_nm, par_window))
    )
    alpha = jnp.clip(1.0 - rho - tau, s["limit.shortwave_absorptance_min"], s["limit.shortwave_absorptance_max"])
    absorbed = alpha * incident
    absorbed_direct = alpha * incident_direct
    conversion = jnp.where(par_window, wavelength_nm / s["const.photon_divisor"], 0.0)
    fields = (incident, tau * incident, absorbed, incident_direct, absorbed_direct,
              incident * conversion, absorbed * conversion, absorbed_direct * conversion)
    return ShortwaveAbsorption(*(jnp.sum(field, axis=-1) for field in fields))


def state_value(total, direct, sunlit_fraction, *, variant="fe", settings=None) -> StateFlux:
    """Convert side-mean total and direct flux to conditional sunlit/shaded flux.

    Both states receive total minus direct. The lit state also receives the
    side-mean direct flux divided by its illuminated fraction above the cutoff.
    """
    s = resolve(variant, settings, ("fe",), "state_value")
    return _state_value_fe(total, direct, sunlit_fraction, s)


# 只有向阳状态叠加直射，阴影状态保留散射。
def _state_value_fe(total, direct, sunlit_fraction, s):
    direct = jnp.asarray(direct)
    diffuse = jnp.asarray(total) - direct
    sunlit_fraction = jnp.asarray(sunlit_fraction)
    has_sunlit = sunlit_fraction > s["limit.sunlit_direct_fraction_min"]
    denominator = jnp.where(has_sunlit, sunlit_fraction, 1.0)
    sunlit_direct = jnp.where(has_sunlit, direct / denominator, 0.0)
    return StateFlux(diffuse + sunlit_direct, diffuse)
