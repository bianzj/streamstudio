"""Overpass forcing and background flux products from the PixelEB solution."""
import jax.numpy as jnp

from streamjax.aero.resistance import canopy
from streamjax.forcing.air_state import air_state


FORCING_NAMES = ("air temperature", "vapour pressure", "surface pressure", "wind speed",
                 "downward shortwave, horizontal", "downward longwave", "soil moisture")
FORCING_UNITS = ("K", "hPa", "hPa", "m s-1", "W m-2", "W m-2", "m3 m-3")
FLUX_NAMES = ("net radiation", "sensible heat", "latent heat", "ground heat", "iterations", "converged",
              "Obukhov length", "friction velocity", "stability converged", "energy balance residual",
              "stability residual", "stability limited", "gustiness residual", "air density",
              "aerodynamic roughness length", "aerodynamic displacement", "aerodynamic canopy weight",
              "shortwave partition limited")
FLUX_UNITS = ("W m-2",)*4 + ("1", "1", "m", "m s-1", "1", "W m-2", "m-1", "1", "W m-2", "kg m-3", "m", "m", "1", "1")


def flux_products(result, surface, forcing, limited, has_ice, settings):
    """Build one pixel’s band vector from the final weather node in FLUX_NAMES order, appending ice
    melt flux when requested.
    """
    state = result.state
    diag = result.nodes.diagnostics
    t, e, p, wind = (field[-1] for field in forcing[:4])
    density = air_state(t, p, e, variant="st", settings=settings).density
    aero = canopy(surface.reference_height, wind, surface.height, surface.lai, surface.leaf_width, state.inverse_l,
                  variant="st", heat_roughness_kb=surface.heat_roughness_kb, settings=settings)
    obukhov = jnp.where(state.inverse_l != 0, 1.0 / state.inverse_l, jnp.nan)
    values = (diag.net_radiation[-1], diag.sensible[-1], diag.latent[-1], diag.ground[-1], diag.iterations[-1],
              diag.converged[-1], obukhov, diag.friction_velocity[-1], diag.stability_converged[-1],
              diag.residual[-1], diag.stability_residual[-1], diag.stability_limited[-1], diag.gust_residual[-1],
              density, aero.roughness, aero.displacement, aero.canopy_weight, limited)
    if has_ice:
        values += (jnp.where(surface.temperature_cap > 0., diag.melt_flux[-1], jnp.nan),)
    return jnp.asarray(values)
