"""Assemble FacetEB shortwave, PAR, and PV irradiance from prepared optical windows."""
from __future__ import annotations

from typing import NamedTuple, TYPE_CHECKING

import jax.numpy as jnp

from streamjax.core.settings import resolve
from streamjax.forcing.spectral_bins import FacetWindowIrradiance, SolarBins
from streamjax.optics.window_average import WindowOptics
from streamjax.radiation.facet_graph import FacetGraph, Transfer, shortwave_transfer
from streamjax.radiation.shortwave import ShortwaveAbsorption, absorption, state_value
from streamjax.solve.node_balance import GroundEnv, LeafFacet

if TYPE_CHECKING:
    from streamjax.solve.facet_coupling import FacetBatch


class FacetShortwaveState(NamedTuple):
    """Node inputs with trailing (facet, side) and one-sided area units."""

    sw_abs: jnp.ndarray
    par: jnp.ndarray
    sw_inc: jnp.ndarray


class FacetShortwaveResult(NamedTuple):
    """Conditional state fluxes, side-mean broadband integrals and window-resolved transfer."""
    sunlit: FacetShortwaveState
    shaded: FacetShortwaveState
    broadband: ShortwaveAbsorption
    transfer: Transfer


def thermal_sunlit_fraction(ray_fraction, is_object, ground_upward_side):
    """Turn raw ray fractions (..., facet, side) into FacetEB thermal-state fractions.

    Both object sides share the sum of their illuminated fractions. Both ground
    sides carry the upward side's fraction. Use raw ray fractions for projecting
    the direct beam in facet_window_optics.
    """
    raw = jnp.asarray(ray_fraction)
    if raw.ndim < 2 or raw.shape[-1] != 2:
        raise ValueError("FacetEB ray fractions must end in (facet, 2)")
    object_fraction = jnp.clip(raw[..., 0] + raw[..., 1], 0.0, 1.0)
    upper_fraction = jnp.clip(jnp.where(jnp.asarray(ground_upward_side) == 1, raw[..., 1], raw[..., 0]), 0.0, 1.0)
    fraction = jnp.where(jnp.asarray(is_object, dtype=bool), object_fraction, upper_fraction)
    return jnp.stack((fraction, fraction), axis=-1)


# 把谱窗轴前移，合并面元和侧别以匹配图索引。
def _flat_windows(values, sides):
    # Transfer stores windows before the flattened graph-side axis.
    return jnp.moveaxis(values, -1, -3).reshape(values.shape[:-3] + (values.shape[-1], sides))


def facet_shortwave(graph: FacetGraph, optics: WindowOptics, irradiance: FacetWindowIrradiance, bins: SolarBins,
                    sunlit_fraction, *, iterations=None, relaxation=None, mode="engine", adaptive=True, variant="fe",
                    settings=None) -> FacetShortwaveResult:
    """Solve shortwave windows and return per-side inputs for the two energy states.

    Use FE spectral bins with shared endpoints and matching optical windows.
    Optics arrays end in (facet, side, window), while forcing arrays end in
    window. direct_irradiance is the projected beam averaged over each entire
    side. sunlit_fraction has final axes (facet, side) or broadcasts to them and
    is the thermal fraction used for the state redistribution.
    """
    s = resolve(variant, settings, ("fe",), "facet_shortwave")
    if bins.windows is None or not bins.windows.shared_endpoints:
        raise ValueError("FacetEB shortwave requires shared-endpoint spectral windows")
    sides = graph.denominator.size
    facets = sides // 2
    n_windows = len(bins.windows.edges_nm) - 1
    rho, tau, direct = jnp.broadcast_arrays(optics.reflectance, optics.transmittance, optics.direct_irradiance)
    if rho.ndim < 3 or rho.shape[-3:] != (facets, 2, n_windows):
        raise ValueError("FacetEB window optics must end in (graph facets, 2, spectral windows)")

    active = jnp.asarray(irradiance.active, dtype=bool)
    mask = active[..., None, None, :]
    rho, tau, direct = (jnp.where(mask, values, 0.0) for values in (rho, tau, direct))
    sky = jnp.where(active, irradiance.diffuse_horizontal, 0.0)
    normal = jnp.where(active, irradiance.direct_normal, 0.0)
    reference = normal + sky if mode == "engine" and adaptive else None
    transfer = shortwave_transfer(graph, *(_flat_windows(x, sides) for x in (rho, tau, direct)), sky,
                                  reference_irradiance=reference, iterations=iterations, relaxation=relaxation,
                                  mode=mode, settings=s)
    incident = transfer.incident.reshape(transfer.incident.shape[:-1] + (facets, 2))
    incident = jnp.moveaxis(incident, -3, -1)
    photons = jnp.asarray(bins.photon)[..., None, None, :]
    integrated = absorption(incident, direct, rho, tau, photons * s["const.photon_divisor"], photons > 0.0, settings=s)
    sw = state_value(integrated.absorbed_shortwave, integrated.absorbed_direct, sunlit_fraction, settings=s)
    par = state_value(integrated.absorbed_par_photons, integrated.absorbed_direct_par_photons, sunlit_fraction, settings=s)
    sw_in = state_value(integrated.incident_shortwave, integrated.incident_direct, sunlit_fraction, settings=s)
    return FacetShortwaveResult(
        FacetShortwaveState(sw.sunlit, par.sunlit, sw_in.sunlit),
        FacetShortwaveState(sw.shaded, par.shaded, sw_in.shaded),
        integrated, transfer,
    )


# 只为叶片节点补充对应索引的光合有效辐射。
def _fill_node(case, indices, flux):
    if isinstance(case, GroundEnv):
        radiation = case.radiation._replace(sw_abs=flux.sw_abs[indices], sw_inc=flux.sw_inc[indices])
        return case._replace(radiation=radiation)
    radiation = case.body.radiation._replace(sw_abs=flux.sw_abs[indices], sw_inc=flux.sw_inc[indices])
    result = case._replace(body=case.body._replace(radiation=radiation))
    return result._replace(state_par=flux.par[indices]) if isinstance(result, LeafFacet) else result


def apply_shortwave(batches: tuple[FacetBatch, ...], shortwave: FacetShortwaveResult) -> tuple[FacetBatch, ...]:
    """Fill one scene's FacetBatch input records without changing their other boundary data."""
    if shortwave.sunlit.sw_abs.ndim != 2 or shortwave.shaded.sw_abs.ndim != 2:
        raise ValueError("apply_shortwave takes one scene; map it over leading scene axes")
    return tuple(batch._replace(sunlit=_fill_node(batch.sunlit, batch.indices, shortwave.sunlit),
                                shaded=_fill_node(batch.shaded, batch.indices, shortwave.shaded))
                 for batch in batches)

