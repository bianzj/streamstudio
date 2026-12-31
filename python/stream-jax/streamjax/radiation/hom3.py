"""STREAM three-node canopy transfer in its five outgoing radiation states."""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from streamjax.core.settings import check_variant, resolve
from streamjax.geometry.exchange import _exchange_st, _split_beam_st
from streamjax.geometry.sunlit_fraction import _sunlit_node_areas_st


class NodeAbsorption(NamedTuple):
    """First-pass and multiply scattered absorption, with the three nodes on the last axis."""
    first: jnp.ndarray
    scattered: jnp.ndarray


class LongwaveAbsorption(NamedTuple):
    """Absorbed longwave per component area in W m⁻²."""
    soil_sunlit: jnp.ndarray
    soil_shaded: jnp.ndarray
    leaf_sunlit: jnp.ndarray
    leaf_shaded: jnp.ndarray


class ShortwaveComponents(NamedTuple):
    """Conditional energy and PAR fluxes, sunlit area measures, and total ground-area powers."""
    soil_direct: jnp.ndarray
    leaf_direct: jnp.ndarray
    soil_diffuse_sun: jnp.ndarray
    soil_diffuse_shade: jnp.ndarray
    leaf_diffuse_sun: jnp.ndarray
    leaf_diffuse_shade: jnp.ndarray
    soil_mean: jnp.ndarray
    leaf_mean: jnp.ndarray
    par_leaf_direct: jnp.ndarray
    par_leaf_diffuse: jnp.ndarray
    par_leaf_diffuse_sun: jnp.ndarray
    par_leaf_diffuse_shade: jnp.ndarray
    soil_sunlit_fraction: jnp.ndarray
    lai_sunlit: jnp.ndarray
    absorbed: jnp.ndarray
    incident: jnp.ndarray

    # 向阳叶片接收直射和本状态散射 PAR。
    @property
    def par_sun(self):
        return self.par_leaf_direct + self.par_leaf_diffuse_sun

    # 背阴叶片只计散射 PAR。
    @property
    def par_shade(self):
        return self.par_leaf_diffuse_shade

    # 由未吸收能量占入射量的比例求反照率。
    @property
    def albedo(self):
        return _divide_if_above(self.incident - self.absorbed, self.incident, 0.0)


def shortwave_transfer(nodes, soil_albedo, leaf_reflectance, leaf_transmittance, arrivals, sources=None, *, variant="st"):
    """Return the direct and scattered absorbed power in each node per ground area.

    Arrivals have six channels, from below and from above for each node.
    Optional sources have five outgoing states in the HomCanopy order.
    """
    check_variant(variant, ("st",), "shortwave_transfer")
    return _shortwave_transfer_st(nodes, soil_albedo, leaf_reflectance, leaf_transmittance, arrivals, sources)


# 结合土壤和叶片光学量求各节点的短波吸收。
def _shortwave_transfer_st(nodes, soil_albedo, rho, tau, arrivals, sources):
    soil_albedo, rho, tau = map(jnp.asarray, (soil_albedo, rho, tau))
    back = (2 * rho + tau) / 3
    forward = (rho + 2 * tau) / 3
    return _absorbed(nodes, soil_albedo, rho, tau, back, forward, arrivals, sources)


# 按五种出射状态排列土壤和叶层散射系数。
def _scattering_matrix(soil_albedo, back, forward):
    soil, back, forward = jnp.broadcast_arrays(soil_albedo, back, forward)
    zero = jnp.zeros_like(soil)

    # 沿末轴构造矩阵行，保留批次维。
    def row(*values):
        return jnp.stack(values, axis=-1)

    return jnp.stack(
        (row(soil, soil, zero, zero, zero, zero),
         row(zero, zero, forward, back, zero, zero),
         row(zero, zero, zero, zero, forward, back),
         row(zero, zero, back, forward, zero, zero),
         row(zero, zero, zero, zero, back, forward)), axis=-2,
    )


# 按节点汇总各通道到达量。
def _incident_by_node(arrivals):
    channel = arrivals.reshape(arrivals.shape[:-2] + (3, 2, arrivals.shape[-1]))
    return jnp.sum(channel, axis=-2)


def _solve_states(nodes, scatter, rhs):
    """Solve the shared outgoing-state system for one or more RHS columns."""
    transport = jnp.einsum("...ij,...kj->...ik", scatter, nodes.arrive)
    system = jnp.eye(transport.shape[-1], dtype=transport.dtype) - transport
    return jnp.linalg.solve(system, rhs)


# 抽取对应通道的首次吸收与散射后吸收。
def _absorbed(nodes, soil_albedo, rho, tau, back, forward, arrivals, sources):
    arrivals = jnp.asarray(arrivals)[..., None]
    if sources is not None:
        sources = jnp.asarray(sources)[..., None]
    first, scattered = _absorb_rhs(nodes, soil_albedo, rho, tau, back, forward, arrivals, sources)
    return NodeAbsorption(first[..., 0], scattered[..., 0])


# 对给定源项求解并分开保留两类吸收量。
def _absorb_rhs(nodes, soil_albedo, rho, tau, back, forward, arrivals, sources=None):
    scatter = _scattering_matrix(soil_albedo, back, forward)
    outgoing = scatter @ arrivals
    if sources is not None:
        outgoing = outgoing + sources
    state_power = _solve_states(nodes, scatter, outgoing)
    arrival_by_node = jnp.sum(nodes.arrive.reshape(nodes.arrive.shape[:-1] + (3, 2)), axis=-1)
    scattered_incident = jnp.einsum("...ik,...ij->...jk", state_power, arrival_by_node)
    soil, leaf = jnp.broadcast_arrays(1 - soil_albedo, 1 - rho - tau)
    absorptivity = jnp.stack((soil, leaf, leaf), axis=-1)[..., None]
    scattered = scattered_incident * absorptivity
    first = jnp.broadcast_to(_incident_by_node(arrivals) * absorptivity, scattered.shape)
    return NodeAbsorption(first, scattered)


def longwave_transfer(nodes, leaf_emissivity, soil_emissivity, sky_down, temperatures, sun_zenith_deg, sunlit=True, *,
                      variant="st", settings=None):
    """Return longwave absorption in W m-2 of each of the four component areas.

    Temperature order is sunlit soil, shaded soil, sunlit leaf, shaded leaf.
    Sky irradiance is W m-2 of ground and temperatures are kelvin.
    """
    s = resolve(variant, settings, ("st",), "longwave_transfer")
    return _longwave_transfer_st(nodes, leaf_emissivity, soil_emissivity, sky_down, temperatures, sun_zenith_deg,
                                 sunlit, s)


# 土壤两状态共用长波通量，叶片按日照状态区分。
def _longwave_transfer_st(nodes, leaf_eps, soil_eps, sky, t, zenith, lit, s):
    area, sunlit = _sunlit_node_areas_st(nodes.capacity[..., 1], zenith, lit, s, longwave=True)
    safe_area = jnp.where(area > 0, area, 1.0)
    sunlit_share = sunlit / safe_area

    t4 = jnp.asarray(t)**4
    sun_t4 = jnp.stack((t4[..., 0], t4[..., 2], t4[..., 2]), axis=-1)
    shade_t4 = jnp.stack((t4[..., 1], t4[..., 3], t4[..., 3]), axis=-1)
    mean_t4 = sunlit_share * sun_t4 + (1 - sunlit_share) * shade_t4
    soil_eps, leaf_eps = jnp.broadcast_arrays(soil_eps, leaf_eps)
    emissivity = jnp.stack((soil_eps, leaf_eps, leaf_eps), axis=-1)
    emitted = s["const.stefan_boltzmann"] * emissivity * mean_t4 * nodes.capacity
    half_leaf = 0.5 * emitted[..., 1:]
    sources = jnp.concatenate((emitted[..., :1], half_leaf, half_leaf), axis=-1)

    sky_power = jnp.asarray(sky)[..., None] * _sky_by_node(nodes)
    arrivals = jnp.stack((jnp.zeros_like(sky_power), sky_power), axis=-1).reshape(sky_power.shape[:-1] + (6,))
    leaf_reflectance = 1 - leaf_eps
    absorbed = _absorbed(nodes, 1 - soil_eps, leaf_reflectance, 0.0, 2 * leaf_reflectance / 3,
                         leaf_reflectance / 3, arrivals, sources)

    flux = (absorbed.first + absorbed.scattered) / safe_area
    soil_flux, leaf_flux = flux[..., 0], flux[..., 1:]
    leaf_area = area[..., 1:]
    lit_leaf_area = sunlit[..., 1:]
    threshold = s["param.radiation.illuminated_area_min"]
    leaf_sun = _component_flux(leaf_flux, lit_leaf_area, leaf_area, threshold)
    leaf_shade = _component_flux(leaf_flux, leaf_area - lit_leaf_area, leaf_area, threshold)
    return LongwaveAbsorption(soil_flux, soil_flux, leaf_sun, leaf_shade)


# 按面积加权求和后用指定面积尺度归一化。
def _component_flux(flux, state_area, total_area, minimum):
    area = jnp.where(jnp.sum(state_area, axis=-1, keepdims=True) > minimum, state_area, total_area)
    normalizer = jnp.sum(area, axis=-1)
    return _divide_if_above(jnp.sum(flux * area, axis=-1), normalizer, 0.0)


# 仅在分母超过阈值时相除，否则返回零。
def _divide_if_above(power, denominator, minimum):
    valid = denominator > minimum
    return jnp.where(valid, power / jnp.where(valid, denominator, 1.0), 0.0)


# 将各节点逃逸量归一化为天空分配权重。
def _sky_by_node(nodes):
    escaped = nodes.escape * nodes.capacity
    return _divide_if_above(escaped, jnp.sum(escaped, axis=-1, keepdims=True), 0.0)


def shortwave_components(bins, spectra, lai, sw_down, diffuse_fraction, sun_zenith_deg, sunlit=True, *,
                         variant="st", settings=None):
    """Integrate STREAM's absorbed shortwave and PAR using SolarBins and MaterialSpectra.

    ``diffuse_fraction`` is the effective forcing split. Use the slope-specific
    irradiance and solar incidence angle for terrain. Component fluxes are per
    component area, while ``absorbed`` and ``incident`` are per ground area.
    Grouped inputs must share their wavelength windows. Synthetic inputs may omit
    the window metadata when the caller aligns their spectral axes.
    """
    s = resolve(variant, settings, ("st",), "shortwave_components")
    if bins.windows is not None and spectra.windows is not None and bins.windows != spectra.windows:
        raise ValueError("Solar bins and material spectra must use the same spectral windows")
    bin_count = bins.direct.shape[-1]
    quantities = (bins.first, bins.last, bins.diffuse, bins.photon, spectra.leaf_reflectance,
                  spectra.leaf_transmittance, spectra.ground_reflectance)
    if any(not jnp.ndim(value) or jnp.shape(value)[-1] != bin_count for value in quantities):
        raise ValueError("Solar bins and material spectra must have the same spectral axis length")
    return _shortwave_components_st(bins, spectra, lai, sw_down, diffuse_fraction, sun_zenith_deg, sunlit, s)


# 把节点吸收转换为土壤和叶片的直散通量分量。
def _shortwave_components_st(bins, spectra, lai, sw, diffuse_fraction, zenith, sunlit, s):
    sw, zenith, direct_total, diffuse_total = map(jnp.asarray, (sw, zenith, bins.direct_total, bins.diffuse_total))
    if bins.direct.shape[-1] == 0:
        batch = jnp.broadcast_arrays(lai, sw, diffuse_fraction, zenith, sunlit, direct_total, diffuse_total)[0]
        return ShortwaveComponents(*(jnp.zeros_like(batch) for _ in ShortwaveComponents._fields))

    valid = (sw > 0) & (direct_total > 0) & (diffuse_total > 0)
    lit = jnp.asarray(sunlit, dtype=bool) & (zenith < s["param.geometry.horizon_deg"])
    sw = jnp.where(valid, sw, 0.0)
    diffuse_fraction = jnp.where(lit, diffuse_fraction, 1.0)
    beam_power = (_divide_if_above(sw * (1 - diffuse_fraction), direct_total, 0.0)[..., None] * bins.direct)
    sky_power = (_divide_if_above(sw * diffuse_fraction, diffuse_total, 0.0)[..., None] * bins.diffuse)

    nodes = _exchange_st(lai, s)
    leaf_capacity = nodes.capacity[..., 1]
    area, illuminated = _sunlit_node_areas_st(leaf_capacity, zenith, lit, s)
    leaf_area = area[..., 1:]
    illuminated_leaf = illuminated[..., 1:]
    soil_sunlit = illuminated[..., 0]
    lai_sunlit = jnp.sum(illuminated_leaf, axis=-1)

    beam = _split_beam_st(leaf_capacity, jnp.where(lit, zenith, 0.0), s)
    beam = jnp.where(lit[..., None], beam, 0.0)
    incident_from_above = jnp.stack(jnp.broadcast_arrays(beam, _sky_by_node(nodes)), axis=-1)
    channels = jnp.stack((jnp.zeros_like(incident_from_above), incident_from_above), axis=-2)
    arrivals = channels.reshape(channels.shape[:-3] + (1, 6, 2))
    soil = jnp.clip(spectra.ground_reflectance, 0.0, 1.0)
    vegetated = leaf_capacity > 0
    rho = jnp.where(vegetated[..., None], jnp.clip(spectra.leaf_reflectance, 0.0, 1.0), 0.0)
    tau = jnp.where(vegetated[..., None], jnp.clip(spectra.leaf_transmittance, 0.0, 1 - rho), 0.0)
    back = (2 * rho + tau) / 3
    forward = (rho + 2 * tau) / 3
    per_band_nodes = nodes._replace(arrive=nodes.arrive[..., None, :, :])
    first, scattered = _absorb_rhs(per_band_nodes, soil, rho, tau, back, forward, arrivals)
    direct = beam_power[..., None] * first[..., 0]
    diffuse = beam_power[..., None] * scattered[..., 0] + sky_power[..., None] * (first[..., 1] + scattered[..., 1])

    threshold = s["param.radiation.illuminated_area_min"]
    direct_soil = _divide_if_above(direct[..., 0], soil_sunlit[..., None], threshold)
    direct_soil = jnp.where(vegetated[..., None], direct_soil, direct[..., 0])
    direct_leaf = _divide_if_above(jnp.sum(direct[..., 1:], axis=-1), lai_sunlit[..., None], threshold)
    diffuse_soil = diffuse[..., 0]
    diffuse_leaf = diffuse[..., 1:]
    leaf_area_total = jnp.sum(leaf_area, axis=-1, keepdims=True)
    diffuse_leaf_mean = _divide_if_above(jnp.sum(diffuse_leaf, axis=-1), leaf_area_total, 0.0)
    per_leaf_area = _divide_if_above(diffuse_leaf, leaf_area[..., None, :], 0.0)
    diffuse_leaf_sun = _component_flux(per_leaf_area, illuminated_leaf[..., None, :], leaf_area[..., None, :], threshold)
    diffuse_leaf_shade = _component_flux(per_leaf_area, (leaf_area - illuminated_leaf)[..., None, :],
                                        leaf_area[..., None, :], threshold)
    photon = jnp.maximum(bins.photon, 0.0)

    # 沿末尾光谱轴求和得到宽波段量。
    def integrate(values):
        return jnp.sum(values, axis=-1)

    soil_diffuse = integrate(diffuse_soil)
    absorbed = jnp.sum(direct + diffuse, axis=(-2, -1))
    incident = integrate(beam_power + sky_power)
    soil_sunlit, lai_sunlit, _ = jnp.broadcast_arrays(jnp.where(valid, soil_sunlit, 0.0),
                                                     jnp.where(valid, lai_sunlit, 0.0), absorbed)
    return ShortwaveComponents(
        integrate(direct_soil), integrate(direct_leaf), soil_diffuse, soil_diffuse,
        integrate(diffuse_leaf_sun), integrate(diffuse_leaf_shade),
        soil_diffuse, integrate(diffuse_leaf_mean), integrate(direct_leaf * photon),
        integrate(diffuse_leaf_mean * photon), integrate(diffuse_leaf_sun * photon),
        integrate(diffuse_leaf_shade * photon), soil_sunlit, lai_sunlit, absorbed,
        jnp.broadcast_to(incident, absorbed.shape),
    )
