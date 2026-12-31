"""Compose STREAM optics, energy balance, and overpass observations for one pixel."""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from streamjax.core.settings import resolve
from streamjax.forcing.sky_longwave import sky_longwave_for_view
from streamjax.forcing.spectral_bins import bin_spectrum, spectral_bins
from streamjax.obs.band_response import band_response
from streamjax.obs.optical import optical
from streamjax.obs.terrain_view import TerrainViews, terrain_view
from streamjax.obs.thermal import ThermalObservation, thermal
from streamjax.optics.hapke import build_hapke_table
from streamjax.optics.liberty import LibertyTables
from streamjax.optics.material import MaterialSpectra, optical_material, resolve_material
from streamjax.optics.soil import tir
from streamjax.optics.tables import OpticsTables
from streamjax.radiation.hom3 import shortwave_components
from streamjax.solve.stream_node_balance import StreamForcing, StreamNode, StreamShortwave, StreamState, StreamSurface
from streamjax.solve.time_march import SpinupSchedule, scheduled_time_march, time_march


class StreamLight(NamedTuple):
    """Slope-local shortwave [W m-2] and effective diffuse fraction per node.

    Solar direct and diffuse are the reference spectra on the STREAM 1 nm grid.
    """

    sw_down: jnp.ndarray
    diffuse_fraction: jnp.ndarray
    solar_direct: jnp.ndarray
    solar_diffuse: jnp.ndarray


class StreamObservation(NamedTuple):
    """Horizontal overpass angles [deg], band definitions [nm], and optional terrain views.

    Supply the horizontal diffuse fraction for optical imaging on terrain.
    Its default is the last shortwave node's diffuse fraction. Thermal sky
    longwave defaults to the last forcing node's sky flux [W m-2]. The imaging
    leaf emissivity defaults to the surface's broadband value.
    """

    sun_zenith_deg: float
    sun_azimuth_deg: float
    view_zenith_deg: float
    view_azimuth_deg: float
    thermal_wavelengths_nm: jnp.ndarray | None = None
    optical_centers_nm: jnp.ndarray | None = None
    optical_fwhm_nm: jnp.ndarray | float = 0.0
    terrain_views: TerrainViews | None = None
    optical_diffuse_fraction: float | None = None
    thermal_leaf_emissivity: float | None = None
    sky_longwave: float | None = None
    hotspot: float | None = None
    # 2026-12-15：预先算好的光学波段权重 [波段, 波长]（外部实测 srf 或 400–2500 nm 成像网格，见
    # obs.band_response.optical_band_weights）。None 时按中心 / FWHM 在 2001 点网格上用高斯（原行为，逐位不变）。
    optical_weights: jnp.ndarray | None = None


# 将像元末状态、历时节点及热与光学观测组合返回。
class StreamPrediction(NamedTuple):
    state: StreamState
    nodes: StreamNode
    thermal: ThermalObservation | None
    brf: jnp.ndarray | None

    # 暴露时间推进末状态的温度分量。
    @property
    def temperature(self):
        return self.state.temperature

    # 热观测未启用时不返回亮温。
    @property
    def brightness_temperature(self):
        return None if self.thermal is None else self.thermal.brightness_temperature


def stream_forward(schedule: SpinupSchedule, surface: StreamSurface, forcing: StreamForcing,
                   light: StreamLight, tables: OpticsTables, leaf_optics, observation: StreamObservation | None = None,
                   *, soil_optics=None, ground_kind="soil", ground_reflectance=None,
                   wet_soil_emissivity=None, use_hapke=True, hapke_roughness=None, reference_surface_temperature=True,
                   hourly_temperatures=(), initial_air_temperature=None, initial_state: StreamState | None = None,
                   bin_width=None, mode="exact", frozen=False,
                   settings=None, liberty_tables: LibertyTables | None = None,
                   optical_tables: OpticsTables | None = None) -> StreamPrediction:
    """Return component temperatures [K] and optional overpass BT [K] and BRF.

    Forcing follows the schedule, with air temperature and the solar zenith
    and visibility supplied at each node. Constant scalar forcing values can
    broadcast over nodes. Schedule intervals supply the time step. Surface
    soil emissivity is the dry class value and soil moisture is a fraction.
    Leaf optics uses PROSPECT's [N, Cab, Cw, Cdm, Cs] or the nine LIBERTY
    parameters when ``liberty_tables`` is supplied. Soil optics uses [B, lat, lon].

    Use ``jax.vmap`` across pixels and close over the schedule, settings, bin
    width, ground kind and mode switches when tracing. Exact mode evaluates
    soil reflectance at continuous moisture and uses the implicit energy solve.
    A supplied initial state resumes with its existing soil history and the
    requested schedule intervals. Otherwise the schedule initializes the soil.
    ``optical_tables`` (2026-12-15) is the 400–2500 nm table from ``make_tables(..., optical_grid=True)``;
    it is required when ``observation.optical_weights`` spans that imaging grid.
    """
    s = resolve("st", settings, ("st",), "stream_forward")
    temperatures = jnp.asarray(forcing.temperature)
    node_shape = (len(schedule.times),)
    if temperatures.shape != node_shape or not node_shape[0]:
        raise ValueError("STREAM forcing needs one air temperature for each scheduled node")
    forcing = StreamForcing(*(jnp.broadcast_to(jnp.asarray(value), node_shape) for value in forcing[:-1]), forcing.dt)
    diffuse_fraction = jnp.broadcast_to(jnp.asarray(light.diffuse_fraction), node_shape)
    sw_down = jnp.broadcast_to(jnp.asarray(light.sw_down), node_shape)
    direct, diffuse = map(jnp.asarray, (light.solar_direct, light.solar_diffuse))

    is_soil = ground_kind == "soil"
    moisture = jnp.where(jnp.isfinite(surface.soil_moisture), surface.soil_moisture,
                         s["param.class_defaults.default_soil_moisture"])
    spectra = resolve_material(leaf_optics, soil_optics, tables, ground_kind=ground_kind,
                               ground_reflectance=ground_reflectance, soil_moisture=moisture,
                               width=1, mode=mode, settings=s, liberty_tables=liberty_tables)
    bins = spectral_bins(direct, diffuse, width=bin_width, settings=s)
    grouped = MaterialSpectra(*(bin_spectrum(values, width=bin_width, settings=s) for values in spectra[:3]),
                              bins.windows)
    shortwave = shortwave_components(bins, grouped, surface.lai, sw_down, diffuse_fraction,
                                     forcing.sun_zenith_deg, forcing.sunlit, settings=s)

    dry_emissivity = surface.soil_emissivity
    soil_emissivity = dry_emissivity
    if is_soil:
        soil_emissivity = tir(moisture, dry_emissivity=dry_emissivity, wet_emissivity=wet_soil_emissivity,
                              variant="st", settings=s)
    energy_surface = surface._replace(soil_emissivity=soil_emissivity, soil_moisture=moisture, is_soil=is_soil)
    shortwave = StreamShortwave.from_components(shortwave)
    if initial_state is None:
        state, nodes = scheduled_time_march(schedule, energy_surface, forcing, shortwave,
                                            hourly_temperatures=hourly_temperatures,
                                            initial_air_temperature=initial_air_temperature,
                                            mode=mode, frozen=frozen, settings=s)
    else:
        forcing = forcing._replace(dt=jnp.asarray(schedule.intervals))
        state, nodes = time_march(initial_state, energy_surface, forcing, shortwave,
                                  bracket_overpass=s["control.bracket_fallback"], mode=mode,
                                  frozen=frozen, settings=s)

    thermal_result, brf = None, None
    if observation is not None and observation.thermal_wavelengths_nm is not None:
        dry = jnp.clip(dry_emissivity, s["limit.emissivity_min"], s["limit.emissivity_max"])
        leaf = observation.thermal_leaf_emissivity
        if leaf is None:
            leaf = surface.leaf_emissivity
        leaf = jnp.clip(leaf, s["limit.emissivity_min"], s["limit.emissivity_max"])
        soil, hapke_table = dry, None
        if is_soil and use_hapke:
            hapke_table = build_hapke_table(dry, roughness=hapke_roughness, wet_emissivity=wet_soil_emissivity,
                                            settings=s)
            soil = None
        elif is_soil:
            soil = tir(moisture, dry_emissivity=dry, wet_emissivity=wet_soil_emissivity, variant="st", settings=s)
        views = observation.terrain_views
        if views is None:
            views = terrain_view(observation.sun_zenith_deg, observation.sun_azimuth_deg,
                                 observation.view_zenith_deg, observation.view_azimuth_deg, settings=s)
        sky_longwave = forcing.sky_down[-1] if observation.sky_longwave is None else observation.sky_longwave
        # 2026-12-09 方法选项（决定 #5）：skyAngularModel = angular 时反射天空项取观测方向的 π·L(θ)（Unsworth & Monteith
        # 1975，归一到半球积分 = L↓；ε_h 用过境时刻气温）；isotropic（推荐）原样，EB 的 L↓ 不变（C++ skyTemperatureForView）
        sky_longwave = sky_longwave_for_view(sky_longwave, observation.view_zenith_deg,
                                             air_temperature=forcing.temperature[-1], settings=s)
        reference = dry if reference_surface_temperature else None
        thermal_result = thermal(state.temperature, surface.lai, None, None, None, leaf, soil,
                                 observation.thermal_wavelengths_nm, soil_reference_emissivity=reference,
                                 hotspot=observation.hotspot, sky_longwave=sky_longwave, views=views,
                                 hapke_table=hapke_table, soil_moisture=moisture, settings=s)

    if observation is not None and observation.optical_centers_nm is not None:
        optical_spectra = spectra
        weights = observation.optical_weights
        if weights is not None and jnp.shape(weights)[-1] != spectra[0].shape[-1]:
            # 2026-12-15：波段落在 2401–2500 nm（或 srf 伸到那里）时，叶片 / 土壤光谱改在 400–2500 nm 成像网格上算
            if optical_tables is None or optical_tables.nr.shape[-1] != jnp.shape(weights)[-1]:
                raise ValueError("optical weights on the 400–2500 nm grid need optical_tables from "
                                 "make_tables(..., optical_grid=True)")
            optical_spectra = optical_material(leaf_optics, soil_optics, optical_tables, ground_kind=ground_kind,
                                               ground_reflectance=ground_reflectance, soil_moisture=moisture,
                                               mode=mode, settings=s, liberty_tables=liberty_tables)
        brf = _optical_brf(observation, surface.lai, optical_spectra, direct + diffuse, diffuse_fraction[-1], s)

    return StreamPrediction(state, nodes, thermal_result, brf)


# 仅太阳在地平线上方时保留光学反射因子。
def _optical_brf(observation, lai, spectra, irradiance, overpass_diffuse, s):
    weights = observation.optical_weights
    if weights is None:
        weights = band_response(jnp.atleast_1d(observation.optical_centers_nm), jnp.asarray(observation.optical_fwhm_nm),
                                irradiance, settings=s)
    else:
        # 2026-12-15：外部 srf / 400–2500 nm 网格的权重由调用方按 C++ opticalWeights 预先算好
        weights = jnp.asarray(weights)
        if weights.shape[-1] != spectra[0].shape[-1]:
            raise ValueError("optical band weights and material spectra need the same wavelength grid")
    rho, tau, ground = (jnp.clip(weights @ values, 0.0, 1.0) for values in spectra[:3])
    fraction = overpass_diffuse if observation.optical_diffuse_fraction is None else observation.optical_diffuse_fraction
    sun_up = observation.sun_zenith_deg < s["param.geometry.horizon_deg"]
    sun = jnp.where(sun_up, observation.sun_zenith_deg, 0.0)
    view = jnp.minimum(observation.view_zenith_deg, s["param.geometry.optical_scatter_zenith_max"])
    result = optical(lai, sun, observation.sun_azimuth_deg, view, observation.view_azimuth_deg,
                     rho, jnp.minimum(tau, 1 - rho), ground, fraction, hotspot=observation.hotspot, settings=s)
    return jnp.where(sun_up, result, jnp.nan)
