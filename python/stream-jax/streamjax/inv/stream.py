"""STREAM's local LST, component-temperature and energy-parameter analyses."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from streamjax.core.settings import resolve
from streamjax.geometry.exchange import _exchange_st
from streamjax.inv.map import MapResult, bounded_map
from streamjax.inv.operator import ForwardOperator, Quantity
from streamjax.obs.planck import _inverse_planck_st, _planck_st
from streamjax.obs.thermal import _thermal_weights_st
from streamjax.optics.hapke import hapke_at
from streamjax.solve.stream_forward import stream_forward


COMPONENTS = tuple(Quantity(name, "K") for name in ("soil_sunlit", "soil_shaded", "leaf_sunlit", "leaf_shaded"))
ENERGY_CONTROLS = (Quantity("soil_moisture", "m3 m-3"), Quantity("vcmax25", "µmol m-2 s-1"), Quantity("lai", "m2 m-2"))


class ThermalSamples(NamedTuple):
    """Each observation has four directional emissivity weights in sunlit soil, shaded soil,
    sunlit leaf,
    shaded leaf order. The sky and reflected-sky fields are spectral radiances in W m⁻² sr⁻¹
    µm⁻¹.
    """

    wavelength_nm: jnp.ndarray
    weights: jnp.ndarray                     # [..., soil sun/shade, leaf sun/shade]
    fixed_emissivity: jnp.ndarray
    sky_radiance: jnp.ndarray = 0.0
    reflected_sky: jnp.ndarray = 0.0
    is_lst: jnp.ndarray = False
    valid: jnp.ndarray = True


class LstRetrieval(NamedTuple):
    """One isothermal estimate in K. Effective emissivity comes from the first usable row."""
    temperature: jnp.ndarray
    standard_deviation: jnp.ndarray
    residual_rms: jnp.ndarray
    observations_used: jnp.ndarray
    effective_emissivity: jnp.ndarray
    iterations: jnp.ndarray
    converged: jnp.ndarray
    valid: jnp.ndarray
    out_of_range: jnp.ndarray


class ComponentRetrieval(NamedTuple):
    """Window or pixel solution. Four component temperatures, their uncertainties and the residual RMS
    use K.
    """
    fit: MapResult
    standard_deviation: jnp.ndarray
    residual_rms: jnp.ndarray
    valid: jnp.ndarray
    out_of_range: jnp.ndarray

    # 从拟合结果取回分析温度。
    @property
    def temperature(self):
        return self.fit.analysis


# 保留拟合状态、支持不足与越界标记，以及最终温度。
class AssimilationResult(NamedTuple):
    fit: MapResult
    low_support: jnp.ndarray
    out_of_range: jnp.ndarray
    temperature: jnp.ndarray | None = None


@dataclass(frozen=True)
class EnergyOperator(ForwardOperator):
    """Observation vector plus access to the complete solved overpass state."""

    predict_state: Callable | None = None


class AssimilationPrior(NamedTuple):
    """Physical control covariance [P, P], bounds [P] and activity mask [P] in operator parameter
    order.
    """
    covariance: jnp.ndarray
    lower: jnp.ndarray
    upper: jnp.ndarray
    active: jnp.ndarray


def thermal_samples(wavelength_nm, lai, leaf_emissivity, soil_emissivity=None, *, sun_zenith_deg=None,
                    view_zenith_deg=None, relative_azimuth_deg=None, views=None, soil_reference_emissivity=None,
                    sky_longwave=0.0, is_lst=False, hotspot=None, hapke_table=None, soil_moisture=0.0,
                    variant="st", settings=None) -> ThermalSamples:
    """Build thermal retrieval rows from the STREAM imaging weights.

    Supply local angles or resolved ``TerrainViews`` with its last axis
    indexing the subviews of each observation. All remaining axes index
    observations. Wavelength, LST/BT selector and calibrated emissivities
    broadcast across them. Sky flux is in W m⁻².
    """
    s = resolve(variant, settings, ("st",), "thermal_samples")
    if hapke_table is not None and soil_emissivity is not None:
        raise ValueError("supply directional soil emissivity or a Hapke table")
    if hotspot is None:
        hotspot = s["param.class_defaults.hotspot"]

    # 返回方向权重及其归一化所需总量。
    def weights(local_lai, sun, view, azimuth, leaf, soil, reference, hot):
        nodes = _exchange_st(local_lai, s)
        directional = _thermal_weights_st(nodes, local_lai, sun, view, azimuth, leaf, soil, hot, s)
        norm = directional if reference is None else _thermal_weights_st(
            nodes, local_lai, sun, view, azimuth, leaf, reference, hot, s)
        return directional, jnp.sum(norm, axis=-1)

    reflect_min, reflect_max = s["limit.thermal_reflectivity_min"], s["limit.thermal_reflectivity_max"]
    if views is None:
        if any(angle is None for angle in (sun_zenith_deg, view_zenith_deg, relative_azimuth_deg)):
            raise ValueError("supply three local angles or resolved terrain views")
        angle_ok = (jnp.isfinite(sun_zenith_deg) & jnp.isfinite(view_zenith_deg) & jnp.isfinite(relative_azimuth_deg)
                    & (jnp.asarray(view_zenith_deg) >= 0.0) & (jnp.asarray(view_zenith_deg) < 90.0))
        angles = tuple(jnp.where(angle_ok, angle, 0.0) for angle in (sun_zenith_deg, view_zenith_deg, relative_azimuth_deg))
        if hapke_table is not None:
            soil_emissivity = hapke_at(hapke_table, angles[1], soil_moisture, settings=s)
        if soil_emissivity is None:
            raise ValueError("thermal samples require soil emissivity or a Hapke table")
        directional, fixed = weights(lai, *angles, leaf_emissivity, soil_emissivity, soil_reference_emissivity, hotspot)
        reflectivity = jnp.clip(1.0 - jnp.sum(directional, axis=-1), reflect_min, reflect_max)
        valid = angle_ok
    else:
        # 在末尾增加一维，供多分量观测广播。
        def axis(values):
            return jnp.asarray(values)[..., None]

        angles = tuple(jnp.where(views.visible, angle, 0.0) for angle in views[:3])
        if hapke_table is not None:
            soil_emissivity = hapke_at(jax.tree.map(axis, hapke_table), angles[1], axis(soil_moisture), settings=s)
            soil_emissivity = jnp.where(views.clamp_low, jnp.clip(soil_emissivity, s["limit.emissivity_min"],
                                                                 s["limit.emissivity_max"]), soil_emissivity)
        elif soil_emissivity is not None and jnp.ndim(soil_emissivity) < jnp.ndim(views.visible):
            soil_emissivity = axis(soil_emissivity)
        if soil_emissivity is None:
            raise ValueError("thermal samples require soil emissivity or a Hapke table")
        reference = None if soil_reference_emissivity is None else axis(soil_reference_emissivity)
        subview, fixed = weights(axis(lai), *angles, axis(leaf_emissivity), soil_emissivity, reference, axis(hotspot))
        projection = jnp.where(views.visible, views.projection, 0.0)
        view_support = jnp.sum(projection, axis=-1)
        normalized = projection / jnp.where(view_support > 0.0, view_support, 1.0)[..., None]
        directional = jnp.sum(jnp.where(normalized[..., None] > 0.0, subview * normalized[..., None], 0.0), axis=-2)
        fixed = jnp.sum(jnp.where(normalized > 0.0, fixed * normalized, 0.0), axis=-1)
        reflected_fraction = jnp.clip(1.0 - jnp.sum(subview, axis=-1), reflect_min, reflect_max)
        reflectivity = jnp.sum(jnp.where(normalized > 0.0, reflected_fraction * normalized, 0.0), axis=-1)
        valid = view_support > 0.0

    wavelength = jnp.asarray(wavelength_nm)
    valid_wavelength = jnp.isfinite(wavelength) & (wavelength > 0.0)
    sky_valid = jnp.isfinite(sky_longwave) & (jnp.asarray(sky_longwave) > 0.0)
    sky_t = (jnp.where(sky_valid, sky_longwave, 1.0) / s["const.stefan_boltzmann"]) ** 0.25
    sky = jnp.where(sky_valid, _planck_st(sky_t, jnp.where(valid_wavelength, wavelength, 1000.0), s), 0.0)
    fixed = jnp.clip(fixed, s["limit.surface_temperature_emissivity_min"], s["limit.surface_temperature_emissivity_max"])
    return _broadcast_samples(ThermalSamples(wavelength, directional, fixed, sky, reflectivity * sky,
                                              jnp.asarray(is_lst, dtype=bool), valid & valid_wavelength))


# 按采样波长广播观测参数，四个温度分量独占末轴。
def _broadcast_samples(samples):
    weights = jnp.asarray(samples.weights)
    if weights.shape[-1:] != (4,):
        raise ValueError("thermal sample weights must end with the four components")
    values = (
        samples.wavelength_nm, samples.fixed_emissivity, samples.sky_radiance, samples.reflected_sky,
        samples.is_lst, samples.valid, weights[..., 0])
    wavelength, fixed, sky, reflected, is_lst, valid, _ = jnp.broadcast_arrays(*map(jnp.asarray, values))
    return ThermalSamples(wavelength, jnp.broadcast_to(weights, wavelength.shape + (4,)), fixed,
                          sky, reflected, is_lst.astype(bool), valid.astype(bool))


def _thermal_prediction(temperature, samples, s):
    """Mix the four Planck radiances, apply the row-specific BT or LST convention, and return kelvins.
    """
    finite = jnp.isfinite(temperature) & (temperature > 0.0)
    active = (samples.weights > 0.0) & finite
    wavelength_ok = jnp.isfinite(samples.wavelength_nm) & (samples.wavelength_nm > 0.0)
    wavelength = jnp.where(wavelength_ok, samples.wavelength_nm, 1000.0)
    safe_t = jnp.where(finite, temperature, s["const.kelvin"])
    blackbody = _planck_st(safe_t, wavelength[..., None], s)
    emitted = jnp.sum(jnp.where(active, samples.weights * blackbody, 0.0), axis=-1)
    divisor = jnp.where(samples.is_lst, samples.fixed_emissivity, 1.0)
    reflect = jnp.where(samples.is_lst, 0.0, samples.reflected_sky)
    good_weights = jnp.all(jnp.isfinite(samples.weights) & (samples.weights >= 0.0), axis=-1)
    valid = samples.valid & wavelength_ok & good_weights & (emitted > 0.0) & jnp.isfinite(emitted + reflect) & (divisor > 0.0)
    radiance = jnp.where(valid, (emitted + reflect) / jnp.where(divisor > 0.0, divisor, 1.0), 1.0)
    return jnp.where(valid, _inverse_planck_st(radiance, wavelength, s), jnp.nan)


def direct_lst(temperature, samples: ThermalSamples, *, variant="st", settings=None):
    """Predict the emitted-only, emissivity-normalized LST product from four temperatures."""
    s = resolve(variant, settings, ("st",), "direct_lst")
    samples, temperature = _broadcast_samples(samples), jnp.asarray(temperature)
    complete = jnp.all((samples.weights <= 0.0) | (jnp.isfinite(temperature) & (temperature > 0.0)), axis=-1)
    return _thermal_prediction(temperature, samples._replace(is_lst=True, valid=samples.valid & complete), s)


def _rows(samples, observations, sigma, mask, p):
    """Flatten view/window/band axes into aligned observation, uncertainty and validity vectors."""
    samples = _broadcast_samples(samples)
    if sigma is None:
        # 2026-12-08 参数统一：缺省观测误差按观测类型取（lst → sigma_lst 1 K，brightness → sigma_brightness 0.5 K），与同化一致
        sigma = jnp.where(samples.is_lst, p["sigma_lst"], p["sigma_brightness"])
    observations, sigma, mask = map(jnp.asarray, (observations, sigma, mask))
    shape = jnp.broadcast_shapes(samples.wavelength_nm.shape, jnp.shape(observations), jnp.shape(sigma), jnp.shape(mask))
    y, sigma, mask = (jnp.broadcast_to(value, shape).reshape(-1) for value in (observations, sigma, mask))
    weights = jnp.broadcast_to(samples.weights, shape + (4,)).reshape((-1, 4))
    rows = jax.tree.map(lambda value: jnp.broadcast_to(value, shape).reshape(-1), samples._replace(weights=None))
    rows = rows._replace(weights=weights)
    valid = (mask.astype(bool) & rows.valid & jnp.isfinite(y) & (y >= p["temperature_search_min"])
             & (y <= p["temperature_search_max"]) & jnp.isfinite(sigma) & (sigma > 0.0)
             & jnp.isfinite(rows.wavelength_nm) & (rows.wavelength_nm > 0.0)
             & jnp.all(jnp.isfinite(weights) & (weights >= 0.0), axis=-1) & jnp.any(weights > 0.0, axis=-1))
    valid &= jnp.where(rows.is_lst, jnp.isfinite(rows.fixed_emissivity) & (rows.fixed_emissivity > 0.0),
                       jnp.isfinite(rows.reflected_sky) & jnp.isfinite(rows.sky_radiance))
    return rows, y, sigma, valid


def retrieve_lst(samples: ThermalSamples, observations, *, sigma=None, mask=True, emissivity_sd=None,
                 max_iterations=None, tolerance=None, variant="st", settings=None) -> LstRetrieval:
    """Fit an isothermal temperature to thermal rows with native reweighted emissivity errors."""
    s = resolve(variant, settings, ("st",), "retrieve_lst")
    p = s.section("param.inversion")
    emissivity_sd = p["emissivity_sd"] if emissivity_sd is None else emissivity_sd
    budget = s["control.retrieval_max_iterations"] if max_iterations is None else max_iterations
    tolerance = s["tol.retrieval_temperature_step"] if tolerance is None else tolerance
    rows, y, sigma, used = _rows(samples, observations, sigma, mask, p)
    dtype = jnp.result_type(y, rows.weights, rows.wavelength_nm, rows.fixed_emissivity, rows.sky_radiance,
                            rows.reflected_sky, sigma, jnp.asarray(emissivity_sd), float)
    y, sigma = y.astype(dtype), sigma.astype(dtype)
    lo, hi = p["temperature_search_min"], p["temperature_search_max"]
    count = jnp.sum(used)
    safe_wavelength = jnp.where(used, rows.wavelength_nm, 1000.0)
    divisor = jnp.where(used & rows.is_lst, rows.fixed_emissivity, 1.0)
    mean = jnp.sum(jnp.where(used, y, 0.0)) / jnp.maximum(count, 1)
    start = jnp.where(count > 0, mean, (lo + hi) / 2.0)

    # 把同一温度赋给四个分量并预测热辐射。
    def forward(temp):
        return _thermal_prediction(jnp.broadcast_to(temp, (4,)), rows, s).astype(dtype)

    # 从热观测构造残差、信息量、得分和有效标志。
    def equation(temp):
        model, slope = jax.jvp(forward, (temp,), (jnp.ones_like(temp),))
        model_safe = jnp.where(used & jnp.isfinite(model), model, s["const.kelvin"])
        blackbody = _planck_st(temp, safe_wavelength, s)
        _, planck_slope = jax.jvp(lambda x: _planck_st(x, safe_wavelength, s), (model_safe,), (jnp.ones_like(model_safe),))
        emissivity_error = emissivity_sd * (blackbody - jnp.where(used & ~rows.is_lst, rows.sky_radiance, 0.0))
        scaled_error = emissivity_error / (divisor * planck_slope)
        variance = jnp.where(used, sigma, 1.0) ** 2 + scaled_error ** 2
        residual = jnp.where(used, y - model, 0.0)
        slope = jnp.where(used, slope, 0.0)
        information = jnp.sum(jnp.where(used, slope * slope / variance, 0.0))
        score = jnp.sum(jnp.where(used, slope * residual / variance, 0.0))
        good = (count > 0) & (information > 0.0) & jnp.isfinite(information) & jnp.isfinite(score)
        return residual, information, score, good

    # 仅当求解仍有效且未闭合时继续迭代。
    def step(_, state):
        temperature, count, closed, valid = state

        # 更新温度与次数，并以增量和有效性判定收敛。
        def advance():
            _, information, score, good = equation(temperature)
            delta = score / jnp.where(good, information, 1.0)
            updated = jnp.clip(temperature + jnp.where(good, delta, 0.0), lo, hi)
            return updated, count + 1, good & (jnp.abs(delta) < tolerance), good

        return lax.cond(valid & ~closed, advance, lambda: state)

    result, iterations, closed, path_valid = lax.fori_loop(
        0, budget, step, (start, jnp.int32(0), jnp.asarray(False), count > 0))
    residual, information, _, final_valid = equation(result)
    physical = (result >= p["temperature_valid_min"]) & (result <= p["temperature_valid_max"])
    valid = path_valid & final_valid & physical
    emissivity = jnp.sum(rows.weights, axis=-1)
    first = jnp.min(jnp.where(used, jnp.arange(y.size), y.size), initial=y.size)
    first_emissivity = jnp.concatenate((emissivity, jnp.asarray([jnp.nan])))[first]
    return LstRetrieval(jnp.where(valid, result, jnp.nan),
                        jnp.where(valid, lax.rsqrt(jnp.where(final_valid, information, 1.0)), jnp.nan),
                        jnp.where(path_valid & final_valid, jnp.sqrt(jnp.sum(residual ** 2) / jnp.maximum(count, 1)), jnp.nan),
                        count, first_emissivity, iterations, closed & valid, valid, path_valid & final_valid & ~physical)


def component_operator(samples: ThermalSamples, *, variant="st", settings=None) -> ForwardOperator:
    """Build a four-temperature observation operator for an aligned thermal row vector."""
    s = resolve(variant, settings, ("st",), "component_operator")
    b = _broadcast_samples(samples)
    rows = jax.tree.map(lambda value: value.reshape(-1), b._replace(weights=None))._replace(weights=b.weights.reshape(-1, 4))
    quantities = tuple(Quantity(f"thermal[{k}]", "K") for k in range(rows.wavelength_nm.size))
    # 把四分量温度映射为所选热观测。
    def predict(temperature):
        return _thermal_prediction(temperature, rows, s)

    # For a multi-pixel window, differentiate along four controls rather than every observation.
    if len(quantities) > len(COMPONENTS):
        return ForwardOperator(COMPONENTS, quantities, predict, jax.jacfwd(predict), gradient="provided")
    return ForwardOperator(COMPONENTS, quantities, predict, gradient="autodiff")


def retrieve_components(samples: ThermalSamples, observations, background, *, sigma=None, mask=True,
                        observation_covariance=None, prior_sd=None, prior_correlation=None,
                        max_iterations=None, tolerance=None, variant="st", settings=None) -> ComponentRetrieval:
    """Retrieve four component temperatures from valid rows of one pixel or a shared window.

    To fit a same-class window, pass the selected neighbour rows with their
    own angles/emissivities and set ``mask=False`` for excluded rows.
    """
    s = resolve(variant, settings, ("st",), "retrieve_components")
    p = s.section("param.inversion")
    sd = p["prior_sd"] if prior_sd is None else prior_sd
    correlation = p["prior_correlation"] if prior_correlation is None else prior_correlation
    sigmas = sigma  # None → _rows 按观测类型取缺省（2026-12-08 参数统一）
    rows, y, sigmas, used = _rows(samples, observations, sigmas, mask, p)
    active = jnp.sum(jnp.where(used[:, None], rows.weights, 0.0), axis=0) > s["tol.retrieval_absent_weight"]
    prior = sd ** 2 * (correlation + (1.0 - correlation) * jnp.eye(4))
    background = jnp.asarray(background)
    lower = jnp.minimum(p["temperature_search_min"], background)
    upper = jnp.maximum(p["temperature_search_max"], background)
    fit = bounded_map(component_operator(rows, settings=s), y, background, prior, lower, upper,
                      sigma=sigmas, observation_covariance=observation_covariance, observation_mask=used,
                      active_controls=active, max_iterations=max_iterations,
                      step_tolerance=(s["tol.retrieval_temperature_step"] if tolerance is None else tolerance),
                      step_scale=1.0, settings=s)
    outside = jnp.any(active & ((fit.analysis < p["temperature_valid_min"]) | (fit.analysis > p["temperature_valid_max"])))
    sd = jnp.where(active, jnp.sqrt(jnp.diag(fit.covariance)), jnp.nan)
    rms = jnp.sqrt(jnp.nansum(fit.residual ** 2) / jnp.maximum(fit.observations_used, 1))
    return ComponentRetrieval(fit, sd, jnp.where(fit.valid, rms, jnp.nan), fit.valid & ~outside, fit.valid & outside)


def energy_background(surface, *, variant="st", settings=None):
    """Read the native EB controls in soil moisture, Vcmax25, LAI order."""
    s = resolve(variant, settings, ("st",), "energy_background")
    moisture = jnp.where(jnp.isfinite(surface.soil_moisture), surface.soil_moisture,
                         s["param.class_defaults.default_soil_moisture"])
    return jnp.asarray((moisture, surface.leaf.vcmax25, surface.lai), dtype=jnp.result_type(float))


def energy_operator(schedule, surface, forcing, light, tables, leaf_optics, observation=None, *, history,
                    history_state=None, channels=("brightness",), lst_wavelength_nm=None,
                    linearization="joint", variant="st", settings=None, **forward_options) -> EnergyOperator:
    """Compose the local EB analysis operator from the STREAM forward model.

    ``history="trajectory"`` reruns all scheduled nodes for each candidate.
    ``history="frozen"`` takes ``history_state`` immediately before the
    overpass and reruns only that overpass node. Shortwave and energy balance
    at the overpass are recalculated for each candidate in both modes.

    ``linearization="joint"`` differentiates the solved local energy and
    stability equations. ``"native_frozen"`` uses the native conditional
    sensitivity with stability and gust held in the local linearization.
    ``channels`` sets the output order and accepts brightness, lst, components
    and reflectance. Invalid exact energy solutions return NaN observations.
    """
    s = resolve(variant, settings, ("st",), "energy_operator")
    channels = tuple(channels)
    known = ("brightness", "lst", "components", "reflectance")
    if not channels or any(name not in known for name in channels) or len(set(channels)) != len(channels):
        raise ValueError("choose distinct STREAM observation channels")
    if linearization not in ("joint", "native_frozen"):
        raise ValueError("linearization must be 'joint' or 'native_frozen'")
    if history not in ("trajectory", "frozen") or (history == "frozen") != (history_state is not None):
        raise ValueError("select trajectory or supply the pre-overpass state with frozen history")
    if not schedule.times:
        raise ValueError("the STREAM operator needs an overpass node")
    if any(name != "components" for name in channels) and observation is None:
        raise ValueError("directional STREAM observations need overpass view geometry")
    if "brightness" in channels and observation.thermal_wavelengths_nm is None:
        raise ValueError("brightness observations need thermal wavelengths")
    if "reflectance" in channels and observation.optical_centers_nm is None:
        raise ValueError("reflectance observations need optical band centers")
    if history == "frozen":
        count = len(schedule.times)

        # 只对匹配时间轴的一维输入截取末节点，并保留时间维。
        def last_node(values):
            array = jnp.asarray(values)
            return array[-1:] if array.shape == (count,) else values

        schedule = schedule._replace(times=schedule.times[-1:], intervals=schedule.intervals[-1:], requested_nodes=0)
        forcing = jax.tree.map(last_node, forcing)
        light = light._replace(sw_down=last_node(light.sw_down), diffuse_fraction=last_node(light.diffuse_fraction))
        history_state = jax.tree.map(lax.stop_gradient, history_state)

    brightness = (jnp.atleast_1d(observation.thermal_wavelengths_nm) if "brightness" in channels else jnp.empty((0,)))
    wavelengths = brightness
    if "lst" in channels:
        wavelength = s["param.assimilation.lst_wavelength_nm"] if lst_wavelength_nm is None else lst_wavelength_nm
        wavelengths = jnp.concatenate((brightness, jnp.reshape(jnp.asarray(wavelength), (1,))))
    bands = (jnp.atleast_1d(observation.optical_centers_nm) if "reflectance" in channels else None)
    if observation is not None:
        observation = observation._replace(thermal_wavelengths_nm=wavelengths if wavelengths.size else None,
                                           optical_centers_nm=bands)
    counts = {"brightness": brightness.size, "lst": 1, "components": 4, "reflectance": 0 if bands is None else bands.size}
    quantities = tuple(Quantity(f"{channel}[{i}]", "1" if channel == "reflectance" else "K")
                       for channel in channels for i in range(counts[channel]))

    # 带历史初态调用像元正向模型，评价候选参数。
    def predict_state(control):
        moisture, vcmax, lai = control
        candidate = surface._replace(soil_moisture=moisture, lai=lai, leaf=surface.leaf._replace(vcmax25=vcmax))
        return stream_forward(schedule, candidate, forcing, light, tables, leaf_optics, observation,
                              initial_state=history_state, mode="exact", frozen=linearization == "native_frozen",
                              settings=s, **forward_options)

    # 屏蔽不可用的正向输出，以 NaN 表示无效预测。
    def forward(control):
        prediction = predict_state(control)
        values = {"components": prediction.temperature}
        if "brightness" in channels:
            values["brightness"] = prediction.thermal.brightness_temperature[:brightness.size]
        if "lst" in channels:
            values["lst"] = prediction.thermal.surface_temperature[brightness.size:]
        if "reflectance" in channels:
            values["reflectance"] = prediction.brf
        result = jnp.concatenate(tuple(jnp.ravel(values[channel]) for channel in channels))
        diagnostics = prediction.nodes.diagnostics
        valid = jnp.all(diagnostics.converged & diagnostics.implicit_valid)
        return jnp.where(valid, result, jnp.nan)

    return EnergyOperator(ENERGY_CONTROLS, quantities, forward, gradient="autodiff", predict_state=predict_state)


def assimilation_prior(operator: ForwardOperator, background, *, optical_available=False, vcmax_active=True,
                       active_controls=None, variant="st", settings=None) -> AssimilationPrior:
    """Native STREAM temperature, soil-moisture, Vcmax25 and LAI priors and bounds."""
    s = resolve(variant, settings, ("st",), "assimilation_prior")
    p, t = s.section("param.assimilation"), s.section("param.inversion")
    values = jnp.asarray(background, dtype=jnp.result_type(float))
    if values.shape != (len(operator.parameters),):
        raise ValueError("assimilation background must follow the forward operator's control order")
    sd, lower, upper, temperature, controls = [], [], [], [], []
    component_names = {item.name for item in COMPONENTS}
    for quantity, xb in zip(operator.parameters, values, strict=True):
        name = quantity.name
        thermal = name in component_names
        if thermal:
            deviation, lo, hi = p["temperature_sd"], t["temperature_search_min"], t["temperature_search_max"]
            active = (xb >= lo) & (xb <= hi)
        elif name == "soil_moisture":
            # 2026-12-08 参数统一：上下界与用户栅格 / 强迫路径同一个范围键 st.limit.soil_moisture_min/max（0.05–0.55）
            deviation, lo, hi = p["moisture_sd"], s["limit.soil_moisture_min"], s["limit.soil_moisture_max"]
            active = True
        elif name == "vcmax25":
            deviation = jnp.maximum(p["vcmax_min_sd"], p["vcmax_relative_sd"] * xb)
            lo, hi, active = p["vcmax_min"], p["vcmax_max"], vcmax_active
        elif name == "lai":
            deviation = jnp.maximum(p["lai_min_sd"], p["lai_relative_sd"] * xb)
            lo, hi, active = 0.0, p["lai_max"], optical_available if active_controls is None else True
        else:
            raise ValueError(f"no native STREAM assimilation prior for {name!r}")
        sd.append(deviation)
        lower.append(jnp.minimum(lo, xb))
        upper.append(jnp.maximum(hi, xb))
        temperature.append(thermal)
        controls.append(jnp.isfinite(xb) & active)
    sd, temperature, active = map(jnp.asarray, (sd, temperature, controls))
    identity = jnp.eye(values.size, dtype=values.dtype)
    correlation = p["temperature_correlation"] * (temperature[:, None] & temperature[None, :])
    covariance = (identity + (1.0 - identity) * correlation) * sd[:, None] * sd[None, :]
    if active_controls is not None:
        active = active & jnp.asarray(active_controls, dtype=bool)
    return AssimilationPrior(covariance, jnp.asarray(lower), jnp.asarray(upper), active)


# 把输入的观测类型归并为热反演所用的类别。
def _observation_kind(quantity):
    prefix = quantity.name.split("[", 1)[0]
    if prefix in ("lst", "component", "components", "reflectance"):
        return "component" if prefix == "components" else prefix
    return "brightness"


def assimilate(operator: ForwardOperator, observations, background, *, sigma=None, observation_covariance=None,
               correlated=None, mask=True, qa=None, reject_qa_bits=None, prior=None, active_controls=None,
               vcmax_active=True, joint=False, max_iterations=None, tolerance=None, variant="st", settings=None) -> AssimilationResult:
    """Assimilate aligned local observations with native defaults or a supplied prior.

    A correlated covariance may cover all valid rows or a selected block via
    ``correlated``. Other rows keep their independent errors. QA, mask and
    active-control arrays follow the operator's declared ordering.
    Joint PixelEB analysis requires usable thermal and optical observations
    and an active Vcmax25 control.
    """
    s = resolve(variant, settings, ("st",), "assimilate")
    p, t = s.section("param.assimilation"), s.section("param.inversion")
    kinds = tuple(_observation_kind(quantity) for quantity in operator.observations)
    optical = jnp.asarray(tuple(kind == "reflectance" for kind in kinds), dtype=bool)
    y = jnp.asarray(observations, dtype=jnp.result_type(float))
    if y.shape != optical.shape:
        raise ValueError("assimilation observations must follow the forward operator's order")
    sigma = jnp.asarray(tuple(p[f"sigma_{kind}"] for kind in kinds)) if sigma is None else jnp.asarray(sigma)
    in_range = jnp.where(optical, (y >= 0.0) & (y <= 1.0),
                         (y >= t["temperature_search_min"]) & (y <= t["temperature_search_max"]))
    selected = jnp.asarray(mask, dtype=bool) & in_range & jnp.isfinite(sigma) & (sigma > 0.0)
    if qa is not None:
        qa = jnp.asarray(qa)
        qa_valid = jnp.isfinite(qa) & (qa >= 0) & (qa <= 65535) & (qa == jnp.floor(qa))
        safe = jnp.where(qa_valid, qa, 0).astype(jnp.int32)
        rejected = p["reject_qa_bits"] if reject_qa_bits is None else reject_qa_bits
        selected = selected & qa_valid & ((safe & jnp.asarray(rejected, dtype=jnp.int32)) == 0)
    if prior is None:
        prior = assimilation_prior(operator, background, optical_available=jnp.any(optical & selected),
                                   vcmax_active=vcmax_active, active_controls=active_controls, settings=s)
    elif active_controls is not None:
        prior = prior._replace(active=prior.active & jnp.asarray(active_controls, dtype=bool))
    if joint:
        if operator.parameters != ENERGY_CONTROLS:
            raise ValueError("joint assimilation requires PixelEB controls")
        selected &= prior.active[1] & jnp.any(selected & optical) & jnp.any(selected & ~optical)
    if max_iterations is None:
        is_eb = any(quantity.name == "soil_moisture" for quantity in operator.parameters)
        max_iterations = s["control.assimilation_eb_max_iterations" if is_eb else "control.assimilation_rt_max_iterations"]
    fit = bounded_map(operator, y, background, prior.covariance, prior.lower, prior.upper, sigma=sigma,
                      observation_covariance=observation_covariance, correlated=correlated, observation_mask=selected,
                      active_controls=prior.active, max_iterations=max_iterations, step_tolerance=tolerance, settings=s)
    xb = jnp.asarray(background)
    bound_tolerance = 1.e-9
    new_bound = fit.active_controls & (
        ((fit.analysis <= prior.lower + bound_tolerance) & (xb > prior.lower + bound_tolerance))
        | ((fit.analysis >= prior.upper - bound_tolerance) & (xb < prior.upper - bound_tolerance))
    )
    thermal = jnp.asarray(tuple(quantity.name in {q.name for q in COMPONENTS} for quantity in operator.parameters))
    temperature_range = ((fit.analysis < t["temperature_valid_min"]) | (fit.analysis > t["temperature_valid_max"]))
    outside = fit.valid & jnp.any(new_bound | (fit.active_controls & thermal & temperature_range))
    return AssimilationResult(fit, fit.valid & (fit.dfs < s["tol.assimilation_low_support_dfs"]), outside)


def assimilate_energy(operator: ForwardOperator, observations, surface, *, variant="st", settings=None,
                      **analysis_options) -> AssimilationResult:
    """Use a STREAM surface as the prior and control Vcmax only for active C3/C4 vegetation."""
    if operator.parameters != ENERGY_CONTROLS:
        raise ValueError("the EB assimilation operator must use soil moisture, Vcmax25 and LAI order")
    s = resolve(variant, settings, ("st",), "assimilate_energy")
    canopy = (surface.lai > 0.0) & ((surface.leaf.pathway == 3) | (surface.leaf.pathway == 4))
    background = energy_background(surface, settings=s)
    result = assimilate(operator, observations, background, vcmax_active=canopy, settings=s, **analysis_options)
    if not isinstance(operator, EnergyOperator) or operator.predict_state is None:
        return result
    fit = result.fit
    temperatures = lax.cond(fit.valid, lambda: operator.predict_state(fit.analysis).temperature.astype(background.dtype),
                            lambda: jnp.full((4,), jnp.nan, dtype=background.dtype))
    lo, hi = (s[f"param.inversion.temperature_valid_{bound}"] for bound in ("min", "max"))
    present = jnp.asarray((True, True, fit.analysis[2] > 0.0, fit.analysis[2] > 0.0))
    outside = fit.valid & jnp.any(present & (~jnp.isfinite(temperatures) | (temperatures < lo) | (temperatures > hi)))
    return result._replace(temperature=temperatures, out_of_range=result.out_of_range | outside)
