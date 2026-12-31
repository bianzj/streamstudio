"""VoxelEB node balances with prescribed or externally updated radiation."""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from streamjax.core.settings import resolve
from streamjax.aero.voxel import voxel_doe2_exchange
from streamjax.flux.latent import _latent_slope_engine_ve, _latent_ve
from streamjax.flux.sensible import _sensible_fe
from streamjax.flux.soil_resistance import histream_soil_surface
from streamjax.physics import unified_exchange as ue
from streamjax.flux.surface_state import SurfaceState, surface_state
from streamjax.flux.vapor import _saturation_st
from streamjax.flux.water_evap import water_evap
from streamjax.leaf.photosynthesis import LeafParams, VoxelPhotosynthesis, _collatz_ve, farquhar
from streamjax.leaf.sunlit_classes import _sunlit_classes_ve
from streamjax.radiation.net import _net_ve
from streamjax.solve.newton_step import _newton_step_ve, residual as energy_residual
from streamjax.solve.relaxation import _relaxation_ve, voxel_stomatal_relaxation
from streamjax.storage.voxel_history import PreparedVoxelHistory, VoxelStorage


# 汇集表面发射率、阻抗、叶生理及水热参数。
class VoxelSurface(NamedTuple):
    emissivity: jnp.ndarray
    surface_resistance: jnp.ndarray = 0.0
    soil_reference_moisture: jnp.ndarray = 0.0
    leaf: LeafParams | None = None
    rel_depth: jnp.ndarray = 0.0
    evaporation_coefficient: jnp.ndarray = 1.0
    heat_source: jnp.ndarray = 0.0
    # 2026-12-08 公式统一（规范 §1.14）：土壤 rss 用 Sellers(θ, θs)（材质 rssMethod 缺省 "sellers"）；False = 材质常数 rss
    sellers: jnp.ndarray = False
    saturated_moisture: jnp.ndarray = 0.45


class VoxelForcing(NamedTuple):
    """Per-voxel local air, node pressure and density, and optional exchange overrides."""
    temperature: jnp.ndarray
    vapor_pressure: jnp.ndarray
    pressure: jnp.ndarray
    density: jnp.ndarray
    co2_ppm: jnp.ndarray
    aero_resistance: jnp.ndarray
    sunlit_fraction: jnp.ndarray
    soil_moisture: jnp.ndarray = -1.0
    oxygen: jnp.ndarray | None = None
    reference_temperature: jnp.ndarray | None = None
    sensible_conductance: jnp.ndarray | None = None
    exchange_resistance: jnp.ndarray | None = None
    free_convection: jnp.ndarray = True  # 2026-12-08 公式统一（规范 §1.3）：Kondo–Ishida 已删除，此字段只为兼容保留、不再生效
    most: jnp.ndarray = False
    # 2026-12-08 公式统一收尾（规范 §1.7）：固体（building，非枝干）的 DOE-2 按每个受光/阴影状态的 ΔT 求 h 与斜率
    # （fluid_coupling.glsl surfaceExchangeRaa / voxelDoe2Coefficient）：solid_wind = 面心局地风 V（m s⁻¹，None = 用
    # aero_resistance），cos_tilt = cosΣ，roughness = R_f，convective_scale = 材质 convectiveScale
    solid_wind: jnp.ndarray | None = None
    cos_tilt: jnp.ndarray = 1.0
    roughness: jnp.ndarray = 1.52
    convective_scale: jnp.ndarray = 1.0


class VoxelRadiation(NamedTuple):
    """Absorbed diffuse and sunlit beam fluxes, per one-sided surface area."""
    diffuse_shortwave: jnp.ndarray
    direct_shortwave: jnp.ndarray
    diffuse_longwave: jnp.ndarray = 0.0
    direct_longwave: jnp.ndarray = 0.0
    diffuse_par: jnp.ndarray = 0.0
    direct_par: jnp.ndarray = 0.0


# 绑定当前体元温度、阻抗、气体和光合状态。
class VoxelIteration(NamedTuple):
    temperature: jnp.ndarray             # [ ..., sunlit/shaded ]
    resistance: jnp.ndarray              # whole leaf or one solid surface
    gas: SurfaceState
    photosynthesis: VoxelPhotosynthesis


# 分开保存净辐射、显潜热、储热及能量残差和响应。
class VoxelFlux(NamedTuple):
    net_radiation: jnp.ndarray           # both sides for a leaf
    sensible: jnp.ndarray                # one side, including a leaf
    latent: jnp.ndarray                  # one side, including a leaf
    storage: jnp.ndarray
    residual: jnp.ndarray
    response: jnp.ndarray


# 将体元热状态、通量与迭代收敛信息一同返回。
class VoxelSolution(NamedTuple):
    temperature: jnp.ndarray
    flux: VoxelFlux
    resistance: jnp.ndarray
    gas: SurfaceState
    photosynthesis: VoxelPhotosynthesis
    iterations: jnp.ndarray
    converged: jnp.ndarray


# 在末尾保留向阳和背阴状态的广播轴。
def _state_axis(value):
    return jnp.asarray(value)[..., None]


# 无效温度用指定回退值替换。
def _valid_temperature(temperature, air_temperature, s):
    temperature = jnp.asarray(temperature, dtype=jnp.result_type(float))
    if temperature.ndim == 0 or temperature.shape[-1] != 2:
        raise ValueError("VoxelEB temperature must end with the sunlit/shaded state axis")
    offset = (s["param.soil.history_fallback_sunlit_offset"], s["param.soil.history_fallback_shaded_offset"])
    fallback = _state_axis(air_temperature) + jnp.asarray(offset, dtype=temperature.dtype)
    valid = (jnp.isfinite(temperature) & (temperature >= s["limit.temperature_min"])
             & (temperature <= s["limit.temperature_max"]))
    return jnp.where(valid, temperature, fallback)


def initial_iteration(temperature, forcing, *, previous_resistance=None, settings=None) -> VoxelIteration:
    """Seed a new node's leaf-surface gases from ambient air."""
    s = resolve("ve", settings, ("ve",), "initial_iteration")
    t = _valid_temperature(temperature, forcing.temperature, s)
    vapor = jnp.broadcast_to(_state_axis(forcing.vapor_pressure), t.shape).astype(t.dtype)
    co2 = jnp.broadcast_to(_state_axis(forcing.co2_ppm), t.shape).astype(t.dtype)
    seed = s["param.leaf.rs_start"] if previous_resistance is None else previous_resistance
    resistance = jnp.broadcast_to(seed, t.shape).astype(t.dtype)
    zero = jnp.zeros_like(t)
    photosynthesis = VoxelPhotosynthesis(zero, zero, co2, resistance, jnp.ones_like(t, dtype=bool))
    return VoxelIteration(t, resistance, SurfaceState(vapor, co2), photosynthesis)


# 整理叶生理结果，限制总光合速率非负并标注无效状态。
def _leaf_state(state, surface, f, r, method, iteration, mode, s):
    leaf = surface.leaf
    temperature = state.temperature
    if method == 0:
        # 2026-12-08 公式统一（规范 §1.13）：统一自洽 Ball–Berry，环境量用局地空气 ea、局地 CO2（Ca），
        # gb = 每片叶整条阻抗（每面阻抗 / 2）；不再用外部迭代的叶面 es/cs
        boundary = 0.5 * jnp.maximum(f.aero_resistance, s["param.aero.raa_min"])
        shaded = _collatz_ve(leaf, temperature[..., 1], r.diffuse_par, f.vapor_pressure, f.pressure, surface.rel_depth,
                             f.co2_ppm, f.density, f.oxygen, s, boundary)
        sunlit = _sunlit_classes_ve(leaf, temperature[..., 0], r.diffuse_par, r.direct_par,
                                   r.diffuse_shortwave + r.diffuse_longwave, r.direct_shortwave + r.direct_longwave,
                                   f.temperature, f.vapor_pressure, f.pressure, f.density, f.aero_resistance,
                                   surface.emissivity, surface.rel_depth, f.co2_ppm, state.resistance[..., 0],
                                   f.oxygen, s)
        photosynthesis = jax.tree.map(lambda sun, shade: jnp.stack((sun, shade), axis=-1), sunlit, shaded)
        resistance = photosynthesis.resistance
        if mode == "engine":
            resistance = voxel_stomatal_relaxation(resistance, state.resistance, iteration, settings=s)
    else:
        par = jnp.broadcast_arrays(r.diffuse_par + r.direct_par, r.diffuse_par)
        rh = jnp.clip(_state_axis(f.vapor_pressure) / _saturation_st(temperature, s), 0.0, 1.0)
        oxygen = None if f.oxygen is None else _state_axis(f.oxygen)
        gross, net, ci, resistance = farquhar(
            jax.tree.map(_state_axis, leaf), temperature, jnp.stack(par, axis=-1), rh, _state_axis(f.pressure),
            _state_axis(surface.rel_depth), _state_axis(f.co2_ppm), _state_axis(f.density), oxygen=oxygen,
            vapor_pressure=_state_axis(f.vapor_pressure),
            boundary_resistance=_state_axis(0.5 * jnp.maximum(f.aero_resistance, s["param.aero.raa_min"])),
            variant="ve", settings=s)
        valid = jnp.isfinite(gross) & jnp.isfinite(net) & jnp.isfinite(ci) & jnp.isfinite(resistance)
        photosynthesis = VoxelPhotosynthesis(gross, net, ci, resistance, valid)
    valid = photosynthesis.valid
    return VoxelPhotosynthesis(jnp.where(valid, jnp.maximum(0.0, photosynthesis.gross), jnp.nan).astype(temperature.dtype),
                               jnp.where(valid, photosynthesis.net, jnp.nan).astype(temperature.dtype),
                               jnp.where(valid, photosynthesis.ci_ppm, jnp.nan).astype(temperature.dtype),
                               jnp.where(valid, resistance, jnp.nan).astype(temperature.dtype), valid)


# 非叶表面不计光合作用，仍保留阻抗和干燥判定。
def _nonleaf_state(temperature, surface, forcing, material, s):
    resistance, dry = surface.surface_resistance, False
    if material in ("soil", "building"):
        top = histream_soil_surface(forcing.soil_moisture, surface.soil_reference_moisture, resistance,
                                    method="constant", settings=s)
        sellers = ue.sellers_soil_resistance(top.moisture, surface.saturated_moisture, xp=jnp)
        resistance, dry = jnp.where(jnp.asarray(surface.sellers, dtype=bool), sellers, top.resistance), top.dry
    elif material == "water":
        resistance = jnp.maximum(0.0, resistance)
    zero = jnp.zeros_like(temperature)
    rs = jnp.broadcast_to(_state_axis(resistance), temperature.shape).astype(temperature.dtype)
    ci = jnp.broadcast_to(_state_axis(forcing.co2_ppm), temperature.shape).astype(temperature.dtype)
    return VoxelPhotosynthesis(zero, zero, ci, rs, jnp.ones_like(rs, dtype=bool)), dry


# 评估能量各项并返回同时更新的表面气体状态。
def _fluxes(temperature, surface, f, radiation, storage, photosynthesis, dry, material, s):
    is_leaf = material == "vegetation"
    reference = f.temperature
    if f.reference_temperature is not None:
        reference = jnp.where(jnp.isfinite(f.reference_temperature), f.reference_temperature, reference)
    # 2026-12-08 公式统一（规范 §1.3）：Kondo–Ishida 自由对流已删除；对流增强由 aero 的 U_eff = hypot(U, w*) 计入
    aero = jnp.broadcast_to(jnp.maximum(_state_axis(f.aero_resistance), s["param.aero.raa_min"]), temperature.shape)
    extra = jnp.zeros_like(aero)
    if f.exchange_resistance is not None:
        resistance = _state_axis(f.exchange_resistance)
        override = jnp.isfinite(resistance) & (resistance > 0.0)
        aero, extra = jnp.where(override, resistance, aero), jnp.where(override, 0.0, extra)
    density, pressure, vapor = map(_state_axis, (f.density, f.pressure, f.vapor_pressure))
    rho_cp = density * s["const.cp_air"]
    conductance = rho_cp / aero
    h_slope = conductance + rho_cp * extra
    if material == "building" and f.solid_wind is not None:
        h_doe2, slope_doe2 = voxel_doe2_exchange(temperature - _state_axis(reference), _state_axis(f.cos_tilt),
                                                 _state_axis(f.solid_wind), _state_axis(f.roughness),
                                                 _state_axis(f.convective_scale), settings=s)
        doe2_on = jnp.broadcast_to(_state_axis(jnp.asarray(f.solid_wind) > 0.0), temperature.shape)
        no_override = True if f.exchange_resistance is None else ~override
        doe2_on = doe2_on & no_override
        conductance = jnp.where(doe2_on, h_doe2, conductance)
        h_slope = jnp.where(doe2_on, slope_doe2, h_slope)
        aero = jnp.where(doe2_on, jnp.maximum(rho_cp / h_doe2, s["param.aero.raa_min"]), aero)
    if f.sensible_conductance is not None:
        explicit = _state_axis(f.sensible_conductance)
        override = jnp.isfinite(explicit) & (explicit > 0.0)
        conductance, h_slope = jnp.where(override, explicit, conductance), jnp.where(override, explicit, h_slope)
    sensible = _sensible_fe(temperature, _state_axis(reference), conductance)[0]
    faces = 2.0 if is_leaf else 1.0
    rs_face = faces * photosynthesis.resistance
    if material == "water":
        latent, le_slope = water_evap(temperature, density, pressure, vapor, conductance, rs_face,
                                     _state_axis(surface.evaporation_coefficient), aero_resistance=aero,
                                     variant="ve", settings=s)
    else:
        latent = _latent_ve(temperature, density, pressure, vapor, aero, rs_face, s)
        le_slope = _latent_slope_engine_ve(temperature, density, pressure, aero, rs_face, s, vapor_pressure=vapor)
        active = jnp.broadcast_to(material != "building", latent.shape)   # 干土截断已删除（规范 §1.14）
        latent, le_slope = jnp.where(active, latent, 0.0), jnp.where(active, le_slope, 0.0)

    # 末轴依次放直散总量与纯散射量。
    def paired_radiation(diffuse, direct):
        return jnp.stack(jnp.broadcast_arrays(diffuse + direct, diffuse), axis=-1)

    e = _state_axis(jnp.clip(surface.emissivity, s["limit.emissivity_min"], s["limit.emissivity_max"]))
    absorbed_sw = paired_radiation(radiation.diffuse_shortwave, radiation.direct_shortwave)
    absorbed_lw = paired_radiation(radiation.diffuse_longwave, radiation.direct_longwave)
    rn = _net_ve(absorbed_sw, absorbed_lw, temperature, e, is_leaf, s)
    if storage is None:
        zero = jnp.zeros_like(temperature)
        ground = VoxelStorage(zero, zero, jnp.ones_like(temperature))
    else:
        ground = storage.storage(temperature, rn)
    source = _state_axis(surface.heat_source) if material == "building" else 0.0
    residual = energy_residual(rn, sensible, latent, ground.flux, source=source, is_leaf=is_leaf, variant="ve")
    radiation_slope = 4.0 * faces * e * s["const.stefan_boltzmann"] * temperature ** 3
    response = ground.radiative_scale * radiation_slope + faces * (h_slope + le_slope) + ground.slope
    gas = surface_state(vapor, _saturation_st(temperature, s), _state_axis(f.co2_ppm), photosynthesis.ci_ppm,
                        aero, rs_face)

    if material == "water":
        fraction = jnp.clip(f.sunlit_fraction, 0.0, 1.0)
        mixed_temperature = _mix(temperature, fraction)
        water_response = (_mix(response - radiation_slope, fraction)
                          + 4.0 * e[..., 0] * s["const.stefan_boltzmann"] * mixed_temperature ** 3)
        residual = jnp.broadcast_to(_state_axis(_mix(residual, fraction)), temperature.shape)
        response = jnp.broadcast_to(_state_axis(water_response), temperature.shape)
    return VoxelFlux(rn, sensible, latent, ground.flux, residual, response), gas


# 按受光比例混合向阳和背阴两状态。
def _mix(states, sunlit_fraction):
    return sunlit_fraction * states[..., 0] + (1.0 - sunlit_fraction) * states[..., 1]


def energy_pass(state, surface, forcing, radiation, storage=None, *, material, leaf_method=None, iteration=0,
                mode="engine", advance=True, update_physiology=True, settings=None):
    """Advance physiology, surface gases and temperature by one VoxelEB pass."""
    s = resolve("ve", settings, ("ve",), "energy_pass")
    if material not in ("vegetation", "soil", "building", "water"):
        raise ValueError(f"unsupported VoxelEB balance material {material!r}")
    if mode not in ("engine", "exact"):
        raise ValueError(f"unsupported VoxelEB balance mode {mode!r}")
    t = state.temperature
    is_leaf = material == "vegetation"
    if is_leaf:
        if surface.leaf is None:
            raise TypeError("vegetation balance requires leaf parameters")
        method = ue.option_code("photosynthesisModel", s["method.photosynthesisModel"]) if leaf_method is None else leaf_method
        if method not in (0, 1):
            raise ValueError("VoxelEB vegetation method must be 0 or 1")
        active = jnp.asarray(update_physiology, dtype=bool)
        photosynthesis = lax.cond(active, lambda: _leaf_state(state, surface, forcing, radiation, method, iteration, mode, s),
                                  lambda: state.photosynthesis)
        dry = False
    else:
        photosynthesis, dry = _nonleaf_state(t, surface, forcing, material, s)
    flux, gas = _fluxes(t, surface, forcing, radiation, storage, photosynthesis, dry, material, s)
    if advance:
        damping = (_relaxation_ve(None, iteration, is_leaf, s) if mode == "engine"
                   else s["control.exact_relaxation"])
        if material == "water":
            mixed = _mix(t, jnp.clip(forcing.sunlit_fraction, 0.0, 1.0))
            t = jnp.broadcast_to(_state_axis(mixed), t.shape)
        t = _newton_step_ve(t, flux.residual, flux.response, damping, s).astype(state.temperature.dtype)
    gas = jax.tree.map(lambda value: value.astype(t.dtype), gas)
    return VoxelIteration(t, photosynthesis.resistance, gas, photosynthesis), flux


# 两状态残差均有限且不超容差才判定闭合。
def _converged(residual, settings):
    return jnp.all(jnp.isfinite(residual) & (jnp.abs(residual) <= settings["tol.energy_residual"]), axis=-1)


def node_balance(initial_temperature, surface, forcing, radiation, storage: PreparedVoxelHistory | None = None, *,
                 material, leaf_method=None, mode="engine", iterations=None, settings=None) -> VoxelSolution:
    """Solve a homogeneous VoxelEB material group at fixed incoming radiation.

    State pairs end with (sunlit, shaded). Exact mode solves the continuous
    local temperature and physiology fixed point and differentiates its
    residual with respect to the prescribed boundary and material inputs.
    """
    s = resolve("ve", settings, ("ve",), "node_balance")
    state = initial_iteration(initial_temperature, forcing, settings=s)

    # 把当前迭代量送入固定材料与边界条件下的能量计算。
    def calculate(value, i, advance=True, physiology=True):
        return energy_pass(value, surface, forcing, radiation, storage, material=material, leaf_method=leaf_method,
                           mode=mode, iteration=i, advance=advance, update_physiology=physiology, settings=s)

    if mode == "engine":
        count = s["control.max_iterations"] if iterations is None else iterations
        state, used = _solve_engine(calculate, state, count, s)
        settled = True
    elif mode == "exact":
        count = s["control.exact_iterations"] if iterations is None else iterations
        state, settled = _solve_exact(calculate, state, count, material == "vegetation", s)
        used = jnp.int32(count)
    else:
        raise ValueError(f"unsupported VoxelEB balance mode {mode!r}")
    physiology = (mode == "exact") | (used < s["control.physiology_update_iterations"])
    state, flux = calculate(state, used, advance=False, physiology=physiology)
    return VoxelSolution(state.temperature, flux, state.resistance, state.gas, state.photosynthesis, used,
                         settled & _converged(flux.residual, s))


# 执行引擎式迭代并返回实际使用的步数。
def _solve_engine(calculate, state, count, s):
    # 停止后保持当前迭代量不变。
    def step(i, carry):
        state, used, active = carry

        # 推进一次能量平衡并更新继续标志。
        def update():
            updated, flux = calculate(state, i, physiology=i < s["control.physiology_update_iterations"])
            keep_going = (i + 1 < s["control.min_iterations"]) | ~jnp.all(_converged(flux.residual, s))
            return updated, used + 1, keep_going

        return lax.cond(active, update, lambda: carry)

    state, used, _ = lax.fori_loop(0, count, step, (state, jnp.int32(0), jnp.asarray(True)))
    return state, used


# 对未收敛的精确解停止梯度传播。
def _solve_exact(calculate, start, count, is_leaf, s):
    # 拼接温度、阻抗坐标和两种叶面气体量。
    def pack(value):
        if not is_leaf:
            return value.temperature
        tiny = jnp.finfo(value.temperature.dtype).tiny
        rs = jnp.log(jnp.maximum(value.resistance, tiny))
        return jnp.concatenate((value.temperature, rs, value.gas.vapor_pressure, value.gas.co2_ppm), axis=-1)

    # 还原温度和气体字段并将对数阻抗取指数。
    def unpack(vector):
        if not is_leaf:
            return start._replace(temperature=vector)
        t, log_rs, vapor, co2 = jnp.split(vector, 4, axis=-1)
        return VoxelIteration(t, jnp.exp(log_rs), SurfaceState(vapor, co2), start.photosynthesis)

    # 计算候选向量与一次能量更新之间的偏差。
    def root(vector):
        result, _ = calculate(unpack(vector), 0)
        return vector - pack(result)

    # 在给定次数内迭代不动点方程。
    def solve(function, vector):
        # 仅在偏差有限时更新对应分量。
        def step(_, current):
            defect = function(current)
            return jnp.where(jnp.isfinite(defect), current - defect, current)

        return lax.fori_loop(0, count, step, vector)

    # 逐批求解线性系统并移除右端的单列维度。
    def tangent_solve(function, value):
        # Each voxel has its own local fixed point under prescribed radiation.
        # One basis direction per state coordinate recovers every voxel's block.
        basis = jnp.eye(value.shape[-1], dtype=value.dtype)
        columns = jax.vmap(lambda axis: function(jnp.broadcast_to(axis, value.shape)))(basis)
        matrix = jnp.moveaxis(columns, 0, -1)
        return jnp.linalg.solve(matrix, value[..., None])[..., 0]

    value = lax.custom_root(root, pack(start), solve, tangent_solve)
    defect = root(value)
    settled = jnp.all(jnp.isfinite(defect) & (jnp.abs(defect) <= s["tol.exact_balance_update"]), axis=-1)
    return unpack(jnp.where(settled[..., None], value, lax.stop_gradient(value))), settled
