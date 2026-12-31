"""Four-component STREAM node solver in the engine's temperature and gust coordinates."""
from __future__ import annotations

from typing import NamedTuple

from jax import lax
import jax.numpy as jnp

from streamjax.aero.resistance import ExchangeAir, StreamAero, canopy, gust
from streamjax.aero.stability import inverse_obukhov
from streamjax.core.method_options import method as _method, stability as _stability
from streamjax.core.settings import resolve
from streamjax.flux.latent import latent, latent_slope_engine
from streamjax.flux.sensible import leaf_conductance
from streamjax.flux.soil_resistance import soil_resistance
from streamjax.forcing.air_state import air_state
from streamjax.geometry.exchange import exchange
from streamjax.leaf.photosynthesis import StreamLeafParams, collatz, stream_leaf_params
from streamjax.radiation.hom3 import longwave_transfer
from streamjax.radiation.net import net
from streamjax.solve.newton_step import newton_step, residual, response
from streamjax.solve.relaxation import relaxation
from streamjax.solve.stream_implicit_jacobian import implicit_coordinates, solve_exact
from streamjax.solve.temperature_cap import limit_temperature, temperature_cap
from streamjax.storage.history import roll_soil_history
from streamjax.storage.soil import SoilThermalProps, StreamHistory, column, inertia, ratio, thermal_props


# 汇集冠层结构、土壤水分、发射率和叶片参数。
class StreamSurface(NamedTuple):
    lai: float
    height: float
    leaf_width: float
    leaf_emissivity: float
    soil_emissivity: float
    soil_moisture: float
    saturated_moisture: float
    leaf: StreamLeafParams
    temperature_cap: float
    reference_height: float
    co2: float
    heat_roughness_kb: float
    conductivity: float
    volumetric_capacity: float
    fixed_soil_resistance: float
    is_soil: bool
    # 2026-12-08 公式统一（规范 §1.4）：裸地 kB⁻¹ 方案按地类 ground.surface：soil/snow/ice/glacier → Yang 2008（0），
    # water → Brutsaert 光滑面（2），其他（impervious 等）→ Kanda 2007（1）；同 classes.cpp readGround
    heat_roughness_scheme: int = 0
    # 2026-12-09 方法选项（决定 #7）：soilBottomBoundary = fixedTemperature 的 3 m 底温（K，energy.deepSoilTemperature）；
    # NaN = 保持起转初始剖面的底温
    deep_soil_temperature: float = float("nan")

def stream_surface(*, settings=None) -> StreamSurface:
    """Default local STREAM surface; replace per-class material and biophysical inputs."""
    s = resolve("st", settings, ("st",), "stream_surface")
    c = s.section("param.class_defaults")
    return StreamSurface(
        0., c["canopy_height"], c["leaf_width"], s["param.leaf.emissivity_broadband"], c["soil_emissivity"],
        c["default_soil_moisture"], c["saturated_moisture"], stream_leaf_params(settings=s), 0., c["reference_height"],
        s["param.leaf.co2_ppm"], s["param.aero.heat_roughness_kb"], c["soil_conductivity"],
        c["soil_volumetric_capacity"], s["param.soil.fixed_resistance"], True,
    )


class StreamForcing(NamedTuple):
    """Air temperature (K), vapour and total pressure (hPa), wind (m/s),
    downward longwave (W/m²), solar zenith (degrees), visibility and dt (s).
    """

    temperature: float
    vapor_pressure: float
    pressure: float
    wind: float
    sky_down: float
    sun_zenith_deg: float
    sunlit: bool
    dt: float


# 按状态记录短波吸收、叶片 PAR 与受光面积。
class StreamShortwave(NamedTuple):
    absorbed: jnp.ndarray
    par_leaf: jnp.ndarray
    soil_sunlit_fraction: float
    lai_sunlit: float

    @classmethod
    def from_components(cls, components):
        """Collect four local-band absorptions and two leaf PAR values from hom3."""
        absorbed = jnp.stack((components.soil_direct + components.soil_diffuse_sun,
                              components.soil_diffuse_shade,
                              components.leaf_direct + components.leaf_diffuse_sun,
                              components.leaf_diffuse_shade), axis=-1)
        par = jnp.stack((components.par_sun, components.par_shade), axis=-1)
        return cls(absorbed, par, components.soil_sunlit_fraction, components.lai_sunlit)


class StreamState(NamedTuple):
    """Warm start for one pixel. Temperatures (K) follow soil sun/shade then
    leaf sun/shade. inverse_l is in m⁻¹ and scene_sensible in W/m².
    """

    temperature: jnp.ndarray
    inverse_l: float
    scene_sensible: float
    soil_sun: StreamHistory
    soil_shade: StreamHistory


# 汇总像元能量通量、稳定度和阵风偏差及迭代诊断。
class StreamDiagnostics(NamedTuple):
    net_radiation: jnp.ndarray
    sensible: jnp.ndarray
    latent: jnp.ndarray
    ground: jnp.ndarray
    residual: jnp.ndarray
    stability_residual: jnp.ndarray
    gust_residual: jnp.ndarray
    friction_velocity: jnp.ndarray
    melt_flux: jnp.ndarray
    iterations: jnp.ndarray
    converged: jnp.ndarray
    fallback_used: jnp.ndarray
    stability_limited: jnp.ndarray
    implicit_valid: jnp.ndarray
    stability_converged: jnp.ndarray
    melt_limited: jnp.ndarray


# 将可延续的状态与当步诊断分开保存。
class StreamNode(NamedTuple):
    state: StreamState
    diagnostics: StreamDiagnostics


# 记录能量各项、融化前后残差和阻抗等求解中间量。
class StreamTerms(NamedTuple):
    net_radiation: jnp.ndarray
    sensible: jnp.ndarray
    latent: jnp.ndarray
    ground: jnp.ndarray
    raw_residual: jnp.ndarray
    residual: jnp.ndarray
    melt: jnp.ndarray
    target: jnp.ndarray
    scene_h: jnp.ndarray
    aero: StreamAero
    aero_resistance: jnp.ndarray
    surface_resistance: jnp.ndarray
    ground_slope: jnp.ndarray


# 前两项填入向阳与背阴土壤量，叶片位置补零。
def _pack_soil(sun, shade):
    return jnp.stack((sun, shade, jnp.zeros_like(sun), jnp.zeros_like(shade)))


def _most(s):
    """2026-12-09 方法选项（决定 #1）：STREAM stabilityCorrection（true = MOST；false = 中性）。"""
    return _stability(s["method.stabilityCorrection"], where="STREAM ") == "true"


# 生成局地评价函数，并给出权重、活动标记和土柱共享状态。
def _problem(state, surface, forcing, shortwave, s, frozen_profile=False, exact=False):
    lai = jnp.maximum(surface.lai, 0.0)
    leaves = lai > 0.0
    safe_lai = jnp.where(leaves, lai, 1.0)
    nodes = exchange(safe_lai, settings=s)
    density = air_state(forcing.temperature, forcing.pressure, forcing.vapor_pressure, variant="st", settings=s).density
    material = SoilThermalProps(surface.conductivity, surface.volumetric_capacity)
    # 2026-12-09 方法选项（决定 #9）：键 soilThermalMethod，johansen（原取值名 moisture，旧键 method.soil_thermal）
    if s["method.soilThermalMethod"] == "johansen":
        wet = thermal_props(surface.saturated_moisture, surface.soil_moisture, settings=s)
        material = SoilThermalProps(*(jnp.where(surface.is_soil, a, b) for a, b in zip(wet, material)))
    gamma = material.thermal_inertia()
    # 2026-12-09 方法选项（决定 #10）：键 soilHeatMethod（原 method.soil_heat）；未知取值回退 surface 并警告（原抛异常）
    soil_heat = _method("soilHeatMethod", s["method.soilHeatMethod"])
    most = _most(s)
    dt = jnp.maximum(forcing.dt, s["limit.soil_timestep_min"])
    shared_column = None
    if soil_heat == "depth":
        coefficients = SoilThermalProps(*(lax.stop_gradient(a) for a in material)) if frozen_profile else material
        shared_column = column(state.soil_sun.profile, surface.deep_soil_temperature, *coefficients, dt,
                               variant="st", settings=s)
        ground_slope = shared_column.flux_slope()
    else:
        ground_slope = 2.0 * gamma / jnp.sqrt(jnp.pi * dt)

    rss = soil_resistance(surface.soil_moisture, surface.saturated_moisture,
                          fixed_resistance=surface.fixed_soil_resistance, settings=s)
    rss = jnp.where(surface.is_soil, rss, jnp.maximum(surface.fixed_soil_resistance, 0.0))
    soil_sun = jnp.clip(shortwave.soil_sunlit_fraction, 0.0, 1.0)
    lai_sunlit = jnp.clip(shortwave.lai_sunlit, 0.0, lai)
    sunny_leaf = lai_sunlit / safe_lai
    shaded_leaf = (lai - lai_sunlit) / safe_lai
    weights = jnp.stack((soil_sun, 1.0 - soil_sun, sunny_leaf, shaded_leaf))
    active = jnp.stack((True, True, leaves, leaves))

    # 评价各分量能量收支、融化修正及气动目标。
    def evaluate(temperature, inverse_l, scene_sensible):
        aero = canopy(surface.reference_height, forcing.wind, surface.height, lai, surface.leaf_width, inverse_l,
                      variant="st", gust_speed=gust(scene_sensible, density, forcing.temperature, settings=s),
                      heat_roughness_kb=surface.heat_roughness_kb, freeze_stability_profile=frozen_profile, settings=s,
                      heat_roughness_scheme=surface.heat_roughness_scheme,
                      air=ExchangeAir(scene_sensible, density, forcing.temperature, forcing.pressure))
        lw = jnp.stack(longwave_transfer(nodes, surface.leaf_emissivity, surface.soil_emissivity,
                       forcing.sky_down, temperature, forcing.sun_zenith_deg, forcing.sunlit, settings=s))
        bare_lw = surface.soil_emissivity * forcing.sky_down
        lw = jnp.where(leaves, lw, _pack_soil(bare_lw, bare_lw))
        soil_net = net(shortwave.absorbed[:2], lw[:2], temperature[:2], emissivity=surface.soil_emissivity,
                       variant="st", settings=s)
        leaf_net = net(shortwave.absorbed[2:], lw[2:], temperature[2:], emissivity=surface.leaf_emissivity,
                       lai=lai, variant="st", settings=s)
        radiation = jnp.concatenate((soil_net, leaf_net))
        ra = jnp.stack((aero.soil_resistance, aero.soil_resistance, aero.leaf_resistance, aero.leaf_resistance))
        leaf_temperature = jnp.where(leaves, temperature[2:], forcing.temperature)
        # 2026-12-08 公式统一（规范 §1.13）：统一自洽 Ball–Berry，gb 取每片叶的整条阻抗 LAI·r_leaf(地面面积)
        leaf_rs = collatz(surface.leaf, leaf_temperature, shortwave.par_leaf, forcing.vapor_pressure,
                          forcing.pressure, 0.0, surface.co2, density, "exact" if exact else "engine", variant="st",
                          settings=s, boundary_resistance=jnp.where(leaves, aero.leaf_resistance * safe_lai, 1.0)) / safe_lai
        rs = jnp.concatenate((jnp.stack((rss, rss)), leaf_rs))
        conductance = leaf_conductance(density, ra, variant="st", settings=s)
        h = jnp.where(active, conductance * (temperature - forcing.temperature), 0.0)
        le = latent(temperature, density, forcing.pressure, forcing.vapor_pressure, ra, rs, variant="st", settings=s)
        le = jnp.where(active, le, 0.0)
        if soil_heat == "surface":
            g = _pack_soil(inertia(temperature[0], state.soil_sun, dt=dt, thermal_inertia=gamma, variant="st", settings=s),
                           inertia(temperature[1], state.soil_shade, dt=dt, thermal_inertia=gamma, variant="st", settings=s))
            g_slope = jnp.stack((ground_slope, ground_slope, 0.0, 0.0))
        elif soil_heat == "depth":
            g = _pack_soil(shared_column.flux(temperature[0]), shared_column.flux(temperature[1]))
            g_slope = jnp.stack((ground_slope, ground_slope, 0.0, 0.0))
        else:
            ground, slope = ratio(soil_net, temperature=temperature[:2], emissivity=surface.soil_emissivity,
                                  variant="st", settings=s)
            g, g_slope = _pack_soil(*ground), _pack_soil(*slope)
        raw = residual(radiation, h, le, g, variant="st")
        melt = temperature_cap(temperature, raw, surface.temperature_cap)
        scene_h = _weight(h, weights)
        target = inverse_obukhov(scene_h, density, forcing.temperature, aero, variant="st", settings=s)
        if not most:
            # 2026-12-09 方法选项（决定 #1）：stabilityCorrection = false → 中性 1/L = 0（ψ = 0）；w* 照常
            target = jnp.zeros_like(target)
        return StreamTerms(radiation, h, le, g, raw, melt.residual, melt.melt_flux,
                           target, scene_h, aero, ra, rs, g_slope)

    return evaluate, weights, active, density, shared_column


# 按四分量面积权重合成像元量。
def _weight(values, weights):
    return weights[0] * values[0] + weights[1] * values[1] + weights[2] * values[2] + weights[3] * values[3]


# 将四个分量温度、逆长度和阵风通量组成六维坐标。
class _Coordinates(NamedTuple):
    temperature: jnp.ndarray
    inverse_l: jnp.ndarray
    gust_flux: jnp.ndarray


# 保存迭代位置、松弛历史、括区、快照及最优评分。
class _Iteration(NamedTuple):
    x: _Coordinates
    count: jnp.ndarray
    done: jnp.ndarray
    coefficient: jnp.ndarray
    previous_error: jnp.ndarray
    bracket: jnp.ndarray
    snapshot: _Coordinates
    bracket_low: jnp.ndarray
    bracket_high: jnp.ndarray
    expansions: jnp.ndarray
    best: _Coordinates
    best_score: jnp.ndarray


# 将分量通量加权到像元尺度并附加收敛信息。
def _diagnostics(x, terms, weights, count, bracket, s):
    balance = jnp.max(jnp.abs(terms.residual))
    stability = jnp.abs(x.inverse_l - terms.target)
    gust_error = jnp.abs(x.gust_flux - terms.scene_h)
    stable = stability <= s["tol.stability_final_factor"] * _stability_tol(terms.target, s)
    closed = stable & (balance <= s["tol.energy_residual_final"]) & (gust_error <= s["tol.gust_residual_final"])
    return StreamDiagnostics(_weight(terms.net_radiation, weights), terms.scene_h,
                             _weight(terms.latent, weights), _weight(terms.ground, weights),
                             balance, stability, gust_error, terms.aero.friction_velocity,
                             _weight(terms.melt, weights), count, closed, bracket, terms.aero.stability_limited,
                             jnp.asarray(False), stable, jnp.any(terms.melt > 0.0))


# 组合绝对容差与随稳定度目标缩放的相对容差。
def _stability_tol(target, s):
    return s["tol.stability_abs"] + s["tol.stability_rel"] * jnp.abs(target)


# 取能量、阵风和稳定度三项中最差的评分，无效解记为无穷。
def _estimate_score(x, terms, active, s):
    finite = jnp.isfinite(x.temperature)
    for flux in (terms.net_radiation, terms.sensible, terms.latent, terms.ground, terms.residual, terms.melt):
        finite = finite & jnp.isfinite(flux)
    gust_error = jnp.abs(x.gust_flux - terms.scene_h)
    valid = (jnp.all(~active | finite) & jnp.isfinite(terms.target) & jnp.isfinite(x.inverse_l)
             & jnp.isfinite(x.gust_flux) & jnp.isfinite(gust_error) & jnp.isfinite(terms.aero.friction_velocity))
    energy = jnp.max(jnp.where(active, jnp.abs(terms.residual), 0.0)) / s["tol.energy_residual_final"]
    gust_score = gust_error / s["tol.gust_residual_final"]
    stability = jnp.abs(x.inverse_l - terms.target) / (s["tol.stability_final_factor"] * _stability_tol(terms.target, s))
    return jnp.where(valid, jnp.maximum(energy, jnp.maximum(gust_score, stability)), jnp.inf)


# 仅更新活动分量，再应用地表温度上限。
def _updated_temperature(x, terms, surface, forcing, active, density, s):
    eps = jnp.stack((surface.soil_emissivity, surface.soil_emissivity, surface.leaf_emissivity, surface.leaf_emissivity))
    leaf_faces = 2.0 * jnp.maximum(surface.lai, 0.0)
    faces = jnp.stack((1.0, 1.0, leaf_faces, leaf_faces))
    limited = jnp.clip(x.temperature, s["limit.temperature_min"], s["limit.temperature_max"])
    radiative = 4.0 * faces * eps * s["const.stefan_boltzmann"] * limited**3
    sensible = leaf_conductance(density, terms.aero_resistance, variant="st", settings=s)
    latent = latent_slope_engine(x.temperature, density, forcing.pressure, forcing.vapor_pressure,
                                 terms.aero_resistance, terms.surface_resistance, variant="st", settings=s)
    d = response(radiative, sensible, latent, terms.ground_slope, variant="st")
    temperature = newton_step(x.temperature, terms.residual, d, temperature_cap=surface.temperature_cap,
                              variant="st", settings=s)
    offsets = jnp.asarray((s["control.fallback_temperature_sun_offset"], s["control.fallback_temperature_shade_offset"]) * 2)
    temperature = jnp.where(jnp.isfinite(temperature), temperature, forcing.temperature + offsets)
    return limit_temperature(jnp.where(active, temperature, x.temperature), surface.temperature_cap)


# 按引擎迭代流程选出最终坐标并返回诊断与有效性。
def _engine_root(evaluate, initial, surface, forcing, weights, active, density, bracket_fallback, s):
    max_iterations = max(1, s["control.max_iterations"])
    bracket_budget = max_iterations * s["control.bracket_budget_factor"]
    bracket_damping = s["control.bracket_damping"]
    bracket_enabled = bracket_fallback & s["control.bracket_fallback"]
    inverse_limit = s["limit.inverse_obukhov_max"]

    # 检查停止标志，进入括区搜索时允许追加迭代预算。
    def unfinished(it):
        return (it.count < jnp.where(it.bracket, max_iterations + bracket_budget, max_iterations)) & ~it.done

    # 更新坐标和括区，同时维护快照与当前最佳结果。
    def step(it):
        x = it.x
        terms = evaluate(*x)
        score = _estimate_score(x, terms, active, s)
        better = score < it.best_score
        inner = ((jnp.max(jnp.abs(terms.residual)) <= s["tol.energy_residual"])
                 & (jnp.abs(x.gust_flux - terms.scene_h) <= s["tol.gust_residual"]))
        closed = jnp.isfinite(score) & inner & (jnp.abs(x.inverse_l - terms.target) <= _stability_tol(terms.target, s))
        t_next = _updated_temperature(x, terms, surface, forcing, active, density, s)
        t_next = jnp.where(it.bracket, x.temperature + bracket_damping * (t_next - x.temperature), t_next)
        gust_next = jnp.where(it.bracket, x.gust_flux + bracket_damping * (terms.scene_h - x.gust_flux), terms.scene_h)
        ordinary = relaxation(x.inverse_l, target=terms.target, coefficient=it.coefficient,
                              previous_error=it.previous_error, variant="st", settings=s)

        low = jnp.where(inner & it.bracket & (ordinary.error > 0.0), x.inverse_l, it.bracket_low)
        high = jnp.where(inner & it.bracket & ~(ordinary.error > 0.0), x.inverse_l, it.bracket_high)
        has_bracket = jnp.isfinite(low) & jnp.isfinite(high)
        extent = jnp.maximum(jnp.abs(ordinary.error), s["control.bracket_step_min"])
        extent *= 2.0 ** jnp.minimum(it.expansions, s["control.bracket_max_expansion_doublings"])
        direction = jnp.where(ordinary.error > 0.0, extent, -extent)
        expanded = jnp.clip(x.inverse_l + direction, -inverse_limit, inverse_limit)
        proposed = jnp.where(has_bracket, 0.5 * (low + high), expanded)
        bracket_next = jnp.where(inner, proposed, x.inverse_l)
        inverse_next = jnp.where(it.bracket, bracket_next, ordinary.inverse_l)
        stuck = it.bracket & inner & (inverse_next == x.inverse_l)
        expand_now = it.bracket & inner & ~has_bracket & ~closed
        nxt = _Coordinates(t_next, inverse_next, gust_next)
        nxt = _choose_coordinates(closed, x, nxt)
        start = (~it.bracket) & (~closed) & bracket_enabled & (it.count + 1 == max_iterations)
        snapshot = _choose_coordinates(start, nxt, it.snapshot)
        coefficient = jnp.where(it.bracket, it.coefficient, ordinary.coefficient)
        previous_error = jnp.where(it.bracket, it.previous_error, ordinary.error)
        return _Iteration(nxt, it.count + 1, closed | stuck, coefficient, previous_error,
                          it.bracket | start, snapshot, low, high, it.expansions + expand_now.astype(int),
                          _choose_coordinates(better, x, it.best), jnp.where(better, score, it.best_score))

    warm = _Iteration(initial, jnp.asarray(0), jnp.asarray(False), jnp.asarray(s["control.stability_relaxation"]),
                      jnp.asarray(0.0), jnp.asarray(False), initial, jnp.asarray(jnp.nan), jnp.asarray(jnp.nan),
                      jnp.asarray(0), initial, jnp.asarray(jnp.inf))
    stop = lax.while_loop(unfinished, step, warm)

    # 重新评价候选，非有限评分不得标记收敛。
    def diagnose(x):
        terms = evaluate(*x)
        score = _estimate_score(x, terms, active, s)
        d = _diagnostics(x, terms, weights, stop.count, stop.bracket, s)
        return x, d._replace(converged=d.converged & jnp.isfinite(score)), score

    final = diagnose(stop.x)
    if bracket_fallback is not False:
        # 必要时回退至保存的快照而非使用当前解。
        def select_snapshot(found):
            snapshot = diagnose(stop.snapshot)
            restore = snapshot[1].converged | (snapshot[2] < found[2])
            return lax.cond(restore, lambda: snapshot, lambda: found)

        final = lax.cond(stop.bracket & ~final[1].converged, select_snapshot, lambda found: found, final)

    # PixelEB uses the best finite iterate to seed the next node and keeps this node marked failed.
    def recover_best(_):
        x, d, score = diagnose(stop.best)
        return x, d._replace(converged=jnp.asarray(False)), score

    x, d, score = lax.cond(~final[1].converged & (stop.best_score < final[2]),
                           recover_best, lambda found: found, final)
    valid = jnp.isfinite(score)
    x = _choose_coordinates(valid, x, initial)
    d = StreamDiagnostics(*(jnp.where(valid, value, jnp.zeros_like(value)) for value in d))
    return x, d, valid


# 用同一条件逐字段选择整套求解坐标。
def _choose_coordinates(select_left, left, right):
    return _Coordinates(*(jnp.where(select_left, a, b) for a, b in zip(left, right)))


# 将六维向量拆回四温度、逆长度和阵风通量。
def _from_vector(u):
    return _Coordinates(u[:4], u[4], u[5])


# 提供完整耦合方程和独立温度平衡方程。
def _equilibrium(evaluate, initial_t, cap, active):
    # 活动分量使用受限能量式，其余分量锚定在初温。
    def balance(temperature, terms):
        # With a positive cap, R >= 0 is allowed at the melting point.
        capped = jnp.where(cap > 0.0, jnp.minimum(terms.raw_residual, cap - temperature), terms.raw_residual)
        return jnp.where(active, capped, initial_t - temperature)

    # 拼接温度平衡、稳定度和阵风通量约束。
    def joint(u):
        x = _from_vector(u)
        terms = evaluate(*x)
        return jnp.r_[balance(x.temperature, terms), x.inverse_l - terms.target, x.gust_flux - terms.scene_h]

    return joint, balance


# 返回精确根并分别标记数值收敛与隐式导数有效性。
def _exact_root(state, surface, forcing, shortwave, evaluate, initial, weights, active, density, frozen, s):
    warm, _, _ = _engine_root(evaluate, initial, surface, forcing, weights, active, density, False, s)
    scale = jnp.asarray((s["tol.energy_residual"],) * 4 + (s["tol.stability_abs"], s["tol.gust_residual"]))
    joint, balance = _equilibrium(evaluate, initial.temperature, surface.temperature_cap, active)
    root = solve_exact(joint, jnp.r_[warm.temperature, warm.inverse_l, warm.gust_flux], scale,
                      max_iterations=s["control.exact_node_max_iterations"],
                      backtracking_steps=s["control.exact_node_backtracking_steps"],
                      tolerance=s["tol.exact_node_scaled_residual"])
    point = _from_vector(root.coordinates)
    tolerance = s["tol.exact_node_scaled_residual"]
    raw = evaluate(*point).raw_residual
    near_cap = (surface.temperature_cap > 0.0) & (jnp.abs(point.temperature - surface.temperature_cap) <= tolerance)
    melting = active & near_cap & (raw > tolerance)
    temperature = jnp.where(melting, surface.temperature_cap, point.temperature)
    point = point._replace(temperature=lax.stop_gradient(temperature))
    coordinates = jnp.r_[point.temperature, point.inverse_l, point.gust_flux]
    admissible_temperature = jnp.all((~active) | ((point.temperature >= s["limit.temperature_min"])
                                                  & (point.temperature <= s["limit.temperature_max"])))
    valid = root.converged & admissible_temperature & (jnp.abs(point.inverse_l) <= s["limit.inverse_obukhov_max"])
    interior_t = jnp.all((~active) | ((point.temperature > s["limit.temperature_min"])
                                       & (point.temperature < s["limit.temperature_max"])))
    differentiable = valid & interior_t & (jnp.abs(point.inverse_l) < s["limit.inverse_obukhov_max"])
    differentiable = differentiable & (jnp.abs(point.gust_flux) > tolerance * s["tol.gust_residual"])
    differentiable = differentiable & ~jnp.any(active & near_cap & (jnp.abs(raw) <= tolerance))
    if frozen:
        evaluate_frozen, _, _, _, _ = _problem(state, surface, forcing, shortwave, s, frozen_profile=True, exact=True)

        # 固定稳定度及阵风坐标后只求温度平衡。
        def temperature_equations(t):
            return balance(t, evaluate_frozen(t, point.inverse_l, point.gust_flux))

        has_melt = jnp.any(evaluate(*point).melt > 0.0)
        implicit = implicit_coordinates(temperature_equations, point.temperature, differentiable & ~has_melt,
                                        frozen=True, tolerance=s["tol.implicit_frozen_pivot_min"])
        x = _Coordinates(implicit.coordinates, point.inverse_l, point.gust_flux)
    else:
        implicit = implicit_coordinates(joint, coordinates, differentiable, frozen=False,
                                        tolerance=s["tol.implicit_joint_rcond_min"])
        x = _from_vector(implicit.coordinates)
    d = _diagnostics(x, evaluate(*x), weights, root.iterations, jnp.asarray(False), s)
    return x, d._replace(converged=valid, implicit_valid=implicit.valid)


def node_balance(state, surface, forcing, shortwave, *, bracket_fallback=False, variant="st", settings=None,
                 mode="engine", frozen=False) -> StreamNode:
    """Solve one STREAM node, commit thermal history once, and return the native-style diagnostics.

    Four-component arrays use (soil sun, soil shade, leaf sun, leaf shade). Incoming shortwave and PAR
    are per component area. Inactive leaf temperatures remain in the state but do not enter scene fluxes.
    In engine mode a failed solve commits the native best finite estimate. If no finite estimate exists,
    the incoming state is retained, the soil histories still advance, and the diagnostics are zeroed.
    Exact mode solves all six coordinates jointly. frozen=True keeps the same
    primal and holds the stability and gust coordinates fixed for the tangent.
    diagnostics.implicit_valid reports whether that local derivative was attached.
    """
    s = resolve(variant, settings, ("st",), "node_balance")
    evaluate, weights, active, density, shared_column = _problem(state, surface, forcing, shortwave, s, exact=mode == "exact")
    inverse = jnp.where(jnp.isfinite(state.inverse_l), state.inverse_l, 0.0)
    if not _most(s):
        inverse = jnp.zeros_like(inverse)   # 2026-12-09 方法选项（决定 #1）：中性
    original_t = jnp.asarray(state.temperature)
    absent = (~active) & ~jnp.isfinite(original_t)
    initial_t = jnp.where(absent, forcing.temperature, original_t)
    initial = _Coordinates(initial_t, inverse, jnp.asarray(state.scene_sensible))
    if mode == "engine":
        if frozen:
            raise ValueError("Use mode='exact' for the frozen implicit derivative")
        x, diagnostics, valid = _engine_root(evaluate, initial, surface, forcing, weights, active, density, bracket_fallback, s)
        scene_sensible = jnp.where(valid, diagnostics.sensible, x.gust_flux)
    elif mode == "exact":
        x, diagnostics = _exact_root(state, surface, forcing, shortwave, evaluate, initial, weights, active, density, frozen, s)
        scene_sensible = x.gust_flux
    else:
        raise ValueError("STREAM node balance mode must be 'engine' or 'exact'")
    sun, _ = roll_soil_history(state.soil_sun, None, x.temperature[0], forcing.dt, variant="st", settings=s)
    shade, _ = roll_soil_history(state.soil_shade, None, x.temperature[1], forcing.dt, variant="st", settings=s)
    if shared_column is not None:
        # Preserve separate skin histories but advance the common profile only once, as in pxe_commitSoil.
        boundary = weights[0] * x.temperature[0] + weights[1] * x.temperature[1]
        if mode == "engine":
            boundary = jnp.where(valid, boundary, state.soil_sun.profile[0])
        profile = shared_column.profile(boundary)
        sun, shade = sun._replace(profile=profile), shade._replace(profile=profile)
    published_temperature = jnp.where(absent, original_t, x.temperature)
    after = StreamState(published_temperature, x.inverse_l, scene_sensible, sun, shade)
    return StreamNode(after, diagnostics)
