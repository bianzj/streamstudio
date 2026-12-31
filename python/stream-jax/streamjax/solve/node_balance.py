"""FacetEB node energy balance (``solve.node_balance``), JAX.

Entry functions:

The full shader-side entries are ground(), shell(), wall() and leaf_flux(). grouped() batches a host sequence of their input records.

* :func:`leaf`  ``solve.node_balance@fe`` coupled leaf solver: leaf temperature and stomatal resistance solved jointly, port
  of the leaf branch of models/engine/shared/physics/facetrtcore.cpp with the engine's two solvers
  (:func:`streamjax.solve.leaf_root.leaf_root`, :func:`streamjax.solve.stomatal_bisect.stomatal_bisect`).
* :func:`thermal_residual` (the engine's ``thermal`` lambda), :func:`physiology` (the engine's ``physiology`` lambda),
  :class:`LeafEnv`, :class:`LeafSolution`.

What is solved: for one leaf facet side with fixed inputs, find (T, rs) with

    R(T; rs) = Rn - eps_sum * sigma * (T^4 - T0^4) - Hc (T - Tref) - LE(T, rs) - S (T - Tprev) = 0        thermal
    rs      = physiology(T, rs)                                                                          stomatal

``physiology`` is Collatz (``method=0``) or Farquhar (``method=1``); ``method=None`` is
``method.photosynthesisModel`` (2026-12-09 方法选项（决定 #11）：collatz = 0, md12 = 1; formerly ``method.vegetation_temperature_method``). ``mode="engine"`` repeats the engine's iterations and tolerances
(``tol.leaf_thermal``, ``tol.stomatal_log``, ``control.leaf_*_max_iterations``, Ci bisection); ``mode="exact"`` uses the
``*_exact`` tolerances and iteration budgets. Check the reported convergence flags.
The two solvers attach local implicit tangents to their accepted values.
Use JAX x64 for tolerances below single-precision resolution.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from streamjax.aero.resistance import forced_object, water_conductance
from streamjax.core.settings import resolve
from streamjax.flux.photovoltaic import photovoltaic
from streamjax.flux.water_evap import water_evap
from streamjax.optics.longwave import emissivity
from streamjax.physics import unified_exchange as ue
from streamjax.radiation.net import emission_faces, net, object_net, slope
from streamjax.solve.newton_step import newton_step, residual, response
from streamjax.solve.relaxation import relaxation, relaxed_leaf_step
from streamjax.storage.soil import ratio
from streamjax.flux.latent import _latent_fe, _latent_slope_engine_fe
from streamjax.flux.sensible import _sensible_fe, leaf_conductance
from streamjax.flux.vapor import _saturation
from streamjax.leaf.photosynthesis import LeafParams, _collatz_fe, _farquhar
from streamjax.solve.leaf_root import _leaf_root_fe
from streamjax.solve.stomatal_bisect import _stomatal_bisect_fe

sg = lax.stop_gradient


class LeafEnv(NamedTuple):
    """Per-facet-side inputs of the leaf equation (names follow facetrtcore.cpp)."""
    state_par: jnp.ndarray            # absorbed PAR used by the physiology
    rel_depth: jnp.ndarray            # canopy relative depth (<= 0)
    co2: jnp.ndarray                  # ppm
    air_density: jnp.ndarray          # node moist-air density, kg m-3 (latent heat and the stomatal conductance conversion)
    air_pressure: jnp.ndarray         # hPa
    vapor_pressure: jnp.ndarray       # hPa
    leaf_aero_resistance: jnp.ndarray  # canopy().leaf_resistance
    net_radiation: jnp.ndarray        # facetNetRadiation
    emissivity_sum: jnp.ndarray
    sensible_conductance: jnp.ndarray  # facetSensibleConductance
    sensible_reference: jnp.ndarray
    storage_slope: jnp.ndarray
    previous_t: jnp.ndarray
    t0: jnp.ndarray                   # T[side0], the current iterate of the outer radiation loop


# 保存叶温、阻抗、初温潜热以及两层收敛标记。
class LeafSolution(NamedTuple):
    temperature: jnp.ndarray
    resistance: jnp.ndarray
    latent_at_t0: jnp.ndarray         # what the engine stores: latent(T[side0], rs)
    converged_root: jnp.ndarray       # temperatureRoot reported convergence at the returned resistance
    converged_coupling: jnp.ndarray   # coupledLeaf converged within its iterations


# 用空气端水汽压和阻抗分配估算叶面水汽压。
def _vapor_at_leaf_surface(env, t, r, s):
    sat = _saturation(t, s)
    return env.vapor_pressure + jnp.maximum(0.0, sat - env.vapor_pressure) * env.leaf_aero_resistance / (env.leaf_aero_resistance + r), sat


def physiology(leaf: LeafParams, env: LeafEnv, t, r, method, ci_mode="engine", *, variant="fe", settings=None):
    """Target stomatal resistance at leaf temperature ``t`` when the current resistance is ``r`` (engine lambda ``physiology``)."""
    s = resolve(variant, settings, ("fe",), "physiology")
    return _physiology_fe(leaf, env, t, r, method, ci_mode, s)


# 结合温度、光合有效辐射与湿度求叶片生理响应。
def _physiology_fe(leaf, env, t, r, method, ci_mode, s):
    # 2026-12-08 公式统一（规范 §1.13）：叶面湿度/CO2 由统一 Ball–Berry 自洽求解，gb = 1/ra_leaf（摩尔），
    # 不再在外部按 ea + (es − ea)·ra/(ra + rs) 估叶面水汽压；r 只为兼容保留
    if method == 0:
        return _collatz_fe(leaf, t, env.state_par, env.vapor_pressure, env.air_pressure, env.rel_depth, env.co2,
                           env.air_density, ci_mode, s, env.leaf_aero_resistance)
    sat = _saturation(t, s)
    return _farquhar(leaf, t, env.state_par, jnp.clip(env.vapor_pressure / sat, 0.0, 1.0), env.air_pressure,
                     env.rel_depth, env.co2, env.air_density, "fe", s, None, env.vapor_pressure,
                     env.leaf_aero_resistance)[3]


def thermal_residual(trial, resistance, env: LeafEnv, *, variant="fe", settings=None):
    """(residual, response) of the leaf thermal equation, as the engine's ``thermal`` lambda evaluates it.

    ``response`` is the engine's hand-written Newton slope (minus d(residual)/dT); it only steers the iteration.
    """
    s = resolve(variant, settings, ("fe",), "thermal_residual")
    return _thermal_residual_fe(trial, resistance, env, s)


# 同时给出叶能量偏差与温度响应。
def _thermal_residual_fe(trial, resistance, env, s):
    sigma = s["const.stefan_boltzmann"]
    ra = env.leaf_aero_resistance
    latent = _latent_fe(trial, env.air_density, env.air_pressure, env.vapor_pressure, ra, resistance, s)
    heat, heat_slope = _sensible_fe(trial, env.sensible_reference, env.sensible_conductance)
    residual = (env.net_radiation - env.emissivity_sum * sigma * (trial ** 4 - env.t0 ** 4)
                - heat - latent
                - env.storage_slope * (trial - env.previous_t))
    response = (4.0 * env.emissivity_sum * sigma * trial ** 3 + heat_slope + env.storage_slope
                + _latent_slope_engine_fe(trial, env.air_density, env.air_pressure, env.vapor_pressure, ra, resistance, s))
    return residual, response


def leaf(leaf: LeafParams, env: LeafEnv, method: int | None = None, imposed_resistance: float = 0.0, mode: str = "engine", *,
         variant="fe", settings=None) -> LeafSolution:
    """Solve one leaf facet side. ``method``: 0 Collatz, 1 Farquhar (static; ``None`` = the engine default).
    ``imposed_resistance > 0`` solves the temperature only at that stomatal resistance (the engine's audit path).
    ``mode``: ``"engine"`` or ``"exact"``."""
    s = resolve(variant, settings, ("fe",), "leaf")
    if method is None:
        method = ue.option_code("photosynthesisModel", s["method.photosynthesisModel"])
    if mode == "engine":
        t_tol, t_it = s["tol.leaf_thermal"], s["control.leaf_thermal_max_iterations"]
        c_tol, c_it, ci_mode = s["tol.stomatal_log"], s["control.leaf_stomatal_max_iterations"], "engine"
    elif mode == "exact":
        t_tol, t_it = s["tol.leaf_thermal_exact"], s["control.leaf_thermal_max_iterations_exact"]
        c_tol, c_it, ci_mode = s["tol.stomatal_log_exact"], s["control.leaf_stomatal_max_iterations_exact"], "exact"
    else:
        raise ValueError(mode)
    t_lo, t_hi = s["limit.temperature_min"], s["limit.temperature_max"]
    args = (leaf, env)
    evaluate = lambda t_, aa: _thermal_residual_fe(t_, aa[0], aa[1], s)

    # 在给定阻抗和环境下求指定区间内的叶温根。
    def root(r, e, t0):
        return _leaf_root_fe(evaluate, (r, e), t0, t_tol, t_it, t_lo, t_hi, s)

    # 从环境初温出发，仅取叶温求解结果。
    def thermal(r, a):
        lf, e = a
        return root(r, e, e.t0)[0]

    # 以当前叶温和阻抗更新生理模型。
    def physio(t, r, a):
        lf, e = a
        return _physiology_fe(lf, e, t, r, method, ci_mode, s)

    if imposed_resistance > 0.0:
        r = jnp.asarray(imposed_resistance, dtype=env.t0.dtype)
        t, ok = root(r, env, env.t0)
        coupled_ok = jnp.ones((), bool)
    else:
        t, r, coupled_ok = _stomatal_bisect_fe(thermal, physio, args, c_tol, c_it, s)
        ok = root(sg(r), env, env.t0)[1]
    latent = _latent_fe(env.t0, env.air_density, env.air_pressure, env.vapor_pressure, env.leaf_aero_resistance, r, s)
    return LeafSolution(t, r, latent, ok, coupled_ok)


class SideRadiation(NamedTuple):
    """Single-side energy inputs, ordered by local side 0 and 1 where paired."""
    sw_abs: jnp.ndarray
    lw_in: jnp.ndarray
    rho_tir: jnp.ndarray
    tau_tir: jnp.ndarray
    sw_inc: jnp.ndarray = 0.0


class Air(NamedTuple):
    """Moist density (kg m-3), pressure and vapour pressure (hPa), and reference temperature (K)."""
    density: jnp.ndarray
    pressure: jnp.ndarray
    vapor_pressure: jnp.ndarray
    reference_temperature: jnp.ndarray


class GroundEnv(NamedTuple):
    """Two ground sides. Side inputs can be scalars or pairs. Soil methods 1/2 take an affine storage response."""
    temperature: jnp.ndarray
    radiation: SideRadiation
    air: Air
    aero_resistance: jnp.ndarray
    surface_resistance: jnp.ndarray
    soil_method: jnp.ndarray = 0
    storage_slope: jnp.ndarray = 0.0
    storage_offset: jnp.ndarray = 0.0
    stability_correction: jnp.ndarray = False
    dry: jnp.ndarray = False
    sensible_override: jnp.ndarray = 0.0
    back_side: jnp.ndarray = -1


# 记录光伏开关、参考效率、温度系数与双面率。
class PhotovoltaicSpec(NamedTuple):
    enabled: jnp.ndarray = False
    eta25: jnp.ndarray = 0.0
    gamma: jnp.ndarray = 0.0
    bifaciality: jnp.ndarray = 0.0


class ObjectEnv(NamedTuple):
    """An isothermal two-sided object. Explicit conductance and Air reference encode host boundary overrides."""
    temperature: jnp.ndarray
    previous_temperature: jnp.ndarray
    radiation: SideRadiation
    air: Air
    wind: jnp.ndarray = 0.0              # V at the face centre (log profile, 规范 §1.7)
    convective_scale: jnp.ndarray = 1.0
    radiation_scale: jnp.ndarray = 1.0
    sensible_override: jnp.ndarray = 0.0
    pv: PhotovoltaicSpec = PhotovoltaicSpec()
    cos_tilt: jnp.ndarray = 0.0          # DOE-2/TARP: roof up 1, wall 0, facing down −1
    # 2026-12-08 公式统一（规范 §1.7、§1.19）：DOE-2 粗糙度系数 R_f（MediumRough 1.52；玻璃 1.00，金属 1.11），
    # 水面对数律的参考高度（z − d = max(z_ref, 2) m，facetrtcore.cpp 同）
    roughness: jnp.ndarray = 1.52
    reference_height: jnp.ndarray = 2.0
    # 2026-12-08 公式统一收尾（规范 §1.19）：所在柱的 1/L（m⁻¹，水面对数律的 ψ 用；facetrtcore.cpp columnInverseL）。
    # 有柱边界时由 facet_coupling 按柱填入；``wind`` 同时由柱廓线换到面心高度（水面为参考有效风 U_eff）。
    inverse_l: jnp.ndarray = 0.0


class ShellEnv(NamedTuple):
    """Thin shell, optionally with an evaporating water surface, and aggregate heat capacity (J m-2 K-1)."""
    body: ObjectEnv
    capacity: jnp.ndarray
    dt: jnp.ndarray
    water: jnp.ndarray = False
    surface_resistance: jnp.ndarray = 0.0
    evaporation_coefficient: jnp.ndarray = 1.0
    heat_source: jnp.ndarray = 0.0


class WallEnv(NamedTuple):
    """A wall slab with the externally computed storage slope and offset about the previous temperature."""
    body: ObjectEnv
    outdoor_side: jnp.ndarray
    storage_slope: jnp.ndarray
    storage_offset: jnp.ndarray


class LeafFacet(NamedTuple):
    """Arguments to the full leaf phase, including each side's absorbed PAR and a common temperature."""
    params: LeafParams
    body: ObjectEnv
    leaf_aero_resistance: jnp.ndarray
    state_par: jnp.ndarray
    rel_depth: jnp.ndarray
    co2: jnp.ndarray
    capacity: jnp.ndarray
    dt: jnp.ndarray


class NodeFlux(NamedTuple):
    """Fields in shader F[0..11] order. F[11] is stomatal resistance for a leaf, heat source otherwise."""
    rn: jnp.ndarray
    h: jnp.ndarray
    dh_dt: jnp.ndarray
    le: jnp.ndarray
    dle_dt: jnp.ndarray
    g: jnp.ndarray
    dg_dt: jnp.ndarray
    pv: jnp.ndarray
    dpv_dt: jnp.ndarray
    temperature_step: jnp.ndarray
    stomatal_mismatch: jnp.ndarray
    heat_source_or_stomatal_resistance: jnp.ndarray


class NodeResult(NamedTuple):
    """Two-side fields, temperature (K), energy residual and Newton response."""
    flux: NodeFlux
    temperature: jnp.ndarray
    residual: jnp.ndarray
    response: jnp.ndarray
    converged: jnp.ndarray


# 将标量属性展开到物体两侧。
def _as_sides(value):
    return jnp.broadcast_to(value, (2,))


# 按当前侧的短波、入射长波及热光学量求净辐射。
def _side_net(t, radiation, settings):
    return net(radiation.sw_abs, radiation.lw_in, t, radiation.rho_tir, radiation.tau_tir, settings=settings)


# 结合发射面数计算热辐射响应。
def _radiative_response(t, radiation, settings, *, is_object, is_wall=False):
    faces = emission_faces(is_object, is_wall, settings=settings)
    return slope(t, radiation.rho_tir, radiation.tau_tir, faces, settings=settings)


# 由通量和辐射斜率形成能量残差与更新分母。
def _energy_terms(flux, radiation_slope, *, is_object, is_leaf=False):
    r = residual(flux.rn, flux.h, flux.le, flux.g, flux.pv, flux.heat_source_or_stomatal_resistance,
                 is_object=is_object, is_leaf=is_leaf)
    d = response(radiation_slope, flux.dh_dt, flux.dle_dt, flux.dg_dt, flux.dpv_dt, is_object=is_object)
    return r, d


# 组装非叶片节点的通量、温度、残差和响应。
def _nonleaf_fe(evaluate, env, initial, relax, mode, settings, *, is_object):
    # 在候选温度处同时评价通量与能量平衡项。
    def terms(t, data):
        f, radiative_slope = evaluate(t, data, settings)
        return f, *_energy_terms(f, radiative_slope, is_object=is_object)

    if mode == "exact":
        # Same safeguarded bracket and IFT as the existing scalar leaf temperature root.
        def evaluate_root(t, data):
            return terms(t, data)[1:]

        t, ok = _leaf_root_fe(evaluate_root, env, initial, settings["tol.leaf_thermal_exact"],
                              settings["control.leaf_thermal_max_iterations_exact"],
                              settings["limit.temperature_min"], settings["limit.temperature_max"], settings)
        flux, r, d = terms(t, env)
        return NodeResult(flux, t, r, d, ok)

    flux, r, d = terms(initial, env)
    t = newton_step(initial, r, d, relax, settings=settings)
    return NodeResult(flux, t, r, d, jnp.zeros((), dtype=bool))


# 只接受引擎迭代和精确求解两种模式。
def _check_mode(mode):
    if mode not in ("engine", "exact"):
        raise ValueError(f"unknown node balance mode {mode!r}")


def ground(env: GroundEnv, *, relax=None, iteration=0, mode="engine", variant="fe", settings=None) -> NodeResult:
    """Balance two ground sides independently and mirror the active temperature if a back side is specified."""
    s = resolve(variant, settings, ("fe",), "ground")
    _check_mode(mode)
    damping = relaxation(relax, iteration=iteration, settings=s) if mode == "engine" else None
    return _ground_fe(env, damping, mode, s)


# 展开地表两侧数据但保留原背面标记。
def _ground_sides(env):
    return jax.tree.map(_as_sides, env)._replace(back_side=env.back_side)


# 合并逐侧结果并写回最终地温。
def _ground_fe(env, relax, mode, s):
    side_data = _ground_sides(env)._replace(back_side=jnp.arange(2))
    # 对无效地面侧清零通量和残差。
    def side(data):
        out = _nonleaf_fe(_ground_flux_fe, data, data.temperature, relax, mode, s, is_object=False)
        active = data.back_side != env.back_side
        return out._replace(flux=jax.tree.map(lambda x: jnp.where(active, x, 0.0), out.flux),
                            residual=jnp.where(active, out.residual, 0.0),
                            response=jnp.where(active, out.response, _radiative_response(
                                data.temperature, data.radiation, s, is_object=False)),
                            converged=jnp.where(active, out.converged, mode == "exact"))

    result = jax.vmap(side)(side_data)
    temperature = jnp.where(jnp.arange(2) == env.back_side, result.temperature[::-1], result.temperature)
    return result._replace(temperature=temperature)


# 同时给出地表通量及其辐射响应。
def _ground_flux_fe(t, env, s):
    rn = _side_net(t, env.radiation, s)
    rho_cp = env.air.density * s["const.cp_air"]
    # 2026-12-08 公式统一（规范 §1.3、§1.14）：Kondo–Ishida 自由对流已删除（低风/对流增强改由 aero 的 U_eff = hypot(U, w*)
    # 计入 ra）；干土截断（θ < 0.03 时 LE = 0）已删除，``env.dry`` 只为兼容保留、不再生效（Sellers rss 自然给出大阻抗）。
    rb = env.aero_resistance
    override = env.sensible_override > 0.0
    conductance = jnp.where(override, env.sensible_override, rho_cp / rb)
    h, slope_h = _sensible_fe(t, env.air.reference_temperature, conductance)
    rb = jnp.where(override, rho_cp / conductance, rb)
    args = (t, env.air.density, env.air.pressure, env.air.vapor_pressure, rb, env.surface_resistance, s)
    le = _latent_fe(*args)
    slope_le = _latent_slope_engine_fe(*args)
    soil_g, soil_slope = ratio(rn, settings=s)
    affine = env.soil_method != 0
    g = jnp.where(affine, env.storage_slope * t + env.storage_offset, soil_g)
    slope_g = jnp.where(affine, env.storage_slope, soil_slope)
    zero = jnp.zeros_like(rn)
    flux = NodeFlux(rn, h, slope_h, le, slope_le, g, slope_g, zero, zero, zero, zero, zero)
    return flux, _radiative_response(t, env.radiation, s, is_object=False)


def shell(env: ShellEnv, *, relax=None, iteration=0, mode="engine", variant="fe", settings=None) -> NodeResult:
    """Balance a thin shell, water layer, photovoltaic panel, or hull with a supplied boundary override."""
    s = resolve(variant, settings, ("fe",), "shell")
    _check_mode(mode)
    damping = relaxation(relax, iteration=iteration, settings=s) if mode == "engine" else None
    out = _nonleaf_fe(_shell_flux_fe, env, env.body.temperature, damping, mode, s, is_object=True)
    return jax.tree.map(_as_sides, out)


# 按薄壳的储热斜率调用共用物体通量公式。
def _shell_flux_fe(t, env, s):
    storage_slope = jnp.maximum(0.0, env.capacity) / env.dt
    return _object_flux_fe(t, env.body, s, wall=False, outdoor_side=0, storage_slope=storage_slope,
                           storage_offset=0.0, water=env.water != 0, surface_resistance=env.surface_resistance,
                           evaporation_coefficient=env.evaporation_coefficient, source=env.heat_source)


def wall(env: WallEnv, *, relax=None, iteration=0, mode="engine", variant="fe", settings=None) -> NodeResult:
    """Balance a wall slab exposed on one side, using a precomputed wall-column response."""
    s = resolve(variant, settings, ("fe",), "wall")
    _check_mode(mode)
    damping = relaxation(relax, iteration=iteration, settings=s) if mode == "engine" else None
    out = _nonleaf_fe(_wall_flux_fe, env, env.body.temperature, damping, mode, s, is_object=True)
    return jax.tree.map(_as_sides, out)


# 传入室外侧和墙体储热线性响应。
def _wall_flux_fe(t, env, s):
    return _object_flux_fe(t, env.body, s, wall=True, outdoor_side=env.outdoor_side, storage_slope=env.storage_slope,
                           storage_offset=env.storage_offset, water=False, surface_resistance=0.0,
                           evaporation_coefficient=0.0, source=0.0)


# 根据两侧入射、吸收和电池温度估算发电量。
def _pv_fe(t, body, radiation, s):
    return photovoltaic(body.pv.eta25, body.pv.gamma, body.pv.bifaciality, *radiation.sw_inc, t, *radiation.sw_abs,
                        is_pv=body.pv.enabled, settings=s)


# 组合物体各能量分量和辐射响应。
def _object_flux_fe(t, body, s, *, wall, outdoor_side, storage_slope, storage_offset, water, surface_resistance,
                    evaporation_coefficient, source):
    radiation = jax.tree.map(_as_sides, body.radiation)
    rn = object_net(*_side_net(t, radiation, s), wall, outdoor_side, body.radiation_scale, settings=s)
    faces = jnp.where(wall | water, 1.0, s["param.aero.forced_convection_default_faces"])
    # 2026-12-08 公式统一（规范 §1.7）：DOE-2（原 (5.8 + 4.1√U)·scale），ΔT = 当前面温 − 参考气温，R_f 按材料
    forced = forced_object(body.wind, body.convective_scale, faces, delta_t=t - body.air.reference_temperature,
                           cos_tilt=body.cos_tilt, roughness=body.roughness, settings=s)
    # 2026-12-08 公式统一（规范 §1.19）：水面 = scale·ρcp/ra_water，ra 为对数律 + Charnock z0m + Brutsaert 光滑面 kB⁻¹
    # （引擎 facetrtcore.cpp updateObjectExchange；水面的 body.wind 为参考有效风 U_eff，ψ 用所在柱的 1/L）
    water_h = body.convective_scale * water_conductance(body.wind, body.reference_height,
                                                        body.air.density * s["const.cp_air"],
                                                        body.air.reference_temperature, body.air.pressure,
                                                        body.inverse_l)
    forced = jnp.where(water, water_h, forced)
    conductance = jnp.where(body.sensible_override > 0.0, body.sensible_override, forced)
    h, hs = _sensible_fe(t, body.air.reference_temperature, conductance)
    g = storage_slope * (t - body.previous_temperature) + storage_offset
    power, power_slope = _pv_fe(t, body, radiation, s)
    zero = jnp.zeros_like(rn)
    le, les = lax.cond(
        water,
        lambda: water_evap(t, body.air.density, body.air.pressure, body.air.vapor_pressure, conductance,
                           surface_resistance, evaporation_coefficient, settings=s),
        lambda: (zero, zero),
    )
    flux = NodeFlux(rn, h, hs, le, les, g, storage_slope, power, power_slope, zero, zero, source)
    radiation_slope = _radiative_response(t, jax.tree.map(lambda a: a[0], radiation), s, is_object=True, is_wall=wall)
    return flux, radiation_slope


def leaf_flux(facet: LeafFacet, *, method=None, relax=None, iteration=0, mode="engine", variant="fe",
              settings=None) -> NodeResult:
    """Full two-side FacetEB leaf fields. The existing leaf() remains the scalar coupled-root interface."""
    s = resolve(variant, settings, ("fe",), "leaf_flux")
    _check_mode(mode)
    if method is None:
        method = ue.option_code("photosynthesisModel", s["method.photosynthesisModel"])
    damping = relaxation(relax, iteration=iteration, is_leaf=True, settings=s) if mode == "engine" else None
    return _leaf_flux_fe(facet, method, damping, mode, s)


# 把叶片能量平衡结果扩展到双侧接口。
def _leaf_flux_fe(facet, method, relaxation, mode, s):
    body = facet.body
    radiation = jax.tree.map(_as_sides, body.radiation)
    t0 = jnp.asarray(body.temperature)
    storage_slope = jnp.maximum(0.0, facet.capacity) / facet.dt
    conductance = leaf_conductance(body.air.density, facet.leaf_aero_resistance, body.convective_scale, settings=s)
    par = jnp.maximum(0.0, jnp.sum(_as_sides(facet.state_par)))
    eps_sum = jnp.sum(emissivity(radiation.rho_tir, radiation.tau_tir, settings=s))
    rn = jnp.sum(_side_net(t0, radiation, s))
    env = LeafEnv(par, facet.rel_depth, facet.co2, body.air.density, body.air.pressure, body.air.vapor_pressure,
                  facet.leaf_aero_resistance, rn, eps_sum, conductance, body.air.reference_temperature,
                  storage_slope, body.previous_temperature, t0)
    sol = leaf(facet.params, env, method=method, mode=mode, settings=s)
    t = t0 if mode == "engine" else sol.temperature
    rn = jnp.sum(_side_net(t, radiation, s))
    h, hs = _sensible_fe(t, body.air.reference_temperature, conductance)
    args = (t, body.air.density, body.air.pressure, body.air.vapor_pressure, facet.leaf_aero_resistance, sol.resistance, s)
    le = _latent_fe(*args)
    les = _latent_slope_engine_fe(*args)
    g = storage_slope * (t - body.previous_temperature)
    pv, pvs = _pv_fe(t, body, radiation, s)
    step = relaxed_leaf_step(sol.temperature - t0, relaxation, settings=s) if mode == "engine" else jnp.zeros_like(t)
    mismatch = jnp.abs(jnp.log(sol.resistance / _physiology_fe(facet.params, env, t, sol.resistance, method, mode, s)))
    flux = NodeFlux(rn, h, hs, le, les, g, storage_slope, pv, pvs, step, mismatch, sol.resistance)
    radiation_slope = _radiative_response(t, jax.tree.map(lambda a: a[0], radiation), s, is_object=True)
    r, d = _energy_terms(flux, radiation_slope, is_object=True, is_leaf=True)
    out = NodeResult(flux, t + step, r, d, sol.converged_root & sol.converged_coupling)
    return jax.tree.map(_as_sides, out)


def grouped(cases, *, relax=None, iteration=0, mode="engine", leaf_method=None, variant="fe", settings=None) -> NodeResult:
    """Group a host sequence of facet inputs by category (and leaf C3/C4), batch each group, and scatter to input order."""
    s = resolve(variant, settings, ("fe",), "grouped")
    _check_mode(mode)
    solvers = {GroundEnv: ground, ShellEnv: shell, WallEnv: wall, LeafFacet: leaf_flux}
    groups = {}
    for index, case in enumerate(cases):
        kind = type(case)
        if kind not in solvers:
            raise TypeError(f"unsupported facet input type {kind.__name__}")
        key = (kind, case.params.c4 if kind is LeafFacet else None)
        if kind is GroundEnv:
            case = _ground_sides(case)
        else:
            rad = jax.tree.map(_as_sides, case.body.radiation)
            case = case._replace(body=case.body._replace(radiation=rad))
            if kind is LeafFacet:
                case = case._replace(state_par=_as_sides(case.state_par))
        groups.setdefault(key, []).append((index, case))

    grouped_indices = []
    batches = []
    for (kind, _), entries in groups.items():
        indices, values = zip(*entries)
        stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *values)
        options = {"relax": relax, "iteration": iteration, "mode": mode, "settings": s}
        if kind is LeafFacet:
            options["method"] = leaf_method
        run = solvers[kind]
        batches.append(jax.vmap(lambda data: run(data, **options))(stacked))
        grouped_indices.extend(indices)

    if not batches:
        empty = jnp.zeros((0, 2))
        return NodeResult(NodeFlux(*(empty,) * len(NodeFlux._fields)), empty, empty, empty, empty.astype(bool))
    positions = jnp.asarray(grouped_indices)
    # 按原始位置复原合并后的批次结果。
    def scatter(*parts):
        combined = jnp.concatenate(parts)
        return jnp.empty_like(combined).at[positions].set(combined)

    return jax.tree.map(scatter, *batches)
