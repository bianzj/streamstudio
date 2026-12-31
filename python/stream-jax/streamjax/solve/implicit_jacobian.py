"""Local and scene-coupled logarithmic sensitivities of the FacetEB balances."""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from streamjax.core.settings import resolve
from streamjax.solve.facet_coupling import couple, side_fractions
from streamjax.solve.node_balance import GroundEnv, LeafFacet, ground, leaf_flux
from streamjax.storage.soil import column


PARAMETERS = ("leaf.vcmax", "leaf.ballBerrySlope", "ground.surfaceResistance", "ground.thermalConductivity")
FIELDS = ("latentHeat", "sensibleHeat", "surfaceHeatFlux", "temperature", "netRadiation",
          "sunlitTemperature", "shadedTemperature")


class SoilColumnInputs(NamedTuple):
    """Fixed method-2 history, bottom temperature, material properties and time step.

    Each field may be shared by both sides or supplied per side. Previous
    temperatures have soil layer as the final axis.
    """
    previous: jnp.ndarray
    bottom_temperature: jnp.ndarray
    conductivity: jnp.ndarray
    volumetric_capacity: jnp.ndarray
    dt: jnp.ndarray


class LocalJacobian(NamedTuple):
    """Values [side, field], dY/dln(theta) [parameter, side, field], convergence [state, side]."""
    values: jnp.ndarray
    dlog: jnp.ndarray
    converged: jnp.ndarray


class CoupledJacobian(NamedTuple):
    """Outputs [facet, side, field] and derivatives [parameter, facet, side, field].

    valid is per parameter. In engine mode it checks finite perturbations and
    availability of the soil conductivity response. converged separately reports
    the baseline solve. Exact-mode validity also requires baseline convergence.
    """
    values: jnp.ndarray
    dlog: jnp.ndarray
    valid: jnp.ndarray
    converged: jnp.ndarray


def coupled_implicit_jacobian(graph, batches, sunlit_fraction, sky, *, soil_columns=None,
                              leaf_method=None, mode="exact", initial_temperature=None,
                              initial_radiosity=None, relative_step=None, iterations=None,
                              settings=None) -> CoupledJacobian:
    """Recompute scene longwave for the four G2a parameters at fixed node inputs.

    Method-2 ground batches take a sunlit and shaded SoilColumnInputs pair
    aligned with their facet indices. Every field has a leading batch axis.
    A missing method-2 record makes the conductivity derivative unavailable.
    Exact mode differentiates the joint temperature and radiosity root.
    Engine mode applies the native symmetric relative perturbation and
    replays a fixed number of temperature updates from the baseline state.
    """
    s = resolve("fe", settings, ("fe",), "coupled_implicit_jacobian")
    if mode not in ("engine", "exact"):
        raise ValueError(f"unknown FacetEB sensitivity mode {mode!r}")
    columns = (None,) * len(batches) if soil_columns is None else tuple(soil_columns)
    if len(columns) != len(batches):
        raise ValueError("soil_columns must follow the facet batch order")
    fraction = side_fractions(sunlit_fraction, graph.denominator.size // 2)
    conductivity_valid = jnp.asarray(True)
    for batch, pair in zip(batches, columns):
        if isinstance(batch.sunlit, GroundEnv) and pair is None:
            missing = jnp.any(jnp.asarray(batch.sunlit.soil_method) == 2)
            missing |= jnp.any(jnp.asarray(batch.shaded.soil_method) == 2)
            conductivity_valid &= ~missing

    # 求双状态耦合解并返回按日照份额合成的诊断。
    def solve(records, **kwargs):
        result = couple(graph, records, fraction, sky, leaf_method=leaf_method, mode=mode, settings=s, **kwargs)
        return _records(result.sunlit, result.shaded, fraction), result

    dtype = jnp.result_type(fraction, jnp.asarray(sky), 1.0)
    if mode == "exact":
        # 将物理量作为求导目标，同时保留原值与收敛状态。
        def evaluate(log_scales):
            scaled = _scale_batches(batches, columns, jnp.exp(log_scales), s)
            values, result = solve(scaled, initial_temperature=initial_temperature,
                                   initial_radiosity=initial_radiosity, iterations=iterations)
            return values, (values, result.converged)

        jacobian, (values, converged) = jax.jacfwd(evaluate, has_aux=True)(jnp.zeros((len(PARAMETERS),), dtype=dtype))
        dlog = jnp.moveaxis(jacobian, -1, 0)
        valid = jnp.full((len(PARAMETERS),), converged)
    else:
        values, baseline = solve(batches, initial_temperature=initial_temperature, initial_radiosity=initial_radiosity)
        h = s["control.sensitivity_relative_step"] if relative_step is None else relative_step
        h = jnp.clip(h, s["limit.sensitivity_relative_step_min"], s["limit.sensitivity_relative_step_max"])
        steps = s["control.sensitivity_iterations"] if iterations is None else iterations

        # 构造参数扰动所需的附加输入。
        def perturb(scale):
            extra, _ = solve(_scale_batches(batches, columns, scale, s),
                             initial_temperature=baseline.temperature, initial_radiosity=baseline.radiation.radiosity,
                             iterations=steps, stop_when_converged=False)
            return extra

        displacements = h * jnp.eye(len(PARAMETERS), dtype=dtype)
        upper = jax.vmap(perturb)(1.0 + displacements)
        lower = jax.vmap(perturb)(1.0 - displacements)
        dlog = (upper - lower) / (2.0 * h)
        converged = baseline.converged
        valid = jnp.ones((len(PARAMETERS),), dtype=bool)

    valid &= jnp.all(jnp.isfinite(dlog), axis=(1, 2, 3))
    valid = valid.at[3].set(valid[3] & conductivity_valid)
    return CoupledJacobian(values, jnp.where(valid[:, None, None, None], dlog, jnp.nan), valid, converged)


# 按指定参数对各算例批次施加缩放。
def _scale_batches(batches, columns, scale, s):
    result = []
    for batch, pair in zip(batches, columns):
        lit_column, shade_column = (None, None) if pair is None else pair
        result.append(batch._replace(sunlit=_scale_batch_record(batch.sunlit, lit_column, scale, s),
                                     shaded=_scale_batch_record(batch.shaded, shade_column, scale, s)))
    return tuple(result)


# 按物理类型选取应缩放的输入，其他字段不动。
def _scale_batch_record(case, soil, scale, s):
    if isinstance(case, LeafFacet):
        params = case.params.replace(vcmax25=case.params.vcmax25 * scale[0],
                                     ball_berry_slope=case.params.ball_berry_slope * scale[1])
        return case._replace(params=params)
    if isinstance(case, GroundEnv):
        slope, offset = case.storage_slope, case.storage_offset
        damped_history = case.soil_method == 1
        slope = jnp.where(damped_history, slope * jnp.sqrt(scale[3]), slope)
        offset = jnp.where(damped_history, offset * jnp.sqrt(scale[3]), offset)
        if soil is not None:
            new_slope, new_offset = jax.vmap(lambda record: _column_response(record, scale[3], s))(soil)
            column_history = case.soil_method == 2
            slope = jnp.where(column_history, new_slope, slope)
            offset = jnp.where(column_history, new_offset, offset)
        return case._replace(surface_resistance=case.surface_resistance * scale[2],
                             storage_slope=slope, storage_offset=offset)
    return case


def implicit_jacobian(sunlit, shaded, sunlit_fraction, *, leaf_method=None, soil_method=0, soil_columns=None,
                      variant="fe", settings=None) -> LocalJacobian:
    """Compute the local derivative within a fixed shortwave and longwave field.

    Inputs are the two F2 records of the same leaf or ground facet. A ground
    facet's soil_method is static. Method 1 uses the supplied storage slope and
    offset at the baseline conductivity. Method 2 takes the two frozen
    SoilColumnInputs records and rebuilds their slopes and offsets at each
    conductivity. The surface category determines the two nonzero columns.
    """
    s = resolve(variant, settings, ("fe",), "implicit_jacobian")
    kind = type(sunlit)
    if kind is not type(shaded) or kind not in (LeafFacet, GroundEnv):
        raise TypeError("sunlit and shaded must use the same facet class (LeafFacet or GroundEnv)")
    if kind is GroundEnv:
        if soil_method not in (0, 1, 2):
            raise ValueError("soil_method must be 0, 1 or 2")
        if soil_method == 2 and (soil_columns is None or len(soil_columns) != 2):
            raise ValueError("soil method 2 requires two soil column input records")

    return _implicit_jacobian_fe(sunlit, shaded, sunlit_fraction, leaf_method, soil_method, soil_columns, s)


# 合并灵敏度列并附上原始输出和收敛诊断。
def _implicit_jacobian_fe(sunlit, shaded, sunlit_fraction, leaf_method, soil_method, soil_columns, s):
    is_leaf = isinstance(sunlit, LeafFacet)
    fraction = jnp.asarray(sunlit_fraction)

    # 同步返回待求导量和不参与求导的诊断。
    def evaluate(log_scale):
        multiplier = jnp.exp(log_scale)
        if is_leaf:
            lit = _leaf_fe(sunlit, multiplier, leaf_method, s)
            shade = _leaf_fe(shaded, multiplier, leaf_method, s)
        else:
            lit_column, shade_column = soil_columns if soil_method == 2 else (None, None)
            lit = _ground_fe(sunlit, multiplier, soil_method, lit_column, s)
            shade = _ground_fe(shaded, multiplier, soil_method, shade_column, s)
        values = _records(lit, shade, fraction)
        converged = jnp.stack((lit.converged, shade.converged))
        return values, (values, converged)

    jacobian, (values, converged) = jax.jacfwd(evaluate, has_aux=True)(jnp.zeros((2,), dtype=jnp.result_type(fraction, 1.0)))
    local = jnp.moveaxis(jacobian, -1, 0)
    inactive = jnp.zeros_like(local)
    columns = (local, inactive) if is_leaf else (inactive, local)
    return LocalJacobian(values, jnp.concatenate(columns, axis=0), converged)


# 按固定顺序堆叠混合后的通量等结果。
def _records(lit, shade, fraction):
    # 用受光份额加权两种光照状态。
    def mix(sun_value, shade_value):
        return fraction * sun_value + (1.0 - fraction) * shade_value

    return jnp.stack((
        mix(lit.flux.le, shade.flux.le),
        mix(lit.flux.h, shade.flux.h),
        mix(lit.flux.g, shade.flux.g),
        mix(lit.temperature, shade.temperature),
        mix(lit.flux.rn, shade.flux.rn),
        lit.temperature,
        shade.temperature,
    ), axis=-1)


# 替换叶参数后用精确模式求叶面通量。
def _leaf_fe(facet, multiplier, method, s):
    params = facet.params.replace(vcmax25=facet.params.vcmax25 * multiplier[0],
                                 ball_berry_slope=facet.params.ball_berry_slope * multiplier[1])
    return leaf_flux(facet._replace(params=params), method=method, mode="exact", settings=s)


# 用精确模式求当前地面算例。
def _ground_fe(env, multiplier, method, soil, s):
    env = env._replace(surface_resistance=env.surface_resistance * multiplier[0], soil_method=method)
    if method == 1:
        storage_scale = jnp.sqrt(multiplier[1])
        env = env._replace(storage_slope=env.storage_slope * storage_scale,
                           storage_offset=env.storage_offset * storage_scale)
    elif method == 2:
        slopes, offsets = _column_response(soil, multiplier[1], s)
        env = env._replace(storage_slope=slopes, storage_offset=offsets)
    return ground(env, mode="exact", settings=s)


# 并行计算各侧土柱的线性响应。
def _column_response(soil, multiplier, s):
    previous = jnp.asarray(soil.previous)
    per_side_history = jnp.broadcast_to(previous, (2, previous.shape[-1]))
    args = (soil.bottom_temperature, soil.conductivity * multiplier, soil.volumetric_capacity, soil.dt)
    per_side_properties = tuple(jnp.broadcast_to(x, (2,)) for x in args)

    # 取土柱通量斜率和零表温处的截距。
    def evaluate(history, bottom, conductivity, capacity, dt):
        soil_response = column(history, bottom, conductivity, capacity, dt, settings=s)
        return soil_response.flux_slope(), soil_response.flux(0.0)

    return jax.vmap(evaluate)(per_side_history, *per_side_properties)
