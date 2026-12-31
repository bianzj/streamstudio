"""FacetEB sun/shade thermal state preparation and commit."""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from streamjax.core.settings import resolve
from streamjax.storage import soil as soil_physics
from streamjax.storage import sunlit_transfer as light
from streamjax.storage import wall as wall_physics


# 保存双状态温度、受光比例以及土柱、墙体和热记忆历史。
class FacetHistory(NamedTuple):
    temperature: jnp.ndarray
    sunlit_fraction: jnp.ndarray
    surface_history: jnp.ndarray | None
    memory: jnp.ndarray | None
    soil_profile: jnp.ndarray | None
    soil_bottom: jnp.ndarray | None
    wall_profile: jnp.ndarray | None


class FacetStorage(NamedTuple):
    """Surface flux G = slope*T + offset, and optional affine interior temperatures."""

    slope: jnp.ndarray
    offset: jnp.ndarray
    layer_offset: jnp.ndarray | None
    layer_slope: jnp.ndarray | None

    # 以温度的仿射关系计算储热通量。
    def flux(self, temperature):
        return self.slope * temperature + self.offset

    # 将表温代入各层响应，重建温度剖面。
    def profile(self, temperature):
        if self.layer_offset is None or self.layer_slope is None:
            raise TypeError("an affine column response is required to commit a profile")
        return self.layer_offset + self.layer_slope * jnp.asarray(temperature)[..., None]


def initialize_history(temperature, sunlit_fraction, *, soil_method=0, wall_slab=None, use_memory=None,
                       bottom_temperature=None, variant="fe", settings=None) -> FacetHistory:
    """Initialize one object's or upward ground face's two thermal states.

    Temperature has final axis (sunlit, shaded); history and layer profiles
    append a trailing sample axis. Groups have a static soil method and wall
    layer layout. A wall uses the supplied slab's steady initial profile.
    ``bottom_temperature`` (K) is the method-2 bottom of soilBottomBoundary = fixedTemperature (2026-12-09 方法选项
    决定 #7); None keeps the initial sunlit temperature (only used by the fixed boundary).
    """
    s = resolve(variant, settings, ("fe",), "initialize_history")
    if soil_method not in (0, 1, 2):
        raise ValueError("FacetEB soil_method must be 0, 1, or 2")
    temperature = jnp.asarray(temperature, dtype=jnp.result_type(float))
    if temperature.ndim < 1 or temperature.shape[-1] != 2:
        raise ValueError("FacetEB temperature must end with the two sunlit/shaded states")
    part = jnp.broadcast_to(jnp.asarray(sunlit_fraction), temperature.shape[:-1])
    history = memory = profile = bottom = slab_profile = None
    if soil_method == 1:
        n = s["param.soil.history_nodes"]
        history = jnp.broadcast_to(temperature[..., None], temperature.shape + (n,))
        keep_memory = s["method.soil_full_history"] if use_memory is None else use_memory
        if keep_memory:
            memory = jnp.zeros(temperature.shape + (s["param.soil.memory_modes"],), dtype=temperature.dtype)
    elif soil_method == 2:
        n = len(soil_physics.column_edges()) - 1   # 2026-12-08 公式统一（规范 §1.17）：统一土柱 17 层
        profile = jnp.broadcast_to(temperature[..., None], temperature.shape + (n,))
        bottom = temperature[..., 0]
        if bottom_temperature is not None:
            bottom = jnp.broadcast_to(jnp.asarray(bottom_temperature, dtype=temperature.dtype), bottom.shape)
    if wall_slab is not None:
        slab_profile = jax.vmap(wall_slab.steady_profile)(temperature.reshape(-1)).reshape(
            temperature.shape + (wall_slab.cells,))
    return FacetHistory(temperature, part, history, memory, profile, bottom, slab_profile)


# 解析面元历史所使用的储热模式。
def _mode(mode, s):
    mode = s["method.thermal_history"] if mode is None else mode
    if mode not in ("remap", "legacy", "mixed"):
        raise ValueError("FacetEB history mode must be 'remap', 'legacy', or 'mixed'")
    return mode


# 根据掩码决定是否转移向阳和阴影历史。
def _move(values, old_fraction, transfer, mode, first, *, layers=False):
    if values is None or mode == "legacy":
        return values
    axis = -2 if layers else -1
    mask = jnp.asarray(first, dtype=bool)[..., None]
    if layers:
        old_fraction = old_fraction[..., None]
        transfer = light.SunlitTransfer(*(value[..., None] for value in transfer))
        mask = mask[..., None]
    sunlit = jnp.take(values, 0, axis=axis)
    shaded = jnp.take(values, 1, axis=axis)
    pair = (light.sunlit_mean(old_fraction, sunlit, shaded) if mode == "mixed"
            else light.apply(transfer, sunlit, shaded))
    return jnp.where(mask, values, jnp.stack(pair, axis=axis))


def remap_temperature(temperature, old_fraction, new_fraction, *, mode=None, first_node=False, variant="fe",
                      settings=None):
    """Remap an entire scene's surface-temperature pairs between illumination states."""
    s = resolve(variant, settings, ("fe",), "remap_temperature")
    old = jnp.asarray(old_fraction)
    transfer = light.sunlit_transfer(old, new_fraction)
    return _move(jnp.asarray(temperature), jnp.clip(old, 0.0, 1.0), transfer, _mode(mode, s), first_node)


# 将热记忆模式的权重与衰减系数还原到目标形状。
def _memory_modes(dt, shape, s):
    # Native steps share one timestep within a scene. Mapping a broadcast
    # timestep also supports a batch of scenes without mixing their time axes.
    width = s["param.soil.memory_modes"]
    steps = jnp.broadcast_to(dt, shape).reshape(-1)
    modes = jax.vmap(lambda step: soil_physics.memory_modes(step, settings=s))(steps)
    target = shape + (1, width)
    return soil_physics.MemoryModes(modes.weight.reshape(target), modes.decay.reshape(target))


def prepare_history(state, sunlit_fraction, dt, *, mode=None, first_node=False, variant="fe",
                    settings=None) -> FacetHistory:
    """Prepare the preceding temperatures, histories, and profiles for this node's fluxes.

    Remapping occurs before rolling the method-1 records. The first node skips
    remapping and starts its explicit history uniformly at the seed temperature.
    The method-2 bottom boundary remains the initial sunlit temperature.
    """
    s = resolve(variant, settings, ("fe",), "prepare_history")
    mode = _mode(mode, s)
    old = state.sunlit_fraction
    new = jnp.broadcast_to(jnp.asarray(sunlit_fraction), old.shape)
    transfer = light.sunlit_transfer(old, new)
    old = jnp.clip(old, 0.0, 1.0)
    temperature = _move(state.temperature, old, transfer, mode, first_node)
    history = _move(state.surface_history, old, transfer, mode, first_node, layers=True)
    memory = _move(state.memory, old, transfer, mode, first_node, layers=True)
    soil = _move(state.soil_profile, old, transfer, mode, first_node, layers=True)
    wall = _move(state.wall_profile, old, transfer, mode, first_node, layers=True)
    if history is not None:
        first = jnp.asarray(first_node, dtype=bool)[..., None, None]
        if memory is not None:
            leaving = history[..., -2] - history[..., -1]
            decay = _memory_modes(dt, temperature.shape[:-1], s).decay
            memory = jnp.where(first, 0.0, decay * memory + leaving[..., None])
        rolled = jnp.concatenate((temperature[..., None], history[..., :-1]), axis=-1)
        history = jnp.where(first, jnp.broadcast_to(temperature[..., None], history.shape), rolled)
    return FacetHistory(temperature, jnp.clip(new, 0.0, 1.0), history, memory, soil, state.soil_bottom, wall)


# 把共享物性沿末轴复制到两种状态。
def _paired(values, shape):
    return jnp.broadcast_to(jnp.broadcast_to(values, shape[:-1])[..., None], shape)


# 将土柱通量及逐层温度响应恢复为面元布局。
def _column_storage(response, shape):
    profile_shape = shape + (response.offset.shape[-1],)
    slope = response.conductance * (1.0 - response.slope[..., 0])
    offset = -response.conductance * response.offset[..., 0]
    return FacetStorage(slope.reshape(shape), offset.reshape(shape), response.offset.reshape(profile_shape),
                        response.slope.reshape(profile_shape))


def soil_storage(prepared, conductivity=None, volumetric_capacity=None, dt=None, *, variant="fe",
                 settings=None) -> FacetStorage:
    """Affine soil flux terms for method 1 or 2, in W m^-2 of the upward face.

    Method 0 has no affine input; the normal node balance applies G=f*Rn.
    Conductivity, volumetric heat capacity and dt broadcast over thermal surfaces.
    """
    s = resolve(variant, settings, ("fe",), "soil_storage")
    shape = prepared.temperature.shape
    history, profile = prepared.surface_history, prepared.soil_profile
    if history is None and profile is None:
        zero = jnp.zeros_like(prepared.temperature)
        return FacetStorage(zero, zero, None, None)
    if conductivity is None or volumetric_capacity is None or dt is None:
        raise TypeError("FacetEB soil methods 1 and 2 require conductivity, volumetric_capacity, and dt")
    if profile is not None:
        inputs = tuple(_paired(value, shape).reshape(-1) for value in
                       (prepared.soil_bottom, conductivity, volumetric_capacity, dt))
        responses = jax.vmap(lambda p, low, k, cv, step: soil_physics.column(p, low, k, cv, step, settings=s))(
            profile.reshape(-1, profile.shape[-1]), *inputs)
        return _column_storage(responses, shape)

    slope = soil_physics.storage_coefficient(volumetric_capacity, 1.0, conductivity, dt, settings=s)
    slope = _paired(slope, shape)
    weights = soil_physics._step_weights(history.shape[-1])
    prior = jnp.sum((history[..., :-1] - history[..., 1:]) * weights, axis=-1)
    if prepared.memory is not None:
        modes = _memory_modes(dt, shape[:-1], s)
        prior = prior + jnp.sum(modes.weight * prepared.memory, axis=-1)
    return FacetStorage(slope, slope * (prior - history[..., 0]), None, None)


def wall_storage(prepared, slab, dt, inner_source=0.0, *, variant="fe", settings=None) -> FacetStorage:
    """Eliminate prepared wall layers for both states with the current indoor boundary."""
    s = resolve(variant, settings, ("fe",), "wall_storage")
    shape = prepared.temperature.shape
    profile = prepared.wall_profile
    if profile is None:
        raise TypeError("wall_storage requires an initialized FacetEB wall profile")
    dt, source = (_paired(value, shape).reshape(-1) for value in (dt, inner_source))
    responses = jax.vmap(lambda p, duration, heat: wall_physics.wall(p, slab, duration, heat, settings=s))(
        profile.reshape(-1, profile.shape[-1]), dt, source)
    return _column_storage(responses, shape)


def commit_history(prepared, solved_temperature, *, soil=None, wall=None) -> FacetHistory:
    """Store the accepted temperature and evaluate each prepared affine profile.

    Method-1 samples have already shifted in prepare_history. The accepted
    temperature enters sample zero when preparing the following node.
    """
    t = jnp.asarray(solved_temperature)
    if t.shape != prepared.temperature.shape:
        raise ValueError("solved_temperature must match the prepared two-state shape")
    if prepared.soil_profile is not None and soil is None:
        raise TypeError("committing method-2 soil requires this node's soil_storage response")
    if prepared.wall_profile is not None and wall is None:
        raise TypeError("committing wall history requires this node's wall_storage response")
    soil_profile = soil.profile(t) if prepared.soil_profile is not None else None
    wall_profile = wall.profile(t) if prepared.wall_profile is not None else None
    return prepared._replace(temperature=t, soil_profile=soil_profile, wall_profile=wall_profile)

