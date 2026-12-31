"""History commit and advance (``storage.history``), JAX.

Entry function: :func:`roll_soil_history` (``storage.history@fe``, soil method 1 only): the engine's rule at the start of a
node: the oldest explicit increment enters the memory modes, the history moves back one place and the previous node's
temperature becomes ``history[0]``. Former ``diffinv.surface.roll_soil_history``. Settings: ``param.soil.history_nodes``
and the memory-mode keys (through :func:`streamjax.storage.soil.memory_modes`). STREAM uses an explicit 7-hour history
and can also advance a finite-volume soil profile when committing a node.
VoxelEB uses the final sample axis. Use :mod:`streamjax.storage.voxel_history`
to prepare and commit a full VoxelEB node.
"""
from __future__ import annotations

import jax.numpy as jnp

from streamjax.core.settings import resolve
from streamjax.storage.soil import MemoryModes, StreamHistory, _column_st, _memory_modes_fe, _memory_modes_ve


def roll_soil_history(history, memory, new_temperature, dt, modes: MemoryModes | None = None, *, variant="fe", settings=None, column_material=None):
    """Insert one surface temperature (K), with dt in seconds. FacetEB accepts
    a single newest-first temperature vector. VoxelEB appends the sample or
    mode axis to each temperature's batch shape. STREAM accepts a StreamHistory
    and returns its updated record with None for the separate memory array.
    """
    s = resolve(variant, settings, ("fe", "ve", "st"), "roll_soil_history")
    if variant == "st":
        return _roll_soil_history_st(history, new_temperature, dt, column_material, s), None
    if variant == "ve":
        history, new_temperature = jnp.asarray(history), jnp.asarray(new_temperature)
        if memory is not None:
            modes = _memory_modes_ve(dt, history.shape[-1], s) if modes is None else modes
            leaving = history[..., -2] - history[..., -1]
            memory = modes.decay * memory + leaving[..., None]
        shape = jnp.broadcast_shapes(new_temperature.shape, history.shape[:-1])
        newest = jnp.broadcast_to(new_temperature, shape)[..., None]
        retained = jnp.broadcast_to(history[..., :-1], shape + (history.shape[-1] - 1,))
        return jnp.concatenate((newest, retained), axis=-1), memory
    return _roll_soil_history_fe(history, memory, new_temperature, dt, modes, s)


# 将最新表温插入队首并返回更新的长时记忆。
def _roll_soil_history_fe(history, memory, new_temperature, dt, modes, s):
    n = s["param.soil.history_nodes"]
    leaving = history[n - 2] - history[n - 1]
    if memory is not None:
        modes = modes if modes is not None else _memory_modes_fe(dt, None, s)
        memory = modes.decay * memory + leaving
    return jnp.concatenate([jnp.reshape(new_temperature, (1,)), history[:-1]]), memory


def stream_history(capacity, temperatures=(), intervals=(), *, profile=()):
    """Allocate a fixed-size STREAM thermal state. The newest sample comes first.

    Supply enough slots to retain all unexpired samples. The update sets overflow
    if an active sample cannot be retained. Set profile to a full initialized soil
    profile before scanning a sequence with the depth method.
    """
    dtype = jnp.result_type(float)
    t, dt = jnp.asarray(temperatures, dtype=dtype), jnp.asarray(intervals, dtype=dtype)
    nt, ni = t.shape[-1], dt.shape[-1]
    if capacity < max(nt, ni, 1):
        raise ValueError("history capacity must contain the input samples and be at least one")
    profile = jnp.asarray(profile, dtype=dtype)
    shape = jnp.broadcast_shapes(t.shape[:-1], dt.shape[:-1], profile.shape[:-1])
    t = jnp.broadcast_to(t, shape + (nt,))
    dt = jnp.broadcast_to(dt, shape + (ni,))
    t = jnp.pad(t, [(0, 0)] * (t.ndim - 1) + [(0, capacity - nt)])
    dt = jnp.pad(dt, [(0, 0)] * (dt.ndim - 1) + [(0, capacity - ni)])
    return StreamHistory(t, dt, jnp.full(t.shape[:-1], nt), jnp.full(dt.shape[:-1], ni),
                         jnp.broadcast_to(profile, shape + (profile.shape[-1],)), jnp.zeros(shape, dtype=bool))


# 同步滚动像元温度与时间间隔，并限制有效记录数。
def _roll_soil_history_st(history, temperature, dt, column_material, s):
    t = history.temperatures
    capacity = t.shape[-1]
    dt = jnp.maximum(dt, s["limit.soil_timestep_min"])
    temperature, dt, _ = jnp.broadcast_arrays(temperature, dt, history.temperature_count)
    t = jnp.broadcast_to(t, temperature.shape + (capacity,))
    intervals = jnp.broadcast_to(history.intervals, dt.shape + (capacity,))
    intervals = jnp.concatenate((dt[..., None], intervals), axis=-1)
    elapsed = jnp.cumsum(intervals, axis=-1)
    previous_elapsed = jnp.concatenate((jnp.zeros_like(elapsed[..., :1]), elapsed[..., :-1]), axis=-1)
    present = jnp.arange(capacity + 1) <= history.interval_count[..., None]
    retained = jnp.sum(present & (previous_elapsed < s["param.soil.history_seconds"]), axis=-1)
    nt = jnp.minimum(retained + 1, history.temperature_count + 1)
    ni = jnp.minimum(retained, history.interval_count + 1)
    overflow = history.overflow | (nt > capacity) | (ni > capacity)
    temperatures = jnp.concatenate((jnp.asarray(temperature)[..., None], t[..., :-1]), axis=-1)
    profile = history.profile
    if column_material is not None:
        profile = _column_st(profile, *column_material, dt, s).profile(temperature)
    return StreamHistory(temperatures, intervals[..., :capacity], jnp.minimum(nt, capacity),
                         jnp.minimum(ni, capacity), profile, overflow)

