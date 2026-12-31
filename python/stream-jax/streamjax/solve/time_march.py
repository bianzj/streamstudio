"""Select STREAM spin-up nodes, initialize the soil, and march to overpass."""
from math import ceil, floor, isfinite
from typing import NamedTuple

from jax import lax
import jax.numpy as jnp

from streamjax.core.settings import resolve
from streamjax.solve.stream_node_balance import StreamForcing, StreamNode, StreamShortwave, StreamState, node_balance
from streamjax.storage.history import stream_history
from streamjax.storage.soil import initialize_column


# 保存预热到过境的节点时刻、步长与气象覆盖要求。
class SpinupSchedule(NamedTuple):
    times: tuple[float, ...]
    intervals: tuple[float, ...]
    forcing_hours: tuple[int, int]
    initial_air_hours: tuple[int, ...]
    requested_nodes: int


def spinup_schedule(overpass, first_available_hour, last_available_hour, *, requested_nodes=None,
                    lead_hours=0, covers_hours=None, allow_year_edge=False, settings=None):
    """Select a static UTC schedule and the inclusive source hours needed for it.

    ``overpass`` is Unix seconds and source-hour indices are Unix hours.
    A metadata reader can supply ``covers_hours(first, last)`` for interrupted
    coverage or sources whose coverage is tighter than their outer bounds.
    ``allow_year_edge`` describes a matching full-year forcing pack.
    """
    s = resolve("st", settings, ("st",), "spinup_schedule")
    requested = s["control.spinup_nodes"] if requested_nodes is None else float(requested_nodes)
    if not isfinite(overpass):
        raise ValueError("Overpass must be finite UTC Unix seconds")
    if not isfinite(requested) or not 0 <= requested <= s["control.spinup_nodes_max"]:
        raise ValueError("Requested spin-up nodes are outside the STREAM configuration range")
    if first_available_hour > last_available_hour or lead_hours < 0:
        raise ValueError("Invalid STREAM forcing-hour coverage")
    requested = ceil(requested - s["control.spinup_rounding_tolerance"])

    overpass_hour = floor(overpass / 3600.0)
    last_hour = ceil(overpass / 3600.0) + 1
    replace_seconds = s["control.spinup_overpass_replace_seconds"]
    last_node_hour = ceil((overpass - replace_seconds) / 3600.0) - 1
    start = min(last_node_hour - requested + 1, overpass_hour) if requested else overpass_hour

    # 检查前置气象时段和末时刻是否都在可用范围内。
    def available(first):
        if covers_hours is not None:
            return covers_hours(first - lead_hours, last_hour)
        return first_available_hour <= first - lead_hours and last_hour <= last_available_hour

    while start < overpass_hour and not available(start):
        start += 1
    count = max(last_node_hour - start + 1, 0) if requested else 0
    if not allow_year_edge and ((requested and count == 0) or not available(start)):
        raise ValueError("Forcing data do not cover the STREAM spin-up and overpass")

    times = tuple(hour * 3600.0 for hour in range(start, start + count)) + (float(overpass),)
    intervals = (s["control.first_node_dt"],) + tuple(b - a for a, b in zip(times, times[1:]))
    # Native PixelEB searches the loaded forcing window, even when the pack extends farther.
    initial_last = min(start + s["control.initial_temperature_window_hours"] - 1, last_hour)
    initial_hours = tuple(range(start, initial_last + 1))
    return SpinupSchedule(times, intervals, (start - lead_hours, last_hour), initial_hours, requested)


def spinup_state(start_temperature, hourly_temperatures=(), *, history_capacity, temperature_cap=0.0,
                 settings=None) -> StreamState:
    """Initialize temperatures and soil from 2 m air temperature.

    ``hourly_temperatures`` corresponds to ``SpinupSchedule.initial_air_hours``.
    The leading axes may represent independent pixels. The fallback order is the
    first plausible later hour, then the mean of finite first-day values.
    """
    s = resolve("st", settings, ("st",), "spinup_state")
    start = jnp.asarray(start_temperature, dtype=jnp.result_type(float))
    hourly = jnp.asarray(hourly_temperatures, dtype=start.dtype)
    cap = jnp.asarray(temperature_cap, dtype=start.dtype)
    minimum = s["limit.initial_air_temperature_min"]
    maximum = s["limit.initial_air_temperature_max"]
    initial = start
    if hourly.ndim == 0:
        raise ValueError("Hourly air temperatures require a trailing hour axis")
    if hourly.shape[-1]:
        finite = jnp.isfinite(hourly)
        present = finite.sum(axis=-1)
        mean = jnp.where(present > 0, jnp.where(finite, hourly, 0.0).sum(axis=-1) / jnp.maximum(1, present), start)
        indices = jnp.arange(hourly.shape[-1])
        later = (indices > 0) & finite & (hourly > minimum) & (hourly < maximum)
        first = jnp.argmin(jnp.where(later, indices, hourly.shape[-1]), axis=-1)
        later_value = jnp.take_along_axis(hourly, first[..., None], axis=-1)[..., 0]
        fallback = jnp.where(later.any(axis=-1), later_value, mean)
        initial = jnp.where(jnp.isfinite(start) & (start > minimum) & (start < maximum), start, fallback)
    initial = jnp.where((cap > 0) & (initial > cap), cap, initial)
    profile = initialize_column(initial, initial, initial, settings=s) if s["method.soilHeatMethod"] == "depth" else ()
    history = stream_history(history_capacity, initial[..., None], profile=profile)
    temperature = jnp.broadcast_to(initial[..., None], initial.shape + (4,))
    zeros = jnp.zeros_like(initial)
    return StreamState(temperature, zeros, zeros, history, history)


def scheduled_time_march(schedule, surface, forcing, shortwave, *, hourly_temperatures=(),
                         initial_air_temperature=None, mode="engine", frozen=False, settings=None):
    """Automatically initialize and advance a prepared, per-pixel STREAM forcing sequence."""
    s = resolve("st", settings, ("st",), "scheduled_time_march")
    count = len(schedule.times)
    temperatures = jnp.asarray(forcing.temperature)
    if count == 0 or temperatures.shape != (count,):
        raise ValueError("Forcing temperature and scheduled nodes must have the same single time axis")
    start_temperature = temperatures[0] if initial_air_temperature is None else initial_air_temperature
    initial = spinup_state(start_temperature, hourly_temperatures, history_capacity=count + 1,
                           temperature_cap=surface.temperature_cap, settings=s)
    forcing = forcing._replace(dt=jnp.asarray(schedule.intervals))
    return time_march(initial, surface, forcing, shortwave, bracket_overpass=s["control.bracket_fallback"],
                      mode=mode, frozen=frozen, settings=s)


def time_march(initial: StreamState, surface, forcing: StreamForcing, shortwave: StreamShortwave, *,
               bracket_overpass=True, mode="engine", frozen=False, variant="st", settings=None) -> tuple[StreamState, StreamNode]:
    """Return final state and per-node results for one pixel.

    Every forcing and shortwave leaf starts with the time-node axis. The caller
    supplies the warm-up state and intervals, including the final overpass node.
    The depth method takes preinitialized soil-column profiles in the starting state.
    Independent pixels can batch this function with ``jax.vmap``.
    """
    s = resolve(variant, settings, ("st",), "time_march")
    node_temperatures = jnp.asarray(forcing.temperature)
    if node_temperatures.ndim != 1 or node_temperatures.shape[0] == 0:
        raise ValueError("STREAM forcing requires a nonempty leading node axis for one pixel")
    count = node_temperatures.shape[0]

    # 向下一时刻传递状态，同时保留本步完整结果。
    def step(state, inputs):
        node, node_forcing, node_shortwave = inputs
        fallback = bracket_overpass & (node == count - 1)
        result = node_balance(state, surface, node_forcing, node_shortwave, bracket_fallback=fallback,
                              mode=mode, frozen=frozen, settings=s)
        return result.state, result

    return lax.scan(step, initial, (jnp.arange(count), forcing, shortwave))
