"""FacetEB host temperature relaxation and STREAM adaptive stability relaxation."""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from streamjax.core.settings import resolve


def relaxation(value=None, *, iteration=0, is_leaf=False, variant="fe", settings=None,
               target=None, previous_error=0.0, coefficient=None):
    """Select temperature damping, or take a STREAM 1/L relaxation step.

    Iteration is zero-based and may be traced. FacetEB accepts a leaf mask.
    VoxelEB selects the leaf or other schedule with a static boolean.
    """
    s = resolve(variant, settings, ("fe", "ve", "st"), "relaxation")
    if variant == "ve":
        return _relaxation_ve(value, iteration, is_leaf, s)
    if variant == "st":
        if value is None or target is None:
            raise TypeError("STREAM relaxation requires the current and target inverse Obukhov length")
        return _relaxation_st(value, target, previous_error, coefficient, s)
    return _relaxation_fe(value, iteration, is_leaf, s)


def _schedule_value(schedule, iteration):
    """Index a static schedule with the traced, zero-based solver iteration."""
    damping = schedule[-1][1]
    for upper, coefficient in reversed(schedule[:-1]):
        damping = jnp.where(iteration < upper, coefficient, damping)
    return damping


# 按叶片与非叶片的独立日程选择体元阻尼。
def _relaxation_ve(value, iteration, is_leaf, s):
    if value is not None:
        return jnp.clip(value, 0.0, 1.0)
    return _schedule_value(s["control.damping_leaf" if is_leaf else "control.damping_other"], iteration)


def voxel_stomatal_relaxation(resistance, previous, iteration, *, settings=None):
    """Damp valid Collatz resistance across passes of the same node."""
    s = resolve("ve", settings, ("ve",), "voxel_stomatal_relaxation")
    active = ((iteration > 0) & jnp.isfinite(previous) & (previous > 0.0) & (previous <= s["param.leaf.rs_max"])
              & jnp.isfinite(resistance) & (resistance > 0.0))
    product = jnp.where(active, previous, 1.0) * jnp.where(active, resistance, 1.0)
    return jnp.where(active, jnp.sqrt(product), resistance)


# 把面元温度松弛系数限制在配置区间。
def _relaxation_fe(value, iteration, is_leaf, s):
    if value is None:
        value = jnp.where(is_leaf, _schedule_value(s["control.damping_leaf"], iteration),
                          _schedule_value(s["control.damping_other"], iteration))
    return jnp.clip(value, s["limit.temperature_relaxation_min"], s["limit.temperature_relaxation_max"])


# 记录像元逆长度、松弛系数和用于后续更新的误差。
class StreamRelaxation(NamedTuple):
    inverse_l: jnp.ndarray
    coefficient: jnp.ndarray
    error: jnp.ndarray


# 用本次误差调整逆长度并限制稳定度范围。
def _relaxation_st(inverse_l, target, previous_error, coefficient, s):
    upper = s["control.stability_relaxation"]
    lower = s["control.stability_relaxation_min"]
    shrink = s["control.stability_relaxation_shrink"]
    grow = s["control.stability_relaxation_grow"]
    coefficient = upper if coefficient is None else coefficient
    error = target - inverse_l
    reduced = jnp.maximum(lower, coefficient * shrink)
    increased = jnp.minimum(upper, coefficient * grow)
    coefficient = jnp.where(previous_error * error < 0.0, reduced, increased)
    bound = s["limit.inverse_obukhov_max"]
    return StreamRelaxation(jnp.clip(inverse_l + coefficient * error, -bound, bound), coefficient, error)


def relaxed_leaf_step(delta_temperature, relaxation, *, variant="fe", settings=None):
    """Apply the FacetEB leaf step limit before damping, preserving the phase-0 F[9] convention."""
    s = resolve(variant, settings, ("fe",), "relaxed_leaf_step")
    return _relaxed_leaf_step_fe(delta_temperature, relaxation, s)


# 先限制叶温变化幅度再施加松弛系数。
def _relaxed_leaf_step_fe(delta_temperature, relaxation, s):
    limit = s["limit.newton_step_max"]
    return relaxation * jnp.clip(delta_temperature, -limit, limit)
