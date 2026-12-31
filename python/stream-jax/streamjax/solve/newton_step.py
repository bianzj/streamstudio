"""One temperature update using the FacetEB, VoxelEB or STREAM energy budget."""
from __future__ import annotations

import jax.numpy as jnp

from streamjax.core.settings import check_variant, resolve
from streamjax.solve.relaxation import relaxation as scheduled_relaxation
from streamjax.solve.temperature_cap import limit_temperature


def residual(rn, h, le, g, pv=0.0, source=0.0, *, is_object=False, is_leaf=False, variant="fe"):
    """Net energy imbalance (W m-2) for the current side or object.

    FacetEB subtracts PV output and adds the prescribed source for non-leaf
    objects. VoxelEB doubles a leaf's per-face turbulent fluxes and adds the
    supplied source. STREAM uses its four component budgets directly.
    """
    check_variant(variant, ("fe", "ve", "st"), "residual")
    if variant == "st":
        return rn - le - h - g
    if variant == "ve":
        faces = jnp.where(is_leaf, 2.0, 1.0)
        return rn - faces * (h + le) - g + source
    return _residual_fe(rn, h, le, g, pv, source, is_object, is_leaf)


# 从净辐射扣除热通量与适用的光伏输出，再加入显式热源。
def _residual_fe(rn, h, le, g, pv, source, is_object, is_leaf):
    has_source = jnp.logical_and(is_object, jnp.logical_not(is_leaf))
    return rn - h - le - g - jnp.where(is_object, pv, 0.0) + jnp.where(has_source, source, 0.0)


def response(radiative_slope, sensible_slope, latent_slope, storage_slope, pv_slope=0.0, *, is_object=False,
             variant="fe"):
    """Sum the Newton slopes (W m⁻² K⁻¹), including PV for FacetEB objects."""
    check_variant(variant, ("fe", "ve", "st"), "response")
    if variant in ("ve", "st"):
        return sensible_slope + latent_slope + radiative_slope + storage_slope
    return _response_fe(radiative_slope, sensible_slope, latent_slope, storage_slope, pv_slope, is_object)


# 汇总各能量项的响应，物体另计光伏功率斜率。
def _response_fe(radiative_slope, sensible_slope, latent_slope, storage_slope, pv_slope, is_object):
    return radiative_slope + sensible_slope + latent_slope + storage_slope + jnp.where(is_object, pv_slope, 0.0)


def newton_step(temperature, residual, response, relaxation=None, *, is_leaf=False, leaf_step=0.0, variant="fe",
                settings=None, robust=None, temperature_cap=0.0, iteration=0):
    """Return the updated temperature in K.

    FacetEB bounds the undamped candidate before relaxation and uses its
    iteration schedule when relaxation is omitted. A FacetEB leaf_step is
    already damped and is added directly. VoxelEB and STREAM apply damping
    before limiting the increment. STREAM keeps the old temperature when
    the denominator fails its validity threshold.
    """
    s = resolve(variant, settings, ("fe", "ve", "st"), "newton_step")
    if variant == "ve":
        damping = scheduled_relaxation(relaxation, iteration=iteration, is_leaf=is_leaf, variant="ve", settings=s)
        return _newton_step_ve(temperature, residual, response, damping, s)
    if variant == "st":
        if relaxation is None:
            robust = s["method.temperature_method"] == "robust" if robust is None else robust
            relaxation = jnp.where(robust, s.schedule("control.damping_other", 0), 1.0)
        return _newton_step_st(temperature, residual, response, relaxation, temperature_cap, s)
    if relaxation is None:
        relaxation = scheduled_relaxation(iteration=iteration, is_leaf=is_leaf, variant="fe", settings=s)
    return _newton_step_fe(temperature, residual, response, relaxation, is_leaf, leaf_step, s)


# 先叠加体元温度步长，再按物理范围裁剪。
def _newton_step_ve(temperature, residual, response, damping, s):
    # VoxelEB caps the increment before checking whether the candidate is
    # finite. An infinite residual can therefore take a bounded step.
    valid_response = ~(jnp.isnan(response) | jnp.isposinf(response))
    minimum = s["limit.newton_denominator_min"]
    denominator = jnp.maximum(minimum, jnp.where(valid_response, response, minimum))
    damping = jnp.where(jnp.isfinite(damping), damping, 0.0)
    usable_residual = valid_response & jnp.isfinite(residual)
    step_max = s["limit.newton_step_max"]
    step = jnp.clip(damping * jnp.where(usable_residual, residual, 0.0) / denominator, -step_max, step_max)
    saturated = valid_response & jnp.isinf(residual) & (damping > 0.0)
    step = jnp.where(saturated, jnp.where(residual > 0.0, step_max, -step_max), step)
    return jnp.clip(temperature + step, s["limit.temperature_min"], s["limit.temperature_max"])


# 区分叶温专用步长与其他面元的松弛增量。
def _newton_step_fe(temperature, residual, response, relaxation, is_leaf, leaf_step, s):
    step_max = s["limit.newton_step_max"]
    step = jnp.clip(residual / jnp.maximum(s["limit.newton_denominator_min"], response), -step_max, step_max)
    candidate = jnp.clip(temperature + step, s["limit.temperature_min"], s["limit.temperature_max"])
    return temperature + jnp.where(is_leaf, leaf_step, relaxation * (candidate - temperature))


# 仅在更新有效且增量有限时接受像元候选温度。
def _newton_step_st(temperature, residual, response, damping, cap, s):
    valid = jnp.isfinite(residual) & jnp.isfinite(response) & (response > s["limit.newton_denominator_min"])
    safe_response = jnp.where(valid, response, 1.0)
    increment = damping * jnp.where(valid, residual, 0.0) / safe_response
    limit = s["limit.newton_step_max"]
    candidate = temperature + jnp.clip(increment, -limit, limit)
    candidate = jnp.clip(candidate, s["limit.temperature_min"], s["limit.temperature_max"])
    candidate = limit_temperature(candidate, cap)
    return jnp.where(valid & jnp.isfinite(increment), candidate, temperature)

