"""Three-node, five-state STREAM homogeneous canopy exchange geometry."""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from streamjax.core.settings import resolve
from streamjax.geometry.leaf_angle import _beam_zenith_rad
from streamjax.optics.prospect import e1


class HomCanopy(NamedTuple):
    """Three physical nodes in soil, lower leaf, upper leaf order.

    factors[..., i, j] is the fraction leaving node i that reaches node j.
    arrive[..., k, c] maps five outgoing states (soil up, lower up, upper up,
    lower down, upper down) to six node arrival channels (below, above)."""
    capacity: jnp.ndarray
    factors: jnp.ndarray
    escape: jnp.ndarray
    arrive: jnp.ndarray
    radiance: jnp.ndarray


@jax.custom_jvp
def exponential_integral3(x):
    """E3 at nonnegative optical depth, with the analytic E1 recurrence."""
    x = jnp.asarray(x)
    positive = x > 0
    safe_x = jnp.where(positive, x, 1.0)
    value = 0.5 * (jnp.exp(-safe_x) * (1 - safe_x) + safe_x**2 * e1(safe_x))
    return jnp.where(positive, value, 0.5)


# 给三阶指数积分附加解析方向导数。
@exponential_integral3.defjvp
def _exponential_integral3_jvp(primals, tangents):
    (x,), (dx,) = primals, tangents
    x = jnp.asarray(x)
    safe_x = jnp.where(x > 0, x, 1.0)
    e2 = jnp.exp(-safe_x) - safe_x * e1(safe_x)
    # The native tangent at the nonnegative domain boundary is the right derivative.
    derivative = jnp.where(x > 0, -e2, jnp.where(x == 0, -1.0, 0.0))
    return exponential_integral3(x), derivative * dx


# 分开返回冠层截获量和损失项。
def _interception_terms(x):
    # X = 1 - 2 E3, arranged to retain precision in optically thin layers.
    safe_x = jnp.where(x > 0, x, 1.0)
    exp_difference = jnp.expm1(-x)
    quadratic = x**2 * e1(safe_x)
    interception = -exp_difference + x * jnp.exp(-x) - quadratic
    # Self and adjacent-layer exchanges cancel the linear 2*x term of X.
    loss = (x + exp_difference) - x * exp_difference + quadratic
    return interception, loss


def exchange(lai, *, variant="st", settings=None):
    """Return hom3 node arrays, with optional batch dimensions before the node axes."""
    s = resolve(variant, settings, ("st",), "exchange")
    return _exchange_st(lai, s)


# 组合均匀冠层各节点的交换因子与逃逸、到达系数。
def _exchange_st(lai, s):
    projection = s["param.class_defaults.leaf_projection"]
    tau = projection * jnp.maximum(lai, 0.0) / 2
    zero, one = jnp.zeros_like(tau), jnp.ones_like(tau)

    # 沿末轴排列节点值，保留前面的批维。
    def stack(*values):
        return jnp.stack(values, axis=-1)

    leaf_capacity = 4 * tau
    capacity = stack(one, leaf_capacity, leaf_capacity)
    near_soil, loss = _interception_terms(tau)
    double_depth, double_loss = _interception_terms(2 * tau)
    far_soil = double_depth - near_soil
    self_exchange = 2 * loss
    adjacent = double_loss - 2 * loss

    exchange_power = jnp.stack(
        (stack(zero, near_soil, far_soil), stack(near_soil, self_exchange, adjacent),
         stack(far_soil, adjacent, self_exchange)), axis=-2,
    )
    active = capacity > 0
    denominator = jnp.where(active, capacity, 1.0)
    factors = jnp.where(active[..., None], exchange_power / denominator[..., None], 0.0)
    escape = jnp.clip(one[..., None] - jnp.sum(factors, axis=-1), 0.0, 1.0)

    soil_to_low = factors[..., 0, 1]
    soil_to_high = factors[..., 0, 2]
    low_to_soil = factors[..., 1, 0]
    low_to_high = factors[..., 1, 2]
    high_to_soil = factors[..., 2, 0]
    high_to_low = factors[..., 2, 1]
    low_up_self = jnp.maximum(0.0, 1 - 2 * (low_to_high + escape[..., 1]))
    high_up_self = jnp.maximum(0.0, 1 - 2 * escape[..., 2])
    low_down_self = jnp.maximum(0.0, 1 - 2 * low_to_soil)
    high_down_self = jnp.maximum(0.0, 1 - 2 * (high_to_soil + high_to_low))
    arrive = jnp.stack(
        (
            stack(zero, zero, soil_to_low, zero, soil_to_high, zero),
            stack(zero, zero, low_up_self, zero, 2 * low_to_high, zero),
            stack(zero, zero, zero, zero, high_up_self, zero),
            stack(zero, 2 * low_to_soil, zero, low_down_self, zero, zero),
            stack(zero, 2 * high_to_soil, zero, 2 * high_to_low, zero, high_down_self),
        ),
        axis=-2,
    )
    leaf_radiance = jnp.where(active[..., 1], 2 / (jnp.pi * denominator[..., 1]), 0.0)
    radiance = stack(one / jnp.pi, leaf_radiance, leaf_radiance, zero, zero)
    return HomCanopy(capacity, factors, escape, arrive, radiance)


def split_beam(nodes, zenith_deg, *, variant="st", settings=None):
    """Split a unit beam into ground, lower-leaf and upper-leaf fractions."""
    s = resolve(variant, settings, ("st",), "split_beam")
    return _split_beam_st(nodes.capacity[..., 1], zenith_deg, s)


# 按光学厚度分配穿透地面和两层冠层截获的直射份额。
def _split_beam_st(leaf_capacity, zenith_deg, s):
    cosine = jnp.cos(_beam_zenith_rad(zenith_deg, s))
    cosine = jnp.maximum(cosine, s["param.geometry.cosine_min"])
    optical_depth = s["param.class_defaults.leaf_projection"] * leaf_capacity / cosine
    half = optical_depth / 2
    top = -jnp.expm1(-half)
    return jnp.stack((jnp.exp(-optical_depth), jnp.exp(-half) * top, top), axis=-1)
