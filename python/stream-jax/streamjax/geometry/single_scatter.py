"""Spherical-leaf, first-order scattering geometry in the STREAM canopy."""
from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from streamjax.core.settings import resolve


class SingleScatter(NamedTuple):
    """Beam/view extinction per LAI and backward/forward single-scattering weights."""
    ks: jnp.ndarray
    ko: jnp.ndarray
    sob: jnp.ndarray
    sof: jnp.ndarray


# 生成球面叶倾角积分所需的正余弦和归一化权重。
@lru_cache(maxsize=None)
def _sphere_quadrature(count):
    nodes, weights = np.polynomial.legendre.leggauss(count)
    cosine = 0.5 * (nodes + 1)
    return cosine, np.sqrt(1 - cosine**2), 0.5 * weights


def single_scatter(sun_zenith_deg, view_zenith_deg, relative_azimuth_deg, *, variant="st", settings=None):
    """Evaluate directional extinction and scattering at the folded relative azimuth (0–180°)."""
    s = resolve(variant, settings, ("st",), "single_scatter")
    return _single_scatter_st(sun_zenith_deg, view_zenith_deg, relative_azimuth_deg, s)


# 按叶朝向积分太阳与观测方向间的一次散射系数。
def _single_scatter_st(sun_zenith_deg, view_zenith_deg, azimuth_deg, s):
    sun, view, azimuth = jnp.broadcast_arrays(
        jnp.deg2rad(sun_zenith_deg), jnp.deg2rad(view_zenith_deg), jnp.deg2rad(azimuth_deg)
    )
    leaf_cos, leaf_sin, weights = _sphere_quadrature(s["param.geometry.single_scatter_quadrature"])
    cos_sun, cos_view = jnp.cos(sun), jnp.cos(view)
    cs, co = cos_sun[..., None] * leaf_cos, cos_view[..., None] * leaf_cos
    ss, so = jnp.sin(sun)[..., None] * leaf_sin, jnp.sin(view)[..., None] * leaf_sin
    floor = s["param.geometry.single_scatter_projection_floor"]
    solar_beta, ds = _intercept(cs, ss, jnp.pi, cs, floor)
    above_horizon = jnp.asarray(view_zenith_deg)[..., None] < s["param.geometry.horizon_deg"]
    view_beta, do = _intercept(co, so, jnp.where(above_horizon, jnp.pi, 0.0), jnp.where(above_horizon, co, -co), floor)

    first_transition = jnp.abs(solar_beta - view_beta)
    second_transition = jnp.pi - jnp.abs(solar_beta + view_beta - jnp.pi)
    relative = jnp.abs(azimuth)[..., None]
    beta1 = jnp.minimum(relative, first_transition)
    beta2 = jnp.clip(relative, first_transition, second_transition)
    beta3 = jnp.maximum(relative, second_transition)
    t1 = 2 * cs * co + ss * so * jnp.cos(azimuth)[..., None]
    t2 = jnp.sin(beta2) * (2 * ds * do + ss * so * jnp.cos(beta1) * jnp.cos(beta3))
    normalization = 2 * jnp.pi**2
    backward = jnp.maximum(((jnp.pi - beta2) * t1 + t2) / normalization, 0.0)
    forward = jnp.maximum((-beta2 * t1 + t2) / normalization, 0.0)

    minimum = s["param.geometry.cosine_min"]
    cos_sun, cos_view = jnp.maximum(cos_sun, minimum), jnp.maximum(cos_view, minimum)
    g = s["param.class_defaults.leaf_projection"]
    scale = jnp.pi / (cos_sun * cos_view)
    return SingleScatter(g / cos_sun, g / cos_view, scale * jnp.sum(weights * backward, axis=-1),
                         scale * jnp.sum(weights * forward, axis=-1))


# 区分内部交角和边界情形以计算截获几何项。
def _intercept(cosine, sine, boundary_beta, boundary_d, floor):
    active = jnp.abs(sine) > floor
    cos_beta = -cosine / jnp.where(active, sine, 1.0)
    interior = active & (jnp.abs(cos_beta) < 1.0)
    beta = jnp.arccos(jnp.where(interior, cos_beta, 0.0))
    return jnp.where(interior, beta, boundary_beta), jnp.where(interior, sine, boundary_d)
