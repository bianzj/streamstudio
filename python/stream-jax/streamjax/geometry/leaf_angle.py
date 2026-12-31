"""STREAM spherical leaves and the VoxelEB SAIL leaf projection."""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax import lax

from streamjax.core.settings import resolve


class LeafAngle(NamedTuple):
    """STREAM projected area G, beam/view extinction per unit LAI, and hotspot correlation."""
    projection: jnp.ndarray
    sun_extinction: jnp.ndarray
    view_extinction: jnp.ndarray
    hotspot_correlation: jnp.ndarray


class VoxelLeafAngle(NamedTuple):
    """VoxelEB projected leaf area fractions G for sun and view directions."""
    projection: jnp.ndarray
    view_projection: jnp.ndarray


class VoxelLeafMetadata(NamedTuple):
    """Per-material fallback G, inclination-class frequencies, validity and indexed diffuse G."""
    constant_g: jnp.ndarray
    lidf: jnp.ndarray
    lidf_valid: jnp.ndarray
    diffuse_g: jnp.ndarray


def leaf_angle(
    sun_zenith_deg,
    view_zenith_deg,
    relative_azimuth_deg,
    hotspot=None,
    *,
    variant="st",
    settings=None,
    lidf=None,
    constant_g=None,
    lidf_valid=None,
):
    """Evaluate STREAM's sphere model or two VoxelEB direction projections.

    The VoxelEB class frequencies are azimuthally uniform. The relative
    azimuth is retained in the call signature for angle-based callers.
    """
    s = resolve(variant, settings, ("st", "ve"), "leaf_angle")
    if variant == "ve":
        if hotspot is not None:
            raise TypeError("leaf_angle: hotspot is a STREAM input")
        sun, view = jnp.broadcast_arrays(sun_zenith_deg, view_zenith_deg)
        sun = jnp.cos(jnp.deg2rad(sun))
        view = jnp.cos(jnp.deg2rad(view))
        return VoxelLeafAngle(
            _voxel_projection_mu(sun, lidf, constant_g, lidf_valid, s),
            _voxel_projection_mu(view, lidf, constant_g, lidf_valid, s),
        )
    if lidf is not None or constant_g is not None or lidf_valid is not None:
        raise TypeError("leaf_angle: class frequencies and constant G are VoxelEB inputs")
    if hotspot is None:
        hotspot = s["param.class_defaults.hotspot"]
    return _leaf_angle_st(sun_zenith_deg, view_zenith_deg, relative_azimuth_deg, hotspot, s)


# 取天顶角绝对值并限幅，再从度转为弧度。
def _beam_zenith_rad(zenith_deg, settings):
    ceiling = settings["param.geometry.beam_max_zenith_deg"]
    return jnp.deg2rad(jnp.minimum(jnp.abs(zenith_deg), ceiling))


# 由叶片投影求太阳和观测方向的消光及相关项。
def _leaf_angle_st(sun_zenith_deg, view_zenith_deg, relative_azimuth_deg, hotspot, s):
    sun, view, relative, hotspot = jnp.broadcast_arrays(sun_zenith_deg, view_zenith_deg, relative_azimuth_deg, hotspot)
    sun = _beam_zenith_rad(sun, s)
    view = _beam_zenith_rad(view, s)
    projection = jnp.full_like(sun, s["param.class_defaults.leaf_projection"])
    ks, ko = projection / jnp.cos(sun), projection / jnp.cos(view)
    ts, tv = jnp.tan(sun), jnp.tan(view)
    relative_half = jnp.deg2rad(relative) / 2
    separation_squared = (tv - ts) ** 2 + 4 * tv * ts * jnp.sin(relative_half) ** 2
    coincident = separation_squared == 0
    active = ~coincident & (hotspot > 0)
    separation = jnp.sqrt(jnp.where(active, separation_squared, 1.0))
    scale = jnp.where(active, hotspot, 1.0)
    angular_distance = 2 * separation / (ks + ko) / scale
    correlation = -jnp.expm1(-angular_distance) / angular_distance
    correlation = jnp.where(coincident, 1.0, jnp.where(active, correlation, 0.0))
    return LeafAngle(projection, ks, ko, correlation)


# 求体元沿给定方向的叶投影；无效时选用回退值。
def _voxel_projection_mu(mu, lidf, constant_g, lidf_valid, s):
    m = jnp.minimum(jnp.abs(jnp.asarray(mu)), 1.0)
    fallback = jnp.asarray(s["param.geometry.leaf_projection"] if constant_g is None else constant_g)
    if lidf is None:
        return jnp.broadcast_arrays(m, fallback)[1]

    frequency = jnp.asarray(lidf)
    centers = jnp.asarray(s["param.geometry.lidf_class_centers_deg"])
    if frequency.ndim == 0 or frequency.shape[-1] != centers.size:
        raise ValueError(f"lidf requires {centers.size} class frequencies on the last axis")
    valid = jnp.asarray(True if lidf_valid is None else lidf_valid, dtype=bool)
    frequency = jnp.where(valid[..., None], frequency, 0.0)
    centers = jnp.deg2rad(centers)
    cos_leaf, sin_leaf = jnp.cos(centers), jnp.sin(centers)

    sine_squared = 1.0 - m * m
    away_from_zenith = sine_squared > 0.0
    sin_zenith = jnp.where(away_from_zenith, jnp.sqrt(jnp.where(away_from_zenith, sine_squared, 1.0)), 0.0)
    cs = m[..., None] * cos_leaf
    ss = sin_zenith[..., None] * sin_leaf
    flips = (ss > s["limit.lidf_projection_sine_min"]) & (cs < ss)
    safe_ss = jnp.where(flips, ss, 1.0)
    beta = jnp.arccos(jnp.where(flips, -cs / safe_ss, 0.0))
    average = 2.0 / jnp.pi * ((beta - jnp.pi / 2.0) * cs + jnp.sin(beta) * ss)
    projected = jnp.sum(frequency * jnp.where(flips, average, cs), axis=-1)
    return jnp.where(valid, projected, fallback)


def voxel_projection_mu(mu, lidf=None, constant_g=None, *, lidf_valid=None, settings=None):
    """VoxelEB G given a signed or unsigned zenith cosine."""
    s = resolve("ve", settings, ("ve",), "voxel_projection_mu")
    return _voxel_projection_mu(mu, lidf, constant_g, lidf_valid, s)


def voxel_projection(direction, lidf=None, constant_g=None, *, lidf_valid=None, settings=None):
    """VoxelEB CanopyProjection for arbitrary-length (x, y-up, z) vectors."""
    s = resolve("ve", settings, ("ve",), "voxel_projection")
    direction = jnp.asarray(direction)
    if direction.ndim == 0 or direction.shape[-1] != 3:
        raise ValueError("direction requires an x, y, z axis")
    length_squared = jnp.sum(direction * direction, axis=-1)
    active = length_squared > s["limit.leaf_direction_norm2_min"]
    norm = jnp.sqrt(jnp.where(active, length_squared, 1.0))
    mu = jnp.where(active, jnp.abs(direction[..., 1]) / norm, 1.0)
    return _voxel_projection_mu(mu, lidf, constant_g, lidf_valid, s)


def voxel_diffuse_projection(angle, lidf=None, constant_g=None, *, lidf_valid=None, settings=None):
    """Return G for a zero-based native direction index; opposite directions share one bin."""
    s = resolve("ve", settings, ("ve",), "voxel_diffuse_projection")
    index = jnp.asarray(angle, dtype=jnp.int32) >> 1
    mu = (index + 0.5) / s["param.geometry.diffuse_projection_count"]
    return _voxel_projection_mu(mu, lidf, constant_g, lidf_valid, s)


def voxel_leaf_metadata(lidf_a=None, lidf_b=None, constant_g=None, *, structure_type=0, settings=None) -> VoxelLeafMetadata:
    """Prepare the host's VoxelEB leaf-angle buffers from SAIL material parameters.

    Absent material parameters use the engine's JSON canopy defaults. An
    explicit zero pair is the older-project marker for a constant user G.
    An explicit value of a above one selects the exact spherical constant.
    """
    s = resolve("ve", settings, ("ve",), "voxel_leaf_metadata")
    a = s["param.geometry.lidf_a"] if lidf_a is None else lidf_a
    b = s["param.geometry.lidf_b"] if lidf_b is None else lidf_b
    g = s["param.geometry.leaf_projection"] if constant_g is None else constant_g
    dtype = jnp.asarray(1.0).dtype
    a, b, g, structure = jnp.broadcast_arrays(jnp.asarray(a, dtype), jnp.asarray(b, dtype),
                                              jnp.asarray(g, dtype), jnp.asarray(structure_type))
    vegetated = structure == 0
    spherical = vegetated & jnp.isfinite(a) & (a > 1.0)
    valid_ab = (vegetated & ~spherical & jnp.isfinite(a) & jnp.isfinite(b)
                & ((a != 0.0) | (b != 0.0))
                & (jnp.abs(a) + jnp.abs(b) <= 1.0 + s["limit.lidf_domain_slack"]))

    edges = jnp.asarray(s["param.geometry.lidf_class_edges_deg"], dtype=dtype)
    ca = jnp.where(valid_ab, a, 0.0)[..., None]
    cb = jnp.where(valid_ab, b, 0.0)[..., None]
    cumulative = _voxel_cumulative(ca, cb, 2.0 * jnp.deg2rad(edges[:-1]), s)
    endpoints = jnp.zeros_like(a)[..., None], jnp.ones_like(a)[..., None]
    raw = jnp.diff(jnp.concatenate((endpoints[0], cumulative, endpoints[1]), axis=-1), axis=-1)
    good = jnp.all(raw > -s["limit.lidf_negative_frequency_slack"], axis=-1)
    raw = jnp.maximum(raw, 0.0)
    total = jnp.sum(raw, axis=-1)
    valid = valid_ab & good & (total > s["limit.lidf_frequency_sum_min"])
    denominator = jnp.where(valid, total, 1.0)
    lidf = jnp.where(valid[..., None], raw / denominator[..., None], 0.0)
    g = jnp.where(spherical, 0.5, g)
    n = s["param.geometry.diffuse_projection_count"]
    midpoints = (jnp.arange(n, dtype=dtype) + 0.5) / n
    diffuse = _voxel_projection_mu(midpoints, lidf[..., None, :], g[..., None], valid[..., None], s)
    return VoxelLeafMetadata(g, lidf, valid, diffuse)


# 用隐式角度解生成叶倾角累积分布。
def _voxel_cumulative(a, b, theta, s):
    angles = jnp.broadcast_arrays(a, b, theta)[2]

    # 合并一阶和二阶正弦谐波。
    def harmonics(x):
        return a * jnp.sin(x) + 0.5 * b * jnp.sin(2.0 * x)

    # 以角度偏差减去谐波构造求根残差。
    def residual(x):
        return x - angles - harmonics(x)

    # 按收敛标记迭代，最终只返回角度根。
    def solve(function, guess):
        # 所有角度收敛或耗尽迭代预算即停止。
        def active(state):
            iteration, _, finished = state
            return (iteration < s["control.lidf_max_iterations"]) & ~jnp.all(finished)

        # 只更新尚未收敛的角度并累计完成掩码。
        def update(state):
            iteration, x, finished = state
            dx = -0.5 * function(x)
            candidate = x + dx
            done = (jnp.abs(dx) < s["tol.lidf_inclination"]) | (candidate == x)
            return iteration + 1, jnp.where(finished, x, candidate), finished | done

        state = jnp.int32(0), guess, jnp.zeros(guess.shape, dtype=bool)
        return lax.while_loop(active, update, state)[1]

    # 按对角项解切向方程，非活动分量置零。
    def tangent_solve(jacobian, rhs):
        diagonal = jacobian(jnp.ones_like(rhs))
        active = diagonal != 0.0
        return jnp.where(active, rhs / jnp.where(active, diagonal, 1.0), 0.0)

    root = lax.custom_root(residual, angles, solve, tangent_solve)
    return (2.0 * harmonics(root) + angles) / jnp.pi
