"""Directionally visible STREAM soil and leaf fractions with the canopy hotspot."""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from streamjax.core.settings import resolve
from streamjax.geometry.leaf_angle import _leaf_angle_st


class ViewFractions(NamedTuple):
    """Fractions of the projected view, partitioned between soil/leaf and sunlit/shaded."""
    soil_sunlit: jnp.ndarray
    soil_shaded: jnp.ndarray
    leaf_sunlit: jnp.ndarray
    leaf_shaded: jnp.ndarray


def view_fractions(lai, sun_zenith_deg, view_zenith_deg, relative_azimuth_deg, *, hotspot=None,
                   variant="st", settings=None):
    """Return four visible fractions for the given LAI and directions in degrees."""
    s = resolve(variant, settings, ("st",), "view_fractions")
    if hotspot is None:
        hotspot = s["param.class_defaults.hotspot"]
    return _view_fractions_st(lai, sun_zenith_deg, view_zenith_deg, relative_azimuth_deg, hotspot, s)


# 组合土壤和叶片的向阳、背阴可见份额，无植被时退回裸土。
def _view_fractions_st(lai, sun, view, azimuth, hotspot, s):
    projection, ks, ko, correlation = _leaf_angle_st(sun, view, azimuth, hotspot, s)
    max_extinction = projection / s["param.geometry.cosine_min"]
    vegetated = jnp.asarray(lai) > 0
    lai = jnp.where(vegetated, lai, 1.0)
    sun_depth = jnp.minimum(ks, max_extinction) * lai
    view_depth = jnp.minimum(ko, max_extinction) * lai
    shared = jnp.minimum(jnp.minimum(sun_depth, view_depth), jnp.sqrt(sun_depth * view_depth) * correlation)
    log_joint = -(sun_depth + view_depth - shared)
    gap = jnp.exp(-view_depth)
    cover = -jnp.expm1(-view_depth)
    soil_sun = jnp.minimum(jnp.exp(log_joint), gap)
    soil_shade = jnp.maximum(gap - soil_sun, 0.0)
    leaf_sun = jnp.clip(_two_layer_sunlit(lai, sun_depth, view_depth, log_joint, s), 0.0, cover)
    leaf_shade = jnp.maximum(cover - leaf_sun, 0.0)
    return ViewFractions(
        jnp.where(vegetated, soil_sun, 1.0), jnp.where(vegetated, soil_shade, 0.0),
        jnp.where(vegetated, leaf_sun, 0.0), jnp.where(vegetated, leaf_shade, 0.0),
    )


# 两层向阳叶片的可见量不能超过观测路径总截获量。
def _two_layer_sunlit(lai, sun_depth, view_depth, log_joint, s):
    gap_floor = s["param.geometry.view_gap_floor"]
    max_depth = -jnp.log(gap_floor)
    sun_depth = jnp.minimum(sun_depth, max_depth)
    view_depth = jnp.minimum(view_depth, max_depth)
    joint_floor = jnp.maximum(jnp.asarray(s["param.geometry.joint_gap_floor"], dtype=log_joint.dtype),
                              jnp.finfo(log_joint.dtype).tiny)
    log_joint = jnp.maximum(log_joint, jnp.log(joint_floor))
    overlap_depth = jnp.clip(log_joint + sun_depth + view_depth, 0.0, jnp.minimum(view_depth, sun_depth))
    index = s["param.geometry.two_layer_index_offset"] - s["param.geometry.two_layer_index_slope"] * lai
    index = jnp.maximum(index, s["param.geometry.two_layer_index_min"])

    # The native expressions use log(1 - (1 - gap) * index).
    def layer_share(depth):
        return -jnp.log1p(index * jnp.expm1(-depth)) / jnp.maximum(depth, gap_floor)

    upper = jnp.sqrt(layer_share(view_depth) * layer_share(sun_depth))
    lit_background = jnp.exp(-(sun_depth + view_depth - overlap_depth) * upper)
    lit_bottom = -jnp.expm1(-overlap_depth * (1 - upper))
    leaf_sun = -jnp.expm1(-view_depth * upper) + lit_bottom * lit_background
    return jnp.minimum(leaf_sun, -jnp.expm1(-view_depth))
