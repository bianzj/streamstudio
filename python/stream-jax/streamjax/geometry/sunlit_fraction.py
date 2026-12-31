"""STREAM sunlit soil fraction and sunlit leaf area index for a direct beam."""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from streamjax.core.settings import resolve
from streamjax.geometry.exchange import _split_beam_st
from streamjax.geometry.leaf_angle import _beam_zenith_rad


class SunlitAreas(NamedTuple):
    """Lit fraction of soil area and one-sided sunlit leaf area per ground area."""
    soil_fraction: jnp.ndarray
    leaf_area_index: jnp.ndarray


def sunlit_fraction(lai, sun_zenith_deg, sunlit=True, *, variant="st", settings=None):
    """Return the illuminated soil fraction and illuminated leaf area per ground area."""
    s = resolve(variant, settings, ("st",), "sunlit_fraction")
    return _sunlit_fraction_st(lai, sun_zenith_deg, sunlit, s)


# 分别返回向阳土壤比例与各层向阳叶面积指数之和。
def _sunlit_fraction_st(lai, zenith, sunlit, s):
    leaf_capacity = 2 * s["param.class_defaults.leaf_projection"] * jnp.maximum(lai, 0.0)
    _, illuminated = _sunlit_node_areas_st(leaf_capacity, zenith, sunlit, s)
    return SunlitAreas(illuminated[..., 0], jnp.sum(illuminated[..., 1:], axis=-1))


# 返回节点总面积与日照面积，无直射时清零日照项。
def _sunlit_node_areas_st(leaf_capacity, zenith, sunlit, s, *, longwave=False):
    projection = s["param.class_defaults.leaf_projection"]
    lit = jnp.asarray(sunlit, dtype=bool) & (jnp.asarray(zenith) < s["param.geometry.horizon_deg"])
    zenith = jnp.where(lit, zenith, 0.0)
    leaf_area = leaf_capacity / (4 * projection)
    area = jnp.stack((jnp.ones_like(leaf_area), leaf_area, leaf_area), axis=-1)
    beam = _split_beam_st(leaf_capacity, zenith, s)
    extinction_zenith = jnp.minimum(zenith, s["param.geometry.sunlit_extinction_max_zenith_deg"])
    extinction_radians = _beam_zenith_rad(extinction_zenith, s) if longwave else jnp.deg2rad(extinction_zenith)
    extinction_cosine = jnp.maximum(jnp.cos(extinction_radians), s["param.geometry.cosine_min"])
    extinction = projection / extinction_cosine
    lit_soil = beam[..., :1]
    lit_leaves = beam[..., 1:] / extinction[..., None]
    illuminated = jnp.minimum(jnp.concatenate((lit_soil, lit_leaves), axis=-1), area)
    return area, jnp.where(lit[..., None], illuminated, 0.0)
