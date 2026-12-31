"""FacetEB and VoxelEB water heat storage from a prescribed mixed depth."""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from streamjax.core.settings import resolve


class WaterStorage(NamedTuple):
    """Stored heat flux (W m-2) and its temperature response (W m-2 K-1)."""
    flux: jnp.ndarray
    slope: jnp.ndarray


def area_capacity(volumetric_heat_capacity=None, mixing_depth=None, *, variant="fe", settings=None):
    """Multiply volumetric capacity (J m-3 K-1) by mixing depth (m) to obtain J m-2 K-1."""
    s = resolve(variant, settings, ("fe", "ve"), "area_capacity")
    if variant == "ve":
        return _area_capacity_ve(volumetric_heat_capacity, mixing_depth, s)
    return _area_capacity_fe(volumetric_heat_capacity, mixing_depth, s)


# 用面元最小混合深度限制水层单位面积热容。
def _area_capacity_fe(volumetric_heat_capacity, mixing_depth, s):
    if volumetric_heat_capacity is None:
        volumetric_heat_capacity = s["param.water.volumetric_heat_capacity"]
    if mixing_depth is None:
        mixing_depth = s["param.water.mixing_depth"]
    return volumetric_heat_capacity * jnp.maximum(s["limit.water_mixing_depth_min"], mixing_depth)


# 按体元配置的混合深度下限计算单位面积热容。
def _area_capacity_ve(volumetric_heat_capacity, mixing_depth, s):
    if volumetric_heat_capacity is None:
        volumetric_heat_capacity = s["param.water.volumetric_heat_capacity"]
    if mixing_depth is None:
        mixing_depth = s["param.water.mixing_depth"]
    return volumetric_heat_capacity * jnp.maximum(s["param.soil.water_mixing_depth_min"], mixing_depth)


def water_layer(temperature, previous_temperature, dt, *, volumetric_heat_capacity=None, mixing_depth=None,
                heat_capacity_per_area=None, variant="fe", settings=None) -> WaterStorage:
    """Return water storage and Newton slope at the current and previous temperatures in K.

    Supply volumetric heat capacity and depth, or pass the already resolved heat
    capacity per area from the engine configuration. The time step is positive
    and expressed in seconds. VoxelEB floors it at ``limit.dt_min``.
    """
    s = resolve(variant, settings, ("fe", "ve"), "water_layer")
    if variant == "ve":
        if heat_capacity_per_area is None:
            heat_capacity_per_area = _area_capacity_ve(volumetric_heat_capacity, mixing_depth, s)
        slope = heat_capacity_per_area / jnp.maximum(s["limit.dt_min"], dt)
        return WaterStorage(slope * (jnp.asarray(temperature) - jnp.asarray(previous_temperature)), slope)
    return _water_layer_fe(temperature, previous_temperature, dt, volumetric_heat_capacity, mixing_depth,
                           heat_capacity_per_area, s)


# 从前后温差求水层储热通量，并返回温度斜率。
def _water_layer_fe(temperature, previous_temperature, dt, volumetric_heat_capacity, mixing_depth,
                     heat_capacity_per_area, s):
    if heat_capacity_per_area is None:
        heat_capacity_per_area = _area_capacity_fe(volumetric_heat_capacity, mixing_depth, s)
    slope = jnp.maximum(0.0, heat_capacity_per_area) / dt
    return WaterStorage(slope * (jnp.asarray(temperature) - jnp.asarray(previous_temperature)), slope)
