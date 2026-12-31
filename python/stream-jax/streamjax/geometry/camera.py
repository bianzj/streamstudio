"""World-space sensor ray generation for the Y-up stream-engine geometry."""
from __future__ import annotations

from operator import index
from typing import NamedTuple

import jax.numpy as jnp


class RayBundle(NamedTuple):
    """Identically shaped origins and directions with final coordinate axis xyz."""
    origins: jnp.ndarray
    directions: jnp.ndarray


class ViewAngles(NamedTuple):
    """Absolute surface-to-sensor angles in degrees. Nadir uses azimuth zero."""
    zenith_deg: jnp.ndarray
    azimuth_deg: jnp.ndarray


# 将视线归一化并用 NaN 标明退化方向。
def _unit(direction):
    length = jnp.linalg.norm(direction, axis=-1, keepdims=True)
    return direction / jnp.where(length > 0.0, length, jnp.nan)


# 由相机朝向构造前向、右向和竖直基向量。
def _basis(position, target, up):
    forward = _unit(target - position)
    if up is None:
        axis = jnp.asarray((0.0, 1.0, 0.0), dtype=position.dtype)
        north = jnp.asarray((0.0, 0.0, -1.0), dtype=position.dtype)
        up = jnp.where(jnp.abs(forward[1]) < 0.95, axis, north)
    else:
        up = jnp.asarray(up, dtype=position.dtype)
    if up.shape != (3,):
        raise ValueError("camera up must be an xyz vector")
    right = _unit(jnp.cross(forward, up))
    vertical = jnp.cross(right, forward)
    return forward, right, vertical


# 生成分离的行列坐标供投影时广播。
def _raster(image_shape, dtype):
    rows, columns = image_shape
    if rows < 1 or columns < 1:
        raise ValueError("camera image height and width must be positive")
    x = (jnp.arange(columns, dtype=dtype) + 0.5) / columns - 0.5
    y = 0.5 - (jnp.arange(rows, dtype=dtype) + 0.5) / rows
    return x[None, :, None], y[:, None, None]


# 将相机位置与目标点统一为同一数值精度。
def _vectors(position, target):
    position, target = map(jnp.asarray, (position, target))
    if position.shape != (3,) or target.shape != (3,):
        raise ValueError("camera position and target must be xyz vectors")
    dtype = jnp.result_type(position, target, 1.0)
    return position.astype(dtype), target.astype(dtype)


# 按每轴采样数扩展渲染网格尺寸。
def _sample_shape(image_shape, samples_per_axis):
    count = index(samples_per_axis)
    if count < 1:
        raise ValueError("camera samples_per_axis must be positive")
    return (image_shape[0] * count, image_shape[1] * count), count


# 把起点与方向按相同子像素顺序组成射线束。
def _bundle(origins, directions, image_shape, samples_per_axis):
    if samples_per_axis == 1:
        return RayBundle(origins, directions)
    rows, columns = image_shape
    n = samples_per_axis

    # 将高分辨率网格重排为行、列、子样本和空间分量四轴。
    def group(values):
        return values.reshape(rows, n, columns, n, 3).transpose(0, 2, 1, 3, 4).reshape(rows, columns, n*n, 3)

    return RayBundle(group(origins), group(directions))


def orthographic_rays(position, target, image_shape, width, height=None, *, up=None, samples_per_axis=1) -> RayBundle:
    """Parallel rays at pixel centers, starting on a plane through position.

    Width and height are in scene coordinates. By default pixels are square.
    At nadir columns increase in +X and rows increase in +Z. Supersampling
    adds a ray axis before xyz, with a regular grid of samples per pixel.
    """
    position, target = _vectors(position, target)
    forward, right, vertical = _basis(position, target, up)
    raster_shape, count = _sample_shape(image_shape, samples_per_axis)
    x, y = _raster(raster_shape, position.dtype)
    if height is None:
        height = width * image_shape[0] / image_shape[1]
    origins = position + width * x * right + height * y * vertical
    return _bundle(origins, jnp.broadcast_to(forward, origins.shape), image_shape, count)


def perspective_rays(position, target, image_shape, vertical_fov_deg, *, up=None, samples_per_axis=1) -> RayBundle:
    """Pinhole camera rays with a vertical field of view in degrees and optional supersampling."""
    position, target = _vectors(position, target)
    forward, right, vertical = _basis(position, target, up)
    raster_shape, count = _sample_shape(image_shape, samples_per_axis)
    x, y = _raster(raster_shape, position.dtype)
    scale = 2.0 * jnp.tan(0.5 * jnp.deg2rad(vertical_fov_deg))
    aspect = image_shape[1] / image_shape[0]
    directions = _unit(forward + scale * (aspect * x * right + y * vertical))
    return _bundle(jnp.broadcast_to(position, directions.shape), directions, image_shape, count)


def nadir_rays(x_min, x_max, z_min, z_max, altitude, image_shape, *, samples_per_axis=1) -> RayBundle:
    """Nadir ray raster over the scene's X/Z bounds, with sensor altitude in Y."""
    x = 0.5 * (x_min + x_max)
    z = 0.5 * (z_min + z_max)
    position = jnp.stack((x, altitude, z))
    target = position + jnp.asarray((0.0, -1.0, 0.0), dtype=position.dtype)
    return orthographic_rays(position, target, image_shape, x_max - x_min, z_max - z_min,
                             samples_per_axis=samples_per_axis)


def view_angles(directions) -> ViewAngles:
    """Angles of the outgoing ray from surface to sensor.

    Zenith is relative to +Y. Azimuth increases from +X toward +Z.
    Input rays travel from sensor to scene.
    """
    outgoing = -_unit(jnp.asarray(directions))
    x, y, z = (outgoing[..., i] for i in range(3))
    squared_horizontal = x*x + z*z
    has_azimuth = squared_horizontal > 0.0
    horizontal = jnp.where(has_azimuth, jnp.sqrt(jnp.where(has_azimuth, squared_horizontal, 1.0)), 0.0)
    zenith = jnp.rad2deg(jnp.arctan2(horizontal, y))
    azimuth = jnp.rad2deg(jnp.arctan2(jnp.where(has_azimuth, z, 0.0), jnp.where(has_azimuth, x, 1.0)))
    azimuth = jnp.mod(azimuth, 360.0)
    return ViewAngles(zenith, azimuth)


def direction_from_angles(zenith_deg, azimuth_deg):
    """Return a vector pointing to the sun or sensor in native Y-up angles."""
    zenith, azimuth = jnp.broadcast_arrays(jnp.deg2rad(zenith_deg), jnp.deg2rad(azimuth_deg))
    horizontal = jnp.sin(zenith)
    return jnp.stack((horizontal * jnp.cos(azimuth), jnp.cos(zenith), horizontal * jnp.sin(azimuth)), axis=-1)
