"""stream-engine Sobol point pairs, camera jitter, and adaptive sample budgets."""
from __future__ import annotations

import jax.numpy as jnp
from jax import lax

from streamjax.geometry.camera import RayBundle, _basis, _unit, _vectors


# 将整数运算固定为无符号 32 位。
def _u32(value):
    return jnp.asarray(value, dtype=jnp.uint32)


# 反转整数位序以转换采样位的高低次序。
def _bit_reverse(value):
    for shift, mask in ((1, 0x55555555), (2, 0x33333333), (4, 0x0F0F0F0F), (8, 0x00FF00FF)):
        value = ((value >> _u32(shift)) & _u32(mask)) | ((value & _u32(mask)) << _u32(shift))
    return (value >> _u32(16)) | (value << _u32(16))


# 混合整数种子，降低相邻采样坐标的相关性。
def _hash(value):
    value = (value ^ (value >> _u32(16))) * _u32(0x7FEB352D)
    value = (value ^ (value >> _u32(15))) * _u32(0x846CA68B)
    return value ^ (value >> _u32(16))


# 在反转位序下扰动采样点并恢复原位序。
def _nested(value, seed):
    value = _bit_reverse(value) + seed
    for multiplier in (0x6C50B47C, 0xB82F1E52, 0xC7AFE638, 0x8D22F6E6):
        value ^= value * _u32(multiplier)
    return _bit_reverse(value)


# 递推 Sobol 第二维所需的方向数。
def _second_direction_numbers():
    value = 1 << 31
    numbers = []
    for _ in range(32):
        numbers.append(value)
        value ^= value >> 1
    return tuple(numbers)


_DIMENSION_ONE = _second_direction_numbers()


def sobol_seed(pixel, frame=0, *, scout=False):
    """Native TEA pixel seed. The optional scout stream uses a separate frame."""
    pixel, frame = jnp.broadcast_arrays(_u32(pixel), _u32(frame))
    first = pixel ^ _u32(0x5BD1E995)
    second = frame + _u32(0x2545F491)
    if scout:
        second += _u32(0x3C6EF372)
    return _tea(first, second)


# 按固定轮数混合两个整数，取首分量作采样种子。
def _tea(first, second):
    # 推进一轮整数混合并传递累积量。
    def round_step(_, state):
        first, second, total = state
        total += _u32(0x9E3779B9)
        first += ((second << _u32(4)) + _u32(0xA341316C)) ^ (second + total) ^ ((second >> _u32(5)) + _u32(0xC8013EA4))
        second += ((first << _u32(4)) + _u32(0xAD90777D)) ^ (first + total) ^ ((first >> _u32(5)) + _u32(0x7E95761E))
        return first, second, total

    return lax.fori_loop(0, 16, round_step, (first, second, _u32(0)))[0]


def voxel_camera_samples(image_shape, sample_count, frame=0):
    """Return row-major pixel IDs (..., 1) and offsets (row, col, sample, xy).

    Sample zero is the centre. Each later PCG draw lies in [0, 1) measured
    from the pixel's top-left corner. Sample count is static and positive.
    """
    rows, columns = image_shape
    pixels = _u32(jnp.arange(rows * columns)).reshape(rows, columns)
    seed = _tea(pixels, jnp.broadcast_to(_u32(frame * sample_count), pixels.shape))
    centre = jnp.full((*pixels.shape, 1, 2), .5, dtype=jnp.float32)
    if sample_count == 1:
        return pixels[..., None], centre

    # 更新随机状态并给出一个采样小数。
    def draw(state, _):
        state = state * _u32(747796405) + _u32(2891336453)
        shift = (state >> _u32(28)) + _u32(4)
        word = ((state >> shift) ^ state) * _u32(277803737)
        fraction = (((word >> _u32(22)) ^ word) >> _u32(9)).astype(jnp.float32) * (2.0**-23)
        return state, fraction

    _, random = lax.scan(draw, seed, None, length=2 * (sample_count - 1))
    xy = jnp.moveaxis(random, 0, -1).reshape(*pixels.shape, sample_count - 1, 2)
    return pixels[..., None], jnp.concatenate((centre, xy), axis=-2)


def sobol_pair(sample_index, pair_id, seed, *, dtype=jnp.float32):
    """Return a native Owen-scrambled pair on ``[0, 1)`` for broadcast indices."""
    pair = _u32(pair_id)
    seed = _hash(_u32(seed) ^ (pair * _u32(0x9E3779B9) + _u32(0x7F4A7C15)))
    sample = _nested(_u32(sample_index), seed)
    x = _nested(_bit_reverse(sample), _hash(seed ^ _u32(0x68BC21EB)))
    bits = (sample[..., None] >> jnp.arange(32, dtype=jnp.uint32)) & _u32(1)
    y = jnp.bitwise_xor.reduce(jnp.where(bits != 0, _u32(_DIMENSION_ONE), _u32(0)), axis=-1)
    y = _nested(y, _hash(seed ^ _u32(0x02E5BE93)))
    fraction = (jnp.stack((x, y), axis=-1) >> _u32(8)).astype(jnp.float32) * (1.0 / (1 << 24))
    if jnp.finfo(dtype).nmant < 23:
        upper = jnp.nextafter(jnp.asarray(1.0, dtype=dtype), jnp.asarray(0.0, dtype=dtype))
        return jnp.minimum(fraction.astype(dtype), upper)
    return fraction.astype(dtype)


def concentric_cosine(uniforms):
    """Native concentric-disk map onto the cosine-weighted upper hemisphere."""
    x, y = 2.0 * uniforms[..., 0] - 1.0, 2.0 * uniforms[..., 1] - 1.0
    horizontal = x * x > y * y
    dominant, transverse = jnp.where(horizontal, x, y), jnp.where(horizontal, y, x)
    ratio = transverse / jnp.where(dominant != 0.0, dominant, 1.0)
    angle = jnp.where(horizontal, 0.25 * jnp.pi * ratio, 0.5 * jnp.pi - 0.25 * jnp.pi * ratio)
    dx, dy = dominant * jnp.cos(angle), dominant * jnp.sin(angle)
    return jnp.stack((dx, dy, jnp.sqrt(jnp.maximum(0.0, 1.0 - dx * dx - dy * dy))), axis=-1)


# 计算抖动后坐标，保留末轴供空间向量广播。
def _pixel_coordinates(pixel, jitter, image_shape, dtype):
    rows, columns = image_shape
    offset = jnp.asarray(jitter, dtype=dtype)
    x = ((pixel % columns).astype(dtype) + offset[..., 0]) / columns - 0.5
    y = 0.5 - ((pixel // columns).astype(dtype) + offset[..., 1]) / rows
    return x[..., None], y[..., None]


def orthographic_camera_sampler(position, target, image_shape, width, height=None, *, up=None):
    """Return a callable from flat pixel index and in-pixel ``xy`` to a parallel ray."""
    position, target = _vectors(position, target)
    forward, right, vertical = _basis(position, target, up)
    rows, columns = image_shape
    height = width * rows / columns if height is None else height

    # 正交投影改变射线起点，保持共同朝向。
    def sample(pixel, jitter):
        x, y = _pixel_coordinates(jnp.asarray(pixel), jitter, image_shape, position.dtype)
        origin = position + width * x * right + height * y * vertical
        return RayBundle(origin, jnp.broadcast_to(forward, origin.shape))

    return sample


def perspective_camera_sampler(position, target, image_shape, vertical_fov_deg, *, up=None):
    """Return a callable from flat pixel index and in-pixel ``xy`` to a pinhole ray."""
    position, target = _vectors(position, target)
    forward, right, vertical = _basis(position, target, up)
    rows, columns = image_shape
    scale = 2.0 * jnp.tan(0.5 * jnp.deg2rad(vertical_fov_deg))

    # 透视投影共享相机位置，按采样点改变朝向。
    def sample(pixel, jitter):
        x, y = _pixel_coordinates(jnp.asarray(pixel), jitter, image_shape, position.dtype)
        direction = _unit(forward + scale * ((columns / rows) * x * right + y * vertical))
        return RayBundle(jnp.broadcast_to(position, direction.shape), direction)

    return sample


def tile_mean(score, tile):
    """Average scout scores in clipped, nonoverlapping raster tiles."""
    rows, columns = score.shape
    pad_y, pad_x = -rows % tile, -columns % tile
    padding = ((0, pad_y), (0, pad_x))
    shape = ((rows + pad_y) // tile, tile, (columns + pad_x) // tile, tile)
    total = jnp.pad(score, padding).reshape(shape).sum(axis=(1, 3))
    count = jnp.pad(jnp.ones_like(score), padding).reshape(shape).sum(axis=(1, 3))
    mean = total / count
    return jnp.repeat(jnp.repeat(mean, tile, axis=0), tile, axis=1)[:rows, :columns]


def adaptive_counts(score, nominal, minimum, maximum, *, iterations, scale_max):
    """Choose integer per-pixel counts from detached scout scores by bounded bisection.

    The target is nominal times pixel count. Per-pixel rounding and min/max
    clipping can leave the final sum different from the target.
    """
    score = lax.stop_gradient(jnp.asarray(score))
    dtype = jnp.result_type(score, float)
    target = jnp.asarray(nominal * score.size, dtype=dtype)

    # 缩放评分并取整，限制在像素样本上下限内。
    def count(scale):
        return jnp.clip(jnp.floor(scale * score + 0.5), minimum, maximum)

    # 依据预算是否满足缩小比例因子的二分区间。
    def step(_, bounds):
        low, high = bounds
        middle = 0.5 * (low + high)
        sufficient = jnp.sum(count(middle), dtype=dtype) >= target
        return jnp.where(sufficient, low, middle), jnp.where(sufficient, middle, high)

    _, scale = lax.fori_loop(0, iterations, step, (jnp.asarray(0.0, dtype=dtype), jnp.asarray(scale_max, dtype=dtype)))
    return count(scale).astype(jnp.int32)
