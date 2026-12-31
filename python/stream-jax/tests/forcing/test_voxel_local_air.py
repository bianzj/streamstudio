"""VoxelEB local-air sampling against fluid_coupling.glsl (formula reference)."""

from hashlib import sha256
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from streamjax.forcing.terrain_profile import histream_terrain_parameters
from streamjax.forcing.voxel_fluid import VoxelAirGrid, sample_local_air


SHADER = Path(__file__).resolve().parents[4] / "models/engine/voxeleb/shader/fluid_coupling.glsl"
SHADER_HASH = "c4bc34731a145cc0989c537d6422e3b5b2ad3363ea6e96ea532841cdfb37b168"
FACES = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
BACKGROUND = (296.15, 17.0, 1.2)
ORIGIN = np.array([14.0, 29.0, -6.0])
SPACING = np.array([2.0, 1.0, 0.5])
RAD_SPACING = np.array([1.5, 0.75, 0.4])
HEIGHT = 100.0
PROFILE = histream_terrain_parameters()._replace(
    air_enabled=True, lapse_rate_per_m=0.006, reference_height=5.0, vapor_scale_height=1200.0,
)


# 核查局地流场采样所依据的着色器版本。
@pytest.fixture(scope="module", autouse=True)
def native_source():
    assert sha256(SHADER.read_bytes()).hexdigest() == SHADER_HASH, f"Recheck the reference against {SHADER}"


# 在采样导数测试期间启用双精度。
@pytest.fixture(autouse=True)
def double_precision():
    with jax.experimental.enable_x64():
        yield


def _native_position(sparse):
    """Map a native sparse voxel index to the sampler's world coordinates."""
    position = (np.maximum(sparse, 0) + 0.5) * RAD_SPACING
    if sparse[1] < 0:
        position[1] = 0.5 * SPACING[1]
    return position


def _native_local(position, background, grid, profile, height):
    """Scalar translation of terrainBackground* and local* in the pinned GLSL."""
    bg_t, bg_e, bg_u = background
    terrain = profile is not None and profile.air_enabled
    if terrain:
        bg_t -= profile.lapse_rate_per_m * (height - profile.reference_height)
    air_t, wind = bg_t, bg_u

    if grid is None:
        cells = []
    else:
        cell = tuple(np.floor(position / np.maximum(SPACING, 0.001)).astype(int))

        # 逐轴检查索引是否落在流场网格内。
        def valid(index):
            return all(0 <= i < size for i, size in zip(index, grid.kind.shape))

        cells = [tuple(i + j for i, j in zip(cell, shift)) for shift in ((0, 0, 0), *FACES)]
        cells = [index for index in cells if valid(index) and grid.kind[index] != 1]

        # 有有效邻点时取均值，否则用默认标量。
        def scalar_at(indices, read, default):
            values = [read(index) for index in indices]
            values = [value for value in values if np.isfinite(value)]
            return np.mean(values) if values else default

        if valid(cell):
            indices = [cell] if grid.kind[cell] != 1 else cells
            air_t = scalar_at(indices, lambda i: grid.temperature[i], bg_t)
            wind = scalar_at(indices, lambda i: np.linalg.norm(grid.velocity[i]), bg_u)

    if not terrain:
        return np.array([air_t, bg_e, wind])
    celsius = np.clip(air_t - 273.15, -80, 80)
    saturation = 6.107 * 10 ** (7.5 * celsius / (237.3 + celsius))
    exponent = -(height - profile.reference_height) / max(profile.vapor_scale_height, 0.001)
    vapor = np.clip(bg_e * np.exp(np.clip(exponent, -80, 80)), 0.0, saturation)
    if cells:
        values = []
        for index in cells:
            value = grid.vapor_pressure[index]
            if np.isfinite(value) and value >= 0.0:
                if index == cell:
                    return np.array([air_t, min(value, saturation), wind])
                values.append(value)
        if values:
            vapor = min(np.mean(values), saturation)
    return np.array([air_t, vapor, wind])


# 按统一原点和间距构造测试用空气网格。
def _grid(*, solid=False, invalid_center=False, saturated=False, all_solid=False):
    shape = (3, 3, 3)
    temperature = np.arange(27, dtype=float).reshape(shape) + 282.15
    vapor = np.arange(27, dtype=float).reshape(shape) / 3 + (90.0 if saturated else 5.0)
    velocity = np.stack((temperature - 285.0, vapor / 3, np.full(shape, 0.25)), axis=-1)
    kind = np.zeros(shape, dtype=int)
    kind[2, 1, 1] = 1 if solid else 0
    kind[0, 1, 1] = 2
    kind[1, 0, 1] = 3
    if all_solid:
        kind.fill(1)
    center = (1, 1, 1)
    if solid:
        kind[center] = 1
    if invalid_center:
        temperature[center] = np.inf
        vapor[center] = -1.0
        velocity[center] = np.nan
    return VoxelAirGrid(temperature, vapor, velocity, SPACING, ORIGIN, kind)


# 对照原生公式验证局地空气采样值。
@pytest.mark.parametrize("sparse,grid,profile", [
    ((1, 1, 1), _grid(), PROFILE),
    ((1, 1, 1), _grid(), PROFILE._replace(air_enabled=False)),
    ((1, 1, 1), _grid(), None),
    ((1, 1, 1), None, PROFILE),
    ((1, 1, 1), None, None),
    ((1, 1, 1), _grid(solid=True), PROFILE),
    ((1, 1, 1), _grid(invalid_center=True), PROFILE),
    ((1, 1, 1), _grid(saturated=True), PROFILE),
    ((1, 1, 1), _grid(all_solid=True), PROFILE),
    ((4, 1, 1), _grid(), PROFILE),  # out-of-grid center, adjacent valid vapor
    ((7, 1, 1), _grid(), PROFILE),  # out of reach of all fields
    ((-1, -2, 1), _grid(), PROFILE),  # sparse below-ground/negative indices map to first layer
], ids=["center", "terrain-off", "no-terrain", "no-grid", "weather-only", "solid-faces",
        "invalid-center", "saturation", "all-solid", "outside-vapor-neighbor", "outside", "first-layer"])
def test_local_air_matches_native_sampling(sparse, grid, profile):
    position = _native_position(sparse)
    actual = sample_local_air(position + ORIGIN, *BACKGROUND, grid=grid, terrain=profile, height=HEIGHT)
    expected = _native_local(position, BACKGROUND, grid, profile, HEIGHT)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-7)


# 网格采样失败时沿用气象水汽压。
def test_grid_vapor_override_keeps_weather_when_sampling_fails():
    grid = _grid(all_solid=True)
    actual = sample_local_air(ORIGIN + _native_position((1, 1, 1)), 280.0, 70.0, 1.0,
                              grid=grid, height=HEIGHT, sample_vapor=True)
    assert actual.vapor_pressure == 70.0


# 检查显式水汽开关与外部网格、剖面的组合。
def test_explicit_vapor_switch_preserves_external_grid_and_profile_options():
    grid = _grid()
    position = ORIGIN + _native_position((1, 1, 1))
    external = sample_local_air(position, *BACKGROUND, grid=grid, sample_vapor=True)
    assert external.vapor_pressure == grid.vapor_pressure[1, 1, 1]
    prescribed = sample_local_air(position, *BACKGROUND, grid=grid, terrain=PROFILE,
                                  height=HEIGHT, sample_vapor=False)
    expected = BACKGROUND[1] * np.exp(-(HEIGHT - PROFILE.reference_height) / PROFILE.vapor_scale_height)
    np.testing.assert_allclose(prescribed.vapor_pressure, expected, rtol=1e-12)


# 用中心差分检查局地气象输入的雅可比。
@pytest.mark.parametrize("sample", ["center", "solid", "fallback", "saturated", "disabled"])
def test_local_air_gradients_match_centered_differences(sample):
    grid = _grid(solid=sample == "solid", saturated=sample == "saturated")
    position = ORIGIN + _native_position((8, 1, 1) if sample == "fallback" else (1, 1, 1))
    terrain = PROFILE._replace(air_enabled=sample != "disabled")
    # Compare continuous inputs within the selected cells. The floor index and
    # validity/saturation branch switches have kinks at their boundaries.
    point = np.array([*BACKGROUND, HEIGHT, 0.2, 0.3, 0.15, 0.1, -0.2])

    # 在给定地形与网格上提取局地空气向量。
    def evaluate(p):
        temperature, vapor, wind, height, dt, de, *dv = p
        fields = grid._replace(temperature=grid.temperature + dt, vapor_pressure=grid.vapor_pressure + de,
                               velocity=grid.velocity + jnp.stack(dv))
        return jnp.stack(sample_local_air(position, temperature, vapor, wind, grid=fields,
                                         terrain=terrain, height=height))

    evaluate = jax.jit(evaluate)
    steps = 1e-4 * np.maximum(np.abs(point), 1.0)
    offsets = np.diag(steps)
    upper, lower = (jax.vmap(evaluate)(point + sign * offsets) for sign in (1, -1))
    expected = np.asarray((upper - lower) / (2 * steps[:, None])).T
    for transform in (jax.jacfwd, jax.jacrev):
        np.testing.assert_allclose(transform(evaluate)(point), expected, rtol=1e-5, atol=1e-9)


# 只在未跨格点边界的区间检查位置导数。
@pytest.mark.parametrize("sparse", [(1, 1, 1), (8, 1, 1)], ids=["fixed-cell", "terrain-fallback"])
def test_position_gradient_between_cell_boundaries(sparse):
    grid = _grid()
    relative = _native_position(sparse)

    # 固定背景后对采样位置求导。
    def evaluate(position):
        return jnp.stack(sample_local_air(position, *BACKGROUND, grid=grid, terrain=PROFILE))

    # 按同一三维位置和高度计算原生参照。
    def reference(position):
        return _native_local(position, BACKGROUND, grid, PROFILE, position[1])

    step = 1e-4
    expected = np.stack([(reference(relative + offset) - reference(relative - offset)) / (2 * step)
                         for offset in step * np.eye(3)], axis=-1)
    for transform in (jax.jacfwd, jax.jacrev):
        np.testing.assert_allclose(transform(evaluate)(relative + ORIGIN), expected, rtol=1e-5, atol=1e-9)


# 无效速度场回退时对速度输入的梯度应为零。
def test_nonfinite_grid_velocity_falls_back_with_finite_reverse_gradient():
    grid = _grid(invalid_center=True)
    position = ORIGIN + _native_position((1, 1, 1))

    # 只替换速度网格并提取风速。
    def wind(velocity):
        return sample_local_air(position, *BACKGROUND, grid=grid._replace(velocity=velocity)).wind

    assert wind(grid.velocity) == BACKGROUND[2]
    np.testing.assert_array_equal(jax.grad(wind)(grid.velocity), np.zeros_like(grid.velocity))
