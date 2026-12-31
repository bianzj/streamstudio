"""Native D3Q19 CPU lattice and differentiable VoxelEB scalar updates."""

import os
from pathlib import Path
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from streamjax.forcing.voxel_fluid import (
    VoxelFluidDomain, VoxelFluidPhysics, VoxelFluidWeather, advance_voxel_fluid, initialize_voxel_fluid,
)


SHAPE = (6, 3, 5)


# 准备 D3Q19 原生格点参照。
@pytest.fixture(scope="module")
def native(tmp_path_factory):
    engine = Path(__file__).resolve().parents[4] / "models/engine"
    binary = tmp_path_factory.mktemp("native-lbm") / "voxel-lbm"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++20", "-O2", "-pthread", "-I", str(engine),
                    str(Path(__file__).with_name("voxel_fluid_reference.cpp")),
                    str(engine / "voxeleb/cpu_fluid_lbm.cpp"), "-o", str(binary)], check=True)

    # 恢复批次、空间三轴及每格 26 项输出。
    def calculate(steps, mixed, arguments):
        lines = [" ".join(map(str, (steps, int(mixed), *p))) for p in arguments]
        output = subprocess.check_output([binary], input="\n".join(lines) + "\n", text=True)
        return np.loadtxt(output.splitlines()).reshape((len(lines), *SHAPE, 26))

    return calculate


# 拼接分布函数、速度和标量场。
def _run(p, steps, mixed):
    solid, contact, leaf, smoke, fog = (3, 0, 2), (3, 1, 2), (2, 1, 2), (4, 1, 1), (4, 1, 3)
    types = jnp.zeros(SHAPE, dtype=int).at[solid].set(1)
    links = jnp.full(SHAPE, -1, dtype=int).at[solid].set(0).at[contact].set(0)
    lad = jnp.zeros(SHAPE)
    fixed = jnp.zeros(SHAPE)
    if mixed:
        types = types.at[leaf].set(2).at[smoke].set(3).at[fog].set(4)
        lad = lad.at[leaf].set(.8)
        fixed = fixed.at[smoke].set(640.).at[fog].set(298.)
    domain = VoxelFluidDomain(types, (1., .8, 1.2), lad=lad, surface_index=links, fixed_temperature=fixed)
    wx, wz, temp, coupling, diffuse, drag, buoyancy = p
    weather = VoxelFluidWeather(jnp.array([wx, 0., wz]), 295., 17.)
    physics = VoxelFluidPhysics(time_step=1.5, buoyancy=buoyancy, drag_coefficient=drag, thermal_coupling=coupling,
                                diffusivity=diffuse, smoke_emission=.02, max_velocity=20.)
    initial = initialize_voxel_fluid(domain, weather, velocity_scale=20., physics=physics)
    state = advance_voxel_fluid(domain, initial, weather, physics=physics, substeps=steps,
                                 surface_temperature=jnp.array([[temp + 4., temp - 4.]]))
    values = jnp.stack((state.density, state.temperature, state.vapor_pressure, state.smoke), axis=-1)
    return jnp.concatenate((state.population, state.velocity, values), axis=-1)


# 检查单步及多步推进后各格点物理量。
@pytest.mark.parametrize(("mixed", "arguments"), [
    (False, (0., 0., 295., .7, .04, .2, .023)),
    (True, (1.12, -.51, 323., .75, .032, .31, .020)),
])
def test_native_lattice_matches_populations_velocity_and_scalars(native, mixed, arguments):
    for steps in (1, 7):
        expected = native(steps, mixed, [arguments])[0]
        actual = jax.jit(lambda p: _run(p, steps, mixed))(jnp.asarray(arguments, dtype=jnp.float32))
        np.testing.assert_allclose(actual[..., :23], expected[..., :23], atol=6e-5, rtol=4e-5)
        np.testing.assert_allclose(actual[..., 23:], expected[..., 23:], atol=2e-4, rtol=2e-6)


# 用原生小扰动验证局地速度与标量的导数。
def test_lattice_velocity_and_scalar_gradients_match_small_native_perturbations(native):
    point = jnp.array([1.12, -.51, 323., .75, .032, .31, .020])
    # Larger wind and drag perturbations resolve sub-millikelvin native changes in float32.
    steps = np.array([.002, .02, .08, .004, .001, .02, 5e-4])
    offsets = np.diag(steps)

    # 从两个格点提取速度和标量共十四项。
    def output(cells):
        return cells[..., [2, 3], 1, 2, 19:26].reshape(cells.shape[:-4] + (14,))

    exact = jax.jit(lambda p: output(_run(p, 5, True)))
    native_jac = (output(native(5, True, point + offsets)) - output(native(5, True, point - offsets))).T / (2 * steps)
    with jax.experimental.enable_x64():
        point = point.astype(jnp.float64)
        small = np.array([1e-4, 1e-4, .004, 2e-4, 5e-5, 2e-4, 2.5e-5])
        directions = np.diag(small)
        fd = (jax.vmap(exact)(point + directions) - jax.vmap(exact)(point - directions)).T / (2 * small)
        for transform in (jax.jacfwd, jax.jacrev):
            actual = transform(exact)(point)
            np.testing.assert_allclose(actual, fd, atol=3e-5, rtol=1e-5)
            np.testing.assert_allclose(actual, native_jac, atol=3e-3, rtol=2e-2)
