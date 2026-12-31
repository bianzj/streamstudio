"""Vcmax25 attenuation versus FacetEB and VoxelEB formula slices."""

from hashlib import sha256
import os
from pathlib import Path
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from streamjax.leaf.depth_decline import depth_decline, voxel_relative_depth


ENGINE = Path(__file__).resolve().parents[4] / "models" / "engine"
SOURCES = {
    "shared/physics/facetrtcore.cpp": "70ed9bab53350e2dad740fa711de52b03efbcc34f0859f78e1f9856098028463",
    "shared/physics/leafbiochemistry.h": "1b8800cc0e54e89e6c55124e9fdd166b05bd3ccc78ad1615e58c2367b5337c5c",
    "faceteb/shader/energy_math.glsl": "e5362ffea9b40b56fae41ab71f57ecb2f87d8e6806fda9785323d960e4365448",
    "voxeleb/shader/biochemical.comp": "8bfba1bb5823396c4aabab2c52109d90d8df409410e7f1ee0fb0fc23fa833d95",
    "voxeleb/shader/biochemical_m12.comp": "aedf950eda720db5514dfabc3ff744d9f72e9d91a6ff90e988f2f1bfe4139031",
}


# 在提取公式片段前核验五份原生源码的摘要。
@pytest.fixture(scope="module")
def verified_sources():
    for relative, digest in SOURCES.items():
        source = ENGINE / relative
        assert sha256(source.read_bytes()).hexdigest() == digest, f"Recheck reference slices: {source}"


# 将主机和着色器片段组合为可执行参照。
@pytest.fixture(scope="module")
def native(verified_sources, tmp_path_factory):
    # 按一基闭区间行号截取源代码。
    def read(relative, first, last):
        lines = (ENGINE / relative).read_text(encoding="utf-8").splitlines()
        return "\n".join(lines[first - 1:last])

    host = "shared/physics/facetrtcore.cpp"
    farquhar = "shared/physics/leafbiochemistry.h"
    facet_shader = "faceteb/shader/energy_math.glsl"
    # Compile the CPU statements as written. The GLSL shim uses C++ double
    # literals and the same dexp series, with a portable +Inf for its overflow branch.
    source = r"""
#include "leafbiochemistry.h"
#include <iomanip>
#include <iostream>
#include <limits>

using std::floor;
using std::isnan;
using std::ldexp;

float uintBitsToFloat(unsigned) { return std::numeric_limits<float>::infinity(); }
double clamp(double x, double lo, double hi) { return std::clamp(x, lo, hi); }
float clamp(float x, double lo, double hi) { return std::clamp(x, float(lo), float(hi)); }

@EXP@

double facet_farquhar(const facetbio::LeafBiochemistry& leaf, double relativeDepth)
{
    @FARQUHAR@
    return vcmo;
}

int main()
{
    facetbio::LeafBiochemistry leaf;
    struct { float top, height; } column;
    float facetHeight[1];
    constexpr unsigned facet = 0, p = 0;
    std::cout << std::setprecision(17);
    while (std::cin >> leaf.vcmax25 >> leaf.kV >> facetHeight[0] >> column.top >> column.height) {
        @DEPTH@
        @COLLATZ@
        float P[32]{};
        P[10] = leaf.vcmax25;
        P[14] = leaf.kV;
        const float depth = relativeDepth;
        std::cout << depth << ' ' << vcmax25 << ' ' << facet_farquhar(leaf, depth);
        { @SHADER_COLLATZ@ std::cout << ' ' << vmax; }
        { @SHADER_FARQUHAR@ std::cout << ' ' << vmax; }
        std::cout << '\n';
    }
    return std::cin.eof() ? 0 : 1;
}
"""
    for name, code in {
        "EXP": read(facet_shader, 30, 39).replace("lf", ""),
        "FARQUHAR": read(farquhar, 95, 95),
        "DEPTH": read(host, 7690, 7691),
        "COLLATZ": read(host, 1592, 1592),
        "SHADER_COLLATZ": read(facet_shader, 110, 110),
        "SHADER_FARQUHAR": read(facet_shader, 177, 177).replace("lf", ""),
    }.items():
        source = source.replace(f"@{name}@", code.strip())

    workspace = tmp_path_factory.mktemp("facet-depth-native")
    probe = workspace / "depth.cpp"
    binary = workspace / "depth"
    probe.write_text(source, encoding="utf-8")
    subprocess.run([
        os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-ffp-contract=off",
        "-I", str(ENGINE / "shared/physics"), str(probe), "-o", str(binary),
    ], check=True)

    # 把输入样本送入原生程序并按行提取结果。
    def calculate(points):
        stdin = "".join(" ".join(format(value, ".17g") for value in row) + "\n" for row in points)
        result = subprocess.run([str(binary)], input=stdin, text=True, capture_output=True, check=True)
        return np.loadtxt(result.stdout.splitlines(), ndmin=2)

    return calculate


# 局部启用双精度比较衰减导数。
@pytest.fixture(autouse=True)
def float64():
    with jax.experimental.enable_x64():
        yield


# Vcmax25 (umol m-2 s-1), kV, facet centroid height, column top, column height (m).
FACET_CASES = np.array([
    [60, .6396, 5, 5, 4],        # exact top
    [65, .89, 4, 5, 4],          # active interior
    [82, 1.65, 2.6, 5.2, 4.25],  # active interior at nonbinary coordinates
    [33, .4, 1, 5, 4],           # exact bottom
    [45, 1.3, -1, 5, 4],         # lower clamp
    [60, .75, 7, 5, 4],          # upper clamp
    [83, 0, 3.5, 5, 4],          # no attenuation
    [30, .51, 1, 5, 0],          # missing column height
    [0, .65, 3, 5, 4],           # zero capacity
], dtype=np.float32)


# 以面元参数调用冠层深度衰减式。
def _facet(params):
    return depth_decline(*params, variant="fe")


# 核对面元 Vcmax25 与主机及着色器片段的一致性。
def test_facet_values_match_host_and_shader_slices(native):
    relative, cpu_collatz, cpu_farquhar, gpu_collatz, gpu_farquhar = native(FACET_CASES).T
    params = np.column_stack((FACET_CASES[:, :2], relative))
    actual = np.asarray(jax.jit(jax.vmap(_facet))(params))
    expected = np.stack((cpu_collatz, cpu_farquhar, gpu_collatz, gpu_farquhar), axis=1)
    errors = np.abs(actual[:, None] - expected)
    relative_errors = np.divide(errors, expected, out=np.zeros_like(errors), where=expected != 0)
    for reference, rtol in zip(expected.T, (1e-5, 1e-12, 1e-5, 1e-12), strict=True):
        np.testing.assert_allclose(actual, reference, rtol=rtol, atol=0)
    np.testing.assert_array_equal(actual[[0, 5, 6, 7, 8]], FACET_CASES[[0, 5, 6, 7, 8], 0])
    print(f"FacetEB V2 {len(actual)} cases [host Collatz, host Farquhar, shader Collatz, shader Farquhar]")
    print(f"FacetEB max abs {errors.max(axis=0)}; max rel {relative_errors.max(axis=0)}")


# Vcmax25, kV, voxelId.y (integer), setting.scale (m), canopy.height (m).
# Include explicit edge probes below the vegetation grid and at nonpositive height.
VOXEL_CASES = np.array([
    [60, .6396, 0, .5, 2],
    [75, .87, 2, .4, 2.7],
    [67, 1.1, 2, .5, 1.25],    # exact top
    [85, 1.2, 3, 1.5, 3],      # above top
    [44, 1.4, -1, .6, 3.5],    # below bottom clamp
    [52, .9, 0, .4, 0],        # zero height fallback
    [52, .9, 0, .4, -.1],      # negative height fallback
    [43, 0, 0, .45, 2],        # no attenuation
    [0, .7, 0, .45, 2],        # zero capacity
], dtype=np.float32)


# 按体元着色器计算相对深度和衰减后的光合能力。
def _voxel_shader_reference(points, *, m12):
    vcmax, kv, index, scale, hcmax = points.T
    # biochemical.comp:248–261 and biochemical_m12.comp:94–98,150–166.
    # These formula probes hold the other leaf validation fields valid.
    center = (index + np.float32(.5)) * scale
    valid = hcmax > 0
    if m12:
        valid = valid & (vcmax >= 0) & (kv >= 0)
    height_error = hcmax - center
    relative = np.zeros_like(hcmax)
    np.divide(-height_error, hcmax, out=relative, where=valid)
    xl = np.clip(relative, np.float32(-1), np.float32(0))
    return np.stack((xl, vcmax * np.exp(kv * xl)), axis=-1)


# 成对返回体元相对深度和 Vcmax25。
def _voxel(params):
    vcmax, kv, center, canopy = params
    depth = voxel_relative_depth(center, canopy)
    return jnp.stack((depth, depth_decline(vcmax, kv, depth, variant="ve")))


# 检查体元衰减量及不应发生衰减的边界条件。
def test_voxel_values_match_shader_slices(verified_sources):
    vcmax, kv, index, scale, canopy = VOXEL_CASES.astype(np.float64).T
    points = np.column_stack((vcmax, kv, (index + .5) * scale, canopy))
    actual = np.asarray(jax.jit(jax.vmap(_voxel))(points))
    for m12 in (False, True):
        expected = _voxel_shader_reference(VOXEL_CASES, m12=m12)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-7)
        errors = np.abs(actual - expected)
        relative_errors = np.divide(errors, np.abs(expected), out=np.zeros_like(errors), where=expected != 0)
        print(f"VoxelEB V2 {'methods 1/2' if m12 else 'method 0'} {len(actual)} cases [depth, Vcmax25]")
        print(f"VoxelEB max abs {errors.max(axis=0)}; max rel {relative_errors.max(axis=0)}")
    np.testing.assert_array_equal(actual[2:7, 0], [0., 0., -1., 0., 0.])
    np.testing.assert_array_equal(actual[[2, 3, 5, 6, 7, 8], 1], VOXEL_CASES[[2, 3, 5, 6, 7, 8], 0])


# 用中心差分分别检查正向和反向自动微分。
@pytest.mark.parametrize("function,cases", [
    (_facet, [[65, .89, -.25], [82, 1.65, -.61], [60, .75, .45], [45, 1.3, -1.5]]),
    (_voxel, [[60, .6396, .25, 2], [75, .87, 1., 2.7], [85, 1.2, 5.25, 3],
              [44, 1.4, -.3, 3.5], [52, .9, .2, -.1]]),
], ids=["facet", "voxel"])
def test_gradients_match_centered_differences(function, cases):
    points = np.asarray(cases, dtype=np.float64)
    value = jax.jit(jax.vmap(function))
    columns = []
    # Each perturbation stays within its original branch. The kink locations
    # at relative depths -1 and 0 are excluded from centered differences.
    for axis, step in enumerate(1e-5 * np.maximum(np.abs(points), 1.).T):
        offset = np.zeros_like(points)
        offset[:, axis] = step
        delta = np.asarray(value(points + offset) - value(points - offset))
        columns.append(delta / step.reshape((-1,) + (1,) * (delta.ndim - 1)) / 2)
    expected = np.stack(columns, axis=-1)
    for mode, transform in [("forward", jax.jacfwd), ("reverse", jax.jacrev)]:
        actual = np.asarray(jax.jit(jax.vmap(transform(function)))(points))
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)
        np.testing.assert_array_equal(actual[expected == 0], 0.)
        errors = np.abs(actual - expected)
        nonzero = expected != 0
        max_relative = np.max(errors[nonzero] / np.abs(expected[nonzero]))
        assert max_relative <= 1e-5
        print(f"{function.__name__} V3 {mode} {len(points)} cases; max abs {errors.max():.3e}; max rel {max_relative:.3e}")
