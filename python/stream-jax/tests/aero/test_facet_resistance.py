"""FacetEB resistances against the native header and centered differences.

2026-12-08 公式统一（规范 §1.2–1.5、§1.10）：energyphysics.h aerodynamics 已改为共用库（Garratt φ*、Yang kB⁻¹、
地面面积网络、smoothstep(LAI/0.5) 过渡），对照仍是编译原生头文件；Kondo–Ishida groundExchange 已删除，相应测试删除。
"""

import os
from pathlib import Path
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from streamjax.aero.resistance import canopy


NATIVE_PHYSICS = Path(__file__).resolve().parents[4] / "models" / "engine" / "shared" / "physics"
NATIVE_PROBE = """
#include "energyphysics.h"
#include <iomanip>
#include <iostream>
#include <string_view>

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    std::cout << std::setprecision(17);
    if (std::string_view(argv[1]) == "canopy") {
        double reference, wind, height, lai, width, inverse;
        while (std::cin >> reference >> wind >> height >> lai >> width >> inverse) {
            const auto a = facetphysics::aerodynamics(reference, wind, height, lai, width, inverse);
            std::cout << a.leafResistance << ' ' << a.soilResistance << ' '
                      << a.frictionVelocity << ' ' << a.effectiveHeight << '\\n';
        }
    } else {
        return 2;
    }
    return std::cin.eof() ? 0 : 3;
}
"""

# Columns are reference height, wind, canopy height, LAI, leaf width, and 1/L.
CANOPY_INTERIORS = {
    "bare-unstable": [10.0, 2.0, 2.0, -0.1, 0.06, -0.12],
    "bare-stable-wind-height-floor": [1.0, 0.01, 0.0, -0.1, 0.06, 0.1],
    "sparse-unstable-width-floor": [15.0, 1.2, 4.0, 0.004, 0.00005, -0.06],
    "sparse-stable": [4.0, 0.6, 1.8, 0.006, 0.02, 0.05],
    "canopy-raupach-inverse-sqrt": [9.0, 1.1, 3.0, 0.2, 0.03, 0.06],
    "canopy-above-sublayer": [17.0, 2.0, 4.0, 3.0, 0.06, -0.08],
    "canopy-within-sublayer": [9.0, 1.6, 5.0, 2.5, 0.04, 0.07],
    "canopy-reference-margin": [4.0, 1.0, 4.5, 4.0, 0.05, -0.1],
    "canopy-stable-zeta-clamp": [19.0, 1.0, 4.0, 2.0, 0.04, 0.5],
    "canopy-unstable-zeta-clamp": [18.0, 1.0, 4.0, 2.0, 0.04, -1.0],
}
CANOPY_EDGES = [
    [10.0, 2.0, 2.0, 0.0, 0.06, -0.12],   # zero LAI selects bare ground
    [10.0, 2.0, 0.01, 2.0, 0.06, -0.12],  # minimum height selects bare ground
    [10.0, 2.0, 2.0, 0.01, 0.06, -0.12],  # sparse cutoff retains bare soil path
    [10.0, 2.0, 2.0, 0.011, 0.06, -0.12],
    [10.0, 2.0, 4.0, 2.0, 0.06, 0.0],    # at sublayer top and neutral
    [1e5, 0.01, 0.0, -0.1, 0.06, 5.0],    # friction velocity floor (synthetic)
    [2.0, 500.0, 0.0, 0.0, 0.06, 0.0],    # bulk resistance floor
]
# 在用例作用域启用 JAX 双精度。
@pytest.fixture(autouse=True)
def double_precision():
    with jax.experimental.enable_x64():
        yield


# 构建面元阻抗原生参照并返回调用接口。
@pytest.fixture(scope="module")
def native(tmp_path_factory):
    directory = tmp_path_factory.mktemp("facet-resistance-native")
    source = directory / "probe.cpp"
    binary = directory / "probe"
    source.write_text(NATIVE_PROBE, encoding="utf-8")
    subprocess.run([
        os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-I", str(NATIVE_PHYSICS),
        str(source), "-o", str(binary),
    ], check=True)

    # 每个测试点读取四个阻抗参照量。
    def call(mode, points):
        result = subprocess.run(
            [str(binary), mode],
            input="\n".join(" ".join(format(value, ".17g") for value in row) for row in points),
            text=True, capture_output=True, check=True,
        )
        return np.fromstring(result.stdout, sep=" ").reshape((len(points), 4))

    return call


# 把面元冠层交换结果堆叠为可求导向量。
def _canopy(point):
    return jnp.stack(canopy(*point, variant="fe"))


# 沿各输入轴作对称扰动并转为输出优先的雅可比。
def _centered(fun, point, scales):
    steps = 1e-5 * np.maximum(np.abs(point), scales)
    offsets = np.diag(steps)
    return ((jax.vmap(fun)(point + offsets) - jax.vmap(fun)(point - offsets)) / (2 * steps[:, None])).T


# 同时核对正向与反向自动微分。
def _check_gradient(fun, point, scales, *, atol):
    fun = jax.jit(fun)
    expected = _centered(fun, point, scales)
    for transform in (jax.jacfwd, jax.jacrev):
        np.testing.assert_allclose(transform(fun)(point), expected, rtol=1e-5, atol=atol)


# 对照原生冠层及整体阻抗值。
def test_facet_canopy_and_bulk_match_native_values(native):
    points = np.array([*CANOPY_INTERIORS.values(), *CANOPY_EDGES])
    expected = native("canopy", points)
    actual = np.asarray(jax.jit(jax.vmap(_canopy))(points))
    # Native leaf/soil resistances are float; u* and effective height are double.
    np.testing.assert_allclose(actual[:, :2], expected[:, :2], rtol=1e-5, atol=0)
    np.testing.assert_allclose(actual[:, 2:], expected[:, 2:], rtol=1e-12, atol=0)


# 在分支内部用中心差分核对阻抗导数。
@pytest.mark.parametrize("case", CANOPY_INTERIORS)
def test_facet_canopy_and_bulk_interior_jacobians(case):
    point = np.asarray(CANOPY_INTERIORS[case])
    _check_gradient(_canopy, point, (1.0, 0.1, 0.1, 0.02, 0.01, 0.01), atol=1e-7)


# 比较稀疏冠层切换点两侧的阻抗连续性。
def test_facet_sparse_transition_is_continuous():
    # 2026-12-08 公式统一（规范 §1.4）：0 < LAI < 0.5 的土壤阻抗、u*、有效高度按 smoothstep(LAI/0.5) 连续过渡（原 LAI ≤ 0.01 硬切换）
    point = np.array([10.0, 2.0, 2.0, 0.01, 0.06, -0.12])
    step = np.array([0.0, 0.0, 0.0, 1e-7, 0.0, 0.0])
    np.testing.assert_allclose(_canopy(point + step)[1:], _canopy(point - step)[1:], rtol=1e-5)

# 检查中性层结的有限切向值和两侧邻域导数。
def test_facet_neutral_inverse_length_tangent_is_finite_and_one_sided_nearby():
    # 2026-12-08 公式统一：ψ、φ*、Kh 来自共用库，各自在 ζ = 0 取不同侧的分支，恰在中性处的 AD 切线是各项单侧导数的
    # 组合（不再整体等于稳定侧）；只要求有限，并在中性两侧附近与单侧差分一致。
    point = np.array([15.0, 2.0, 4.0, 3.0, 0.06, 0.0])
    for transform in (jax.jacfwd, jax.jacrev):
        assert np.all(np.isfinite(transform(_canopy)(point)))
    step = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1e-7])
    for offset in (1e-4, -1e-4):
        near = point + np.array([0.0, 0.0, 0.0, 0.0, 0.0, offset])
        centered = (_canopy(near + step) - _canopy(near - step)) / (2 * step[-1])
        for transform in (jax.jacfwd, jax.jacrev):
            np.testing.assert_allclose(transform(_canopy)(near)[:, -1], centered, rtol=1e-5, atol=1e-6)


# 裸地气柱不应对未启用的叶面积指数产生灵敏度。
def test_facet_bare_column_jacobian_ignores_inactive_canopy_lai():
    # A sub-threshold height selects bare soil for any foliage input. A large
    # value in the unused LAI slot must not overflow a float32 canopy tangent.
    with jax.experimental.enable_x64(False):
        point = jnp.array([15.0, 2.0, 0.0, 200.0, 0.06, -0.12], dtype=jnp.float32)
        bare = point.at[3].set(0.0)
        np.testing.assert_array_equal(_canopy(point), _canopy(bare))
        for transform in (jax.jacfwd, jax.jacrev):
            derivative = transform(jax.jit(_canopy))
            np.testing.assert_allclose(derivative(point), derivative(bare), rtol=0, atol=0, equal_nan=False)
