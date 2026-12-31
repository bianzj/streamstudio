"""Check the FacetEB MOST and inverse Obukhov kernels against native double precision."""

import os
from pathlib import Path
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from streamjax.aero.resistance import Aero
from streamjax.aero.stability import inverse_obukhov, phi_h, psi_h, psi_m


NATIVE_PHYSICS = Path(__file__).resolve().parents[4] / "models" / "engine" / "shared" / "physics"
NATIVE_PROBE = """
#include "energyphysics.h"
#include <iomanip>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    std::cout << std::setprecision(17);
    const std::string mode(argv[1]);
    if (mode == "most") {
        double zeta;
        while (std::cin >> zeta) {
            std::cout << facetphysics::psiM(zeta) << ' '
                      << facetphysics::psiH(zeta) << ' '
                      << facetphysics::phiH(zeta) << '\\n';
        }
    } else if (mode == "inverse_obukhov") {
        double heat, density, temperature;
        facetphysics::Aerodynamics aero;
        while (std::cin >> heat >> density >> temperature
                        >> aero.frictionVelocity >> aero.effectiveHeight) {
            std::cout << facetphysics::inverseObukhov(heat, density, temperature, aero) << '\\n';
        }
    } else {
        return 2;
    }
    return std::cin.eof() ? 0 : 3;
}
"""
MOST_ZETA = np.array([-6.0, -5.0, -4.5, -2.0, -0.3, -0.015, 0.0, 0.025, 0.4, 0.9, 1.0, 1.2])
# Columns are sensible heat (W m^-2), density (kg m^-3), temperature (K),
# friction velocity (m s^-1), and effective height (m).
INVERSE_POINTS = np.array([
    [-800.0, 1.15, 294.0, 0.22, 3.2],  # zeta above the stable bound
    [-80.0, 1.15, 294.0, 0.22, 3.2],
    [0.0, 1.15, 294.0, 0.22, 3.2],
    [160.0, 1.15, 294.0, 0.22, 3.2],
    [2400.0, 1.15, 294.0, 0.22, 3.2],  # zeta below the unstable bound
])


# 在稳定度对照期间启用双精度。
@pytest.fixture(autouse=True)
def double_precision():
    with jax.experimental.enable_x64():
        yield


# 准备原生 MOST 和逆长度参照接口。
@pytest.fixture(scope="module")
def native(tmp_path_factory):
    directory = tmp_path_factory.mktemp("facet-stability-native")
    source = directory / "probe.cpp"
    binary = directory / "probe"
    source.write_text(NATIVE_PROBE, encoding="utf-8")
    subprocess.run([
        os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-I", str(NATIVE_PHYSICS),
        str(source), "-o", str(binary),
    ], check=True)

    # 将原生输出按测试点分行。
    def call(mode, points):
        result = subprocess.run(
            [str(binary), mode],
            input="\n".join(" ".join(format(value, ".17g") for value in row) for row in points),
            text=True, capture_output=True, check=True,
        )
        return np.fromstring(result.stdout, sep=" ").reshape((len(points), -1))

    return call


# 同步提取动量、热量积分和局部梯度修正。
def _most(zeta):
    return jnp.stack((psi_m(zeta, variant="fe"), psi_h(zeta, variant="fe"), phi_h(zeta, variant="fe")))


# 按测试点组装摩擦速度与高度后求逆长度。
def _inverse_obukhov(point):
    heat, density, temperature, ustar, height = point
    return inverse_obukhov(heat, density, temperature, Aero(0.0, 0.0, ustar, height), variant="fe")


# 核对三项 MOST 修正的原生数值。
def test_most_matches_native_values(native):
    actual = jax.jit(jax.vmap(_most))(MOST_ZETA)
    expected = native("most", MOST_ZETA[:, None])
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=2e-15)


# 用原生中心差分检验光滑区的梯度。
@pytest.mark.parametrize("zeta", [-4.5, -2.0, -0.3, -0.015, 0.025, 0.4, 0.9])
def test_most_interior_gradient_matches_native_centered_difference(native, zeta):
    step = 1e-6
    lower, upper = native("most", np.array([[zeta - step], [zeta + step]]))
    expected = (upper - lower) / (2 * step)
    np.testing.assert_allclose(jax.jacfwd(_most)(zeta), expected, rtol=1e-5)
    np.testing.assert_allclose(jax.jacrev(_most)(zeta), expected, rtol=1e-5)


# 中性点恰取稳定侧斜率。
def test_most_neutral_uses_stable_side_derivative(native):
    step = 1e-6
    far_left, left, at, right, far_right = native(
        "most", np.array([[-2 * step], [-step], [0.0], [step], [2 * step]]),
    )
    left_derivative = (3 * at - 4 * left + far_left) / (2 * step)
    right_derivative = (-3 * at + 4 * right - far_right) / (2 * step)
    np.testing.assert_allclose(left_derivative, [-4.0, -8.0, 8.0], rtol=1e-5)
    np.testing.assert_allclose(right_derivative, [-5.0, -5.0, 5.0], rtol=1e-5)
    # The zeta >= 0 predicate selects the stable slope at the kink.
    np.testing.assert_array_equal(jax.jacfwd(_most)(0.0), [-5.0, -5.0, 5.0])
    np.testing.assert_array_equal(jax.jacrev(_most)(0.0), [-5.0, -5.0, 5.0])


# 限幅平台上的三个修正量导数均应为零。
@pytest.mark.parametrize("zeta", [-6.0, 1.2])
def test_most_clamped_plateau_has_zero_gradient(zeta):
    np.testing.assert_array_equal(jax.jacfwd(_most)(zeta), np.zeros(3))
    np.testing.assert_array_equal(jax.jacrev(_most)(zeta), np.zeros(3))


# 限幅端点的导数取两侧斜率中点。
@pytest.mark.parametrize("zeta", [-5.0, 1.0])
def test_most_clamp_endpoint_uses_midpoint_of_one_sided_slopes(native, zeta):
    step = 1e-6
    lower, upper = native("most", np.array([[zeta - step], [zeta + step]]))
    # At a clip tie, JAX assigns half the interior slope. The symmetric
    # difference tends to that midpoint because the exterior slope is zero.
    midpoint = (upper - lower) / (2 * step)
    np.testing.assert_allclose(jax.jacfwd(_most)(zeta), midpoint, rtol=1e-5)
    np.testing.assert_allclose(jax.jacrev(_most)(zeta), midpoint, rtol=1e-5)


# 对照原生逆奥布霍夫长度。
def test_inverse_obukhov_matches_native_values(native):
    actual = jax.jit(jax.vmap(_inverse_obukhov))(INVERSE_POINTS)
    expected = native("inverse_obukhov", INVERSE_POINTS)[:, 0]
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=2e-15)


# 检查逆长度对输入的导数与原生扰动结果。
@pytest.mark.parametrize("point", INVERSE_POINTS, ids=[
    "stable-clamp", "stable-interior", "neutral", "unstable-interior", "unstable-clamp",
])
def test_inverse_obukhov_gradient_matches_native_centered_difference(native, point):
    steps = 1e-5 * np.maximum(np.abs(point), 1.0)
    offsets = np.diag(steps)
    upper = native("inverse_obukhov", point + offsets)[:, 0]
    lower = native("inverse_obukhov", point - offsets)[:, 0]
    expected = (upper - lower) / (2 * steps)

    forward = jax.jacfwd(_inverse_obukhov)(point)
    reverse = jax.grad(_inverse_obukhov)(point)
    np.testing.assert_allclose(forward, expected, rtol=1e-5, atol=5e-12)
    np.testing.assert_allclose(reverse, expected, rtol=1e-5, atol=5e-12)


# 稳定度参数饱和时逆长度仍应依赖高度。
@pytest.mark.parametrize(("point", "bound"), [(INVERSE_POINTS[0], 1.0), (INVERSE_POINTS[-1], -5.0)])
def test_inverse_obukhov_saturated_zeta_retains_height_dependence(point, bound):
    height = point[-1]
    assert _inverse_obukhov(point) == bound / height
    # With zeta saturated, 1/L = bound / height still depends on height.
    expected = [0.0, 0.0, 0.0, 0.0, -bound / height**2]
    np.testing.assert_allclose(jax.grad(_inverse_obukhov)(point), expected, rtol=1e-12, atol=0)


# 检验限幅点高度导数的双侧平均规则。
@pytest.mark.parametrize(("heat", "height", "bound"), [(-251.0, 0.5, 1.0), (251.0, 2.5, -5.0)])
def test_inverse_obukhov_at_clamp_uses_midpoint_height_derivative(native, heat, height, bound):
    # Dyadic scales of kappa*g and cp make the raw inverse exactly +/-2
    # in binary64 before multiplication by the chosen effective height.
    point = np.array([heat, (0.4 * 9.80665) / 4.0, 256.0, 0.125, height])
    step = 1e-6
    offset = np.array([0.0, 0.0, 0.0, 0.0, step])
    lower, at, upper = native("inverse_obukhov", np.stack((point - offset, point, point + offset)))[:, 0]
    assert at == _inverse_obukhov(point) == bound / height
    midpoint = -bound / (2 * height**2)
    np.testing.assert_allclose((upper - lower) / (2 * step), midpoint, rtol=1e-5)
    np.testing.assert_allclose(jax.jacfwd(_inverse_obukhov)(point)[-1], midpoint, rtol=1e-12)
    np.testing.assert_allclose(jax.grad(_inverse_obukhov)(point)[-1], midpoint, rtol=1e-12)
