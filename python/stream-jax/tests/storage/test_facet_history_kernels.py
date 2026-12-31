"""Native and differentiable checks for FacetEB thermal history."""

import os
from pathlib import Path
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from streamjax.storage.lumped_body import lumped_body
from streamjax.storage.soil import column
from streamjax.storage.sunlit_transfer import apply, sunlit_transfer


PHYSICS = Path(__file__).resolve().parents[4] / "models" / "engine" / "shared" / "physics"
NATIVE_SOURCE = r"""
#include "energyphysics.h"
#include "lumpedthermal.h"
#include <iomanip>
#include <iostream>
#include <string>

int main(int argc, char** argv)
{
    if (argc != 2)
        return 1;
    const std::string mode = argv[1];
    std::cout << std::setprecision(17);
    if (mode == "lumped") {
        facetphysics::LumpedThermalParameters p;
        double previous, skin, air, dt, begin;
        while (std::cin >> p.capacityJPerK >> p.conductanceWPerK >> p.airConductanceWPerK
                        >> p.powerW >> p.startSeconds >> p.stopSeconds >> previous >> skin
                        >> air >> dt >> begin) {
            const auto value = facetphysics::solveLumpedCore(p, previous, skin, air, dt, begin);
            std::cout << value.temperatureK << ' ' << value.powerW << ' ' << value.conductedW << ' '
                      << value.airLossW << ' ' << value.storageW << ' ' << value.residualW << '\n';
        }
    } else if (mode == "soil") {
        facetphysics::SoilProfile previous;
        double bottom, conductivity, capacity, dt, surface;
        while (std::cin >> bottom >> conductivity >> capacity >> dt >> surface) {
            for (auto& layer : previous)
                if (!(std::cin >> layer))
                    return 4;
            const auto response = facetphysics::soilResponse(previous, bottom, conductivity, capacity, dt);
            std::cout << response.conductance << ' ' << response.fluxSlope() << ' ' << response.flux(surface);
            for (const auto temperature : response.profile(surface))
                std::cout << ' ' << temperature;
            for (const auto offset : response.offset)
                std::cout << ' ' << offset;
            for (const auto slope : response.slope)
                std::cout << ' ' << slope;
            std::cout << '\n';
        }
    } else if (mode == "sunlit") {
        double oldFraction, newFraction, sunlit, shaded;
        while (std::cin >> oldFraction >> newFraction >> sunlit >> shaded) {
            const auto transfer = facetphysics::sunlitStateTransfer(oldFraction, newFraction);
            facetphysics::applySunlitStateTransfer(transfer, sunlit, shaded);
            std::cout << transfer.target << ' ' << transfer.keep << ' ' << transfer.take << ' '
                      << sunlit << ' ' << shaded << '\n';
        }
    } else {
        return 2;
    }
    return std::cin.eof() ? 0 : 3;
}
"""

# Capacity, skin conductance, air conductance, rated power, heating-window start
# and stop, previous/skin/air temperatures, step duration, and step start.
LUMPED_CASES = np.array([
    [120_000, 14, 7.8, 6000, 120, 1200, 304, 296, 288, 180, 20],
    [220_000, 21, 9, 3500, 120, 1200, 302, 299, 291, 120, 600],
    [360_000, 9, 6, 9000, 120, 1200, 299, 305, 297, 150, 1100],
    [48_000, 10, 4, 1400, 120, 1200, 291, 298, 289, 300, 1300],
])
# Bottom temperature, conductivity, volumetric capacity, duration, surface
# temperature, and twelve prior temperatures from shallow to deep.
SOIL_CASES = np.stack([
    np.r_[284., .95, 1.8e6, 1200., 310., np.linspace(298., 285., 12)],
    np.r_[294., 1.85, 2.3e6, 3600., 285., np.linspace(287., 294., 12)],
    np.r_[295., 1.2, 2.0e6, 900., 295., np.full(12, 295.)],
])
SUNLIT_CASES = np.array([
    [.2, .7, 310, 292], [.8, .35, 307, 287], [.4, .4, 310, 290],
    [0., 1., 300, 295], [1., 0., 311, 285], [-.2, -.1, 310, 290],
    [-.2, .3, 301, 289], [.7, 1.2, 308, 292],
])


# 在热历史对照期间启用双精度。
@pytest.fixture(autouse=True)
def double_precision():
    with jax.experimental.enable_x64():
        yield


# 准备面元热历史原生内核调用器。
@pytest.fixture(scope="module")
def native(tmp_path_factory):
    workspace = tmp_path_factory.mktemp("facet-history-native")
    source = workspace / "probe.cpp"
    binary = workspace / "probe"
    source.write_text(NATIVE_SOURCE, encoding="utf-8")
    subprocess.run([
        os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-I", str(PHYSICS),
        str(source), "-o", str(binary),
    ], check=True)

    # 将原生样本输出按行还原为矩阵。
    def calculate(mode, points):
        inputs = "".join(" ".join(format(item, ".17g") for item in point) + "\n" for point in points)
        result = subprocess.run([str(binary), mode], input=inputs, text=True,
                                capture_output=True, check=True)
        return np.loadtxt(result.stdout.splitlines(), ndmin=2)

    return calculate


# 打包集中热容体的温度与热量平衡项。
def _lumped(params):
    return jnp.stack(lumped_body(*params))


# 组合土柱通量、剖面、偏移量与温度斜率。
def _soil(params):
    bottom, conductivity, capacity, dt, surface = params[:5]
    response = column(params[5:], bottom, conductivity, capacity, dt)
    summary = jnp.stack((response.conductance, response.flux_slope(), response.flux(surface)))
    return jnp.concatenate((summary, response.profile(surface), response.offset, response.slope))


# 同时返回状态转移系数和转移后的两侧值。
def _sunlit(params):
    previous, current, sunlit, shaded = params
    transfer = sunlit_transfer(previous, current)
    return jnp.stack((*transfer, *apply(transfer, sunlit, shaded)))


# 由原生正负扰动结果求中心差分。
def _native_difference(native, mode, point, steps):
    offsets = np.diag(steps)
    upper = native(mode, point + offsets)
    lower = native(mode, point - offsets)
    return ((upper - lower) / (2 * steps[:, None])).T


# 比较自动微分与原生差分并报告最大误差。
def _check_derivatives(fn, point, expected, absolute_tolerance):
    forward = jax.jit(jax.jacfwd(fn))(point)
    reverse = jax.jit(jax.jacrev(fn))(point)
    np.testing.assert_allclose(forward, expected, rtol=1e-5, atol=absolute_tolerance)
    np.testing.assert_allclose(reverse, expected, rtol=1e-5, atol=absolute_tolerance)
    print(f"{fn.__name__}: max absolute AD vs native FD {np.max(np.abs(forward - expected)):.3e}")


# 核查集中热容体的原生量值和能量闭合。
def test_lumped_body_matches_native_and_closes_energy(native):
    expected = native("lumped", LUMPED_CASES)
    actual = np.asarray(jax.jit(jax.vmap(_lumped))(LUMPED_CASES))
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=2e-9)
    np.testing.assert_allclose(actual[:, 1], [8000 / 3, 3500, 6000, 0], atol=1e-12, rtol=0)
    np.testing.assert_allclose(actual[:, -1], 0, atol=2e-9, rtol=0)
    print(f"lumped max value difference {np.max(np.abs(actual - expected)):.3e}")


# 用原生差分验证体内换热偏导。
@pytest.mark.parametrize("point", LUMPED_CASES, ids=["partial-start", "fully-on", "partial-stop", "fully-off"])
def test_lumped_body_gradients_match_native_finite_difference(native, point):
    steps = 1e-5 * np.maximum(np.abs(point), 1.)
    expected = _native_difference(native, "lumped", point, steps)
    _check_derivatives(_lumped, point, expected, absolute_tolerance=2e-6)


# 核对土柱温度的仿射响应。
def test_soil_column_matches_native_affine_response(native):
    expected = native("soil", SOIL_CASES)
    actual = np.asarray(jax.jit(jax.vmap(_soil))(SOIL_CASES))
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=2e-10)
    np.testing.assert_allclose(actual[-1, 3:15], 295., rtol=0, atol=1e-12)
    np.testing.assert_allclose(actual[-1, 2], 0., rtol=0, atol=2e-10)
    print(f"soil column max value difference {np.max(np.abs(actual - expected)):.3e}")


# 检查土柱剖面及响应系数的导数。
@pytest.mark.parametrize("point", SOIL_CASES, ids=["warming", "cooling", "isothermal"])
def test_soil_column_gradients_match_native_finite_difference(native, point):
    steps = 2e-5 * np.maximum(np.abs(point), 1.)
    expected = _native_difference(native, "soil", point, steps)
    _check_derivatives(_soil, point, expected, absolute_tolerance=3e-7)


# 核对受光面积转移与加权状态守恒。
def test_sunlit_transfer_matches_native_and_conserves_state(native):
    expected = native("sunlit", SUNLIT_CASES)
    actual = np.asarray(jax.jit(jax.vmap(_sunlit))(SUNLIT_CASES))
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-13)
    old_fraction, new_fraction = np.clip(SUNLIT_CASES[:, :2], 0., 1.).T
    old = old_fraction * SUNLIT_CASES[:, 2] + (1 - old_fraction) * SUNLIT_CASES[:, 3]
    new = new_fraction * actual[:, 3] + (1 - new_fraction) * actual[:, 4]
    np.testing.assert_allclose(new, old, atol=1e-12, rtol=0)
    print(f"sunlit max value difference {np.max(np.abs(actual - expected)):.3e}")


# 验证面积转移系数及状态值的梯度。
@pytest.mark.parametrize("point", SUNLIT_CASES[:2], ids=["to-sunlit", "to-shaded"])
def test_sunlit_transfer_gradients_match_native_finite_difference(native, point):
    steps = 1e-6 * np.maximum(np.abs(point), 1.)
    expected = _native_difference(native, "sunlit", point, steps)
    _check_derivatives(_sunlit, point, expected, absolute_tolerance=5e-8)


# 份额相等或非有限时不转移历史。
def test_sunlit_transfer_noop_at_equal_or_nonfinite_fractions():
    for fraction in (.25, np.nan, np.inf):
        np.testing.assert_array_equal(_sunlit(jnp.array([.25, fraction, 310., 290.])),
                                      [-1., 1., 0., 310., 290.])
