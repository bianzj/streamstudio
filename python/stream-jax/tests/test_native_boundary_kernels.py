"""Native parity and local gradients for three StreamJAX boundary kernels."""

from hashlib import sha256
import os
from pathlib import Path
import re
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from streamjax.core.settings import default_settings
from streamjax.forcing.air_state import air_state
from streamjax.optics.soil import tir
from streamjax.storage.sunlit_transfer import apply, sunlit_transfer


ENGINE = Path(__file__).resolve().parents[3] / "models" / "engine"
NATIVE_MAIN = r"""
int main(int argc, char** argv)
{
    if (argc != 2)
        return 1;
    const std::string mode = argv[1];
    std::cout << std::setprecision(17);
    if (mode == "tir") {
        std::string smc, dry, tau, wet;
        while (std::cin >> smc >> dry >> tau >> wet)
            std::cout << soiloptics::tirReflectance(std::stof(dry), std::stof(tau), std::stof(wet), std::stof(smc)) << '\n';
    } else if (mode == "air") {
        Meteo meteo{};
        while (std::cin >> meteo.Ta >> meteo.p >> meteo.ea) {
            std::cout << (double(meteo.Ta) + 273.15) << ' ' << std::max(double(meteo.p), 1.0e-6)
                      << ' ' << nodeAirDensity(meteo) << '\n';
        }
    } else if (mode == "sunlit") {
        std::string from, to;
        vec2 values{};
        while (std::cin >> from >> to >> values.x >> values.y) {
            const auto result = sunlitStateTransfer(values, std::stof(from), std::stof(to));
            std::cout << result.x << ' ' << result.y << '\n';
        }
    } else {
        return 2;
    }
    return std::cin.eof() ? 0 : 3;
}
"""

TIR_CASES = np.array([
    [0.025, .055, .01, -1.], [0.35, .055, .014, -1.], [.25, .055, .014, -1.],
    [.63, .067, .09, .018], [.4, .01, .0, -1.], [.4, .36, .02, .5],
    [.82, .75, .37, .1], [140., .055, .014, -1.],
    [np.inf, .075, .03, .01], [np.nan, .075, .03, .01],
    [.55, np.nan, .03, .01], [.55, np.inf, .03, .01],
    [.55, .075, np.nan, .01], [.55, .075, -np.inf, .01],
    [.55, .075, .03, np.nan], [.55, .075, .03, np.inf],
])
AIR_CELSIUS = np.array([
    [24.5, 1013.25, 19.5], [-18.5, 750.25, 2.5], [45., 900.5, 42.],
    [-68., 930., 1.25], [82., 875., 8.5], [21., 780., -3.], [22., -.5, -.5],
])
SUNLIT_CASES = np.array([
    [.15, .8, 305., 289.], [.9, .4, 317., 284.], [.35, .35, 312., 286.],
    [0., 1., 309., 283.], [1., 0., 311., 287.], [-1., .6, 311., 283.],
    [.8, -1., 308., 291.], [.25, 1.4, 315., 289.],
    [.51, .83, -.008, .003], [np.nan, .8, 303., 285.],
])


# 在边界内核对照期间使用双精度。
@pytest.fixture(autouse=True)
def double_precision():
    with jax.experimental.enable_x64():
        yield


# 构建热红外、湿空气和日照转移参照。
@pytest.fixture(scope="module")
def native(tmp_path_factory):
    # 按模式提取原生片段并核验内容摘要。
    def pinned_fragment(name, pattern, expected):
        match = re.search(pattern, (ENGINE / name).read_text(encoding="utf-8"), re.M)
        assert match and sha256(match[0].encode("utf-8")).hexdigest() == expected, f"Review the extracted native code: {name}"
        return match[0]

    host = pinned_fragment("voxeleb/command.cpp", r"^double nodeAirDensity\(const Meteo& meteo\)\s*\{[^}]*\}",
                           "9dd6fd588e311b24924b748552869ee598b7b757ca63549226af0c32654bc464")
    shader = pinned_fragment("shared/shader/histream/functions.glsl", r"(?s)^vec2 sunlitStateTransfer\([^\n]*\)\s*\{.*?^\}",
                             "3446e272caf9c5f99fb2ad8b40f4fd7284ac0dc422de51530ef8083990116ce8")
    pinned_fragment("shared/shader/histream/global.glsl", r"^#define RHOA .*$",
                    "ebc485a6cfb8e87713df04b636b55feb3674eff29a326e6daa333e9eb95d08c6")
    work = tmp_path_factory.mktemp("native-boundary-kernels")
    source = work / "probe.cpp"
    binary = work / "probe"
    source.write_text(
        '#include "soil_tir_emissivity.h"\n#include <cmath>\n#include <iomanip>\n#include <iostream>\n'
        '#include <string>\nusing std::abs; using std::clamp;\n'
        'struct Meteo { float Ta, p, ea; }; struct vec2 { float x, y; };\n'
        + host + "\n" + re.sub(r"(\d+\.\d+)", r"\1f", shader) + NATIVE_MAIN,
        encoding="utf-8",
    )
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-I", str(ENGINE / "shared/physics"),
                    str(source), "-o", str(binary)], check=True)

    # 运行所选边界内核并按行读取结果。
    def calculate(mode, points):
        inputs = "".join(" ".join(format(v, ".17g") for v in row) + "\n" for row in points)
        result = subprocess.run([str(binary), mode], input=inputs, text=True, capture_output=True, check=True)
        return np.loadtxt(result.stdout.splitlines(), ndmin=2)

    return calculate


# 以面元设置求三维热红外属性。
def _tir(point):
    return tir(*point, variant="hs", settings=default_settings("fe"))


# 按统一顺序提取体元空气状态。
def _air(point):
    return jnp.stack(air_state(*point, variant="ve"))


# 计算并应用受光比例变化对应的状态转移。
def _sunlit(point):
    old, new, bright, shaded = point
    transfer = sunlit_transfer(old, new, variant="ve")
    return jnp.stack(apply(transfer, bright, shaded, variant="ve"))


# 检查前后向雅可比与数值扰动的偏差。
def _check_gradient(fn, point, absolute_tolerance):
    steps = 1e-5 * np.maximum(np.abs(point), 0.01)
    offsets = np.diag(steps)
    batched = jax.jit(jax.vmap(fn))
    difference = (np.asarray(batched(point + offsets)) - np.asarray(batched(point - offsets)))
    jacobian = (difference.reshape((len(point), -1)) / (2 * steps[:, None])).T
    for calculate in (jax.jacfwd, jax.jacrev):
        observed = np.asarray(jax.jit(calculate(fn))(point)).reshape(jacobian.shape)
        np.testing.assert_allclose(observed, jacobian, atol=absolute_tolerance, rtol=1e-5)
        print(f"{fn.__name__} {calculate.__name__} max abs AD-FD {np.max(np.abs(observed - jacobian)):.3e}")


# 对照原生头文件验证热红外结果。
def test_hi_stream_tir_matches_live_native_header(native):
    expected = native("tir", TIR_CASES)[:, 0]
    actual = np.asarray(jax.jit(jax.vmap(_tir))(TIR_CASES))
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=3e-8)
    print(f"TIR maximum native difference {np.max(np.abs(actual - expected)):.3e}")


# 避开不可导转折检查热红外导数。
@pytest.mark.parametrize("point", TIR_CASES[:7])
def test_hi_stream_tir_jacobians_away_from_kinks(point):
    _check_gradient(_tir, point, 2e-8)


# 比较体元湿空气状态与主机参照。
def test_voxel_air_state_matches_host_native(native):
    inputs = AIR_CELSIUS + np.array([273.15, 0., 0.])
    actual = np.asarray(jax.jit(jax.vmap(_air))(inputs))
    expected = native("air", AIR_CELSIUS)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-15)
    print(f"air state maximum native density difference {np.max(np.abs(actual[:, 2] - expected[:, 2])):.3e}")


# 核对湿润与限幅分支的空气状态偏导。
@pytest.mark.parametrize("celsius", AIR_CELSIUS[[0, 1, 5, 6]])
def test_voxel_air_state_jacobians_in_wet_and_clamped_branches(celsius):
    _check_gradient(_air, celsius + np.array([273.15, 0., 0.]), 1e-10)


# 核对受光状态转移及历史守恒。
def test_voxel_sunlit_transfer_matches_shader_slice_and_conserves_history(native):
    actual = np.asarray(jax.jit(jax.vmap(_sunlit))(SUNLIT_CASES))
    expected = native("sunlit", SUNLIT_CASES)
    np.testing.assert_allclose(actual, expected, rtol=2e-7, atol=1e-9)
    valid = np.isfinite(SUNLIT_CASES[:, 0]) & (SUNLIT_CASES[:, 0] >= 0)
    old, new = np.clip(SUNLIT_CASES[valid, :2].T, 0., 1.)
    stored = SUNLIT_CASES[valid, 2:]
    moved = actual[valid]
    np.testing.assert_allclose(new * moved[:, 0] + (1 - new) * moved[:, 1],
                              old * stored[:, 0] + (1 - old) * stored[:, 1], rtol=0, atol=1e-12)
    print(f"sunlit history maximum shader difference {np.max(np.abs(actual - expected)):.3e}")


# 验证双向面积转移及重置分支的导数。
@pytest.mark.parametrize("point", SUNLIT_CASES[[0, 1, 5, 8]])
def test_voxel_sunlit_transfer_jacobians_in_both_directions_and_reset(point):
    _check_gradient(_sunlit, point, 5e-8)
