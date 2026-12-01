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
NATIVE_SLICES = {
    "voxeleb/command.cpp": "b9f271bc62f9a83df113d3e22450eb2b22cd99c36d64f010a672c8ac2364cd9b",
    "shared/shader/histream/functions.glsl": "2d8f8f967b54aaa9fa9dfb9771677de5709742ffc505dd2743a2c314ab83a7ba",
    "shared/shader/histream/global.glsl": "d94d8340df2abfedeea85376a03ffe82e0986f8c2c3023b7783f49bf29fa6bdd",
}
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
    [0.025, .055, .01, -1.], [0.35, .055, .014, -1.], [35., .055, .014, -1.],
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


@pytest.fixture(autouse=True)
def double_precision():
    with jax.experimental.enable_x64():
        yield


@pytest.fixture(scope="module")
def native(tmp_path_factory):
    sources = {}
    for name, expected in NATIVE_SLICES.items():
        source = (ENGINE / name).read_bytes()
        assert sha256(source).hexdigest() == expected, f"Review the extracted native code: {name}"
        sources[name] = source.decode("utf-8")
    host = re.search(r"^double nodeAirDensity\(const Meteo& meteo\)\s*\{[^}]*\}", sources["voxeleb/command.cpp"], re.M)
    shader = re.search(r"^vec2 sunlitStateTransfer\([^\n]*\)\s*\{.*?^\}",
                       sources["shared/shader/histream/functions.glsl"], re.S | re.M)
    assert host and shader
    work = tmp_path_factory.mktemp("native-boundary-kernels")
    source = work / "probe.cpp"
    binary = work / "probe"
    source.write_text(
        '#include "soil_tir_emissivity.h"\n#include <cmath>\n#include <iomanip>\n#include <iostream>\n'
        '#include <string>\nusing std::abs; using std::clamp;\n'
        'struct Meteo { float Ta, p, ea; }; struct vec2 { float x, y; };\n'
        + host.group() + "\n" + re.sub(r"(\d+\.\d+)", r"\1f", shader.group()) + NATIVE_MAIN,
        encoding="utf-8",
    )
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-I", str(ENGINE / "shared/physics"),
                    str(source), "-o", str(binary)], check=True)

    def calculate(mode, points):
        inputs = "".join(" ".join(format(v, ".17g") for v in row) + "\n" for row in points)
        result = subprocess.run([str(binary), mode], input=inputs, text=True, capture_output=True, check=True)
        return np.loadtxt(result.stdout.splitlines(), ndmin=2)

    return calculate


def _tir(point):
    return tir(*point, variant="hs", settings=default_settings("fe"))


def _air(point):
    return jnp.stack(air_state(*point, variant="ve"))


def _sunlit(point):
    old, new, bright, shaded = point
    transfer = sunlit_transfer(old, new, variant="ve")
    return jnp.stack(apply(transfer, bright, shaded, variant="ve"))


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


def test_hi_stream_tir_matches_live_native_header(native):
    expected = native("tir", TIR_CASES)[:, 0]
    actual = np.asarray(jax.jit(jax.vmap(_tir))(TIR_CASES))
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=3e-8)
    print(f"TIR maximum native difference {np.max(np.abs(actual - expected)):.3e}")


@pytest.mark.parametrize("point", TIR_CASES[:7])
def test_hi_stream_tir_jacobians_away_from_kinks(point):
    _check_gradient(_tir, point, 2e-8)


def test_voxel_air_state_matches_host_native(native):
    inputs = AIR_CELSIUS + np.array([273.15, 0., 0.])
    actual = np.asarray(jax.jit(jax.vmap(_air))(inputs))
    expected = native("air", AIR_CELSIUS)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-15)
    print(f"air state maximum native density difference {np.max(np.abs(actual[:, 2] - expected[:, 2])):.3e}")


@pytest.mark.parametrize("celsius", AIR_CELSIUS[[0, 1, 5, 6]])
def test_voxel_air_state_jacobians_in_wet_and_clamped_branches(celsius):
    _check_gradient(_air, celsius + np.array([273.15, 0., 0.]), 1e-10)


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


@pytest.mark.parametrize("point", SUNLIT_CASES[[0, 1, 5, 8]])
def test_voxel_sunlit_transfer_jacobians_in_both_directions_and_reset(point):
    _check_gradient(_sunlit, point, 5e-8)
