"""FacetEB Hapke albedo and emissivity against the native float32 tables."""

from hashlib import sha256
import os
from pathlib import Path
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from streamjax.optics.hapke import hapke, hapke_energy_reflectance


# 构建面元 Hapke 单精度查表参照。
@pytest.fixture(scope="module")
def native(tmp_path_factory):
    path = Path(__file__).resolve().parents[4] / "models/engine/shared/physics/facetrtcore.cpp"
    text = path.read_text(encoding="utf-8")
    assert sha256(text.encode()).hexdigest() == "70ed9bab53350e2dad740fa711de52b03efbcc34f0859f78e1f9856098028463"
    lines = text.splitlines()
    ranges = ((172, 172), (969, 1016), (1045, 1216), (1280, 1290))
    kernels = "\n".join("\n".join(lines[start - 1:end]) for start, end in ranges)
    driver = r"""
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>
using std::size_t;
""" + kernels + r"""
int main() {
    float base, angle, beam, sky, strength;
    std::cout << std::setprecision(17);
    while (std::cin >> base >> angle >> beam >> sky >> strength) {
        const float cosine = std::cos(angle * kPi / 180.f);
        std::cout << infraredHapkeImageEmissivity(base, cosine, strength) << ' '
                  << backgroundHapkeEnergyReflectance(base, cosine, beam, sky, strength) << '\n';
    }
}
"""
    build = tmp_path_factory.mktemp("facet-hapke")
    source, binary = build / "driver.cpp", build / "driver"
    source.write_text(driver, encoding="utf-8")
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", str(source), "-o", str(binary)], check=True)

    # 运行材料及角度样本，输出按样本成行。
    def run(values):
        rows = "".join(" ".join(map(str, row)) + "\n" for row in values)
        output = subprocess.check_output([binary], input=rows, text=True)
        return np.loadtxt(output.splitlines(), ndmin=2)

    return run


# 整理热响应与反射响应供联合核对。
def _outputs(p):
    base, angle, beam, sky, strength = p
    thermal = hapke(angle, base, strength=strength, variant="fe")
    reflected = hapke_energy_reflectance(base, jnp.cos(jnp.deg2rad(angle)), beam, sky, strength)
    return jnp.array([thermal, reflected])


# 检查边界与日照条件下的原生 Hapke 结果。
def test_facet_hapke_matches_native_bounds_and_daylight(native):
    cases = np.array([[base, angle, beam, sky, strength]
                      for base in (0., .027, .164, .45, .811, .954, 1.02)
                      for angle in (0., 17.3, 41.7, 74.3, 89.8, 105.)
                      for beam, sky in ((0., 0.), (0., 50.), (320., 75.), (440., 0.))
                      for strength in (0., .44, 1.)])
    expected = native(cases)
    with jax.experimental.enable_x64():
        actual = jax.jit(jax.vmap(_outputs))(cases)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=3e-7)


# 核对材料、观测角和辐射驱动的局部导数。
@pytest.mark.parametrize("p", [(.2031, 46.3, 360., 100., .5), (.816, 71.9, 150., 300., .8)])
def test_facet_hapke_material_view_and_forcing_gradient(p):
    steps = np.array([1e-6, 1e-4, .01, .01, 1e-6])
    delta = np.diag(steps)
    with jax.experimental.enable_x64():
        function = jax.jit(_outputs)
        batch = jax.vmap(function)
        finite = (batch(p + delta) - batch(p - delta)).T / (2 * steps)
        point = jnp.asarray(p)
        for transform in (jax.jacfwd, jax.jacrev):
            np.testing.assert_allclose(transform(function)(point), finite, rtol=1e-5, atol=1e-9)
