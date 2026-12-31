"""Pixel thermal geometry against the current native CPU enumerator."""

import hashlib
import os
import shlex
import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from streamjax.obs.terrain_view import terrain_view

jax.config.update("jax_enable_x64", True)

NATIVE = Path(__file__).resolve().parents[4] / "models" / "engine" / "shared" / "imaging"
NATIVE_HASHES = {
    "thermal_view.cpp": "cf8dfe8b55602ab07ae004dc40f25cad6232f9337ce048807c6011debe5f1af8",
    "thermal_view.h": "d1ddb9d308b614c62846eaabca9ee551d9ee2a4367b29134aac460f6edbd03ea",
    "physics/constants.h": "2814cc75aaa84fbf64e2fb0f5fb6d6cd7a9a965a5e4f595601a5fe39de529d10",
    "config.h": "0fd3a5f8fc9ae96b29f465a7c7afa0d804386c6d06420892c2bf0fc983c35448",
}
MODES = ("flat", "single", "facet", "hill", "ridge")
SLOT_COUNTS = {"flat": 1, "single": 1, "facet": 1, "hill": 13, "ridge": 5}
# Sun zenith/azimuth, view zenith/azimuth, slope, aspect, coverage, end fraction.
INTERIOR = (42.5, 123.25, 64.25, 226.75, 42.25, 31.25, .625, .1875)
FRONT_FACING = (*INTERIOR[:3], 48.5, *INTERIOR[4:])
NATIVE_DRIVER = r"""
#include <iomanip>
#include <iostream>
#include <string>

#include "thermal_view.cpp"

int main()
{
    std::string mode;
    double sz, sa, vz, va, slope, aspect, coverage, end;
    if (!(std::cin >> mode >> sz >> sa >> vz >> va >> slope >> aspect >> coverage >> end))
        return 2;

    const std::vector<float> slopes{static_cast<float>(slope)};
    const std::vector<float> aspects{static_cast<float>(aspect)};
    const std::vector<float> densities{static_cast<float>(coverage)};
    stream::TerrainFields terrain;
    using Mode = stream::TerrainRadiation;
    if (mode == "single" || mode == "facet") {
        terrain.mode = mode == "single" ? Mode::Single : Mode::Facet;
        terrain.slope = &slopes;
        terrain.aspect = &aspects;
    } else if (mode == "hill") {
        terrain.mode = Mode::Hill;
        terrain.coneSlope = &slopes;
        terrain.coneDensity = &densities;
    } else if (mode == "ridge") {
        terrain.mode = Mode::Ridge;
        terrain.ridgeSlope = &slopes;
        terrain.ridgeAspect = &aspects;
        terrain.ridgeDensity = &densities;
        terrain.endFraction = end;
    } else if (mode != "flat") {
        return 3;
    }
    std::cout << std::setprecision(17);
    stream::ThermalScene scene;
    if (!stream::thermalSceneAt(terrain, 0, sz, sa, vz, va, scene))
        return 0;
    return !stream::forEachThermalView(scene, [](double sun, double view, double relative,
                                               double projection, bool clampLow) {
        std::cout << sun << ' ' << view << ' ' << relative << ' ' << projection << ' ' << clampLow << '\n';
        return true;
    });
}
"""


# 编译像元地形访问次序的原生参照。
@pytest.fixture(scope="module")
def native(tmp_path_factory):
    # Pin native bytes with canonical line endings for Windows and WSL.
    for file, expected in NATIVE_HASHES.items():
        contents = (NATIVE / file).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(contents).hexdigest() == expected, f"Recheck native thermal geometry after changes to {file}"
    work = tmp_path_factory.mktemp("native-pixel-terrain")
    driver = work / "terrain_reference.cpp"
    binary = work / "terrain_reference"
    driver.write_text(NATIVE_DRIVER, encoding="utf-8")
    cflags = shlex.split(subprocess.check_output(["gdal-config", "--cflags"], text=True))
    # The enumerator is private to thermal_view.cpp. Discard unrelated translation-unit sections at link time.
    subprocess.run([
        os.environ.get("CXX", "c++"), "-std=c++20", "-O2", "-ffunction-sections", "-fdata-sections",
        *cflags, "-I", str(NATIVE), str(driver), "-Wl,--gc-sections", "-o", str(binary),
    ], check=True)

    # 将原生输出恢复为每次访问五项的矩阵。
    def forward(mode, values):
        result = subprocess.run([str(binary)], input=" ".join(map(str, (mode, *values))), text=True,
                                capture_output=True, check=True)
        return np.fromstring(result.stdout, sep=" ").reshape((-1, 5))

    return forward


# 按地形模式与观测角构造局地方向几何。
def geometry(mode, values):
    sz, sa, vz, va, slope, aspect, coverage, end = values
    return terrain_view(sz, sa, vz, va, mode=mode, slope=slope, aspect=aspect,
                        coverage=coverage, end_fraction=end)


# 只保留前四项连续量用于微分。
def continuous(views):
    return jnp.stack(views[:4], axis=-1)


# 按访问顺序与原生 CPU 几何量逐项比较。
@pytest.mark.parametrize("mode", MODES)
def test_geometry_matches_native_cpu_visits(mode, native, record_property):
    cases = [
        INTERIOR,
        (38., 295., 9., 41., 18., 111., .375, .25),
        (76., 133., 58., 218., 54., 22., .8125, .125),
        (111., 220., 42., 307., 33., 22., .25, .375),
        (47., 350., 92., 10., 45., 37., .625, .1875),
        (36., 210., 49., 130., 29., 42., 0., 0.),
        (46., 43., 37., 253., 38., 91., 1., .5),
        (55., 159., 42., 229., 37., 100., -.25, -.125),
        (41., 163., 39., 257., 38., 93., 1.25, .625),
    ]
    if mode in ("single", "facet"):
        cases.extend([
            (38., 25., 70., 210., 40., 30., 1., 0.),  # back-facing
            (0., 127., 40., 42., 0., 0., 1., 0.),  # the sun is on the local normal
        ])

    absolute = []
    relative = []
    visited = 0
    compiled = jax.jit(lambda values: geometry(mode, values))
    for values in cases:
        expected = native(mode, values)
        for views in (geometry(mode, values), compiled(np.asarray(values))):
            visible = np.asarray(views.visible)
            assert visible.shape == (SLOT_COUNTS[mode],)
            np.testing.assert_array_equal(np.asarray(views.projection)[~visible], 0.)
            actual = np.asarray(continuous(views))[visible]
            np.testing.assert_array_equal(np.asarray(views.clamp_low)[visible], expected[:, 4])
            np.testing.assert_allclose(actual, expected[:, :4], rtol=1e-12, atol=1e-12)
            if len(expected):
                error = np.abs(actual - expected[:, :4])
                absolute.append(np.max(error, axis=0))
                magnitude = np.abs(expected[:, :4])
                relative.append(np.divide(error, magnitude, out=np.zeros_like(error), where=magnitude > 1e-12).max())
        visited += len(expected)

    assert max(relative) <= 1e-12
    max_abs = np.max(absolute, axis=0)
    record_property("cases", len(cases))
    record_property("visited_subviews", visited)
    record_property("native_max_abs_angle_deg", float(max_abs[:3].max()))
    record_property("native_max_abs_projection", float(max_abs[3]))
    record_property("native_max_rel_at_abs_ref_gt_1e-12", float(max(relative)))


# 通过中心差分评估地形几何雅可比。
@pytest.mark.parametrize(("mode", "values", "expected_visible"), [
    pytest.param("flat", INTERIOR, True, id="flat"),
    pytest.param("single", FRONT_FACING, True, id="single-visible"),
    pytest.param("single", INTERIOR, False, id="single-hidden"),
    pytest.param("facet", FRONT_FACING, True, id="facet-visible"),
    pytest.param("facet", INTERIOR, False, id="facet-hidden"),
    pytest.param("hill", INTERIOR, True, id="hill"),
    pytest.param("ridge", INTERIOR, True, id="ridge"),
])
def test_geometry_jacobians_match_centered_differences(mode, values, expected_visible, record_property):
    p = np.array(values, dtype=np.float64)
    forward = jax.jit(lambda q: continuous(geometry(mode, q)))
    jac_fwd = np.asarray(jax.jacfwd(forward)(p))
    jac_rev = np.asarray(jax.jacrev(forward)(p))
    np.testing.assert_allclose(jac_fwd, jac_rev, rtol=1e-9, atol=1e-10)
    steps = np.array([1e-3] * 6 + [1e-4] * 2)
    mask = np.asarray(geometry(mode, p).visible)
    assert bool(mask.any()) == expected_visible
    columns = []
    for direction, h in zip(np.eye(p.size), steps):
        np.testing.assert_array_equal(geometry(mode, p + h * direction).visible, mask)
        np.testing.assert_array_equal(geometry(mode, p - h * direction).visible, mask)
        columns.append((forward(p + h * direction) - forward(p - h * direction)) / (2 * h))
    difference = np.stack(columns, axis=-1)
    np.testing.assert_allclose(jac_fwd, difference, rtol=1e-5, atol=2e-8)
    error = np.abs(jac_fwd - difference)
    resolved = np.abs(difference) > 1e-6
    record_property("central_step_angle_deg", steps[0])
    record_property("central_step_fraction", steps[-1])
    record_property("jacobian_entries", int(error.size))
    record_property("max_abs_fd_error", float(error.max()))
    max_rel = float((error[resolved] / np.abs(difference[resolved])).max())
    assert max_rel <= 1e-5
    record_property("max_rel_fd_error_at_abs_fd_gt_1e-6", max_rel)


# 比较掠射边界两侧的可见性及投影变化。
@pytest.mark.parametrize(("mode", "aspect", "slot"), [("single", 0., 0), ("facet", 0., 0),
                                                        ("hill", 0., 0), ("ridge", 90., 1)])
def test_grazing_branch_changes_visibility_on_opposite_sides(mode, aspect, slot, record_property):
    base = (47., 137., 60., 180., 30., aspect, .625, .1875)
    # The north-facing surface grazes at 60 degrees. Sample both smooth sides.
    lower = geometry(mode, (*base[:2], 59.99, *base[3:]))
    upper = geometry(mode, (*base[:2], 60.01, *base[3:]))
    assert bool(lower.visible[slot])
    assert not bool(upper.visible[slot])
    assert float(lower.projection[slot]) > 0.0
    assert float(upper.projection[slot]) == 0.0

    # 对指定视角返回目标面的投影。
    def projection(zenith):
        return geometry(mode, (*base[:2], zenith, *base[3:])).projection[slot]

    h = 1e-4  # stays on each side of grazing
    for zenith in (59.99, 60.01):
        difference = (projection(zenith + h) - projection(zenith - h)) / (2 * h)
        np.testing.assert_allclose(jax.grad(projection)(zenith), difference, rtol=1e-6, atol=1e-10)
    record_property("visible_side_projection", float(lower.projection[slot]))
    record_property("visible_side_projection_gradient_per_deg", float(jax.grad(projection)(59.99)))


# 核查平地天顶角限幅与方位角回绕。
def test_flat_clamp_and_signed_azimuth_wrap():
    below = terrain_view(40., 370., 89.89, 5.)
    above = terrain_view(40., 370., 89.91, 5.)
    np.testing.assert_allclose(below.view_zenith_deg, [89.89])
    np.testing.assert_allclose(above.view_zenith_deg, [89.9])
    np.testing.assert_allclose(above.relative_azimuth_deg, [-5.])

    # 固定跨周方位角，提取局地观测天顶角。
    def local_view(zenith):
        return terrain_view(40., 370., zenith, 5.).view_zenith_deg[0]

    assert jax.grad(local_view)(89.89) == 1.
    assert jax.grad(local_view)(89.91) == 0.


# 验证零面积访问和批量掩码处理。
def test_zero_area_visits_and_masked_batch():
    inputs = np.array([INTERIOR, (*INTERIOR[:6], 1., 0.), (*INTERIOR[:6], 0., 0.)])
    ridge = jax.jit(jax.vmap(lambda values: geometry("ridge", values)))(inputs)
    assert ridge.projection.shape == (3, 5)
    np.testing.assert_array_equal(ridge.visible[:, -1], True)
    np.testing.assert_array_equal(ridge.projection[1, 2:], 0.)
    assert np.any(ridge.visible[1, 2:4])  # a visible ridge end can have zero fraction
    np.testing.assert_array_equal(ridge.projection[2, :-1], 0.)
    assert ridge.projection[2, -1] > 0.

# 检查覆盖率及端面比例在限幅区间的零梯度。
@pytest.mark.parametrize("mode", ("hill", "ridge"))
def test_composite_fraction_clamps_away_from_kinks(mode):
    # 随覆盖度变化提取背景投影。
    def background_projection(coverage):
        return geometry(mode, (*INTERIOR[:6], coverage, INTERIOR[-1])).projection[-1]

    # 随端面占比变化提取指定坡脊投影。
    def end_projection(end_fraction):
        return geometry(mode, (*INTERIOR[:-1], end_fraction)).projection[3]

    grad_coverage = jax.grad(background_projection)
    assert grad_coverage(-.1) == grad_coverage(1.1) == 0.
    np.testing.assert_allclose(grad_coverage(.5), -np.cos(np.deg2rad(INTERIOR[2])))
    if mode == "ridge":
        grad_end = jax.grad(end_projection)
        assert grad_end(-.1) == grad_end(.6) == 0.
        np.testing.assert_allclose(grad_end(.25), end_projection(.25) / .25, rtol=1e-12)
