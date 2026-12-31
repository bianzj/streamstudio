"""FacetEB wall/roof and method-1 soil history parity and gradient checks."""

import hashlib
import os
from pathlib import Path
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from streamjax.storage.soil import inertia, inertia_series, memory_modes
from streamjax.storage.wall import make_slab, wall


PHYSICS = Path(__file__).resolve().parents[4] / "models" / "engine" / "shared" / "physics"
DRIVER = r"""
#include "energyphysics.h"
#include <iomanip>
#include <iostream>
#include <string>

int main(int argc, char** argv)
{
    if (argc != 2)
        return 1;
    const std::string mode = argv[1];
    std::cout << std::setprecision(17);
    if (mode == "wall") {
        facetphysics::WallSlab slab;
        facetphysics::WallProfile previous{};
        double dt, surface, innerSource;
        while (std::cin >> slab.layerCount >> slab.indoorK >> slab.indoorCoefficient
                        >> dt >> surface >> innerSource) {
            for (size_t i = 0; i < slab.layerCount; ++i) {
                auto& layer = slab.layers[i];
                if (!(std::cin >> layer.thickness >> layer.conductivity >> layer.volumetricCapacity))
                    return 2;
            }
            for (size_t i = 0; i < slab.cells(); ++i)
                if (!(std::cin >> previous[i]))
                    return 3;
            const auto response = facetphysics::wallResponse(previous, slab, dt, innerSource);
            const auto profile = response.profile(surface);
            const auto steady = slab.steadyProfile(surface);
            std::cout << response.conductance << ' ' << response.fluxSlope() << ' '
                      << response.flux(surface) << ' ' << slab.indoorFlux(profile) << ' '
                      << slab.innerSurfaceK(profile) << ' '
                      << (slab.heat(profile) - slab.heat(previous)) / dt;
            for (const auto* values : {&profile, &steady, &response.offset, &response.slope})
                for (size_t i = 0; i < slab.cells(); ++i)
                    std::cout << ' ' << (*values)[i];
            std::cout << '\n';
        }
    } else if (mode == "inertia") {
        @HISTORY_SIZE@
        SurfaceParameters surface;
        size_t count;
        float dTime;
        bool soilMemoryUsed;
        while (std::cin >> count >> surface.specificHeat >> surface.density
                        >> surface.thermalConductivity >> dTime >> soilMemoryUsed) {
            std::array<float, kSoilHistory> historyBuffer{};
            auto* history = historyBuffer.data();
            std::array<double, kSoilMemoryModes> memoryBuffer{};
            auto* memory = memoryBuffer.data();
            const auto soilModes = soilMemoryModes(dTime, kSoilHistory);
            const auto soilMemoryChange = [&](int, size_t, const SoilMemoryModes& modes) {
                @MEMORY_CHANGE@
            };
            constexpr int state = 0;
            constexpr size_t side = 0;
            struct { std::array<float, 1> storage, storageSlope; } flux{};
            std::array<float, 1> T{};
            std::array<std::array<float, 1>, 1> previousStateTemperature{};
            for (size_t node = 0; node < count; ++node) {
                if (!(std::cin >> T[side]))
                    return 4;
                if (node == 0) {
                    previousStateTemperature[state][side] = T[side];
                    @FILL_HISTORY@
                } else {
                    if (soilMemoryUsed) {
                        @MEMORY_ADVANCE@
                    }
                    @HISTORY_ADVANCE@
                }
                @STORAGE_SLOPE@
                @WEIGHTED_CHANGE@
                @STORAGE_FLUX@
                std::cout << flux.storage[side] << ' ' << flux.storageSlope[side] << ' '
                          << weightedChange << '\n';
                previousStateTemperature[state][side] = T[side];
            }
        }
    } else {
        return 5;
    }
    return std::cin.eof() ? 0 : 6;
}
"""


# 按起止标记截取原生热过程代码。
def _excerpt(source, first, last):
    start = source.index(first)
    end = source.index(last, start) + len(last)
    return source[start:end]


# 组装墙体与土壤储热内核及驱动程序。
def _native_driver():
    # Use the currently checked-out FacetEB formulas without linking the Vulkan engine.
    # One surface and one state provide the inputs used by the extracted statements.
    path = PHYSICS / "facetrtcore.cpp"
    source = path.read_text(encoding="utf-8")
    constants_and_kernels = [
        _excerpt(source, "constexpr float kPi =", ";"),
        "struct SurfaceParameters { float specificHeat, density, thermalConductivity; };",
        _excerpt(source, "float soilStorageCoefficient(", "\n}"),
        _excerpt(source, "constexpr size_t kSoilMemoryModes =", "return modes;\n}"),
    ]
    snippets = {
        "HISTORY_SIZE": _excerpt(source, "constexpr size_t kSoilHistory =", ";"),
        "MEMORY_CHANGE": _excerpt(source, "double change = 0.0;\n        for (size_t j = 0; j < kSoilMemoryModes;",
                                  "return change;"),
        "FILL_HISTORY": _excerpt(source, "std::fill(history, history + kSoilHistory,", ";"),
        "MEMORY_ADVANCE": _excerpt(source, "const double leaving = static_cast<double>(history[kSoilHistory",
                                   "memory[j] = soilModes.decay[j] * memory[j] + leaving;"),
        "HISTORY_ADVANCE": _excerpt(source, "std::copy_backward(history, history + kSoilHistory - 1U,",
                                    "history[0] = previousStateTemperature[state][side];"),
        "STORAGE_SLOPE": _excerpt(source, "flux.storageSlope[side] = soilStorageCoefficient(surface, dTime);", ";"),
        "WEIGHTED_CHANGE": _excerpt(source, "double weightedChange = T[side] - history[0];",
                                    "if (soilMemoryUsed) weightedChange += soilMemoryChange(state, side, soilModes);"),
        "STORAGE_FLUX": _excerpt(source, "flux.storage[side] = flux.storageSlope[side] *",
                                 "static_cast<float>(weightedChange);"),
    }
    driver = DRIVER
    for name, fragment in snippets.items():
        driver = driver.replace(f"@{name}@", fragment)
    cut = "\n".join((*constants_and_kernels, *snippets.values()))
    print(f"FacetEB native excerpts SHA-256 {hashlib.sha256(cut.encode()).hexdigest()}")
    return "#include <array>\n#include <cmath>\n#include <algorithm>\n" + "\n".join(constants_and_kernels) + driver


# 为墙体和土壤对照启用双精度。
@pytest.fixture(autouse=True)
def double_precision():
    with jax.experimental.enable_x64():
        yield


# 准备原生墙体与热惯量调用接口。
@pytest.fixture(scope="module")
def native(tmp_path_factory):
    path = tmp_path_factory.mktemp("facet-wall-inertia")
    source, binary = path / "probe.cpp", path / "probe"
    source.write_text(_native_driver(), encoding="utf-8")
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-I", str(PHYSICS),
                    str(source), "-o", str(binary)], check=True)

    # 按行解析原生参照程序输出。
    def calculate(mode, points):
        inputs = "".join(" ".join(format(x, ".17g") for x in p) + "\n" for p in points)
        run = subprocess.run([str(binary), mode], input=inputs, text=True, capture_output=True, check=True)
        return np.loadtxt(run.stdout.splitlines(), ndmin=2)

    return calculate


WALL_CASES = [
    # Previous profiles, interiors, and layer properties are controlled numerical inputs.
    pytest.param([293.15, 8., 300., 306., 260., .007, 45., 3.85e6], id="steel-with-inner-source"),
    pytest.param([295.15, 6.5, 900., 318., 0., .012, .7, 1.25e6, .09, .041, .05e6, .19, 1.6, 2.0e6],
                 id="insulated-masonry-wall"),
    pytest.param([299.15, 8., 1800., 278., 0., .006, .19, 1.25e6, .015, .85, 1.6e6, .1, .032, .04e6,
                  .065, .13, 1.1e6, .15, 1.7, 2.05e6, .012, .28, .9e6], id="six-layer-roof"),
]


# 将墙层参数与初始温度剖面拼接为测试输入。
def _wall_inputs(values):
    layers = (len(values) - 5) // 3
    indoor, _, _, skin, _ = values[:5]
    cells = 10 * layers
    profile = np.linspace(.7 * skin + .3 * indoor, indoor + 1., cells)
    profile += .65 * np.sin(np.linspace(0., np.pi, cells))
    return layers, np.r_[values, profile]


# 组合瞬态、稳态剖面和逐层温度响应。
def _wall_model(params, layers):
    indoor, h_in, dt, skin, source = params[:5]
    thickness, conductivity, capacity = params[5:5 + 3 * layers].reshape(layers, 3).T
    previous = params[5 + 3 * layers:]
    slab = make_slab(thickness, conductivity, capacity, indoor, h_in)
    response = wall(previous, slab, dt, source)
    profile = response.profile(skin)
    summary = jnp.stack((response.conductance, response.flux_slope(), response.flux(skin),
                         slab.indoor_flux(profile), slab.inner_surface_k(profile),
                         (slab.heat(profile) - slab.heat(previous)) / dt))
    return jnp.concatenate((summary, profile, slab.steady_profile(skin), response.offset, response.slope))


# 核对墙体及屋面的热响应和能量闭合。
@pytest.mark.parametrize("values", WALL_CASES)
def test_wall_native_response_and_energy_closure(native, values):
    layers, point = _wall_inputs(values)
    expected = native("wall", [np.r_[layers, point]])[0]
    actual = np.asarray(_wall_model(point, layers))
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=2e-9)
    closure = actual[5] - (actual[2] - actual[3] + point[4])
    assert abs(closure) < 2e-8
    np.testing.assert_equal(np.sign(actual[2]), np.sign(point[3] - point[5 + 3 * layers]))
    print(f"{layers}-layer wall/roof max value difference {np.max(np.abs(actual - expected)):.3e}, "
          f"energy residual {closure:.3e} W m-2")


# 逐输入比较墙体自动微分与中心差分。
@pytest.mark.parametrize("values", WALL_CASES)
def test_wall_input_gradients_against_centered_differences(native, values):
    layers, point = _wall_inputs(values)
    model = lambda p: _wall_model(p, layers)
    # Input-specific steps preserve positive layer properties and stand above flux subtraction noise.
    steps = 5e-5 * np.maximum(np.abs(point), 1e-2)
    steps[4] = max(steps[4], 1e-3)
    offsets = np.diag(steps)
    samples = np.vstack((point + offsets, point - offsets))
    actual_pairs = jax.vmap(model)(samples)
    expected_pairs = native("wall", [np.r_[layers, row] for row in samples])

    # 将上下扰动输出按各自步长换算为雅可比。
    def central(pairs):
        above, below = np.split(np.asarray(pairs), 2)
        return ((above - below) / (2. * steps[:, None])).T

    derivative = jax.jacfwd(model)(point)
    reverse = jax.jacrev(model)(point)
    native_difference = central(expected_pairs)
    np.testing.assert_allclose(derivative, central(actual_pairs), rtol=3e-5, atol=4e-5)
    np.testing.assert_allclose(derivative, native_difference, rtol=3e-5, atol=4e-5)
    np.testing.assert_allclose(reverse, native_difference, rtol=3e-5, atol=4e-5)
    scaled_error = np.abs(derivative - native_difference) / np.maximum(1., np.abs(native_difference))
    print(f"{layers}-layer wall max scaled |AD - native FD| {np.max(scaled_error):.3e}")


PULSE = np.full(48, 290.)
PULSE[1] = 305.
DIURNAL = 292. + np.round(32. * np.sin(2. * np.pi * np.arange(72) / 24.)) / 4.
SOIL_CASES = [
    pytest.param(PULSE, (845., 1460., .875, 900.), id="isolated-pulse"),
    pytest.param(DIURNAL, (1050., 1760., 1.75, 3600.), id="three-diurnal-cycles"),
]


# 比较历史窗口内外脉冲的衰减和截断。
@pytest.mark.parametrize("temperature,material", SOIL_CASES)
def test_soil_history_matches_native_before_and_after_tail(native, temperature, material):
    actual = []
    for full in (False, True):
        expected = native("inertia", [np.r_[len(temperature), material, int(full), temperature]])
        modeled = np.asarray(inertia_series(temperature, *material, full_history=full))
        np.testing.assert_allclose(modeled, expected[:, 0], rtol=4e-7, atol=1.1e-5)
        assert modeled[0] == 0.
        actual.append(modeled)
        print(f"{len(temperature)}-node soil series full={full}, "
              f"max |JAX - native| {np.max(np.abs(modeled - expected[:, 0])):.3e} W m-2")
    truncated, full = actual
    np.testing.assert_array_equal(truncated[:9], full[:9])
    assert abs(full[9] - truncated[9]) > 1.
    if temperature is PULSE:
        assert truncated[10] == 0.
        assert full[10] < 0.
        assert full[-1] < 0.


# 检验温度序列跨历史窗口传播的导数。
@pytest.mark.parametrize("full", [False, True], ids=["explicit-only", "explicit-and-memory"])
def test_soil_series_gradients_across_history_window(full):
    point = np.r_[(845., 1460., .875, 900.), PULSE]

    # 按完整历史开关计算热惯量通量序列。
    def model(params):
        return inertia_series(params[4:], *params[:4], full_history=full)

    offsets = np.diag(1e-5 * np.abs(point))
    finite = jax.jit(jax.vmap(model))
    centered = ((finite(point + offsets) - finite(point - offsets)) / (2. * np.diag(offsets)[:, None])).T
    derivative = jax.jit(jax.jacfwd(model))(point)
    reverse = jax.jit(jax.jacrev(model))(point)
    np.testing.assert_allclose(derivative, centered, rtol=3e-7, atol=3e-9)
    np.testing.assert_allclose(reverse, centered, rtol=3e-7, atol=3e-9)
    previous_pulse = derivative[10:, 5]
    if full:
        assert np.all(previous_pulse < 0.)
    else:
        np.testing.assert_array_equal(previous_pulse, 0.)
    print(f"soil series full={full}, max |AD - centered FD| {np.max(np.abs(derivative - centered)):.3e}")


# 检查带记忆的热通量、温度斜率及变化量。
def test_soil_inertia_with_memory_matches_native_flux_slope_and_change(native):
    material = (845., 1460., .875, 900.)
    dt = material[-1]
    # At node 10, the +15 K impulse in memory has decayed once and the -15 K
    # return to baseline has just entered memory. All eight explicit nodes are 290 K.
    point = np.r_[290., material, np.full(8, 290.), 15. * (memory_modes(dt).decay - 1.)]

    # 拆分近期记录和长时记忆后求热惯量响应。
    def model(params):
        return jnp.stack(inertia(params[0], params[5:13], params[13:], *params[1:5]))

    expected = native("inertia", [np.r_[11., material, 1., PULSE[:11]]])[-1]
    actual = model(point)
    np.testing.assert_allclose(actual, expected, rtol=3e-7, atol=2e-7)
    steps = 1e-5 * np.maximum(np.abs(point), 1.)
    offsets = np.diag(steps)
    finite = jax.vmap(model)
    centered = ((finite(point + offsets) - finite(point - offsets)) / (2. * steps[:, None])).T
    derivative = jax.jacfwd(model)(point)
    np.testing.assert_allclose(derivative, centered, rtol=3e-7, atol=3e-9)
    assert derivative[0, 0] == actual[1]


# 核对过短时间步的下限处理。
def test_soil_inertia_timestep_floor(native):
    history = jnp.full(8, 290.)
    material = (845., 1460., .875)

    # 固定材料和温度历史，仅改变推进步长。
    def model(dt):
        return jnp.stack(inertia(297., history, None, *material, dt))

    for dt in (.5, 4.):
        expected = native("inertia", [np.r_[2, material, dt, 0., 290., 297.]])[-1]
        np.testing.assert_allclose(model(dt), expected, rtol=2e-7, atol=1e-10)
        step = 1e-5
        centered = (model(dt + step) - model(dt - step)) / (2. * step)
        derivative = jax.jacfwd(model)(dt)
        np.testing.assert_allclose(derivative, centered, rtol=1e-8, atol=1e-9)
        if dt < 1.:
            assert derivative[0] == 0.
        else:
            assert derivative[0] < 0.
