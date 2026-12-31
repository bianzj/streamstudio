"""HiStream fixed/Erbs shortwave and prescribed terrain forcing against native headers."""

from hashlib import sha256
import os
from pathlib import Path
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from streamjax.forcing.shortwave_split import shortwave_split
from streamjax.forcing.terrain_profile import histream_terrain_parameters, terrain_profile


ENGINE = Path(__file__).resolve().parents[4] / "models" / "engine"
REFERENCE = r"""
#include "shortwave_split.h"
#include "terrain_environment.h"
#include <iomanip>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    std::cout << std::setprecision(17);
    const std::string mode = argv[1];
    if (mode == "split") {
        float total, zenith, day, fixed;
        std::string measuredDirect, measuredDiffuse;
        int erbs;
        while (std::cin >> erbs >> total >> zenith >> day >> fixed >> measuredDirect >> measuredDiffuse) {
            const auto result = shortwave_split::split(erbs, fixed, total, zenith, int(day),
                                                         std::stof(measuredDirect), std::stof(measuredDiffuse));
            const std::string source = result.source;
            std::cout << result.directFraction << ' ' << result.clearnessIndex << ' '
                      << (source == "fixed" ? 0 : (source == "measured" ? 1 : 2)) << '\n';
        }
    } else if (mode == "terrain") {
        TerrainEnvironment p;
        double kelvin, pressure;
        float height, vapor, saturated, ground;
        int shader;
        while (std::cin >> p.airEnabled >> p.soilEnabled >> shader >> kelvin >> pressure
                        >> height >> vapor >> saturated >> ground >> p.temperatureLapseRate
                        >> p.referenceHeight >> p.vaporScaleHeight >> p.co2ValleyExcess) {
            // The GLSL version matches the header's equations and also floors the vapor scale.
            if (shader) p.vaporScaleHeight = std::max(p.vaporScaleHeight, .001f);
            const auto local = p.temperatureC(float(kelvin - 273.15), height);
            std::cout << (double(local) + 273.15) << ' ' << pressure / 100 << ' '
                      << p.vaporHpa(vapor, height, local) << ' '
                      << (p.soilEnabled ? p.soilMoisture(ground, saturated) : -1.f) << ' '
                      << p.co2ExcessPpm(height) << '\n';
        }
    } else {
        return 2;
    }
    return std::cin.eof() ? 0 : 3;
}
"""

SPLIT = np.array([
    [0, 550., 41., 183., 1.2, np.nan, np.nan],
    [0, 0., 100., 15., -.2, 30., 20.],
    [1, 400., 45., 20., .5, 300., 200.],
    [1, 340., 94., 230., .5, 250., 90.],
    [1, 300., 12.5, -1., .5, -1., np.nan],
    [1, 590., 42., 155., .5, np.nan, np.nan],
    [1, 1040., 60., 366., .5, np.inf, 88.],
    [1, 280., 89.2, 470., .5, np.nan, np.nan],
    [1, -18., 44., 70., .5, 0., 0.],
    [1, 8., 10., 9., .5, 0., 0.],
    [1, 0., 89., 30., .5, np.nan, np.nan],
])
TERRAIN = np.array([
    [1, 1, 0, 298.4, 98500., 85., 14., .48, 50., .0065, 2., 1800., 60.],
    [1, 1, 0, 286.7, 84050., 490., 90., .32, 0., .007, 22., 900., 80.],
    [1, 1, 1, 301.1, 100500., .0002, 22., .5, 14., -.001, 0., .0001, 18.],
    [0, 0, 0, 277.7, 86750., -4., 23., .5, 20., .0065, 2., 1400., 37.],
    [1, 1, 0, 277.7, 86750., -4., 14., .4, 3., -.005, 2., 1400., 30.],
])


# 在强迫数据测试内启用双精度。
@pytest.fixture(autouse=True)
def double_precision():
    with jax.experimental.enable_x64():
        yield


# 构建原生短波及地形剖面参照。
@pytest.fixture(scope="module")
def native(tmp_path_factory):
    shader = ENGINE / "voxeleb/shader/fluid_coupling.glsl"
    assert sha256(shader.read_bytes()).hexdigest() == "c4bc34731a145cc0989c537d6422e3b5b2ad3363ea6e96ea532841cdfb37b168"
    workspace = tmp_path_factory.mktemp("native-histream-forcing")
    source = workspace / "probe.cpp"
    binary = workspace / "probe"
    source.write_text(REFERENCE, encoding="utf-8")
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-I", str(ENGINE / "shared/physics"),
                    str(source), "-o", str(binary)], check=True)

    # 逐行解析原生强迫输出，保留样本轴。
    def calculate(kind, points):
        data = "".join(" ".join(format(v, ".17g") for v in row) + "\n" for row in points)
        result = subprocess.run([str(binary), kind], input=data, text=True, capture_output=True, check=True)
        return np.loadtxt(result.stdout.splitlines(), ndmin=2)

    return calculate


# 按指定模式打包短波拆分结果。
def _shortwave(row, erbs):
    total, zenith, day, fixed, direct, diffuse = row
    result = shortwave_split(total, zenith, day, mode=" ErBs " if erbs else "fixed",
                             fixed_direct_fraction=fixed, measured_direct=direct, measured_diffuse=diffuse,
                             variant="hs")
    return jnp.stack(result)


# 将地形剖面各项整理为同序向量。
def _terrain(row, enabled, soil, shader):
    temperature, pressure, height, vapor, saturation, ground, lapse, reference, scale, co2 = row
    params = histream_terrain_parameters()._replace(air_enabled=enabled, soil_enabled=soil,
                                                  lapse_rate_per_m=lapse, reference_height=reference,
                                                  vapor_scale_height=scale, co2_valley_excess=co2)
    return jnp.stack(terrain_profile(temperature, pressure, height, vapor_pressure=vapor, profile=params,
                                     soil_saturation=saturation, ground_height=ground, shader=shader, variant="hs"))


# 核对不同短波拆分模式的原生结果。
@pytest.mark.parametrize("mode", [False, True], ids=["fixed", "erbs"])
def test_shortwave_reference_native_modes(native, mode):
    cases = SPLIT[SPLIT[:, 0] == mode]
    result = jax.jit(jax.vmap(lambda row: _shortwave(row, mode)))(cases[:, 1:])
    expected = native("split", cases)
    np.testing.assert_allclose(result, expected, rtol=2e-6, atol=5e-8)
    print(f"shortwave mode {mode} max native output difference {np.max(np.abs(result-expected)):.3e}")


# 对照当前原生头文件的地形修正。
def test_terrain_fields_match_current_native_header(native):
    actual = np.stack([
        jax.jit(lambda values: _terrain(values, bool(air), bool(soil), bool(shader)))(row)
        for air, soil, shader, *row in TERRAIN
    ])
    expected = native("terrain", TERRAIN)
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=1e-7)
    print(f"terrain max native output differences {np.max(np.abs(actual-expected), axis=0)}")


# 在光滑分支内比较前后向导数与差分。
def _smooth_gradient(fn, point):
    step = 1e-5 * np.maximum(np.abs(point), .01)
    offsets = np.diag(step)
    batch = jax.jit(jax.vmap(fn))
    centered = ((np.asarray(batch(point + offsets)) - np.asarray(batch(point - offsets))) / (2 * step[:, None])).T
    for ad in (jax.jacfwd, jax.jacrev):
        calculated = np.asarray(jax.jit(ad(fn))(point))
        np.testing.assert_allclose(calculated, centered, rtol=1e-5, atol=4e-8)
        print(f"{ad.__name__} max absolute AD-FD {np.max(np.abs(calculated-centered)):.3e}")


# 固定模式下直散比例的导数仅依赖配置值。
def test_fixed_mode_gradient_uses_only_configured_fraction():
    point = np.array([500., 44., 131., .4, 250., 250.])
    _smooth_gradient(lambda row: _shortwave(row, False)[:2], point)


# 逐段验证短波拆分公式的局部导数。
@pytest.mark.parametrize("index", [2, 5, 6, 8])
def test_shortwave_gradients_inside_each_smooth_branch(index):
    row = SPLIT[index, 1:]
    # Spectral mode and day-of-year are static/discrete. Missing measurements
    # remain missing during perturbation.
    indices = np.array([0, 1, 3, 4, 5])[np.isfinite(row[[0, 1, 3, 4, 5]])]
    _smooth_gradient(lambda x: _shortwave(jnp.asarray(row).at[indices].set(x), True)[:2], row[indices])


# 按空气和土壤选项检查激活分支的导数。
@pytest.mark.parametrize("index", [0, 1, 3, 4])
def test_prescribed_terrain_gradients_by_active_branch(index):
    air, soil, shader, *row = TERRAIN[index]
    point = np.asarray(row)
    _smooth_gradient(lambda values: _terrain(values, bool(air), bool(soil), bool(shader)), point)


# 核查水汽标高下限附近的梯度处理。
def test_shader_vapor_scale_height_floor_gradient():
    # Use the vapor output directly. Kelvin subtraction at sub-millimeter
    # heights cannot resolve all temperature entries with this FD step.
    point = jnp.asarray(TERRAIN[2, 3:])
    coordinates = jnp.array([2, 3, 7, 8])
    # 只提取受扰动坐标影响的水汽压分量。
    def vapor(values):
        return _terrain(point.at[coordinates].set(values), True, True, True)[2:3]
    _smooth_gradient(vapor, np.asarray(point[coordinates]))
