"""Check the VoxelEB eight-node soil column against the current shader functions."""

from hashlib import sha256
import os
from pathlib import Path
import re
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from streamjax.storage.soil import column


ENGINE = Path(__file__).resolve().parents[4] / "models" / "engine"
FUNCTIONS = ENGINE / "shared/shader/histream/functions.glsl"
GLOBAL = ENGINE / "shared/shader/histream/global.glsl"
FUNCTIONS_SHA = "2d8f8f967b54aaa9fa9dfb9771677de5709742ffc505dd2743a2c314ab83a7ba"
GLOBAL_SHA = "d94d8340df2abfedeea85376a03ffe82e0986f8c2c3023b7783f49bf29fa6bdd"
NATIVE_DRIVER = r"""
template<typename V, typename Flux, typename Derivative>
int compare(Flux heatFlux, Derivative slope)
{
    double surface, bottom, k, capacity, dt, saturated, reference;
    while (std::cin >> surface >> bottom >> k >> capacity >> dt >> saturated >> reference) {
        V previous[nodes], moisture[nodes], profile[nodes];
        constexpr double kelvin = 273.15;
        for (auto& value : previous) {
            double x;
            if (!(std::cin >> x)) return 3;
            value = static_cast<V>(x - kelvin);
        }
        for (auto& value : moisture)
            if (!(std::cin >> value)) return 4;
        V result = 0;
        const V unitDensity = 1;
        heatFlux(previous, moisture, static_cast<V>(surface - kelvin), static_cast<V>(bottom - kelvin),
                 result, profile, static_cast<V>(dt), static_cast<V>(capacity), unitDensity,
                 static_cast<V>(k), static_cast<V>(saturated), static_cast<V>(reference));
        std::cout << result << ' '
                  << slope(moisture, static_cast<V>(dt), static_cast<V>(capacity), unitDensity,
                           static_cast<V>(k), static_cast<V>(saturated), static_cast<V>(reference));
        for (auto x : profile)
            std::cout << ' ' << (double(x) + kelvin);
        std::cout << '\n';
    }
    return std::cin.eof() ? 0 : 5;
}

int main(int argc, char** argv)
{
    if (argc != 2) return 1;
    std::cout << std::setprecision(17);
    if (std::string(argv[1]) == "64")
        return compare<double>(f64::Soilheatflux, f64::soilHeatFluxSurfaceDerivative);
    if (std::string(argv[1]) == "32")
        return compare<float>(f32::Soilheatflux, f32::soilHeatFluxSurfaceDerivative);
    return 2;
}
"""

# Surface and bottom K, conductivity, reference-moisture bulk volumetric heat
# capacity, dt, saturation and reference moisture, prior 8 K, local 8 moisture.
CASES = np.stack([
    np.r_[310., 287., 1.15, 1.8e6, 1200., .5, .25, np.linspace(299., 285., 8),
          [.18, .23, .26, .3, .18, .34, .36, .4]],
    np.r_[291., 301., 1.92, 2.4e6, 3600., .45, .18, np.linspace(303., 294., 8),
          [.20, .58, .12, .21, .56, .17, .12, .52]],
    np.r_[297., 294., .0, 2.0e6, .25, .45, .25, np.linspace(297.04, 294., 8), np.full(8, .21)],
    np.r_[294., 294., 1.2, 2.0e6, 900., .45, .25, np.full(8, 294.), np.full(8, .30)],
    np.r_[301., 284., .45, 2e5, 1100., .5, .42, np.linspace(298., 284., 8), np.full(8, .10)],
])


# 在八节点土柱对照中使用双精度。
@pytest.fixture(autouse=True)
def double_precision():
    with jax.experimental.enable_x64():
        yield


# 准备原生体元土柱计算接口。
@pytest.fixture(scope="module")
def native(tmp_path_factory):
    raw_shader, raw_global = FUNCTIONS.read_bytes(), GLOBAL.read_bytes()
    assert sha256(raw_shader).hexdigest() == FUNCTIONS_SHA
    assert sha256(raw_global).hexdigest() == GLOBAL_SHA
    shader = raw_shader.decode("utf-8")
    nodes, = re.findall(r"^#define TLASTNUM (\d+)", raw_global.decode("utf-8"), re.M)
    excerpts = []
    for name in ("soilMoistureFraction", "Soilheatflux", "soilHeatFluxSurfaceDerivative"):
        function = re.search(rf"^(?:float|void) {name}\([^)]*\)\s*\{{.*?^\}}", shader, re.S | re.M)
        assert function is not None
        code = re.sub(r"\b(?:inout|in)\s+", "", function.group())
        code = code.replace("float G,", "float& G,")
        excerpts.append(code)
    code = "\n".join(excerpts).replace("TLASTNUM", "nodes")
    # Use the original single-precision operations and a double-precision
    # promotion of the same equations to separate float rounding from parity.
    c32 = re.sub(r"(?<![\w.])([0-9]+\.[0-9]+(?:e[+-]?\d+)?)(?![\w.])", r"\1f", code)
    c64 = re.sub(r"\bfloat\b", "double", code)
    workspace = tmp_path_factory.mktemp("voxel-native-column")
    source = workspace / "column.cpp"
    executable = workspace / "column"
    source.write_text(
        "#include <algorithm>\n#include <iomanip>\n#include <iostream>\n#include <string>\n"
        f"constexpr int nodes = {nodes};\nusing std::max; using std::clamp;\n"
        "namespace f32 {\n" + c32 + "\n}\nnamespace f64 {\n" + c64 + "\n}\n" + NATIVE_DRIVER,
        encoding="utf-8",
    )
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", str(source), "-o", str(executable)], check=True)

    # 执行原生对照并保留二维样本布局。
    def compare(bits, points):
        data = "".join(" ".join(format(v, ".17g") for v in row) + "\n" for row in points)
        result = subprocess.run([str(executable), str(bits)], input=data, text=True, capture_output=True, check=True)
        return np.loadtxt(result.stdout.splitlines(), ndmin=2)

    return compare


# 合并表面通量、牛顿斜率和整列温度。
def _model(parameters):
    surface, bottom, k, capacity, dt, saturated, reference = parameters[:7]
    result = column(parameters[7:15], bottom, k, capacity, dt, variant="ve",
                    moisture_profile=parameters[15:], saturated_moisture=saturated, reference_moisture=reference)
    return jnp.concatenate((jnp.stack((result.flux(surface), result.flux_slope())), result.profile(surface)))


# 核对原生剖面、储热与表温响应。
def test_column_profile_storage_and_newton_slope_match_native(native):
    actual = np.asarray(jax.jit(jax.vmap(_model))(CASES))
    reference64 = native(64, CASES)
    reference32 = native(32, CASES)
    np.testing.assert_allclose(actual, reference64, rtol=1e-12, atol=3e-9)
    # The shader stores Celsius inputs in float32. Compare at those same
    # temperatures: a one-second cooldown is sensitive to their rounding.
    temperature_columns = np.r_[0, 1, 7:15]
    shader_inputs = CASES.astype(np.float32).astype(np.float64)
    shader_inputs[:, temperature_columns] = (
        (CASES[:, temperature_columns] - 273.15).astype(np.float32).astype(np.float64) + 273.15
    )
    aligned = np.asarray(jax.jit(jax.vmap(_model))(shader_inputs))
    np.testing.assert_allclose(aligned[:, :2], reference32[:, :2], rtol=1e-5, atol=5e-4)
    np.testing.assert_allclose(aligned[:, 2:], reference32[:, 2:], rtol=0, atol=4e-5)
    np.testing.assert_array_equal(actual[:, 2], CASES[:, 0])
    np.testing.assert_array_equal(actual[:, -1], CASES[:, 1])
    print(f"native f64 maximum flux/slope/profile difference {np.max(np.abs(actual-reference64)):.3e}")
    print(f"native f32 maximum flux/slope difference at matched input precision {np.max(np.abs(aligned[:,:2]-reference32[:,:2])):.3e}")
    print(f"native f32 maximum profile difference {np.max(np.abs(aligned[:,2:]-reference32[:,2:])):.3e}")


# 按原生中心差分验证土柱自动微分。
@pytest.mark.parametrize("point", CASES[[0, 1, 4]], ids=["layer-moisture", "fraction-and-saturation", "low-capacity-floor"])
def test_column_gradients_against_native_centered_differences(native, point):
    step = 2e-5 * np.maximum(np.abs(point), .005)
    offsets = np.diag(step)
    difference = ((native(64, point + offsets) - native(64, point - offsets)) / (2 * step[:, None])).T
    for ad in (jax.jacfwd, jax.jacrev):
        actual = np.asarray(jax.jit(ad(_model))(point))
        np.testing.assert_allclose(actual, difference, rtol=1e-5, atol=4e-7)
        print(f"{ad.__name__} maximum absolute AD vs native FD {np.max(np.abs(actual-difference)):.3e}")
