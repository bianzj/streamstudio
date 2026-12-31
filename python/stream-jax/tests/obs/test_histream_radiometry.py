"""Current native HiStream radiometry and interior JAX Jacobians."""

from hashlib import sha256
from itertools import product
import os
from pathlib import Path
import re
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from streamjax.obs.atmosphere import atmosphere, atmosphere_sky_output, load_atmosphere_lut, sample_atmosphere_lut
from streamjax.obs.band_response import band_response, incident_shortwave_coefficients, normalized_shortwave_coefficient
from streamjax.obs.planck import inverse_planck, planck
from streamjax.optics.longwave import emission, emissivity


ENGINE = Path(__file__).resolve().parents[4] / "models" / "engine"
DIGESTS = {
    "shared/physics/facetrtcore.cpp": "70ed9bab53350e2dad740fa711de52b03efbcc34f0859f78e1f9856098028463",
    "voxeleb/shader/budget.comp": "77f598eb77fa4c5b24b2216aa9b5236c8bcf20470e44fbc12a16020b56af27ee",
    "shared/shader/histream/functions.glsl": "88c21900a2608f4b435e3f855f90324ca28280e49e40b96611d31a37723f2fc3",
    "shared/io/fileio.cpp": "4322ba68af47cd73414eba316b09f303150be444d3073480b7924acc62f329d7",
    "shared/physics/atmosphere_lut.h": "5c1ad1048f77fc88524359b5b3df2d13271747f6f79cfad960d164a55b1bf068",
    "shared/histream/structs.h": "d0697fd35aeeb5fb384502d192c0e66afa8bcb6680ee9ca55b3774b2b37469c5",
}
PRELUDE = r"""
#include <array>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>
#include "radiation_spectrum.h"
#include "facet_thermal_shared.h"

using facetphysics::kStefanBoltzmann;
using std::exp;
using std::log;
using std::pow;
namespace facetvk { struct SurfaceOptics { float reflectance, transmittance, emission; }; }
struct SurfaceParameters { float tirReflectance, tirTransmittance; };
struct Scene {
    SurfaceParameters surface;
    uint32_t facetCount() const { return 1; }
};
const SurfaceParameters& surfaceForFacet(const Scene& scene, uint32_t) { return scene.surface; }
"""
SPECTRAL_GLUE = r"""
struct AtomCond { float wavelength, direct, diffuse; };
std::pair<std::vector<float>, std::vector<float>> shortwave(
    const std::vector<float>& esun_, const std::vector<float>& esky_, float fraction)
{
    const int N1 = 2001, N2 = 161;
    std::vector<AtomCond> wavesets(N1 + N2), m_unitShortwaveShapes;
    std::vector<float> fesun_(N1), fesky_(N1);
    const struct { struct { float direct; } lightxml; } xml{{fraction}};
    auto m_pVoxelebXml = &xml;
    // SHORTWAVE_NATIVE
    return {fesun_, fesky_};
}
"""
MAIN = r"""
int main(int argc, char** argv)
{
    if (argc < 2) return 1;
    const std::string mode = argv[1];
    std::cout << std::setprecision(17);
    if (mode == "longwave") {
        float refl, trans, sunlit, shaded, fraction;
        while (std::cin >> refl >> trans >> sunlit >> shaded >> fraction) {
            const std::array<std::vector<float>, 2> temperatures{{{sunlit, sunlit}, {shaded, shaded}}};
            const auto result = makeEnergyLongwaveOptics(Scene{{refl, trans}}, temperatures, {fraction, fraction});
            std::cout << voxelBudgetEmissivity(refl, trans) << ' ' << result[0].emission << '\n';
        }
    } else if (mode == "planck") {
        std::string wavelength, temperature, radiance;
        while (std::cin >> wavelength >> temperature >> radiance) {
            const float wave = std::stof(wavelength), kelvin = std::stof(temperature), l = std::stof(radiance);
            std::cout << atmospherePlanckRadiance(wave, kelvin) << ' '
                      << atmosphereInversePlanckTemperature(wave, l) << ' '
                      << Planck(wave, kelvin) << ' ' << InvPlanck(wave, l) << '\n';
        }
    } else if (mode == "bands") {
        float fraction;
        while (std::cin >> fraction) {
            std::vector<float> direct(2001), diffuse(2001);
            for (size_t i = 0; i < direct.size(); ++i) std::cin >> direct[i] >> diffuse[i];
            const auto result = shortwave(direct, diffuse, fraction);
            for (size_t i = 0; i < direct.size(); ++i)
                std::cout << result.first[i] << ' ' << result.second[i] << '\n';
        }
    } else if (mode == "coefficient") {
        std::string sample, integral, fraction;
        while (std::cin >> sample >> integral >> fraction) {
            float result = std::numeric_limits<float>::quiet_NaN();
            try { result = normalizedShortwaveCoefficient(std::stof(sample), std::stof(integral), std::stof(fraction)); }
            catch (const std::runtime_error&) {}
            std::cout << result << '\n';
        }
    } else if (mode == "center") {
        struct { std::vector<float> waves; } sensorxml;
        std::string line;
        while (std::getline(std::cin, line)) {
            // CENTER_NATIVE
        }
        for (const float wave : sensorxml.waves) std::cout << wave << '\n';
    } else if (mode == "atmosphere" && argc == 5) {
        AtmosphereXml s;
        s.lutFile = argv[2];
        s.model = argv[3];
        s.aerosol = argv[4];
        float wave, altitude, zenith, skyTemperature;
        std::string value;
        while (std::cin >> wave >> altitude >> zenith >> s.waterVapor >> s.visibility >> s.enabled
                        >> value >> skyTemperature) {
            const auto c = sampleAtmosphereLut(s, wave, altitude / 1000.0f, zenith);
            std::cout << c.transmittance << ' ' << c.pathRadiance << ' '
                      << atmosphereCorrectOutputValue(std::stof(value), s, wave, altitude, zenith, false) << ' '
                      << atmosphereCorrectOutputValue(std::stof(value), s, wave, altitude, zenith, true) << ' '
                      << atmosphereSkyOutputValue(s, wave, altitude, zenith, false, skyTemperature) << ' '
                      << atmosphereSkyOutputValue(s, wave, altitude, zenith, true, skyTemperature) << '\n';
        }
    } else {
        return 2;
    }
    return std::cin.eof() ? 0 : 3;
}
"""


# 在辐射量及导数对照期间启用双精度。
@pytest.fixture(autouse=True)
def double_precision():
    with jax.experimental.enable_x64():
        yield


# 按匹配模式截取原生辐射公式。
def _extract(source, pattern):
    match = re.search(pattern, source, re.M | re.S)
    assert match, pattern
    return match[0]


# 准备可切换计算类型的原生参照程序。
@pytest.fixture(scope="module")
def native(tmp_path_factory):
    sources = {}
    for name, expected in DIGESTS.items():
        source = (ENGINE / name).read_text(encoding="utf-8-sig")
        assert sha256(source.encode()).hexdigest() == expected, f"Review native reference {name}"
        sources[name] = source
    host = _extract(sources["shared/physics/facetrtcore.cpp"],
                    r"^std::vector<facetvk::SurfaceOptics> makeEnergyLongwaveOptics\b.*?^\}")
    voxel = _extract(sources["voxeleb/shader/budget.comp"], r"^    float emis = clamp\(1\.0 - refl - trans, 0\.0, 1\.0\);")
    voxel = re.sub(r"\b([01]\.0)\b", r"\1f", voxel)
    voxel = "float voxelBudgetEmissivity(float refl, float trans) { using std::clamp;" + voxel + " return emis; }"
    shader = sources["shared/shader/histream/functions.glsl"]
    planck_shader = _extract(shader, r"^ float Planck\(.*?^\}")
    inverse_shader = _extract(shader, r"^float InvPlanck\(.*?^\}")
    # GLSL pow uses float operands.
    planck_shader = planck_shader.replace("pow(wavelength, 5)", "pow(wavelength, 5.0)")
    inverse_shader = inverse_shader.replace("pow((wavelength),5)", "pow((wavelength),5.0)")
    shader = re.sub(r"(\d+\.\d+)", r"\1f", planck_shader + "\n" + inverse_shader)

    fileio = sources["shared/io/fileio.cpp"]
    grid = _extract(fileio, r"^    for \(int i = 0; i <  2001 ; i\+\+\).*?^    \}")
    weights = _extract(fileio, r"^    float TsEsky = 0,.*?m_unitShortwaveShapes\[i\]\.diffuse = .+?;\n    \}")
    center = _extract(fileio, r"^                        float num = std::stof\(line\);\n +sensorxml\.waves\.push_back\(num\);")
    spectral = SPECTRAL_GLUE.replace("// SHORTWAVE_NATIVE", grid + "\n" + weights)
    main = MAIN.replace("// CENTER_NATIVE", center)

    # Drop the renderer-only GLM helper and substitute the native settings struct
    # for the Vulkan-dependent include. The LUT and radiometric functions stay verbatim.
    header = sources["shared/physics/atmosphere_lut.h"]
    settings = _extract(sources["shared/histream/structs.h"], r"^struct AtmosphereXml\b.*?^\};")
    camera = _extract(header, r"^inline bool atmosphereSkyPixelZenith\b.*?^\}")
    header = header.replace('#include "../histream/structs.h"', settings).replace(camera, "")
    work = tmp_path_factory.mktemp("histream-radiometry")
    source, binary = work / "probe.cpp", work / "probe"
    source.write_text("\n".join((PRELUDE, header, host, voxel, shader, spectral, main)), encoding="utf-8")
    build = subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2",
                            "-I", str(ENGINE / "shared/physics"), "-I", str(ENGINE / "shared/shader/histream"),
                            str(source), "-o", str(binary)], capture_output=True, text=True)
    assert build.returncode == 0, build.stderr

    # 运行指定辐射计算并按行读取结果。
    def calculate(mode, rows, *args):
        inputs = "".join(" ".join(format(v, ".17g") for v in row) + "\n" for row in rows)
        result = subprocess.run([str(binary), mode, *map(str, args)], input=inputs, text=True,
                                capture_output=True, check=True)
        return np.loadtxt(result.stdout.splitlines(), ndmin=2)

    return calculate


# 检查前后向雅可比均有限且与差分相符。
def _assert_jacobian(forward, values, steps, *, rtol=2e-6, atol=1e-8):
    point = jnp.asarray(values, dtype=jnp.float64)
    offsets = jnp.diag(jnp.asarray(steps, dtype=jnp.float64))
    finite = jnp.stack([(forward(point + dx) - forward(point - dx)) / (2.0 * dx[i])
                        for i, dx in enumerate(offsets)], axis=-1)
    for differentiate in (jax.jacfwd, jax.jacrev):
        result = differentiate(forward)(point)
        assert np.isfinite(result).all()
        np.testing.assert_allclose(result, finite, rtol=rtol, atol=atol)


# 并列求热发射率及长波发射。
def _longwave(point):
    return jnp.stack((emissivity(point[0], point[1], variant="hs"), emission(*point, variant="hs")))


LONGWAVE = [
    [.04, .03, 319.0, 289.0, .58], [.7, .5, 324.0, 289.0, .44],
    [-.14, .06, .4, 289.0, .38], [.13, -.02, 1080.0, 291.0, .49],
]


# 检查长波发射率和辐射量的原生数值。
def test_longwave_native_emissivity_and_emission(native):
    points = jnp.asarray(LONGWAVE + [
        [.23, .18, 333.0, 285.0, 0.0], [.06, .015, 307.0, 279.0, 1.0],
        [1.2, -.1, 319.0, 289.0, .58], [0.0, 0.0, 1.0, 1000.0, .75],
    ])
    np.testing.assert_allclose(jax.vmap(_longwave)(points), native("longwave", points), rtol=3e-7, atol=1e-10)


# 核查长波公式光滑区间内的导数。
@pytest.mark.parametrize("point", LONGWAVE)
def test_longwave_interior_jacobian(point):
    _assert_jacobian(_longwave, point, [1e-5, 1e-5, 1e-3, 1e-3, 1e-5])


# 并列评价普朗克辐射与逆函数亮温。
def _planck_pair(point):
    wavelength, temperature, radiance = point
    return jnp.stack((planck(temperature, wavelength, variant="hs"),
                      inverse_planck(radiance, wavelength, variant="hs")))


# 按参照程序的波长约定整理输入。
def _native_planck(native, points):
    # JAX exposes nm throughout. The host uses µm for arguments <= 50.
    return native("planck", [(wave / 1000 if wave <= 50 else wave, temp, rad) for wave, temp, rad in points])


# 核对热波段主机及着色器的普朗克结果。
def test_planck_native_host_and_shader_in_thermal_bands(native):
    points = jnp.asarray([
        [2550.0, 289.0, .03], [3600.0, 315.0, .4], [10790.0, 298.0, 8.7],
        [12450.0, 341.0, 13.2], [16000.0, 125.0, 1.3], [50000.0, 528.5, .12],
    ])
    expected = _native_planck(native, points)
    calculated = jax.vmap(_planck_pair)(points)
    np.testing.assert_allclose(calculated, expected[:, :2], rtol=8e-8, atol=0)
    np.testing.assert_allclose(calculated, expected[:, 2:], rtol=2e-6, atol=0)


# 检查下限处理和无效辐亮度输入。
@pytest.mark.parametrize(("dtype", "tolerance"), [(jnp.float64, 8e-8), (jnp.float32, 2e-6)])
def test_planck_native_host_floors_and_invalid_radiance(native, dtype, tolerance):
    points = np.asarray([
        [350.0, -5.0, 1.0], [11000.0, 280.0, 0.0], [11000.0, 280.0, -2.0],
        [11000.0, 280.0, np.inf], [11000.0, 280.0, np.nan], [.0005, 300.0, .1],
        [10000000.0, .7, 14.0], [10000000.0, np.nan, 14.0],
    ])
    expected = _native_planck(native, points)[:, :2]
    result = jax.vmap(_planck_pair)(jnp.asarray(points, dtype=dtype))
    np.testing.assert_allclose(result, expected, rtol=tolerance, atol=0)


# 对正逆普朗克公式进行分量扰动。
@pytest.mark.parametrize("point", [
    [350.0, 275.0, .13], [10100.0, 296.0, 8.8],
    [14000.0, 330.0, -1.0], [10000000.0, .7, 14.0], [.0005, 300.0, .4],
])
def test_planck_interior_jacobian(point):
    _assert_jacobian(_planck_pair, point, [min(point[0] / 20, .01), 1e-3, 1e-5])


# 核对波段中心和不同直射比例的短波系数。
def test_band_centers_and_native_shortwave_coefficients(native):
    centers = np.asarray([430.125, 559.5625, 820.0, 2399.375, 3049.5, 10790.25])
    expected_centers = native("center", centers[:, None]).ravel()
    for kind in ("optical", "thermal"):
        np.testing.assert_array_equal(band_response(centers, 100.0, 12.0, kind=kind, variant="hs"), expected_centers)
        _assert_jacobian(lambda x: band_response(x, kind=kind, variant="hs"), centers, np.full_like(centers, .01))

    # Dyadic spectra keep native float32 trapezoidal accumulation exact on the 1 nm grid.
    axis = np.arange(2001)
    direct = 1.0 + (axis % 23) / 16.0
    diffuse = .25 + (axis % 7) / 32.0
    for fraction in (0.0, .33, .81, 1.0):
        expected = native("bands", [[fraction, *np.column_stack((direct, diffuse)).ravel()]])
        result = jnp.stack(incident_shortwave_coefficients(direct, diffuse, fraction), axis=-1)
        np.testing.assert_allclose(result, expected, rtol=1.5e-7, atol=0)
        np.testing.assert_allclose(result.sum(axis=0), np.asarray([fraction, 1 - fraction]) * 1000, rtol=1e-13, atol=0)


# 验证标量光谱系数及其内部雅可比。
def test_shortwave_scalar_coefficients_and_interior_jacobian(native):
    points = jnp.asarray([
        [1.0, 25.0, .5], [1.0, 0.0, 0.0], [2.0, 0.0, .4], [-1.0, 22.0, .4],
        [1.0, -25.0, 0.0], [1.0, 25.0, -.5], [1.0, 25.0, 1.1], [np.inf, 25.0, .5],
        [1.0, np.nan, .5], [1.0, 25.0, np.nan], [1e38, .1, 1.0],
    ])
    np.testing.assert_allclose(normalized_shortwave_coefficient(*points.T), native("coefficient", points).ravel(),
                               rtol=1.5e-7, atol=0)
    _assert_jacobian(lambda p: normalized_shortwave_coefficient(*p), [1.7, 1850.0, .67], [1e-5, .01, 1e-5])

    direct, diffuse = jnp.linspace(.25, 2.0, 2001), jnp.linspace(1.0, .3, 2001)

    # 选取直射和散射序列的边界与内部样本。
    def selected_coefficients(point):
        d, f = incident_shortwave_coefficients(direct.at[440].set(point[0]), diffuse.at[-1].set(point[1]), point[2])
        return jnp.array([d[0], d[440], d[-1], f[0], f[900], f[-1]])

    _assert_jacobian(selected_coefficients, [1.4, .51, .65], [1e-5, 1e-5, 1e-5])

# 准备两个版本的查找表及不存在的文件路径。
@pytest.fixture
def atmosphere_tables(tmp_path):
    v2 = tmp_path / "v2.csv"
    rows = ["atmosphere_model,aerosol,water_vapor_cm,visibility_km,altitude_km,zenith_deg,wavelength_nm,transmittance,path_radiance"]
    for iw, iv, ia, iz in product(range(2), repeat=4):
        coord = (1.0 + 2 * iw, 12.0 + 20 * iv, .5 + 2.0 * ia, 18.0 + 44.0 * iz)
        slope = .018 * iw + .036 * iv + .061 * ia + .092 * iz
        pair = ("midlatitude-summer", "rural") if (iw, iv, ia, iz) != (1, 1, 1, 1) else ("tropical", "urban")
        # Unsorted wavelengths, short spectra, a duplicated low endpoint, and one
        # corner from a foreign model on the shared axes.
        waves = [11000, 450, 800, 9200] if ia else [11000, 450, 9200]
        if (iw, iv, ia, iz) == (0, 0, 0, 0):
            waves += [450]
        for index, wave in enumerate(waves):
            tau = .64 + slope + .022 * index
            path = .4 + 8.0 * slope + .31 * index
            rows.append(",".join(map(str, (*pair, *coord, wave, tau, path))))
    v2.write_text("\n".join(rows) + "\n")
    v1 = tmp_path / "v1.txt"
    v1.write_text("visibility_km altitude_km zenith_deg wavelength_nm transmittance path_radiance\n"
                  "23 1.0 20 9000 1.10 -0.1\n23 1.0 20 11000 0.62 2.0\n"
                  "23 1.0 55 9000 0.64 1.5\n23 1.0 55 11000 0.42 3.0\n")
    return {"v1": v1, "v2": v2, "missing": tmp_path / "absent.csv"}


# 对同一输入收集大气修正项及传感器产品。
def _atmosphere_columns(point, enabled, *, lut):
    wave, altitude, zenith, water, visibility, value, sky_temp = point
    settings = dict(lut=lut, enabled=enabled, water_vapor_cm=water, visibility_km=visibility)
    correction = sample_atmosphere_lut(lut, wave, altitude / 1000.0, zenith, water_vapor_cm=water,
                                       visibility_km=visibility, enabled=enabled)
    return jnp.stack((
        *correction,
        atmosphere(value, wave, altitude, zenith, **settings),
        atmosphere(value, wave, altitude, zenith, temperature_output=True, **settings),
        atmosphere_sky_output(wave, altitude, zenith, sky_temperature=sky_temp, **settings),
        atmosphere_sky_output(wave, altitude, zenith, sky_temperature=sky_temp, temperature_output=True, **settings),
    ))


ATMOSPHERE = [
    [9600.0, 1480.0, 36.0, 1.7, 21.0, 295.0, 267.0],
    [9600.0, 1480.0, -36.0, 1.7, 21.0, 295.0, 267.0],
    [580.0, 1480.0, 36.0, 1.7, 21.0, .4, 267.0],
    [10600.0, 2800.0, 75.0, 4.0, 44.0, 289.0, 267.0],
    [450.0, 500.0, 18.0, 1.0, 12.0, .25, 267.0],
]


# 检查大气查找表启停及传感器端结果。
@pytest.mark.parametrize(("table", "model", "aerosol"), [
    ("v2", "midlatitude-summer", "rural"), ("v2", "tropical", "urban"),
    ("v2", "absent", "rural"), ("v1", "midlatitude-summer", "rural"),
    ("missing", "midlatitude-summer", "rural"),
])
def test_atmosphere_native_lut_and_sensor_products(native, atmosphere_tables, table, model, aerosol):
    path = atmosphere_tables[table]
    lut = load_atmosphere_lut(path, model=model, aerosol=aerosol)
    points = jnp.asarray(ATMOSPHERE + [
        [14001.0, -150.0, 89.0, 1.7, 21.0, 285.0, 105.0],
        [300.0, 500.0, 18.0, 1.7, 21.0, .24, 105.0],
        [10700.0, 1480.0, 36.0, 1.7, 21.0, 0.0, 267.0],
        [10700.0, 1480.0, 36.0, 1.7, 21.0, np.nan, 267.0],
    ])
    for enabled in (True, False):
        rows = [(*row[:5], enabled, *row[5:]) for row in points]
        expected = native("atmosphere", rows, path, model, aerosol)
        result = jax.jit(jax.vmap(lambda p: _atmosphere_columns(p, enabled, lut=lut)))(points)
        np.testing.assert_allclose(result, expected, rtol=3e-6, atol=1e-8)


# 核查大气插值及订正的局部导数。
@pytest.mark.parametrize(("point", "enabled"), [
    (ATMOSPHERE[0], True), (ATMOSPHERE[1], True), (ATMOSPHERE[2], True),
    (ATMOSPHERE[3], True), (ATMOSPHERE[2], False),
])
def test_atmosphere_interior_jacobian(atmosphere_tables, point, enabled):
    lut = load_atmosphere_lut(atmosphere_tables["v2"])
    _assert_jacobian(lambda p: _atmosphere_columns(p, enabled, lut=lut),
                     point, [.01, .01, .001, 1e-4, 1e-4, 1e-5, 1e-4])
