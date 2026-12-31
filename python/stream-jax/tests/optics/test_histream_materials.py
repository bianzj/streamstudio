"""HiStream native leaf spectra and the JAX project material adapter."""

import os
from hashlib import sha256
from pathlib import Path
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from streamjax.core.settings import default_settings
from streamjax.io.histream_rt import _spectra
from streamjax.optics.liberty import liberty_default_parameters, make_liberty_tables
from streamjax.optics.material import HiStreamMaterial, resolve_spectral_material
from streamjax.optics.tables import make_tables


NATIVE = Path(__file__).resolve().parents[4] / "models" / "engine" / "shared" / "optics"
WAVELENGTHS = np.array([400., 550.5, 680., 850., 1445.8, 2400., 2500., 10500.])
OVERRIDE = {"chlorophyll": 345., "water": 145.}


# 提供原生叶光谱计算接口。
@pytest.fixture(scope="module")
def native(tmp_path_factory):
    binary = tmp_path_factory.mktemp("leaf-spectrum") / "native_leaf"
    subprocess.run([
        os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-I", str(NATIVE),
        str(Path(__file__).with_name("leaf_reference.cpp")), str(NATIVE / "liberty.cpp"),
        str(NATIVE / "leaf_optics.cpp"), "-o", str(binary),
    ], check=True)

    # 把成对的反射和透射输出转为两行光谱。
    def spectrum(model, parameters):
        result = subprocess.run([str(binary), model, str(NATIVE / "optipar_new.csv")],
                                input=" ".join(map(str, parameters)), text=True,
                                capture_output=True, check=True)
        return np.fromstring(result.stdout, sep=" ").reshape((-1, 2)).T

    return spectrum


# 在材料光学检查期间启用双精度。
@pytest.fixture(autouse=True)
def double_precision():
    with jax.experimental.enable_x64():
        yield


# 从工程光学结果提取首个材料的反透射谱。
def _project_rho_tau(record, base, wavelengths=WAVELENGTHS):
    bands = jnp.asarray(wavelengths)
    result = _spectra((record["name"],), {"spectra": [record]}, bands, bands, base, None, None, default_settings("fe"))
    return np.asarray(result[:2])[:, 0]


# 与原生 1 nm 内核核对 LIBERTY 工程光谱。
@pytest.mark.parametrize("override", [{}, OVERRIDE])
def test_histream_liberty_project_spectra_match_native_1nm_kernel(native, tmp_path, override):
    record = {"name": "needle", "model": "Liberty", "params": override, "refTir": .035, "tauTir": .01}
    parameters = np.asarray(liberty_default_parameters()).copy()
    if override:
        parameters[[5, 6]] = [override["chlorophyll"], override["water"]]
    native_spectrum = native("liberty-1nm", parameters)
    expected = np.array([np.interp(WAVELENGTHS, np.arange(400., 2501.), values) for values in native_spectrum])
    expected[:, -1] = [.035, .01]
    actual = _project_rho_tau(record, tmp_path)
    np.testing.assert_allclose(actual, expected, atol=2e-7, rtol=1e-6)
    print(f"3D LIBERTY maximum native spectral difference {np.max(np.abs(actual-expected)):.3e}")


# 验证经材料组装及波段转换后仍能求导。
def test_histream_liberty_assembly_differentiates_through_bands():
    tables = make_liberty_tables()
    parameters = np.asarray(liberty_default_parameters())

    # 将反射率与透射率堆叠为求导输出。
    @jax.jit
    def forward(params):
        material = HiStreamMaterial(parameters=params, tir_reflectance=.035)
        optics = resolve_spectral_material(material, WAVELENGTHS, kind="liberty", liberty_tables=tables)
        return jnp.stack(optics[:2])

    steps = 1e-5 * np.maximum(np.abs(parameters), .001)
    offsets = np.diag(steps)
    batched = jax.jit(jax.vmap(forward))
    delta = np.asarray(batched(parameters + offsets) - batched(parameters - offsets))
    difference = np.moveaxis(delta / (2 * steps[:, None, None]), 0, -1)
    for differentiation in (jax.jacfwd, jax.jacrev):
        observed = differentiation(forward)(parameters)
        np.testing.assert_allclose(observed, difference, atol=5e-8, rtol=1e-5)
        assert np.any(np.abs(observed[:, :-1, :]) > .01)
        np.testing.assert_array_equal(observed[:, -1, :], 0.)


# 区分 PROSPECT 计算和外部光谱的工程分派。
def test_histream_prospect_and_imported_spectra_keep_their_project_routing(native, tmp_path):
    prospect = {"name": "broadleaf", "model": "Prospect", "params": {"Cab": 35., "Cw": .025}, "refTir": .11}
    native_spectrum = native("prospect", [1.5, 35., .025, .01, 0.])
    wavelengths = WAVELENGTHS[[0, 1, 2, 3, 4, 5, 7]]
    expected = np.array([np.interp(wavelengths, np.arange(400., 2401.), values) for values in native_spectrum])
    expected[:, -1] = [.11, 0.]
    np.testing.assert_allclose(_project_rho_tau(prospect, tmp_path, wavelengths), expected, atol=2e-5, rtol=0)
    (tmp_path / "panel.txt").write_text("0.4 0.7 0.85\n0.10 0.22 0.5\n0.05 0.15 0.25\n", encoding="utf-8")
    panel = {"name": "panel", "model": "file", "fileName": "panel.txt", "refTir": .08, "tauTir": .03}
    actual = _project_rho_tau(panel, tmp_path, [400., 550., 700., 850., 10500.])
    np.testing.assert_allclose(actual, [[.10, .16, .22, .5, .08], [.05, .10, .15, .25, .03]], atol=1e-12)


# 构建原生材料光学参照。
@pytest.fixture(scope="module")
def native_material(tmp_path_factory):
    shared = NATIVE.parent
    source = (shared / "histream/compo.cpp").read_text(encoding="utf-8")
    assert sha256(source.encode()).hexdigest() == "f49c3c2f8eb81d9fb6a69c58fa3cbfdcea2ba39189a39a4ea59a6dad202c9451"

    # 按函数起点及结束花括号提取原始实现。
    def function(signature):
        start = source.index(signature)
        return source[start:source.index("\n}", start) + 2]

    header = r"""
#include "leaf_optics.h"
#include "soil_tir_emissivity.h"
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <vector>
enum class spectralType { CUSTOM, PROSPECT, LIBERTY, BSM, OTHER };
constexpr int N1 = 2001;
struct Spectral { float reflectance, transmittance, specularFraction = 0, specularRoughness = .25f; };
struct BSMParam { float SMC, BSMBrightness, BSMlat, BSMlon; };
struct OptCoeff { std::vector<float> wl_, nr_, kdm_, kab_, kw_, ks_, gsv1_, gsv2_, gsv3_, nw_; };
struct SpectralXml {
    spectralType type;
    std::string spectralName, path;
    std::vector<float> reflectances, transmittance;
    struct { float Cab, Cw, Cdm, Cs, N; } fp;
    BSMParam bsm;
    liberty::Parameters needle;
    float refl_tir, tau_tir, refl_tir_wet;
    bool specularEnabled;
    float specularFraction, specularRoughness;
};
struct Compo {
    static void bsm(const OptCoeff&, BSMParam, std::vector<Spectral>&);
    static std::vector<Spectral> resolveSpectrals(const SpectralXml&, const std::vector<float>&,
                                                 const std::vector<float>&, const OptCoeff&);
};
"""
    kernels = "\n".join(map(function, ("float bounded(", "float wavelengthMicrometres(", "float wavelengthNanometres(",
                                       "std::vector<float> parseSpectrumRow(", "void readSpectrumFile(",
                                       "float interpolateValue(", "std::vector<Spectral> Compo::resolveSpectrals(",
                                       "void Compo::bsm(")))
    driver = r"""
int main(int argc, char** argv) {
    OptCoeff coefficients;
    std::ifstream file(argv[1]);
    std::string line;
    std::getline(file, line);
    while (std::getline(file, line)) {
        const auto v = parseSpectrumRow(line);
        if (v.size() < 18) return 2;
        coefficients.wl_.push_back(v[0]); coefficients.nr_.push_back(v[1]);
        coefficients.kab_.push_back(v[2]); coefficients.ks_.push_back(v[4]);
        coefficients.kw_.push_back(v[5]); coefficients.kdm_.push_back(v[6]);
        coefficients.gsv1_.push_back(v[14]); coefficients.gsv2_.push_back(v[15]);
        coefficients.gsv3_.push_back(v[16]); coefficients.nw_.push_back(v[17]);
    }
    SpectralXml m{};
    m.type = spectralType::BSM;
    m.spectralName = "soil";
    m.specularEnabled = true;
    m.specularFraction = .3f;
    m.specularRoughness = .62f;
    m.refl_tir = .12f;
    m.tau_tir = .03f;
    m.refl_tir_wet = .075f;
    std::vector<float> wavelengths;
    int count;
    if (!(std::cin >> count)) return 3;
    for (int i = 0; i < count; ++i) { float w; std::cin >> w; wavelengths.push_back(w); }
    std::cout << std::setprecision(17);
    while (std::cin >> m.bsm.BSMBrightness >> m.bsm.BSMlat >> m.bsm.BSMlon >> m.bsm.SMC) {
        for (const auto& v : Compo::resolveSpectrals(m, wavelengths, {}, coefficients))
            std::cout << v.reflectance << ' ' << v.transmittance << ' '
                      << v.specularFraction << ' ' << v.specularRoughness << '\n';
    }
}
"""
    build = tmp_path_factory.mktemp("native-material")
    program, binary = build / "material_reference.cpp", build / "material_reference"
    program.write_text(header + kernels + driver, encoding="utf-8")
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-I", str(NATIVE),
                    "-I", str(shared / "physics"), str(program), str(NATIVE / "liberty.cpp"),
                    str(NATIVE / "leaf_optics.cpp"), "-o", str(binary)], check=True)

    # 把输出重排为样本、波长和四项物理量。
    def run(params):
        fields = [len(WAVELENGTHS), *WAVELENGTHS, *np.asarray(params).ravel()]
        result = subprocess.check_output([binary, NATIVE / "optipar_new.csv"], input=" ".join(map(str, fields)), text=True)
        return np.loadtxt(result.splitlines()).reshape((-1, WAVELENGTHS.size, 4))

    return run


# 验证 BSM 短波、热波段及其梯度。
def test_bsm_material_native_shortwave_and_thermal_with_gradient(native_material):
    settings = default_settings("fe")
    tables = make_tables(settings=settings)
    points = jnp.array([[.28, 24.3, 42.8, m] for m in (.02, .3, .25, .84)])

    # 把各光学分量沿末轴堆叠。
    def spectral(params):
        material = HiStreamMaterial(parameters=params, tir_reflectance=.12, tir_transmittance=.03,
                                    wet_tir_reflectance=.075, specular_enabled=True,
                                    specular_fraction=.3, specular_roughness=.62)
        spectrum = resolve_spectral_material(material, WAVELENGTHS, kind="bsm", table=tables, settings=settings)
        return jnp.stack(spectrum, axis=-1)

    np.testing.assert_allclose(jax.jit(jax.vmap(spectral))(points), native_material(points), rtol=1e-5, atol=4e-7)
    step = np.array([1e-5, 1e-3, 1e-3, 1e-5])
    batch = jax.jit(jax.vmap(spectral))
    fd = np.moveaxis((batch(points[1] + np.diag(step)) - batch(points[1] - np.diag(step))) / (2 * step[:, None, None]), 0, -1)
    for derivative in (jax.jacfwd, jax.jacrev):
        np.testing.assert_allclose(derivative(spectral)(points[1]), fd, rtol=1e-5, atol=4e-8)
