"""FacetEB window forcing and material optics checked against the native CPU kernels."""

import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
from textwrap import dedent

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import enable_x64

from streamjax.forcing.spectral_bins import bin_spectrum, facet_window_irradiance, spectral_bins
from streamjax.optics.window_average import facet_window_optics, window_average
from streamjax.radiation.facet_graph import facet_areas_from_vertices, load_facet_graph, longwave_transfer
from streamjax.radiation.facet_shortwave import facet_shortwave, thermal_sunlit_fraction


ROOT = Path(__file__).resolve().parents[4]
PHYSICS = ROOT / "models/engine/shared/physics"
RESOURCES = ROOT / "models/engine/resources/shared"
GRAPH_FIXTURE = Path(__file__).resolve().parents[1] / "radiation/facetrt_reference"
PHYSICS_HASHES = {
    "physical_constants.h": "5116345b6daf78bd78420603489197f0d061b48e2225f457a4a96fb1665240cb",
}
RESOURCE_HASHES = {
    "Esun_.dat": "8f01cf82211610e880c2631fd923301f8a474c866ea5cce7ff5d86bd483b6464",
    "Esky_.dat": "596e6002677e7c16fa6a2dfb8fa42718889b2e0a1ab44fb97b7496c8e6c3b8e1",
}
NATIVE_RTOL = 1e-5  # The extracted C++ code computes float32 outputs.


# 检查 PAR 边界两侧的采样点不会在分组时丢失。
def test_stream_par_grouping_keeps_the_crossing_samples():
    with enable_x64():
        direct = jnp.arange(1., 2002.)
        diffuse = direct * .5
        reference = spectral_bins(direct, diffuse, width=1)
        grouped = spectral_bins(direct, diffuse, width=76)
        assert 301 in np.asarray(grouped.last)
        photons = lambda bins: jnp.sum((bins.direct + bins.diffuse) * bins.photon)
        np.testing.assert_allclose(photons(grouped), photons(reference), rtol=1e-14)
        np.testing.assert_allclose(bin_spectrum(direct, width=76) * (grouped.last - grouped.first), grouped.direct)


# 校验固定源码摘要后返回原始文本。
def _pinned_text(path, expected):
    source = path.read_text(encoding="utf-8")
    assert hashlib.sha256(source.encode("utf-8")).hexdigest() == expected, path
    return source


# 同时准备短波与长波原生参照接口。
@pytest.fixture(scope="module")
def native(tmp_path_factory):
    source = (PHYSICS / "facetrtcore.cpp").read_text(encoding="utf-8").splitlines()
    vulkan = (PHYSICS / "facetrt_vulkan.cpp").read_text(encoding="utf-8").splitlines()
    _pinned_text(PHYSICS / "physical_constants.h", PHYSICS_HASHES["physical_constants.h"])

    # 截取指定行号范围并去除公共缩进。
    def lines(first, last):
        return dedent("\n".join(source[first - 1:last]))

    build = tmp_path_factory.mktemp("facet-window-native")
    sections = [
        (173, 173), (186, 186), (195, 195), (483, 491), (548, 551), (569, 572), (855, 862),
        (918, 960), (967, 1014), (1043, 1214), (1320, 1334), (1488, 1492),
        (1709, 1743), (1751, 1840), (1846, 1880), (2852, 2968), (4719, 4782),
    ]
    host_sections = [(6026, 6029), (7275, 7285), (7288, 7310), (7317, 7328)]
    kernels = "\n\n".join(lines(*section) for section in sections)
    host = tuple(lines(*section) for section in host_sections)
    digest = hashlib.sha256("\n\n".join((kernels, *host)).encode("utf-8")).hexdigest()
    assert digest == "5c93a38120c5270412d793b17088bcccd6796b16b6b9291bd0fc81e3ed0a2c6f", "Review the extracted FacetEB kernels"
    # Compile the native helpers and the unmodified arithmetic/conditions of
    # the host loop. Output instrumentation replaces the downstream GPU solve.
    replay = f"""
void replayWindows(const char* xml, const ShortwaveSpectrum& shortwaveSpectrum,
                   const Scene& scene, const std::vector<float>& sunlit,
                   float totalShortwave, float cosineSolarZenith, const CpuGraph& graph)
{{
    {host[0]}
    {host[1]}
    const float diffuseSpectrumIntegral = shortwaveSpectrum.integrate(
        shortwaveSpectrum.diffuse, 0, shortwaveSampleCount - 1);
    std::cout << directSpectrumIntegral << ' ' << diffuseSpectrumIntegral << '\\n';
    {host[2]}
    std::cout << firstSample << ' ' << lastSample << ' ' << directFraction
              << ' ' << diffuseFraction;
    if (directFraction + diffuseFraction <= 1.0e-10f) {{
        std::cout << " 0 0 0 0\\n";
        continue;
    }}
    {host[3]}
    std::cout << " 1 " << windowDirectNormal << ' ' << windowDiffuse
              << ' ' << (parWindow ? windowWavelength / kPhotonDivisor : 0.0f);
    for (const auto& o : windowOptics)
        std::cout << ' ' << o.reflectance << ' ' << o.transmittance << ' ' << o.directIrradiance;
    if (graph.diagnostics.surfaceCount > 0) {{
        const auto solved = solveCpu(graph, windowOptics, [](int, const std::string&) {{}}, windowDiffuse);
        const auto incident = incidentIrradianceCpu(graph, solved, windowOptics, windowDiffuse);
        for (size_t side = 0; side < solved.radiosity.size(); ++side)
            std::cout << ' ' << solved.radiosity[side] << ' ' << incident[side];
    }}
    std::cout << '\\n';
    }}
    }}
}}
"""
    ground_start = next(i for i, line in enumerate(vulkan) if line.startswith("float groundBoundaryRadiosity("))
    ground = "\n".join(vulkan[ground_start:ground_start + 8])
    assert hashlib.sha256(ground.encode("utf-8")).hexdigest() == "d2847b403303f204ab269c337dbd6efa74cc447077b1ac969c185f1d4fe63bb0"
    header = ('#include "physical_constants.h"\n'
              'constexpr float kStefanBoltzmann = static_cast<float>(physconst::kStefanBoltzmann);\n'
              f"namespace facetvk {{\n{ground}\n}}\n"
              + kernels + replay)
    (build / "facet_window_kernels.inc").write_text(header, encoding="utf-8")
    binary = build / "facet_window_reference"
    subprocess.run([
        os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-I", str(build), "-I", str(PHYSICS),
        str(Path(__file__).with_name("facet_window_reference.cpp")), "-o", str(binary),
    ], check=True)

    # 按参照程序输入顺序整理可见性图字段。
    def graph_fields(graph):
        fields = []
        for vector in (*graph[:4], graph.neighbor, graph.edge_count, graph.ground_side, graph.ground_weight):
            fields.extend([len(vector), *np.asarray(vector)])
        return fields

    # 解析宽波段总量、各窗口及材料光学结果。
    def forward(width, sw, cosine, direct, diffuse, *, materials=(), facets=(), objects=0, strength=0, graph=None):
        fields = [width, sw, cosine]
        for spectrum in (direct, diffuse):
            fields.extend([len(spectrum), *spectrum])
        fields.extend([len(materials), objects, strength])
        for material in materials:
            for spectrum in material:
                fields.extend([len(spectrum), *spectrum])
        fields.append(len(facets))
        for facet in facets:
            fields.extend(facet)
        command = [str(binary)]
        if graph is not None:
            command.append("shortwave")
            fields.extend(graph_fields(graph))
        result = subprocess.run(command, input=" ".join(map(str, fields)), text=True,
                                capture_output=True, check=True)
        totals, *rows = result.stdout.splitlines()
        totals = np.fromstring(totals, sep=" ")
        rows = [np.fromstring(line, sep=" ") for line in rows]
        optical = [row[8:] for row in rows if row[4]]
        return totals, np.stack([row[:8] for row in rows]), np.asarray(optical)

    # 将原生长波输出恢复为每行三项。
    def longwave(graph, sky, rho, tau, sunlit, shaded, fraction, iterations=64):
        fields = [*graph_fields(graph), sky, iterations]
        for vector in (rho, tau, sunlit, shaded, fraction):
            fields.extend([len(vector), *np.asarray(vector)])
        result = subprocess.run([str(binary), "longwave"], input=" ".join(map(str, fields)),
                                text=True, capture_output=True, check=True)
        return np.fromstring(result.stdout, sep=" ").reshape(-1, 3)

    return forward, longwave


# 构造不同谱形的直射和散射测试输入。
@pytest.fixture(scope="module")
def reference_spectra():
    profiles = []
    for name, fraction in zip(RESOURCE_HASHES, (0.71, 0.29)):
        source = _pinned_text(RESOURCES / name, RESOURCE_HASHES[name])
        raw = np.loadtxt(StringIO(source), max_rows=2001)
        integral = np.sum(0.5 * (raw[1:] + raw[:-1])) / 1000
        profiles.append(fraction * raw / integral)
    return tuple(profiles)


# 核对窗口分组和法向直射，并检查水平能量还原。
@pytest.mark.parametrize("width,sw,cosine", [(137, 680, .71), (137, 980, .082), (137, 120, 5e-5), (1300, 680, .71)])
@enable_x64()
def test_spectral_bins_and_beam_match_native(native, reference_spectra, width, sw, cosine):
    direct, diffuse = reference_spectra
    totals, windows, _ = native[0](width, sw, cosine, direct, diffuse)
    bins = jax.jit(lambda d, sky: spectral_bins(d, sky, width=width, variant="fe"))(direct, diffuse)
    forcing = facet_window_irradiance(bins, sw, cosine)
    np.testing.assert_array_equal(np.stack([bins.first, bins.last], axis=-1), windows[:, :2])
    assert 700 in bins.windows.edges_nm and bins.windows.edges_nm[-1] == 2400
    np.testing.assert_allclose([bins.direct_total, bins.diffuse_total], totals, rtol=NATIVE_RTOL)
    np.testing.assert_array_equal(forcing.active, windows[:, 4])
    computed = np.stack([bins.direct, bins.diffuse, forcing.direct_normal,
                         forcing.diffuse_horizontal, bins.photon], axis=-1)
    expected = windows[:, [2, 3, 5, 6, 7]]
    print(f"width={width}, SW={sw}, cosZ={cosine}, windows={len(windows)} "
          f"max absolute native error={np.max(np.abs(computed - expected), axis=0)}")
    np.testing.assert_allclose(computed, expected, rtol=NATIVE_RTOL, atol=1e-13)
    np.testing.assert_allclose(np.sum(forcing.direct_normal * cosine + forcing.diffuse_horizontal), sw,
                               rtol=1e-12)


# 零权重尾窗不参与辐照分配。
@enable_x64()
def test_spectral_bins_leave_zero_weight_tail_inactive(native, reference_spectra):
    direct, diffuse = (np.where(np.arange(2001) <= 1200, v, 0.0) for v in reference_spectra)
    _, expected, _ = native[0](137, 680, .71, direct, diffuse)
    bins = spectral_bins(direct, diffuse, width=137, variant="fe")
    forcing = facet_window_irradiance(bins, 680, .71)
    inactive = ~np.asarray(forcing.active)
    assert np.any(inactive) and np.any(~inactive)
    np.testing.assert_array_equal(forcing.active, expected[:, 4])
    np.testing.assert_array_equal(forcing.direct_normal[inactive], 0)
    np.testing.assert_array_equal(forcing.diffuse_horizontal[inactive], 0)


# 核对谱窗能量、尾部处理及宽波段回退。
@enable_x64()
def test_native_window_optics_energy_tail_and_broadband_fallback(native, reference_spectra):
    direct, diffuse = reference_spectra
    wavelength = np.arange(400, 2401)
    red_edge = 1 / (1 + np.exp((700 - wavelength) / 12))
    materials = [
        ((), (), .08 + .34 * red_edge, .03 + .17 * red_edge),
        ((), (), [.2, .45, .61], [.53, .57, .59]),
        ([.1, .3, .25, .29], [], [], []),
        ([.18, .35], [.01, .03], [], []),
    ]
    facets = [
        (0, 1.11, .78, .64, 0.12),
        (1, 1.8, -.52, 0.14, .73),
        (2, 1.04, .33, .46, 0.),
        (3, .86, .67, .93, 0.),
    ]
    _, _, expected = native[0](137, 680, .71, direct, diffuse, materials=materials, facets=facets,
                            objects=2, strength=.72)
    bins = spectral_bins(direct, diffuse, width=137, variant="fe")
    forcing = facet_window_irradiance(bins, 680, .71)
    optics = []
    for f, (material, texture, cosine, sunlit_top, sunlit_bottom) in enumerate(facets):
        rho, tau, energy_rho, energy_tau = map(np.asarray, materials[material])
        values = facet_window_optics(
            rho, tau, direct + diffuse, cosine_incidence=np.array([cosine, -cosine]),
            sunlit_fraction=np.array([sunlit_top, sunlit_bottom]), direct_normal=forcing.direct_normal,
            diffuse=forcing.diffuse_horizontal, energy_reflectance=energy_rho, energy_transmittance=energy_tau,
            windows=bins.windows, is_object=f < 2, texture_factor=texture, hapke_strength=.72,
        )
        optics.append(np.stack(values, axis=-1))
    computed = np.moveaxis(np.stack(optics), -2, 0).reshape(expected.shape)
    print(f"window optics max absolute native error by rho/tau/beam: "
          f"{np.max(np.abs(computed - expected).reshape(-1, 3), axis=0)}")
    np.testing.assert_allclose(computed, expected, rtol=NATIVE_RTOL, atol=1e-12)


# 检查材料尾部延拓及无权重时的中点取值。
@enable_x64()
def test_window_average_repeats_material_tail_and_uses_midpoint_without_weight():
    # Width 137 gives an inclusive first window from 400 through 537 nm.
    material = jnp.array([.1, .2, .4])
    zero_weight = jnp.zeros(2001)
    result = window_average(material, zero_weight, width=137)
    np.testing.assert_array_equal(result, np.full(result.shape, .4))
    # First sample is the end point and the second is interior.
    result = window_average(material, zero_weight.at[:2].set(1.0), width=137)
    np.testing.assert_allclose(result[0], (.5 * .1 + .2) / 1.5, rtol=1e-15)
    np.testing.assert_array_equal(result[1:], np.full(result.shape[0] - 1, .4))


# 比较自动微分并保留中心差分供额外断言。
def _check_gradient(forward, baseline, step=1e-4):
    forward = jax.jit(forward)
    shifted = jnp.eye(baseline.size, dtype=baseline.dtype) * step
    plus = jax.vmap(forward)(baseline + shifted)
    minus = jax.vmap(forward)(baseline - shifted)
    central = np.asarray((plus - minus) / (2 * step)).T
    assert np.all(np.any(np.abs(central) > 1e-7, axis=0))
    for name, transform in (("jacfwd", jax.jacfwd), ("jacrev", jax.jacrev)):
        autodiff = np.asarray(jax.jit(transform(forward))(baseline))
        print(f"{name} vs centered difference, max absolute error "
              f"{np.max(np.abs(autodiff - central)):.3e}")
        np.testing.assert_allclose(autodiff, central, rtol=1e-5, atol=5e-9)
    return central


# 验证 PAR 边界和光束限幅下的梯度传播。
@pytest.mark.parametrize("cosine", [.71, .082])
@enable_x64()
def test_spectral_bin_gradients_through_par_boundary_and_beam_limit(reference_spectra, cosine):
    direct, diffuse = map(jnp.asarray, reference_spectra)

    # 联合输出分组辐射、光子量与直散照明。
    def forward(p):
        # The 700 nm sample contributes one half to each neighboring window.
        d = (direct * (1 + p[0])).at[300].add(p[1])
        bins = spectral_bins(d, diffuse * (1 + p[2]), width=137, variant="fe")
        forcing = facet_window_irradiance(bins, p[3], p[4])
        return jnp.concatenate((bins.direct, bins.diffuse, bins.photon, forcing.direct_normal,
                                forcing.diffuse_horizontal))

    finite_difference = _check_gradient(forward, jnp.array([0., 0., 0., 980., cosine]))
    boundary = finite_difference[:16, 1]
    np.testing.assert_allclose(boundary[[2, 3]], [.0005, .0005], rtol=1e-8)
    np.testing.assert_array_equal(np.delete(boundary, [2, 3]), 0)


# 核对按材料索引的光学量及材料和照明梯度。
@enable_x64()
def test_indexed_window_optics_match_native_and_have_material_and_lighting_gradients(native, reference_spectra):
    direct, diffuse = map(jnp.asarray, reference_spectra)
    wavelengths = jnp.arange(400, 2401)
    red_edge = jax.nn.sigmoid((wavelengths - 700) / 12)
    energy_rho = jnp.stack((.14 + .24 * red_edge, .20 + .04 * red_edge))
    energy_tau = jnp.stack((.05 + .22 * red_edge, .07 - .03 * red_edge))
    indices = np.array([0, 1, 1])
    cosine = np.array([.78, .33, -.59])
    sunlit = np.array([[.67, .16], [.58, 0], [0, .61]])
    texture = np.array([.92, 1.08, 1.02])
    facets = [(indices[i], texture[i], cosine[i], *sunlit[i]) for i in range(len(indices))]
    materials = [((), (), r.tolist(), t.tolist()) for r, t in zip(energy_rho, energy_tau)]
    baseline = jnp.array([0., 0., 0., .33, .58, .72, 1.08, 680.])
    _, _, expected = native[0](137, float(baseline[-1]), .71, direct.tolist(), diffuse.tolist(),
                            materials=materials, facets=facets, objects=1, strength=.72)

    # 重排光学轴以匹配原生参照形状。
    def optics(p):
        d = direct.at[300].add(p[2])
        bins = spectral_bins(d, diffuse, width=137, variant="fe")
        forcing = facet_window_irradiance(bins, p[-1], .71)
        mu = jnp.asarray(cosine).at[1].set(p[3])
        values = facet_window_optics(
            None, None, d + diffuse, cosine_incidence=jnp.stack((mu, -mu), axis=-1),
            sunlit_fraction=jnp.asarray(sunlit).at[1, 0].set(p[4]), direct_normal=forcing.direct_normal,
            diffuse=forcing.diffuse_horizontal, energy_reflectance=energy_rho.at[1].add(p[0]),
            energy_transmittance=energy_tau.at[0].add(p[1]), windows=bins.windows,
            is_object=(indices == 0)[:, None], material_index=indices,
            texture_factor=jnp.asarray(texture).at[1].set(p[6])[:, None], hapke_strength=p[5],
        )
        return jnp.moveaxis(jnp.stack(values, axis=-1), -2, 0).reshape(expected.shape)

    computed = np.asarray(optics(baseline))
    print(f"indexed rho/tau/beam max absolute native error: "
          f"{np.max(np.abs(computed - expected).reshape(-1, 3), axis=0)}")
    np.testing.assert_allclose(computed, expected, rtol=NATIVE_RTOL, atol=1e-12)
    _check_gradient(lambda p: optics(p).ravel(), baseline)


# 加载固定可见性图并按两侧整理受光比例。
@pytest.fixture
def fixed_graph():
    details_path = GRAPH_FIXTURE / "native.json"
    graph_path = GRAPH_FIXTURE / "visibility.csr"
    assert hashlib.sha256(details_path.read_bytes()).hexdigest() == (
        "9617e26ec55d07c0c7a458bd2030cf3f99299e2026b8399fde726f8d82bc1a95")
    assert hashlib.sha256(graph_path.read_bytes()).hexdigest() == (
        "1e88a62e6b1dfbec8d20baa77bcc6fe95226840646df0a9709f95b8420f36525")
    details = json.loads(details_path.read_text(encoding="utf-8"))
    vertices = np.asarray(details["vertexPositions"]).reshape(-1, 3, 3)
    graph = load_facet_graph(graph_path, facet_areas=facet_areas_from_vertices(vertices))
    assert len(graph.neighbor) == 16 and np.any(np.asarray(graph.ground_count) == 0xffffffff)
    return graph, np.asarray(details["sunlit"]).reshape(-1, 2)


# 在原生 CSR 图上核对短波及精确模式导数。
@enable_x64()
def test_facet_eb_shortwave_on_native_csr_matches_native_cpu_and_exact_gradients(native, fixed_graph,
                                                                                 reference_spectra):
    graph, sunlit = fixed_graph
    direct, diffuse = reference_spectra
    red_edge = jax.nn.sigmoid((jnp.arange(400, 2401) - 700) / 12)
    rho = jnp.stack((.12 + .23 * red_edge, .24 + .04 * red_edge))
    tau = jnp.stack((.05 + .12 * red_edge, jnp.zeros_like(red_edge)))
    is_object = np.arange(len(sunlit)) == 0
    indices = (~is_object).astype(int)
    cosine = np.where(is_object, .76, .81)
    texture = np.where(is_object, 1.06, .96)
    facets = [(indices[i], texture[i], cosine[i], *sunlit[i]) for i in range(len(sunlit))]
    materials = [((), (), r.tolist(), t.tolist()) for r, t in zip(rho, tau)]
    _, native_windows, native_rows = native[0](137, 680, .71, direct, diffuse, materials=materials,
                                              facets=facets, objects=1, strength=.6, graph=graph)
    sides = sunlit.size
    native_optics = native_rows[:, :sides * 3].reshape(-1, sides, 3)
    native_transfer = native_rows[:, sides * 3:].reshape(-1, sides, 2)
    native_b, native_h = np.moveaxis(native_transfer, -1, 0)
    native_rho, native_tau, native_direct = np.moveaxis(native_optics, -1, 0)
    alpha = np.clip(1 - native_rho - native_tau, 0, 1)
    photons = native_windows[:, 7, None]
    absorbed = native_h * alpha
    absorbed_direct = native_direct * alpha
    fraction = thermal_sunlit_fraction(sunlit, is_object, np.zeros(len(sunlit), dtype=int))
    fraction_flat = np.asarray(fraction).ravel()
    assert np.all(fraction_flat > 0)
    native_shaded = (absorbed - absorbed_direct).sum(axis=0)
    native_sunlit = native_shaded + absorbed_direct.sum(axis=0) / fraction_flat
    native_shaded_par = ((absorbed - absorbed_direct) * photons).sum(axis=0)
    native_sunlit_par = native_shaded_par + (absorbed_direct * photons).sum(axis=0) / fraction_flat

    # 按指定模式求固定图上的面元短波。
    def solve(p, mode):
        bins = spectral_bins(direct, diffuse, width=137, variant="fe")
        forcing = facet_window_irradiance(bins, p[2], .71)
        optics = facet_window_optics(
            None, None, direct + diffuse, cosine_incidence=np.stack((cosine, -cosine), axis=-1),
            sunlit_fraction=sunlit, direct_normal=forcing.direct_normal, diffuse=forcing.diffuse_horizontal,
            energy_reflectance=rho.at[0].add(p[0]), energy_transmittance=tau.at[0].add(p[1]),
            windows=bins.windows, is_object=is_object[:, None], material_index=indices,
            texture_factor=texture[:, None], hapke_strength=.6,
        )
        return facet_shortwave(graph, optics, forcing, bins, fraction, mode=mode)

    baseline = jnp.array([0., 0., 680.])
    for mode in ("engine", "exact"):
        result = solve(baseline, mode)
        assert np.all(result.transfer.converged)
        np.testing.assert_allclose(result.transfer.radiosity, native_b, rtol=NATIVE_RTOL, atol=1e-12)
        np.testing.assert_allclose(result.transfer.incident, native_h, rtol=NATIVE_RTOL, atol=1e-12)
        print(f"shortwave {mode} radiosity/incident max absolute errors "
              f"{np.max(np.abs(result.transfer.radiosity - native_b)):.3e}/"
              f"{np.max(np.abs(result.transfer.incident - native_h)):.3e} W/m²")
        for actual, want in ((result.sunlit.sw_abs, native_sunlit),
                             (result.shaded.sw_abs, native_shaded),
                             (result.sunlit.par, native_sunlit_par),
                             (result.shaded.par, native_shaded_par)):
            np.testing.assert_allclose(actual.ravel(), want, rtol=NATIVE_RTOL, atol=1e-12)

    # 选择向阳吸收、阴影 PAR 和辐射度作为检查量。
    def observations(p):
        result = solve(p, "exact")
        return jnp.stack((result.sunlit.sw_abs[:, 0].mean(), result.shaded.par[:, 0].mean(),
                          result.transfer.radiosity[:, 1].sum()))

    _check_gradient(observations, baseline)


# 对照原生 CSR 图的长波传输结果。
@pytest.mark.parametrize("limit_optics", [False, True])
@enable_x64()
def test_facet_eb_longwave_on_native_csr_matches_native_cpu(native, fixed_graph, limit_optics):
    graph, sunlit = fixed_graph
    object_mask = np.arange(len(sunlit)) == 0
    rho = np.where(object_mask, .12, .09)
    tau = np.where(object_mask, .06, 0.)
    if limit_optics:
        rho[1] = -.03
        tau[0] = .95
    lit = np.repeat(np.where(object_mask, 319., 306.), 2)
    shade = np.repeat(np.where(object_mask, 288., 295.), 2)
    fraction = thermal_sunlit_fraction(sunlit, object_mask, np.zeros(len(sunlit), dtype=int)).ravel()
    expected = native[1](graph, 342., rho, tau, lit, shade, fraction)
    rho, tau = (jnp.repeat(a, 2) for a in (rho, tau))
    for mode in ("engine", "exact"):
        actual = longwave_transfer(graph, rho, tau, lit, shade, fraction, 342., mode=mode)
        print(f"longwave {mode}, clamping={limit_optics}, radiosity/incident max absolute errors "
              f"{np.max(np.abs(actual.radiosity - expected[:, 0])):.3e}/"
              f"{np.max(np.abs(actual.incident - expected[:, 1])):.3e} W/m²")
        np.testing.assert_allclose(actual.radiosity, expected[:, 0], rtol=NATIVE_RTOL, atol=1e-11)
        np.testing.assert_allclose(actual.incident, expected[:, 1], rtol=NATIVE_RTOL, atol=1e-11)

    if not limit_optics:
        # 以两侧辐射度和其余面元平均入射检查长波灵敏度。
        def observations(p):
            result = longwave_transfer(
                graph, rho.at[:2].set(p[0]), tau.at[:2].set(p[1]), jnp.asarray(lit).at[0].set(p[2]),
                jnp.asarray(shade).at[0].set(p[3]), fraction.at[0].set(p[4]), p[5], mode="exact",
            )
            return jnp.stack((result.radiosity[0], result.radiosity[1], result.incident[2::2].mean()))

        _check_gradient(observations, jnp.array([.12, .06, 319., 288., fraction[0] * .83, 342.]))
