"""Native FacetRT replay and derivatives on a fixed, interacting visibility graph."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import enable_x64

from streamjax.core.settings import default_settings
from streamjax.radiation.facet_graph import (
    facet_areas_from_vertices, load_facet_graph, make_facet_graph, shortwave_transfer,
)
from streamjax.radiation.facet_rt import FacetRTLight, FacetRTMaterial, solve_spectrum


FIXTURE = Path(__file__).with_name("facetrt_reference")
RESOURCES = Path(__file__).resolve().parents[4] / "models" / "engine" / "resources" / "shared"


# 加载原生三角形和光学数据，构造固定图参照场景。
@pytest.fixture
def native_case():
    with enable_x64():
        native = json.loads((FIXTURE / "native.json").read_text())
        vertices = np.asarray(native["vertexPositions"]).reshape(-1, 3, 3)
        graph = load_facet_graph(FIXTURE / "visibility.csr", facet_areas=facet_areas_from_vertices(vertices))
        assert native["spectralVerification"]["status"] == "PASS"
        assert len(graph.neighbor) == native["graph"]["directedEdges"] == 16
        assert native["graph"]["closureError"] == 0
        assert 0 < native["graph"]["lowerBoundary"]["groundEscapeFraction"]
        assert any(0 < fraction < 1 for fraction in native["sunlit"])

        assert native["facetCount"] == 9
        assert native["leafFacetCount"] == 1
        plate = np.arange(len(vertices)) < native["leafFacetCount"]

        # 根据面元属于板面还是地面选取属性。
        def per_facet(on_plate, on_ground):
            return np.where(plate, on_plate, on_ground)

        material = FacetRTMaterial(
            reflectance=per_facet(0.31, 0.28),
            transmittance=per_facet(0.16, 0.0),
            tir_reflectance=per_facet(0.12, 0.09),
            tir_transmittance=per_facet(0.06, 0.0),
            temperature_sunlit=per_facet(318.0, 305.0),
            temperature_shaded=per_facet(288.0, 295.0),
        )
        zenith, azimuth = np.deg2rad([30.0, 135.0])
        cosine = np.cos(zenith)
        total = 700 * cosine + 50
        optical_index = int(native["wavelengths"][0]) - 400

        # 按光谱积分和直散份额分配目标波段辐照。
        def optical_irradiance(filename, fraction):
            # The 1 nm tabulations have separate direct and diffuse normalizations.
            irradiance = np.loadtxt(RESOURCES / filename, max_rows=2001)
            integral = (irradiance[:-1] + irradiance[1:]).sum() / 2
            return total * fraction * irradiance[optical_index] / integral

        direct = 0.65
        light = FacetRTLight(
            sun_direction=np.array([np.sin(zenith) * np.cos(azimuth), cosine,
                                    np.sin(zenith) * np.sin(azimuth)]),
            beam_normal=optical_irradiance("Esun_.dat", direct) / cosine,
            sky_diffuse=optical_irradiance("Esky_.dat", 1 - direct),
            sky_temperature=250.0,
        )

        # 固定图和日照比例后求给定材料及光照的光谱响应。
        def solve(properties, **kwargs):
            return solve_spectrum(graph, vertices, native["wavelengths"], properties, light,
                                  sunlit=native["sunlit"], **kwargs)

        yield native, material, solve


# 逐波段和侧别核对辐射度及光照状态。
@pytest.mark.parametrize("mode", ["engine", "exact"])
def test_spectral_radiosity_and_states_match_native_per_side(native_case, mode):
    native, material, solve = native_case
    result = solve(material, mode=mode, iterations=native["iterations"])
    np.testing.assert_array_equal(result.thermal, [False, True])
    assert np.all(result.transfer.converged)
    # Native exports optical apparent reflectance and thermal radiance.
    scale = np.array([np.pi / result.reference_irradiance[0], 1.0])
    values = {"bandRadiosity": result.surface_radiance, "bandStates": result.state_radiance}
    for name, radiance in values.items():
        converted = np.asarray(radiance).reshape(2, -1) * scale[:, None]
        expected = np.asarray(native[name]).reshape(2, -1)
        error = np.abs(converted - expected)
        print(f"{mode} {name}, max abs at 680/10500 nm: {error.max(axis=1)}")
        # Use the element-wise acceptance rule from the native spectral audit.
        np.testing.assert_allclose(converted, expected, rtol=5e-6, atol=5e-5)


# 用中心差分验证固定图上的地面辐亮度导数。
def test_fixed_graph_ground_radiance_jacobians_match_centered_differences(native_case):
    native, material, solve = native_case

    # 对地面指定侧求逐波段平均辐亮度。
    def observations(parameters):
        updated = material._replace(
            reflectance=jnp.asarray(material.reflectance).at[0].set(parameters[0]),
            temperature_sunlit=jnp.asarray(material.temperature_sunlit).at[0].set(parameters[1]),
        )
        result = solve(updated)
        return result.surface_radiance[:, native["leafFacetCount"]:, 0].mean(axis=1)

    parameters = jnp.array([material.reflectance[0], material.temperature_sunlit[0]])
    forward = jax.jit(jax.jacfwd(observations))(parameters)
    reverse = jax.jit(jax.jacrev(observations))(parameters)
    batched_observations = jax.jit(jax.vmap(observations))

    # 用成对扰动构造输出优先的导数矩阵。
    def centered_difference(step):
        perturbations = jnp.diag(step)
        plus = batched_observations(parameters + perturbations)
        minus = batched_observations(parameters - perturbations)
        return ((plus - minus) / (2 * step[:, None])).T

    step = jnp.array([2.5e-4, 0.01])
    fine = centered_difference(step)
    coarse = centered_difference(2 * step)
    assert np.all(np.diag(fine) > 0)
    print(f"forward={np.asarray(forward)}, reverse={np.asarray(reverse)}, FD={np.asarray(fine)}")
    print(f"max abs forward/FD={np.max(np.abs(forward - fine)):.3e}, "
          f"reverse/FD={np.max(np.abs(reverse - fine)):.3e}, "
          f"forward/reverse={np.max(np.abs(forward - reverse)):.3e}")
    # Closure gives an incoming-transport row sum of at most one. All tested
    # optical rho+tau are below 0.5, bounding each solution error by 2 * tol.
    maximum_scattering = max(np.max(material.reflectance + material.transmittance) + 2 * step[0],
                             np.max(material.tir_reflectance + material.tir_transmittance))
    assert maximum_scattering < 0.5
    solver_tolerance = default_settings("fe")["tol.radiosity_exact"]
    fd_allowance = np.abs(fine - coarse) / 3 + 2 * solver_tolerance / step[None, :]
    for tangent in (forward, reverse):
        np.testing.assert_array_less(np.abs(tangent - fine), fd_allowance)


# 检查精确模式接收热启动值并保留收敛诊断。
@enable_x64(False)
def test_shortwave_exact_transfer_preserves_seed_and_convergence_diagnostics():
    graph = make_facet_graph([2, 2], [2, 2], [0, 0], [0, 0, 0], [], [])
    seed = jnp.array([5.0, 7.0])

    # 对同一短波系统切换初值以比较迭代行为。
    def solve(rho, iterations, initial):
        return shortwave_transfer(graph, rho, jnp.array([0.1, 0.05]), jnp.array([100.0, 0.0]), 30.0,
                                  mode="exact", initial=initial, iterations=iterations)

    rho = jnp.array([0.2, 0.3])
    truncated = solve(rho, 0, seed)
    np.testing.assert_array_equal(truncated.radiosity, seed)
    assert truncated.iterations.dtype == jnp.int32
    assert truncated.iterations == 0
    assert truncated.max_delta == truncated.residual == 24.0
    assert not truncated.converged
    np.testing.assert_array_equal(
        jax.jacfwd(lambda value: solve(value, 0, seed).radiosity)(rho), np.zeros((2, 2))
    )

    result = solve(rho, 1, seed)
    np.testing.assert_allclose(result.radiosity, [29.0, 15.5])
    assert result.iterations == 1
    assert result.max_delta == result.residual == 0
    assert result.converged
    warm = solve(rho, 1, result.radiosity)
    np.testing.assert_array_equal(warm.radiosity, result.radiosity)
    assert warm.iterations == 0
    assert warm.converged
