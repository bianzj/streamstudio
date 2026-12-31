"""Product and analysis-Jacobian parity against STREAM one-pixel GDAL products."""
import os
from pathlib import Path
import shlex
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import enable_x64

from streamjax.core.settings import load
from streamjax.inv.map import bounded_map
from streamjax.inv.operator import ForwardOperator, Quantity
from streamjax.inv.stream import COMPONENTS, ENERGY_CONTROLS, assimilate, retrieve_components, retrieve_lst, thermal_samples
from streamjax.io.stream_assimilation import analysis_products

NATIVE = Path(__file__).resolve().parents[4] / "models/engine/shared/imaging"
BACKGROUND = (314., 296., 305., 299.)


# 检查一个变量触界后自由方向仍可优化和求导。
def test_bounded_map_optimizes_free_direction_after_hitting_a_bound():
    controls = (Quantity("a", "1"), Quantity("b", "1"))
    operator = ForwardOperator(controls, (Quantity("sum", "1"),),
                               lambda x: jnp.asarray([x.sum()]), gradient="autodiff")
    with enable_x64():
        # 将第一个控制量的上界固定为一后求 MAP。
        def solve(total):
            return bounded_map(operator, jnp.atleast_1d(total), jnp.zeros(2), jnp.eye(2), -jnp.inf,
                               jnp.asarray([1., jnp.inf]), sigma=1.)

        result = jax.jit(solve)(6.)
        derivative = jax.jit(jax.jacrev(lambda total: solve(total).analysis))(6.)
    assert result.valid and result.converged
    np.testing.assert_allclose(result.analysis, [1., 2.5], rtol=0, atol=1e-10)
    np.testing.assert_allclose(result.cost, 13.5, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(result.at_bound, [True, False])
    np.testing.assert_allclose(derivative, [0., .5], rtol=0, atol=1e-10)


# 验证掩码下分块误差与完整协方差结果一致。
def test_primary_covariance_block_matches_full_covariance_with_masks():
    operator = ForwardOperator((Quantity("a", "1"), Quantity("b", "1")),
                               tuple(Quantity(f"y[{i}]", "1") for i in range(4)),
                               lambda x: jnp.asarray([x[0], x[1], x.sum(), x[0] - x[1]]), gradient="autodiff")
    with enable_x64():
        primary = jnp.asarray([[2., .5], [.5, 1.]])
        sigma = jnp.asarray([1., 1., 2., 3.])
        full = jnp.diag(sigma**2).at[:2, :2].set(primary)

        # 用同一组观测分别传入两种误差表示。
        def solve(covariance, mask):
            return bounded_map(operator, jnp.asarray([1., 2., 3., 4.]), jnp.zeros(2), jnp.eye(2), -10., 10.,
                               sigma=sigma, observation_covariance=covariance, observation_mask=mask)

        for mask in (jnp.ones(4, dtype=bool), jnp.asarray([False, True, True, False])):
            small, reference = solve(primary, mask), solve(full, mask)
            assert small.valid and reference.valid
            np.testing.assert_allclose(small.analysis, reference.analysis, atol=1e-12, rtol=0)
            np.testing.assert_allclose(small.covariance, reference.covariance, atol=1e-12, rtol=0)


# 检验联合同化的双观测和 Vcmax 活动条件。
def test_joint_assimilation_requires_both_measurements_and_active_vcmax():
    operator = ForwardOperator(ENERGY_CONTROLS, (Quantity("brightness[0]", "K"), Quantity("reflectance[0]", "1")),
                               lambda x: jnp.asarray([300. + x[0] + .1*x[1], .02*x[2]]), gradient="autodiff")
    background = jnp.asarray([.25, 50., 2.])
    observations = jnp.asarray([308., .08])
    for mask, vcmax in (([False, True], True), ([True, False], True), ([True, True], False)):
        result = assimilate(operator, observations, background, mask=mask, vcmax_active=vcmax, joint=True)
        assert not result.fit.valid and result.fit.observations_used == 0
        np.testing.assert_array_equal(result.fit.analysis, background)
    accepted = assimilate(operator, observations, background, joint=True)
    assert accepted.fit.valid and accepted.fit.updated and accepted.fit.observations_used == 2
    assert np.all(accepted.fit.active_controls)


def test_maximum_window_matches_repeated_independent_views():
    """The 9×9 native window and 32 views share a four-parameter normal matrix."""
    with enable_x64():
        views = 32
        samples = thermal_samples(jnp.linspace(8500.,12000.,views), 2.1,.971,.952, sky_longwave=320.,
                                  sun_zenith_deg=34.,view_zenith_deg=jnp.linspace(1.,65.,views),
                                  relative_azimuth_deg=jnp.linspace(5.,170.,views))
        repeated = jax.tree.map(lambda value: jnp.broadcast_to(value, (81,)+value.shape), samples)
        observed = jnp.linspace(302.,304.,views)
        background = jnp.asarray(BACKGROUND)
        fit = jax.jit(retrieve_components)(repeated, jnp.broadcast_to(observed,(81,views)), background, sigma=.9)
        equivalent = jax.jit(retrieve_components)(samples, observed, background, sigma=.9/9)
        assert fit.valid and fit.fit.observations_used == 2592
        np.testing.assert_allclose(fit.temperature, equivalent.temperature, atol=2e-8,rtol=0)
        np.testing.assert_allclose(fit.standard_deviation, equivalent.standard_deviation, atol=1e-9,rtol=0)


# 准备原生像元反演程序。
@pytest.fixture(scope="module")
def native(tmp_path_factory):
    work = tmp_path_factory.mktemp("pixel-inverse")
    binary = work / "inverse"
    sources = ("inversion", "assimilation", "classes", "thermal_view", "physics/canopy", "physics/radiosity",
               "physics/spa", "physics/optics", "../io/utc", "../io/raster", "../../pixeleb/shortwave")
    flags = lambda name: shlex.split(subprocess.check_output(["gdal-config", name], text=True))
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++20", "-O1", "-ffunction-sections", "-fdata-sections",
                    *flags("--cflags"), "-I", str(NATIVE), str(Path(__file__).with_name("pixel_inverse_reference.cpp")),
                    *(str(NATIVE / (name + ".cpp")) for name in sources), "-Wl,--gc-sections", *flags("--libs"),
                    "-o", str(binary)], check=True)

    # 按输出标签拆分太阳、波段和反演产品。
    def run(mode, lai, obs):
        lines = subprocess.check_output([str(binary), str(work), mode, str(lai), *map(str, obs)], text=True).splitlines()
        return tuple(np.fromstring(line.split(" ", 1)[1], sep=" ") for line in lines if line.startswith(("SUN ", "BANDS ")))
    return run


# 绑定背景、误差与先验相关性，保留观测为变量。
def solver(mode, lai, sun):
    background = jnp.array(BACKGROUND)
    if mode == "assim":
        observations = tuple(Quantity(f"component[{k}]", "K") for k in range(4))
        operator = ForwardOperator(COMPONENTS, observations, lambda x: x, gradient="autodiff")
        return lambda y: assimilate(operator, y, background)
    samples = thermal_samples(jnp.array([8500., 10500., 11250., 12000.]), lai, .96875, .9375,
                              sky_longwave=335., sun_zenith_deg=sun[0], view_zenith_deg=jnp.array([3., 32., 54., 67.]),
                              relative_azimuth_deg=jnp.arange(4)*60.+40.-sun[1], hotspot=.1875,
                              is_lst=jnp.array([False, True, False, True]))
    sigmas = .5 + .25*jnp.arange(4)
    if mode == "lst":
        return lambda y: retrieve_lst(samples, y, sigma=sigmas)
    return lambda y: retrieve_components(samples, y, background, sigma=sigmas, prior_correlation=.35)


# 比较反演产品并用原生差分核对观测敏感度。
@pytest.mark.parametrize("mode", ["lst", "lsct", "assim"])
def test_inverse_products_and_observation_sensitivity(native, mode, record_property):
    obs = np.array([307., 304., 298., 302.])
    sun, analysis, uncertainty, qa = native(mode, 2.25, obs)
    with enable_x64():
        solve = solver(mode, 2.25, sun)
        result = jax.jit(solve)(jnp.asarray(obs))
        if mode == "lst":
            state = lambda y: jnp.atleast_1d(solve(y).temperature)
            std = result.standard_deviation
            diagnostics = [result.residual_rms, result.observations_used, result.effective_emissivity]
        else:
            state = lambda y: solve(y).fit.analysis
            fit = result.fit
            std = jnp.sqrt(jnp.diag(fit.covariance))
            assert fit.valid and fit.converged
            diagnostics = [jnp.sqrt(jnp.mean(fit.residual**2)), fit.dfs, fit.observations_used,
                           fit.iterations, fit.background_cost, fit.cost]
            if mode == "assim":
                operator = ForwardOperator(COMPONENTS, COMPONENTS, lambda x: x, gradient="autodiff")
                background = jnp.asarray(BACKGROUND)
                _, products, adopted = analysis_products(operator, result, background, background, obs, True,
                                                          eb=False, settings=load("st"))
                assert adopted
                diagnostics = products[3]
        x = jax.jit(state)(obs)
        jac = np.asarray(jax.jit(jax.jacfwd(state))(obs))
        reverse = np.asarray(jax.jit(jax.jacrev(state))(obs))
        x = np.asarray(x)
    np.testing.assert_allclose(x, analysis, atol=5e-5, rtol=0)
    np.testing.assert_allclose(std, uncertainty[:analysis.size], atol=4e-6, rtol=0)
    np.testing.assert_allclose(diagnostics, qa[(0 if mode == "assim" else 1):], atol=6e-5, rtol=2e-6)
    assert qa[0] == 0
    # The native product is float32. Difference over a 0.25 K interval
    # resolves its analysis slope to about 1.3e-4 K/K near 300 K.
    step = .125
    deltas = step*np.eye(4)
    fd = np.stack([(native(mode, 2.25, obs+d)[1] - native(mode, 2.25, obs-d)[1])/(2*step)
                   for d in deltas], axis=-1)
    np.testing.assert_allclose(jac, fd, rtol=0, atol=2e-4)
    np.testing.assert_allclose(reverse, jac, rtol=0, atol=2e-10)
    record_property("max_abs_temperature_K", float(np.max(abs(x-analysis))))
    record_property("max_abs_native_fd", float(np.max(abs(jac-fd))))
