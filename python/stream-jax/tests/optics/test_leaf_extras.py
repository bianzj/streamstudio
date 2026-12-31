"""PROSPECT pigments and fluorescence against frozen upstream SCOPE output."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from streamjax.optics.leaf import FULL_GRID, LIGHT_GRID, fluorescence, fluorescence_jit
from streamjax.optics.prospect import prospect
from streamjax.optics.tables import PROSPECT_COEFFICIENTS, load_optipar, make_tables


# 读取已保存的叶片荧光对照数据，禁用对象反序列化。
@pytest.fixture(scope="module")
def reference():
    # Selected indices of octave_fluor_ref.npz from the phase A baseline.
    # Source (Octave 10, upstream fluspect_B_CX.m) SHA-256:
    # 52621cedd0269197e64311c114af259d3bb7c85ffe88f44501f42a9540d55ef9
    with np.load(Path(__file__).with_name("octave_fluspect_samples.npz"), allow_pickle=False) as data:
        yield dict(data)


# 按模型参数顺序重排参照样本。
def _parameters(row):
    return jnp.asarray(row[[0, 1, 3, 4, 5, 2, 6]])


# 检查附加色素对光谱反射率和透射率的影响。
def test_extra_pigments_match_upstream_reflectance_and_transmittance(reference):
    with jax.experimental.enable_x64():
        tables = make_tables()
        for i, row in enumerate(reference["cases"]):
            observed = prospect(_parameters(row), tables, variant="hs")
            for values, key in zip(observed, ("refl", "tran")):
                np.testing.assert_allclose(values[reference["spectral"]], reference[key][i], rtol=0, atol=2e-8)


# 对照存档的发射和激发荧光数据。
@pytest.mark.parametrize(("grid", "name", "suffix"), [(LIGHT_GRID, "light", "L"), (FULL_GRID, "full", "F")])
def test_fluorescence_matches_upstream_emission_and_excitation(reference, grid, name, suffix):
    with jax.experimental.enable_x64():
        tables = make_tables()
        coefficients = load_optipar(PROSPECT_COEFFICIENTS)
        # Match the old whitespace coefficient export used to produce the Octave baseline.
        coefficients[:, [3, 13]] = np.round(coefficients[:, [3, 13]], 9)
        archived_tables = make_tables(coefficients)
        cases = range(len(reference["cases"])) if suffix == "L" else reference["full_cases"]
        for k, i in enumerate(cases):
            row = reference["cases"][i]
            for coefficient_set, tolerance in ((archived_tables, 5e-9), (tables, 1e-6)):
                actual = fluorescence_jit(_parameters(row), coefficient_set, row[-1], grid, variant="hs")
                assert actual[0].shape == actual[1].shape == (grid.wlf.size, grid.wle.size)
                for array, key in zip(actual, ("Mb", "Mf")):
                    output = np.asarray(array)[np.ix_(reference[name + "_emit"], reference[name + "_exc"])]
                    expected = reference[key + suffix][k]
                    np.testing.assert_allclose(output, expected, rtol=0, atol=tolerance * np.abs(expected).max())


# 以中心差分核对色素与荧光的参数灵敏度。
def test_pigment_and_fluorescence_gradient_against_centered_difference():
    with jax.experimental.enable_x64():
        tables = make_tables()
        state = jnp.array([1.5, 40., .01, .012, .1, 8., 1., .01])
        steps = np.array([1e-4, 1e-3, 1e-6, 1e-6, 1e-4, 1e-3, 1e-3, 1e-5])

        # 提取代表波段和双向荧光积分量。
        @jax.jit
        def outputs(p):
            rho, tau = prospect(p[:7], tables, variant="hs")
            back, front = fluorescence(p[:7], tables, p[7], variant="hs")
            return jnp.stack((rho[60], rho[153], tau[60], tau[153], back.sum(), front.sum()))

        offsets = np.diag(steps)
        batch = jax.vmap(outputs)
        finite = (batch(state + offsets) - batch(state - offsets)).T / (2 * steps)
        for transform in (jax.jacfwd, jax.jacrev):
            np.testing.assert_allclose(transform(outputs)(state), finite, rtol=1e-5, atol=6e-9)

        # 对无色素条件下的荧光总量求导。
        def unpigmented(chl):
            parameters = jnp.zeros(7).at[0].set(1.5).at[1].set(chl)
            return fluorescence(parameters, tables, variant="hs")[1].sum()

        value, slope = jax.value_and_grad(unpigmented)(0.0)
        assert float(value) == float(slope) == 0.0
