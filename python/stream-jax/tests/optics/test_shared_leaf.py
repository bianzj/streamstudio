"""Compare the independently callable JAX leaf models with the current native kernels."""

import os
import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from streamjax.optics.leaf import prospect as legacy_prospect
from streamjax.optics.prospect import prospect
from streamjax.optics.tables import make_tables

jax.config.update("jax_enable_x64", True)

NATIVE = Path(__file__).resolve().parents[4] / "models" / "engine" / "shared" / "optics"
TABLE = NATIVE / "optipar_new.csv"
NEEDLE = np.array([40., .045, 1.6, .0006, 2., 200., 100., 40., 1.])
BROADLEAF = np.array([1.5, 40., .01, .01, .02])


# 准备共用叶光学内核的原生参照。
@pytest.fixture(scope="module")
def native(tmp_path_factory):
    binary = tmp_path_factory.mktemp("native-leaf") / "leaf_reference"
    subprocess.run([
        os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-I", str(NATIVE),
        str(Path(__file__).with_name("leaf_reference.cpp")), str(NATIVE / "liberty.cpp"),
        str(NATIVE / "leaf_optics.cpp"), "-o", str(binary),
    ], check=True)

    # 将交错波段值拆成反射与透射两行。
    def forward(model, params):
        result = subprocess.run(
            [str(binary), model, str(TABLE)], input=" ".join(map(str, params)),
            text=True, capture_output=True, check=True,
        )
        return np.fromstring(result.stdout, sep=" ").reshape((-1, 2)).T

    return forward


# 用多套阔叶参数对照原生 PROSPECT。
@pytest.mark.parametrize("variant", ["fe", "st"])
def test_prospect_matches_shared_native_kernel(native, variant):
    tables = make_tables(variant=variant)
    for p in (BROADLEAF, [2.1, 18., .018, .004, .05], [1., 12., .005, .005, 0.]):
        actual = prospect(jnp.asarray(p), tables, variant=variant)
        np.testing.assert_allclose(actual, native("prospect", p), atol=2e-5, rtol=0)


# 验证旧入口兼容性与方向导数一致性。
@pytest.mark.parametrize("variant", ["fe", "st"])
def test_prospect_gradient_and_legacy_entry(variant):
    from diffinv.optics import fluspect

    assert fluspect is legacy_prospect is prospect
    tables = make_tables(variant=variant)
    p = jnp.asarray(BROADLEAF)
    direction = jnp.asarray([.1, 10., .002, .003, .01])
    forward = jax.jit(lambda q: jnp.stack(prospect(q, tables, variant=variant)))
    _, tangent = jax.jvp(forward, (p,), (direction,))
    h = 1e-4
    difference = (forward(p + h * direction) - forward(p - h * direction)) / (2 * h)
    np.testing.assert_allclose(tangent, difference, atol=1e-8, rtol=1e-5)
    reverse = jax.grad(lambda q: forward(q)[:, ::17].sum())(p)
    np.testing.assert_allclose(reverse @ direction, tangent[:, ::17].sum(), atol=1e-8, rtol=1e-8)


# 按全光谱比较多组 LIBERTY 针叶参数。
def test_liberty_matches_native_full_spectrum(native):
    from streamjax.optics.liberty import liberty, make_liberty_tables

    tables = make_liberty_tables()
    np.testing.assert_array_equal(tables.wavelength_nm, np.arange(400, 2501, 5))
    forward = jax.jit(liberty)
    for p in (NEEDLE, [45., .06, 3., .001, 1., 360., 190., 60., 2.],
              [32., .02, 8.6, .0001, .5, 90., 50., 12., .3],
              [40., .045, 1., 0., 0., 0., 0., 0., 0.],
              [40., .045, 10., .0006, 2., 200., 100., 40., 1.]):
        actual = np.asarray(forward(jnp.asarray(p, dtype=jnp.float32).astype(jnp.float64), tables))
        np.testing.assert_allclose(actual, native("liberty", p), atol=2e-7, rtol=0)
        assert np.all(actual >= 0)
        assert np.all(actual.sum(axis=0) <= 1.0 + 1e-12)


# 用有限差分核对九个参数的导数。
@pytest.mark.parametrize("thickness", [1.6, 2.05, 7.95])
def test_liberty_all_nine_gradients_match_finite_differences(thickness):
    from streamjax.optics.liberty import liberty, make_liberty_tables

    tables = make_liberty_tables()
    p = NEEDLE.copy()
    p[2] = thickness
    forward = jax.jit(lambda q: jnp.stack(liberty(q, tables)))
    jacobian = np.asarray(jax.jacfwd(forward)(p))
    identity = np.eye(p.size)
    step = 1e-5 * np.maximum(np.abs(p), 1e-4)
    columns = np.stack([
        (np.asarray(forward(p + h * direction)) - np.asarray(forward(p - h * direction))) / (2 * h)
        for direction, h in zip(identity, step)
    ], axis=-1)
    np.testing.assert_allclose(jacobian, columns, rtol=3e-5, atol=3e-7)
    rev = jax.grad(lambda q: jnp.sum(forward(q)[:, ::17]))(p)
    np.testing.assert_allclose(rev, jacobian[:, ::17].sum(axis=(0, 1)), rtol=1e-9, atol=1e-8)


# 检查批量推理以及重采样到 1 nm 后的梯度有效性。
def test_liberty_batch_and_one_nm_grid(native):
    from streamjax.optics.liberty import liberty, liberty_batch, liberty_resampled, make_liberty_tables

    tables = make_liberty_tables()
    p = jnp.asarray(NEEDLE, dtype=jnp.float32).astype(jnp.float64)
    pair = jnp.stack([p, p.at[5].set(325.)])
    batched = jax.jit(liberty_batch)(pair, tables)
    for batch, single in zip(batched, liberty(p, tables)):
        assert batch.shape == (2, 421)
        np.testing.assert_allclose(batch[0], single, atol=1e-12, rtol=0)
        assert np.max(np.abs(batch[0] - batch[1])) > 0.001
    nm = jnp.arange(400., 2501.)
    dense = jax.jit(liberty_resampled)(p, tables, nm)
    np.testing.assert_allclose(dense, native("liberty-1nm", NEEDLE), atol=2e-7, rtol=0)
    assert np.all(np.isfinite(jax.grad(lambda q: jnp.sum(liberty_resampled(q, tables, nm)[0]))(p)))
