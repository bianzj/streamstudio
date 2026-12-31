"""Transient FacetEB storage preparation and commit with the production CPU kernels."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from streamjax.storage.facet_history import (
    initialize_history,
    prepare_history,
    commit_history,
    soil_storage,
    wall_storage,
)
from streamjax.storage.wall import make_slab
from test_facet_wall_inertia import native, double_precision  # shared compiled C++ probe


# 检查显式窗口以外的历史仍进入尾部记忆。
@pytest.mark.parametrize("full", [False, True])
def test_semifinite_history_commits_tail(native, full):
    # Two independent temperature histories on a fixed illumination partition.
    temperatures = np.full((17, 2), [294.0, 290.0])
    temperatures[1] += [7.0, -3.0]
    temperatures[8] += [-2.0, 4.0]
    material = (1000.0, 1600.0, 1.4, 900.0)

    # 按时间扫描输入温度并保留各步通量。
    def evaluate(pulse):
        series = jnp.asarray(temperatures).at[1, 0].add(pulse)
        state = initialize_history(series[0], 0.35, soil_method=1, use_memory=full)

        # 提交当前温度历史并返回该步储热通量。
        def advance(state, args):
            t, index = args
            prepared = prepare_history(state, 0.35, 900.0, first_node=index == 0)
            response = soil_storage(prepared, 1.4, 1.6e6, 900.0)
            return commit_history(prepared, t), response.flux(t)

        return jax.lax.scan(advance, state, (series, jnp.arange(len(series))))[1]

    # 按同一时间顺序堆叠原生储热响应。
    def reference(perturb):
        series = temperatures.copy()
        series[1, 0] += perturb
        flux = [native("inertia", [np.r_[len(t), material, int(full), t]])[:, 0] for t in series.T]
        return np.stack(flux, axis=-1)

    flux, derivative = jax.jit(lambda x: jax.jvp(evaluate, (x,), (1.0,)))(0.0)
    np.testing.assert_allclose(flux, reference(0.0), rtol=5e-7, atol=2e-5)
    # Dyadic perturbation is exactly representable in the native float histories.
    finite = (reference(0.25) - reference(-0.25)) / 0.5
    np.testing.assert_allclose(derivative, finite, rtol=1e-5, atol=2e-5)
    reverse = jax.jit(jax.grad(lambda x: jnp.sum(evaluate(x)[9:])))(0.0)
    np.testing.assert_allclose(reverse, finite[9:].sum(), rtol=1e-5, atol=2e-5)


# 比较多层墙体提交后的剖面与参数导数。
@pytest.mark.parametrize("mode", ["remap", "mixed", "legacy"])
def test_multilayer_wall_commit(native, mode):
    props = [0.08, 1.1, 1.2e6, 0.12, 0.09, 0.3e6]
    layers = np.reshape(props, (2, 3))
    slab = make_slab(*layers.T, 296.0, 8.0)
    n = slab.cells

    # 返回历史中已提交的墙体温度分布。
    def calculate(load):
        history = initialize_history(jnp.array([303.0, 290.0]), 0.25, wall_slab=slab)
        for i, (part, dt, temps) in enumerate(
            [(0.25, 1200.0, [311.0, 292.0]), (0.72, 600.0, [306.0, 289.0])]
        ):
            p = prepare_history(history, part, dt, mode=mode, first_node=i == 0)
            response = wall_storage(p, slab, dt, load)
            history = commit_history(p, jnp.array(temps), wall=response)
        return history.wall_profile

    # 运行指定步长及热源下的原生墙体响应。
    def response(dt, t, src, prior):
        return native("wall", [np.r_[2, 296.0, 8.0, dt, t, src, props, prior]])[0]

    # 提取向阳、背阴状态各自的墙体剖面。
    def reference(load):
        previous = np.stack(
            [response(1200.0, t, load, np.full(n, 296.0))[6 + n : 6 + 2 * n] for t in [303.0, 290.0]]
        )
        previous = np.stack(
            [response(1200.0, t, load, p)[6 : 6 + n] for t, p in zip([311.0, 292.0], previous)]
        )
        if mode == "mixed":
            previous[:] = 0.25 * previous[0] + 0.75 * previous[1]
        elif mode == "remap":
            previous[0] = (0.25 * previous[0] + (0.72 - 0.25) * previous[1]) / 0.72
        return np.stack([response(600.0, t, load, p)[6 : 6 + n] for t, p in zip([306.0, 289.0], previous)])

    result, derivative = jax.jit(lambda x: jax.jvp(calculate, (x,), (1.0,)))(95.0)
    np.testing.assert_allclose(result, reference(95.0), rtol=1e-12, atol=1e-10)
    finite = (reference(96.0) - reference(94.0)) / 2.0
    np.testing.assert_allclose(derivative, finite, atol=2e-12)
    reverse = jax.jit(jax.grad(lambda x: jnp.sum(calculate(x))))(95.0)
    np.testing.assert_allclose(reverse, finite.sum(), rtol=1e-8, atol=2e-12)
