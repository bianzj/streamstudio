"""FacetEB two-column MOST and two-node thermal balance against a native-kernel reference."""

import os
from pathlib import Path
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from streamjax.core.settings import load
from streamjax.radiation.facet_graph import make_facet_graph, INACTIVE_SIDE
from streamjax.solve.facet_coupling import pack_facets
from streamjax.solve.facet_stability import FacetColumns, select_sensible_side, stability_side, stability_step
from streamjax.solve.facet_time_march import (
    FacetNode,
    SoilStorage,
    facet_time_march,
    initial_facet_state,
    prepare_facet_node,
)
from streamjax.solve.implicit_jacobian import coupled_implicit_jacobian
from streamjax.solve.newton_step import newton_step
from streamjax.solve.node_balance import Air, GroundEnv, SideRadiation


# 为耦合推进测试启用双精度。
@pytest.fixture(autouse=True)
def x64():
    with jax.experimental.enable_x64():
        yield


# 检查默认阻尼接受 JAX 跟踪的迭代编号。
def test_facet_newton_default_damping_accepts_traced_iteration():
    settings = load("fe", overrides={"control.damping_other": [[2, .7], [4, .5], [8, .3]]})

    # 按叶片开关和迭代次数执行一次温度更新。
    @jax.jit
    def update(residual, iteration, leaf):
        return newton_step(300., residual, 1., iteration=iteration, is_leaf=leaf,
                           leaf_step=-.125, settings=settings)

    for iteration, damping in ((1, .7), (2, .5), (4, .3), (10, .3)):
        np.testing.assert_allclose(update(2., iteration, False), 300. + 2. * damping)
        np.testing.assert_allclose(jax.grad(update)(2., iteration, False), damping)
        np.testing.assert_allclose(update(2., iteration, True), 299.875)
    np.testing.assert_allclose(newton_step(300., 2., 1., .25, settings=settings), 300.5)


# 准备面元稳定度和历时推进的原生内核。
@pytest.fixture(scope="module")
def native(tmp_path_factory):
    source = Path(__file__).with_name("facet_coupling_reference.cpp")
    physics = source.parents[4] / "models/engine/shared/physics"
    exe = tmp_path_factory.mktemp("fe-coupling") / "reference"
    subprocess.run(
        [os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-I", str(physics), str(source), "-o", str(exe)],
        check=True,
    )

    # 将测试参数送入参照程序并解析数值向量。
    def call(mode, *args):
        out = subprocess.run(
            [exe, mode], input=" ".join(str(x) for x in args), text=True, capture_output=True, check=True
        )
        return np.fromstring(out.stdout, sep=" ")

    return call


# 比较气柱稳定度更新及其前后向梯度。
@pytest.mark.parametrize("advance", [False, True])
def test_column_stability(native, advance):
    # 组装显热、目标逆长度、变化量和气动输出。
    def evaluate(x):
        raw = jnp.array(
            [
                [[30.0 + x, 10.0], [900.0, 900.0]],
                [[990.0, 999.0], [33.0, 3.0]],
                [[-12.0, -7.0 + x], [77.0, 85.0]],
            ]
        )
        parts = jnp.array([[0.25, 0.5], [0.1, 0.65], [0.7, 0.9]])
        side = stability_side(jnp.array([False, True, True]), jnp.array([-0.5, -1.0, 1.0]))
        flux, part = select_sensible_side(raw, parts, side)
        cols = FacetColumns(
            jnp.array([1.8, 0.0]), jnp.array([2.3, 0.0]), jnp.full(2, 0.045), jnp.full(2, 4.0)
        )
        result = stability_step(
            jnp.array([-0.014, 0.003]),
            flux,
            part,
            jnp.array([1.3, 0.8, 1.5]),
            jnp.array([0, 0, 1]),
            cols,
            6.0,
            3.0,
            1.15,
            294.0,
            enabled=True,
            advance=advance,
        )
        return jnp.stack(
            (
                result.column_sensible,
                result.target_inverse_l,
                result.stability_change,
                result.inverse_l,
                *result.aero,
            ),
            axis=-1,
        )

    # 把原生两气柱输出排为每柱八项。
    def ref(x):
        return native("stability", x, 0, 0, int(advance)).reshape(2, 8)

    np.testing.assert_allclose(jax.jit(evaluate)(0.0), ref(0.0), rtol=1e-7, atol=1e-12)
    step = 0.1  # native leaf/soil resistances are stored in float32
    fd = (ref(step) - ref(-step)) / (2 * step)
    for jac in (jax.jacfwd, jax.jacrev):
        np.testing.assert_allclose(jac(evaluate)(0.0), fd, rtol=0.003, atol=8e-5)


# 构造固定交换图与历时节点。
def scene(beam=370.0, resistance=210.0, conductivity=1.35):
    graph = make_facet_graph(
        [4] * 4, [3, 0, 0, 3], [0, INACTIVE_SIDE, INACTIVE_SIDE, 0], [0, 1, 1, 1, 2], [3, 0], [1, 1]
    )
    nodes = []
    for n, (part, sky, dt) in enumerate([([0.25, 0.7], 365.0, 1800.0), ([0.8, 0.35], 340.0, 900.0)]):
        lit, shade = [], []
        for f in range(2):

            # 按短波与阻抗准备地面能量算例。
            def record(sw):
                rad = SideRadiation(sw, 0.0, 0.0, 0.0)
                return GroundEnv(
                    294.0,
                    rad,
                    Air(1.15, 1000.0, 12.0, 293.0),
                    90.0,
                    resistance,
                    sensible_override=14.0,
                    back_side=1 - f,
                )

            lit.append(record(beam * (1.0 - 0.22 * f) * (1.0 - 0.12 * n)))
            shade.append(record(38.0 + 10 * f))
        nodes.append(
            FacetNode(
                pack_facets(lit, shade),
                jnp.asarray(part),
                sky,
                dt,
                storage=(SoilStorage(2, conductivity, 1.6e6),),
            )
        )
    return graph, nodes


# 每个面元只取实际参与换热的一侧。
def active(x):
    return x[jnp.arange(2), jnp.array([0, 1])]


# 收集过程量、末步土柱及收敛标记。
def run(beam, count, mode="exact"):
    graph, nodes = scene(beam)
    result = facet_time_march(graph, nodes[:count], mode=mode)
    step = result.steps[-1].energy
    f = nodes[count - 1].sunlit_fraction
    lit, shade = step.sunlit, step.shaded

    # 在活动侧按受光比例混合两状态量。
    def mix(x, y):
        return f * active(x) + (1.0 - f) * active(y)

    fields = jnp.stack(
        [
            mix(x, y)
            for x, y in (
                (lit.flux.le, shade.flux.le),
                (lit.flux.h, shade.flux.h),
                (lit.flux.g, shade.flux.g),
                (lit.temperature, shade.temperature),
                (lit.flux.rn, shade.flux.rn),
            )
        ]
        + [active(lit.temperature), active(shade.temperature)],
        axis=-1,
    )
    return jnp.concatenate(
        (fields.ravel(), active(result.state.history[0].soil_profile).ravel())
    ), step.converged


# 核对瞬态温度剖面、耦合通量及其导数。
def test_transient_profile_coupled_fluxes_and_derivatives(native):
    # 按两步历程运行原生热平衡。
    def ref(x):
        return native("march", x, 210.0, 1.35, 2)

    expected = ref(370.0)
    values, ok = jax.jit(lambda x: run(x, 2))(370.0)
    assert ok
    np.testing.assert_allclose(values, expected, rtol=4e-8, atol=3e-7)
    fd = (ref(370.01) - ref(369.99)) / 0.02
    values_only = lambda x: run(x, 2)[0]
    _, tangent = jax.jit(lambda x: jax.jvp(values_only, (x,), (1.0,)))(370.0)
    np.testing.assert_allclose(tangent, fd, rtol=1e-5, atol=3e-8)
    weights = np.linspace(0.1, 1.0, expected.size)
    reverse = jax.jit(jax.grad(lambda x: jnp.dot(values_only(x), weights)))(370.0)
    np.testing.assert_allclose(reverse, np.dot(fd, weights), rtol=1e-5, atol=1e-7)


# 用对数参数扰动检查场景级灵敏度。
def test_scene_log_sensitivities(native):
    graph, nodes = scene()
    node = nodes[0]
    prepared = prepare_facet_node(graph, node, initial_facet_state(graph, node))
    result = jax.jit(
        lambda: coupled_implicit_jacobian(
            graph, prepared.batches, node.sunlit_fraction, node.sky, soil_columns=prepared.soil_columns
        )
    )()
    assert np.all(result.valid)

    # 提取两个面元各七项的原生过程量。
    def ref(rs, k):
        return native("march", 370.0, rs, k, 1)[:14].reshape(2, 7)

    delta = 0.0001
    np.testing.assert_allclose(active(result.values), ref(210.0, 1.35), rtol=4e-8, atol=3e-7)
    np.testing.assert_array_equal(result.dlog[:2], 0.0)
    for i, (r, k) in enumerate([(1, 0), (0, 1)], start=2):
        upper = ref(210.0 * np.exp(r * delta), 1.35 * np.exp(k * delta))
        lower = ref(210.0 * np.exp(-r * delta), 1.35 * np.exp(-k * delta))
        np.testing.assert_allclose(
            active(result.dlog[i]), (upper - lower) / (2 * delta), rtol=2e-5, atol=3e-7
        )


# 确认水体不产生地面参数灵敏度。
def test_water_objects_excluded_from_ground_sensitivity():
    # Native G2a iterates from scene.leafFacetCount for ground parameters.
    from streamjax.solve.node_balance import ObjectEnv, ShellEnv

    graph = make_facet_graph([1, 1], [1, 1], [0, 0], [0, 0, 0], [], [])
    air = Air(1.15, 1000.0, 12.0, 293.0)

    # 构造启用水体属性的薄壳算例。
    def record(sw):
        return ShellEnv(
            ObjectEnv(294.0, 294.0, SideRadiation(sw, 0.0, 0.0, 0.0), air, wind=2.0),
            70000.0,
            1800.0,
            water=True,
            surface_resistance=210.0,
        )

    batches = pack_facets([record(180.0)], [record(36.0)])
    result = jax.jit(lambda: coupled_implicit_jacobian(graph, batches, 0.4, 365.0, mode="engine"))()
    assert result.converged
    assert np.all(result.valid)
    np.testing.assert_array_equal(result.dlog, 0.0)


# 通过差分核实街道路面与墙体反馈的精确模式梯度。
def test_exact_road_wall_feedback_gradient():
    from streamjax.aero.urban_canyon import canyon_geometry
    from streamjax.solve.facet_canyon import FacetUrbanBoundary, UrbanRole
    from streamjax.solve.node_balance import ObjectEnv, ShellEnv

    graph = make_facet_graph([4] * 4, [3, 0, 3, 4], [0, INACTIVE_SIDE, 0, 0], [0, 1, 1, 2, 2], [2, 0], [1, 1])
    air = Air(1.15, 1000.0, 12.0, 293.0)
    urban = FacetUrbanBoundary(
        canyon_geometry(1.1, 1.8),
        jnp.array([UrbanRole.ROAD, UrbanRole.WALL]),
        jnp.array([1.25, 0.8]),
        jnp.array([0, 0]),
        4.0,
        3.0,
        1.15,
        293.0,
    )

    # 提取受光侧温度、显热和能量收敛标记。
    def measure(wind):
        # 配对构造地面与墙体边界记录。
        def records(sw):
            rad = SideRadiation(sw, 0.0, 0.05, 0.0)
            return [
                GroundEnv(294.0, rad, air, 90.0, 210.0, dry=True, back_side=1),
                ShellEnv(ObjectEnv(294.0, 294.0, rad, air, wind=3.0), 40000.0, 1800.0),
            ]

        batch = pack_facets(records(300.0), records(38.0))
        node = FacetNode(batch, jnp.array([0.72, 0.54]), 365.0, 1800.0)
        step = facet_time_march(graph, [node], canyons=[urban._replace(wind=wind)], mode="exact").steps[0]
        return jnp.concatenate(
            (step.energy.temperature[0, :, 0], step.energy.sunlit.flux.h[:, 0])
        ), step.energy.converged

    values = jax.jit(measure)
    assert values(3.0)[1]
    h = 0.0003
    finite = (values(3.0 + h)[0] - values(3.0 - h)[0]) / (2 * h)
    assert np.linalg.norm(finite) > 0.01
    fn = lambda x: measure(x)[0]
    np.testing.assert_allclose(jax.jit(jax.jacfwd(fn))(3.0), finite, rtol=3e-5, atol=1e-6)
    np.testing.assert_allclose(jax.jit(jax.jacrev(fn))(3.0), finite, rtol=3e-5, atol=1e-6)
