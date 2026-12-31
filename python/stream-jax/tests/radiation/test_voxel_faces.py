"""Generated buildings share one ray cell and retain independent face states."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from streamjax.core.settings import load, resolve
from streamjax.radiation.voxel_eb import (
    VoxelEBLight, VoxelEBOptics, _longwave, _longwave_cache, _prepare_radiation, voxel_eb_shortwave,
)
from streamjax.radiation.voxel_rt import (
    VoxelFaceStates, VoxelIllumination, VoxelOptics, VoxelScene, voxel_radiation, voxel_rt,
)
from streamjax.solve.voxel_forward import _accepted_scene, _plan_longwave


NORMALS = ((0., 0., 1.), (0., 0., -1.), (-1., 0., 0.), (1., 0., 0.), (0., 1., 0.))


# 构造单格建筑，保留各朝向独立温度。
def _box(temperature):
    faces = VoxelFaceStates(jnp.array([0]), jnp.zeros((1, 5), jnp.int32),
                            jnp.ones((1, 5), bool), temperature[None, :], temperature[None, :])
    return VoxelScene(jnp.zeros((1, 1, 1), dtype=jnp.int32), jnp.zeros(3), 1., 0., True,
                      280., 280., face_states=faces)


# 检查相机只响应实际相交面的温度。
def test_camera_reads_only_the_intersected_face_temperature_and_derivative():
    with jax.experimental.enable_x64():
        normals = jnp.array(NORMALS)
        rays = (.5 + 2 * normals, -normals)
        optics = VoxelOptics(jnp.zeros((1, 1)), jnp.zeros((1, 1)))
        light = VoxelIllumination(jnp.array([1., 1., 1.]), 0., 0., 255.)

        # 对各面法线方向渲染热波段亮温。
        def thermal(temperature):
            return voxel_rt(_box(temperature), optics, light, jnp.array([10500.]), rays,
                            collision_orders=0, max_steps=4).brightness_temperature[:, 0]

        temperature = jnp.array([291., 294., 298., 310., 319.])
        np.testing.assert_allclose(jax.jit(thermal)(temperature), temperature, atol=1e-9)
        for transform in (jax.jacfwd, jax.jacrev):
            np.testing.assert_allclose(transform(thermal)(temperature), np.eye(5), atol=1e-9)


# 验证各建筑面的直射按自身法线投影。
def test_direct_flux_resolves_each_building_face_normal():
    optics = VoxelEBOptics(VoxelOptics(jnp.zeros((1, 1)), jnp.zeros((1, 1))), 0.05)
    light = VoxelEBLight(jnp.array([1., 1., 1.]), jnp.array([120.]), 0., 300.)
    result = voxel_eb_shortwave(_box(jnp.full(5, 295.)), optics, light, jnp.array([680.]),
                                scattering_orders=0, max_steps=4)
    np.testing.assert_allclose(result.radiation.direct_shortwave[-5:], [120., 0., 0., 120., 120.], atol=1e-5)


# 防止无效父索引通过负下标写入末体元。
def test_invalid_face_parent_cannot_overwrite_the_last_physical_voxel():
    scene = _box(jnp.full(5, 320.))
    scene = scene._replace(face_states=scene.face_states._replace(cells=jnp.array([-1])))
    temperature = jnp.array([[292., 290.]] + [[320., 320.]] * 5)
    accepted = jax.jit(_accepted_scene)(scene, temperature)
    np.testing.assert_array_equal(accepted.temperature_sunlit, 292.)
    np.testing.assert_array_equal(accepted.temperature_shaded, 290.)


# 核查内墙未散射天空量按真实表面交点计算。
@pytest.mark.parametrize("orders", [0, 1])
def test_uncollided_sky_at_internal_wall_uses_native_surface_hits(orders):
    # Original GPU sky-only pass, projected on the -Z wall at (2, 0, 2).
    # Four generated voxels share internal planes above the 5 x 5 soil grid.
    material = jnp.full((5, 5, 5), -1).at[:, 0, :].set(1).at[1:3, 1, 1:3].set(0)
    wall = material == 0
    cells = jnp.where(wall.ravel())[0]
    faces = VoxelFaceStates(cells, jnp.zeros((4, 5), jnp.int32), jnp.ones((4, 5), bool),
                            jnp.full((4, 5), 295.), jnp.full((4, 5), 295.))
    scene = VoxelScene(material, jnp.array([0., -1., 0.]), 1., 0., material >= 0, 295., 295.,
                       face_id=jnp.where(material == 1, 5, 0), face_states=faces)
    # Black walls and soil suppress all collisions in the scalar test, so its
    # irradiance must equal the measured native sky result divided by absorptivity.
    rho = jnp.array([[.11], [.28]]) if not orders else jnp.zeros((2, 1))
    tau = jnp.array([[.06], [0.]]) if not orders else jnp.zeros((2, 1))
    optics = VoxelEBOptics(VoxelOptics(rho, tau), .05)
    light = VoxelEBLight(jnp.array([0., 1., 0.]), 0., 126., 360.)
    result = voxel_eb_shortwave(scene, optics, light, jnp.array([550.]), scattering_orders=orders,
                                scattering_closure="scalar")
    expected = 47.59877 if not orders else 47.59877 / .83
    np.testing.assert_allclose(result.radiation.diffuse_shortwave[-4], expected, rtol=0., atol=.001)


# 验证源面长波按受光与背阴面积混合。
@pytest.mark.parametrize("cached", [False, True])
def test_longwave_gather_uses_fractional_source_face_sunlit_area(cached):
    # A +X gather from the first box sees only the second box's -X wall.
    # Prescribe its lit area independently of the computed solar visibility.
    with jax.experimental.enable_x64():
        boxes = jnp.array([0, -1, 0]).reshape(3, 1, 1)
        faces = VoxelFaceStates(jnp.array([0, 2]), jnp.zeros((2, 5), jnp.int32), jnp.ones((2, 5), bool),
                                jnp.full((2, 5), 295.), jnp.full((2, 5), 295.))
        scene = VoxelScene(boxes, jnp.zeros(3), 1., 0., boxes >= 0, 295., 295., face_states=faces)
        direction = jnp.array([[1., 0., 0.]])
        light = VoxelEBLight(jnp.array([-1., 1., 0.]), 0., 0., 0.)
        optics = VoxelEBOptics(VoxelOptics(jnp.zeros((1, 1)), jnp.zeros((1, 1))), 0.)
        settings = resolve("ve", None, ("ve",), "test_longwave_gather")
        prepared = _prepare_radiation(scene, optics, light, jnp.array([550.]), direction, None, 4, settings)
        receiver = boxes.size + 3
        source = boxes.size + 5 + 2
        temp = jnp.full((prepared.sunlit.size, 2), 295.).at[source].set(jnp.array([315., 285.]))
        receivers = jnp.array([receiver]) if cached else None
        cache = _longwave_cache(prepared, 4, settings, receivers) if cached else None
        assert (cache is not None) == cached

        # 提取指定接收面的长波吸收量。
        def received(lit_fraction):
            sampled = prepared._replace(sunlit=prepared.sunlit.at[source].set(lit_fraction))
            return _longwave(sampled, temp, 4, settings, cache=cache, receivers=receivers)[receiver]

        fraction = .25
        flux, derivative = jax.jit(jax.value_and_grad(received))(fraction)
        emitted_hot, emitted_cold = 5.670374419e-8 * np.array([315., 285.])**4
        np.testing.assert_allclose(flux, fraction * emitted_hot + (1. - fraction) * emitted_cold, rtol=1e-10)
        np.testing.assert_allclose(derivative, emitted_hot - emitted_cold, rtol=1e-10)


# 检查复用长波缓存时消光、气象和温度仍可微。
def test_longwave_cache_preserves_extinction_and_temperature_gradients_and_weather():
    material = np.zeros((1, 3, 1), np.int32)
    directions = jnp.array([[0., 1., 0.], [0., -1., 0.]])
    optics = VoxelEBOptics(VoxelOptics(jnp.array([[.15]]), jnp.array([[.1]])), .04)
    light = VoxelEBLight(directions[0], 0., 0., 300.)
    receivers = jnp.array([0, 2])
    settings = load("ve", overrides={"param.voxel_rt.direction_batch": 2})
    tiny = load("ve", overrides={"param.voxel_eb_radiation.longwave_cache_bytes": 1})

    # 叠加两个天空和温度条件不同的节点输出。
    def flux(lad, temperature, cached):
        scene = VoxelScene(material, jnp.zeros(3), 1., lad, False, 295., 295.)
        p = _prepare_radiation(scene, optics, light, jnp.array([550.]), directions, None, 64, settings)
        assert _longwave_cache(p, 64, tiny, receivers) is None
        cache = _longwave_cache(p, 64, settings, receivers) if cached else None
        assert (cache is not None) == cached
        t = jnp.full((1, 3, 1, 2), 295.).at[0, 1, 0, :].set(temperature)

        # 在缓存与重追踪模式下收集同一组长波结果。
        def node(weather, temperatures):
            return _longwave(weather, temperatures, 64, settings, cache=cache,
                             receivers=receivers if cached else None).ravel()[receivers].sum()
        return node(p, t) + node(p._replace(sky_longwave=p.sky_longwave + 50.), t + 2.)

    evaluate = jax.jit(jax.value_and_grad(flux, argnums=(0, 1)), static_argnums=2)
    expected, derivatives = evaluate(.8, 305., False)
    actual, gradients = evaluate(.8, 305., True)
    np.testing.assert_allclose((actual, *gradients), (expected, *derivatives), rtol=2e-5, equal_nan=False)
    assert all(abs(float(value)) > 0 for value in gradients)


# 容量溢出应按几何命中而非当前权重判断。
def test_compact_proxy_marks_overflow_by_geometry_not_current_weight():
    from types import SimpleNamespace
    from streamjax.radiation.voxel_eb import _pack_proxy_events

    w = SimpleNamespace(volume_support=jnp.array([True, False, True, True]),
                        volume_id=jnp.array([3, 4, 7, 9]), volume=jnp.array([0., 0., .2, .4]),
                        surface_id=jnp.array([1, 2, 3, 4]), surface=jnp.array([0., 0., 0., .3]))
    assert _pack_proxy_events(w, 2)[-1]
    ids, volume, surfaces, surface, overflow = _pack_proxy_events(w, 3)
    assert not overflow
    np.testing.assert_array_equal(ids, [3, 7, 9])
    np.testing.assert_allclose(volume, [0., .2, .4])
    np.testing.assert_array_equal(surfaces, [4])
    np.testing.assert_allclose(surface, [.3])


# 验证紧凑缓存可保留零厚度导数并处理容量不足。
def test_compact_proxy_keeps_zero_depth_derivative_and_supports_overflow():
    ids = np.zeros((1, 4, 1), np.int32)
    d = jnp.array([[0., 1., 0.], [0., -1., 0.]])
    light = VoxelEBLight(d[0], 0., 0., 260.)
    optics = VoxelEBOptics(VoxelOptics(jnp.array([[.1]]), jnp.array([[.1]])), .04)
    t = jnp.full((1, 4, 1, 2), 305.)
    compact = load('ve')
    dense = load('ve', overrides={'param.voxel_eb_radiation.longwave_compact': False})

    # 提取单格长波通量以比较不同缓存表示。
    def flux(lad, mode):
        scene = VoxelScene(ids, jnp.zeros(3), 1., lad, False, 300., 300., leaf_midplanes=np.ones_like(ids, bool))
        p = _prepare_radiation(scene, optics, light, jnp.array([550.]), d, None, 4, compact)
        cache = _longwave_cache(p, 4, dense if mode == 'dense' else compact)
        rays, weights = cache
        if mode == 'overflow':
            # A partial table must never be used, even when only one ray overflowed.
            cache = rays._replace(overflow=jnp.asarray(True)), jnp.zeros_like(weights)
        return _longwave(p, t, 4, compact, cache=cache)[0, 0, 0]

    evaluate = jax.jit(jax.value_and_grad(flux), static_argnums=1)
    for lad in (0., .7):
        ref = evaluate(lad, 'dense')
        assert abs(float(ref[1])) > 0.
        for mode in ('compact', 'overflow'):
            np.testing.assert_allclose(evaluate(lad, mode), ref, rtol=2e-5, atol=2e-5, equal_nan=False)


# 检查自动射线分批及缓存预算约束。
def test_auto_ray_batches_and_cache_limits(monkeypatch):
    import importlib
    rt = importlib.import_module('streamjax.radiation.voxel_rt')
    eb = importlib.import_module('streamjax.radiation.voxel_eb')
    monkeypatch.delenv('STREAMJAX_MAP_BATCH', raising=False)
    s = load('ve')
    p = s.section('param.voxel_rt')
    # 对固定任务规模计算接收点和方向批宽。
    def plan():
        return rt._ray_batches(p, 20480, 64, 3, 4, 64)
    for room, limit in [(None, 256 << 20), (1 << 30, 128 << 20), (80 << 30, 8 << 30)]:
        monkeypatch.setattr(rt, '_gpu_headroom', lambda: room)
        monkeypatch.setattr(eb, '_gpu_headroom', lambda: room)
        assert eb._longwave_budget(s) == limit
        rows, width = plan()
        if room is None:
            assert width == 0
        elif room == 1 << 30:
            assert 0 < rows < 512 and width == 64
        else:
            assert (rows, width) == (512, 64)
    assert eb._longwave_budget(load('ve', overrides={'param.voxel_eb_radiation.longwave_cache_bytes': 0})) == 0
    monkeypatch.setenv('STREAMJAX_MAP_BATCH', '0')
    assert plan() == (0, 0)


# 相机索引不完整时必须回退而不是使用部分缓存。
def test_camera_cache_uses_complete_index_set_or_falls_back():
    ids = np.array([0, -1, 0, 0, 0, 0], np.int32).reshape(1, 6, 1)
    scene = VoxelScene(ids, jnp.zeros(3), 1., .6, False, 295., 295.)
    optics = VoxelEBOptics(VoxelOptics(jnp.array([[.15]]), jnp.array([[.1]])), .04)
    s = load('ve', overrides={'param.voxel_rt.direction_batch': 2})
    d = jnp.array([[0., 1., 0.], [0., -1., 0.], [.6, .8, 0.]])
    p = _prepare_radiation(scene, optics, VoxelEBLight(d[0], 0., 0., 300.), jnp.array([550.]), d, None, 6, s)
    t = jnp.full((1, 6, 1, 2), 298.)
    reference = _longwave(p, t, 6, s)
    for groups in ([5, 2, 3, 0], [5, 4, 3, 2, 0]):
        cache, cells, covered = _plan_longwave(p, 6, s, jnp.array(groups), True)
        assert covered and cache is not None
        np.testing.assert_array_equal(cells, [0, 2, 3, 4, 5])
        np.testing.assert_allclose(_longwave(p, t, 6, s, cache=cache, receivers=cells), reference, rtol=2e-6)
    cache, cells, covered = _plan_longwave(p, 6, s, jnp.array([2]), True)
    assert cache is not None and not covered
    np.testing.assert_array_equal(cells, [2])
    tiny = load('ve', overrides={'param.voxel_eb_radiation.longwave_cache_bytes': 1})
    cache, _, covered = _plan_longwave(p, 6, tiny, jnp.array([5, 2, 3, 0]), True)
    assert cache is None and not covered


# 比较稀疏和稠密网格分批执行的辐射结果。
@pytest.mark.parametrize("solver", ["rt", "eb", "scalar"])
def test_sparse_numpy_grid_matches_dense_with_multiple_batches(monkeypatch, solver):
    monkeypatch.delenv("STREAMJAX_MAP_BATCH", raising=False)
    ids = np.array([0, -1, 0, -1, 0], dtype=np.int32).reshape((1, 5, 1))
    scene = VoxelScene(ids, jnp.zeros(3), 1., .6, False, 295., 295.)
    optics = VoxelOptics(jnp.array([[.15]]), jnp.array([[.1]]))
    light = VoxelIllumination(jnp.array([0., 1., 0.]), 500., 50.)
    directions = jnp.array([[0., 1., 0.], [0., -1., 0.]])

    # 在指定网格表示上计算两阶散射场。
    def field(compact):
        s = load("ve", overrides={"param.voxel_rt.compact_receivers": compact, "param.voxel_rt.map_batch": 2,
                                  "param.voxel_rt.direction_batch": 2 if compact else 0})
        if solver != "rt":
            result = voxel_eb_shortwave(scene, VoxelEBOptics(optics, .04), VoxelEBLight(directions[0], 500., 50., 300.),
                                        jnp.array([550.]), scattering_orders=1,
                                        scattering_closure="directional" if solver == "eb" else "scalar",
                                        diffuse_directions=directions, settings=s)
            return (*result.radiation, result.sunlit_fraction)
        return voxel_radiation(scene, optics, light, jnp.array([550.]), collision_orders=2,
                               diffuse_directions=directions, settings=s)

    for actual, expected in zip(field(True), field(False), strict=True):
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=1e-6, equal_nan=False)
