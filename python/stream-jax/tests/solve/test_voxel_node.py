"""Fixed-radiation VoxelEB checks against hash-pinned shader formulas."""

from hashlib import sha256
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import enable_x64

from streamjax.flux.water_evap import water_evap
from streamjax.radiation.net import net
from streamjax.solve.newton_step import newton_step
from streamjax.solve.relaxation import relaxation, voxel_stomatal_relaxation
from streamjax.solve.voxel_node import (
    VoxelForcing, VoxelRadiation, VoxelSurface, energy_pass, initial_iteration, node_balance,
)
from streamjax.storage.soil import ratio, ratio_radiative_scale
from streamjax.storage.voxel_history import initialize_history, prepare_history
from streamjax.storage.water_layer import area_capacity, water_layer


ENGINE = Path(__file__).resolve().parents[4] / "models" / "engine"
NATIVE_SOURCES = {
    "shared/shader/histream/functions.glsl": "2d8f8f967b54aaa9fa9dfb9771677de5709742ffc505dd2743a2c314ab83a7ba",
    "shared/shader/histream/global.glsl": "d94d8340df2abfedeea85376a03ffe82e0986f8c2c3023b7783f49bf29fa6bdd",
    "voxeleb/command.cpp": "b9f271bc62f9a83df113d3e22450eb2b22cd99c36d64f010a672c8ac2364cd9b",
    "voxeleb/shader/biochemical.comp": "8bfba1bb5823396c4aabab2c52109d90d8df409410e7f1ee0fb0fc23fa833d95",
    "voxeleb/shader/budget.comp": "cbee61e9765fbef3c2b9f36a78b2da66b3a7327b2bf2465531beeeaf665cd403",
    "voxeleb/shader/evapo.comp": "36ae5bb31a51f69fe86ae55a9412b781d29e9d0632299f65ce95d6ed63699f17",
    "voxeleb/shader/fluid_coupling.glsl": "c4bc34731a145cc0989c537d6422e3b5b2ad3363ea6e96ea532841cdfb37b168",
}


# 校验固定辐射参照所依赖的着色器版本。
@pytest.fixture(scope="module", autouse=True)
def native_sources():
    for relative, expected in NATIVE_SOURCES.items():
        native = ENGINE / relative
        assert sha256(native.read_bytes()).hexdigest() == expected, f"Recheck the VoxelEB transcription: {native}"


# 局部启用双精度核对求解梯度。
@pytest.fixture(autouse=True)
def float64():
    with enable_x64():
        yield


# 按输入坐标分别施加正负扰动计算雅可比。
def central_jacobian(function, point, steps):
    identity = np.eye(len(point))
    return np.stack([(function(point + step * axis) - function(point - step * axis)) / (2. * step)
                     for axis, step in zip(identity, steps)], axis=-1)


def test_voxel_net_radiation_uses_shader_emission():
    """functions.glsl:432-435 and budget.comp:166-194."""
    temperature = jnp.array([275., 303., 357.])
    for leaf in (False, True):
        faces = 2 if leaf else 1
        expected = 180. + 288. - faces * .96 * 5.670374419 * (np.asarray(temperature) / 100.) ** 4

        actual = net(180., 288., temperature, emissivity=.96, is_leaf=leaf, variant="ve")
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-9)
        reflectance = jnp.array([.03, .72, -.1])
        transmittance = jnp.array([.01, .4, .02])
        bounded_emissivity = np.array([.96, 0., 1.])
        bounded = 468. - faces * bounded_emissivity * 5.670374419 * (np.asarray(temperature) / 100.) ** 4
        np.testing.assert_allclose(net(180., 288., temperature, reflectance, transmittance,
                                       is_leaf=leaf, variant="ve"), bounded, atol=1e-9, rtol=1e-10)

        # 用体元净辐射公式区分叶片和其他材料。
        def radiation(values):
            return net(*values, is_leaf=leaf, variant="ve")

        values = jnp.array([180., 288., 303., .03, .01])
        difference = central_jacobian(radiation, values, [1e-3, 1e-3, 1e-3, 1e-5, 1e-5])
        np.testing.assert_allclose(jax.jacfwd(radiation)(values), difference, atol=1e-8, rtol=1e-8)


# 保存温度、气象、阻抗和辐射等节点测试条件。
class Case(NamedTuple):
    temperature: np.ndarray
    air_temperature: float
    pressure: float
    vapor_pressure: float
    resistance: float
    sunlit_fraction: float
    emissivity: float
    diffuse_shortwave: float
    direct_shortwave: float
    diffuse_longwave: float
    direct_longwave: float
    previous: np.ndarray
    depth: float
    dt: float
    source: float
    evaporation: float


DAY = Case(np.array([303., 296.]), 300., 1005., 16., 52., .63, .96, 140., 120., 320., 15.,
           np.array([297., 295.]), .12, 1800., 21., .62)
CASES = (
    DAY,
    DAY._replace(temperature=np.array([306., 292.]), air_temperature=309., pressure=880., vapor_pressure=19.,
                 resistance=.6, sunlit_fraction=0., emissivity=.88, depth=.005, evaporation=1.4),
    DAY._replace(temperature=np.array([329., 280.]), air_temperature=299., resistance=181., sunlit_fraction=1.,
                 diffuse_shortwave=65., direct_shortwave=480., dt=7200., source=-12., evaporation=0.),
    DAY._replace(temperature=np.array([303., 296.]), sunlit_fraction=.35, vapor_pressure=42., evaporation=.8),
    DAY._replace(depth=.005, dt=100000., evaporation=.4),
)
WATER_CAPACITY = 4.18e6


# 按材料和迭代次数重现原生阻尼。
def engine_damping(iteration, leaf):
    # budget.comp:285-288
    if iteration < 8:
        return .5 if leaf else .9
    if iteration < 20:
        return .3 if leaf else .5
    return .2 if leaf else .25


# 非有限候选先退回原温度，再执行物理限幅。
def engine_temperature(temperature, residual, response, damping):
    # budget.comp:404-405,447-450,513-517 and global.glsl:178-180
    candidate = temperature + np.clip(damping * residual / np.maximum(response, 1.), -5., 5.)
    return np.clip(np.where(np.isfinite(candidate), candidate, temperature), 175., 380.)


# 独立计算水面潜热和更新斜率。
def native_water_evap(temperature, density, pressure, vapor, aero, surface, coefficient):
    # evapo.comp:159-196, functions.glsl:190-202, global.glsl:160-161,
    # budget.comp:271-273,313-330
    c = temperature - 273.15
    latent_heat = (2.501 - .002361 * c) * 1e6
    saturated = 6.107 * 10 ** (7.5 * c / (237.3 + c))
    vapor_slope = saturated * np.log(10.) * 7.5 * 237.3 / (237.3 + c) ** 2  # 2026-12-08 参数统一：精确 ln10（原 2.3026）
    coefficient = np.clip(coefficient, 0., 1.)
    e_to_q = (18. / 28.96) / pressure
    path = np.where(vapor >= saturated, aero, aero + surface)   # 2026-12-08 公式统一（规范 §1.15）：凝露绕过 rss
    le = density / path * latent_heat * (saturated * e_to_q - vapor * e_to_q) * coefficient
    slope = density * latent_heat * e_to_q * vapor_slope / np.maximum(aero + surface, 1.) * coefficient
    return le, slope


def native_pass(case, material, iteration):
    """Double-precision transcription of the selected GLSL branches."""
    t = case.temperature
    # budget.comp:123-124,188-194 and functions.glsl:432-435
    incoming = case.diffuse_shortwave + case.diffuse_longwave
    absorbed = incoming + np.array([case.direct_shortwave + case.direct_longwave, 0.])
    rn = absorbed - case.emissivity * 5.670374419 * (t / 100.) ** 4
    # global.glsl:133-134, fluid_coupling.glsl:303-318,379-386,
    # evapo.comp:169-186 and budget.comp:289-303
    density = 100. * case.pressure * (1. - .378 * case.vapor_pressure / case.pressure) / (
        287.05 * case.air_temperature)
    # 2026-12-08 公式统一（规范 §1.3）：Kondo–Ishida 自由对流删除，只剩 1/ra
    excess = t - case.air_temperature
    conductance = 1. / max(1., case.resistance)
    h_slope = density * 1004. * conductance + np.zeros_like(excess)
    h = density * 1004. * conductance * excess
    radiation_slope = 4. * case.emissivity * 5.670374419e-8 * t ** 3
    if material == "water":
        # evapo.comp:230-239 and budget.comp:406-431
        le, le_slope = native_water_evap(t, density, case.pressure, case.vapor_pressure,
                                         1. / conductance, 0., case.evaporation)
        flux_rate = WATER_CAPACITY * max(case.depth, .01) / max(case.dt, 1.)
        g = flux_rate * (t - case.previous)
        weights = np.array([case.sunlit_fraction, 1. - case.sunlit_fraction])
        mixed_temperature = t @ weights
        residual = np.repeat((rn - h - le - g) @ weights, 2)
        response = np.repeat(
            max(flux_rate, 1.) + (h_slope + le_slope) @ weights
            + 4. * case.emissivity * 5.670374419e-8 * mixed_temperature ** 3, 2)
        start = np.repeat(mixed_temperature, 2)
    else:
        # budget.comp:205-213,317-324,346-349,432-450 and evapo.comp:198-205
        # 2026-12-08 公式统一（规范 §1.14、§1.15）：土壤不再有 θ < 0.03 的 LE = 0 截断（此例 θ = 0.02），
        # 材质常数 rss = 116（rssMethod = constant），凝露时绕过 rss；建筑仍无潜热
        if material == "soil":
            le, le_slope = native_water_evap(t, density, case.pressure, case.vapor_pressure, 1. / conductance, 116., 1.)
        else:
            le, le_slope = np.zeros_like(t), np.zeros_like(t)
        g = .35 * rn
        residual = rn - (h + le + g) + (case.source if material == "building" else 0.)
        response = .65 * radiation_slope + h_slope + le_slope
        start = t
    updated = engine_temperature(start, residual, response, engine_damping(iteration, False))
    return np.stack((updated, rn, h, le, g, residual, response))


# 把算例拆成表面、强迫、辐射与储热输入。
def node_inputs(case, material):
    density = 100. * (case.pressure - .378 * case.vapor_pressure) / (287.05 * case.air_temperature)
    forcing = VoxelForcing(case.air_temperature, case.vapor_pressure, case.pressure, density, 412.,
                           case.resistance, case.sunlit_fraction, soil_moisture=.02)
    surface = VoxelSurface(case.emissivity, surface_resistance=0. if material == "water" else 116.,
                           soil_reference_moisture=.15, heat_source=case.source,
                           evaporation_coefficient=case.evaporation)
    radiation = VoxelRadiation(case.diffuse_shortwave, case.direct_shortwave,
                               case.diffuse_longwave, case.direct_longwave)
    history = initialize_history(case.previous, case.sunlit_fraction)
    storage = prepare_history(history, case.sunlit_fraction, case.dt, material=material,
                              water_volumetric_heat_capacity=WATER_CAPACITY, water_mixing_depth=case.depth)
    return surface, forcing, radiation, storage


# 核对给定辐射下的一次能量更新。
@pytest.mark.parametrize("material", ["soil", "building", "water"])
def test_fixed_radiation_pass_matches_shader_balance(material):
    # 把迭代温度与通量打包为同序结果。
    def energy(case, iteration):
        inputs = node_inputs(case, material)
        initial = initial_iteration(case.temperature, inputs[1])
        state, flux = energy_pass(initial, *inputs, material=material, iteration=iteration)
        return jnp.stack((state.temperature, *flux))

    iterations = np.array([0, 7, 8, 19, 20, 35])
    batch = jax.tree.map(lambda *values: jnp.asarray(values), *CASES)
    passes = jax.jit(jax.vmap(jax.vmap(energy, in_axes=(None, 0)), in_axes=(0, None)))
    actual = np.asarray(passes(batch, iterations))
    expected = np.array([[native_pass(case, material, i) for i in iterations] for case in CASES])
    maxima = np.abs(actual - expected).max(axis=(0, 1, 3))
    print(f"{material} V2 max abs [T K; Rn, H, LE, G, residual W/m2; response W/m2/K]: {maxima}")
    np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=1e-10)


@pytest.mark.parametrize("material", ["soil", "building", "water"])
def test_fixed_radiation_engine_iteration_matches_shader_stop(material):
    """command.cpp:732-768,837-840,847-874 and budget.comp:452-456,482-505."""
    # 按材料在引擎模式下求节点平衡。
    def engine(case):
        return node_balance(case.temperature, *node_inputs(case, material), material=material, mode="engine")

    batch = jax.tree.map(lambda *values: jnp.asarray(values), *CASES)
    actual = jax.jit(jax.vmap(engine))(batch)
    for i, case in enumerate(CASES):
        for iteration in range(50):
            updated, _, _, _, _, residual, _ = native_pass(case, material, iteration)
            case = case._replace(temperature=updated)
            if iteration >= 2 and np.all(np.abs(residual) <= 2.):
                break
        final = native_pass(case, material, iteration + 1)[1:]
        assert actual.iterations[i] == iteration + 1
        assert actual.converged[i] == np.all(np.abs(final[4]) <= 2.)
        np.testing.assert_allclose(actual.temperature[i], case.temperature, atol=1e-9, rtol=0)
        np.testing.assert_allclose([term[i] for term in actual.flux], final, atol=1e-9, rtol=1e-10)
    print(f"{material} fixed-radiation engine iterations: {np.asarray(actual.iterations).tolist()}")


def reference_root(case, material):
    """Bisection of the selected GLSL residual at fixed absorbed radiation."""
    lower, upper = np.full(2, 220.), np.full(2, 365.)

    # 取给定温度处的原生能量残差。
    def residual(t):
        return native_pass(case._replace(temperature=t), material, 0)[5]

    assert np.all(residual(lower) > 0.) and np.all(residual(upper) < 0.)
    for _ in range(55):
        mid = .5 * (lower + upper)
        positive = residual(mid) > 0.
        lower = np.where(positive, mid, lower)
        upper = np.where(positive, upper, mid)
    return .5 * (lower + upper)


# 对照独立温度根并检查隐式梯度。
@pytest.mark.parametrize("material", ["soil", "building", "water"])
def test_fixed_radiation_implicit_temperature_and_gradient(material):
    variables = {
        "direct_shortwave": 1e-2,
        "diffuse_longwave": 1e-2,
        "emissivity": 1e-5,
        "resistance": 1e-3,
    }
    if material == "building":
        variables["source"] = 1e-2
    elif material == "water":
        variables.update(depth=1e-5, evaporation=1e-5, sunlit_fraction=1e-5)
    parameters = jnp.asarray([getattr(DAY, name) for name in variables])

    # 对指定材料调用精确节点求解。
    def solve(p):
        case = DAY._replace(**dict(zip(variables, p)))
        return node_balance(case.temperature, *node_inputs(case, material), material=material, mode="exact")

    solution = jax.jit(solve)(parameters)
    assert bool(solution.converged)
    expected = reference_root(DAY, material)
    np.testing.assert_allclose(solution.temperature, expected, atol=1e-9, rtol=0)
    np.testing.assert_allclose(solution.flux.residual, 0., atol=1e-8, rtol=0)

    # 只提取节点温度用于扰动和求导。
    def temperature(p):
        return solve(p).temperature

    forward = jax.jit(temperature)
    automatic = jax.jacfwd(forward)(parameters)
    difference = central_jacobian(forward, parameters, variables.values())
    np.testing.assert_allclose(automatic, difference, atol=1e-8, rtol=1e-7)
    np.testing.assert_allclose(jax.jacrev(forward)(parameters), automatic, atol=1e-10, rtol=1e-9)
    print(f"{material} exact root max |JAX-GLSL bisection| [K]: {np.max(np.abs(solution.temperature - expected)):.3e}; "
          f"max |residual| [W/m2]: {np.max(np.abs(solution.flux.residual)):.3e}; "
          f"V3 max |JAX-central difference| across {len(variables)} inputs: {np.max(np.abs(automatic-difference)):.3e}")


def test_voxel_direct_soil_heat_ratio():
    """budget.comp:205-213,346-349 and global.glsl:28."""
    radiation = jnp.array([-90., 0., 160., 421.])
    expected = np.array([-31.5, 0., 56., 147.35])
    flux, explicit_slope = ratio(radiation, variant="ve")
    np.testing.assert_allclose(flux, expected, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(explicit_slope, np.zeros(4))
    assert ratio_radiative_scale() == .65
    forward = lambda rn: jnp.stack(ratio(rn, variant="ve"))
    difference = central_jacobian(forward, radiation, [.01] * len(radiation))
    np.testing.assert_allclose(jax.jacfwd(forward)(radiation), difference, atol=1e-10, rtol=0)


def test_voxel_mixed_water_storage_rates():
    """evapo.comp:230-239 and budget.comp:418-420."""
    # 将水层储热通量与斜率一起输出。
    def storage(p):
        return jnp.stack(water_layer(p[0], p[1], p[2], volumetric_heat_capacity=p[3], mixing_depth=p[4],
                                     variant="ve"))

    parameters = jnp.array([301., 298., 600., WATER_CAPACITY, .2])
    expected = np.array([4180., 4180. / 3.])
    np.testing.assert_allclose(storage(parameters), expected, atol=1e-12, rtol=0)
    clamped = parameters.at[2].set(.5).at[4].set(.005)
    np.testing.assert_allclose(storage(clamped), [125400., 41800.], atol=1e-12, rtol=0)
    capacity = area_capacity(WATER_CAPACITY, .2, variant="ve")
    np.testing.assert_allclose(water_layer(301., 298., 600., heat_capacity_per_area=capacity, variant="ve"),
                               expected, atol=1e-12, rtol=0)
    difference = central_jacobian(storage, parameters, [1e-3, 1e-3, .01, 10., 1e-5])
    np.testing.assert_allclose(jax.jacfwd(storage)(parameters), difference, atol=1e-7, rtol=1e-8)


def test_voxel_water_evaporation_and_condensation():
    """evapo.comp:191-197 and budget.comp:313-330."""
    # 由气动阻抗建立换热输入后计算水面蒸发。
    def latent(p, explicit_resistance=True):
        t, density, pressure, vapor, aero, surface, coefficient = p
        return jnp.stack(water_evap(t, density, pressure, vapor, density * 1004. / aero, surface, coefficient,
                                     aero_resistance=aero if explicit_resistance else None, variant="ve"))

    parameters = jnp.array([300., 1.17, 1000., 17., 46., 2.4, .64])
    for vapor, coefficient in ((17., .64), (48., .64), (17., 1.2), (17., -.2)):
        point = parameters.at[3].set(vapor).at[6].set(coefficient)
        expected = native_water_evap(*np.asarray(point))
        np.testing.assert_allclose(latent(point), expected, atol=1e-9, rtol=1e-10)
        np.testing.assert_allclose(latent(point, False), expected, atol=1e-9, rtol=1e-10)
    steps = [1e-3, 1e-5, 1e-2, 1e-3, 1e-3, 1e-3, 1e-5]
    difference = central_jacobian(latent, parameters, steps)
    np.testing.assert_allclose(jax.jacfwd(latent)(parameters), difference, atol=1e-7, rtol=1e-7)


# 验证体元阻尼、温度增量及方向导数。
@pytest.mark.parametrize("leaf", [False, True])
def test_voxel_temperature_damping_and_newton_step(leaf):
    temperature = jnp.array([300., 293., 289., 378., 177., 310., 330.])
    residual = jnp.array([31., 60., -60., 100., -60., jnp.nan, 2.])
    response = jnp.array([20., 2., 2., 10., 3., 4., .2])
    for iteration in (0, 7, 8, 19, 20, 49):
        damping = engine_damping(iteration, leaf)
        assert float(relaxation(iteration=iteration, is_leaf=leaf, variant="ve")) == damping
        expected = engine_temperature(temperature, residual, response, damping)
        actual = newton_step(temperature, residual, response, iteration=iteration, is_leaf=leaf, variant="ve")
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)

    # 固定迭代编号，对比叶片和其他材料更新。
    def update(arguments):
        return newton_step(*arguments, iteration=8, is_leaf=leaf, variant="ve")

    point = jnp.array([300., 31., 20.])
    direction = jnp.array([.3, 12., -.7])
    h = 1e-3
    derivative = jax.jvp(update, (point,), (direction,))[1]
    np.testing.assert_allclose(derivative, (update(point + h * direction) - update(point - h * direction)) / (2. * h),
                               atol=1e-9, rtol=1e-8)


# 核对含无穷值时的回退、限幅次序与导数。
@pytest.mark.parametrize("damping", [0., .5])
def test_voxel_newton_handles_infinities_in_native_update_order(damping):
    temperature = np.array([300., 300., 300., 300., 300., 300., 300., 300., 379.])
    residual = np.array([np.inf, -np.inf, 6., 6., np.inf, 6., np.nan, np.inf, np.inf])
    response = np.array([4., 4., -np.inf, np.inf, np.inf, np.nan, 4., -np.inf, 4.])
    with np.errstate(invalid="ignore"):
        expected = engine_temperature(temperature, residual, response, damping)
    fn = jax.jit(lambda t, r, s: newton_step(t, r, s, relaxation=damping, variant="ve"))
    actual = fn(temperature, residual, response)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(jax.jacfwd(lambda ts: fn(ts, residual, response))(temperature).diagonal(),
                                  np.where(expected < 380., 1., 0.))


def test_voxel_collatz_stomatal_damping():
    """biochemical.comp:192-198, independent of the calculation of the new resistance."""
    previous = jnp.array([120., 0., 625000., 625001., jnp.nan, 300., 500.])
    fresh = jnp.array([270., 80., 400., 150., 110., 0., jnp.nan])
    expected = np.array([180., 80., 15811.388300841896, 150., 110., 0., np.nan])
    np.testing.assert_array_equal(voxel_stomatal_relaxation(fresh, previous, 0), fresh)
    np.testing.assert_allclose(voxel_stomatal_relaxation(fresh, previous, 3), expected, atol=1e-12, rtol=1e-12)

    # 在指定迭代位置评价气孔阻抗松弛。
    def damp(p):
        return voxel_stomatal_relaxation(p[0], p[1], 3)

    point = jnp.array([270., 120.])
    direction = jnp.array([2., -1.])
    h = 1e-3
    derivative = jax.jvp(damp, (point,), (direction,))[1]
    np.testing.assert_allclose(derivative, (damp(point + h * direction) - damp(point - h * direction)) / (2. * h),
                               atol=1e-9, rtol=1e-8)
