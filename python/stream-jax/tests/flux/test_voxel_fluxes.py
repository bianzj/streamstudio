"""VoxelEB H and LE against pinned GLSL formulas and centered differences.

2026-12-08 公式统一（规范 §1.3、§1.14、§1.15）：参考式改为新式——凝露（e_a ≥ es）时 LE 与 Newton 斜率均只用 ra
（绕过表面/气孔阻抗，对齐 budget.comp / cpu_soil_energy.cpp）；Kondo–Ishida 自由对流删除；θ < 0.03 干土截断删除；
土壤常数 rss 不再按 θref/θ 缩放（rssMethod = constant）。
"""

from hashlib import sha256
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import enable_x64

from streamjax.core.settings import default_settings
from streamjax.flux.latent import latent, latent_slope_engine
from streamjax.flux.sensible import leaf_conductance, sensible
from streamjax.flux.vapor import saturation, saturation_slope_engine
from streamjax.leaf.photosynthesis import LeafParams
from streamjax.solve.voxel_node import VoxelForcing, VoxelRadiation, VoxelSurface, energy_pass, initial_iteration


ENGINE = Path(__file__).resolve().parents[4] / "models" / "engine"
SHADERS = {
    "shared/shader/histream/functions.glsl": "93272f484694b18fe3a7890a579ee6e1ff4e5e5945e5287f5cc69bf802f1229f",
    "shared/shader/histream/global.glsl": "5435c740ed7c979124b598d66a442618134f0808f10f82a428e3c54bb08e0722",
    "voxeleb/shader/aeresist.comp": "367ea2fe00cb70fa03eb1eec2e689e85e529c41c925b413bdaec305dde187159",
    "voxeleb/shader/budget.comp": "b99b4814004c82ae69ac3f2e1297a2dcd33c1937b64e5b65c033914d09f52476",
    "voxeleb/shader/evapo.comp": "c53bcf10a84bd2142a3e72bb717dbafc56374c2f7344a04a228ddc85f0aa0549",
    "voxeleb/shader/fluid_coupling.glsl": "ffcd73fef3f0d2f26e5ab55ccae343886278ccda87b1940375a7fac9da772478",
}


# 防止参照着色器变化后仍沿用旧公式。
@pytest.fixture(scope="module", autouse=True)
def pinned_shaders():
    for relative, digest in SHADERS.items():
        source = ENGINE / relative
        assert sha256(source.read_bytes()).hexdigest() == digest, f"Recheck the GLSL transcription: {source}"


# 局部启用双精度检验导数。
@pytest.fixture(autouse=True)
def float64():
    with enable_x64():
        yield


# 逐坐标构造中心差分雅可比。
def centered_jacobian(function, point, steps):
    directions = np.eye(len(point)) * np.asarray(steps)
    return np.stack([(function(point + delta) - function(point - delta)) / (2. * step)
                     for delta, step in zip(directions, steps)], axis=-1)


# 按着色器求饱和水汽压及更新斜率。
def shader_vapor(temperature):
    # functions.glsl: es_fun / s_fun；测试温度在引擎的限幅范围内。
    celsius = temperature - 273.15
    vapor = 6.107 * np.power(10., 7.5 * celsius / (237.3 + celsius))
    slope = vapor * np.log(10.) * 7.5 * 237.3 / np.square(237.3 + celsius)  # 2026-12-08 参数统一：精确 ln10（原 2.3026）
    return vapor, slope


# 按着色器返回带符号潜热和斜率。
def shader_latent(temperature, density, pressure, local_vapor, aero, surface):
    # evapo.comp:119-123,161-163,170-191 and budget.comp:240-246,271-273,313-316
    vapor, vapor_slope = shader_vapor(temperature)
    e_to_q = 18. / 28.96 / pressure
    latent_heat = (2.501 - .002361 * (temperature - 273.15)) * 1e6
    path = np.where(local_vapor >= vapor, aero, aero + surface)       # 凝露绕过 rs（规范 §1.15）
    flux = density / path * latent_heat * (vapor * e_to_q - local_vapor * e_to_q)
    slope_path = np.where(local_vapor >= vapor, aero, aero + np.maximum(surface, 0.))
    slope = density * latent_heat * e_to_q * np.maximum(vapor_slope, 0.) / np.maximum(slope_path, 1.)
    return np.stack((flux, slope))


# 以给定热导评价体元显热及其响应。
def voxel_sensible(arguments):
    temperature, reference, density, raw_face_resistance = arguments
    conductance = leaf_conductance(density, raw_face_resistance, variant="ve")
    return jnp.stack(sensible(temperature, reference, conductance, variant="ve"))


# 并列计算体元潜热和引擎更新斜率。
def voxel_latent(arguments):
    return jnp.stack((latent(*arguments, variant="ve"), latent_slope_engine(*arguments, variant="ve")))


# 比较叶面热导对应的显热与牛顿斜率。
def test_sensible_leaf_conductance_matches_shader():
    # evapo.comp:170-190 and budget.comp:249,289,308-311.
    # The leaf aerodynamic resistance already applies to one face in aeresist.comp:351-353.
    cases = [(306., 298., 1.18, 54.), (289., 296., .97, 93.), (300., 300., 1.21, 30.), (300.1, 300., 1.16, .4)]
    t, reference, density, raw_ra = np.asarray(cases).T
    conductance = density * 1004. / np.maximum(raw_ra, 1.)
    expected = np.stack((conductance * (t - reference), conductance), axis=-1)
    actual = np.asarray(jax.jit(jax.vmap(voxel_sensible))(jnp.asarray(cases)))
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-12)
    print(f"H V2 max error [H, Newton slope]: {np.max(np.abs(actual - expected), axis=0)}")


# 核对不同气动阻抗下的显热雅可比。
@pytest.mark.parametrize("aero", [54., .4], ids=["open", "floor-active"])
def test_sensible_jacobian(aero):
    point = jnp.asarray([306., 298., 1.18, aero])
    flux = jax.jit(voxel_sensible)
    difference = centered_jacobian(flux, point, [1e-3, 1e-3, 1e-4, 1e-3])
    automatic = jax.jacfwd(flux)(point)
    np.testing.assert_allclose(automatic, difference, atol=5e-9, rtol=2e-9)
    np.testing.assert_allclose(automatic[0, 0], flux(point)[1], atol=1e-12, rtol=0)
    print(f"H V3 max error (ra={aero:g}): {np.max(np.abs(automatic - difference)):.3e}")


# 检查蒸发与凝结通量的符号及斜率。
def test_signed_latent_flux_and_newton_slope_match_shader():
    saturation_at_301 = shader_vapor(301.)[0]
    cases = np.asarray([
        [306., 1.18, 1013., 18., 54., 70.],  # evaporation
        [286., .97, 875., 24., 93., 106.],  # condensation
        [301., 1.1, 940., saturation_at_301, 37., 62.],
        [302., 1.16, 960., 18., .64, .11],  # probe the Newton denominator floor with an effective resistance
        [298., 1.04, 910., 14., 13., -.25],  # only budget.comp clamps this negative surface resistance
    ])
    expected = shader_latent(*cases.T).T
    actual = np.asarray(jax.jit(jax.vmap(voxel_latent))(jnp.asarray(cases)))
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-12)
    assert actual[0, 0] > 0. > actual[1, 0]
    assert abs(actual[2, 0]) < 1e-12
    assert np.all(actual[:, 1] > 0.)
    print(f"LE V2 max error [LE, Newton slope]: {np.max(np.abs(actual - expected), axis=0)}")
    print(f"LE evaporation and condensation [W/m2]: {actual[:2, 0]}")


# 分别核对物理潜热和更新斜率的梯度。
@pytest.mark.parametrize("vapor", [18., 44.], ids=["evaporation", "condensation"])
def test_physical_latent_and_newton_slope_jacobians(vapor):
    point = jnp.asarray([299., 1.12, 876., vapor, 47., 84.])
    flux = jax.jit(voxel_latent)
    steps = [1e-3, 1e-4, 1e-2, 1e-3, 1e-3, 1e-3]
    difference = centered_jacobian(flux, point, steps)
    automatic = jax.jacfwd(flux)(point)
    np.testing.assert_allclose(automatic, difference, atol=1e-8, rtol=1e-8)
    np.testing.assert_allclose(jax.jacrev(flux)(point), automatic, atol=1e-11, rtol=1e-11)
    physical = automatic[0, 0]
    newton = flux(point)[1]
    assert abs(physical - newton) > .01  # The physical derivative includes d(lambda)/dT.
    assert automatic[0, 3] < 0. and automatic[1, 3] == 0.
    print(f"LE V3 max error (e_air={vapor:g} hPa): {np.max(np.abs(automatic - difference)):.3e}; "
          f"physical dLE/dT and Newton slope [W/m2/K]: {physical:.9f}, {newton:.9f}")


# 按材料与含水条件核对双状态通量和残差。
@pytest.mark.parametrize("material,moisture,coefficient", [
    ("vegetation", .15, 1.), ("soil", .03, 1.), ("soil", .029, 1.), ("building", .15, 1.), ("water", .15, .62),
], ids=["vegetation", "soil-at-threshold", "dry-soil", "building", "water"])
def test_state_fluxes_and_material_factors(material, moisture, coefficient):
    temperature = np.asarray([306., 286.])  # sunlit, shaded
    node_pressure, node_temperature, node_vapor = 875., 305., 12.
    local_temperature, local_vapor = 299., 24.
    # global.glsl:133-134 uses node meteorology for density, while evapo.comp:123-124 uses local T and e.
    density = 100. * (node_pressure - .378 * node_vapor) / (287.05 * node_temperature)
    forcing = VoxelForcing(local_temperature, local_vapor, node_pressure, density, 410., 54., .65,
                           soil_moisture=moisture)
    leaf = material == "vegetation"
    whole_rs = np.asarray([31., 68.])
    radiation = VoxelRadiation(180., 75., 310., 5.)
    surface = VoxelSurface(0., 12., .15, LeafParams() if leaf else None, evaporation_coefficient=coefficient)
    state = initial_iteration(temperature, forcing, previous_resistance=whole_rs)
    _, flux = energy_pass(state, surface, forcing, radiation, material=material, leaf_method=1,
                          advance=False, update_physiology=False)

    # 2026-12-08 公式统一（规范 §1.3）：Kondo–Ishida 自由对流删除，只剩强迫导度 1/ra
    excess = temperature - local_temperature
    conductance = 1. / 54.
    expected_h = density * 1004. * conductance * excess
    expected_h_slope = density * 1004. * conductance
    # evapo.comp:141-156,191-205, budget.comp:260-266,317-331,384-424 and fluid_coupling.glsl:63-73.
    surface_resistance = 12.
    if leaf:
        surface_resistance = 2. * whole_rs
    # 2026-12-08 公式统一（规范 §1.14）：VoxelSurface.sellers 缺省 False = 材质常数 rss（不缩放），干土截断删除
    factor = 0. if material == "building" else coefficient
    expected_le, expected_le_slope = factor * shader_latent(temperature, density, node_pressure, local_vapor,
                                                           1. / conductance, surface_resistance)
    faces = 2 if leaf else 1
    residual = np.asarray([570., 490.]) - faces * (expected_h + expected_le)
    response = faces * (expected_h_slope + expected_le_slope)
    if material == "water":
        weights = np.asarray([.65, .35])
        residual, response = np.repeat(residual @ weights, 2), np.repeat(response @ weights, 2)
    expected = np.stack((expected_h, expected_le, residual, np.broadcast_to(response, temperature.shape)))
    actual = np.stack((flux.sensible, flux.latent, flux.residual, flux.response))
    np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=1e-12)
    print(f"{material} ({moisture:g}) V2 max error [H, LE, residual, response]: {np.max(np.abs(actual - expected), axis=1)}")


# 确认体元饱和压直接使用未裁剪温度。
def test_voxel_saturation_uses_unclamped_shader_temperature():
    temperatures = np.asarray([170., 200., 273.15, 306., 370., 385.])
    expected = shader_vapor(temperatures)
    actual = saturation(temperatures, variant="ve"), saturation_slope_engine(temperatures, variant="ve")
    np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=1e-12)
    print(f"VoxelEB Tetens V2 max error [vapor, Newton slope]: {np.max(np.abs(np.asarray(actual) - expected), axis=1)}")


# 比较不同变体的水汽压及斜率梯度。
@pytest.mark.parametrize("variant", ["hs", "fe", "ve"])
def test_histream_vapor_pressure_and_engine_slope_gradients(variant):
    settings = default_settings("fe") if variant == "hs" else None

    # 用同一温度输入同时求饱和压和引擎斜率。
    def values(temperature):
        return jnp.stack((saturation(temperature, variant=variant, settings=settings),
                          saturation_slope_engine(temperature, variant=variant, settings=settings)))

    temperatures = jnp.asarray([170., 205., 273.15, 312., 365., 385.])
    derivative = jax.jit(jax.vmap(jax.jacfwd(values)))(temperatures)
    step = 1e-3
    evaluate = jax.jit(jax.vmap(values))
    difference = (evaluate(temperatures + step) - evaluate(temperatures - step)) / (2. * step)
    np.testing.assert_allclose(derivative, difference, atol=1e-8, rtol=1e-8)
    if variant in ("hs", "fe"):
        np.testing.assert_array_equal(derivative[np.asarray([0, 5])], 0.)
    else:
        assert np.all(np.asarray(derivative) > 0.)
    print(f"{variant} Tetens V3 maximum error [vapor gradient, Newton slope gradient]: "
          f"{np.max(np.abs(derivative - difference), axis=0)}")
