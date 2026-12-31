"""FacetEB local LE, photovoltaic power and water exchange against the current shader."""

from hashlib import sha256
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import enable_x64

from streamjax.flux.latent import latent, latent_slope_engine
from streamjax.flux.photovoltaic import photovoltaic
from streamjax.flux.water_evap import water_evap


SHADER = Path(__file__).resolve().parents[4] / "models" / "engine" / "faceteb" / "shader"
SOURCES = {
    "energy.comp": "0c20660f5b2ce4e9807c06fc8131109e08134610037b59fac853427bdaad900f",
    "energy_math.glsl": "e5362ffea9b40b56fae41ab71f57ecb2f87d8e6806fda9785323d960e4365448",
}

LE_INTERIOR = (306., 1.18, 1013., 18., 54., 70.)
LE_HUMID = (286., 1.12, 940., 23., 45., 62.)
LE_PRESSURE_FLOOR = (301., 1.04, 85., 18., 48., 52.)
LE_RESISTANCE_FLOOR = (298., 1.15, 970., 18., .44, .21)
LE_COLD = (170., 1.31, 965., .00001, 43., 90.)
LE_HOT = (387., 1.02, 940., 20., 44., 58.)

PV_INTERIOR = (.21, -.0042, .67, 570., 189., 315., 480., 120.)
PV_UPPER = (.21, -.0042, .67, 570., 189., 315., 64., 30.)
PV_LOWER = (.23, -.018, .72, 750., 81., 360., 480., 58.)
PV_DARK = (.21, -.0042, .67, 0., 0., 315., 0., 0.)
PV_AT_UPPER = (.25, -.004, .5, 480., 64., 298.15, 96., 32.)

WATER_INTERIOR = (302., 1.18, 980., 17., 11., 17., .63)
WATER_HUMID = (284., 1.1, 930., 23., 14., 2., .75)
WATER_CONDUCTANCE_FLOOR = (299., 1.04, 950., 14., 4e-7, 10., .57)


# 校验面元通量参照着色器的内容摘要。
@pytest.fixture(scope="module", autouse=True)
def pinned_shader_reference():
    for file, digest in SOURCES.items():
        assert sha256((SHADER / file).read_bytes()).hexdigest() == digest, f"Recheck reference against {file}"


# 局部启用双精度以减小差分误差。
@pytest.fixture(autouse=True)
def float64():
    with enable_x64():
        yield


# 按着色器计算潜热及非负更新斜率。
def shader_latent(arguments):
    # energy.comp:62-65 and energy_math.glsl:67-83, in shader operand order.
    t, density, pressure, vapor, aero, surface = arguments
    f = arguments.dtype.type
    c = t - f(273.15)
    bounded_c = np.clip(c, f(175.0) - f(273.15), f(380.0) - f(273.15))
    denominator = f(237.3) + bounded_c
    saturation = f(6.107) * np.power(f(10.), f(7.5) * bounded_c / denominator)
    saturation_slope = saturation * f(2.302585092994046) * f(7.5) * f(237.3) / np.power(denominator, f(2.))  # 2026-12-08 参数统一：精确 ln10（原 2.3026）
    heat = (f(2.501) - f(.002361) * c) * f(1e6)
    ratio = f(.6215469613259669)
    pressure = max(f(100.), pressure)
    resistance = max(f(1.), aero + surface)
    deficit = ratio * max(f(0.), saturation - vapor) / pressure
    flux = density * heat * deficit / resistance
    slope = density / resistance * (f(-2361.) * deficit + heat * ratio * saturation_slope / pressure)
    return np.array([flux, max(f(0.), slope)])


# 计算光伏输出功率和温度响应参照。
def shader_photovoltaic(arguments, enabled=True):
    # energy.comp:152-157, physical inputs already prepared by the host.
    eta, gamma, bifaciality, front, back, t, absorbed_front, absorbed_back = arguments
    f = arguments.dtype.type
    incident = front + bifaciality * back
    available = absorbed_front + absorbed_back
    raw = eta * (f(1.) + gamma * (t - f(298.15))) * incident
    power = np.clip(raw, f(0.), max(f(0.), available)) if enabled else f(0.)
    slope = eta * gamma * incident if enabled and 0. < raw < available else f(0.)
    return np.array([power, slope])


# 按水面蒸发系数缩放潜热及斜率。
def shader_water(arguments):
    # energy.comp:62,159-162, where the uploaded evaporation coefficient is already configured.
    t, density, pressure, vapor, conductance, surface, coefficient = arguments
    f = arguments.dtype.type
    aero = density * f(1004.) / max(f(1e-6), conductance)
    return coefficient * shader_latent(np.array([t, density, pressure, vapor, aero, surface]))


# 并列输出面元潜热与引擎牛顿斜率。
def facet_latent(arguments):
    return jnp.stack((latent(*arguments, variant="fe"), latent_slope_engine(*arguments, variant="fe")))


# 按光伏开关提取功率及响应。
def facet_photovoltaic(arguments, enabled=True):
    return jnp.stack(photovoltaic(*arguments, is_pv=enabled, variant="fe"))


# 把水面蒸发结果组织为比较向量。
def facet_water(arguments):
    return jnp.stack(water_evap(*arguments, variant="fe"))


# 核对各测试点的着色器参照并返回实际值。
def check_shader(name, reference, function, cases):
    for dtype, relative_tolerance in ((np.float32, 1e-5), (np.float64, 1e-12)):
        points = np.asarray(cases, dtype=dtype)
        expected = np.stack([reference(point) for point in points])
        actual = np.asarray(jax.jit(jax.vmap(function))(jnp.asarray(points)))
        np.testing.assert_allclose(actual, expected, rtol=relative_tolerance, atol=0.)
        errors = np.abs(actual - expected)
        relative = np.divide(errors, np.abs(expected), out=np.zeros_like(errors), where=expected != 0.)
        print(f"{name} V2 {dtype.__name__} absolute {errors.max(axis=0)} relative {relative.max(axis=0)}")
    return actual


# 检查各输入偏导并返回雅可比供分支断言。
def check_derivatives(name, reference, function, values, steps):
    point = np.asarray(values, dtype=np.float64)
    offsets = np.diag(steps)
    finite = np.stack([(reference(point + delta) - reference(point - delta)) / (2. * step)
                       for delta, step in zip(offsets, steps)], axis=-1)
    function = jax.jit(function)
    jacobian = np.asarray(jax.jacfwd(function)(jnp.asarray(point)))
    reverse = jax.jacrev(function)(jnp.asarray(point))
    np.testing.assert_allclose(jacobian, finite, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(reverse, jacobian, rtol=1e-12, atol=1e-12)
    errors = np.abs(jacobian - finite)
    relative = np.divide(errors, np.abs(finite), out=np.zeros_like(errors), where=np.abs(finite) > 1e-9)
    print(f"{name} V3 absolute {errors.max(axis=1)} relative {relative.max(axis=1)}")
    return jacobian


# 核对潜热截断时通量和斜率的不同处理。
def test_facet_latent_and_newton_slope_match_shader():
    cases = (LE_INTERIOR, LE_HUMID, LE_PRESSURE_FLOOR, LE_RESISTANCE_FLOOR, LE_COLD, LE_HOT)
    result = check_shader("latent", shader_latent, facet_latent, cases)
    assert result[0, 0] > 0. and result[1, 0] == 0. and result[1, 1] > 0.


# 在连续区分辨物理潜热导数与引擎更新斜率。
@pytest.mark.parametrize("values", [LE_INTERIOR, LE_HUMID, LE_PRESSURE_FLOOR, LE_RESISTANCE_FLOOR, LE_COLD, LE_HOT],
                         ids=["evaporation", "humid", "pressure-floor", "resistance-floor", "temperature-floor", "temperature-cap"])
def test_facet_latent_gradients_within_branches(values):
    vapor_step = 1e-7 if values == LE_COLD else 1e-3
    derivative = check_derivatives("latent", shader_latent, facet_latent, values,
                                   [1e-3, 1e-4, 1e-2, vapor_step, 1e-3, 1e-3])
    exact_temperature = derivative[0, 0]
    engine_slope = float(facet_latent(jnp.asarray(values))[1])
    if values == LE_INTERIOR:
        # 2026-12-08 参数统一：引擎改用精确 ln10（原 2.3026 略大于 ln10），Newton 斜率与精确导数一致到差分误差。
        np.testing.assert_allclose(engine_slope, exact_temperature, rtol=1e-6)
    elif values == LE_HUMID:
        np.testing.assert_array_equal(derivative[0], 0.)
        assert engine_slope > 0.
    elif values in (LE_COLD, LE_HOT):
        # The saturation pressure is constant beyond the temperature limits. The heat of vaporization still varies.
        assert exact_temperature < 0. < engine_slope
    elif values == LE_PRESSURE_FLOOR:
        np.testing.assert_array_equal(derivative[:, 2], 0.)
    elif values == LE_RESISTANCE_FLOOR:
        np.testing.assert_array_equal(derivative[:, 4:], 0.)
    print(f"latent temperature derivative/engine slope [W m-2 K-1]: {exact_temperature}, {engine_slope}")


# 核对光伏功率与斜率，关闭时两者均为零。
def test_facet_photovoltaic_power_and_slope_match_shader():
    result = check_shader("PV", shader_photovoltaic, facet_photovoltaic,
                          (PV_INTERIOR, PV_UPPER, PV_LOWER, PV_DARK, PV_AT_UPPER))
    assert result[0, 0] > result[1, 0] > 0. and result[0, 1] < 0.
    np.testing.assert_array_equal(result[1:], [[94., 0.], [0., 0.], [0., 0.], [128., 0.]])
    disabled = check_shader("PV disabled", lambda p: shader_photovoltaic(p, False),
                            lambda p: facet_photovoltaic(p, False), (PV_INTERIOR,))
    np.testing.assert_array_equal(disabled, 0.)


# 检验各光伏分支及上限处的灵敏度。
@pytest.mark.parametrize("values,enabled", [(PV_INTERIOR, True), (PV_UPPER, True), (PV_LOWER, True), (PV_INTERIOR, False)],
                         ids=["bifacial", "upper-clamp", "lower-clamp", "disabled"])
def test_facet_photovoltaic_gradients_within_branches(values, enabled):
    derivative = check_derivatives("PV", lambda p: shader_photovoltaic(p, enabled),
                                   lambda p: facet_photovoltaic(p, enabled), values,
                                   [1e-5, 1e-6, 1e-4, 1e-2, 1e-2, 1e-3, 1e-2, 1e-2])
    assert derivative[0, 5] == pytest.approx(float(facet_photovoltaic(jnp.asarray(values), enabled)[1]))
    if enabled and values == PV_UPPER:
        np.testing.assert_array_equal(derivative[0], [0., 0., 0., 0., 0., 0., 1., 1.])
    elif not enabled or values == PV_LOWER:
        np.testing.assert_array_equal(derivative, 0.)


# 验证开阔水面通量随蒸发系数缩放。
def test_facet_open_water_exchange_matches_shader():
    cases = (WATER_INTERIOR, WATER_HUMID, WATER_CONDUCTANCE_FLOOR,
             (*WATER_INTERIOR[:-1], 0.), (*WATER_INTERIOR[:-1], 1.))
    result = check_shader("water", shader_water, facet_water, cases)
    assert result[0, 0] > 0. and result[1, 0] == 0. and result[1, 1] > 0.
    np.testing.assert_array_equal(result[3], 0.)
    np.testing.assert_allclose(result[0], WATER_INTERIOR[-1] * result[4], rtol=1e-12, atol=0.)


# 检查水面分支内的导数及引擎近似斜率。
@pytest.mark.parametrize("values,conductance_step", [(WATER_INTERIOR, 1e-3), (WATER_HUMID, 1e-3),
                                                     (WATER_CONDUCTANCE_FLOOR, 1e-8)],
                         ids=["evaporation", "humid", "conductance-floor"])
def test_facet_open_water_gradients_within_branches(values, conductance_step):
    derivative = check_derivatives("water", shader_water, facet_water, values,
                                   [1e-3, 1e-4, 1e-2, 1e-3, conductance_step, 1e-3, 1e-4])
    exact_temperature = derivative[0, 0]
    engine_slope = float(facet_water(jnp.asarray(values))[1])
    if values == WATER_HUMID:
        np.testing.assert_array_equal(derivative[0], 0.)
        assert engine_slope > 0.
    elif values == WATER_CONDUCTANCE_FLOOR:
        np.testing.assert_array_equal(derivative[:, 4], 0.)
    else:
        assert derivative[0, 4] > 0. > derivative[0, 5]
        assert 0. < engine_slope - exact_temperature < 1e-3
    print(f"water temperature derivative/engine slope [W m-2 K-1]: {exact_temperature}, {engine_slope}")
