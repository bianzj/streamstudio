"""Joint STREAM pixel terrain, Hapke and monochromatic thermal products."""

from functools import partial
import os
from pathlib import Path
import shlex
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import enable_x64

from streamjax.obs.terrain_view import terrain_view
from streamjax.obs.thermal import thermal
from streamjax.optics.hapke import build_hapke_table, hapke_at


NATIVE = Path(__file__).resolve().parents[4] / "models/engine/shared/imaging"
WAVELENGTHS_NM = (8400., 10750., 12200.)
# Sun zenith/azimuth, view zenith/azimuth, slope, aspect, coverage, ridge end.
TERRAIN = (47.25, 126.25, 64.37, 226.25, 42.25, 31.25, .625, .1875)
FRONT = (*TERRAIN[:3], 48.5, *TERRAIN[4:])
ZERO_AREA_SHADOW = (79.25, 30.25, *TERRAIN[2:6], 0., TERRAIN[7])
# Four component temperatures (K), LAI and volumetric soil moisture.
STATE = (323.4, 289.6, 307.7, 294.4, 2.3, .29)
# Hapke K, dry and wet emissivities, leaf emissivity, hotspot and sky longwave.
MATERIAL = (1.3, .862, .929, .981, .17, 337.4)
DEFAULT_WET = (*MATERIAL[:2], -1., *MATERIAL[3:5], 0.)
LOW_EMISSIVITY = (2.4, 1e-5, -1., *MATERIAL[3:])


# 在热观测对照期间启用双精度。
@pytest.fixture(autouse=True)
def double_precision():
    with enable_x64():
        yield


# 构造地形与 Hapke 联合计算的原生参照。
@pytest.fixture(scope="module")
def native(tmp_path_factory):
    work = tmp_path_factory.mktemp("native-pixel-thermal")
    binary = work / "thermal_reference"
    cflags = shlex.split(subprocess.check_output(["gdal-config", "--cflags"], text=True))
    subprocess.run([
        os.environ.get("CXX", "c++"), "-std=c++20", "-O2", "-ffunction-sections", "-fdata-sections", *cflags,
        "-I", str(NATIVE), str(Path(__file__).with_name("pixel_thermal_reference.cpp")),
        *(str(NATIVE / file) for file in ("thermal_view.cpp", "physics/canopy.cpp", "physics/radiosity.cpp")),
        "-Wl,--gc-sections", "-o", str(binary),
    ], check=True)

    # 按有效性决定是否恢复多波长热产品矩阵。
    def reference(mode, normalize, geometry, optics, state):
        fields = (mode, int(normalize), *geometry, *optics, *state, len(WAVELENGTHS_NM), *WAVELENGTHS_NM)
        result = subprocess.run([str(binary)], input=" ".join(map(str, fields)), text=True, capture_output=True, check=True)
        values = np.fromstring(result.stdout, sep=" ")
        valid = bool(values[0])
        return valid, values[1:].reshape(2, len(WAVELENGTHS_NM), 8) if valid else None

    return reference


# 把角度与覆盖率映射为当地视角。
def _views(mode, geometry):
    sz, sa, vz, va, slope, aspect, coverage, end = geometry
    return terrain_view(sz, sa, vz, va, mode=mode, slope=slope, aspect=aspect,
                        coverage=coverage, end_fraction=end)


# 结合四分量温度、地形和叶土光学评价热观测。
@partial(jax.jit, static_argnums=(0, 1))
def _observe(mode, normalize, geometry, optics, state):
    roughness, dry, wet, leaf, hotspot, sky = optics
    table = build_hapke_table(dry, roughness=roughness, wet_emissivity=wet)
    return thermal(state[:4], state[4], None, None, None, leaf, None, WAVELENGTHS_NM,
                   soil_reference_emissivity=jnp.clip(dry, .01, 1.) if normalize else None,
                   hotspot=hotspot, sky_longwave=sky, views=_views(mode, geometry),
                   hapke_table=table, soil_moisture=state[5])


# 比较复合地形热产品和原生地表温度。
@pytest.mark.parametrize(("mode", "normalize", "geometry", "optics", "state", "valid"), [
    pytest.param("flat", True, TERRAIN, MATERIAL, STATE, True, id="flat"),
    pytest.param("single", True, FRONT, MATERIAL, STATE, True, id="single"),
    pytest.param("facet", False, FRONT, DEFAULT_WET, (*STATE[:5], .03), True, id="facet"),
    pytest.param("hill", True, TERRAIN, MATERIAL, STATE, True, id="hill"),
    pytest.param("ridge", False, TERRAIN, MATERIAL, STATE, True, id="ridge"),
    pytest.param("ridge", True, (*TERRAIN[:6], 1., 0.), DEFAULT_WET, STATE, True, id="ridge-zero-areas"),
    pytest.param("hill", True, FRONT, LOW_EMISSIVITY, (*STATE[:4], 0., .03), True, id="composite-emissivity-floor"),
    pytest.param("hill", True, (170., *TERRAIN[1:]), MATERIAL,
                 (np.nan, 291., np.nan, 294., 2.3, np.nan), True, id="night-dry-and-missing-sun-components"),
    pytest.param("facet", True, TERRAIN, MATERIAL, STATE, False, id="hidden-facet"),
    pytest.param("ridge", False, ZERO_AREA_SHADOW, MATERIAL,
                 (319., np.nan, np.nan, np.nan, 0., .29), False, id="missing-component-in-visited-zero-area"),
])
def test_joint_pixel_thermal_products_match_native(native, mode, normalize, geometry, optics, state, valid,
                                                  record_property):
    native_valid, comparison = native(mode, normalize, geometry, optics, state)
    actual = _observe(mode, normalize, jnp.asarray(geometry), jnp.asarray(optics), jnp.asarray(state))
    assert bool(actual.valid) == native_valid == valid
    products = np.stack(actual[:2])
    if not valid:
        assert np.isnan(products).all()
        return
    np.testing.assert_allclose(products, comparison[..., 0], rtol=0., atol=2e-8)
    np.testing.assert_allclose(comparison[..., 1], comparison[..., 0], rtol=0., atol=2e-11)
    record_property("max_abs_native_bt_error_k", np.max(np.abs(products[0] - comparison[0, :, 0])))
    record_property("max_abs_native_lst_error_k", np.max(np.abs(products[1] - comparison[1, :, 0])))


# 用原生扰动核对几何、光学及天空输入灵敏度。
@pytest.mark.parametrize(("mode", "normalize", "point"), [
    ("facet", False, FRONT), ("hill", True, TERRAIN), ("ridge", False, TERRAIN),
])
def test_joint_pixel_thermal_jacobians_match_native(native, mode, normalize, point, record_property):
    geometry, optics, state = tuple(np.asarray(values) for values in (point, MATERIAL, STATE))

    # 将前两类热观测产品堆叠为求导向量。
    def products(g, o, s):
        return jnp.stack(_observe(mode, normalize, g, o, s)[:2])

    # 沿各参数方向计算差分并拼为雅可比。
    def finite_difference(parameter_index, steps):
        inputs = [geometry, optics, state]
        base = inputs[parameter_index]
        difference = []
        for delta, h in zip(np.diag(steps), steps, strict=True):
            inputs[parameter_index] = base + delta
            above_valid, above = native(mode, normalize, *inputs)
            inputs[parameter_index] = base - delta
            below_valid, below = native(mode, normalize, *inputs)
            assert above_valid and below_valid
            difference.append((above[..., 0] - below[..., 0]) / (2 * h))
        return np.stack(difference, axis=-1)

    _, reference = native(mode, normalize, geometry, optics, state)
    jac_geometry, jac_optics, jac_state = jax.jacfwd(products, argnums=(0, 1, 2))(geometry, optics, state)
    np.testing.assert_allclose(jac_state, reference[..., 2:], rtol=2e-7, atol=2e-8)
    # Binary-angle steps are representable in the native float terrain rasters.
    # The controls are sampled away from visibility, clamp and table knots.
    geometry_fd = finite_difference(0, [2**-14] * 8)
    optics_fd = finite_difference(1, [1e-5, 1e-6, 1e-6, 1e-6, 1e-6, 1e-3])
    state_fd = finite_difference(2, [1e-3] * 4 + [1e-5, 1e-6])
    np.testing.assert_allclose(jac_geometry, geometry_fd, rtol=2e-5, atol=2e-7)
    np.testing.assert_allclose(jac_optics, optics_fd, rtol=2e-5, atol=2e-7)
    np.testing.assert_allclose(jac_state, state_fd, rtol=2e-5, atol=2e-7)
    record_property("max_abs_native_ad_state_jacobian_error", np.max(np.abs(jac_state - reference[..., 2:])))
    record_property("max_abs_native_fd_state_jacobian_error", np.max(np.abs(jac_state - state_fd)))
    record_property("max_abs_native_fd_geometry_jacobian_error", np.max(np.abs(jac_geometry - geometry_fd)))
    record_property("max_abs_native_fd_optics_sky_jacobian_error", np.max(np.abs(jac_optics - optics_fd)))


# 验证复合地形采用局地角度而非单一水平角度。
@pytest.mark.parametrize("mode", ["hill", "ridge"])
def test_composite_hapke_varies_at_the_local_angles(mode, native, record_property):
    views = _views(mode, TERRAIN)
    active = views.visible & (views.projection > 0.)
    local = np.asarray(views.view_zenith_deg)[active]
    assert np.ptp(local) > 10.
    sparse_canopy = (*STATE[:4], .7, STATE[5])
    _, comparison = native(mode, True, TERRAIN, MATERIAL, sparse_canopy)
    actual = _observe(mode, True, jnp.asarray(TERRAIN), jnp.asarray(MATERIAL), jnp.asarray(sparse_canopy))
    np.testing.assert_allclose(np.stack(actual[:2]), comparison[..., 0], rtol=0., atol=2e-8)
    roughness, dry, wet, leaf, hotspot, sky = MATERIAL
    table = build_hapke_table(dry, roughness=roughness, wet_emissivity=wet)
    at_horizontal_angle = hapke_at(table, TERRAIN[2], sparse_canopy[5])
    counterexample = thermal(sparse_canopy[:4], sparse_canopy[4], None, None, None, leaf,
                             at_horizontal_angle, WAVELENGTHS_NM,
                             soil_reference_emissivity=dry, hotspot=hotspot, sky_longwave=sky, views=views, hapke=True)
    delta = np.max(np.abs(np.stack(counterexample[:2]) - comparison[..., 0]))
    assert delta > 0.01  # replacing local Hapke with one scalar changes the products
    record_property("visible_positive_area_subviews", len(local))
    record_property("max_horizontal_angle_only_difference_k", delta)
