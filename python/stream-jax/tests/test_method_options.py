"""2026-12-09 方法选项（决定 #1–#14）：键名、旧键别名、未实现取值的回退与恢复的方法（StreamJAX 部分）。"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from streamjax.core import method_options as mo
from streamjax.core.settings import default_settings, load
from streamjax.forcing.sky_longwave import sky_longwave, sky_longwave_for_view
from streamjax.io.stream_project import _fill_longwave
from streamjax.physics import unified_exchange as ue


# 核对推荐方法与默认常数。
def test_defaults_are_the_recommended_values():
    s = default_settings("st")
    expected = {"stabilityCorrection": True, "heatRoughnessMethod": "formula", "urbanRoughnessMethod": "macdonald",
                "longwaveFallback": "prata", "skyAngularModel": "isotropic", "canopyResistanceNetwork": "ground",
                "soilBottomBoundary": "zeroFlux", "soilResistanceMethod": "sellers", "soilThermalMethod": "johansen",
                "soilHeatMethod": "surface", "photosynthesisModel": "collatz", "diffuseSplit": "erbs",
                "soilEmissivityModel": "hapke"}
    for key, value in expected.items():
        assert s[f"method.{key}"] == value, key
        if key != "stabilityCorrection":
            assert ue.option_recommended(key) == value
    assert s["param.unified.indoor_convection"] == 7.69
    assert s["param.unified.kb_constant_default"] == pytest.approx(np.log(10.0), abs=1e-15)


# 检验像元能量选项新键及历史别名解析。
def test_stream_energy_new_keys_and_old_aliases():
    s = default_settings("st")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = mo.stream_project_methods({"stabilityCorrection": False, "longwaveFallback": "brutsaert",
                                         "skyAngularModel": "angular", "soilHeatMethod": "depth",
                                         "soilBottomBoundary": "fixedTemperature", "canopyResistanceNetwork": "scope",
                                         "diffuseSplit": "fixed"}, s)
    assert out["method.stabilityCorrection"] is False
    assert (out["method.longwaveFallback"], out["method.skyAngularModel"], out["method.soilHeatMethod"],
            out["method.soilBottomBoundary"], out["method.canopyResistanceNetwork"], out["method.diffuseSplit"]) == (
        "brutsaert", "angular", "depth", "fixedTemperature", "scope", "fixed")
    # 旧值：diffuseFraction −1 → erbs，0–1 → fixed；缺字段 → erbs
    assert mo.stream_diffuse_split({"diffuseFraction": -1}) == "erbs"
    assert mo.stream_diffuse_split({"diffuseFraction": 0.3}) == "fixed"
    assert mo.stream_diffuse_split({}) == "erbs"
    # st 没有 md12；无效取值 → 推荐值并警告（不抛异常）
    with pytest.warns(UserWarning):
        assert mo.stream_project_methods({"photosynthesisModel": "md12"}, s)["method.photosynthesisModel"] == "collatz"
        assert mo.stream_project_methods({"photosynthesisModel": "cb6f"}, s)["method.photosynthesisModel"] == "collatz"
    with pytest.warns(UserWarning):
        assert mo.method("soilHeatMethod", "bogus") == "surface"
    # 旧取值名作别名
    assert mo.method("soilThermalMethod", None, "moisture") == "johansen"
    assert mo.method("soilResistanceMethod", "constant") == "constant"


# 常量热粗糙度超限时应警告并裁剪。
def test_heat_roughness_constant_value_and_limit():
    assert mo.heat_roughness(None, None) == ("formula", 0.0)
    assert mo.heat_roughness(None, 3.0) == ("constant", 3.0)                     # 只写正数 kB → constant
    name, kb = mo.heat_roughness("constant", None)
    assert name == "constant" and kb == pytest.approx(2.302585092994046, abs=1e-15)
    assert mo.heat_roughness("constant", None, class_constant=5.0)[1] == 5.0
    with pytest.warns(UserWarning):
        assert mo.heat_roughness("constant", 40.0)[1] == 25.0


# 检查三维工程方法键与旧名称的映射。
def test_histream_project_keys_and_aliases():
    s = default_settings("fe")
    old = {"control": {"soilTemperatureMethod": 2, "vegetationTemperatureMethod": 1},
           "light": {"diffuseFractionMode": "fixed"}, "scene": {"background": {"heterogeneityEnabled": False}}}
    out = mo.histream_project_methods(old, s, engine="VoxelEB")
    assert (out["method.soilHeatMethod"], out["method.photosynthesisModel"], out["method.diffuseSplit"],
            out["method.soilEmissivityModel"]) == ("depth", "md12", "fixed", "constant")
    new = {"control": {"soilHeatMethod": "surface", "soilTemperatureMethod": 2, "heatRoughnessMethod": "constant",
                       "heatRoughnessKb": 4.0, "urbanRoughnessMethod": "ruleOfThumb", "skyAngularModel": "angular"}}
    out = mo.histream_project_methods(new, s, engine="VoxelEB")
    assert out["method.soilHeatMethod"] == "surface"                              # 新键优先
    assert out["param.aero.heat_roughness_kb"] == 4.0 and out["method.urbanRoughnessMethod"] == "ruleOfThumb"
    assert out["method.skyAngularModel"] == "angular"
    with pytest.warns(UserWarning):                                               # FacetEB 没有天空像元
        assert mo.histream_project_methods(new, s, engine="FacetEB")["method.skyAngularModel"] == "isotropic"
    defaults = mo.histream_project_methods({}, s, engine="FacetEB")
    assert defaults["method.soilHeatMethod"] == "surface" and defaults["method.diffuseSplit"] == "erbs"
    assert defaults["method.soilEmissivityModel"] == "hapke" and defaults["param.aero.heat_roughness_kb"] == 0.0


# 验证旧 TOML 键仍能选择规范方法。
def test_old_toml_keys_are_aliases():
    s = load("fe", overrides={"method": {"stability_correction": False, "vegetation_temperature_method": 1}})
    assert s["method.stabilityCorrection"] is False and s["method.photosynthesisModel"] == "md12"
    st = load("st", overrides={"method": {"soil_thermal": "moisture", "soil_heat": "depth"}})
    assert st["method.soilThermalMethod"] == "johansen" and st["method.soilHeatMethod"] == "depth"


# 比较缺测长波补算公式，并保留实测值。
def test_longwave_fallback_formulas():
    s = default_settings("st")
    t, e = 293.15, 12.0
    prata = float(sky_longwave(jnp.nan, t, vapor_pressure=e, variant="st", settings=s))
    brutsaert = float(sky_longwave(jnp.nan, t, vapor_pressure=e, method="brutsaert", variant="st", settings=s))
    swinbank = float(sky_longwave(jnp.nan, t, vapor_pressure=e, method="swinbank", variant="st", settings=s))
    sigma = s["const.stefan_boltzmann"]
    assert brutsaert == pytest.approx(1.24 * (e / t) ** (1 / 7) * sigma * t ** 4, rel=1e-6)   # float32 without x64
    assert swinbank == pytest.approx(5.31e-13 * t ** 6, rel=1e-6)
    assert prata == pytest.approx(float(ue.prata_longwave(e, t)), rel=1e-6)
    assert len({prata, brutsaert, swinbank}) == 3
    assert float(sky_longwave(350.0, t, vapor_pressure=e, method="brutsaert", variant="st", settings=s)) == 350.0


# 检查像元驱动长波补齐及完整数据的原样返回。
def test_stream_forcing_longwave_fill():
    s = default_settings("st")
    weather = (np.full((1, 2, 3), 293.15), np.full((1, 2, 3), 12.0), np.full((1, 2, 3), 1000.0),
               np.full((1, 2, 3), 2.0), np.array([[[330.0, np.nan, 0.0], [340.0, 341.0, 342.0]]]))
    with pytest.warns(UserWarning, match="longwaveFallback = prata"):
        np.testing.assert_allclose(_fill_longwave(weather, s)[4][0, 0, 1], float(ue.prata_longwave(12.0, 293.15)))
    with pytest.warns(UserWarning, match="longwaveFallback = brutsaert"):
        filled = _fill_longwave(weather, mo.with_methods(s, {"method.longwaveFallback": "brutsaert"}))
    expected = float(ue.brutsaert_longwave(12.0, 293.15))
    np.testing.assert_allclose(filled[4][0, 0], [330.0, expected, expected], rtol=1e-12)
    np.testing.assert_array_equal(filled[4][0, 1], [340.0, 341.0, 342.0])
    with pytest.raises(ValueError, match="longwaveFallback = none"):
        _fill_longwave(weather, mo.with_methods(s, {"method.longwaveFallback": "none"}))
    complete = weather[:4] + (np.full((1, 2, 3), 330.0),)
    assert _fill_longwave(complete, mo.with_methods(s, {"method.longwaveFallback": "none"})) is complete


# 核查天空角分布归一化和各向同性结果。
def test_reflected_sky_angular_is_normalized_and_isotropic_unchanged():
    s = default_settings("st")
    assert sky_longwave_for_view(340.0, 30.0, settings=s) == 340.0                # isotropic：原样
    longwave, air = 340.0, 293.0
    mu = np.linspace(0.0, 1.0, 20001)[1:]
    zenith = np.degrees(np.arccos(mu))
    flux = np.asarray(sky_longwave_for_view(jnp.asarray(np.full_like(mu, longwave)), jnp.asarray(zenith),
                                            model="angular", air_temperature=air, settings=s))
    # ∫ L cosθ dΩ = 2π ∫ (πL·/π) μ dμ = 2 ∫ πL μ dμ = L↓
    hemispherical = 2.0 * np.trapezoid(flux * mu, mu)
    assert hemispherical == pytest.approx(longwave, rel=2e-4)
    assert flux[-1] < longwave < flux[0]                                           # 天顶比地平线冷
    assert float(sky_longwave_for_view(-1.0, 30.0, model="angular", settings=s)) == -1.0


# 验证体元相机天空像素遵守所选角分布。
def test_voxel_camera_sky_pixels_follow_sky_angular_model():
    from streamjax.radiation.voxel_rt import VoxelIllumination, VoxelOptics, VoxelScene, voxel_rt

    with jax.experimental.enable_x64():
        scene = VoxelScene(jnp.zeros((1, 1, 1), dtype=jnp.int32), jnp.zeros(3), 1., 0., True, 280., 280.)
        optics = VoxelOptics(jnp.zeros((1, 1)), jnp.zeros((1, 1)))
        light = VoxelIllumination(jnp.array([0., 1., 0.]), 0., 0., 255.)
        angle = np.radians(80.0)
        rays = (jnp.array([[.5, 3., .5], [.5, 3., .5]]), jnp.array([[0., 1., 0.], [np.sin(angle), np.cos(angle), 0.]]))

        # 以指定天空模式渲染含天空的热波段。
        def render(model):
            return voxel_rt(scene, optics, light, jnp.array([10500.]), rays, collision_orders=0, max_steps=4,
                            include_sky=True, sky_angular_model=model).radiance[:, 0]

        iso, ang = np.asarray(render("isotropic")), np.asarray(render("angular"))
        assert iso[0] == pytest.approx(iso[1], rel=1e-12) and iso[0] > 0
        assert ang[0] < iso[0] < ang[1]
        lw = ue.sky_longwave(255.0)
        factors = [float(ue.sky_angular_radiance(lw, c, "angular") / (lw / np.pi)) for c in (1.0, np.cos(angle))]
        np.testing.assert_allclose(ang / iso, factors, rtol=1e-10)
