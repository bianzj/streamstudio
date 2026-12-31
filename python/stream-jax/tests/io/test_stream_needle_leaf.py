"""Exercise the native needleleaf model switch through the JAX project adapter."""

from datetime import datetime
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from streamjax.forcing.spectral_bins import bin_spectrum
from streamjax.io import stream_project
from streamjax.io.stream_project import PreparedStreamForcing, PreparedStreamProject, prepare_stream_project, render_stream_project
from streamjax.io.stream_raster import StreamGrid
from streamjax.optics.liberty import liberty_default_parameters, liberty_resampled, make_liberty_tables
from streamjax.optics.material import resolve_material
from streamjax.solve.stream_forward import StreamLight
from streamjax.solve.stream_node_balance import StreamForcing
from streamjax.solve.time_march import SpinupSchedule


jax.config.update("jax_enable_x64", True)

NATIVE = Path(__file__).resolve().parents[4] / "models" / "engine"
CLASSES = NATIVE / "resources/stream/classes.json"
IGBP = (1, 3, 4, 5)
ANGLES = (35.0, 135.0)


# 检查 LIBERTY 光谱在 1 nm 网格与能量谱窗上的转换。
def test_liberty_material_uses_stream_1nm_grid_and_energy_bins():
    tables = make_liberty_tables()
    params = jnp.asarray((40, .045, 1.6, .0006, 2, 200, 100, 40, 1), dtype=jnp.float32).astype(jnp.float64)
    np.testing.assert_array_equal(liberty_default_parameters(), params)
    target = jnp.arange(400, 2401)
    expected = liberty_resampled(params, tables, target)
    resolve = jax.jit(lambda p: resolve_material(p, None, None, width=50, ground_kind="flat", liberty_tables=tables))
    actual = resolve(params)
    for got, want in zip(actual[:2], expected, strict=True):
        np.testing.assert_allclose(got, bin_spectrum(want, width=50), atol=1e-12, rtol=0)


# 准备工程目录和按地类组织的样本数据。
@pytest.fixture(scope="module")
def project_assets(tmp_path_factory):
    folder = tmp_path_factory.mktemp("stream-needle-leaf")
    data = folder / "optics"
    data.mkdir()
    for directory, name in (("shared/optics", "optipar_new.csv"), ("resources/shared", "Esun_.dat"),
                            ("resources/shared", "Esky_.dat")):
        (data / name).write_bytes((NATIVE / directory / name).read_bytes())
    return folder, data


# 构造包含针叶模型选项的像元场景。
def _scene(mode, leaf_model=...):
    surface = {"type": {"file": "igbp.tif"}, "lai": {"value": 3}, "soilMoisture": {"value": .25},
               "latitude": {"value": 40}, "longitude": {"value": 116}}
    if leaf_model is not ...:
        surface["needleLeafModel"] = leaf_model
    return {"kind": "stream-image-config", "schemaVersion": 2, "overpass": "2019-08-15T02:30:00Z",
            "surface": surface, "thermal": {"enabled": False}, "optical": {"enabled": True, "bands": [
                {"name": "green", "center": 550, "fwhm": 10}, {"name": "nir", "center": 850, "fwhm": 10},
                {"name": "swir", "center": 1660, "fwhm": 10},
            ]}, "temperature": {"mode": mode, "soilMoisture": {"source": "user"}}}


# 为不同模式提供可复用的工程构造函数。
@pytest.fixture
def prepared_project(project_assets, monkeypatch):
    folder, data = project_assets
    grid = StreamGrid(1, len(IGBP), None, None, 0, 1, 0, len(IGBP))

    # 用配置常数填满测试网格，隔离外部栅格读取。
    def read_test_field(field, grid, base, label, *, default=None):
        if label == "IGBP class":
            return np.asarray([IGBP], dtype=float)
        return np.full(grid.shape, (field or {}).get("value", default), dtype=float)

    monkeypatch.setattr(stream_project, "read_field", read_test_field)

    # 绑定场景、过境时刻及参考网格。
    def prepare(mode, leaf_model=...):
        scene = _scene(mode, leaf_model)
        return PreparedStreamProject(folder / "project.json", scene, datetime.fromisoformat(scene["overpass"]), grid,
                                     data, CLASSES, folder)

    return prepare


# 比较模型切换前后的产品并返回差值。
def _compare_products(prospect, liberty, product, min_difference):
    baseline, needle = (item.products[product].values[0] for item in (prospect, liberty))
    assert np.isfinite(baseline).all() and np.isfinite(needle).all()
    difference = np.max(np.abs(needle - baseline), axis=-1)
    np.testing.assert_array_equal(difference[2:], 0.0)
    assert np.all(difference[:2] > min_difference), f"{product}: per IGBP {IGBP}, Δ={difference}"
    return difference


# 确认 PixelRT 只改变 IGBP 1、3 类的针叶光学量。
def test_pixelrt_switch_changes_only_igbp_1_and_3(prepared_project):
    default = render_stream_project(prepared_project("rt"), solar_angles=ANGLES)
    prospect = render_stream_project(prepared_project("rt", "Prospect"), solar_angles=ANGLES)
    liberty = render_stream_project(prepared_project("rt", "Liberty"), solar_angles=ANGLES)
    _compare_products(prospect, liberty, "optical_reflectance", .01)
    np.testing.assert_array_equal(default.products["optical_reflectance"].values,
                                  prospect.products["optical_reflectance"].values)


# 不识别的针叶模型应报告配置错误。
@pytest.mark.parametrize("invalid", ("liberty", None, False))
def test_rejects_invalid_needle_leaf_model(prepared_project, invalid):
    with pytest.raises(ValueError, match="needleLeafModel"):
        render_stream_project(prepared_project("rt", invalid), solar_angles=ANGLES)


# 检查 PixelEB 中受模型切换影响的地类和温度。
def test_pixeleb_switch_changes_only_needleleaf_reflectance_and_temperature(prepared_project):
    prospect = prepared_project("eb", "Prospect")
    liberty = prepared_project("eb", "Liberty")
    timestamp = prospect.overpass.timestamp()
    hour = int(timestamp // 3600)
    schedule = SpinupSchedule((timestamp,), (3600.0,), (hour, hour + 1), (hour,), 0)
    sun, sky = (np.loadtxt(prospect.data_dir / name, dtype=float)[:2001] for name in ("Esun_.dat", "Esky_.dat"))
    forcing = PreparedStreamForcing(schedule, StreamForcing(297.0, 15.0, 1000.0, 3.0, 360.0, ANGLES[0], True, 0.0),
                                    StreamLight(650.0, .2, sun, sky))
    baseline, needle = (render_stream_project(project, solar_angles=ANGLES, prepared_forcing=forcing)
                        for project in (prospect, liberty))
    _compare_products(baseline, needle, "optical_reflectance", .01)
    _compare_products(baseline, needle, "components", .05)


# 通过真实 GeoTIFF 输入验证针叶选项传递。
def test_pixelrt_opens_needleleaf_option_with_reference_geotiff(project_assets):
    rasterio = pytest.importorskip("rasterio")
    folder, data = project_assets
    with rasterio.open(folder / "igbp.tif", "w", driver="GTiff", count=1, height=1, width=len(IGBP), dtype="uint8",
                       crs="EPSG:4326", transform=rasterio.transform.from_origin(116, 40, .01, .01)) as dst:
        dst.write(np.asarray([IGBP], dtype=np.uint8), 1)
    rendered = []
    for model in ("Prospect", "Liberty"):
        path = folder / f"rt-{model}.json"
        path.write_text(json.dumps(_scene("rt", model)), encoding="utf-8")
        project = prepare_stream_project(path, data_dir=data, classes_path=CLASSES)
        rendered.append(render_stream_project(project, solar_angles=ANGLES))
    _compare_products(*rendered, "optical_reflectance", .01)
