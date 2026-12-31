"""Open a v2 PixelRT configuration and compare written GeoTIFFs to the native engine."""
import json
from pathlib import Path

import numpy as np
import pytest
from jax.experimental import enable_x64

from streamjax.io.stream_project import run_stream_project

REFERENCE = Path(__file__).with_name("pixel_rt_reference")
ENGINE = Path(__file__).resolve().parents[4] / "models/engine"

# 准备像元工程、输入栅格和地理变换。
@pytest.fixture
def pixel_project(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    transform = rasterio.transform.from_origin(115.8,40.04,.01,.01)
    for name, values, scale in (("type", [[12,12,4],[12,18,12]], 1), ("lai", [[20,25,31],[20,16,-999]], .1)):
        with rasterio.open(tmp_path/(name+".tif"), "w", driver="GTiff", width=3, height=2, count=1, dtype="int16",
                           nodata=-999, crs="EPSG:4326", transform=transform) as dst:
            dst.write(np.asarray(values, np.int16), 1)
            dst.scales = (scale,)
    data = tmp_path/"data"
    data.mkdir()
    for path in (ENGINE/"shared/optics/optipar_new.csv", ENGINE/"resources/stream/classes.json",
                 ENGINE/"resources/shared/Esun_.dat", ENGINE/"resources/shared/Esky_.dat"):
        (data/path.name).write_bytes(path.read_bytes())
    project = tmp_path/"config.json"
    project.write_bytes((REFERENCE/"config.json").read_bytes())
    return rasterio, transform, project, data


# 核对原生配置裁剪窗口和各波段产品。
@pytest.mark.parametrize(("crop", "formal"), [(False, False), (True, True)])
def test_native_config_window_and_products(tmp_path, crop, formal, pixel_project):
    rasterio, transform, project, data = pixel_project
    if formal:
        scene = json.loads(project.read_text())
        del scene["kind"], scene["schemaVersion"], scene["temperature"]["mode"]
        scene["dataDir"] = "data"
        (tmp_path/"seproject.json").write_text(json.dumps({"format": "stream-engine-project", "schemaVersion": 1,
                                                           "mode": "pixelrt", "modes": {"pixelrt": scene}}))
        project = tmp_path
    with enable_x64():
        outputs = run_stream_project(project, data_dir=None if formal else data, batch_size=2, crop=crop)
    if formal:
        assert outputs["solar_geometry"].parent == tmp_path/"output/pixelrt"
    expected = json.loads((REFERENCE/"native.json").read_text())
    for name, bands in expected.items():
        values = np.asarray(bands, dtype=float)
        with rasterio.open(outputs[name]) as src:
            assert src.crs.to_epsg() == 4326 and np.isnan(src.nodata)
            assert src.transform == (transform*rasterio.Affine.translation(1,0) if crop else transform)
            assert src.dtypes == ("float32",)*src.count
            assert all(src.descriptions) and all(src.units)
            np.testing.assert_allclose(src.read(), values[:,:,1:] if crop else values,
                                       atol=1e-7 if name == "optical_reflectance" else 4e-5, rtol=0)


# 确认栅格同化结果写入对应图像。
@pytest.mark.parametrize(("kind","values"), [("components", [310.,302.,299.,297.]), ("brightness",[306.]), ("lst",[307.])])
def test_raster_assimilation_updates_imagery(tmp_path, pixel_project, kind, values):
    rasterio, transform, project, data = pixel_project
    with rasterio.open(tmp_path/"observation.tif", "w", driver="GTiff", width=3, height=2, count=len(values),
                       dtype="float32", crs="EPSG:4326", transform=transform) as dst:
        dst.write(np.broadcast_to(np.asarray(values, np.float32)[:,None,None], (len(values),2,3)))
    config = json.loads(project.read_text())
    config["assimilation"] = {"observation":kind,"data":"observation.tif"}
    project.write_text(json.dumps(config))
    with enable_x64():
        outputs = run_stream_project(project, data_dir=data, batch_size=2)
    expected = json.loads((REFERENCE/(kind+"_analysis.json")).read_text())
    for name, bands in expected.items():
        with rasterio.open(outputs[name]) as src:
            actual = src.read()
        native = np.asarray(bands,dtype=float)
        if name == "analysis_qa":
            assert actual.shape[0] == 12
            actual = actual[:native.shape[0]]  # Frozen native snapshot predates the three adoption diagnostics.
        np.testing.assert_allclose(actual, native, rtol=2e-6, atol=6e-5, err_msg=name)
# 检查联合分析对叶面积指数及成像产品的更新。
def test_joint_assimilation_changes_lai_and_image(tmp_path, pixel_project):
    rasterio, transform, project, data = pixel_project
    # 生成联合观测所需的临时栅格。
    def raster(name, values):
        filename = name+".tif"
        with rasterio.open(tmp_path/filename, "w", driver="GTiff", width=3, height=2, count=len(values),
                           dtype="float32", crs="EPSG:4326", transform=transform) as dst:
            for i, v in enumerate(values,1):
                dst.write(np.broadcast_to(np.asarray(v, np.float32), (2,3)), i)
        return filename
    config = json.loads(project.read_text())
    config["assimilation"] = {"observation":"brightness","data":raster("primary",[305.]),
                              "covariance":raster("covariance",[.75**2]),"optical":raster("optical",[.035,.325]),
                              "views":[{"data":raster("side",[302.]),"vza":{"value":63.},"vaa":{"value":110.},
                                        "qa":raster("qa",[[[0,0,256],[0,0,0]]])}]}
    project.write_text(json.dumps(config))
    with enable_x64():
        outputs = run_stream_project(project, data_dir=data, batch_size=2)
    for name, bands in json.loads((REFERENCE/"joint_analysis.json").read_text()).items():
        with rasterio.open(outputs[name]) as ds:
            actual = ds.read()
        if name == "analysis_qa":
            actual = actual[:len(bands)]
        np.testing.assert_allclose(actual, np.asarray(bands,float), atol=8e-5,rtol=3e-6,err_msg=name)


# 无能量背景的 PixelRT 工程不得进入联合同化。
def test_joint_assimilation_rejects_pixelrt_config(pixel_project):
    _, _, project, data = pixel_project
    config = json.loads(project.read_text())
    config["assimilation"] = {"joint": True, "observation": "components", "data": "observation.tif", "optical": "optical.tif"}
    project.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="joint assimilation requires a PixelEB background"):
        run_stream_project(project, data_dir=data)


# 观测被拒时所有产品均应保留背景值。
def test_rejected_observations_keep_full_background(tmp_path, pixel_project):
    rasterio, transform, project, data = pixel_project
    fields = {"primary":np.full((2,3),305.,np.float32), "reject":np.array([[0,1,2],[0,0,0]],np.float32)}
    for name, values in fields.items():
        with rasterio.open(tmp_path/(name+".tif"), "w", driver="GTiff",width=3,height=2,count=1,dtype="float32",
                           crs="EPSG:4326",transform=transform) as dst:
            dst.write(values,1)
    config = json.loads(project.read_text())
    config["assimilation"] = {"observation":"brightness", "data":"primary.tif", "qa":"reject.tif"}
    project.write_text(json.dumps(config))
    with enable_x64():
        outputs = run_stream_project(project, data_dir=data, batch_size=2)
    for name, bands in json.loads((REFERENCE/"rejected_analysis.json").read_text()).items():
        with rasterio.open(outputs[name]) as ds:
            actual = ds.read()[:len(bands)] if name == "analysis_qa" else ds.read()
            np.testing.assert_allclose(actual, np.asarray(bands,float), rtol=0,atol=0,err_msg=name)


# 核对拒绝分析时的热图像回退，并与接受结果区分。
def test_rejected_analysis_uses_background_for_thermal_image(tmp_path, pixel_project):
    rasterio, transform, project, data = pixel_project
    with rasterio.open(tmp_path/"observations.tif", "w", driver="GTiff", width=3, height=2, count=4,
                       dtype="float32", crs="EPSG:4326", transform=transform) as dst:
        dst.write(np.full((4, 2, 3), 399., dtype=np.float32))
    config = json.loads(project.read_text())
    with enable_x64():
        direct = run_stream_project(project, data_dir=data, output_dir=tmp_path/"direct", batch_size=2)

    config["assimilation"] = {"observation": "components", "data": "observations.tif"}
    project.write_text(json.dumps(config))
    with enable_x64():
        rejected = run_stream_project(project, data_dir=data, output_dir=tmp_path/"rejected", batch_size=2)
    with rasterio.open(rejected["analysis_qa"]) as ds:
        assert ds.count == 12
        flags, omb, oma, rms_oma, dfs, count, _, jb, ja, rms_omb, identified, adopted = ds.read()[:, 0, 1]
    assert int(flags) & 4 and adopted == 0 and 0 < ja < jb
    assert count == 4 and identified == 4 and 0 < dfs <= identified
    assert 0 < oma <= rms_oma < rms_omb and 0 < omb <= rms_omb
    with rasterio.open(rejected["analysis_components"]) as analysis, rasterio.open(rejected["background_components"]) as background:
        np.testing.assert_allclose(analysis.read(), background.read(), rtol=0, atol=0)
    with rasterio.open(rejected["tir_brightness_temperature"]) as actual, rasterio.open(direct["tir_brightness_temperature"]) as expected:
        np.testing.assert_allclose(actual.read(), expected.read(), rtol=0, atol=0)

    config["assimilation"]["adoptRejectBits"] = 0
    project.write_text(json.dumps(config))
    with enable_x64():
        accepted = run_stream_project(project, data_dir=data, output_dir=tmp_path/"accepted", batch_size=2)
    with rasterio.open(accepted["analysis_qa"]) as ds:
        assert ds.read(12)[0, 1] == 1
    with rasterio.open(accepted["analysis_components"]) as ds:
        assert np.all(ds.read()[:, 0, 1] > 385.)


# 对照原生不同反演目标的窗口产品。
@pytest.mark.parametrize("target", ("lsct","lst"))
def test_native_window_inversion_products(tmp_path, pixel_project, target):
    rasterio, transform, project, data = pixel_project
    inputs = json.loads((REFERENCE/"window_input.json").read_text())
    for name in ("class","area","cloud","primary","secondary"):
        with rasterio.open(tmp_path/(name+".tif"), "w", driver="GTiff", width=4, height=3, count=1,
                           dtype="float32", crs="EPSG:4326", transform=transform, nodata=-999) as dst:
            dst.write(np.asarray(inputs[name],np.float32), 1)
    config = json.loads(project.read_text())
    config.update(region=dict(startRow=0,endRow=3,startColumn=1,endColumn=4), optical={"enabled":False},
                  inversion=dict(inputs["inversion"], target=target))
    config["surface"].update(type={"file":"class.tif"},lai={"file":"area.tif"})
    formal = tmp_path/"seproject.json"
    formal.write_text(json.dumps({"format":"stream-engine-project","schemaVersion":1,"mode":"pixelrt",
                                  "modes":{"pixelrt":config}}))
    with enable_x64():
        outputs = run_stream_project(formal, data_dir=data, batch_size=3)
    for name, bands in json.loads((REFERENCE/(target+"_window.json")).read_text()).items():
        with rasterio.open(outputs[name]) as ds:
            actual = ds.read()
        np.testing.assert_allclose(actual, np.asarray(bands,float), atol=6e-5,rtol=3e-6,err_msg=name)
