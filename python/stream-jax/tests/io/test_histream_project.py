"""Exercise HiStream geometry and RT through the current engine project format."""

import json
from pathlib import Path
import shutil

import jax
import numpy as np
import pytest

from streamjax.io.histream_rt import _camera, _project_config, prepare_project_geometry, render_histream_rt, write_rt_geotiff


# 构造带土壤背景的小型地面场景。
def ground_config():
    return {
        "scene": {"x": 2, "y": 2, "height": 2, "voxel": 1,
                  # 2026-12-09 方法选项（决定 #13）：缺省改为 hapke；平地朗伯参考值需显式 constant
                  "background": {"spectralName": "soil", "thermalName": "ground", "soilEmissivityModel": "constant"}},
        "light": {"zenith": 30, "azimuth": 135, "direct": 1., "skyTemperature": 250},
        "sensor": {"x": 2, "y": 2, "bands": "680 10500", "projection": "parallel", "vza": 0, "vaa": 0},
        "control": {"periodicTraversalCount": 0, "radiationSolver": "traditional", "samples": 4, "raytracingDepth": 1},
        "spectra": [{"name": "soil", "model": "custom", "reflectance": "0.28", "transmittance": "0",
                     "refTir": .09, "tauTir": 0}],
        "thermals": [{"name": "ground", "sunlitTemperature": 301., "shadedTemperature": 301.}],
        "atmosphere": {"enabled": False},
    }


# 核对原始场景格式别名选择同一模式。
@pytest.mark.parametrize("scene_format", ("stream-engine-project", "stream-engine-scene", "histream-project"))
def test_raw_scene_format_aliases_select_the_same_mode(scene_format):
    config = ground_config()
    mode, scene = _project_config({"format": scene_format, "mode": "eFacetRT", "configuration": config})
    assert (mode, scene) == ("eFacetRT", dict(config, soilMoistureUnit="m3/m3"))


# 只有未标单位的旧工程可迁移百分数，且导入不能改写原工程对象。
def test_legacy_soil_moisture_converts_once_without_mutation():
    config = {"materials": [{"params": {"SMC": 25, "Satwater": 45}}],
              "spectra": [{"params": {"SMC": 23}}, {"params": {"SMC": .4}}]}
    project = {"format": "stream-engine-project", "mode": "eFacetRT", "configuration": config}
    with pytest.warns(UserWarning, match="Legacy"):
        mode, scene = _project_config(project)
    assert scene["soilMoistureUnit"] == "m3/m3"
    assert scene["materials"][0]["params"] == {"SMC": .25, "Satwater": .45}
    assert [row["params"]["SMC"] for row in scene["spectra"]] == [.23, .4]
    assert config["materials"][0]["params"]["SMC"] == 25 and "soilMoistureUnit" not in config
    assert _project_config(dict(project, configuration=scene)) == (mode, scene)
    with pytest.raises(ValueError, match="SMC"):
        _project_config(dict(project, configuration=dict(config, soilMoistureUnit="m3/m3")))


# 核对统一工程的格式别名与传感器选项传递。
@pytest.mark.parametrize(("version", "key"), ((2, "scene"), (1, "histream")))
def test_unified_scene_format_aliases_select_the_same_mode(version, key):
    config = ground_config()
    mode, scene = _project_config({
        "format": "stream-studio-project", "schemaVersion": version,
        "shared": {"observation": {"vza": 12}}, "engines": {key: {"mode": "eFacetRT", **config}},
    })
    assert mode == "eFacetRT"
    assert scene["sensor"]["vza"] == 12


# 写入临时工程并返回入口路径。
@pytest.fixture
def project(tmp_path):
    config = ground_config()
    wide = {**config, "scene": {**config["scene"], "x": 3}}
    path = tmp_path / "seproject.json"
    path.write_text(json.dumps({"format": "stream-engine-project", "schemaVersion": 1, "mode": "facetrt",
                                "modes": {"facetrt": {"configuration": config}, "raytracing": {"configuration": wide}}}),
                    encoding="utf-8")
    return path


# 检查指定引擎模式对应的几何类型和空间范围。
def test_project_geometry_selects_the_requested_engine_mode(project):
    facet = prepare_project_geometry(project)
    tracing = prepare_project_geometry(project, mode="eRaytracing")
    assert facet.vertices.shape == (8, 3, 3)
    assert tracing.vertices.shape == (12, 3, 3)
    np.testing.assert_array_equal(facet.is_ground, True)
    assert facet.spectrum_names == ("soil",) * 8
    np.testing.assert_allclose(tracing.vertices.max(axis=(0, 1)), [3., -.01, 2.])


# 确认面元工程可同时渲染热与光学波段。
def test_current_facet_rt_project_renders_optical_and_thermal_bands(project):
    result = render_histream_rt(project, raster_size=8, directions_count=4)
    assert result.mode == "eFacetRT"
    np.testing.assert_array_equal(result.wavelength_nm, [680., 10500.])
    np.testing.assert_array_equal(result.image.mask, True)
    assert result.image.radiance.shape == (2, 2, 2)
    assert np.isfinite(result.image.radiance).all()


# 验证正交相机和 Sobol 采样使用同一地面网格。
@pytest.mark.parametrize("zenith", (0., 30.))
def test_parallel_camera_and_sobol_samples_share_native_ground_grid(zenith):
    rays, sampler = _camera({"projection": "parallel", "x": 3, "y": 2, "vza": zenith, "vaa": 18},
                            {"x": 8, "y": 12, "offsetX": -5, "offsetY": 7}, {}, 1, jitter=True)

    # 按射线参数求地面交点。
    def footprint(ray):
        distance = -ray.origins[..., 1] / ray.directions[..., 1]
        return ray.origins + distance[..., None] * ray.directions

    expected = np.array([[[1, 0, 9], [1, 0, 13], [1, 0, 17]],
                         [[-3, 0, 9], [-3, 0, 13], [-3, 0, 17]]])
    np.testing.assert_allclose(footprint(rays), expected, atol=3e-4)
    np.testing.assert_allclose(footprint(sampler(4, np.array([.5, .5]))), expected[1, 1], atol=3e-4)


# 通过正式工程入口核对平坦土壤的原生辐射产品。
@pytest.mark.parametrize(("native_mode", "projection", "product", "thermal"), [
    ("facetrt", "parallel", "radiance", 9.39933109),
    ("voxelrt", "parallel", "brightness_temperature", 297.36517333984375),
    ("raytracing", "perspective", "brightness_temperature", 297.36517333984375),
    ("raytracing", "parallel", "brightness_temperature", 297.36517333984375),
])
def test_native_flat_soil_rt_products_through_formal_project(tmp_path, native_mode, projection, product, thermal):
    # Windows Release stream-engine.exe. GPU FacetRT JSON, CPU VoxelRT and
    # perspective RayTracing GeoTIFF. All four pixels/each illuminated facet agree.
    config = ground_config()
    options = {"raster_size": 16, "directions_count": 4} if native_mode == "facetrt" else {}
    if native_mode == "raytracing":
        config["control"]["raytracingDepth"] = 3
        if projection == "perspective":
            config["sensor"].update(projection=projection, positionX=1., positionY=1., height=2., fov=25.)
        else:
            # Native CPU parallel camera, 20 m ground, 16x16 at VZA=30 and VAA=17.
            config["scene"].update(x=20, y=20)
            config["sensor"].update(x=16, y=16, vza=30, vaa=17)
            options["ground_resolution"] = 2
    if native_mode == "voxelrt":
        options.update(max_steps=12, collision_orders=2)
        config["control"]["samples"] = 1
    path = tmp_path / "seproject.json"
    doc = {"format": "stream-engine-project", "schemaVersion": 1, "mode": native_mode,
           "modes": {native_mode: {"schemaVersion": 6, "configuration": config}}}
    path.write_text(json.dumps(doc), encoding="utf-8")

    with jax.experimental.enable_x64():
        result = render_histream_rt(path, **options)
    mask = np.asarray(result.image.mask)
    np.testing.assert_array_equal(mask, True)
    np.testing.assert_allclose(result.image.brf[..., 0][mask], .2800000011920929, rtol=0, atol=2e-7)
    np.testing.assert_allclose(getattr(result.image, product)[..., 1][mask], thermal, rtol=0, atol=3e-5)


# 检查光谱轴、掩码、元数据及防覆盖行为。
def test_geotiff_retains_spectral_axis_mask_and_metadata(project, tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    result = render_histream_rt(project, raster_size=8, directions_count=4)
    image = result.image._replace(mask=result.image.mask.at[0, 0].set(False))
    path = tmp_path / "result.tif"
    transform = from_origin(100., 45., .01, .01)
    write_rt_geotiff(path, result._replace(image=image), crs="EPSG:4326", transform=transform)
    with rasterio.open(path) as data:
        assert data.transform == transform
        assert data.crs.to_epsg() == 4326
        assert data.descriptions == ("radiance 680 nm", "radiance 10500 nm")
        assert np.isnan(data.nodata)
        assert data.read(masked=True).mask[:, 0, 0].all()
        np.testing.assert_allclose(data.read()[:, 1, 1], image.radiance[1, 1])
    with pytest.raises(FileExistsError):
        write_rt_geotiff(path, result)


# 检查体元 HEX 工程分派及叶片成像。
@pytest.mark.parametrize("mixture", (False, True))
def test_native_voxel_rt_hex_project_dispatches_and_renders_leaf(tmp_path, mixture):
    assets = Path(__file__).with_name("voxeleb_reference")
    records = json.loads((assets / "canopy.json").read_text(encoding="utf-8"))
    source = json.loads((assets / "seproject.json").read_text(encoding="utf-8"))
    config = source["modes"]["voxeleb"]["configuration"]
    config["objects"] = {"names": ["canopy"], "count": 1, "items": [records["object"]]}
    for plural, key in (("canopies", "canopy"), ("spectra", "spectrum"), ("thermals", "thermal"), ("materials", "material")):
        config[plural].append(records[key])
    if mixture:
        for name, reflectance, thermal_reflectance, temperature in (("leaf-B", .31, .05, 312.), ("leaf-C", .80, .11, 322.)):
            config["objects"]["names"].append(name)
            config["objects"]["items"].append({**records["object"], "name": name,
                                                 "spectralName": name, "thermalName": name})
            config["spectra"].append({**records["spectrum"], "name": name, "reflectance": str(reflectance),
                                      "refTir": thermal_reflectance})
            config["thermals"].append({"name": name, "sunlitTemperature": temperature,
                                       "shadedTemperature": temperature - 4.})
        config["objects"]["count"] = len(config["objects"]["items"])
    config["control"].update(heterogeneousVoxel=True, voxelCollisionOrders=2)
    config["sensor"].update(process=False, temperature=False)
    shutil.copyfile(assets / "canopy.obj", tmp_path / "canopy.obj")
    project = tmp_path / "seproject.json"
    project.write_text(json.dumps({"format": "stream-engine-project", "schemaVersion": 1, "mode": "voxelrt",
                                   "modes": {"voxelrt": {"configuration": config}}}), encoding="utf-8")
    with jax.experimental.enable_x64():
        geometry = prepare_project_geometry(project)
        hex_medium = geometry.scene.hex_medium
        assert hex_medium is not None
        np.testing.assert_array_equal(np.argwhere(hex_medium.density > 0.), [[0, 1, 0]])
        if mixture:
            np.testing.assert_array_equal(geometry.hex_mixes.slots, [[0, 1]])
            np.testing.assert_array_equal(geometry.hex_mixes.primary_count, [512])
            assert geometry.scene.temperature_sunlit[0, 1, 0] == 306.
        result = render_histream_rt(project, geometry, max_steps=24)
    # Original GPU VoxelRT, sample at an exposed ground pixel and under HEX foliage.
    reference = ([.279686034, .227888390], [9.962812424, 9.892185211]) if mixture else (
        [.279663384, .215420648], [9.962598801, 9.735054016])
    np.testing.assert_allclose(result.image.brf[[0, 2], 0, 0], reference[0], atol=7e-4, rtol=0)
    np.testing.assert_allclose(result.image.radiance[[0, 2], 0, 1], reference[1], atol=.038, rtol=0)

    if not mixture:
        # Project ingestion wires distinct finest-only and cone transport.
        table = tmp_path / "lod.txt"
        table.write_text("HEX_LOD_V1 1 2 1\n1 2\n0 0 0\n.1 .1 .1 .5\n" + ".4 1.5 .2 .5\n" * 8)
        config["control"].update(hexLodTable="lod.txt")
        config["sensor"].update(projection="perspective", x=2, y=2, fov=110., positionX=.5, positionY=.5, height=1.15)
        document = {"format": "stream-engine-project", "schemaVersion": 1, "mode": "voxelrt",
                    "modes": {"voxelrt": {"configuration": config}}}
        project.write_text(json.dumps(document), encoding="utf-8")
        with jax.experimental.enable_x64():
            finest = prepare_project_geometry(project)
            np.testing.assert_array_equal(np.argwhere(finest.scene.hex_lod.root_index >= 0), [[0, 1, 0]])
            assert finest.scene.hex_lod.cone is None
            config["control"]["hexCone"] = "lod"
            project.write_text(json.dumps(document), encoding="utf-8")
            cone = prepare_project_geometry(project)
            assert cone.scene.hex_lod.cone[0] > .5
            high_details = render_histream_rt(project, finest, samples_per_axis=2, max_steps=16).image
            low_details = render_histream_rt(project, cone, samples_per_axis=2, max_steps=16).image
        assert np.any(np.abs(high_details.brf[..., 0] - low_details.brf[..., 0]) > .01)
