"""Compare generated rectangles with native VoxelEB process streams.

The reference records pair floor(voxelrt float32 XYZ centers) with the
voxel_scene_links int32 spectrum, type and face columns. Captures live in
the native-voxeleb-generated-building cases of streamjax-completion-20261130.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from streamjax.io.histream_rt import prepare_project_geometry


REFERENCES = json.loads((Path(__file__).with_name("voxeleb_reference") / "building_topology_native.json").read_text(encoding="utf8"))


# 核对原生矩形面拓扑及各面向阳、阴影温度。
@pytest.mark.parametrize(("index", "dem"), ((0,None), (1,None), (1,"dem"), (1,"dem_relief")),
                         ids=("one-binding", "distinct-roof", "dem", "intersecting-terrain"))
def test_native_building_face_topology(tmp_path, index, dem):
    reference = REFERENCES["cases"][index]
    config = {**REFERENCES["common"], **reference["config"]}
    if dem:
        rasterio = pytest.importorskip("rasterio")
        values = np.asarray(REFERENCES[dem]["raster"], dtype=np.float32)
        with rasterio.open(tmp_path/"terrain.tif","w",driver="GTiff",height=values.shape[0],width=values.shape[1],
                           count=1,dtype="float32",transform=rasterio.transform.from_origin(0.,3.,1.,1.)) as ds:
            ds.write(values,1)
        config["scene"] = dict(config["scene"], terrain=True, demFile="terrain.tif")
    (tmp_path / "positions.txt").write_text(reference["placements"])
    project = tmp_path / "seproject.json"
    project.write_text(json.dumps({"format":"stream-engine-project", "schemaVersion":1, "mode":"voxeleb",
                                   "modes":{"voxeleb":{"configuration":config}}}))
    prepared = prepare_project_geometry(project)
    scene = prepared.scene
    face = scene.face_states
    shape = scene.material_id.shape
    # Native process XYZ centers have been floored to native voxel indices.
    # The JAX array includes the synthetic ground row below native Y=0.
    xyz = np.asarray((REFERENCES[dem] if dem else reference)["native_xyz"]) - np.asarray(scene.voxel_index_origin)
    expected = np.ravel_multi_index(xyz.T, shape)
    np.testing.assert_array_equal(face.cells, np.sort(expected))
    np.testing.assert_array_equal(np.flatnonzero(scene.building), face.cells)
    expected_levels = np.asarray(REFERENCES[dem]["ground_y"]) if dem else np.full(reference["native_ground_shape"], -1)
    assert shape[::2] == expected_levels.shape
    ground_rows = (scene.material_id == len(prepared.spectrum_names)-1) & prepared.bindings.surface_mask
    np.testing.assert_array_equal(ground_rows.sum(axis=1), np.ones(expected_levels.shape))
    np.testing.assert_array_equal(np.argmax(ground_rows, axis=1) + scene.voxel_index_origin[1], expected_levels)
    assert np.asarray(scene.opaque).ravel()[face.cells].all() and face.active.all()
    np.testing.assert_array_equal(face.material_id[:,:4], np.zeros((len(expected),4)))
    np.testing.assert_array_equal(face.material_id[:,4], np.ones(len(expected)))
    spectral_names = np.asarray(prepared.spectrum_names)[face.material_id]
    native_spectra = np.asarray([s["name"] for s in config["spectra"]])[reference["native_face_spectra"]]
    np.testing.assert_array_equal(spectral_names, np.broadcast_to(native_spectra, spectral_names.shape))
    expected_sun = [300, 300, 300, 300, 305 if index else 300]
    expected_shade = [296, 296, 296, 296, 295 if index else 296]
    for actual, expected_t in ((face.temperature_sunlit, expected_sun), (face.temperature_shaded, expected_shade)):
        np.testing.assert_array_equal(actual, np.broadcast_to(expected_t, actual.shape))


# 缺少体元链接时仅保留有效地面绑定。
@pytest.mark.parametrize(("extent", "dimensions", "ground_count"),
                         (((3.,3.,2.), (2.,1.,2.), 9), ((.5,.7,1.), (2.,2.,2.), 1)))
def test_building_without_voxel_links(tmp_path, extent, dimensions, ground_count):
    config = {**REFERENCES["common"], **REFERENCES["cases"][0]["config"]}
    config["scene"] = dict(config["scene"], x=extent[0], y=extent[1], height=extent[2])
    item = dict(config["objects"]["items"][0], dimensions=dimensions)
    config["objects"] = {"items":[item]}
    (tmp_path/"positions.txt").write_text("0 0 0\n")
    project = tmp_path/"seproject.json"
    project.write_text(json.dumps({"format":"stream-engine-project", "schemaVersion":1, "mode":"voxelrt",
                                   "modes":{"voxelrt":{"configuration":config}}}))
    prepared = prepare_project_geometry(project)
    assert prepared.scene.face_states is None
    assert np.sum(prepared.bindings.surface_mask) == ground_count
