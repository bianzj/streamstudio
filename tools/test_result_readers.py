import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS / "regression"))
sys.path.insert(0, str(TOOLS.parent / "statistic"))
from facet_result import load
from rasterio_lite import read_tiff


def write_tiff(path, data, options=()):
    gdal = pytest.importorskip("osgeo.gdal")
    values = np.asarray(data, dtype=np.float32)
    bands, height, width = values.shape
    ds = gdal.GetDriverByName("GTiff").Create(
        str(path), width, height, bands, gdal.GDT_Float32, options=list(options)
    )
    for index, rows in enumerate(values, 1):
        band = ds.GetRasterBand(index)
        band.SetNoDataValue(-9999)
        band.WriteArray(rows)
    band = None
    ds = None


@pytest.mark.parametrize("interleave", ["PIXEL", "BAND"])
def test_float_predictor_multiband(tmp_path, interleave):
    data = np.arange(2 * 17 * 19, dtype=np.float32).reshape(2, 17, 19) / 7
    path = tmp_path / "predictor.tif"
    write_tiff(path, data, ["COMPRESS=DEFLATE", "PREDICTOR=3", f"INTERLEAVE={interleave}"])
    np.testing.assert_array_equal(read_tiff(path)[0], data)


def test_small_facet_json_matches_binary(tmp_path):
    arrays = {
        "vertexPositions": np.arange(9, dtype=np.float32).reshape(1, 3, 3),
        "bandRadiosity": np.arange(4, dtype=np.float32).reshape(2, 2),
        "bandStates": np.arange(8, dtype=np.float32).reshape(2, 2, 2),
        "sunlit": np.array([1, 0], dtype=np.float32),
    }
    doc = {"facetCount": 1, "wavelengths": [450, 550]}
    text = tmp_path / "facetrt.json"
    text.write_text(json.dumps(doc | {k: v.ravel().tolist() for k, v in arrays.items()}))
    binary = tmp_path / "facetrt-binary.json"
    with (tmp_path / "facetrt.bin").open("wb") as stream:
        descriptors = {}
        for key, values in arrays.items():
            stream.write(b"\0" * (-stream.tell() % 16))
            descriptors[key] = {
                "file": "facetrt.bin", "offset": stream.tell(), "length": values.size,
                "shape": values.shape, "dtype": "float32",
            }
            stream.write(values.astype("<f4").tobytes())
    binary.write_text(json.dumps(doc | {"format": "binary"} | descriptors))
    result = load(text)
    mapped = load(binary, mmap=True)
    for key, values in arrays.items():
        np.testing.assert_array_equal(result[key], values)
        np.testing.assert_array_equal(result[key], mapped[key])
        assert result[key].dtype == np.float32
        assert isinstance(mapped[key], np.memmap)
        assert key not in result["meta"]
    assert result["meta"]["wavelengths"] == doc["wavelengths"]


def test_small_facet_json_reports_invalid_shape(tmp_path):
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps({"facetCount": 1, "vertexPositions": [1, 2]}))
    with pytest.raises(ValueError, match="vertexPositions"):
        load(path)


@pytest.mark.parametrize(
    ("scenario", "expected"),
    [("failed", 1), ("empty", 1), ("nodata", 1), ("mask", 1), ("extra", 1), ("identical", 0)],
)
def test_regression_gate(tmp_path, scenario, expected):
    for variant in ("before", "after"):
        run = tmp_path / "runs" / variant / "demo"
        out = run / "out"
        out.mkdir(parents=True)
        result = {"mode": "eVoxelRT", "exitCode": 9 if scenario == "failed" else 0}
        (run / "result.json").write_text(json.dumps(result))
        if scenario in ("failed", "empty"):
            continue
        data = [[[1, -9999]]]
        if variant == "after":
            if scenario == "nodata":
                data = [[[2, -9999]]]
            if scenario == "mask":
                data = [[[-9999, 1]]]
            if scenario == "extra":
                write_tiff(out / "candidate-only.tif", data)
        write_tiff(out / "test.tif", data)

    result = subprocess.run(
        [sys.executable, "-I", str(TOOLS / "regression" / "compare.py"),
         str(tmp_path), "before", "after", "--tolerance", "0.001"],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == expected, result.stdout + result.stderr
    if scenario == "nodata":
        assert "1.00000 -> 2.00000" in result.stdout


def test_incomplete_interleaved_tiff_strips(tmp_path):
    from types import SimpleNamespace
    from scene_statistics import read_uncompressed_tiff_strips

    path = tmp_path / "missing-strip.tif"
    path.write_bytes(b"II" + bytes([12, 34]))
    image = SimpleNamespace(width=2, height=2, tag_v2={
        258: (8,), 273: (2,), 277: 1, 278: 1, 279: (2,), 284: 1,
    })
    with pytest.raises(ValueError, match="strip"):
        read_uncompressed_tiff_strips(path, image)
    image.tag_v2[273] = (2, 4)
    image.tag_v2[279] = (2, 2)
    path.write_bytes(b"II" + bytes([12, 34, 56, 78]))
    np.testing.assert_array_equal(read_uncompressed_tiff_strips(path, image)[0], [[[12, 34], [56, 78]]])


@pytest.mark.parametrize("invalid", [
    {"positionOffsets": [0, 1, -1]},
    {"fields": [{"offset": -1}]},
    {"soilProfile": {"depths": [0.1, 0.2], "offsets": [3]}},
    {"soilProfile": {"depths": [0.1], "offsets": [-1]}},
])
def test_voxel_statistics_reject_bad_record_offsets(tmp_path, invalid):
    from scene_statistics import voxel_structure

    np.array([[0, 0, 0, 20]], dtype="<f4").tofile(tmp_path / "data.bin")
    metadata = {"voxelCount": 1, "recordFloats": 4, "dataFile": "data.bin"}
    with pytest.raises(ValueError, match="Offsets|offset|Offset"):
        voxel_structure(tmp_path / "metadata.json", metadata | invalid)


def test_scene_report_accepts_missing_and_constant_temperatures(tmp_path, monkeypatch):
    import warnings
    from types import SimpleNamespace
    import scene_example_report

    for name in ("building", "forest"):
        process = tmp_path / name / "output" / "process"
        process.mkdir(parents=True)
        (process / "faceteb_T=1.json").touch()
    temperatures = np.array([293.15, 293.15, 293.15, np.nan])
    fields = [SimpleNamespace(identifier="temperature", values=temperatures)]
    fields.extend(SimpleNamespace(identifier=key, values=np.ones(4))
                  for key in ("netRadiation", "sensibleHeat", "latentHeat", "surfaceHeatFlux"))
    monkeypatch.setattr(scene_example_report, "read_structure", lambda *_: SimpleNamespace(
        components=np.array([1, 2, 3, 1]), metadata={}, fields=fields,
    ))
    triangles = np.tile(np.array([[[0, 0, 0], [1, 0, 0], [0, 0, 1]]]), (4, 1, 1))
    monkeypatch.setattr(scene_example_report, "read_result_document", lambda *args, **kwargs: {
        "vertexPositions": triangles,
    })
    monkeypatch.setattr(sys, "argv", ["scene_example_report.py", str(tmp_path)])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        scene_example_report.main()
    assert list(tmp_path.glob("*.png"))


def test_statistics_directory_ignores_non_object_json(tmp_path):
    from scene_statistics import candidate_files, read_structure

    unrelated = tmp_path / "list.json"
    unrelated.write_text("[1,2,3]")
    (tmp_path / "scalar.json").write_text("42")
    product = tmp_path / "result.json"
    product.write_text('{"kind":"energy-process", "geometry":"voxel"}')
    assert list(candidate_files(tmp_path)) == [product]
    with pytest.raises(ValueError, match="JSON"):
        read_structure(unrelated, "mean")


@pytest.mark.parametrize("internal", [True, False])
def test_regression_gate_uses_explicit_gdal_mask(tmp_path, internal):
    gdal = pytest.importorskip("osgeo.gdal")
    for variant, valid in (("before", [[255, 0]]), ("after", [[0, 255]])):
        run = tmp_path / "runs" / variant / "demo"
        out = run / "out"
        out.mkdir(parents=True)
        (run / "result.json").write_text(json.dumps({"mode": "eVoxelRT", "exitCode": 0}))
        path = out / "masked.tif"
        write_tiff(path, [[[298, 335]]])
        previous = gdal.GetConfigOption("GDAL_TIFF_INTERNAL_MASK")
        gdal.SetConfigOption("GDAL_TIFF_INTERNAL_MASK", "YES" if internal else "NO")
        try:
            src = gdal.Open(str(path), gdal.GA_Update)
            assert src.CreateMaskBand(gdal.GMF_PER_DATASET) == 0
            src.GetRasterBand(1).GetMaskBand().WriteArray(np.array(valid, dtype=np.uint8))
            src = None
        finally:
            gdal.SetConfigOption("GDAL_TIFF_INTERNAL_MASK", previous)
    result = subprocess.run(
        [sys.executable, "-I", str(TOOLS / "regression" / "compare.py"),
         str(tmp_path), "before", "after", "--tolerance", "0"],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "298.00000 -> 335.00000" in result.stdout
