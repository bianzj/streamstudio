"""Native STREAM reflectance round-trip for LAI retrieval."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import rasterio
from rasterio.transform import from_origin


def main(engine, root):
    root.mkdir(parents=True, exist_ok=True)
    transform = from_origin(116, 40, .01, .01)
    known = np.array([[.8, 2.3, 4.1, 3.2]], dtype="float32")
    for name, value in (("land", [[12, 12, 12, 12]]), ("known", known), ("mask", [[0, 0, 0, 1]])):
        with rasterio.open(root / (name + ".tif"), "w", driver="GTiff", width=4, height=1,
                           count=1, dtype="float32", transform=transform, crs="EPSG:4326") as ds:
            ds.write(np.asarray(value, dtype="float32"), 1)
    config = {"overpass": "2020-06-01T03:00:00Z", "surface": {"type": {"file": "land.tif"}},
              "view": {"vza": {"value": 10}, "vaa": {"value": 100}},
              "optical": {"enabled": True, "bands": [{"name": name, "center": center, "fwhm": width}
                          for name, center, width in (("red", 665, 15), ("nir", 865, 20), ("red edge", 705, 12))]}}
    project = root / "seproject.json"

    def run(settings):
        document = {"format": "stream-engine-project", "schemaVersion": 1,
                    "mode": "pixelrt", "modes": {"pixelrt": {**config, **settings}}}
        project.write_text(json.dumps(document), encoding="utf-8")
        subprocess.run([str(engine), str(project)], cwd=root, check=True)

    run({"outputDir": "forward", "surface": {**config["surface"], "lai": {"file": "known.tif"}}})
    run({"outputDir": "retrieval", "inversion": {"target": "lai",
         "reflectance": "forward/optical_reflectance.tif", "laiMask": {"file": "mask.tif"}}})
    with rasterio.open(root / "retrieval/lai.tif") as ds:
        assert ds.transform == transform and ds.crs.to_epsg() == 4326
        result = ds.read(1)
    assert np.isnan(result[0, 3])
    np.testing.assert_allclose(result[0, :3], known[0, :3], atol=.005, rtol=0)
    with rasterio.open(root / "retrieval/lai_qa.tif") as ds:
        flags, rms, used = ds.read()[:, 0]
    np.testing.assert_array_equal(flags, [0, 0, 0, 2])
    np.testing.assert_array_equal(used[:3], [3, 3, 3])
    assert np.max(rms[:3]) < .0001
    print("Recovered LAI:", result.tolist())

    prior = {"soilSunlit": 314., "soilShaded": 304., "leafSunlit": 307., "leafShaded": 303.}
    prior_fields = {key: {"value": value} for key, value in prior.items()}
    geometry = [(12., 105.), (55., 175.)]
    observations = []
    for index, (zenith, azimuth) in enumerate(geometry):
        view = {"vza": {"value": zenith}, "vaa": {"value": azimuth}}
        folder = f"thermal-{index}"
        run({"outputDir": folder, "view": view,
             "surface": {**config["surface"], "lai": {"file": "known.tif"}},
             "optical": {"enabled": False}, "thermal": {"enabled": True, "bands": [
                 {"name": "TIR", "center": 10.5, "fwhm": 0.5}]},
             "temperature": {"components": prior_fields}, "skyLongwave": {"mode": "none"}})
        observations.append({"kind": "brightness", "value": {"file": f"{folder}/tir_brightness_temperature.tif"},
                             **view, "wavelength": 10.5, "sigma": 1.})
    run({"outputDir": "lsct", "optical": {"enabled": False}, "skyLongwave": {"mode": "none"},
         "surface": {**config["surface"], "lai": {"file": "known.tif"}},
         "temperature": {"components": prior_fields}, "inversion": {"target": "lsct", "window": 3,
             "observations": observations, "mask": {"file": "mask.tif"}}})
    with rasterio.open(root / "lsct/lsct.tif") as ds:
        assert ds.count == 4 and ds.crs.to_epsg() == 4326
        components = ds.read()[:, 0]
    assert np.isnan(components[:, 3]).all()
    expected = np.broadcast_to(np.array(list(prior.values()))[:, None], (4, 3))
    np.testing.assert_allclose(components[:, :3], expected, atol=.02, rtol=0)
    assert (root / "lsct/lsct_uncertainty.tif").is_file()
    assert (root / "lsct/lsct_qa.tif").is_file()

    run({"outputDir": "cab", "surface": {**config["surface"], "lai": {"file": "known.tif"}},
         "inversion": {"target": "cab", "reflectance": "forward/optical_reflectance.tif",
                       "laiMask": {"file": "mask.tif"}}})
    classes = json.loads((engine.parent / "stream-defined/classes.json").read_text(encoding="utf-8"))
    expected_cab = next(item["leaf"]["cab"] for item in classes["classes"] if item["code"] == 12)
    with rasterio.open(root / "cab/cab.tif") as ds:
        leaf_cab = ds.read(1)[0]
    assert np.isnan(leaf_cab[-1])
    np.testing.assert_allclose(leaf_cab[:3], expected_cab, atol=.15, rtol=0)
    assert (root / "cab/cab_qa.tif").is_file()
    print("Recovered Cab and LSCT:", leaf_cab.tolist(), components.tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    options = parser.parse_args()
    main(options.engine.resolve(), options.output.resolve())

