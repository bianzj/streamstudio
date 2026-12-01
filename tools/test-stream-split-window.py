"""Degree/water lookup, TiRT emissivity and georeferenced output through the native CLI."""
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
    t8 = np.array([[305, 305, 305, 305, 305, 305]], dtype="float32")
    t9 = np.array([[302, 302, 302, 302, 302, 302]], dtype="float32")
    angles = np.array([[54, 54, 80, 81, 54, 54]], dtype="float32")
    water = np.array([[2.7, 2.7, 3, 3, 100, 1]], dtype="float32")
    mask = np.array([[0, 1, 0, 0, 0, 0]], dtype="float32")
    arrays = [t8, t9, angles, water, mask]
    with rasterio.open(root / "input.tif", "w", driver="GTiff", width=6, height=1,
                       count=len(arrays), dtype="float32", transform=transform, crs="EPSG:4326") as file:
        file.write(np.stack(arrays))

    first = [1., 1., .4, -.35, .2, .3, .7, .025]
    second = [3., 1., .2, -.25, .4, .1, .3, .035]
    dry_offset = 2.
    dry_first = [first[0] + dry_offset, *first[1:]]
    dry_second = [second[0] + dry_offset, *second[1:]]
    table = {"viewZenithNodesDeg": [0, 50, 80], "waterVapourEdgesCm": [0, 2, 100],
             "coefficients": [[dry_first, first], [dry_first, first], [dry_second, second]]}
    (root / "coefficients.json").write_text(json.dumps(table), encoding="utf-8")

    def raster(band):
        return {"file": "input.tif", "band": band}

    common = {"target": "split-window", "coefficients": "coefficients.json", "btShort": raster(1),
              "btLong": raster(2), "vza": raster(3), "waterVapour": raster(4), "mask": raster(5)}

    def run(output, options):
        config = {"format": "stream-engine-project", "schemaVersion": 1, "mode": "pixelrt",
                  "modes": {"pixelrt": {"outputDir": output, "overpass": "2020-01-01T12:00:00Z",
                                       "temperature": {"mode": "rt"}, "inversion": {**common, **options}}}}
        project = root / "seproject.json"
        project.write_text(json.dumps(config), encoding="utf-8")
        subprocess.run([str(engine), str(project)], cwd=root, check=True)
        with rasterio.open(root / output / "lst.tif") as ds:
            assert ds.transform == transform and ds.crs.to_epsg() == 4326
            lst = ds.read(1)[0]
        with rasterio.open(root / output / "lst_qa.tif") as ds:
            qa, e1, e2 = ds.read()[:, 0]
        summary = json.loads((root / output / "scene_summary.json").read_text(encoding="utf-8"))
        assert summary["inversion"]["method"] == "split-window"
        assert summary["inversion"]["counts"]["retrievedPixels"] == 3
        np.testing.assert_array_equal(qa, [0, 2, 0, 1, 1, 0])
        assert np.isnan(lst[[1, 3, 4]]).all()

        indices = [0, 2, 5]
        average = (e1[indices].astype(float) + e2[indices]) / 2
        a = (1 - average) / average
        b = (e1[indices].astype(float) - e2[indices]) / average**2
        x = np.stack([np.ones(3), np.full(3, 303.5), a*303.5, b*303.5,
                      np.full(3, 1.5), a*1.5, b*1.5, np.full(3, 9.)], axis=1)
        weights = np.array([[4/30], [1.], [4/30]])
        coeff = np.array(first) * (1-weights) + np.array(second) * weights
        expected = np.sum(x*coeff, axis=1)
        expected[2] += dry_offset
        np.testing.assert_allclose(lst[indices], expected, atol=4e-5, rtol=0)
        return e1[indices], e2[indices]

    run("maps", {"emissivityShort": {"value": .985}, "emissivityLong": {"value": .978}})
    tirt = dict(lai=0, soilShort=.96, soilLong=.97, leafShort=.98, leafLong=.99, sza=30, saa=140, vaa=230)
    e1, e2 = run("tirt-bare", {"tirt": {key: {"value": value} for key, value in tirt.items()}})
    np.testing.assert_allclose(e1, .96, atol=1e-7)
    np.testing.assert_allclose(e2, .97, atol=1e-7)
    tirt["lai"] = 2
    e1, e2 = run("tirt-canopy", {"tirt": {key: {"value": value} for key, value in tirt.items()}})
    assert np.all((e1 > .96) & (e1 <= 1)) and np.all((e2 > .97) & (e2 <= 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    options = parser.parse_args()
    main(options.engine.resolve(), options.output.resolve())
