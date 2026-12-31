"""Native ePixelRT DEM facet imaging on a geographic raster and cropped window."""

import json
from pathlib import Path

from jax.experimental import enable_x64
import numpy as np
import pytest

from streamjax.io.stream_project import run_stream_project

REFERENCE = Path(__file__).with_name("pixel_rt_reference")
ENGINE = Path(__file__).resolve().parents[4] / "models/engine"


# 将地形输入写为单波段浮点 GeoTIFF。
def write_field(path, rasterio, values, *, geographic=True):
    transform = (rasterio.transform.from_origin(115.8, 40.04, .01, .01) if geographic
                 else rasterio.transform.from_origin(20000, 20000, 100, 150))
    with rasterio.open(path, "w", driver="GTiff", count=1, height=values.shape[0],
                       width=values.shape[1], dtype="float32", nodata=-9999,
                       transform=transform, crs="EPSG:4326" if geographic else "EPSG:32650") as ds:
        ds.write(values.astype(np.float32), 1)


# 核对地理网格及裁剪窗口中的 DEM 面元热产品。
def test_native_dem_facet_thermal_products(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    row, column = np.mgrid[:5, :6]
    dem = 155 * column**2 + 210 * row - 94 * column * row
    dem[0, 4] = -9999
    write_field(tmp_path/"dem.tif", rasterio, dem)
    write_field(tmp_path/"type.tif", rasterio, np.full(dem.shape, 12))
    scene = json.loads((REFERENCE/"config.json").read_text())
    scene.update(region=dict(startRow=1, endRow=5, startColumn=2, endColumn=6))
    scene["surface"].update(dem={"file": "dem.tif"}, terrain={"mode": "facet"}, lai={"value": 2.25})
    project = tmp_path/"seproject.json"
    project.write_text(json.dumps({"format": "stream-engine-project", "schemaVersion": 1,
                                   "mode": "pixelrt", "modes": {"pixelrt": scene}}))
    data = tmp_path/"data"
    data.mkdir()
    for src in (ENGINE/"resources/stream/classes.json", ENGINE/"shared/optics/optipar_new.csv",
                ENGINE/"resources/shared/Esun_.dat", ENGINE/"resources/shared/Esky_.dat"):
        (data/src.name).write_bytes(src.read_bytes())
    with enable_x64():
        outputs = run_stream_project(project, data_dir=data, batch_size=4, crop=True)
    for name, values in json.loads((REFERENCE/"dem_native.json").read_text()).items():
        with rasterio.open(outputs[name]) as ds:
            np.testing.assert_allclose(ds.read(), np.asarray(values, float), rtol=0,
                                       atol=1e-7 if name == "optical_reflectance" else 6e-5, err_msg=name)
