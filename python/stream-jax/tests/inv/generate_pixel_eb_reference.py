"""Regenerate the one-pixel PixelEB assimilation reference with the Windows Release engine."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from osgeo import gdal

ROOT = Path(__file__).resolve().parents[4]
CASE = ROOT / "tests/005-modis-beijing-eb"

# 将非有限波段值转换成可写入 JSON 的空值。
def bands(path):
    values = np.asarray(gdal.Open(str(path)).ReadAsArray()).reshape(-1)
    return np.where(np.isfinite(values), values, None).tolist()

# 写出单像元参照工程输入并释放栅格句柄。
def write(path, values):
    ds = gdal.GetDriverByName("GTiff").Create(str(path), 1, 1, len(values), gdal.GDT_Float32)
    for i, value in enumerate(values, 1):
        ds.GetRasterBand(i).WriteArray(np.array([[value]], np.float32))
    ds = None

# 运行原生像元能量分析并收集参照产品。
def generate(work, engine):
    write(work/"type.tif", [12])
    write(work/"observations.tif", [312., 300., 301., 297.])
    out = work/"out"
    out.mkdir()
    config = dict(kind="stream-image-config", schemaVersion=2, outputDir=str(out),
                  dataDir=str(engine.parent/"stream-defined"), overpass="2019-08-15T02:30:00Z", threads=1,
                  surface=dict(type=dict(file=str(work/"type.tif")), lai=dict(value=2.25),
                               soilMoisture=dict(value=.25), latitude=dict(value=40.), longitude=dict(value=116.),
                               dem=dict(value=0.)), view=dict(vza=dict(value=0.), vaa=dict(value=0.)),
                  thermal=dict(enabled=False), optical=dict(enabled=False),
                  temperature=dict(mode="eb", spinupHours=0, elevationCorrection=False,
                                   era5=dict(pack=str(CASE/"era5/era5-pack.json")), soilMoisture=dict(source="user"),
                                   energy=dict(soilHeatMethod="direct", diffuseFraction=.2, spectralBinNm=50)),
                  assimilation=dict(observation="components", data=str(work/"observations.tif")))
    path = work/"config.json"
    path.write_text(json.dumps(config))
    subprocess.run([engine, "run", path], check=True, cwd=engine.parent)
    reference = {name: bands(out/(name+".tif")) for name in (
        "analysis_components", "background_components", "eb_forcing", "analysis_controls", "background_controls",
        "analysis_uncertainty", "analysis_qa", "components", "eb_fluxes", "analysis_fluxes")}
    config.pop("assimilation")
    config["thermal"] = {"enabled":True,"bands":[{"name":"thermal","center":10.5,"fwhm":.5}]}
    config["temperature"]["energy"]["maxUnconvergedFraction"] = 1.
    config["surface"]["lai"] = {"value":0.}
    classes = gdal.GetDriverByName("GTiff").Create(str(work/"type.tif"), 3, 1, 1, gdal.GDT_Float32)
    classes.GetRasterBand(1).WriteArray(np.asarray([[15,17,18]], np.float32))
    classes = None
    path.write_text(json.dumps(config))
    subprocess.run([engine, "run", path], check=True, cwd=engine.parent)
    reference["snow_water"] = {name: bands(out/(name+".tif")) for name in (
        "components","eb_fluxes","eb_forcing","tir_brightness_temperature","tir_surface_temperature")}
    return reference

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    gdal.UseExceptions()
    with TemporaryDirectory() as tmp:
        result = generate(Path(tmp), args.engine.resolve(strict=True))
    with args.output.open("x", encoding="utf-8") as destination:
        destination.write(json.dumps(result, indent=2)+"\n")
