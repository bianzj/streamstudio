"""Refresh the LSCT process-window reference using the formal native CLI."""
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from osgeo import gdal, osr

HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parents[4] / "models/bin_x64/Release"

if __name__ == "__main__":
    gdal.UseExceptions()
    inputs = json.loads((HERE/"window_input.json").read_text())
    config = json.loads((HERE/"config.json").read_text())
    with TemporaryDirectory() as temporary:
        work = Path(temporary)
        for name in ("class","area","cloud","primary","secondary"):
            ds = gdal.GetDriverByName("GTiff").Create(str(work/(name+".tif")), 4, 3, 1, gdal.GDT_Float32)
            crs = osr.SpatialReference()
            crs.ImportFromEPSG(4326)
            ds.SetProjection(crs.ExportToWkt())
            ds.SetGeoTransform((115.8, .01, 0, 40.04, 0, -.01))
            ds.GetRasterBand(1).SetNoDataValue(-999)
            ds.GetRasterBand(1).WriteArray(np.asarray(inputs[name],np.float32))
            ds = None
        output = work/"output"
        config.update(dataDir=str(RUNTIME/"stream-defined"), outputDir=str(output), inversion=inputs["inversion"],
                      region=dict(startRow=0,endRow=3,startColumn=1,endColumn=4), optical={"enabled":False})
        config["surface"].update(type={"file":"class.tif"},lai={"file":"area.tif"})
        project = work/"seproject.json"
        for target, extra in (("lsct", ("lsct_fractions","lsct_radiance_fractions")), ("lst", ())):
            config["inversion"]["target"] = target
            project.write_text(json.dumps({"format":"stream-engine-project","schemaVersion":1,"mode":"pixelrt",
                                           "modes":{"pixelrt":config}}))
            subprocess.run([RUNTIME/"stream-engine.exe",project],check=True,cwd=work)
            products = {}
            for name in (target, target+"_qa", target+"_uncertainty", *extra, "tir_brightness_temperature", "tir_surface_temperature"):
                ds = gdal.Open(str(output/(name+".tif")))
                values = ds.ReadAsArray().reshape(-1,3,4)
                products[name] = np.where(np.isfinite(values), values, None).tolist()
                ds = None
            (HERE/(target+"_window.json")).write_text(json.dumps(products, indent=2)+"\n")
