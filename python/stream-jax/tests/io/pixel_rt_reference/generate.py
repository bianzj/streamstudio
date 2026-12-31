"""Regenerate PixelRT reference with a local StreamStudio Windows Release build."""
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from osgeo import gdal, osr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
RUNTIME = ROOT / "models/bin_x64/Release"

# 写入 PixelRT 参照用栅格并释放数据集。
def write_grid(path, rows, *, scale=1):
    ds = gdal.GetDriverByName("GTiff").Create(str(path), 3, 2, 1, gdal.GDT_Int16)
    crs = osr.SpatialReference()
    crs.ImportFromEPSG(4326)
    ds.SetProjection(crs.ExportToWkt())
    ds.SetGeoTransform((115.8, .01, 0, 40.04, 0, -.01))
    b = ds.GetRasterBand(1)
    b.SetNoDataValue(-999)
    b.SetScale(scale)
    b.WriteArray(np.asarray(rows))
    ds = None

if __name__ == "__main__":
    gdal.UseExceptions()
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        write_grid(work/"type.tif", [[12,12,4],[12,18,12]])
        write_grid(work/"lai.tif", [[20,25,31],[20,16,-999]], scale=.1)
        config = json.loads((HERE/"config.json").read_text())
        dst = work/"output"
        dst.mkdir()
        config.update(outputDir=str(dst), dataDir=str(RUNTIME/"stream-defined"))
        for key in ("type","lai"):
            config["surface"][key]["file"] = str(work/config["surface"][key]["file"])
        (work/"seproject.json").write_text(json.dumps({"format": "stream-engine-project", "schemaVersion": 1,
                                                    "mode": "pixelrt", "modes": {"pixelrt": config}}))
        subprocess.run([RUNTIME/"stream-engine.exe", work/"seproject.json"], check=True, cwd=RUNTIME)
        out = {}
        for name in ("solar_geometry","optical_reflectance","tir_brightness_temperature","tir_surface_temperature"):
            data = gdal.Open(str(dst/(name+".tif"))).ReadAsArray().reshape(-1,2,3)
            out[name] = np.where(np.isfinite(data), data, None).tolist()
        (HERE/"native.json").write_text(json.dumps(out, indent=2)+"\n")
        for kind, observed in (("components", [310., 302., 299., 297.]), ("brightness", [306.]), ("lst", [307.])):
            path = work/"observation.tif"
            ds = gdal.GetDriverByName("GTiff").Create(str(path), 3, 2, len(observed), gdal.GDT_Float32)
            source = gdal.Open(str(work/"type.tif"))
            ds.SetProjection(source.GetProjection())
            ds.SetGeoTransform(source.GetGeoTransform())
            source = None
            for i, v in enumerate(observed, 1):
                ds.GetRasterBand(i).WriteArray(np.full((2,3), v, np.float32))
            ds = None
            config["assimilation"] = {"observation": kind, "data": str(path)}
            (work/"config.json").write_text(json.dumps(config))
            subprocess.run([RUNTIME/"stream-engine.exe", "run", work/"config.json"], check=True, cwd=RUNTIME)
            out = {}
            for name in ("analysis_components", "analysis_qa", "analysis_uncertainty", "tir_brightness_temperature"):
                data = gdal.Open(str(dst/(name+".tif"))).ReadAsArray().reshape(-1,2,3)
                out[name] = np.where(np.isfinite(data), data, None).tolist()
            (HERE/(kind+"_analysis.json")).write_text(json.dumps(out, indent=2)+"\n")
        # Joint RT case: an extra brightness angle plus red/NIR controls LAI.
        # 按地类栅格的投影和地理变换写入各观测波段。
        def observation_file(name, values):
            filename = work/(name+".tif")
            dataset = gdal.GetDriverByName("GTiff").Create(str(filename), 3, 2, len(values), gdal.GDT_Float32)
            with gdal.Open(str(work/"type.tif")) as reference:
                dataset.SetProjection(reference.GetProjection())
                dataset.SetGeoTransform(reference.GetGeoTransform())
            for i, value in enumerate(values,1):
                dataset.GetRasterBand(i).WriteArray(np.broadcast_to(np.asarray(value,dtype=np.float32),(2,3)))
            dataset = None
            return str(filename)
        joint = {"observation": "brightness", "data": observation_file("primary", [305.]),
                 "covariance": observation_file("covariance", [.75**2]),
                 "optical": observation_file("optical", [.035,.325]),
                 "views":[{"data": observation_file("side",[302.]), "vza":{"value":63.}, "vaa":{"value":110.},
                           "qa":observation_file("qa",[[[0,0,256],[0,0,0]]])}]}
        config["assimilation"] = joint
        (work/"config.json").write_text(json.dumps(config))
        subprocess.run([RUNTIME/"stream-engine.exe", "run", work/"config.json"], check=True, cwd=RUNTIME)
        out = {}
        for name in ("analysis_components", "analysis_controls", "analysis_qa", "analysis_uncertainty",
                     "optical_reflectance", "tir_brightness_temperature"):
            data = gdal.Open(str(dst/(name+".tif"))).ReadAsArray().reshape(-1,2,3)
            out[name] = np.where(np.isfinite(data), data, None).tolist()
        (HERE/"joint_analysis.json").write_text(json.dumps(out, indent=2)+"\n")
        config["assimilation"] = {"observation":"brightness","data":observation_file("primary",[305.]),
                                  "qa":observation_file("reject",[[[0,1,2],[0,0,0]]])}
        (work/"config.json").write_text(json.dumps(config))
        subprocess.run([RUNTIME/"stream-engine.exe","run",work/"config.json"],check=True,cwd=RUNTIME)
        output = {}
        for name in ("background_components","analysis_components","analysis_qa","analysis_uncertainty"):
            data = gdal.Open(str(dst/(name+".tif"))).ReadAsArray().reshape(-1,2,3)
            output[name] = np.where(np.isfinite(data),data,None).tolist()
        (HERE/"rejected_analysis.json").write_text(json.dumps(output,indent=2)+"\n")
