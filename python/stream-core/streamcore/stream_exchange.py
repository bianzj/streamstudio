"""Export an explicit four-component analysis and its dependencies to STREAM."""
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np


def export_component_map_for_stream(result, template_raster, output_directory, *, utc_time):
    """Create a new bundle; never expand a two/three-component result to four.

    Returns an engine/workbench assimilation block. Set the receiving scene's
    overpass to utc_time and declare its priorSourceIds. Exported sourceIds are
    the union of measurement and background dependencies of the LS4T posterior.
    """
    when = datetime.fromisoformat(utc_time.replace('Z', '+00:00'))
    if when.utcoffset() is None or when.utcoffset().total_seconds() != 0:
        raise ValueError('utc_time must include UTC')
    t = np.asarray(result.temperature_k)
    if t.ndim != 3 or t.shape[-1] != 4:
        raise ValueError('STREAM exchange requires (row, column, 4) component temperatures')
    rows, columns, _ = t.shape
    covariance = np.asarray(result.posterior_covariance_k2)
    qa = np.asarray(result.quality_flag)
    if covariance.shape != (rows, columns, 4, 4) or qa.shape != (rows, columns):
        raise ValueError('covariance and QA must match the four-component temperature grid')
    if not (result.observation_source_ids or result.background_source_ids):
        raise ValueError('source IDs are required for a transferable posterior')
    from osgeo import gdal
    template = Path(template_raster).resolve()
    grid = gdal.Open(str(template))
    if grid is None or (grid.RasterYSize, grid.RasterXSize) != (rows, columns):
        raise ValueError('template raster must match the result grid')
    output = Path(output_directory).resolve()
    output.mkdir(parents=True, exist_ok=False)
    names = ('soil_sunlit', 'soil_shaded', 'leaf_sunlit', 'leaf_shaded')

    def write(name, bands, descriptions, dtype=gdal.GDT_Float64):
        path = output/name
        ds = gdal.GetDriverByName('GTiff').Create(str(path), columns, rows, len(bands), dtype)
        if ds is None:
            raise OSError(f'could not create {path}')
        transform = grid.GetGeoTransform(can_return_null=True)
        if transform is not None:
            ds.SetGeoTransform(transform)
        if grid.GetProjection():
            ds.SetProjection(grid.GetProjection())
        for i, (array, description) in enumerate(zip(bands, descriptions), 1):
            band = ds.GetRasterBand(i)
            band.SetDescription(description)
            if dtype != gdal.GDT_UInt16:
                band.SetNoDataValue(float('nan'))
            band.WriteArray(array)
        ds.FlushCache()
        ds = None
        return str(path)

    data = write('components.tif', np.moveaxis(t, -1, 0), [f'{name} (K)' for name in names])
    cov = write('covariance.tif', np.moveaxis(covariance.reshape(rows, columns, 16), -1, 0),
                [f'cov({i},{j}) K2' for i in names for j in names])
    quality = write('qa.tif', qa[None, ...], ['LS4T QA flags'], gdal.GDT_UInt16)
    block = dict(mode='assimilate', observation='components', observationLevel='surface', data=data,
                 covariance=cov, qa=quality, rejectQaBits=895,
                 sourceIds=sorted(set(result.observation_source_ids) | set(result.background_source_ids)))
    manifest = dict(schema='ls4t-stream-components-v1', utc_time=utc_time,
                    component_names=names, input_wavelength_um=float(result.wavelength_um),
                    covariance='local Gaussian approximation in temperature K2; not a full constrained posterior',
                    observation_source_ids=result.observation_source_ids,
                    background_source_ids=result.background_source_ids, assimilation=block,
                    files={Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (data, cov, quality)},
                    template_sha256=hashlib.sha256(template.read_bytes()).hexdigest())
    (output/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    return block
