"""Local reference-grid raster operations for the STREAM project adapter."""
from __future__ import annotations

from dataclasses import dataclass, replace
from operator import index
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


@dataclass(frozen=True)
class StreamGrid:
    """Full reference grid and a zero-based processing window with exclusive bounds."""

    height: int
    width: int
    transform: object
    crs: object
    row_start: int
    row_stop: int
    column_start: int
    column_stop: int

    # 通过半开区间差值返回窗口高、宽。
    @property
    def shape(self):
        return self.row_stop - self.row_start, self.column_stop - self.column_start

    # 按行在前、列在后的顺序构造数组切片。
    @property
    def slices(self):
        return slice(self.row_start, self.row_stop), slice(self.column_start, self.column_stop)

    # 将数组行列顺序换成栅格窗口的列、行和宽、高。
    @property
    def window(self):
        from rasterio.windows import Window

        return Window(self.column_start, self.row_start, self.shape[1], self.shape[0])


def reference_grid(path, region=None):
    """Read the IGBP grid and resolve an optional native processing window."""
    import rasterio

    with rasterio.open(path) as source:
        height, width = source.height, source.width
        bounds = (0, height, 0, width)
        if region is not None and region.get("enabled", True):
            keys = ("startRow", "endRow", "startColumn", "endColumn")
            bounds = tuple(index(region[key]) for key in keys)
        r0, r1, c0, c1 = bounds
        if not (0 <= r0 < r1 <= height and 0 <= c0 < c1 <= width):
            raise ValueError("STREAM region must lie inside the reference grid and have positive area")
        return StreamGrid(height, width, source.transform, source.crs, *bounds)


def _aligned(source, grid, label):
    """Require co-registration on the full reference raster. Corner displacements are measured in
    reference pixels.
    """
    if (source.height, source.width) != (grid.height, grid.width):
        raise ValueError(f"{label} raster dimensions differ from the STREAM reference grid")
    ref, field = grid.transform, source.transform
    if source.crs != grid.crs or not np.all(np.isfinite(tuple(ref) + tuple(field))) or ref.determinant == 0.0:
        raise ValueError(f"{label} raster coordinates differ from the STREAM reference grid")
    corners = np.asarray(((0, 0), (grid.width, 0), (0, grid.height), (grid.width, grid.height)))
    delta = np.asarray(tuple(field)[:6]) - np.asarray(tuple(ref)[:6])
    world = corners @ delta.reshape(2, 3)[:, :2].T + delta[[2, 5]]
    inverse = np.asarray(tuple(~ref)[:6]).reshape(2, 3)[:, :2]
    displacement = world @ inverse.T
    if not np.all(np.abs(displacement) <= 1e-6):
        raise ValueError(f"{label} raster is shifted, scaled or rotated relative to the STREAM reference grid")


def _read(source, band, grid, label):
    """Read one 1-based GDAL band as physical values in the window, preserving nodata as NaN."""
    if not 1 <= band <= source.count:
        raise ValueError(f"{label} has no raster band {band}")
    values = source.read(band, window=grid.window, masked=True, out_dtype="float64").filled(np.nan)
    return values * source.scales[band - 1] + source.offsets[band - 1]


def read_bands(path, grid, label, *, bands=None, count=None):
    """Read a package on the window as a band-last array, applying masks, scale and offset."""
    import rasterio

    with rasterio.open(path) as source:
        _aligned(source, grid, label)
        if count is not None and source.count != count:
            raise ValueError(f"{label} requires exactly {count} bands")
        bands = range(1, source.count + 1) if bands is None else bands
        return np.stack(tuple(_read(source, band, grid, label) for band in bands), axis=-1)


def input_path(value, base):
    """Resolve a STREAM input path against its project directory on the host."""
    path = Path(value)
    return path if path.is_absolute() else Path(base) / path


def read_field(field, grid, base, label, *, default=None, hour_band=None):
    """Resolve a native ``{file,band}`` or ``{value}`` field on the process window."""
    import rasterio

    field = field or {}
    filename = None if field.get("mode") == "value" else field.get("file")
    if filename:
        with rasterio.open(input_path(filename, base)) as source:
            _aligned(source, grid, label)
            band = index(field.get("band") or 0)
            if band == 0:
                if hour_band is None or source.count == 1:
                    band = 1
                elif source.count == 24:
                    band = hour_band
                else:
                    raise ValueError(f"{label} is a multiband temperature field requiring an explicit band")
            return _read(source, band, grid, label)
    value = field.get("value")
    value = default if value is None else value
    if value is None or not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{label} needs a raster or a numeric constant")
    return np.full(grid.shape, value, dtype=np.float64)


def dem_orientation(field, grid, base, latitude):
    """Return native DEM slope/aspect (degrees) with a full-grid 3x3 neighbourhood."""
    if not field or field.get("mode") == "value" or not field.get("file"):
        raise ValueError("STREAM facet terrain requires a DEM raster")
    dx, dy = grid.transform.a, -grid.transform.e
    if not (dx > 0 and dy > 0):
        raise ValueError("STREAM facet terrain requires positive east and south pixel spacing")
    # Read one pixel past the ROI. Outermost full-grid pixels and incomplete stencils stay flat.
    halo = replace(grid, row_start=max(grid.row_start - 1, 0), row_stop=min(grid.row_stop + 1, grid.height),
                   column_start=max(grid.column_start - 1, 0), column_stop=min(grid.column_stop + 1, grid.width))
    values = read_field(field, halo, base, "DEM").astype(np.float32).astype(np.float64)
    padding = ((int(grid.row_start == 0), int(grid.row_stop == grid.height)),
               (int(grid.column_start == 0), int(grid.column_stop == grid.width)))
    z = np.pad(values, padding, constant_values=np.nan)
    east = z[:-2, 2:] + 2*z[1:-1, 2:] + z[2:, 2:]
    west = z[:-2, :-2] + 2*z[1:-1, :-2] + z[2:, :-2]
    south = z[2:, :-2] + 2*z[2:, 1:-1] + z[2:, 2:]
    north = z[:-2, :-2] + 2*z[:-2, 1:-1] + z[:-2, 2:]
    valid = np.isfinite(east) & np.isfinite(west) & np.isfinite(south) & np.isfinite(north)
    if grid.crs is not None and grid.crs.is_geographic:
        lat = np.asarray(latitude, np.float32).astype(np.float64)
        valid &= np.isfinite(lat) & (np.abs(lat) < 89.9)
        dx = dx * 111320.0 * np.cos(np.deg2rad(np.where(valid, lat, 0.0)))
        dy *= 110540.0
    dzdx = (east - west) / (8.0 * dx)
    dzds = (south - north) / (8.0 * dy)
    slope = np.rad2deg(np.arctan(np.hypot(dzdx, dzds)))
    aspect = np.rad2deg(np.arctan2(-dzdx, dzds))
    aspect = np.where(aspect < 0.0, aspect + 360.0, aspect)
    return tuple(np.where(valid, angle, 0.0).astype(np.float32) for angle in (slope, aspect))


def geographic_coordinates(grid):
    """Return latitude, then longitude, in WGS84 degrees at window pixel centres. Each array has shape
    (rows, columns).
    """
    from rasterio.warp import transform

    if grid.crs is None:
        raise ValueError("a reference CRS or explicit latitude and longitude are required")
    rows, columns = np.mgrid[grid.row_start:grid.row_stop, grid.column_start:grid.column_stop].astype(float)
    x, y = grid.transform * (columns + 0.5, rows + 0.5)
    if grid.crs.to_epsg() == 4326:
        return y, x
    longitude, latitude = transform(grid.crs, "EPSG:4326", x.ravel().tolist(), y.ravel().tolist())
    return np.asarray(latitude).reshape(grid.shape), np.asarray(longitude).reshape(grid.shape)


def write_raster(path, grid, values, names, *, units, crop, overwrite=False, tags=None, background=None):
    """Atomically publish a float32 GeoTIFF from a band-last processing window."""
    import rasterio
    from rasterio.windows import transform

    target = Path(path)
    values = np.asarray(values, dtype=np.float32)
    if values.shape != grid.shape + (len(names),) or not len(names):
        raise ValueError("STREAM raster values must be band-last with one name per band")
    if target.exists() and not overwrite:
        raise FileExistsError(target)
    data = np.moveaxis(np.where(np.isfinite(values), values, np.nan), -1, 0)
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(suffix=".tif", dir=target.parent, delete=False) as temporary:
        stage = Path(temporary.name)
    try:
        if crop:
            height, width = grid.shape
            affine = transform(grid.window, grid.transform)
        else:
            height, width, affine = grid.height, grid.width, grid.transform
        with rasterio.open(stage, "w", driver="GTiff", height=height, width=width, count=len(names),
                           dtype="float32", nodata=np.nan, transform=affine, crs=grid.crs,
                           compress="deflate", bigtiff="IF_SAFER") as output:
            if not crop and grid.shape != (height, width):
                for _, block in output.block_windows(1):
                    if background is None:
                        block_values = np.full((len(names), int(block.height), int(block.width)), np.nan, dtype=np.float32)
                    else:
                        block_grid = replace(grid, row_start=int(block.row_off), row_stop=int(block.row_off+block.height),
                                             column_start=int(block.col_off), column_stop=int(block.col_off+block.width))
                        bg = np.asarray(background(block_grid), dtype=np.float32)
                        block_values = np.moveaxis(np.where(np.isfinite(bg), bg, np.nan), -1, 0)
                    output.write(block_values, window=block)
            output.write(data, window=None if crop else grid.window)
            output.update_tags(engine="STREAM JAX", **(tags or {}))
            for band, name in enumerate(names, 1):
                output.set_band_description(band, name)
                output.set_band_unit(band, units[band - 1])
        if overwrite:
            os.replace(stage, target)
        else:
            os.link(stage, target)
    finally:
        stage.unlink(missing_ok=True)
    return target
