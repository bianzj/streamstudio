"""Geolocation and angular fields on the SLSTR swath grids."""

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


EARTH_RADIUS_KM = 6371.0088


def decode_swath_coordinate(raw, *, longitude=False, nodata=None):
    """Decode signed centidegrees or legacy unsigned negative-coordinate offsets."""
    raw = np.asarray(raw)
    limit = 180. if longitude else 90.
    degrees = raw.astype(np.float64) / 100.
    if raw.dtype.kind == 'u':
        degrees = np.where(degrees > limit, limit - degrees, degrees)
    valid = np.isfinite(degrees) & (np.abs(degrees) <= limit)
    if nodata is not None:
        valid &= raw != nodata
    return np.where(valid, degrees, np.nan)


def read_swath_coordinates(directory, view, *, buffer_shape=None):
    """Read pixel latitude and longitude in degrees, with invalid pixels as NaN."""
    from osgeo import gdal

    options = {} if buffer_shape is None else dict(zip(('buf_xsize', 'buf_ysize'), buffer_shape))
    coordinates = []
    for name in ('lat', 'lon'):
        path = Path(directory) / f'{name}_{view}.tif'
        dataset = gdal.Open(str(path), gdal.GA_ReadOnly)
        if dataset is None:
            raise OSError(f'Cannot read SLSTR geolocation: {path}')
        band = dataset.GetRasterBand(1)
        raw = band.ReadAsArray(**options)
        if raw is None:
            raise OSError(f'Cannot read SLSTR geolocation: {path}')
        coordinates.append(decode_swath_coordinate(raw, longitude=name == 'lon', nodata=band.GetNoDataValue()))
        band = dataset = None
    if coordinates[0].shape != coordinates[1].shape:
        raise ValueError(f'Latitude and longitude shapes differ for SLSTR view {view}: {directory}')
    return tuple(coordinates)


def read_swath_angle(path, *, expected_shape=None, indices=None, azimuth=False):
    """Read angles in degrees from Float32 or legacy centidegree TIFFs."""
    from osgeo import gdal

    dataset = gdal.Open(str(path), gdal.GA_ReadOnly)
    if dataset is None:
        raise OSError(f'Cannot read SLSTR angle: {path}')
    native_shape = dataset.RasterYSize, dataset.RasterXSize
    if dataset.RasterCount != 1 or (expected_shape is not None and native_shape != expected_shape):
        raise ValueError(f'{path}: expected one raster band on native grid {expected_shape}, '
                         f'got {dataset.RasterCount} band(s) on {native_shape}')
    band = dataset.GetRasterBand(1)
    raw = band.ReadAsArray()
    if raw is None:
        raise OSError(f'Cannot read SLSTR angle: {path}')
    selection = np.s_[:, :] if indices is None else indices
    samples = raw[selection]
    valid = np.isfinite(samples)
    nodata = band.GetNoDataValue()
    if nodata is not None:
        valid &= samples != nodata
    if not (band.GetMaskFlags() & (gdal.GMF_ALL_VALID | gdal.GMF_NODATA)):
        valid &= band.GetMaskBand().ReadAsArray()[selection] != 0
    scale = band.GetScale()
    degree_units = band.GetUnitType().casefold() in ('degree', 'degrees', 'deg', '°')
    legacy_centidegrees = scale == .01 or (scale is None and not degree_units and raw.dtype.kind in 'iu')
    if azimuth and legacy_centidegrees and raw.dtype == np.int16:
        # Old signed exports clipped observing azimuth at 327.67°.
        valid &= samples != np.iinfo(np.int16).max
    angle = samples.astype(np.float32)
    if legacy_centidegrees:
        angle /= 100.
    elif scale is not None:
        angle *= scale
    offset = band.GetOffset()
    if offset is not None:
        angle += offset
    return np.where(valid, angle, np.float32(np.nan))


def _unit_vectors(latitude, longitude):
    phi, lam = np.deg2rad(latitude), np.deg2rad(longitude)
    cos_phi = np.cos(phi)
    return np.column_stack((cos_phi * np.cos(lam), cos_phi * np.sin(lam), np.sin(phi)))


def nadir_to_oblique(nadir_lat, nadir_lon, oblique_lat, oblique_lon, max_distance_km=2.0):
    """Map each oblique pixel to the nearest nadir geolocation within a distance limit.

    Returns nadir (row, column) and great-circle distance arrays on the oblique
    grid. An unmatched pixel has distance inf and placeholder indices (0, 0).
    """
    nadir_lat, nadir_lon, oblique_lat, oblique_lon = map(
        np.asarray, (nadir_lat, nadir_lon, oblique_lat, oblique_lon)
    )
    if (nadir_lat.ndim != 2 or oblique_lat.ndim != 2 or nadir_lat.shape != nadir_lon.shape
            or oblique_lat.shape != oblique_lon.shape):
        raise ValueError('Each SLSTR view must have matching 2D latitude and longitude arrays')
    if not np.isfinite(max_distance_km) or not 0 < max_distance_km <= np.pi * EARTH_RADIUS_KM:
        raise ValueError('Invalid SLSTR view match distance limit')

    def valid_coordinates(lat, lon):
        return (np.abs(lat) <= 90.) & (np.abs(lon) <= 180.)

    source = valid_coordinates(nadir_lat, nadir_lon)
    target = valid_coordinates(oblique_lat, oblique_lon)
    rows = np.zeros(oblique_lat.shape, dtype=np.int32)
    cols = np.zeros_like(rows)
    distance_km = np.full(oblique_lat.shape, np.inf)
    if not source.any() or not target.any():
        return rows, cols, distance_km

    tree = cKDTree(_unit_vectors(nadir_lat[source], nadir_lon[source]))
    target_idx = np.flatnonzero(target)
    chord_limit = 2. * np.sin(max_distance_km / (2. * EARTH_RADIUS_KM))
    chord, neighbors = tree.query(_unit_vectors(oblique_lat[target], oblique_lon[target]),
                                  distance_upper_bound=np.nextafter(chord_limit, np.inf))
    matched = np.isfinite(chord)
    target_idx = target_idx[matched]
    source_idx = np.flatnonzero(source)[neighbors[matched]]
    rows.flat[target_idx], cols.flat[target_idx] = np.unravel_index(source_idx, source.shape)
    distance_km.flat[target_idx] = 2. * EARTH_RADIUS_KM * np.arcsin(np.minimum(1., chord[matched] * .5))
    return rows, cols, distance_km
