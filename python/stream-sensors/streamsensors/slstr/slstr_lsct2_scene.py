#!/usr/bin/env python3
"""Retrieve scene-first SLSTR soil and vegetation temperatures.

Nadir observations are matched by geolocation to the oblique grid. The
historical 5x5 radiance model is fitted only to paired valid observations.
Ill-conditioned fits and nonphysical temperatures are screened.

Output layout matches the existing products:
``<root>/<year>/lsct/<scene>/lsct2.tif`` (soil and vegetation in kelvin,
float32 with 0 as NoData). ``LSCT2_FIT_QA`` records scene-level fit diagnostics.
Empty scenes get a ``_no_valid_pixel.json`` marker.
Both cloud masks are required by default. ``--allow-single-cloud`` opts into
using a single readable mask and marks the resulting TIFF and report.

"""
from __future__ import annotations

import argparse
import builtins
import json
import os
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import date
from pathlib import Path

import numpy as np

from osgeo import gdal
import h5py
from streamcore.files import read_txt_array
from streaminv.lsct import cal_fvc_from_lai
from streamcore.radiometry import planck
from streamsensors.spatial import geo2imagexy, lonlat2geo
from streamsensors.slstr import slstr_lsct2_v2_0 as v20
from streamsensors.slstr import slstr_lsct2_v2_1 as v21
from streamsensors.slstr import slstr_lsct2_v2_2 as v22
from streamsensors.slstr.slstr_lsct2_v2_0 import MAX_WINDOW_CONDITION, TEMPERATURE_RANGE_K, WL
from streamsensors.slstr.slstr_scene_skip import is_useless, load_scene_skip
from streamsensors.slstr.swath import (
    decode_swath_coordinate,
    nadir_to_oblique,
    read_swath_angle,
    read_swath_coordinates,
)


# honor <scene_root>/_skip/<year>.json written by slstr_scene_coverage.py
SKIP_MARKED_SCENES = True

# written next to a scene whose inversion found no valid pixel, so the scene is
# not rediscovered (and recomputed) on every later run
EMPTY_MARKER = "_no_valid_pixel.json"
RETRIEVAL_VERSION = 2
DEFAULT_METHOD_VERSION = "2.0"
METHOD_SOLVERS = {"2.0": v20.fit_swath, "2.1": v21.fit_swath, "2.2": v22.fit_swath}
CLASSIFIED_EMPTY_REASONS = {
    "water", "non_land", "low_lai", "cloud", "invalid_thermal", "regression", "unreadable_paired_geolocation",
}
TYPE_REF = "base/type/type_world_1000.tif"

LAI_MIN = 0.05
MAX_MATCH_DISTANCE_KM = 2.0

# Legacy experiments import this name for the window-only solution.
_window_temperatures = v20.fit_swath

_STATE: dict = {}


def has_classified_empty_marker(path: Path, method_version: str = DEFAULT_METHOD_VERSION) -> bool:
    """Only cache empty results from this retrieval and cloud-mask mode."""
    if not path.is_file():
        return False
    try:
        marker = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    if not isinstance(marker, dict):
        return False
    reason = marker.get("reason")
    return (marker.get("retrieval_version") == RETRIEVAL_VERSION
            and marker.get("method_version", DEFAULT_METHOD_VERSION) == method_version
            and isinstance(reason, str) and reason in CLASSIFIED_EMPTY_REASONS
            and not marker.get("allow_single_cloud"))


def doy4(year: int, day: date) -> int:
    return (((day - date(year, 1, 1)).days + 1) // 4) * 4 + 1


def lai_file(year: int, day: date) -> Path | None:
    d4 = doy4(year, day)
    for root in _STATE.get("lai_roots", ()):
        for name in (f"LAI_{year}{d4:03d}.h5", f"lai_{year}{d4:03d}.h5"):
            path = Path(root) / str(year) / name
            if path.is_file():
                return path
    return None


def coverage_scenes(path: Path, year: int) -> set[str]:
    """Read scene names for one year from a SLSTR case coverage list."""
    records = json.loads(path.read_text(encoding="utf-8-sig"))
    names = {row["scene"] for row in records if row["year"] == year}
    if not names:
        raise ValueError(f"{path}: no candidate scenes for {year}")
    return names


def discover(root: Path, out_root: Path, out_layer: str, year: int, skip_scenes: set[str],
             only_days: set[str] | None = None,
             cloud_fallback_only: bool = False,
             allow_single_cloud: bool = False,
             eligible_scenes: set[str] | None = None,
             method_version: str = DEFAULT_METHOD_VERSION) -> dict[str, list[str]]:
    """Scenes with an LST result but without an LSCT2 output, grouped by day."""
    lst_dir = root / str(year) / "lst"
    lsct_dir = out_root / str(year) / out_layer
    tif_dir = root / str(year) / "tif"
    by_day: dict[str, list[str]] = defaultdict(list)
    if not lst_dir.is_dir():
        return by_day
    # LSCT2 is written on the oblique footprint.
    no_land = load_scene_skip(root, year) if SKIP_MARKED_SCENES else {}
    with os.scandir(lst_dir) as entries:
        names = sorted(e.name for e in entries if e.is_dir(follow_symlinks=True))
    for scene in names:
        if eligible_scenes is not None and scene not in eligible_scenes:
            continue
        if not all((lst_dir / scene / f"lst_{view}.tif").is_file()
                   for view in ("nadir", "obliq")):
            continue
        if (lsct_dir / scene / "lsct2.tif").is_file() or scene in skip_scenes:
            continue
        if (not (allow_single_cloud or cloud_fallback_only)
                and has_classified_empty_marker(lsct_dir / scene / EMPTY_MARKER, method_version)):
            continue
        if is_useless(no_land, scene, ("obliq",)):
            continue
        if not all((tif_dir / scene / f"{band}_{view}.tif").is_file()
                   for view in ("nadir", "obliq") for band in ("vza", "lat", "lon")):
            continue
        if cloud_fallback_only:
            scene_tif = tif_dir / scene
            has_nadir = (scene_tif / "cloud_nadir.tif").is_file()
            has_obliq = (scene_tif / "cloud_obliq.tif").is_file()
            if has_nadir == has_obliq:
                continue
        day = scene.split("____")[1][:8]
        if only_days and day not in only_days:
            continue
        by_day[day].append(scene)
    return by_day


def load_state(emis_dir: Path, type_ref: Path,
               window: tuple[int, int, int, int]) -> dict:
    """Load only the case window of the global rasters.

    ``emis_dir``/``type_ref`` default to ``<root>/base/...`` but can be pointed
    at another disk: the heihe root has no ``base/`` of its own, its scenes are
    indexed on the same global 0.01 degree grid.
    """
    row0, row1, col0, col1 = window

    def read_window(path: Path, dtype) -> np.ndarray:
        ds = gdal.Open(str(path))
        if ds is None:
            raise OSError(f"cannot open base raster: {path}")
        data = ds.ReadAsArray(col0, row0, col1 - col0, row1 - row0)
        if data is None:
            raise OSError(f"cannot read base raster window: {path}")
        return np.asarray(data, dtype=dtype)

    emis1_s0 = read_window(
        emis_dir / "AG1km.v003.SoilEmi.MODIS.Global.001D_LSE11.tif", np.float32)
    emis1_s0 /= 1000.0
    emis2_s0 = read_window(
        emis_dir / "AG1km.v003.SoilEmi.MODIS.Global.001D_LSE12.tif", np.float32)
    emis2_s0 /= 1000.0
    ref_ds = gdal.Open(str(type_ref))
    if ref_ds is None:
        raise OSError(f"cannot open type reference: {type_ref}")
    grid_shape = (ref_ds.RasterYSize, ref_ds.RasterXSize)
    classif0 = read_window(type_ref, np.uint8)
    return dict(
        emis1_s0=emis1_s0,
        emis2_s0=emis2_s0,
        classif0=classif0,
        grid_shape=grid_shape,
        window=window,
        emis_v=read_txt_array(str(emis_dir / "IGBP_Emi.txt"), 0, 2),
        coeffs_day=read_txt_array(str(emis_dir / "Sentinel3A_SLSTR_SW_Seebor_Coef_Day.txt"), 0, 15)[:, 2:10],
        coeffs_night=read_txt_array(str(emis_dir / "Sentinel3A_SLSTR_SW_Seebor_Coef_Night.txt"), 0, 15)[:, 2:10],
    )


def _init_worker(state: dict, root: str, out_root: str, out_layer: str,
                 type_ref: str, allow_single_cloud: bool = False,
                 method_version: str = DEFAULT_METHOD_VERSION) -> None:
    _STATE.clear()
    _STATE.update(state)
    _STATE["root"] = Path(root)
    _STATE["out_root"] = Path(out_root)
    _STATE["out_layer"] = out_layer
    # loc2map() equivalent: only the geotransform of the reference raster is used
    _STATE["ref_ds"] = gdal.Open(type_ref)
    _STATE["allow_single_cloud"] = allow_single_cloud
    _STATE["method_version"] = method_version


def index_map(ref_ds, lat: np.ndarray, lon: np.ndarray):
    """Map geolocation to containing base-raster cells, in row/column order."""
    rows, cols = geo2imagexy(ref_ds, *lonlat2geo(ref_ds, lat, lon))
    return tuple(np.floor(np.where(np.isfinite(values), values, -1)).astype(np.intp)
                 for values in (rows, cols))


def _read_band(path: Path, shape: tuple[int, int]) -> np.ndarray:
    dataset = gdal.Open(str(path))
    if dataset is None or dataset.RasterCount != 1:
        raise OSError(f"cannot read a single raster band: {path}")
    band = dataset.GetRasterBand(1)
    data = band.ReadAsArray()
    if data is None or data.shape != shape:
        raise ValueError(f"raster shape must match native {shape} geolocation: {path}")
    nodata = band.GetNoDataValue()
    return data if nodata is None else np.where(data == nodata, np.nan, data)


def read_cloud(path: Path, shape: tuple[int, int]) -> np.ndarray | None:
    """Read a native clear-sky mask, or report it unavailable."""
    if not path.is_file():
        return None
    try:
        cloud = _read_band(path, shape)
    except (OSError, RuntimeError, ValueError):
        return None
    if not np.any(np.isfinite(cloud)):
        return None
    return cloud == 0


def scene_window(root: Path, year: int, by_day: dict[str, list[str]],
                 days: list[str], type_ref: Path, bounds=None) -> tuple[int, int, int, int]:
    """Return the requested auxiliary window or infer it from both native views."""
    ref_ds = gdal.Open(str(type_ref))
    if ref_ds is None:
        raise OSError(f"cannot open type reference: {type_ref}")
    nrow, ncol = ref_ds.RasterYSize, ref_ds.RasterXSize
    if bounds is not None:
        west, south, east, north = bounds
        rows, cols = index_map(ref_ds, np.array([south, north, south, north]),
                               np.array([west, west, east, east]))
        if np.any(rows < 0) or np.any(cols < 0) or np.any(rows > nrow) or np.any(cols > ncol):
            raise ValueError("Auxiliary bounds fall outside the land-cover grid")
        return (max(0, int(rows.min()) - 1), min(nrow, int(rows.max()) + 2),
                max(0, int(cols.min()) - 1), min(ncol, int(cols.max()) + 2))
    row_min, row_max, col_min, col_max = nrow, -1, ncol, -1
    tif_root = root / str(year) / "tif"
    for day in days:
        for scene in by_day[day]:
            for view in ("nadir", "obliq"):
                try:
                    lat, lon = read_swath_coordinates(tif_root / scene, view)
                except (OSError, RuntimeError, ValueError):
                    continue  # scene worker reports the unreadable input
                valid = np.isfinite(lat) & np.isfinite(lon)
                if not np.any(valid):
                    continue
                rows, cols = index_map(ref_ds, lat[valid], lon[valid])
                valid_grid = (rows >= 0) & (rows < nrow) & (cols >= 0) & (cols < ncol)
                if not np.any(valid_grid):
                    continue
                rows, cols = rows[valid_grid], cols[valid_grid]
                row_min = min(row_min, int(rows.min()))
                row_max = max(row_max, int(rows.max()))
                col_min = min(col_min, int(cols.min()))
                col_max = max(col_max, int(cols.max()))
    if row_max < row_min or col_max < col_min:
        raise RuntimeError("could not derive a valid base-raster window from scene geolocation")
    return (max(0, row_min - 1), min(nrow, row_max + 2),
            max(0, col_min - 1), min(ncol, col_max + 2))


def _surface_fields(lat, lon, paired, lai0):
    """Sample LAI, land cover and emissivity at one view's footprint."""
    row0, row1, col0, col1 = _STATE["window"]
    rows, cols = index_map(_STATE["ref_ds"], lat[paired], lon[paired])
    inside = (rows >= row0) & (rows < row1) & (cols >= col0) & (cols < col1)
    indices = (rows[inside] - row0, cols[inside] - col0)
    sampled = np.zeros_like(paired)
    sampled[paired] = inside

    classes = np.full(paired.shape, -1, dtype=np.int16)
    classes[sampled] = _STATE["classif0"][indices]
    lai = np.full(paired.shape, np.nan)
    lai[sampled] = lai0[indices] / 1000.0
    soil = np.full(paired.shape, np.nan)
    soil[sampled] = _STATE["emis1_s0"][indices]
    leaf = np.full(paired.shape, np.nan)
    table = _STATE["emis_v"]
    known_class = (classes >= 0) & (classes < len(table))
    leaf[known_class] = table[classes[known_class], 0] / 1000.0
    return classes, lai, soil, leaf


def _view_radiance(lst, vza, lai, soil, leaf):
    """Return apparent radiance and soil/leaf weights for one native view."""
    low, high = TEMPERATURE_RANGE_K
    valid = ((lst >= low) & (lst <= high) & (vza >= 0) & (vza < 90)
             & (soil > 0) & (soil <= 1) & (leaf > 0) & (leaf <= 1)
             & (lai > LAI_MIN) & (lai <= 10))
    lst = np.where(valid, lst, np.nan)
    vza = np.where(valid, vza, np.nan)
    lai = np.where(valid, lai, np.nan)

    fvc = 1 - np.exp(-0.825 * lai * 0.5)
    scattering = (1 - soil) * leaf * 0.05 * (1 - fvc)
    emissivity = np.minimum(soil * (1 - fvc) + leaf * fvc + scattering, 0.995)
    directional_fvc = cal_fvc_from_lai(vza, lai)
    weights = np.stack(((1 - directional_fvc) * soil, directional_fvc * leaf + scattering), axis=-1)
    return planck(WL, lst) * emissivity, weights


def _write_scene_result(out_file: Path, result: np.ndarray, cloud_mode: str, fit_qa: dict,
                        method_version: str) -> None:
    _, rows, cols = result.shape
    descriptor, temp_path = tempfile.mkstemp(suffix=".tif", dir=out_file.parent)
    os.close(descriptor)
    try:
        dataset = gdal.GetDriverByName("GTiff").Create(temp_path, cols, rows, 2, gdal.GDT_Float32)
        if dataset is None:
            raise OSError(f"cannot create {out_file}")
        dataset.SetMetadataItem("LSCT2_RETRIEVAL_VERSION", str(RETRIEVAL_VERSION))
        dataset.SetMetadataItem("LSCT2_METHOD_VERSION", method_version)
        dataset.SetMetadataItem("LSCT2_FIT_QA", json.dumps(fit_qa, allow_nan=False))
        dataset.SetMetadataItem("CLOUD_MASK_MODE", cloud_mode)
        dataset.SetMetadataItem("MAX_MATCH_DISTANCE_KM", str(MAX_MATCH_DISTANCE_KM))
        dataset.SetMetadataItem("MAX_WINDOW_CONDITION", str(MAX_WINDOW_CONDITION))
        dataset.SetMetadataItem("TEMPERATURE_RANGE_K", ",".join(map(str, TEMPERATURE_RANGE_K)))
        for index, name in enumerate(("soil_temperature", "vegetation_temperature")):
            band = dataset.GetRasterBand(index + 1)
            band.SetDescription(name)
            band.SetUnitType("K")
            band.SetNoDataValue(0)
            if band.WriteArray(result[index]) not in (None, gdal.CE_None):
                raise OSError(f"cannot write band {index + 1}: {out_file}")
            band = None
        status = dataset.FlushCache()
        dataset = None
        if status not in (None, gdal.CE_None):
            raise OSError(f"cannot flush {out_file}")
        os.replace(temp_path, out_file)
    finally:
        band = None
        dataset = None
        Path(temp_path).unlink(missing_ok=True)


def lsct2_scene(scene: str, year: int, lat: np.ndarray | None, lon: np.ndarray | None,
                lai0: np.ndarray, out_file: Path, *, allow_single_cloud: bool = False,
                method_version: str = DEFAULT_METHOD_VERSION, quality_limits=None) -> str:
    """Run one version through the same scene preparation as the combined entry."""
    return lsct2_scene_versions(
        scene, year, lat, lon, lai0, {method_version: out_file},
        allow_single_cloud=allow_single_cloud, quality_limits=quality_limits,
    )[method_version]


def lsct2_scene_versions(scene, year, lat, lon, lai0, outputs, *,
                         allow_single_cloud=False, quality_limits=None, quality_counts=None, fast=False):
    """Prepare the paired swath once and write the requested version products."""
    if not outputs or outputs.keys() - METHOD_SOLVERS.keys():
        raise ValueError(f"Expected SLSTR2 output versions from {tuple(METHOD_SOLVERS)}")
    if len(set(outputs.values())) != len(outputs):
        raise ValueError("Each method requires a separate output file")
    prepared = _prepare_scene(scene, year, lat, lon, lai0, allow_single_cloud)
    if isinstance(prepared, str):
        return dict.fromkeys(outputs, prepared)
    radiance, weights, valid, nadir, lst, cloud_mode = prepared
    statuses = {}

    def write(version, product):
        result, fit_qa = product
        if quality_counts is not None:
            quality_counts[version] = {name: fit_qa["windows"][name] for name in
                                       ("accepted", "high_fit_rmse", "high_component_sd")}
        if not np.any(result[0]):
            statuses[version] = "no_valid_regression"
            return
        path = outputs[version]
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_scene_result(path, result, cloud_mode, fit_qa, version)
        statuses[version] = "written" if cloud_mode == "both" else "written_cloud_fallback"

    if fast:
        from streamsensors.slstr.slstr_lsct2_batch import fit_swath

        for version, product in fit_swath(radiance, weights, valid, nadir, lst, outputs, quality_limits).items():
            write(version, product)
        return statuses

    # 2.0 includes the center in its window. 2.1 and 2.2 share a held-out window
    # and center posterior but use separate finalizers and validity masks.
    if DEFAULT_METHOD_VERSION in outputs:
        write(DEFAULT_METHOD_VERSION, v20.fit_swath(
            radiance, weights, valid, lst=lst, quality_limits=quality_limits,
        ))
    center_versions = tuple(version for version in outputs if version != DEFAULT_METHOD_VERSION)
    if center_versions:
        finishes = tuple(v22.bounded_temperature if version == "2.2" else None for version in center_versions)
        products = v21.fit_swath_variants(
            radiance, weights, valid, nadir, lst, finishes, quality_limits=quality_limits,
        )
        for version, product in zip(center_versions, products, strict=True):
            if version == "2.2":
                v22.record_bound_qa(product[1])
            write(version, product)
    return statuses


def _prepare_scene(scene, year, lat, lon, lai0, allow_single_cloud):
    """Read paired radiance, native indices and ancillary fields for all methods."""
    root: Path = _STATE["root"]
    tif_dir = root / str(year) / "tif" / scene
    lst_dir = root / str(year) / "lst" / scene
    needed = [lst_dir / f"lst_{view}.tif" for view in ("nadir", "obliq")]
    needed += [tif_dir / f"vza_{view}.tif" for view in ("nadir", "obliq")]
    needed += [tif_dir / "lat_nadir.tif", tif_dir / "lon_nadir.tif"]
    if lat is None or lon is None:
        needed += [tif_dir / "lat_obliq.tif", tif_dir / "lon_obliq.tif"]
    if any(not path.is_file() for path in needed):
        return "skipped"

    lat_n, lon_n = read_swath_coordinates(tif_dir, "nadir")
    if lat is None or lon is None:
        lat_o, lon_o = read_swath_coordinates(tif_dir, "obliq")
    else:
        lat_o = decode_swath_coordinate(lat)
        lon_o = decode_swath_coordinate(lon, longitude=True)
    nadir_rows, nadir_cols, distance = nadir_to_oblique(
        lat_n, lon_n, lat_o, lon_o, max_distance_km=MAX_MATCH_DISTANCE_KM,
    )
    paired = np.isfinite(distance)
    if not np.any(paired):
        return "no_valid_geolocation"

    clear_n = read_cloud(tif_dir / "cloud_nadir.tif", lat_n.shape)
    clear_o = read_cloud(tif_dir / "cloud_obliq.tif", lat_o.shape)
    if clear_n is not None and clear_o is not None:
        clear = clear_n[nadir_rows, nadir_cols] & clear_o
        cloud_mode = "both"
    elif allow_single_cloud and (clear_n is not None or clear_o is not None):
        clear = clear_o if clear_n is None else clear_n[nadir_rows, nadir_cols]
        cloud_mode = "obliq_only" if clear_n is None else "nadir_only"
    else:
        return "no_valid_missing_cloud"

    nadir = (nadir_rows, nadir_cols)
    classes_o, lai_o, soil_o, leaf_o = _surface_fields(lat_o, lon_o, paired, lai0)
    classes_n, lai_n, soil_n, leaf_n = _surface_fields(lat_n[nadir], lon_n[nadir], paired, lai0)
    land = paired & (classes_o > 0) & (classes_o < 17) & (classes_n > 0) & (classes_n < 17)
    if not np.any(land):
        water = (classes_o == 0) & (classes_n == 0)
        return "no_valid_water" if np.count_nonzero(water) * 2 >= paired.sum() else "no_valid_non_land"
    land_lai = land & (lai_o > LAI_MIN) & (lai_o <= 10) & (lai_n > LAI_MIN) & (lai_n <= 10)
    if not np.any(land_lai):
        return "no_valid_low_lai"

    lst_n = _read_band(lst_dir / "lst_nadir.tif", lat_n.shape)[nadir] / 100.0
    lst_o = _read_band(lst_dir / "lst_obliq.tif", lat_o.shape) / 100.0
    vza_n = read_swath_angle(tif_dir / "vza_nadir.tif", expected_shape=lat_n.shape, indices=nadir)
    vza_o = read_swath_angle(tif_dir / "vza_obliq.tif", expected_shape=lat_o.shape)
    rad_n, weights_n = _view_radiance(lst_n, vza_n, lai_n, soil_n, leaf_n)
    rad_o, weights_o = _view_radiance(lst_o, vza_o, lai_o, soil_o, leaf_o)
    candidate = land_lai & np.isfinite(rad_n) & (rad_n > 0) & np.isfinite(rad_o) & (rad_o > 0)
    if not np.any(candidate):
        return "no_valid_invalid_thermal"
    valid = candidate & clear
    if not np.any(valid):
        return "no_valid_cloud"

    radiance = np.stack((rad_n, rad_o), axis=-1)
    weights = np.stack((weights_n, weights_o), axis=-2)
    lst = np.stack((lst_n, lst_o), axis=-1)
    return radiance, weights, valid, nadir, lst, cloud_mode


def version_output_root(root, version):
    """Use the existing directory naming for each independent product."""
    return root if version == DEFAULT_METHOD_VERSION else root / ("slstr" + version.replace(".", "_"))


def process_day(task):
    """Compatibility entry point for callers running a single version."""
    day_str, scenes = task
    version = _STATE.get("method_version", DEFAULT_METHOD_VERSION)
    daily = process_day_versions((day_str, dict.fromkeys(scenes, [version])))
    return daily.get(version, _new_day_stats(day_str))


def process_day_versions(task):
    """Read the daily LAI once and solve only the products pending for each scene."""
    day_str, requests = task
    day = date(int(day_str[:4]), int(day_str[4:6]), int(day_str[6:8]))
    path = lai_file(day.year, day)
    stats = {}
    for versions in requests.values():
        for version in versions:
            if version not in stats:
                stats[version] = _new_day_stats(day_str)
            stats[version]["scenes"] += 1
    if path is None:
        for record in stats.values():
            record.update(error=f"no LAI file for {day_str}", skipped=record["scenes"])
        return stats

    # Four consecutive days can share the same ancillary composite.
    if _STATE.get("lai_path") != path:
        row0, row1, col0, col1 = _STATE["window"]
        with h5py.File(str(path), "r") as handle:
            _STATE["lai0"] = np.array(handle["/data"][row0:row1, col0:col1])
        _STATE["lai_path"] = path
    lai0 = _STATE["lai0"]
    allow_single_cloud = _STATE.get("allow_single_cloud", False)
    quality_limits = _STATE.get("quality_limits")
    directories = {version: version_output_root(_STATE["out_root"], version) / str(day.year) / _STATE["out_layer"]
                   for version in stats}
    for scene, versions in requests.items():
        outputs = {version: directories[version] / scene / "lsct2.tif" for version in versions}
        if scene in _STATE.get("audited_unreadable_geolocation", ()):
            for version in versions:
                _record_scene(stats[version], scene, day.year, outputs[version], version,
                              "no_valid_unreadable_paired_geolocation", allow_single_cloud)
            continue
        quality_counts = {} if quality_limits is not None else None
        try:
            statuses = lsct2_scene_versions(scene, day.year, None, None, lai0, outputs,
                                            allow_single_cloud=allow_single_cloud,
                                            quality_limits=quality_limits, quality_counts=quality_counts,
                                            fast=_STATE.get("fast", False))
        except Exception as exc:  # noqa: BLE001
            for version in versions:
                stats[version]["error"] = f"{scene}: {exc!r}"
                stats[version]["skipped"] += 1
            continue
        for version, status in statuses.items():
            _record_scene(stats[version], scene, day.year, outputs[version], version, status, allow_single_cloud)
        if quality_counts:
            for version, counts in quality_counts.items():
                receipt = stats[version].setdefault("pixel_quality_counts", {})
                for name, count in counts.items():
                    receipt[name] = receipt.get(name, 0) + count
    return stats


def _new_day_stats(day):
    return dict(day=day, scenes=0, written=0, empty=0, skipped=0, error=None, empty_scenes=[],
                empty_reasons={}, cloud_fallback=0, cloud_fallback_scenes=[])


def _record_scene(stats, scene, year, out_file, version, status, allow_single_cloud):
    """Record a version-specific result and preserve any prior successful raster."""
    marker = out_file.with_name(EMPTY_MARKER)
    if status.startswith("written"):
        stats["written"] += 1
        try:
            marker.unlink(missing_ok=True)
        except OSError:
            pass  # the TIFF takes precedence during discovery
        if status.endswith("cloud_fallback"):
            stats["cloud_fallback"] += 1
            stats["cloud_fallback_scenes"].append(scene)
    elif status.startswith("no_valid_"):
        stats["empty"] += 1
        stats["empty_scenes"].append(scene)
        reason = status.removeprefix("no_valid_")
        stats["empty_reasons"][reason] = stats["empty_reasons"].get(reason, 0) + 1
        if out_file.is_file():
            return
        try:
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(json.dumps(
                {"scene": scene, "year": year, "reason": reason,
                 "retrieval_version": RETRIEVAL_VERSION, "method_version": version,
                 "allow_single_cloud": allow_single_cloud,
                 "classification": (
                     "audited_source_exclusion" if reason == "unreadable_paired_geolocation"
                     else "natural_or_surface_mask" if reason in {"water", "non_land", "low_lai", "cloud"}
                     else "processing_diagnostic"
                 ),
                 "written": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1))
        except OSError:
            pass
    else:
        stats["skipped"] += 1


def batch_cli(argv=None, *, default_root=None, historical_lai_roots=(), separate_output=False,
              default_method=DEFAULT_METHOD_VERSION):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=default_root, required=default_root is None)
    ap.add_argument("--out-root", type=Path, default=None, required=separate_output,
                    help="where the lsct tree is written (default: --root)")
    ap.add_argument("--out-layer", default="lsct",
                    help="year-level output directory name (default: lsct)")
    ap.add_argument("--version", choices=("2.2",), default="2.2",  # StreamStudio 2026-12-06 单一参考 single-ref-1：只保留 SLSTR2.2
                    help="SLSTR2.2 only (StreamStudio keeps a single reference): center MAP with the hard temperature gap")
    ap.add_argument("--year", type=int, default=2020)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--coverage", type=Path, help="candidate scene list from the case scan")
    ap.add_argument("--lai-root", type=Path, help="LAI directory containing year subdirectories")
    ap.add_argument("--days", nargs="*", default=None, help="only these YYYYMMDD days")
    ap.add_argument("--limit-days", type=int, default=None)
    ap.add_argument("--skip-report", type=Path, default=None,
                    help="earlier report; the scenes it found empty are skipped")
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--force-scenes", nargs="*", default=None,
                    help="process exactly these scenes (used for validation)")
    ap.add_argument("--cloud-fallback-only", action="store_true",
                    help="allow fallback and select scenes with exactly one cloud-view file present")
    ap.add_argument("--allow-single-cloud", action="store_true",
                    help="allow and flag retrievals with only one usable cloud mask")
    ap.add_argument("--emis-dir", type=Path, default=None,
                    help="soil emissivity / IGBP_Emi / Seebor coefficient directory "
                         "(default: <root>/base/emis)")
    ap.add_argument("--type-ref", type=Path, default=None,
                    help="IGBP classification on the 0.01 deg grid "
                         "(default: <root>/base/type/type_world_1000.tif)")
    ap.add_argument("--fit-quality", type=float, nargs=2, metavar=("RMSE_K", "COMPONENT_SD_K"),
                    help="reject native pixels above either limit, using a dedicated output root")
    ap.add_argument("--fast", action="store_true",
                    help="use the optional compiled batch kernel with --fit-quality")
    ap.add_argument("--aux-bounds", type=float, nargs=4, metavar=("W", "S", "E", "N"),
                    help="load auxiliary data only within these padded geographic bounds")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--all-scenes", action="store_true",
                    help="ignore the coverage skip list and read every scene")
    args = ap.parse_args(argv)
    if args.aux_bounds is not None:
        west, south, east, north = args.aux_bounds
        if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
            ap.error("Expected valid west, south, east, north auxiliary bounds")
    if args.coverage and args.force_scenes:
        ap.error("--coverage and --force-scenes are mutually exclusive")
    try:
        eligible_scenes = coverage_scenes(args.coverage, args.year) if args.coverage else None
    except (OSError, ValueError, KeyError, TypeError) as error:
        ap.error(str(error))
    global SKIP_MARKED_SCENES
    SKIP_MARKED_SCENES = not args.all_scenes
    out_root = args.out_root or args.root
    if separate_output and out_root.resolve() == args.root.resolve():
        ap.error("Use a separate output root for the case")
    quality_limits = None
    if args.fast and args.fit_quality is None:
        ap.error("--fast requires --fit-quality")
    if args.fit_quality is not None:
        if out_root.resolve() == args.root.resolve():
            ap.error("--fit-quality requires a separate --out-root")
        try:
            quality_limits = v20.FitQualityLimits(*args.fit_quality)
        except ValueError as error:
            ap.error(str(error))
    quality_policy = out_root / "_fit_quality.json"
    if quality_policy.is_file():
        if quality_limits is None or json.loads(quality_policy.read_text()) != asdict(quality_limits):
            ap.error("Use the existing output root's fit-quality limits or a new output root")
    elif quality_limits is not None and out_root.exists() and any(out_root.iterdir()):
        ap.error("--fit-quality requires a new output root")
    elif quality_limits is not None and not args.dry_run:
        out_root.mkdir(parents=True, exist_ok=True)
        quality_policy.write_text(json.dumps(asdict(quality_limits), indent=2) + "\n")
    emis_dir = args.emis_dir or (args.root / "base" / "emis")
    type_ref = args.type_ref or (args.root / TYPE_REF)
    allow_single_cloud = args.allow_single_cloud or args.cloud_fallback_only

    previous = {}
    if args.skip_report and args.skip_report.is_file():
        previous = json.loads(args.skip_report.read_text())
    versions = tuple(METHOD_SOLVERS) if args.version == "all" else (args.version,)
    roots = {version: version_output_root(out_root, version) for version in versions}

    t0 = time.time()
    by_day = defaultdict(dict)
    only_days = set(args.days) if args.days else None
    for version in versions:
        if args.force_scenes:
            pending = defaultdict(list)
            for scene in dict.fromkeys(args.force_scenes):
                pending[scene.split("____")[1][:8]].append(scene)
        else:
            if "by_version" in previous:
                prior = previous["by_version"].get(version, {})
            elif previous.get("method_version", DEFAULT_METHOD_VERSION) == version:
                prior = previous
            else:
                prior = {}
            pending = discover(args.root, roots[version], args.out_layer, args.year,
                               set(prior.get("empty_scenes", [])), only_days,
                               cloud_fallback_only=args.cloud_fallback_only,
                               allow_single_cloud=allow_single_cloud,
                               eligible_scenes=eligible_scenes, method_version=version)
        for day, scenes in pending.items():
            for scene in scenes:
                by_day[day].setdefault(scene, []).append(version)

    days = sorted(by_day)
    if args.limit_days:
        days = days[:args.limit_days]
    total = builtins.sum(len(by_day[day]) for day in days)
    print(f"{args.year}: {total} scenes for SLSTR{args.version} over {len(days)} acquisition days "
          f"({time.time() - t0:.0f}s scan)", flush=True)
    if args.dry_run or not days:
        return

    if not args.lai_root and not historical_lai_roots:
        ap.error("--lai-root is required for retrieval")

    print("loading base rasters ...", flush=True)
    t0 = time.time()
    window = scene_window(args.root, args.year, by_day, days, type_ref, args.aux_bounds)
    state = load_state(emis_dir, type_ref, window)
    state["quality_limits"] = quality_limits
    state["fast"] = args.fast
    audit_path = args.root / "_skip" / f"{args.year}.json"
    if quality_limits is not None and SKIP_MARKED_SCENES and audit_path.is_file():
        audit = json.loads(audit_path.read_text(encoding="utf-8-sig"))
        state["audited_unreadable_geolocation"] = {
            scene for scene, record in audit.get("scenes", {}).items()
            if record.get("reason") == "unreadable_inputs"
            and {"nadir", "obliq"}.intersection(record.get("useless_views") or ())
        }
    if args.fast:
        # Populate the compiled kernel cache before starting Windows workers.
        from streamsensors.slstr.slstr_lsct2_batch import fit_swath

        shape = (5, 5)
        fit_swath(np.ones((*shape, 2)), np.full((*shape, 2, 2), 0.5), np.ones(shape, dtype=bool),
                  tuple(np.indices(shape)), np.full((*shape, 2), 300.0), versions, quality_limits)
    if args.lai_root:
        state["lai_roots"] = (args.lai_root,)
    else:
        collection = "lai_2002-2020_0p01deg" if args.year <= 2020 else "lai_2021-2025_0p01deg"
        state["lai_roots"] = tuple(root / collection for root in historical_lai_roots)
    print(f"  base loaded in {time.time() - t0:.0f}s "
          f"(window {window}, type {state['classif0'].shape})", flush=True)

    tasks = [(day, by_day[day]) for day in days]
    reports = {}
    for version in versions:
        scenes = builtins.sum(version in selected for day in days for selected in by_day[day].values())
        reports[version] = dict(
            year=args.year, root=str(args.root), workers=args.workers, scenes=scenes, days=0,
            days_report=[], empty_scenes=[], empty_reasons={}, written=0, empty=0, skipped=0,
            cloud_fallback=0, cloud_fallback_scenes=[], retrieval_version=RETRIEVAL_VERSION,
            method_version=version, out_root=str(roots[version]), allow_single_cloud=allow_single_cloud,
            max_match_distance_km=MAX_MATCH_DISTANCE_KM, max_window_condition=MAX_WINDOW_CONDITION,
            temperature_range_k=TEMPERATURE_RANGE_K, started=time.strftime("%Y-%m-%dT%H:%M:%S"),
        )
        if quality_limits is not None:
            reports[version]["fit_quality_limits"] = asdict(quality_limits)
            reports[version]["compiled_batch"] = args.fast
            reports[version]["auxiliary_bounds_wsen"] = args.aux_bounds
    done = 0
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker,
                             initargs=(state, str(args.root), str(out_root),
                                       args.out_layer, str(type_ref), allow_single_cloud)) as pool:
        # Keep adjacent days in each chunk so the worker reuses the LAI composite.
        chunk_days = min(4, max(1, len(tasks) // args.workers))
        results = pool.map(process_day_versions, tasks, chunksize=chunk_days)
        for (day, requests), daily in zip(tasks, results, strict=True):
            done += len(requests)
            details = []
            for version, stats in daily.items():
                _append_day(reports[version], stats)
                line = f"{version} written={stats['written']} empty={stats['empty']} skipped={stats['skipped']}"
                if stats["error"]:
                    line += f" ERROR: {stats['error']}"
                details.append(line)
            elapsed = time.time() - t0
            eta = (total - done) * elapsed / done / 60
            print(f"  {day}: {' | '.join(details)} | {done}/{total} scenes, eta {eta:.0f} min", flush=True)

    for version, report in reports.items():
        report.update(finished=time.strftime("%Y-%m-%dT%H:%M:%S"), seconds=builtins.round(time.time() - t0, 1))
        print(f"{version}: written {report['written']}, no valid pixel {report['empty']}, skipped {report['skipped']}")
    if args.report:
        report = (dict(year=args.year, method_version="all", by_version=reports)
                  if args.version == "all" else reports[args.version])
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2))
        print("report ->", args.report)


def _append_day(report, stats):
    """Retain the existing per-version report format for independent reuse."""
    report["days"] += 1
    for name in ("written", "empty", "skipped", "cloud_fallback"):
        report[name] += stats[name]
    report["days_report"].append(
        {key: value for key, value in stats.items() if key not in ("empty_scenes", "cloud_fallback_scenes")},
    )
    report["empty_scenes"].extend(stats["empty_scenes"])
    report["cloud_fallback_scenes"].extend(stats["cloud_fallback_scenes"])
    for reason, count in stats["empty_reasons"].items():
        report["empty_reasons"][reason] = report["empty_reasons"].get(reason, 0) + count
