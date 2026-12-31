"""Host-side stream-engine meteorology and incident spectral data."""
from __future__ import annotations

from calendar import isleap
from datetime import date, timedelta
from math import copysign, floor
from pathlib import Path
from typing import NamedTuple

import numpy as np

from streamjax.core.method_options import method as _method
from streamjax.core.settings import default_settings
from streamjax.forcing.shortwave_split import shortwave_split
from streamjax.forcing.solar_position import _angles_to_direction, _date_to_j2000, _histream_delta_t, _spa_angles
from streamjax.io.histream_geometry import asset_path


class HiStreamWeatherNode(NamedTuple):
    """Host weather sample. Air temperature is K, pressures hPa, wind m/s and downward fluxes W/m².
    Time is seconds since the start of the local calendar year and dt is the integration interval in
    seconds.
    """
    air_temperature: float
    pressure: float
    vapor_pressure: float
    wind: float
    co2_ppm: float
    shortwave_down: float
    longwave_down: float | None
    direct_fraction: float
    wind_direction: float
    sun_direction: np.ndarray
    dt: float
    time: float
    day_of_year: int
    soil_temperature: float | None
    soil_moisture: float | None
    reference_height: float


class HiStreamSolarSpectra(NamedTuple):
    """Shared native spectral shapes on the same 1 nm wavelength grid, before irradiance normalization.
    """
    wavelength_nm: np.ndarray
    direct: np.ndarray
    diffuse: np.ndarray


# 空字段采用缺省值，显式数值转为浮点数。
def _number(record, name, default):
    value = record.get(name)
    return default if value is None or value == "" else float(value)


def _facet_node_index(record, name, default):
    """Read a native integer index, rounding float32 values and numeric strings."""
    value = record.get(name)
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return min(max(value, -2**31), 2**31 - 1)
    try:
        number = _number(record, name, default)
    except (TypeError, ValueError):
        return default
    if not abs(number) <= np.finfo(np.float32).max:
        return default
    number = float(np.float32(number))
    return int(copysign(floor(abs(number) + 0.5), number))


# 按候选顺序查找随包资源，找不到时返回空值。
def _bundled_path(project_path, assets_root, file_name):
    project_path = Path(project_path).resolve()
    if assets_root is not None:
        root = Path(assets_root)
        candidates = [root / file_name, root / "defined" / file_name, root / "models" / "histream" / "defined" / file_name]
    else:
        candidates = []
    for parent in project_path.parents:
        candidates.extend((parent / "defined" / file_name, parent / "models" / "histream" / "defined" / file_name))
    resources = Path(__file__).resolve().parents[4] / "models" / "engine" / "resources"
    candidates.extend((resources / "histream" / file_name, resources / "shared" / file_name))
    return next((path for path in candidates if path.is_file()), None)


# 将读取的气象记录整理为浮点矩阵。
def _weather_rows(path):
    with Path(path).open(encoding="utf-8-sig") as handle:
        lines = [(i, line.partition("#")[0].strip()) for i, line in enumerate(handle, 1)]
    lines = [(i, line) for i, line in lines if line]
    if not lines:
        raise ValueError(f"{path} has no weather rows")
    declared = None
    try:
        declared = int(lines[0][1].split()[0])
    except ValueError:
        pass
    if declared is not None and declared < 1:
        raise ValueError(f"{path} weather node count must be positive")
    rows = []
    for line_number, line in lines[1:]:
        values = line.split()
        try:
            base = [float(item) for item in values[:7]]
        except ValueError as error:
            raise ValueError(f"{path}:{line_number} has invalid weather data") from error
        if len(base) != 7 or not np.isfinite(base[:6]).all() or base[3] <= 0.0 or min(base[2], base[4], base[5]) < 0.0:
            raise ValueError(f"{path}:{line_number} needs DOY, air °C, vapor hPa, pressure hPa, wind, shortwave and longwave")
        if np.isinf(base[6]) or base[6] < 0.0:
            raise ValueError(f"{path}:{line_number} has invalid downwelling longwave")
        try:
            measured = [float(item) for item in values[7:9]]
        except ValueError:
            measured = []
        if len(measured) != 2 or not np.isfinite(measured).all() or min(measured) < 0.0:
            measured = [np.nan, np.nan]
        rows.append(base + measured)
    if not rows or (declared is not None and len(rows) < declared):
        raise ValueError(f"{path} has fewer weather nodes than its header")
    return np.asarray(rows, dtype=float)


# 计算用于时间推进的各气象节点步长。
def _step_widths(meteo, start, end, step_seconds, *, facet_project, declared_end):
    if facet_project and step_seconds is None and "timeStepSeconds" in meteo:
        # The JSON writer checks the declared end. The solver separately checks
        # nonempty schedules against its normalized half-open node interval.
        values = np.asarray(meteo["timeStepSeconds"], dtype=object)
        if values.shape != (declared_end,) or not all(
            isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)
            and 1 <= v <= 86400 for v in values
        ):
            raise ValueError("FacetEB timeStepSeconds requires meteo.end numeric entries in [1, 86400] seconds")
        if values.size:
            if values.size != end:
                raise ValueError("FacetEB timeStepSeconds count differs from the effective weather end")
            return np.asarray(values[start:end], dtype=float)
    if facet_project and step_seconds is None:
        nominal = _number(meteo, "dTime", 1800.)
        return np.full(end - start, max(1., nominal) if np.isfinite(nominal) else 1800.)
    value = meteo.get("timeStepSeconds") if step_seconds is None else step_seconds
    if value is None:
        value = _number(meteo, "dTime", 1800.0)
    widths = np.asarray(value, dtype=float)
    if widths.ndim == 0:
        widths = np.full(end - start, widths)
    elif widths.shape == (end,):
        widths = widths[start:end]
    elif widths.shape != (end - start,) or step_seconds is None:
        raise ValueError("weather timestep list must cover all nodes through meteo.end; an override may cover only the selected window")
    if not np.isfinite(widths).all() or np.any(widths <= 0.0):
        raise ValueError("weather timestep widths must be finite and positive")
    return widths


def load_histream_weather(config, project_path, assets_root=None, *, weather_path=None, step_seconds=None, settings=None):
    """Read native weather rows, local solar directions and the selected node interval.

    The input clock is one-based decimal day-of-year, air temperature is °C,
    and pressure and vapor pressure are hPa. Returned temperature is Kelvin.
    Time is seconds since local January 1. NaN longwave can be handed to the
    EB driver's sky closure. Erbs uses valid measured columns 8–9 when present.

    FacetEB rounds numeric start and end values to integers, including numeric
    strings. Its timeStepSeconds array covers nodes [0, meteo.end).
    Each entry must be 1–86400 seconds, including nodes before meteo.start.
    A nonempty array must also reach the effective end, max(start + 1, end).
    With no variable steps, FacetEB uses dTime (default 1800 s, minimum 1 s).
    The Python step_seconds override accepts a positive scalar, the full
    prefix through meteo.end, or one width per selected node.
    """
    path = Path(project_path)
    meteo, light = config.get("meteo") or {}, config.get("light") or {}
    fluid = config.get("fluid") or {}
    explicit = weather_path is not None
    name = weather_path if explicit else meteo.get("path")
    if not explicit and name in (None, "", "defined/meteo.txt", "HiStream 内置气象数据"):
        source = _bundled_path(path, assets_root, "meteo.txt")
        if source is None:
            raise FileNotFoundError("stream-engine bundled meteo.txt is unavailable; give weather_path or assets_root")
    else:
        source = asset_path(name, path.parent, assets_root)
    rows = _weather_rows(source)
    s = default_settings("fe") if settings is None else settings
    facet_project = s.engine == "fe"
    if facet_project:
        start = max(0, _facet_node_index(meteo, "start", 0))
        declared_end = _facet_node_index(meteo, "end", 1)
    else:
        start = max(0, int(_number(meteo, "start", 0)))
        declared_end = int(_number(meteo, "end", 1))
    end = max(start + 1, declared_end)
    if end > len(rows):
        raise ValueError(f"weather interval [{start}, {end}) exceeds the {len(rows)} rows in {source}")
    widths = _step_widths(meteo, start, end, step_seconds, facet_project=facet_project, declared_end=declared_end)
    # Both native weather readers store the decimal day and meteorology as floats.
    times, air, vapor, pressure, wind, shortwave, longwave, measured_direct, measured_diffuse = (
        rows[start:end].astype(np.float32).astype(float).T
    )
    days = np.floor(times).astype(int)
    year = int(_number(meteo, "year", 2019))
    day_count = 366 if isleap(year) else 365
    if np.any(days < 1) or np.any(days > day_count):
        raise ValueError(f"{source} contains day-of-year outside 1–{day_count} in the requested window")
    seconds_per_day = 24.0 * s["param.solar_position.seconds_per_hour"]
    seconds = np.clip(np.floor((times - days) * seconds_per_day + 0.5), 0.0, seconds_per_day - 1.0)
    lat = np.clip(_number(meteo, "latitude", 40.0), -90.0, 90.0)
    lon = np.clip(_number(meteo, "longitude", 116.0), -180.0, 180.0)
    zone = np.clip(_number(meteo, "timezone", 8.0), -18.0, 18.0)
    first_day = date(year, 1, 1)
    dates = [first_day + timedelta(days=int(d) - 1) for d in days]
    elapsed = np.array([_date_to_j2000(day, second, zone) for day, second in zip(dates, seconds)])
    delta_t = np.array([_histream_delta_t(day) for day in dates])
    zenith, azimuth = _spa_angles(elapsed, lat, lon, 100.0, delta_t, np.maximum(100.0, pressure), air, 0.5667, xp=np)
    sun = _angles_to_direction(zenith, azimuth, np)
    # 2026-12-09 方法选项（决定 #12）：light.diffuseSplit（erbs 推荐 = 缺省：有实测直散列用实测，否则 Erbs；fixed 用
    # light.direct）；旧键 light.diffuseFractionMode 只作别名（原缺字段为 fixed）
    split = _method("diffuseSplit", light.get("diffuseSplit"), light.get("diffuseFractionMode"),
                    default=s["method.diffuseSplit"], where="light.")
    direct = np.asarray(shortwave_split(shortwave, zenith, days, variant="hs", settings=s,
                                        mode=split,
                                        fixed_direct_fraction=_number(light, "direct", 0.8),
                                        measured_direct=measured_direct, measured_diffuse=measured_diffuse).direct_fraction)
    co2 = float(np.clip(_number(meteo, "Ca", 380.0), 100.0, 2000.0))
    initial_soil = _number(meteo, "Tsold", None)
    moisture = _number(meteo, "sm", None)
    direction = _number(fluid, "windDirection", 0.0) % 360.0
    height = _number(meteo, "z", 15.0 if s.engine == "ve" else 10.0)
    return tuple(HiStreamWeatherNode(
        float(air[i] + s["const.kelvin"]), float(pressure[i]), float(vapor[i]), float(wind[i]), co2,
        float(shortwave[i]), float(longwave[i]) if np.isfinite(longwave[i]) else None, float(direct[i]),
        direction, sun[i], float(widths[i]), float((times[i] - 1.0) * seconds_per_day), int(days[i]),
        initial_soil if initial_soil is not None and initial_soil > 0.0 else None, moisture, height,
    ) for i in range(len(times)))


def load_histream_solar_spectra(project_path, assets_root=None, *, required=False):
    """Read stream-engine 400–2400 nm shortwave spectral shapes when available."""
    paths = tuple(_bundled_path(project_path, assets_root, name) for name in ("Esun_.dat", "Esky_.dat"))
    if any(path is None for path in paths):
        if required:
            raise FileNotFoundError("stream-engine incident spectra Esun_.dat and Esky_.dat are unavailable")
        return None
    wavelength = np.arange(400.0, 2401.0)
    spectra = []
    for path in paths:
        samples = np.loadtxt(path, dtype=float, max_rows=wavelength.size, ndmin=1)
        if samples.shape != wavelength.shape or not np.isfinite(samples).all() or np.any(samples < 0.0) or not np.any(samples > 0.0):
            raise ValueError(f"{path} needs at least {wavelength.size} nonnegative spectral samples")
        spectra.append(samples)
    return HiStreamSolarSpectra(wavelength, *spectra)
