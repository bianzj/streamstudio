"""Validate solar directions against the current native NOAA and SPA paths."""

from calendar import isleap
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import os
from pathlib import Path
import shlex
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from streamjax.forcing.solar_position import solar_direction
from streamjax.io.stream_project import geometric_solar_angles


ENGINE = Path(__file__).resolve().parents[4] / "models" / "engine"
SITES = (
    (39.9, 116.4, 8.0),     # Beijing
    (-23.55, -46.63, -3.0), # São Paulo
    (69.65, 18.96, 1.0),    # Tromsø
    (0.0, 0.0, 0.0),        # Equator
    (27.72, 85.32, 5.75),   # Kathmandu
    (47.56, -52.71, -3.5),  # St John's
    (1.87, -157.4, 14.0),   # Kiritimati
)


# 在太阳方向测试期间启用双精度。
@pytest.fixture(scope="module", autouse=True)
def double_precision():
    with jax.experimental.enable_x64():
        yield


# 构建原生 NOAA 与 SPA 对照程序。
@pytest.fixture(scope="module")
def native(tmp_path_factory):
    build = tmp_path_factory.mktemp("native-solar")
    binary = build / "solar_reference"
    spa = (ENGINE / "shared/imaging/physics/spa.cpp").read_text(encoding="utf-8")
    assert sha256(spa.encode()).hexdigest() == "42204af005f39486a535ea83c2e129629feb4ca09d25944e6b205c08e68f6c57"
    utils = (ENGINE / "shared/histream/utils.cpp").read_text(encoding="utf-8")
    start = utils.index("double Utils::calculateDeltaT(")
    end = utils.index("\n}", start) + 2
    delta_t = utils[start:end]
    assert sha256(delta_t.encode()).hexdigest() == "3272ff47a5bcfc40c8fb0f5faa7c918fd8fddf3bb836dd46f37e788fd698db2a"
    delta_t = delta_t.replace("Utils::calculateDeltaT", "histreamDeltaT", 1)
    (build / "delta_t.cpp").write_text("#include <cmath>\n" + delta_t, encoding="utf-8")
    cflags = subprocess.check_output(["gdal-config", "--cflags"], text=True)
    subprocess.run([
        os.environ.get("CXX", "c++"), "-std=c++20", "-O2", "-ffunction-sections",
        "-fdata-sections", "-I", str(ENGINE), *shlex.split(cflags),
        str(Path(__file__).with_name("solar_reference.cpp")),
        str(build / "delta_t.cpp"),
        str(ENGINE / "shared/imaging/thermal_view.cpp"),
        str(ENGINE / "shared/imaging/physics/spa.cpp"),
        str(ENGINE / "shared/io/utc.cpp"),
        str(ENGINE / "pixeleb/forcing/pixel_forcing.cpp"),
        "-Wl,--gc-sections", "-o", str(binary),
    ], check=True)

    # 执行日历样本并保留二维输出。
    def solar(samples):
        rows = "".join(f"{date.timestamp()} {lat} {lon} 100 {date.utcoffset().total_seconds() / 3600}\n"
                       for date, lat, lon in samples)
        result = subprocess.run([str(binary)], input=rows, text=True, capture_output=True, check=True)
        return np.loadtxt(result.stdout.splitlines(), ndmin=2)

    return solar


# 由时区偏移和小时数构造当地日期时间。
def _local_date(year, month, day, hour, offset):
    return datetime(year, month, day, tzinfo=timezone(timedelta(hours=offset))) + timedelta(hours=hour)


# 把日期转为年积日、日内秒数和地理输入。
def _solar_inputs(samples):
    return np.array([
        (date.timetuple().tm_yday, (date - date.replace(hour=0, minute=0, second=0)).total_seconds(),
         lat, lon, date.utcoffset().total_seconds() / 3600)
        for date, lat, lon in samples
    ]).T


# 把天顶角与方位角转成 Y 轴向上的单位方向。
def _direction(zenith, azimuth):
    zenith, azimuth = np.deg2rad([zenith, azimuth])
    return np.stack((np.sin(zenith) * np.cos(azimuth), np.cos(zenith),
                     np.sin(zenith) * np.sin(azimuth)), axis=-1)


# 从原生 NOAA 输出恢复三维方向。
def _noaa_direction(reference):
    return _direction(np.rad2deg(np.arccos(reference[:, 4])), np.rad2deg(reference[:, 5]))


# 用叉积模与点积的反正切求夹角误差，单位为度。
def _direction_error(actual, expected):
    cross = np.linalg.norm(np.cross(actual, expected), axis=-1)
    dot = np.sum(actual * expected, axis=-1)
    return np.rad2deg(np.arctan2(cross, dot))


# 汇总相对参考方向的角误差。
def _report_errors(label, actual, zenith, azimuth):
    angle = _direction_error(actual, _direction(zenith, azimuth))
    north, up, east = actual.T
    zenith_error = np.abs(np.rad2deg(np.arctan2(np.hypot(north, east), up)) - zenith)
    azimuth_error = np.abs((np.rad2deg(np.arctan2(east, north)) - azimuth + 180) % 360 - 180)
    stable_azimuth = (zenith >= 5) & (zenith <= 175)
    print(f"{label} ({angle.size} samples): direction RMSE/max "
          f"{np.sqrt(np.mean(angle**2)):.9f}/{angle.max():.9f} deg, "
          f"zenith max {zenith_error.max():.9f} deg, azimuth max {azimuth_error.max():.9f} deg "
          f"({azimuth_error[stable_azimuth].max():.9f} deg at zenith 5–175 deg)")
    return angle


# 配对返回日历样本与原生预测。
@pytest.fixture(scope="module")
def calendar_samples(native):
    dates = [(2023, 1, 1), (2023, 3, 20), (2023, 6, 21), (2023, 9, 23), (2023, 12, 31),
             (2024, 1, 1), (2024, 2, 29), (2024, 3, 20), (2024, 6, 21), (2024, 9, 22),
             (2024, 12, 21), (2024, 12, 31), (2025, 1, 1)]
    hours = (0.25, 4, 6, 8.5, 11, 12.25, 15.5, 18, 20, 23.75)
    samples = [(_local_date(*date, hour, offset), lat, lon)
               for date in dates for lat, lon, offset in SITES for hour in hours]
    return samples, native(samples)


# 检查未跨年样本的 NOAA 重采样一致性。
@pytest.mark.parametrize("variant", ["hs", "st"])
def test_noaa_matches_stream_resampling_within_same_calendar_year(calendar_samples, variant):
    samples, reference = calendar_samples
    same_year = np.array([date.year == date.astimezone(timezone.utc).year for date, _, _ in samples])
    year_days = np.array([365 + isleap(date.year) for date, _, _ in samples])
    forward = jax.jit(lambda inputs, periods: solar_direction(*inputs, days_in_year=periods, variant=variant))
    actual = np.asarray(forward(_solar_inputs(samples), year_days))
    target = _noaa_direction(reference)
    np.testing.assert_allclose(actual[same_year], target[same_year], atol=2e-12, rtol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(actual, axis=1), 1, atol=1e-14, rtol=0)
    print(f"{variant} vs native NOAA: {same_year.sum()} same-year samples, "
          f"max direction error {_direction_error(actual[same_year], target[same_year]).max():.3e} deg. "
          f"Local-year-only at {np.count_nonzero(~same_year)} UTC rollovers: "
          f"max {_direction_error(actual[~same_year], target[~same_year]).max():.9f} deg.")


# 检查显式提供年份时的日历换算。
@pytest.mark.parametrize("variant", ["hs", "st"])
def test_noaa_matches_stream_resampling_when_calendar_year_is_known(calendar_samples, variant):
    samples, reference = calendar_samples
    rollover = np.array([date.year != date.astimezone(timezone.utc).year for date, _, _ in samples])
    assert rollover.any()
    years = np.array([date.year for date, _, _ in samples])
    forward = jax.jit(lambda inputs, year: solar_direction(*inputs, calendar_year=year, variant=variant))
    actual = np.asarray(forward(_solar_inputs(samples), years))
    target = _noaa_direction(reference)
    np.testing.assert_allclose(actual, target, atol=2e-12, rtol=1e-12)
    error = _direction_error(actual, target)
    print(f"{variant} vs native NOAA: {len(samples)} calendar-aware samples, "
          f"max direction error {error.max():.3e} deg "
          f"({error[rollover].max():.3e} deg at {rollover.sum()} UTC rollovers).")


# 对比 NOAA 近似与工程 SPA 方向的原生误差。
def test_noaa_approximation_and_project_spa_against_native(calendar_samples):
    samples, reference = calendar_samples
    year_days = np.array([365 + isleap(date.year) for date, _, _ in samples])
    actual = np.asarray(solar_direction(*_solar_inputs(samples), days_in_year=year_days))
    geometric_zenith, geometric_azimuth, apparent_zenith, apparent_azimuth = reference[:, :4].T
    assert np.any(geometric_zenith > 90) and np.any(geometric_zenith < 90)
    assert np.any(np.abs(geometric_zenith - 90) < 1)
    assert np.max(geometric_zenith - apparent_zenith) > 0.25
    # Regression bounds for this sample grid, in degrees of direction separation.
    assert _report_errors("NOAA vs geometric SPA", actual, geometric_zenith, geometric_azimuth).max() < 0.55
    assert _report_errors("NOAA vs apparent SPA", actual, apparent_zenith, apparent_azimuth).max() < 0.90

    project = np.array([geometric_solar_angles(date, lat, lon, 100.) for date, lat, lon in samples])
    project_direction = _direction(*project.T)
    assert _report_errors("STREAM project vs geometric SPA", project_direction, geometric_zenith, geometric_azimuth).max() < 4e-7


# 核对 SPA 方向并以差分检查双向导数。
def test_spa_jax_direction_matches_native_and_gradients(calendar_samples):
    from streamjax.forcing.solar_position import _histream_delta_t, solar_spa

    samples, reference = calendar_samples
    jm = np.array([date.timestamp() / 86400. + 2440587.5 - 2451545. for date, _, _ in samples])
    position = np.array([(lat, lon) for _, lat, lon in samples])
    spa = jax.jit(solar_spa)
    actual = spa(jm, *position.T, elevation=100.)
    np.testing.assert_allclose(actual, _direction(*reference[:, :2].T), rtol=0, atol=7e-9)
    delta_t = np.array([_histream_delta_t(date) for date, _, _ in samples])
    apparent = spa(jm, *position.T, elevation=100., pressure=1013.25, temperature=15., delta_t=delta_t)
    np.testing.assert_allclose(apparent, _direction(*reference[:, 2:4].T), rtol=0, atol=7e-9)

    point = jnp.array([jm[323], *position[323], 100., 980., 14., 69.])

    # 将位置、气压、温度及时间参数传给 SPA。
    def direction(p):
        return solar_spa(*p[:3], elevation=p[3], pressure=p[4], temperature=p[5], delta_t=p[6], refraction=.5667)

    steps = np.array([2e-5, 1e-3, 1e-3, 10., 1e-1, 1e-2, 2.])
    delta = np.diag(steps)
    batch = jax.jit(jax.vmap(direction))
    finite = (np.asarray(batch(point + delta)) - np.asarray(batch(point - delta))).T / (2 * steps)
    for transform in (jax.jacfwd, jax.jacrev):
        np.testing.assert_allclose(transform(direction)(point), finite, atol=5e-10, rtol=1e-5)


# 对各太阳方向变体检查双向雅可比。
@pytest.mark.parametrize("variant", ["hs", "st"])
def test_jax_jacobians_match_central_differences(variant):
    points = np.array([
        [80, 43_200, 0.0, 0.0, 0.0],
        [173, 21_600, 39.9, 116.4, 8.0],
        [266, 64_800, -23.55, -46.63, -3.0],
        [1, 900, 27.72, 85.32, 5.75],
    ], dtype=float)
    forward = jax.jit(lambda q: solar_direction(*q, calendar_year=2024, variant=variant))
    step = np.array([1e-3, 1, 1e-3, 1e-3, 1e-3])
    perturbations = np.diag(step)
    evaluate = jax.vmap(forward)
    finite = np.array([
        ((evaluate(p + perturbations) - evaluate(p - perturbations)) / (2 * step[:, None])).T
        for p in points
    ])
    direct = np.asarray(jax.vmap(jax.jacfwd(forward))(points))
    reverse = np.asarray(jax.vmap(jax.jacrev(forward))(points))
    np.testing.assert_allclose(direct, finite, atol=1e-11, rtol=1e-5)
    np.testing.assert_allclose(reverse, finite, atol=1e-11, rtol=1e-5)
    print(f"{variant} forward/reverse max abs Jacobian difference "
          f"{np.max(np.abs(direct - finite)):.3e}/{np.max(np.abs(reverse - finite)):.3e} "
          f"({points.shape[0]} points, {points.shape[1]} inputs).")

# 无效气象步长必须报告配置错误。
@pytest.mark.parametrize("widths", (30, None, [30, 40, 50, 60], [.5, 10, 20],
                                    [10, 20, 86401], [np.nan, 10, 20], [True, 10, 20], ["10", 20, 30]))
def test_facet_weather_rejects_invalid_project_time_steps(tmp_path, widths):
    from streamjax.io.histream_weather import load_histream_weather

    path = tmp_path / "meteo.txt"
    path.write_text("3\n" + "150.5 20 12 1000 2 300 300\n" * 3, encoding="utf-8")
    config = {"meteo": {"start": 1, "end": 3, "timeStepSeconds": widths}}
    with pytest.raises(ValueError, match="timeStepSeconds"):
        load_histream_weather(config, tmp_path / "project.json", weather_path=path)


# 检查工程步长与调用者覆盖值的优先级。
@pytest.mark.parametrize(("override", "expected"), ((None, (1, 86400)), (7., (7, 7)),
                                                    ([7., 9.], (7, 9)), ([2., 7., 9.], (7, 9))))
def test_facet_weather_project_and_override_time_steps(tmp_path, override, expected):
    from streamjax.io.histream_weather import load_histream_weather

    path = tmp_path / "meteo.txt"
    path.write_text("3\n" + "150.5 20 12 1000 2 300 300\n" * 3, encoding="utf-8")
    config = {"meteo": {"start": 1, "end": 3, "timeStepSeconds": [30, 1, 86400]}}
    rows = load_histream_weather(config, tmp_path / "project.json", weather_path=path, step_seconds=override)
    assert tuple(row.dt for row in rows) == expected


# 核查单个气象节点使用的标称时长。
@pytest.mark.parametrize(("meteo", "override", "expected"), [
    ({"start": 2}, None, 1800.),
    ({"dTime": -3}, None, 1.), ({"dTime": 0}, None, 1.), ({"dTime": .5}, None, 1.),
    ({"dTime": "inf"}, None, 1800.),
    ({"dTime": 20}, None, 20.), ({"dTime": 20}, .5, .5),
    ({"start": 2, "end": 0, "timeStepSeconds": [], "dTime": 30}, None, 30.),
])
def test_facet_weather_nominal_step(tmp_path, meteo, override, expected):
    from streamjax.io.histream_weather import load_histream_weather

    path = tmp_path / "meteo.txt"
    path.write_text("3\n" + "150.5 20 12 1000 2 300 300\n" * 3, encoding="utf-8")
    rows = load_histream_weather({"meteo": meteo}, tmp_path / "project.json", weather_path=path,
                                 step_seconds=override)
    assert tuple(row.dt for row in rows) == (expected,)


# 声明末时刻和实际末时刻均不得越出可用范围。
@pytest.mark.parametrize("meteo", [
    {"start": 2, "end": 1, "timeStepSeconds": [3, 4, 5]},
    {"start": 2, "timeStepSeconds": [3, 4, 5]},
    {"start": 2, "end": 1, "timeStepSeconds": [3]},
    {"start": 3, "end": 1},
])
def test_facet_weather_declared_and_effective_end_must_fit(tmp_path, meteo):
    from streamjax.io.histream_weather import load_histream_weather

    path = tmp_path / "meteo.txt"
    path.write_text("3\n" + "150.5 20 12 1000 2 300 300\n" * 3, encoding="utf-8")
    with pytest.raises(ValueError, match="timeStepSeconds|exceeds"):
        load_histream_weather({"meteo": meteo}, tmp_path / "project.json", weather_path=path)


# 核实工程节点下标取整后的步长序列。
@pytest.mark.parametrize(("start", "end"), [(0.5, "2.6"), ("0.9", 2.5)])
def test_facet_weather_rounds_project_node_indices(tmp_path, start, end):
    from streamjax.io.histream_weather import load_histream_weather

    path = tmp_path / "meteo.txt"
    path.write_text("3\n" + "150.5 20 12 1000 2 300 300\n" * 3, encoding="utf-8")
    config = {"meteo": {"start": start, "end": end, "timeStepSeconds": [10, 20, 30]}}
    rows = load_histream_weather(config, tmp_path / "project.json", weather_path=path)
    assert tuple(row.dt for row in rows) == (20, 30)


# 验证 UTC 跨年时仍使用正确的公历年份。
def test_histream_weather_passes_calendar_year_at_utc_rollover(native, tmp_path):
    from streamjax.io.histream_weather import load_histream_weather

    weather = tmp_path / "meteo.txt"
    weather.write_text("1\n1.1666666666667 15 10 1013.25 2 0 300\n", encoding="utf-8")
    latitude, longitude, offset = SITES[0]
    config = {"meteo": {"year": 2024, "latitude": latitude, "longitude": longitude, "timezone": offset}}
    nodes = load_histream_weather(config, tmp_path / "project.json", weather_path=weather)
    date = _local_date(2024, 1, 1, 4, offset)
    expected = _direction(*native([(date, latitude, longitude)])[:, 2:4].T)
    np.testing.assert_allclose([nodes[0].sun_direction], expected, atol=7e-9, rtol=0)


# 核实默认气象、原生时钟精度及两条光谱的采样数。
def test_histream_default_weather_and_native_clock_precision(native, tmp_path):
    from streamjax.io.histream_weather import load_histream_solar_spectra, load_histream_weather

    sensor = {"latitude": 40., "longitude": 116., "timezone": 8.}
    config = {"meteo": {**sensor, "year": 2019, "start": 111, "end": 114},
              "light": {"direct": .72}}
    steps = (450., 900., 2700.)
    project = tmp_path / "scene.json"
    weather = load_histream_weather(config, project, step_seconds=steps)
    source = ENGINE / "resources/histream/meteo.txt"
    rows = np.loadtxt(source, skiprows=1)[111:114]
    clock = rows[:, 0].astype(np.float32).astype(float)
    midnight = datetime(2019, 1, 1, tzinfo=timezone(timedelta(hours=8)))
    seconds = np.floor((clock - np.floor(clock)) * 86400. + .5)
    samples = [(midnight + timedelta(days=int(np.floor(t)) - 1, seconds=s), 40., 116.)
               for t, s in zip(clock, seconds)]
    # The native driver uses standard pressure and 15 °C; all selected weather
    # rows are above the horizon, so compare the pressure-independent azimuth.
    actual_azimuth = np.degrees(np.arctan2([n.sun_direction[2] for n in weather],
                                          [n.sun_direction[0] for n in weather])) % 360
    np.testing.assert_allclose(actual_azimuth, native(samples)[:, 3], rtol=0, atol=2e-7)
    np.testing.assert_array_equal([n.dt for n in weather], steps)
    np.testing.assert_allclose([n.air_temperature for n in weather], rows[:, 1] + 273.15, rtol=0, atol=2e-6)
    np.testing.assert_allclose([n.direct_fraction for n in weather], .72)
    spectra = load_histream_solar_spectra(project, required=True)
    np.testing.assert_array_equal(spectra.wavelength_nm, np.arange(400., 2401.))
    assert spectra.direct.shape == spectra.diffuse.shape == (2001,)
