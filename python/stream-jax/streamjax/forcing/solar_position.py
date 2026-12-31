"""Solar direction in local Y-up scene coordinates."""
from __future__ import annotations

from math import floor

import jax.numpy as jnp

from streamjax.core.settings import default_settings, resolve
from streamjax.forcing._spa_terms import B_TERMS, L_TERMS, PE_TERMS, R_TERMS, Y_TERMS


_J2000 = 2451545.0
_DAYS_PER_CENTURY = 36525.0
_FUNDAMENTAL_ANGLES = (
    (1 / 189474., -.0019142, 445267.11148, 297.85036),
    (-1 / 300000., -.0001603, 35999.05034, 357.52772),
    (1 / 56250., .0086972, 477198.867398, 134.96298),
    (1 / 327270., -.0036825, 483202.017538, 93.27191),
    (1 / 450000., .0020708, -1934.136261, 125.04452),
)
_OBLIQUITY = (2.45, 5.79, 27.87, 7.12, -39.05, -249.67, -51.38, 1999.25, -1.55, -4680.93, 84381.448)


# 累加太阳位置周期项并还原系数表的尺度。
def _periodic_series(jme, groups, xp):
    total = 0.0
    for group in reversed(groups):
        amplitude, phase, frequency = xp.asarray(group, dtype=jme.dtype).T
        total = total * jme + xp.sum(amplitude * xp.cos(phase + jme[..., None] * frequency), axis=-1)
    return total / 1.0e8


def _spa_angles(j2000_days, latitude, longitude, elevation, delta_t, pressure, temperature, refraction, *, xp):
    """Native NREL SPA zenith and north-clockwise azimuth in degrees."""
    days = xp.asarray(j2000_days, dtype=xp.result_type(j2000_days, delta_t, float))
    jc = days / _DAYS_PER_CENTURY
    jce = (days + delta_t / 86400.0) / _DAYS_PER_CENTURY
    jme = jce / 10.0
    theta = _periodic_series(jme, L_TERMS, xp) + xp.pi
    beta = -_periodic_series(jme, B_TERMS, xp)
    radius = _periodic_series(jme, R_TERMS, xp)

    angles = xp.stack([xp.polyval(xp.asarray(p, dtype=days.dtype), jce) for p in _FUNDAMENTAL_ANGLES], axis=-1)
    phase = xp.deg2rad(angles @ xp.asarray(Y_TERMS, dtype=days.dtype).T)
    psi_a, psi_b, eps_c, eps_d = xp.asarray(PE_TERMS, dtype=days.dtype).T
    psi = xp.sum((psi_a + jce[..., None] * psi_b) * xp.sin(phase), axis=-1) / 36000000.0
    eps = xp.sum((eps_c + jce[..., None] * eps_d) * xp.cos(phase), axis=-1) / 36000000.0
    epsilon = xp.deg2rad(xp.polyval(xp.asarray(_OBLIQUITY, dtype=days.dtype), jme / 10.0) / 3600.0 + eps)
    apparent = theta + xp.deg2rad(psi - 20.4898 / (3600.0 * radius))
    alpha = xp.arctan2(xp.sin(apparent) * xp.cos(epsilon) - xp.tan(beta) * xp.sin(epsilon), xp.cos(apparent))
    declination = xp.arcsin(xp.sin(beta) * xp.cos(epsilon) + xp.cos(beta) * xp.sin(epsilon) * xp.sin(apparent))

    sidereal = (280.46061837 + 360.98564736629 * days + jc**2 * (0.000387933 - jc / 38710000.0)) % 360.0
    hour = xp.deg2rad(sidereal + psi * xp.cos(epsilon) + longitude) - alpha
    lat = xp.deg2rad(latitude)
    parallax = xp.deg2rad(8.794 / (3600.0 * radius))
    u = xp.arctan(0.99664719 * xp.tan(lat))
    height = xp.where(xp.isfinite(elevation), elevation, 0.0) / 6378140.0
    x = xp.cos(u) + height * xp.cos(lat)
    y = 0.99664719 * xp.sin(u) + height * xp.sin(lat)
    denominator = xp.cos(declination) - x * xp.sin(parallax) * xp.cos(hour)
    delta_alpha = xp.arctan2(-x * xp.sin(parallax) * xp.sin(hour), denominator)
    topocentric = xp.arctan2((xp.sin(declination) - y * xp.sin(parallax)) * xp.cos(delta_alpha), denominator)
    hour = hour - delta_alpha

    up = xp.sin(lat) * xp.sin(topocentric) + xp.cos(lat) * xp.cos(topocentric) * xp.cos(hour)
    e0 = xp.rad2deg(xp.arcsin(xp.clip(up, -1.0, 1.0)))
    above = e0 >= -(0.26667 + refraction)
    angle = xp.where(above, e0, 0.0)
    correction = (pressure / 1010.0) * (283.0 / (273.0 + xp.where(above, temperature, 0.0)))
    correction *= 1.02 / (60.0 * xp.tan(xp.deg2rad(angle + 10.3 / (angle + 5.11))))
    zenith = 90.0 - e0 - xp.where(above, correction, 0.0)
    azimuth = 180.0 + xp.rad2deg(xp.arctan2(xp.sin(hour), xp.cos(hour) * xp.sin(lat) - xp.tan(topocentric) * xp.cos(lat)))
    return zenith, azimuth % 360.0


def _angles_to_direction(zenith, azimuth, xp):
    """Map zenith and clockwise-from-north azimuth in degrees to an outward unit vector [...,
    north/up/east].
    """
    zenith, azimuth = xp.deg2rad(zenith), xp.deg2rad(azimuth)
    return xp.stack((xp.sin(zenith) * xp.cos(azimuth), xp.cos(zenith), xp.sin(zenith) * xp.sin(azimuth)), axis=-1)


def solar_spa(j2000_days, latitude_deg, longitude_deg, *, elevation=0.0, delta_t=69.0,
              pressure=0.0, temperature=15.0, refraction=0.5667):
    """Differentiable SPA direction in north, up, east order.

    Time is UT days since 2000-01-01 12:00. Use JAX float64 for modern dates
    and native precision. Angles are in degrees, height is m, pressure hPa,
    air temperature °C and delta T seconds. Zero pressure gives geometric SPA.
    Atmospheric refraction switches on near the apparent horizon.
    """
    angles = _spa_angles(j2000_days, latitude_deg, longitude_deg, elevation, delta_t, pressure, temperature,
                         refraction, xp=jnp)
    return _angles_to_direction(*angles, jnp)


def _date_to_j2000(date, second_of_day, utc_offset_hours):
    """Convert a host calendar date, seconds since local midnight and east-positive UTC offset (h)
    to UT days since J2000 noon.
    """
    year = date.year - (date.month <= 2)
    month = date.month + (12 if date.month <= 2 else 0)
    hours, remainder = divmod(second_of_day, 3600)
    minutes, seconds = divmod(remainder, 60)
    day = date.day + (hours - utc_offset_hours + (minutes + seconds / 60.0) / 60.0) / 24.0
    jd = floor(365.25 * (year + 4716.0)) + floor(30.6001 * (month + 1)) + day - 1524.5
    if jd > 2299160.0:
        century = year // 100
        jd += 2 - century + century // 4
    return jd - _J2000


# Native stream-engine Espenak–Meeus polynomials, descending powers of the scaled year.
_DELTA_T = (
    (-500, 1820, 100, (32., 0., -20.)),
    (500, 0, 100, (.0090316521, .022174192, -.1798452, -5.952053, 33.78311, -1014.41, 10583.6)),
    (1600, 1000, 100, (.0083572073, -.005050998, -.8503463, .319781, 71.23472, -556.01, 1574.2)),
    (1700, 1600, 1, (1 / 7129., -.01532, -.9808, 120.)),
    (1800, 1700, 1, (-1 / 1174000., .00013336, -.0059285, .1603, 8.83)),
    (1860, 1800, 1, (.000000000875, -.0000001699, .0000121272, -.00037436, .0041116, .0068612, -.332447, 13.72)),
    (1900, 1860, 1, (1 / 233174., -.0004473624, .01680668, -.251754, .5737, 7.62)),
    (1920, 1900, 1, (-.000197, .0061966, -.0598939, 1.494119, -2.79)),
    (1941, 1920, 1, (.0020936, -.0761, .84493, 21.2)),
    (1961, 1950, 1, (1 / 2547., -1 / 233., .407, 29.07)),
    (1986, 1975, 1, (-1 / 718., -1 / 260., 1.067, 45.45)),
    (2005, 2000, 1, (.00002373599, .000651814, .0017275, -.060374, .3345, 63.86)),
    (2050, 2000, 1, (.005589, .32217, 62.92)),
    (2150, 1820, 100, (32., 56.28, -205.724)),
    (float("inf"), 1820, 100, (32., 0., -20.)),
)


def _histream_delta_t(date):
    """Evaluate the native monthly estimate of TT minus UT, in seconds, for a host calendar date."""
    year_fraction = date.year + (date.month - 0.5) / 12.0
    for until, center, scale, coefficients in _DELTA_T:
        if date.year < until:
            value = 0.0
            for coefficient in coefficients:
                value = value * ((year_fraction - center) / scale) + coefficient
            return value


# 依据公历闰年规则确定当年日数。
def _gregorian_year_days(year):
    leap = (year % 4 == 0) & ((year % 100 != 0) | (year % 400 == 0))
    return 365 + leap


def solar_direction(day_of_year, local_seconds, latitude_deg, longitude_deg, utc_offset_hours=0.0, *,
                    days_in_year=365, calendar_year=None, variant="hs", settings=None):
    """NOAA fractional-year direction from local date, clock and longitude.

    The day is one-based and the clock is seconds since local midnight.
    Longitude and UTC offset are east-positive. Output axes are north,
    up and east. The result is the geometric solar direction, including
    below-horizon angles.

    Supply the local Gregorian calendar year to use the UTC year's day
    number and length when a time zone crosses New Year. When omitted,
    days_in_year supplies the fixed fractional-year period.
    """
    if settings is None and variant == "hs":
        settings = default_settings("fe")
    s = resolve(variant, settings, ("hs", "st"), "solar_direction")
    day_of_year, local_seconds, latitude_deg, longitude_deg, utc_offset_hours = map(
        jnp.asarray, (day_of_year, local_seconds, latitude_deg, longitude_deg, utc_offset_hours))
    p = s.section("param.solar_position")
    utc_hours = local_seconds / p["seconds_per_hour"] - utc_offset_hours
    day_index = day_of_year - 1
    if calendar_year is not None:
        year = jnp.asarray(calendar_year)
        local_year_days = _gregorian_year_days(year)
        previous_year = utc_hours < -24.0 * day_index
        next_year = utc_hours >= 24.0 * (local_year_days - day_index)
        utc_year = year + jnp.where(previous_year, -1, jnp.where(next_year, 1, 0))
        days_in_year = _gregorian_year_days(utc_year)
        day_index = day_index + jnp.where(previous_year, days_in_year, 0) - jnp.where(next_year, local_year_days, 0)
    gamma = (2 * jnp.pi / days_in_year) * (day_index + (utc_hours - 12) / 24)
    c1, s1 = jnp.cos(gamma), jnp.sin(gamma)
    c2, s2 = jnp.cos(2 * gamma), jnp.sin(2 * gamma)
    c3, s3 = jnp.cos(3 * gamma), jnp.sin(3 * gamma)
    constant, a, b, c, d = p["equation_of_time"]
    equation = p["equation_minutes"] * (constant + a * c1 + b * s1 + c * c2 + d * s2)
    constant, a, b, c, d, e, f = p["declination"]
    declination = constant + a * c1 + b * s1 + c * c2 + d * s2 + e * c3 + f * s3
    hour_angle = jnp.deg2rad((utc_hours - 12) * 15 + equation / 4 + longitude_deg)
    latitude = jnp.deg2rad(latitude_deg)
    meridional = jnp.cos(declination) * jnp.cos(hour_angle)
    vertical = jnp.sin(declination)
    north = jnp.cos(latitude) * vertical - jnp.sin(latitude) * meridional
    up = jnp.sin(latitude) * vertical + jnp.cos(latitude) * meridional
    east = -jnp.cos(declination) * jnp.sin(hour_angle)
    return jnp.stack(jnp.broadcast_arrays(north, up, east), axis=-1)
