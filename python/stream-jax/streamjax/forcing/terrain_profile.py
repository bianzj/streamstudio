"""STREAM elevation correction and the stream-engine prescribed terrain fields."""
from typing import NamedTuple

import jax.numpy as jnp

from streamjax.core.settings import default_settings, resolve
from streamjax.flux.vapor import _tetens


class TerrainProfile(NamedTuple):
    """Corrected temperature (K) and pressure (hPa)."""
    temperature: jnp.ndarray
    pressure: jnp.ndarray


class HiStreamTerrainParameters(NamedTuple):
    """Heights are metres above scene datum. Temperature lapse rate is K/m, CO₂ excess ppm, and
    soil moisture a volume fraction.
    """
    air_enabled: bool
    soil_enabled: bool
    reference_height: float
    lapse_rate_per_m: float
    vapor_scale_height: float
    drainage_height: float
    soil_dry: float
    soil_valley: float
    soil_scale_height: float
    co2_valley_excess: float
    co2_scale_height: float


# 按地形位置记录局地温压、水汽、土壤湿度和额外 CO₂。
class HiStreamTerrainProfile(NamedTuple):
    temperature: jnp.ndarray
    pressure: jnp.ndarray
    vapor_pressure: jnp.ndarray | None
    soil_moisture: jnp.ndarray
    co2_excess: jnp.ndarray


def histream_terrain_parameters(*, settings=None):
    """Return the native TerrainEnvironment defaults as replaceable parameters."""
    s = default_settings("fe") if settings is None else settings
    terrain = s.section("param.terrain")
    return HiStreamTerrainParameters(*(terrain[name] for name in HiStreamTerrainParameters._fields))


def terrain_profile(temperature, pressure_pa, elevation_shift, *, lapse_rate=None, variant="st", settings=None,
                    vapor_pressure=None, profile=None, soil_saturation=None, ground_height=None, shader=False):
    """Correct interpolated source forcing at the pixel elevation.

    STREAM takes pixel minus source elevation [m] and corrects air temperature
    [K] and pressure [hPa] with the hypsometric law. stream-engine takes the air height
    above the scene datum [m] and leaves the meteorological pressure unchanged
    apart from Pa to hPa conversion. It additionally returns vapor pressure
    [hPa], prescribed soil moisture [fraction] and CO2 excess [ppm]. Provide
    saturation only for soil cells; their ground height may differ from the air
    sampling height. Disabled or unprescribed soil moisture is returned as -1.
    ``shader=True`` applies the GPU vapor scale-height floor.
    """
    if variant == "hs" and settings is None:
        settings = default_settings("fe")
    s = resolve(variant, settings, ("st", "hs"), "terrain_profile")
    if variant == "hs":
        profile = histream_terrain_parameters(settings=s) if profile is None else profile
        if lapse_rate is not None:
            profile = profile._replace(lapse_rate_per_m=lapse_rate)
        return _terrain_profile_hs(temperature, pressure_pa, elevation_shift, vapor_pressure, profile,
                                   soil_saturation, ground_height, shader, s)
    rate = s["param.terrain.lapse_rate_per_m"] if lapse_rate is None else lapse_rate
    return _terrain_profile_st(temperature, pressure_pa, elevation_shift, rate, s)


def _terrain_profile_st(temperature, pressure_pa, elevation_shift, lapse_rate, s):
    """Apply a positive lapse rate in K/m and hypsometric pressure correction. Input pressure is
    Pa and output pressure hPa.
    """
    shift = jnp.asarray(elevation_shift)
    corrected = jnp.asarray(temperature) - lapse_rate * shift
    pressure = jnp.asarray(pressure_pa) / 100.0 * jnp.exp(
        -s["const.gravity"] * shift / (s["const.gas_constant_dry_air"] * corrected)
    )
    return TerrainProfile(*jnp.broadcast_arrays(corrected, pressure))


# 将地形订正后的大气和土壤条件组装为局地剖面。
def _terrain_profile_hs(temperature, pressure_pa, height, vapor, p, saturation, ground_height, shader, s):
    temperature, pressure_pa, height = map(jnp.asarray, (temperature, pressure_pa, height))
    shift = height - p.reference_height
    local_temperature = jnp.where(p.air_enabled, temperature - p.lapse_rate_per_m * shift, temperature)
    if vapor is not None:
        limit = s["param.terrain.vapor_exponent_limit"]
        scale = jnp.maximum(p.vapor_scale_height, s["param.terrain.shader_vapor_scale_min"]) if shader else p.vapor_scale_height
        exponent = jnp.clip(-shift / scale, -limit, limit)
        celsius_limit = s["param.terrain.saturation_celsius_limit"]
        celsius = jnp.clip(local_temperature - s["const.kelvin"], -celsius_limit, celsius_limit)
        local_vapor = jnp.clip(jnp.asarray(vapor) * jnp.exp(exponent), 0.0, _tetens(celsius, s))
        vapor = jnp.where(p.air_enabled, local_vapor, vapor)

    soil = -1.0
    if saturation is not None:
        ground = height if ground_height is None else jnp.asarray(ground_height)
        saturation = jnp.asarray(saturation)
        loss = jnp.exp(-jnp.maximum(ground - p.drainage_height, 0.0) / p.soil_scale_height)
        prescribed = jnp.clip(p.soil_dry + (p.soil_valley - p.soil_dry) * loss, 0.0, saturation)
        valid = jnp.isfinite(saturation) & (saturation >= 0.0) & (saturation <= 1.0)
        soil = jnp.where(p.soil_enabled, jnp.where(valid, prescribed, jnp.nan), soil)

    excess = p.co2_valley_excess * jnp.exp(-jnp.maximum(height, 0.0) / p.co2_scale_height)
    local_temperature, pressure, soil, excess = jnp.broadcast_arrays(local_temperature, pressure_pa / 100.0, soil, excess)
    if vapor is not None:
        local_temperature, pressure, vapor, soil, excess = jnp.broadcast_arrays(
            local_temperature, pressure, vapor, soil, excess)
    return HiStreamTerrainProfile(local_temperature, pressure, vapor, soil, excess)
