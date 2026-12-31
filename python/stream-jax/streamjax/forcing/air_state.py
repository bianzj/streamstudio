"""Local wet-air density and the effective thermodynamic inputs."""
from typing import NamedTuple

import jax.numpy as jnp

from streamjax.core.settings import resolve


# 共同保存有效气温、气压和湿空气密度。
class AirState(NamedTuple):
    temperature: jnp.ndarray
    pressure: jnp.ndarray
    density: jnp.ndarray


def air_state(temperature, pressure, vapor_pressure, *, variant="fe", settings=None):
    """Compute moist-air density (kg m⁻³) from air temperature (K), total pressure (hPa) and
    vapour pressure (hPa).
    The returned T and p include the branch-specific bounds used in the density calculation.
    """
    s = resolve(variant, settings, ("fe", "ve", "st"), "air_state")
    if variant == "fe":
        return _air_state_fe(temperature, pressure, vapor_pressure, s)
    if variant == "ve":
        return _air_state_ve(temperature, pressure, vapor_pressure, s)
    return _air_state_st(temperature, pressure, vapor_pressure, s)


# 将面元分支处理过的温压和水汽压交给湿空气公式。
def _air_state_fe(temperature, pressure, vapor_pressure, s):
    t = jnp.clip(temperature, s["limit.air_temperature_min"], s["limit.air_temperature_max"])
    p = jnp.fmax(s["limit.pressure_min"], pressure)
    e = jnp.fmax(0.0, vapor_pressure)
    return _state(t, p, e, s)


# 按像元气象输入的压强口径构造空气状态。
def _air_state_st(temperature, pressure, vapor_pressure, s):
    p = jnp.maximum(pressure, s["limit.pressure_min"])
    e = jnp.maximum(vapor_pressure, 0.0)
    return _state(jnp.asarray(temperature), p, e, s)


# 体元水汽压下限为零，再计算空气密度。
def _air_state_ve(temperature, pressure, vapor_pressure, s):
    # RHOA uses node-level air inputs even when heat exchange uses local air.
    p = jnp.maximum(pressure, s["limit.pressure_min"])
    return _state(jnp.asarray(temperature), p, jnp.maximum(vapor_pressure, 0.0), s)


# 求湿空气密度并把温度、气压和密度广播到共同形状。
def _state(temperature, pressure, vapor_pressure, s):
    coefficient = s["param.air.virtual_temperature_coefficient"]
    correction = 1.0 - coefficient * vapor_pressure / pressure
    density = 100.0 * pressure * correction / (s["const.gas_constant_dry_air"] * temperature)
    return AirState(*jnp.broadcast_arrays(temperature, pressure, density))
