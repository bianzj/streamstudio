"""Method options of the engines and projects (module ``core.method_options``).

2026-12-09 方法选项（决定 #1–#14；docs/param-audit/method-options-decisions.md）：三引擎与 StreamJAX 用同一组键名、
取值名与默认（取值表与旧值别名只在共用库 :data:`streamjax.physics.unified_exchange.OPTIONS`，这里一律调用
``ue.parse_option``，不另写别名表）。本模块只做“工程/引擎配置 → canonical 取值”的读取：

* 新键优先；新键缺失时读旧键（旧键、旧取值只作别名，旧工程照样能打开）；两者都缺 → ``default``（缺省取
  ``defaults.toml [common.method]`` 的同名键，即推荐值）。
* 取值无效或本镜像未实现 → 回退推荐值并 ``warnings.warn``（健壮优先，不抛异常；用户规则 4）。
* defaults.toml 的方法键与工程键同名（``method.<key>``，见 :data:`SETTINGS_KEY`）；旧的 toml 键名由
  :mod:`streamjax.core.settings` 作别名读取。

The helpers are pure Python (numpy only through the library), so the io adapters can call them while preparing.
"""
from __future__ import annotations

import math
import warnings
from typing import Any

from streamjax.physics import unified_exchange as ue

__all__ = ["SETTINGS_KEY", "blank", "method", "stability", "heat_roughness", "with_methods", "deep_soil_temperature",
           "soil_emissivity_model", "soil_heat_method", "histream_project_methods", "stream_diffuse_split",
           "stream_project_methods"]

# 方法键在 defaults.toml 里的位置（[common.method] 下与工程同名的叶子键）
SETTINGS_KEY = {key: f"method.{key}" for key in ue.OPTIONS}


def blank(value: Any) -> bool:
    """A missing method value: None, an empty / blank string, or NaN."""
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    return isinstance(value, float) and math.isnan(value)


# 将方法配置警告定位到上层调用点。
def _warn(message: str) -> None:
    warnings.warn(message, UserWarning, stacklevel=3)


def method(key: str, value: Any = None, alias: Any = None, *, default: Any = None, where: str = "",
           implemented: tuple | None = None) -> str:
    """Canonical value name of method ``key``.

    ``value`` is the new key's value, ``alias`` the old key's value (old names / integer codes are parsed by
    ``ue.parse_option``). Missing both → ``default`` (a settings value or name; recommended when None). An invalid
    value falls back to the alias / default / recommended value with a warning. ``implemented`` lists the values this
    mirror implements; any other valid value falls back to the recommended value with a warning.
    """
    recommended = ue.option_recommended(key)
    if blank(default):
        fallback = recommended
    else:
        fallback, bad, _ = ue.parse_option(key, default)
        if bad:
            fallback = recommended
    if not blank(alias):
        name, bad, _ = ue.parse_option(key, alias)
        if bad:
            _warn(f"{where}{key}: old value {alias!r} is not one of {' / '.join(ue.OPTIONS[key]['names'])}; "
                  f"using {fallback}")
        else:
            fallback = name
    if blank(value):
        name = fallback
    else:
        name, bad, _ = ue.parse_option(key, value)
        if bad:
            _warn(f"{where}{key} = {value!r} is not one of {' / '.join(ue.OPTIONS[key]['names'])}; using {fallback}")
            name = fallback
    if implemented is not None and name not in implemented:
        _warn(f"{where}{key} = {name} is not implemented in StreamJAX; using {recommended}")
        name = recommended
    return name


def stability(value: Any = None, *, default: Any = None, where: str = "", prescribed: bool = False,
              prescribed_as: str = ue.STABILITY_OFF) -> str:
    """stabilityCorrection → "true" | "false" | "prescribedL" (决定 #1). Without ``prescribed`` support "prescribedL"
    becomes ``prescribed_as`` with a warning: fe/ve here have no prescribed Obukhov length → neutral (as FacetEB,
    opt-hs); STREAM → true (as the GUI's streamEnergyMethods, the recommended value)."""
    name = method("stabilityCorrection", value, default=default, where=where)
    if name == ue.STABILITY_PRESCRIBED_L and not prescribed:
        _warn(f"{where}stabilityCorrection = prescribedL: no prescribed Obukhov length here; using {prescribed_as}"
              + (" (neutral, ψ = 0)" if prescribed_as == ue.STABILITY_OFF else ""))
        return prescribed_as
    return name


def heat_roughness(method_value: Any = None, kb: Any = None, *, class_constant: Any = None, default: Any = None,
                   where: str = "") -> tuple[str, float]:
    """heatRoughnessMethod and the constant kB⁻¹ (决定 #2) → ``(name, kb)``; kb is 0 for "formula".

    A positive ``kb`` without a method key means "constant" (old projects). constant uses ``kb`` when positive,
    otherwise ``class_constant`` (class table ``heatRoughnessKbConstant``), otherwise ``kb_constant_default``
    (ln 10); values above ``kb_max`` (25) are clipped with a warning (``ue.constant_heat_roughness_kb``).
    """
    given = _positive(kb)
    name = method("heatRoughnessMethod", method_value, "constant" if given is not None and blank(method_value) else None,
                  default=default, where=where)
    if name != ue.HEAT_ROUGHNESS_CONSTANT:
        return name, 0.0
    value = given if given is not None else _positive(class_constant)
    if value is None:
        return name, float(ue.C.kb_constant_default)
    clipped, _ = ue.constant_heat_roughness_kb(value)
    clipped = float(clipped)
    if clipped != value:
        _warn(f"{where}heatRoughnessKb = {value} exceeds the limit {ue.C.kb_max}; using {clipped}")
    return name, clipped


# 仅接受有限正数，其他值交由调用方回退。
def _positive(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0.0 else None


def deep_soil_temperature(tsoil: Any, kelvin: float, fallback: Any = None, *, where: str = "") -> Any:
    """soilBottomBoundary = fixedTemperature (决定 #7): material ``Tsoil`` (°C, values > 150 are K; missing → 25 °C
    as the engines' soilset default). Outside 175–380 K → ``fallback`` (the initial surface temperature) with a
    warning, as FacetEB / VoxelEB (opt-hs)."""
    try:
        value = 25.0 if tsoil is None else float(tsoil)
    except (TypeError, ValueError):
        value = math.nan
    value = value if value > 150.0 else value + kelvin
    if math.isfinite(value) and 175.0 <= value <= 380.0:
        return value
    _warn(f"{where}Tsoil = {tsoil!r} is not a valid deep soil temperature (175–380 K); "
          "the bottom boundary uses the initial surface temperature")
    return fallback


def with_methods(settings, overrides: dict):
    """A copy of ``settings`` (``core.settings.Settings``) with resolved ``method.*`` values (and other dotted keys)."""
    from streamjax.core.settings import Settings

    if not overrides:
        return settings
    values = settings.flat()
    origins = {key: settings.origin(key) for key in values}
    for key, value in overrides.items():
        if key not in values:
            raise KeyError(f"{settings.engine}: no setting {key!r}")
        values[key] = value
        origins[key] = "project"
    return Settings(settings.engine, values, origins)


# ------------------------------------------------------------------------------------------------ HiStream projects
def soil_emissivity_model(background: dict | None, scene: dict | None = None, default: Any = None) -> str:
    """fe/ve ``scene.background.soilEmissivityModel`` (决定 #13); old ``heterogeneityEnabled`` (bool) or
    ``backgroundHeterogeneity`` (Hapke / None / Lambert) are aliases; missing → hapke."""
    background, scene = background or {}, scene or {}
    old = background.get("heterogeneityEnabled")
    if isinstance(old, bool):
        old = "hapke" if old else "constant"
    elif blank(old):
        old = background.get("backgroundHeterogeneity", scene.get("backgroundHeterogeneity"))
    elif str(old).strip().casefold() in ("true", "false"):
        old = "hapke" if str(old).strip().casefold() == "true" else "constant"
    return method("soilEmissivityModel", background.get("soilEmissivityModel"), old, default=default,
                  where="scene.background.")


def soil_heat_method(control: dict, params: dict | None = None, default: Any = None) -> str:
    """fe/ve soilHeatMethod (决定 #10): ``control.soilHeatMethod``; old ``control.soilTemperatureMethod`` and then the
    Soil material ``params.method`` (0 direct, 1 surface, 2 depth) are aliases."""
    params = params or {}
    old = control.get("soilTemperatureMethod")
    if blank(old):
        old = params.get("method")
    return method("soilHeatMethod", control.get("soilHeatMethod"), old, default=default, where="control.")


def histream_project_methods(config: dict, s, *, engine: str) -> dict:
    """Settings overrides (``method.*`` and ``param.aero.heat_roughness_kb``) of a FacetEB / VoxelEB project
    configuration (决定 #1–#7、#10–#13; material-level keys #8、#9 are read per material by the io adapters).

    Keys (opt-gui): control.stabilityCorrection、heatRoughnessMethod + heatRoughnessKb、urbanRoughnessMethod、
    longwaveFallback、skyAngularModel、canopyResistanceNetwork、soilBottomBoundary、soilHeatMethod
    （旧 soilTemperatureMethod）、photosynthesisModel（旧 vegetationTemperatureMethod）；light.diffuseSplit（旧
    diffuseFractionMode）；scene.background.soilEmissivityModel（旧 heterogeneityEnabled）。
    """
    control = config.get("control") or {}
    light = config.get("light") or {}
    scene = config.get("scene") or {}
    where = f"{engine} control."
    out = {}
    stable = stability(control.get("stabilityCorrection"), default=s["method.stabilityCorrection"], where=where)
    out["method.stabilityCorrection"] = stable == ue.STABILITY_ON
    name, kb = heat_roughness(control.get("heatRoughnessMethod"), control.get("heatRoughnessKb"),
                              default=s["method.heatRoughnessMethod"], where=where)
    out["method.heatRoughnessMethod"] = name
    out["param.aero.heat_roughness_kb"] = kb
    for key in ("urbanRoughnessMethod", "longwaveFallback", "canopyResistanceNetwork", "soilBottomBoundary"):
        out[f"method.{key}"] = method(key, control.get(key), default=s[f"method.{key}"], where=where)
    # FacetEB 的面元图像没有天空像元（引擎 facetrtcore.cpp 同样警告“无效果”）：angular 回退 isotropic 并警告；
    # VoxelEB 的相机天空像元按方向分配（radiation.voxel_rt，同 voxelrad_image.comp / sky_angular.glsl）
    out["method.skyAngularModel"] = method("skyAngularModel", control.get("skyAngularModel"),
                                           default=s["method.skyAngularModel"], where=where,
                                           implemented=(ue.SKY_ISOTROPIC,) if engine == "FacetEB" else None)
    out["method.soilHeatMethod"] = soil_heat_method(control, None, default=s["method.soilHeatMethod"])
    out["method.photosynthesisModel"] = method("photosynthesisModel", control.get("photosynthesisModel"),
                                               control.get("vegetationTemperatureMethod"),
                                               default=s["method.photosynthesisModel"], where=where,
                                               implemented=(ue.PHOTOSYNTHESIS_COLLATZ, ue.PHOTOSYNTHESIS_MD12))
    out["method.diffuseSplit"] = method("diffuseSplit", light.get("diffuseSplit"), light.get("diffuseFractionMode"),
                                        default=s["method.diffuseSplit"], where="light.")
    out["method.soilEmissivityModel"] = soil_emissivity_model(scene.get("background"), scene,
                                                              default=s["method.soilEmissivityModel"])
    return out


# ------------------------------------------------------------------------------------------------ STREAM projects
def stream_diffuse_split(energy: dict, default: Any = None) -> str:
    """STREAM ``temperature.energy.diffuseSplit`` (决定 #12); old ``diffuseFraction`` = −1 → erbs, 0–1 → fixed."""
    old = None
    fraction = energy.get("diffuseFraction")
    if not blank(fraction):
        try:
            number = float(fraction)
        except (TypeError, ValueError):
            number = math.nan
        old = "erbs" if number == -1.0 else "fixed" if 0.0 <= number <= 1.0 else None
    return method("diffuseSplit", energy.get("diffuseSplit"), old, default=default, where="temperature.energy.")


def stream_project_methods(energy: dict, s) -> dict:
    """Settings overrides of a STREAM ``temperature.energy`` block (决定 #1、#3–#7、#10–#13; class-dependent
    soilResistanceMethod / soilThermalMethod / heatRoughnessMethod are resolved per class by stream_project).

    Unimplemented values in the StreamJAX STREAM mirror fall back to the recommended value with a warning:
    photosynthesisModel = md12 (as the engine: st has no MD12) and cb6f (engine only so far). urbanRoughnessMethod is read for completeness
    (StreamJAX has no STREAM urban energy balance).
    """
    where = "temperature.energy."
    out = {"method.stabilityCorrection": stability(energy.get("stabilityCorrection"),
                                                   default=s["method.stabilityCorrection"], where=where,
                                                   prescribed_as=ue.STABILITY_ON) == ue.STABILITY_ON}
    for key in ("urbanRoughnessMethod", "longwaveFallback", "skyAngularModel", "canopyResistanceNetwork",
                "soilBottomBoundary", "soilHeatMethod", "soilEmissivityModel"):
        out[f"method.{key}"] = method(key, energy.get(key), default=s[f"method.{key}"], where=where)
    out["method.photosynthesisModel"] = method("photosynthesisModel", energy.get("photosynthesisModel"),
                                               default=s["method.photosynthesisModel"], where=where,
                                               implemented=(ue.PHOTOSYNTHESIS_COLLATZ,))
    out["method.diffuseSplit"] = stream_diffuse_split(energy, default=s["method.diffuseSplit"])
    return out
