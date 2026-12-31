"""Soil heat storage (``storage.soil.ratio``, ``storage.soil.column``, ``storage.soil.inertia``), JAX.

Entry functions:

* :func:`ratio`    ground heat flux as a fixed fraction of net radiation, with the engine's Newton slope.
* :func:`column`   ``storage.soil.column@fe``: backward-Euler response of the 12-layer soil column (finite volumes,
  fixed bottom temperature) eliminated into a linear response to the surface temperature
  (facetphysics::soilResponse in models/engine/shared/physics/energyphysics.h).
  Layer edges: :func:`column_edges` (unified, 规范 §1.17).
* :func:`inertia`  ``storage.soil.inertia@fe``: soil method 1, the heat flux of a semi-infinite soil driven by the
  surface-temperature history, ``G = 2 Gamma / sqrt(pi dt) * sum_k dT_k (sqrt(k+1) - sqrt(k))`` with the last
  ``param.soil.history_nodes`` (8) temperatures explicit and older increments folded into ``param.soil.memory_modes`` (12)
  exponential modes as in models/engine/shared/physics/facetrtcore.cpp.
  Helpers: :func:`inertia_series` (``lax.scan`` over a node series), :func:`memory_modes` (``soilMemoryModes``),
  :func:`storage_coefficient`. ``pi`` is the engine's single-precision ``kPi`` (``const.pi_float32``).

* VoxelEB ``column`` uses the eight native depth nodes and includes surface
  half-cell storage. VoxelEB ``inertia`` uses explicit records and optional
  exponential modes in the shader's units.

The separate soil columns use a differentiable Thomas elimination on their
static grids.

2026-12-08 公式统一（规范 §1.16、§1.17）：
* 土壤热物性（选项 ``moisture``）三引擎同一个 Johansen（``ue.johansen_soil_thermal``，水的体积热容 4.186e6）；
  ``constant`` 仍是可选方法。原 st 的 ``param.soil.johansen_*`` 键已删除（常数见 ``[common.param.unified]``）。
* 深层土柱（st ``depth``、fe 方法 2、ve 方法 2）同一网格与下边界：顶层 1 cm、按 1.3 倍加厚到 3 m（17 层，
  ``ue.soil_column_layers``），下边界零通量。离散方式各引擎保留：fe 为 17 个单元中心（地表到第 1 层中心按半格导热），
  ve 为 18 个层界面节点（0 号为地表 Dirichlet，末节点半格零通量），st 为层界面节点。原 fe 12 层到 3 m 的 Dirichlet、
  ve 8 节点到 1 m 的 Dirichlet、st 到 2 m 已删除；``bottom_temperature`` 只用于初始化剖面。
* ve 土柱热容随含水量的修正改用统一的水热容 4.186e6（原 4.195e6）。
"""
from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from jax import lax

from streamjax.core.settings import resolve
from streamjax.physics import unified_exchange as ue


# 将土壤导热率和体积热容作为一组物性传递。
class SoilThermalProps(NamedTuple):
    conductivity: jnp.ndarray
    volumetric_capacity: jnp.ndarray

    # 用导热率与体积热容乘积的平方根求热惯量。
    def thermal_inertia(self):
        return jnp.sqrt(self.conductivity * self.volumetric_capacity)


def thermal_props(saturated_moisture, moisture, *, variant="st", settings=None) -> SoilThermalProps:
    """Johansen coarse-soil conductivity (W m^-1 K^-1) and heat capacity (J m^-3 K^-1), ``ue.johansen_soil_thermal``
    (the same function for st, fe and ve; 规范 §1.16)."""
    resolve(variant, settings, ("st", "fe", "ve"), "thermal_props")
    return _thermal_props_st(saturated_moisture, moisture)


# 调用共享 Johansen 公式从含水量估算土壤热物性。
def _thermal_props_st(saturated_moisture, moisture, s=None):
    return SoilThermalProps(*ue.johansen_soil_thermal(saturated_moisture, moisture, xp=jnp))


def column_layers():
    """Unified soil-column layer thicknesses (m): 1 cm × 1.3 to 3 m (规范 §1.17)."""
    return tuple(float(v) for v in ue.soil_column_layers())


def column_edges():
    """Layer interfaces (m) from the surface, len = layers + 1."""
    return tuple(float(v) for v in np.cumsum((0.0, *column_layers())))


class StreamHistory(NamedTuple):
    """Per-pixel soil carry. Temperatures (K) and intervals (s) use trailing,
    newest-first axes with independent live counts. The profile runs downward
    from the surface. overflow stays set once active history exceeds capacity.
    """

    temperatures: jnp.ndarray
    intervals: jnp.ndarray
    temperature_count: jnp.ndarray
    interval_count: jnp.ndarray
    profile: jnp.ndarray
    overflow: jnp.ndarray


def ratio(rn, *, temperature=None, emissivity=None, variant="fe", settings=None):
    """Return ground heat flux (W m-2, positive down) and its Newton temperature slope.

    STREAM requires the soil temperature (K) and the emissivity used by the energy balance. VoxelEB
    moves the ratio contribution into the Newton radiative term via
    :func:`ratio_radiative_scale` and reports zero explicit storage slope.
    """
    s = resolve(variant, settings, ("fe", "ve", "st"), "ratio")
    if variant in ("fe", "ve"):
        return _ratio_fe(rn, s)
    if temperature is None or emissivity is None:
        raise TypeError("STREAM soil ratio requires temperature and emissivity")
    return _ratio_st(rn, temperature, emissivity, s)


def ratio_radiative_scale(*, variant="ve", settings=None):
    """Multiplier on the VoxelEB Newton radiative slope for soil method 0."""
    s = resolve(variant, settings, ("ve",), "ratio_radiative_scale")
    return 1.0 - s["param.soil.ratio"]


# 面元比例法返回通量，更新斜率取零。
def _ratio_fe(rn, s):
    flux = s["param.soil.ratio"] * jnp.asarray(rn)
    return flux, jnp.zeros_like(flux)


# 返回像元比例法的土壤热通量及响应斜率。
def _ratio_st(rn, temperature, emissivity, s):
    fraction = s["param.soil.ratio"]
    flux = fraction * jnp.asarray(rn)
    slope = -fraction * 4.0 * emissivity * s["const.stefan_boltzmann"] * jnp.asarray(temperature) ** 3
    flux, slope = jnp.broadcast_arrays(flux, slope)
    return flux, slope


# ------------------------------------------------------------------------------------------------ column (method 2)
class SoilResponse(NamedTuple):
    """T_i(new) = offset_i + slope_i * T_surface(new), and the surface-to-first-cell conductance (W m-2 K-1)."""
    offset: jnp.ndarray
    slope: jnp.ndarray
    conductance: jnp.ndarray

    # 结合表层热导与首层温度响应求通量斜率。
    def flux_slope(self):
        return self.conductance * (1.0 - self.slope[0])

    def flux(self, surface):
        """Heat flux G into the soil (W m-2), positive downward."""
        return self.conductance * ((1.0 - self.slope[0]) * surface - self.offset[0])

    # 把给定表温代入各层的线性响应。
    def profile(self, surface):
        return self.offset + self.slope * surface


def column(previous, bottom_temperature, conductivity, volumetric_capacity, dt, *, variant="fe", settings=None,
           moisture=None, moisture_profile=None, saturated_moisture=1.0,
           reference_moisture=0.0) -> SoilResponse | StreamSoilResponse | VoxelSoilResponse:
    """Backward-Euler response of the unified soil column (:func:`column_edges`: 17 layers to 3 m).

    The bottom boundary is ``method.soilBottomBoundary`` (2026-12-09 方法选项，决定 #7): ``zeroFlux`` (recommended)
    or ``fixedTemperature`` (hidden; Dirichlet at 3 m = ``bottom_temperature`` in K; STREAM: None / non-finite keeps
    the previous bottom node, i.e. the spin-up initial profile).
    ``previous``: (cells,) temperature profile at the previous step (K). Positive conductivity / capacity / dt are the
    caller's responsibility (the engine throws otherwise). STREAM takes a prior profile
    including the surface boundary. VoxelEB profiles are ``[..., depth]``
    including both boundaries. It takes bulk volumetric capacity at reference
    moisture, with optional local ``moisture`` per profile or a full ``moisture_profile``.
    """
    s = resolve(variant, settings, ("fe", "ve", "st"), "column")
    fixed = _fixed_bottom(s)
    if variant == "st":
        return _column_st(previous, conductivity, volumetric_capacity, dt, s, bottom_temperature, fixed)
    if variant == "ve":
        return _column_ve(previous, bottom_temperature, conductivity, volumetric_capacity, dt,
                          moisture, moisture_profile, saturated_moisture, reference_moisture, s, fixed)
    return _column_fe(previous, bottom_temperature, conductivity, volumetric_capacity, dt, s, fixed)


def _fixed_bottom(s) -> bool:
    """2026-12-09 方法选项（决定 #7）：soilBottomBoundary = fixedTemperature（未知取值经库回退 zeroFlux）。"""
    return ue.parse_option("soilBottomBoundary", s["method.soilBottomBoundary"])[0] == ue.SOIL_BOTTOM_FIXED_TEMPERATURE


# 构造面元土柱各层的温度截距、斜率和表面热导。
def _column_fe(previous, bottom_temperature, conductivity, volumetric_capacity, dt, s, fixed=False) -> SoilResponse:
    e = column_edges()
    n = len(e) - 1
    upper, diagonal, rhs, boundary = [None] * n, [None] * n, [None] * n, [None] * n
    for i in range(n):
        width = e[i + 1] - e[i]
        up = conductivity / (0.5 * (e[i + 1] - e[i - 1]) if i else 0.5 * width)
        if i + 1 < n:
            down = conductivity / (0.5 * (e[i + 2] - e[i]))
        else:   # bottom: zero flux, or Dirichlet at 3 m half a cell below the last centre (fixedTemperature)
            down = conductivity / (0.5 * width) if fixed else 0.0
        storage = volumetric_capacity * width / dt
        diagonal[i] = storage + up + down
        upper[i] = -down if i + 1 < n else 0.0
        rhs[i] = storage * previous[i]
        if fixed and i + 1 == n:
            rhs[i] = rhs[i] + down * bottom_temperature
        boundary[i] = up if i == 0 else 0.0
        if i:
            factor = -up / diagonal[i - 1]
            diagonal[i] = diagonal[i] - factor * upper[i - 1]
            rhs[i] = rhs[i] - factor * rhs[i - 1]
            boundary[i] = boundary[i] - factor * boundary[i - 1]
    conductance = conductivity / (0.5 * (e[1] - e[0]))
    offset, slope = [None] * n, [None] * n
    for i in range(n - 1, -1, -1):
        offset[i] = (rhs[i] - (upper[i] * offset[i + 1] if i + 1 < n else 0.0)) / diagonal[i]
        slope[i] = (boundary[i] - (upper[i] * slope[i + 1] if i + 1 < n else 0.0)) / diagonal[i]
    return SoilResponse(jnp.stack(offset), jnp.stack(slope), jnp.asarray(conductance))


class VoxelSoilResponse(NamedTuple):
    """Finite-volume response using the previous surface as temperature reference."""

    offset: jnp.ndarray
    slope: jnp.ndarray
    previous_surface: jnp.ndarray
    surface_storage: jnp.ndarray
    conductance: jnp.ndarray

    # 将表层储热和向下一层的导热响应相加。
    def flux_slope(self):
        return self.surface_storage + self.conductance * (1.0 - self.slope[..., 1])

    # 按表温变化及次层偏移计算体元土柱通量。
    def flux(self, surface):
        change = surface - self.previous_surface
        return self.flux_slope() * change - self.conductance * self.offset[..., 1]

    # 相对上一表温重建各层的绝对温度。
    def profile(self, surface):
        change = jnp.asarray(surface) - self.previous_surface
        return self.previous_surface[..., None] + self.offset + self.slope * change[..., None]


# 限制体元含水比例不超过饱和含水量。
def _moisture_fraction_ve(moisture, saturated_moisture):
    return jnp.clip(moisture, 0.0, jnp.clip(saturated_moisture, 0.0, 1.0))


# 组装体元土柱对表温增量的各层响应及表层储热。
def _column_ve(previous, bottom_temperature, conductivity, volumetric_capacity, dt,
               moisture, moisture_profile, saturated_moisture, reference_moisture, s, fixed=False):
    depths = column_edges()
    n = len(depths)
    previous = jnp.asarray(previous)
    if previous.shape[-1] != n:
        raise ValueError(f"VoxelEB soil column needs {n} depth nodes")
    surface = previous[..., 0]
    bottom = jnp.asarray(bottom_temperature) - surface
    conductivity = jnp.maximum(conductivity, 0.0)
    timestep = jnp.maximum(s["limit.dt_min"], dt)
    capacity = jnp.maximum(volumetric_capacity, 0.0)[..., None]
    reference = _moisture_fraction_ve(reference_moisture, saturated_moisture)[..., None]
    if moisture_profile is None:
        local = reference if moisture is None else _moisture_fraction_ve(moisture, saturated_moisture)[..., None]
    else:
        local = _moisture_fraction_ve(moisture_profile, jnp.asarray(saturated_moisture)[..., None])
    capacity = jnp.maximum(s["limit.soil_column_capacity_min"],
                           capacity + ue.C.water_capacity * (local - reference))
    capacity = jnp.broadcast_to(capacity, jnp.broadcast_shapes(capacity.shape, previous.shape))
    zero, _ = jnp.broadcast_arrays(jnp.zeros_like(surface), bottom + conductivity + timestep + capacity[..., 0])
    p, q, unit = [zero], [zero], [jnp.ones_like(zero)]
    for k in range(1, n):
        last = k == n - 1                                   # zero-flux half cell at the bottom
        if last and fixed:
            # 2026-12-09 方法选项（决定 #7）：fixedTemperature → 3 m 节点 = 材质 Tsoil（Dirichlet，相对上一步地表温度）
            p.append(zero)
            q.append(zero + bottom)
            unit.append(zero)
            continue
        width = 0.5 * (depths[k] - depths[k - 1]) if last else 0.5 * (depths[k + 1] - depths[k - 1])
        storage = capacity[..., k] * width / timestep
        down = 0.0 if last else conductivity / (depths[k + 1] - depths[k])
        up = conductivity / (depths[k] - depths[k - 1])
        denominator = storage + down + up - up * p[-1]
        p.append(down / denominator)
        q.append((storage * (previous[..., k] - surface) + up * q[-1]) / denominator)
        unit.append(up * unit[-1] / denominator)
    del bottom
    offset, slope = [None] * n, [None] * n
    offset[-1], slope[-1] = q[-1], unit[-1]
    for k in range(n - 2, -1, -1):
        offset[k] = q[k] + p[k] * offset[k + 1]
        slope[k] = unit[k] + p[k] * slope[k + 1]
    width = depths[1] - depths[0]
    surface_storage = capacity[..., 0] * 0.5 * width / timestep
    return VoxelSoilResponse(jnp.stack(offset, axis=-1), jnp.stack(slope, axis=-1), surface,
                             surface_storage, conductivity / width)


# ------------------------------------------------------------------------------------------------ thermal inertia (method 1)
class StreamSoilResponse(NamedTuple):
    """Affine STREAM soil flux and full profile, including the surface boundary."""

    offset: jnp.ndarray
    slope: jnp.ndarray
    flux_intercept: jnp.ndarray
    temperature_slope: jnp.ndarray

    # 返回供像元牛顿更新使用的温度斜率。
    def flux_slope(self):
        return self.temperature_slope

    # 以表温乘斜率并加截距得到像元地热通量。
    def flux(self, surface):
        return self.flux_intercept + self.temperature_slope * surface

    # 在末轴展开表温，恢复各层温度。
    def profile(self, surface):
        return self.offset + self.slope * jnp.asarray(surface)[..., None]


# 从共享土柱方案获取像元分层。
def _column_layers_st(s=None):
    return column_layers()


# 整理像元各土层的厚度序列。
@lru_cache
def _layer_thickness_st(depth, width, growth, tolerance):
    if depth <= 0.0 or width <= 0.0 or growth < 1.0:
        raise ValueError("STREAM soil column requires positive depth and top thickness and growth >= 1")
    layers, total = [], 0.0
    while total + width < depth - tolerance:
        layers.append(width)
        total += width
        width *= growth
    remainder = depth - total
    if layers and remainder < layers[-1]:
        layers[-1] += remainder
    else:
        layers.append(remainder)
    return tuple(layers)


def initialize_column(surface, upper, lower, *, variant="st", settings=None):
    """STREAM soil profile (K), interpolating from the surface and the two ERA5 depth anchors."""
    s = resolve(variant, settings, ("st",), "initialize_column")
    depths = np.cumsum((0.0, *_column_layers_st(s)))
    upper_depth, lower_depth = s["param.soil.column_level1_depth"], s["param.soil.column_level2_depth"]
    surface, upper, lower = (jnp.asarray(t)[..., None] for t in (surface, upper, lower))
    top = surface + (upper - surface) * (depths / upper_depth)
    middle = upper + (lower - upper) * ((depths - upper_depth) / (lower_depth - upper_depth))
    return jnp.where(depths <= upper_depth, top, jnp.where(depths <= lower_depth, middle, lower))


# 同时构造像元温度剖面和通量的仿射响应。
def _column_st(previous, conductivity, volumetric_capacity, dt, s, bottom_temperature=None, fixed=None):
    layers = _column_layers_st(s)
    n = len(layers)
    previous = jnp.asarray(previous)
    if previous.shape[-1] == 0:
        # Cold start: no flux and the first committed profile is isothermal.
        shape = previous.shape[:-1] + (n + 1,)
        zero = jnp.zeros(previous.shape[:-1])
        return StreamSoilResponse(jnp.zeros(shape), jnp.ones(shape), zero, zero)
    if previous.shape[-1] < n + 1:
        pad = [(0, 0)] * (previous.ndim - 1) + [(0, n + 1 - previous.shape[-1])]
        previous = jnp.pad(previous, pad, mode="edge")
    if fixed is None:
        fixed = _fixed_bottom(s)
    if fixed:
        # 2026-12-09 方法选项（决定 #7）：fixedTemperature → 3 m 节点 Dirichlet：deepSoilTemperature（K，给了就用）；
        # 否则保持上一步底节点（= 起转初始剖面的底温，调用处已警告）
        held = previous[..., n]
        bottom = held if bottom_temperature is None else jnp.asarray(bottom_temperature)
        bottom = jnp.where(jnp.isfinite(bottom), bottom, held)

    dt = jnp.maximum(dt, s["limit.soil_timestep_min"])
    conductance = [conductivity / width for width in layers]
    storage = [volumetric_capacity * 0.5 * (width + below) / dt
               for width, below in zip(layers, (*layers[1:], 0.0))]
    diagonal, rhs_zero, rhs_unit, upper = [], [], [], []
    for i in range(n):
        above = conductance[i]
        below = conductance[i + 1] if i + 1 < n else 0.0
        if fixed and i == n - 1:
            diagonal.append(jnp.ones_like(storage[i] + above + previous[..., i + 1]))
            rhs_zero.append(bottom + jnp.zeros_like(previous[..., i + 1]))
            rhs_unit.append(bottom + jnp.zeros_like(previous[..., i + 1]))
            upper.append(0.0)
            continue
        diag = storage[i] + above + below
        zero = storage[i] * previous[..., i + 1]
        unit = zero + above if i == 0 else zero
        if i:
            factor = -above / diagonal[-1]
            diag -= factor * upper[-1]
            zero -= factor * rhs_zero[-1]
            unit -= factor * rhs_unit[-1]
        diagonal.append(diag)
        rhs_zero.append(zero)
        rhs_unit.append(unit)
        upper.append(-below)

    zero, unit = [None] * n, [None] * n
    zero[-1] = rhs_zero[-1] / diagonal[-1]
    unit[-1] = rhs_unit[-1] / diagonal[-1]
    for i in range(n - 2, -1, -1):
        zero[i] = (rhs_zero[i] - upper[i] * zero[i + 1]) / diagonal[i]
        unit[i] = (rhs_unit[i] - upper[i] * unit[i + 1]) / diagonal[i]
    offset = jnp.stack([jnp.zeros_like(zero[0]), *zero], axis=-1)
    response = [u - z for u, z in zip(unit, zero)]
    slope = jnp.stack([jnp.ones_like(zero[0]), *response], axis=-1)
    skin_storage = volumetric_capacity * 0.5 * layers[0] / dt
    flux_intercept = -conductance[0] * zero[0] - skin_storage * previous[..., 0]
    flux_slope = conductance[0] * (1.0 - response[0]) + skin_storage
    return StreamSoilResponse(offset, slope, flux_intercept, flux_slope)


# 记录长时热记忆各模态的权重与衰减率。
class MemoryModes(NamedTuple):
    weight: jnp.ndarray
    decay: jnp.ndarray


# PI in shared/shader/histream/global.glsl is a GLSL float literal.
_VOXEL_PI = float(np.float32(np.pi))


def storage_coefficient(specific_heat, density, conductivity, dt, *, variant="fe", settings=None):
    """Budget slope ``2 Gamma / sqrt(pi dt)`` in W m-2 K-1."""
    s = resolve(variant, settings, ("fe", "ve"), "storage_coefficient")
    if variant == "ve":
        return 2.0 * jnp.sqrt(specific_heat * density * conductivity) / jnp.sqrt(
            _VOXEL_PI * jnp.maximum(s["limit.dt_min"], dt))
    return _storage_coefficient_fe(specific_heat, density, conductivity, dt, s)


# 用热物性与时间步长计算面元半无限体储热系数。
def _storage_coefficient_fe(specific_heat, density, conductivity, dt, s):
    pi32, dt_min = s["const.pi_float32"], s["limit.dt_min"]
    return 2.0 * jnp.sqrt(jnp.maximum(0.0, specific_heat * density * conductivity)) / jnp.sqrt(pi32 * jnp.maximum(dt_min, dt))


def memory_modes(dt, explicit_nodes=None, *, variant="fe", settings=None) -> MemoryModes:
    """``soilMemoryModes``: weights and per-node decay of the exponential modes (geometric rates from
    1/``param.soil.memory_slowest_seconds`` to ``memory_fastest_factor``/(nodes dt)). ``explicit_nodes=None`` is
    ``param.soil.history_nodes``."""
    s = resolve(variant, settings, ("fe", "ve"), "memory_modes")
    if variant == "ve":
        return _memory_modes_ve(dt, explicit_nodes, s)
    return _memory_modes_fe(dt, explicit_nodes, s)


# 构建显式历史之外的尾部记忆权重与衰减项。
def _memory_modes_fe(dt, explicit_nodes, s) -> MemoryModes:
    if explicit_nodes is None:
        explicit_nodes = s["param.soil.history_nodes"]
    n_modes, pi32 = s["param.soil.memory_modes"], s["const.pi_float32"]
    dt = jnp.maximum(s["limit.dt_min"], jnp.asarray(dt, dtype=float))
    log_min = -np.log(s["param.soil.memory_slowest_seconds"])
    log_max = jnp.log(s["param.soil.memory_fastest_factor"] / (explicit_nodes * dt))
    h = (log_max - log_min) / (n_modes - 1)
    j = jnp.arange(n_modes)
    rate = jnp.exp(log_min + h * j)
    coefficient = jnp.where(j == 0, 0.5 * h + 2.0, jnp.where(j == n_modes - 1, 0.5 * h, h))
    x = rate * dt
    decay = jnp.exp(-x)
    weight = coefficient * 0.5 / jnp.sqrt(pi32 * rate) * -jnp.expm1(-x) * jnp.exp(-explicit_nodes * x) / jnp.sqrt(dt)
    return MemoryModes(weight, decay)


def _memory_modes_ve(dt, explicit_nodes, s) -> MemoryModes:
    """Native interval weights in sqrt(seconds), with mode axis last."""
    n = s["param.soil.history_nodes"] if explicit_nodes is None else explicit_nodes
    count = s["param.soil.memory_modes"]
    timestep = jnp.maximum(s["limit.dt_min"], jnp.asarray(dt))[..., None]
    log_min = -np.log(s["param.soil.memory_slowest_seconds"])
    log_max = jnp.log(s["param.soil.memory_fastest_factor"] / (n * timestep))
    step = (log_max - log_min) / (count - 1)
    index = jnp.arange(count)
    rate = jnp.exp(log_min + step * index)
    coefficient = jnp.where(index == 0, 0.5 * step + 2.0, jnp.where(index == count - 1, 0.5 * step, step))
    x = rate * timestep
    decay = jnp.exp(-x)
    weight = coefficient * 0.5 / jnp.sqrt(_VOXEL_PI * rate) * -jnp.expm1(-x) * jnp.exp(-n * x)
    return MemoryModes(weight, decay)


# 用相邻时步平方根差构造离散记忆核。
def _step_weights(n_history):
    return np.array([np.sqrt(k + 1.0) - np.sqrt(float(k)) for k in range(1, n_history)])


def inertia(temperature, history, memory=None, specific_heat=None, density=None, conductivity=None, dt=None,
            modes: MemoryModes | None = None, *, thermal_inertia=None,
            variant="fe", settings=None):
    """Compute soil heat flux G (W m-2, positive into the soil).

    ``history`` contains preceding surface temperatures, newest first.
    ``memory`` contains mode states (zero for an isothermal start or ``None``).
    STREAM returns G alone using the recorded intervals. FacetEB and VoxelEB
    return (G, budget slope, weighted temperature increment in K).
    For VoxelEB the history and mode axes are trailing. Its positive ``dt`` is
    used directly in the flux and the returned slope is the budget's floored-dt coefficient.
    """
    s = resolve(variant, settings, ("fe", "ve", "st"), "inertia")
    if variant == "st":
        if dt is None or thermal_inertia is None:
            raise TypeError("STREAM inertia requires dt and thermal_inertia")
        return _inertia_st(temperature, history, dt, thermal_inertia, s)
    if variant == "ve":
        return _inertia_ve(temperature, history, memory, specific_heat, density, conductivity, dt, modes,
                           thermal_inertia, s)
    return _inertia_fe(temperature, history, memory, specific_heat, density, conductivity, dt, modes, s)


# 返回面元热惯量通量、斜率与等效温度变化。
def _inertia_fe(temperature, history, memory, specific_heat, density, conductivity, dt, modes, s):
    slope = _storage_coefficient_fe(specific_heat, density, conductivity, dt, s)
    change = temperature - history[0] + jnp.sum((history[:-1] - history[1:]) * _step_weights(s["param.soil.history_nodes"]))
    if memory is not None:
        modes = modes if modes is not None else _memory_modes_fe(dt, None, s)
        change = change + jnp.sum(modes.weight * memory)
    return slope * change, slope, change


# 按步长平方根缩放体元热惯量响应并返回斜率。
def _inertia_ve(temperature, history, memory, specific_heat, density, conductivity, dt, modes, thermal_inertia, s):
    history = jnp.asarray(history)
    if thermal_inertia is None:
        thermal_inertia = jnp.sqrt(specific_heat * density * conductivity)
    change = temperature - history[..., 0] + jnp.sum(
        (history[..., :-1] - history[..., 1:]) * _step_weights(history.shape[-1]), axis=-1)
    if memory is not None:
        modes = _memory_modes_ve(dt, history.shape[-1], s) if modes is None else modes
        change = change + jnp.sum(modes.weight * memory, axis=-1) / jnp.sqrt(dt)
    coefficient = 2.0 * thermal_inertia / jnp.sqrt(_VOXEL_PI)
    slope = coefficient / jnp.sqrt(jnp.maximum(s["limit.dt_min"], dt))
    return coefficient * change / jnp.sqrt(dt), slope, change


# 沿时间轴加权累计温度历史并按热惯量换算通量。
def _inertia_st(temperature, history, dt, thermal_inertia, s):
    dt = jnp.maximum(dt, s["limit.soil_timestep_min"])
    t = history.temperatures
    temperature, dt, _ = jnp.broadcast_arrays(temperature, dt, history.temperature_count)
    t = jnp.broadcast_to(t, temperature.shape + (t.shape[-1],))
    intervals = jnp.broadcast_to(history.intervals, dt.shape + (t.shape[-1],))
    index = jnp.arange(t.shape[-1])
    available = jnp.concatenate((dt[..., None], intervals[..., :-1]), axis=-1)
    measured = (index > 0) & (index <= history.interval_count[..., None])
    duration = jnp.maximum(jnp.where(measured, available, dt[..., None]), s["limit.soil_timestep_min"])
    end = jnp.cumsum(duration, axis=-1)
    start = jnp.concatenate((jnp.zeros_like(end[..., :1]), end[..., :-1]), axis=-1)
    window = s["param.soil.history_seconds"]
    lag_start = jnp.sqrt(jnp.minimum(start[..., 1:], window))
    root_start = jnp.concatenate((jnp.zeros_like(start[..., :1]), lag_start), axis=-1)
    root_end = jnp.sqrt(jnp.minimum(end, window))
    newer = jnp.concatenate((jnp.asarray(temperature)[..., None], t[..., :-1]), axis=-1)
    active = index < history.temperature_count[..., None]
    weighted = jnp.where(active, (newer - t) / duration * (root_end - root_start), 0.0)
    return 2.0 * thermal_inertia / jnp.sqrt(jnp.pi) * jnp.sum(weighted, axis=-1)


def inertia_series(temperatures, specific_heat, density, conductivity, dt, full_history=True, *, variant="fe", settings=None):
    """Soil flux for a whole series of node temperatures (the first node fills the history with its own value), by ``lax.scan``.

    ``full_history=False`` drops the memory modes (explicit history only)."""
    from streamjax.storage.history import _roll_soil_history_fe

    s = resolve(variant, settings, ("fe",), "inertia_series")
    n_history, n_modes = s["param.soil.history_nodes"], s["param.soil.memory_modes"]
    temperatures = jnp.asarray(temperatures)
    modes = _memory_modes_fe(dt, None, s)

    # 推进温度队列并按完整历史开关保留或清零记忆项。
    def step(carry, T):
        history, memory = carry
        g, _, _ = _inertia_fe(T, history, memory if full_history else None, specific_heat, density, conductivity, dt, modes, s)
        history, memory = _roll_soil_history_fe(history, memory if full_history else None, T, dt, modes, s)
        return (history, memory if full_history else jnp.zeros(n_modes)), g

    init = (jnp.full(n_history, temperatures[0]), jnp.zeros(n_modes))
    return lax.scan(step, init, temperatures)[1]
