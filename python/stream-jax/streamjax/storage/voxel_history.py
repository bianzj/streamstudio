"""VoxelEB storage preparation for a node and the history update after it."""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp

from streamjax.core.settings import Settings, resolve
from streamjax.storage import soil, sunlit_transfer as light, water_layer as water
from streamjax.storage.history import roll_soil_history


class VoxelHistory(NamedTuple):
    """Temperatures in K with final state axis (sunlit, shaded).

    Records append a newest-first sample axis for inertia and water, or a
    depth axis for the soil column. Memory appends a mode axis and stores
    temperature increments. A negative fraction disables method-1 illumination
    transfer until its first commit. Other storage branches leave that fraction unchanged.
    """

    temperature: jnp.ndarray
    sunlit_fraction: jnp.ndarray
    records: jnp.ndarray
    memory: jnp.ndarray | None


class VoxelStorage(NamedTuple):
    """Downward storage flux, budget Newton slope and radiative multiplier."""

    flux: jnp.ndarray
    slope: jnp.ndarray
    radiative_scale: jnp.ndarray


# 土柱边界、热物性和不同口径的含水量记录。
class _ColumnMaterial(NamedTuple):
    bottom: jnp.ndarray
    conductivity: jnp.ndarray
    capacity: jnp.ndarray
    moisture: jnp.ndarray
    saturated_moisture: jnp.ndarray
    reference_moisture: jnp.ndarray

    # 将记录、步长和材料物性交给体元土柱求解器。
    def response(self, records, dt, settings):
        return soil.column(records, self.bottom, self.conductivity, self.capacity, dt, variant="ve",
                           settings=settings, moisture=self.moisture, saturated_moisture=self.saturated_moisture,
                           reference_moisture=self.reference_moisture)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class PreparedVoxelHistory:
    """Storage on a fixed old history. Trial temperatures may vary freely."""

    state: VoxelHistory
    sunlit_fraction: jnp.ndarray
    dt: jnp.ndarray
    reference_temperature: jnp.ndarray
    reference_flux: jnp.ndarray
    flux_slope: jnp.ndarray
    newton_slope: jnp.ndarray
    modes: soil.MemoryModes | None
    column_material: _ColumnMaterial | None
    update: str
    settings: Settings

    # 将可变数组与静态选项拆开供 JAX 树变换使用。
    def tree_flatten(self):
        return (self.state, self.sunlit_fraction, self.dt, self.reference_temperature, self.reference_flux,
                self.flux_slope, self.newton_slope, self.modes, self.column_material), (self.update, self.settings)

    # 按字段顺序重组数组与静态参数。
    @classmethod
    def tree_unflatten(cls, auxiliary, children):
        return cls(*children, *auxiliary)

    def storage(self, temperature, rn=0.0) -> VoxelStorage:
        """Return the paired storage terms at a trial temperature and net radiation."""
        temperature = jnp.asarray(temperature)
        if self.update == "ratio":
            flux, slope = soil.ratio(jnp.broadcast_to(rn, temperature.shape), variant="ve", settings=self.settings)
            scale = soil.ratio_radiative_scale(settings=self.settings)
            return VoxelStorage(flux, slope, jnp.full(temperature.shape, scale, dtype=flux.dtype))
        if self.update == "none":
            zero = jnp.zeros_like(temperature)
            return VoxelStorage(zero, zero, jnp.ones_like(temperature))
        flux = self.reference_flux + self.flux_slope * (temperature - self.reference_temperature)
        return VoxelStorage(flux, jnp.broadcast_to(self.newton_slope, flux.shape), jnp.ones_like(flux))


def initialize_history(temperature, sunlit_fraction=-1, *, full_history=False, bottom_temperature=None,
                       variant="ve", settings=None) -> VoxelHistory:
    """Start from a uniform history or interpolate to a supplied method-2 bottom in K.

    As in the engine's initial column, the interpolation is linear in node index.
    Supply a previously saved history by constructing :class:`VoxelHistory` directly.
    """
    s = resolve(variant, settings, ("ve",), "initialize_history")
    temperature = jnp.asarray(temperature, dtype=jnp.result_type(float))
    if temperature.ndim < 1 or temperature.shape[-1] != 2:
        raise ValueError("VoxelEB temperature must end with the sunlit and shaded states")
    fraction = jnp.broadcast_to(jnp.asarray(sunlit_fraction, dtype=temperature.dtype), temperature.shape[:-1])
    n = s["param.soil.history_nodes"]
    if bottom_temperature is None:
        records = jnp.broadcast_to(temperature[..., None], temperature.shape + (n,))
    else:
        # 2026-12-08 公式统一（规范 §1.17）：方法 2 土柱为统一网格的 18 个层界面节点（零通量底），底温只用于初始剖面
        n = len(soil.column_edges())
        bottom = jnp.broadcast_to(bottom_temperature, temperature.shape[:-1])[..., None, None]
        records = temperature[..., None] + (bottom - temperature[..., None]) * jnp.linspace(0.0, 1.0, n)
    memory = (jnp.zeros(temperature.shape + (s["param.soil.memory_modes"],), dtype=temperature.dtype)
              if full_history else None)
    return VoxelHistory(temperature, fraction, records, memory)


# 将转移后的日照、阴影历史沿倒数第二轴组合。
def _transfer_records(transfer, values):
    if values is None:
        return None
    coefficients = light.SunlitTransfer(*(item[..., None] for item in transfer))
    pair = light.apply(coefficients, values[..., 0, :], values[..., 1, :], variant="ve")
    return jnp.stack(pair, axis=-2)


def prepare_history(state, sunlit_fraction, dt, *, material, soil_method=0, specific_heat=None, density=None,
                    conductivity=None, bottom_temperature=None, moisture=None, saturated_moisture=None,
                    reference_moisture=None, water_volumetric_heat_capacity=None, water_mixing_depth=None,
                    johansen=None, variant="ve", settings=None) -> PreparedVoxelHistory:
    """Evaluate a homogeneous group of voxels over the same material branch.

    Select ``vegetation``, ``soil``, ``building`` or ``water`` as a static
    material name. Material parameters and node durations broadcast over all
    dimensions preceding the sunlit/shaded axis. Soil methods 1 and 2 require
    specific heat, density and conductivity, and method 2 needs a bottom
    temperature in K. Its moisture defaults to the material's reference value.
    ``johansen`` (soil, methods 1/2) evaluates λ and c·ρ by Johansen at the local moisture (thermalMethod johansen).
    """
    s = resolve(variant, settings, ("ve",), "prepare_history")
    if material not in ("vegetation", "soil", "building", "water"):
        raise ValueError("unsupported VoxelEB heat-storage material")
    ground = material in ("soil", "building")
    if ground and soil_method not in (0, 1, 2):
        raise ValueError("VoxelEB soil_method must be 0, 1, or 2")
    if ground and soil_method in (1, 2) and any(value is None for value in (specific_heat, density, conductivity)):
        raise TypeError("VoxelEB soil inertia and column require specific heat, density and conductivity")

    shape = state.temperature.shape[:-1]
    fraction = jnp.broadcast_to(jnp.clip(sunlit_fraction, 0.0, 1.0), shape)
    timestep = jnp.broadcast_to(dt, shape)
    if johansen is not None and material == "soil" and soil_method in (1, 2):
        # 2026-12-08 公式统一收尾（规范 §1.16）：土壤热物性按局部含水量求 Johansen（fluid_coupling.glsl localSoilThermal）：
        # λ = k(θs, θ)、cs·ρ = C(θs, θ)，参考含水量取局部 θ（C 已含孔隙水，不再叠加 4.186e6·(θ − θref)）
        use = jnp.asarray(johansen, dtype=bool)
        theta_s = 0.45 if saturated_moisture is None else jnp.asarray(saturated_moisture)
        theta_s = jnp.clip(theta_s, 0.05, 1.0)
        local = reference_moisture if moisture is None else moisture
        local = jnp.asarray(0.0 if local is None else local)
        k, c = soil.thermal_props(theta_s, local, variant=variant, settings=s)
        cs = jnp.maximum(specific_heat, 1.0)
        conductivity = jnp.where(use, k, conductivity)
        density = jnp.where(use, c / cs, density)
        specific_heat = jnp.where(use, cs, specific_heat)
        reference_moisture = jnp.where(use, local, 0.0 if reference_moisture is None else reference_moisture)
        moisture = local
        saturated_moisture = jnp.where(use, theta_s, 1.0 if saturated_moisture is None else saturated_moisture)
    reference = state.records[..., 0]
    flux = slope = newton_slope = jnp.zeros_like(reference)
    modes = column_material = None
    update = "none"
    if material == "water":
        update = "water"
        capacity = water.area_capacity(water_volumetric_heat_capacity, water_mixing_depth, variant=variant, settings=s)
        response = water.water_layer(reference, reference, timestep[..., None],
                                     heat_capacity_per_area=jnp.asarray(capacity)[..., None], variant=variant, settings=s)
        flux, slope = response
        newton_slope = jnp.maximum(s["limit.water_newton_storage_min"], slope)
    elif ground and soil_method == 0:
        update = "ratio"
    elif ground and soil_method == 1:
        update = "inertia"
        transfer = light.sunlit_transfer(state.sunlit_fraction, fraction, variant=variant)
        records = _transfer_records(transfer, state.records)
        memory = _transfer_records(transfer, state.memory)
        state = state._replace(records=records, memory=memory)
        reference = records[..., 0]
        dt_pair = timestep[..., None]
        if memory is not None:
            modes = soil.memory_modes(dt_pair, records.shape[-1], variant=variant, settings=s)
        thermal_inertia = jnp.sqrt(specific_heat * density * conductivity)[..., None]
        flux, newton_slope, _ = soil.inertia(reference, records, memory, dt=dt_pair, modes=modes,
                                           thermal_inertia=thermal_inertia, variant=variant, settings=s)
        slope = newton_slope * jnp.sqrt(jnp.maximum(s["limit.dt_min"], dt_pair) / dt_pair)
    elif ground and soil_method == 2:
        update = "column"
        if bottom_temperature is None:
            raise TypeError("VoxelEB soil column requires a bottom temperature in K")
        reference_moisture = 0.0 if reference_moisture is None else reference_moisture
        column_material = _ColumnMaterial(*(jnp.asarray(item) for item in (
            bottom_temperature, conductivity, jnp.maximum(specific_heat, 0.0) * jnp.maximum(density, 0.0),
            reference_moisture if moisture is None else moisture,
            1.0 if saturated_moisture is None else saturated_moisture, reference_moisture)))
        paired_material = _ColumnMaterial(*(item[..., None] for item in column_material))
        response = paired_material.response(state.records, timestep[..., None], s)
        flux = response.flux(reference)
        slope = newton_slope = response.flux_slope()
    return PreparedVoxelHistory(state, fraction, timestep, reference, flux, slope, newton_slope, modes,
                                column_material, update, s)


def commit_history(prepared, solved_temperature, air_temperature=None) -> VoxelHistory:
    """Commit the accepted node and return the next history carry.

    Air temperature in K supplies the engine's fallback for invalid records
    and method-1 surface temperatures. When omitted, the previous shaded
    temperature supplies that fallback.
    """
    state = prepared.state
    s = prepared.settings
    temperature = jnp.asarray(solved_temperature)
    fraction, records, memory = state.sunlit_fraction, state.records, state.memory
    update = prepared.update
    air = state.temperature[..., 1] if air_temperature is None else jnp.asarray(air_temperature)

    if update == "water":
        temperature = jnp.broadcast_to(jnp.mean(temperature, axis=-1, keepdims=True), temperature.shape)
        records, _ = roll_soil_history(records, None, temperature, prepared.dt[..., None], variant="ve", settings=s)
    elif update == "inertia":
        changed = (fraction >= 0.0) & (fraction != prepared.sunlit_fraction)
        bad_history = ~jnp.all(jnp.isfinite(records), axis=-2)
        records = jnp.where((changed[..., None] & bad_history)[..., None, :], air[..., None, None], records)
        valid = jnp.all(jnp.isfinite(temperature) & (temperature >= s["limit.temperature_min"]) &
                        (temperature <= s["limit.temperature_max"]), axis=-1)
        offsets = jnp.asarray((s["param.soil.history_fallback_sunlit_offset"],
                               s["param.soil.history_fallback_shaded_offset"]))
        newest = jnp.where(valid[..., None], temperature, air[..., None] + offsets)
        records, memory = roll_soil_history(records, memory, newest, prepared.dt[..., None], prepared.modes,
                                             variant="ve", settings=s)
        fraction = prepared.sunlit_fraction
    elif update == "column":
        part = prepared.sunlit_fraction
        mixed, _ = light.sunlit_mean(part[..., None], records[..., 0, :], records[..., 1, :], variant="ve")
        mixed = jnp.where(jnp.isfinite(mixed), mixed, air[..., None])
        surface, _ = light.sunlit_mean(part, temperature[..., 0], temperature[..., 1], variant="ve")
        profile = prepared.column_material.response(mixed, prepared.dt, s).profile(surface)
        records = jnp.broadcast_to(profile[..., None, :], records.shape)
    return VoxelHistory(temperature, fraction, records, memory)
