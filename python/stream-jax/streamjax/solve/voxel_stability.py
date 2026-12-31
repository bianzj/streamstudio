"""VoxelEB scene sensible-heat reduction and scene inverse Obukhov update."""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from streamjax.aero.stability import inverse_obukhov
from streamjax.core.settings import resolve
from streamjax.physics import unified_exchange as ue


# 保存当前与目标稳定度、场景显热及可用性和收敛指标。
class VoxelStabilityStep(NamedTuple):
    inverse_l: jnp.ndarray
    target_inverse_l: jnp.ndarray
    sensible_heat: jnp.ndarray
    friction_velocity: jnp.ndarray
    effective_height: jnp.ndarray
    change: jnp.ndarray
    converged: jnp.ndarray
    available: jnp.ndarray
    # 2026-12-08 公式统一（规范 §1.3）：域平均显热（未经 MOST 可用性屏蔽）的 Deardorff w*，m s⁻¹
    convective_velocity: jnp.ndarray = 0.0


# 保留场景代表摩擦速度与有效高度。
class _SceneAero(NamedTuple):
    friction_velocity: jnp.ndarray
    effective_height: jnp.ndarray


# 按量化单位将绝对值四舍五入后还原符号。
def _quantize(value, quantum):
    units = value / quantum
    return (jnp.sign(units) * jnp.floor(jnp.abs(units) + 0.5)) * quantum


# 汇总限幅后的显热并按域内气柱数平均。
def _scene_heat(sensible, sunlit_fraction, lad, is_leaf, scale, domain_columns, mode, s):
    sensible = jnp.asarray(sensible)
    weight = jnp.clip(sunlit_fraction, 0.0, 1.0)
    mixed = sensible[..., 1] * (1.0 - weight) + sensible[..., 0] * weight
    mixed = mixed * jnp.where(is_leaf, 2.0 * lad * scale, 1.0)
    limit = s["param.stability.sensible_flux_limit"]
    valid = jnp.isfinite(mixed)
    clipped = jnp.clip(jnp.where(valid, mixed, 0.0), -limit, limit)
    if mode == "engine":
        clipped = _quantize(clipped, s["param.stability.sensible_flux_quantum"])
    return jnp.sum(clipped, axis=-1) / jnp.maximum(1, domain_columns)


# 归约地面摩擦速度与高度，并标记是否有有效样本。
def _ground_reduction(aero, ground_mask, mode, s):
    u, z, eligible = jnp.broadcast_arrays(aero.friction_velocity, aero.effective_height,
                                           jnp.asarray(ground_mask, dtype=bool))
    eligible = eligible & jnp.isfinite(u) & jnp.isfinite(z)
    u = jnp.clip(jnp.where(eligible, u, 0.0), 0.0, s["param.stability.friction_velocity_cap"])
    z = jnp.clip(jnp.where(eligible, z, 0.0), 0.0, s["param.stability.effective_height_cap"])
    if mode == "engine":
        u = _quantize(u, s["param.stability.friction_velocity_quantum"])
        z = _quantize(z, s["param.stability.effective_height_quantum"])
    count = jnp.sum(eligible, axis=-1)
    denominator = jnp.maximum(count, 1)
    return _SceneAero(jnp.sum(u, axis=-1) / denominator, jnp.sum(z, axis=-1) / denominator), count > 0


def stability_step(inverse_l, sensible, sunlit_fraction, lad, is_leaf, voxel_scale, domain_columns, aero,
                   ground_mask, rho, air_temperature, *, mode="engine", enabled=None, advance=True,
                   variant="ve", settings=None) -> VoxelStabilityStep:
    """Return one VoxelEB scene-MOST diagnosis or update.

    Sensible is (voxel, state) on its last axes, state 0 sunlit, state 1
    shaded, and per unit one-sided surface area. LAD, in m²/m³, converts
    the two vegetation faces to grid footprint area. Ground_mask selects
    the soil/water profiles that report friction velocity and height. The
    driver starts each node neutral and rebuilds these profiles using the
    returned inverse_l before reevaluating fluxes.
    """
    s = resolve(variant, settings, ("ve",), "stability_step")
    if mode not in ("engine", "exact"):
        raise ValueError(f"unknown VoxelEB stability mode {mode!r}")
    enabled = s["method.stabilityCorrection"] if enabled is None else enabled
    return _stability_step_ve(inverse_l, sensible, sunlit_fraction, lad, is_leaf, voxel_scale, domain_columns,
                              aero, ground_mask, rho, air_temperature, mode, enabled, advance, s)


# 用场景热通量和气动条件更新逆长度并报告变化量。
def _stability_step_ve(inverse_l, sensible, sunlit_fraction, lad, is_leaf, scale, domain_columns, aero,
                       ground_mask, rho, temperature, mode, enabled, advance, s):
    scene, reported = _ground_reduction(aero, ground_mask, mode, s)
    available = reported & jnp.asarray(enabled, dtype=bool)
    current = jnp.where(available, inverse_l, 0.0)
    heat = _scene_heat(sensible, sunlit_fraction, lad, is_leaf, scale, domain_columns, mode, s)
    wstar = ue.convective_velocity(heat, rho, temperature, xp=jnp)
    heat = jnp.where(available, heat, 0.0)
    target = inverse_obukhov(heat, rho, temperature, scene, variant="ve", settings=s)
    target = jnp.where(available, target, 0.0)
    change = jnp.abs(target - current) * scene.effective_height
    tolerance = s["tol.stability_abs"] + s["tol.stability_rel"] * jnp.abs(target * scene.effective_height)
    converged = ~available | (change <= tolerance)
    can_advance = available & jnp.asarray(advance, dtype=bool)
    if mode == "engine":
        can_advance = can_advance & ~converged
    proposed = current + s["control.stability_relaxation"] * (target - current)
    inverse = jnp.where(can_advance, proposed, current)
    return VoxelStabilityStep(inverse, target, heat, scene.friction_velocity, scene.effective_height,
                              change, converged, available, wstar)
