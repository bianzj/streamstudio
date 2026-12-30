"""VoxelEB method-0 sunlit leaf orientation classes."""
from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from streamjax.core.settings import resolve
from streamjax.flux.latent import _latent_slope_engine_ve, _latent_ve
from streamjax.flux.vapor import _saturation_st
from streamjax.leaf.photosynthesis import VoxelPhotosynthesis, _collatz_ve
from streamjax.radiation.net import _net_ve


def sunlit_classes(leaf, temperature, diffuse_par, direct_par, diffuse_absorbed, direct_absorbed,
                   air_temperature, ambient_vapor_pressure, pressure, air_density, aero_resistance,
                   emissivity, rel_depth, surface_co2_ppm, *, previous_resistance=None, oxygen=None,
                   variant="ve", settings=None) -> VoxelPhotosynthesis:
    """Resolve leaf orientation, then average rates and infer a whole-leaf resistance.

    Fluxes are per one-sided leaf area. Temperature and gas states exclude
    the final orientation-class axis, which is added and integrated here.
    """
    s = resolve(variant, settings, ("ve",), "sunlit_classes")
    return _sunlit_classes_ve(leaf, temperature, diffuse_par, direct_par, diffuse_absorbed, direct_absorbed,
                              air_temperature, ambient_vapor_pressure, pressure, air_density, aero_resistance,
                              emissivity, rel_depth, surface_co2_ppm, previous_resistance, oxygen, s)


def _sunlit_classes_ve(leaf, temperature, diffuse_par, direct_par, diffuse_absorbed, direct_absorbed,
                       air_temperature, vapor, pressure, density, aero, emissivity, depth, co2,
                       previous_resistance, oxygen, s):
    """Solve each irradiance class for a fixed number of native Newton steps."""
    count = s["control.sunlit_classes"]
    start_rs = s["param.leaf.rs_start"]
    rs_min, rs_max = s["param.leaf.rs_min"], s["param.leaf.rs_max"]
    previous = jnp.asarray(start_rs if previous_resistance is None else previous_resistance)
    seed_rs = jnp.where(jnp.isfinite(previous) & (previous > 0.0) & (previous <= rs_max), previous, start_rs)
    exposure = 2.0 * (jnp.arange(count) + 0.5) / count

    def expand(value):
        """Append the orientation axis to a scalar or batched leaf field."""
        return jnp.asarray(value)[..., None]

    par = expand(diffuse_par) + expand(direct_par) * exposure
    absorbed = expand(diffuse_absorbed) + expand(direct_absorbed) * exposure
    ra = expand(jnp.maximum(aero, s["param.aero.raa_min"]))
    ta, ea, p, rho = map(expand, (air_temperature, vapor, pressure, density))
    cs, rel_depth = map(expand, (co2, depth))
    oxygen = expand(oxygen) if oxygen is not None else None
    dtype = jnp.result_type(temperature, par, seed_rs, 1.0)
    t, rs, _ = jnp.broadcast_arrays(expand(temperature).astype(dtype), expand(seed_rs).astype(dtype), par)
    leaf = jax.tree.map(expand, leaf)
    e = expand(jnp.clip(emissivity, s["limit.emissivity_min"], s["limit.emissivity_max"]))
    radiant = 2.0 * e * s["const.stefan_boltzmann"]
    h_slope = rho * s["const.cp_air"] / ra
    yes = jnp.ones_like(t, dtype=bool)
    zero = jnp.zeros_like(t)
    start = VoxelPhotosynthesis(zero, zero, zero, rs, yes)

    def update(_, state):
        """Update per-class resistance and temperature while preserving invalid states."""
        t, leaf_result = state
        # 2026-12-08 公式统一（规范 §1.13）：叶面湿度由统一 Ball–Berry 自洽求解（gb = 每片叶阻抗 ra/2），
        # 原 eb = ea + (ei − ea)·ra/(ra + 2rs) 已删除
        solved = _collatz_ve(leaf, t, par, ea, p, rel_depth, cs, rho, oxygen, s, 0.5 * ra)
        valid = leaf_result.valid & solved.valid
        resistance = jnp.where(valid, solved.resistance, leaf_result.resistance)
        le = _latent_ve(t, rho, p, ea, ra, 2.0 * resistance, s)
        le_slope = _latent_slope_engine_ve(t, rho, p, ra, 2.0 * resistance, s, vapor_pressure=ea)
        residual = _net_ve(absorbed, 0., t, e, True, s) - 2.0 * (h_slope * (t - ta) + le)
        response = 4.0 * radiant * t ** 3 + 2.0 * (h_slope + le_slope)
        limit = s["limit.sunlit_class_step_max"]
        step = jnp.clip(jnp.where(valid, residual, 0.0) / jnp.where(valid, response, 1.0), -limit, limit)
        t = jnp.clip(t + step, s["limit.temperature_min"], s["limit.temperature_max"])
        solved = solved._replace(resistance=resistance, valid=valid)
        return t.astype(dtype), jax.tree.map(lambda x: x.astype(dtype) if x.dtype != jnp.bool_ else x, solved)

    t, result = lax.fori_loop(0, s["control.leaf_temperature_steps"], update, (t, start))
    conductance = 1.0 / (ra + 2.0 * result.resistance)
    vapor_flux = jnp.sum(conductance * (_saturation_st(t, s) - ea), axis=-1)
    deficit = _saturation_st(temperature, s) - vapor
    active = (deficit > s["param.leaf.class_deficit_min"]) & (vapor_flux > s["param.leaf.class_vapor_flux_min"])
    exchanged = count * deficit / jnp.where(active, vapor_flux, 1.0)
    total = jnp.where(active, exchanged, count / jnp.sum(conductance, axis=-1))
    resistance = jnp.clip(0.5 * (total - ra[..., 0]), rs_min, rs_max)
    return VoxelPhotosynthesis(jnp.mean(jnp.maximum(0.0, result.gross), axis=-1), jnp.mean(result.net, axis=-1),
                               jnp.mean(result.ci_ppm, axis=-1), resistance, jnp.all(result.valid, axis=-1))
