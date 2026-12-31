"""Scene-MOST reductions from aeresist.comp, budget.comp, and command.cpp."""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from streamjax.solve.voxel_stability import stability_step


# 保存地面摩擦速度和有效高度。
class Ground(NamedTuple):
    friction_velocity: object
    effective_height: object


# 构造场景逆长度、目标量及收敛标记参照。
def reference(x, sensible, fractions, mask, mode, enabled, advance):
    # aeresist.comp::reportGroundColumn and budget.comp's fixedSensible.
    # 引擎模式模拟定点量化，精确模式保留原值。
    def report(values, units):
        if mode == "exact":
            return values
        scaled = np.asarray(values) * units
        return np.copysign(np.floor(np.abs(scaled) + .5), scaled) / units

    cur, scale, density, air, u0, z0, beam, leaf_density = x
    us = np.array([u0, .35184, .315, .52])
    zs = np.array([z0, 8.6252, np.nan, 5.4])
    selected = mask & np.isfinite(us) & np.isfinite(zs)
    u, z = (np.mean(report(np.clip(v[selected], 0., cap), units)) if selected.any() else 0.
            for v, cap, units in [(us, 20., 10000), (zs, 2000., 100)])
    active = enabled and selected.any()
    if not active:
        return np.array([0., 0., 0., u, z, 0., True, False])
    w = np.clip(fractions, 0., 1.)
    h = (sensible[:, 0] + beam) * w + sensible[:, 1] * (1. - w)
    h[[0, 2]] *= 2. * scale * np.array([leaf_density, .3])
    h = np.sum(report(np.clip(h[np.isfinite(h)], -20000., 20000.), 10)) / 3
    # command.cpp::desiredInverseObukhov and kiter's convergence/update branch.
    raw = -.4 * 9.80665 * h / (density * 1004. * air * max(u, .001)**3)
    target = np.clip(raw * max(z, .1), -5., 1.) / max(z, .1)
    delta = abs(target - cur) * z
    converged = delta <= .02 + .02 * abs(target * z)
    result = cur + .5 * (target - cur) if advance and (mode == "exact" or not converged) else cur
    return np.array([result, target, h, u, z, delta, converged, True])


# 把混合植被场景交给稳定度更新算子。
def model(x, sensible, fractions, mask, mode, enabled, advance):
    cur, scale, density, air, u, z, beam, lad = x
    aero = Ground(jnp.array([u, .35184, .315, .52]), jnp.array([z, 8.6252, jnp.nan, 5.4]))
    flux = jnp.asarray(sensible).at[:, 0].add(beam)
    return jnp.stack(stability_step(cur, flux, fractions, jnp.array([lad, 1., .3, .2]),
                                  jnp.array([True, False, True, False]), scale, 3, aero, mask, density, air,
                                  mode=mode, enabled=enabled, advance=advance)[:8])   # 2026-12-08：第 9 项为 w*（另测）


SENSIBLE = np.array([[83.24, -12.35], [10.38, 25.96], [8.2, 2.3], [74., 7.]])
WEIGHT = np.array([.63, -.2, 1.3, .42])
MASK = np.array([True, True, True, False])
POINT = np.array([-.013, 1.35, 1.17, 297., .41823, 7.2842, 3.6, .81])


# 覆盖显热符号、推进开关与有效地面掩码。
@pytest.mark.parametrize("mode", ["engine", "exact"])
def test_scene_stability_solver(mode):
    with jax.experimental.enable_x64():
        for multiplier, enabled, advance, mask in [
                (1., True, True, MASK), (-1., True, True, MASK), (2000., True, True, MASK),
                (-2000., True, True, MASK), (1., True, False, MASK), (1., False, True, MASK),
                (1., True, True, np.zeros(4, dtype=bool))]:
            args = (SENSIBLE * multiplier, WEIGHT, mask, mode, enabled, advance)
            np.testing.assert_allclose(model(POINT, *args), reference(POINT, *args), atol=1e-10)
        args = (SENSIBLE, WEIGHT, MASK, mode, True, True)
        # In engine mode, differences stay inside fixed-point bins. Exact mode
        # retains the continuous sensitivity of the reduced heat, u* and height.
        steps = np.diag(np.maximum(1., np.abs(POINT)) * 1.e-7)
        fd = np.column_stack([(reference(POINT + dx, *args) - reference(POINT - dx, *args)) / (2. * dx[i])
                              for i, dx in enumerate(steps)])
        np.testing.assert_allclose(jax.jacfwd(lambda x: model(x, *args))(POINT), fd, atol=1e-7, rtol=1e-6)
