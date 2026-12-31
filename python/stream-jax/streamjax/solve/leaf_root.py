"""Leaf temperature root (``solve.leaf_root``), JAX.

The safeguarded Newton step follows facetphysics::temperatureRoot in
models/engine/shared/physics/energyphysics.h. The temperature bounds and
correction tolerance are in K. The positive Newton response is floored at
``limit.newton_denominator_min``.

On convergence the reported temperature carries the implicit derivative
dT/dtheta = -(dR/dtheta)/(dR/dT), evaluated at the accepted iterate. Exhausting
the step budget or closing the bracket before meeting the Newton correction
tolerance returns the current temperature with zero derivative.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from streamjax.core.settings import resolve

sg = lax.stop_gradient


def leaf_root(evaluate, args, initial, tol=None, n_iter=None, lower0=None, upper0=None, *, variant="fe", settings=None):
    """``evaluate(T, args) -> (residual, response)``. Returns ``(T, converged)``. ``None`` arguments come from the settings."""
    s = resolve(variant, settings, ("fe",), "leaf_root")
    tol = s["tol.leaf_thermal"] if tol is None else tol
    n_iter = s["control.leaf_thermal_max_iterations"] if n_iter is None else n_iter
    lower0 = s["limit.temperature_min"] if lower0 is None else lower0
    upper0 = s["limit.temperature_max"] if upper0 is None else upper0
    return _leaf_root_fe(evaluate, args, initial, tol, n_iter, lower0, upper0, s)


# 在收敛时附加隐式梯度，不改变迭代得到的叶温。
def _leaf_root_fe(evaluate, args, initial, tol, n_iter, lower0, upper0, s):
    den_min = s["limit.newton_denominator_min"]
    a_sg = jax.tree_util.tree_map(sg, args)
    t_init = jnp.clip(initial, lower0, upper0)

    # 更新温度括区并冻结已停止的分量。
    def body(_, st):
        lower, upper, t, done, result, ok = st
        res, resp = evaluate(t, a_sg)
        corr = res / jnp.maximum(den_min, resp)
        conv = jnp.abs(corr) <= tol
        brk = (~conv) & (upper - lower <= tol)
        newly = (~done) & conv
        newly_brk = (~done) & brk
        result = jnp.where(newly, jnp.clip(t + corr, lower0, upper0), jnp.where(newly_brk, t, result))
        ok = jnp.where(newly, True, ok)
        lower_n = jnp.where(res > 0.0, t, lower)
        upper_n = jnp.where(res > 0.0, upper, t)
        trial = t + corr
        t_n = jnp.where((trial > lower_n) & (trial < upper_n), trial, 0.5 * (lower_n + upper_n))
        stop = done | conv | brk
        return (jnp.where(stop, lower, lower_n), jnp.where(stop, upper, upper_n), jnp.where(stop, t, t_n), stop, result, ok)

    z = jnp.zeros((), bool)
    lower, upper, t_end, done, result, ok = lax.fori_loop(0, n_iter, body, (jnp.asarray(lower0 * 1.0), jnp.asarray(upper0 * 1.0), t_init, z, t_init, z))
    t_it = sg(jnp.where(done, result, t_end))

    dR = sg(jax.grad(lambda t: evaluate(t, args)[0])(t_it))
    dR = jnp.where(jnp.abs(dR) > 1e-12, dR, -1.0)
    g = t_it - evaluate(t_it, args)[0] / dR
    # g - sg(g) attaches the residual-based tangent without changing the accepted primal.
    return jnp.where(ok, t_it + (g - sg(g)), t_it), ok
