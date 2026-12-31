"""ln rs bisection coupling of leaf temperature and stomata (``solve.stomatal_bisect``), JAX.

Following facetphysics::coupledLeaf in models/engine/shared/physics/energyphysics.h,
bisect between the logs of the configured minimum and maximum resistance (s/m).
Accept the first midpoint whose log resistance differs from the physiological
target by at most ``tol.stomatal_log``.
At the iteration limit the primal uses the midpoint of the remaining bracket.
In both cases the tangent uses the implicit equation
G(ln rs) = ln rs - ln physio(thermal(rs), rs) at that midpoint. Callers can
inspect the convergence flag before interpreting it as a root sensitivity.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from streamjax.core.settings import resolve

sg = lax.stop_gradient


def stomatal_bisect(thermal, physio, args, tol=None, n_iter=None, *, variant="fe", settings=None):
    """Returns ``(T, rs, converged)``. ``None`` arguments come from the settings."""
    s = resolve(variant, settings, ("fe",), "stomatal_bisect")
    tol = s["tol.stomatal_log"] if tol is None else tol
    n_iter = s["control.leaf_stomatal_max_iterations"] if n_iter is None else n_iter
    return _stomatal_bisect_fe(thermal, physio, args, tol, n_iter, s)


# 在对数阻抗空间二分，返回配套叶温、阻抗与完成标志。
def _stomatal_bisect_fe(thermal, physio, args, tol, n_iter, s):
    a_sg = jax.tree_util.tree_map(sg, args)
    lo0, hi0 = jnp.log(s["param.leaf.rs_min"]), jnp.log(s["param.leaf.rs_max"])

    # 依据中点和目标值的关系缩小阻抗区间。
    def body(_, st):
        lower, upper, done, x_res = st
        mid = 0.5 * (lower + upper)
        r = jnp.exp(mid)
        t = thermal(r, a_sg)
        target = physio(t, r, a_sg)
        lt = jnp.log(target)
        conv = jnp.abs(mid - lt) <= tol
        x_res = jnp.where((~done) & conv, mid, x_res)
        stop = done | conv
        return (jnp.where(stop, lower, jnp.where(mid > lt, lower, mid)), jnp.where(stop, upper, jnp.where(mid > lt, mid, upper)),
                stop, x_res)

    lower, upper, done, x_res = lax.fori_loop(0, n_iter, body, (lo0, hi0, jnp.zeros((), bool), lo0))
    x_it = sg(jnp.where(done, x_res, 0.5 * (lower + upper)))

    # 比较候选对数阻抗与热平衡后的生理目标。
    def G(x):
        r = jnp.exp(x)
        return x - jnp.log(physio(thermal(r, args), r, args))

    dG = sg(jax.grad(G)(x_it))
    dG = jnp.where(jnp.abs(dG) > 1e-12, dG, 1.0)
    g = x_it - G(x_it) / dG
    x = x_it + (g - sg(g))
    r = jnp.exp(x)
    return thermal(r, args), r, done
