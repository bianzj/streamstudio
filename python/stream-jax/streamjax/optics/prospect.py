"""Differentiable PROSPECT leaf reflectance and transmittance."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from streamjax.core.settings import VARIANTS, check_variant, resolve

PROSPECT_NAMES = ("N", "Cab", "Cw", "Cdm", "Cs")
FLUSPECT_NAMES = PROSPECT_NAMES + ("Cca", "Cant")
NAMES = FLUSPECT_NAMES

_E1_SERIES_TERMS = 20       # x <= 1: first neglected term x^k/(k k!) < 1e-17 at k = 19
_E1_CF_DEPTH = 60           # x > 1: error ~ exp(-4 sqrt(depth * x)) <= 3e-14 (worst case x -> 1)


# ------------------------------------------------------------------------------------------------ exponential integral
def _e1_value(x):
    """E1(x) for x > 0 with fixed work per element (no data-dependent loops)."""
    # Power series, used for x <= 1:  E1 = -gamma - ln x - sum_k (-x)^k / (k k!)
    xs = jnp.where(x <= 1.0, x, 1.0)
    term = jnp.ones_like(xs)
    acc = jnp.zeros_like(xs)
    for k in range(1, _E1_SERIES_TERMS + 1):
        term = term * (-xs / k)
        acc = acc + term / k
    series = -0.57721566490153286061 - jnp.log(xs) - acc

    # Continued fraction, used for x > 1, evaluated bottom-up:
    #   E1 = exp(-x) / (x+1 - 1/(x+3 - 4/(x+5 - 9/(x+7 - ...))))
    xc = jnp.where(x > 1.0, x, 2.0)
    t = xc + (2 * _E1_CF_DEPTH + 1)
    for i in range(_E1_CF_DEPTH - 1, -1, -1):
        t = xc + (2 * i + 1) - ((i + 1) ** 2) / t
    cf = jnp.exp(-xc) / t
    return jnp.where(x <= 1.0, series, cf)


@jax.custom_jvp
def e1(x):
    """Exponential integral E1(x) for positive absorption.

    Differentiable with the exact derivative -exp(-x)/x, so gradients never pass
    through the series / continued-fraction evaluation.
    """
    return _e1_value(x)


@e1.defjvp
def _e1_jvp(primals, tangents):
    """Use the analytic E1 derivative for the supplied positive argument."""
    (x,), (dx,) = primals, tangents
    return _e1_value(x), -jnp.exp(-x) / x * dx


# ------------------------------------------------------------------------------------------------ interface transmittance
def calctav(alfa_deg: float, nr, *, variant="fe", settings=None):
    """Mean transmittance of a dielectric interface (PROSPECT ``tav``).

    ``alfa_deg`` is a Python number (59, 90 or 40 in the engine); ``nr`` is an
    array. Same formula and the same 7-digit pi as the engine (``const.pi_engine``).
    """
    s = resolve(variant, settings, VARIANTS, "calctav")
    return _calctav(alfa_deg, nr, s["const.pi_engine"])


# 按引擎的角度转换常数向平均透射公式提供正弦项。
def _calctav(alfa_deg, nr, pi_engine):
    return _calctav_formula(alfa_deg, nr, jnp.sin(alfa_deg * (pi_engine / 180.0)), jnp, jnp.log)


def _calctav_formula(alfa_deg, nr, sa, xp, log):
    """Evaluate polarized Fresnel integrals with the caller's array arithmetic."""
    n2 = nr * nr
    np_ = n2 + 1
    nm = n2 - 1
    a = (nr + 1) * (nr + 1) / 2
    k = -(n2 - 1) * (n2 - 1) / 4
    b1 = xp.zeros_like(nr) if alfa_deg == 90 else xp.sqrt((sa * sa - np_ / 2) ** 2 + k)
    b2 = sa * sa - np_ / 2
    b = b1 - b2
    b3 = b * b * b
    a3 = a * a * a
    ts = (k * k / (6 * b3) + k / b - b / 2) - (k * k / (6 * a3) + k / a - a / 2)
    tp1 = -2 * n2 * (b - a) / (np_ * np_)
    tp2 = -2 * n2 * np_ * log(b / a) / (nm * nm)
    tp3 = n2 * (1 / b - 1 / a) / 2
    tp4 = (16 * n2 * n2 * (n2 * n2 + 1)
           * log((2 * np_ * b - nm * nm) / (2 * np_ * a - nm * nm))
           / (np_ * np_ * np_ * nm * nm))
    tp5 = (16 * n2 * n2 * n2
           * (1 / (2 * np_ * b - nm * nm) - 1 / (2 * np_ * a - nm * nm))
           / (np_ * np_ * np_))
    tp = tp1 + tp2 + tp3 + tp4 + tp5
    return (ts + tp) / (2 * sa * sa)


# ------------------------------------------------------------------------------------------------ PROSPECT
def _prospect_hs(params, tab):
    """Shared core of :func:`prospect`: ``(refl, trans, absorb)`` (former ``diffinv.optics._leaf``).

    ``absorb`` is the total absorption sum Cab*Kab + ... (before dividing by N); the
    fluorescence code needs it for the chlorophyll share of the absorption.

    The primal uses the shared model (:func:`_prospect_core` with ``bump=False``). The derivative is attached with
    a ``custom_jvp``: where the total absorption of a wavelength is exactly 0 although some pigment absorbs there (a pigment
    at 0), the engine's ``Kall > 0`` / ``r + tt >= 1`` branches are constants and autodiff would return 0; the tangent is
    then taken one :data:`PIGMENT_FLOOR` away from the singular point (the one-sided derivative, continuous in the pigments),
    while the primal output is unchanged by the derivative rule. The optical table is kept fixed.
    """
    @jax.custom_jvp
    def f(p):
        """Evaluate the native spectrum with the fixed tables and unshifted absorption."""
        return _prospect_core(p, tab, False)

    @f.defjvp
    def f_jvp(primals, tangents):
        """Use the one-sided absorption rule for the tangent at zero pigment."""
        out = f(*primals)
        _, tan = jax.jvp(lambda q: _prospect_core(q, tab, True), primals, tangents)
        return out, tan

    return f(params)


def _prospect_core(params, tab, bump):
    """Compute interface transfer and Stokes stacking from one 5- or 7-vector."""
    n_par = params.shape[-1]
    if n_par not in (5, 7):
        raise ValueError(f"fluspect expects 5 or 7 parameters, got {n_par}")
    N, cab, cw, cdm, cs = params[0], params[1], params[2], params[3], params[4]
    absorb = cab * tab.kab + cdm * tab.kdm + cw * tab.kw + cs * tab.ks
    coefficient = tab.kab + tab.kdm + tab.kw + tab.ks
    if n_par == 7:
        absorb = absorb + params[5] * tab.kca + params[6] * tab.kant
        coefficient = coefficient + tab.kca + tab.kant
    absorb_total = absorb
    if bump:
        # derivative path only: every wavelength with absorption exactly 0 that some pigment could raise is moved to the
        # absorption those pigments would give at PIGMENT_FLOOR (a constant: its own derivative is the exact one of ``absorb``)
        absorb = absorb + jax.lax.stop_gradient(jnp.where((absorb <= 0) & (coefficient > 0), PIGMENT_FLOOR * coefficient, 0.0))
    kall = absorb / N
    absorbing = kall > 0
    ksafe = jnp.where(absorbing, kall, 1.0)            # keeps exp1/log finite in the unused branch
    tau = jnp.where(absorbing,
                    (1 - ksafe) * jnp.exp(-ksafe) + ksafe * ksafe * e1(ksafe),
                    1.0)

    denom = 1 - tab.r21 * tab.r21 * tau * tau
    ta = tab.talf * tau * tab.t21 / denom
    ra = tab.ralf + tab.r21 * tau * ta
    tt = tab.t12 * tau * tab.t21 / denom
    r = tab.r12 + tab.r21 * tau * tt

    # Stokes recursion for the remaining N-1 layers (N may be fractional).
    conservative = ((r + tt) >= 1) | ~absorbing
    prod = (1 + r + tt) * (1 + r - tt) * (1 - r + tt) * (1 - r - tt)
    d = jnp.sqrt(jnp.where(conservative, 1.0, prod))   # safe: never sqrt(<=0) in the used branch
    rq, tq = r * r, tt * tt
    a = (1 + rq - tq + d) / (2 * r)
    b = (1 - rq + tq + d) / (2 * tt)
    bnm1 = jnp.power(b, N - 1)
    bn2 = bnm1 * bnm1
    a2 = a * a
    den = jnp.where(conservative, 1.0, a2 * bn2 - 1)
    rsub_n = a * (bn2 - 1) / den
    tsub_n = bnm1 * (a2 - 1) / den
    tsub_c = tt / (tt + (1 - tt) * (N - 1))
    tsub = jnp.where(conservative, tsub_c, tsub_n)
    rsub = jnp.where(conservative, 1 - tsub_c, rsub_n)

    den2 = 1 - rsub * r
    trans = ta * tsub / den2
    refl = ra + ta * rsub * tt / den2
    return refl, trans, absorb_total


def prospect(params, tab, *, variant="fe", settings=None):
    """Return (reflectance, transmittance) on the native 1 nm coefficient grid.

    Parameter order is [N, Cab, Cw, Cdm, Cs], with optional carotenoid and
    anthocyanin contents for PROSPECT-D. Pass a single parameter vector.
    The pixel variant accepts the five native parameters or, since 2026-12-15, the seven PROSPECT-D
    parameters [N, Cab, Cw, Cdm, Cs, Car, Anth] (C++ leaf_optics.cpp adds Car·kca then Anth·kcant to the
    same absorption sum; Car = Anth = 0 gives the five-parameter spectrum).
    All variants use the shared, full-domain E1 integral.
    The variant-specific interface terms and precision are set in the tables.
    """
    check_variant(variant, VARIANTS, "prospect")
    # 2026-12-15：像元引擎 leaf_optics 已接入 kca / kcant（PROSPECT-D Car、Anth），st 也接受 7 参数
    if variant == "st" and params.shape[-1] not in (5, 7):
        raise ValueError("STREAM PROSPECT expects N, Cab, Cw, Cdm, Cs and optionally Car, Anth")
    refl, trans, _ = _prospect_hs(params, tab)
    return refl, trans


def prospect_batch(params, tab, *, variant="fe", settings=None):
    """Evaluate a (samples, parameters) array with shared tables and settings."""
    return jax.vmap(lambda row: prospect(row, tab, variant=variant, settings=settings))(params)


PIGMENT_FLOOR = 1e-8
"""Pigment amount (Cab, Cw, Cdm, Cs, Cca, Cant) used as the lower bound of inversions and as the distance from a zero pigment
at which the derivative is taken.

The engine's ``Kall > 0`` / ``r + tt >= 1`` branches are constants at pigment == 0, so plain autodiff would return 0 there,
although the true one-sided derivative is finite and non-zero (dR/dCw ~ -58.9 at 1450 nm). Since 2026-11-28 the gradient at
exactly 0 is that one-sided derivative (evaluated at this floor; values are unchanged). Bounds still start at the floor
because a pigment of exactly 0 sits on the boundary of the feasible set (a log / softplus parameterisation is better still).
"""


def prospect_bounds(n_par: int = 5):
    """Generous physical bounds in the order of :data:`FLUSPECT_NAMES`, first ``n_par`` entries.

    Pigment lower bounds are :data:`PIGMENT_FLOOR`, not 0, for the reason above.
    Upper bounds cover the PROSPECT-D calibration range with margin.
    """
    lo = np.array([1.0] + [PIGMENT_FLOOR] * 6)
    hi = np.array([4.0, 150.0, 0.1, 0.05, 1.0, 60.0, 30.0])
    return lo[:n_par], hi[:n_par]
