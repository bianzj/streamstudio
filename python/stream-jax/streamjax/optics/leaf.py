"""Fluorescence optics and compatibility exports for the PROSPECT spectrum."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from streamjax.core.settings import VARIANTS, check_variant, default_settings, resolve
from streamjax.optics.prospect import (  # noqa: F401
    FLUSPECT_NAMES,
    NAMES,
    PIGMENT_FLOOR,
    PROSPECT_NAMES,
    _E1_CF_DEPTH,
    _E1_SERIES_TERMS,
    _calctav,
    _calctav_formula,
    _e1_jvp,
    _e1_value,
    _prospect_hs,
    calctav,
    e1,
    prospect,
    prospect_batch,
    prospect_bounds,
)


# ------------------------------------------------------------------------------------------------ fluorescence
class FluorGrid(NamedTuple):
    """Excitation / emission grids (nm, inclusive ends) and the number of doublings. Hashable, so jit-static."""
    wle_start: int
    wle_stop: int
    wle_step: int
    wlf_start: int
    wlf_stop: int
    wlf_step: int
    ndub: int = 15

    @property
    def wle(self) -> np.ndarray:
        """Return the host excitation wavelength grid in nm."""
        return np.arange(self.wle_start, self.wle_stop + 1, self.wle_step)

    @property
    def wlf(self) -> np.ndarray:
        """Return the host fluorescence emission wavelength grid in nm."""
        return np.arange(self.wlf_start, self.wlf_stop + 1, self.wlf_step)

    @property
    def int_factor(self) -> int:
        """Upstream's ``int``: stride of the excitation grid, also a multiplier of the source term."""
        return self.wle_step


LIGHT_GRID = FluorGrid(400, 750, 5, 640, 850, 4, 15)
FULL_GRID = FluorGrid(400, 750, 1, 640, 850, 1, 15)

SOURCES = ("phi", "phi_i", "phi_ii")


def mesophyll(params, tab, *, variant="fe", settings=None):
    """Optical properties of the mesophyll layer with the leaf-air interfaces removed.

    Returns a dict of full-spectrum (2001,) arrays: ``refl, tran, rho, tau, k, s, kchl``.
    """
    check_variant(variant, VARIANTS, "mesophyll")
    refl, tran, absorb = _prospect_hs(params, tab)
    cab = params[1]
    absorbing = absorb > 0
    kchlrel = jnp.where(absorbing, cab * tab.kab / jnp.where(absorbing, absorb, 1.0), 0.0)

    # remove the top interface, then recover the mesophyll layer's own rho / tau
    rb0 = (refl - tab.ralf) / (tab.talf * tab.t21 + (refl - tab.ralf) * tab.r21)
    z = tran * (1 - rb0 * tab.r21) / (tab.talf * tab.t21)
    den = 1 - (tab.r21 * z) ** 2
    rho = (rb0 - tab.r21 * z ** 2) / den
    tau = (1 - rb0 * tab.r21) / den * z
    t = tau
    # Upstream: r = max(rho, 0), "avoid negative r". For N >= 1 rho is mathematically >= 0 and only rounding noise
    # makes it negative; at N = 1 exactly the mesophyll layer has no scattering and rho == 0 up to +-1e-17. A plain
    # maximum would then switch the gradient on or off by the sign of that noise, so the clip is applied to the
    # value only and the gradient passes through (right-hand derivative, the physical one for N > 1).
    r = rho + jax.lax.stop_gradient(jnp.maximum(rho, 0.0) - rho)

    # Kubelka-Munk s and k. Upstream uses a = A/(2r), A = 1 + r^2 - t^2 + D, and
    #   s = 2a/(a^2-1) ln b,   k = (a-1)/(a+1) ln b      (a > 1 and finite),   else s = r/t, k = ln b.
    # Rewritten in r these are  s = 4 r A ln b / (A^2 - 4 r^2),  k = (A - 2r)/(A + 2r) ln b : identical where upstream
    # uses them, and smooth through r = 0 (s -> 0, k -> ln b, as upstream's fallback gives), so no branch on a is needed.
    # Where r + t >= 1 (no absorption) upstream sets a = b = 1, i.e. k = 0 and s = r/t; that is kept.
    i_rt = (r + t) < 1
    prod = (1 + r + t) * (1 + r - t) * (1 - r + t) * (1 - r - t)
    d = jnp.sqrt(jnp.where(i_rt, prod, 1.0))
    t_b = jnp.where(i_rt, t, 1.0)
    big_a = jnp.where(i_rt, 1 + r ** 2 - t ** 2 + d, 1.0)
    b = jnp.where(i_rt, (1 - r ** 2 + t ** 2 + d) / (2 * t_b), 1.0)
    lnb = jnp.log(b)
    r_u = jnp.where(i_rt, r, 0.0)
    s = jnp.where(i_rt, 4 * r_u * big_a * lnb / (big_a ** 2 - 4 * r_u ** 2), r / t)
    k = jnp.where(i_rt, (big_a - 2 * r_u) / (big_a + 2 * r_u) * lnb, 0.0)
    return dict(refl=refl, tran=tran, rho=rho, tau=tau, k=k, s=s, kchl=kchlrel * k)


def fluorescence(params, tab, fqe=0.01, grid: FluorGrid = LIGHT_GRID, source: str = "phi", *, variant="fe", settings=None):
    """Leaf fluorescence matrices ``(Mb, Mf)``, each ``(len(grid.wlf), len(grid.wle))``.

    Pass a 5- or 7-element PROSPECT vector and scalar fluorescence quantum
    efficiency ``fqe``. Select ``"phi"`` (combined), ``"phi_i"`` (PSI), or
    ``"phi_ii"`` (PSII). Both grid axes must stay within the supplied 1 nm
    coefficient grid beginning at ``param.spectral.first_nm``.
    """
    if settings is None and variant == "hs":
        settings = default_settings("fe")
    s_ = resolve(variant, settings, VARIANTS, "fluorescence")
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}, got {source!r}")
    wl0 = s_["param.spectral.first_nm"]
    phi = getattr(tab, source)
    m = mesophyll(params, tab, variant=variant, settings=s_)
    ie = jnp.asarray(grid.wle - wl0)
    jf = jnp.asarray(grid.wlf - wl0)
    wle = jnp.asarray(grid.wle, dtype=phi.dtype)
    wlf = jnp.asarray(grid.wlf, dtype=phi.dtype)

    k, s, rho, tau = m["k"], m["s"], m["rho"], m["tau"]
    eps = 2.0 ** (-grid.ndub)
    te = 1 - (k[ie] + s[ie]) * eps
    tf = 1 - (k[jf] + s[jf]) * eps
    re = s[ie] * eps
    rf = s[jf] * eps

    sigmoid = 1.0 / (1.0 + jnp.exp(-wlf / 10.0)[:, None] * jnp.exp(wle / 10.0)[None, :])
    src = grid.int_factor * fqe * (0.5 * phi[jf] * eps)[:, None] * m["kchl"][ie][None, :] * sigmoid
    mf = mb = src

    for _ in range(grid.ndub):                              # doubling of the thin layer
        xe = te / (1 - re * re)
        ten = te * xe
        ren = re * (1 + ten)
        xf = tf / (1 - rf * rf)
        tfn = tf * xf
        rfn = rf * (1 + tfn)
        xx = xf[:, None] * xe[None, :]
        a11 = xf[:, None] + xe[None, :]
        a12 = xx * (rf[:, None] + re[None, :])
        a21 = 1 + xx * (1 + rf[:, None] * re[None, :])
        a22 = (xf * rf)[:, None] + (xe * re)[None, :]
        mf, mb = mf * a11 + mb * a12, mb * a21 + mf * a22
        te, re, tf, rf = ten, ren, tfn, rfn

    # add the leaf-air interfaces again
    r21 = tab.r21
    rb = rho + tau ** 2 * r21 / (1 - rho * r21)
    xe_ = (tab.talf[ie] / (1 - r21[ie] * rb[ie]))[None, :]
    xf_ = (tab.t21[jf] / (1 - r21[jf] * rb[jf]))[:, None]
    ye = (tau[ie] * r21[ie] / (1 - rho[ie] * r21[ie]))[None, :]
    yf = (tau[jf] * r21[jf] / (1 - rho[jf] * r21[jf]))[:, None]
    a = xe_ * (1 + ye * yf) * xf_
    b = xe_ * (ye + yf) * xf_
    return a * mb + b * mf, a * mf + b * mb                 # (Mb, Mf)


fluorescence_jit = jax.jit(fluorescence, static_argnames=("grid", "source", "variant", "settings"))
