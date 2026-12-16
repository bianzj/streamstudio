"""Optical coefficient tables (``optics.tables``), JAX.

Entry functions: :func:`make_tables` (build :class:`OpticsTables` from the shared coefficient table), :func:`load_optipar`.

Everything that depends only on the coefficient table (the interface transmittances ``tav`` at 59/90/40 degrees, the
water-film terms of BSM) is computed once here, so ``calctav`` is not part of the differentiated graph. Column map as
``FileIO::readDefined`` (``H:src/base/compo.cpp``). Settings: ``const.pi_engine`` (the engine's 7-digit pi, through
:func:`streamjax.optics.leaf.calctav`), ``param.bsm.water_film``.
"""
from __future__ import annotations

from ctypes import CDLL, c_float
from ctypes.util import find_library
from functools import lru_cache
from operator import index
from os import PathLike, name as os_name
from pathlib import Path
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from streamjax.core.settings import VARIANTS, check_variant, resolve
from streamjax.optics._sources import NATIVE_OPTICS
from streamjax.optics.prospect import _calctav, _calctav_formula

PROSPECT_COEFFICIENTS = NATIVE_OPTICS / "optipar_new.csv"

N_WAVELENGTH = 2001                       # optipar rows: 400..2400 nm, 1 nm
# 2026-12-15：像元多光谱 / 高光谱成像网格 400–2500 nm（C++ constants.h kOpticalSpectralCount）
OPTICAL_N_WAVELENGTH = 2101


class OpticsTables(NamedTuple):
    """Coefficient table plus every quantity that does not depend on parameters."""
    wl: jnp.ndarray
    # PROSPECT
    nr: jnp.ndarray
    kab: jnp.ndarray
    kw: jnp.ndarray
    kdm: jnp.ndarray
    ks: jnp.ndarray
    kca: jnp.ndarray           # carotenoids (optipar column 3)
    kant: jnp.ndarray          # anthocyanins (optipar column 11)
    talf: jnp.ndarray
    ralf: jnp.ndarray
    t12: jnp.ndarray
    r12: jnp.ndarray
    t21: jnp.ndarray
    r21: jnp.ndarray
    # BSM
    gsv1: jnp.ndarray
    gsv2: jnp.ndarray
    gsv3: jnp.ndarray
    tw: jnp.ndarray            # exp(-kw * film)
    ratio_tav: jnp.ndarray     # calctav(90, 2/nw) / calctav(90, 2)
    p: jnp.ndarray             # 1 - calctav(90, nw)/nw^2
    rw: jnp.ndarray            # 1 - calctav(40, nw)
    # Fluorescence emission spectra (optipar columns 13, 7, 8): combined, PSI, PSII
    phi: jnp.ndarray
    phi_i: jnp.ndarray
    phi_ii: jnp.ndarray


def load_optipar(path: str | PathLike, *, variant="fe") -> np.ndarray:
    """Read the shared CSV or a legacy stream-engine whitespace table."""
    check_variant(variant, VARIANTS, "load_optipar")
    dtype = np.float32 if variant == "st" else np.float64
    if Path(path).suffix.lower() == ".csv":
        data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=dtype)
    else:
        data = np.loadtxt(path, dtype=dtype)
    if data.ndim != 2 or data.shape[0] != N_WAVELENGTH or data.shape[1] < 18:
        raise ValueError(f"{path}: expected {N_WAVELENGTH} rows x >=18 columns, got {data.shape}")
    return data


@lru_cache(maxsize=1)
def _single_precision_math():
    """Use the native float32 libm entry points where available."""
    try:
        library = CDLL("ucrtbase.dll" if os_name == "nt" else find_library("m"))
        sine, log = library.sinf, library.logf
    except (OSError, AttributeError):
        return (
            lambda x: np.float32(np.sin(np.float64(x))),
            lambda x: np.log(x.astype(np.float64)).astype(np.float32),
        )
    for function in (sine, log):
        function.argtypes = [c_float]
        function.restype = c_float
    return sine, np.vectorize(log, otypes=[np.float32])


def _calctav_st(alfa_deg, nr, pi_engine):
    """Match the STREAM interface calculation before promoting into the JAX graph."""
    radians = np.float32(alfa_deg) * (np.float32(pi_engine) / np.float32(180))
    sine, log = _single_precision_math()
    # A one-ULP difference in logf can survive the cancellation of the polarized terms.
    return _calctav_formula(alfa_deg, np.asarray(nr, dtype=np.float32), np.float32(sine(radians)), np, log)


def extend_optipar(data, count: int = OPTICAL_N_WAVELENGTH) -> np.ndarray:
    """2026-12-15：把 400–2400 nm（2001 行）的系数表外延到 400–2500 nm（``count`` 行），与 C++
    ``extendOptCoeffToOpticalGrid``（models/engine/shared/imaging/physics/optics.cpp:96-133）同一公式、同为 float32 运算。

    前 2001 行原样保留（逐位不变）；2401–2500 nm：u = step/100，nr − 0.0138u，kw + 34.4(0.4u + 0.6u²)，
    kdm + 7.2u，GSV1/2 ×(1 − 0.15u)，GSV3 ×(1 − 0.035u)，nw − 0.015u，其余色素与荧光列（kab、kca、ks、φ、kcant …）为 0。
    """
    d = np.asarray(data)
    base = d.shape[0]
    if base == 0 or base >= count:
        return d
    f = np.float32
    extra = count - base
    step = np.arange(1, extra + 1, dtype=np.int64)
    u = step.astype(f) / f(extra)                       # static_cast<float>(step) / static_cast<float>(extra)
    last = d[-1].astype(f)
    rows = np.zeros((extra, d.shape[1]), dtype=f)
    rows[:, 0] = (400 + base - 1 + step).astype(f)      # kFirstWavelength + baseN - 1 + step
    rows[:, 1] = last[1] - f(0.0138) * u
    rows[:, 5] = last[5] + f(34.4) * (f(0.4) * u + f(0.6) * u * u)
    rows[:, 6] = last[6] + f(7.2) * u
    rows[:, 14] = last[14] * (f(1.0) - f(0.15) * u)
    rows[:, 15] = last[15] * (f(1.0) - f(0.15) * u)
    rows[:, 16] = last[16] * (f(1.0) - f(0.035) * u)
    rows[:, 17] = last[17] - f(0.015) * u
    return np.concatenate((d, rows.astype(d.dtype)), axis=0)


def make_tables(optipar: str | PathLike | np.ndarray = PROSPECT_COEFFICIENTS,
                dtype=jnp.float64, *, variant="fe", settings=None, optical_grid=False) -> OpticsTables:
    """Build :class:`OpticsTables` from a coefficient table or its loaded array.

    This is a host preparation step. Loaded arrays use the same 2001-row
    wavelength grid as the CSV. Column map from ``FileIO::readDefined``:
    0 wl, 1 nr, 2 Kab, 4 Ks, 5 Kw,
    6 Kdm, 14..16 GSV1..3, 17 nw. ``dtype`` selects the storage precision.
    STREAM precomputes interface terms in float32 before casting to that dtype.
    ``optical_grid=True`` (2026-12-15) extends the table to the 400–2500 nm imaging grid with
    :func:`extend_optipar`; the first 2001 rows are unchanged. EB shortwave keeps the 2001-row table.
    """
    s = resolve(variant, settings, VARIANTS, "make_tables")
    pi_engine, film = s["const.pi_engine"], s["param.bsm.water_film"]
    d = load_optipar(optipar, variant=variant) if isinstance(optipar, (str, PathLike)) else np.asarray(optipar)
    if variant == "st":
        d = d.astype(np.float32, copy=False)
    if optical_grid:
        # 2026-12-15：成像网格 400–2500 nm（C++ image.cpp 用 extendOptCoeffToOpticalGrid 后的系数算叶片与 BSM 光谱）
        count = index(s["param.spectral.optical_last_nm"]) - index(s["param.spectral.first_nm"]) + 1
        d = extend_optipar(d, count)
    convert = lambda value: jnp.asarray(value, dtype=dtype)
    c = lambda i: convert(d[:, i])
    if variant == "st":
        nr, kw = d[:, 1], d[:, 5]
        calctav = lambda alfa, nr: _calctav_st(alfa, nr, pi_engine)
    else:
        nr, kw = c(1), c(5)
        calctav = lambda alfa, nr: _calctav(alfa, nr, pi_engine)
    t12 = calctav(90, nr)
    talf = calctav(59, nr)
    t21 = t12 / (nr * nr)
    # Both engines call the float32 interface kernel for BSM's water film.
    # Preserve that rounding in the static table while differentiating the BSM parameters at the requested precision.
    nw = d[:, 17].astype(np.float32, copy=False)
    water_tav90 = _calctav_st(90, nw, pi_engine)
    ratio_tav = _calctav_st(90, 2.0 / nw, pi_engine) / _calctav_st(90, 2.0, pi_engine)
    water_reflection = 1.0 - _calctav_st(40, nw, pi_engine)
    return OpticsTables(
        wl=c(0), nr=convert(nr), kab=c(2), kw=convert(kw), kdm=c(6), ks=c(4), kca=c(3), kant=c(11),
        talf=convert(talf), ralf=convert(1 - talf), t12=convert(t12), r12=convert(1 - t12),
        t21=convert(t21), r21=convert(1 - t21),
        gsv1=c(14), gsv2=c(15), gsv3=c(16),
        tw=convert(np.exp(-d[:, 5].astype(np.float32, copy=False) * film)),
        ratio_tav=convert(ratio_tav),
        p=convert(1 - water_tav90 / nw / nw),
        rw=convert(water_reflection),
        phi=c(13), phi_i=c(7), phi_ii=c(8),
    )
