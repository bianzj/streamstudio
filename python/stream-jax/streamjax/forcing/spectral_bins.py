"""Static grouping of the 1 nm reference solar spectra in STREAM and FacetEB."""
from operator import index
from typing import NamedTuple

import jax.numpy as jnp
from jax.ops import segment_sum
from jax.tree_util import register_static

from streamjax.core.settings import resolve


@register_static
class SpectralWindows(NamedTuple):
    """Windows expressed as edges in nm, with shared samples for FacetEB quadrature."""

    edges_nm: tuple[int, ...]
    shared_endpoints: bool = False


class SolarBins(NamedTuple):
    """First and last are 1 nm sample offsets. STREAM uses excluded upper bounds, while FacetEB
    shares its upper endpoint with the next window.
    The final axis of direct, diffuse and photon indexes windows.
    """
    first: jnp.ndarray
    last: jnp.ndarray
    direct: jnp.ndarray
    diffuse: jnp.ndarray
    photon: jnp.ndarray
    direct_total: jnp.ndarray
    diffuse_total: jnp.ndarray
    windows: SpectralWindows | None = None


# 按窗口存放直射法向量、水平散射量和参与计算的掩码。
class FacetWindowIrradiance(NamedTuple):
    direct_normal: jnp.ndarray
    diffuse_horizontal: jnp.ndarray
    active: jnp.ndarray


def spectral_bins(direct, diffuse, *, width=None, variant="st", settings=None):
    """Group a trailing axis sampled every 1 nm. STREAM sums reference weights over disjoint bins.
    FacetEB integrates per-µm profiles on shared endpoints using the trapezoidal rule and a
    factor of 0.001.
    The resulting photon factors are in µmol/J.
    """
    s = resolve(variant, settings, ("st", "fe"), "spectral_bins")
    if variant == "fe":
        return _spectral_bins_fe(direct, diffuse, width, s)
    first_nm, width, length, windows = _grid(width, s)
    direct, diffuse = _spectrum(direct, length), _spectrum(diffuse, length)
    direct, diffuse = jnp.broadcast_arrays(direct, diffuse)
    return _spectral_bins_st(direct, diffuse, first_nm, width, length, windows, s)


def bin_spectrum(spectrum, *, width=None, variant="st", settings=None):
    """Return each bin's arithmetic mean along the last axis, with native tail merging."""
    s = resolve(variant, settings, ("st",), "bin_spectrum")
    first_nm, width, length, windows = _grid(width, s)
    spectrum = _spectrum(spectrum, length)
    first, last = _ranges(first_nm, windows)
    return _sums(spectrum, width, first_nm, windows) / (last - first)


# 构造像元光谱网格并返回窗口边界。
def _grid(width, s):
    first_nm = index(s["param.spectral.first_nm"])
    last_nm = index(s["param.spectral.last_nm"])
    width = max(1, index(s["param.spectral.bin_nm"] if width is None else width))
    length = last_nm - first_nm + 1
    count = max(length // width, 1)
    edges = tuple(range(first_nm, first_nm + count * width, width)) + (last_nm + 1,)
    par_end = index(s["param.spectral.par_last_nm"]) + 1
    if first_nm < par_end < last_nm + 1 and par_end not in edges:
        edges = tuple(sorted((*edges, par_end)))
    return first_nm, width, length, SpectralWindows(edges)


# 将输入光谱整理为网格可用的数值序列。
def _spectrum(values, length):
    values = jnp.asarray(values)
    if not values.ndim or values.shape[-1] != length:
        raise ValueError(f"Expected {length} samples along the last spectral axis")
    return values


# 用相邻偏移量生成每个窗口的起止索引。
def _ranges(first_nm, windows):
    offsets = jnp.asarray(windows.edges_nm) - first_nm
    return offsets[:-1], offsets[1:]


def _sums(values, width, first_nm, windows):
    """Sum regular bins and replace the bin split by the PAR edge when necessary."""
    count = max(values.shape[-1] // width, 1)
    tail_start = (count - 1) * width
    heads = values[..., :tail_start].reshape((*values.shape[:-1], count - 1, width)).sum(axis=-1)
    tail = values[..., tail_start:].sum(axis=-1, keepdims=True)
    regular = jnp.concatenate((heads, tail), axis=-1)
    if len(windows.edges_nm) == count + 1:
        return regular
    edge = next(offset for offset in (nm - first_nm for nm in windows.edges_nm[1:-1])
                if offset % width or offset > tail_start)
    group = min(edge // width, count - 1)
    stop = (group + 1) * width if group < count - 1 else values.shape[-1]
    par = values[..., group * width:edge].sum(axis=-1, keepdims=True)
    remainder = values[..., edge:stop].sum(axis=-1, keepdims=True)
    return jnp.concatenate((regular[..., :group], par, remainder, regular[..., group + 1:]), axis=-1)


# 按像元谱窗累计直散辐射、光子量及宽波段总量。
def _spectral_bins_st(direct, diffuse, first_nm, width, length, windows, s):
    first, last = _ranges(first_nm, windows)
    wavelengths = jnp.arange(first_nm, first_nm + length)
    weight = _sums((direct + diffuse) * wavelengths, width, first_nm, windows)
    direct = _sums(direct, width, first_nm, windows)
    diffuse = _sums(diffuse, width, first_nm, windows)
    total = direct + diffuse
    positive = total > 0.0
    mean_nm = jnp.where(positive, weight / jnp.where(positive, total, 1.0), first_nm + 0.5 * (first + last - 1))
    within_par = ((first_nm + first >= s["param.spectral.par_first_nm"]) &
                  (first_nm + last - 1 <= s["param.spectral.par_last_nm"]))
    photon = jnp.where(within_par, mean_nm / s["const.photon_divisor"], 0.0)
    return SolarBins(first, last, direct, diffuse, photon, direct.sum(axis=-1), diffuse.sum(axis=-1), windows)


# 面元相邻谱窗共用端点，网格长度包含末端波长。
def _grid_fe(width, s):
    first_nm = index(s["param.spectral.first_nm"])
    last_nm = index(s["param.spectral.last_nm"])
    par_end = index(s["param.spectral.par_last_nm"])
    # FacetEB clamps the configured spectral acceleration width to 1–1000 nm.
    width = min(1000, max(1, index(s["param.spectral.bin_nm"] if width is None else width)))
    edges = [first_nm]
    while edges[-1] < last_nm:
        first = edges[-1]
        stop = min(first + width, last_nm)
        if first < par_end < stop:
            stop = par_end
        edges.append(stop)
    return first_nm, last_nm - first_nm + 1, SpectralWindows(tuple(edges), shared_endpoints=True)


def _trapezoidal_windows(values, first, last):
    """Sum adjacent sample pairs over the shared-endpoint FacetEB windows. Each pair spans 1 nm."""
    pairs = 0.5 * (values[..., :-1] + values[..., 1:])
    sample = jnp.arange(pairs.shape[-1])
    window = jnp.searchsorted(last, sample, side="right")
    window = jnp.where(sample < first[0], -1, window)
    totals = segment_sum(jnp.moveaxis(pairs, -1, 0), window, num_segments=last.shape[0], indices_are_sorted=True)
    return jnp.moveaxis(totals, 0, -1)


# 在面元共享端点网格上汇总直散谱和光子量。
def _spectral_bins_fe(direct, diffuse, width, s):
    first_nm, length, windows = _grid_fe(width, s)
    direct, diffuse = jnp.broadcast_arrays(_spectrum(direct, length), _spectrum(diffuse, length))
    first, last = _ranges(first_nm, windows)
    wavelength = first_nm + jnp.arange(length)
    weight = jnp.maximum(direct + diffuse, 0.0)
    window_weight = _trapezoidal_windows(weight, first, last)
    weighted_nm = _trapezoidal_windows(weight * wavelength, first, last)
    positive = window_weight > 0.0
    midpoint = first_nm + 0.5 * (first + last)
    mean_nm = jnp.where(positive, weighted_nm / jnp.where(positive, window_weight, 1.0), midpoint)
    inside_par = (first_nm + first >= s["param.spectral.par_first_nm"]) & (
        first_nm + last <= s["param.spectral.par_last_nm"]
    )
    photon = jnp.where(inside_par, mean_nm / s["const.photon_divisor"], 0.0)
    # Sample-to-sample integration is on a 1 nm grid; the input profiles are per µm.
    direct = _trapezoidal_windows(direct, first, last) / 1000
    diffuse = _trapezoidal_windows(diffuse, first, last) / 1000
    return SolarBins(first, last, direct, diffuse, photon, direct.sum(axis=-1), diffuse.sum(axis=-1), windows)


def facet_window_irradiance(bins, sw_down, cosine_solar_zenith, *, settings=None):
    """Return integrated direct-normal and diffuse-horizontal irradiances (W/m²) for each FacetEB
    window.
    The beam ceiling transfers unused horizontal direct power into the diffuse term.
    """
    s = resolve("fe", settings, ("fe",), "facet_window_irradiance")
    if bins.windows is None or not bins.windows.shared_endpoints:
        raise ValueError("FacetEB irradiance requires shared-endpoint solar windows")
    sw, cosine = jnp.broadcast_arrays(sw_down, cosine_solar_zenith)
    direct_horizontal = sw * bins.direct_total
    beam = ((cosine > s["param.spectral.beam_cosine_min"]) & (sw > 0.0)
            & (bins.direct_total > s["param.spectral.direct_integral_min"]))
    safe_cosine = jnp.where(beam, cosine, 1.0)
    safe_horizontal = jnp.where(beam, direct_horizontal, 1.0)
    factor = jnp.where(beam, jnp.minimum(s["param.spectral.direct_normal_max"], direct_horizontal / safe_cosine)
                       / safe_horizontal, 0.0)
    kept = jnp.clip(factor * jnp.maximum(cosine, 0.0), 0.0, 1.0)
    normal = sw[..., None] * bins.direct * factor[..., None]
    sky = sw[..., None] * (bins.diffuse + bins.direct * (1 - kept[..., None]))
    active = (sw[..., None] > 0.0) & (bins.direct + bins.diffuse > s["param.spectral.window_weight_min"])
    return FacetWindowIrradiance(jnp.where(active, normal, 0.0), jnp.where(active, sky, 0.0), active)
