"""Energy-balance window optics with the native FacetEB texture and background adapters."""
from typing import NamedTuple

import jax.numpy as jnp

from streamjax.core.settings import resolve
from streamjax.forcing.spectral_bins import _grid_fe, _ranges, _trapezoidal_windows, bin_spectrum
from streamjax.obs.planck import _planck_st
from streamjax.optics.hapke import hapke_energy_reflectance


class WindowOptics(NamedTuple):
    """Facet-side optical fractions and direct irradiance with trailing window axis."""
    reflectance: jnp.ndarray
    transmittance: jnp.ndarray
    direct_irradiance: jnp.ndarray


def window_average(values, spectral_weight=None, *, windows=None, width=None, fallback=0.0,
                   variant="fe", settings=None):
    """Average trailing material samples over the engine's spectral windows.

    FacetEB uses positive solar weights and half-weighted common endpoints.
    Its out-of-range material samples repeat the last supplied value. STREAM
    uses its existing unweighted, half-open spectral groups.
    """
    s = resolve(variant, settings, ("fe", "st"), "window_average")
    if variant == "st":
        if spectral_weight is not None or windows is not None:
            raise ValueError("STREAM window_average uses the static arithmetic spectral groups")
        return bin_spectrum(values, width=width, variant=variant, settings=s)
    if spectral_weight is None:
        raise ValueError("FacetEB window_average requires the solar spectral weights")
    return _window_average_fe(values, spectral_weight, windows, width, fallback, s)


def _window_average_fe(values, spectral_weight, windows, width, fallback, s):
    """Reduce the native spectral grid to solar-weighted window means."""
    first_nm, length, default = _grid_fe(width, s)
    if windows is None:
        windows = default
    if (not windows.shared_endpoints or len(windows.edges_nm) < 2
            or windows.edges_nm[0] < first_nm or windows.edges_nm[-1] >= first_nm + length
            or any(a >= b for a, b in zip(windows.edges_nm, windows.edges_nm[1:]))):
        raise ValueError("Invalid FacetEB shared-endpoint optical windows")
    if width is not None and windows != default:
        raise ValueError("Explicit windows and width describe different FacetEB partitions")
    weight = jnp.maximum(jnp.asarray(spectral_weight), 0.0)
    if weight.ndim == 0 or weight.shape[-1] != length:
        raise ValueError(f"Expected {length} samples along the solar spectral axis")
    values = jnp.empty((0,)) if values is None else jnp.atleast_1d(values)
    fallback = jnp.asarray(fallback)
    first, last = _ranges(first_nm, windows)
    if values.shape[-1] == 0:
        leading = jnp.broadcast_shapes(weight.shape[:-1], values.shape[:-1], fallback.shape)
        return jnp.broadcast_to(fallback[..., None], (*leading, len(windows.edges_nm) - 1))
    samples = jnp.take(values, jnp.minimum(jnp.arange(length), values.shape[-1] - 1), axis=-1)
    numerator = _trapezoidal_windows(samples * weight, first, last)
    denominator = _trapezoidal_windows(weight, first, last)
    has_weight = denominator > 0.0
    midpoint = (first + last) // 2
    return jnp.where(has_weight, numerator / jnp.where(has_weight, denominator, 1.0), samples[..., midpoint])


def _broadband_fe(values, fallback, s):
    """Resolve a fallback scalar albedo from the broadband material entries."""
    values = jnp.empty((0,)) if values is None else jnp.atleast_1d(values)
    fallback = jnp.asarray(fallback)
    count = values.shape[-1]
    if count == 0:
        return jnp.broadcast_to(fallback, jnp.broadcast_shapes(values.shape[:-1], fallback.shape))
    finite = jnp.isfinite(values)
    if count == 1:
        return jnp.where(finite[..., 0], values[..., 0], fallback)
    if count == 2:
        visible = jnp.where(finite[..., 0], values[..., 0], fallback)
        infrared = jnp.where(finite[..., 1], values[..., 1], visible)
        return (s["param.spectral.fallback_visible_fraction"] * visible
                + s["param.spectral.fallback_nir_fraction"] * infrared)
    wavelength = jnp.linspace(s["param.spectral.first_nm"], s["param.spectral.last_nm"], count)
    solar = _planck_st(s["param.spectral.fallback_planck_temperature"], wavelength, s)
    weights = jnp.where(finite, solar, 0.0)
    total = jnp.sum(weights, axis=-1)
    weighted = jnp.sum(weights * jnp.where(finite, values, 0.0), axis=-1)
    return jnp.where(total > 0.0, weighted / jnp.where(total > 0.0, total, 1.0), fallback)


def _material_windows_fe(broadband, spectrum, spectral_weight, windows, width, fallback, s):
    """Prefer spectral samples and use the broadband fallback when they are absent."""
    if spectrum is not None and jnp.atleast_1d(spectrum).shape[-1] > 0:
        return _window_average_fe(spectrum, spectral_weight, windows, width, fallback, s)
    mean = _broadband_fe(broadband, fallback, s)
    return _window_average_fe(None, spectral_weight, windows, width, mean, s)


def facet_window_optics(reflectance, transmittance, spectral_weight, *, cosine_incidence, sunlit_fraction,
                        direct_normal, diffuse, energy_reflectance=None, energy_transmittance=None, windows=None,
                        width=None, is_object=False, texture_factor=1.0, hapke_strength=0.0,
                        material_index=None, settings=None):
    """Construct one side's FacetEB window optics and plane-projected direct flux.

    Material spectra and irradiances end in a spectral axis. Side properties
    such as cosine, sunlit fraction, texture and object flag use leading
    dimensions. ``is_object`` is the native facet partition predicate that
    bypasses the background Hapke energy correction. For indexed material
    tables, use energy spectra shaped (materials, samples) and one material
    index per facet. The window averaging is done before the per-side gather.
    """
    s = resolve("fe", settings, ("fe",), "facet_window_optics")
    return _facet_window_optics_fe(reflectance, transmittance, spectral_weight, cosine_incidence, sunlit_fraction,
                                   direct_normal, diffuse, energy_reflectance, energy_transmittance, windows, width,
                                   is_object, texture_factor, hapke_strength, material_index, s)


def _facet_window_optics_fe(reflectance, transmittance, spectral_weight, cosine_incidence, sunlit_fraction,
                            direct_normal, diffuse, energy_reflectance, energy_transmittance, windows, width,
                            is_object, texture_factor, hapke_strength, material_index, s):
    """Resolve each side's texture, beam projection and energy albedo."""
    is_object = jnp.asarray(is_object, dtype=bool)
    rho_fallback = jnp.where(is_object, s["param.spectral.leaf_reflectance_fallback"],
                             s["param.spectral.ground_reflectance_fallback"])
    tau_fallback = jnp.where(is_object, s["param.spectral.leaf_transmittance_fallback"],
                             s["param.spectral.ground_transmittance_fallback"])
    if material_index is None:
        rho = _material_windows_fe(reflectance, energy_reflectance, spectral_weight, windows, width, rho_fallback, s)
        tau = _material_windows_fe(transmittance, energy_transmittance, spectral_weight, windows, width, tau_fallback, s)
    else:
        idx = jnp.asarray(material_index)
        if idx.ndim != 1 or not jnp.issubdtype(idx.dtype, jnp.integer):
            raise ValueError("indexed FacetEB optics need one integer material index per facet")
        if energy_reflectance is None or energy_transmittance is None:
            raise ValueError("indexed FacetEB optics need both energy material spectra")
        material_rho, material_tau = map(jnp.asarray, (energy_reflectance, energy_transmittance))
        if material_rho.ndim != 2 or material_rho.shape != material_tau.shape or not material_rho.size:
            raise ValueError("energy material spectra must share nonempty (materials, samples) axes")
        rho = jnp.take(_window_average_fe(material_rho, spectral_weight, windows, width, 0.0, s), idx, axis=-2)[..., None, :]
        tau = jnp.take(_window_average_fe(material_tau, spectral_weight, windows, width, 0.0, s), idx, axis=-2)[..., None, :]
    rho = jnp.clip(rho * jnp.asarray(texture_factor)[..., None], 0.0, 1.0)
    tau = jnp.clip(tau, 0.0, 1.0 - rho)
    cosine = jnp.maximum(jnp.asarray(cosine_incidence), 0.0)[..., None]
    direct = jnp.clip(jnp.asarray(sunlit_fraction), 0.0, 1.0)[..., None] * cosine * jnp.asarray(direct_normal)
    strength = hapke_strength if isinstance(hapke_strength, (float, int)) else jnp.asarray(hapke_strength)[..., None]
    background_reflectance = hapke_energy_reflectance(rho, cosine, direct, jnp.asarray(diffuse), strength, settings=s)
    optical = jnp.where(is_object[..., None], rho, background_reflectance)
    return WindowOptics(*jnp.broadcast_arrays(optical, jnp.minimum(tau, 1.0 - optical), direct))
