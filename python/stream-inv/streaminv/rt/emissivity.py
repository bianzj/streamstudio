"""TiRT direct and analytical multiple-scattering component coefficients."""
import numpy as np
from streaminv.rt.scatter import multiple_scattering_analytical_sunlit


def emissivity_direct(Pcom, Ecom):
    proportions = np.asarray(Pcom, dtype=float)
    emissivity = np.asarray(Ecom, dtype=float)
    if emissivity.ndim == 1 and proportions.ndim > 1:
        emissivity = emissivity.reshape((-1,) + (1,) * (proportions.ndim - 1))
    weighted = proportions * emissivity
    return weighted, np.sum(weighted, axis=0)


def emissivity_scatter_analytical(lai, emis_l, emis_s, vza, sza):
    sun, shade = multiple_scattering_analytical_sunlit(
        lai, vza, sza, 1. - np.asarray(emis_s), 1. - np.asarray(emis_l))
    sun, shade = np.broadcast_arrays(sun, shade)
    zero = np.zeros_like(sun)
    weighted = np.asarray([zero, zero, sun, shade])
    return weighted, np.sum(weighted, axis=0)
