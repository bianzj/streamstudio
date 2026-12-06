"""TiRT bounded four-component homogeneous geometry; angles in degrees."""
import numpy as np
from streaminv.rt.gap import gap_probability_hom_analytical
from streaminv.rt.hotspot import hotspot_analytical, hotspot_layer


def proportion_bidirectional_hom_one(lai, hspot, vza, sza, vsa):
    lai, hspot, vza, sza, vsa = np.broadcast_arrays(
        *[np.asarray(a, dtype=float) for a in (lai, hspot, vza, sza, vsa)])
    # Match TiRT vegetation_proportions: negative principal-plane zenith
    # is the opposite azimuth, and the horizon is evaluated as a limit.
    vsa = np.where(vza < 0, vsa + 180., vsa)
    vza = np.clip(np.abs(vza), 0., 89.999)
    sza = np.clip(sza, 0., 89.999)
    relative = np.abs((vsa + 180.) % 360. - 180.)
    hotspot = np.maximum(hspot, 1e-12)
    soil = np.clip(gap_probability_hom_analytical(lai, vza), 0., 1.)
    leaf = 1. - soil
    with np.errstate(all='ignore'):
        sun_soil = hotspot_layer(lai, hotspot, vza, sza, relative)
        sun_leaf = hotspot_analytical(np.maximum(lai, 1e-12), hotspot, vza, sza, relative)
    # Same marginal-probability bounds as TiRT's public canopy geometry.
    sun_soil = np.clip(sun_soil, 0., soil)
    sun_leaf = np.where(lai == 0., 0., np.clip(sun_leaf, 0., leaf))
    return sun_soil, soil - sun_soil, sun_leaf, leaf - sun_leaf
