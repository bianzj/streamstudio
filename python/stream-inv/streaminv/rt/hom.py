"""Homogeneous canopy scene model used by the SLSTR LSCT retrieval."""


# ---------------------------------------------------------------------------
# SLSTR case dependencies, moved verbatim from the run project on 2026-09-16
# ---------------------------------------------------------------------------
import numpy
import numpy as np
from streaminv.rt.emissivity import emissivity_direct, emissivity_scatter_analytical
from streaminv.rt.physicsF import inv_planck, planck
from streaminv.rt.proportion import proportion_bidirectional_hom_one
from streaminv.rt.radiance import radiance_direct, radiance_scatter

MODEL_VERSION = 'tirt_hom_20261101_782e835'
TIRT_SOURCE_COMMIT = '782e83574b9d8885494c4f3114220acdbceacc04'


def component_emissivities(lai, hspot, emissivity_soil, emissivity_leaf, vza, sza, raa):
    """Four TiRT coefficients, shape (4, ...); order soil sun/shade, leaf sun/shade.

    Angles are degrees. Includes the TiRT analytical leaf-source scattering.
    Arrays broadcast pixel by pixel; this introduces no runtime TiRT dependency.
    """
    lai, hspot, es, ev, vza, sza, raa = np.broadcast_arrays(*[np.asarray(a, float) for a in
        (lai, hspot, emissivity_soil, emissivity_leaf, vza, sza, raa)])
    relative = np.where(vza < 0., raa + 180., raa)
    view = np.clip(np.abs(vza), 0., 89.999)
    solar = np.clip(sza, 0., 89.999)
    proportions = proportion_bidirectional_hom_one(lai, hspot, view, solar, relative)
    direct, _ = emissivity_direct(proportions, np.asarray([es, es, ev, ev]))
    scatter, _ = emissivity_scatter_analytical(lai, ev, es, view, solar)
    return np.asarray(direct) + scatter



class Hom():

    ### structual variables
    leaf_area_index = 1.0
    clumping_index = 1.0
    leaf_average_inclination_angle = 53
    hspot = 0.2
    G = 0.5
    wavelength = 10.5

    ### optical and thermal variables
    number_band = 1
    # 2026-12-08 参数统一：缺省叶片发射率 0.985 → 0.975（classes.json 1 − reflTir；streamcore.unified_params.LEAF_EMISSIVITY）
    emissivity_leaf = np.asarray([0.975])
    emissivity_soil = np.asarray([0.955])

    temperature_leaf_sunlit = np.asarray([303])
    temperature_leaf_shaded = np.asarray([300])
    temperature_soil_sunlit = np.asarray([303])
    temperature_soil_shaded = np.asarray([300])

    ### viewing and solar gemoetry
    number_angle = 1
    viewing_zenith_angle = np.asarray([10])
    solar_zenith_angle = np.asarray([25])
    relative_azimuth_angle = np.asarray([0])

    def set_structure(self,leaf_area_index,hspot):
        self.leaf_area_index = leaf_area_index
        self.hspot = hspot

    def set_thermal(self,temperature_soil_sunlit,temperature_soil_shaded,temperature_leaf_sunlit,temperature_leaf_shaded,):
        self.temperature_soil_shaded = np.asarray(temperature_soil_shaded)
        self.temperature_soil_sunlit = np.asarray(temperature_soil_sunlit)
        self.temperature_leaf_sunlit = np.asarray(temperature_leaf_sunlit)
        self.temperature_leaf_shaded = np.asarray(temperature_leaf_shaded)

    def set_optical(self,wavelength,emissivity_soil,emissivity_leaf):
        self.wavelength = wavelength
        self.emissivity_soil = emissivity_soil
        self.emissivity_leaf = emissivity_leaf


    def set_angle(self, view_zenith_angle, solar_zenith_angle, relative_azimuth_angle):
        angles = np.broadcast_arrays(*[np.atleast_1d(np.asarray(a, dtype=float)) for a in
            (view_zenith_angle, solar_zenith_angle, relative_azimuth_angle)])
        self.viewing_zenith_angle, self.solar_zenith_angle, self.relative_azimuth_angle = angles
        self.number_angle = angles[0].size

    def run_emis(self, ifradiance=0):
        return component_emissivities(self.leaf_area_index, self.hspot,
            self.emissivity_soil, self.emissivity_leaf,
            self.viewing_zenith_angle, self.solar_zenith_angle, self.relative_azimuth_angle)

    def run(self, ifradiance=0):
        temperatures = np.asarray([self.temperature_soil_sunlit,
            self.temperature_soil_shaded, self.temperature_leaf_sunlit,
            self.temperature_leaf_shaded], dtype=float)
        # Legacy helper is temperature-first: pass the configured wavelength.
        sources = planck(temperatures.copy(), self.wavelength)
        self.radiance = radiance_direct(self.run_emis(), sources)
        return self.radiance if ifradiance == 1 else inv_planck(self.radiance, self.wavelength)

