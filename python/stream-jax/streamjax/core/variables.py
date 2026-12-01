"""Canonical boundary-variable names and units from unified-modules.md."""
from types import MappingProxyType
from typing import NamedTuple


class Variable(NamedTuple):
    """Reference unit and meaning for one name in the module registry."""

    unit: str
    description: str


VARIABLES = MappingProxyType({
    "t": Variable("K", "Surface temperature"),
    "t_prev": Variable("K", "Previous-node surface temperature"),
    "t_hist": Variable("K", "Surface or subsurface thermal history"),
    "dt": Variable("s", "Elapsed time between energy-balance nodes"),
    "dt_leaf": Variable("K", "Leaf temperature update"),
    "ta": Variable("K", "Air temperature"),
    "ea": Variable("hPa", "Air vapour pressure"),
    "p": Variable("hPa", "Air pressure"),
    "u": Variable("m s-1", "Reference wind speed"),
    "co2_ppm": Variable("ppm", "Carbon dioxide mole fraction"),
    "ci_ppm": Variable("ppm", "Intercellular carbon dioxide mole fraction"),
    "cs_leaf": Variable("ppm", "Carbon dioxide mole fraction at the leaf surface"),
    "es_leaf": Variable("hPa", "Vapour pressure at the leaf surface"),
    "o2_permil": Variable("‰", "Oxygen mole fraction"),
    "rho_air": Variable("kg m-3", "Wet-air density"),
    "sw_down": Variable("W m-2", "Downwelling shortwave on a horizontal plane"),
    "lw_down": Variable("W m-2", "Downwelling longwave on a horizontal plane"),
    "sw_abs": Variable("W m-2", "Absorbed shortwave"),
    "sw_inc": Variable("W m-2", "Incident shortwave"),
    "sw_direct_abs": Variable("W m-2", "Absorbed direct shortwave"),
    "par_abs": Variable("µmol m-2 s-1", "Absorbed PAR photons"),
    "lw_in": Variable("W m-2", "Incident longwave"),
    "rho_lambda": Variable("1", "Spectral reflectance"),
    "tau_lambda": Variable("1", "Spectral transmittance"),
    "rho_tir": Variable("1", "Thermal infrared reflectance"),
    "tau_tir": Variable("1", "Thermal infrared transmittance"),
    "eps": Variable("1", "Emissivity"),
    "f_sun": Variable("1", "Sunlit area fraction"),
    "rn": Variable("W m-2", "Net radiation"),
    "h": Variable("W m-2", "Sensible heat, positive away from the surface"),
    "dh_dt": Variable("W m-2 K-1", "Sensible heat slope with surface temperature"),
    "le": Variable("W m-2", "Latent heat, positive away from the surface"),
    "dle_dt": Variable("W m-2 K-1", "Latent heat slope with surface temperature"),
    "g": Variable("W m-2", "Storage heat, positive into the surface"),
    "dg_dt": Variable("W m-2 K-1", "Storage heat slope with surface temperature"),
    "g_slope": Variable("W m-2 K-1", "Temperature coefficient of the affine storage flux"),
    "g_offset": Variable("W m-2", "Intercept of the affine storage flux"),
    "pv": Variable("W m-2", "Photovoltaic energy yield"),
    "dpv_dt": Variable("W m-2 K-1", "Photovoltaic yield slope with surface temperature"),
    "melt": Variable("W m-2", "Melting heat sink"),
    "ra": Variable("s m-1", "Aerodynamic resistance"),
    "ra_soil": Variable("s m-1", "Soil aerodynamic resistance"),
    "rb": Variable("s m-1", "Boundary-layer resistance"),
    "rs": Variable("s m-1", "Surface or stomatal resistance"),
    "g_mol": Variable("mol m-2 s-1", "Molar conductance"),
    "g0_mol": Variable("mol m-2 s-1", "Minimum molar stomatal conductance"),
    "vcmax25": Variable("µmol m-2 s-1", "Rubisco carboxylation capacity at 25 °C"),
    "bb_slope": Variable("1", "Ball–Berry stomatal slope"),
    "an": Variable("µmol m-2 s-1", "Net assimilation"),
    "inv_l": Variable("m-1", "Inverse Obukhov length"),
    "lai": Variable("m2 m-2", "One-sided leaf area per unit ground area"),
    "depth_rel": Variable("1", "Relative canopy depth measured from the canopy top"),
    "smc": Variable("m3 m-3", "Volumetric soil water content"),
    "radiance": Variable("W m-2 sr-1 µm-1", "Spectral radiance"),
    "bt": Variable("K", "Brightness temperature"),
    "lst": Variable("K", "Land surface temperature"),
    "brf": Variable("1", "Bidirectional reflectance factor"),
    "wavelength_nm": Variable("nm", "Wavelength"),
    "angle_deg": Variable("°", "Directional angle"),
})


def variables() -> MappingProxyType:
    """Return the shared, read-only mapping keyed by canonical variable name."""
    return VARIABLES
