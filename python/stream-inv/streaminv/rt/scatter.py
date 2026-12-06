"""TiRT homogeneous analytical multiple scattering, with raster broadcasting."""
import numpy as np
from streaminv.rt.gap import gap_probability_hom_analytical, gap_probability_hom_hemisphere_analytical
from streaminv.rt.hotspot import hotspot_vegetation_volume

def multiple_scattering_analytical_sunlit(lai,vza,sza,refl_soil,refl_leaf,bv=None,M=None,Vsunlit=None):
    '''
	参数化的方案计算多次散射,区分光照和阴影
    :param lai: 叶面积指数
    :param vza: 观测天顶角
    :param sza: 太阳天顶角
    :param refl_soil: 土壤反射率
    :param refl_leaf: 叶片反射率
    :param bv: 视向间隙率，缺省为均质冠层
    :param M: 半球间隙率，缺省为均质冠层拟合值
    :param Vsunlit: 光照叶片体积比例，缺省为均质冠层
    :return:
    '''
    if bv is None:
        bv = gap_probability_hom_analytical(lai, vza)
    if M is None:
        M = gap_probability_hom_hemisphere_analytical(lai)
    alpha_table = np.asarray([0.2885375, 0.2885375, 0.2964427, 0.3003953, 0.3083004, 0.3201581, 0.3399209, 0.3715415, 0.4189723])
    # Tabulated every 10 degrees up to 80; interpolate for continuity and hold the last value beyond.
    alpha = np.interp(np.asarray(vza, dtype=float), np.arange(0.0, 90.0, 10.0), alpha_table)
    if Vsunlit is None:
        Vsunlit = hotspot_vegetation_volume(lai, sza)
    Vshaded = 1 - Vsunlit
    multiple_scattering_emissivity_sunlit = bv * (1-M)* refl_soil*Vsunlit + (1-alpha)*(1-bv*M) *(1-bv)*refl_leaf*Vsunlit
    multiple_scattering_emissivity_sunlit = multiple_scattering_emissivity_sunlit *(1-refl_leaf)
    multiple_scattering_emissivity_shaded = bv * (1-M)* refl_soil*Vshaded + (1-alpha)*(1-bv*M) *(1-bv)*refl_leaf*Vshaded
    multiple_scattering_emissivity_shaded = multiple_scattering_emissivity_shaded *(1-refl_leaf)

    return multiple_scattering_emissivity_sunlit,multiple_scattering_emissivity_shaded
