"""Canopy radiative-transfer helpers: hotspot and bidirectional gap."""


# ---------------------------------------------------------------------------
# SLSTR case dependencies, moved verbatim from the run project on 2026-09-16
# ---------------------------------------------------------------------------
import numpy
import numpy as np

def _angular_separation_squared(vza, sza, vsa):
    """Stable nonnegative form of the hotspot tangent-plane distance."""
    tan_view = np.tan(np.deg2rad(vza))
    tan_sun = np.tan(np.deg2rad(sza))
    return ((tan_view - tan_sun) ** 2 +
            4.0 * tan_view * tan_sun * np.sin(np.deg2rad(vsa) / 2.0) ** 2)


def hotspot_layer(lai, hspot, vza, sza, vsa, CIs=1, CIv = 1, G = 0.5):
    '''
    热点函数，用于土壤热点计算
    :param lai: 叶面积指数
    :param hspot: 热点系数
    :param vza:  观测天顶角
    :param sza:  太阳天顶角
    :param vsa:  观测-太阳方位角
    :param CIi:  聚集指数
    :param CIv:  聚集指数
    :param G:  投影系数
    :return: 双向透过率
    '''

    cthetv = np.cos(np.deg2rad(vza))
    cthets = np.cos(np.deg2rad(sza))
    sthets = np.sin(np.deg2rad(sza))
    sthetv = np.sin(np.deg2rad(vza))
    cphivs = np.cos(np.deg2rad(vsa))

    ### correction 是SAIL 采纳的系数
    kv = G/cthetv
    ks = G/cthets
    correction = 2.0 / (kv + ks)

    H = 1.0
    d = np.asarray(H * hspot / correction, dtype=float)
    delta = np.asarray(_angular_separation_squared(vza, sza, vsa), dtype=float)
    alpha = H * np.sqrt(np.maximum(delta, 0.0)) / np.maximum(d, 1.0e-300)
    # (1 - exp(-a)) / a -> 1 - a/2 as a -> 0, continuous through the exact hotspot.
    w = np.where(alpha < 1.0e-6, 1.0 - 0.5 * alpha,
                 (1.0 - np.exp(-alpha)) / np.maximum(alpha, 1.0e-300))

    pls = CIs * G / cthets
    plv = CIv * G / cthetv
    overlapping = np.sqrt(plv * pls)*w
    gapvs = np.exp(-( pls + plv - overlapping) * lai)
    return gapvs


def hotspot_analytical(lai, hspot, vza, sza, vsa, CIi = 1, CIv = 1, G = 0.5):
    '''
    多层植被热点的累计策略，假设为上下两层，上层可视假设全部被光照，下层可视认为层间独立
    :param lai:  叶面积指数
    :param hspot:  热点系数
    :param vza:  观测天顶角
    :param sza:  太阳天顶角
    :param vsa:  冠岑-太阳方位角
    :param CIi:  聚集指数
    :param CIv:  聚集指数
    :param G:  投影系数
    :return:
    '''
    cthetv = np.cos(np.deg2rad(vza))
    cthets = np.cos(np.deg2rad(sza))
    sthets = np.sin(np.deg2rad(sza))
    sthetv = np.sin(np.deg2rad(vza))
    cphivs = np.cos(np.deg2rad(vsa))

    bv = np.exp(-G * lai * CIv / cthetv)
    bi = np.exp(-G * lai * CIi / cthets)

    ### 经验系数：与原 0.82-0.04*floor(LAI/0.5) 在 LAI 为 0.5 的整数倍处相同，但连续且不为负
    index = np.maximum(0.82 - 0.08 * lai, 0.02)

    kv = G / cthetv
    ki = G / cthets
    correction = 2.0 / (kv + ki)

    H = 1.0
    # d = H * hspot * np.ones(np.size(correction))
    d = H * hspot / correction

    delta = np.sqrt(_angular_separation_squared(vza, sza, vsa))
    bv_upper = 1 - (1 - bv) * index
    bi_upper = 1 - (1 - bi) * index
    hv_upper = -np.log(bv_upper) * cthetv / G / lai  ### 在观测方向的上层比例
    hi_upper = -np.log(bi_upper) * cthets / G / lai  ### 在太阳方向的上层比例
    h_upper = np.sqrt(hv_upper * hi_upper)  # 上层高度比例
    # h_upper = (hv_upper + hi_upper)*0.5
    # h_upper = hv_upper  ### 替代，这个可能会跟SAIL更接近
    h_bottom = 1 - h_upper  # 下层高度比例
    H_upper = H * h_upper  ### 上层高度
    H_bottom = H * h_bottom  ### 下层高度
    lai_upper = lai * h_upper  ### 上层的LAI
    lai_bottom = lai * h_bottom  ### 下层的LAI
    ### w_upper = (1 - np.exp(- H_upper * delta / d)) * d / (H_upper * delta)
    w_upper = delta * 1.0
    if type(w_upper) == numpy.float64:
        if delta < 0.0001:
            w_upper = 1
        else:
            w_upper = (1 - np.exp(- H * delta / d)) * d / (H * delta)
    else:
        ind0 = np.where(delta < 0.0001)
        ind1 = np.where(delta >= 0.0001)
        if np.size(ind0) > 0:
            w_upper[ind0] = 1
        if np.size(ind1) > 0:
            ### 即使分层不能改变高度和半径的比例
            # alpha = H_upper[ind1] * delta[ind1] / d[ind1]
            alpha = H * delta[ind1] / d[ind1]
            w_upper[ind1] = (1 - np.exp(- alpha)) / alpha

    overlapping = G * np.sqrt(1.0 * CIi * CIv / (cthets * cthetv)) * w_upper
    ### 计算上层植被的光照可视背景
    sunlit_fraction_background_upper = np.exp(-(CIi * G / cthets + CIv * G / cthetv - overlapping) * lai_upper)
    ### w_bottom = (1 - np.exp(-H_bottom * delta / d)) * d / (H_bottom * delta)
    w_bottom = delta * 1.0
    if type(w_bottom) == numpy.float64:
        if delta < 0.0001:
            w_bottom = 1
        else:
            w_bottom = (1 - np.exp(- H * delta / d)) * d / (H * delta)
    else:
        ind0 = np.where(delta < 0.0001)
        ind1 = np.where(delta >= 0.0001)
        if np.size(ind0) > 0:
            w_bottom[ind0] = 1
        if np.size(ind1) > 0:
            ### 即使分层不能改变高度和半径的比例
            # alpha = H_bottom[ind1] * delta[ind1] / d[ind1]
            alpha = H * delta[ind1] / d[ind1]
            w_bottom[ind1] = (1 - np.exp(- alpha)) / alpha
    ### 计算下层植被的光照比例
    sunlit_fraction_vegetation_bottom = 1 - np.exp(
        -G * np.sqrt(1.0 * CIv * CIi / (cthetv * cthets)) * w_bottom * lai_bottom)

    ### 上层的透过率，1-bv_upper 上层的不透过率，假设造成这些不透过率的植被就是光照植被
    bv_upper = np.exp(-G * lai_upper * CIv / cthetv)
    gapvs = (1 - bv_upper + sunlit_fraction_vegetation_bottom * sunlit_fraction_background_upper)

    return gapvs


def hotspot_vegetation_volume(lai, sza, CI=1.0, G=0.5):
    """TiRT homogeneous sunlit-leaf volume, broadcast per raster pixel."""
    optical_depth = np.asarray(lai, dtype=float) * G * CI / np.cos(np.deg2rad(sza))
    result = np.ones_like(optical_depth)
    np.divide(-np.expm1(-optical_depth), optical_depth, out=result, where=optical_depth != 0)
    return result

