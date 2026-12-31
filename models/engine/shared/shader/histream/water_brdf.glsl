// ==========================================================================
// 文件：water_brdf.glsl
// 功能：体元引擎（VoxelRT、VoxelEB）的水面光学入口：按 WaterSet（brdfModel、折射率、斜率方差、漫反射份额）
//   调用单源核 facet_view_optics.h 的水面函数。2026-12-11 起水面公式全仓只有一份（facet_view_optics.h），
//   面元引擎成像（facet_image.glsl / facet_image.cpp）用同一份。
// 主要模块：
//   1. waterDielectricFresnel：非偏振菲涅耳反射率
//   2. waterCoxMunkWeight：漫反射 + 太阳耀斑镜面项的权重（乘在辐照度上），限幅到 16
//   3. waterDirectionalReflectance：方向–半球反射率（各向同性天空下沿观测方向的反射率），
//      也给出热红外方向发射率 1 − 它 − τ
// 风速约定（四引擎统一）：能量平衡模式（VoxelEB、FacetEB）用逐节点气象风速；辐射传输模式（VoxelRT、FacetRT）
//   没有气象，取 WATER_RT_WIND_SPEED = 2 m/s（C++ 侧同一常数见 facetrtcore.cpp kWaterRtWindSpeed）。
// 注意：依赖 waterSets（由包含本文件前的绑定布局提供）。
// ==========================================================================

#ifndef WATER_BRDF_GLSL
#define WATER_BRDF_GLSL

#include "facet_view_optics.h"

// 辐射传输模式（无气象强迫）水面 Cox–Munk 用的风速，m s-1。
#define WATER_RT_WIND_SPEED 2.0

// 调用面元与体元共用的菲涅耳核，根据入射余弦和折射率求水面反射率。
float waterDielectricFresnel(float cosIncident, float refractiveIndex)
{
    return fvoWaterFresnel(cosIncident, refractiveIndex);
}

// 作用：按水体设置 bioId 与风速取 Cox–Munk 权重；brdfModel != 1 时退化为朗伯反射率。
float waterCoxMunkWeight(uint bioId, float reflectance,
                         vec3 incomingDirection, vec3 outgoingDirection,
                         vec3 surfaceNormal, float windSpeed)
{
    WaterSet water = waterSets[bioId];
    if (water.brdfModel != 1) return max(reflectance, 0.0);
    return fvoWaterCoxMunkWeight(reflectance, incomingDirection, outgoingDirection, surfaceNormal,
        water.refractiveIndex, fvoWaterSlopeVariance(water.slopeVariance, windSpeed), water.diffuseFraction);
}

// 作用：给定出射方向的水面方向反射率；brdfModel != 1 时为朗伯反射率（限幅 0~1）。
float waterDirectionalReflectance(uint bioId, float reflectance,
                                  vec3 outgoingDirection, vec3 surfaceNormal)
{
    WaterSet water = waterSets[bioId];
    if (water.brdfModel != 1) return clamp(reflectance, 0.0, 1.0);
    return fvoWaterDirectional(reflectance, outgoingDirection, surfaceNormal,
        water.refractiveIndex, water.diffuseFraction);
}

#endif
