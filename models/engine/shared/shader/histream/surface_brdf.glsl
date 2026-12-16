// ==========================================================================
// 文件：surface_brdf.glsl
// 功能：地表反射权重（BRDF 相对朗伯反射率的比值）的统一入口，按材料类型选择模型（VoxelEB 用）。
// 主要模块：
//   1. surfaceReflectanceWeight：选择模型（水面 Cox–Munk → 背景 Hapke → 土壤 Hapke → 朗伯）
//   2. surfaceDiffuseReflectanceWeight：各向同性天空漫射/环境的反射权重（水面用方向反射率）
//   3. surfaceThermalEmissivityByType / surfaceThermalReflectanceByType：热红外方向发射率/反射率（水体走菲涅耳）
// 与其他文件的关系：依赖 background_hapke.glsl（backgroundReflectanceWeight、hapkeReflectanceWeight、
//   surfaceHemisphereDirection、surfaceThermalEmissivity）、water_brdf.glsl（水面光学唯一实现：
//   waterCoxMunkWeight、waterDirectionalReflectance）以及 soilSets/waterSets/ubom（bindinglayout）。
//   2026-12-11：原本此处另有一份 Cox–Munk 与菲涅耳，已删去，统一调用 water_brdf.glsl（风速取气象强迫 u）。
// 约定：返回值为乘在辐照度上的无量纲反射权重（朗伯时等于反射率 R）；方向向量均指向远离表面的一侧。
// ==========================================================================

#ifndef SURFACE_BRDF_GLSL
#define SURFACE_BRDF_GLSL

#include "background_hapke.glsl"
#include "water_brdf.glsl"

// 作用：地表反射权重入口。优先级：水体先判（brdfModel==1 用 Cox–Munk，风速取气象强迫 u；否则朗伯）；
// 其余：背景结构强度>0 用背景 Hapke；土壤且 brdfModel==1 用 Hapke；否则为朗伯反射率 max(R,0)。
// 2026-12-11：水体判断移到背景强度之前。此前背景为水体时（背景 angularEffectStrength 缺省 1）先返回土壤
//   Hapke，Cox–Munk 分支走不到，水面没有太阳耀斑、反带土壤热点；现在与 VoxelRT（water_brdf.glsl）同一顺序。
// 输入：类型 typeId、材料索引 bioId（索引 soilSets/waterSets）、反射率、方向、法线、背景强度。
float surfaceReflectanceWeight(uint typeId, uint bioId, float reflectance,
                               vec3 incomingDirection, vec3 outgoingDirection,
                               vec3 surfaceNormal, float backgroundStrength)
{
    if (typeId == TYPE_WATER)
    {
        // 能量平衡模式：风速取气象强迫 u（辐射传输模式的 VoxelRT 取 WATER_RT_WIND_SPEED）。
        return waterCoxMunkWeight(bioId, reflectance, incomingDirection,
                                  outgoingDirection, surfaceNormal, ubom.meteo.u);
    }
    float strength = clamp(backgroundStrength, 0.0, 1.0);
    if (strength > 0.0)
    {
        // The scene exposes one structural control; the internal Hapke shape
        // constants stay fixed so spectral colour remains material-driven.
        return backgroundReflectanceWeight(
            reflectance, incomingDirection, outgoingDirection, surfaceNormal,
            strength);
    }
    if (typeId == TYPE_SOIL && soilSets[bioId].brdfModel == 1)
    {
        return hapkeReflectanceWeight(
            reflectance, incomingDirection, outgoingDirection, surfaceNormal,
            soilSets[bioId].hapkeB0, soilSets[bioId].hapkeH,
            soilSets[bioId].hapkeG);
    }
    return max(reflectance, 0.0);
}

// 作用：天空漫射（各向同性入射）的反射权重。调用方以前用 surfaceReflectanceWeight(法线方向入射) 近似，
//   对朗伯/Hapke 足够；但水面 Cox–Munk 镜面瓣很窄，把整片天空当成天顶点光源会在天底方向造出一块
//   假“天空耀斑”。水体改用方向–半球反射率（菲涅耳按观测方向，与漫反射率按 diffuseFraction 混合，
//   water_brdf.glsl 的 waterDirectionalReflectance）；其余类型与原来完全相同。（2026-12-11）
float surfaceDiffuseReflectanceWeight(uint typeId, uint bioId, float reflectance,
                                      vec3 outgoingDirection, vec3 surfaceNormal,
                                      float backgroundStrength)
{
    if (typeId == TYPE_WATER)
        return waterDirectionalReflectance(bioId, reflectance, outgoingDirection, surfaceNormal);
    return surfaceReflectanceWeight(typeId, bioId, reflectance, surfaceNormal,
                                    outgoingDirection, surfaceNormal, backgroundStrength);
}

// 作用：按材料类型取热红外视线方向发射率。水体 = 1 − 方向反射率（菲涅耳与漫反射率按 diffuseFraction 混合，
//   water_brdf.glsl 的 waterDirectionalReflectance）− 透射率，与 VoxelRT 相同；其余走 surfaceThermalEmissivity
//   （土壤 Hapke 方向发射率，按角度效应强度混合）。2026-12-11 起 VoxelEB 的水体背景不再按土壤 Hapke 取发射率。
float surfaceThermalEmissivityByType(uint typeId, uint bioId, float reflectance,
                                     float transmittance, vec3 outgoingDirection,
                                     vec3 surfaceNormal, float backgroundStrength)
{
    if (typeId == TYPE_WATER)
        return clamp(1.0 - waterDirectionalReflectance(
            bioId, reflectance, outgoingDirection, surfaceNormal) - transmittance, 0.0, 1.0);
    return surfaceThermalEmissivity(reflectance, transmittance, outgoingDirection,
                                    surfaceNormal, backgroundStrength);
}

// 作用：热红外反射率 = 1 − 透射率 − 方向发射率（与 surfaceThermalEmissivityByType 配对，保持能量守恒）。
float surfaceThermalReflectanceByType(uint typeId, uint bioId, float reflectance,
                                      float transmittance, vec3 outgoingDirection,
                                      vec3 surfaceNormal, float backgroundStrength)
{
    float emissivity = surfaceThermalEmissivityByType(
        typeId, bioId, reflectance, transmittance, outgoingDirection,
        surfaceNormal, backgroundStrength);
    return clamp(1.0 - transmittance - emissivity, 0.0, 1.0);
}

#endif
