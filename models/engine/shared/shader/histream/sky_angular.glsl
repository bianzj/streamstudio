// ==========================================================================
// 文件：sky_angular.glsl（VoxelEB / VoxelRT 方向成像的天空像元）
// 2026-12-09 方法选项（决定 #5，scratch/param-audit/method-options-decisions.md）：control.skyAngularModel。
//   isotropic（推荐）：天空辐亮度各向同性 = Planck(T_sky)，因子恒为 1（与改前逐位相同）；
//   angular（备选）：Unsworth & Monteith (1975) 的天空发射率随天顶角变化，用共用库 ue_skyAngularRadiance
//     （归一化使半球积分 ∫L cosθ dΩ = L↓），因子 = L(θ)/(L↓/π) 乘到 Planck(T_sky) 上，所以每个波段的半球积分都不变。
//   L↓ = σT_sky⁴：EB 模式 T_sky = (Rli/σ)^¼（与能量平衡同一 L↓），RT 模式为工程 skyTemperature。
//   只影响方向成像（射线逃逸到天空的项）；能量平衡与辐射传输用的 L↓ 不变。
//   编码由管线特化常量 2 给出（voxeleb/pipeline.cpp、voxelrt/pipeline.cpp；值 = UE_SKY_*）。
// ==========================================================================
#ifndef SKY_ANGULAR_GLSL
#define SKY_ANGULAR_GLSL

#include "unified_exchange.glsl"

layout(constant_id = 2) const int SKY_ANGULAR_MODEL = UE_SKY_ISOTROPIC;

// direction：射线方向（世界 +Y 向上）；skyT：等效天空温度 K；airK：气温 K（≤ 0 未知，ε_h 取 U&M 参考值）。
float skyAngularFactor(vec3 direction, float skyT, float airK)
{
    if (SKY_ANGULAR_MODEL != UE_SKY_ANGULAR) return 1.0;
    float longwave = ue_skyLongwave(skyT);
    if (!(longwave > 0.0)) return 1.0;
    float cosTheta = normalize(direction).y;
    return ue_skyAngularRadiance(longwave, cosTheta, UE_SKY_ANGULAR, airK) / (longwave / UE_PI);
}

#endif
