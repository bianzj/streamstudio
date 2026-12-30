// ==========================================================================
// 文件：fluid_periodic.glsl
// 功能：增强流体风两个着色器（fluid_lbm_periodic.comp、fluid_lbm_commit_periodic.comp）共用的常数与风向。
// ==========================================================================
#ifndef HISTREAM_FLUID_PERIODIC_GLSL
#define HISTREAM_FLUID_PERIODIC_GLSL

const float LATTICE_REFERENCE = 0.08;   // 参考高度风速对应的格子速度

// 气流去向的水平单位向量 (x, z)；主机保证 ambientWind 的水平分量不小于最小风速。
vec2 flowDirection()
{
    return fluidParameters.ambientWind.xz / max(length(fluidParameters.ambientWind.xz), 1.0e-6);
}

#endif
