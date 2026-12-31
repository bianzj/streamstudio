// Duhamel 远期热历史的指数求积。两端共用系数及量纲；主机在储热斜率中已包含 1/sqrt(dt)。
#ifndef VOXEL_SOIL_MEMORY_H
#define VOXEL_SOIL_MEMORY_H
#ifdef __cplusplus
#define VSM_REAL double
// 主机端使用双精度和 CPU 历史长度，返回第 j 个指数项的权重与单步衰减。
inline void soilMemoryMode(int j, double dtime, double& weight, double& decay)
{
    using std::exp;
    using std::log;
    using std::sqrt;
    constexpr int recent = kCpuSoilHistoryNodes, modes = kCpuSoilMemoryModes;
    const double dt = (std::max)(dtime, 1.0);
#else
#define VSM_REAL float
// 设备端按自身显式历史窗口求同一指数项，时间步长至少取一秒。
void soilMemoryMode(int j, float dtime, out float weight, out float decay)
{
    const int recent = TLASTNUM, modes = SOIL_MEMORY_MODES;
    float dt = max(dtime, 1.0);
#endif
    VSM_REAL logMin = -log(3.15e8);
    VSM_REAL logMax = log(30.0 / (VSM_REAL(recent) * dt));
    VSM_REAL h = (logMax - logMin) / VSM_REAL(modes - 1);
    VSM_REAL s = exp(logMin + h * VSM_REAL(j));
    VSM_REAL coefficient = j == 0 ? 0.5 * h + 2.0 : (j == modes - 1 ? 0.5 * h : h);
    VSM_REAL x = s * dt;
#ifdef __cplusplus
    VSM_REAL oneMinusDecay = -std::expm1(-x);
    constexpr double circle = pi;
#else
    VSM_REAL oneMinusDecay = x < 1.0e-3 ? x * (1.0 - x * (0.5 - x / 6.0)) : 1.0 - exp(-x);
    const float circle = PI;
#endif
    decay = exp(-x);
    weight = coefficient * 0.5 / sqrt(circle * s) * oneMinusDecay * exp(-VSM_REAL(recent) * x);
}
#undef VSM_REAL
#endif
