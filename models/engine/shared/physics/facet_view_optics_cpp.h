// ==========================================================================
// 文件：facet_view_optics_cpp.h
// 功能：在 C++ 中实例化单源核 shared/shader/histream/facet_view_optics.h：提供与 GLSL 同名的
//   vec3 类型与内建函数（dot、normalize、clamp、mix、exp、trunc 等，float 精度，与 GPU 一致），
//   再把核源码包含进 namespace fvo。CPU 成像回退与单元测试都经由本头文件调用核函数。
// ==========================================================================
#pragma once

#include <algorithm>
#include <cmath>

namespace fvo {

struct vec3 {
    float x{}, y{}, z{};
    vec3() = default;
    // 按着色器的 x、y、z 顺序构造单精度向量。
    constexpr vec3(float a, float b, float c) : x(a), y(b), z(c) {}
};
// 逐分量合成两个方向或位移。
inline vec3 operator+(const vec3& a, const vec3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
// 用坐标差构造两点间位移。
inline vec3 operator-(const vec3& a, const vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
// 翻转方向而不改变长度。
inline vec3 operator-(const vec3& a) { return {-a.x, -a.y, -a.z}; }
// 支持着色器中的标量左乘向量表达式。
inline vec3 operator*(float s, const vec3& a) { return {s * a.x, s * a.y, s * a.z}; }
// 支持向量右乘标量，三个分量使用同一尺度。
inline vec3 operator*(const vec3& a, float s) { return {s * a.x, s * a.y, s * a.z}; }
// 按三项乘积之和求向量点积。
inline float dot(const vec3& a, const vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
// 按右手定则生成法向或切向基。
inline vec3 cross(const vec3& a, const vec3& b)
{
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
// 用自内积的平方根求模长。
inline float length(const vec3& a) { return std::sqrt(dot(a, a)); }
// 仅对非零长度归一化，零向量保持不变。
inline vec3 normalize(const vec3& a)
{
    const float l = length(a);
    return l > 0.0f ? (1.0f / l) * a : a;
}
// 按大于比较取较大标量，比较不成立时取右值。
inline float max(float a, float b) { return a > b ? a : b; }
// 按小于比较取较小标量，比较不成立时取右值。
inline float min(float a, float b) { return a < b ? a : b; }
// 以本文件的极值运算将标量限制在给定范围内。
inline float clamp(float x, float a, float b) { return min(max(x, a), b); }
// 按权重 t 线性混合两端值，不对 t 额外限幅。
inline float mix(float a, float b, float t) { return a + (b - a) * t; }
// 用标准库单精度指数函数实现光学核的指数衰减项。
inline float exp(float x) { return std::exp(x); }
// 用标准库自然对数实现反演和光学深度运算。
inline float log(float x) { return std::log(x); }
// 求单精度平方根，输入域由共享核保证。
inline float sqrt(float x) { return std::sqrt(x); }
// 返回浮点绝对值，不将输入转换为整数。
inline float abs(float x) { return std::fabs(x); }
// 向零截断小数部分，保留浮点返回类型。
inline float trunc(float x) { return std::trunc(x); }
// 按弧度计算投影几何所用的正切值。
inline float tan(float x) { return std::tan(x); }
// 将方向余弦转换为弧度制夹角，输入限幅由调用方完成。
inline float acos(float x) { return std::acos(x); }

#include "../shader/histream/facet_view_optics.h"

} // namespace fvo
