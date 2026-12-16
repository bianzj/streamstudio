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
    constexpr vec3(float a, float b, float c) : x(a), y(b), z(c) {}
};
inline vec3 operator+(const vec3& a, const vec3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline vec3 operator-(const vec3& a, const vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline vec3 operator-(const vec3& a) { return {-a.x, -a.y, -a.z}; }
inline vec3 operator*(float s, const vec3& a) { return {s * a.x, s * a.y, s * a.z}; }
inline vec3 operator*(const vec3& a, float s) { return {s * a.x, s * a.y, s * a.z}; }
inline float dot(const vec3& a, const vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline vec3 cross(const vec3& a, const vec3& b)
{
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float length(const vec3& a) { return std::sqrt(dot(a, a)); }
inline vec3 normalize(const vec3& a)
{
    const float l = length(a);
    return l > 0.0f ? (1.0f / l) * a : a;
}
inline float max(float a, float b) { return a > b ? a : b; }
inline float min(float a, float b) { return a < b ? a : b; }
inline float clamp(float x, float a, float b) { return min(max(x, a), b); }
inline float mix(float a, float b, float t) { return a + (b - a) * t; }
inline float exp(float x) { return std::exp(x); }
inline float log(float x) { return std::log(x); }
inline float sqrt(float x) { return std::sqrt(x); }
inline float abs(float x) { return std::fabs(x); }
inline float trunc(float x) { return std::trunc(x); }
inline float tan(float x) { return std::tan(x); }
inline float acos(float x) { return std::acos(x); }

#include "../shader/histream/facet_view_optics.h"

} // namespace fvo
