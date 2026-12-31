// 原生体元求解器的着色器适配：在 C++ 中复用 GLSL 光学函数与叶倾角关系。

#pragma once

// Compile the voxel shaders' material functions in each native solver. Only
// scalar GLSL built-ins and array initialisation need a language adapter.
#include <algorithm>
#include <cmath>
#include <glm/glm.hpp>
#include "../shader/histream/lidf_common.h"

namespace histream {
namespace {
namespace optics {
using glm::vec2;
using glm::vec3;
using std::acos;
using std::cos;
using std::exp;
using std::floor;
using std::log;
using std::pow;
using std::tan;
using std::sqrt;
// 用标准库完成标量最大值运算，括号避免平台宏替换。
float max(float a, float b) { return (std::max)(a, b); }
// 按共享光学核的范围约束对单精度输入限幅。
float clamp(float x, float lo, float hi) { return std::clamp(x, lo, hi); }
// 以互补权重对标量光学量做线性插值。
float mix(float a, float b, float t) { return a * (1.0f - t) + b * t; }
#pragma push_macro("PI")
#undef PI
#define PI 3.14159265358979323f
#include "../shader/histream/background_hapke.glsl"
#pragma pop_macro("PI")
#include "../shader/histream/mwir_solar.glsl"
#include "../shader/histream/voxel_leaf_shared.h"
using std::round;
using std::min;
// 为共享着色器提供与参数类型匹配的区间限幅。
int clamp(int x, int lo, int hi) { return std::clamp(x, lo, hi); }
#include "../shader/histream/voxel_eb_spectrum.h"
} // namespace optics
} // namespace
} // namespace histream
