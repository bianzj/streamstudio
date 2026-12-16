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
float max(float a, float b) { return (std::max)(a, b); }
float clamp(float x, float lo, float hi) { return std::clamp(x, lo, hi); }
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
int clamp(int x, int lo, int hi) { return std::clamp(x, lo, hi); }
#include "../shader/histream/voxel_eb_spectrum.h"
} // namespace optics
} // namespace
} // namespace histream
