// VoxelEB CPU 叶片生理适配层：以单精度实现共享着色器公式依赖的热力学和 Ball–Berry 运算。

#pragma once

// The shared GLSL formulas use min/max as functions, not Windows macros.
#pragma push_macro("min")
#pragma push_macro("max")
#undef min
#undef max

#include "../shared/physics/unified_exchange.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace histream::voxeleb {
namespace leaf_bio {
namespace ue = stream::unified;
using std::abs;
using std::clamp;
using std::exp;
using std::log;
using std::max;
using std::min;
using std::pow;
using std::sqrt;

// Match global.glsl and functions.glsl, including the order of the FP32 operations.
inline constexpr float CP = float(ue::kCpAir), SIGMASB = float(ue::kSigma);
inline constexpr float MAIR = 28.96f, MH20 = 18.0f, R = 8.31f;
inline constexpr float TMIN_THRESHOLD = 175.0f, TMAX_THRESHOLD = 380.0f;
// 与着色器一致，按正、零、负返回 1、0、−1。
inline float sign(float x) { return float((x > 0.0f) - (x < 0.0f)); }
// 用静默 NaN 表示无物理解，避免将缺失量误当零值。
inline float biochemicalMissing() { return std::numeric_limits<float>::quiet_NaN(); }
// 过滤 NaN 与无穷值，防止其进入后续生理迭代。
inline bool biochemicalFinite(float x) { return std::isfinite(x); }
// 将摄氏温度限幅后按 Tetens 公式求饱和水汽压。
inline float es_fun(float t)
{
    t = clamp(t, TMIN_THRESHOLD - 273.15f, TMAX_THRESHOLD - 273.15f);
    return float(ue::kTetensA) * pow(10.0f, float(ue::kTetensB) * t / (float(ue::kTetensC) + t));
}
// 用给定饱和水汽压计算曲线对摄氏温度的斜率。
inline float s_fun(float es, float t)
{
    return es * 2.302585093f * 7.5f * 237.3f / ((237.3f + t) * (237.3f + t));
}
// 由开尔文温度和发射率计算长波出射通量，保留着色器的缩放次序。
inline float Stefen_Boltzmann(float t, float emissivity)
{
    return t / 100 * t / 100 * t / 100 * t / 100 * emissivity * 5.670374419f;
}

// functions.glsl: scale before taking the discriminant, and avoid cancellation
// in the smaller root. Invalid equations stay missing rather than being clipped.
inline float biochemicalQuadraticRoot(float a, float b, float c, float design)
{
    if (!biochemicalFinite(a) || !biochemicalFinite(b) || !biochemicalFinite(c)) return biochemicalMissing();
    if (a == 0.0f) return b != 0.0f ? -c / b : biochemicalMissing();
    const float scale = max(abs(a), max(abs(b), abs(c)));
    a /= scale;
    b /= scale;
    c /= scale;
    const float bSquared = b * b, fourAC = 4.0f * a * c;
    const float discriminant = bSquared - fourAC;
    const float tolerance = 8.0f * std::numeric_limits<float>::epsilon() * (bSquared + abs(fourAC));
    if (discriminant < -tolerance) return biochemicalMissing();
    const float radical = sqrt(max(discriminant, 0.0f));
    if (radical == 0.0f) return -b / (2.0f * a);
    const float q = -0.5f * (b + (b < 0.0f ? -radical : radical));
    return (design > 0.0f) == (b < 0.0f) ? q / a : c / q;
}
// 求非直角双曲线的电子传递速率；无效输入返回缺失，零激发或零容量返回零。
inline float biochemicalElectronTransport(float absorbed, float capacity, float theta)
{
    if (!biochemicalFinite(absorbed) || !biochemicalFinite(capacity) || !biochemicalFinite(theta) ||
        absorbed < 0.0f || capacity < 0.0f || theta < 0.0f || theta > 1.0f) return biochemicalMissing();
    if (absorbed == 0.0f || capacity == 0.0f) return 0.0f;
    const float scale = max(absorbed, capacity), excitation = absorbed / scale, maximum = capacity / scale;
    const float sum = excitation + maximum;
    const float radical = sqrt(max(sum * sum - 4.0f * theta * excitation * maximum, 0.0f));
    return scale * (2.0f * excitation * maximum / (sum + radical));
}

// unified_exchange.h promotes float to double (or Dual). Keep the shader's
// unified_exchange.glsl FP32 rounding throughout the Ci bisection instead.
inline constexpr int UE_BB_MAX_ITERATIONS = ue::kBallBerryMaxIterations;
inline constexpr float gMin = float(ue::kConductanceMin), csMin = float(ue::kCsMin);
// 扣除边界层扩散导致的浓度降幅，并限制叶表 CO₂ 下界。
inline float ue_leafSurfaceCO2(float ca, float a, float gb)
{
    return max(ca - float(ue::kBoundaryCo2Ratio) * a / max(gb, gMin), csMin);
}
// 联立叶表湿度求 Ball–Berry 气孔导度；无正同化时取基础导度。
inline float ue_bbStomatalConductance(float a, float cs, float gb, float ea, float ei, float g0, float slope)
{
    const float base = max(g0, 0.0f);
    if (!(a > 0.0f) || !biochemicalFinite(a)) return base;
    const float k = slope * a / max(cs, csMin), b0 = max(gb, gMin);
    const float eiv = max(ei, float(ue::kVapourMin)), eav = max(ea, 0.0f);
    if (!(eav < eiv)) return base + k;
    const float b = b0 - base - k, c = -b0 * (base + k * eav / eiv);
    const float root = sqrt(max(b * b - 4.0f * c, 0.0f));
    return max(b > 0.0f ? -2.0f * c / (b + root) : (-b + root) / 2.0f, base);
}
// 用边界层和气孔扩散反推胞间 CO₂ 的目标值，并应用最低浓度。
inline float ue_bbCiTarget(float a, float ca, float gb, float ea, float ei, float g0, float slope, float ciMin)
{
    const float cs = ue_leafSurfaceCO2(ca, a, gb), ratio = float(ue::kStomatalCo2Ratio);
    if (!(a > 0.0f)) {
        const float base = max(g0, 0.0f);
        return max(ciMin, base > 0.0f ? cs - ratio * a / base : cs);
    }
    const float gs = ue_bbStomatalConductance(a, cs, gb, ea, ei, g0, slope);
    return max(ciMin, cs - ratio * a / max(gs, gMin));
}
// 按目标浓度缩小二分区间；达到容差或浮点边界不再移动时返回真。
inline bool ue_bbBisectUpdate(float ci, float target, float& lower, float& upper)
{
    constexpr float tolerance = float(ue::kBallBerryTolerance);
    if (abs(ci - target) <= tolerance || upper - lower <= tolerance) return true;
    // At ambient CO2 one float ulp can exceed the tolerance. If this update
    // cannot move either bound, every remaining evaluation has identical Ci.
    float& bound = ci > target ? upper : lower;
    if (bound == ci) return true;
    bound = ci;
    return false;
}
// 按空气密度和摩尔质量将速度形式的导度换成摩尔导度。
inline float ue_velocityToMolar(float velocity, float density)
{
    return velocity * max(density, 1.0e-6f) / float(ue::kMolarMassAir);
}
// 将摩尔导度换回速度形式，密度设正下限以避免除零。
inline float ue_molarToVelocity(float molar, float density)
{
    return molar * float(ue::kMolarMassAir) / max(density, 1.0e-6f);
}
// 凝结时只计气动阻力；蒸发时叠加非负表面阻力。
inline float ue_vapourResistance(float ra, float rs, float ea, float ei)
{
    return max(ea >= ei ? ra : ra + max(rs, 0.0f), float(ue::kResistanceMin));
}

#include "../shared/shader/histream/voxel_leaf_bio.h"
} // namespace leaf_bio

using leaf_bio::LeafBioInput;
using leaf_bio::LeafBioResult;

// One non-participating vegetation voxel, one state (shaded or sunlit).
// Pass meshio->leafbios[mesh.bioId] directly. No shared mutable state: the
// caller owns the OpenMP loop, previous resistance and output buffers.
template<class LeafBio>
inline LeafBioResult solveLeafBio(const LeafBio& bio, LeafBioInput env)
{
    using leaf_bio::biochemicalFinite;
    if (!biochemicalFinite(env.heightM) || !biochemicalFinite(env.raa) ||
        !biochemicalFinite(env.vaporPressureHpa) || env.vaporPressureHpa < 0.0f ||
        !biochemicalFinite(bio.BallBerry)) return leaf_bio::invalidLeafBio();
    if (env.airDensity == 0.0f) {
        // Only when local and node air coincide (no fluid coupling).
        const float p = std::max(env.pressureHpa, 1.0e-6f);
        env.airDensity = 100.0f * p * (1.0f - 0.378f * env.vaporPressureHpa / p) /
                         (287.05f * (env.airTemperatureC + 273.15f));
    }
    if (!biochemicalFinite(env.airDensity) || env.airDensity <= 0.0f) return leaf_bio::invalidLeafBio();
    if (env.method != 0) return leaf_bio::m12Leaf(bio, env);
    if (env.sunlit && (!biochemicalFinite(env.airTemperatureC) || !biochemicalFinite(env.emissivity) ||
                       !biochemicalFinite(env.diffuseAbsorbed) || !biochemicalFinite(env.directAbsorbed)))
        return leaf_bio::invalidLeafBio();
    const auto leaf = leaf_bio::collatzLeaf(bio, env);
    // Each class checks its rates; also reject overflow when summing classes.
    if (!biochemicalFinite(leaf.gross) || !biochemicalFinite(leaf.net) ||
        !biochemicalFinite(leaf.ciPpm) || !biochemicalFinite(leaf.rcw)) return leaf_bio::invalidLeafBio();
    return leaf;
}
} // namespace histream::voxeleb

#pragma pop_macro("max")
#pragma pop_macro("min")
