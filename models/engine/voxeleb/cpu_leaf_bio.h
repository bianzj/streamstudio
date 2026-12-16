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
inline float sign(float x) { return float((x > 0.0f) - (x < 0.0f)); }
inline float biochemicalMissing() { return std::numeric_limits<float>::quiet_NaN(); }
inline bool biochemicalFinite(float x) { return std::isfinite(x); }
inline float es_fun(float t)
{
    t = clamp(t, TMIN_THRESHOLD - 273.15f, TMAX_THRESHOLD - 273.15f);
    return float(ue::kTetensA) * pow(10.0f, float(ue::kTetensB) * t / (float(ue::kTetensC) + t));
}
inline float s_fun(float es, float t)
{
    return es * 2.302585093f * 7.5f * 237.3f / ((237.3f + t) * (237.3f + t));
}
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
inline float ue_leafSurfaceCO2(float ca, float a, float gb)
{
    return max(ca - float(ue::kBoundaryCo2Ratio) * a / max(gb, gMin), csMin);
}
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
inline float ue_velocityToMolar(float velocity, float density)
{
    return velocity * max(density, 1.0e-6f) / float(ue::kMolarMassAir);
}
inline float ue_molarToVelocity(float molar, float density)
{
    return molar * float(ue::kMolarMassAir) / max(density, 1.0e-6f);
}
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
