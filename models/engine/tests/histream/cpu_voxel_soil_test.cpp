// VoxelEB CPU checks for leaf physiology, pixel sampling, soil inertia and low-wind cases.
#include "../../voxeleb/cpu_soil_energy.h"
#include "../../voxeleb/cpu_leaf_bio.h"
#include "../../voxeleb/cpu_voxeleb.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

// Group the local material and sampling checks without exporting test symbols.
namespace {

// Throw on the first violated invariant so the test reports the original diagnostic.
void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

// Check C3/C4 sun-shade ordering and require invalid air resistance to remain distinguishable from zero uptake.
void checkLeafBio()
{
    using namespace histream::voxeleb;
    // 001 leaf_c4 and leaf_c3, without a dependency on renderer/Vulkan headers.
    struct Bio {
        float Vcmax = 60, m = 4, BallBerry = 0.01f, Type = 4, kV = 0.7f, Rdparam = 0.012f;
        float Tparam[5]{0.2f, 0.3f, 288, 313, 328};
        float Tyear = 25, beta = 0.507f, kNPQs = 0, qLs = 1, stressfactor = 1;
        int Tcor = 0;
    } bio;
    for (int type : {4, 3}) {
        if (type == 3) { bio.Type = 3; bio.Vcmax = 80; bio.m = 9; bio.kV = 0.6396f; bio.Rdparam = 0.015f; }
        for (int method : {0, 1}) {
            LeafBioInput in{method, true, 0, 1.8f, 2, 300, 25, 18, 410, 209, 1013, 80, 120, 900, 800, 320, 0.98f, 0};
            const auto sun = solveLeafBio(bio, in);
            in.sunlit = false;
            const auto shade = solveLeafBio(bio, in);
            require(sun.valid && shade.valid && sun.gross > shade.gross && shade.gross >= 0 &&
                sun.rcw > 0 && shade.rcw > 0 && sun.net <= sun.gross && sun.ciPpm > 0, "invalid leaf response");
            in.raa = std::numeric_limits<float>::quiet_NaN();
            const auto bad = solveLeafBio(bio, in);
            require(!bad.valid && std::isnan(bad.net), "invalid air resistance must not become zero photosynthesis");
            std::cout << "leaf C" << type << " method=" << method << " GPP sun/shade=" << sun.gross << '/' << shade.gross << '\n';
        }
    }
}

// Verify a centered first sample, deterministic per-pixel jitter and distinct streams across pixels.
void checkSampling()
{
    checkLeafBio();
    using histream::voxeleb::detail::sampleSoilPixel;
    std::vector<int> hits, repeat;
    int calls = 0;
    // Encode the two subpixel coordinates in one integer after checking both stay in the unit square.
    const auto trace = [&](float u, float v) {
        ++calls;
        require(u >= 0 && u < 1 && v >= 0 && v < 1, "jitter outside source pixel");
        return int(u * 1000) + 1000 * int(v * 1000);
    };
    sampleSoilPixel(17, 12, false, trace, hits);
    require(calls == 12 && hits.size() == 12 && hits.front() == 500500 && hits.back() != hits.front(),
        "multisampling must start at the center then jitter");
    sampleSoilPixel(17, 12, false, trace, repeat);
    require(repeat == hits, "sample stream must be deterministic per source pixel");
    sampleSoilPixel(18, 12, false, trace, repeat);
    require(repeat != hits, "different source pixels need different jitter");
    calls = 0;
    sampleSoilPixel(17, 12, true, trace, hits);
    require(calls == 1 && hits.size() == 1, "uniform fully covered pixels should take the fast path");
    calls = 0;
    sampleSoilPixel(17, 1, false, [&](float u, float v) {
        ++calls;
        return u < 0.25f ? int(v * 4) : -1;
    }, hits);
    require(calls == 17 && hits == std::vector<int>({0, 1, 2, 3}), "edge fallback must keep every covered stratum");
    sampleSoilPixel(17, 3, false, [](float, float) { return -1; }, hits);
    require(hits.empty(), "uncovered pixels must stay empty");
}

// Independent reference: explicitly integrate every actual surface change.
// The truncated case drops ages >= 8; full approximates just those terms.
void checkInertia(histream::voxeleb::SoilMaterial material, const histream::voxeleb::SoilWeather& day,
                  const histream::voxeleb::SoilWeather& night, bool full)
{
    using namespace histream::voxeleb;
    material.method = 1;
    material.fullHistory = full;
    auto state = initialSoilState(298.15f, 10.0f);
    const auto initialProfile = state.profileC;
    const double slope = 2.0 * std::sqrt(double(material.heatCapacity) * material.density * material.conductivity /
                                          (3.141592653589793 * day.stepSeconds));
    std::vector<double> temperatures{state.sunlitK};
    bool testedTail = false;
    for (int n = 0; n < 32; ++n) {
        const auto& forcing = n < 12 || n >= 24 ? day : night;
        const auto node = solveSoilNode(forcing, material, state, 80.0f);
        require(node.converged && !node.retainedPreviousState && node.state.profileC == initialProfile,
            "method 1 must close without advancing the depth column");
        const int side = forcing.sunlit ? 0 : 1;
        const auto& history = node.state.history[side];
        const float surface = forcing.sunlit ? node.state.sunlitK : node.state.shadedK;
        const float flux = forcing.sunlit ? node.sunlit.storage : node.shaded.storage;
        require(history.recentC.front() == surface - 273.15f && history.recentC[1] == float(temperatures.back()) - 273.15f,
            "actual surface history must follow the ground through day/night transitions");
        temperatures.push_back(surface);
        double recent = 0, tail = 0, absoluteTail = 0;
        for (int age = 0; age <= n; ++age) {
            const double dT = temperatures[n + 1 - age] - temperatures[n - age];
            const double contribution = slope * dT * (std::sqrt(age + 1.0) - std::sqrt(double(age)));
            if (age < 8) recent += contribution;
            else {
                tail += contribution;
                absoluteTail += std::abs(contribution);
            }
        }
        testedTail = testedTail || std::abs(tail) > 5.0;
        require(std::abs(flux - recent - (full ? tail : 0.0)) <= 0.002 + (full ? 0.01 * absoluteTail : 0.0),
            "incorrect method-1 flux, history age, or exponential tail");
        if (!full) require(std::all_of(history.modes.begin(), history.modes.end(), [](float value) { return value == 0; }),
            "truncated history must not accumulate a tail");
        state = node.state;
    }
    require(testedTail, "history test must exercise a nonzero tail");
    auto invalid = night;
    invalid.downwellingLongwave = std::numeric_limits<float>::infinity();
    const auto rejected = solveSoilNode(invalid, material, state, 80.0f);
    require(rejected.retainedPreviousState && rejected.state.previousSunlit == state.previousSunlit,
        "invalid method-1 candidate must not commit lighting transfer");
    for (int side = 0; side < 2; ++side)
        require(rejected.state.history[side].recentC == state.history[side].recentC &&
                rejected.state.history[side].modes == state.history[side].modes,
            "invalid method-1 candidate must retain both histories");
}

} // namespace

// 2026-12-08 公式统一：CPU 回退改为共用公式（裸土 Yang kB⁻¹ + 整体阻抗、Deardorff w*、凝露旁路、无干土截断、
// 方法 2 为 1 cm×1.3 到 3 m 零通量土柱）。原先逐位的温度/迭代数断言（318.358 K、6 次、底部 Dirichlet）不再成立，
// 改为物理一致性检查；新数值见 param-audit/formula-hs-report.md。
int main()
{
    using namespace histream::voxeleb;
    try {
        SoilMaterial material{0, 0.95f, 2000.0f, 0.25f, 1300.0f, 1600.0f, 1.0f, 25.0f};
        const auto initial = initialSoilState(298.15f, material.deepTemperatureC);
        const SoilWeather day{24.15f, 16.779f, 839.0f, 0.7185f, 25.0f, 770.3f * 0.8f * 0.8f, 770.3f * 0.2f * 0.8f, 333.2f, 1800.0f, true};
        const auto equilibrium = solveSoilNode(day, material, initial);
        std::cout << "day method0: sunlit " << equilibrium.state.sunlitK << " K, shaded " << equilibrium.state.shadedK
                  << " K, iterations " << equilibrium.iterations << ", H " << equilibrium.sunlit.sensible
                  << ", LE " << equilibrium.sunlit.latent << ", G " << equilibrium.sunlit.storage << '\n';
        require(equilibrium.converged && equilibrium.iterations < 50, "incorrect daytime convergence");
        require(equilibrium.state.sunlitK > 300.0f && equilibrium.state.sunlitK < 340.0f, "implausible daytime surface temperature");
        require(equilibrium.state.shadedK < equilibrium.state.sunlitK, "daytime sunlit/shaded states were not solved separately");
        require(std::abs(equilibrium.sunlit.storage - 0.35f * equilibrium.sunlit.netRadiation) < 0.001f, "method 0 storage should be 35 percent of net radiation");

        // 零通量平衡：气温 = 表面温度、饱和空气、入射长波 = 发射，所有通量为 0（凝露旁路在 e_a = e_s 时 LE = 0）。
        SoilWeather night{20.0f, 6.107f * std::pow(10.0f, 7.5f * 20.0f / 257.3f), 1013.25f,
            1.0f, 2.0f, 0.0f, 0.0f, 5.670374419f * std::pow(293.15f / 100.0f, 4.0f), 1800.0f, false};
        const auto steady = solveSoilNode(night, material, initialSoilState(293.15f, 20.0f));
        require(steady.converged && std::abs(steady.state.shadedK - 293.15f) < 0.001f, "zero-flux equilibrium was not maintained");
        require(std::abs(steady.shaded.residual) < 0.001f, "zero-flux equilibrium energy residual is wrong");

        // 凝露（§1.15）：比气温冷的饱和空气下，潜热应为负。
        SoilWeather dew = night;
        dew.downwellingLongwave = 250.0f;
        const auto dewNode = solveSoilNode(dew, material, initialSoilState(293.15f, 20.0f));
        std::cout << "dew: shaded " << dewNode.state.shadedK << " K, LE " << dewNode.shaded.latent << '\n';
        require(dewNode.shaded.latent < 0.0f, "condensation must give a negative latent heat flux");

        checkSampling();
        checkInertia(material, day, night, false);
        checkInertia(material, day, night, true);
        material.method = 1;
        const auto inertial = solveSoilNode(day, material, initial);
        require(inertial.converged && inertial.sunlit.storage > 0.0f && inertial.state.sunlitK > inertial.state.shadedK,
            "method 1 must solve both temperatures with the default atmospheric exchange");
        const auto steadySurface = solveSoilNode(night, material, initialSoilState(293.15f, 8.0f));
        require(steadySurface.converged && std::abs(steadySurface.shaded.storage) < 0.002f,
            "method 1 must start from uniform Tsold, not the deep temperature");

        material.method = 2;
        const auto conduction = solveSoilNode(day, material, initial);
        std::cout << "day method2: sunlit " << conduction.state.sunlitK << " K, G " << conduction.sunlit.storage
                  << ", top layer " << conduction.state.profileC.front() << " C, bottom " << conduction.state.profileC.back() << " C\n";
        require(conduction.converged && conduction.state.sunlitK < equilibrium.state.sunlitK, "method 2 conductive storage did not lower surface temperature");
        require(conduction.state.profileC.front() > initial.profileC.front() &&
                conduction.state.profileC.front() < conduction.state.sunlitK - 273.15f, "top soil layer must warm towards the surface");
        require(std::abs(conduction.state.profileC.back() - initial.profileC.back()) < 1.0e-3f, "zero-flux deep layer should not change within one step");

        // 2026-12-09 方法选项（决定 #7）：soilBottomBoundary = fixedTemperature。底温等于土柱初温时一步内与零通量几乎相同；
        // 底温比土柱冷 10 K 时最深层向底温冷却，表面解几乎不变（3 m 深处的边界在一步内传不到表面）。
        {
            SoilMaterial fixedMaterial = material;
            fixedMaterial.fixedBottom = true;
            const auto same = solveSoilNode(day, fixedMaterial, initial);
            require(same.converged && std::abs(same.state.sunlitK - conduction.state.sunlitK) < 1.0e-4f &&
                    std::abs(same.state.profileC.back() - conduction.state.profileC.back()) < 1.0e-4f,
                    "fixed bottom at the column temperature must match the zero-flux solution");
            fixedMaterial.deepTemperatureC = initial.profileC.back() - 10.0f;
            const auto colder = solveSoilNode(day, fixedMaterial, initial);
            std::cout << "day method2 fixed bottom -10 K: sunlit " << colder.state.sunlitK << " K, bottom layer "
                      << colder.state.profileC.back() << " C (zero flux " << conduction.state.profileC.back() << " C)\n";
            require(colder.converged && colder.state.profileC.back() < conduction.state.profileC.back() - 1.0e-4f &&
                    colder.state.profileC.back() > fixedMaterial.deepTemperatureC,
                    "fixed bottom temperature must cool the deepest layer towards it");
            require(std::abs(colder.state.sunlitK - conduction.state.sunlitK) < 1.0e-3f,
                    "a 3 m bottom boundary must not change the surface within one step");
        }

        auto extreme = day;
        extreme.absorbedDirectShortwave = 15000.0f;
        const auto nonConverged = solveSoilNode(extreme, material, initial);
        require(!nonConverged.converged && !nonConverged.retainedPreviousState &&
            nonConverged.iterations == 50 && std::isfinite(nonConverged.sunlit.residual),
            "finite iteration failure was not reported");
        require(nonConverged.state.profileC[0] > initial.profileC[0], "finite nonclosure did not stage a consistent soil column");

        auto invalid = day;
        invalid.downwellingLongwave = std::numeric_limits<float>::infinity();
        const auto retained = solveSoilNode(invalid, material, conduction.state);
        require(!retained.converged && retained.retainedPreviousState && retained.state.sunlitK == conduction.state.sunlitK &&
            retained.state.shadedK == conduction.state.shadedK && retained.state.profileC == conduction.state.profileC,
            "invalid candidates must retain both surface temperatures and the soil column");

        // MOST（§1.23）：白天不稳定，阻抗变小，地表温度不高于中性解。
        auto most = day;
        most.stabilityCorrection = true;
        material.method = 0;
        const auto stable = solveSoilNode(most, material, initial);
        std::cout << "day method0 MOST: sunlit " << stable.state.sunlitK << " K, iterations " << stable.iterations << '\n';
        require(stable.converged && stable.state.sunlitK <= equilibrium.state.sunlitK + 0.01f, "unstable MOST should not warm the surface");

        // 2026-12-08 收敛控制：低风、H ≈ 0 的 MOST 节点（001-maize 示例 02:20 / 傍晚的气象：风 0.19–0.4 m s-1）。
        // 1/L 对 0.1 W m-2 的显热都敏感，原 ζ 判据下在稳定 / 不稳定两支之间振荡；现在应在 50 次内或括号法回退内闭合，
        // 且关 MOST 的结果不受这些收敛控制影响（MOST 关时它们不启用）。
        int lowWindCases = 0, lowWindClosed = 0, lowWindIterations = 0, lowWindMaximum = 0;
        for (const float wind : {0.06f, 0.19f, 0.32f}) {
            for (float longwave = 380.0f; longwave <= 420.0f; longwave += 2.5f) {
                for (const float startOffset : {-2.0f, 0.0f, 2.0f}) {
                    SoilWeather calm{15.4f, 16.16f, 838.0f, wind, 2.0f, 0.0f, 0.0f, longwave, 1800.0f, false};
                    calm.stabilityCorrection = true;
                    const auto node = solveSoilNode(calm, material, initialSoilState(288.55f + startOffset, 20.0f));
                    ++lowWindCases;
                    lowWindIterations += node.iterations;
                    lowWindMaximum = std::max(lowWindMaximum, node.iterations);
                    if (node.converged) ++lowWindClosed;
                    else std::cout << "low-wind MOST not closed: wind " << wind << " L " << longwave << " start " << startOffset
                                   << " T " << node.state.shadedK << " H " << node.shaded.sensible << " residual " << node.shaded.residual
                                   << " iterations " << node.iterations << '\n';
                }
            }
        }
        std::cout << "low-wind MOST: " << lowWindClosed << " of " << lowWindCases << " closed, mean iterations "
                  << double(lowWindIterations) / lowWindCases << ", max " << lowWindMaximum << '\n';
        require(lowWindClosed == lowWindCases, "low-wind MOST nodes must close");
        std::cout << "CPU voxel soil energy checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
