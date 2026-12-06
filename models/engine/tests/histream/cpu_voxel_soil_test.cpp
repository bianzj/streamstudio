#include "../../voxeleb/cpu_soil_energy.h"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

} // namespace

int main()
{
    using namespace histream::voxeleb;
    try {
        SoilMaterial material{0, 0.95f, 2000.0f, 0.25f, 1300.0f, 1600.0f, 1.0f, 25.0f};
        const auto initial = initialSoilState(298.15f, material.deepTemperatureC);
        const SoilWeather day{24.15f, 16.779f, 839.0f, 0.7185f, 25.0f, 770.3f * 0.8f * 0.8f, 770.3f * 0.2f * 0.8f, 333.2f, 1800.0f, true};
        const auto equilibrium = solveSoilNode(day, material, initial);
        // 2026-12-05：空气密度改用与 GPU 相同的湿空气公式（839 hPa、24 °C 时约 0.976 kg m-3，原常数 1.2047），
        // 显热交换变弱，日间光照面温度由 315.774 K 升到 318.358 K；迭代次数 5 → 6。
        require(equilibrium.converged && equilibrium.iterations == 6, "incorrect daytime convergence");
        require(std::abs(equilibrium.state.sunlitK - 318.358f) < 0.01f, "incorrect daytime surface temperature");
        require(equilibrium.state.shadedK < equilibrium.state.sunlitK, "daytime sunlit/shaded states were not solved separately");
        require(std::abs(equilibrium.sunlit.storage - 0.35f * equilibrium.sunlit.netRadiation) < 0.001f, "method 0 storage should be 35 percent of net radiation");

        SoilWeather night{20.0f, 6.107f * std::pow(10.0f, 7.5f * 20.0f / 257.3f), 1013.25f,
            1.0f, 2.0f, 0.0f, 0.0f, 5.6704f * std::pow(293.15f / 100.0f, 4.0f), 1800.0f, false};
        const auto steady = solveSoilNode(night, material, initialSoilState(293.15f, 20.0f));
        require(steady.converged && std::abs(steady.state.shadedK - 293.15f) < 0.001f, "zero-flux equilibrium was not maintained");
        require(std::abs(steady.shaded.residual) < 0.001f, "zero-flux equilibrium energy residual is wrong");

        material.method = 2;
        const auto conduction = solveSoilNode(day, material, initial);
        require(conduction.converged && conduction.state.sunlitK < equilibrium.state.sunlitK, "method 2 conductive storage did not lower surface temperature");
        require(std::abs(conduction.state.profileC.front() - (conduction.state.sunlitK - 273.15f)) < 0.0001f, "wrong surface boundary when committing the column");
        require(conduction.state.profileC.back() == material.deepTemperatureC, "wrong deep soil boundary");
        require(initial.profileC.front() == 25.0f && conduction.state.profileC[1] > initial.profileC[1], "soil heat history was not evolved from a frozen prior column");

        auto extreme = day;
        extreme.absorbedDirectShortwave = 15000.0f;
        const auto nonConverged = solveSoilNode(extreme, material, initial);
        require(!nonConverged.converged && !nonConverged.retainedPreviousState &&
            nonConverged.iterations == 50 && std::isfinite(nonConverged.sunlit.residual),
            "finite iteration failure was not reported");
        require(std::abs(nonConverged.state.profileC.front() - (nonConverged.state.sunlitK - 273.15f)) < 0.0001f &&
            nonConverged.state.profileC[1] > initial.profileC[1], "finite nonclosure did not stage a consistent soil column");

        auto invalid = day;
        invalid.downwellingLongwave = std::numeric_limits<float>::infinity();
        const auto retained = solveSoilNode(invalid, material, conduction.state);
        require(!retained.converged && retained.retainedPreviousState && retained.state.sunlitK == conduction.state.sunlitK &&
            retained.state.shadedK == conduction.state.shadedK && retained.state.profileC == conduction.state.profileC,
            "invalid candidates must retain both surface temperatures and the soil column");
        std::cout << "CPU voxel soil energy checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
