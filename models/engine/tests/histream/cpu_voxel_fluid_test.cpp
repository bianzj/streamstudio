#include "../../voxeleb/cpu_fluid_lbm.h"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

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
        constexpr FluidIndex dimensions{7, 4, 5};
        const int count = dimensions[0] * dimensions[1] * dimensions[2];
        const auto linear = [&](int x, int y, int z) { return x + dimensions[0] * (z + dimensions[2] * y); };
        const std::vector<FluidScalars> ambient(dimensions[1], {295.0f, 0.0f, 15.0f});
        FluidParametersCpu parameters;
        parameters.spacing = {1.0f, 1.0f, 1.0f};
        parameters.timestep = 2.0f;
        parameters.thermalCoupling = 1.0f;
        parameters.buoyancy = 0.033f;
        parameters.diffusivity = 0.08f;
        parameters.latticeVelocityScale = 20.0f;

        std::vector<FluidCellBoundary> cells(count);
        const int solid = linear(3, 0, 2), air = linear(3, 1, 2);
        cells[solid] = {FluidCellKind::Solid, 0, 0.0f, 0.0f};
        cells[air].surfaceIndex = 0;
        CpuFluidLattice equilibrium(dimensions, cells, parameters, ambient, 3);
        for (int step = 0; step < 10; ++step) equilibrium.step(parameters, ambient, {{295.0f, 295.0f}}, 3);
        float mass = 0.0f;
        for (const auto& cell : equilibrium.cells()) {
            mass += cell.density;
            require(std::abs(cell.density - 1.0f) < 1.0e-6f && std::abs(cell.velocity[0]) < 1.0e-6f &&
                std::abs(cell.velocity[1]) < 1.0e-6f && std::abs(cell.velocity[2]) < 1.0e-6f, "rest equilibrium or solid no-slip was lost");
            require(std::abs(cell.scalar.temperatureK - 295.0f) < 0.001f, "uniform temperature did not remain stationary");
        }
        require(std::abs(mass - count) < 1.0e-3f, "rest equilibrium lost mass");

        CpuFluidLattice heated(dimensions, cells, parameters, ambient, 1);
        heated.step(parameters, ambient, {{330.0f, 320.0f}}, 4);
        require(heated.cells()[solid].velocity == FluidVector{}, "solid cell acquired wind");
        require(heated.cells()[solid].scalar.temperatureK == 325.0f, "solid boundary did not retain coupled surface temperature");
        const float expectedAir = 295.0f + 30.0f * (1.0f - std::exp(-2.0f / 60.0f));
        require(std::abs(heated.cells()[air].scalar.temperatureK - expectedAir) < 0.001f && heated.cells()[air].velocity[1] > 0.0f,
            "surface heating did not warm the incident air or drive buoyancy");

        const auto beforeRejectedStep = heated.cells();
        auto excessive = parameters;
        excessive.buoyancy = std::numeric_limits<float>::max();
        bool rejectedStep = false;
        try {
            heated.step(excessive, ambient, {{400.0f, 400.0f}}, 4);
        } catch (const std::runtime_error&) {
            rejectedStep = true;
        }
        require(rejectedStep, "non-finite acceleration did not reject the current step");
        for (std::size_t i = 0; i < heated.cells().size(); ++i) {
            const auto& before = beforeRejectedStep[i];
            const auto& after = heated.cells()[i];
            require(before.populations == after.populations && before.velocity == after.velocity &&
                before.scalar.temperatureK == after.scalar.temperatureK && before.density == after.density,
                "failed substep committed its partial results");
        }

        parameters.ambientWind = {0.8f, 0.0f, 0.0f};
        CpuFluidLattice serial(dimensions, cells, parameters, ambient, 1);
        CpuFluidLattice parallel(dimensions, cells, parameters, ambient, 4);
        for (int step = 0; step < 24; ++step) {
            serial.step(parameters, ambient, {{330.0f, 320.0f}}, 1);
            parallel.step(parameters, ambient, {{330.0f, 320.0f}}, 4);
        }
        for (std::size_t i = 0; i < parallel.cells().size(); ++i) {
            const auto& a = serial.cells()[i];
            const auto& b = parallel.cells()[i];
            require(a.populations == b.populations && a.velocity == b.velocity && a.density == b.density &&
                a.scalar.temperatureK == b.scalar.temperatureK && a.scalar.vaporHpa == b.scalar.vaporHpa &&
                a.scalar.smoke == b.scalar.smoke, "parallel thread count changed a lattice cell");
        }
        const auto& inlet = parallel.cells()[linear(0, 1, 2)];
        require(inlet.density == 1.0f && std::abs(inlet.velocity[0] - 0.8f) < 1.0e-6f &&
            inlet.scalar.temperatureK == 295.0f && inlet.scalar.vaporHpa == 15.0f, "inlet state is not prescribed correctly");
        require(parallel.sampleVelocity({0.0f, 1.0f, 2.0f}) == inlet.velocity, "point sampling changed the inlet velocity");

        bool rejected = false;
        try {
            CpuFluidLattice invalid({-1, 4, 5}, cells, parameters, ambient, 2);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        require(rejected, "negative grid dimension did not fail before allocation");
        std::cout << "CPU D3Q19 fluid checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
