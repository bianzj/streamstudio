// 用 CPU 格子玻尔兹曼内核为体元局地空气和标量输运生成参照值。
#include "voxeleb/cpu_fluid_lbm.h"

#include <iomanip>
#include <iostream>

using namespace histream::voxeleb;

// 在固定网格上逐组读取推进步数与流体参数，输出格点状态。
int main()
{
    constexpr FluidIndex size{6, 3, 5};
    // 原生存储由快到慢依次为 x、z、y。
    const auto index = [&](int x, int y, int z) { return x + size[0] * (z + size[2] * y); };
    FluidParametersCpu parameters;
    parameters.spacing = {1.0f, 0.8f, 1.2f};
    parameters.timestep = 1.5f;
    parameters.latticeVelocityScale = 20.0f;
    parameters.smokeEmission = 0.02f;
    const std::vector<FluidScalars> ambient(size[1], {295.0f, 0.0f, 17.0f});
    int steps, mixed;
    float surface;
    std::cout << std::setprecision(17);
    while (std::cin >> steps >> mixed >> parameters.ambientWind[0] >> parameters.ambientWind[2]
                    >> surface >> parameters.thermalCoupling >> parameters.diffusivity
                    >> parameters.vegetationDrag >> parameters.buoyancy) {
        std::vector<FluidCellBoundary> cells(size[0] * size[1] * size[2]);
        cells[index(3, 0, 2)] = {FluidCellKind::Solid, 0, 0.0f, 0.0f};
        cells[index(3, 1, 2)].surfaceIndex = 0;
        if (mixed) {
            cells[index(2, 1, 2)] = {FluidCellKind::Vegetation, -1, 0.8f, 0.0f};
            cells[index(4, 1, 1)] = {FluidCellKind::Smoke, -1, 0.0f, 640.0f};
            cells[index(4, 1, 3)] = {FluidCellKind::Medium, -1, 0.0f, 298.0f};
        }
        CpuFluidLattice solver(size, cells, parameters, ambient, 1);
        for (int i = 0; i < steps; ++i) solver.step(parameters, ambient, {{surface + 4, surface - 4}}, 1);
        for (int x = 0; x < size[0]; ++x)
            for (int y = 0; y < size[1]; ++y)
                for (int z = 0; z < size[2]; ++z) {
                    const auto& cell = solver.cells()[index(x, y, z)];
                    for (const auto f : cell.populations) std::cout << f << ' ';
                    for (const auto u : cell.velocity) std::cout << u << ' ';
                    std::cout << cell.density << ' ' << cell.scalar.temperatureK << ' '
                              << cell.scalar.vaporHpa << ' ' << cell.scalar.smoke << '\n';
                }
    }
}
