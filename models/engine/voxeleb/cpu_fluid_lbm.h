// VoxelEB CPU 流场接口：定义 D3Q19 格点边界、背景标量与双缓冲步进和采样契约。

#pragma once

#include <array>
#include <vector>

namespace histream::voxeleb {

using FluidIndex = std::array<int, 3>;
using FluidVector = std::array<float, 3>;

enum class FluidCellKind { Air, Solid, Vegetation, Smoke, Medium };

struct FluidCellBoundary {
    FluidCellKind kind = FluidCellKind::Air;
    int surfaceIndex = -1;
    float leafAreaDensity = 0.0f;
    float fixedTemperatureK = 0.0f;
};

struct FluidScalars {
    float temperatureK;
    float smoke;
    float vaporHpa;
};

struct FluidParametersCpu {
    FluidVector spacing{1.0f, 1.0f, 1.0f};
    FluidVector ambientWind{};
    float timestep = 1.0f;
    float buoyancy = 0.0f;
    float vegetationDrag = 0.0f;
    float thermalCoupling = 0.0f;
    float diffusivity = 0.0f;
    float smokeEmission = 0.0f;
    float latticeVelocityScale = 1.0f;
    float latticeVelocityLimit = 0.18f;
    float maxPhysicalSpeed = 20.0f;
    bool omitSolidScalarSamples = false;
    bool capVaporAtSaturation = false;
};

struct FluidCellState {
    std::array<float, 19> populations;
    FluidVector velocity;
    FluidScalars scalar;
    float density;
};

class CpuFluidLattice {
public:
    CpuFluidLattice(FluidIndex dimensions, std::vector<FluidCellBoundary> boundaries,
                    const FluidParametersCpu& parameters, const std::vector<FluidScalars>& backgroundByHeight, int threads);

    // Surface entries hold sunlit and shaded temperatures in kelvin. A step
    // reads the previous lattice until every destination cell is complete.
    void step(const FluidParametersCpu& parameters, const std::vector<FluidScalars>& backgroundByHeight,
              const std::vector<std::array<float, 2>>& surfaceTemperatures, int threads);

    // 只读访问当前已完成的格网，下一次步进会交换其内容。
    const std::vector<FluidCellState>& cells() const { return m_current; }
    FluidVector sampleVelocity(const FluidVector& position) const;
    FluidScalars sampleScalars(const FluidVector& position, bool omitSolids) const;

private:
    FluidIndex m_dimensions;
    std::vector<FluidCellBoundary> m_boundaries;
    std::vector<FluidCellState> m_current;
    std::vector<FluidCellState> m_next;
};

} // namespace histream::voxeleb
