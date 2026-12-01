#pragma once

#include "../shared/compute/observation_time.h"

#include <array>
#include <cstddef>
#include <filesystem>
#include <functional>

namespace histream::voxeleb {

struct FluidRasterCell {
    bool solid;
    std::array<float, 3> windMps;
    float airTemperatureK;
};

void writeFluidRasters(const std::filesystem::path& directory, std::array<int, 3> dimensions,
                       std::array<float, 3> spacing, double originX, double upperY,
                       float height, ObservationMinute time, bool outputWind, bool outputAirTemperature,
                       const std::function<FluidRasterCell(std::size_t)>& readCell);

} // namespace histream::voxeleb
