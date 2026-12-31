// VoxelEB 流场栅格接口：CPU 和 GPU 读回路径通过同一种格点回调提供风速、开尔文气温和固体标记。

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

// 回调按 x 最快、z 次之、y 分层的线性序号读取格点，只写所选产品。
void writeFluidRasters(const std::filesystem::path& directory, std::array<int, 3> dimensions,
                       std::array<float, 3> spacing, double originX, double upperY,
                       float height, ObservationMinute time, bool outputWind, bool outputAirTemperature,
                       const std::function<FluidRasterCell(std::size_t)>& readCell);

} // namespace histream::voxeleb
