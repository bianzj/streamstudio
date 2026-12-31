// VoxelRT 主机准备接口：为 CPU 和 Vulkan 后端提供一致的材质、体元格网与观测几何。

#pragma once

#include <memory>

class FileIO;
class Geometry;
class VoxelrtIO;

namespace histream::voxelrt {

// Populates materials, the NanoVDB grid and camera/light geometry from an already
// parsed VoxelRT input. Does not create or use Vulkan device resources.
void prepareHostScene(std::shared_ptr<FileIO>& input, std::shared_ptr<VoxelrtIO>& scene, Geometry& geometry);

} // namespace histream::voxelrt
