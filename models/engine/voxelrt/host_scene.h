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
