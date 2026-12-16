#pragma once

#include <memory>

class FileIO;
class Geometry;
class VoxelrtIO;

namespace histream::voxelrt {

void validateCpuInput(const FileIO& input, bool experimentalOpaqueObjects);
void validateCpuMaterials(const VoxelrtIO& scene);
void runCpuScene(std::shared_ptr<FileIO>& input, std::shared_ptr<VoxelrtIO>& scene, Geometry& geometry, int threads);

} // namespace histream::voxelrt
