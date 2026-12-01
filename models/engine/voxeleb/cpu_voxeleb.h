#pragma once

#include <memory>

class FileIO;
class Geometry;
class VoxelebIO;

namespace histream::voxeleb {

void prepareCpuSoilScene(std::shared_ptr<FileIO>& input, std::shared_ptr<VoxelebIO>& scene, Geometry& geometry);
int runCpuSoilScene(std::shared_ptr<FileIO>& input, std::shared_ptr<VoxelebIO>& scene, Geometry& geometry, int threads);

} // namespace histream::voxeleb
