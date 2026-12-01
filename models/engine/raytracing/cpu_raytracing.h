#pragma once

#include <memory>

class FileIO;
class Raytracing;
class RaytracingIO;

namespace histream::raytracing {

void prepareCpuScene(std::shared_ptr<FileIO>& input, std::shared_ptr<RaytracingIO>& scene, Raytracing& solver);
int runCpuScene(std::shared_ptr<FileIO>& input, std::shared_ptr<RaytracingIO>& scene, Raytracing& solver, int threads);

} // namespace histream::raytracing
