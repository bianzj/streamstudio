// 原生 CPU 光追的准备和执行入口；沿用 RaytracingIO 场景及 Raytracing 产品写出逻辑。

#pragma once

#include <memory>

class FileIO;
class Raytracing;
class RaytracingIO;

namespace histream::raytracing {

void prepareCpuScene(std::shared_ptr<FileIO>& input, std::shared_ptr<RaytracingIO>& scene, Raytracing& solver);
int runCpuScene(std::shared_ptr<FileIO>& input, std::shared_ptr<RaytracingIO>& scene, Raytracing& solver, int threads);

} // namespace histream::raytracing
