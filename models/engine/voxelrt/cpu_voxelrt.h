// VoxelRT 原生 CPU 接口：区分工程选项校验、已解析材质校验和多视角场景运行。

#pragma once

#include <memory>

class FileIO;
class Geometry;
class VoxelrtIO;

namespace histream::voxelrt {

// 体元化之前检查 CPU 支持的场景和观测组合，按开关允许实验性不透明对象。
void validateCpuInput(const FileIO& input, bool experimentalOpaqueObjects);
// 针对准备好的场景检查 CPU 传输可处理的材质。
void validateCpuMaterials(const VoxelrtIO& scene);
// 使用指定线程数执行 CPU 辐射传输和观测写出。
void runCpuScene(std::shared_ptr<FileIO>& input, std::shared_ptr<VoxelrtIO>& scene, Geometry& geometry, int threads);

} // namespace histream::voxelrt
