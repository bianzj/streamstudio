// ==========================================================================
// 文件：voxellimits.h
// 功能：体元模式（VoxelRT / VoxelEB）的规模上限检查。逐体元的 SSBO 经描述符绑定，单个缓冲不得超过
//       GPU 的 maxStorageBufferRange；线性体元索引按设备 X/Z 工作组上限排成二维，保留 Y=1。
//       此前超限是静默的（着色器越界访问/结果截断，或丢弃图像环境项）；现在一律抛出带体元数与上限的明确错误。
// ==========================================================================
#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <cstdlib>
#include "../io/engine_environment.h"
#include <stdexcept>
#include <string>

namespace voxellimits {

// 为规模诊断中的整数插入分组分隔符。
inline std::string grouped(uint64_t value)
{
    std::string text = std::to_string(value);
    for (int i = static_cast<int>(text.size()) - 3; i > 0; i -= 3) text.insert(static_cast<size_t>(i), ",");
    return text;
}

// One per-voxel storage buffer: `voxels * bytesPerVoxel` bytes must fit maxStorageBufferRange.
inline void requireStorageRange(VkPhysicalDevice physicalDevice, const char* model, const char* bufferName,
                                uint64_t voxels, uint64_t bytesPerVoxel)
{
    if (!physicalDevice || bytesPerVoxel == 0) return;
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(physicalDevice, &properties);
    const uint64_t limit = properties.limits.maxStorageBufferRange;
    if (voxels <= limit / bytesPerVoxel) return;
    if (voxels > UINT64_MAX / bytesPerVoxel)
        throw std::runtime_error(std::string(model) + ": byte count overflow for " + bufferName);
    const uint64_t bytes = voxels * bytesPerVoxel;
    throw std::runtime_error(std::string(model) + ": " + grouped(voxels) + " voxels need " + grouped(bytes)
        + " bytes for the " + bufferName + " buffer (" + std::to_string(bytesPerVoxel) + " B per voxel), above this GPU's "
        + "maxStorageBufferRange of " + grouped(limit) + " bytes (at most " + grouped(limit / bytesPerVoxel)
        + " voxels with this buffer). Reduce the scene size or use a larger voxel edge.");
}

// 32-bit element index of a per-voxel table with `entriesPerVoxel` entries (shader index arithmetic is uint).
inline void requireIndex32(const char* model, const char* tableName, uint64_t voxels, uint64_t entriesPerVoxel)
{
    if (entriesPerVoxel == 0 || voxels <= UINT32_MAX / entriesPerVoxel) return;
    throw std::runtime_error(std::string(model) + ": " + grouped(voxels) + " voxels x " + std::to_string(entriesPerVoxel)
        + " entries exceed the 32-bit index range (4,294,967,295) of the " + tableName + " table (at most "
        + grouped(UINT32_MAX / entriesPerVoxel) + " voxels). Reduce the scene size or use a larger voxel edge.");
}

// X 方向连续、Z 方向分行。Y 固定为 1：VoxelRT 的 roundBarrier 依赖 WorkGroupID.y 恒为零。
// 仅最后一行末尾有少量空线程，所有入口先用 voxelCount / fluidCellCount 检查下标。
struct LinearGrid { uint32_t x, z; };
// 将线性任务分配到设备允许的 X/Z 工作组范围内。
inline LinearGrid linearGrid(uint64_t count, uint32_t width, uint32_t maxX, uint32_t maxZ)
{
    if (!width || !maxX || !maxZ || count > UINT32_MAX)
        throw std::runtime_error("Invalid Vulkan voxel dispatch dimensions");
    if (!count) return {0, 1};
    const uint64_t groups = (count + width - 1) / width;
    const uint64_t z = (groups + maxX - 1) / maxX;
    const uint64_t x = (groups + z - 1) / z;
    if (z > maxZ || x * z * width > uint64_t(UINT32_MAX) + 1)
        throw std::runtime_error("Voxel dispatch exceeds device X/Z limits or 32-bit shader indexing");
    return {static_cast<uint32_t>(x), static_cast<uint32_t>(z)};
}

// 查询物理设备限制后计算当前任务的调度网格。
inline LinearGrid dispatchGrid(VkPhysicalDevice device, uint64_t count, uint32_t width)
{
    VkPhysicalDeviceProperties properties{};
    if (!device) throw std::runtime_error("Missing Vulkan device for voxel dispatch");
    vkGetPhysicalDeviceProperties(device, &properties);
    auto maxX = properties.limits.maxComputeWorkGroupCount[0];
    // 测试小场景跨行索引，只允许下调，不能越过设备上限。
    if (const char* cap = stream_engine::environment("STREAM_ENGINE_VOXEL_GROUPS_X"); cap && *cap) {
        char* end = nullptr;
        const auto value = std::strtoull(cap, &end, 10);
        if (!*end && value > 0 && value < maxX) maxX = static_cast<uint32_t>(value);
    }
    return linearGrid(count, width, maxX, properties.limits.maxComputeWorkGroupCount[2]);
}
// 设备可用时预检调度规模，超限时补充调用处的诊断上下文。
inline void requireDispatch(VkPhysicalDevice device, const char* model, uint64_t count, uint32_t width)
{
    if (!device) return;
    try { (void)dispatchGrid(device, count, width); }
    catch (const std::runtime_error& e) {
        throw std::runtime_error(std::string(model) + ": " + grouped(count) + " voxels: " + e.what());
    }
}

// One device-memory allocation (vkAllocateMemory) must not exceed maxMemoryAllocationSize (0xffe00000 = 4,292,870,144 B
// on the NVIDIA driver, a little below the 4 GiB storage-buffer range). A single mesh buffer above it used to crash the
// process (access violation in the allocator) with no message.
inline uint64_t maxMemoryAllocationSize(VkPhysicalDevice physicalDevice)
{
    VkPhysicalDeviceMaintenance3Properties maintenance3{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES};
    VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    properties.pNext = &maintenance3;
    vkGetPhysicalDeviceProperties2(physicalDevice, &properties);
    return maintenance3.maxMemoryAllocationSize;
}

// `what` names the buffer ("proxy vertex", "proxy vertex staging", "acceleration structure", ...); `elements` and
// `elementName` describe its content for the message (e.g. 40,000,000 vertices).
inline void requireAllocation(VkPhysicalDevice physicalDevice, const char* model, const char* what, uint64_t bytes,
                              uint64_t elements, const char* elementName, const char* hint)
{
    if (!physicalDevice) return;
    const uint64_t limit = maxMemoryAllocationSize(physicalDevice);
    if (bytes <= limit) return;
    throw std::runtime_error(std::string(model) + ": the " + what + " buffer for " + grouped(elements) + " " + elementName
        + " needs " + grouped(bytes) + " bytes, above this GPU's maxMemoryAllocationSize of " + grouped(limit)
        + " bytes (a single allocation cannot be larger). " + hint);
}

}  // namespace voxellimits
