// ==========================================================================
// 文件：vulkan_compute.h
// 功能：通用 Vulkan 计算执行器（2026-12-11，像元引擎 EB 的 GPU 版本与 GPU 对照程序共用）。运行时动态加载 vulkan-1
//   （没有 Vulkan 的机器照常运行 CPU），选独显优先、其次集显；可要求 shaderFloat64（双精度核）。
// 主要接口：
//   VulkanCompute(options)：初始化设备（不满足要求时抛出，由调用方回退 CPU）
//   buffer(bytes, readback)：host-visible + coherent 的存储缓冲（readback 优先 HOST_CACHED，CPU 读得快）
//   kernel(spirv, bindings, pushBytes, name)：建一个计算管线（驱动编译在工作线程里限时，超时抛出并把设备标为 abandoned）
//   bind(kernel, binding, buffer)、dispatch(kernel, groups, push)：同步执行（提交并等待）
// 约定：每个核一个描述符集，绑定 0..bindings−1 都是存储缓冲；工作组大小由着色器决定（groups 为工作组个数）。
// ==========================================================================
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace stream_engine::gpu {

struct ComputeOptions {
    bool float64 = false;               // 需要 shaderFloat64
    const char* label = "STREAM";       // 报错前缀
    double compileTimeoutSeconds = 180; // 驱动编译限时（环境变量 STREAM_ENGINE_GPU_COMPILE_TIMEOUT 覆盖）
};

class VulkanCompute {
public:
    class Buffer {
    public:
        virtual ~Buffer() = default;
        virtual void* data() = 0;
        virtual std::size_t size() const = 0;
    };

    explicit VulkanCompute(const ComputeOptions& options);
    ~VulkanCompute();
    VulkanCompute(const VulkanCompute&) = delete;
    VulkanCompute& operator=(const VulkanCompute&) = delete;

    const std::string& deviceName() const;
    std::size_t maxStorageRange() const;
    std::size_t maxGroups() const;

    std::shared_ptr<Buffer> buffer(std::size_t bytes, bool readback = false);
    // 2026-12-12：GPU 反复读的输入（强迫帧、像元静态表）优先放显存里可映射的部分（DEVICE_LOCAL + HOST_VISIBLE，即 ReBAR / 256 MB
    // 窗口）；没有或分配失败时退回普通映射内存（行为同 buffer）。
    std::shared_ptr<Buffer> deviceBuffer(std::size_t bytes);
    // 返回核编号；失败（含编译超时）抛出 std::runtime_error。
    int kernel(const std::uint32_t* spirv, std::size_t bytes, std::uint32_t bindings, std::uint32_t pushBytes, const char* name);
    void bind(int kernel, std::uint32_t binding, const std::shared_ptr<Buffer>& buffer);
    void dispatch(int kernel, std::uint32_t groups, const void* push, std::size_t pushBytes);

private:
    class Implementation;
    std::unique_ptr<Implementation> m_impl;
};

}  // namespace stream_engine::gpu
