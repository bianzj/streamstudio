// ==========================================================================
// 文件：shared/imaging/vulkan_compute.cpp（不放 shared/compute：那里的 .cpp 会被 histream 引擎按目录收进去、不带 STREAM_PIXEL_VULKAN）
// 功能：通用 Vulkan 计算执行器的实现（声明见 vulkan_compute.h）。动态加载 Vulkan，host-visible 映射缓冲，
//   每核一个描述符集；驱动编译在工作线程里限时（实测有过驱动编译 17 分钟不返回的情况）。
// ==========================================================================
#include "vulkan_compute.h"

#include <stdexcept>

#if STREAM_PIXEL_VULKAN
#include "../io/engine_environment.h"

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <limits>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace stream_engine::gpu {
namespace {

#define STREAM_GPU_INSTANCE(X) \
    X(vkDestroyInstance) X(vkEnumeratePhysicalDevices) X(vkGetPhysicalDeviceProperties) X(vkGetPhysicalDeviceFeatures) \
    X(vkGetPhysicalDeviceQueueFamilyProperties) X(vkGetPhysicalDeviceMemoryProperties) X(vkCreateDevice) X(vkGetDeviceProcAddr)
#define STREAM_GPU_DEVICE(X) \
    X(vkDestroyDevice) X(vkGetDeviceQueue) X(vkDeviceWaitIdle) X(vkCreateBuffer) X(vkDestroyBuffer) \
    X(vkGetBufferMemoryRequirements) X(vkAllocateMemory) X(vkFreeMemory) X(vkBindBufferMemory) X(vkMapMemory) X(vkUnmapMemory) \
    X(vkCreateShaderModule) X(vkDestroyShaderModule) X(vkCreateDescriptorSetLayout) X(vkDestroyDescriptorSetLayout) \
    X(vkCreatePipelineLayout) X(vkDestroyPipelineLayout) X(vkCreateComputePipelines) X(vkDestroyPipeline) \
    X(vkCreateDescriptorPool) X(vkDestroyDescriptorPool) X(vkAllocateDescriptorSets) X(vkUpdateDescriptorSets) \
    X(vkCreateCommandPool) X(vkDestroyCommandPool) X(vkAllocateCommandBuffers) X(vkResetCommandBuffer) \
    X(vkBeginCommandBuffer) X(vkEndCommandBuffer) X(vkCmdPipelineBarrier) X(vkCmdBindPipeline) X(vkCmdBindDescriptorSets) \
    X(vkCmdPushConstants) X(vkCmdDispatch) X(vkCreateFence) X(vkDestroyFence) X(vkQueueSubmit) X(vkWaitForFences) X(vkResetFences)

struct Api {
#define DECLARE(name) PFN_##name name = nullptr;
    DECLARE(vkCreateInstance)
    STREAM_GPU_INSTANCE(DECLARE)
    STREAM_GPU_DEVICE(DECLARE)
#undef DECLARE
    PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = nullptr;
#ifdef _WIN32
    HMODULE loader = nullptr;
#else
    void* loader = nullptr;
#endif
    // 检查 Vulkan 符号地址并写入对应的接口指针。
    template <class Function>
    static void load(Function& pointer, PFN_vkVoidFunction entry, const char* name)
    {
        if (!entry) throw std::runtime_error(std::string("Vulkan loader lacks ") + name);
        pointer = reinterpret_cast<Function>(entry);
    }
    // 按平台打开 Vulkan 加载器，获取全局入口。
    void open()
    {
#ifdef _WIN32
        loader = LoadLibraryExW(L"vulkan-1.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (loader) vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(GetProcAddress(loader, "vkGetInstanceProcAddr"));
#else
        loader = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
        if (loader) vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(loader, "vkGetInstanceProcAddr"));
#endif
        if (!vkGetInstanceProcAddr) throw std::runtime_error("Vulkan loader is unavailable");
        load(vkCreateInstance, vkGetInstanceProcAddr(nullptr, "vkCreateInstance"), "vkCreateInstance");
    }
    // 解析实例级设备枚举与选择接口。
    void bindInstance(VkInstance instance)
    {
#define LOAD_INSTANCE(name) load(name, vkGetInstanceProcAddr(instance, #name), #name);
        STREAM_GPU_INSTANCE(LOAD_INSTANCE)
#undef LOAD_INSTANCE
    }
    // 解析逻辑设备级资源和命令接口。
    void bindDevice(VkDevice device)
    {
#define LOAD_DEVICE(name) load(name, vkGetDeviceProcAddr(device, #name), #name);
        STREAM_GPU_DEVICE(LOAD_DEVICE)
#undef LOAD_DEVICE
    }
    // 释放当前平台的 Vulkan 动态库句柄。
    ~Api()
    {
#ifdef _WIN32
        if (loader) FreeLibrary(loader);
#else
        if (loader) dlclose(loader);
#endif
    }
};
#undef STREAM_GPU_INSTANCE
#undef STREAM_GPU_DEVICE

}  // namespace

class VulkanCompute::Implementation {
public:
    struct Storage : Buffer {
        Implementation* owner = nullptr;
        VkBuffer handle = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        void* address = nullptr;
        std::size_t bytes = 0;
        // 返回可供主机访问的缓冲映射地址。
        void* data() override { return address; }
        // 返回存储缓冲的字节容量。
        std::size_t size() const override { return bytes; }
        // 按依赖顺序解除映射并释放缓冲和设备内存。
        ~Storage() override
        {
            if (!owner || owner->abandoned) return;
            const Api& api = owner->api;
            if (address) api.vkUnmapMemory(owner->device, memory);
            if (handle) api.vkDestroyBuffer(owner->device, handle, nullptr);
            if (memory) api.vkFreeMemory(owner->device, memory, nullptr);
        }
    };
    struct Kernel {
        VkShaderModule shader = VK_NULL_HANDLE;
        VkDescriptorSetLayout descriptors = VK_NULL_HANDLE;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;
        VkDescriptorPool pool = VK_NULL_HANDLE;
        VkDescriptorSet set = VK_NULL_HANDLE;
        std::uint32_t bindings = 0, pushBytes = 0;
        std::vector<std::shared_ptr<Buffer>> bound;
    };

    Api api;
    ComputeOptions options;
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice gpu = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool commands = VK_NULL_HANDLE;
    VkCommandBuffer command = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    std::uint32_t family = 0;
    std::string name;
    std::size_t rangeLimit = 0, groupLimit = 0;
    std::vector<Kernel> kernels;
    bool abandoned = false;

    // 将计算阶段与失败原因组合为后端错误。
    std::runtime_error failure(const std::string& what) const { return std::runtime_error(std::string(options.label) + " Vulkan: " + what); }
    // 拦截失败的 Vulkan 调用并报告对应操作。
    void check(VkResult result, const char* action) const
    {
        if (result != VK_SUCCESS) throw failure(std::string(action) + " failed (VkResult " + std::to_string(result) + ")");
    }

    // 按计算选项建立 Vulkan 实例、计算设备和命令资源。
    void initialize()
    {
        api.open();
        const VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "STREAM", 0, nullptr, 0, VK_API_VERSION_1_1};
        const VkInstanceCreateInfo instanceInfo{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &app, 0, nullptr, 0, nullptr};
        check(api.vkCreateInstance(&instanceInfo, nullptr, &instance), "create Vulkan instance");
        api.bindInstance(instance);
        std::uint32_t count = 0;
        check(api.vkEnumeratePhysicalDevices(instance, &count, nullptr), "count physical devices");
        std::vector<VkPhysicalDevice> devices(count);
        if (count) check(api.vkEnumeratePhysicalDevices(instance, &count, devices.data()), "read physical devices");
        int bestRank = 0;
        for (const auto candidate : devices) {
            VkPhysicalDeviceProperties properties{};
            api.vkGetPhysicalDeviceProperties(candidate, &properties);
            const int rank = properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 2 :
                properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 1 : 0;
            if (rank <= bestRank || properties.apiVersion < VK_API_VERSION_1_1) continue;
            if (options.float64) {
                VkPhysicalDeviceFeatures features{};
                api.vkGetPhysicalDeviceFeatures(candidate, &features);
                if (!features.shaderFloat64) continue;
            }
            std::uint32_t queueCount = 0;
            api.vkGetPhysicalDeviceQueueFamilyProperties(candidate, &queueCount, nullptr);
            std::vector<VkQueueFamilyProperties> queues(queueCount);
            api.vkGetPhysicalDeviceQueueFamilyProperties(candidate, &queueCount, queues.data());
            for (std::uint32_t index = 0; index < queueCount; ++index) {
                if (!queues[index].queueCount || !(queues[index].queueFlags & VK_QUEUE_COMPUTE_BIT)) continue;
                gpu = candidate;
                bestRank = rank;
                family = index;
                rangeLimit = properties.limits.maxStorageBufferRange;
                groupLimit = properties.limits.maxComputeWorkGroupCount[0];
                name = properties.deviceName;
                break;
            }
        }
        if (!gpu)
            throw failure(options.float64 ? "no discrete or integrated Vulkan 1.1 GPU with shaderFloat64"
                                          : "no discrete or integrated Vulkan 1.1 GPU");
        const float priority = 1.0f;
        const VkDeviceQueueCreateInfo queueInfo{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, family, 1, &priority};
        VkPhysicalDeviceFeatures enabled{};
        enabled.shaderFloat64 = options.float64 ? VK_TRUE : VK_FALSE;
        const VkDeviceCreateInfo deviceInfo{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, nullptr, 0, 1, &queueInfo, 0, nullptr, 0, nullptr, &enabled};
        check(api.vkCreateDevice(gpu, &deviceInfo, nullptr, &device), "create GPU device");
        api.bindDevice(device);
        api.vkGetDeviceQueue(device, family, 0, &queue);
        const VkCommandPoolCreateInfo commandInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
            VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, family};
        check(api.vkCreateCommandPool(device, &commandInfo, nullptr, &commands), "create command pool");
        const VkCommandBufferAllocateInfo bufferInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, commands,
            VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        check(api.vkAllocateCommandBuffers(device, &bufferInfo, &command), "allocate command buffer");
        const VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        check(api.vkCreateFence(device, &fenceInfo, nullptr, &fence), "create fence");
    }

    // 释放计算管线、描述符、命令资源和设备。
    ~Implementation()
    {
        if (abandoned || !device) return;  // 编译超时：驱动线程可能还在用设备，对象留给进程退出时回收
        if (api.vkDeviceWaitIdle) api.vkDeviceWaitIdle(device);
        for (auto& kernel : kernels) {
            kernel.bound.clear();
            if (kernel.pipeline) api.vkDestroyPipeline(device, kernel.pipeline, nullptr);
            if (kernel.pool) api.vkDestroyDescriptorPool(device, kernel.pool, nullptr);
            if (kernel.layout) api.vkDestroyPipelineLayout(device, kernel.layout, nullptr);
            if (kernel.descriptors) api.vkDestroyDescriptorSetLayout(device, kernel.descriptors, nullptr);
            if (kernel.shader) api.vkDestroyShaderModule(device, kernel.shader, nullptr);
        }
        if (fence) api.vkDestroyFence(device, fence, nullptr);
        if (commands) api.vkDestroyCommandPool(device, commands, nullptr);
        api.vkDestroyDevice(device, nullptr);
        if (instance && api.vkDestroyInstance) api.vkDestroyInstance(instance, nullptr);
    }

    // 根据读回和设备驻留要求选择内存并创建缓冲。
    std::shared_ptr<Buffer> buffer(std::size_t bytes, bool readback, bool preferDevice = false)
    {
        if (bytes > rangeLimit) throw failure("buffer exceeds maxStorageBufferRange");
        auto storage = std::make_shared<Storage>();
        storage->owner = this;
        storage->bytes = std::max<std::size_t>(bytes, 16);
        const VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, storage->bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
        check(api.vkCreateBuffer(device, &info, nullptr, &storage->handle), "create storage buffer");
        VkMemoryRequirements requirements{};
        api.vkGetBufferMemoryRequirements(device, storage->handle, &requirements);
        VkPhysicalDeviceMemoryProperties types{};
        api.vkGetPhysicalDeviceMemoryProperties(gpu, &types);
        constexpr VkMemoryPropertyFlags access = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const auto find = [&](VkMemoryPropertyFlags wanted) {
            std::uint32_t type = 0;
            while (type < types.memoryTypeCount &&
                   ((requirements.memoryTypeBits & (1U << type)) == 0 || (types.memoryTypes[type].propertyFlags & wanted) != wanted))
                ++type;
            return type;
        };
        std::uint32_t type = readback ? find(access | VK_MEMORY_PROPERTY_HOST_CACHED_BIT) : types.memoryTypeCount;
        bool allocated = false;
        if (preferDevice) {
            const std::uint32_t local = find(access | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (local != types.memoryTypeCount) {
                const VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, requirements.size, local};
                allocated = api.vkAllocateMemory(device, &allocate, nullptr, &storage->memory) == VK_SUCCESS;
            }
        }
        if (type == types.memoryTypeCount) type = find(access);
        if (type == types.memoryTypeCount) throw failure("no host-coherent storage memory");
        if (!allocated) {
            const VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, requirements.size, type};
            check(api.vkAllocateMemory(device, &allocate, nullptr, &storage->memory), "allocate mapped memory");
        }
        check(api.vkBindBufferMemory(device, storage->handle, storage->memory, 0), "bind storage buffer");
        check(api.vkMapMemory(device, storage->memory, 0, VK_WHOLE_SIZE, 0, &storage->address), "map storage buffer");
        return storage;
    }

    // 由 SPIR-V、绑定数量和推送常量大小建立计算管线。
    int kernel(const std::uint32_t* spirv, std::size_t bytes, std::uint32_t bindings, std::uint32_t pushBytes, const char* kernelName)
    {
        if (abandoned) throw failure("device abandoned after a compile timeout");
        Kernel k;
        k.bindings = bindings;
        k.pushBytes = pushBytes;
        std::vector<VkDescriptorSetLayoutBinding> layoutBindings(bindings);
        for (std::uint32_t index = 0; index < bindings; ++index)
            layoutBindings[index] = {index, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        const VkDescriptorSetLayoutCreateInfo descriptorInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, bindings,
            layoutBindings.data()};
        check(api.vkCreateDescriptorSetLayout(device, &descriptorInfo, nullptr, &k.descriptors), "create descriptor layout");
        const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, pushBytes};
        const VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &k.descriptors,
            pushBytes ? 1u : 0u, pushBytes ? &push : nullptr};
        check(api.vkCreatePipelineLayout(device, &layoutInfo, nullptr, &k.layout), "create pipeline layout");
        const VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, std::max<std::uint32_t>(bindings, 1)};
        const VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &poolSize};
        check(api.vkCreateDescriptorPool(device, &poolInfo, nullptr, &k.pool), "create descriptor pool");
        const VkDescriptorSetAllocateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, k.pool, 1, &k.descriptors};
        check(api.vkAllocateDescriptorSets(device, &setInfo, &k.set), "allocate descriptor set");
        k.bound.resize(bindings);
        // 驱动编译在工作线程里限时（线程只拷贝句柄与函数指针）。
        struct Job {
            std::promise<VkResult> done;
            VkShaderModule shader = VK_NULL_HANDLE;
            VkPipeline pipeline = VK_NULL_HANDLE;
        };
        auto job = std::make_shared<Job>();
        std::future<VkResult> finished = job->done.get_future();
        const auto createModule = api.vkCreateShaderModule;
        const auto createPipelines = api.vkCreateComputePipelines;
        const VkDevice logical = device;
        const VkPipelineLayout pipelineLayout = k.layout;
        std::thread([job, createModule, createPipelines, logical, pipelineLayout, spirv, bytes] {
            const VkShaderModuleCreateInfo shaderInfo{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, bytes, spirv};
            VkResult result = createModule(logical, &shaderInfo, nullptr, &job->shader);
            if (result == VK_SUCCESS) {
                const VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                    VK_SHADER_STAGE_COMPUTE_BIT, job->shader, "main", nullptr};
                const VkComputePipelineCreateInfo pipelineInfo{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0, stage, pipelineLayout,
                    VK_NULL_HANDLE, -1};
                result = createPipelines(logical, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &job->pipeline);
            }
            job->done.set_value(result);
        }).detach();
        double timeout = options.compileTimeoutSeconds;
        if (const char* text = stream_engine::environment("STREAM_ENGINE_GPU_COMPILE_TIMEOUT")) {
            const double value = std::atof(text);
            if (value > 0.0) timeout = value;
        }
        const auto started = std::chrono::steady_clock::now();
        if (finished.wait_for(std::chrono::duration<double>(timeout)) != std::future_status::ready) {
            abandoned = true;
            throw failure(std::string(kernelName) + " pipeline compile exceeded " + std::to_string(static_cast<int>(timeout)) + " s");
        }
        const VkResult created = finished.get();
        if (stream_engine::environment("STREAM_ENGINE_PIXEL_GPU_PROFILE"))
            std::fprintf(stderr, "%s GPU pipeline %s: %.2f s (VkResult %d)\n", options.label, kernelName,
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(), static_cast<int>(created));
        if (created != VK_SUCCESS) {
            if (job->shader) api.vkDestroyShaderModule(device, job->shader, nullptr);
            api.vkDestroyDescriptorPool(device, k.pool, nullptr);
            api.vkDestroyPipelineLayout(device, k.layout, nullptr);
            api.vkDestroyDescriptorSetLayout(device, k.descriptors, nullptr);
            throw failure(std::string("create ") + kernelName + " pipeline failed (VkResult " + std::to_string(created) + ")");
        }
        k.shader = job->shader;
        k.pipeline = job->pipeline;
        kernels.push_back(std::move(k));
        return static_cast<int>(kernels.size()) - 1;
    }

    // 把目标缓冲关联到所选内核的描述符槽位。
    void bind(int index, std::uint32_t binding, const std::shared_ptr<Buffer>& target)
    {
        Kernel& k = kernels.at(static_cast<std::size_t>(index));
        if (binding >= k.bindings) throw failure("binding out of range");
        const auto* storage = static_cast<const Storage*>(target.get());
        const VkDescriptorBufferInfo range{storage->handle, 0, storage->bytes};
        const VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, k.set, binding, 0, 1,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &range, nullptr};
        api.vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
        k.bound[binding] = target;
    }

    // 为选定内核提交工作组和推送常量，完成同步后返回。
    void dispatch(int index, std::uint32_t groups, const void* push, std::size_t pushBytes)
    {
        Kernel& k = kernels.at(static_cast<std::size_t>(index));
        if (pushBytes != k.pushBytes) throw failure("push constant size mismatch");
        for (const auto& bound : k.bound)
            if (!bound) throw failure("dispatch with an unbound buffer");
        if (!groups) return;
        check(api.vkResetCommandBuffer(command, 0), "reset command buffer");
        const VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        check(api.vkBeginCommandBuffer(command, &begin), "begin command buffer");
        const VkMemoryBarrier upload{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
        api.vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &upload, 0, nullptr, 0, nullptr);
        api.vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, k.pipeline);
        api.vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, k.layout, 0, 1, &k.set, 0, nullptr);
        if (pushBytes) api.vkCmdPushConstants(command, k.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, static_cast<std::uint32_t>(pushBytes), push);
        api.vkCmdDispatch(command, groups, 1, 1);
        const VkMemoryBarrier download{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
        api.vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &download, 0, nullptr, 0, nullptr);
        check(api.vkEndCommandBuffer(command), "end command buffer");
        const VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &command, 0, nullptr};
        check(api.vkQueueSubmit(queue, 1, &submit, fence), "submit dispatch");
        check(api.vkWaitForFences(device, 1, &fence, VK_TRUE, std::numeric_limits<std::uint64_t>::max()), "wait for dispatch");
        check(api.vkResetFences(device, 1, &fence), "reset fence");
    }
};

// 复制计算选项并初始化内部设备实现。
VulkanCompute::VulkanCompute(const ComputeOptions& options) : m_impl(std::make_unique<Implementation>())
{
    m_impl->options = options;
    m_impl->initialize();
}
VulkanCompute::~VulkanCompute() = default;
// 读取当前计算设备名称，供运行摘要使用。
const std::string& VulkanCompute::deviceName() const { return m_impl->name; }
// 查询单个存储缓冲可绑定的最大字节数。
std::size_t VulkanCompute::maxStorageRange() const { return m_impl->rangeLimit; }
// 返回单次调度允许的工作组上限。
std::size_t VulkanCompute::maxGroups() const { return m_impl->groupLimit; }
// 按字节数与读回需求申请后端缓冲。
std::shared_ptr<VulkanCompute::Buffer> VulkanCompute::buffer(std::size_t bytes, bool readback) { return m_impl->buffer(bytes, readback); }
// 申请仅供设备侧计算使用的缓冲。
std::shared_ptr<VulkanCompute::Buffer> VulkanCompute::deviceBuffer(std::size_t bytes) { return m_impl->buffer(bytes, false, true); }
// 注册着色器及资源布局，返回后续调度使用的内核编号。
int VulkanCompute::kernel(const std::uint32_t* spirv, std::size_t bytes, std::uint32_t bindings, std::uint32_t pushBytes, const char* name)
{
    return m_impl->kernel(spirv, bytes, bindings, pushBytes, name);
}
// 将共享缓冲对象绑定至指定内核的资源槽。
void VulkanCompute::bind(int kernel, std::uint32_t binding, const std::shared_ptr<Buffer>& target) { m_impl->bind(kernel, binding, target); }
// 将组数和推送数据交给计算后端执行。
void VulkanCompute::dispatch(int kernel, std::uint32_t groups, const void* push, std::size_t pushBytes)
{
    m_impl->dispatch(kernel, groups, push, pushBytes);
}

}  // namespace stream_engine::gpu

#else

namespace stream_engine::gpu {
class VulkanCompute::Implementation {};
// 未编译 Vulkan 时在创建计算器前报告错误。
VulkanCompute::VulkanCompute(const ComputeOptions&) { throw std::runtime_error("STREAM was built without Vulkan"); }
VulkanCompute::~VulkanCompute() = default;
// 未编译 Vulkan 时不存在设备名称，调用即报错。
const std::string& VulkanCompute::deviceName() const { throw std::logic_error("Vulkan is unavailable"); }
// 无设备时以零表示不可用的存储范围。
std::size_t VulkanCompute::maxStorageRange() const { return 0; }
// 无设备时以零表示无可调度工作组。
std::size_t VulkanCompute::maxGroups() const { return 0; }
// 无 Vulkan 构建拒绝申请计算缓冲。
std::shared_ptr<VulkanCompute::Buffer> VulkanCompute::buffer(std::size_t, bool) { throw std::logic_error("Vulkan is unavailable"); }
// 无 Vulkan 构建拒绝注册 SPIR-V 内核。
int VulkanCompute::kernel(const std::uint32_t*, std::size_t, std::uint32_t, std::uint32_t, const char*)
{
    throw std::logic_error("Vulkan is unavailable");
}
// 无 Vulkan 构建拒绝更新资源绑定。
void VulkanCompute::bind(int, std::uint32_t, const std::shared_ptr<Buffer>&) { throw std::logic_error("Vulkan is unavailable"); }
// 无 Vulkan 构建拒绝提交计算工作组。
void VulkanCompute::dispatch(int, std::uint32_t, const void*, std::size_t) { throw std::logic_error("Vulkan is unavailable"); }
}  // namespace stream_engine::gpu

#endif
