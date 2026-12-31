// ==========================================================================
// 文件：pixel_vulkan.cpp
// 功能：像元引擎 GPU 执行器的实现（声明与语义见 pixel_vulkan.h）。运行时动态加载 Vulkan（没有 Vulkan 的机器照常运行 CPU）；
//   选独显优先、其次集显（不选 CPU 设备）；查找表一次上传，记录按批上传 → dispatch → 读回。
//   缓冲用 host-visible + coherent 映射内存（v1：简单、无需暂存拷贝；表格小、记录与结果各读写一次）。
// ==========================================================================
#include "pixel_vulkan.h"

#include <stdexcept>

#if STREAM_PIXEL_VULKAN
#include "../io/engine_environment.h"

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <future>
#include <memory>
#include <string>
#include <thread>
#include <cstdio>
#include <cstddef>
#include <cstring>
#include <limits>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace stream {
namespace {

constexpr std::uint32_t groupSize = 64;
constexpr std::size_t targetBatchSize = 1u << 20;
constexpr std::uint32_t kBindings = 17;
// 四个管线：同一份 pixel_imaging.comp 以 PX_KERNEL = 0（均质）、1（垄行 / 树冠）、2（城市）、3（统计锥）编译（整核驱动编译失败）。
constexpr std::uint32_t spirvHomogeneous[] =
#include "pixel_imaging_0_spv.inc"
;
constexpr std::uint32_t spirvStructured[] =
#include "pixel_imaging_1_spv.inc"
;
constexpr std::uint32_t spirvUrban[] =
#include "pixel_imaging_2_spv.inc"
;
constexpr std::uint32_t spirvCones[] =
#include "pixel_imaging_3_spv.inc"
;
constexpr int kKernels = 4;

// 将 Vulkan 错误码和像元计算阶段一起报告。
void check(VkResult result, const char* action)
{
    if (result != VK_SUCCESS)
        throw std::runtime_error(std::string("STREAM pixel Vulkan: ") + action + " failed (VkResult " + std::to_string(result) + ')');
}

#define STREAM_VK_INSTANCE(X) \
    X(vkDestroyInstance) X(vkEnumeratePhysicalDevices) X(vkGetPhysicalDeviceProperties) \
    X(vkGetPhysicalDeviceQueueFamilyProperties) X(vkGetPhysicalDeviceMemoryProperties) X(vkCreateDevice) X(vkGetDeviceProcAddr)
#define STREAM_VK_DEVICE(X) \
    X(vkDestroyDevice) X(vkGetDeviceQueue) X(vkDeviceWaitIdle) X(vkCreateBuffer) X(vkDestroyBuffer) \
    X(vkGetBufferMemoryRequirements) X(vkAllocateMemory) X(vkFreeMemory) X(vkBindBufferMemory) X(vkMapMemory) X(vkUnmapMemory) \
    X(vkCreateShaderModule) X(vkDestroyShaderModule) X(vkCreateDescriptorSetLayout) X(vkDestroyDescriptorSetLayout) \
    X(vkCreatePipelineLayout) X(vkDestroyPipelineLayout) X(vkCreateComputePipelines) X(vkDestroyPipeline) \
    X(vkCreateDescriptorPool) X(vkDestroyDescriptorPool) X(vkAllocateDescriptorSets) X(vkUpdateDescriptorSets) \
    X(vkCreateCommandPool) X(vkDestroyCommandPool) X(vkAllocateCommandBuffers) X(vkResetCommandBuffer) \
    X(vkBeginCommandBuffer) X(vkEndCommandBuffer) X(vkCmdPipelineBarrier) X(vkCmdBindPipeline) X(vkCmdBindDescriptorSets) \
    X(vkCmdPushConstants) X(vkCmdDispatch) X(vkCreateFence) X(vkDestroyFence) X(vkQueueSubmit) X(vkWaitForFences) X(vkResetFences)

class VulkanApi {
public:
    // 按当前平台的动态库接口卸载 Vulkan 加载器。
    ~VulkanApi()
    {
#ifdef _WIN32
        if (loader) FreeLibrary(loader);
#else
        if (loader) dlclose(loader);
#endif
    }
    // 加载系统 Vulkan 动态库并解析全局入口。
    void openLoader()
    {
#ifdef _WIN32
        loader = LoadLibraryExW(L"vulkan-1.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (loader) vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(GetProcAddress(loader, "vkGetInstanceProcAddr"));
#else
        loader = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
        if (loader) vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(loader, "vkGetInstanceProcAddr"));
#endif
        if (!vkGetInstanceProcAddr) throw std::runtime_error("STREAM Vulkan loader is unavailable");
        load(vkCreateInstance, vkGetInstanceProcAddr(nullptr, "vkCreateInstance"), "vkCreateInstance");
    }
    // 从实例解析物理设备和逻辑设备创建入口。
    void bindInstance(VkInstance instance)
    {
#define LOAD_INSTANCE(name) load(name, vkGetInstanceProcAddr(instance, #name), #name);
        STREAM_VK_INSTANCE(LOAD_INSTANCE)
#undef LOAD_INSTANCE
    }
    // 从逻辑设备解析命令、缓冲和同步入口。
    void bindDevice(VkDevice device)
    {
#define LOAD_DEVICE(name) load(name, vkGetDeviceProcAddr(device, #name), #name);
        STREAM_VK_DEVICE(LOAD_DEVICE)
#undef LOAD_DEVICE
    }
#define DECLARE(name) PFN_##name name = nullptr;
    DECLARE(vkCreateInstance)
    STREAM_VK_INSTANCE(DECLARE)
    STREAM_VK_DEVICE(DECLARE)
#undef DECLARE
private:
    // 验证动态符号可用后绑定到具名函数指针。
    template <class Function>
    static void load(Function& pointer, PFN_vkVoidFunction entry, const char* name)
    {
        if (!entry) throw std::runtime_error(std::string("STREAM Vulkan loader lacks ") + name);
        pointer = reinterpret_cast<Function>(entry);
    }
    PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = nullptr;
#ifdef _WIN32
    HMODULE loader = nullptr;
#else
    void* loader = nullptr;
#endif
};
#undef STREAM_VK_INSTANCE
#undef STREAM_VK_DEVICE

// 映射存储缓冲（host-visible + coherent）。
struct MappedStorage {
    // 保存设备与接口依赖，缓冲内存由后续申请步骤创建。
    explicit MappedStorage(const VulkanApi& api) : api(api) {}
    const VulkanApi& api;
    VkDevice device = VK_NULL_HANDLE;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* address = nullptr;
    VkDeviceSize size = 0;
    // 先解除主机映射，再销毁缓冲并释放关联设备内存。
    ~MappedStorage()
    {
        if (address) api.vkUnmapMemory(device, memory);
        if (buffer) api.vkDestroyBuffer(device, buffer, nullptr);
        if (memory) api.vkFreeMemory(device, memory, nullptr);
    }
    // readback = true：GPU 写、CPU 读的结果缓冲，优先 HOST_CACHED（BAR / 写合并内存上 CPU 读极慢，实测 18 万像元读回 62 ms）。
    void allocate(VkDevice logical, VkPhysicalDevice physical, VkDeviceSize bytes, bool readback = false)
    {
        device = logical;
        size = std::max<VkDeviceSize>(bytes, 16);
        const VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
        check(api.vkCreateBuffer(device, &bufferInfo, nullptr, &buffer), "create storage buffer");
        VkMemoryRequirements requirements{};
        api.vkGetBufferMemoryRequirements(device, buffer, &requirements);
        VkPhysicalDeviceMemoryProperties types{};
        api.vkGetPhysicalDeviceMemoryProperties(physical, &types);
        constexpr VkMemoryPropertyFlags access = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const auto find = [&](VkMemoryPropertyFlags wanted) {
            std::uint32_t type = 0;
            while (type < types.memoryTypeCount &&
                   ((requirements.memoryTypeBits & (1U << type)) == 0 || (types.memoryTypes[type].propertyFlags & wanted) != wanted))
                ++type;
            return type;
        };
        std::uint32_t type = readback ? find(access | VK_MEMORY_PROPERTY_HOST_CACHED_BIT) : types.memoryTypeCount;
        if (type == types.memoryTypeCount) type = find(access);
        if (type == types.memoryTypeCount) throw std::runtime_error("STREAM pixel Vulkan: no host-coherent storage memory");
        const VkMemoryAllocateInfo info{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, requirements.size, type};
        check(api.vkAllocateMemory(device, &info, nullptr, &memory), "allocate mapped memory");
        check(api.vkBindBufferMemory(device, buffer, memory, 0), "bind storage buffer");
        check(api.vkMapMemory(device, memory, 0, VK_WHOLE_SIZE, 0, &address), "map storage buffer");
    }
};

}  // namespace

class PixelVulkan::Implementation : private VulkanApi {
public:
    // 正常释放设备资源；编译超时时避免销毁驱动线程仍使用的对象。
    ~Implementation()
    {
        if (abandoned) return;  // 有管线编译超时：驱动线程可能还在用设备，Vulkan 对象留给进程退出时回收
        if (device && vkDeviceWaitIdle) vkDeviceWaitIdle(device);
        for (auto& buffer : buffers) buffer.reset();
        if (fence) vkDestroyFence(device, fence, nullptr);
        if (commands) vkDestroyCommandPool(device, commands, nullptr);
        if (pool) vkDestroyDescriptorPool(device, pool, nullptr);
        for (auto pipeline : pipelines) if (pipeline) vkDestroyPipeline(device, pipeline, nullptr);
        if (layout) vkDestroyPipelineLayout(device, layout, nullptr);
        if (descriptors) vkDestroyDescriptorSetLayout(device, descriptors, nullptr);
        for (auto shader : shaders) if (shader) vkDestroyShaderModule(device, shader, nullptr);
        if (device && vkDestroyDevice) vkDestroyDevice(device, nullptr);
        if (instance && vkDestroyInstance) vkDestroyInstance(instance, nullptr);
    }

    // 加载 Vulkan、建立实例并准备像元计算设备。
    void initialize()
    {
        openLoader();
        const VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "STREAM", 0, nullptr, 0, VK_API_VERSION_1_1};
        const VkInstanceCreateInfo instanceInfo{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &app, 0, nullptr, 0, nullptr};
        check(vkCreateInstance(&instanceInfo, nullptr, &instance), "create Vulkan instance");
        bindInstance(instance);
        selectDevice();
        const float priority = 1.0f;
        const VkDeviceQueueCreateInfo queueInfo{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, family, 1, &priority};
        const VkDeviceCreateInfo deviceInfo{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, nullptr, 0, 1, &queueInfo};
        check(vkCreateDevice(gpu, &deviceInfo, nullptr, &device), "create GPU device");
        bindDevice(device);
        vkGetDeviceQueue(device, family, 0, &queue);
        std::array<VkDescriptorSetLayoutBinding, kBindings> bindings{};
        for (std::uint32_t index = 0; index < kBindings; ++index)
            bindings[index] = {index, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        const VkDescriptorSetLayoutCreateInfo descriptorInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0,
            kBindings, bindings.data()};
        check(vkCreateDescriptorSetLayout(device, &descriptorInfo, nullptr, &descriptors), "create descriptor layout");
        const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Dispatch)};
        const VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &descriptors, 1, &push};
        check(vkCreatePipelineLayout(device, &layoutInfo, nullptr, &layout), "create pipeline layout");
        createKernel(0);  // 均质管线总要；垄行 / 树冠与城市管线在 setTables 里按场景需要再建（首次驱动编译可达数十秒）
        createRest();
    }

    // 建第 k 个管线（0 均质、1 垄行 / 树冠、2 城市、3 统计锥）；已建过（成功或失败）则跳过。
    // 驱动编译在工作线程里做，限时 STREAM_ENGINE_PIXEL_GPU_COMPILE_TIMEOUT 秒（缺省 180）：实测有过驱动编译 17 分钟不返回、
    // 占 44 GB 内存的情况（健壮优先：超时就放弃这个管线，对应像元在 CPU 上算）。超时后编译线程可能还在驱动里，
    // 所以 Vulkan 对象从此不再销毁（abandoned，进程退出时由系统回收），线程只持有句柄与函数指针的拷贝。
    // 管线 0 失败时抛出（整个 GPU 成像不可用）；其余管线失败只记下原因（kernelProblem）。
    void createKernel(int k)
    {
        if (kernelState[k].load() != 0) return;
        const std::uint32_t* codes[kKernels] = {spirvHomogeneous, spirvStructured, spirvUrban, spirvCones};
        const std::size_t sizes[kKernels] = {sizeof(spirvHomogeneous), sizeof(spirvStructured), sizeof(spirvUrban), sizeof(spirvCones)};
        static const char* names[kKernels] = {"homogeneous", "structured", "urban", "cones"};
        struct Job {
            std::promise<VkResult> done;
            VkShaderModule shader = VK_NULL_HANDLE;
            VkPipeline pipeline = VK_NULL_HANDLE;
        };
        auto job = std::make_shared<Job>();
        std::future<VkResult> finished = job->done.get_future();
        const auto createModule = vkCreateShaderModule;
        const auto createPipelines = vkCreateComputePipelines;
        const VkDevice logical = device;
        const VkPipelineLayout pipelineLayout = layout;
        const std::uint32_t* code = codes[k];
        const std::size_t bytes = sizes[k];
        const auto compileStart = std::chrono::steady_clock::now();
        std::thread([job, createModule, createPipelines, logical, pipelineLayout, code, bytes] {
            const VkShaderModuleCreateInfo shaderInfo{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, bytes, code};
            VkResult result = createModule(logical, &shaderInfo, nullptr, &job->shader);
            if (result == VK_SUCCESS) {
                const VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                    VK_SHADER_STAGE_COMPUTE_BIT, job->shader, "main", nullptr};
                const VkComputePipelineCreateInfo pipelineInfo{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0, stage,
                    pipelineLayout, VK_NULL_HANDLE, -1};
                result = createPipelines(logical, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &job->pipeline);
            }
            job->done.set_value(result);
        }).detach();
        double timeout = 180.0;
        if (const auto text = stream_engine::environment("STREAM_ENGINE_PIXEL_GPU_COMPILE_TIMEOUT")) {
            const double value = std::atof(text);
            if (value > 0.0) timeout = value;
        }
        std::string problem;
        if (finished.wait_for(std::chrono::duration<double>(timeout)) != std::future_status::ready) {
            abandoned = true;
            problem = std::string("STREAM pixel Vulkan: ") + names[k] + " pipeline compile exceeded " + std::to_string(static_cast<int>(timeout)) +
                      " s (driver still compiling; set STREAM_ENGINE_PIXEL_GPU_COMPILE_TIMEOUT to wait longer)";
        } else {
            const VkResult created = finished.get();
            if (created == VK_SUCCESS) {
                shaders[k] = job->shader;
                pipelines[k] = job->pipeline;
            } else {
                if (job->shader) vkDestroyShaderModule(device, job->shader, nullptr);
                problem = std::string("STREAM pixel Vulkan: create ") + names[k] + " pipeline failed (VkResult " + std::to_string(created) + ")";
            }
        }
        // 故障注入：STREAM_ENGINE_PIXEL_GPU_KERNEL_FAIL=<k> 让第 k 个管线按“编译失败”处理（回归与验收用）。
        if (const char* injected = stream_engine::environment("STREAM_ENGINE_PIXEL_GPU_KERNEL_FAIL"))
            if (problem.empty() && std::atoi(injected) == k) problem = std::string("STREAM_ENGINE_PIXEL_GPU_KERNEL_FAIL test failure (") + names[k] + ")";
        if (stream_engine::environment("STREAM_ENGINE_PIXEL_GPU_PROFILE"))
            std::fprintf(stderr, "pixel GPU pipeline %s: %.2f s%s\n", names[k],
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - compileStart).count(),
                         problem.empty() ? "" : (" — " + problem).c_str());
        kernelState[k].store(problem.empty() ? 1 : 2);
        kernelProblem[k] = problem;
        if (!problem.empty() && k == 0) throw std::runtime_error(problem);
    }

    // 检查内核索引和异步管线的就绪标志。
    bool kernelAvailable(int k) const { return k >= 0 && k < kKernels && kernelState[k].load() == 1; }
    // 读取已校验索引对应的管线失败原因。
    const std::string& kernelFailure(int k) const { return kernelProblem[k]; }
    // 创建描述符池、命令与同步资源，供后续批次复用。
    void createRest()
    {
        const VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kBindings};
        const VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &poolSize};
        check(vkCreateDescriptorPool(device, &poolInfo, nullptr, &pool), "create descriptor pool");
        const VkDescriptorSetAllocateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, pool, 1, &descriptors};
        check(vkAllocateDescriptorSets(device, &setInfo, &set), "allocate descriptor set");
        const VkCommandPoolCreateInfo commandInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
            VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, family};
        check(vkCreateCommandPool(device, &commandInfo, nullptr, &commands), "create command pool");
        const VkCommandBufferAllocateInfo commandBufferInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, commands,
            VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        check(vkAllocateCommandBuffers(device, &commandBufferInfo, &command), "allocate command buffer");
        const VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        check(vkCreateFence(device, &fenceInfo, nullptr, &fence), "create fence");
    }

    // 根据场景路径按需创建管线并上传查找表。
    void setTables(const PixelGpuTables& tables)
    {
        // 场景用到的像元路径才建对应管线（tables.kernelMask：bit1 垄行 / 树冠、bit2 城市）。
        for (int k = 1; k < kKernels; ++k)
            if (tables.kernelMask & (1u << k)) createKernel(k);
        opticalBands = tables.opticalBands;
        thermalBands = static_cast<std::uint32_t>(tables.thermalWavelengths.size());
        upload(1, tables.classes.data(), tables.classes.size() * sizeof(PixelGpuClass));
        upload(2, tables.hapke.data(), tables.hapke.size() * sizeof(float));
        upload(3, tables.leafReflectance.data(), tables.leafReflectance.size() * sizeof(float));
        upload(4, tables.leafTransmittance.data(), tables.leafTransmittance.size() * sizeof(float));
        upload(5, tables.soilBands.data(), tables.soilBands.size() * sizeof(float));
        upload(6, tables.thermalWavelengths.data(), tables.thermalWavelengths.size() * sizeof(float));
        std::vector<PixelGpuStructure> structures = tables.structures;
        if (structures.empty()) structures.resize(256);
        upload(11, structures.data(), structures.size() * sizeof(PixelGpuStructure));
        upload(12, tables.rowTables.data(), tables.rowTables.size() * sizeof(float));
        upload(14, tables.urbanClasses.data(), tables.urbanClasses.size() * sizeof(float));
        upload(15, tables.urbanExchanges.data(), tables.urbanExchanges.size() * sizeof(float));
        upload(16, tables.coneData.data(), tables.coneData.size() * sizeof(float));
        const std::size_t bands = std::max<std::size_t>({1, opticalBands, thermalBands});
        maxBatch = std::min({targetBatchSize, gridLimit, rangeLimit / sizeof(PixelGpuRecord), rangeLimit / (sizeof(float) * bands)});
        if (!maxBatch) throw std::runtime_error("STREAM pixel Vulkan: storage limits leave no room for a batch");
        tablesReady = true;
    }

    // 检查城市记录与像元数量是否对应，分批执行成像并归集输出。
    void render(const std::vector<PixelGpuRecord>& records, const std::vector<PixelGpuUrbanRecord>& urban, PixelGpuOutput& output)
    {
        if (!urban.empty() && urban.size() != records.size())
            throw std::logic_error("STREAM pixel Vulkan: urban records must match the pixel records");
        ++renderCalls;
        if (const char* failAt = stream_engine::environment("STREAM_ENGINE_PIXEL_GPU_FAIL");
            failAt && *failAt && std::strtoul(failAt, nullptr, 10) == renderCalls)
            throw std::runtime_error("STREAM_ENGINE_PIXEL_GPU_FAIL test failure");
        if (!tablesReady) throw std::logic_error("STREAM pixel Vulkan: tables were not uploaded");
        const std::size_t total = records.size();
        output.optical.assign(std::size_t(opticalBands) * total, std::numeric_limits<float>::quiet_NaN());
        output.brightness.assign(std::size_t(thermalBands) * total, std::numeric_limits<float>::quiet_NaN());
        output.surface.assign(std::size_t(thermalBands) * total, std::numeric_limits<float>::quiet_NaN());
        output.status.assign(total, 0u);
        if (!total) return;
        const std::size_t capacity = std::min(maxBatch, total);
        ensureBatch(capacity);
        for (std::size_t offset = 0; offset < total;) {
            const std::size_t count = std::min(capacity, total - offset);
            const auto t0 = std::chrono::steady_clock::now();
            std::memcpy(buffers[0]->address, records.data() + offset, count * sizeof(PixelGpuRecord));
            if (!urban.empty()) std::memcpy(buffers[13]->address, urban.data() + offset, count * sizeof(PixelGpuUrbanRecord));
            const auto t1 = std::chrono::steady_clock::now();
            dispatch({static_cast<std::uint32_t>(count), opticalBands, thermalBands, 0u});
            const auto t2 = std::chrono::steady_clock::now();
            const auto read = [&](int binding, std::uint32_t bands, std::vector<float>& target) {
                const auto* source = static_cast<const float*>(buffers[binding]->address);
                for (std::uint32_t band = 0; band < bands; ++band)
                    std::memcpy(target.data() + std::size_t(band) * total + offset, source + std::size_t(band) * count, count * sizeof(float));
            };
            read(7, opticalBands, output.optical);
            read(8, thermalBands, output.brightness);
            read(9, thermalBands, output.surface);
            std::memcpy(output.status.data() + offset, buffers[10]->address, count * sizeof(std::uint32_t));
            if (stream_engine::environment("STREAM_ENGINE_PIXEL_GPU_PROFILE")) {
                const auto t3 = std::chrono::steady_clock::now();
                const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
                std::fprintf(stderr, "pixel GPU batch %zu: upload %.2f ms, dispatch %.2f ms, readback %.2f ms\n", count, ms(t0, t1), ms(t1, t2), ms(t2, t3));
            }
            offset += count;
        }
    }

    std::string name;

private:
    struct Dispatch { std::uint32_t count, opticalBands, thermalBands, reserved; };
    static_assert(sizeof(Dispatch) == 16);

    // 从可枚举的物理设备中选择满足成像要求的计算队列。
    void selectDevice()
    {
        std::uint32_t count = 0;
        check(vkEnumeratePhysicalDevices(instance, &count, nullptr), "count Vulkan physical devices");
        std::vector<VkPhysicalDevice> devices(count);
        if (count > 0) check(vkEnumeratePhysicalDevices(instance, &count, devices.data()), "read Vulkan physical devices");
        int bestRank = 0;
        for (const auto candidate : devices) {
            VkPhysicalDeviceProperties properties{};
            vkGetPhysicalDeviceProperties(candidate, &properties);
            const int rank = properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 2 :
                properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 1 : 0;
            if (rank <= bestRank || properties.apiVersion < VK_API_VERSION_1_1) continue;
            std::uint32_t queueCount = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(candidate, &queueCount, nullptr);
            std::vector<VkQueueFamilyProperties> queues(queueCount);
            vkGetPhysicalDeviceQueueFamilyProperties(candidate, &queueCount, queues.data());
            for (std::uint32_t index = 0; index < queueCount; ++index) {
                if (!queues[index].queueCount || !(queues[index].queueFlags & VK_QUEUE_COMPUTE_BIT)) continue;
                const auto& limits = properties.limits;
                if (limits.maxComputeWorkGroupSize[0] < groupSize || limits.maxComputeWorkGroupInvocations < groupSize) continue;
                gpu = candidate;
                bestRank = rank;
                family = index;
                gridLimit = static_cast<std::size_t>(limits.maxComputeWorkGroupCount[0]) * groupSize;
                rangeLimit = limits.maxStorageBufferRange;
                name = properties.deviceName;
                break;
            }
        }
        if (!gpu) throw std::runtime_error("STREAM pixel Vulkan requires a discrete or integrated Vulkan 1.1 GPU");
    }

    // 在存储范围限制内上传查找表并更新对应绑定。
    void upload(int binding, const void* data, std::size_t bytes)
    {
        if (bytes > rangeLimit) throw std::runtime_error("STREAM pixel Vulkan: a lookup table exceeds maxStorageBufferRange");
        auto storage = std::make_unique<MappedStorage>(static_cast<const VulkanApi&>(*this));
        storage->allocate(device, gpu, bytes);
        if (bytes) std::memcpy(storage->address, data, bytes);
        bind(binding, *storage);
        buffers[binding] = std::move(storage);
    }

    // 已有容量不足时扩充批次输入和输出缓冲。
    void ensureBatch(std::size_t count)
    {
        if (buffers[0] && batchCapacity >= count) return;
        const auto make = [&](int binding, std::size_t bytes) {
            auto storage = std::make_unique<MappedStorage>(static_cast<const VulkanApi&>(*this));
            storage->allocate(device, gpu, bytes, binding >= 7);
            bind(binding, *storage);
            buffers[binding] = std::move(storage);
        };
        make(0, count * sizeof(PixelGpuRecord));
        make(7, count * sizeof(float) * std::max<std::uint32_t>(1, opticalBands));
        make(8, count * sizeof(float) * std::max<std::uint32_t>(1, thermalBands));
        make(9, count * sizeof(float) * std::max<std::uint32_t>(1, thermalBands));
        make(10, count * sizeof(std::uint32_t));
        make(13, count * sizeof(PixelGpuUrbanRecord));
        batchCapacity = count;
    }

    // 将已分配的存储范围写入指定描述符绑定点。
    void bind(int binding, const MappedStorage& storage)
    {
        const VkDescriptorBufferInfo range{storage.buffer, 0, storage.size};
        const VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, static_cast<std::uint32_t>(binding), 0, 1,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &range, nullptr};
        vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
    }

    // 录制并提交本批次的计算命令，等待结果可供读取。
    void dispatch(const Dispatch& params)
    {
        check(vkResetCommandBuffer(command, 0), "reset command buffer");
        const VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        check(vkBeginCommandBuffer(command, &beginInfo), "begin command buffer");
        const VkMemoryBarrier uploadBarrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &uploadBarrier, 0, nullptr, 0, nullptr);
        vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
        vkCmdPushConstants(command, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(params), &params);
        // 三个管线各写自己像元的下标（互不重叠），之间不需要屏障。
        for (int k = 0; k < kKernels; ++k) {
            if (!kernelAvailable(k)) continue;
            const VkPipeline pipeline = pipelines[k];
            vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            vkCmdDispatch(command, (params.count + groupSize - 1) / groupSize, 1, 1);
        }
        const VkMemoryBarrier downloadBarrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &downloadBarrier, 0, nullptr, 0, nullptr);
        check(vkEndCommandBuffer(command), "end command buffer");
        const VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &command, 0, nullptr};
        check(vkQueueSubmit(queue, 1, &submit, fence), "dispatch pixel imaging");
        check(vkWaitForFences(device, 1, &fence, VK_TRUE, std::numeric_limits<std::uint64_t>::max()), "wait for pixel imaging");
        check(vkResetFences(device, 1, &fence), "reset fence");
    }

    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice gpu = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    std::uint32_t family = 0;
    std::size_t gridLimit = 0, rangeLimit = 0, maxBatch = 0, batchCapacity = 0;
    std::uint32_t opticalBands = 0, thermalBands = 0;
    unsigned long renderCalls = 0;
    bool tablesReady = false;
    std::array<VkShaderModule, kKernels> shaders{};
    VkDescriptorSetLayout descriptors = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    std::array<VkPipeline, kKernels> pipelines{};
    std::array<std::atomic<int>, kKernels> kernelState{};  // 0 未建，1 可用，2 失败或超时
    std::array<std::string, kKernels> kernelProblem;
    bool abandoned = false;
    VkCommandPool commands = VK_NULL_HANDLE;
    VkCommandBuffer command = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    std::array<std::unique_ptr<MappedStorage>, kBindings> buffers;
};

// 创建并初始化持有 Vulkan 资源的内部实现。
PixelVulkan::PixelVulkan() : m_impl(std::make_unique<Implementation>()) { m_impl->initialize(); }
PixelVulkan::~PixelVulkan() = default;
// 读取所选像元计算设备的名称。
const std::string& PixelVulkan::deviceName() const { return m_impl->name; }
// 把场景查找表交给后端进行管线选择和上传。
void PixelVulkan::setTables(const PixelGpuTables& tables) { m_impl->setTables(tables); }
// 向调用者报告指定成像路径当前是否可用。
bool PixelVulkan::kernelAvailable(int kernel) const { return m_impl->kernelAvailable(kernel); }
// 返回该内核无法运行时保存的驱动或编译诊断。
const std::string& PixelVulkan::kernelFailure(int kernel) const { return m_impl->kernelFailure(kernel); }
// 将像元记录与可选城市记录送入后端，结果写入调用方容器。
void PixelVulkan::render(const std::vector<PixelGpuRecord>& records, const std::vector<PixelGpuUrbanRecord>& urban, PixelGpuOutput& output)
{
    m_impl->render(records, urban, output);
}

}  // namespace stream

#else
namespace stream {
class PixelVulkan::Implementation {};
// 未编译加速支持时立即报告不可用，不创建空设备。
PixelVulkan::PixelVulkan() { throw std::runtime_error("STREAM was built without the Vulkan accelerator"); }
PixelVulkan::~PixelVulkan() = default;
// 无 Vulkan 构建没有可供查询的设备名，调用即报错。
const std::string& PixelVulkan::deviceName() const { throw std::logic_error("STREAM Vulkan is unavailable"); }
// 无 Vulkan 构建拒绝上传场景查找表。
void PixelVulkan::setTables(const PixelGpuTables&) { throw std::logic_error("STREAM Vulkan is unavailable"); }
// 无 Vulkan 构建始终报告内核不可用。
bool PixelVulkan::kernelAvailable(int) const { return false; }
// 未创建管线时没有编译诊断可读，调用即报错。
const std::string& PixelVulkan::kernelFailure(int) const { throw std::logic_error("STREAM Vulkan is unavailable"); }
// 未编译 Vulkan 支持时禁止执行设备成像。
void PixelVulkan::render(const std::vector<PixelGpuRecord>&, const std::vector<PixelGpuUrbanRecord>&, PixelGpuOutput&)
{
    throw std::logic_error("STREAM Vulkan is unavailable");
}
}  // namespace stream
#endif
