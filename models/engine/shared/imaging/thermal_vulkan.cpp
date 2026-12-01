#include "thermal_vulkan.h"

#include <stdexcept>

#if STREAM_PIXEL_VULKAN
#include "physics/brightness.h"

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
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
constexpr std::size_t targetBatchSize = 262144;
constexpr std::uint32_t spirv[] =
#include "thermal_observation_spv.inc"
;
static_assert(sizeof(ThermalVulkanSample) == 48 && offsetof(ThermalVulkanSample, observation) == 32);
using ThermalResult = std::array<float, 2>;

void check(VkResult result, const char* action)
{
    if (result != VK_SUCCESS)
        throw std::runtime_error(std::string("STREAM Vulkan: ") + action +
            " failed (VkResult " + std::to_string(result) + ')');
}

// Load the Vulkan runtime only when the GPU observation stage is requested.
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
    ~VulkanApi()
    {
#ifdef _WIN32
        if (loader) FreeLibrary(loader);
#else
        if (loader) dlclose(loader);
#endif
    }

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

    void bindInstance(VkInstance instance)
    {
#define LOAD_INSTANCE(name) load(name, vkGetInstanceProcAddr(instance, #name), #name);
        STREAM_VK_INSTANCE(LOAD_INSTANCE)
#undef LOAD_INSTANCE
    }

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
    template<class Function>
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

struct MappedStorage {
    explicit MappedStorage(const VulkanApi& api) : api(api) {}

    const VulkanApi& api;
    VkDevice device = VK_NULL_HANDLE;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* address = nullptr;
    VkDeviceSize size = 0;

    ~MappedStorage()
    {
        if (address) api.vkUnmapMemory(device, memory);
        if (buffer) api.vkDestroyBuffer(device, buffer, nullptr);
        if (memory) api.vkFreeMemory(device, memory, nullptr);
    }

    void allocate(VkDevice logical, VkPhysicalDevice physical, VkDeviceSize bytes)
    {
        device = logical;
        size = bytes;
        const VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
        check(api.vkCreateBuffer(device, &bufferInfo, nullptr, &buffer), "create storage buffer");
        VkMemoryRequirements requirements{};
        api.vkGetBufferMemoryRequirements(device, buffer, &requirements);
        VkPhysicalDeviceMemoryProperties types{};
        api.vkGetPhysicalDeviceMemoryProperties(physical, &types);
        constexpr VkMemoryPropertyFlags access = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        std::uint32_t type = 0;
        while (type < types.memoryTypeCount &&
            ((requirements.memoryTypeBits & (1U << type)) == 0 || (types.memoryTypes[type].propertyFlags & access) != access))
            ++type;
        if (type == types.memoryTypeCount) throw std::runtime_error("STREAM Vulkan GPU has no host-coherent storage buffer memory");
        const VkMemoryAllocateInfo info{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, requirements.size, type};
        check(api.vkAllocateMemory(device, &info, nullptr, &memory), "allocate mapped memory");
        check(api.vkBindBufferMemory(device, buffer, memory, 0), "bind storage buffer");
        check(api.vkMapMemory(device, memory, 0, VK_WHOLE_SIZE, 0, &address), "map storage buffer");
    }
};

} // namespace

class ThermalVulkan::Implementation : private VulkanApi {
public:
    ~Implementation()
    {
        if (device && vkDeviceWaitIdle) vkDeviceWaitIdle(device);
        if (fence) vkDestroyFence(device, fence, nullptr);
        if (commands) vkDestroyCommandPool(device, commands, nullptr);
        if (pool) vkDestroyDescriptorPool(device, pool, nullptr);
        if (pipeline) vkDestroyPipeline(device, pipeline, nullptr);
        if (layout) vkDestroyPipelineLayout(device, layout, nullptr);
        if (descriptors) vkDestroyDescriptorSetLayout(device, descriptors, nullptr);
        if (shader) vkDestroyShaderModule(device, shader, nullptr);
        output.reset();
        input.reset();
        if (device && vkDestroyDevice) vkDestroyDevice(device, nullptr);
        if (instance && vkDestroyInstance) vkDestroyInstance(instance, nullptr);
    }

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

        const VkShaderModuleCreateInfo shaderInfo{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, sizeof(spirv), spirv};
        check(vkCreateShaderModule(device, &shaderInfo, nullptr, &shader), "load thermal observation shader");
        const VkDescriptorSetLayoutBinding bindings[]{
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
        const VkDescriptorSetLayoutCreateInfo descriptorInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2, bindings};
        check(vkCreateDescriptorSetLayout(device, &descriptorInfo, nullptr, &descriptors), "create compute descriptor layout");
        const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Dispatch)};
        const VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &descriptors, 1, &push};
        check(vkCreatePipelineLayout(device, &layoutInfo, nullptr, &layout), "create compute pipeline layout");
        const VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
            VK_SHADER_STAGE_COMPUTE_BIT, shader, "main", nullptr};
        const VkComputePipelineCreateInfo pipelineInfo{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0, stage,
            layout, VK_NULL_HANDLE, -1};
        check(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &pipeline), "create compute pipeline");
        const VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
        const VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &poolSize};
        check(vkCreateDescriptorPool(device, &poolInfo, nullptr, &pool), "create compute descriptor pool");
        const VkDescriptorSetAllocateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, pool, 1, &descriptors};
        check(vkAllocateDescriptorSets(device, &setInfo, &set), "allocate compute descriptor set");
        const VkCommandPoolCreateInfo commandInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, family};
        check(vkCreateCommandPool(device, &commandInfo, nullptr, &commands), "create compute command pool");
        const VkCommandBufferAllocateInfo commandBufferInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, commands,
            VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        check(vkAllocateCommandBuffers(device, &commandBufferInfo, &command), "allocate compute command buffer");
        const VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        check(vkCreateFence(device, &fenceInfo, nullptr, &fence), "create compute fence");
    }

    void render(const std::vector<ThermalVulkanSample>& samples, const std::vector<double>& wavelengths,
                std::size_t outputOffset, std::size_t rowStride, std::size_t width,
                std::vector<std::vector<float>>& brightness, std::vector<std::vector<float>>& surface)
    {
        if (samples.empty() || wavelengths.empty()) return;
        if (brightness.size() != wavelengths.size() || surface.size() != wavelengths.size())
            throw std::invalid_argument("STREAM Vulkan output has an incorrect band count");
        if (!width || width > rowStride || samples.size() % width)
            throw std::invalid_argument("STREAM Vulkan output has an invalid tile shape");
        const std::size_t rows = samples.size() / width;
        for (std::size_t band = 0; band < wavelengths.size(); ++band)
            if (const auto count = brightness[band].size(); surface[band].size() != count ||
                outputOffset > count || width > count - outputOffset || rows - 1 > (count - outputOffset - width) / rowStride)
                throw std::invalid_argument("STREAM Vulkan output has an incorrect pixel count");

        const auto capacity = std::min(maxBatch, samples.size());
        allocateStorage(capacity);
        for (std::size_t offset = 0; offset < samples.size();) {
            const auto count = std::min(capacity, samples.size() - offset);
            std::memcpy(input->address, samples.data() + offset, count * sizeof(ThermalVulkanSample));
            for (std::size_t band = 0; band < wavelengths.size(); ++band) {
                const double wavelength = wavelengths[band];
                dispatch({static_cast<std::uint32_t>(count),
                          static_cast<float>(kPlanckC1 / std::pow(wavelength, 5.0)),
                          static_cast<float>(kPlanckC2 / wavelength)});
                const auto* resultBytes = static_cast<const unsigned char*>(output->address);
                for (std::size_t pixel = 0; pixel < count; ++pixel) {
                    const auto sample = offset + pixel;
                    const auto destination = outputOffset + (sample / width) * rowStride + sample % width;
                    ThermalResult result;
                    std::memcpy(&result, resultBytes + sizeof(result) * pixel, sizeof(result));
                    brightness[band][destination] = result[0];
                    surface[band][destination] = result[1];
                }
            }
            offset += count;
        }
    }

    std::string name;

private:
    struct Dispatch { std::uint32_t count; float planckScale; float planckExponent; };
    static_assert(sizeof(Dispatch) == 12);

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
                const auto batch = std::min({targetBatchSize, static_cast<std::size_t>(limits.maxComputeWorkGroupCount[0]) * groupSize,
                    limits.maxStorageBufferRange / sizeof(ThermalVulkanSample)});
                if (!batch) continue;
                gpu = candidate;
                bestRank = rank;
                family = index;
                maxBatch = batch;
                name = properties.deviceName;
                break;
            }
        }
        if (!gpu) throw std::runtime_error("STREAM Vulkan requires a discrete or integrated Vulkan 1.1 GPU");
    }

    void allocateStorage(std::size_t count)
    {
        if (input && input->size >= count * sizeof(ThermalVulkanSample)) return;
        auto nextInput = std::make_unique<MappedStorage>(static_cast<const VulkanApi&>(*this));
        auto nextOutput = std::make_unique<MappedStorage>(static_cast<const VulkanApi&>(*this));
        nextInput->allocate(device, gpu, count * sizeof(ThermalVulkanSample));
        nextOutput->allocate(device, gpu, count * sizeof(ThermalResult));
        const VkDescriptorBufferInfo ranges[]{
            {nextInput->buffer, 0, nextInput->size}, {nextOutput->buffer, 0, nextOutput->size}};
        const VkWriteDescriptorSet writes[]{
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &ranges[0], nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &ranges[1], nullptr}};
        vkUpdateDescriptorSets(device, 2, writes, 0, nullptr);
        input = std::move(nextInput);
        output = std::move(nextOutput);
    }

    void dispatch(const Dispatch& params)
    {
        check(vkResetCommandBuffer(command, 0), "reset thermal command buffer");
        const VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        check(vkBeginCommandBuffer(command, &beginInfo), "begin thermal command buffer");
        const VkMemoryBarrier upload{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &upload, 0, nullptr, 0, nullptr);
        vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
        vkCmdPushConstants(command, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(params), &params);
        vkCmdDispatch(command, (params.count + groupSize - 1) / groupSize, 1, 1);
        const VkMemoryBarrier download{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &download, 0, nullptr, 0, nullptr);
        check(vkEndCommandBuffer(command), "end thermal command buffer");
        const VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &command, 0, nullptr};
        check(vkQueueSubmit(queue, 1, &submit, fence), "dispatch thermal observation");
        check(vkWaitForFences(device, 1, &fence, VK_TRUE, std::numeric_limits<std::uint64_t>::max()), "wait for thermal observation");
        check(vkResetFences(device, 1, &fence), "reset thermal compute fence");
    }

    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice gpu = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    std::uint32_t family = 0;
    std::size_t maxBatch = 0;
    VkShaderModule shader = VK_NULL_HANDLE;
    VkDescriptorSetLayout descriptors = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkCommandPool commands = VK_NULL_HANDLE;
    VkCommandBuffer command = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    std::unique_ptr<MappedStorage> input;
    std::unique_ptr<MappedStorage> output;
};

ThermalVulkan::ThermalVulkan() : m_impl(std::make_unique<Implementation>()) { m_impl->initialize(); }
ThermalVulkan::~ThermalVulkan() = default;
const std::string& ThermalVulkan::deviceName() const { return m_impl->name; }

void ThermalVulkan::render(const std::vector<ThermalVulkanSample>& samples, const std::vector<double>& wavelengths,
                           std::size_t outputOffset, std::size_t rowStride, std::size_t width,
                           std::vector<std::vector<float>>& brightness, std::vector<std::vector<float>>& surface)
{
    m_impl->render(samples, wavelengths, outputOffset, rowStride, width, brightness, surface);
}

} // namespace stream

#else
namespace stream {

class ThermalVulkan::Implementation {};
ThermalVulkan::ThermalVulkan()
{
    throw std::runtime_error("STREAM was built without the Vulkan accelerator");
}
ThermalVulkan::~ThermalVulkan() = default;
const std::string& ThermalVulkan::deviceName() const { throw std::logic_error("STREAM Vulkan is unavailable"); }
void ThermalVulkan::render(const std::vector<ThermalVulkanSample>&, const std::vector<double>&,
                           std::size_t, std::size_t, std::size_t,
                           std::vector<std::vector<float>>&, std::vector<std::vector<float>>&)
{
    throw std::logic_error("STREAM Vulkan is unavailable");
}

} // namespace stream
#endif
