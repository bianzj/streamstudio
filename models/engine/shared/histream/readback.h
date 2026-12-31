// ==========================================================================
// 文件：readback.h（2026-12-30）
// 功能：GPU → 主机读回用的暂存缓冲。优先主机缓存（HOST_CACHED）内存：从非缓存（写合并）内存读取只有约 0.2 GB/s，
//       缓存内存接近 memcpy 速度。选择顺序与 facetrt_vulkan.cpp 的 createReadbackBuffer 一致：
//       可见+一致+缓存 → 可见+缓存（映射后须 invalidate）→ 可见+一致（原行为）。
// 用法：ReadbackBuffer staging(allocator, bytes, where); 拷贝到 staging.buffer()；std::memcpy(dst, staging.map(), bytes)。
//       析构时解除映射并释放，抛异常时同样释放。
// ==========================================================================
#pragma once

#include "buffercheck.h"

class ReadbackBuffer
{
public:
    // 优先申请主机缓存可见的传输目标；不可用时回退到可见且一致的内存。
    ReadbackBuffer(nvvk::ResourceAllocator& allocator, VkDeviceSize size, const char* where)
        : m_allocator(allocator), m_where(where)
    {
        constexpr VkMemoryPropertyFlags visible = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
        constexpr VkMemoryPropertyFlags coherent = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        constexpr VkMemoryPropertyFlags cached = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        // 先查设备是否有该类内存，避免分配器对不存在的类型断言或打印错误。
        VkPhysicalDeviceMemoryProperties memory{};
        vkGetPhysicalDeviceMemoryProperties(allocator.getPhysicalDevice(), &memory);
        for (const VkMemoryPropertyFlags flags : {visible | coherent | cached, visible | cached}) {
            bool available = false;
            for (uint32_t type = 0; type < memory.memoryTypeCount && !available; ++type)
                available = (memory.memoryTypes[type].propertyFlags & flags) == flags;
            if (!available) continue;
            m_buffer = allocator.createBuffer(size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, flags);
            if (m_buffer.buffer != VK_NULL_HANDLE) {
                m_coherent = (flags & coherent) != 0;
                return;
            }
        }
        m_buffer = checkedBuffer(allocator.createBuffer(size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, visible | coherent), where);
    }
    // 先解除可能存在的主机映射，再将缓冲交还分配器。
    ~ReadbackBuffer()
    {
        if (m_mapped) m_allocator.unmap(m_buffer);
        m_allocator.destroy(m_buffer);
    }
    ReadbackBuffer(const ReadbackBuffer&) = delete;
    ReadbackBuffer& operator=(const ReadbackBuffer&) = delete;

    // 借出传输目标的只读引用，所有权仍属于本对象。
    const nvvk::Buffer& buffer() const { return m_buffer; }

    // 在拷贝命令完成（栅栏已等待）之后调用。
    const void* map()
    {
        if (!m_mapped) {
            m_mapped = checkedMap(m_allocator.map(m_buffer), m_where);
            if (!m_coherent) {
                VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
                range.memory = m_allocator.getMemoryAllocator()->getMemoryInfo(m_buffer.memHandle).memory;
                range.offset = 0;
                range.size = VK_WHOLE_SIZE;
                if (vkInvalidateMappedMemoryRanges(m_allocator.getDevice(), 1, &range) != VK_SUCCESS)
                    throw std::runtime_error(std::string("GPU readback failed (") + m_where + "): cache invalidation failed");
            }
        }
        return m_mapped;
    }

private:
    nvvk::ResourceAllocator& m_allocator;
    const char* m_where;
    nvvk::Buffer m_buffer;
    void* m_mapped{nullptr};
    bool m_coherent{true};
};
