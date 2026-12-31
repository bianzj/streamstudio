// ==========================================================================
// 文件：buffercheck.h（2026-12-05，审阅“规模护栏”）
// 功能：nvvk 资源分配失败（显存/主机内存不足、超过单次分配上限）时不抛异常，只返回空句柄；
//       之后绑定或读写空缓冲会访问违规或静默得到空结果。checkedBuffer 把空句柄变成带位置与大小的
//       std::runtime_error，由 Engine::create 的调用方转成退出码 3（资源不足）并给出原因。
// ==========================================================================
#pragma once

#include <nvvk/resourceallocator_vk.hpp>

#include <stdexcept>
#include <string>

// 检查分配结果，空设备句柄在绑定或拷贝前即抛出异常。
inline nvvk::Buffer checkedBuffer(nvvk::Buffer buffer, const char* where)
{
    if (buffer.buffer == VK_NULL_HANDLE)
        throw std::runtime_error(std::string("GPU buffer allocation failed (") + where
            + "): not enough GPU/host memory for this scene; reduce the scene size, voxel count, image size or bands");
    return buffer;
}

// 读回：映射失败（返回空指针）时抛出带位置的异常，而不是对空指针 memcpy 崩溃。
inline void* checkedMap(void* mapped, const char* where)
{
    if (!mapped) throw std::runtime_error(std::string("GPU readback failed (") + where + "): the buffer could not be mapped");
    return mapped;
}
