// ==========================================================================
// 文件：command.cpp
// 功能：VoxelRT 模式的计算命令录制、提交与同步
// 主要模块/步骤：
//   1. create：创建围栏与信号量
//   2. runRT：逐波段、逐碰撞阶数分次派发 diffuse 阶段，再派发 out 阶段
//   3. runRTAccelerated：按光谱批（最多 4 个波段）合并 diffuse 派发的加速版本
//   4. submit / recordCommandBuffer：录制单次派发（内存屏障、管线、描述符集、推送常量）并提交
//   5. waitFence / destroy：等待围栏、回收命令缓冲、销毁围栏与信号量
// 数据流：VoxelrtIO 中的 setting（VoxelRTSetting，作为推送常量）、m_pipelines、m_descSet
//   → vkCmdDispatch → 计算着色器读写 buffer.cpp 创建的缓冲
// 与其他文件的关系：声明见 command.h；阶段枚举 VoxelRTStage（gap/diffuse/out）与
//   GROUP_SIZEX(64)/GROUP_SIZEXY(8) 在 shared/histream/structs.h；描述符见 descriptor.cpp。
// 约定：1D 派发按体元（每组 GROUP_SIZEX 个），2D 派发按影像像素（每组 GROUP_SIZEXY²）；
//   每次提交后立即 waitFence，阶段之间串行
// ==========================================================================

//
// Created by admin on 2024/1/26.
//

#include "command.h"
#include "../shared/histream/vkcheck.h"
#include "../shared/geometry/voxelflags.h"
#include "../shared/geometry/voxellimits.h"
#include "../shared/physics/physical_flow.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>

namespace {
// STREAM_ENGINE_VOXEL_PASS_TIMING=1: wall-clock time (record to fence) per stage (0 gap, 1 diffuse, 2 out).
struct RtPassTiming {
    std::array<double, 3> milliseconds{};
    std::array<int, 3> calls{};
    int stage{-1};
    std::chrono::steady_clock::time_point start{};
};
// 太阳可见度、漫射和成像阶段共用进程内累计计时表。
RtPassTiming& rtPassTiming() { static RtPassTiming timing; return timing; }
// 开启计时时保存当前阶段和录制开始时间。
void beginRtPass(int stage)
{
    if (!voxelflags::passTimingEnabled()) return;
    rtPassTiming().stage = stage;
    rtPassTiming().start = std::chrono::steady_clock::now();
}
// 围栏完成后累计本次耗时，每次成像结束时打印各阶段累计值。
void endRtPass()
{
    RtPassTiming& timing = rtPassTiming();
    if (!voxelflags::passTimingEnabled() || timing.stage < 0) return;
    const int finished = timing.stage;
    timing.milliseconds[finished] += std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - timing.start).count();
    ++timing.calls[finished];
    timing.stage = -1;
    static const char* names[] = {"gap", "diffuse", "out"};
    if (finished == 2) {
        // Printed after every out pass: the last line holds the run totals.
        for (int s = 0; s < 3; ++s)
            if (timing.calls[s] > 0)
                std::cout << "PASS_TIMING\tmodel=voxelrt\tstage=" << names[s] << "\tcalls=" << timing.calls[s]
                          << "\tms=" << timing.milliseconds[s] << std::endl;
    }
}
}  // namespace



// 模块：创建同步对象。输出：modelio->m_fence 与 m_semaphores（n_pipeline + 1 个）。
// 说明：当前 submit 中信号量相关代码已被注释，信号量实际未参与同步，同步靠围栏。
bool Command::create(std::shared_ptr<VoxelrtIO> &modelio){
    // for the firest init
    VkFenceCreateInfo fci = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    vkCheck(vkCreateFence(modelio->m_device, &fci, nullptr, &modelio->m_fence), "vkCreateFence");
    // vkWaitForFences(modelio->m_device, 1, &(modelio->m_fence), VK_TRUE, UINT64_MAX);
    vkCheck(vkResetFences(modelio->m_device, 1, &modelio->m_fence), "voxelrt vkResetFences");

    // Here 4 means number of pipelines + 1
    modelio->m_semaphores.resize(modelio->n_pipeline+1);
    std::generate_n( modelio->m_semaphores.begin(), modelio->n_pipeline+1,
                     [&]
                     {
                         VkSemaphoreCreateInfo sci = {VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
                         VkSemaphore semaphore;
                         vkCheck(vkCreateSemaphore( modelio->m_device, &sci, nullptr, &semaphore), "vkCreateSemaphore");
                         return semaphore;
                     });

    return false;
}


// 模块：VoxelRT 主流程（逐波段、逐碰撞阶数分次提交）。
// 输入：reuseTransport 为 true 表示太阳方向未变，gap 与 diffuse 结果（与视角无关）仍有效，
//   只重跑 out 阶段；输出：写入 m_pBufferStorage 等缓冲，返回 true。
// 阶段：gap（太阳可见度）→ diffuse（逐阶漫射传输）→ out（成像）；复用时只派发 out。
bool Command::runRT(std::shared_ptr<VoxelrtIO> &modelio, bool reuseTransport){
    return runRTAccelerated(modelio, 1, reuseTransport);
}

// 模块：VoxelRT 加速版主流程。与 runRT 的区别：diffuse 阶段每次提交处理一批波段
//   （spectralBatchSize，限制在 1..4），减少提交次数；其余阶段相同。
bool Command::runRTAccelerated(std::shared_ptr<VoxelrtIO>& modelio,
                               int spectralBatchSize, bool reuseTransport)
{
    modelio->m_currentSemaphore = 1;
    // 每批处理 1–4 个波段；末批以实际剩余波段数为准。
    spectralBatchSize = std::clamp(spectralBatchSize, 1, 4);

    const glm::ivec3 voxelSize2D(
        (modelio->setting.imageSize.x + (GROUP_SIZEXY - 1)) / GROUP_SIZEXY,
        (modelio->setting.imageSize.y + (GROUP_SIZEXY - 1)) / GROUP_SIZEXY,
        1);
    const auto grid = voxellimits::dispatchGrid(modelio->m_physicalDevice, modelio->n_voxel, GROUP_SIZEX);
    const glm::ivec3 voxelSize1D(grid.x, 1, grid.z);

    const auto dispatch = [&](VoxelRTStage stage, glm::ivec3 size) {
        submit(modelio, stage, size, std::nullopt, std::nullopt);
        waitFence(modelio);
    };
    const auto prepare = [&] {
        if (!reuseTransport) dispatch(VoxelRTStage::gap, voxelSize1D);
    };
    const auto transport = [&] {
        if (reuseTransport) return;
        auto& setting = modelio->setting;
        // 小批量限制单次 GPU 工作量；每一阶须等上一阶所有体元写完。
        for (int first = 0; first < modelio->n_wave; first += spectralBatchSize) {
            setting.n_jump = first;
            setting.spectralBatchSize = std::min(spectralBatchSize, modelio->n_wave - first);
            for (int order = 1; order <= setting.collisionOrders; ++order) {
                setting.collisionOrder = order;
                dispatch(VoxelRTStage::diffuse, voxelSize1D);
            }
        }
        setting.n_jump = 0;
        setting.collisionOrder = 1;
        setting.spectralBatchSize = 1;
    };
    return physical_flow::runTransfer(prepare, transport, [&] { dispatch(VoxelRTStage::out, voxelSize2D); });
}


// 模块：录制并提交某阶段的一次计算派发（不等待，需随后 waitFence）。
// 输入：stage 选择管线，dispatchSize 为工作组数；inSemaphores/outSemaphore 当前未使用。
// 副作用：命令缓冲记入 m_inFlight，待 waitFence 回收；m_currentSemaphore 自增。
void Command::submit(std::shared_ptr<VoxelrtIO> &modelio, VoxelRTStage stage, glm::ivec3 dispatchSize,
                     const std::optional<std::vector<VkSemaphore>> &inSemaphores, const std::optional<VkSemaphore> &outSemaphore)
{

    auto & descSet = modelio->m_descSet;
    auto & setting = modelio->setting;
    auto & pipelineLayout = modelio->m_pipelineLayout;
    auto & pipeline = modelio->m_pipelines[stage];
    beginRtPass(static_cast<int>(stage));

    auto & m_currentSemaphore = modelio->m_currentSemaphore;
    // Preparing for the compute shader
    VkCommandBuffer cmdBuf = modelio->m_genCmdBuf.createCommandBuffer();
    m_inFlight.push_back(cmdBuf);

    // VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    // beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    // beginInfo.pNext = nullptr;
    // beginInfo.pInheritanceInfo = nullptr;
    // vkBeginCommandBuffer(cmdBuf, &beginInfo);

    // Dispatching the shader only for the other;
    recordCommandBuffer(cmdBuf, descSet, pipelineLayout, pipeline, setting );
    vkCmdDispatch(cmdBuf, dispatchSize.x, dispatchSize.y, dispatchSize.z);

    auto & semaphores = modelio->m_semaphores;
    // new semaphores
    std::array<VkPipelineStageFlags, 1> waitStages{VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT};
    VkSubmitInfo submitInfoCompute{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submitInfoCompute.commandBufferCount = 1;
    submitInfoCompute.pCommandBuffers = &cmdBuf;
    // submitInfoCompute.waitSemaphoreCount =  static_cast<uint32_t>(1);
    // submitInfoCompute.pWaitSemaphores =  inSemaphores.has_value() ? inSemaphores->data() : &semaphores[m_currentSemaphore-1];
    // submitInfoCompute.pWaitDstStageMask = waitStages.data();
    // submitInfoCompute.signalSemaphoreCount = 1;
    // submitInfoCompute.pSignalSemaphores = outSemaphore.has_value() ? &outSemaphore.value() : & semaphores[m_currentSemaphore];


    vkCheck(vkEndCommandBuffer(cmdBuf), "voxelrt vkEndCommandBuffer");
    vkCheck(vkQueueSubmit( modelio->m_queue, 1, &submitInfoCompute,  modelio->m_fence), "VoxelRT vkQueueSubmit");
    m_currentSemaphore++;
}


// 模块：向 cmdBuf 录制一次派发前的公共命令（不含 vkCmdDispatch 与提交）。
// 输入：管线、描述符集、推送常量 setting（VoxelRTSetting，按值传入）。
void Command::recordCommandBuffer(VkCommandBuffer cmdBuf, VkDescriptorSet descSet, VkPipelineLayout pipelineLayout,
                                  VkPipeline pipeline,  VoxelRTSetting setting)
{
    // gap -> diffuse -> out are separate submissions; fence completion alone
    // does not make the previous stage's SSBO writes visible to this dispatch.
    VkMemoryBarrier memoryBarrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    memoryBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    memoryBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_UNIFORM_READ_BIT;
    vkCmdPipelineBarrier(cmdBuf, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
    vkCmdBindPipeline(cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0,
                            static_cast<uint32_t>(1), &descSet, 0, nullptr);
    // Sending the push constant information
    vkCmdPushConstants(cmdBuf, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(VoxelRTSetting), &setting);
}



// 模块：等待最近一次提交完成，重置围栏并回收 m_inFlight 中的命令缓冲。
void Command::waitFence(std::shared_ptr<VoxelrtIO> &modelio)
{
    vkCheck(vkWaitForFences(modelio->m_device, 1, &(modelio->m_fence), VK_TRUE, UINT64_MAX), "VoxelRT GPU execution");
    endRtPass();
    vkCheck(vkResetFences(modelio->m_device, 1, &modelio->m_fence), "voxelrt vkResetFences");
    modelio->m_genCmdBuf.destroy(m_inFlight);
    m_inFlight.clear();
}


// 模块：销毁；若仍有未回收的命令缓冲，先 vkDeviceWaitIdle 再释放，然后销毁围栏与信号量。
void Command::destroy(std::shared_ptr<VoxelrtIO> &modelio) {

    if (!m_inFlight.empty()) {
        vkDeviceWaitIdle(modelio->m_device);
        modelio->m_genCmdBuf.destroy(m_inFlight);
        m_inFlight.clear();
    }
    vkDestroyFence(modelio->m_device, modelio->m_fence, nullptr);
       // vkFreeCommandBuffers(m_device, m_cmdPool, 1, &m_commandBuffers[i]);

    for (auto& semaphore : modelio->m_semaphores)
    {
        vkDestroySemaphore(modelio->m_device, semaphore, nullptr);
    }

}
