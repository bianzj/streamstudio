// ==========================================================================
// 文件：command.h
// 功能：Command 类声明 —— VoxelEB 的 GPU 命令录制、提交与同步（实现见 command.cpp）
// 主要模块：
//   1. create / destroy：fence 与信号量的生命周期
//   2. runEB / runRT / runFluid：能量平衡、传感器成像、LBM 流体三类高层调度
//   3. submit / recordCommandBuffer / waitFence：单阶段（VoxelEBStage）录制、提交与等待
// 与其他文件的关系：依赖 voxelebio.h（VoxelebIO 聚合设备、缓冲、管线、setting）；
//   由 voxeleb.cpp 按时间节点调用；管线与描述符集分别来自 pipeline.cpp / descriptor.cpp
// 注意：m_inFlight 保存已提交但尚未释放的命令缓冲，waitFence 成功后统一释放
// ==========================================================================

//
// Created by admin on 2024/1/26.
//

#ifndef FIELD_COMMAND_H
#define FIELD_COMMAND_H

#include "voxelebio.h"
#include "../shared/physics/energy_convergence.h"
#include <vector>

// 模块：VoxelEB 命令调度器。状态仅有 m_inFlight，其余全部经 VoxelebIO 传递。
class Command {
public:
    Command();

    // 创建 fence 与信号量。
    bool create(std::shared_ptr<VoxelebIO> &VoxellstIO);
//    bool run(std::shared_ptr<VoxelebIO> &VoxelebIO);

    // 高层调度：runEB = 单节点能量平衡（短波/长波辐射 + 迭代求温度）；runRT = 传感器成像；
    // runFluid = 推进 iterations 步 LBM 流体。runEB 返回本节点的收敛分类。
    stream_engine::EnergyConvergence runEB(std::shared_ptr<VoxelebIO> &modelio, double maximum);
    bool runRT(std::shared_ptr<VoxelebIO> &modelio);
    bool runFluid(std::shared_ptr<VoxelebIO> &modelio, int iterations);
    // 2026-12-16：control.voxelSensitivity（热启动切线敏感度）。runShortwave：本节点短波（太阳可见度、直射、多次散射），
    //   runEB 的第一段就是它（diagnostics = false 时不写散射诊断、不改节点统计文件）；runEnergyFixed：从当前 GPU 状态
    //   （收敛态）出发，冻结 1/L、w*、场景显热与街谷气温，做固定 iterations 次耦合迭代 + 一次收尾，不按收敛判据退出、
    //   不提交温度历史；commitHistory：只派发 updateTp（与 runEB 第 9 步相同）。
    void runShortwave(std::shared_ptr<VoxelebIO> &modelio, bool diagnostics);
    void runEnergyFixed(std::shared_ptr<VoxelebIO> &modelio, int iterations);
    void commitHistory(std::shared_ptr<VoxelebIO> &modelio);

//    void submit(std::shared_ptr<VoxelebIO> &VoxelebIO,glm::ivec3 dispatchSize,
//                VkDescriptorSet descSet, VkPipelineLayout pipelineLayout,
//                std::map<VoxelRadStage, VkPipeline> pipelines, VoxelRadStage stage,VoxelLstSetting setting,
//                const std::optional<VkSemaphore> &inSemaphore, const std::optional<VkSemaphore> &outSemaphore);

    // 录制并提交一个阶段的计算派发（semaphore 参数当前未使用，同步靠 fence 与内存屏障）。
    void submit(std::shared_ptr<VoxelebIO> &VoxellstIO, VoxelEBStage stage, glm::ivec3 dispatchSize,
                const std::optional<std::vector<VkSemaphore>> &inSemaphore, const std::optional<VkSemaphore> &outSemaphore,
                VkBuffer stateReadback = VK_NULL_HANDLE, VkCommandBuffer batch = VK_NULL_HANDLE);


//    void submit(std::shared_ptr<VoxelebIO> &VoxelebIO,glm::ivec3 dispatchSize,
//                VkDescriptorSet descSet, VkPipelineLayout pipelineLayout,
//                VkPipeline pipeline, VoxelLstSetting setting,
//                const std::optional<VkSemaphore> &inSemaphore, const std::optional<VkSemaphore> &outSemaphore);

    // 向命令缓冲录入：绑定计算管线、绑定描述符集、推送 VoxelLstSetting 常量。
    // （类内声明不带 Command:: 限定：GCC/Clang 视多余限定为错误，MSVC 才容忍。）
    void recordCommandBuffer(VkCommandBuffer cmdBuf,
                             VkDescriptorSet descSet, VkPipelineLayout pipelineLayout,
                             VkPipeline pipeline,  VoxelLstSetting setting);

//    void Command::recordCommandBuffer(VkCommandBuffer cmdBuf, VkDescriptorSet descSet, VkPipelineLayout pipelineLayout,
//                                      std::map<VoxelEBStage, VkPipeline> pipelines, VoxelEBStage stage, VoxelLstSetting setting);

//    void recordCommandBuffer(const VkCommandBuffer& cmdBuf,std::shared_ptr<VoxelebIO> &VoxelebIO);
    // 等待 fence 并释放已完成的命令缓冲；destroy 销毁 fence 与信号量。
    void waitFence(std::shared_ptr<VoxelebIO> &VoxellstIO);
    void destroy(std::shared_ptr<VoxelebIO> &VoxellstIO);

private:
    // 迭代和终评不推进温度历史；runEB 在收敛分类后单独提交。
    void solveCoupledEnergy(std::shared_ptr<VoxelebIO>& modelio);
    // Submitted command buffers, freed once waitFence() observes completion.
    std::vector<VkCommandBuffer> m_inFlight;
};


#endif //FIELD_COMMAND_H
