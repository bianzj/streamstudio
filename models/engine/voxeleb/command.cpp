// ==========================================================================
// 文件：command.cpp
// 功能：VoxelEB（体元能量平衡）的 GPU 命令调度：按时间节点依次录制/提交各计算阶段，
//       组织短波辐射、热红外辐射、能量平衡迭代、MOST 稳定度迭代和 LBM 流体步进，并读回诊断。
// 主要模块：
//   A. 匿名命名空间辅助函数：短波缓冲清零、EBState 清零/读回、MOST 开关与 1/L 上传、
//      船体水温上传、目标 1/L 估计、散射/太阳可见度统计的清零与读回、诊断 JSON 输出
//   B. Command::create / destroy：fence 与信号量的创建和销毁
//   C. Command::runEB：单节点能量平衡全流程（跳过短波 → gap → 直射 → 多次散射 → 直射 TIR →
//      气动阻抗 → [diffuseTIR, bio, evapo, budget] 常规迭代及可选 MOST 括号法回退 → 收尾 → updateTp）
//   D. Command::runRT：传感器成像（out 阶段，二维派发）
//   E. Command::runFluid：LBM 流体步进（fluidLbm + fluidCommit，32 步一批）
//   F. Command::submit / recordCommandBuffer / waitFence：单阶段录制、提交与同步
// 数据流：VoxelebIO（setting 推送常量、气象、各 GPU 缓冲）→ submit 逐阶段派发 → GPU 写体元
//   温度/通量/EBState → readEnergyState 读回未收敛计数与稳定度累加量 → 决定是否继续迭代；
//   诊断写到 <projectDir>/diagnostics/scattering_node=<k>.json 与控制台
// 与其他文件的关系：pipeline.cpp 提供 m_pipelines[stage]/m_pipelineLayout；descriptor.cpp 提供
//   描述符集；shader/voxeleb/*.comp 为各阶段着色器；voxeleb.cpp 逐节点调用 runEB/runRT/runFluid
// 重要约定：温度 K（气象 Ta 为 °C）；通量 W m-2；场景 1/L 单位 m-1；EBState 为定点整数累加
//   （sensible 0.1 W m-2、ustar 1e-4 m s-1、height 0.01 m、水温 0.01 K）；每次 submit 后
//   必须 waitFence（否则下一次 submit 会复用同一个 fence）
// ==========================================================================

//
// Created by admin on 2024/1/26.
//

#include "../shared/histream/buffercheck.h"
#include "../shared/io/engine_environment.h"
#include "command.h"
#include "../shared/histream/vkcheck.h"
#include "../shared/geometry/voxelflags.h"
#include "../shared/geometry/voxellimits.h"
#include "../shared/physics/physical_flow.h"
#include "../shared/physics/unified_exchange.h"   // 2026-12-08 公式统一：Deardorff w*、ν(T, p)
#include "../shared/physics/urban_aerodynamics.h"
#include <cstdlib>
#include <stdexcept>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>

// 模块 A：文件内部辅助函数（匿名命名空间）。多数函数各自新建临时 nvvk::CommandPool，
// 录入一次填充/拷贝命令并 submitAndWait 同步执行；主流程 Command::runEB 见后文。
namespace {

// STREAM_ENGINE_VOXEL_PASS_TIMING=1: wall-clock time (submit to fence) summed per stage over the whole run.
// Printed as PASS_TIMING lines when the run's last node ends (see Command::runEB) so that the
// per-pass effect of shader changes can be compared without a GPU profiler.
struct PassTiming {
    std::array<double, 24> milliseconds{};
    std::array<int, 24> calls{};
    std::array<double, 24> minimum{};   // fastest single call: the least disturbed by other GPU users
    int pendingStage{-1};
    std::chrono::steady_clock::time_point start{};
};
// 各派发阶段共用同一个进程内计时表。
PassTiming& passTiming() { static PassTiming timing; return timing; }

// 按阶段输出累计耗时及单次最短耗时，便于定位调度开销。
void printPassTiming()
{
    static const char* names[] = {"gap", "directVNIR", "directTIR", "scatteringVNIR", "diffuseTIR", "bio",
        "aero", "evapo", "budget", "updateL", "updateTp", "fluidLbm", "fluidCommit", "out", "scatteringTrace",
        "scatTrace_s1_sky", "scatTrace_s2", "scatTrace_s3_order", "scatTrace_s4_skycache"};
    PassTiming& timing = passTiming();
    for (size_t stage = 0; stage < 19; ++stage) {
        if (timing.calls[stage] == 0) continue;
        std::cout << "PASS_TIMING\tstage=" << names[stage] << "\tcalls=" << timing.calls[stage]
                  << "\tms=" << timing.milliseconds[stage] << "\tminCallMs=" << timing.minimum[stage] << std::endl;
    }
}

// 多次散射统计的 CPU 端汇总（uint64/double 累加），与 GPU 端 ScatteringOrderStats（32 字节，
// uint32/float）字段一一对应；按光谱分组读回后累加，以避免 GPU 计数溢出和精度损失。
struct ScatteringAggregate {
    uint64_t maxStepTruncations{0}, transmittanceStops{0}, tracedRays{0}, reserved{0};
    double absorbedShortwave{0}, absorbedPar{0}, transmittanceResidual{0}, truncatedResidual{0};
};

// 作用：把只有短波 pass 才会写的体元缓冲清零（方向 VoxelDir、净辐射 VoxelNetRad、Pnet、
//       辐射场 VoxelRad 及图像环境项）。用于无太阳且无实测短波的节点（夜间等被跳过的节点）。
// 输入：modelio（n_voxel、各缓冲、setting.imageEnvironment、n_wave）；无返回值。
// 副作用：同步提交一次 vkCmdFillBuffer + 内存屏障（TRANSFER → COMPUTE）。
// Zeroes every voxel field that only a shortwave pass would write. A node with no
// sun and no measured shortwave contributes exactly zero to all of them, so a
// skipped node has to clear them explicitly instead of inheriting the previous
// node's radiance.
void clearShortwaveFields(const std::shared_ptr<VoxelebIO>& modelio)
{
    nvvk::CommandPool commandPool(modelio->m_device, modelio->m_queueIndex);
    vk::CommandBuffer command = commandPool.createCommandBuffer();
    const VkDeviceSize voxelCount = static_cast<VkDeviceSize>(modelio->n_voxel);
    // Buffer sizes are not stored on nvvk::Buffer, so they follow the layouts the
    // buffer builder uses: VoxelDir, VoxelNetRad and VoxelPnet are per voxel and
    // the radiance field holds DIFFUSENUM directions per voxel.
    // 步骤 1：列出需要清零的缓冲及其字节数（缓冲大小未存于 nvvk::Buffer，按创建时的布局推算）。
    const std::array<std::pair<nvvk::Buffer*, VkDeviceSize>, 4> ranges{{
        {modelio->m_voxelio->m_pDirBuffer.get(), voxelCount * sizeof(VoxelDir)},
        {modelio->m_voxelio->m_pNetRadBuffer.get(), voxelCount * sizeof(VoxelNetRad)},
        {modelio->m_voxelio->m_pPnetBuffer.get(), voxelCount * sizeof(VoxelPnet)},
        {modelio->m_voxelio->m_pRadsBuffer.get(),
         voxelCount * DIFFUSENUM * static_cast<VkDeviceSize>(sizeof(VoxelRad))}}};
    // 步骤 2：逐个缓冲清零（缓冲未创建或字节数为 0 时跳过）。
    for (const auto& [buffer, bytes] : ranges) {
        if (buffer && buffer->buffer && bytes > 0) {
            vkCmdFillBuffer(command, buffer->buffer, 0, bytes, 0U);
        }
    }
    // The optical image's multiple-scattering environment follows the field
    // and the sky gap transmittances (buffer.cpp): no shortwave, no environment.
    if (modelio->setting.imageEnvironment != 0 && modelio->m_voxelio->m_pRadsBuffer
        && modelio->m_voxelio->m_pRadsBuffer->buffer) {
        // 步骤 3：光学成像用的多次散射环境项存放在辐射场缓冲 1.5×DIFFUSENUM×体元数 的偏移之后，
        // 每条记录容纳两个 float，记录数向上取整后再乘 sizeof(VoxelRad) 得到清零字节数。
        const VkDeviceSize layoutVoxels = static_cast<VkDeviceSize>(voxelflags::testRadianceVoxels(modelio->n_voxel));
        const VkDeviceSize environmentOffset = layoutVoxels * DIFFUSENUM * 3 / 2 * sizeof(VoxelRad);
        const VkDeviceSize environmentFloats =
            layoutVoxels * static_cast<VkDeviceSize>(std::max(modelio->n_wave, 0));
        vkCmdFillBuffer(command, modelio->m_voxelio->m_pRadsBuffer->buffer, environmentOffset,
                        (environmentFloats + 1) / 2 * sizeof(VoxelRad), 0U);
    }
    // 步骤 4：填充（传输写）→ 后续计算着色器读写之间的内存屏障，然后同步提交等待完成。
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier,
                         0, nullptr, 0, nullptr);
    commandPool.submitAndWait(command);
}

// 清零、派发、拷贝统计量共用一份命令缓冲和一个 fence，避免每轮额外建两个命令池。
void recordStateCopy(VkCommandBuffer command, const std::shared_ptr<VoxelebIO>& modelio, VkBuffer readback)
{
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    VkBufferCopy copy{};
    copy.size = sizeof(EBState);
    vkCmdCopyBuffer(command, modelio->m_voxelio->m_pStateBuffer->buffer,
                    readback, 1, &copy);
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
}

// 只在 waitFence 成功后读取上一轮完整的能量统计量。
uint32_t readEnergyState(const std::shared_ptr<VoxelebIO>& modelio, const nvvk::Buffer& readback, EBState* full)
{
    const void* mapped = checkedMap(modelio->m_pAlloc->map(readback), "VoxelEB energy readback");
    const uint32_t count = *static_cast<const uint32_t*>(mapped);
    if (full != nullptr) std::memcpy(full, mapped, sizeof(EBState));
    modelio->m_pAlloc->unmap(readback);
    return count;
}

// 同步更新交换参数缓冲，并使写入结果对后续计算可见。
void uploadExchangeParameters(const std::shared_ptr<VoxelebIO>& modelio)
{
    if (!modelio->m_pFluidParameters)
        throw std::runtime_error("VoxelEB air exchange needs the FluidParameters buffer");
    nvvk::CommandPool commandPool(modelio->m_device, modelio->m_queueIndex);
    vk::CommandBuffer command = commandPool.createCommandBuffer();
    vkCmdUpdateBuffer(command, modelio->m_pFluidParameters->buffer, 0,
                      sizeof(FluidParameters), &modelio->fluidParameters);
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    commandPool.submitAndWait(command);
}

// 将稳定度开关和 1/L 一并上传；关闭时清零逆长度。
void uploadStability(const std::shared_ptr<VoxelebIO>& modelio, bool enabled, double inverseL)
{
    modelio->fluidParameters.localExchange.y = enabled ? 1.0f : 0.0f;
    modelio->fluidParameters.localExchange.z = enabled ? static_cast<float>(inverseL) : 0.0f;
    uploadExchangeParameters(modelio);
}

// 作用：把船体水线接触用的场景水温（kelvin，K）写入 FluidParameters 的 localExchange.w，
//       0 表示尚未设置。与 uploadStability 一样用 vkCmdUpdateBuffer 上传整个结构体。
// Ship waterline contact: publish the scene water temperature [K] to the
// reserved localExchange.w lane (0 = unset; only written when a Ship material
// has a waterline, so every other run keeps the lane at 0).
void uploadShipWaterTemperature(const std::shared_ptr<VoxelebIO>& modelio, double kelvin)
{
    modelio->fluidParameters.localExchange.w = static_cast<float>(kelvin);
    uploadExchangeParameters(modelio);
}

// 作用：节点湿空气密度（kg m-3）ρ = p(1 − 0.378 e/p)/(R_d T)，p、e 为 hPa，Ta 为 °C。
// 与 shader/global.glsl 的 RHOA、FacetEB facetrtcore.cpp、STREAM energy.cpp airDensity 相同（2026-11-28 统一）。
double nodeAirDensity(const Meteo& meteo)
{
    const double pressure = std::max(static_cast<double>(meteo.p), 1.0e-6);
    const double vapour = std::max(static_cast<double>(meteo.ea), 0.0);
    return 100.0 * pressure * (1.0 - 0.378 * vapour / pressure) / (287.05 * (static_cast<double>(meteo.Ta) + 273.15));
}

// 作用：由场景显热 H 与摩擦速度 u* 估计目标 1/L：1/L = -κ g H / (ρ cp Ta u*³)。
// 限幅：u* 下限 0.001 m/s（避免除零）；z 下限 0.1 m；(z-d)/L 限制在 [-5, 1]，
//       这是 MOST 公式的适用范围，超出后稳定度函数不可靠。cp、κ、g 与 shader/global.glsl 一致；
//       ρ 为节点湿空气密度（nodeAirDensity，与着色器 RHOA 相同）。
// Desired scene 1/L from H (W m-2 per ground area) and u*, clamped to the
// MOST applicability range -5 <= (z-d)/L <= 1 (energyphysics.h form;
// rho and cp as in shader/global.glsl).
double desiredInverseObukhov(double sensibleHeat, double ustar, double airTemperatureK, double height, double rho)
{
    // 标准重力加速度为 9.80665 m/s²，与着色器 GEARTH 的约定一致。
    // rho: node moist-air density instead of the constant 1.2047.
    constexpr double cp = 1004.0, kappa = 0.4, gravity = 9.80665;
    const double u = std::max(ustar, 0.001);
    const double raw = -kappa * gravity * sensibleHeat / (rho * cp * airTemperatureK * u * u * u);
    const double z = std::max(height, 0.1);
    return std::clamp(raw * z, -5.0, 1.0) / z;
}

// 2026-12-08 公式统一后的收敛控制（不改物理公式，与 STREAM pixeleb/energy.cpp 同一思路）：目标 1/L = −κgH/(ρcpTa u*³)
// 由场景显热 H 给出，而 H 本身只收敛到显热容差 ΔH，所以 1/L 的要求不应严于 |∂(1/L)/∂H|·ΔH = κgΔH/(ρcpTa u*³)。
// 返回未限幅目标与当前 1/L 之差换算成的显热差 |H − H(1/L)|（W m-2），H(1/L) = −ρcpTa u*³(1/L)/(κg)。
// 低风（u* ~ 0.01–0.03 m s-1）、H ≈ 0 时 1/L 对 0.1 W m-2 的显热都敏感（每 W m-2 约 1–5 m-1），原 ζ 判据不可达。
double stabilitySensibleMismatch(double sensibleHeat, double inverseL, double ustar, double airTemperatureK, double rho)
{
    constexpr double cp = 1004.0, kappa = 0.4, gravity = 9.80665;   // 与 desiredInverseObukhov 相同
    const double u = std::max(ustar, 0.001);
    return std::abs(sensibleHeat + rho * cp * airTemperatureK * u * u * u * inverseL / (kappa * gravity));
}

// 2026-12-08 收敛控制：场景 w* 对应的显热（共用库 convectiveVelocity 的反函数，w* ≤ 0 → 0），W m-2。
// w* ∝ max(H, 0)^⅓ 在 H → 0 处斜率无穷：H 在 ±0.1 W m-2 之间变动就使 w* 在 0 与约 0.15 m s-1 之间跳，
// |Δw*| ≤ 0.05 m s-1 的判据在 H ≈ 0 时不可达；改在显热空间比较 |max(H, 0) − H(w*)|（与 STREAM 阵风显热残差同一口径）。
double convectiveSensibleHeat(double velocity, double rho, double airTemperatureK)
{
    namespace ue = stream::unified;
    if (!(velocity > 0.0)) return 0.0;
    return velocity * velocity * velocity * rho * ue::kCpAir * airTemperatureK / (ue::kGravity * ue::kBoundaryLayerHeight);
}

// 作用：清零统计缓冲中前 4 条 ScatteringOrderStats（天空未散射 + 3 个散射阶），
//       每个光谱分组开始前调用（GPU 计数器按分组复位，CPU 侧再累加）。
void resetScatteringStats(const std::shared_ptr<VoxelebIO>& modelio)
{
    nvvk::CommandPool pool(modelio->m_device, modelio->m_queueIndex);
    VkCommandBuffer command = pool.createCommandBuffer();
    vkCmdFillBuffer(command, modelio->m_pScatteringStats->buffer, 0,
                    4 * sizeof(ScatteringOrderStats), 0);
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    pool.submitAndWait(command);
}

// 作用：同步读回 4 条 ScatteringOrderStats。经临时主机可见 staging 缓冲拷贝并读取后销毁。
std::array<ScatteringOrderStats, 4> readScatteringStats(
    const std::shared_ptr<VoxelebIO>& modelio)
{
    std::array<ScatteringOrderStats, 4> stats{};
    const VkDeviceSize bytes = sizeof(stats);
    nvvk::Buffer staging = checkedBuffer(modelio->m_pAlloc->createBuffer(bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT), "voxeleb/command.cpp:260");
    nvvk::CommandPool pool(modelio->m_device, modelio->m_queueIndex);
    VkCommandBuffer command = pool.createCommandBuffer();
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    VkBufferCopy copy{};
    copy.size = bytes;
    vkCmdCopyBuffer(command, modelio->m_pScatteringStats->buffer, staging.buffer, 1, &copy);
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    pool.submitAndWait(command);
    const void* mapped = checkedMap(modelio->m_pAlloc->map(staging), "voxeleb/command.cpp:278");
    std::memcpy(stats.data(), mapped, static_cast<size_t>(bytes));
    modelio->m_pAlloc->unmap(staging);
    modelio->m_pAlloc->destroy(staging);
    return stats;
}

// 作用：清零统计缓冲中紧随散射统计之后的 SolarVisibilityStats（偏移 kSolarVisibilityStatsOffset），
//       每个能量平衡节点的 gap（太阳可见度）阶段之前调用。
void resetSolarStats(const std::shared_ptr<VoxelebIO>& modelio)
{
    nvvk::CommandPool pool(modelio->m_device, modelio->m_queueIndex);
    VkCommandBuffer command = pool.createCommandBuffer();
    vkCmdFillBuffer(command, modelio->m_pScatteringStats->buffer,
                    kSolarVisibilityStatsOffset, sizeof(SolarVisibilityStats), 0);
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    pool.submitAndWait(command);
}

// 作用：同步读回 SolarVisibilityStats（64 字节），方式同 readScatteringStats。
SolarVisibilityStats readSolarStats(const std::shared_ptr<VoxelebIO>& modelio)
{
    SolarVisibilityStats stats{};
    const VkDeviceSize bytes = sizeof(stats);
    nvvk::Buffer staging = checkedBuffer(modelio->m_pAlloc->createBuffer(bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT), "voxeleb/command.cpp:306");
    nvvk::CommandPool pool(modelio->m_device, modelio->m_queueIndex);
    VkCommandBuffer command = pool.createCommandBuffer();
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    VkBufferCopy copy{};
    copy.srcOffset = kSolarVisibilityStatsOffset;
    copy.size = bytes;
    vkCmdCopyBuffer(command, modelio->m_pScatteringStats->buffer, staging.buffer, 1, &copy);
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    pool.submitAndWait(command);
    const void* mapped = checkedMap(modelio->m_pAlloc->map(staging), "voxeleb/command.cpp:325");
    std::memcpy(&stats, mapped, static_cast<size_t>(bytes));
    modelio->m_pAlloc->unmap(staging);
    modelio->m_pAlloc->destroy(staging);
    return stats;
}

// 作用：把 GPU 里以 uint 位型存放的 float 取回（*Max 统计字段用 floatBitsToUint 做原子最大）。
float floatFromBits(uint32_t bits)
{
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

// 作用：计算垂直于太阳光线平面上的直射辐照度 [W m-2] = Rin × 直射比例 / cos(sza)，
//       用于把太阳可见度的无量纲残差换算为 W m-2 误差上界；cos ≤ 0.01 时太阳 pass 被跳过，返回 0。
// Beam irradiance on a plane normal to the sun, W/m2: Rin x direct fraction
// / cos(theta_s), zero when the solar pass is skipped (cos <= 0.01).
double solarBeamNormalIrradiance(const std::shared_ptr<VoxelebIO>& modelio)
{
    if (modelio->angles.empty()) return 0.0;
    const double cosine = std::cos(modelio->angles.front().sza * 3.14159265358979323846 / 180.0);
    if (!(cosine > 0.01)) return 0.0;
    return std::max(0.0, double(modelio->meteo.Rin)) *
        std::clamp(double(modelio->light.direct), 0.0, 1.0) / cosine;
}

// 作用：把单节点的太阳可见度诊断拼成 JSON 字符串，写入 scattering_node=*.json 的
//       solarVisibility 字段。jsonNumber 把非有限值输出为 null；误差上界 = 束辐照度 × 最大残差。
// JSON object and log fields of the per-node solar-visibility diagnostics.
std::string solarStatsJson(const std::shared_ptr<VoxelebIO>& modelio,
                           const std::function<std::string(double)>& jsonNumber)
{
    const auto& s = modelio->solarStats;
    const double beam = modelio->solarBeamIrradiance;
    std::ostringstream out;
    out << std::setprecision(10)
        << "{\"tracedRays\": " << s.tracedRays
        << ", \"stepLimit\": " << s.stepLimit
        << ", \"maxStepsUsed\": " << s.maxStepsUsed
        << ", \"solarTruncations\": " << s.truncations
        << ", \"truncatedResidualSum\": " << jsonNumber(s.truncatedResidual)
        << ", \"truncatedResidualMax\": " << jsonNumber(floatFromBits(s.truncatedResidualMax))
        << ", \"thresholdStops\": " << s.thresholdStops
        << ", \"transmittanceCutoff\": 0.0001"
        << ", \"thresholdResidualSum\": " << jsonNumber(s.thresholdResidual)
        << ", \"thresholdResidualMax\": " << jsonNumber(floatFromBits(s.thresholdResidualMax))
        << ", \"beyondRadiationMaxSteps\": " << s.legacyTruncations
        << ", \"legacyCutExcessSum\": " << jsonNumber(s.legacyExcess)
        << ", \"legacyCutExcessMax\": " << jsonNumber(floatFromBits(s.legacyExcessMax))
        << ", \"beamNormalIrradiance\": " << jsonNumber(beam)
        << ", \"truncationErrorBoundMaxWm2\": "
        << jsonNumber(beam * floatFromBits(s.truncatedResidualMax))
        << ", \"thresholdErrorBoundMaxWm2\": "
        << jsonNumber(beam * floatFromBits(s.thresholdResidualMax)) << "}";
    return out.str();
}

// 作用：把单节点的短波多次散射诊断写成 <projectDir>/diagnostics/scattering_node=<k>.json。
// 输入：stats（4 个阶的 CPU 汇总）、milliseconds（短波总耗时）、orderMilliseconds（各阶耗时）。
// 说明：残差是射线透过率之和（无量纲），不是遗漏的能量；通量按体元求和，不是区域总功率。
// 副作用：创建目录并写文件；打开失败则抛 std::runtime_error。
void writeScatteringStats(const std::shared_ptr<VoxelebIO>& modelio,
    const std::array<ScatteringAggregate, 4>& stats, double milliseconds,
    const std::array<double, 3>& orderMilliseconds)
{
    // 步骤 1：确定输出路径并打开文件（文件名含节点号 k_node）。
    const auto directory = std::filesystem::path(modelio->projectDir) / "diagnostics";
    std::filesystem::create_directories(directory);
    const auto file = directory / ("scattering_node=" + std::to_string(modelio->k_node) + ".json");
    std::ofstream output(file);
    // 诊断文件是附带产物：打不开只警告（2026-12-05 起不再中止运行）。
    if (!output) {
        std::cerr << "voxeleb: warning: cannot write scattering diagnostics: " << file.string() << '\n';
        return;
    }
    // 有限值按十位有效数字输出，非有限值写成 JSON null。
    const auto jsonNumber = [](double value) {
        if (!std::isfinite(value)) return std::string("null");
        std::ostringstream text;
        text << std::setprecision(10) << value;
        return text.str();
    };
    // 步骤 2：写 JSON 头部：格式标识、请求/完成的散射阶数、体元数、射线步数上限、耗时，
    // 以及各统计量的定义说明和单节点太阳可见度诊断。
    output << std::setprecision(10)
        << "{\n  \"format\": \"stream-shortwave-scattering-v1\",\n"
        << "  \"node\": " << modelio->k_node << ",\n"
        << "  \"requestedOrders\": " << modelio->shortwaveScatteringOrders << ",\n"
        << "  \"completedOrders\": " << modelio->shortwaveScatteringOrders << ",\n"
        << "  \"orderContributionEarlyStop\": false,\n"
        << "  \"orderDefinition\": \"sky orders 0..K plus solar orders 1..K; "
           "higher orders as a spectral-invariant leaf tail; direct solar absorption is separate\",\n"
        << "  \"voxelCount\": " << modelio->n_voxel << ",\n"
        << "  \"directions\": 64,\n"
        << "  \"maxRaySteps\": " << modelio->setting.maxStep << ",\n"
        << "  \"transmittanceCutoff\": 0.01,\n"
        << "  \"elapsedMs\": " << milliseconds << ",\n"
        << "  \"statsAvailable\": true,\n"
        << "  \"statsScope\": \"perOrder: diffuse shortwave paths; solarVisibility: direct-sun visibility rays\",\n"
        << "  \"counterAggregation\": \"GPU counters reset per spectral group; CPU uint64 totals\",\n"
        << "  \"residualAggregation\": \"sum of dimensionless ray throughputs at cutoff; not omitted energy\",\n"
        << "  \"fluxAggregation\": \"sum of per-voxel flux densities; not total domain power\",\n"
        << "  \"solarVisibilityDefinition\": \"rays followed until they leave the scene (stepLimit); "
           "per-voxel direct irradiance error <= residual * beamNormalIrradiance; "
           "beyondRadiationMaxSteps/legacyCutExcess describe the former radiationMaxSteps cut\",\n"
        << "  \"solarVisibility\": " << solarStatsJson(modelio, jsonNumber) << ",\n"
        << "  \"perOrder\": [\n";
    // 步骤 3：逐条写 perOrder。index 0..2 对应第 1..3 阶散射，index 3 对应第 0 阶
    // （未散射的天空项，无独立计时）；任一统计量非有限或 reserved（无效值计数）非 0 则 valid=false。
    bool valid = true;
    for (int index = 0; index < 4; ++index) {
        const auto& value = stats[index];
        valid = valid && value.reserved == 0 && std::isfinite(value.absorbedShortwave) &&
            std::isfinite(value.absorbedPar) && std::isfinite(value.transmittanceResidual) &&
            std::isfinite(value.truncatedResidual);
        output << "    {\"order\": " << (index == 3 ? 0 : index + 1)
            << ", \"elapsedMs\": " << (index == 3 ? 0.0 : orderMilliseconds[index])
            << ", \"maxStepTruncations\": " << value.maxStepTruncations
            << ", \"transmittanceStops\": " << value.transmittanceStops
            << ", \"tracedRays\": " << value.tracedRays
            << ", \"invalidValues\": " << value.reserved
            << ", \"absorbedShortwave\": " << jsonNumber(value.absorbedShortwave)
            << ", \"absorbedPar\": " << jsonNumber(value.absorbedPar)
            << ", \"transmittanceResidual\": " << jsonNumber(value.transmittanceResidual)
            << ", \"truncatedResidual\": " << jsonNumber(value.truncatedResidual) << "}"
            << (index == 3 ? "\n" : ",\n");
    }
    output << "  ],\n  \"valid\": " << (valid ? "true" : "false") << "\n}\n";
    output.close();
    // 步骤 4：在控制台输出一行 SHORTWAVE_SCATTERING 摘要（供日志/回归脚本解析）；
    // 诊断不合法时在文件写完之后才抛异常，保证现场文件可供排查。
    uint64_t truncations = 0;
    for (const auto& value : stats) truncations += value.maxStepTruncations;
    const auto& solar = modelio->solarStats;
    std::cout << "SHORTWAVE_SCATTERING\tnode=" << modelio->k_node
        << "\trequested=" << modelio->shortwaveScatteringOrders
        << "\telapsedMs=" << milliseconds
        << "\ttruncations=" << truncations
        << "\tsolarTruncations=" << solar.truncations
        << "\tsolarResidualSum=" << solar.truncatedResidual
        << "\tsolarResidualMax=" << floatFromBits(solar.truncatedResidualMax)
        << "\tsolarBeyondMaxSteps=" << solar.legacyTruncations
        << "\tsolarMaxSteps=" << solar.maxStepsUsed
        << "\tdiagnostics=" << file.string() << std::endl;
    // 2026-12-05：统计里出现无效值（着色器已按 0 处理并继续）不再抛异常中止整轮运行，
    // 而是把本节点标为“状态可疑”（收敛状态记为 warning、退出码 2），节点照常出图。
    if (!valid) {
        modelio->nodeStateSuspect = true;
        std::cerr << "voxeleb: warning: node " << modelio->k_node
                  << " shortwave scattering statistics contain invalid values (treated as 0); node flagged: "
                  << file.string() << '\n';
    }
}

} // namespace




// 模块 B：Command 类实现 —— 录制并提交 VoxelEB 各计算阶段，同步等待完成。
// 作用：创建公用 fence 与 n_pipeline+1 个信号量（信号量目前仅保留，submit 中的等待/
//       信号已被注释掉，实际同步靠 fence + 内存屏障）。返回 true；Vulkan 调用失败时由 vkCheck 报错。
bool Command::create(std::shared_ptr<VoxelebIO> &modelio){
    // for the firest init
    VkFenceCreateInfo fci = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    vkCheck(vkCreateFence(modelio->m_device, &fci, nullptr, &modelio->m_fence), "vkCreateFence");
//    vkWaitForFences(modelio->m_device, 1, &(modelio->m_fence), VK_TRUE, UINT64_MAX);
    vkCheck(vkResetFences(modelio->m_device, 1, &modelio->m_fence), "voxeleb vkResetFences");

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


    // if (vkCreateFence(modelio->m_device, &fci, nullptr, &modelio->m_fence) != VK_SUCCESS)
    //     return false;

    return true;
}

// 模块 C：runEB —— 单个时间节点的 VoxelEB 能量平衡完整流程（GPU 阶段的主调度）。
// 输入：modelio（setting 推送常量、气象 meteo、太阳角 angles、各开关与缓冲）；
// 输出：体元温度/通量缓冲（GPU 内）、energyIterations / energyFinalUnconvergedStateCount /
//       写回收敛诊断；超出失败比例阈值时报告警告，仍提交温度历史。
// 步骤：1 准备；2 判定是否跳过短波；3 短波（太阳可见度 → 直射 → 多次散射 → 诊断文件）；
//       4 直射热红外；5 初始化迭代状态；6 气动阻抗/稳定度；7 常规迭代最多 50 次，MOST 未闭合可继续回退；
//       8 用最终温度刷新并 finalize；9 updateTp 提交温度历史。批处理时在 budget 后统一等待。
stream_engine::EnergyConvergence Command::runEB(std::shared_ptr<VoxelebIO> &modelio, double maximum) {
    using namespace stream_engine;
    modelio->m_currentSemaphore = 1;
    auto convergence = EnergyConvergence::Passed;
    physical_flow::runEnergyStep(
        [&] { runShortwave(modelio, true); },
        [&] { solveCoupledEnergy(modelio); },
        [&] {
            // 超限仍提交可用状态；敏感性快照必须保留上一节点的历史。
            const auto decision = classifyEnergyConvergenceRobust(modelio->energyFailedVoxelCount,
                modelio->energyActiveVoxelCount, maximum);
            convergence = decision.status;
            modelio->energyExceededMaximum = decision.exceededMaximum;
            if (modelio->beforeHistoryCommit) modelio->beforeHistoryCommit();
            commitHistory(modelio);
            modelio->energyStateCommitted = true;
        });
    if (voxelflags::passTimingEnabled()) printPassTiming();
    return convergence;
}

void Command::solveCoupledEnergy(std::shared_ptr<VoxelebIO>& modelio) {
    using namespace stream_engine;
    const auto grid = voxellimits::dispatchGrid(modelio->m_physicalDevice, modelio->n_voxel, GROUP_SIZEX);
    const glm::ivec3 voxelSize1D(grid.x, 1, grid.z);
    auto & setting = modelio->setting;

    // 步骤 4：直射热红外 pass（当前着色器已禁用：清零 directTrad 后即返回，
    // 天空向下长波由后面的 diffuseTIR 一并计入，见 voxelrad_direct_TIR.comp 文件头）。
    submit(modelio, VoxelEBStage::directTIR, voxelSize1D, std::nullopt, std::nullopt);
    waitFence(modelio);

    // 步骤 5：创建 EBState 的主机读回缓冲，并复位本节点的迭代诊断量。
    nvvk::Buffer stateReadback = checkedBuffer(modelio->m_pAlloc->createBuffer(
        sizeof(EBState), VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT), "voxeleb/command.cpp:658");


    setting.energyFinalize = 0;
    modelio->energyIterations = 0;
    modelio->energyFinalized = false;
    modelio->energyStateCommitted = false;
    modelio->energyExceededMaximum = false;
    // 生理（生化）过程只在前 25 次迭代更新；之后冻结生理，仅迭代温度。
    // Stomatal state reacts to leaf-surface humidity outside the temperature
    // Newton step; later iterations solve temperature with physiology frozen.
    constexpr int physiologyIterations = 25;
    // 步骤 6：气动阻抗与 MOST 稳定度的初始状态。stability 表示是否启用 Monin-Obukhov 修正；
    // domainColumns = 水平格数（x×z），用于把全场显热换算为单位地面面积 [W m-2]；
    // airTemperatureK = Ta(°C)+273.15；inverseL 为场景 1/L [m-1]，每个节点从 0（中性）开始。
    // Aerodynamic resistances depend on meteorology, canopy structure, the
    // (frozen during EB) flow field and - with control.stabilityCorrection -
    // the scene Obukhov length, never on surface temperature directly: the
    // free-convection term is applied per state in evapo/budget. Neutral
    // runs evaluate them once per node; the MOST iteration re-evaluates
    // them whenever it moves 1/L.
    const bool stability = modelio->stabilityCorrection;
    // 限幅：至少 1 列，避免后面除零。
    const int domainColumns = std::max(1, modelio->setting.voxelSize.x * modelio->setting.voxelSize.z);
    const double airTemperatureK = modelio->meteo.Ta + 273.15;
    const bool urbanCanyon = static_cast<bool>(modelio->urbanCanyon);
    double inverseL = 0.0; // each node starts neutral (reproducible per node)
    // 2026-12-08 公式统一（规范 §1.3、§1.4、§1.6、§1.7）：
    //   - 场景 Deardorff w* 与场景平均显热（Yang kB⁻¹ 用）每个节点从 0 开始，随能量平衡迭代以 0.5 欠松弛更新，
    //     经 fluidParameters.unifiedExchange.x/y 传给着色器（U_eff = hypot(U, w*)，所有组分）；
    //   - λp、λf（Macdonald）与 FacetEB 共用工程值、几何推导、缺省回退三级解析；
    //   - 城市街谷：Macdonald d/z0 + Masson U_can（urban::macdonaldExchange，与 FacetEB 同一函数），路面系数 =
    //     ρcp/ra_road（对数律 + Kanda），墙/屋面 DOE-2 的 V = U_can / 屋顶风（urbanWinds.x/y）；原 Masson 中性
    //     交换（Rowley 11.8 + 4.2U、屋面 Masson 系数、街谷局地 w*）删除。
    const double rhoCpAir = nodeAirDensity(modelio->meteo) * 1004.0;
    const double airViscosity = stream::unified::airKinematicViscosity(airTemperatureK, double(modelio->meteo.p) * 100.0);
    modelio->sceneConvectiveVelocity = 0.0;
    modelio->sceneSensibleHeat = 0.0;
    {
        modelio->fluidParameters.unifiedExchange = {0.0f, 0.0f, static_cast<float>(modelio->urbanIndices.plan),
                                                    static_cast<float>(modelio->urbanIndices.frontal)};
        modelio->fluidParameters.urbanWinds = {0.0f, 0.0f, 0.0f, modelio->heatRoughnessKb};
        // 2026-12-09 方法选项（决定 #3、#6、#7）：x = urbanRoughnessMethod，y = canopyResistanceNetwork，
        // z = soilBottomBoundary（共用库编码 = GLSL UE_*），w 保留。
        modelio->fluidParameters.methodOptions = {static_cast<float>(modelio->urbanRoughnessMethod),
                                                  static_cast<float>(modelio->canopyResistanceNetwork),
                                                  static_cast<float>(modelio->soilBottomBoundary), 0.0f};
    }
    urban::Exchange urbanExchange;
    // 仅在街谷模式下由气象风和对流速度更新城市交换参数。
    const auto updateUrbanExchange = [&]() {
        if (!urbanCanyon) return;
        const double wind = stream::unified::effectiveWind(double(modelio->meteo.u), modelio->sceneConvectiveVelocity);
        // 2026-12-08 参数统一：街谷路面与增强风着色器使用相同的 kB⁻¹ 覆盖。
        urbanExchange = urban::macdonaldExchange(modelio->urbanCanyon, modelio->urbanIndices, modelio->meteo.z, wind, rhoCpAir,
                                                 stability ? inverseL : 0.0, airViscosity, modelio->heatRoughnessKb);
        modelio->fluidParameters.urbanExchange.x = 1.0f;
        modelio->fluidParameters.urbanExchange.y = static_cast<float>(urbanExchange.road);
        modelio->fluidParameters.urbanExchange.z = 0.0f;
        modelio->fluidParameters.urbanWinds.x = static_cast<float>(urbanExchange.canyonWind);
        modelio->fluidParameters.urbanWinds.y = static_cast<float>(urbanExchange.roofWind);
        modelio->fluidParameters.urbanWinds.z = static_cast<float>(urbanExchange.outlet);
    };
    if (urbanCanyon) {
        modelio->fluidParameters.urbanExchange.w = static_cast<float>(airTemperatureK);
        updateUrbanExchange();
        modelio->urbanConvectiveVelocity = 0.0;
    }
    uploadExchangeParameters(modelio);
    modelio->stabilityAvailable = false;
    modelio->stabilityAeroUpdates = 0;
    modelio->stabilityChange = 0.0;
    modelio->stabilitySensibleHeat = 0.0;
    // 局部函数：评估一次气动阻抗 raa。MOST 开启时先上传当前 1/L 并清零 EBState，
    // aero 着色器会累加地面列的 u* 与有效高度；读回后取地面列均值作为摩擦速度与 z-d。
    // 没有土壤/水体地面列时无法定义表面层，改回中性模式重算阻抗。
    const auto evaluateAerodynamics = [&]() {
        if (stability) {
            uploadStability(modelio, true, inverseL);
        }
        submit(modelio, VoxelEBStage::aero, voxelSize1D, std::nullopt, std::nullopt,
               stability ? stateReadback.buffer : VK_NULL_HANDLE);
        waitFence(modelio);
        if (!stability) return;
        ++modelio->stabilityAeroUpdates;
        EBState state{};
        readEnergyState(modelio, stateReadback, &state);
        int64_t ustarSum = 0, heightSum = 0;
        for (int bin = 0; bin < kEnergyStateBins; ++bin) {
            ustarSum += state.ustar[bin];
            heightSum += state.height[bin];
        }
        modelio->stabilityAvailable = state.groundCount > 0;
        if (modelio->stabilityAvailable) {
            modelio->frictionVelocity = 1.0e-4 * double(ustarSum) / state.groundCount;
            modelio->stabilityHeight = 0.01 * double(heightSum) / state.groundCount;
        } else {
            // No soil/water column to define a surface layer: run this node
            // exactly as the neutral model.
            uploadStability(modelio, false, 0.0);
            submit(modelio, VoxelEBStage::aero, voxelSize1D, std::nullopt, std::nullopt);
            waitFence(modelio);
        }
    };
    // 步骤 6.1：本节点的首次气动阻抗评估（中性或 1/L=0 起点）。
    evaluateAerodynamics();
    modelio->inverseObukhov = inverseL;
    // 船体水线接触：水温由上一节点继承，首个节点（shipWaterK ≤ 1 K 视为未设置）取气温。
    // Ship waterline contact: the water temperature carries over from the
    // previous node; the first node starts from its air temperature (also the
    // value used when the scene has no water).
    if (modelio->shipWaterline) {
        if (!(modelio->shipWaterK > 1.0)) modelio->shipWaterK = airTemperatureK;
        uploadShipWaterTemperature(modelio, modelio->shipWaterK);
    }
    // 稳定度判据采用绝对项加相对项：|Δ(z/L)| 的容差为 0.02 + 0.02·|z/L|。
    // |delta(z/L)| below which 1/L counts as converged.
    const auto stabilityTolerance = [](double zeta) { return 0.02 + 0.02 * std::abs(zeta); };
    // 2026-12-08 收敛控制（不改物理公式）：1/L 的显热容差 ΔH（W m-2，与 STREAM 的阵风显热容差 kGustTolerance 相同），
    // 以及 1/L 的自适应欠松弛（与 STREAM 相同：误差变号时系数减半、下限 0.02，同号时每步 ×1.1、上限 0.5）。
    constexpr double kStabilitySensibleTolerance = 1.0;
    constexpr double kStabilityRelax = 0.5, kStabilityRelaxMin = 0.02, kStabilityRelaxShrink = 0.5, kStabilityRelaxGrow = 1.1;
    double stabilityRelax = kStabilityRelax, previousStabilityError = 0.0;
    // 2026-12-08 收敛控制：1/L 括号法回退（与 STREAM pixeleb/energy.cpp 的 bracketFallback 同一做法）。开 MOST 且 50 次
    // 普通迭代内没有闭合的节点继续迭代至多 kBracketBudget×50 次：先在冻结的 1/L 下闭合温度与 w*（w*、场景 H 欠松弛 0.25），
    // 再按 target(1/L) − 1/L 的符号扩展 + 二分移动 1/L。普通迭代内闭合的节点不进入回退，结果逐位不变；关 MOST 的节点从不进入。
    constexpr int kNormalIterations = 50;
    constexpr int kBracketBudget = 8;           // × kNormalIterations（STREAM 同值）
    constexpr double kBracketDamping = 0.25;    // 回退中 w* 与场景 H 的欠松弛（STREAM 同值）
    constexpr int kBracketInnerLimit = 40;      // 冻结 1/L 下最多迭代次数；到限仍未闭合时按当前显热移动 1/L
    bool bracketMode = false;
    double bracketLow = std::numeric_limits<double>::quiet_NaN(), bracketHigh = bracketLow;
    int bracketExpansions = 0, bracketInner = 0;
    // 预留 MOST 的最大回退预算，是否实际进入仍在普通迭代末轮决定。
    const int iterationLimit = kNormalIterations * (stability ? 1 + kBracketBudget : 1);
    modelio->stabilityBracketIterations = 0;
    // 步骤 7：能量平衡主迭代，最多 50 次（开 MOST 且未闭合时再加括号法回退，见上）。每次：diffuseTIR（长波入射）→ bio（前 25 次）→ evapo
    // （H/LE/G 通量）→ 清零 EBState → budget（牛顿更新温度，并原子统计未收敛状态数）→ 可选的
    // 船体水温更新 / MOST 稳定度更新 → 收敛判断。收敛条件：迭代 ≥ 3 次（kiter ≥ 2）且
    // 未收敛状态数为 0（MOST 开启时还要求 1/L 收敛）。
    // 长波、生理、蒸散、收支之间没有主机决策。小/中场景合并为一次队列提交，
    // 各阶段之间仍有完整的 SSBO 屏障。大场景限制命令长度；逐阶段计时时保留单独提交。
    const bool batchEnergy = modelio->n_voxel <= 262144 && !voxelflags::passTimingEnabled() &&
        !stream_engine::environment("STREAM_ENGINE_VOXEL_SEPARATE_PASSES");
    // 录制一轮辐射、生理、蒸散和热收支；收尾轮只核验最终温度。
    const auto energyPasses = [&](int iteration, bool finalize) {
        VkCommandBuffer batch = VK_NULL_HANDLE;
        if (batchEnergy) {
            batch = modelio->m_genCmdBuf.createCommandBuffer();
            m_inFlight.push_back(batch);
        }
        // 单阶段模式逐次等待；批处理模式在 budget 读回统计时等待整批。
        const auto pass = [&](VoxelEBStage stage) {
            const bool budget = stage == VoxelEBStage::budget;
            submit(modelio, stage, voxelSize1D, std::nullopt, std::nullopt,
                   budget ? stateReadback.buffer : VK_NULL_HANDLE, batch);
            if (!batchEnergy || budget) waitFence(modelio);
        };
        if (!finalize) setting.energyIteration = iteration;
        pass(VoxelEBStage::diffuseTIR);
        if (iteration < physiologyIterations) {
            setting.energyIteration = iteration;
            pass(VoxelEBStage::bio);
        }
        pass(VoxelEBStage::evapo);
        setting.energyFinalize = finalize ? 1 : 0;
        pass(VoxelEBStage::budget);
    };
    const auto iterate = [&](int kiter) {
        energyPasses(kiter, false);
        modelio->energyIterations = kiter + 1;
        EBState state{};
        const bool updateMost = stability && modelio->stabilityAvailable;
        // 2026-12-08 公式统一：场景显热（w*、Yang kB⁻¹）每轮都要，所以每轮都读回 EBState。
        const uint32_t outside = readEnergyState(modelio, stateReadback, &state);
        int64_t sensibleSum = 0;
        for (int bin = 0; bin < kEnergyStateBins; ++bin) sensibleSum += state.sensible[bin];
        // Fluxes of this pass (evapo at the pre-update temperatures), per ground area.
        const double sceneSensible = 0.1 * double(sensibleSum) / domainColumns;
        // 7.4b 2026-12-08 公式统一（规范 §1.3）：场景 Deardorff w* = (g·zi·max(H, 0)/(ρ cp T))^⅓（zi = 1000 m，
        // 共用库 convectiveVelocity），0.5 欠松弛；|Δw*| ≤ 0.05 m/s 且 |ΔH| ≤ 5 W m-2 视为收敛。
        // 2026-12-08 收敛控制：|Δw*| 判据也可在显热空间满足——|max(H, 0) − H(w*)| ≤ ΔH（见 convectiveSensibleHeat）。
        // 只在开 MOST 时启用：关 MOST 的节点按原判据收敛，结果逐位不变。
        const double wTarget = stream::unified::convectiveVelocity(sceneSensible, nodeAirDensity(modelio->meteo), airTemperatureK);
        // 括号法回退阶段（见 kBracketBudget）按 2 倍容差判断 w* 与 1/L（与 STREAM 的验收容差相同）。
        const double exchangeFactor = stability && bracketMode ? 2.0 : 1.0;
        const bool exchangeConverged = (std::abs(wTarget - modelio->sceneConvectiveVelocity) <= 0.05 * exchangeFactor ||
                (stability && std::abs(std::max(sceneSensible, 0.0) - convectiveSensibleHeat(modelio->sceneConvectiveVelocity,
                    nodeAirDensity(modelio->meteo), airTemperatureK)) <= kStabilitySensibleTolerance * exchangeFactor)) &&
            std::abs(sceneSensible - modelio->sceneSensibleHeat) <= 5.0 * exchangeFactor;
        const double exchangeRelax = bracketMode ? kBracketDamping : 0.5;
        modelio->sceneConvectiveVelocity += exchangeRelax * (wTarget - modelio->sceneConvectiveVelocity);
        modelio->sceneSensibleHeat += exchangeRelax * (sceneSensible - modelio->sceneSensibleHeat);
        modelio->urbanConvectiveVelocity = modelio->sceneConvectiveVelocity;
        modelio->fluidParameters.unifiedExchange.x = static_cast<float>(modelio->sceneConvectiveVelocity);
        modelio->fluidParameters.unifiedExchange.y = static_cast<float>(modelio->sceneSensibleHeat);
        bool canyonConverged = true;
        if (urbanCanyon) {
            int64_t road = 0, conductanceOffset = 0, conductance = 0;
            for (int bin = 0; bin < kEnergyStateBins; ++bin) {
                road += state.urbanRoad[bin];
                conductanceOffset += state.urbanTemperature[bin];
                conductance += state.urbanHeat[bin];
            }
            // 2026-12-08 公式统一（规范 §1.7）：街谷气温由各面自己的系数闭合（路面 ρcp/ra_road，墙 DOE-2）：
            // A 以水平格面为单位；budget 给 Σ A_i g_i(T_i − T_a)（0.1）与 Σ A_i g_i（0.01）。
            const double sumG = 0.01 * double(conductance);
            const double sumGOffset = 0.1 * double(conductanceOffset);
            const float next = static_cast<float>(urban::canyonAirTemperature(urbanExchange.outlet,
                airTemperatureK, double(road), sumG, sumG * airTemperatureK + sumGOffset));
            canyonConverged = std::abs(next - modelio->fluidParameters.urbanExchange.w) <= 0.02f;
            modelio->fluidParameters.urbanExchange.w = next;
            updateUrbanExchange();
        }
        uploadExchangeParameters(modelio);
        // 7.5 船体水线：budget 把水体体元数与水温偏差（0.01 K 定点数）累计进 EBState，
        // 这里取均值累加到场景水温 shipWaterK，并上传给下一次迭代（语义见 budget.comp 文件头）。
        if (modelio->shipWaterline) {
            // Scene mean water temperature after this pass for the next one.
            if (state.waterCount > 0) {
                modelio->shipWaterVoxels = state.waterCount;
                modelio->shipWaterK += 0.01 * double(state.waterTemperature) / state.waterCount;
                uploadShipWaterTemperature(modelio, modelio->shipWaterK);
            }
        }
        // 7.6 MOST 稳定度更新：由本次 pass 的场景显热与 u* 求目标 1/L；判据见下，未收敛则 1/L 自适应欠松弛逼近目标
        // （2026-12-08 起与 STREAM、FacetEB 相同；原为固定 0.5）。1/L、w* 或场景 H 改变时重新评估气动阻抗。
        bool stabilityConverged = true;
        double desiredInverseL = inverseL;
        if (updateMost) {
            const double desired = desiredInverseObukhov(sceneSensible, modelio->frictionVelocity,
                                                         airTemperatureK, modelio->stabilityHeight,
                                                         nodeAirDensity(modelio->meteo));
            desiredInverseL = desired;
            const double height = modelio->stabilityHeight;
            modelio->stabilitySensibleHeat = sceneSensible;
            modelio->stabilityChange = std::abs(desired - inverseL) * height;
            // 收敛：原 ζ 判据（对限幅后的目标），或未限幅目标与当前 1/L 相差的显热不超过 ΔH（见 stabilitySensibleMismatch）。
            // 后者还要求 1/L 与 H 不矛盾：H·(1/L) ≤ 0（不动点上 1/L 与 −H 同号；允许 ΔH/4 的显热噪声），或近中性
            // |ζ| ≤ 0.1（ψ ≈ 0，符号无关）。否则 u* 很小时 H(1/L) ≈ 0，任何稳定的 1/L 都会“满足”显热判据，
            // 迭代可能停在错误的稳定支（实测 001-maize 示例早晨低风节点：H = +0.75 W m-2 却 ζ = +0.5）。
            const double signedSensible = inverseL >= 0.0 ? sceneSensible : -sceneSensible;
            const bool stabilitySignConsistent = signedSensible <= 0.25 * kStabilitySensibleTolerance * exchangeFactor ||
                std::abs(inverseL * height) <= 0.1;
            stabilityConverged = modelio->stabilityChange <= stabilityTolerance(desired * height) * exchangeFactor ||
                (stabilitySignConsistent &&
                 stabilitySensibleMismatch(sceneSensible, inverseL, modelio->frictionVelocity, airTemperatureK,
                                           nodeAirDensity(modelio->meteo)) <= kStabilitySensibleTolerance * exchangeFactor);
            if (!stabilityConverged && !bracketMode) {
                // 欠松弛不动点；误差变号（在稳定 / 不稳定两支之间来回）时减小松弛系数（与 STREAM 相同）。
                const double error = desired - inverseL;
                stabilityRelax = previousStabilityError * error < 0.0
                    ? std::max(kStabilityRelaxMin, stabilityRelax * kStabilityRelaxShrink)
                    : std::min(kStabilityRelax, stabilityRelax * kStabilityRelaxGrow);
                previousStabilityError = error;
                inverseL += stabilityRelax * error;
                modelio->inverseObukhov = inverseL;
            }
        }
        if (kiter >= 2 && outside == 0U && stabilityConverged && canyonConverged && exchangeConverged) return true;
        if (bracketMode) {
            // 括号法回退：冻结 1/L 直到温度、w*、街谷闭合（或冻结迭代达到上限），再按误差符号移动 1/L。
            ++modelio->stabilityBracketIterations;
            ++bracketInner;
            const bool innerClosed = (outside == 0U && exchangeConverged && canyonConverged) ||
                bracketInner >= kBracketInnerLimit;
            if (innerClosed && !stabilityConverged) {
                const double height = std::max(modelio->stabilityHeight, 0.1);
                const double error = desiredInverseL - inverseL;
                if (error > 0.0) bracketLow = inverseL; else bracketHigh = inverseL;
                double next;
                if (std::isfinite(bracketLow) && std::isfinite(bracketHigh)) next = 0.5 * (bracketLow + bracketHigh);
                else {
                    const double step = std::max(std::abs(error), 0.05 / height) *
                        static_cast<double>(1 << std::min(bracketExpansions++, 6));
                    next = std::clamp(inverseL + (error > 0.0 ? step : -step), -5.0 / height, 1.0 / height);
                }
                if (next == inverseL) return true;   // 已在 ζ 限幅处仍指向外侧：区间内无根
                inverseL = next;
                modelio->inverseObukhov = inverseL;
                bracketInner = 0;
                if (urbanCanyon) updateUrbanExchange();
                evaluateAerodynamics();
            } else if (!exchangeConverged || !canyonConverged) {
                if (urbanCanyon) updateUrbanExchange();
                evaluateAerodynamics();
            }
            return false;
        }
        if (!stabilityConverged || !exchangeConverged) {
            if (urbanCanyon) updateUrbanExchange();
            if (!stability) uploadExchangeParameters(modelio);
            evaluateAerodynamics();
        }
        if (kiter + 1 == kNormalIterations) {
            if (!updateMost) return true; // 无可用地面列时不消耗 MOST 预算。
            // 普通迭代预算用完仍未闭合：进入括号法回退（见上）。
            // 注（2026-12-14 实测复核 A9-1）：此处不能用 !stabilityConverged 门控——傍晚 H 过零时
            // 50 次处 1/L 可能瞬时落入近中性满足 stabilityConverged，但仍有数千体元未闭合（crop 节点 32）；
            // 括号法冻结 1/L 后温度场才能收敛，不可提前退出（crop-hapke 节点 36 在第 124 次闭合）。
            bracketMode = true;
            bracketInner = 0;
        }
        return false;
    };
    // 步骤 8：收尾。budget 最后一次更新了温度，因此用最终温度刷新长波/生理/通量，
    // 再以 energyFinalize=1 派发 budget（只写 G 并检查残差，不再更新温度），
    // 最后一次读回的 EBState.count 记为最终未收敛状态数。
    // budget updated temperature last. Refresh radiation, physiology and
    // exchange fluxes at that final temperature before advancing history.
    // The final budget dispatch checks residuals without another Newton
    // update. An invalid candidate restores its previous temperature.
    // 迭代停止也可能是限幅或预算用尽；只按终评的实际残差分级。
    physical_flow::couple(iterationLimit, iterate, [&] { energyPasses(modelio->energyIterations, true); });
    EBState finalState{};
    modelio->energyFinalUnconvergedStateCount = readEnergyState(modelio, stateReadback, &finalState);
    modelio->energyActiveVoxelCount = 0;
    modelio->energyFailedVoxelCount = 0;
    modelio->energyRetainedPreviousStateCount = finalState.retainedPreviousState;
    for (int bin = 0; bin < kEnergyStateBins; ++bin) {
        modelio->energyActiveVoxelCount += finalState.activeVoxels[bin];
        modelio->energyFailedVoxelCount += finalState.failedVoxels[bin];
    }
    modelio->energyFinalized = true;
    setting.energyFinalize = 0;
    modelio->m_pAlloc->destroy(stateReadback);
}


// 2026-12-16：runEB 的短波段（步骤 2–3，原样移出；runEB 以 diagnostics = true 调用，结果逐位不变）。
//   diagnostics = false（control.voxelSensitivity 重算短波）时不写散射诊断与 SHORTWAVE_SKIPPED 日志。
void Command::runShortwave(std::shared_ptr<VoxelebIO> &modelio, bool diagnostics) {
    using namespace stream_engine;
    const auto grid = voxellimits::dispatchGrid(modelio->m_physicalDevice, modelio->n_voxel, GROUP_SIZEX);
    const glm::ivec3 voxelSize1D(grid.x, 1, grid.z);
    auto & setting = modelio->setting;

    // 步骤 2：判定“无短波节点”：实测入射短波 Rin 不超过 1e-3 W m-2 且太阳天顶角 ≥ 90°
    // （无太阳角信息时按 180° 即夜间处理）。此类节点跳过 gap/直射/散射三类 pass，改为清零短波缓冲。
    // A node with the sun below the horizon and no measured shortwave has no
    // sunbeam and no sky VNIR source: the gap, direct and every scattering order
    // would accumulate exactly zero. Clearing those fields and skipping the three
    // passes is numerically identical to tracing them and removes the dominant
    // cost of night nodes.
    constexpr float kShortwaveFloor = 1.0e-3f;
    const float solarZenith = modelio->angles.empty() ? 180.0f : modelio->angles.front().sza;
    const bool noShortwaveNode = !(modelio->meteo.Rin > kShortwaveFloor) && solarZenith >= 90.0f;

    // 散射阶数上限：XML/JSON 读取处（fileio.cpp、fileio_json.cpp）已限定 shortwaveScatteringOrders 为 1~3，
    // 这里再做一次防御性检查，保证下面按阶累加的 orderMilliseconds（3 项）不会越界。
    if (modelio->shortwaveScatteringOrders < 1 || modelio->shortwaveScatteringOrders > 3)
        throw std::runtime_error("shortwaveScatteringOrders must be 1, 2 or 3");
    std::array<double, 3> orderMilliseconds{};
    std::array<ScatteringAggregate, 4> scatteringStats{};
    modelio->solarStats = SolarVisibilityStats{};
    modelio->solarBeamIrradiance = 0.0;
    if (noShortwaveNode) {
        const auto skipBegin = std::chrono::steady_clock::now();
        clearShortwaveFields(modelio);
        const double skipMs = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - skipBegin).count();
        if (diagnostics) writeScatteringStats(modelio, scatteringStats, skipMs, orderMilliseconds);
        if (diagnostics) std::cout << "SHORTWAVE_SKIPPED\tnode=" << modelio->k_node
                  << "\trin=" << modelio->meteo.Rin
                  << "\tsza=" << solarZenith << std::endl;
    } else {
    // 步骤 3.1：太阳可见度（gap 阶段）：先清零统计，派发后读回统计并换算束辐照度。
    resetSolarStats(modelio);
    submit(modelio, VoxelEBStage::gap, voxelSize1D, std::nullopt, std::nullopt);
    waitFence(modelio);
    modelio->solarStats = readSolarStats(modelio);
    modelio->solarBeamIrradiance = solarBeamNormalIrradiance(modelio);

    // 步骤 3.2：VNIR 直射短波吸收。
    submit(modelio, VoxelEBStage::directVNIR, voxelSize1D, std::nullopt, std::nullopt);
    waitFence(modelio);

    const auto shortwaveBegin = std::chrono::steady_clock::now();
    if (uint64_t(modelio->n_voxel) * 64 > UINT32_MAX) {
        throw std::runtime_error("VoxelEB: " + voxellimits::grouped(uint64_t(modelio->n_voxel))
            + " voxels exceed the 32-bit scattering diagnostic counters of one spectral group (at most "
            + voxellimits::grouped(UINT32_MAX / 64) + " voxels). Reduce the scene size.");
    }
    // 步骤 3.3：多次散射。scatteringStage 取值：0 清零漫射吸收累加量；1 追踪未碰撞天空场并缓存
    // 间隙透过率；4 复用缓存、仅按本组天空辐照缩放；2 构造第 order 阶散射源；3 追踪第 order 阶
    // 入射场并累计吸收（定义见 voxelrad_scattering_VNIR.comp 文件头）。
    setting.scatteringStage = 0;
    setting.scatteringOrders = modelio->shortwaveScatteringOrders;
    submit(modelio, VoxelEBStage::scatteringTrace, voxelSize1D, std::nullopt, std::nullopt);
    waitFence(modelio);
    // 按光谱分组循环 VNIR 波段下标 0..2000（共 2001 个，1 nm 间隔）；每组宽度为 n_jump（至少 1）。
    // 分组在下标 301 处强制断开，使 PAR（含 700 nm）落在同一积分域。
    // Each spectral group owns the entire directional field until all its
    // orders finish. Reusing two fields keeps memory independent of K.
    const int width = std::max(setting.n_jump, 1);
    bool skyTransmittanceReady = false;
    for (int first = 0; first < 2001;) {
        resetScatteringStats(modelio);
        int end = std::min(first + width, 2001);
        // PAR includes 700 nm: indices 0..300 form one integration domain.
        if (first < 301 && end > 301) end = 301;
        setting.scatteringBandStart = first;
        setting.scatteringBandEnd = end;
        // Stage 1 traces the spectrally neutral uncollided sky field once per
        // node and stores its gap transmittance; later groups (stage 4) only
        // rescale it by their sky irradiance instead of retracing 64 rays.
        setting.scatteringStage = skyTransmittanceReady ? 4 : 1;
        setting.scatteringOrder = 0;
        submit(modelio, VoxelEBStage::scatteringTrace, voxelSize1D, std::nullopt, std::nullopt);
        waitFence(modelio);
        skyTransmittanceReady = true;
        // 逐阶散射：先 stage 2 由上一阶入射场构造源，再 stage 3 追踪本阶入射场；
        // orderMilliseconds[order-1] 累加各阶耗时（诊断用，数组只有 3 项，对应最多 3 阶）。
        for (int order = 1; order <= modelio->shortwaveScatteringOrders; ++order) {
            const auto orderBegin = std::chrono::steady_clock::now();
            setting.scatteringOrder = order;
            setting.scatteringStage = 2;
            submit(modelio, VoxelEBStage::scatteringVNIR, voxelSize1D, std::nullopt, std::nullopt);
            waitFence(modelio);
            setting.scatteringStage = 3;
            submit(modelio, VoxelEBStage::scatteringTrace, voxelSize1D, std::nullopt, std::nullopt);
            waitFence(modelio);
            orderMilliseconds[order - 1] += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - orderBegin).count();
        }
        // 每组读回 GPU 统计并累加到 CPU 的 uint64/double 汇总中。
        // Reset/read per group so 2001-band jobs cannot wrap uint32 GPU
        // counters. The inexpensive 128-byte transfer feeds uint64 totals.
        // （计数器按光谱分组在 GPU 端清零，故每组读回一次；CPU 端用 64 位累加。）
        const auto groupStats = readScatteringStats(modelio);
        for (size_t index = 0; index < scatteringStats.size(); ++index) {
            auto& total = scatteringStats[index];
            const auto& value = groupStats[index];
            total.maxStepTruncations += value.maxStepTruncations;
            total.transmittanceStops += value.transmittanceStops;
            total.tracedRays += value.tracedRays;
            total.reserved += value.reserved;
            total.absorbedShortwave += value.absorbedShortwave;
            total.absorbedPar += value.absorbedPar;
            total.transmittanceResidual += value.transmittanceResidual;
            total.truncatedResidual += value.truncatedResidual;
        }
        first = end;
    }
    const double shortwaveMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - shortwaveBegin).count();
    // 步骤 3.4：写散射诊断文件并打印摘要。
    if (diagnostics) writeScatteringStats(modelio, scatteringStats, shortwaveMs, orderMilliseconds);
    }
}

// 2026-12-16：control.voxelSensitivity 的热启动迭代（见 command.h）。调用前 GPU 状态应为收敛态（温度、气孔状态等），
//   温度历史为上一节点（调用方从 runEB 提交前的快照恢复）。FluidParameters 里的 w*、场景显热、1/L、街谷气温保持
//   runEB 结束时的值（冻结）；气动阻抗按当前气象重算一次（风速、气温扰动由此进入）。
void Command::runEnergyFixed(std::shared_ptr<VoxelebIO> &modelio, int iterations) {
    using namespace stream_engine;
    modelio->m_currentSemaphore = 1;
    const auto grid = voxellimits::dispatchGrid(modelio->m_physicalDevice, modelio->n_voxel, GROUP_SIZEX);
    const glm::ivec3 voxelSize1D(grid.x, 1, grid.z);
    auto & setting = modelio->setting;
    nvvk::Buffer stateReadback = checkedBuffer(modelio->m_pAlloc->createBuffer(
        sizeof(EBState), VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT), "voxeleb/command.cpp:sensitivity");
    constexpr int physiologyIterations = 25;  // 与 runEB 相同
    setting.energyFinalize = 0;
    uploadExchangeParameters(modelio);
    submit(modelio, VoxelEBStage::directTIR, voxelSize1D, std::nullopt, std::nullopt);
    waitFence(modelio);
    submit(modelio, VoxelEBStage::aero, voxelSize1D, std::nullopt, std::nullopt, stateReadback.buffer);
    waitFence(modelio);
    // 固定交换条件下推进扰动解，最后一轮仅刷新通量并读取残差。
    const auto passes = [&](int iteration, bool finalize) {
        if (!finalize) setting.energyIteration = iteration;
        submit(modelio, VoxelEBStage::diffuseTIR, voxelSize1D, std::nullopt, std::nullopt);
        waitFence(modelio);
        if (iteration < physiologyIterations) {
            setting.energyIteration = iteration;
            submit(modelio, VoxelEBStage::bio, voxelSize1D, std::nullopt, std::nullopt);
            waitFence(modelio);
        }
        submit(modelio, VoxelEBStage::evapo, voxelSize1D, std::nullopt, std::nullopt);
        waitFence(modelio);
        setting.energyFinalize = finalize ? 1 : 0;
        submit(modelio, VoxelEBStage::budget, voxelSize1D, std::nullopt, std::nullopt, stateReadback.buffer);
        waitFence(modelio);
    };
    physical_flow::couple(iterations,
        [&](int i) { passes(i, false); return false; },
        [&] { passes(iterations, true); });
    setting.energyFinalize = 0;
    modelio->m_pAlloc->destroy(stateReadback);
}

// 2026-12-16：只提交温度历史（runEB 第 9 步）。
void Command::commitHistory(std::shared_ptr<VoxelebIO> &modelio) {
    const auto grid = voxellimits::dispatchGrid(modelio->m_physicalDevice, modelio->n_voxel, GROUP_SIZEX);
    submit(modelio, VoxelEBStage::updateTp, glm::ivec3(grid.x, 1, grid.z), std::nullopt, std::nullopt);
    waitFence(modelio);
}

// 模块 D：runRT —— 传感器成像。按图像尺寸二维派发 out 阶段（voxelrad_image.comp），
// 每线程一个像素；依赖 runEB 已得到的温度/日照/漫射场。返回 true。
bool Command::runRT(std::shared_ptr<VoxelebIO> &modelio){

    modelio->m_currentSemaphore = 1;

    glm::ivec3 voxelSize2D = glm::ivec3((modelio->setting.imageSize.x + (GROUP_SIZEXY - 1)) / GROUP_SIZEXY,
                                        (modelio->setting.imageSize.y + (GROUP_SIZEXY - 1)) / GROUP_SIZEXY, 1);
    auto & descSet = modelio->m_descSet;
    auto & setting = modelio->setting;


    //--------------------------------------------------

//    nvmath::vec3i size = nvmath::vec3i((m_setting.size.x + (GROUP_SIZEXY - 1)) / GROUP_SIZEXY,
//                                       (m_setting.size.y + (GROUP_SIZEXY - 1)) / GROUP_SIZEXY, 1);

    submit(modelio, VoxelEBStage::out, voxelSize2D, std::nullopt, std::nullopt);
    waitFence(modelio);



    return true;
}

// 模块 E：runFluid —— 运行 iterations 步 LBM 流体求解（fluidLbm + fluidCommit 交替）。
// 输入：iterations；流体未启用、网格为空或 iterations ≤ 0 时直接返回 true。
// 说明：每 32 步合并为一个命令缓冲提交一次并等待，既避免 Windows GPU 看门狗超时，
//       又避免每步一次提交与 fence 等待；步间用计算→计算的内存屏障保证可见性。
bool Command::runFluid(std::shared_ptr<VoxelebIO> &modelio, int iterations)
{
    if (!modelio->fluid.enabled || modelio->fluidCellCount == 0 || iterations <= 0) return true;
    const auto grid = voxellimits::dispatchGrid(modelio->m_physicalDevice, modelio->fluidCellCount, GROUP_SIZEX);
    const glm::ivec3 dispatch(grid.x, 1, grid.z);

    // Keep command buffers short enough for Windows' GPU watchdog while
    // avoiding a queue submission and fence wait for every LBM pass.
    // 每批 32 步：原注释说明这样既不超过 Windows GPU 看门狗限制，又省去每步一次提交与等待。
    constexpr int iterationsPerBatch = 32;
    // 2026-12-30 增强流体风：分布函数在 A/B 间交替读写（push constant energyIteration 传奇偶），省去每步整体复制；
    // 参考层动量借用 EBState 的城市累加槽，开始前清零，避免带入上一节点能量平衡的统计。
    const bool enhanced = modelio->fluid.enhanced;
    auto fluidSetting = modelio->setting;
    nvvk::CommandPool commandPool(modelio->m_device, modelio->m_queueIndex);
    for (int first = 0; first < iterations; first += iterationsPerBatch) {
        // 步骤：每批录入 batchSize 步 [fluidLbm → 屏障 → fluidCommit → 屏障]，结束后提交并等待。
        const int batchSize = std::min(iterationsPerBatch, iterations - first);
        VkCommandBuffer command = commandPool.createCommandBuffer();
        VkMemoryBarrier memoryBarrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        memoryBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        memoryBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        if (enhanced && first == 0)
            vkCmdFillBuffer(command, modelio->m_voxelio->m_pStateBuffer->buffer, 0, sizeof(EBState), 0);

        // 首个 LBM 派发也必须看到上一批或前一时次的流体与温度写入。
        memoryBarrier.srcAccessMask |= VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
        memoryBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        for (int iteration = 0; iteration < batchSize; ++iteration) {
            if (enhanced) fluidSetting.energyIteration = static_cast<int>(modelio->fluidStep++ & 1U);
            recordCommandBuffer(command, modelio->m_descSet, modelio->m_pipelineLayout,
                                modelio->m_pipelines[VoxelEBStage::fluidLbm], fluidSetting);
            vkCmdDispatch(command, dispatch.x, dispatch.y, dispatch.z);
            vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                 1, &memoryBarrier, 0, nullptr, 0, nullptr);

            recordCommandBuffer(command, modelio->m_descSet, modelio->m_pipelineLayout,
                                modelio->m_pipelines[VoxelEBStage::fluidCommit], fluidSetting);
            vkCmdDispatch(command, dispatch.x, dispatch.y, dispatch.z);
            vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                 1, &memoryBarrier, 0, nullptr, 0, nullptr);
        }

        vkCheck(vkEndCommandBuffer(command), "VoxelEB fluid vkEndCommandBuffer");
        VkSubmitInfo submitInfo{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submitInfo.commandBufferCount = 1;
        submitInfo.pCommandBuffers = &command;
        vkCheck(vkQueueSubmit(modelio->m_queue, 1, &submitInfo, modelio->m_fence), "VoxelEB fluid vkQueueSubmit");
        waitFence(modelio);
    }
    return true;
}

//bool Command::run(std::shared_ptr<VoxelebIO> &modelio){
//
//    modelio->m_currentSemaphore = 1;
//
//    glm::ivec3 voxelSize1D = glm::ivec3((modelio->n_voxel + (GROUP_SIZEX - 1)) / GROUP_SIZEX, 1, 1);
//    auto & descSet = modelio->m_descSet;
//    auto & setting = modelio->setting;
//
//
//    auto & piplineLayout_rt = modelio->m_pipelineLayout_rt;
//    auto & piplines_rt = modelio->m_pipelines_rt;
//    auto & piplineLayout_eb = modelio->m_pipelineLayout_eb;
//    auto & piplines_eb = modelio->m_pipelines_eb;
//    auto & piplineLayout_et = modelio->m_pipelineLayout_et;
//    auto & piplines_et = modelio->m_pipelines_et;
//    auto & piplineLayout_bio = modelio->m_pipelineLayout_bio;
//    auto & pipline_bio = modelio->m_pipeline_bio;
//    auto & piplineLayout_aero = modelio->m_pipelineLayout_aero;
//    auto & pipline_aero = modelio->m_pipeline_aero;
//    //--------------------------------------------------
//
//    int stageInt = 0;
//
//    stageInt = (int)VoxelRadStage::gap;
//    submit(modelio, voxelSize1D,descSet,piplineLayout_rt,piplines_rt[stageInt],setting,nullptr, nullptr);
//    waitFence(modelio);
//
//    stageInt = (int)VoxelRadStage::directVNIR;
//    submit(modelio, voxelSize1D,descSet,piplineLayout_rt,piplines_rt[stageInt],setting,nullptr, nullptr);
//    waitFence(modelio);
//
//    stageInt = (int)VoxelRadStage::diffuseVNIR;
//    submit(modelio, voxelSize1D,descSet,piplineLayout_rt,piplines_rt[stageInt],setting,nullptr, nullptr);
//    waitFence(modelio);
//
//
//
//
//    //--------------------------------------------------
//
//
//    submit(modelio, voxelSize1D,descSet,piplineLayout_bio,pipline_bio,setting,nullptr, nullptr);
//    waitFence(modelio);
//
//    //--------------------------------------------------
//
//    submit(modelio, voxelSize1D,descSet,piplineLayout_aero,pipline_aero,setting,nullptr, nullptr);
//    waitFence(modelio);
//
//
//    //--------------------------------------------------
//
//
//    stageInt = (int)ETStage::evapo;
//    submit(modelio, voxelSize1D,descSet,piplineLayout_et,piplines_et[stageInt],setting,nullptr, nullptr);
//    waitFence(modelio);
//
//    //--------------------------------------------------
//
//    stageInt = (int)EBStage::budget;
//    submit(modelio, voxelSize1D,descSet,piplineLayout_eb,piplines_eb[stageInt],setting,nullptr, nullptr);
//    waitFence(modelio);
//
//
//    //--------------------------------------------------
//
//
//
//
//
//    return true;
//}


// 模块 F：submit —— 录制并提交单个阶段：全局内存屏障 → 绑定管线/描述符/push constant →
// vkCmdDispatch → 提交（带 m_fence，调用者随后须 waitFence）。
// 输入：stage（选择 m_pipelines[stage]）、dispatchSize（工作组数）；push constant 取
//       modelio->setting 的当前值（按值拷贝，所以改 setting 后须重新 submit 才生效）。
// 说明：inSemaphores/outSemaphore 参数目前未使用（等待/信号语句已被注释掉）。
//       环境变量 STREAM_ENGINE_GPU_DIAGNOSTICS 存在时打印每个阶段号。
void Command::submit(std::shared_ptr<VoxelebIO> &modelio, VoxelEBStage stage, glm::ivec3 dispatchSize,
                     const std::optional<std::vector<VkSemaphore>> &inSemaphores, const std::optional<VkSemaphore> &outSemaphore,
                     VkBuffer stateReadback, VkCommandBuffer batch)
{

    auto & descSet = modelio->m_descSet;
    auto & setting = modelio->setting;
    auto & pipelineLayout = modelio->m_pipelineLayout;
    // 步骤 1：取出本阶段的管线（m_pipelines 为 std::map，operator[] 对未创建的阶段会得到空句柄）。
    auto & pipeline = modelio->m_pipelines[stage];
    if (stream_engine::environment("STREAM_ENGINE_GPU_DIAGNOSTICS")) std::cout << "GPU_STAGE\t" << static_cast<int>(stage) << std::endl;
    if (voxelflags::passTimingEnabled()) {
        passTiming().pendingStage = stage == VoxelEBStage::scatteringTrace && setting.scatteringStage >= 1 && setting.scatteringStage <= 4 ? 14 + setting.scatteringStage : static_cast<int>(stage);
        passTiming().start = std::chrono::steady_clock::now();
    }


    auto & m_currentSemaphore = modelio->m_currentSemaphore;
    VkCommandBuffer cmdBuf = batch;
    if (cmdBuf == VK_NULL_HANDLE) {
        cmdBuf = modelio->m_genCmdBuf.createCommandBuffer();
        m_inFlight.push_back(cmdBuf);
    }
    if (stateReadback != VK_NULL_HANDLE) {
        VkMemoryBarrier reset{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        reset.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        reset.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cmdBuf, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &reset, 0, nullptr, 0, nullptr);
        vkCmdFillBuffer(cmdBuf, modelio->m_voxelio->m_pStateBuffer->buffer, 0, sizeof(EBState), 0);
    }
    // 步骤 2：派发前的全局内存屏障（上一个阶段的着色器/传输写 → 本阶段读写）。
    // Queue/fence completion alone does not make previous SSBO writes visible
    // to this dispatch. This also orders the previous scattering pass globally.
    VkMemoryBarrier memoryBarrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    memoryBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    memoryBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_UNIFORM_READ_BIT;
    vkCmdPipelineBarrier(cmdBuf, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
    // Dispatching the shader only for the other;
    recordCommandBuffer(cmdBuf, descSet, pipelineLayout, pipeline, setting );
    // 步骤 3：绑定并派发；push constant 在录制时按值拷贝进命令缓冲。
    vkCmdDispatch(cmdBuf, dispatchSize.x, dispatchSize.y, dispatchSize.z);
    if (stateReadback != VK_NULL_HANDLE) recordStateCopy(cmdBuf, modelio, stateReadback);
    if (batch != VK_NULL_HANDLE && stage != VoxelEBStage::budget) return;

    auto & semaphores = modelio->m_semaphores;
    // new semaphores
    std::array<VkPipelineStageFlags, 1> waitStages{VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT};
    VkSubmitInfo submitInfoCompute{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submitInfoCompute.commandBufferCount = 1;
    submitInfoCompute.pCommandBuffers = &cmdBuf;
//    submitInfoCompute.waitSemaphoreCount =  static_cast<uint32_t>(1);
//    submitInfoCompute.pWaitSemaphores =  inSemaphores.has_value() ? inSemaphores->data() : &semaphores[m_currentSemaphore-1];
//    submitInfoCompute.pWaitDstStageMask = waitStages.data();
//    submitInfoCompute.signalSemaphoreCount = 1;
//    submitInfoCompute.pSignalSemaphores = outSemaphore.has_value() ? &outSemaphore.value() : & semaphores[m_currentSemaphore];


    vkCheck(vkEndCommandBuffer(cmdBuf), "voxeleb vkEndCommandBuffer");
    // 步骤 4：提交到队列并用 m_fence 通知完成（调用者须 waitFence）。
    vkCheck(vkQueueSubmit( modelio->m_queue, 1, &submitInfoCompute,  modelio->m_fence), "VoxelEB vkQueueSubmit");
    m_currentSemaphore++;
}


//void Command::submit(std::shared_ptr<VoxelebIO> &modelio,glm::ivec3 dispatchSize,
//                     VkDescriptorSet descSet, VkPipelineLayout pipelineLayout,
//                     VkPipeline pipeline, VoxelLstSetting setting,
//                     const std::optional<VkSemaphore> &inSemaphore, const std::optional<VkSemaphore> &outSemaphore)
//{
//    auto & m_currentSemaphore = modelio->m_currentSemaphore;
//    // Preparing for the compute shader
//    VkCommandBuffer cmdBuf = modelio->m_genCmdBuf.createCommandBuffer();
//
////    VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
////    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
////    vkBeginCommandBuffer(cmdBuf, &beginInfo);
//
//    // Dispatching the shader only for the other;
//    recordCommandBuffer(cmdBuf, descSet, pipelineLayout, pipeline, setting );
//    vkCmdDispatch(cmdBuf, dispatchSize.x, dispatchSize.y, dispatchSize.z);
//
//    // new semaphores
//    std::array<VkPipelineStageFlags, 1> waitStages{VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT};
//    VkSubmitInfo submitInfoCompute{VK_STRUCTURE_TYPE_SUBMIT_INFO};
//    submitInfoCompute.waitSemaphoreCount =  static_cast<uint32_t>(1);
//    submitInfoCompute.pWaitSemaphores =  inSemaphore.has_value() ? &inSemaphore.value() : & modelio->m_semaphores[m_currentSemaphore - 1];
//    submitInfoCompute.pWaitDstStageMask = waitStages.data();
//    submitInfoCompute.commandBufferCount = 1;
//    submitInfoCompute.pCommandBuffers = &cmdBuf;
//    submitInfoCompute.signalSemaphoreCount = 1;
//    submitInfoCompute.pSignalSemaphores = outSemaphore.has_value() ? &outSemaphore.value() : & modelio->m_semaphores[m_currentSemaphore];
//
//
//
//    // old using only fense
////    const VkPipelineStageFlags waitStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
////    VkSubmitInfo submitInfo{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
////    submitInfo.pWaitDstStageMask = &waitStageMask;
////    submitInfo.pCommandBuffers = &cmdBuf;
////    submitInfo.commandBufferCount = 1;
//
//    vkEndCommandBuffer(cmdBuf);
//    vkQueueSubmit( modelio->m_queue, 1, &submitInfoCompute,  modelio->m_fence);
//    m_currentSemaphore++;
//}

//void Command::recordCommandBuffer(VkCommandBuffer cmdBuf, VkDescriptorSet descSet, VkPipelineLayout pipelineLayout,
//                     std::map<VoxelEBStage, VkPipeline> pipelines, VoxelEBStage stage, VoxelLstSetting setting)
//{
//    vkCmdBindPipeline(cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines[stage]);
//    vkCmdBindDescriptorSets(cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0,
//                            static_cast<uint32_t>(1), &descSet, 0, nullptr);
//    // Sending the push constant information
//    vkCmdPushConstants(cmdBuf, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(VoxelLstSetting), &setting);
//}

// 作用：向命令缓冲录入“绑定计算管线 + 绑定描述符集 + 推送 VoxelLstSetting 常量”三步；
//       push constant 大小为 sizeof(VoxelLstSetting)（128 字节，与 pipeline.cpp 的范围一致）。
void Command::recordCommandBuffer(VkCommandBuffer cmdBuf, VkDescriptorSet descSet, VkPipelineLayout pipelineLayout,
                                  VkPipeline pipeline,  VoxelLstSetting setting)
{
    vkCmdBindPipeline(cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0,
                            static_cast<uint32_t>(1), &descSet, 0, nullptr);
    // Sending the push constant information
    vkCmdPushConstants(cmdBuf, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(VoxelLstSetting), &setting);
}



// 作用：等待 fence 完成（无超时），复位 fence 并释放已完成的命令缓冲 m_inFlight。
//       等待失败抛 std::runtime_error（通常是 GPU 设备丢失/超时）。
void Command::waitFence(std::shared_ptr<VoxelebIO> &modelio)
{
    const VkResult result = vkWaitForFences(modelio->m_device, 1, &(modelio->m_fence), VK_TRUE, UINT64_MAX);
    vkCheck(result, "VoxelEB GPU execution");
    if (voxelflags::passTimingEnabled() && passTiming().pendingStage >= 0) {
        PassTiming& timing = passTiming();
        const double elapsed = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - timing.start).count();
        timing.milliseconds[timing.pendingStage] += elapsed;
        if (timing.calls[timing.pendingStage] == 0 || elapsed < timing.minimum[timing.pendingStage])
            timing.minimum[timing.pendingStage] = elapsed;
        ++timing.calls[timing.pendingStage];
        timing.pendingStage = -1;
    }
    vkCheck(vkResetFences(modelio->m_device, 1, &modelio->m_fence), "voxeleb vkResetFences");
    modelio->m_genCmdBuf.destroy(m_inFlight);
    m_inFlight.clear();
}


// 作用：销毁 fence 与信号量；若仍有未释放的命令缓冲，先 vkDeviceWaitIdle 再释放。
void Command::destroy(std::shared_ptr<VoxelebIO> &modelio) {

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
