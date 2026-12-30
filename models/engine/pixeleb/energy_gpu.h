// ==========================================================================
// 文件：energy_gpu.h
// 功能：像元 EB 的 GPU 执行器（2026-12-11 起，像元引擎完整 GPU 版本；2026-12-12 改单精度）：每个时次一次（分批）dispatch，
//   求一个场景所有 GPU 像元的四组分能量平衡（shared/shader/stream/pixel_energy.comp → 单源核 pixel_energy.h，
//   与 CPU 回退同一份源码，GPU 以 float 实例化）。
// 用法：allocate(count) → 写 surface(i)、state(i)（初始状态）→ 每个时次写 node(i) 后 step(dt, intervals) → 读 diagnostic(i)、
//   state(i)。缓冲是 host-visible 映射内存，状态在各时次之间留在原处（不来回拷贝）。
// 约定：dt 与 Surface 方法的间隔表对一个时次的所有像元相同；故障注入 STREAM_ENGINE_PIXEL_EB_GPU_FAIL=<k>（第 k 次 step 抛出）；
//   分批大小 STREAM_ENGINE_PIXEL_EB_GPU_BATCH（缺省 262144，限制单次 dispatch 的时长）。失败时抛 std::runtime_error，调用方回退 CPU。
// ==========================================================================
#pragma once

#include "../shared/imaging/physics/pixel_kernels.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace stream {

constexpr int kEnergySurfaceFloats = 55;  // 51–54: ground roughness, boundary kB, unstable/stable canopy path
constexpr int kEnergyNodeFloats = 41;  // 38 土壤面积比、39 本时次是否求解（0 跳过）、40 长波方式（0 hom3 / 土壤，1 线性算子）
// GPU 状态的土壤热历史长度（pixel_energy.comp 的 PXE_HISTORY；C++ 实例化的上限更大，见 pixel_kernels.h）。
constexpr int kGpuHistory = 24;
constexpr int kMeteoStaticFloats = 24;
constexpr int kMeteoSharedFloats = 32;
constexpr int kMeteoOutputFloats = 4;
constexpr int kEnergyStateFloats = 94;
constexpr int kEnergyDiagFloats = 24;

// 单源核结构 ↔ GPU 记录（float；布局与 pixel_energy.comp 的 load / store 一一对应）。
void packEnergySurface(const pxd::PxeSurface& s, float* out);
// 时次记录：强迫、短波、天顶角、受光、长波算子、土壤面积比；o[39] = 1（求解），o[40] = 0（hom3）；dt 与间隔表另传。
void packEnergyNode(const pxd::PxeNode& node, float* out);
// 解包（影子校验 STREAM_PIXELEB_VALIDATE：把 GPU 的输入记录还原成 double，在 CPU 上用同一份单源核求解对照）。
// 节点记录不含 dt 与间隔表（场景共用），调用方补上；longwaveMode 取记录第 40 项。
void unpackEnergySurface(const float* in, pxd::PxeSurface& s);
void unpackEnergyNode(const float* in, pxd::PxeNode& node, int& longwaveMode);
void packEnergyState(const pxd::PxeState& s, float* out);
void unpackEnergyState(const float* in, pxd::PxeState& s);
pxd::PxeDiagnostics unpackEnergyDiagnostics(const float* in);

constexpr int kUrbanNodeFloats = 122;
constexpr int kUrbanStateFloats = 10;
constexpr int kUrbanResultFloats = 12;
void packUrbanNode(const pxd::PxeUrbanNode& u, float* out);
void unpackUrbanNode(const float* in, pxd::PxeUrbanNode& u);
void packUrbanState(const pxd::PxeUrbanState& s, float* out);
void unpackUrbanState(const float* in, pxd::PxeUrbanState& s);
pxd::PxeUrbanResult unpackUrbanResult(const float* in);

class PixelEnergyGpu {
public:
    PixelEnergyGpu();
    ~PixelEnergyGpu();
    const std::string& deviceName() const;
    // 大场景分块（2026-12-12，方案步 7）：像元槽按块存放（每块的缓冲不超过一个存储缓冲的上限，STREAM_ENGINE_PIXEL_EB_GPU_CHUNK
    // 可设更小的块做测试），按槽号取记录；每次 dispatch 前绑定该块的缓冲。
    void allocate(std::size_t count);
    std::size_t count() const;
    std::size_t chunks() const;
    float* surface(std::size_t slot);           // [50]
    float* node(std::size_t slot);              // [41]
    float* state(std::size_t slot);             // [94]（显存，CPU 只写；求解后的四组分温度见 diagnostic(slot) 第 18–21 项）
    const float* diagnostic(std::size_t slot) const;  // [24]
    void step(double dtSeconds, const pxd::PxeIntervals& intervals);
    std::size_t deferredPixels() const;  // 上一个时次第二遍（长尾）的像元数

    // 前置计算（2026-12-12，方案步 6）：逐光谱组的短波吸收在 GPU 上算（pixel_energy_prep.comp → pixel_shortwave.h）。
    // setPrepTables 在 allocate 之后调用一次（太阳分组 [3][组]、叶片 [键][2][组]、土壤 [条][组]、像元静态 [n][18]、
    // 节点表 [2n][34]、锥形表 [形][225]）；每个时次 CPU 写 prepJob(i)（[n][8]：方式 0 跳过 / 1 组分 / 2 锥群、短波、散射份额、
    // 天顶角、方位角、受光、垄行走向）后 prepare()，它把短波写进 node(i) 的第 6–15 项（统计锥还有 18–38、40），再 step()。
    void setPrepTables(const std::vector<float>& sun, int bins, double directTotal, double diffuseTotal, const std::vector<float>& leaf,
                       const std::vector<float>& soil, const std::vector<float>& slots, const std::vector<float>& nodeTable,
                       const std::vector<float>& shapes);
    float* prepJob(std::size_t slot);  // [8]
    void prepare();
    // 气象前置（方案步 6，pixel_energy_meteo.comp）：setMeteoStatic 在 allocate 之后调用一次（像元静态 [n][kMeteoStaticFloats]、
    // 初始“仍在行进”[n]）；每个时次 CPU 写 meteoFrames(floats)（[7 变量][2][格点]）与 meteoShared()（kMeteoSharedFloats 个按时刻量），
    // runMeteo() 写时次记录的强迫、射束天顶角、受光、求解标志与短波作业；meteoOutput(i) 为 [是否求解、水平漫射份额、DNI 上限、仍在行进]。
    void setMeteoStatic(const std::vector<float>& table, const std::vector<float>& marching);
    float* meteoFrames(std::size_t floats);
    float* meteoShared();
    void runMeteo();
    const float* meteoOutput(std::size_t slot) const;
    // 输出整体拷回主机（[n][kMeteoOutputFloats]）。输出缓冲在显存里（GPU 写主机缓存内存很慢），CPU 逐项读也慢，一次连续拷贝。
    void copyMeteoOutputs(std::vector<float>& out) const;

    // 城市像元（2026-12-12）：每个时次 CPU 写 urbanNodes()（packUrbanNode）与 urbanStates()（进入时的状态），stepUrban() 后读
    // urbanStates()（本时次温度、1/L、阵风显热）与 urbanResults()，热状态提交在 CPU（commitUrbanState）。
    void allocateUrban(std::size_t count);
    std::size_t urbanCount() const;
    float* urbanSurfaces();
    float* urbanNodes();
    float* urbanStates();
    const float* urbanResults() const;
    void stepUrban(std::size_t count);

private:
    class Implementation;
    std::unique_ptr<Implementation> m_impl;
};

}  // namespace stream
