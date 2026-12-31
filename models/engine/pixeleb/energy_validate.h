// ==========================================================================
// 文件：energy_validate.h
// 功能：像元 EB 的 GPU 影子校验（方案步 5 的 STREAM_PIXELEB_VALIDATE，2026-12-12）。
//   1 = 单节点：每个时次在 GPU 求解前保存一批像元（均匀抽样，缺省 20000 个，STREAM_PIXELEB_VALIDATE_SAMPLES 可改）的输入记录
//       （地表、时次记录、进入时的状态），GPU 求完后把同一份输入还原成 double，在 CPU 上用同一份单源核（pxd）求解，
//       比较组分温度、显热、潜热与收敛标志——只含单精度与分支差异，不含跨时次累积。
//   2 = 单节点 + 累积：GPU 整次求完后再用 CPU 完整重算一遍，比较过境时刻的四组分温度（跨时次累积后的差异）。
//   验收：收敛标志一致率 ≥ 99.5%；两侧都收敛的像元中，任一组分 |ΔT| > 0.05 K 或 max(|ΔH|, |ΔLE|) > 1 W m-2
//   分别计数，两项各自的超线比例均须 ≤ 1%。累积对照只比较温度，另查有效掩膜是否一致。
//   超出时写 warning（健壮优先：不改结果、不中止）。
// ==========================================================================
#pragma once

#include "energy_gpu.h"

#include <array>
#include <string>
#include <vector>

namespace stream {

// 0 关，1 单节点，2 单节点 + 累积（环境变量 STREAM_PIXELEB_VALIDATE）。
int energyShadowMode();

// 一组对照的统计（单节点或累积）。
struct ShadowStatistics {
    long long samples = 0;          // 参与比较的像元（时次）
    long long flagAgree = 0;        // 收敛标志一致
    long long bothConverged = 0;
    long long overTemperature = 0;  // 两侧收敛且 |ΔT| > 0.05 K（任一组分）
    long long overFlux = 0;         // 两侧收敛且 |ΔH| 或 |ΔLE| > 1 W m-2
    bool flags = true;              // 比较了收敛标志（累积对照没有标志）
    std::vector<double> temperature;  // 两侧收敛时各组分 |ΔT|
    std::vector<double> flux;         // 两侧收敛时 max(|ΔH|, |ΔLE|)
    void merge(const ShadowStatistics& other);
    // 一行中文摘要（样本、一致率、|ΔT| 中位 / p99 / p99.9 / 最大、超出验收线的比例）。
    std::string describe() const;
    // 是否满足方案的验收线（一致率 ≥ 99.5%，超出 0.05 K / 1 W m-2 的像元 ≤ 1%）。
    bool accepted() const;
};

// 单节点影子校验：capture 在 GPU 求解前（短波前置之后）调用，compare 在求解后调用。
class EnergyShadow {
public:
    explicit EnergyShadow(std::size_t sampleLimit);
    void captureFour(PixelEnergyGpu& gpu, std::size_t slots);
    // reference 非空时另算参照：同一输入、CPU double、气温乘 (1 + 2⁻²⁴)（一个 float ulp）的自身差异——
    // 求解器在收敛容差内对微小扰动的敏感度，用来判断 GPU 差异是单精度误差还是容差内的不同落点。
    ShadowStatistics compareFour(PixelEnergyGpu& gpu, double dt, const pxd::PxeIntervals& intervals, ShadowStatistics* reference = nullptr);
    void captureUrban(PixelEnergyGpu& gpu, std::size_t records);
    ShadowStatistics compareUrban(PixelEnergyGpu& gpu);

private:
    std::size_t limit_;
    std::vector<std::size_t> fourSlots_, urbanSlots_;
    std::vector<float> fourSurface_, fourNode_, fourState_;
    std::vector<float> urbanSurface_, urbanNode_, urbanState_;
};

// 累积对照：两份四组分温度（过境时刻，每波段 [像元]），NaN 掩膜不一致的像元单独计数。
ShadowStatistics compareComponentTemperatures(const std::array<std::vector<float>, 4>& gpu, const std::array<std::vector<float>, 4>& cpu,
                                              long long& maskMismatch);

}  // namespace stream
