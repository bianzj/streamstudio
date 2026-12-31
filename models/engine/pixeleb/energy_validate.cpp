// ==========================================================================
// 文件：energy_validate.cpp
// 功能：像元 EB 的 GPU 影子校验（声明与约定见 energy_validate.h）。
// ==========================================================================
#include "energy_validate.h"

#include "../shared/io/engine_environment.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace stream {
namespace {

#ifdef _OPENMP
// 按 OpenMP 最大线程数预留各线程独立的误差统计区。
int omp_threads() { return omp_get_max_threads(); }
// 取当前线程编号，避免并行累加写入同一组统计量。
int omp_thread() { return omp_get_thread_num(); }
#else
// 串行构建只需一份误差统计区。
int omp_threads() { return 1; }
// 串行比较统一写入第零组统计量。
int omp_thread() { return 0; }
#endif

constexpr double kTemperatureLine = 0.05;  // K
constexpr double kFluxLine = 1.0;          // W m-2

// 按四舍五入后的秩选取分位数，不对相邻样本插值；空样本返回零。
double quantile(std::vector<double> values, double q)
{
    if (values.empty()) return 0.0;
    const std::size_t k = std::min(values.size() - 1, static_cast<std::size_t>(q * (values.size() - 1) + 0.5));
    std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(k), values.end());
    return values[k];
}

// 按指定有效数字格式化校验日志中的差值或百分比。
std::string number(double value, int digits)
{
    char text[64];
    std::snprintf(text, sizeof(text), "%.*g", digits, value);
    return text;
}

// 在全部槽位中按等距整数索引抽样，不超过给定上限。
std::vector<std::size_t> sampleOf(std::size_t count, std::size_t limit)
{
    std::vector<std::size_t> out;
    if (count == 0 || limit == 0) return out;
    const std::size_t take = std::min(count, limit);
    out.reserve(take);
    for (std::size_t k = 0; k < take; ++k) out.push_back(k * count / take);
    return out;
}

// 一个像元的比较：temperatures 为两侧温度（n 个组分），flux 为 max(|ΔH|, |ΔLE|)。
void record(ShadowStatistics& s, bool gpuConverged, bool cpuConverged, const double* gpuT, const double* cpuT, int n, double flux)
{
    ++s.samples;
    if (gpuConverged == cpuConverged) ++s.flagAgree;
    if (!(gpuConverged && cpuConverged)) return;
    ++s.bothConverged;
    bool overT = false;
    for (int k = 0; k < n; ++k) {
        if (!std::isfinite(gpuT[k]) || !std::isfinite(cpuT[k])) continue;
        const double d = std::abs(gpuT[k] - cpuT[k]);
        s.temperature.push_back(d);
        overT = overT || d > kTemperatureLine;
    }
    if (overT) ++s.overTemperature;
    if (std::isfinite(flux)) {
        s.flux.push_back(flux);
        if (flux > kFluxLine) ++s.overFlux;
    }
}

}  // namespace

// 将环境开关归入关闭、单节点对照、追加全时段对照三种模式。
int energyShadowMode()
{
    const char* text = stream_engine::environment("STREAM_PIXELEB_VALIDATE");
    if (!text || !*text) return 0;
    const int mode = std::atoi(text);
    return mode >= 2 ? 2 : (mode == 1 ? 1 : 0);
}

// 合并各线程的收敛计数和原始误差样本，便于统一计算分位数。
void ShadowStatistics::merge(const ShadowStatistics& other)
{
    samples += other.samples;
    flagAgree += other.flagAgree;
    bothConverged += other.bothConverged;
    overTemperature += other.overTemperature;
    overFlux += other.overFlux;
    temperature.insert(temperature.end(), other.temperature.begin(), other.temperature.end());
    flux.insert(flux.end(), other.flux.begin(), other.flux.end());
}

// 将有效样本数、收敛一致率和误差分布整理为运行报告文本。
std::string ShadowStatistics::describe() const
{
    if (samples == 0) return "没有可比较的像元";
    const double agree = 100.0 * static_cast<double>(flagAgree) / static_cast<double>(samples);
    std::string text = flags ? std::to_string(samples) + " 个，收敛标志一致 " + number(agree, 5) + "%，两侧收敛 " + std::to_string(bothConverged) + " 个"
                             : std::to_string(samples) + " 个";
    if (!temperature.empty()) {
        double maximum = 0.0;
        for (const double v : temperature) maximum = std::max(maximum, v);
        text += "：|ΔT| 中位 " + number(quantile(temperature, 0.5), 2) + " K、p99 " + number(quantile(temperature, 0.99), 2) + " K、p99.9 " +
                number(quantile(temperature, 0.999), 2) + " K、最大 " + number(maximum, 3) + " K";
    }
    if (!flux.empty()) text += "；max(|ΔH|, |ΔLE|) p99 " + number(quantile(flux, 0.99), 2) + " W m-2";
    if (bothConverged > 0)
        text += "；超出验收线（0.05 K / 1 W m-2）的像元 " + number(100.0 * static_cast<double>(std::max(overTemperature, overFlux)) / bothConverged, 3) + "%";
    return text;
}

// 要求收敛标志一致率至少 99.5%，双侧收敛样本中温度和通量各自超线比例不超过 1%。
bool ShadowStatistics::accepted() const
{
    if (samples == 0) return true;
    const bool agree = static_cast<double>(flagAgree) >= 0.995 * static_cast<double>(samples);
    const bool lines = bothConverged == 0 || static_cast<double>(std::max(overTemperature, overFlux)) <= 0.01 * static_cast<double>(bothConverged);
    return agree && lines;
}

// 保存每批次的抽样上限，实际槽数由各路径在求解前确定。
EnergyShadow::EnergyShadow(std::size_t sampleLimit) : limit_(sampleLimit) {}

// 在 GPU 改写状态前保存四组分抽样槽的输入快照。
void EnergyShadow::captureFour(PixelEnergyGpu& gpu, std::size_t slots)
{
    fourSlots_ = sampleOf(slots, limit_);
    const std::size_t n = fourSlots_.size();
    fourSurface_.resize(n * kEnergySurfaceFloats);
    fourNode_.resize(n * kEnergyNodeFloats);
    fourState_.resize(n * kEnergyStateFloats);
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t s = fourSlots_[i];
        std::copy_n(gpu.surface(s), kEnergySurfaceFloats, fourSurface_.data() + i * kEnergySurfaceFloats);
        std::copy_n(gpu.node(s), kEnergyNodeFloats, fourNode_.data() + i * kEnergyNodeFloats);
        std::copy_n(gpu.state(s), kEnergyStateFloats, fourState_.data() + i * kEnergyStateFloats);
    }
}

// 用相同的时次、历史间隔和快照在 CPU 重算，比较四组分温度与通量。
ShadowStatistics EnergyShadow::compareFour(PixelEnergyGpu& gpu, double dt, const pxd::PxeIntervals& intervals, ShadowStatistics* reference)
{
    const long long n = static_cast<long long>(fourSlots_.size());
    std::vector<ShadowStatistics> parts(static_cast<std::size_t>(std::max(1, omp_threads())));
    std::vector<ShadowStatistics> referenceParts(parts.size());
    #pragma omp parallel for schedule(dynamic, 64)
    for (long long i = 0; i < n; ++i) {
        const float* nodeRecord = fourNode_.data() + static_cast<std::size_t>(i) * kEnergyNodeFloats;
        // 本时次没在 GPU 上求解（0）或起转时次保持（2，A11-1 2026-12-14）：不对照。
        if (nodeRecord[39] != 1.0f) continue;
        pxd::PxeSurface s{};
        unpackEnergySurface(fourSurface_.data() + static_cast<std::size_t>(i) * kEnergySurfaceFloats, s);
        pxd::PxeNode node{};
        int longwaveMode = 0;
        unpackEnergyNode(nodeRecord, node, longwaveMode);
        s.longwaveMode = longwaveMode;
        node.dtSeconds = dt;
        node.intervals = intervals;
        node.deferAfter = 0;
        pxd::PxeState state{};
        unpackEnergyState(fourState_.data() + static_cast<std::size_t>(i) * kEnergyStateFloats, state);
        const pxd::PxeState entry = state;
        const pxd::PxeNode entryNode = node;
        pxd::pxe_prepareNode(s, state, node);
        const pxd::PxeDiagnostics cpu = pxd::pxe_solveEnergyNode(s, node, state);
        if (reference) {
            pxd::PxeState perturbed = entry;
            pxd::PxeNode perturbedNode = entryNode;
            perturbedNode.forcing.ta *= 1.0 + 1.0 / 16777216.0;
            pxd::pxe_prepareNode(s, perturbed, perturbedNode);
            const pxd::PxeDiagnostics other = pxd::pxe_solveEnergyNode(s, perturbedNode, perturbed);
            const double a[4] = {state.soilSunlit, state.soilShaded, state.leafSunlit, state.leafShaded};
            const double b[4] = {perturbed.soilSunlit, perturbed.soilShaded, perturbed.leafSunlit, perturbed.leafShaded};
            const double flux = std::max(std::abs(other.sensible - cpu.sensible), std::abs(other.latent - cpu.latent));
            record(referenceParts[static_cast<std::size_t>(omp_thread())], cpu.converged, other.converged, a, b, s.lai > 0.0 ? 4 : 2, flux);
        }
        const std::size_t slot = fourSlots_[static_cast<std::size_t>(i)];
        const pxd::PxeDiagnostics gpuDiag = unpackEnergyDiagnostics(gpu.diagnostic(slot));
        const float* gpuState = gpu.diagnostic(slot) + 18;  // 求解后的四组分温度
        const double gpuT[4] = {gpuState[0], gpuState[1], gpuState[2], gpuState[3]};
        const double cpuT[4] = {state.soilSunlit, state.soilShaded, state.leafSunlit, state.leafShaded};
        const double flux = std::max(std::abs(gpuDiag.sensible - cpu.sensible), std::abs(gpuDiag.latent - cpu.latent));
        record(parts[static_cast<std::size_t>(omp_thread())], gpuDiag.converged, cpu.converged, gpuT, cpuT, s.lai > 0.0 ? 4 : 2, flux);
    }
    ShadowStatistics total;
    for (const auto& part : parts) total.merge(part);
    if (reference)
        for (const auto& part : referenceParts) reference->merge(part);
    return total;
}

// 在城市求解之前保存紧排记录中选中样本的地表、节点和状态。
void EnergyShadow::captureUrban(PixelEnergyGpu& gpu, std::size_t records)
{
    urbanSlots_ = sampleOf(records, limit_);
    const std::size_t n = urbanSlots_.size();
    urbanSurface_.resize(n * kEnergySurfaceFloats);
    urbanNode_.resize(n * kUrbanNodeFloats);
    urbanState_.resize(n * kUrbanStateFloats);
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t r = urbanSlots_[i];
        std::copy_n(gpu.urbanSurfaces() + r * kEnergySurfaceFloats, kEnergySurfaceFloats, urbanSurface_.data() + i * kEnergySurfaceFloats);
        std::copy_n(gpu.urbanNodes() + r * kUrbanNodeFloats, kUrbanNodeFloats, urbanNode_.data() + i * kUrbanNodeFloats);
        std::copy_n(gpu.urbanStates() + r * kUrbanStateFloats, kUrbanStateFloats, urbanState_.data() + i * kUrbanStateFloats);
    }
}

// 以保存的城市输入在 CPU 重算八组分结果，并归并各线程的差值统计。
ShadowStatistics EnergyShadow::compareUrban(PixelEnergyGpu& gpu)
{
    const long long n = static_cast<long long>(urbanSlots_.size());
    std::vector<ShadowStatistics> parts(static_cast<std::size_t>(std::max(1, omp_threads())));
    #pragma omp parallel for schedule(dynamic, 64)
    for (long long i = 0; i < n; ++i) {
        pxd::PxeSurface s{};
        unpackEnergySurface(urbanSurface_.data() + static_cast<std::size_t>(i) * kEnergySurfaceFloats, s);
        pxd::PxeUrbanNode u{};
        unpackUrbanNode(urbanNode_.data() + static_cast<std::size_t>(i) * kUrbanNodeFloats, u);
        pxd::PxeUrbanState state{};
        unpackUrbanState(urbanState_.data() + static_cast<std::size_t>(i) * kUrbanStateFloats, state);
        const pxd::PxeUrbanResult cpu = pxd::pxe_solveUrbanNode(s, u, state);
        const std::size_t r = urbanSlots_[static_cast<std::size_t>(i)];
        const pxd::PxeUrbanResult gpuResult = unpackUrbanResult(gpu.urbanResults() + r * kUrbanResultFloats);
        pxd::PxeUrbanState gpuState{};
        unpackUrbanState(gpu.urbanStates() + r * kUrbanStateFloats, gpuState);
        double gpuT[8], cpuT[8];
        for (int k = 0; k < 8; ++k) { gpuT[k] = gpuState.t[k]; cpuT[k] = state.t[k]; }
        const double flux = std::max({std::abs(gpuResult.sensible - cpu.sensible), std::abs(gpuResult.latent - cpu.latent),
                                      std::abs(gpuResult.meltFlux - cpu.meltFlux)});
        record(parts[static_cast<std::size_t>(omp_thread())], gpuResult.converged, cpu.converged, gpuT, cpuT, u.leaves ? 8 : 6, flux);
    }
    ShadowStatistics total;
    for (const auto& part : parts) total.merge(part);
    return total;
}

// 对照过境时刻的四组分温度；另计只有一侧至少含一个有效组分的像元数。
ShadowStatistics compareComponentTemperatures(const std::array<std::vector<float>, 4>& gpu, const std::array<std::vector<float>, 4>& cpu,
                                              long long& maskMismatch)
{
    ShadowStatistics s;
    s.flags = false;
    maskMismatch = 0;
    const std::size_t n = std::min(gpu[0].size(), cpu[0].size());
    for (std::size_t p = 0; p < n; ++p) {
        double g[4], c[4];
        bool gValid = false, cValid = false;
        for (int k = 0; k < 4; ++k) {
            g[k] = k < 4 && p < gpu[k].size() ? gpu[k][p] : NAN;
            c[k] = k < 4 && p < cpu[k].size() ? cpu[k][p] : NAN;
            gValid = gValid || std::isfinite(g[k]);
            cValid = cValid || std::isfinite(c[k]);
        }
        if (gValid != cValid) ++maskMismatch;
        if (!gValid || !cValid) continue;
        record(s, true, true, g, c, 4, NAN);
    }
    return s;
}

}  // namespace stream
