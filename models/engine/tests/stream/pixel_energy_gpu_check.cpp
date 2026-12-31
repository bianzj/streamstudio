// ==========================================================================
// 文件：pixel_energy_gpu_check.cpp（目标 stream_pixel_energy_gpu_check）
// 功能：像元 EB 的 GPU 核（pixel_energy.comp，单精度）与单源核 C++ double 实例化（pxd::pxe_solveEnergyNode，与 energy.cpp
//   逐位相同）对照，同时是吞吐基准（GPU 每时次一次分批 dispatch 对 CPU OpenMP 128 线程）。随机地表 / 强迫 / 短波，三种土壤热方法等（同
//   pixel_energy_check），所有像元共用时次序列（dt 3600, 3600, 1800 s），逐节点比较。
//   判据（GPU 单精度）：两侧都收敛的像元 |ΔT| ≤ 0.05 K、|ΔH|、|ΔLE|、|ΔRn|、|ΔG| ≤ 0.5 W m-2 + 1e-4·|通量|，超限像元 ≤ 0.5%；
//   收敛标志一致率 ≥ 99.5%；另报 |ΔT| 的分位数与 > 1 K 的像元数（低风近中性、多解分支：float 与 double 落到不同的根）。
//   用法：stream_pixel_energy_gpu_check [像元数，缺省 100000]；退出码 0 = 通过，1 = 超差，2 = 没有可用 GPU。
// ==========================================================================
#include "pixeleb/energy_gpu.h"
#include "pixeleb/energy_kernels.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <random>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace stream;

// 用同一批随机地表和时序强迫推进 CPU 与 GPU，分别统计收敛差异和通量偏差。
int main(int argc, char** argv)
{
    const std::size_t count = argc > 1 ? std::strtoul(argv[1], nullptr, 10) : 100000;
    std::mt19937_64 random(20261213);
    // 从给定区间抽样，沿用固定种子的生成器使两侧获得相同输入。
    const auto pick = [&](double lo, double hi) { return std::uniform_real_distribution<double>(lo, hi)(random); };
    // 由同一随机序列按指定概率选择测试分支。
    const auto chance = [&](double p) { return pick(0.0, 1.0) < p; };
    std::vector<pxd::PxeSurface> surfaces(count);
    std::vector<pxd::PxeState> cpuStates(count), gpuStates(count);
    std::vector<double> starts(count);
    for (std::size_t i = 0; i < count; ++i) {
        EnergySurface surface;
        surface.lai = chance(0.15) ? 0.0 : (chance(0.1) ? pick(0.01, 0.5) : pick(0.3, 7.0));
        surface.height = pick(0.1, 30.0);
        surface.leafWidth = pick(0.01, 0.2);
        surface.leafEmissivity = pick(0.94, 0.995);
        surface.soilMoisture = pick(0.02, 0.45);
        surface.ground.moistureResistance = chance(0.5);
        surface.ground.fixedResistance = pick(0.0, 800.0);
        surface.ground.saturatedMoisture = pick(0.3, 0.55);
        surface.ground.emissivity = pick(0.9, 0.99);
        surface.ground.conductivity = pick(0.3, 2.5);
        surface.ground.volumetricCapacity = pick(1.0e6, 3.0e6);
        surface.ground.heatRoughnessScheme = static_cast<int>(random() % 3);
        const int method = static_cast<int>(random() % 3);
        surface.soilHeatMethod = method == 0 ? SoilHeatMethod::Direct : method == 1 ? SoilHeatMethod::Surface : SoilHeatMethod::Depth;
        const int pathway = static_cast<int>(random() % 5);
        surface.leaf.pathway = pathway == 4 ? 0 : (pathway == 3 ? 4 : 3);
        surface.leaf.vcmax = static_cast<float>(pick(10.0, 120.0));
        surface.leaf.moistureStress = chance(0.4);
        surface.referenceHeight = pick(2.0, 20.0);
        surface.temperatureCap = chance(0.05) ? kKelvin : 0.0;
        if (surface.temperatureCap > 0.0) {
            surface.ground.roughness = 0.0024;
            if (i % 2 == 0) surface.ground.boundaryKb = std::log(10.0);
            else {
                surface.ground.canopyUnstable = 67.0;
                surface.ground.canopyStable = 220.0;
            }
        } else if (i % 3 == 0) surface.aero.soilBoundary = 150.0;
        surface.stabilityCorrection = !chance(0.1);
        surfaces[i] = pixelEnergySurface(surface, 0);
        const double start = pick(250.0, 305.0);
        starts[i] = start;
        EnergyState state;
        state.soilSunlit = state.soilShaded = state.leafSunlit = state.leafShaded = start;
        state.soilSunState.history = {start};
        state.soilShadeState.history = {start};
        if (surface.soilHeatMethod == SoilHeatMethod::Depth) {
            initializeColumn(state.soilSunState.profile, start, start, start);
            state.soilShadeState.profile = state.soilSunState.profile;
        }
        cpuStates[i] = pixelEnergyState(state);
        gpuStates[i] = cpuStates[i];
    }
    std::unique_ptr<PixelEnergyGpu> gpu;
    try {
        gpu = std::make_unique<PixelEnergyGpu>();
        std::printf("GPU: %s\n", gpu->deviceName().c_str());
    } catch (const std::exception& error) {
        std::printf("pixel energy GPU check skipped: %s\n", error.what());
        return 2;
    }
    const double dts[3] = {3600.0, 3600.0, 1800.0};
    pxd::PxeIntervals intervals{};
    gpu->allocate(count);
    for (std::size_t i = 0; i < count; ++i) packEnergySurface(surfaces[i], gpu->surface(i));
    int failures = 0;
    for (int step = 0; step < 3; ++step) {
        std::vector<pxd::PxeNode> nodes(count);
        for (std::size_t i = 0; i < count; ++i) {
            pxd::PxeNode& node = nodes[i];
            node = pxd::PxeNode{};
            node.forcing = {starts[i] + pick(-8.0, 12.0), chance(0.05) ? pick(20.0, 60.0) : pick(0.5, 25.0), pick(600.0, 1040.0),
                            chance(0.1) ? pick(0.0, 0.3) : pick(0.3, 15.0), pick(0.0, 1000.0), pick(150.0, 450.0)};
            node.szaDeg = chance(0.2) ? pick(90.0, 110.0) : pick(0.0, 89.0);
            node.sunlit = node.szaDeg < 90.0;
            const double lai = surfaces[i].lai;
            node.shortwave = {node.sunlit ? pick(0.0, 600.0) : 0.0, pick(0.0, 120.0), pick(0.0, 120.0), node.sunlit ? pick(0.0, 500.0) : 0.0,
                              pick(0.0, 100.0), pick(0.0, 100.0), node.sunlit ? pick(0.0, 1800.0) : pick(0.0, 300.0), pick(0.0, 300.0),
                              pick(0.0, 1.0), pick(0.0, lai)};
            node.dtSeconds = dts[step];
            node.intervals = intervals;
            node.soilArea = 1.0;
            packEnergyNode(node, gpu->node(i));
            gpu->prepJob(i)[0] = 0.0f;
            if (step == 0) packEnergyState(gpuStates[i], gpu->state(i));  // 状态常驻 GPU（显存），只在起点写入
        }
        // CPU（OpenMP）
        std::vector<pxd::PxeDiagnostics> cpuDiag(count);
        const auto cpuStart = std::chrono::steady_clock::now();
#pragma omp parallel for schedule(dynamic, 64)
        for (long long k = 0; k < static_cast<long long>(count); ++k) {
            const std::size_t i = static_cast<std::size_t>(k);
            pxd::PxeNode node = nodes[i];
            pxd::pxe_prepareNode(surfaces[i], cpuStates[i], node);
            cpuDiag[i] = pxd::pxe_solveEnergyNode(surfaces[i], node, cpuStates[i]);
        }
        const double cpuSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - cpuStart).count();
        const auto gpuStart = std::chrono::steady_clock::now();
        try {
            gpu->step(dts[step], intervals);
        } catch (const std::exception& error) {
            std::printf("GPU solve failed: %s\n", error.what());
            return 1;
        }
        const double gpuSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - gpuStart).count();
        long long both = 0, flagMismatch = 0, over = 0, validMismatch = 0, large = 0;
        std::vector<double> differences;
        differences.reserve(count);
        double worstT = 0.0, worstFlux = 0.0, sumIterCpu = 0.0, sumIterGpu = 0.0;
        for (std::size_t i = 0; i < count; ++i) {
            const float* solved = gpu->diagnostic(i) + 18;  // 求解后的四组分温度（不回读显存里的状态）
            gpuStates[i].soilSunlit = solved[0];
            gpuStates[i].soilShaded = solved[1];
            gpuStates[i].leafSunlit = solved[2];
            gpuStates[i].leafShaded = solved[3];
            const pxd::PxeDiagnostics g = unpackEnergyDiagnostics(gpu->diagnostic(i));
            const pxd::PxeDiagnostics& c = cpuDiag[i];
            sumIterCpu += c.iterations;
            sumIterGpu += g.iterations;
            if (c.valid != g.valid) { ++validMismatch; continue; }
            if (c.converged != g.converged) { ++flagMismatch; continue; }
            if (!c.converged) continue;
            ++both;
            const double dT = std::max({std::abs(cpuStates[i].soilSunlit - gpuStates[i].soilSunlit), std::abs(cpuStates[i].soilShaded - gpuStates[i].soilShaded),
                                        surfaces[i].lai > 0.0 ? std::abs(cpuStates[i].leafSunlit - gpuStates[i].leafSunlit) : 0.0,
                                        surfaces[i].lai > 0.0 ? std::abs(cpuStates[i].leafShaded - gpuStates[i].leafShaded) : 0.0});
            const double dF = std::max({std::abs(c.sensible - g.sensible), std::abs(c.latent - g.latent), std::abs(c.netRadiation - g.netRadiation),
                                        std::abs(c.ground - g.ground)});
            const double scale = std::max({std::abs(c.sensible), std::abs(c.latent), std::abs(c.netRadiation), std::abs(c.ground)});
            worstT = std::max(worstT, dT);
            worstFlux = std::max(worstFlux, dF);
            differences.push_back(dT);
            if (dT > 1.0) ++large;
            if (dT > 0.05 || dF > 0.5 + 1e-4 * scale) {
                if (over < 3)
                    std::printf("  over: pixel %zu step %d dT %.4g K dFlux %.4g W m-2 (H %.3f/%.3f, iterations %d/%d)\n", i, step, dT, dF,
                                c.sensible, g.sensible, c.iterations, g.iterations);
                ++over;
            }
            // 不同步的状态会在后续节点继续发散：用 CPU 状态同步 GPU（逐节点比较单节点核的差异）。
        }
        for (std::size_t i = 0; i < count; ++i) gpuStates[i] = cpuStates[i];
        const double agreement = 1.0 - double(flagMismatch + validMismatch) / double(count);
        std::sort(differences.begin(), differences.end());
        // 从排序后的温差样本取分位数；没有样本时返回零。
        const auto quantile = [&](double q) { return differences.empty() ? 0.0 : differences[std::min(differences.size() - 1, static_cast<std::size_t>(q * differences.size()))]; };
        std::printf("  |dT| p50 %.2g K, p99 %.2g K, p99.9 %.2g K; > 1 K: %lld pixels; second pass (long tail) %zu pixels\n", quantile(0.5),
                    quantile(0.99), quantile(0.999), large, gpu->deferredPixels());
        std::printf("step %d (dt %.0f s): CPU %.3f s, GPU %.3f s (%.1fx); both converged %lld, converged flag agreement %.4f, valid mismatch %lld;"
                    " max |dT| %.3g K, max |dFlux| %.3g W m-2, over tolerance %lld; mean iterations CPU %.1f GPU %.1f\n",
                    step, dts[step], cpuSeconds, gpuSeconds, cpuSeconds / gpuSeconds, both, agreement, validMismatch, worstT, worstFlux, over,
                    sumIterCpu / count, sumIterGpu / count);
        if (over > static_cast<long long>(count / 200) || agreement < 0.995 || validMismatch) ++failures;
        pxd::PxeIntervals next{};
        pxd::pxe_advanceIntervals(intervals, dts[step], next);
        intervals = next;
    }
    std::printf("pixel energy GPU check: %zu pixels x 3 steps, %s\n", count, failures ? "FAILED" : "passed");
    return failures ? 1 : 0;
}
