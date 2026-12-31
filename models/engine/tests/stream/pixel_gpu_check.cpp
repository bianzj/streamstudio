// ==========================================================================
// 文件：pixel_gpu_check.cpp
// 功能：像元 GPU 成像核（shared/shader/stream/pixel_imaging.comp）与单源核 double 实例化（pxd，与 CPU 正向逐位相同）的
//   逐记录对照（2026-12-11，像元引擎完整 GPU 版本 步 2 验收）。合成记录覆盖：LAI = 0 / 稀疏 / 浓密、平地 / 单坡（含背向
//   传感器）、太阳在地平线以下、Hapke 开/关、LST 约定开/关、天空项有/无、组分温度缺失（权重 > 0 与 = 0）、平坦地面 / 土壤光谱。
// 运行：stream_pixel_gpu_check [记录数，缺省 200000]；退出码 = 超容差项数（无 GPU 时打印原因并返回 0）。
// 容差：亮温 / 表面温度 2e-3 K（热点 2° 以内 0.05 K）；光学反射率 5e-5 + 1e-4·ρ；状态必须一致（温度缺失组分权重 < 1e-30 的除外）。
// ==========================================================================
#include "shared/imaging/physics/hapke.h"
#include "shared/imaging/physics/pixel_kernels.h"
#include "shared/imaging/pixel_vulkan.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

using namespace stream;

// 局部参考表和固定的光学、热红外波段数只用于本次设备对照。
namespace {

constexpr int kOpticalBands = 4, kThermalBands = 3;

// 按地类槽和干湿状态选表，在 0–90° 间线性插值；非有限角取首项。
double hapkeAt(const std::vector<float>& table, int slot, int wet, double view)
{
    const std::size_t base = std::size_t(slot * 2 + wet) * 901;
    if (!std::isfinite(view)) return table[base];
    const double position = std::clamp(view, 0.0, 90.0) / 90.0 * 900.0;
    const int index = std::min(static_cast<int>(position), 899);
    const double fraction = position - index;
    return table[base + index] * (1.0 - fraction) + table[base + index + 1] * fraction;
}

}  // namespace

// 构造可重复的随机像元并对照 GPU 输出和 CPU 参考结果。
int main(int argc, char** argv)
{
    const int count = argc > 1 ? std::atoi(argv[1]) : 200000;
    std::mt19937_64 rng(1211);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    // 从给定区间抽样，沿用固定种子的生成器使两侧获得相同输入。
    const auto pick = [&](double lo, double hi) { return lo + (hi - lo) * unit(rng); };

    // 查找表：4 个地类（土壤 + Hapke、土壤无 Hapke、平坦地面、LST 不归一）、2 个叶片槽、3 个土壤槽、1 个 Hapke 槽。
    PixelGpuTables tables;
    tables.opticalBands = kOpticalBands;
    tables.classes.resize(256);
    for (int c = 0; c < 4; ++c) {
        PixelGpuClass& k = tables.classes[c];
        k.hotspot = c == 3 ? 0.0f : 0.05f + 0.1f * c;
        k.leafEmissivity = 0.97f + 0.005f * c;
        k.soilFixed = 0.93f + 0.01f * c;
        k.soilWet = c == 1 ? 0.99f : -1.0f;
        k.groundReflectance = 0.15f;
        k.soil = c == 2 ? 0 : 1;
        k.hapkeSlot = c == 0 ? 0 : -1;
        k.groundFlat = c == 2 ? 1 : 0;
        k.reference = c == 3 ? 0 : 1;
    }
    {
        SoilEmissivityTable dry, wet;
        dry.build(1.0, 0.95);
        wet.build(1.0, 0.98);
        for (const auto* table : {&dry, &wet})
            for (double v : table->values()) tables.hapke.push_back(static_cast<float>(v));
    }
    for (int slot = 0; slot < 2; ++slot)
        for (int b = 0; b < kOpticalBands; ++b) {
            tables.leafReflectance.push_back(static_cast<float>(0.05 + 0.1 * b + 0.02 * slot));
            tables.leafTransmittance.push_back(static_cast<float>(0.03 + 0.12 * b - 0.01 * slot));
        }
    for (int slot = 0; slot < 3; ++slot)
        for (int b = 0; b < kOpticalBands; ++b) tables.soilBands.push_back(static_cast<float>(0.08 + 0.06 * b + 0.03 * slot));
    tables.thermalWavelengths = {3.9f, 10.9f, 12.0f};
    // STREAM_PIXEL_GPU_CHECK_MASK：同时建垄行 / 树冠（2）、城市（4）、统计锥（8）管线（只量编译时间，记录仍是均质像元）。
    if (const char* mask = std::getenv("STREAM_PIXEL_GPU_CHECK_MASK")) tables.kernelMask = static_cast<std::uint32_t>(std::atoi(mask));

    std::vector<PixelGpuRecord> records(count);
    for (int i = 0; i < count; ++i) {
        PixelGpuRecord& r = records[i];
        const int edge = i % 13;
        r.flags = edge == 0 ? 0u : (i % 3 == 0 ? 1u : i % 3 == 1 ? 2u : 3u);
        r.classSlot = i % 4;
        r.leafSlot = i % 2;
        r.soilSlot = r.classSlot == 2 ? -1 : i % 3;
        r.lai = edge == 1 ? 0.0f : static_cast<float>(pick(0.0, 8.0));
        r.sza = static_cast<float>(edge == 2 ? 91.0 : pick(0.0, 85.0));
        r.saa = static_cast<float>(pick(0.0, 360.0));
        r.vza = static_cast<float>(pick(0.0, 70.0));
        r.vaa = static_cast<float>(edge == 3 ? r.saa : pick(0.0, 360.0));
        const bool tilted = i % 4 == 1;
        r.slope = tilted ? static_cast<float>(pick(0.0, 50.0)) : NAN;
        r.aspect = tilted ? static_cast<float>(pick(0.0, 360.0)) : NAN;
        r.moisture = static_cast<float>(edge == 4 ? NAN : pick(0.0, 0.5));
        r.diffuse = static_cast<float>(pick(0.0, 1.0));
        r.skyT = static_cast<float>(edge == 5 ? NAN : pick(200.0, 290.0));
        r.t[0] = static_cast<float>(edge == 6 ? NAN : pick(280.0, 330.0));
        r.t[1] = static_cast<float>(pick(280.0, 320.0));
        r.t[2] = static_cast<float>(pick(280.0, 320.0));
        r.t[3] = static_cast<float>(pick(280.0, 315.0));
    }

    PixelGpuOutput gpu;
    try {
        PixelVulkan device;
        std::printf("GPU: %s\n", device.deviceName().c_str());
        device.setTables(tables);
        device.render(records, {}, gpu);
    } catch (const std::exception& error) {
        std::printf("pixel GPU check skipped: %s\n", error.what());
        return 0;
    }

    int failures = 0, reported = 0;
    double maxBt = 0, maxSt = 0, maxRho = 0;
    // 按字段和像元下标记录期望值与设备结果之间的差异。
    const auto fail = [&](const char* what, int i, double expected, double actual) {
        ++failures;
        if (reported++ < 20) {
            const PixelGpuRecord& r = records[i];
            std::printf("MISMATCH %s record %d: cpu %.9g gpu %.9g | class %d lai %.4g sza %.4g saa %.4g vza %.4g vaa %.4g slope %.4g aspect %.4g m %.3g T %.5g %.5g %.5g %.5g\n",
                        what, i, expected, actual, r.classSlot, r.lai, r.sza, r.saa, r.vza, r.vaa, r.slope, r.aspect, r.moisture,
                        r.t[0], r.t[1], r.t[2], r.t[3]);
        }
    };
    for (int i = 0; i < count; ++i) {
        const PixelGpuRecord& r = records[i];
        const PixelGpuClass& c = tables.classes[r.classSlot];
        std::uint32_t status = 0;
        if (r.flags & 1u) {
            const pxd::PxOpticalPre pre = pxd::px_opticalPrepare(r.lai, c.hotspot, r.sza, r.saa, std::min<double>(r.vza, 89.9), r.vaa,
                                                                 r.diffuse, r.sza < 90.0);
            for (int b = 0; b < kOpticalBands; ++b) {
                const double ground = r.soilSlot < 0 ? c.groundReflectance : tables.soilBands[r.soilSlot * kOpticalBands + b];
                const double lr = tables.leafReflectance[r.leafSlot * kOpticalBands + b];
                const double lt = std::min<double>(tables.leafTransmittance[r.leafSlot * kOpticalBands + b], 1.0 - lr);
                const double expected = pxd::px_opticalBand(pre, lr, lt, ground);
                const double actual = gpu.optical[std::size_t(b) * count + i];
                const double diff = std::abs(expected - actual);
                maxRho = std::max(maxRho, diff);
                if (!(diff <= 5e-5 + 1e-4 * std::abs(expected))) fail("optical", i, expected, actual);
            }
            status |= 1u;
        }
        if (r.flags & 2u) {
            bool ok = false, tinyMissing = false, hotspotZone = false;
            double bt[kThermalBands], st[kThermalBands];
            pxd::PxLocalView local;
            if (pxd::px_localView(r.slope, r.aspect, r.sza, r.saa, r.vza, r.vaa, local)) {
                const double soilMoist = c.soil ? pxd::px_soilEmissivityAtMoisture(c.soilFixed, c.soilWet, r.moisture) : c.soilFixed;
                double soilView = soilMoist;
                if (c.hapkeSlot >= 0) {
                    const double weight = pxd::px_soilWetWeight(r.moisture);
                    soilView = weight > 0.0 ? hapkeAt(tables.hapke, c.hapkeSlot, 0, local.view) * (1.0 - weight) +
                                                  hapkeAt(tables.hapke, c.hapkeSlot, 1, local.view) * weight
                                            : hapkeAt(tables.hapke, c.hapkeSlot, 0, local.view);
                }
                const pxd::PxHom nodes = pxd::px_homBuild(r.lai);
                const pxd::PxFour parts = pxd::px_canopyFractions(r.lai, c.hotspot, local.sza, local.view, std::abs(local.relative));
                const pxd::PxFour w = pxd::px_thermalWeightsFromParts(parts, nodes, r.lai, local.sza, local.view, c.leafEmissivity, soilView);
                const pxd::PxFour wf = c.reference ? pxd::px_thermalWeightsFromParts(parts, nodes, r.lai, local.sza, local.view,
                                                                                     c.leafEmissivity, c.soilFixed) : w;
                const pxd::PxFour t{r.t[0], r.t[1], r.t[2], r.t[3]};
                const pxd::PxThermalPrep prep = pxd::px_thermalPrepare(w, wf, t);
                ok = prep.ok;
                // float 下 < 1e-30 的权重为 0：温度缺失组分的权重小到这个量级时 GPU 判有效、CPU 判无效（预期差异）。
                double missingWeight = 0.0;
                for (int k = 0; k < 4; ++k)
                    if (!std::isfinite(r.t[k])) missingWeight = std::max({missingWeight, pxd::px_four(w, k), pxd::px_four(wf, k)});
                tinyMissing = !ok && missingWeight > 0.0 && missingWeight < 1e-30;
                // 热点附近（局地太阳与观测方向相差 < 2°）四组分比例对角度呈尖点，float 角度误差放大：容差放宽到 0.05 K。
                hotspotZone = std::abs(local.relative) < 2.0 && std::abs(local.sza - local.view) < 2.0;
                for (int b = 0; ok && b < kThermalBands; ++b) {
                    const double sky = std::isfinite(r.skyT) && r.skyT > 0 ? pxd::px_planck(r.skyT, tables.thermalWavelengths[b]) : 0.0;
                    ok = pxd::px_thermalBand(w, t, prep, tables.thermalWavelengths[b], sky, bt[b], st[b]);
                }
            }
            status |= ok ? 2u : 4u;
            if (tinyMissing && (gpu.status[i] & 2u)) status = (status & ~4u) | 2u;
            if (ok && (gpu.status[i] & 2u))
                for (int b = 0; b < kThermalBands; ++b) {
                    const double gb = gpu.brightness[std::size_t(b) * count + i], gs = gpu.surface[std::size_t(b) * count + i];
                    maxBt = std::max(maxBt, std::abs(bt[b] - gb));
                    maxSt = std::max(maxSt, std::abs(st[b] - gs));
                    const double tolerance = hotspotZone ? 0.05 : 2e-3;
                    if (!(std::abs(bt[b] - gb) <= tolerance)) fail("brightness", i, bt[b], gb);
                    if (!(std::abs(st[b] - gs) <= tolerance)) fail("surface", i, st[b], gs);
                }
        }
        if (status != gpu.status[i]) fail("status", i, status, gpu.status[i]);
    }
    std::printf("pixel GPU check: %d records, %d mismatches; max |dBT| %.3g K, max |dLST| %.3g K, max |drho| %.3g\n",
                count, failures, maxBt, maxSt, maxRho);
    return failures;
}
