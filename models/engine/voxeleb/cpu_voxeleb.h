// VoxelEB CPU 入口与土壤像元采样规则：准备和运行分离，观测命中只记录有效体元。

#pragma once

#include "../raytracing/cpu_ray_sampling.h"

#include <cstdint>
#include <memory>
#include <vector>

class FileIO;
class Geometry;
class VoxelebIO;

namespace histream::mw3d { struct VoxelTempState; }

namespace histream::voxeleb {

// 在进入逐节点求解前完成输入约束检查与场景准备。
void prepareCpuSoilScene(std::shared_ptr<FileIO>& input, std::shared_ptr<VoxelebIO>& scene, Geometry& geometry);
// finalTemps（可空）：返回最后一个节点的逐体元受光/阴影温度与受光比例（与 GPU downloadVoxelState 同一含义），
// 供体元主动传感器（毫米波水体介电）使用。2026-12-15：原 CPU 后端给主动传感器传空温度，与 GPU 后端口径不一致。
// finalSoilMoisture（可空）：2026-12-15 启用逐体元水柱（configuration.scene.soilWater）时返回最后节点求解时刻的
// 逐体元表层含水量（非土壤 -1，与 GPU voxelAirs.soilMoisture 同义），供毫米波；未启用时清空。
int runCpuSoilScene(std::shared_ptr<FileIO>& input, std::shared_ptr<VoxelebIO>& scene, Geometry& geometry, int threads,
                    std::vector<histream::mw3d::VoxelTempState>* finalTemps = nullptr,
                    std::vector<float>* finalSoilMoisture = nullptr);

namespace detail {

// voxelrad_image.comp: only covered samples contribute, and the 4x4 edge
// fallback runs only for insufficient coverage. The seed is the source pixel
// (before orthorectification), frame = 0, independent of OpenMP scheduling.
template<class Trace>
void sampleSoilPixel(std::uint32_t pixel, int samples, bool uniform, Trace trace, std::vector<int>& hits)
{
    hits.clear();
    // 追踪一个像内样点，仅追加非负命中索引。
    const auto add = [&](float u, float v) {
        const int index = trace(u, v);
        if (index >= 0) hits.push_back(index);
    };
    // 有效命中数须严格超过样本数的千分之一。
    const auto covered = [&](std::size_t count) { return hits.size() > 1.0e-3 * count; };
    add(0.5f, 0.5f);
    // Without local forcing all valid hits give exactly the same radiance.
    if (uniform && covered(samples)) return;
    if (samples > 1) {
        raytracing::PixelSampler sampler(pixel, 0, false);
        for (int sample = 1; sample < samples; ++sample) {
            const float u = sampler.uniform();
            const float v = sampler.uniform();
            add(u, v);
            if (uniform && covered(samples)) return;
        }
    }
    if (covered(samples)) return;
    const auto total = static_cast<std::size_t>(samples) + 16;
    for (int k = 0; k < 16; ++k) {
        add((k % 4 + 0.5f) / 4, (k / 4 + 0.5f) / 4);
        if (uniform && covered(total)) return;
    }
    if (!covered(total)) hits.clear();
}

} // namespace detail
} // namespace histream::voxeleb
