#pragma once

// 2026-12-15：原生 CPU（VoxelEB）的三维栅格参数土壤含水量（surface_raster.h；不开 soilWater 时）。平坦土壤路径与冠层
//   路径共用：按节点取逐体元含水量（有时间维时逐节点，否则只在第一个节点），逐列 BSM 光谱变体行写 scene.voxelSpectralRows，
//   逐体元材质（rss、导热、热容、热红外发射率）用 soilWater 同一函数 soilAtMoisture（cpu_water_node.h）。
//   与 GPU（voxeleb.cpp beginSurfaceRasters + buffer.cpp）同一取值、同一夹值、同一变体表。
#include "cpu_water_node.h"
#include "../shared/geometry/surface_raster.h"

#include <algorithm>
#include <string>
#include <vector>

namespace histream::voxeleb {

class RasterSoilNode {
public:
    // 必须在建辐射缓存 / 读取光谱表之前调用（变体行追加到光谱表末尾）。soilWater 开启时不启用（以水量平衡为准）。
    void reserve(const FileIO& input, VoxelebIO& scene, bool soilWaterEnabled, float saturation)
    {
        const auto rasters = scene.surfaceRasters;
        m_active = !soilWaterEnabled && rasters && rasters->soil();
        m_saturation = saturation;
        if (!m_active) return;
        const double limit = std::clamp(std::max(double(rasters->soilMaximum()), double(saturation)), 0.05, 1.0);
        if (!m_variants.reserve(input, scene, limit, 0.01))
            rasters->warn(std::string("土壤光谱不随栅格含水量变化（") + m_variants.reason() + "）");
    }
    // 仅在栅格提供土壤水且未启用水柱求解时为真。
    bool active() const { return m_active; }
    // 2026-12-16：control.voxelSensitivity 的土壤组（扰动含水量后重取逐列光谱行）。
    water_optics::SoilSpectrumVariants* variants() { return m_active && m_variants.active() ? &m_variants : nullptr; }
    // 返回预留光谱变体时记录的土壤饱和含水量。
    float saturation() const { return m_saturation; }

    // 节点开始：需要时更新 materials（逐体元，非栅格体元为 base）、voxelMoisture（逐体元，-1 = 材质值）与
    //   scene.voxelSpectralRows。返回本节点是否重新计算（调用方据此刷新光谱派生量）。
    bool update(const FileIO& input, VoxelebIO& scene, int node, const SoilMaterial& base,
                std::vector<SoilMaterial>& materials, std::vector<float>& voxelMoisture)
    {
        const auto rasters = scene.surfaceRasters;
        if (!m_active || !rasters || (m_done && !rasters->soilTimeVarying())) return false;
        const double time = surface_raster::nodeTime(scene, node);
        const auto& links = scene.m_voxelio->voxellinks;
        voxelMoisture = rasters->soilMoisture(time, links, scene.m_instanceio->instanceLinks, scene.m_meshio->meshLinks,
                                              &scene.m_meshio->soilsets);
        if (m_variants.active())
            water_optics::assignSoilRows(m_variants, input, scene, voxelMoisture, scene.voxelSpectralRows);
        const auto& rows = scene.voxelSpectralRows;
        materials.assign(links.size(), base);
        for (std::size_t i = 0; i < links.size(); ++i)
            if (voxelMoisture[i] >= 0.0f)
                materials[i] = soilAtMoisture(input, scene, voxelMoisture[i], m_saturation, i < rows.size() ? rows[i] : -1);
        if (!m_done)
            rasters->writeProducts(scene.projectDir, time, &voxelMoisture, base.moistureFraction, links,
                                   scene.m_instanceio->instanceLinks, scene.m_meshio->meshLinks, "native-cpu");
        m_done = true;
        return true;
    }

private:
    water_optics::SoilSpectrumVariants m_variants;
    float m_saturation{0.45f};
    bool m_active{false}, m_done{false};
};

} // namespace histream::voxeleb
