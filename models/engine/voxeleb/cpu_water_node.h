// VoxelEB 水热耦合：将含水量转换为土壤材质，并按面积归集地面与叶片的能量和水通量。

#pragma once

#include "cpu_canopy_balance.h"
#include "cpu_water_input.h"
#include "cpu_water_optics.h"
#include "../shared/physics/unified_exchange.h"

namespace histream::voxeleb {

// Reuse the engine's material methods. A constant rss or constant thermal
// property selected in the project remains constant even with water enabled.
// 2026-12-15：逐体元水柱（voxel_water_field.h）对每根柱调用一次，CPU 与 GPU 诊断同一口径。
//   spectralRow >= 0 时热红外发射率取该光谱行（逐列 BSM 土壤光谱变体，与 GPU budget.comp 的 voxelSpectralId 一致）。
inline SoilMaterial soilAtMoisture(const FileIO& input, const VoxelebIO& scene, float moisture, float saturation,
                                   long long spectralRow = -1, bool ponded = false, std::size_t meshId = 0)
{
    const auto& mesh = *scene.m_meshio;
    // 2026-12-08 参数统一：动态柱的热学和阻抗方法取本网格，不以背景替代；非 BSM 退回本网格原谱。
    const auto& link = mesh.meshLinks.at(meshId);
    const auto& soil = mesh.soilsets.at(link.bioId);
    const auto tir = std::size_t(spectralRow >= 0 ? spectralRow : link.spectralId) * (N1 + 1) + N1;
    float resistance = soil.rss, conductivity = soil.lambdas, density = soil.rhos;
    if (soil.rssMethod != 0)
        resistance = float(stream::unified::sellersSoilResistance(double(moisture), double(saturation)));
    // 2026-12-15：地表有积水（soilWater.ponding = fill-spill）时按自由水面蒸发：rss = 0（两种 rss 方法相同），
    //   与 GPU fluid_coupling.glsl localSoilResistance 中 voxelAirs.wetFraction > 0 同一规则。
    if (ponded) resistance = 0.0f;
    if (soil.thermalMethod != 0) {
        const auto thermal = stream::unified::johansenSoilThermal(double(saturation), double(moisture));
        if (std::isfinite(thermal.conductivity) && thermal.conductivity > 0.0 && thermal.volumetricCapacity > 0.0) {
            conductivity = float(thermal.conductivity);
            density = float(thermal.volumetricCapacity / (std::max)(double(soil.cs), 1.0));
        }
    }
    return {soil.method, 1.f - mesh.fixedSpectrals.at(tir).reflectance, resistance, moisture, soil.cs,
            density, conductivity, soil.Tsoil,
            input.m_pVoxelebXml->settingxml.soilBottomBoundary == int(stream::unified::SoilBottomBoundary::fixedTemperature),
            soil.inertiaHistory == 1};
}

// Water depth (mm) over the footprint the weights refer to. 2026-12-15：权重以一根柱的足迹为单位
// （土壤体元 1、叶片体元 LAD·scale），由 voxel_water_field.cpp 逐柱累加；原全场 WaterFootprint/WaterNode
// 已并入逐柱模块（同一物理关系只留一份）。
struct PlotWaterFlux {
    double evaporation{}, transpiration{}, dew{}, gross{}, temperature{}, groundArea{}, canopyTemperature{}, leafArea{};
    double leafDew{};  // 2026-12-15：dew 中来自叶片的部分（冠层截留水桶先接住，余下滴落到土面）
    double wetLeaf{};  // 2026-12-15：transpiration 中湿叶蒸发的部分（wetCanopy = deardorff 时由能量平衡分开给出）
    bool rejected{};

    // 将潜热换算为节点水深，区分凝露、蒸发和叶片双面蒸腾，另计湿叶部分。
    void add(bool leaf, double weight, float kelvin, float le, double dt, float gpp = 0.f, float wetLe = 0.f) {
        if (!(weight > 0.0)) return;
        if (!std::isfinite(le) || !std::isfinite(kelvin)) { rejected = true; return; }
        // Water depth on the plot. LE is per side, GPP per unit leaf area.
        const double mm = (leaf ? 2.0 : 1.0) * weight * dt * le / latentHeatJkg(kelvin - 273.15f);
        if (mm < 0.0) { dew -= mm; if (leaf) leafDew -= mm; }
        else if (leaf) transpiration += mm;
        else evaporation += mm;
        // 2026-12-15：湿叶部分（正值，不超过本状态的正潜热）。
        if (leaf && mm > 0.0 && wetLe > 0.0f && std::isfinite(wetLe))
            wetLeaf += (std::min)(mm, 2.0 * weight * dt * wetLe / latentHeatJkg(kelvin - 273.15f));
        if (leaf) { gross += weight * gpp; canopyTemperature += weight * kelvin; leafArea += weight; }
        else { temperature += weight * kelvin; groundArea += weight; }
    }
};

} // namespace histream::voxeleb
