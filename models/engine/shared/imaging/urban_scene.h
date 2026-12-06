// ==========================================================================
// 文件：urban_scene.h
// 功能：城市像元的成像工具（TiRT 移植 T4，2026-12-06）：城市参数解析、8 组分温度的来源与映射、
//       城市热红外辐亮度合成。
// 约定：8 组分顺序（urban_components.tif 的波段顺序）：
//   1 屋顶光照、2 屋顶阴影、3 墙面光照、4 墙面阴影、5 街道光照、6 街道阴影、7 叶片光照、8 叶片阴影；
//   physics/urban.h 的权重顺序是 [墙光照, 墙阴影, 街道光照, 街道阴影, 屋顶光照, 屋顶阴影, 叶片光照, 叶片阴影]，
//   urbanWeightIndex 把产品顺序换成权重顺序。
// 4 组分映射（components.tif 保持 4 波段，用户 2026-12-06 定）：
//   土壤光照 / 阴影 ← 街道光照 / 阴影；叶片光照 / 阴影 ← 有叶时为叶片，没有叶时为屋顶与墙面的平均（TiRT rebalance_urban）。
//   反过来，只给了 4 组分温度（RT 模式没有 temperature.urban、或 T5 之前的能量平衡）时：
//   屋顶、墙面 ← 叶片光照 / 阴影（叶片温度无效时用土壤）、街道 ← 土壤光照 / 阴影、叶片 ← 叶片（TiRT tirteb_tirt.tirt_config）。
// ==========================================================================

#pragma once
#include "urban_spec.h"

#include <array>
#include <vector>

namespace stream {

constexpr int kUrbanComponents = 8;
// 产品波段 k（0–7）对应的 urbanThermalWeights 下标。
constexpr int urbanWeightIndex[kUrbanComponents] = {4, 5, 0, 1, 2, 3, 6, 7};
const char* urbanComponentName(int band);  // 产品波段说明（英文，写进 GeoTIFF 波段描述）

// 4 组分温度 → 8 组分（产品顺序）。
std::array<double, kUrbanComponents> urbanFromFour(const std::array<double, 4>& four);
// 8 组分（产品顺序）→ 4 组分（components.tif 的映射）。hasLeaves 为假时叶片位放屋顶与墙面的平均。
std::array<double, 4> fourFromUrban(const std::array<double, kUrbanComponents>& urban, bool hasLeaves);

// 由 8 组分权重（urbanThermalWeights 顺序）与 8 组分温度（产品顺序）合成各波段亮温（含反射天空 (1 − Σw)·B(T_sky)）
// 与发射率归一化的表面温度（Σ w B / Σ w）。权重大于 0 的组分温度无效时返回 false。
bool urbanThermalPixel(const std::array<double, 8>& weights, const std::array<double, kUrbanComponents>& temperatures,
                       const std::vector<double>& wavelengths, double skyTemperature, std::vector<double>& brightness,
                       std::vector<double>& surface);

}  // namespace stream
