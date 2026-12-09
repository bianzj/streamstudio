// ==========================================================================
// 文件：shared/optics/bsm_soil.h
// 功能：BSM 湿土反射率的逐波长内核（SCOPE soilwat），STREAM/PixelEB 与 FacetEB/VoxelEB 共用的唯一实现。
//       2026-12-08 公式统一（规范 §1.12；scratch/param-audit/formula-spec.md）：原实现在
//       shared/imaging/physics/optics.cpp（stream::bsm），原样移到这里（header-only，随 engine_leaf_optics 一起可用；
//       interfaceTransmittance 在 leaf_optics.cpp），st 的 bsm() 与 hs 的 compo.cpp 都调用它。
// 来源：SCOPE soilwat / TiRT base/soilopt.py _soilwat（Poisson 混合 k = 0..6 层水膜，tw = exp(−2 kw film k) 为双程水膜透过率）。
// 约定：float 计算，表达式与原 optics.cpp 逐项相同（结果逐位不变）；SMC 为体积含水量，> 1 按百分数处理，再夹到 [0.05, 0.55]；
//       非有限 SMC 按最干 0.05（返回干土反射率，健壮优先）。
// ==========================================================================
#pragma once

#include "leaf_optics.h"

#include <algorithm>
#include <cmath>

namespace leafoptics {

// 2026-12-08 公式统一（规范 §1.12）：BSM 含水量规范化——大于 1 视为百分数（÷100），再夹到 [0.05, 0.55]；非有限 → 0.05。
inline float normalizeSoilMoisture(float smc)
{
    if (!std::isfinite(smc)) return 0.05f;
    if (smc > 1.0f) smc *= 0.01f;
    return std::clamp(smc, 0.05f, 0.55f);
}

// 2026-12-08 公式统一（规范 §1.12）：单个波长的湿土反射率（SCOPE soilwat）。
// 输入：rdry 干土反射率（GSV 合成）；kw 水的吸收系数（cm-1，optipar kw 列）；nw 水的折射率；smc 体积含水量（先经 normalizeSoilMoisture）。
// 步骤：由 rdry 与 nw 得到水膜背面反射 rbac、水膜内界面反射 p 与水面反射 Rw；mu = (SMC − 0.05)/0.25；
//       mu ≤ 0 时返回 rdry；否则 R = rdry·e^−mu + Σ_{k=1..6} Poisson(k; mu)·[Rw + (1 − Rw)(1 − p)·tw·rbac/(1 − p·tw·rbac)]。
inline float soilwatReflectance(float rdry, float kw, float nw, float smc)
{
    constexpr float SMCp = 0.25f;
    constexpr float film = 0.015f;
    const float rbac = 1 - (1 - rdry) * (rdry * interfaceTransmittance(90, static_cast<float>(2.0 / nw)) / interfaceTransmittance(90, 2.0f) + 1 - rdry);
    const float p = 1 - interfaceTransmittance(90, nw) / nw / nw;
    const float Rw = 1 - interfaceTransmittance(40, nw);
    const float water = normalizeSoilMoisture(smc);
    const float mu = static_cast<float>((water - 0.05) / SMCp);
    // SCOPE BSM: soil moisture at or below 5 % leaves the dry spectrum unchanged.
    if (mu <= 0) return rdry;
    double total = static_cast<double>(rdry) * std::exp(-static_cast<double>(mu));
    for (int films = 1; films <= 6; ++films) {
        const double weight = std::exp(-static_cast<double>(mu) + films * std::log(static_cast<double>(mu)) - std::lgamma(films + 1.0));
        const double tw = std::exp(-2.0 * kw * film * films);
        const double wet = Rw + (1.0 - Rw) * (1.0 - p) * tw * rbac / (1.0 - p * tw * rbac);
        total += weight * wet;
    }
    return static_cast<float>(total);
}

}  // namespace leafoptics
