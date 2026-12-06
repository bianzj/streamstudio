// ==========================================================================
// 文件：structured_shortwave.h
// 功能：垄行与离散树冠（row3 / crown2 节点）的能量平衡短波吸收（TiRT 移植 T2，2026-12-06）。
// 主要接口：
//   1. structuredShortwaveComponents：给定漫射份额，逐光谱组用 row3 / crown2 节点辐射度求各组分吸收
//      （对应 TiRT tirteb_radiation._plane_prepare_shortwave 的非裸地分支）
//   2. absorbShortwaveStructured：与 absorbShortwave 相同的诊断量（漫射份额、晴空指数、DNI 上限等），
//      组分吸收换成上面的结构化版本
// 关系：节点几何与吸收核在 shared/imaging/physics/structured_canopy；均质冠层仍走 shortwave.cpp 的 hom3。
// 约定：吸收量为每单位组分面积的 W m-2（土壤按土壤面积、叶片按叶面积），PAR 为 μmol m-2 s-1；角度为度；
//       只有 double 版本（同化的求导仍按均质冠层）。不受光（sunlit 为假或 SZA >= 90°）时全部短波按漫射，
//       与 shortwave.cpp 的 FIX(2026-11-21 C10) 一致。
// ==========================================================================

#pragma once
#include "shortwave.h"
#include "../shared/imaging/physics/structured_canopy.h"

namespace stream {

ShortwaveComponentsT<double> structuredShortwaveComponents(const SolarBins& sun, const std::vector<float>& leafReflectance,
                                                           const std::vector<float>& leafTransmittance,
                                                           const std::vector<float>& soilReflectance,
                                                           const CanopyStructure& structure, const CanopyNodes& nodes,
                                                           double lai, double globalShortwave, double diffuseFraction,
                                                           double szaDeg, double saaDeg, bool sunlit);

ShortwaveAbsorption absorbShortwaveStructured(const SolarBins& sun, const OpticalSpectra& spectra,
                                              const CanopyStructure& structure, const CanopyNodes& nodes, double lai,
                                              double globalShortwave, double szaDeg, double saaDeg, int dayOfYear,
                                              double requestedFraction, bool enforceLimit, bool sunlit);

}  // namespace stream
