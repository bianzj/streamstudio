// ==========================================================================
// 文件：optics.h
// 功能：光学系数读取、400–2500 nm 扩展、土壤 BSM 光谱、非植被地类全谱与外部光谱重采样（实现见 optics.cpp）
// 主要接口：
//   1. readOptCoeff：读取系数表 optipar_new.csv（400–2400 nm，2001 点）
//   2. extendOptCoeffToOpticalGrid：保留 400–2400 nm 逐位不变，并平滑扩展 2401–2500 nm 至 2101 点
//   3. bsm：随体积含水量变化的土壤反射率（长度与 coeff 相同，2001 或 2101 点）
//   4. builtinSurfaceSpectrum：水体 / 冰雪 / 城市不透水面与建筑材料的 400–2500 nm 物理光谱
//   5. resampleSpectrumToOpticalGrid / readReflectanceSpectrumFile：自定义光谱重采样到 400–2500 nm
// ==========================================================================

#pragma once
#include "types.h"

#include <filesystem>
#include <utility>
#include <vector>

namespace stream {

enum class SurfaceSpectrumKind {
    Water,
    Snow,
    Impervious,
    UrbanRoof,
    UrbanWall,
    UrbanStreet
};

OptCoeff readOptCoeff(const std::filesystem::path& file);

// 保留 400–2400 nm（前 2001 点）逐位不变，将 OptCoeff 扩展到 400–2500 nm（2101 点）供高光谱成像使用。
OptCoeff extendOptCoeffToOpticalGrid(const OptCoeff& base);

// BSM soil reflectance for a volumetric soil moisture (output length matches coeff.gsv1.size()).
void bsm(const OptCoeff& coeff, const SoilOptics& soil, float moisture, std::vector<float>& reflectance);

// 内置非植被地物 400–2500 nm（2101 点，1 nm）物理反射率光谱；scale > 0 时按参考标量缩放并限幅 [0, 1]。
std::vector<float> builtinSurfaceSpectrum(SurfaceSpectrumKind kind, float scale = 1.0f);

// 将 (波长, 反射率) 控制点线性插值到 400–2500 nm（2101 点）；波长 ≤ 20 自动视为 μm 乘 1000。
std::vector<float> resampleSpectrumToOpticalGrid(const std::vector<std::pair<double, double>>& points);

// 读取文本光谱文件（空白/逗号分隔，支持 # 注释与表头，波长支持 nm 或 μm）并重采样到 400–2500 nm。两种排列都识别：
// 两列（每行 波长 反射率），或波谱库 assets/spectral-library 的按行排列（第 1 行波长、第 2 行反射率、第 3 行可选透射率）。
std::vector<float> readReflectanceSpectrumFile(const std::filesystem::path& file);

}  // namespace stream
