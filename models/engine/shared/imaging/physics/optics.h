// ==========================================================================
// 文件：optics.h
// 功能：光学系数读取与土壤 BSM 光谱的声明（实现见 optics.cpp）
// 主要接口：
//   1. readOptCoeff：读取系数表 optipar_new.csv
//   2. bsm：随体积含水量变化的土壤反射率
// 约定：光谱向量长度恒为 kSpectralCount = 2001；全部 float 计算
// ==========================================================================

#pragma once
#include "types.h"

#include <filesystem>
#include <vector>

namespace stream {

OptCoeff readOptCoeff(const std::filesystem::path& file);

// BSM soil reflectance for a volumetric soil moisture.
void bsm(const OptCoeff& coeff, const SoilOptics& soil, float moisture, std::vector<float>& reflectance);

}  // namespace stream
