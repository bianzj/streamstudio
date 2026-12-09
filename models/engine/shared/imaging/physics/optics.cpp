// ==========================================================================
// 文件：optics.cpp
// 功能：叶片光学 PROSPECT 与土壤光谱 BSM（含湿土 SCOPE soilwat）的 1 nm 光谱计算
// 主要模块：
//   1. readOptCoeff：读取 optipar_new.csv（PROSPECT/BSM 系数，400-2400 nm 共 2001 行 18 列）
//   3. bsm：土壤反射率（干土 GSV 三分量 + 含水量的水膜 Poisson 混合）
// 数据流：scene/classes 提供 LeafOptics/SoilOptics 参数；shortwave / image 逐波段取得叶片
//         反射率/透射率与土壤反射率，再交给冠层闭合（canopy.cpp）和节点辐射度（radiosity）
// 约定：光谱网格固定为 400-2400 nm，间隔 1 nm（kSpectralCount = 2001）；
//       全部用 float 计算，与 TiRT/SCOPE 的 fluspect、soilopt 数值逐项保留（见 docs/stream-porting.md）
// 来源：base/soilopt.py（BSM）
// ==========================================================================

#include "optics.h"
#include "../../optics/bsm_soil.h"
#include "../../optics/leaf_optics.h"
#include "constants.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace stream {
namespace {

// 工具：把路径转成 UTF-8 字符串用于错误信息（避免本地代码页导致乱码）。
std::string displayPath(const std::filesystem::path& path)
{
    const auto text = path.u8string();
    return std::string(text.begin(), text.end());
}

}  // namespace

// 模块：读取 PROSPECT/BSM 系数表 CSV（首行为表头，跳过）。
// 输出：OptCoeff 的 18 个列向量，列顺序与 columns[] 数组一致（波长、折射率 nr、各吸收系数、
//       水的折射率 nw、GSV 土壤基函数 gsv1-3 等）。
// 说明：列数不足 18 或行数不是 2001（400-2400 nm）都直接报错，避免静默使用残缺光谱。
OptCoeff readOptCoeff(const std::filesystem::path& file)
{
    std::ifstream input(file);
    if (!input) throw std::runtime_error("找不到 PROSPECT/BSM 系数：" + displayPath(file));
    std::string line;
    std::getline(input, line);
    OptCoeff coeff;
    std::vector<float>* columns[] = {&coeff.wl, &coeff.nr, &coeff.kab, &coeff.kca, &coeff.ks, &coeff.kw, &coeff.kdm,
        &coeff.phiI, &coeff.phiII, &coeff.kcaV, &coeff.kcaZ, &coeff.kcant, &coeff.kcaV2, &coeff.phi,
        &coeff.gsv1, &coeff.gsv2, &coeff.gsv3, &coeff.nw};
    while (std::getline(input, line)) {
        if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
        std::vector<std::string> fields;
        std::stringstream stream(line);
        std::string field;
        while (std::getline(stream, field, ',')) fields.push_back(field);
        if (fields.size() < 18) throw std::runtime_error("PROSPECT/BSM 系数列数不足：" + displayPath(file));
        for (int column = 0; column < 18; ++column) columns[column]->push_back(std::stof(fields[column]));
    }
    if (coeff.wl.size() != kSpectralCount) throw std::runtime_error("PROSPECT/BSM 系数须覆盖 400–2400 nm 共 2001 行");
    return coeff;
}

// 模块：BSM（Brightness-Shape-Moisture）土壤反射率（SCOPE soilopt）。
// 输入：SoilOptics（brightness 亮度 B；latitude/longitude 是 BSM 光谱形状参数，
//       不是地理经纬度）与体积含水量 moisture（>1 按百分数，再限幅到 0.05-0.55）。
// 输出：reflectance（与系数表等长，即 kSpectralCount 个值）。
// 2026-12-08 公式统一（规范 §1.12）：湿土逐波长计算（SCOPE soilwat）移到共用的 shared/optics/bsm_soil.h
// （leafoptics::soilwatReflectance，FacetEB/VoxelEB 的 compo.cpp 调用同一函数），这里只合成干土反射率并逐波长调用；结果逐位不变。
void bsm(const OptCoeff& coeff, const SoilOptics& soil, float moisture, std::vector<float>& reflectance)
{
    const float B = soil.brightness;
    const float rd = static_cast<float>(3.1415926 / 180.0);
    const float f1 = B * std::sin(soil.latitude * rd);
    const float f2 = B * std::cos(soil.latitude * rd) * std::sin(soil.longitude * rd);
    const float f3 = B * std::cos(soil.latitude * rd) * std::cos(soil.longitude * rd);
    const size_t count = coeff.gsv1.size();
    reflectance.assign(count, 0.0f);
    for (size_t k = 0; k < count; k++) {
        // 干土反射率 rdry = 三条 GSV 基函数的加权和（权重来自 B 与 latitude/longitude）；湿土由共用内核给出。
        const float rdry = coeff.gsv1[k] * f1 + coeff.gsv2[k] * f2 + coeff.gsv3[k] * f3;
        reflectance[k] = leafoptics::soilwatReflectance(rdry, coeff.kw[k], coeff.nw[k], moisture);
    }
}

}  // namespace stream
