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
//       不是地理经纬度）与体积含水量 moisture（内部限幅到 0.05-0.55）。
// 输出：reflectance（与系数表等长，即 kSpectralCount 个值）。
void bsm(const OptCoeff& coeff, const SoilOptics& soil, float moisture, std::vector<float>& reflectance)
{
    const float B = soil.brightness;
    const float SMCp = 0.25f;
    const float film = 0.015f;
    const float rd = static_cast<float>(3.1415926 / 180.0);
    const float f1 = B * std::sin(soil.latitude * rd);
    const float f2 = B * std::cos(soil.latitude * rd) * std::sin(soil.longitude * rd);
    const float f3 = B * std::cos(soil.latitude * rd) * std::cos(soil.longitude * rd);
    const size_t count = coeff.gsv1.size();
    reflectance.assign(count, 0.0f);
    for (size_t k = 0; k < count; k++) {
        // 步骤 1：干土反射率 rdry = 三条 GSV 基函数的加权和（权重来自 B 与 latitude/longitude）。
        // 步骤 2：由 rdry 与水的折射率 nw 得到水膜背面反射 rbac、水膜内界面反射 p 与水面反射 Rw。
        const float rdry = coeff.gsv1[k] * f1 + coeff.gsv2[k] * f2 + coeff.gsv3[k] * f3;
        const float rbac = 1 - (1 - rdry) * (rdry * leafoptics::interfaceTransmittance(90, static_cast<float>(2.0 / coeff.nw[k])) / leafoptics::interfaceTransmittance(90, 2.0f) + 1 - rdry);
        const float p = 1 - leafoptics::interfaceTransmittance(90, coeff.nw[k]) / coeff.nw[k] / coeff.nw[k];
        const float Rw = 1 - leafoptics::interfaceTransmittance(40, coeff.nw[k]);
        // 步骤 3：含水量限幅到 [0.05, 0.55]，归一化 mu = (water - 0.05) / SMCp（SMCp = 0.25）。
        const float water = std::clamp(moisture, 0.05f, 0.55f);
        const float mu = static_cast<float>((water - 0.05) / SMCp);
        // SCOPE BSM: soil moisture at or below 5 % leaves the dry spectrum unchanged.
        if (mu <= 0) {
            reflectance[k] = rdry;
            continue;
        }
        // SCOPE soilwat (2026-11-20, as TiRT base/soilopt.py _soilwat): Poisson mixture of k = 0..6 water films,
        // tw = exp(-2 kw film k) is the two-way film transmittance and enters numerator and denominator of
        // Rwet_k. The former closed form (single-pass tw, tw missing in Radd, no 6-film truncation) gave SWIR
        // reflectances 10-20 % too high for wet soil.
        double total = static_cast<double>(rdry) * std::exp(-static_cast<double>(mu));
        for (int films = 1; films <= 6; ++films) {
            const double weight = std::exp(-static_cast<double>(mu) + films * std::log(static_cast<double>(mu)) - std::lgamma(films + 1.0));
            const double tw = std::exp(-2.0 * coeff.kw[k] * film * films);
            const double wet = Rw + (1.0 - Rw) * (1.0 - p) * tw * rbac / (1.0 - p * tw * rbac);
            total += weight * wet;
        }
        reflectance[k] = static_cast<float>(total);
    }
}

}  // namespace stream
