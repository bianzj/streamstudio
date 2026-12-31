// ==========================================================================
// 文件：optics.cpp
// 功能：叶片光学 PROSPECT 系数表读取与 2500 nm 扩展、土壤光谱 BSM（SCOPE soilwat）、
//       以及水体 / 冰雪 / 城市不透水面等非植被地物的 400–2500 nm 物理光谱与自定义光谱重采样。
// 约定：
//   - optipar_new.csv 固定 400–2400 nm（kSpectralCount = 2001），与 3D 引擎及 EB 短波完全一致；
//   - extendOptCoeffToOpticalGrid 在保留前 2001 点逐位不变的前提下，平滑补齐 2401–2500 nm（共 2101 点）；
//   - 内置非植被光谱与自定义光谱均在 400–2500 nm（kOpticalSpectralCount = 2101，1 nm 步长）上定义。
// ==========================================================================

#include "optics.h"
#include "../../optics/bsm_soil.h"
#include "../../optics/leaf_optics.h"
#include "constants.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <string>

namespace stream {
namespace {

// 将文件系统路径转换成诊断消息使用的字符串。
std::string displayPath(const std::filesystem::path& path)
{
    const auto text = path.u8string();
    return std::string(text.begin(), text.end());
}

// 作用：将 (波长 nm, 值) 升序控制点线性插值到 400–2500 nm 网格（端点外推取边界值），输出限幅 [0, 1]。
std::vector<float> interpolateAnchors(const std::vector<std::pair<double, double>>& rawPoints)
{
    if (rawPoints.empty()) throw std::runtime_error("光谱控制点为空");
    std::vector<std::pair<double, double>> points;
    points.reserve(rawPoints.size());
    for (const auto& [rawWl, rawVal] : rawPoints) {
        if (!std::isfinite(rawWl) || !std::isfinite(rawVal) || rawWl <= 0.0) continue;
        // 波长 ≤ 20 视为 μm（兼容引擎 VNIR_*.txt 等 0.4–2.5 μm 光谱文件）。
        const double wl = rawWl <= 20.0 ? rawWl * 1000.0 : rawWl;
        points.emplace_back(wl, std::clamp(rawVal, 0.0, 1.0));
    }
    if (points.empty()) throw std::runtime_error("光谱没有有效的 (波长, 反射率) 点");
    std::sort(points.begin(), points.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

    std::vector<float> out(static_cast<size_t>(kOpticalSpectralCount), 0.0f);
    size_t cursor = 0;
    for (int i = 0; i < kOpticalSpectralCount; ++i) {
        const double wl = static_cast<double>(kFirstWavelength + i);
        if (wl <= points.front().first) {
            out[static_cast<size_t>(i)] = static_cast<float>(points.front().second);
            continue;
        }
        if (wl >= points.back().first) {
            out[static_cast<size_t>(i)] = static_cast<float>(points.back().second);
            continue;
        }
        while (cursor + 1 < points.size() && points[cursor + 1].first < wl) ++cursor;
        const double x0 = points[cursor].first, x1 = points[cursor + 1].first;
        const double y0 = points[cursor].second, y1 = points[cursor + 1].second;
        const double t = x1 > x0 ? (wl - x0) / (x1 - x0) : 0.0;
        out[static_cast<size_t>(i)] = static_cast<float>(std::clamp(y0 + t * (y1 - y0), 0.0, 1.0));
    }
    return out;
}

}  // namespace

// 从光学系数文件读取叶片与土壤模型使用的采样表。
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
    if (coeff.wl.size() != static_cast<size_t>(kSpectralCount))
        throw std::runtime_error("PROSPECT/BSM 系数须覆盖 400–2400 nm 共 2001 行");
    return coeff;
}

// 作用：将 400–2400 nm（2001 点）的 OptCoeff 扩展到 400–2500 nm（2101 点）。
// 400–2400 nm 保持与原表逐位完全相同；2401–2500 nm 按 PROSPECT-D / BSM 2.4–2.5 μm 强水/纤维素吸收尾平滑延续。
OptCoeff extendOptCoeffToOpticalGrid(const OptCoeff& base)
{
    OptCoeff ext = base;
    if (ext.wl.size() >= static_cast<size_t>(kOpticalSpectralCount)) return ext;
    const size_t baseN = ext.wl.size();
    if (baseN == 0) return ext;
    const float nr0 = ext.nr.back();
    const float kw0 = ext.kw.back();
    const float kdm0 = ext.kdm.back();
    const float gsv10 = ext.gsv1.back();
    const float gsv20 = ext.gsv2.back();
    const float gsv30 = ext.gsv3.back();
    const float nw0 = ext.nw.back();
    const int extra = kOpticalSpectralCount - static_cast<int>(baseN);
    for (int step = 1; step <= extra; ++step) {
        const float u = static_cast<float>(step) / static_cast<float>(extra);  // 0..1 over 2401..2500 nm
        ext.wl.push_back(static_cast<float>(kFirstWavelength + static_cast<int>(baseN) - 1 + step));
        ext.nr.push_back(nr0 - 0.0138f * u);
        ext.kab.push_back(0.0f);
        ext.kca.push_back(0.0f);
        ext.ks.push_back(0.0f);
        // 2400→2500 nm 接近 2.55 μm 液态水基频吸收边与纤维素/木质素组合带，kw/kdm 平滑递增。
        ext.kw.push_back(kw0 + 34.4f * (0.4f * u + 0.6f * u * u));
        ext.kdm.push_back(kdm0 + 7.2f * u);
        ext.phiI.push_back(0.0f);
        ext.phiII.push_back(0.0f);
        ext.kcaV.push_back(0.0f);
        ext.kcaZ.push_back(0.0f);
        ext.kcant.push_back(0.0f);
        ext.kcaV2.push_back(0.0f);
        ext.phi.push_back(0.0f);
        ext.gsv1.push_back(gsv10 * (1.0f - 0.15f * u));
        ext.gsv2.push_back(gsv20 * (1.0f - 0.15f * u));
        ext.gsv3.push_back(gsv30 * (1.0f - 0.035f * u));
        ext.nw.push_back(nw0 - 0.015f * u);
    }
    return ext;
}

// 根据土壤光谱基和水分条件计算 BSM 反射率。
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
        const float rdry = coeff.gsv1[k] * f1 + coeff.gsv2[k] * f2 + coeff.gsv3[k] * f3;
        reflectance[k] = leafoptics::soilwatReflectance(rdry, coeff.kw[k], coeff.nw[k], moisture);
    }
}

// 按非植被地物类型选择内置反射谱并映射到光学网格。
std::vector<float> builtinSurfaceSpectrum(SurfaceSpectrumKind kind, float scale)
{
    std::vector<std::pair<double, double>> anchors;
    switch (kind) {
    case SurfaceSpectrumKind::Water:
        // 自然内陆/近岸水体典型冠层顶等效反射率（蓝绿光峰 ~0.045，红光 ~0.018，NIR/SWIR 强吸收 <0.005）
        anchors = {
            {400, 0.032}, {443, 0.042}, {490, 0.048}, {555, 0.045}, {600, 0.030},
            {665, 0.018}, {705, 0.014}, {740, 0.009}, {842, 0.005}, {940, 0.003},
            {1050, 0.0025}, {1240, 0.002}, {1610, 0.0015}, {2200, 0.0012}, {2500, 0.001}
        };
        break;
    case SurfaceSpectrumKind::Snow:
        // 中等粒径积雪反射率（可见光高反射 ~0.90，1.03 μm 冰吸收谷 ~0.68，1.50/2.00 μm 深吸收谷 ~0.04）
        anchors = {
            {400, 0.91}, {500, 0.92}, {600, 0.91}, {700, 0.89}, {800, 0.86},
            {865, 0.83}, {950, 0.77}, {1030, 0.68}, {1100, 0.72}, {1200, 0.50},
            {1260, 0.36}, {1350, 0.25}, {1450, 0.07}, {1500, 0.045}, {1610, 0.075},
            {1750, 0.13}, {1850, 0.17}, {1950, 0.055}, {2000, 0.035}, {2150, 0.08},
            {2240, 0.11}, {2350, 0.05}, {2450, 0.03}, {2500, 0.025}
        };
        break;
    case SurfaceSpectrumKind::Impervious:
        // 城市综合不透水面（沥青/混凝土混合，可见光 0.10–0.15，SWIR 0.17–0.20，2.33 μm 轻微碳酸盐吸收）
        anchors = {
            {400, 0.105}, {490, 0.118}, {560, 0.130}, {665, 0.145}, {740, 0.155},
            {865, 0.165}, {1050, 0.178}, {1240, 0.188}, {1610, 0.198}, {1900, 0.192},
            {2130, 0.190}, {2200, 0.185}, {2330, 0.168}, {2400, 0.170}, {2500, 0.165}
        };
        break;
    case SurfaceSpectrumKind::UrbanRoof:
        // 城市屋顶（浅灰混凝土/瓦片综合，可见光 0.15–0.22，SWIR 0.24–0.28）
        anchors = {
            {400, 0.140}, {490, 0.165}, {560, 0.185}, {665, 0.210}, {865, 0.230},
            {1240, 0.255}, {1610, 0.275}, {2150, 0.255}, {2330, 0.225}, {2500, 0.215}
        };
        break;
    case SurfaceSpectrumKind::UrbanWall:
        // 城市墙面（水泥/砂浆立面，可见光 0.19–0.26，SWIR 0.28–0.32）
        anchors = {
            {400, 0.185}, {490, 0.215}, {560, 0.240}, {665, 0.265}, {865, 0.285},
            {1240, 0.305}, {1610, 0.315}, {2150, 0.295}, {2330, 0.260}, {2500, 0.245}
        };
        break;
    case SurfaceSpectrumKind::UrbanStreet:
        // 城市沥青路面（较暗，可见光 0.08–0.12，SWIR 0.14–0.17）
        anchors = {
            {400, 0.082}, {490, 0.092}, {560, 0.102}, {665, 0.112}, {865, 0.128},
            {1240, 0.145}, {1610, 0.162}, {2150, 0.158}, {2330, 0.142}, {2500, 0.138}
        };
        break;
    }
    auto spectrum = interpolateAnchors(anchors);
    if (std::isfinite(scale) && scale > 0.0f && std::abs(scale - 1.0f) > 1e-6f) {
        for (float& v : spectrum) v = std::clamp(v * scale, 0.0f, 1.0f);
    }
    return spectrum;
}

// 把原始波长和反射率对重采样到统一的光学波长轴。
std::vector<float> resampleSpectrumToOpticalGrid(const std::vector<std::pair<double, double>>& points)
{
    return interpolateAnchors(points);
}

// 读取外部反射谱并整理成模型的波长采样序列。
std::vector<float> readReflectanceSpectrumFile(const std::filesystem::path& file)
{
    std::ifstream input(file);
    if (!input) throw std::runtime_error("无法读取反射率光谱文件：" + displayPath(file));
    std::vector<std::vector<double>> rows;
    std::string line;
    while (std::getline(input, line)) {
        const auto pos = line.find_first_not_of(" \t\r\n");
        if (pos == std::string::npos || line[pos] == '#') continue;
        std::replace(line.begin(), line.end(), ',', ' ');
        std::replace(line.begin(), line.end(), '\t', ' ');
        std::replace(line.begin(), line.end(), ';', ' ');
        std::istringstream stream(line);
        std::vector<double> values;
        for (double value = 0.0; stream >> value;) values.push_back(value);
        if (values.size() >= 2) rows.push_back(std::move(values));
    }
    // 2026-12-26：波谱库（assets/spectral-library）按行存：第 1 行波长、第 2 行反射率、第 3 行可选透射率。
    // 原来一律按两列读，这类文件每行只取前两个数，得到错误光谱且不报错。
    const bool byRow = (rows.size() == 2 || rows.size() == 3) && rows[0].size() >= 3 && rows[1].size() == rows[0].size() &&
        rows[0].front() > 0.0 && std::adjacent_find(rows[0].begin(), rows[0].end(), std::greater_equal<double>()) == rows[0].end();
    std::vector<std::pair<double, double>> points;
    const auto add = [&](double wl, double refl) {
        if (!std::isfinite(wl) || !std::isfinite(refl) || wl <= 0.0) return;
        // 明显超出 0–1（百分数或格式不对）时报错，由调用方警告并回退，不再静默截断成 1。
        if (refl > 1.5) throw std::runtime_error("反射率光谱文件的反射率须为 0–1：" + displayPath(file));
        points.emplace_back(wl, refl);
    };
    if (byRow) for (size_t k = 0; k < rows[0].size(); ++k) add(rows[0][k], rows[1][k]);
    else for (const auto& row : rows) add(row[0], row[1]);
    if (points.size() < 2) throw std::runtime_error("反射率光谱文件有效点少于 2 个：" + displayPath(file));
    return interpolateAnchors(points);
}

}  // namespace stream
