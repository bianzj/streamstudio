// ==========================================================================
// 文件：hapke.h
// 功能：粗糙土壤的方向发射率（Hapke 形式，TiRT soilopt.hapke_emissivity）及其查表
// 主要模块：
//   1. hapkeEmissivity：给定观测天顶角、粗糙参数 K 与单次散射反照率 w 的方向发射率
//   2. hapkeHemisphericalEmissivity：余弦加权半球平均（闭式积分，2026-12-10 起；原为 180 段中点法）
//   3. hapkeAlbedoForHemispherical：二分法反求使半球发射率等于地类给定值的 b（再换算 w）
//   4. hapkeDirectionalEmissivity：由半球发射率直接得到方向发射率
//   5. SoilEmissivityTable：按观测天顶角（0.1° 间隔）的发射率查找表
// 数据流：地类/配置给出土壤半球发射率（含水量插值后，见 soil_emissivity.h）→ 反求 w →
//         热红外成像按观测方向取方向发射率；宽带能量平衡仍使用半球发射率
// 约定：角度为度；发射率 0-1；K 为 Hapke 粗糙/几何参数（下限 1e-8 防除零）；
//       w 限制在 [0, 0.999999]
// ==========================================================================

#pragma once
#include "constants.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace stream {

// Directional emissivity of a rough soil, TiRT base/soilopt.py hapke_emissivity:
//   b    = sqrt(1 - w)                 (w = single-scattering albedo)
//   e(z) = b (1 + 2 cos z / K) / (1 + 2 cos z b / K)
// The cosine-weighted hemispherical mean of e(z) decreases with w, so the single-scattering albedo is solved until
// the hemispherical mean equals the class value from classes.json. The broadband energy balance keeps using the
// hemispherical emissivity, so only the observed directional radiance changes (it falls towards grazing view).
inline double hapkeEmissivity(double viewZenithDeg, double K, double albedo)
{
    const double k = std::max(K, 1e-8);
    const double w = std::clamp(albedo, 0.0, 0.999999);
    const double base = std::sqrt(1.0 - w);
    const double term = 2.0 * std::cos(std::clamp(viewZenithDeg, 0.0, 89.999) * kPi / 180.0) / k;
    return std::clamp(base * (1.0 + term) / (1.0 + term * base), 0.0, 1.0);
}

// 说明：半球平均 = ∫ e(z)·2μ dμ（μ = cos z）。该积分对 e(μ)=b(1+2μ/K)/(1+2μb/K) 可解析求出
//   （b = √(1−w)，u = 2b/K）：
//     E(b) = (2/(a²b²)) · [u²/2 + (b−1)u + (1−b)·ln(1+u)]，a = 2/K
//   2026-12-10：由 180 段中点法改为闭式（与原积分差 < 1e-5，但精确且更快），着色器
//   background_hapke.glsl 使用同一闭式与同一反求（同一个锚定），CPU 与 GPU 发射率一致。
inline double hapkeHemisphericalEmissivityFromBase(double K, double base)
{
    const double k = std::max(K, 1e-6);
    const double b = std::clamp(base, 1e-6, 1.0);
    const double a = 2.0 / k;
    const double u = a * b;
    const double value = (2.0 / (a * a * b * b)) * (0.5 * u * u + (b - 1.0) * u + (1.0 - b) * std::log1p(u));
    return std::clamp(value, 0.0, 1.0);
}

// 对方向发射率作半球积分，得到可与输入目标比较的发射率。
inline double hapkeHemisphericalEmissivity(double K, double albedo)
{
    const double w = std::clamp(albedo, 0.0, 0.999999);
    return hapkeHemisphericalEmissivityFromBase(K, std::sqrt(std::max(1.0 - w, 0.0)));
}

// 说明：target 不小于 1（b = 1 时的半球发射率）时返回 0；否则二分 60 次，利用半球发射率随 b
//       单调上升的性质，直接解出 b 再换算 w = 1 − b²。
// Single-scattering albedo whose hemispherical emissivity equals `target` (bisection in b; monotone increasing).
inline double hapkeAlbedoForHemispherical(double K, double target)
{
    if (!(target < 1.0)) return 0.0;
    const double goal = std::clamp(target, 0.0, 1.0);
    double low = 1e-6, high = 1.0;
    for (int iteration = 0; iteration < 60; ++iteration) {
        const double mid = 0.5 * (low + high);
        if (hapkeHemisphericalEmissivityFromBase(K, mid) < goal) low = mid;
        else high = mid;
    }
    const double b = 0.5 * (low + high);
    return std::clamp(1.0 - b * b, 0.0, 0.999999);
}

// 作用：由半球发射率与 K 直接求某观测天顶角的方向发射率（每次都重新二分，批量调用请用下面的查表）。
inline double hapkeDirectionalEmissivity(double viewZenithDeg, double K, double hemisphericalEmissivity)
{
    return hapkeEmissivity(viewZenithDeg, K, hapkeAlbedoForHemispherical(K, hemisphericalEmissivity));
}

// 模块：方向发射率查找表。build 一次反求 w 并填表（0-90°、0.1° 步长）；
//       at 按观测天顶角线性插值，输入非有限值时取天顶（0°）值。
// View-zenith lookup: the albedo is solved once, then the table is filled with e(z) for that albedo.
class SoilEmissivityTable {
public:
    // 由半球发射率反求反照率，再按 0.1° 间隔填充方向表。
    void build(double K, double hemisphericalEmissivity)
    {
        const double target = std::clamp(hemisphericalEmissivity, 1e-6, 1.0);
        albedo_ = hapkeAlbedoForHemispherical(K, target);
        k_ = std::max(K, 1e-8);
        for (int step = 0; step <= kSteps; ++step) values_[step] = hapkeEmissivity(90.0 * step / kSteps, k_, albedo_);
    }
    // 对观测天顶角线性插值，非有限角度采用天顶值。
    double at(double viewZenithDeg) const
    {
        if (!std::isfinite(viewZenithDeg)) return values_[0];
        const double position = std::clamp(viewZenithDeg, 0.0, 90.0) / 90.0 * kSteps;
        const int index = std::min(static_cast<int>(position), kSteps - 1);
        const double fraction = position - index;
        return values_[index] * (1.0 - fraction) + values_[index + 1] * fraction;
    }
    // 返回建表时反求的单次散射反照率。
    double albedo() const { return albedo_; }
    // 2026-12-11：GPU 成像上传整张表（pixel_imaging.comp hapkeAt 按同一规则插值）。
    static constexpr int steps() { return kSteps; }
    // 只读访问含两个端点的 901 个角度样本。
    const std::array<double, 901>& values() const { return values_; }

private:
    static constexpr int kSteps = 900;  // 0.1 deg
    double k_ = 1.0, albedo_ = 0.0;
    std::array<double, kSteps + 1> values_{};
};

}  // namespace stream
