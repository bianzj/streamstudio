// ==========================================================================
// 文件：microwave.h
// 功能：被动微波陆表正向观测算子（Mironov 介电模型 → Fresnel 功率反射率 → Q/H/N 粗糙度 → τ–ω 植被辐射传输），
//   header-only；供 PixelRT / PixelEB 全波段模拟调用（配置级能力，不在界面显式展示）。
// 来源与一致性：
//   物理链路源自 MWRTM（MIT 许可，见同目录 LICENSE-MWRTM），公式与缺省参数与 STREAM 公共观测核心
//   （stream_core.hpp / microwave.py）逐项对齐：
//     - 1.41 / 6.925 / 10.65 GHz（±0.5 GHz 窗口内）Q 值逐位一致（0.0327 / 0.2783 / 0.3143）；
//     - 其他频段（0.5–100 GHz）按三锚点分段线性插值/边界钳位，支持显式 q 覆盖，不中止运行（健壮优先）。
//   另提供水面/海面（SurfaceKind::Water）Stogryn 盐水 Debye 介电 + 风浪几何光学粗糙面 + 白冠的发射率（microwaveSeaSurface），
//   大气传输见 microwave_atmosphere.h。
// 约定：频率 GHz，含水量 m³ m⁻³（>1 且 ≤80 按百分数 ÷100），温度 K，入射角度（0–70°），
//   粗糙度 RMS 与相关长度 mm，VWC kg m⁻²；单像元输入越界时不抛异常，返回 ok=false 与 NaN。
// ==========================================================================

#pragma once

#include "constants.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <string>

namespace stream {

constexpr int kMaxMicrowaveBands = 64;
constexpr double kMicrowaveFreqMinGHz = 0.5;
constexpr double kMicrowaveFreqMaxGHz = 100.0;
constexpr double kMicrowaveMaxIncidenceDeg = 70.0;

// 缺省物理参数（与 stream_core.hpp / microwave.py 保持一致）
constexpr double kDefaultMicrowaveClay = 0.30;
constexpr double kDefaultMicrowaveRmsMm = 20.0;
constexpr double kDefaultMicrowaveCorrMm = 200.0;
constexpr double kDefaultMicrowaveOmega = 0.05;
constexpr double kDefaultMicrowaveB = 0.10;
constexpr double kDefaultMicrowaveVwcPerLai = 0.50;
constexpr double kDefaultMicrowaveMaxVwc = 5.0;

// 非土壤固体缺省复介电常数 ε = ε' + iε''（Ulaby & Long 2014 典型值）；被动微波、主动微波 SAR、
// 像元与三维体元/面元共用同一组取值（参数一致性：只在此处定义）。
constexpr double kBuildingPermittivityRe = 5.5, kBuildingPermittivityIm = 0.5;  // 混凝土/砖墙/沥青
constexpr double kWoodPermittivityRe = 8.0, kWoodPermittivityIm = 2.0;          // 潮湿树干/枝条
constexpr double kMetalPermittivityRe = 1.0, kMetalPermittivityIm = 1.0e6;      // 船体钢板/金属/光伏边框
constexpr double kOtherPermittivityRe = 4.5, kOtherPermittivityIm = 0.4;        // 其他干固体

// 水面/海面（被动、主动、像元与三维共用同一组键名与缺省）：
//   waterWindMs：海面 10 m 风速，缺省 4 m s⁻¹（主动雷达 Bragg/准镜面与被动粗糙海面发射率同一缺省）；
//   waterSalinityPsu：盐度，缺省 0 psu（内陆淡水；海洋场景配置 35 psu）。
constexpr double kDefaultWaterWindMs = 4.0;
constexpr double kDefaultWaterSalinityPsu = 0.0;
constexpr double kVacuumPermittivity = 8.854e-12;  // F m⁻¹（与 Mironov 模型同一取值）

// 作用：Cox & Munk (1954) 海面总均方斜率 σ² = 0.003 + 5.12×10⁻³·U（U 为 12.5 m 风速，m s⁻¹）。
// 主动雷达准镜面项与被动粗糙海面几何光学发射率共用。
inline double coxMunkSlopeVariance(double windSpeedMs)
{
    return 0.003 + 5.12e-3 * std::clamp(windSpeedMs, 0.0, 60.0);
}

// 作用：Monahan & O'Muircheartaigh (1980) 白冠（泡沫）覆盖率 F = 2.95×10⁻⁶·U^3.52，限幅 [0, 1]。
inline double seaFoamFraction(double windSpeedMs)
{
    if (!std::isfinite(windSpeedMs) || windSpeedMs <= 0.0) return 0.0;
    return std::clamp(2.95e-6 * std::pow(windSpeedMs, 3.52), 0.0, 1.0);
}

// 作用：Stogryn (1972) 泡沫发射率 e_p(f, θ) = [(208 + 1.29 f)/T]·F_p(θ)（θ 单位度，结果限幅 [0, 1]）。
inline std::array<double, 2> seaFoamEmissivity(double frequencyGHz, double waterTempK, double incidenceDeg)
{
    const double th = std::clamp(incidenceDeg, 0.0, 89.5);
    const double e0 = std::clamp((208.0 + 1.29 * frequencyGHz) / std::max(waterTempK, 100.0), 0.0, 1.0);
    const double fh = 1.0 - 1.748e-3 * th - 7.336e-5 * th * th + 1.044e-7 * th * th * th;
    const double fv = 1.0 - 9.946e-4 * th + 3.218e-5 * th * th - 1.187e-6 * th * th * th + 7.0e-20 * std::pow(th, 10.0);
    return {std::clamp(e0 * fh, 0.0, 1.0), std::clamp(e0 * fv, 0.0, 1.0)};
}

struct MicrowaveBand {
    std::string name;
    double frequencyGHz = 1.41;
    double clayFraction = kDefaultMicrowaveClay;
    double roughnessRmsMm = kDefaultMicrowaveRmsMm;
    double correlationLengthMm = kDefaultMicrowaveCorrMm;
    double omega = kDefaultMicrowaveOmega;
    double bFactor = kDefaultMicrowaveB;
    double vwcPerLai = kDefaultMicrowaveVwcPerLai;
    double maxVwc = kDefaultMicrowaveMaxVwc;
    double qOverride = -1.0;  // >= 0 时显式覆盖 Q/H/N 的极化混合系数 Q（[0, 0.5]）
    bool clayOverride = false;
    bool rmsOverride = false;
    bool corrOverride = false;
};

struct MicrowaveResult {
    double tbH = std::numeric_limits<double>::quiet_NaN();
    double tbV = std::numeric_limits<double>::quiet_NaN();
    double emissivityH = std::numeric_limits<double>::quiet_NaN();
    double emissivityV = std::numeric_limits<double>::quiet_NaN();
    double vwc = std::numeric_limits<double>::quiet_NaN();
    double canopyTransmissivity = std::numeric_limits<double>::quiet_NaN();  // 单程植被透过率 γ（水体 = 1），大气反射项用
    double qUsed = std::numeric_limits<double>::quiet_NaN();
    bool qInterpolated = false;
    bool ok = false;
};

// 作用：求 Q/H/N 粗糙度模型的极化混合系数 Q。
// L (1.41 GHz)、C (6.925 GHz)、X (10.65 GHz) 三个 ±0.5 GHz 窗口与 stream_core.hpp 逐位一致；
// 显式 qOverride ∈ [0, 0.5] 时优先采用；其余频段在三锚点间分段线性插值并在边界外钳位，置 interpolated=true。
inline double microwaveQhnQ(double frequencyGHz, double qOverride = -1.0, bool* interpolated = nullptr)
{
    if (interpolated) *interpolated = false;
    if (std::isfinite(qOverride) && qOverride >= 0.0)
        return std::clamp(qOverride, 0.0, 0.5);
    if (std::abs(frequencyGHz - 1.41) < 0.5) return 0.0327;
    if (std::abs(frequencyGHz - 6.925) < 0.5) return 0.2783;
    if (std::abs(frequencyGHz - 10.65) < 0.5) return 0.3143;
    if (interpolated) *interpolated = true;
    if (frequencyGHz <= 1.41) return 0.0327;
    if (frequencyGHz < 6.925) return 0.0327 + (0.2783 - 0.0327) * (frequencyGHz - 1.41) / (6.925 - 1.41);
    if (frequencyGHz < 10.65) return 0.2783 + (0.3143 - 0.2783) * (frequencyGHz - 6.925) / (10.65 - 6.925);
    return 0.3143;
}

// 作用：Mironov et al. (2009) 土壤复介电常数模型（与 stream_core::mironov / microwave.py 逐项一致）。
inline std::complex<double> mironovDielectric(double frequencyGHz, double soilMoisture, double clayFraction)
{
    const double hz = frequencyGHz * 1.0e9;
    const double nd = 1.634 - 0.539 * clayFraction + 0.2748 * clayFraction * clayFraction;
    const double kd = 0.03952 - 0.04038 * clayFraction;
    const double transition = 0.02863 + 0.30673 * clayFraction;
    const auto water = [&](double e0, double tau, double sigma) {
        const double omega = 2.0 * kPi * hz * tau;
        const double delta = (e0 - 4.9) / (1.0 + omega * omega);
        const double re = 4.9 + delta;
        const double im = delta * omega + sigma / (2.0 * kPi * 8.854e-12 * hz);
        const double mag = std::hypot(re, im);
        return std::array<double, 2>{std::sqrt(0.5 * (mag + re)), std::sqrt(0.5 * (mag - re))};
    };
    const auto b = water(79.8 - 85.4 * clayFraction + 32.7 * clayFraction * clayFraction,
                         1.062e-11 + 3.450e-12 * clayFraction, 0.3112 + 0.467 * clayFraction);
    const auto u = water(100.0, 8.5e-12, 0.3631 + 1.217 * clayFraction);
    const double bw = std::min(soilMoisture, transition);
    const double fw = std::max(soilMoisture - transition, 0.0);
    const double n = nd + (b[0] - 1.0) * bw + (u[0] - 1.0) * fw;
    const double k = kd + b[1] * bw + u[1] * fw;
    return {n * n - k * k, 2.0 * n * k};
}

// 作用：空气–介质平界面的 Fresnel 功率反射率（返回 {Rh, Rv}）。
inline std::array<double, 2> fresnelPowerReflectivity(double incidenceDeg, const std::complex<double>& permittivity)
{
    const double rad = incidenceDeg * (kPi / 180.0);
    const double mu = std::cos(rad);
    const auto root = std::sqrt(permittivity);
    const auto sinT = std::sin(rad) / root;
    const auto cosT = std::sqrt(std::complex<double>(1.0, 0.0) - sinT * sinT);
    const double rh = std::norm((mu - root * cosT) / (mu + root * cosT));
    const double rv = std::norm((cosT - root * mu) / (cosT + root * mu));
    return {rh, rv};
}

// 作用：单表面被动微波局地极化反射率/发射率（供一维 Pixel 与三维 Voxel/Facet 共用）。
struct MicrowaveSurface {
    double eh = std::numeric_limits<double>::quiet_NaN();
    double ev = std::numeric_limits<double>::quiet_NaN();
    double rh = std::numeric_limits<double>::quiet_NaN();
    double rv = std::numeric_limits<double>::quiet_NaN();
    double qUsed = std::numeric_limits<double>::quiet_NaN();
    bool qInterpolated = false;
    bool ok = false;
};

// 作用：任意复介电常数表面（含可选 Q/H/N 粗糙度；rmsMm <= 0 为光滑 Fresnel）。
// allowHighAngle=true 允许三维斜坡/墙面在 (70°, 89.5°] 掠射角下保持连续有限输出。
inline MicrowaveSurface microwaveDielectricSurface(const std::complex<double>& permittivity,
                                                   double incidenceDeg,
                                                   double frequencyGHz,
                                                   double roughnessRmsMm = 0.0,
                                                   double correlationLengthMm = kDefaultMicrowaveCorrMm,
                                                   double qOverride = -1.0,
                                                   bool allowHighAngle = true)
{
    MicrowaveSurface out;
    const double maxDeg = allowHighAngle ? 89.5 : kMicrowaveMaxIncidenceDeg;
    if (!std::isfinite(permittivity.real()) || !std::isfinite(permittivity.imag()) ||
        !std::isfinite(incidenceDeg) || !std::isfinite(frequencyGHz) ||
        !std::isfinite(roughnessRmsMm) || !std::isfinite(correlationLengthMm))
        return out;
    if (incidenceDeg < 0.0 || (!allowHighAngle && incidenceDeg > maxDeg)) return out;
    const double deg = std::clamp(incidenceDeg, 0.0, maxDeg);
    if (frequencyGHz < kMicrowaveFreqMinGHz || frequencyGHz > kMicrowaveFreqMaxGHz ||
        roughnessRmsMm < 0.0 || roughnessRmsMm > 10000.0 ||
        correlationLengthMm < 0.001 || correlationLengthMm > 1000000.0)
        return out;

    const auto [rhSmooth, rvSmooth] = fresnelPowerReflectivity(deg, permittivity);
    double rhRough = rhSmooth, rvRough = rvSmooth;
    bool interpolated = false;
    double q = 0.0;
    if (roughnessRmsMm > 0.0) {
        q = microwaveQhnQ(frequencyGHz, qOverride, &interpolated);
        const double mu = std::cos(deg * (kPi / 180.0));
        const double h = 1.3972 * std::pow(roughnessRmsMm / correlationLengthMm, 0.5879);
        const double atten = std::exp(-h * mu * mu);
        rhRough = ((1.0 - q) * rhSmooth + q * rvSmooth) * atten;
        rvRough = ((1.0 - q) * rvSmooth + q * rhSmooth) * atten;
    }
    out.eh = std::clamp(1.0 - rhRough, 0.0, 1.0);
    out.ev = std::clamp(1.0 - rvRough, 0.0, 1.0);
    out.rh = 1.0 - out.eh;
    out.rv = 1.0 - out.ev;
    out.qUsed = q;
    out.qInterpolated = interpolated;
    out.ok = std::isfinite(out.eh) && std::isfinite(out.ev);
    return out;
}

// 作用：土壤表面（Mironov 2009 + Fresnel + Q/H/N 粗糙度；一维与三维同源）。
inline MicrowaveSurface microwaveSoilSurface(double frequencyGHz, double soilMoisture, double incidenceDeg,
                                             double clayFraction = kDefaultMicrowaveClay,
                                             double roughnessRmsMm = kDefaultMicrowaveRmsMm,
                                             double correlationLengthMm = kDefaultMicrowaveCorrMm,
                                             double qOverride = -1.0,
                                             bool allowHighAngle = false)
{
    MicrowaveSurface out;
    if (!std::isfinite(soilMoisture) || !std::isfinite(clayFraction)) return out;
    if (soilMoisture > 1.0 && soilMoisture <= 80.0) soilMoisture *= 0.01;
    if (soilMoisture < 0.0 || soilMoisture > 0.8 || clayFraction < 0.0 || clayFraction > 1.0) return out;
    if (!std::isfinite(frequencyGHz) || frequencyGHz < kMicrowaveFreqMinGHz || frequencyGHz > kMicrowaveFreqMaxGHz)
        return out;
    const auto eps = mironovDielectric(frequencyGHz, soilMoisture, clayFraction);
    if (roughnessRmsMm == 0.0) {
        // 保持与 stream_core 一致：即使 rms=0 仍使用 Q/H/N 的 Q 极化混合（h=0 时 atten=1）。
        const double maxDeg = allowHighAngle ? 89.5 : kMicrowaveMaxIncidenceDeg;
        if (!std::isfinite(incidenceDeg) || incidenceDeg < 0.0 || (!allowHighAngle && incidenceDeg > maxDeg))
            return out;
        const double deg = std::clamp(incidenceDeg, 0.0, maxDeg);
        bool interpolated = false;
        const double q = microwaveQhnQ(frequencyGHz, qOverride, &interpolated);
        const auto [rhSmooth, rvSmooth] = fresnelPowerReflectivity(deg, eps);
        out.eh = std::clamp(1.0 - ((1.0 - q) * rhSmooth + q * rvSmooth), 0.0, 1.0);
        out.ev = std::clamp(1.0 - ((1.0 - q) * rvSmooth + q * rhSmooth), 0.0, 1.0);
        out.rh = 1.0 - out.eh;
        out.rv = 1.0 - out.ev;
        out.qUsed = q;
        out.qInterpolated = interpolated;
        out.ok = std::isfinite(out.eh) && std::isfinite(out.ev);
        return out;
    }
    return microwaveDielectricSurface(eps, incidenceDeg, frequencyGHz, roughnessRmsMm, correlationLengthMm,
                                      qOverride, allowHighAngle);
}

// 作用：水体复介电常数：Stogryn (1971) 盐水 Debye 模型（Ulaby & Long 2014 式 4.20–4.23）。
// salinityPsu = 0 时精确退化为纯水 Debye（Malmberg & Maryott 静态介电 + Stogryn 弛豫时间）；
// 被动微波（亮温/海面发射率）、主动雷达（Bragg / 准镜面）与三维水面共用此一处定义。
inline std::complex<double> waterDielectric(double frequencyGHz, double waterTempK = 293.15,
                                            double salinityPsu = kDefaultWaterSalinityPsu)
{
    const double t = std::clamp(waterTempK - kKelvin, -2.0, 60.0);
    const double s = std::isfinite(salinityPsu) ? std::clamp(salinityPsu, 0.0, 45.0) : 0.0;
    const double eInf = 4.9;
    double eStatic = 87.74 - 0.4008 * t + 9.398e-4 * t * t - 1.410e-6 * t * t * t;
    double twoPiTau = 1.1109e-10 - 3.824e-12 * t + 6.938e-14 * t * t - 5.096e-16 * t * t * t;
    double sigma = 0.0;  // 离子电导率 S m⁻¹
    if (s > 0.0) {
        eStatic *= 1.0 + 1.613e-5 * t * s - 3.656e-3 * s + 3.210e-5 * s * s - 4.232e-7 * s * s * s;
        twoPiTau *= 1.0 + 2.282e-5 * t * s - 7.638e-4 * s - 7.760e-6 * s * s + 1.105e-8 * s * s * s;
        const double d = 25.0 - t;
        const double phi = d * (2.033e-2 + 1.266e-4 * d + 2.464e-6 * d * d -
                                s * (1.849e-5 - 2.551e-7 * d + 2.551e-8 * d * d));
        const double sigma25 = s * (0.18252 - 1.4619e-3 * s + 2.093e-5 * s * s - 1.282e-7 * s * s * s);
        sigma = std::max(0.0, sigma25 * std::exp(-phi));
    }
    const double hz = frequencyGHz * 1.0e9;
    const double omegaTau = twoPiTau * hz;
    const double delta = (eStatic - eInf) / (1.0 + omegaTau * omegaTau);
    const double ionic = sigma > 0.0 ? sigma / (2.0 * kPi * kVacuumPermittivity * hz) : 0.0;
    return {eInf + delta, delta * omegaTau + ionic};
}

// 作用：开阔淡水表面（Klein & Swift 1977 纯水 Debye 介电 + 光滑 Fresnel；一维与三维同源）。
inline MicrowaveSurface microwaveWaterSurface(double frequencyGHz, double waterTempK, double incidenceDeg,
                                              bool allowHighAngle = false)
{
    MicrowaveSurface out;
    if (!std::isfinite(waterTempK) || waterTempK < 250.0 || waterTempK > 350.0) return out;
    const auto eps = waterDielectric(frequencyGHz, waterTempK);
    return microwaveDielectricSurface(eps, incidenceDeg, frequencyGHz, 0.0, kDefaultMicrowaveCorrMm, -1.0,
                                      allowHighAngle);
}

// 作用：求三维极化旋转角余弦 cos(ψ) = h_global · h_local（供被动微波亮温与主动雷达极化旋转共用）。
inline double microwavePolarizationCosPsi(const std::array<double, 3>& viewTowardSensor,
                                          const std::array<double, 3>& surfaceNormal,
                                          const std::array<double, 3>& worldUp = {0.0, 1.0, 0.0})
{
    const auto cross3 = [](const std::array<double, 3>& a, const std::array<double, 3>& b) -> std::array<double, 3> {
        return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
    };
    const auto dot3 = [](const std::array<double, 3>& a, const std::array<double, 3>& b) -> double {
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    };
    const auto norm3 = [&](const std::array<double, 3>& a) -> double { return std::sqrt(dot3(a, a)); };

    auto hLoc = cross3(viewTowardSensor, surfaceNormal);
    const double lenLoc = norm3(hLoc);
    if (lenLoc < 1.0e-8) return 1.0;  // 正入射时无极化旋转
    hLoc = {hLoc[0] / lenLoc, hLoc[1] / lenLoc, hLoc[2] / lenLoc};

    auto hGlob = cross3(viewTowardSensor, worldUp);
    double lenGlob = norm3(hGlob);
    if (lenGlob < 1.0e-8) {
        const std::array<double, 3> fallback = std::abs(viewTowardSensor[0]) < 0.9
            ? std::array<double, 3>{1.0, 0.0, 0.0} : std::array<double, 3>{0.0, 0.0, 1.0};
        hGlob = cross3(viewTowardSensor, fallback);
        lenGlob = norm3(hGlob);
        if (lenGlob < 1.0e-8) return 1.0;
    }
    hGlob = {hGlob[0] / lenGlob, hGlob[1] / lenGlob, hGlob[2] / lenGlob};
    return std::clamp(dot3(hGlob, hLoc), -1.0, 1.0);
}

// 作用：三维极化基旋转——将局部表面 (h_loc, v_loc) 亮温投影到传感器全局 (H, V) 极化基。
// 输入：viewTowardSensor 为从地表指向传感器的单位向量；surfaceNormal 为面向传感器的表面外法向；
//       worldUp 默认为 (0, 1, 0)（StreamStudio 三维 Y 轴向上约定）。
// 性质：水平地面 (n == worldUp) 与正入射 (v || n) 时保持 (tbH, tbV) 不变；总强度 tbH + tbV 恒守恒。
inline std::array<double, 2> microwaveRotatePolarization(double tbLocalH, double tbLocalV,
                                                         const std::array<double, 3>& viewTowardSensor,
                                                         const std::array<double, 3>& surfaceNormal,
                                                         const std::array<double, 3>& worldUp = {0.0, 1.0, 0.0})
{
    const double c = microwavePolarizationCosPsi(viewTowardSensor, surfaceNormal, worldUp);
    const double cos2 = c * c;
    const double sin2 = 1.0 - cos2;
    return {tbLocalH * cos2 + tbLocalV * sin2, tbLocalH * sin2 + tbLocalV * cos2};
}

// 作用：风浪粗糙海面/水面被动微波发射率（一维像元与三维水面共用）。
// 物理链路：
//   1. 盐水介电 waterDielectric(f, T, S)；
//   2. 大尺度波浪几何光学（Kirchhoff 切平面）：面元斜率服从各向同性 Gaussian，
//      总均方斜率 = Cox–Munk σ²(U) × Wilheit (1979) 频率因子 min(1, 0.3 + 0.02 f)（只计入长于数倍波长的波浪）；
//      每个可见面元按局地入射角求 Fresnel 发射率，经 microwaveRotatePolarization 旋转回平均水平面的 H/V 极化基，
//      按投影面积 (cosθ − z_x sinθ)/cosθ 加权（10×10 点 Gauss–Hermite 积分，权重归一化，U→0 精确退化为光滑 Fresnel）；
//   3. 白冠：Monahan 覆盖率 + Stogryn (1972) 泡沫发射率线性混合。
// 未计入：风向（上风/侧风）方位调制、小尺度 Bragg 波的两尺度修正、多次反射与遮蔽。
inline MicrowaveSurface microwaveSeaSurface(double frequencyGHz, double waterTempK, double incidenceDeg,
                                            double windSpeedMs = kDefaultWaterWindMs,
                                            double salinityPsu = kDefaultWaterSalinityPsu,
                                            bool allowHighAngle = false)
{
    MicrowaveSurface out;
    if (!std::isfinite(waterTempK) || waterTempK < 250.0 || waterTempK > 350.0) return out;
    if (!std::isfinite(frequencyGHz) || frequencyGHz < kMicrowaveFreqMinGHz || frequencyGHz > kMicrowaveFreqMaxGHz)
        return out;
    const double maxDeg = allowHighAngle ? 89.5 : kMicrowaveMaxIncidenceDeg;
    if (!std::isfinite(incidenceDeg) || incidenceDeg < 0.0 || (!allowHighAngle && incidenceDeg > maxDeg)) return out;
    const double deg = std::clamp(incidenceDeg, 0.0, maxDeg);
    const double wind = std::isfinite(windSpeedMs) ? std::clamp(windSpeedMs, 0.0, 60.0) : 0.0;
    const auto eps = waterDielectric(frequencyGHz, waterTempK, salinityPsu);

    double eh = 0.0, ev = 0.0;
    if (!(wind > 0.0)) {
        const auto [rh, rv] = fresnelPowerReflectivity(deg, eps);
        eh = 1.0 - rh;
        ev = 1.0 - rv;
    } else {
        // 10 点 Gauss–Hermite 节点与权重（∫ e^{-x²} f(x) dx ≈ Σ w_i f(x_i)）。
        static constexpr std::array<double, 10> x{-3.4361591188377376, -2.5327316742327897, -1.7566836492998818,
                                                  -1.0366108297895136, -0.3429013272237046, 0.3429013272237046,
                                                  1.0366108297895136, 1.7566836492998818, 2.5327316742327897,
                                                  3.4361591188377376};
        static constexpr std::array<double, 10> w{7.640432855232621e-06, 1.3436457467812327e-03, 3.3874394455481063e-02,
                                                  2.4013861108231469e-01, 6.1086263373532579e-01, 6.1086263373532579e-01,
                                                  2.4013861108231469e-01, 3.3874394455481063e-02, 1.3436457467812327e-03,
                                                  7.640432855232621e-06};
        const double total = coxMunkSlopeVariance(wind) * std::min(1.0, 0.3 + 0.02 * frequencyGHz);
        const double scale = std::sqrt(2.0 * (0.5 * total));  // 各轴方差 = 总均方斜率 / 2
        const double rad = deg * (kPi / 180.0);
        const double sinT = std::sin(rad), cosT = std::max(std::cos(rad), 1.0e-6);
        const std::array<double, 3> view{sinT, cosT, 0.0};
        double sumW = 0.0;
        for (std::size_t i = 0; i < x.size(); ++i) {
            for (std::size_t j = 0; j < x.size(); ++j) {
                const double zx = scale * x[i], zz = scale * x[j];
                const double projected = (cosT - zx * sinT) / cosT;  // 未归一化法向 (−z_x, 1, −z_z) 与视线点积 / cosθ
                if (!(projected > 0.0)) continue;                    // 背向传感器的面元不可见
                const double len = std::sqrt(zx * zx + 1.0 + zz * zz);
                const std::array<double, 3> n{-zx / len, 1.0 / len, -zz / len};
                const double cosLoc = std::clamp(view[0] * n[0] + view[1] * n[1] + view[2] * n[2], 0.0, 1.0);
                const auto [rh, rv] = fresnelPowerReflectivity(std::acos(cosLoc) * (180.0 / kPi), eps);
                const auto glob = microwaveRotatePolarization(1.0 - rh, 1.0 - rv, view, n);
                const double weight = w[i] * w[j] * projected;
                eh += weight * glob[0];
                ev += weight * glob[1];
                sumW += weight;
            }
        }
        if (!(sumW > 0.0)) return out;
        eh /= sumW;
        ev /= sumW;
        const double foam = seaFoamFraction(wind);
        if (foam > 0.0) {
            const auto ef = seaFoamEmissivity(frequencyGHz, waterTempK, deg);
            eh = (1.0 - foam) * eh + foam * ef[0];
            ev = (1.0 - foam) * ev + foam * ef[1];
        }
    }
    out.eh = std::clamp(eh, 0.0, 1.0);
    out.ev = std::clamp(ev, 0.0, 1.0);
    out.rh = 1.0 - out.eh;
    out.rv = 1.0 - out.ev;
    out.qUsed = 0.0;
    out.ok = std::isfinite(out.eh) && std::isfinite(out.ev);
    return out;
}

// 作用：陆表被动微波正向观测（Mironov → Fresnel → Q/H/N → τ–ω）。
// 任何物理输入越界或非有限时返回 ok=false（不抛异常）。
inline MicrowaveResult microwaveForward(double soilMoisture, double soilTempK, double canopyTempK, double lai,
                                        double incidenceDeg, double frequencyGHz,
                                        double clayFraction = kDefaultMicrowaveClay,
                                        double roughnessRmsMm = kDefaultMicrowaveRmsMm,
                                        double correlationLengthMm = kDefaultMicrowaveCorrMm,
                                        double omega = kDefaultMicrowaveOmega,
                                        double bFactor = kDefaultMicrowaveB,
                                        double vwcPerLai = kDefaultMicrowaveVwcPerLai,
                                        double maxVwc = kDefaultMicrowaveMaxVwc,
                                        double qOverride = -1.0)
{
    MicrowaveResult out;
    if (!std::isfinite(soilTempK) || !std::isfinite(lai) || !std::isfinite(omega) ||
        !std::isfinite(bFactor) || !std::isfinite(vwcPerLai) || !std::isfinite(maxVwc))
        return out;
    if (soilTempK < 100.0 || soilTempK > 400.0 || lai < 0.0 || lai > 100.0 ||
        omega < 0.0 || omega > 1.0 || bFactor < 0.0 || bFactor > 100.0 ||
        vwcPerLai < 0.0 || vwcPerLai > 100.0 || maxVwc < 0.0 || maxVwc > 1000.0)
        return out;
    if (lai == 0.0) canopyTempK = soilTempK;
    else if (!std::isfinite(canopyTempK) || canopyTempK < 100.0 || canopyTempK > 400.0) return out;

    const auto surf = microwaveSoilSurface(frequencyGHz, soilMoisture, incidenceDeg, clayFraction,
                                           roughnessRmsMm, correlationLengthMm, qOverride, false);
    if (!surf.ok) return out;

    const double mu = std::cos(incidenceDeg * (kPi / 180.0));
    const double vwc = std::min(lai * vwcPerLai, maxVwc);
    const double gamma = std::exp(-bFactor * vwc / mu);
    const double vegEmit = (1.0 - omega) * (1.0 - gamma);
    const auto tb = [&](double e) { return (vegEmit + vegEmit * gamma * (1.0 - e)) * canopyTempK + e * gamma * soilTempK; };

    out.tbH = tb(surf.eh);
    out.tbV = tb(surf.ev);
    out.emissivityH = surf.eh;
    out.emissivityV = surf.ev;
    out.vwc = vwc;
    out.canopyTransmissivity = gamma;
    out.qUsed = surf.qUsed;
    out.qInterpolated = surf.qInterpolated;
    out.ok = std::isfinite(out.tbH) && std::isfinite(out.tbV);
    return out;
}

// 作用：开阔水面/海面的被动微波发射率与亮温（盐水 Debye 介电 + 风浪几何光学粗糙面 + 白冠，microwaveSeaSurface）。
// windSpeedMs = 0 时为光滑 Fresnel；缺省风速与盐度与主动雷达、三维水面同一组常量。
inline MicrowaveResult microwaveWaterForward(double waterTempK, double incidenceDeg, double frequencyGHz,
                                             double windSpeedMs = kDefaultWaterWindMs,
                                             double salinityPsu = kDefaultWaterSalinityPsu)
{
    MicrowaveResult out;
    const auto surf = microwaveSeaSurface(frequencyGHz, waterTempK, incidenceDeg, windSpeedMs, salinityPsu, false);
    if (!surf.ok) return out;
    out.tbH = surf.eh * waterTempK;
    out.tbV = surf.ev * waterTempK;
    out.emissivityH = surf.eh;
    out.emissivityV = surf.ev;
    out.vwc = 0.0;
    out.canopyTransmissivity = 1.0;
    out.qUsed = 0.0;
    out.qInterpolated = false;
    out.ok = std::isfinite(out.tbH) && std::isfinite(out.tbV);
    return out;
}

}  // namespace stream
