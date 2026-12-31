// ==========================================================================
// 文件：radar.h
// 功能：主动微波（SAR 后向散射 σ⁰，VV / VH / HH）正向观测算子，header-only；
//   供 PixelRT / PixelEB、VoxelRT / VoxelEB、FacetRT / FacetEB 全波段模拟共用
//   （配置级能力，不在界面显式展示）。
// 物理链路（与 microwave.h 共用 Mironov 土壤介电、Klein & Swift 水体介电、Fresnel 与极化基）：
//   1. 裸土：Oh (2004) 半经验极化后向散射模型（IEEE TGRS 42(3), 596–601），给出 HH / VV / VH；
//   2. 植被：Water Cloud Model（Attema & Ulaby 1978 辐射传输形式），
//      σ⁰_veg,p = A_p · cos(θ) · (1 − τ²)，τ² = exp(−2·B·VWC / cos(θ))，
//      保证三维均质体元/面元沿视线积分精确退化为一维 WCM；
//   3. 开阔水体：一阶 Bragg（SPM）+ 低入射角准镜面（Cox–Munk）后向散射；
//   4. 固体/建筑/木质/金属（三维用）：复介电 Fresnel 粗糙面单次散射 + 镜面二次弹跳（二面角强回波）；
//   5. 三维极化基旋转：共极化相干 + 交叉极化非相干旋量变换，严格保持总功率 Span 守恒；
//   6. 可选多视相干斑（Gamma(L, 1/L)，默认 looks=0 关闭，保持确定性物理 σ⁰）。
// 约定：频率 GHz（0.3–100 GHz，覆盖 P/L/S/C/X/Ku/Ka 与 W 波段毫米波；>40 GHz 为外推），土壤体积含水量 m³/m³（模型适用域 0–0.8），
//   表面粗糙度 RMS 单位 mm，入射角度，输出线性 σ⁰（m² m⁻²）与分贝 dB（10·log10(max(σ⁰, 1e-6))）。
// ==========================================================================

#pragma once

#include "microwave.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <string>

namespace stream {

constexpr int kMaxRadarBands = 64;
constexpr double kRadarFreqMinGHz = 0.3;
// 2026-12-15：上限 40 → 100 GHz（与被动微波 kMicrowaveFreqMaxGHz 一致），覆盖 77–81 / 94 GHz 毫米波雷达。
// 土壤 Mironov 介电与 Oh 模型、Water Cloud 缺省系数主要在 L–X 波段标定，高于 kRadarCalibratedMaxGHz 为外推（解析时写 warning）。
constexpr double kRadarFreqMaxGHz = 100.0;
constexpr double kRadarCalibratedMaxGHz = 40.0;
constexpr double kRadarMaxIncidenceDeg = 75.0;
constexpr double kRadarSpeedOfLightMs = 299792458.0;
constexpr double kRadarMinLinear = 1.0e-6;  // -60 dB 下限

// 缺省物理参数（与 streamjax.obs.radar 保持严格同值）
constexpr double kDefaultRadarFreqGHz = 5.405;    // Sentinel-1 C 波段
constexpr double kDefaultRadarRmsMm = kDefaultMicrowaveRmsMm;  // 土壤表面均方根高度，与被动微波同一缺省（20 mm）
constexpr double kDefaultRadarWcmACo = 0.25;      // 植被同极化（VV/HH）体散射系数 A_co
constexpr double kDefaultRadarWcmACross = 0.055;  // 植被交叉极化（VH/HV）体散射系数 A_cross
constexpr double kDefaultRadarWcmB = 0.12;        // 植被单程衰减系数 B（m² kg⁻¹）
constexpr double kDefaultRadarVwcPerLai = kDefaultMicrowaveVwcPerLai;  // 0.50 kg m⁻² / LAI
constexpr double kDefaultRadarMaxVwc = kDefaultMicrowaveMaxVwc;        // 5.0 kg m⁻²
constexpr double kDefaultRadarWaterWindMs = kDefaultWaterWindMs;  // 开阔水体缺省海面风速（与被动微波同一常量，4 m s⁻¹）
constexpr double kDefaultRadarDihedralGain = 6.0; // 三维正交二面角峰值增益
constexpr double kDefaultRadarDihedralSigma = 0.04;
constexpr double kRadarDihedralCrossRatio = 0.05;  // 三维二面角回波的交叉极化去极化比例（VH = 比例 × 共极化均值）
// 像元级城市/不透水面：混凝土粗糙面 + 街谷二面角经验抬升（线性 σ⁰ × cosθ；HH 略高于 VV）
constexpr double kRadarUrbanMinRmsMm = 10.0;
constexpr double kRadarUrbanSlopeVariance = 0.12;
constexpr double kRadarUrbanDihedralVv = 0.18;
constexpr double kRadarUrbanDihedralHh = 0.25;
constexpr double kRadarUrbanDihedralVh = 0.04;

struct RadarBand {
    std::string name;
    double frequencyGHz = kDefaultRadarFreqGHz;
    double roughnessRmsMm = kDefaultRadarRmsMm;
    double wcmACo = kDefaultRadarWcmACo;
    double wcmACross = kDefaultRadarWcmACross;
    double wcmB = kDefaultRadarWcmB;
    double vwcPerLai = kDefaultRadarVwcPerLai;
    double maxVwc = kDefaultRadarMaxVwc;
    double waterWindMs = kDefaultRadarWaterWindMs;
    bool rmsOverride = false;
    bool windOverride = false;  // 波段内显式给出 waterWindMs（否则 EB 时可逐像元取过境 ERA5 风速）
};

struct RadarSigma {
    double vv = std::numeric_limits<double>::quiet_NaN();
    double vh = std::numeric_limits<double>::quiet_NaN();
    double hh = std::numeric_limits<double>::quiet_NaN();
    double vvDb = std::numeric_limits<double>::quiet_NaN();
    double vhDb = std::numeric_limits<double>::quiet_NaN();
    double hhDb = std::numeric_limits<double>::quiet_NaN();
    double tau2 = std::numeric_limits<double>::quiet_NaN();
    double vwc = std::numeric_limits<double>::quiet_NaN();
    bool ok = false;
};

// 为线性后向散射功率设置正下限后换算为分贝。
inline double radarLinearToDb(double linear)
{
    if (!std::isfinite(linear)) return std::numeric_limits<double>::quiet_NaN();
    return 10.0 * std::log10(std::max(linear, kRadarMinLinear));
}

// 按雷达频率和光速换算电磁波波数。
inline double radarWavenumber(double frequencyGHz)
{
    return 2.0 * kPi * (frequencyGHz * 1.0e9) / kRadarSpeedOfLightMs;
}

// 作用：确定性多视 Gamma(L, 1/L) 乘性相干斑因子（looks <= 0 时返回 1.0，无噪声）。
inline double radarSpeckleFactor(int looks, std::uint64_t seed)
{
    if (looks <= 0) return 1.0;
    const int n = std::clamp(looks, 1, 64);
    auto nextUniform = [&]() -> double {
        seed += 0x9e3779b97f4a7c15ULL;
        std::uint64_t z = seed;
        z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
        z = z ^ (z >> 31U);
        return (static_cast<double>(z >> 11U) + 0.5) * (1.0 / 9007199254740992.0);
    };
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += -std::log(std::max(nextUniform(), 1.0e-15));
    return sum / static_cast<double>(n);
}

// 作用：三维单站极化基旋转——将局部表面 (vv, vh, hh) 旋转到传感器全局极化基 (VV, VH, HH)。
// 采用共极化同相 + 交叉极化非相干旋量变换，满足：
//   1. 水平地面 (cosPsi = ±1) 精确恒等；
//   2. 垂直侧壁 (cosPsi = 0) 精确互换 HH ↔ VV、保持 VH 不变；
//   3. 任意坡面严格保持总功率 Span = HH + VV + 2·VH 守恒。
inline std::array<double, 3> radarRotateBackscatter(double vv, double vh, double hh,
                                                    const std::array<double, 3>& viewTowardRadar,
                                                    const std::array<double, 3>& surfaceNormal,
                                                    const std::array<double, 3>& worldUp = {0.0, 1.0, 0.0})
{
    const double c = microwavePolarizationCosPsi(viewTowardRadar, surfaceNormal, worldUp);
    const double c2 = c * c;
    const double s2 = 1.0 - c2;
    const double rHh = std::sqrt(std::max(hh, 0.0));
    const double rVv = std::sqrt(std::max(vv, 0.0));
    const double cross = std::max(vh, 0.0);
    const double c2MinusS2 = c2 - s2;
    const double hhOut = (c2 * rHh + s2 * rVv) * (c2 * rHh + s2 * rVv) + 4.0 * c2 * s2 * cross;
    const double vvOut = (s2 * rHh + c2 * rVv) * (s2 * rHh + c2 * rVv) + 4.0 * c2 * s2 * cross;
    const double vhOut = c2 * s2 * (rHh - rVv) * (rHh - rVv) + c2MinusS2 * c2MinusS2 * cross;
    return {vvOut, vhOut, hhOut};
}

// 作用：裸土后向散射（Oh 2004 极化半经验模型；一维与三维土壤表面共用）。
// soilMoisture 为 m³/m³，接受 [0, 0.8]；经验式内部适用范围 [0.01, 0.60] 另行限幅。
// 返回线性 σ⁰ (vv, vh, hh) 与 dB；allowHighAngle=true 允许三维斜坡在 [0°, 89.5°] 连续求值。
inline RadarSigma radarSoilSurface(double frequencyGHz, double soilMoisture, double incidenceDeg,
                                   double roughnessRmsMm = kDefaultRadarRmsMm,
                                   bool allowHighAngle = false)
{
    RadarSigma out;
    if (!std::isfinite(frequencyGHz) || !std::isfinite(soilMoisture) ||
        !std::isfinite(incidenceDeg) || !std::isfinite(roughnessRmsMm))
        return out;
    const double maxDeg = allowHighAngle ? 89.5 : kRadarMaxIncidenceDeg;
    if (frequencyGHz < kRadarFreqMinGHz || frequencyGHz > kRadarFreqMaxGHz ||
        soilMoisture < 0.0 || soilMoisture > 0.8 ||
        roughnessRmsMm < 0.0 || roughnessRmsMm > 10000.0 ||
        incidenceDeg < 0.0 || (!allowHighAngle && incidenceDeg > maxDeg))
        return out;

    const double deg = std::clamp(incidenceDeg, 0.0, maxDeg);
    const double rad = deg * (kPi / 180.0);
    const double cosT = std::max(std::cos(rad), 1.0e-4);
    const double mv = std::clamp(soilMoisture, 0.01, 0.60);
    const double ks = std::max(radarWavenumber(frequencyGHz) * (roughnessRmsMm * 1.0e-3), 0.05);

    const double vh = 0.11 * std::pow(mv, 0.7) * std::pow(cosT, 2.2) *
                      (1.0 - std::exp(-0.32 * std::pow(ks, 1.8)));
    const double q = 0.095 * std::pow(0.13 + std::sin(1.5 * rad), 1.4) *
                     (1.0 - std::exp(-1.3 * std::pow(ks, 0.9)));
    const double p = 1.0 - std::pow(std::max(deg, 1.0e-4) / 90.0, 0.35 * std::pow(mv, -0.65)) *
                           std::exp(-0.4 * std::pow(ks, 1.4));

    const double vv = vh / std::max(q, 1.0e-6);
    const double hh = std::clamp(p, 0.05, 1.0) * vv;

    out.vv = std::max(vv, 0.0);
    out.vh = std::max(vh, 0.0);
    out.hh = std::max(hh, 0.0);
    out.vvDb = radarLinearToDb(out.vv);
    out.vhDb = radarLinearToDb(out.vh);
    out.hhDb = radarLinearToDb(out.hh);
    out.tau2 = 1.0;
    out.vwc = 0.0;
    out.ok = std::isfinite(out.vv) && std::isfinite(out.vh) && std::isfinite(out.hh);
    return out;
}

// 作用：开阔水体/海面后向散射（一阶 Bragg SPM + 低入射角 Cox–Munk 准镜面项；共用盐水 waterDielectric 与 coxMunkSlopeVariance）。
inline RadarSigma radarWaterSurface(double frequencyGHz, double waterTempK, double incidenceDeg,
                                    double windSpeedMs = kDefaultRadarWaterWindMs,
                                    bool allowHighAngle = false,
                                    double salinityPsu = kDefaultWaterSalinityPsu)
{
    RadarSigma out;
    const double maxDeg = allowHighAngle ? 89.5 : kRadarMaxIncidenceDeg;
    if (!std::isfinite(frequencyGHz) || !std::isfinite(waterTempK) ||
        !std::isfinite(incidenceDeg) || !std::isfinite(windSpeedMs))
        return out;
    if (frequencyGHz < kRadarFreqMinGHz || frequencyGHz > kRadarFreqMaxGHz ||
        waterTempK < 250.0 || waterTempK > 350.0 ||
        incidenceDeg < 0.0 || (!allowHighAngle && incidenceDeg > maxDeg))
        return out;

    const double deg = std::clamp(incidenceDeg, 0.0, maxDeg);
    const double rad = deg * (kPi / 180.0);
    const double cosT = std::max(std::cos(rad), 1.0e-4);
    const double sinT = std::sin(rad);
    const double sin2 = sinT * sinT;
    const double wind = std::clamp(windSpeedMs, 0.5, 30.0);

    const std::complex<double> eps = waterDielectric(frequencyGHz, waterTempK, salinityPsu);
    const std::complex<double> sq = std::sqrt(eps - std::complex<double>(sin2, 0.0));
    const std::complex<double> gHh = (eps - 1.0) / ((cosT + sq) * (cosT + sq));
    const std::complex<double> gVv = (eps - 1.0) * (eps * (1.0 + sin2) - sin2) /
                                     ((eps * cosT + sq) * (eps * cosT + sq));

    // Bragg 项（在极小入射角平滑衰减，由准镜面项接管）
    const double sin4 = std::max(sin2 * sin2, 1.0e-4);
    const double braggWeight = sin2 / (sin2 + 0.02);
    const double alphaBragg = 0.0025 * std::pow(wind / 4.0, 1.5);
    const double braggScale = 0.25 * (cosT * cosT * cosT * cosT / sin4) * alphaBragg * braggWeight;
    const double vvBragg = braggScale * std::norm(gVv);
    const double hhBragg = braggScale * std::norm(gHh);

    // 低入射角 Cox–Munk 准镜面项（各向同性 Kirchhoff 几何光学）：σ⁰ = R(0)·exp(−tan²θ / s²) / (s²·cos⁴θ)，
    // s² 为总均方斜率（coxMunkSlopeVariance；与被动粗糙海面每轴方差 s²/2 同一斜率分布）。
    const auto [rh0, rv0] = fresnelPowerReflectivity(0.0, eps);
    const double r0 = 0.5 * (rh0 + rv0);
    const double slopeVar = coxMunkSlopeVariance(wind);
    const double tan2 = (sin2) / (cosT * cosT);
    const double expo = std::exp(-std::min(tan2 / slopeVar, 80.0));
    const double spec = r0 / (slopeVar * cosT * cosT * cosT * cosT) * expo;

    const double vv = vvBragg + spec;
    const double hh = hhBragg + spec;
    const double vh = 0.02 * (0.5 * (vvBragg + hhBragg)) + 1.0e-4 * spec;

    out.vv = std::max(vv, 0.0);
    out.vh = std::max(vh, 0.0);
    out.hh = std::max(hh, 0.0);
    out.vvDb = radarLinearToDb(out.vv);
    out.vhDb = radarLinearToDb(out.vh);
    out.hhDb = radarLinearToDb(out.hh);
    out.tau2 = 1.0;
    out.vwc = 0.0;
    out.ok = std::isfinite(out.vv) && std::isfinite(out.vh) && std::isfinite(out.hh);
    return out;
}

// 作用：固体/建筑/木质/金属复介电表面单次后向散射（供三维体元/面元与 Pixel 城市/冰雪用）。
// 由复介电 Fresnel 反射率与粗糙面散射方向图（准镜面 + 粗糙漫散射）给出局地 (vv, vh, hh)。
inline RadarSigma radarDielectricSurface(const std::complex<double>& permittivity,
                                         double incidenceDeg,
                                         double frequencyGHz,
                                         double roughnessRmsMm = 5.0,
                                         double slopeVariance = 0.08,
                                         bool allowHighAngle = true)
{
    RadarSigma out;
    const double maxDeg = allowHighAngle ? 89.5 : kRadarMaxIncidenceDeg;
    if (!std::isfinite(permittivity.real()) || !std::isfinite(permittivity.imag()) ||
        !std::isfinite(incidenceDeg) || !std::isfinite(frequencyGHz) ||
        frequencyGHz < kRadarFreqMinGHz || frequencyGHz > kRadarFreqMaxGHz ||
        incidenceDeg < 0.0 || (!allowHighAngle && incidenceDeg > maxDeg))
        return out;

    const double deg = std::clamp(incidenceDeg, 0.0, maxDeg);
    const double rad = deg * (kPi / 180.0);
    const double cosT = std::max(std::cos(rad), 1.0e-4);
    const double sinT = std::sin(rad);
    const auto [rh, rv] = fresnelPowerReflectivity(deg, permittivity);
    const double ks = std::max(radarWavenumber(frequencyGHz) * (std::max(roughnessRmsMm, 0.0) * 1.0e-3), 0.0);
    const double roughFactor = 1.0 - std::exp(-0.5 * ks * ks);
    const double s2 = std::max(slopeVariance, 0.005);
    const double tan2 = (sinT * sinT) / (cosT * cosT);
    const double spec = std::exp(-std::min(tan2 / (2.0 * s2), 80.0)) / (2.0 * s2 * cosT * cosT * cosT * cosT);
    // 粗糙面单次后向散射：正对雷达法向时出现强镜面峰，斜视时由粗糙漫散射控制
    const double diffuse = 0.35 * roughFactor * std::pow(cosT, 1.5);
    const double vv = rv * (0.25 * spec + diffuse);
    const double hh = rh * (0.25 * spec + diffuse);
    const double vh = 0.08 * roughFactor * 0.5 * (rv + rh) * std::pow(cosT, 1.5);

    out.vv = std::max(vv, 0.0);
    out.vh = std::max(vh, 0.0);
    out.hh = std::max(hh, 0.0);
    out.vvDb = radarLinearToDb(out.vv);
    out.vhDb = radarLinearToDb(out.vh);
    out.hhDb = radarLinearToDb(out.hh);
    out.tau2 = 1.0;
    out.vwc = 0.0;
    out.ok = std::isfinite(out.vv) && std::isfinite(out.vh) && std::isfinite(out.hh);
    return out;
}

// 作用：Water Cloud Model 冠层传输：σ⁰_p = A_p·cosθ·(1 − τ²) + τ²·σ⁰_surface,p，τ² = exp(−2·B·VWC/cosθ)。
inline RadarSigma radarWaterCloud(const RadarSigma& surface, double lai, double incidenceDeg,
                                  double wcmACo, double wcmACross, double wcmB,
                                  double vwcPerLai, double maxVwc)
{
    RadarSigma out;
    if (!surface.ok) return out;
    const double cosT = std::max(std::cos(incidenceDeg * (kPi / 180.0)), 1.0e-4);
    const double vwc = std::min(lai * vwcPerLai, maxVwc);
    const double tau2 = std::exp(-2.0 * wcmB * vwc / cosT);
    const double vegFactor = cosT * (1.0 - tau2);

    out.vv = wcmACo * vegFactor + tau2 * surface.vv;
    out.hh = wcmACo * vegFactor + tau2 * surface.hh;
    out.vh = wcmACross * vegFactor + tau2 * surface.vh;
    out.vvDb = radarLinearToDb(out.vv);
    out.vhDb = radarLinearToDb(out.vh);
    out.hhDb = radarLinearToDb(out.hh);
    out.tau2 = tau2;
    out.vwc = vwc;
    out.ok = std::isfinite(out.vv) && std::isfinite(out.vh) && std::isfinite(out.hh);
    return out;
}

// 作用：陆表一维主动微波正向观测（Oh 2004 裸土 + Water Cloud Model 植被传输）。
inline RadarSigma radarLandForward(double soilMoisture, double lai, double incidenceDeg, double frequencyGHz,
                                   double roughnessRmsMm = kDefaultRadarRmsMm,
                                   double wcmACo = kDefaultRadarWcmACo,
                                   double wcmACross = kDefaultRadarWcmACross,
                                   double wcmB = kDefaultRadarWcmB,
                                   double vwcPerLai = kDefaultRadarVwcPerLai,
                                   double maxVwc = kDefaultRadarMaxVwc)
{
    RadarSigma out;
    if (!std::isfinite(lai) || lai < 0.0 || lai > 100.0 ||
        !std::isfinite(wcmACo) || wcmACo < 0.0 || !std::isfinite(wcmACross) || wcmACross < 0.0 ||
        !std::isfinite(wcmB) || wcmB < 0.0 || !std::isfinite(vwcPerLai) || vwcPerLai < 0.0 ||
        !std::isfinite(maxVwc) || maxVwc < 0.0)
        return out;

    const auto soil = radarSoilSurface(frequencyGHz, soilMoisture, incidenceDeg, roughnessRmsMm, false);
    if (!soil.ok) return out;
    return radarWaterCloud(soil, lai, incidenceDeg, wcmACo, wcmACross, wcmB, vwcPerLai, maxVwc);
}

// 作用：像元级城市/不透水面主动微波正向观测：混凝土复介电粗糙面 + 街谷二面角经验抬升，
// 有绿化 LAI 时叠加上层 Water Cloud 冠层（与陆表同一 WCM 参数）。
inline RadarSigma radarUrbanForward(double lai, double incidenceDeg, double frequencyGHz,
                                    double roughnessRmsMm = kDefaultRadarRmsMm,
                                    double wcmACo = kDefaultRadarWcmACo,
                                    double wcmACross = kDefaultRadarWcmACross,
                                    double wcmB = kDefaultRadarWcmB,
                                    double vwcPerLai = kDefaultRadarVwcPerLai,
                                    double maxVwc = kDefaultRadarMaxVwc)
{
    auto base = radarDielectricSurface({kBuildingPermittivityRe, kBuildingPermittivityIm}, incidenceDeg, frequencyGHz,
                                       std::max(roughnessRmsMm, kRadarUrbanMinRmsMm), kRadarUrbanSlopeVariance, false);
    if (!base.ok) return base;
    const double cosT = std::max(std::cos(incidenceDeg * (kPi / 180.0)), 1.0e-4);
    base.vv += kRadarUrbanDihedralVv * cosT;
    base.hh += kRadarUrbanDihedralHh * cosT;
    base.vh += kRadarUrbanDihedralVh * cosT;
    return radarWaterCloud(base, std::isfinite(lai) ? std::max(lai, 0.0) : 0.0, incidenceDeg,
                           wcmACo, wcmACross, wcmB, vwcPerLai, maxVwc);
}

}  // namespace stream
