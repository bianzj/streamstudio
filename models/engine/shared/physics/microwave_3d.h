// ==========================================================================
// 文件：microwave_3d.h
// 功能：三维被动微波模拟（VoxelRT / VoxelEB / FacetRT / FacetEB）共用的配置结构、
//   表面类别枚举、复介电常数缺省值与波段命名辅助（纯 STL，不含 JSON 头，避免与
//   structs.h 的 N1/N2 宏冲突）。
// 说明：物理计算全部复用 shared/imaging/physics/microwave.h（与 PixelRT / PixelEB 同源）。
//   配置级全波段能力，不在桌面界面显式展示；缺省 enabled = false。
// ==========================================================================

#pragma once

#include "../imaging/physics/microwave.h"
#include "../imaging/physics/microwave_atmosphere.h"
#include "../imaging/physics/radar.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <complex>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace histream::mw3d {

enum class SurfaceKind : uint8_t {
    Soil = 0,
    Vegetation = 1,
    Water = 2,
    Building = 3,
    Wood = 4,
    Metal = 5,
    Other = 6
};

// 三维被动微波配置（configuration.microwave；缺省关闭，不在界面显式展示）。
struct Config {
    bool enabled{false};
    std::vector<stream::MicrowaveBand> bands;
    // 场景级土壤水分覆盖（[0,0.8] m³/m³；-1 表示沿用场景土壤材质 SoilSet.smc / VoxelAir.soilMoisture / 面元 soilMoisture）
    double soilMoistureOverride{-1.0};
    double skyBrightnessK{0.0};  // 缺省 0 K，保证均质平地三维退化后与 Pixel/stream_core 逐位一致；可设 2.73~5.0 K 计入天空背景
    // 非土壤固体默认复介电常数（Ulaby & Long 2014 典型值；与主动微波 RadarConfig 同源于 microwave.h 常量）
    std::array<double, 2> buildingPermittivity{stream::kBuildingPermittivityRe, stream::kBuildingPermittivityIm};
    std::array<double, 2> woodPermittivity{stream::kWoodPermittivityRe, stream::kWoodPermittivityIm};
    std::array<double, 2> metalPermittivity{stream::kMetalPermittivityRe, stream::kMetalPermittivityIm};
    std::array<double, 2> otherPermittivity{stream::kOtherPermittivityRe, stream::kOtherPermittivityIm};
    double solidRoughnessRmsMm{2.0};
    double solidCorrelationLengthMm{50.0};
    int samples{4};            // 每像元抗锯齿采样数（1..64）
    int maxLeafHits{64};       // 面元模式单条射线最多穿透的半透明植被叶片数
    // 海面（与像元版、主动雷达同键名同缺省）：microwave.waterWindMs / microwave.waterSalinityPsu
    double waterWindMs{stream::kDefaultWaterWindMs};
    double waterSalinityPsu{stream::kDefaultWaterSalinityPsu};
    // 微波大气：随 configuration.atmosphere.enabled（与光学同一 model / waterVapor；传感器高度取 sensor.height）。
    // 启用时：二次反射射线朝上的天空项取 T_dn(方向)，输出 T_up + Γ·T_B,toc，文件名后缀 *_mw_a.tif。
    stream::MicrowaveAtmosphereConfig atmosphere;
    std::vector<std::string> warnings;
};

// 作用：为 2*N 波段（每波段 H/V 极化）生成 GeoTIFF 波段名。
inline std::vector<std::string> bandNames(const std::vector<stream::MicrowaveBand>& bands)
{
    std::vector<std::string> names;
    names.reserve(bands.size() * 2U);
    for (const auto& b : bands) {
        std::ostringstream freq;
        freq << std::fixed << std::setprecision(3) << b.frequencyGHz;
        names.push_back(b.name + " H brightness temperature [K] @ " + freq.str() + " GHz");
        names.push_back(b.name + " V brightness temperature [K] @ " + freq.str() + " GHz");
    }
    return names;
}

// 材质用 float，微波核用 double；保留单精度上限 0.8f，不将它误判成超出 0.8。
inline double microwaveMoisture(double material, double overrideValue)
{
    if (overrideValue >= 0.0) return overrideValue;
    return material == double(0.8f) ? 0.8 : material;
}

// 作用：在给定的三维局地表面（土壤/水体/建筑/木质/金属/其他）与局地入射角下，求局地 (eh, ev, rh, rv)。
// 全部物理调用均汇总到 stream::microwave* 单源核。
inline stream::MicrowaveSurface evaluateOpaqueSurface(SurfaceKind kind,
                                                      const stream::MicrowaveBand& band,
                                                      const Config& cfg,
                                                      double localIncidenceDeg,
                                                      double surfaceTempK,
                                                      double soilMoisture)
{
    switch (kind) {
    case SurfaceKind::Soil: {
        const double sm = microwaveMoisture(soilMoisture, cfg.soilMoistureOverride);
        return stream::microwaveSoilSurface(band.frequencyGHz, sm, localIncidenceDeg,
                                            band.clayFraction, band.roughnessRmsMm,
                                            band.correlationLengthMm, band.qOverride, true);
    }
    case SurfaceKind::Water:
        return stream::microwaveSeaSurface(band.frequencyGHz, surfaceTempK, localIncidenceDeg,
                                           cfg.waterWindMs, cfg.waterSalinityPsu, true);
    case SurfaceKind::Building:
        return stream::microwaveDielectricSurface(
            {cfg.buildingPermittivity[0], cfg.buildingPermittivity[1]},
            localIncidenceDeg, band.frequencyGHz,
            cfg.solidRoughnessRmsMm, cfg.solidCorrelationLengthMm, band.qOverride, true);
    case SurfaceKind::Wood:
        return stream::microwaveDielectricSurface(
            {cfg.woodPermittivity[0], cfg.woodPermittivity[1]},
            localIncidenceDeg, band.frequencyGHz,
            cfg.solidRoughnessRmsMm, cfg.solidCorrelationLengthMm, band.qOverride, true);
    case SurfaceKind::Metal:
        return stream::microwaveDielectricSurface(
            {cfg.metalPermittivity[0], cfg.metalPermittivity[1]},
            localIncidenceDeg, band.frequencyGHz,
            0.0, cfg.solidCorrelationLengthMm, band.qOverride, true);
    case SurfaceKind::Other:
    case SurfaceKind::Vegetation:
    default:
        return stream::microwaveDielectricSurface(
            {cfg.otherPermittivity[0], cfg.otherPermittivity[1]},
            localIncidenceDeg, band.frequencyGHz,
            cfg.solidRoughnessRmsMm, cfg.solidCorrelationLengthMm, band.qOverride, true);
    }
}

// 三维主动微波 SAR 配置（configuration.radar；缺省关闭，不在界面显式展示）。
struct RadarConfig {
    bool enabled{false};
    std::vector<stream::RadarBand> bands;
    double soilMoistureOverride{-1.0};
    std::array<double, 2> buildingPermittivity{stream::kBuildingPermittivityRe, stream::kBuildingPermittivityIm};
    std::array<double, 2> woodPermittivity{stream::kWoodPermittivityRe, stream::kWoodPermittivityIm};
    std::array<double, 2> metalPermittivity{stream::kMetalPermittivityRe, stream::kMetalPermittivityIm};
    std::array<double, 2> otherPermittivity{stream::kOtherPermittivityRe, stream::kOtherPermittivityIm};
    double solidRoughnessRmsMm{5.0};
    double dihedralGain{stream::kDefaultRadarDihedralGain};
    double dihedralSigma{stream::kDefaultRadarDihedralSigma};
    int looks{0};              // 0 = 无相干斑确定性物理 σ⁰；1..64 = 多视 Gamma 相干斑
    int samples{4};            // 每像元抗锯齿采样数（1..64）
    int maxLeafHits{64};       // 面元模式单条射线最多穿透的半透明植被叶片数
    double waterSalinityPsu{stream::kDefaultWaterSalinityPsu};
    stream::MicrowaveAtmosphereConfig atmosphere;  // 启用时 σ⁰·Γ²（双程衰减），文件名后缀 *_sar_a.tif
    std::vector<std::string> warnings;
};

// 作用：为 3*N 主动微波波段（每波段 VV / VH / HH dB）生成 GeoTIFF 波段名。
inline std::vector<std::string> radarBandNames(const std::vector<stream::RadarBand>& bands)
{
    std::vector<std::string> names;
    names.reserve(bands.size() * 3U);
    for (const auto& b : bands) {
        std::ostringstream freq;
        freq << std::fixed << std::setprecision(3) << b.frequencyGHz;
        names.push_back(b.name + " VV backscatter [dB] @ " + freq.str() + " GHz");
        names.push_back(b.name + " VH backscatter [dB] @ " + freq.str() + " GHz");
        names.push_back(b.name + " HH backscatter [dB] @ " + freq.str() + " GHz");
    }
    return names;
}

// 作用：在给定的三维局地表面（土壤/水体/建筑/木质/金属/其他）求单次后向散射 σ⁰ (vv, vh, hh)。
inline stream::RadarSigma evaluateOpaqueRadarSurface(SurfaceKind kind,
                                                     const stream::RadarBand& band,
                                                     const RadarConfig& cfg,
                                                     double localIncidenceDeg,
                                                     double surfaceTempK,
                                                     double soilMoisture)
{
    switch (kind) {
    case SurfaceKind::Soil: {
        const double sm = microwaveMoisture(soilMoisture, cfg.soilMoistureOverride);
        return stream::radarSoilSurface(band.frequencyGHz, sm, localIncidenceDeg, band.roughnessRmsMm, true);
    }
    case SurfaceKind::Water:
        return stream::radarWaterSurface(band.frequencyGHz, surfaceTempK, localIncidenceDeg, band.waterWindMs, true,
                                         cfg.waterSalinityPsu);
    case SurfaceKind::Building:
        return stream::radarDielectricSurface(
            {cfg.buildingPermittivity[0], cfg.buildingPermittivity[1]},
            localIncidenceDeg, band.frequencyGHz, cfg.solidRoughnessRmsMm, 0.08, true);
    case SurfaceKind::Wood:
        return stream::radarDielectricSurface(
            {cfg.woodPermittivity[0], cfg.woodPermittivity[1]},
            localIncidenceDeg, band.frequencyGHz, std::max(cfg.solidRoughnessRmsMm, 8.0), 0.14, true);
    case SurfaceKind::Metal:
        return stream::radarDielectricSurface(
            {cfg.metalPermittivity[0], cfg.metalPermittivity[1]},
            localIncidenceDeg, band.frequencyGHz, 1.0, 0.03, true);
    case SurfaceKind::Other:
    case SurfaceKind::Vegetation:
    default:
        return stream::radarDielectricSurface(
            {cfg.otherPermittivity[0], cfg.otherPermittivity[1]},
            localIncidenceDeg, band.frequencyGHz, cfg.solidRoughnessRmsMm, 0.10, true);
    }
}

// 作用：求不透明表面在给定入射角下的复介电 Fresnel 功率反射率 {Rh, Rv}（供三维二面角二次反射使用）。
inline std::array<double, 2> evaluateOpaqueRadarReflectivity(SurfaceKind kind,
                                                             const stream::RadarBand& band,
                                                             const RadarConfig& cfg,
                                                             double localIncidenceDeg,
                                                             double surfaceTempK,
                                                             double soilMoisture)
{
    const double deg = std::clamp(localIncidenceDeg, 0.0, 89.5);
    std::complex<double> eps(cfg.otherPermittivity[0], cfg.otherPermittivity[1]);
    double roughAtten = 1.0;
    switch (kind) {
    case SurfaceKind::Soil: {
        const double sm = std::clamp(microwaveMoisture(soilMoisture, cfg.soilMoistureOverride), 0.0, 0.8);
        eps = stream::mironovDielectric(band.frequencyGHz, sm, stream::kDefaultMicrowaveClay);
        const double ks = stream::radarWavenumber(band.frequencyGHz) * (band.roughnessRmsMm * 1.0e-3);
        const double mu = std::cos(deg * (stream::kPi / 180.0));
        roughAtten = std::exp(-std::min(2.0 * ks * ks * mu * mu, 4.0));
        break;
    }
    case SurfaceKind::Water:
        eps = stream::waterDielectric(band.frequencyGHz, std::clamp(surfaceTempK, 250.0, 350.0), cfg.waterSalinityPsu);
        break;
    case SurfaceKind::Building:
        eps = {cfg.buildingPermittivity[0], cfg.buildingPermittivity[1]};
        break;
    case SurfaceKind::Wood:
        eps = {cfg.woodPermittivity[0], cfg.woodPermittivity[1]};
        roughAtten = 0.7;
        break;
    case SurfaceKind::Metal:
        eps = {cfg.metalPermittivity[0], cfg.metalPermittivity[1]};
        break;
    default:
        break;
    }
    const auto [rh, rv] = stream::fresnelPowerReflectivity(deg, eps);
    return {std::clamp(rh * roughAtten, 0.0, 1.0), std::clamp(rv * roughAtten, 0.0, 1.0)};
}

// 作用：主动微波（水体介电）所用表面温度：受光/阴影温度在 250–350 K 内取均值，只有一个有效时取它，都无效时 293.15 K
//   （与 FacetRT/FacetEB 的 SAR 同一取法；RayTracing 主动微波与毫米波雷达共用）。
inline double radarSurfaceTemperatureK(double sunlit, double shaded)
{
    const bool okLit = std::isfinite(sunlit) && sunlit >= 250.0 && sunlit <= 350.0;
    const bool okShd = std::isfinite(shaded) && shaded >= 250.0 && shaded <= 350.0;
    if (okLit && okShd) return 0.5 * (sunlit + shaded);
    if (okLit) return sunlit;
    if (okShd) return shaded;
    return 293.15;
}

// 作用：二面角回波权重：二次反射方向与回雷达方向夹角余弦 muRetro > 0.3 时按指数峰计入（体元/面元共用）。
inline double radarDihedralWeight(double muRetro, const RadarConfig& cfg)
{
    if (!(cfg.dihedralGain > 0.0) || !(muRetro > 0.3)) return 0.0;
    return cfg.dihedralGain * std::exp(-std::max(0.0, 1.0 - muRetro) / std::max(cfg.dihedralSigma, 1.0e-6));
}

// 作用：三维射线方向上的天空亮温：微波大气启用且方向朝上（upY > 0）时取 T_dn(θ = acos(upY))，
// 否则取配置常数 skyBrightnessK（缺省 0 K，保证未启用大气时均质平地三维与一维逐位一致）。
inline double skyBrightnessAlong(const std::vector<stream::MicrowaveAtmosphereBand>& atmosphere, std::size_t band,
                                 double fallbackK, double upY)
{
    if (band < atmosphere.size() && atmosphere[band].valid() && upY > 1.0e-3)
        return atmosphere[band].at(std::acos(std::clamp(upY, 0.0, 1.0)) * (180.0 / stream::kPi)).downwellingK;
    return fallbackK;
}

// 作用：视线天顶角（度）：由指向地面的射线方向的 −y 分量求得。
inline double viewZenithFromRay(double rayDirY)
{
    return std::acos(std::clamp(-rayDirY, 0.0, 1.0)) * (180.0 / stream::kPi);
}

// 作用：判断一个材质名是否偏向金属/船体/光伏边框（供三维默认介电分类使用）。
inline bool looksLikeMetalName(const std::string& name)
{
    std::string lower = name;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return lower.find("metal") != std::string::npos ||
           lower.find("steel") != std::string::npos ||
           lower.find("hull") != std::string::npos ||
           lower.find("ship") != std::string::npos ||
           lower.find("aluminum") != std::string::npos ||
           lower.find("aluminium") != std::string::npos ||
           lower.find("iron") != std::string::npos;
}

// 将材质名转换成小写，用木材、树干、枝条等关键词推断木质表面。
inline bool looksLikeWoodName(const std::string& name)
{
    std::string lower = name;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return lower.find("wood") != std::string::npos ||
           lower.find("trunk") != std::string::npos ||
           lower.find("branch") != std::string::npos ||
           lower.find("bark") != std::string::npos ||
           lower.find("stem") != std::string::npos;
}

}  // namespace histream::mw3d
