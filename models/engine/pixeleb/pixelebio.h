// 约定像元强迫源的持有方式、时次范围和回退统计，声明加载与产品输出入口。

#pragma once

#include "forcing/forcing_source.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

class CPLJSONArray;
class CPLJSONObject;

namespace stream {

struct Grid;
struct ImageConfig;
struct PixelEbProducts;
struct PixelEbNodeConvergence;
struct PixelEbScene;

struct PixelEbForcing {
    std::unique_ptr<ForcingSource> source;
    std::vector<double> nodes;
    double marchStart = 0.0;
    int64_t marchStartHour = 0;
    double spinupUsedHours = 0.0;
    int spinupNodesUsed = 0;
    bool elevationCorrection = false;
    bool waterSkinMissing = false;
    // 土壤水分来源为气象强迫、但数据里没有 swvl1：2026-12-05 起不再中止，改用地类缺省含水量并标注。
    bool soilMoistureMissing = false;
    long long moistureFallback = 0;
    long long moistureOutOfRange = 0;  // 已解码的 swvl1 越界像元数，包含在 moistureFallback 内
    // 过境时判别，整个起转共用；场景没有暖湿地时不分配。
    std::vector<std::uint8_t> warmWetland;
    // 2026-12-09 方法选项（决定 #7）：soilBottomBoundary = fixedTemperature 且没给 deepSoilTemperature 时，数据包有 ERA5 stl4
    // （第 4 层土温，100–289 cm）就取起转起点的 stl4 作深层温度；否则保持起转初值（loadPixelEbForcing 写 warning）。
    bool deepSoilFromStl4 = false;
    std::vector<std::string> spinupNotes;
};

PixelEbForcing loadPixelEbForcing(const PixelEbScene& scene);
double pixelEbAirTemperature(const PixelEbScene& scene, const PixelEbForcing& forcing, size_t pixel, double dem, double time);
std::vector<float> readPixelEbSoilMoisture(const PixelEbScene& scene, PixelEbForcing& forcing);

void logPixelEbConvergence(size_t nodeIndex, const PixelEbNodeConvergence& node, double maxUnconvergedFraction);
void writePixelEbAbortedReport(const ImageConfig& config, const PixelEbProducts& products);

// Write the EB background and its diagnostics. posterior is present when LSCT or
// assimilation replaced the background temperatures used for imaging.
void writePixelEbProducts(const ImageConfig& config, const Grid& grid,
                          const PixelEbForcing& forcing, const PixelEbProducts& ebProducts,
                          const std::array<std::vector<float>, 4>& background,
                          const std::array<std::vector<float>, 4>* posterior,
                          CPLJSONObject& summary, CPLJSONObject& temperatureInfo, CPLJSONArray& products);

}  // namespace stream
