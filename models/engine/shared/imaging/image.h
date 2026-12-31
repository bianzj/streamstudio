// ==========================================================================
// 文件：image.h
// 功能：STREAM 影像引擎计算链路（image.cpp）的对外入口声明
// 主要模块：
//   1. runImage：读取 stream-image-config v2 配置并完成一次过境时刻的整景模拟
// 数据流：main.cpp 的 stream run <config.json> 调用 runImage → image.cpp 完成成像/EB/同化/反演
// 注意：返回值作为进程退出码（0 表示成功，具体含义见 image.cpp 中 runImage 的实现）
// ==========================================================================

#pragma once
#include "../compute/run_options.h"
#include <algorithm>
#include <cmath>
#include <string>

namespace stream {

enum class TemperatureMode;

// 作用：执行一次 STREAM 影像运行（配置路径为 UTF-8 的 JSON 文件）。
// 输入：stream-image-config v2 配置文件路径；输出：写出各 GeoTIFF 与 scene_summary.json，返回退出码。
int runImage(const std::string& inputPath, const stream_engine::RunOptions& options = {},
             std::optional<TemperatureMode> expectedMode = std::nullopt);

// Shared helpers for the image pipeline and its temperature modes.
namespace image {

constexpr int kMoistureSteps = 1000;
// 将含水率限制在单位区间，四舍五入成千分级查表索引。
inline int moistureStep(float moisture)
{
    return static_cast<int>(std::lround(std::clamp(moisture, 0.0f, 1.0f) * kMoistureSteps));
}

// 检查经纬度的有限性和取值范围，避免无效位置参与太阳几何计算。
inline bool validPixelLocation(float latitude, float longitude)
{
    return std::isfinite(latitude) && std::isfinite(longitude) &&
           latitude >= -90 && latitude <= 90 && longitude >= -180 && longitude <= 180;
}

void progress(double percent, const std::string& stage);
void log(const std::string& text);
std::string format(double value, int digits = 2);
bool isMainThread();

}  // namespace image
}  // namespace stream
