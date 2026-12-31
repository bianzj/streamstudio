// 声明外部组分温度读取接口；四张栅格共用目标网格，温度单位为 K。

#pragma once

#include <array>
#include <vector>

namespace stream {

struct Grid;
struct ImageConfig;

// Read Tss, Tsh, Tcs and Tch in kelvin from the configured raster bands or constants.
std::array<std::vector<float>, 4> readPixelRtTemperatures(const ImageConfig& config, const Grid& grid);

}  // namespace stream
