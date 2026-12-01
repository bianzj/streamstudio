#pragma once

#include <array>
#include <vector>

namespace stream {

struct Grid;
struct ImageConfig;

// Read Tss, Tsh, Tcs and Tch in kelvin from the configured raster bands or constants.
std::array<std::vector<float>, 4> readPixelRtTemperatures(const ImageConfig& config, const Grid& grid);

}  // namespace stream
