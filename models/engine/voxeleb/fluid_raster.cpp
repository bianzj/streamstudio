// VoxelEB 流场切片：从指定高度所在的水平层生成风场和摄氏气温 GeoTIFF，固体位置保留 NaN。

#include "fluid_raster.h"

#include <gdal_priv.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace histream::voxeleb {

// 将请求高度限制到有效格层，翻转 z 方向行序并按需提取风速、三个分量和气温。
void writeFluidRasters(const std::filesystem::path& directory, std::array<int, 3> dimensions,
                       std::array<float, 3> spacing, double originX, double upperY,
                       float height, ObservationMinute time, bool outputWind, bool outputAirTemperature,
                       const std::function<FluidRasterCell(std::size_t)>& readCell)
{
    if (!outputWind && !outputAirTemperature) return;
    const auto [nx, ny, nz] = dimensions;
    const int layer = static_cast<int>(std::clamp(std::floor(height / spacing[1]), 0.0f, static_cast<float>(ny - 1)));
    const auto pixelCount = static_cast<std::size_t>(nx) * nz;
    const float noData = std::numeric_limits<float>::quiet_NaN();
    std::array<std::vector<float>, 4> wind;
    std::vector<float> temperature;
    if (outputWind) for (auto& band : wind) band.assign(pixelCount, noData);
    if (outputAirTemperature) temperature.assign(pixelCount, noData);
    for (int z = 0; z < nz; ++z) {
        for (int x = 0; x < nx; ++x) {
            const auto source = static_cast<std::size_t>(x) + static_cast<std::size_t>(nx) * (z + static_cast<std::size_t>(nz) * layer);
            const auto pixel = static_cast<std::size_t>(nz - 1 - z) * nx + x;
            const auto cell = readCell(source);
            if (cell.solid) continue;
            if (outputWind) {
                const auto [u, w, v] = cell.windMps;
                wind[0][pixel] = std::sqrt(u * u + v * v);
                wind[1][pixel] = u;
                wind[2][pixel] = w;
                wind[3][pixel] = v;
            }
            if (outputAirTemperature) temperature[pixel] = cell.airTemperatureK - 273.15f;
        }
    }

    std::ostringstream timestamp, requestedHeight;
    timestamp << "DOY" << time.dayOfYear << '_' << std::setw(2) << std::setfill('0')
              << time.minuteOfDay / 60 << '-' << std::setw(2) << time.minuteOfDay % 60;
    requestedHeight << std::fixed << std::setprecision(2) << height;
    std::filesystem::create_directories(directory);
    GDALAllRegister();
    auto* driver = GetGDALDriverManager()->GetDriverByName("GTiff");
    if (!driver) throw std::runtime_error("GDAL GTiff driver is unavailable");
    // 按产品创建浮点影像，写入局地坐标变换、时间以及请求高度与实际层中心高度。
    const auto write = [&](const char* name, int bandCount, const auto& writeBands) {
        const auto path = directory / (std::string("fluid_") + name + "_H=" + requestedHeight.str() + "m_T=" + timestamp.str() + ".tif");
        std::unique_ptr<GDALDataset, decltype(&GDALClose)> dataset(driver->Create(path.string().c_str(), nx, nz, bandCount, GDT_Float32, nullptr), GDALClose);
        if (!dataset) throw std::runtime_error("Cannot create fluid GeoTIFF: " + path.string());
        double transform[]{originX, spacing[0], 0.0, upperY, 0.0, -spacing[2]};
        dataset->SetGeoTransform(transform);
        dataset->SetMetadataItem("MODEL", "VoxelEB D3Q19 BGK LBM");
        dataset->SetMetadataItem("TIME", timestamp.str().c_str());
        dataset->SetMetadataItem("REQUESTED_HEIGHT_M", std::to_string(height).c_str());
        dataset->SetMetadataItem("ACTUAL_HEIGHT_M", std::to_string((layer + 0.5f) * spacing[1]).c_str());
        dataset->SetMetadataItem("COORDINATE_SYSTEM", "Local scene coordinates in metres");
        writeBands([&](int index, std::vector<float>& values, const char* description, const char* unit) {
            auto* band = dataset->GetRasterBand(index);
            band->SetDescription(description);
            band->SetUnitType(unit);
            band->SetNoDataValue(noData);
            if (band->RasterIO(GF_Write, 0, 0, nx, nz, values.data(), nx, nz, GDT_Float32, 0, 0) != CE_None)
                throw std::runtime_error("Cannot write fluid GeoTIFF raster band");
        });
        dataset.reset();
        std::cout << "FLUID_OUTPUT\t" << path.string() << std::endl;
    };
    if (outputWind) write("wind", 4, [&](const auto& band) {
        band(1, wind[0], "Horizontal wind speed", "m/s");
        band(2, wind[1], "Wind X component", "m/s");
        band(3, wind[2], "Wind vertical component", "m/s");
        band(4, wind[3], "Wind Y component", "m/s");
    });
    if (outputAirTemperature) write("air_temperature", 1, [&](const auto& band) {
        band(1, temperature, "Air temperature", "degree Celsius");
    });
}

} // namespace histream::voxeleb
