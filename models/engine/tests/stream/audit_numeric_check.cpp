#include "pixeleb/forcing/forcing_resample.h"
#include "pixeleb/shortwave.h"
#include "shared/imaging/map_step.h"
#include "shared/imaging/physics/constants.h"
#include "shared/io/raster.h"
#include "shared/io/utc.h"

#include <cmath>
#include <iostream>
#include <vector>

namespace {

int failures = 0;

void require(bool condition, const char* message)
{
    if (!condition) {
        std::cerr << message << '\n';
        ++failures;
    }
}

void checkRadiationCoverage()
{
    using namespace stream;
    using Kind = RecordsCoverResult::Kind;
    ForcingChannel channel;
    channel.kind = "interval_mean";
    channel.stamp = "interval_end";
    constexpr int64_t hour = 477003;
    const std::vector<double> times{hour - 0.75, hour - 0.5, hour - 0.25, hour};
    require(checkRecordsCover(channel, 0.25, times, true, 6.0, hour, hour).kind == Kind::Covered,
            "Four contiguous 15-minute records must cover the hour");
    require(checkRecordsCover(channel, 0.25, {times[0], times[2], times[3]}, true, 6.0, hour, hour).kind == Kind::FluxHourUncovered,
            "A missing 15-minute record must leave the hour uncovered");
    std::vector<double> hourly;
    distributeFlux(fluxRecordsFrom(channel, 0.25, times, {200, 250, 300, 350}), FluxShape::Smooth, 0, 0, hour, hour, hourly);
    require(std::abs(hourly[0] - 275) < 1e-9, "Subhourly energy must be conserved in the hourly average");
    channel.kind = "cumulative";
    channel.resetHourUtc = 0;
    require(checkRecordsCover(channel, 0.25, times, true, 6.0, hour, hour).kind == Kind::FluxHourUncovered,
            "A cumulative record needs its preceding record unless it starts at the reset time");
    channel.kind = "instant";
    require(checkRecordsCover(channel, 1, {hour, hour + 1}, false, 6, hour, hour + 1, kInstantRadiationShiftHours).kind == Kind::NoRecordBefore,
            "Instantaneous irradiance at the first hour needs an earlier record to reconstruct the preceding midpoint");
    require(checkRecordsCover(channel, 1, {hour - .5, hour + .5}, false, 6, hour, hour + 1, kInstantRadiationShiftHours).kind == Kind::Covered,
            "Instantaneous samples exactly at the radiation hour midpoints must cover both hours");
}

void checkForcingTimestamps()
{
    using namespace stream;
    const double expected = secondsFromUtc({2024, 6, 1, 4});
    double seconds = 0;
    require(parseForcingTimestamp("2024-06-01T12:00:00+0800", -6, false, seconds) && seconds == expected,
            "An explicit compact station offset must override the configured offset");
    require(parseForcingTimestamp("2024-06-01 12:00:00 +08:00", 0, true, seconds) && seconds == expected,
            "CF origins must use the explicitly supplied offset");
    require(parseForcingTimestamp("2024-6-1", 0, true, seconds) && seconds == secondsFromUtc({2024, 6, 1}),
            "CF origins can be dates without an explicit clock");
    require(!parseForcingTimestamp("2024-02-30T00:00:00Z", 0, false, seconds) &&
                !parseForcingTimestamp("2024-06-01T12:00:00+08:99", 0, false, seconds) &&
                !parseForcingTimestamp("2024-06-01T12:00:00+0800junk", 0, false, seconds),
            "Invalid dates, offsets and trailing characters must be rejected");
}

void checkBoundedMap()
{
    using namespace stream::map_detail;
    const Matrix normal{{{2, 1}, {1, 2}}};
    const Controls zero{}, sd{1, 2}, low{-100, -100}, high{1, 100};
    Controls next{};
    require(boundedMapStep(normal, {6, 6}, zero, sd, low, high, 2, next) &&
                std::abs(next[0] - 1) < 1e-12 && std::abs(next[1] - 2.5) < 1e-12,
            "A bound on one coupled control must leave the other coordinate at its constrained optimum");
    const Controls active{1, 2.5};
    require(boundedMapStep(normal, {-2, -1}, active, sd, low, high, 2, next) &&
                std::abs(next[0]) < 1e-12 && std::abs(next[1] - 2.5) < 1e-12,
            "A control already at its upper bound must be able to move inward");
}

void checkRasterMask()
{
    GDALAllRegister();
    auto* driver = GetGDALDriverManager()->GetDriverByName("MEM");
    GDALDatasetUniquePtr dataset(driver->Create("", 4, 1, 1, GDT_Float32, nullptr));
    auto* band = dataset->GetRasterBand(1);
    float temperatures[] = {298, 335, -9999, 305};
    unsigned char validity[] = {255, 0, 255, 64};
    if (band->RasterIO(GF_Write, 0, 0, 4, 1, temperatures, 4, 1, GDT_Float32, 0, 0) != CE_None ||
        band->CreateMaskBand(GMF_PER_DATASET) != CE_None ||
        band->GetMaskBand()->RasterIO(GF_Write, 0, 0, 4, 1, validity, 4, 1, GDT_Byte, 0, 0) != CE_None) {
        require(false, "Could not create GDAL test fixture");
        return;
    }
    band->SetNoDataValue(-9999);
    band->SetScale(0.5);
    band->SetOffset(10);
    stream::Grid grid;
    grid.width = 4;
    grid.height = 1;
    const auto result = stream::readBand(*dataset, 1, grid, "validity mask");
    require(result[0] == 159 && std::isnan(result[1]) && std::isnan(result[2]) && result[3] == 162.5,
            "Both explicit mask and numeric NoData must be applied before scale and offset");
}

void checkParBoundary()
{
    using namespace stream;
    std::vector<float> direct(kSpectralCount, 1.0f), diffuse(kSpectralCount, 2.0f);
    const auto integrate = [&](int width) {
        auto bins = makeSolarBins(direct, diffuse, width);
        double photons = 0;
        for (size_t i = 0; i < bins.size(); ++i) photons += (bins.direct[i] + bins.diffuse[i]) * bins.photon[i];
        return photons;
    };
    const double reference = integrate(1);
    for (const int width : {10, 50, 76, 100})
        require(std::abs(integrate(width) / reference - 1.0) < 1e-12,
                "Binning must retain photon weight at and below 700 nm");
}

}  // namespace

int main()
{
    checkRadiationCoverage();
    checkForcingTimestamps();
    checkRasterMask();
    checkParBoundary();
    checkBoundedMap();
    return failures ? 1 : 0;
}
