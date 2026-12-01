#include "pixeleb/forcing/pixel_forcing.h"
#include "shared/imaging/thermal_view.h"
#include "shared/imaging/physics/spa.h"
#include "shared/io/utc.h"

#include <iomanip>
#include <iostream>

double histreamDeltaT(int year, int month);

int main()
{
    std::cout << std::setprecision(17);
    double unix_seconds, latitude, longitude, elevation, offset;
    while (std::cin >> unix_seconds >> latitude >> longitude >> elevation >> offset) {
        const stream::Sun geometric = stream::solarPosition(unix_seconds, latitude, longitude, elevation);
        if (!geometric.ok) return 1;

        // HiStream supplies the local calendar, time zone and monthly delta T.
        const auto local = stream::utcFromSeconds(unix_seconds + offset * 3600);
        spa_data apparent{};
        apparent.year = local.year;
        apparent.month = local.month;
        apparent.day = local.day;
        apparent.hour = local.hour;
        apparent.minute = local.minute;
        apparent.second = local.second;
        apparent.timezone = offset;
        apparent.delta_t = histreamDeltaT(local.year, local.month);
        apparent.latitude = latitude;
        apparent.longitude = longitude;
        apparent.elevation = elevation;
        apparent.pressure = 1013.25;
        apparent.temperature = 15;
        apparent.atmos_refract = 0.5667;
        apparent.function = SPA_ZA;
        if (SPACalc{}.spa_calculate(&apparent) != 0) return 2;

        const double noaa_cosine = stream::approximateCosZenith(latitude, longitude, unix_seconds);
        const double noaa_azimuth = stream::approximateSunAzimuth(latitude, longitude, unix_seconds);
        std::cout << geometric.zenith << ' ' << geometric.azimuth << ' '
                  << apparent.zenith << ' ' << apparent.azimuth << ' '
                  << noaa_cosine << ' ' << noaa_azimuth << '\n';
    }
    return std::cin.eof() ? 0 : 3;
}
