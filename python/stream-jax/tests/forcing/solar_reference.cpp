// 太阳位置对照程序：同一时刻同时检验像元与三维场景的太阳方向。
#include "pixeleb/forcing/pixel_forcing.h"
#include "shared/imaging/thermal_view.h"
#include "shared/imaging/physics/spa.h"
#include "shared/io/utc.h"

#include <iomanip>
#include <iostream>

// 测试驱动链接的原生月度 ΔT 实现，用于 SPA 时间尺度换算。
double histreamDeltaT(int year, int month);

// 以 Unix 秒为共同时间基准，并按输入时区恢复 SPA 所需的地方日历。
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
