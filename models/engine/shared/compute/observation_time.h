// 将以日表示的观测时刻换成 TIFF 命名所用的年积日和日内分钟。

#pragma once

#include <algorithm>
#include <cmath>

namespace histream {

struct ObservationMinute {
    int dayOfYear;
    int minuteOfDay;
};

// Keep the float product used in existing TIFF filenames, including minute carry.
inline ObservationMinute tiffObservationMinute(float julianTime)
{
    int day = static_cast<int>(std::floor(julianTime));
    int minute = static_cast<int>(std::lround((julianTime - static_cast<float>(day)) * 1440.0f));
    if (minute >= 1440) {
        minute -= 1440;
        ++day;
    }
    return {day, (std::max)(0, minute)};
}

} // namespace histream
