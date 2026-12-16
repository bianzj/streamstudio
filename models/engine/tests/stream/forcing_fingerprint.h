// ==========================================================================
// 文件：forcing_fingerprint.h（pixel_shortwave_check 用，2026-12-12）
// 功能：确定性的假强迫源（各变量按格点、小时的解析函数，含缺测与负值），供 PixelForcing 的指纹（at、长波、两种短波插值、
//   坡面短波）在改写为单源核前后核对。只用于对照程序。
// ==========================================================================
#pragma once

#include "pixeleb/forcing/forcing_metadata.h"
#include "pixeleb/forcing/forcing_source.h"

#include <cmath>
#include <limits>

namespace stream_check {

class FakeForcing final : public stream::ForcingSource {
public:
    const stream::ForcingMetadata& metadata() const override { return meta_; }
    bool standardised() const override { return true; }
    const std::string& product() const override { return name_; }
    int year() const override { return 2019; }
    bool fullYear() const override { return false; }
    int64_t leadHours() const override { return 0; }
    bool available(const std::string&) const override { return true; }
    bool covers(const std::vector<std::string>&, int64_t, int64_t, std::string&) const override { return true; }
    void load(const std::vector<std::string>&, double, double, double, double, int64_t, int64_t) override {}
    stream::ForcingWeights weights(double latitude, double longitude) const override
    {
        stream::ForcingWeights w;
        const double fy = latitude - std::floor(latitude), fx = longitude - std::floor(longitude);
        const int base = static_cast<int>(std::floor(latitude) * 7 + std::floor(longitude)) & 63;
        w.index[0] = base;
        w.index[1] = base + 1;
        w.index[2] = base + 8;
        w.index[3] = base + 9;
        w.weight[0] = static_cast<float>((1 - fy) * (1 - fx));
        w.weight[1] = static_cast<float>((1 - fy) * fx);
        w.weight[2] = static_cast<float>(fy * (1 - fx));
        w.weight[3] = static_cast<float>(fy * fx);
        return w;
    }
    // 每个格点、小时的值；格点 13 在偶数小时缺测。
    float cell(const std::string& variable, int64_t hour, int index) const
    {
        if (index == 13 && hour % 2 == 0) return std::numeric_limits<float>::quiet_NaN();
        const double phase = 0.37 * index + 0.11 * static_cast<double>(hour % 1000);
        if (variable == "t2m") return static_cast<float>(290.0 + 8.0 * std::sin(phase));
        if (variable == "d2m") return static_cast<float>(280.0 + 6.0 * std::cos(phase));
        if (variable == "sp") return static_cast<float>(95000.0 + 3000.0 * std::sin(0.5 * phase));
        if (variable == "u10") return static_cast<float>(4.0 * std::sin(phase + 1.0));
        if (variable == "v10") return static_cast<float>(3.0 * std::cos(phase + 2.0));
        if (variable == "ssrd") return static_cast<float>(std::max(0.0, 700.0 * std::sin(0.26 * static_cast<double>(hour % 24) - 1.5)) + 5.0 * index);
        if (variable == "strd") return static_cast<float>(320.0 + 30.0 * std::cos(phase));
        return std::numeric_limits<float>::quiet_NaN();
    }
    float at(const std::string& variable, int64_t hour, const stream::ForcingWeights& w) const override
    {
        double sum = 0, total = 0;
        for (int k = 0; k < 4; ++k) {
            const float value = cell(variable, hour, w.index[k]);
            if (!std::isfinite(value)) continue;
            sum += w.weight[k] * value;
            total += w.weight[k];
        }
        return total > 1e-9 ? static_cast<float>(sum / total) : std::numeric_limits<float>::quiet_NaN();
    }
    float hourlyFlux(const std::string& variable, int64_t hour, const stream::ForcingWeights& w) const override
    {
        const float value = at(variable, hour, w);
        return std::isfinite(value) ? std::max(0.0f, value) : std::numeric_limits<float>::quiet_NaN();
    }
    bool loaded(const std::string&) const override { return true; }
    int64_t firstHour() const override { return 0; }
    int64_t lastHour() const override { return 1 << 30; }
    const std::vector<std::string>& notes() const override { return notes_; }
    const stream::ForcingReport& report() const override { return report_; }

private:
    stream::ForcingMetadata meta_{};
    std::string name_ = "fake";
    std::vector<std::string> notes_;
    stream::ForcingReport report_;
};

}  // namespace stream_check
