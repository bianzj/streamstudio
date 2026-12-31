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

// 测试专用强迫源不参与生产驱动的文件选择。
namespace stream_check {

// 用解析式实现数据源接口，在固定位置和时刻重复产生相同气象样本。
class FakeForcing final : public stream::ForcingSource {
public:
    // 提供默认元数据，不从外部文件加载变量描述。
    const stream::ForcingMetadata& metadata() const override { return meta_; }
    // 生成值已采用测试所需标准单位，不需再转换。
    bool standardised() const override { return true; }
    // 返回固定产品名以区别于真实驱动数据。
    const std::string& product() const override { return name_; }
    // 用固定年份消除检查结果对运行日期的依赖。
    int year() const override { return 2019; }
    // 该模拟源不声明为整年文件。
    bool fullYear() const override { return false; }
    // 模拟源不附加预报提前量。
    int64_t leadHours() const override { return 0; }
    // 不在元数据阶段过滤变量；未知变量由格点求值返回缺测。
    bool available(const std::string&) const override { return true; }
    // 假定请求的时间窗可取样，单点缺测仍由格点函数决定。
    bool covers(const std::vector<std::string>&, int64_t, int64_t, std::string&) const override { return true; }
    // 测试值按需生成，无需为请求范围分配或读取缓存。
    void load(const std::vector<std::string>&, double, double, double, double, int64_t, int64_t) override {}
    // 用经纬度小数部分生成四角双线性权重，整数部分决定合成格点编号。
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
    // 跳过缺测格点并重归一有效权重；剩余权重过小时返回缺测。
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
    // 对插值后的通量设零下限，不把无效样本改成零。
    float hourlyFlux(const std::string& variable, int64_t hour, const stream::ForcingWeights& w) const override
    {
        const float value = at(variable, hour, w);
        return std::isfinite(value) ? std::max(0.0f, value) : std::numeric_limits<float>::quiet_NaN();
    }
    // 所有通道都可立即查询，不依赖预加载状态。
    bool loaded(const std::string&) const override { return true; }
    // 测试时间轴从零小时开始。
    int64_t firstHour() const override { return 0; }
    // 提供足够大的有限小时上界，避免依赖真实数据期限。
    int64_t lastHour() const override { return 1 << 30; }
    // 暴露测试源自有的说明列表，生命周期与源对象相同。
    const std::vector<std::string>& notes() const override { return notes_; }
    // 返回默认报告，满足生产读取接口的只读契约。
    const stream::ForcingReport& report() const override { return report_; }

private:
    stream::ForcingMetadata meta_{};
    std::string name_ = "fake";
    std::vector<std::string> notes_;
    stream::ForcingReport report_;
};

}  // namespace stream_check
