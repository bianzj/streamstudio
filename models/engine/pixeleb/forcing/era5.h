// ==========================================================================
// 文件：era5.h
// 功能：ERA5 / ERA5-Land 以及其他网格 NetCDF 强迫数据包（pack）的登记与读取接口
// 主要模块：
//   1. requiredVariables / optionalVariables：EB 需要/可选的标准量清单
//   2. registerPack / registerForcingPack：扫描 NetCDF，写数据包索引 JSON
//   3. Pack：ForcingSource 的网格实现（open → covers → load → weights → at/hourlyFlux）
// 数据流：索引 JSON + NetCDF → Pack.load 按经纬窗口与小时范围读入内存 →
//   pixel_forcing 用 weights 做双线性插值
// 约定：时间为自 1970-01-01 UTC 起整小时数；ssrd/strd 的 hourlyFlux 返回 W m-2
// 注意：ERA5 / ERA5-Land 恒等布局（generic_=false）走原读取路径，与引入元数据层前逐位一致
// 与其他文件：era5.cpp 实现；元数据见 forcing_metadata.h；接口见 forcing_source.h
// ==========================================================================

#pragma once
#include "forcing_metadata.h"
#include "forcing_source.h"

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace stream::era5 {

// Required for every EB run; swvl1 additionally when soil moisture comes from ERA5.
const std::vector<std::string>& requiredVariables();
// Read when present: deep soil temperature, soil moisture and the surface geopotential.
const std::vector<std::string>& optionalVariables();

// Scans ERA5 / ERA5-Land hourly NetCDF files covering any period (one day up to a calendar year) and
// writes the pack index (kind stream-era5-pack). Returns true when every required variable is hourly
// continuous over the common period.
bool registerPack(const std::vector<std::string>& files, const std::filesystem::path& index, const std::string& product);

// Registers non-ERA5 gridded files described by forcing metadata (index kind stream-forcing-pack). `metadataSpec` is written to the index.
bool registerForcingPack(const std::vector<std::string>& files, const std::filesystem::path& index, const ForcingMetadata& metadata,
                         const std::string& metadataSpec);

using Weights = ForcingWeights;

// 模块：网格数据包。generic_ 为真时按元数据标准化（含时间重采样），
// 否则为 ERA5 原路径；data_ 按变量存放窗口内 [hour][row][column] 的 float 数据。
// One pack, read over a latitude/longitude window and a range of UTC hours (ERA5 implementation of ForcingSource).
class Pack : public ForcingSource {
public:
    // `metadata` (optional) decides how the files are read; without it the index "metadata" key or the preset of its product.
    // 2026-12-09 方法选项（决定 #4）：longwaveFallback 非空（运行配置 temperature.energy.longwaveFallback 写了）时覆盖元数据的
    // variables.longwaveDown.fallback（applyLongwaveFallback）；空串 = 元数据旧键或缺省 prata。
    void open(const std::filesystem::path& index, const ForcingMetadata* metadata = nullptr, const std::string& longwaveFallback = "");
    // 借用当前数据包解析后的强迫元数据。
    const ForcingMetadata& metadata() const override { return meta_; }
    // False for the identity ERA5 / ERA5-Land layout, which is read exactly as before the metadata layer existed.
    bool standardised() const override { return generic_; }
    // 将元数据中的气温递减率由 K/km 换算为 K/m。
    double lapseRate() const override { return meta_.lapseRateKPerKm / 1000.0; }
    // 返回加载窗口的行列乘积，用作逐帧格点步长。
    size_t cellCount() const override { return static_cast<size_t>(rows_) * static_cast<size_t>(columns_); }
    // 取得索引记录的年份，不从当前加载窗口推算。
    int year() const override { return year_; }
    // Every required variable has all hours of year().
    bool fullYear() const override { return fullYear_; }
    // True when every timed variable in `variables` has each hour of [firstHour, lastHour]; otherwise `gap`
    // names the first variable and hour that are missing.
    bool covers(const std::vector<std::string>& variables, int64_t firstHour, int64_t lastHour, std::string& gap) const override;
    // 标记 ERA5-Land 产品，供累积通量等差异化处理使用。
    bool landProduct() const { return land_; }
    int64_t leadHours() const override;
    // 返回数据包的产品标识，不复制索引字符串。
    const std::string& product() const override { return product_; }
    bool available(const std::string& variable) const override;
    // Loads [firstHour, lastHour] (hours since 1970-01-01 UTC); hours outside the pack reuse the nearest one.
    void load(const std::vector<std::string>& variables, double latitudeMin, double latitudeMax, double longitudeMin,
              double longitudeMax, int64_t firstHour, int64_t lastHour) override;
    Weights weights(double latitude, double longitude) const override;
    // Value at an hour (clamped to the loaded range), NaN-aware bilinear in space.
    float at(const std::string& variable, int64_t hour, const Weights& weights) const override;
    // Mean downward flux (W m-2) over the hour ending at `hour`, de-accumulating ERA5-Land.
    float hourlyFlux(const std::string& variable, int64_t hour, const Weights& weights) const override;
    // 检查变量是否已读入内存，区别于仅在索引中可用。
    bool loaded(const std::string& variable) const override { return data_.count(variable) > 0; }
    // 返回已加载时间窗口的起始整点小时。
    int64_t firstHour() const override { return firstHour_; }
    // 返回已加载时间窗口的末尾整点小时。
    int64_t lastHour() const override { return lastHour_; }
    // 读取当前强迫源累积的说明信息，保留原顺序。
    const std::vector<std::string>& notes() const override { return notes_; }
    // 取得标准化过程的告警、换算和剔除计数。
    const ForcingReport& report() const override { return report_; }

private:
    ForcingReport report_;
    ForcingMetadata meta_;
    bool generic_ = false;      // data are standardised through the metadata (hourly fluxes are stored as W m-2)
    std::string indexProduct_;
    // generic path
    std::vector<std::string> channelsFor(const std::vector<std::string>& variables) const;
    const ForcingChannel* channelOf(const std::string& key) const;
    std::string rawName(const std::string& key) const;
    double stepOf(const std::string& key) const;
    bool channelCovers(const std::string& key, int64_t firstHour, int64_t lastHour, std::string& gap) const;
    void loadGeneric(const std::vector<std::string>& variables, int64_t firstHour, int64_t lastHour);
    struct Source { int file = -1; size_t time = 0; };
    std::vector<std::string> files_;
    std::map<std::string, std::map<int64_t, Source>> sources_;
    std::map<std::string, std::vector<float>> data_;  // [hour][row][column] in the window
    std::map<std::string, std::vector<char>> exact_;  // per loaded hour: read from the pack (not filled in)
    std::vector<std::string> notes_;
    std::string product_;
    bool land_ = false, fullYear_ = false;
    int year_ = 0;
    double latitude0_ = 0, latitudeStep_ = 0, longitude0_ = 0, longitudeStep_ = 0;
    int latitudeCount_ = 0, longitudeCount_ = 0;
    bool globalLongitude_ = false, longitude360_ = false;
    int row0_ = 0, rows_ = 0, column0_ = 0, columns_ = 0;
    int64_t firstHour_ = 0, lastHour_ = -1;
    float sample(const std::vector<float>& values, size_t offset, const Weights& weights) const;
};

}  // namespace stream::era5
