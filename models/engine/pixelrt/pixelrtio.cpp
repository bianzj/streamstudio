// 像元辐射传输的外部温度入口：不运行能量平衡，直接将四组分温度对齐到成像网格。

#include "pixelrtio.h"

#include "../shared/io/utc.h"
#include "../shared/imaging/config.h"
#include "../shared/imaging/image.h"
#include "../shared/io/raster.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace stream {
namespace {

// 作用：读取 RT 模式的某个组分温度栅格（K）。文件来源：单波段文件直接用；24 波段文件按过境时刻
// UTC 小时（四舍五入，上限 23）取第 hour+1 波段，并通过 automaticBand 回传；其他多波段文件必须
// 在配置里指定波段。常数来源铺满全网格；两者都没有时报缺少输入。
std::vector<float> componentRaster(const Field& field, const Grid& grid, const std::string& label, double overpass, int& automaticBand)
{
    if (field.fromFile()) {
        auto dataset = openRaster(field.file, label);
        int band = field.band;
        if (band <= 0) {
            if (dataset->GetRasterCount() == 1) band = 1;
            else if (dataset->GetRasterCount() == 24) {
                const UtcTime time = utcFromSeconds(overpass);
                const double hour = time.hour + time.minute / 60.0 + time.second / 3600.0;
                band = std::min(23, static_cast<int>(std::lround(hour))) + 1;
                automaticBand = band;
            } else throw std::runtime_error(label + "为多波段文件，请指定温度波段序号");
        }
        return readBand(*dataset, band, grid, label);
    }
    if (std::isfinite(field.value)) return std::vector<float>(grid.size(), static_cast<float>(field.value));
    throw std::runtime_error(std::string("缺少输入：") + label + "（K）");
}

}  // namespace

// 优先读取组合文件的前四个波段，否则逐项取栅格或常数；顺序为 Tss、Tsh、Tcs、Tch。
std::array<std::vector<float>, 4> readPixelRtTemperatures(const ImageConfig& config, const Grid& grid)
{
    std::array<std::vector<float>, 4> components;
    // RT 分支：组分温度来自 4 波段文件（Tss、Tsh、Tcs、Tch），或逐组分的栅格/常数（24 波段文件按 UTC 小时选）。
    const char* labels[] = {"光照土壤温度", "阴影土壤温度", "光照叶片温度", "阴影叶片温度"};
    if (!config.componentsFile.empty()) {
        auto dataset = openRaster(config.componentsFile, "组分温度文件");
        if (dataset->GetRasterCount() < 4) throw std::runtime_error("组分温度文件须有 4 个波段（Tss、Tsh、Tcs、Tch）");
        for (int index = 0; index < 4; ++index) components[index] = readBand(*dataset, index + 1, grid, labels[index]);
        image::log("组分温度来自 " + config.componentsFile);
    } else {
        int automaticBand = 0;
        for (int index = 0; index < 4; ++index) components[index] = componentRaster(config.components[index], grid, labels[index], config.overpass, automaticBand);
        if (automaticBand) image::log("24 波段组分温度按 UTC 小时自动选用第 " + std::to_string(automaticBand) + " 波段");
    }
    return components;
}

}  // namespace stream
