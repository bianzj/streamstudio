// 像元能量平衡的输入输出：加载网格或站点强迫，准备土壤水分并输出收敛报告与栅格产品。

#include "pixelebio.h"

#include "pixeleb.h"
#include "forcing/era5.h"
#include "forcing/forcing_metadata.h"
#include "forcing/pixel_forcing.h"
#include "forcing/station_source.h"
#include "../shared/io/utc.h"
#include "../shared/imaging/image.h"
#include "../shared/imaging/parallel_error.h"
#include "../shared/imaging/physics/constants.h"
#include "../shared/io/raster.h"

#include <cpl_json.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace stream {
namespace {

// 站点数据优先取 forcing.files，缺省时使用元数据登记的 CSV。其他数据源使用网格数据包。
std::unique_ptr<ForcingSource> openForcingSource(const ImageConfig& config)
{
    // 2026-12-09 方法选项（决定 #4）：运行配置 temperature.energy.longwaveFallback 写了时优先于元数据旧键 variables.longwaveDown.fallback。
    const std::string longwaveFallback = config.longwaveFallbackSet ? stream::unified::optionName(config.longwaveFallback) : "";
    ForcingMetadata forcingMetadata;
    if (!config.forcingMetadata.empty()) {
        forcingMetadata = resolveForcingMetadata(config.forcingMetadata, config.forcingBaseDir);
        ForcingIssues issues;
        applyLongwaveFallback(forcingMetadata, longwaveFallback, issues);
        if (!issues.ok()) throw std::runtime_error(issues.errorText());
    }
    if (!config.forcingMetadata.empty() && forcingMetadata.station()) {
        std::vector<std::filesystem::path> csv;
        // 相对路径以给定基准目录解析，绝对路径不再拼接。
        const auto absolute = [&](const std::filesystem::path& file, const std::filesystem::path& base) { return file.is_absolute() ? file : base / file; };
        for (const auto& file : config.forcingFiles) csv.push_back(absolute(file, config.forcingBaseDir));
        if (csv.empty())
            for (const auto& entry : forcingMetadata.stations)
                if (!entry.file.empty()) csv.push_back(absolute(pathFromUtf8(entry.file), forcingMetadata.baseDir.empty() ? config.forcingBaseDir : forcingMetadata.baseDir));
        return std::make_unique<StationSource>(forcingMetadata, csv);
    }
    auto grid = std::make_unique<era5::Pack>();
    grid->open(config.era5Pack, config.forcingMetadata.empty() ? nullptr : &forcingMetadata, longwaveFallback);
    return grid;
}

}  // namespace

using image::format;
using image::log;

// 根据场景覆盖范围与起转时段加载强迫源，准备推进节点和可用变量信息。
PixelEbForcing loadPixelEbForcing(const PixelEbScene& scene)
{
    const auto& [config, classes, grid, type, latitude, longitude, startRow, endRow, startColumn, endColumn] = scene;
    const double overpass = config.overpass;
    image::progress(2, "读取气象数据包");
    PixelEbForcing forcing;
    forcing.source = openForcingSource(config);
    ForcingSource& pack = *forcing.source;
    {
        const ForcingMetadata& used = pack.metadata();
        log("气象强迫元数据：" + used.name + "（" + (used.origin == "preset" ? "预设" : used.origin == "file" ? "文件 " + utf8FromPath(used.path) : used.origin == "pack" ? "数据包索引" : "内联") +
            "，" + (pack.standardised() ? "经元数据标准化" : "ERA5 原布局，无换算") + "）");
        for (const auto& text : pack.report().infos) log("气象强迫：" + text);
        for (const auto& text : pack.report().warnings) log("警告：" + text);
    }
    const UtcTime when = utcFromSeconds(overpass);
    // 步骤 3a：统计处理区域内有效像元的经纬度范围，并检查是否含水体（水体取 skt），
    //          用于只向数据包载入覆盖该范围的强迫数据。
    double latMin = 90, latMax = -90, lonMin = 180, lonMax = -180;
    bool waterPresent = false;
    for (int row = startRow; row < endRow; ++row)
        for (int column = startColumn; column < endColumn; ++column) {
            const size_t pixel = static_cast<size_t>(row) * grid.width + column;
            if (!image::validPixelLocation(latitude[pixel], longitude[pixel])) continue;
            const auto* entry = classes.find(type[pixel]);
            if (!entry) continue;
            if (entry->surface == SurfaceKind::Water) waterPresent = true;
            latMin = std::min<double>(latMin, latitude[pixel]); latMax = std::max<double>(latMax, latitude[pixel]);
            lonMin = std::min<double>(lonMin, longitude[pixel]); lonMax = std::max<double>(lonMax, longitude[pixel]);
        }
    if (latMin > latMax) throw std::runtime_error("计算范围内没有可用的像元（地类或经纬度无效）");
    // 步骤 3b：确定要读取的强迫变量：必需量，加可选的 swvl1（土壤水分来源为强迫）、
    //          skt（有水体像元）、z（按 DEM 做高程订正）；缺少可选量时降级并警告。
    std::vector<std::string> variables = era5::requiredVariables();
    if (config.soilMoistureFromEra5) {
        if (pack.available("swvl1")) variables.push_back("swvl1");
        else {
            // 2026-12-05 健壮优先：站点 CSV 等通常没有土壤水分，不再中止整次运行，改用地类缺省含水量并标注。
            forcing.soilMoistureMissing = true;
            const std::string text = "土壤水分来源为气象强迫，但气象强迫数据里没有土壤水分（variables.soilMoisture），本次所有像元改用地类缺省含水量；"
                "需要逐像元土壤水分时请把 temperature.soilMoisture.source 设为 user 并提供土壤水分栅格";
            addRunWarning(text);
            forcing.spinupNotes.push_back("土壤水分降级：" + text);
        }
    }
    // Water pixels take the ERA5 skin temperature skt (the only use left of skt). Without skt in the pack they degrade to the
    // 2 m air temperature at the overpass (warning + scene_summary note) instead of failing the run.
    if (waterPresent) {
        if (pack.available("skt")) variables.push_back("skt");
        else {
            forcing.waterSkinMissing = true;
            const std::string text = "气象强迫数据没有 skt（variables.skinTemperature），计算范围内的水体像元改取过境时刻 2 m 气温作为水面温度（水体通常与气温相差数 K，精度较低）";
            log("警告：" + text);
            forcing.spinupNotes.push_back("水体降级：" + text);
        }
    }
    forcing.elevationCorrection = config.elevationCorrection && config.dem.present() && pack.available("z");
    if (forcing.elevationCorrection) variables.push_back("z");
    else if (config.elevationCorrection && config.dem.present())
        log("警告：已要求按 DEM 订正气温与气压，但气象强迫数据没有地表位势/海拔（variables.orography 或站点海拔），本次不做高程订正");
    // 步骤 3c：确定能量平衡的时间栅格。起转节点数 N = temperature.spinupHours（整点时次个数），
    //          起点相对过境往前数（不是固定 00 UTC）；过境前 5 min 内的整点由过境节点代替；
    //          数据包不覆盖起点时退到连续覆盖的最早时次并警告（见 README“起转节点数”）。
    // Hours the solver reads: the march start through the hour after the overpass (flux interpolation);
    // ERA5-Land de-accumulation also needs the hour before the start.
    int64_t lastHour = static_cast<int64_t>(std::ceil(overpass / 3600.0)) + 1;
    const int64_t overpassHour = static_cast<int64_t>(std::floor(overpass / 3600.0));
    {
        // 2026-12-05 健壮优先：数据包末尾不够长（例如按天的 00–23 UTC 包、过境在 22:00 UTC 之后）时，
        // 不再中止，而是把读取终点退到数据包覆盖的最后一个时次（取值函数对之后的小时沿用最近一小时），并告警。
        std::string endGap;
        int64_t coveredLast = lastHour;
        while (coveredLast > overpassHour && !pack.covers(variables, overpassHour, coveredLast, endGap)) --coveredLast;
        if (coveredLast < lastHour && pack.covers(variables, overpassHour, coveredLast, endGap)) {
            const std::string text = "气象数据包只覆盖到 " + formatUtc(static_cast<double>(coveredLast) * 3600.0) +
                "，过境时刻之后的时次（插值用）改为沿用最近一小时；请补充过境后一小时的数据以获得完整精度";
            addRunWarning(text);
            forcing.spinupNotes.push_back("强迫终点不足：" + text);
            lastHour = coveredLast;
        }
    }
    // FIX(2026-11-21 B10, 2026-11-24): march start = the spinupHours-th whole-hour ERA5 node counted backwards from
    // the last whole hour before the overpass (a whole hour within 5 min before the overpass is replaced by the
    // overpass node, the same tolerance as the node list below), i.e. the floor of the overpass time on the hourly
    // grid, not a fixed clock time. 0 nodes: only the overpass node. If the pack does not cover the start, the
    // march starts at the earliest hour the pack covers continuously up to lastHour (warning + scene_summary note).
    // (Was: 00 UTC of the overpass day; 2026-11-21: floor(overpass - 24 h).)
    const int64_t lastNodeHour = static_cast<int64_t>(std::ceil((overpass - 300.0) / 3600.0)) - 1;
    const int requestedNodes = config.spinupHours;
    // A11-5（2026-12-14）：实际使用的起转节点数（过境前没有可用整点时降级为 0，见下）；requestedNodes 保留用户请求值用于提示。
    int spinupNodes = requestedNodes;
    const int64_t desiredStartHour = requestedNodes > 0 ? lastNodeHour - (requestedNodes - 1) : overpassHour;
    int64_t startHour = std::min(desiredStartHour, overpassHour);
    const bool yearEdgePack = pack.fullYear() && pack.year() == when.year;
    {
        std::string coverageGap;
        // ERA5-Land de-accumulation also reads the hour before the start, so that hour must be covered too.
        const int64_t landLead = pack.leadHours();
        while (startHour < overpassHour && !pack.covers(variables, startHour - landLead, lastHour, coverageGap)) ++startHour;
        // A11-5：循环停在 overpassHour 并不表示该时次已被覆盖。原来仍按它算出 ≥ 1 个“可用”节点，警告写“改从该时次起转”，
        // 随后在下面的覆盖检查处中止，信息误导。这里复核一次：未覆盖时可用节点为 0（整年数据包按年边界规则视为覆盖，行为不变）。
        const bool startCovered = yearEdgePack || pack.covers(variables, startHour - landLead, lastHour, coverageGap);
        const int64_t usableNodes = requestedNodes > 0 && startCovered ? std::max<int64_t>(0, lastNodeHour - startHour + 1) : 0;
        if (requestedNodes > 0 && usableNodes == 0 && !yearEdgePack) {
            // A11-5：原来在这里 throw 中止整次运行。改为降级为 0 个起转节点（与 temperature.spinupHours = 0 相同：只解过境节点，
            // 初值取过境时刻 2 m 气温）继续运行并写 warning。过境时刻本身也没有数据时（startCovered 为假），由下面的覆盖检查报出准确的错误。
            spinupNodes = 0;
            startHour = overpassHour;
            if (startCovered) {
                const std::string text = "气象数据包在过境时刻 " + formatUtc(overpass) + " 之前没有可用的整点时次（过境前 5 min 内的整点由过境节点代替），"
                    "无法按 temperature.spinupHours = " + std::to_string(requestedNodes) + " 起转；本次降级为 0 个起转节点：只求解过境时刻，"
                    "组分温度与土壤热历史的初值取过境时刻 2 m 气温，结果可信度较低。请补充过境前的逐小时数据";
                addRunWarning(text);
                forcing.spinupNotes.push_back("起转降级：" + text);
            }
        } else if (requestedNodes > 0 && usableNodes < requestedNodes) {
            const std::string text = "气象数据包不覆盖要求的起转起点 " + formatUtc(static_cast<double>(desiredStartHour) * 3600.0) +
                "（temperature.spinupHours = " + std::to_string(requestedNodes) + " 个时次），能量平衡改从数据包可用的最早时次 " +
                formatUtc(static_cast<double>(startHour) * 3600.0) + " 起转，实际 " + std::to_string(usableNodes) + " 个时次；结果的土壤热历史偏短，请补充更早的逐小时数据";
            log("警告：" + text);
            forcing.spinupNotes.push_back("起转不足：" + text);
        }
        forcing.spinupNodesUsed = static_cast<int>(usableNodes);
    }
    forcing.marchStartHour = startHour;
    forcing.marchStart = spinupNodes > 0 ? static_cast<double>(startHour) * 3600.0 : overpass;  // A11-5：降级后按 0 个节点
    forcing.spinupUsedHours = (overpass - forcing.marchStart) / 3600.0;
    // 步骤 3d：检查数据包对 [firstHour, lastHour] 的覆盖（整年数据包允许年边界外沿用最近一小时），
    //          然后只载入所需范围与变量，并生成节点序列 nodes = 整点起转节点 + 过境节点。
    //          leadHours 为 ERA5-Land 累积辐射差分需要的起点之前的小时数。
    const int64_t firstHour = startHour - pack.leadHours();
    // 2026-12-09 方法选项（决定 #7）：深层土柱固定温度下边界的深层温度：deepSoilTemperature 没给时取 ERA5 stl4（数据包有且覆盖本时段），
    // 否则保持起转初值并警告。只有 ERA5 原布局的数据包能提供 stl4（元数据标准化路径与站点数据没有这个量）。
    if (config.soilHeatMethod == SoilHeatMethod::Depth && config.soilBottomBoundary == stream::unified::SoilBottomBoundary::fixedTemperature &&
        !std::isfinite(config.deepSoilTemperature)) {
        std::string stlGap;
        if (pack.available("stl4") && pack.covers({"stl4"}, firstHour, lastHour, stlGap)) {
            variables.push_back("stl4");
            forcing.deepSoilFromStl4 = true;
            log("土柱下边界：soilBottomBoundary = fixedTemperature，深层温度取起转起点的 ERA5 stl4（100–289 cm 土温）");
        } else {
            const std::string text = "soilBottomBoundary = fixedTemperature 但没有给 deepSoilTemperature，气象强迫也没有 ERA5 stl4，"
                "土柱底部（3 m）固定为起转初值（起点 2 m 气温）";
            addRunWarning(text);
            forcing.spinupNotes.push_back("下边界降级：" + text);
        }
    }
    std::string gap;
    // A whole-year pack keeps the year-edge rule: hours just outside the year reuse the nearest one.
    if (!pack.covers(variables, firstHour, lastHour, gap) && !(pack.fullYear() && pack.year() == when.year))
        throw std::runtime_error("气象数据包未覆盖本次能量平衡所需时段 " + formatUtc(firstHour * 3600.0) + " – " + formatUtc(lastHour * 3600.0) +
                                 "（" + gap + "）。请补充该时段的逐小时数据后重新登记");
    const size_t warningsBeforeLoad = pack.report().warnings.size();
    pack.load(variables, latMin, latMax, lonMin, lonMax, firstHour, lastHour);
    // load() 期间新增的强迫警告（如站点窗口内缺测、瞬时通量重采样不守恒）同样写入日志；前面只记录了打开数据时的警告。
    for (size_t index = warningsBeforeLoad; index < pack.report().warnings.size(); ++index) log("警告：" + pack.report().warnings[index]);
    for (const auto& note : pack.notes()) log("气象强迫：" + note);
    // Whole-hour nodes from the march start, stopping 5 min before the overpass, then the overpass node itself.
    if (spinupNodes > 0)  // A11-5：降级为 0 个起转节点时只有过境节点
        for (double node = forcing.marchStart; node < overpass - 300.0; node += 3600.0) forcing.nodes.push_back(node);
    forcing.nodes.push_back(overpass);
    forcing.spinupNodesUsed = static_cast<int>(forcing.nodes.size()) - 1;
    // 2026-12-05：强迫量级抽查。元数据的单位或 kind 与数据不符（例如累积 J m-2 当作 W m-2、气温 ℃ 当作 K、气压 Pa/kPa 混用）
    // 时，求解器会静默钳位后照常收敛；这里在载入后按抽样像元 × 全部节点统计越出合理范围的比例，超过 5% 就写入警告与
    // scene_summary 的说明，提示用户核对单位。只告警、不改值、不中止。
    {
        std::vector<size_t> samplePixels;
        const size_t area = static_cast<size_t>(std::max(0, endRow - startRow)) * static_cast<size_t>(std::max(0, endColumn - startColumn));
        const size_t stride = std::max<size_t>(1, area / 400);
        size_t ordinal = 0;
        for (int row = startRow; row < endRow; ++row)
            for (int column = startColumn; column < endColumn; ++column, ++ordinal) {
                if (ordinal % stride) continue;
                const size_t pixel = static_cast<size_t>(row) * grid.width + column;
                if (image::validPixelLocation(latitude[pixel], longitude[pixel])) samplePixels.push_back(pixel);
            }
        long long samples = 0, daySamples = 0, badTa = 0, badP = 0, badWind = 0, badLw = 0, swCapped = 0;
        double taSum = 0, pSum = 0;
        for (const size_t pixel : samplePixels) {
            const PixelForcing pixelForcing(pack, latitude[pixel], longitude[pixel], 0.0);
            for (const double when : forcing.nodes) {
                const Forcing value = pixelForcing.at(when);
                ++samples;
                if (std::isfinite(value.ta)) taSum += value.ta;
                if (std::isfinite(value.p)) pSum += value.p;
                if (!std::isfinite(value.ta) || value.ta < 190.0 || value.ta > 335.0) ++badTa;
                if (!std::isfinite(value.p) || value.p < 300.0 || value.p > 1100.0) ++badP;
                if (!std::isfinite(value.wind) || value.wind > 60.0) ++badWind;
                if (!std::isfinite(value.longwave) || value.longwave < 80.0 || value.longwave > 600.0) ++badLw;
                const double mu = approximateCosZenith(latitude[pixel], longitude[pixel], when);
                if (mu > 0.15) {
                    ++daySamples;
                    if (std::isfinite(value.shortwave) && value.shortwave >= 0.999 * 1400.0 * mu) ++swCapped;
                }
            }
        }
        // 报告分母为空时把占比记为零，避免生成非有限数值。
        const auto share = [](long long count, long long total) { return total > 0 ? double(count) / double(total) : 0.0; };
        // 将诊断比例换算成保留一位小数的百分数字符串。
        const auto percent = [&](long long count, long long total) { return format(100.0 * share(count, total), 1) + "%"; };
        std::vector<std::string> suspicious;
        if (share(badTa, samples) > 0.05)
            suspicious.push_back("2 m 气温 " + percent(badTa, samples) + " 不在 190–335 K（平均 " + format(samples ? taSum / samples : 0.0, 1) +
                                 " K）：常见原因是 ℃ 被声明为 K（unit 应为 degC）");
        if (share(badP, samples) > 0.05)
            suspicious.push_back("地面气压 " + percent(badP, samples) + " 不在 300–1100 hPa（平均 " + format(samples ? pSum / samples : 0.0, 1) +
                                 " hPa）：常见原因是 Pa / hPa / kPa 混用");
        if (share(badWind, samples) > 0.05) suspicious.push_back("风速 " + percent(badWind, samples) + " 超过 60 m/s：请核对风分量的单位");
        if (share(badLw, samples) > 0.05)
            suspicious.push_back("向下长波 " + percent(badLw, samples) + " 不在 80–600 W m-2：常见原因是累积量（J m-2）被声明为通量（W m-2）");
        if (share(swCapped, daySamples) > 0.05)
            suspicious.push_back("白天短波 " + percent(swCapped, daySamples) + " 顶到 1400·cosθ 上限被钳位：常见原因是累积量（J m-2）被声明为通量（W m-2）");
        for (const auto& text : suspicious) {
            addRunWarning("气象强迫量级可疑，" + text + "；结果照常输出，请核对气象强迫元数据的单位");
            forcing.spinupNotes.push_back("强迫量级可疑：" + text);
        }
    }
    log("气象强迫（" + pack.product() + "）" + (pack.fullYear() ? std::to_string(pack.year()) + " 整年" : "时段数据") + "：能量平衡从 " + formatUtc(forcing.marchStart) + " 推进到过境时刻（起转 " +
        std::to_string(forcing.spinupNodesUsed) + " 个整点时次 / 请求 " + std::to_string(requestedNodes) + "，" + format(forcing.spinupUsedHours, 2) + " h），共 " +
        std::to_string(forcing.nodes.size()) + " 个时次" + (forcing.elevationCorrection ? "，按 DEM 与气象强迫网格的地形高度差订正气温与气压" : ""));
    return forcing;
}

// 过境时刻的 swvl1 已按源元数据转换到 m³/m³；缺测和越界回退地类默认值，越界另计。
std::vector<float> readPixelEbSoilMoisture(const PixelEbScene& scene, PixelEbForcing& forcing)
{
    const auto& classes = scene.classes;
    const auto& grid = scene.grid;
    const auto& latitude = scene.latitude;
    const auto& longitude = scene.longitude;
    const ForcingSource& pack = *forcing.source;
    const double overpass = scene.config.overpass;
    const int startRow = scene.startRow, endRow = scene.endRow;
    const int startColumn = scene.startColumn, endColumn = scene.endColumn;
    long long moistureFallback = 0, outOfRange = 0;
    forcing.moistureOutOfRange = 0;
    std::vector<float> soilMoisture(grid.size(), kNaN);
    if (forcing.soilMoistureMissing) {
        // 数据包没有 swvl1（见 loadPixelEbForcing）：全部有效像元取地类缺省含水量。
        for (int row = startRow; row < endRow; ++row)
            for (int column = startColumn; column < endColumn; ++column) {
                const size_t pixel = static_cast<size_t>(row) * grid.width + column;
                if (!image::validPixelLocation(latitude[pixel], longitude[pixel])) continue;
                soilMoisture[pixel] = classes.defaultSoilMoisture;
                ++moistureFallback;
            }
        log("土壤水分：气象强迫没有 swvl1，" + std::to_string(moistureFallback) + " 个像元使用地类缺省含水量");
        forcing.moistureFallback = moistureFallback;
        (void)overpass;
        return soilMoisture;
    }
    ParallelError errorsMoisture;
    #pragma omp parallel for schedule(dynamic, 16) reduction(+:moistureFallback,outOfRange)
    for (int row = startRow; row < endRow; ++row) {
        if (errorsMoisture.failed()) continue;
        try {
            for (int column = startColumn; column < endColumn; ++column) {
                const size_t pixel = static_cast<size_t>(row) * grid.width + column;
                if (!image::validPixelLocation(latitude[pixel], longitude[pixel])) continue;
                const PixelForcing pixelForcing(pack, latitude[pixel], longitude[pixel], 0.0);
                const double value = pixelForcing.state("swvl1", overpass);
                if (validSoilMoistureFraction(value)) soilMoisture[pixel] = static_cast<float>(value);
                else {
                    if (std::isfinite(value)) ++outOfRange;
                    soilMoisture[pixel] = classes.defaultSoilMoisture;
                    ++moistureFallback;
                }
            }
        } catch (...) { errorsMoisture.capture(); }
    }
    errorsMoisture.rethrow("土壤水分读取");
    log("土壤水分取气象强迫 swvl1（过境时刻，m³/m³）" + (moistureFallback ? "，" + std::to_string(moistureFallback) + " 个像元缺测或越界，使用地类默认值" : std::string()));
    forcing.moistureOutOfRange = outOfRange;
    forcing.moistureFallback = moistureFallback;
    return soilMoisture;
}

namespace {

// 把节点时刻、失败数、总数、未收敛比例和判定阈值编码为统一 JSON 记录。
CPLJSONObject pixelEbConvergenceJson(size_t nodeIndex, const PixelEbNodeConvergence& node, double maxUnconvergedFraction)
{
    CPLJSONObject report;
    report.Add("nodeIndex", static_cast<GInt64>(nodeIndex));
    report.Add("time", formatUtc(node.time));
    report.Add("failedUnits", static_cast<GInt64>(node.failedUnits));
    report.Add("totalUnits", static_cast<GInt64>(node.totalUnits));
    report.Add("unconvergedFraction", stream_engine::unconvergedFraction(node.failedUnits, node.totalUnits));
    report.Add("convergenceStatus", stream_engine::energyConvergenceStatus(node.status));
    report.Add("maxUnconvergedFraction", maxUnconvergedFraction);
    report.Add("exceedsMaxUnconvergedFraction", node.exceededMaximum);
    return report;
}

// 将节点明细和全场收敛状态一并写入摘要，供正常输出和中止报告共用。
void addPixelEbConvergence(const ImageConfig& config, const PixelEbProducts& products, CPLJSONObject& summary)
{
    CPLJSONArray nodes;
    for (size_t i = 0; i < products.convergenceNodes.size(); ++i)
        nodes.Add(pixelEbConvergenceJson(i, products.convergenceNodes[i], config.maxUnconvergedFraction));
    summary.Add("convergenceNodes", nodes);
    summary.Add("convergenceStatus", stream_engine::energyConvergenceStatus(products.convergenceStatus));
    summary.Add("maxUnconvergedFraction", config.maxUnconvergedFraction);
}

}  // namespace

// 先输出可机读的收敛事件，再为存在求解单元的异常节点写人类可读提示。
void logPixelEbConvergence(size_t nodeIndex, const PixelEbNodeConvergence& node, double maxUnconvergedFraction)
{
    const auto report = pixelEbConvergenceJson(nodeIndex, node, maxUnconvergedFraction);
    std::cout << "STREAM_ENERGY_CONVERGENCE\t" << report.Format(CPLJSONObject::PrettyFormat::Plain) << std::endl;
    if (node.status != stream_engine::EnergyConvergence::Passed && node.totalUnits > 0) {
        log(std::string(node.status == stream_engine::EnergyConvergence::Aborted ? "错误：" : "警告：") +
            "能量平衡节点 " + formatUtc(node.time) + " 有 " + std::to_string(node.failedUnits) + " / " +
            std::to_string(node.totalUnits) + " 个像元未收敛");
    }
}

// 在中止路径单独保存带版本的收敛报告，不依赖完整栅格产品。
void writePixelEbAbortedReport(const ImageConfig& config, const PixelEbProducts& products)
{
    CPLJSONObject report;
    report.Add("kind", "stream-pixeleb-convergence");
    report.Add("schemaVersion", 1);
    addPixelEbConvergence(config, products, report);
    CPLJSONDocument document;
    document.SetRoot(report);
    if (!document.Save(utf8FromPath(config.outputDir / "energy_convergence.json")))
        throw std::runtime_error("无法写出 energy_convergence.json");
}

// 按输出配置写入过境能量产品以及强迫、后端和收敛诊断。
void writePixelEbProducts(const ImageConfig& config, const Grid& grid,
                          const PixelEbForcing& forcing, const PixelEbProducts& ebProducts,
                          const std::array<std::vector<float>, 4>& background,
                          const std::array<std::vector<float>, 4>* posterior,
                          CPLJSONObject& summary, CPLJSONObject& temperatureInfo, CPLJSONArray& products)
{
    const auto& outputDir = config.outputDir;
    const double overpass = config.overpass;
    const ForcingSource& pack = *forcing.source;
    const auto& diagnostics = ebProducts.diagnostics;
    // EB 产品：components.tif（EB 解，可直接作为 RT 的组分温度文件）、eb_forcing.tif、eb_fluxes.tif，
    // 以及 temperature 摘要（起转、收敛、温度限值、冰雪融化、强迫元数据与说明）。
    const std::vector<std::string> componentNames{"Tss sunlit soil temperature (K)", "Tsh shaded soil temperature (K)",
                                                  "Tcs sunlit leaf temperature (K)", "Tch shaded leaf temperature (K)"};
    std::vector<std::vector<float>> componentBands(background.begin(), background.end());
    writeTiff(outputDir / "components.tif", grid, componentBands, componentNames);
    products.Add("components.tif");
    CPLJSONArray componentStats;
    // Statistics describe exactly what components.tif holds (the EB solution); a posterior that replaced it
    // for imaging (LSCT / assimilation) is summarised separately (2026-11-20: the two used to be mixed).
    for (size_t index = 0; index < 4; ++index) componentStats.Add(bandStatistics(componentNames[index], background[index]));
    summary.Add("components", componentStats);
    if (posterior) {
        CPLJSONArray posteriorStats;
        for (size_t index = 0; index < 4; ++index) posteriorStats.Add(bandStatistics(componentNames[index], (*posterior)[index]));
        summary.Add("posteriorComponents", posteriorStats);
    }
    const std::vector<std::string> forcingNames{"air temperature (K)", "vapour pressure (hPa)", "surface pressure (hPa)", "wind speed (m s-1)",
                                                "downward shortwave, horizontal (W m-2)", "downward longwave (W m-2)", "soil moisture (m3 m-3)"};
    writeTiff(outputDir / "eb_forcing.tif", grid, ebProducts.forcing, forcingNames);
    products.Add("eb_forcing.tif");
    std::vector<std::string> fluxNames{
        "net radiation (W m-2)", "sensible heat (W m-2)", "latent heat (W m-2)", "ground heat (W m-2)",
        "iterations", "converged", "Obukhov length (m)", "friction velocity (m s-1)", "stability converged",
        "energy balance residual (W m-2)", "stability residual (m-1)", "stability limited",
        "gustiness residual (W m-2)", "air density (kg m-3)", "aerodynamic roughness length (m)",
        "aerodynamic displacement (m)", "aerodynamic canopy weight", "shortwave partition limited"};
    if (diagnostics.iceInScene) fluxNames.push_back("ice melt heat flux (W m-2)");   // NaN outside snow / ice pixels
    writeTiff(outputDir / "eb_fluxes.tif", grid, ebProducts.fluxes, fluxNames);
    products.Add("eb_fluxes.tif");
    CPLJSONArray fluxStats;
    // 摘要只统计 Rn、H、LE、G、u*、能量残差 六个通量波段（序号见上面 fluxNames）。
    for (const size_t index : {0, 1, 2, 3, 7, 9}) fluxStats.Add(bandStatistics(fluxNames[index], ebProducts.fluxes[index]));
    summary.Add("fluxes", fluxStats);
    if (!ebProducts.ecoFluxes.empty()) {
        const std::vector<std::string> ecoNames{
            "evapotranspiration ET (mm h-1)", "canopy transpiration Ec (mm h-1)",
            "soil evaporation Es (mm h-1)", "GPP (umol CO2 m-2 s-1)",
            "NPP leaf net assimilation (umol CO2 m-2 s-1)"};
        writeTiff(outputDir / "eb_eco_fluxes.tif", grid, ebProducts.ecoFluxes, ecoNames);
        products.Add("eb_eco_fluxes.tif");
        CPLJSONArray ecoStats;
        for (size_t index = 0; index < ecoNames.size(); ++index)
            ecoStats.Add(bandStatistics(ecoNames[index], ebProducts.ecoFluxes[index]));
        summary.Add("ecoFluxes", ecoStats);
    }

    // components.json：登记 components.tif 的来源与波段名，供 RT 模式引用。
    CPLJSONObject componentsInfo;
    componentsInfo.Add("kind", "stream-components");
    componentsInfo.Add("schemaVersion", 1);
    componentsInfo.Add("overpass", formatUtc(overpass));
    componentsInfo.Add("source", "eb");
    componentsInfo.Add("file", "components.tif");
    CPLJSONArray bandList;
    for (const auto& name : componentNames) bandList.Add(name);
    componentsInfo.Add("bands", bandList);
    CPLJSONDocument componentsDocument;
    componentsDocument.SetRoot(componentsInfo);
    if (!componentsDocument.Save(utf8FromPath(outputDir / "components.json"))) throw std::runtime_error("无法写出 components.json");

    // temperature 摘要：数据包信息（era5，保持原样）、强迫元数据与标准化记录（forcing）、
    // 节点序列与起转统计、收敛/限值/冰雪融化/水体等计数及说明（notes）。
    CPLJSONObject era5Info;
    era5Info.Add("product", pack.product());
    era5Info.Add("year", pack.year());
    era5Info.Add("fullYear", pack.fullYear());
    era5Info.Add("hours", formatUtc(pack.firstHour() * 3600.0) + "/" + formatUtc(pack.lastHour() * 3600.0));
    era5Info.Add("pack", utf8FromPath(config.era5Pack));
    era5Info.Add("elevationCorrection", forcing.elevationCorrection);
    era5Info.Add("soilMoisture", config.soilMoistureFromEra5 ? "era5" : "user");
    temperatureInfo.Add("era5", era5Info);
    {
        // temperature.forcing: the metadata that was used and what the standardisation layer did (docs/forcing-metadata.md 9).
        CPLJSONObject forcingInfo;
        CPLJSONDocument forcingSummary;   // 不与外层的 summary（scene_summary.json 根对象）同名，避免遮蔽
        if (forcingSummary.LoadMemory(forcingMetadataSummaryJson(pack.metadata()))) forcingInfo = forcingSummary.GetRoot();
        const ForcingReport& report = pack.report();
        // 按原有顺序将强迫报告中的文本条目转为 JSON 数组。
        const auto list = [](const std::vector<std::string>& values) {
            CPLJSONArray array;
            for (const auto& value : values) array.Add(value);
            return array;
        };
        forcingInfo.Add("standardised", pack.standardised());
        forcingInfo.Add("derived", list(report.derived));
        forcingInfo.Add("ignored", list(report.ignored));
        forcingInfo.Add("infos", list(report.infos));
        forcingInfo.Add("warnings", list(report.warnings));
        CPLJSONObject removed;
        for (const auto& item : report.removed) removed.Add(item.first, static_cast<GInt64>(item.second));
        forcingInfo.Add("valuesRemoved", removed);
        temperatureInfo.Add("forcing", forcingInfo);
    }
    CPLJSONArray nodeList;
    for (const double node : forcing.nodes) nodeList.Add(formatUtc(node));
    temperatureInfo.Add("nodes", nodeList);
    addPixelEbConvergence(config, ebProducts, temperatureInfo);
    // FIX(2026-11-21 B10): spin-up actually integrated before the overpass.
    temperatureInfo.Add("spinupNodesRequested", config.spinupHours);
    temperatureInfo.Add("spinupNodesUsed", forcing.spinupNodesUsed);
    temperatureInfo.Add("spinupHoursUsed", forcing.spinupUsedHours);
    temperatureInfo.Add("marchStart", formatUtc(forcing.marchStart));
    temperatureInfo.Add("ebNodeCount", static_cast<GInt64>(forcing.nodes.size()));
    temperatureInfo.Add("solvedPixels", static_cast<GInt64>(diagnostics.solvedPixels));
    temperatureInfo.Add("convergedPixels", static_cast<GInt64>(diagnostics.convergedPixels));
    temperatureInfo.Add("nonConvergedPixels", static_cast<GInt64>(diagnostics.solvedPixels - diagnostics.convergedPixels));
    temperatureInfo.Add("temperatureLimitedPixels", static_cast<GInt64>(diagnostics.clampedPixels));
    temperatureInfo.Add("iceMelt", config.iceMelt);
    if (diagnostics.iceInScene) {
        temperatureInfo.Add("iceCappedPixels", static_cast<GInt64>(diagnostics.iceCappedPixels));
        temperatureInfo.Add("iceMeltPixels", static_cast<GInt64>(diagnostics.iceMeltPixels));
        temperatureInfo.Add("iceMeltMeanFluxWm2", diagnostics.iceMeltPixels ? diagnostics.iceMeltSum / diagnostics.iceMeltPixels : 0.0);
    }
    if (diagnostics.solvedPixels == 0 && diagnostics.waterPixels == 0)
        temperatureInfo.Add("warning", "No valid energy-balance temperature pixels at the overpass");
    else if (!ebProducts.convergenceNodes.empty() &&
        ebProducts.convergenceNodes.back().status == stream_engine::EnergyConvergence::Warning)
        temperatureInfo.Add("warning", std::to_string(ebProducts.convergenceNodes.back().failedUnits) +
                                           " energy-balance pixels did not converge at the overpass (finite estimates have eb_fluxes band converged = 0)");
    temperatureInfo.Add("componentTemperatureLimitsK", std::to_string(static_cast<int>(kComponentTemperatureMin)) + "-" + std::to_string(static_cast<int>(kComponentTemperatureMax)));
    temperatureInfo.Add("stabilityConvergedPixels", static_cast<GInt64>(diagnostics.stablePixels));
    temperatureInfo.Add("bracketFallbackPixels", static_cast<GInt64>(diagnostics.bracketPixels));  // 过境时刻使用 1/L 括号法回退的像元数
    // 联合求解后备（TiRT 移植 T6）：没有开关，固定为 auto（只对主求解未闭合的像元 / 时次启用）；诊断量保留。
    // "jointSolver": "auto" 已不携带信息，仍恒写，只为不破坏读取 scene_summary.json 该字段的下游（界面、脚本）。
    temperatureInfo.Add("jointSolver", "auto");
    temperatureInfo.Add("jointSolverPixels", static_cast<GInt64>(diagnostics.jointSolverPixels));
    temperatureInfo.Add("jointSolverNodes", static_cast<GInt64>(diagnostics.jointSolverNodes));
    temperatureInfo.Add("stability", "Monin-Obukhov coupled solve: 1/L fixed-point iteration with adaptive relaxation 0.02-0.5 (halved on a sign change of the error, grown by 1.1 otherwise), H-only buoyancy; iteration tolerance 1e-4 + 0.02|target| (m-1), final acceptance 2x iteration tolerance");
    temperatureInfo.Add("energyScheme", "tirt");
    temperatureInfo.Add("soilHeatMethod", config.soilHeatMethod == SoilHeatMethod::Depth ? "depth" :
                                           config.soilHeatMethod == SoilHeatMethod::Surface ? "surface" : "direct");
    temperatureInfo.Add("temperatureMethod", config.robustTemperature ? "robust" : "direct");
    temperatureInfo.Add("waterPixels", static_cast<GInt64>(diagnostics.waterPixels));
    temperatureInfo.Add("failedPixels", static_cast<GInt64>(diagnostics.failedPixels));
    temperatureInfo.Add("noForcingPixels", static_cast<GInt64>(diagnostics.noForcingPixels));
    temperatureInfo.Add("moistureFallbackPixels", static_cast<GInt64>(forcing.moistureFallback));
    CPLJSONArray notes;
    for (const auto& note : forcing.spinupNotes) notes.Add(note);
    for (const auto& note : pack.notes()) notes.Add(note);
    temperatureInfo.Add("notes", notes);
}

}  // namespace stream
