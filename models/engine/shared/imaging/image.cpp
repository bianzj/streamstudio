// ==========================================================================
// 文件：image.cpp
// 功能：STREAM 影像引擎的计算主链路 runImage：一次过境时刻的整景模拟，输出光学方向反射率、
//       热红外亮温与发射率归一化表面温度；组分温度来自 RT（给定）或 EB（气象强迫驱动的能量平衡），
//       可选 LST/LSCT 反演或同化，并写出 GeoTIFF 与 scene_summary.json
// 主要模块/步骤（runImage 内按“步骤 n”标注）：
//   1. 读取配置、地类表，应用 BSM 土壤亮度与土壤发射率覆盖
//   2. 读取地表输入栅格（地类、LAI、观测几何、DEM、经纬度），确定处理区域
//   3. 气象强迫数据源：确定起转起点与节点序列，载入强迫（EB）
//   4. 土壤水分栅格（强迫的 swvl1 或用户输入）
//   5. 光谱准备：PROSPECT 叶片光谱、BSM 土壤光谱（按含水量分档）、光学波段权重
//   6. 组分温度：RT 读入；EB 逐像元起转推进到过境时刻（含同化用的隐式导数求解器 EbSolver）
//   7. 热红外反射天空项的下行长波 L↓
//   8. 成像准备：输出缓冲、土壤 Hapke 方向发射率表
//   9. LST/LSCT 反演（可选，inversion.cpp）
//  10. 同化（可选，assimilation.cpp）
//  11. 逐像元成像：光学 canopyReflectance、热红外 thermalPixel（thermal_view.cpp）
//  12. 写出结果影像与 scene_summary.json
// 数据流：config.json → readImageConfig → 栅格/强迫 → 组分温度 → 成像 → 输出目录下的 GeoTIFF
// 输出：optical_reflectance.tif、tir_brightness_temperature.tif、tir_surface_temperature.tif、
//       solar_geometry.tif；EB 另有 components.tif/.json、eb_forcing.tif、eb_fluxes.tif；
//       反演/同化产品由各自模块写出，在此登记到 summary
// 与其他文件的关系：main.cpp 调用 runImage；config.cpp 解析配置；thermal_view.cpp 为成像、反演、
//       同化共用的热红外观测算子；forcing/、physics/、scene/ 提供强迫、物理核与栅格读写
// 约定：温度 K；栅格行优先（像元序号 = row × width + column）；region 行列从 0 起、终点不包含；
//       角度为度，方位角自北起顺时针；进度行 `STREAM\tprogress\t百分比\t阶段`，日志行以 [STREAM] 开头；
//       并行：OpenMP 按行并行，异常经 ParallelError 汇总后重抛
// ==========================================================================

#include "image.h"
#include "parallel_error.h"
#include "assimilation.h"
#include "config.h"
#include "inversion.h"
#include "thermal_view.h"
#include "pixel_atmosphere.h"
#include "pixel_vulkan.h"
#include "../../pixeleb/pixeleb.h"
#include "../../pixeleb/pixelebio.h"
#include "../../pixelrt/pixelrtio.h"
#include "../io/seproject.h"
#include "../io/utc.h"
#include "physics/brightness.h"
#include "physics/canopy.h"
#include "physics/constants.h"
#include "physics/hapke.h"
#include "physics/microwave.h"
#include "physics/optics.h"
#include "physics/radar.h"
#include "physics/pixel_kernels.h"
#include "../optics/leaf_optics.h"
#include "../physics/physical_flow.h"
#include "physics/radiosity.h"
#include "../../pixeleb/shortwave.h"
#include "physics/soil_emissivity.h"
#include "physics/spa.h"
#include "classes.h"
#include "urban_scene.h"
#include "../io/raster.h"

#include <cpl_json.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace stream {
namespace image {

// 输出约定：进度行 `STREAM\tprogress\t<百分比>\t<阶段>`（服务端解析）；日志行以 [STREAM] 开头。
void progress(double percent, const std::string& stage)
{
    std::cout << "STREAM\tprogress\t" << std::fixed << std::setprecision(1) << percent << '\t' << stage << '\n';
}

// 为成像日志添加 STREAM 前缀并单独输出一行。
void log(const std::string& text) { std::cout << "[STREAM] " << text << '\n'; }

// 按指定小数位数生成定点格式的诊断值。
std::string format(double value, int digits)
{
    std::ostringstream stream;
    stream << std::fixed << std::setprecision(digits) << value;
    return stream.str();
}

// 仅让 OpenMP 线程零报告进度；串行构建始终允许。
bool isMainThread()
{
#ifdef _OPENMP
    return omp_get_thread_num() == 0;
#else
    return true;
#endif
}

}  // namespace image

namespace {

namespace fs = std::filesystem;

using image::format;
using image::isMainThread;
using image::kMoistureSteps;
using image::log;
using image::moistureStep;
using image::progress;

// 作用：读取参考太阳光谱（Esun_.dat / Esky_.dat）；至少 minimumCount 个，保留可选的 2500 nm 样本（索引 2001）供 400–2500 nm 插值。
std::vector<float> readSolarColumn(const fs::path& file, size_t minimumCount, float& at2500)
{
    std::ifstream input(file);
    if (!input) throw std::runtime_error("找不到太阳光谱：" + utf8FromPath(file));
    std::vector<float> values;
    double value;
    while (input >> value) values.push_back(static_cast<float>(value));
    if (values.size() < minimumCount) throw std::runtime_error("太阳光谱行数不足：" + utf8FromPath(file));
    at2500 = values.size() > minimumCount ? values[minimumCount] : values[minimumCount - 1];
    values.resize(minimumCount);
    return values;
}

// 作用：光学波段 → 光谱采样点权重（400–2500 nm，kOpticalSpectralCount = 2101 点）。
// 优先使用外部实测 SRF（band.srf）；否则 FWHM < 1 nm 视为单波长，否则取高斯响应 ±3.5σ × 参考太阳辐照度并归一化。
// 健壮优先：高光谱波段落在水汽强吸收带（参考辐照度全为 0）时回退纯 SRF / 纯高斯权重，不中止整景高光谱计算。
std::vector<std::vector<std::pair<int, double>>> opticalWeights(const std::vector<SpectralBand>& bands, const std::vector<float>& irradiance)
{
    const int nSpec = static_cast<int>(irradiance.size());
    std::vector<std::vector<std::pair<int, double>>> result;
    result.reserve(bands.size());
    for (const auto& band : bands) {
        std::vector<std::pair<int, double>> weights;
        if (band.srf.size() >= 2) {
            auto pts = band.srf;
            std::sort(pts.begin(), pts.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            std::vector<std::pair<int, double>> raw;
            double sum = 0.0, rawSum = 0.0;
            size_t cursor = 0;
            for (int index = 0; index < nSpec; ++index) {
                const double wl = static_cast<double>(kFirstWavelength + index);
                if (wl < pts.front().first || wl > pts.back().first) continue;
                while (cursor + 1 < pts.size() && pts[cursor + 1].first < wl) ++cursor;
                const double x0 = pts[cursor].first, x1 = pts[cursor + 1].first;
                const double y0 = pts[cursor].second, y1 = pts[cursor + 1].second;
                const double resp = x1 > x0 ? y0 + (y1 - y0) * (wl - x0) / (x1 - x0) : y0;
                if (!(resp > 0.0)) continue;
                raw.push_back({index, resp});
                rawSum += resp;
                const double w = resp * std::max(0.0f, irradiance[static_cast<size_t>(index)]);
                if (w > 0.0) { weights.push_back({index, w}); sum += w; }
            }
            if (sum > 0.0) {
                for (auto& item : weights) item.second /= sum;
            } else if (rawSum > 0.0) {
                weights = std::move(raw);
                for (auto& item : weights) item.second /= rawSum;
            }
        }
        if (weights.empty()) {
            if (band.fwhm < 1) {
                const int index = std::clamp(static_cast<int>(std::lround(band.center)) - kFirstWavelength, 0, nSpec - 1);
                weights.push_back({index, 1.0});
            } else {
                const double sigma = band.fwhm / (2 * std::sqrt(2 * std::log(2.0)));
                double sum = 0.0, rawSum = 0.0;
                std::vector<std::pair<int, double>> raw;
                for (int index = 0; index < nSpec; ++index) {
                    const double distance = (kFirstWavelength + index - band.center) / sigma;
                    if (std::abs(distance) > 3.5) continue;
                    const double g = std::exp(-0.5 * distance * distance);
                    raw.push_back({index, g});
                    rawSum += g;
                    const double weight = g * std::max(0.0f, irradiance[static_cast<size_t>(index)]);
                    if (weight > 0.0) { weights.push_back({index, weight}); sum += weight; }
                }
                if (sum > 0.0) {
                    for (auto& item : weights) item.second /= sum;
                } else if (rawSum > 0.0) {
                    weights = std::move(raw);
                    for (auto& item : weights) item.second /= rawSum;
                } else {
                    const int index = std::clamp(static_cast<int>(std::lround(band.center)) - kFirstWavelength, 0, nSpec - 1);
                    weights.push_back({index, 1.0});
                }
            }
        }
        result.push_back(std::move(weights));
    }
    return result;
}

// 按预计算的光谱采样位置和权重累加波段平均值。
double bandAverage(const std::vector<float>& spectrum, const std::vector<std::pair<int, double>>& weights)
{
    double sum = 0;
    for (const auto& [index, weight] : weights) sum += weight * spectrum[index];
    return sum;
}

}  // namespace

// 模块：runImage——一次影像运行的总流程（见文件头的步骤 1–12）。
// 输入：stream-image-config v2 配置文件路径。完成后写出产品，返回常规成功或收敛警告状态。
// 能量平衡超出场景阈值时提前返回中止状态。
// 异常：配置或输入错误抛 std::runtime_error，由 main() 捕获并以非零退出码结束。
// 副作用：向 stdout 写进度行与 [STREAM] 日志。
int runImage(const std::string& inputPath, const stream_engine::RunOptions& options,
             std::optional<TemperatureMode> expectedMode)
{
    // 步骤 1：读取配置与地类参数表，设置线程数，并按配置覆盖 BSM 土壤亮度与土壤干端发射率。
    const auto started = std::chrono::steady_clock::now();
    const ImageConfig config = readImageConfig(inputPath, expectedMode);
    if (expectedMode && config.mode != *expectedMode)
        throw std::invalid_argument(*expectedMode == TemperatureMode::Rt
            ? "pixelrt requires temperature.mode=rt" : "pixeleb requires temperature.mode=eb");
    // 2026-12-06（单一参考原则）：旧配置里已取消的选项（闭合级别、联合求解后备开关）只忽略并登记 warning。
    for (const auto& text : config.retiredOptionWarnings) addRunWarning("配置里的 " + text);
    // 2026-12-09 方法选项：不可用 / 未实现的方法取值（已回退到推荐值）写 warning；旧键名、旧取值按别名读取只写日志。
    for (const auto& text : config.optionWarnings) addRunWarning("方法选项：" + text);
    for (const auto& text : config.optionNotes) log("方法选项：" + text);
    // GPU 成像（2026-12-11 像元引擎完整 GPU 版本）：逐像元物理（均质冠层，平地 / 单坡 / DEM 面元的热红外与光学）在 GPU 上算
    // （shared/shader/stream/pixel_imaging.comp，单源核 pixel_canopy.h，与 CPU 回退同一份源码）；尚未移植的像元路径（垄行 / 树冠、
    // 统计锥、城市）逐像元留在 CPU。--backend gpu / auto 请求它；设备不可用、构建时关闭、反演/同化运行（观测算子须与 CPU 重解一致）
    // 时回退 CPU 并标注原因，运行中途 GPU 失败时当前分块与其后全部改用 CPU，绝不因此失败（健壮优先）。
    // gpu 是显式请求，回退写进 warnings；auto 只写日志。
    std::unique_ptr<PixelVulkan> gpuImaging;
    std::string gpuFallback;  // 非空：运行中途 GPU 失败的原因（写进 summary 的 execution）
    double gpuInitSeconds = 0.0, gpuRenderSeconds = 0.0;  // GPU 设备初始化、成像核（上传 + 计算 + 读回）耗时
    // 设备在逐像元成像前才创建（auto 要先知道场景规模，见步骤 11 前）。
    const bool gpuRequested = options.backend == stream_engine::Backend::Gpu || options.backend == stream_engine::Backend::Auto;
#ifdef _OPENMP
    const int threads = options.threads > 0 ? stream_engine::boundThreadCount(options.threads) : config.threads;
    if (threads > 0) omp_set_num_threads(threads);
    if (options.threads > 0) log("OpenMP thread budget: " + std::to_string(omp_get_max_threads()));
#endif
    if (config.splitWindow) return runSplitWindow(config, formatUtc(config.overpass));
    const bool eb = config.mode == TemperatureMode::Eb;
    // 2026-12-08：地类参数 = 内置 classes.json + 用户地类参数（classTable，写在引擎外，改参数不必改引擎）。
    std::vector<std::string> classTableWarnings, classTableApplied;
    ClassTable classes = loadClassTable(config.dataDir / "classes.json",
                                        ClassTableOverlay{config.classTableFile, config.classTableEntries},
                                        classTableWarnings, classTableApplied);
    for (const auto& text : classTableWarnings) addRunWarning(text);
    // 2026-12-26：地类表的 ground.spectrum 写相对路径时，先在引擎数据目录（stream-defined）里找，如 spectra/sand_desert_dark.txt。
    for (auto& entry : classes.classes) {
        if (entry.groundSpectrumFile.empty() || entry.groundSpectrumFile.is_absolute()) continue;
        const auto candidate = config.dataDir / entry.groundSpectrumFile;
        std::error_code ignored;
        if (std::filesystem::is_regular_file(candidate, ignored)) entry.groundSpectrumFile = candidate;
    }
    // 2026-12-08：scene_summary.json 的 vegetationParameters：用户地类参数与逐像元植被参数的使用情况。
    CPLJSONObject vegetationSummary;
    {
        CPLJSONObject classTableInfo;
        classTableInfo.Add("file", config.classTableFile.empty() ? std::string() : utf8FromPath(config.classTableFile));
        classTableInfo.Add("inlineEntries", !config.classTableEntries.empty());
        CPLJSONArray appliedList;
        for (const auto& item : classTableApplied) appliedList.Add(item);
        classTableInfo.Add("applied", appliedList);
        classTableInfo.Add("skipped", static_cast<int>(classTableWarnings.size()));
        vegetationSummary.Add("classTable", classTableInfo);
    }
    if (!classTableApplied.empty()) {
        std::string list;
        for (const auto& item : classTableApplied) list += (list.empty() ? "" : "；") + item;
        log("用户地类参数已应用 " + std::to_string(classTableApplied.size()) + " 项：" + list);
    }
    if (config.soilBrightness > 0.0) {
        classes.soilOptics.brightness = static_cast<float>(config.soilBrightness);
        log("BSM 土壤亮度按本场景设置：" + format(config.soilBrightness, 3));
    }
    // One soil emissivity for the EB balance and the imaging / retrieval (2026-11-20): an explicit
    // energy.soilEmissivity replaces the class value of every soil-ground class; otherwise both use classes.json.
    if (config.soilEmissivitySet) {
        for (auto& entry : classes.classes)
            if (entry.surface != SurfaceKind::Missing && entry.surface != SurfaceKind::Fill && entry.groundKind == GroundKind::Soil)
                entry.ground.emissivity = static_cast<float>(config.soilEmissivity);
        log("土壤（干端）发射率按配置 " + format(config.soilEmissivity, 3) + "，能量平衡与成像共用");
    }
    // 2026-12-08 参数统一：叶片宽带热红外发射率只有一个值 = 地类 1 − reflTir − transTir（内置 0.975），能量平衡与
    // 成像 / 反演 / 同化共用（此前 EB 用配置缺省 0.985、成像用地类值）。写了 energy.leafEmissivity 时同样替换所有
    // 植被地类的叶片发射率（改 reflTir，transTir 不变），两边仍然共用。
    if (config.leafEmissivitySet) {
        for (auto& entry : classes.classes)
            if (entry.surface != SurfaceKind::Missing && entry.surface != SurfaceKind::Fill)
                entry.leaf.reflTir = static_cast<float>(std::clamp(1.0 - config.leafEmissivity - entry.leaf.transTir, 0.0, 1.0));
        log("叶片宽带发射率按配置 " + format(config.leafEmissivity, 3) + "，能量平衡与成像共用");
    }
    const double overpass = config.overpass;
    log("过境时刻 " + formatUtc(overpass) + "，温度来源：" + (eb ? "EB（气象强迫驱动能量平衡）" : "RT（给定组分温度）"));

    // 步骤 2：读取地表输入栅格（地类、LAI、观测天顶角/方位角、DEM、经纬度），以地类栅格定义网格；
    //         经度统一到 [-180, 180)；确定处理区域并统计 LAI 无效的植被像元。
    //         后续步骤：3 气象强迫、4 土壤水分、5 光谱、6 组分温度、7 反射天空、8 成像准备、
    //         9 反演、10 同化、11 逐像元成像、12 写出结果。
    progress(1, "读取地表输入");
    Grid grid;
    auto typeDataset = openRaster(config.type.file, "地表类型");
    grid.width = typeDataset->GetRasterXSize();
    grid.height = typeDataset->GetRasterYSize();
    // DEFERRED[低] 内存: 上限 4e8 像元太宽：EB 模式会为整幅网格分配 7+18+4+光学/热红外/太阳几何等约 40 个 float 数组（4e8 像元时约 64 GB），即使 region 只是一小块也按全图分配；建议：按 region 尺寸分配输出缓冲（写出时再贴回全图），或者按可用内存估算后再给出明确报错
    if (grid.width < 1 || grid.height < 1 || grid.size() > 400000000ull) throw std::runtime_error("地表类型网格尺寸无效或过大");
    grid.hasTransform = typeDataset->GetGeoTransform(grid.transform) == CE_None;
    if (const char* wkt = typeDataset->GetProjectionRef()) grid.projection = wkt;
    const auto type = readBand(*typeDataset, config.type.band > 0 ? config.type.band : 1, grid, "地表类型");
    typeDataset.reset();
    log("网格 " + std::to_string(grid.width) + " × " + std::to_string(grid.height) + (grid.projection.empty() ? "，无坐标系" : "，已读取坐标系"));

    const auto lai = (config.opticalInversionReflectance.empty() || config.retrieveCab) ? fieldRaster(config.lai, grid, "叶面积指数 LAI", 0, true) :
        std::vector<float>(grid.size(), 0);
    const auto vza = fieldRaster(config.vza, grid, "观测天顶角 VZA", 0, true);
    const auto vaa = fieldRaster(config.vaa, grid, "观测方位角 VAA", 0, true);
    const auto dem = fieldRaster(config.dem, grid, "高程 DEM", 0, false);
    // 2026-12-08：逐像元植被参数（没给时为空数组，全部按地类参数；给了的像元里 NaN 也按地类参数）。
    const auto optionalRaster = [&](const Field& field, const char* label) {
        return field.present() ? fieldRaster(field, grid, label, std::nan(""), false) : std::vector<float>{};
    };
    const auto cabRaster = optionalRaster(config.cab, "叶绿素 Cab");
    const auto carRaster = optionalRaster(config.car, "类胡萝卜素 Car");
    const auto anthRaster = optionalRaster(config.anth, "花青素 Anth");
    const auto cwRaster = optionalRaster(config.cw, "等效水厚 Cw");
    const auto cdmRaster = optionalRaster(config.cdm, "干物质 Cdm");
    const auto leafNRaster = optionalRaster(config.leafN, "叶片结构参数 N");
    auto vcmaxRaster = optionalRaster(config.vcmax, "Vcmax25");
    auto heightRaster = optionalRaster(config.canopyHeight, "植被高度");
    // 一次读取，求温、成像、反演、同化共用同一字段和无效值规则。
    const auto soilEmissivityRaster = optionalRaster(config.soilEmissivityField, "土壤发射率");
    const auto* soilDryField = soilEmissivityRaster.empty() ? nullptr : &soilEmissivityRaster;
    if (soilDryField) log("土壤干端发射率使用 surface.soilEmissivity，能量平衡与热红外观测共用（无效像元用全局覆盖后的地类值）");
    // 2026-12-26：逐像元干土短波反照率（surface.soilAlbedo，如 HR-GACD 底图）；分档光谱表在步骤 5 建（ground_albedo.h）。
    const auto soilAlbedoRaster = optionalRaster(config.soilAlbedoField, "土壤反照率");
    GroundAlbedoTables groundAlbedo;
    // 越界值截断（Vcmax25 0–300，高度 0.01–100 m），只统计植被像元。
    long long vcmaxClamped = 0, heightClamped = 0;
    const auto clampRaster = [&](std::vector<float>& raster, float low, float high, long long& count) {
        for (size_t pixel = 0; pixel < raster.size(); ++pixel) {
            float& value = raster[pixel];
            if (!std::isfinite(value) || (value >= low && value <= high)) continue;
            value = std::clamp(value, low, high);
            const auto* entry = classes.find(type[pixel]);
            if (entry && entry->surface == SurfaceKind::Vegetation) ++count;
        }
    };
    clampRaster(vcmaxRaster, 0.0f, 300.0f, vcmaxClamped);
    clampRaster(heightRaster, 0.01f, 100.0f, heightClamped);
    if (vcmaxClamped) addRunWarning(std::to_string(vcmaxClamped) + " 个植被像元的 Vcmax25 超出 0–300，已截断");
    if (heightClamped) addRunWarning(std::to_string(heightClamped) + " 个植被像元的植被高度超出 0.01–100 m，已截断");
    const bool pixelLeafParameters = !cabRaster.empty() || !carRaster.empty() || !anthRaster.empty() ||
        !cwRaster.empty() || !cdmRaster.empty() || !leafNRaster.empty();
    {
        CPLJSONArray given;
        for (const auto& [name, raster] : {std::pair<const char*, const std::vector<float>*>{"cab", &cabRaster},
                                           {"car", &carRaster}, {"anth", &anthRaster}, {"cw", &cwRaster},
                                           {"cdm", &cdmRaster}, {"leafN", &leafNRaster}, {"vcmax", &vcmaxRaster},
                                           {"vegetationHeight", &heightRaster}})
            if (!raster->empty()) given.Add(name);
        vegetationSummary.Add("pixelFields", given);
        vegetationSummary.Add("vcmaxClampedPixels", static_cast<GInt64>(vcmaxClamped));
        vegetationSummary.Add("heightClampedPixels", static_cast<GInt64>(heightClamped));
    }
    // A3-3：EB 同化的背景初值与 EB 重解已使用逐像元 Vcmax / 叶片参数 / 冠层高度；只有 RT 同化或反演的观测算子仍按地类。
    if ((pixelLeafParameters || !vcmaxRaster.empty() || !heightRaster.empty()) &&
        (config.inversion.enabled() || (config.assimilation.enabled() && !eb)))
        addRunWarning("逐像元植被参数只用于正向成像与能量平衡（含 EB 同化背景与重解）；反演及 RT 同化的观测算子仍按地类参数");
    std::vector<float> latitude, longitude;
    if (config.latitude.present() || config.longitude.present()) {
        latitude = fieldRaster(config.latitude, grid, "纬度", 0, true);
        longitude = fieldRaster(config.longitude, grid, "经度", 0, true);
        log("经纬度来自输入栅格或常数");
    } else {
        geographicFromGrid(grid, latitude, longitude);
        log("经纬度由地表类型文件的地理参考换算（WGS84）");
    }
    // Accept 0–360 longitudes: fold everything into [-180, 180) so such pixels are not silently dropped.
    long long longitudeWrapped = 0;
    for (auto& lon : longitude)
        if (std::isfinite(lon) && (lon >= 180.0f || lon < -180.0f) && lon <= 360.0f && lon >= -360.0f) {
            lon = static_cast<float>(std::fmod(static_cast<double>(lon) + 540.0, 360.0) - 180.0);
            ++longitudeWrapped;
        }
    if (longitudeWrapped) log("经度已从 0–360 制换算到 ±180，共 " + std::to_string(longitudeWrapped) + " 个像元");

    // 处理区域：行列从 0 起、终点不包含；未配置 region 时为整景。区域外的像元保持空值。
    int startRow = 0, endRow = grid.height, startColumn = 0, endColumn = grid.width;
    if (config.region) {
        startRow = config.startRow; endRow = config.endRow; startColumn = config.startColumn; endColumn = config.endColumn;
        if (startRow < 0 || startColumn < 0 || endRow > grid.height || endColumn > grid.width || startRow >= endRow || startColumn >= endColumn)
            throw std::runtime_error("行列范围无效或超出网格（从 0 开始，终点不包含）");
    }

    // FIX(2026-11-24 M1): LAI outside [0, kMaxLai] (incl. packed fill codes after scaling) and nodata are invalid for
    // vegetation pixels of the simulated region; count and warn so they are not mistaken for real canopies.
    long long laiOutOfRange = 0, laiNoData = 0;
    for (int row = startRow; row < endRow; ++row)
        for (int column = startColumn; column < endColumn; ++column) {
            const size_t p = static_cast<size_t>(row) * grid.width + column;
            const auto* entry = classes.find(type[p]);
            if (!entry || entry->surface != SurfaceKind::Vegetation) continue;
            if (!std::isfinite(lai[p])) ++laiNoData;
            else if (!validLai(lai[p])) ++laiOutOfRange;
        }
    if (laiOutOfRange) log("警告：" + std::to_string(laiOutOfRange) + " 个植被像元的 LAI 超出有效范围 [0, 20]（常见于未声明 nodata 的整型填充码经 scale 后变成 24.9–25.4），按无效输入处理");
    if (laiNoData) log("提示：" + std::to_string(laiNoData) + " 个植被像元的 LAI 为 nodata，按无效输入处理");

    // 步骤 3：气象强迫数据源，仅 EB 使用。
    const PixelEbScene ebScene{config, classes, grid, type, latitude, longitude, startRow, endRow, startColumn, endColumn};
    PixelEbForcing ebForcing;
    if (eb) ebForcing = loadPixelEbForcing(ebScene);

    // 步骤 4：只接收 m³/m³。先处理越界值，再应用模型域限幅；用户栅格 NoData 仍由各产品按原规则处理。
    // ---------------- soil moisture ----------------
    std::vector<float> soilMoisture;
    const bool fromForcing = eb && config.soilMoistureFromEra5;
    if (fromForcing) {
        soilMoisture = readPixelEbSoilMoisture(ebScene, ebForcing);
    } else {
        soilMoisture = fieldRaster(config.soilMoisture, grid, "土壤水分 SM", classes.defaultSoilMoisture, false);
    }
    CPLJSONObject moistureInfo;
    {
        long long clipped = 0, outOfRange = ebForcing.moistureOutOfRange;
        for (int row = startRow; row < endRow; ++row)
            for (int column = startColumn; column < endColumn; ++column) {
                auto& value = soilMoisture[static_cast<size_t>(row) * grid.width + column];
                if (!std::isfinite(value)) continue;
                if (!validSoilMoistureFraction(value)) {
                    value = classes.defaultSoilMoisture;
                    ++outOfRange;
                }
                const float limited = std::clamp(value, static_cast<float>(kSoilMoistureMin), static_cast<float>(kSoilMoistureMax));
                if (limited != value) ++clipped;
                value = limited;
            }
        if (outOfRange)
            addRunWarning(std::to_string(outOfRange) + " 个像元的 " + (fromForcing ? "swvl1" : "surface.soilMoisture") +
                          " 超出 [0,1] m³/m³，已回退到地类缺省值 " + format(classes.defaultSoilMoisture, 4) +
                          "；请检查输入单位或栅格缩放，模型不按量级推断百分数");
        if (clipped)
            log("提示：" + std::to_string(clipped) + " 个像元的土壤含水量超出模型适用域 " + format(kSoilMoistureMin, 2) + "–" +
                format(kSoilMoistureMax, 2) + " m³/m³，已截断");
        // 记录进入求解前的取值来源和处理，先于暖湿地订正与可选同化更新。
        moistureInfo.Add("unit", "m3/m3");
        moistureInfo.Add("source", fromForcing ? (ebForcing.soilMoistureMissing ? "classDefault" : "swvl1") :
                         config.soilMoisture.fromFile() ? "raster" : config.soilMoisture.present() ? "constant" : "classDefault");
        if (!fromForcing && !config.soilMoisture.fromFile() && config.soilMoisture.present())
            moistureInfo.Add("constant", config.soilMoisture.value);
        moistureInfo.Add("classDefault", static_cast<double>(classes.defaultSoilMoisture));
        moistureInfo.Add("outOfRangeFallbackPixels", static_cast<GInt64>(outOfRange));
        moistureInfo.Add("modelMin", kSoilMoistureMin);
        moistureInfo.Add("modelMax", kSoilMoistureMax);
        moistureInfo.Add("modelClippedPixels", static_cast<GInt64>(clipped));
    }

    // 步骤 5：光谱准备。统计用到的地类 → 参考太阳光谱与光学波段权重 → PROSPECT 叶片光谱（按地类并行）
    //         → BSM 土壤光谱（按含水量分档并行，只算用到的档；同化时全部分档，因需相邻档求导）。
    //         光学成像用波段平均的反射率；EB 用按太阳光谱分组（solarBins）的光谱。
    // ---------------- spectra ----------------
    std::vector<char> typeUsed(256, 0);
    size_t wetlandPixels = 0;
    for (int row = startRow; row < endRow; ++row)
        for (int column = startColumn; column < endColumn; ++column) {
            const size_t p = static_cast<size_t>(row) * grid.width + column;
            const auto* entry = classes.find(type[p]);
            if (!entry) continue;
            typeUsed[static_cast<size_t>(std::lround(type[p]))] = 1;
            // 先订正 EB 背景，确保 BSM、发射率和热参数共用同一含水量；同化仍可独立调整控制量。
            if (!eb || entry->warmWetlandBoundaryResistance <= 0 || entry->surface != SurfaceKind::Vegetation ||
                entry->groundKind != GroundKind::Soil || !image::validPixelLocation(latitude[p], longitude[p])) continue;
            const double ta = pixelEbAirTemperature(ebScene, ebForcing, p, dem[p], overpass);
            // 强迫以 float 存储，273.15f 略小于双精度 273.15，整点零度也要包含在内。
            if (!std::isfinite(ta) || ta < static_cast<float>(kKelvin)) continue;
            if (ebForcing.warmWetland.empty()) ebForcing.warmWetland.resize(type.size());
            ebForcing.warmWetland[p] = 1;
            const float moisture = std::isfinite(soilMoisture[p]) ? soilMoisture[p] : classes.defaultSoilMoisture;
            soilMoisture[p] = std::max(moisture, static_cast<float>(std::min<double>(entry->ground.saturatedMoisture, kSoilMoistureMax)));
            ++wetlandPixels;
        }
    if (wetlandPixels) log("暖湿地：" + std::to_string(wetlandPixels) + " 个像元采用饱和含水量下限和湿地土壤边界层阻抗");
    // 2026-12-06（TiRT 移植 T1）：冠层结构。地类表给出各地类的结构（均质 / 垄行 / 离散树冠），运行配置可按地类覆盖。
    // 平地场景的光学与热红外成像按垄行、树冠计算（physics/structured_canopy，与 TiRT standard 闭合逐项对照）；
    // T2 起能量平衡、T3 起地形场景（坡面局地坐标）也按结构计算；反演与同化仍按均质冠层，并在日志与
    // scene_summary.json 里写明（健壮优先：降级并标注，不中止）。
    std::array<CanopyStructure, 256> canopyStructures{};
    std::array<std::string, 256> structureSources{};
    for (int code = 0; code < 256; ++code)
        if (classes.classes[code].structure.structured()) {
            canopyStructures[code] = classes.classes[code].structure;
            structureSources[code] = "classes.json";
        }
    for (const auto& entry : config.canopyStructures)
        for (const int code : entry.classes) {
            canopyStructures[code] = entry.structure;
            structureSources[code] = entry.source;
        }
    // 闭合级别只有 standard（2026-12-06 精简，upgrade 已去掉）。地类表里还写着 "closure" 键的地类：忽略并写一条 warning。
    {
        std::string codes;
        for (int code = 0; code < 256; ++code)
            if (typeUsed[code] && classes.classes[code].retiredClosureKey) codes += (codes.empty() ? "" : "、") + std::to_string(code);
        if (!codes.empty())
            addRunWarning("地类表（classes.json）里地类 " + codes + " 的冠层结构条目写了 closure：闭合级别已取消（只有 standard），该键已忽略");
    }
    // 2026-12-08（参数外置审计）：canopy.leafProjection 以前读入后无人使用、也不提示。TiRT 标准闭合（节点容量 4τ = 2G·LAI）
    // 按球面叶倾角 G = 0.5 推导，各辐射内核统一用 kDefaultLeafProjection；地类表写了其他值时如实警告，仍按 0.5 计算。
    {
        std::string codes;
        for (int code = 0; code < 256; ++code)
            if (typeUsed[code] && classes.classes[code].surface != SurfaceKind::Fill &&
                std::abs(classes.classes[code].canopy.leafProjection - kDefaultLeafProjection) > 1e-6f)
                codes += (codes.empty() ? "" : "、") + std::to_string(code) + "（" + format(classes.classes[code].canopy.leafProjection, 3) + "）";
        if (!codes.empty())
            addRunWarning("地类 " + codes + " 的 canopy.leafProjection 不是 0.5：辐射闭合按球面叶倾角 G = 0.5 推导，该值未使用，仍按 0.5 计算");
    }
    std::vector<int> structuredClasses;                                   // imaged with rows / crowns in this run
    std::vector<std::pair<int, std::string>> homogeneousFallbackClasses;  // structure given but not used, with the reason
    std::vector<std::pair<int, std::string>> ignoredStructureClasses;
    for (int code = 0; code < 256; ++code) {
        if (!typeUsed[code]) continue;
        const auto& entry = classes.classes[code];
        if (!canopyStructures[code].structured()) {
            if (!entry.ignoredStructure.empty()) {
                ignoredStructureClasses.push_back({code, entry.ignoredStructure});
                addRunWarning("地类 " + std::to_string(code) + "（" + entry.name + "）的冠层结构参数不可用，按均质冠层处理：" +
                              (entry.structureProblem.empty() ? entry.ignoredStructure : entry.structureProblem));
            }
            continue;
        }
        std::string reason;
        if (entry.surface != SurfaceKind::Vegetation) reason = "不是植被地类";
        // 2026-12-06（T3）：地形场景（单一坡、DEM 面元；T3b 起统计锥群）上的垄行与树冠已实现，不再降级。
        if (!reason.empty()) {
            homogeneousFallbackClasses.push_back({code, reason});
            addRunWarning("地类 " + std::to_string(code) + "（" + entry.name + "）给出了冠层结构，但" + reason + "，按均质冠层处理");
            canopyStructures[code] = CanopyStructure{};
            continue;
        }
        structuredClasses.push_back(code);
    }
    for (const auto& problem : config.structureProblems) addRunWarning("运行配置的冠层结构不可用，按均质冠层处理：" + problem);
    if (!config.ignoredStructureKeys.empty()) {
        std::string keys;
        for (const auto& key : config.ignoredStructureKeys) keys += (keys.empty() ? "" : "、") + key;
        log("警告：配置中的冠层结构参数 " + keys + " 未使用");
    }
    // 垄行的半球间隙随 LAI 的查找表（每个垄行地类建一次；逐像元精确计算约 0.7 ms，查表后约 10 µs）。
    std::map<int, RowHemisphere> rowTables;
    for (const int code : structuredClasses) {
        const auto& structure = canopyStructures[code];
        if (structure.kind == CanopyKind::Row) {
            rowTables[code].build(structure);
            log("地类 " + std::to_string(code) + "（" + classes.classes[code].name + "）按垄行成像：行宽 " + format(structure.rowWidth, 2) +
                " m，行间 " + format(structure.rowBlank, 2) + " m，行高 " + format(structure.rowHeight, 2) + " m，走向 " +
                format(structure.rowAzimuth, 1) + "°");
        } else {
            log("地类 " + std::to_string(code) + "（" + classes.classes[code].name + "）按离散树冠成像：密度 " + format(structure.crownDensity, 4) +
                " 株 m⁻²，水平半径 " + format(structure.crownHorizontal, 2) + " m，垂直半轴 " + format(structure.crownVertical, 2) +
                " m，冠底高 " + format(structure.crownBase, 2) + " m");
        }
    }
    if (!structuredClasses.empty()) {
        if (eb) log("垄行/树冠地类的能量平衡按 row3 / crown2 节点求短波吸收与长波交换（TiRT 移植 T2），成像、反演与同化按垄行/树冠几何");
    }
    // 2026-12-06（TiRT 移植 T4）：城市地类（建筑、街道、墙面、屋顶）。地类表的 "urban" 与运行配置 surface.urban（覆盖前者）
    // 启用后，该地类的光学与热红外按 physics/urban（TiRT standard 闭合）成像；城市 8 组分温度写进 urban_components.tif，
    // components.tif 保持 4 组分（映射规则见 urban_scene.h）。不可用的参数降级为原模型并标注（健壮优先）。
    std::array<const UrbanSpec*, 256> urbanSpecs{};
    std::array<std::string, 256> urbanSources{};
    std::array<int, 256> urbanOverride{};
    urbanOverride.fill(-1);
    for (int code = 0; code < 256; ++code)
        if (classes.classes[code].urban.enabled) {
            urbanSpecs[code] = &classes.classes[code].urban;
            urbanSources[code] = "classes.json";
        }
    for (size_t index = 0; index < config.urbanSpecs.size(); ++index)
        for (const int code : config.urbanSpecs[index].classes) {
            urbanSpecs[code] = &config.urbanSpecs[index].spec;
            urbanSources[code] = config.urbanSpecs[index].source;
            urbanOverride[code] = static_cast<int>(index);
        }
    std::vector<int> urbanClasses;
    for (int code = 0; code < 256; ++code) {
        if (!typeUsed[code]) continue;
        const auto& entry = classes.classes[code];
        if (!urbanSpecs[code]) {
            if (!entry.urbanProblem.empty())
                addRunWarning("地类 " + std::to_string(code) + "（" + entry.name + "）的城市参数不可用，按原模型处理：" + entry.urbanProblem);
            continue;
        }
        if (entry.surface != SurfaceKind::Vegetation) {
            addRunWarning("地类 " + std::to_string(code) + "（" + entry.name + "）给出了城市参数，但不是陆面地类，按原模型处理");
            urbanSpecs[code] = nullptr;
            continue;
        }
        urbanClasses.push_back(code);
        const auto& b = urbanSpecs[code]->building;
        log("地类 " + std::to_string(code) + "（" + entry.name + "）按城市模型成像：建筑 " + format(b.length, 1) + " × " + format(b.width, 1) +
            " × " + format(b.height, 1) + " m，密度 " + format(b.density, 5) + " 栋 m⁻²，朝向 " + format(b.azimuth, 1) + "°（" + urbanSources[code] + "）");
    }
    for (const auto& problem : config.urbanProblems) addRunWarning("运行配置的城市参数不可用，按原模型处理：" + problem);
    // 逐像元建筑参数栅格（运行配置），每个 surface.urban 条目一组。
    std::vector<std::array<std::vector<float>, 5>> urbanRasters(config.urbanSpecs.size());
    for (size_t index = 0; index < config.urbanSpecs.size(); ++index) {
        const auto& item = config.urbanSpecs[index];
        const Field* fields[] = {&item.length, &item.width, &item.height, &item.density, &item.azimuth};
        const char* labels[] = {"建筑长度", "建筑宽度", "建筑高度", "建筑密度", "建筑朝向"};
        for (int k = 0; k < 5; ++k)
            if (fields[k]->fromFile()) urbanRasters[index][k] = fieldRaster(*fields[k], grid, labels[k], 0, false);
    }
    // 不随像元变的建筑：墙面-街道视角因子每个地类算一次。
    std::map<int, UrbanExchange> urbanExchanges;
    for (const int code : urbanClasses) {
        const int index = urbanOverride[code];
        bool raster = false;
        if (index >= 0) for (const auto& field : urbanRasters[index]) raster = raster || !field.empty();
        if (!raster) urbanExchanges[code] = urbanWallExchange(urbanSpecs[code]->building, 0.0);
    }
    if (!urbanClasses.empty()) {
        if (config.terrainRadiation != TerrainRadiation::None)
            addRunWarning("城市像元不考虑地形（TiRT 的城市模型只有平地），按平地成像");
        if (config.inversion.enabled() || config.assimilation.enabled())
            addRunWarning("反演与同化的观测算子仍按均质冠层（4 组分），城市地类的正向影像与它不一致");
        if (eb) log("城市地类的能量平衡按 8 组分城市能量平衡求解（TiRT 移植 T5：屋顶、墙面、街道、叶片），结果写 urban_components.tif");

    }
    // 2026-12-06（TiRT 移植 T3b）：统计锥复合地形（surface.terrain.mode = "cones"）。全局锥群作用于全部非城市、非水体地类，
    // classes 覆盖按地类给出（enabled = false 按平地）。参数不可用（尺寸非正、锥底覆盖 Σ density·π·radius² ≥ 1）的地类按平地
    // 并写入 warnings（健壮优先）。成像（光学、热红外）用全部锥类；能量平衡按 TiRT terrain_energy 只用第一类锥。
    std::vector<std::unique_ptr<ConeTerrain>> coneTerrainStore;
    std::array<const ConeTerrain*, 256> coneTerrains{};
    std::array<const ConeShape*, 256> coneEnergyShapes{};
    std::array<std::string, 256> coneSources{};
    std::vector<int> coneClasses;
    std::vector<std::pair<int, std::string>> coneFlatClasses;
    long long conePixels = 0;
    // 旧配置兼容（2026-12-06，单一参考原则）：surface.terrain.mode = "hill" / "ridge" 已取消，这里换算成一类统计锥：
    // 锥面坡度相同、锥底覆盖度相同——名义锥底半径 R = kLegacyConeRadius，height = R·tan(坡度)，数密度 = 覆盖度 / (π R²)
    // （锥群模型在坡度与覆盖度固定时与 R 无关）。坡度、覆盖度是常数时直接用；是栅格时取处理区域内有效像元的平均值
    // （覆盖度算术平均，坡度按覆盖度加权），逐像元的差别不再保留。覆盖度截到 kLegacyConeMaxCover（锥群要求 < 1），
    // 坡度截到 kLegacyConeMaxSlope。参数缺失、文件读不了、坡度或覆盖度为 0 时按平地。都写 warning，不中止。
    std::vector<ConeShape> legacyCones;
    struct LegacyTerrain {
        bool used = false, raster = false, slopeClamped = false, coverClamped = false;
        double slope = kNaN, cover = kNaN, slopeUsed = kNaN, coverUsed = kNaN;
        long long validPixels = 0, invalidPixels = 0;
        std::string problem;
    } legacyTerrain;
    if (config.terrainRadiation == TerrainRadiation::Cones && !config.legacyTerrainMode.empty()) {
        const bool ridge = config.legacyTerrainMode == "ridge";
        const std::string head = "surface.terrain.mode = \"" + config.legacyTerrainMode + "\"（" + (ridge ? "山脊" : "山包") +
                                 "复合坡）已取消，复合地形只留统计锥群（cones）";
        try {
            if (!config.legacySlopeField.present() || !config.legacyDensityField.present())
                throw std::runtime_error("缺少坡度 slope 或覆盖度 density");
            legacyTerrain.raster = config.legacySlopeField.fromFile() || config.legacyDensityField.fromFile();
            if (!legacyTerrain.raster) {
                legacyTerrain.slope = config.legacySlopeField.value;
                legacyTerrain.cover = std::clamp(config.legacyDensityField.value, 0.0, 1.0);
                if (!(legacyTerrain.slope >= 0.0 && legacyTerrain.slope <= 90.0)) throw std::runtime_error("坡度须在 0–90 度之间");
            } else {
                const auto slope = fieldRaster(config.legacySlopeField, grid, "旧复合地形的坡度", 0, false);
                const auto cover = fieldRaster(config.legacyDensityField, grid, "旧复合地形的覆盖度", 0, false);
                double sumCover = 0.0, sumSlope = 0.0;
                for (int row = startRow; row < endRow; ++row)
                    for (int column = startColumn; column < endColumn; ++column) {
                        const size_t p = static_cast<size_t>(row) * grid.width + column;
                        if (!std::isfinite(slope[p]) || slope[p] < 0.0f || slope[p] > 90.0f || !std::isfinite(cover[p])) {
                            ++legacyTerrain.invalidPixels;
                            continue;
                        }
                        const double d = std::clamp(static_cast<double>(cover[p]), 0.0, 1.0);
                        ++legacyTerrain.validPixels;
                        sumCover += d;
                        sumSlope += d * slope[p];
                    }
                if (legacyTerrain.validPixels == 0) throw std::runtime_error("处理区域内没有有效的坡度 / 覆盖度像元");
                legacyTerrain.cover = sumCover / static_cast<double>(legacyTerrain.validPixels);
                legacyTerrain.slope = sumCover > 0.0 ? sumSlope / sumCover : 0.0;
            }
        } catch (const std::exception& error) {
            legacyTerrain.problem = error.what();
        }
        if (!legacyTerrain.problem.empty()) {
            addRunWarning(head + "；它的参数不可用（" + legacyTerrain.problem + "），本次按平地处理");
        } else if (!(legacyTerrain.cover > 0.0) || !(legacyTerrain.slope > 0.0)) {
            legacyTerrain.problem = "坡度或覆盖度为 0";
            addRunWarning(head + "；给出的坡度（" + format(legacyTerrain.slope, 2) + "°）或覆盖度（" + format(legacyTerrain.cover, 3) +
                          "）为 0，本次按平地处理");
        } else {
            legacyTerrain.slopeUsed = std::min(legacyTerrain.slope, ImageConfig::kLegacyConeMaxSlope);
            legacyTerrain.coverUsed = std::min(legacyTerrain.cover, ImageConfig::kLegacyConeMaxCover);
            legacyTerrain.slopeClamped = legacyTerrain.slopeUsed < legacyTerrain.slope;
            legacyTerrain.coverClamped = legacyTerrain.coverUsed < legacyTerrain.cover;
            const double radius = ImageConfig::kLegacyConeRadius;
            legacyCones.push_back(ConeShape{radius * std::tan(legacyTerrain.slopeUsed * kPi / 180.0), radius,
                                            legacyTerrain.coverUsed / (kPi * radius * radius)});
            legacyTerrain.used = true;
            std::string text = head + "；本次按" + (ridge ? "同坡度、同覆盖度的锥群近似（山脊没有严格等价的锥群，走向与端面比例不再使用）"
                                                         : "等价锥群（锥面坡度相同、锥底覆盖度相同）") + "计算：坡度 " +
                               format(legacyTerrain.slopeUsed, 2) + "°、覆盖度 " + format(legacyTerrain.coverUsed, 3) + " → 锥高 " +
                               format(legacyCones.front().height, 2) + " m、锥底半径 " + format(radius, 1) + " m（名义值）、密度 " +
                               format(legacyCones.front().density, 6) + " m⁻²";
            if (legacyTerrain.raster)
                text += "；坡度、覆盖度栅格取处理区域内 " + std::to_string(legacyTerrain.validPixels) +
                        " 个有效像元的平均值（坡度按覆盖度加权），逐像元的差别不再保留" +
                        (legacyTerrain.invalidPixels ? "，无效像元 " + std::to_string(legacyTerrain.invalidPixels) + " 个未计入" : "");
            if (legacyTerrain.slopeClamped)
                text += "；原坡度 " + format(legacyTerrain.slope, 2) + "° 超过上限，已截到 " + format(ImageConfig::kLegacyConeMaxSlope, 0) + "°";
            if (legacyTerrain.coverClamped)
                text += "；原覆盖度 " + format(legacyTerrain.cover, 3) + " 超过锥群允许的上限，已截到 " + format(ImageConfig::kLegacyConeMaxCover, 2);
            text += "。锥群模型含锥间遮挡与面元间交换，结果与原" + std::string(ridge ? "山脊" : "山包") + "模型不同；请把工程改为 mode = \"cones\"";
            addRunWarning(text);
        }
    }
    if (config.terrainRadiation == TerrainRadiation::Cones) {
        for (const auto& problem : config.coneProblems) addRunWarning("统计锥复合地形的参数不可用：" + problem);
        std::array<const std::vector<ConeShape>*, 256> assigned{};
        if (config.coneGlobalGiven)
            for (int code = 0; code < 256; ++code) { assigned[code] = &config.coneShapes; coneSources[code] = "surface.terrain"; }
        if (legacyTerrain.used)
            for (int code = 0; code < 256; ++code) {
                assigned[code] = &legacyCones;
                coneSources[code] = "surface.terrain（旧 " + config.legacyTerrainMode + " 换算）";
            }
        for (const auto& entry : config.coneOverrides)
            for (const int code : entry.classes) {
                assigned[code] = entry.enabled ? &entry.shapes : nullptr;
                coneSources[code] = entry.source;
            }
        std::map<const std::vector<ConeShape>*, const ConeTerrain*> built;
        std::string multiShapeCodes;  // one warning (listing the classes)
        for (int code = 0; code < 256; ++code) {
            if (!typeUsed[code]) continue;
            const auto& entry = classes.classes[code];
            if (entry.surface == SurfaceKind::Missing || entry.surface == SurfaceKind::Fill) continue;
            if (!assigned[code]) {
                // 按地类覆盖的条目 enabled = false 或参数不可用（原因已在 coneProblems 里）：列入 flatClasses。
                if (!coneSources[code].empty()) coneFlatClasses.push_back({code, coneSources[code] + "：enabled = false 或参数不可用"});
                continue;
            }
            if (entry.surface == SurfaceKind::Water) {
                coneFlatClasses.push_back({code, "水体"});
                continue;
            }
            if (urbanSpecs[code]) {
                coneFlatClasses.push_back({code, "城市地类按平地（TiRT 城市模型只有平地）"});
                continue;
            }
            auto found = built.find(assigned[code]);
            if (found == built.end()) {
                coneTerrainStore.push_back(std::make_unique<ConeTerrain>(*assigned[code]));
                found = built.emplace(assigned[code], coneTerrainStore.back().get()).first;
            }
            const ConeTerrain* terrain = found->second;
            if (!terrain->valid()) {
                coneFlatClasses.push_back({code, terrain->problem()});
                addRunWarning("地类 " + std::to_string(code) + "（" + entry.name + "）的统计锥参数不可用（" + coneSources[code] + "：" +
                              terrain->problem() + "），按平地处理");
                continue;
            }
            if (terrain->flat()) {
                coneFlatClasses.push_back({code, "锥密度全为 0"});
                continue;
            }
            coneTerrains[code] = terrain;
            coneEnergyShapes[code] = &terrain->shapes().front();
            coneClasses.push_back(code);

            std::string text;
            for (const auto& shape : terrain->shapes())
                text += (text.empty() ? "" : "；") + std::string("锥高 ") + format(shape.height, 1) + " m、锥底半径 " + format(shape.radius, 1) +
                        " m、密度 " + format(shape.density, 6) + " m⁻²";
            log("地类 " + std::to_string(code) + "（" + entry.name + "）按统计锥复合地形成像（" + coneSources[code] + "，锥底覆盖 " +
                format(terrain->occupied(), 3) + "）：" + text);
            if (eb && terrain->shapes().size() > 1)
                multiShapeCodes += (multiShapeCodes.empty() ? "" : "、") + std::to_string(code);
        }

        if (!multiShapeCodes.empty())
            addRunWarning("地类 " + multiShapeCodes + " 给了多类锥：成像用全部锥类，能量平衡按 TiRT terrain_energy 只用每个地类的第一类锥");
        if (coneClasses.empty() && (config.legacyTerrainMode.empty() || legacyTerrain.used))
            addRunWarning("统计锥复合地形没有可用的地类（全部按平地处理）");
        else {
            log("地形辐射：统计锥复合地形（TiRT terrain_type 2：Poisson 锥群 + 平地背景；成像、反演与同化按 terrain_forest / optical_terrain_standard，"
                "能量平衡按 13 个面元群的 terrain_energy），" + std::to_string(coneClasses.size()) + " 个地类");
        }
    }
    // RT 模式的城市 8 组分温度输入（temperature.urban）：8 波段文件或逐个字段；没有时由 4 组分映射。
    std::array<std::vector<float>, kUrbanComponents> urbanTemperatureInput;
    if (!urbanClasses.empty()) {
        if (!config.urbanTemperatureFile.empty()) {
            auto dataset = openRaster(config.urbanTemperatureFile, "城市组分温度");
            const int count = dataset->GetRasterCount();
            for (int k = 0; k < kUrbanComponents && k < count; ++k)
                urbanTemperatureInput[k] = readBand(*dataset, k + 1, grid, "城市组分温度");
            if (count < kUrbanComponents) addRunWarning("城市组分温度文件只有 " + std::to_string(count) + " 个波段（应为 8），其余由 4 组分映射");
        }
        for (int k = 0; k < kUrbanComponents; ++k)
            if (urbanTemperatureInput[k].empty() && config.urbanTemperatures[k].present())
                urbanTemperatureInput[k] = fieldRaster(config.urbanTemperatures[k], grid, "城市组分温度", std::nan(""), false);
        // 城市 8 组分输入温度与常规 4 组分同口径：-90…90 视为 ℃ 自动转 K，超出 150–400 K 置 NaN 并告警（退回 4 组分映射）。
        long long urbanCelsius = 0, urbanRejected = 0, urbanFinite = 0;
        for (auto& band : urbanTemperatureInput) {
            for (auto& value : band) {
                if (!std::isfinite(value)) continue;
                ++urbanFinite;
                if (value >= -90.0f && value <= 90.0f) { value += 273.15f; ++urbanCelsius; }
                if (!(value >= kComponentInputLowK && value <= kComponentInputHighK)) { value = kNaN; ++urbanRejected; }
            }
        }
        if (urbanCelsius)
            addRunWarning("城市组分温度中 " + std::to_string(urbanCelsius) + " / " + std::to_string(urbanFinite) +
                          " 个值在 -90…90 之间，按 ℃ 换算为 K；城市组分温度应以 K 给出");
        if (urbanRejected)
            addRunWarning("城市组分温度中 " + std::to_string(urbanRejected) + " / " + std::to_string(urbanFinite) +
                          " 个值不在 150–400 K 内，已忽略并退回 4 组分映射");
    }
    const bool needSpectra = config.opticalEnabled || eb;
    std::map<int, std::vector<float>> leafReflectance, leafTransmittance, leafRhoBins, leafTauBins, flatGroundBins;
    std::map<int, std::vector<double>> leafBandReflectance, leafBandTransmittance;
    constexpr double cabStep = 2;
    constexpr int cabSamples = 51;
    std::map<int, std::vector<std::array<double, 2>>> leafCabBands;
    // 2026-12-08：逐像元叶片参数 → 叶片光谱“变体”，键从 kLeafVariantBase 起（地类码 0–255 之后）。
    // leafKey[像元] 为该像元叶片光谱的键，-1（或数组为空）表示按地类码。
    constexpr int kLeafVariantBase = 256;
    std::vector<int> leafKey;
    const auto leafSpectrumKey = [&](size_t pixel, int code) {
        return leafKey.empty() || leafKey[pixel] < 0 ? code : leafKey[pixel];
    };
    std::vector<std::vector<double>> soilBandReflectance(kMoistureSteps + 1);
    std::vector<std::vector<float>> soilBins(kMoistureSteps + 1);
    // 2026-12-14（多光谱/高光谱第一要务）：非土壤地类（水体/冰雪/不透水面/自定义 ground.spectrum）的各波段反射率表。
    std::array<std::vector<double>, 256> classGroundBandReflectance;
    // 2026-12-15：城市屋顶 / 墙面内置物理光谱（UrbanRoof / UrbanWall）的光学波段值与 EB 太阳加权宽带反照率
    // （未手填 roofReflectance / wallReflectance 时用；缺省值 0.2 / 0.25 只在光谱不可用时兜底）。
    std::vector<double> urbanRoofBands, urbanWallBands;
    double urbanRoofAlbedo = 0.2, urbanWallAlbedo = 0.25;
    std::vector<std::vector<std::pair<int, double>>> weights;
    SolarBins solarBins;
    if (needSpectra) {
        progress(5, "计算叶片与地表光谱");
        const auto coeff = readOptCoeff(config.dataDir / "optipar_new.csv");
        const auto opticalCoeff = extendOptCoeffToOpticalGrid(coeff);
        float esun2500 = 0.0f, esky2500 = 0.0f;
        const auto esun = readSolarColumn(config.dataDir / "Esun_.dat", kSpectralCount, esun2500);
        const auto esky = readSolarColumn(config.dataDir / "Esky_.dat", kSpectralCount, esky2500);
        std::vector<float> irradiance(static_cast<size_t>(kOpticalSpectralCount), 0.0f);
        for (int index = 0; index < kSpectralCount; ++index) irradiance[static_cast<size_t>(index)] = esun[static_cast<size_t>(index)] + esky[static_cast<size_t>(index)];
        const float irr2400 = irradiance[static_cast<size_t>(kSpectralCount - 1)];
        const float irr2500 = std::max(0.0f, esun2500 + esky2500);
        const int extraSpec = kOpticalSpectralCount - kSpectralCount;
        for (int step = 1; step <= extraSpec; ++step) {
            const float u = static_cast<float>(step) / static_cast<float>(extraSpec);
            irradiance[static_cast<size_t>(kSpectralCount - 1 + step)] = irr2400 + (irr2500 - irr2400) * u;
        }
        if (config.opticalEnabled) weights = opticalWeights(config.opticalBands, irradiance);
        solarBins = makeSolarBins(esun, esky, config.solarBinWidth);

        std::vector<int> leafTypes;
        for (int code = 0; code < 256; ++code)
            if (typeUsed[code] && classes.classes[code].surface == SurfaceKind::Vegetation) leafTypes.push_back(code);
        for (const int code : leafTypes) {
            leafReflectance[code];
            leafTransmittance[code];
            if (config.retrieveCab) leafCabBands.try_emplace(code);
        }
        const auto useLiberty = [&](int code) {
            // IGBP 1 and 3 are evergreen and deciduous needleleaf forest.
            return config.libertyForNeedleleaf && (code == 1 || code == 3);
        };
        // 2026-12-08：逐像元叶片参数（Cab、Cw、Cdm、N；2026-12-14 扩展 Car、Anth；NaN 的分量取地类值）。
        // 按步长量化去重，每个组合算一次 PROSPECT-D；组合超过 kMaxLeafVariants 时步长加倍重来。
        std::vector<LeafOptics> leafVariants;
        if (pixelLeafParameters) {
            constexpr size_t kMaxLeafVariants = 60000;  // 约 60000 次 PROSPECT，单线程几秒
            double steps[6] = {0.5, 2e-4, 1e-4, 0.02, 0.25, 0.1};
            long long clamped = 0, overridden = 0;
            for (int attempt = 0; attempt < 10; ++attempt) {
                // 2026-12-15：键加地类代码——量化光谱以首个像元的地类叶片（含 cs 棕色素等未逐像元给出的参数）为底，
                // 不同地类 6 个量化值相同时原先会错用首个地类的 cs。
                std::map<std::array<long long, 7>, int> index;
                leafKey.assign(grid.size(), -1);
                leafVariants.clear();
                clamped = overridden = 0;
                for (int row = startRow; row < endRow; ++row)
                    for (int column = startColumn; column < endColumn; ++column) {
                        const size_t pixel = static_cast<size_t>(row) * grid.width + column;
                        const auto* entry = classes.find(type[pixel]);
                        if (!entry || entry->surface != SurfaceKind::Vegetation) continue;
                        const int code = static_cast<int>(std::lround(type[pixel]));
                        if (useLiberty(code)) continue;
                        LeafOptics leaf = entry->leaf;
                        bool any = false;
                        const auto take = [&](const std::vector<float>& raster, float& value, float low, float high) {
                            if (raster.empty() || !std::isfinite(raster[pixel])) return;
                            any = true;
                            value = raster[pixel];
                            if (value < low || value > high) { value = std::clamp(value, low, high); ++clamped; }
                        };
                        take(cabRaster, leaf.cab, 0.0f, 150.0f);
                        take(cwRaster, leaf.cw, 1e-5f, 0.1f);
                        take(cdmRaster, leaf.cdm, 1e-5f, 0.1f);
                        take(leafNRaster, leaf.n, 1.0f, 4.0f);
                        take(carRaster, leaf.car, 0.0f, 60.0f);
                        take(anthRaster, leaf.anth, 0.0f, 30.0f);
                        if (!any) continue;
                        ++overridden;
                        const std::array<long long, 7> key{
                            code, std::llround(leaf.cab / steps[0]), std::llround(leaf.cw / steps[1]),
                            std::llround(leaf.cdm / steps[2]), std::llround(leaf.n / steps[3]),
                            std::llround(leaf.car / steps[4]), std::llround(leaf.anth / steps[5])
                        };
                        auto [found, inserted] = index.try_emplace(key, static_cast<int>(leafVariants.size()));
                        if (inserted) {
                            LeafOptics quantized = leaf;
                            // 2026-12-15：量化值同样夹到有效范围（步长放宽后四舍五入可能越过上限，如 N > 4）。
                            quantized.cab = static_cast<float>(std::clamp<double>(key[1] * steps[0], 0.0, 150.0));
                            quantized.cw = static_cast<float>(std::clamp<double>(key[2] * steps[1], 1e-5, 0.1));
                            quantized.cdm = static_cast<float>(std::clamp<double>(key[3] * steps[2], 1e-5, 0.1));
                            quantized.n = static_cast<float>(std::clamp<double>(key[4] * steps[3], 1.0, 4.0));
                            quantized.car = static_cast<float>(std::clamp<double>(key[5] * steps[4], 0.0, 60.0));
                            quantized.anth = static_cast<float>(std::clamp<double>(key[6] * steps[5], 0.0, 30.0));
                            leafVariants.push_back(quantized);
                        }
                        leafKey[pixel] = kLeafVariantBase + found->second;
                    }
                if (leafVariants.size() <= kMaxLeafVariants) break;
                for (double& step : steps) step *= 2.0;
            }
            if (clamped) addRunWarning(std::to_string(clamped) + " 个像元的叶片参数（Cab 0–150、Car 0–60、Anth 0–30、Cw / Cdm 1e-5–0.1、N 1–4）超出范围，已截断");
            if (steps[0] > 0.5)
                addRunWarning("逐像元叶片参数的组合太多，量化步长放宽到 Cab " + format(steps[0], 2) + " μg cm⁻²、Cw " + format(steps[1], 5) +
                              " cm、Cdm " + format(steps[2], 5) + " g cm⁻²、N " + format(steps[3], 3) + "、Car " + format(steps[4], 2) +
                              " μg cm⁻²、Anth " + format(steps[5], 2) + " μg cm⁻²（叶片光谱按量化后的值计算）" +
                              (leafVariants.size() > kMaxLeafVariants ? "；组合数仍超过上限，GPU 可能放不下而改用 CPU" : ""));
            vegetationSummary.Add("leafPixels", static_cast<GInt64>(overridden));
            vegetationSummary.Add("leafSpectra", static_cast<GInt64>(leafVariants.size()));
            vegetationSummary.Add("leafClampedPixels", static_cast<GInt64>(clamped));
            vegetationSummary.Add("cabStep", steps[0]);
            log("逐像元叶片参数：" + std::to_string(overridden) + " 个像元，量化后 " + std::to_string(leafVariants.size()) +
                " 组叶片光谱（Cab 步长 " + format(steps[0], 2) + " μg cm⁻²）");
            if (leafVariants.empty()) leafKey.clear();
        }
        std::vector<int> spectrumKeys = leafTypes;
        for (size_t k = 0; k < leafVariants.size(); ++k) {
            const int key = kLeafVariantBase + static_cast<int>(k);
            spectrumKeys.push_back(key);
            leafReflectance[key];
            leafTransmittance[key];
        }
        const leafoptics::ProspectCoefficients leafCoefficients{
            opticalCoeff.nr, opticalCoeff.kab, opticalCoeff.kw, opticalCoeff.kdm, opticalCoeff.ks,
            &opticalCoeff.kca, &opticalCoeff.kcant
        };
        static_assert(kFirstWavelength == leafoptics::firstWavelength);
        static_assert(kSpectralCount == leafoptics::prospectSampleCount);
        ParallelError errorsLeafSpectra;
        #pragma omp parallel for schedule(dynamic, 1)
        for (int item = 0; item < static_cast<int>(spectrumKeys.size()); ++item) {
            if (errorsLeafSpectra.failed()) continue;
            try {
                const int code = spectrumKeys[item];
                const bool variant = code >= kLeafVariantBase;
                const auto& leaf = variant ? leafVariants[static_cast<size_t>(code - kLeafVariantBase)] : classes.classes[code].leaf;
                auto spectrum = !variant && useLiberty(code) ? leafoptics::needleSpectrum({})
                    : leafoptics::prospect(leafCoefficients, {leaf.cab, leaf.cw, leaf.cdm, leaf.cs, leaf.n, leaf.car, leaf.anth});
                leafReflectance.at(code) = std::move(spectrum.reflectance);
                leafTransmittance.at(code) = std::move(spectrum.transmittance);
                if (config.retrieveCab && !variant) {
                    auto& lut = leafCabBands.at(code);
                    lut.reserve(cabSamples * weights.size());
                    for (int sample = 0; sample < cabSamples; ++sample) {
                        const auto trial = leafoptics::prospect(leafCoefficients,
                            {static_cast<float>(sample * cabStep), leaf.cw, leaf.cdm, leaf.cs, leaf.n, leaf.car, leaf.anth});
                        for (const auto& bandWeights : weights)
                            lut.push_back({std::clamp(bandAverage(trial.reflectance, bandWeights), 0.0, 1.0),
                                           std::clamp(bandAverage(trial.transmittance, bandWeights), 0.0, 1.0)});
                    }
                }
            } catch (...) { errorsLeafSpectra.capture(); }
        }
        errorsLeafSpectra.rethrow("叶片光谱");
        for (const int code : spectrumKeys) {
            if (config.opticalEnabled) {
                auto& reflectance = leafBandReflectance[code];
                auto& transmittance = leafBandTransmittance[code];
                for (const auto& bandWeights : weights) {
                    reflectance.push_back(std::clamp(bandAverage(leafReflectance[code], bandWeights), 0.0, 1.0));
                    transmittance.push_back(std::clamp(bandAverage(leafTransmittance[code], bandWeights), 0.0, 1.0));
                }
            }
            if (eb) {
                leafRhoBins[code] = binSpectrum(solarBins, leafReflectance[code]);
                leafTauBins[code] = binSpectrum(solarBins, leafTransmittance[code]);
            }
        }
        const auto libertyCount = std::count_if(leafTypes.begin(), leafTypes.end(), useLiberty);
        log("叶片光谱：PROSPECT-D " + std::to_string(leafTypes.size() - libertyCount) +
            " 个地类，LIBERTY " + std::to_string(libertyCount) + " 个地类（400–2500 nm）");

        progress(eb ? 7 : 20, "计算 BSM 土壤与非植被地表光谱");
        std::vector<char> moistureUsed(kMoistureSteps + 1, 0);
        for (int row = startRow; row < endRow; ++row)
            for (int column = startColumn; column < endColumn; ++column) {
                const size_t pixel = static_cast<size_t>(row) * grid.width + column;
                const auto* entry = classes.find(type[pixel]);
                if (!entry || entry->groundKind != GroundKind::Soil) continue;
                if (std::isfinite(soilMoisture[pixel])) moistureUsed[moistureStep(soilMoisture[pixel])] = 1;
                else if (eb) moistureUsed[moistureStep(classes.defaultSoilMoisture)] = 1;
            }
        // The analysis can move soil moisture anywhere and needs neighbouring steps for dρ/dθ: build every step.
        if (config.assimilation.enabled()) std::fill(moistureUsed.begin(), moistureUsed.end(), 1);
        ParallelError errorsBsm;
        #pragma omp parallel for schedule(dynamic, 8)
        for (int step = 0; step <= kMoistureSteps; ++step) {
            if (errorsBsm.failed()) continue;
            try {
            if (!moistureUsed[step]) continue;
            std::vector<float> spectrum;
            bsm(opticalCoeff, classes.soilOptics, static_cast<float>(step) / kMoistureSteps, spectrum);
            if (config.opticalEnabled) {
                std::vector<double> reflectance;
                for (const auto& bandWeights : weights) reflectance.push_back(std::clamp(bandAverage(spectrum, bandWeights), 0.0, 1.0));
                soilBandReflectance[step] = std::move(reflectance);
            }
            if (eb) soilBins[step] = binSpectrum(solarBins, spectrum);
            } catch (...) { errorsBsm.capture(); }
        }
        errorsBsm.rethrow("BSM 土壤光谱");

        // 2026-12-14：非土壤地类（水体、冰雪、城市不透水面与自定义 ground.spectrum）的逐波段光学反射率。
        // 2026-12-15：口径统一——每个地类只建一条 400–2500 nm 地面光谱 classGroundSpectrum（自定义 ground.spectrum 优先，
        // 否则内置 SurfaceSpectrumKind，ground.reflectance 按参考值缩放），统一限幅 [0, 1]；光学波段卷积与 EB 太阳分箱
        // （flatGroundBins）都由这一条光谱求出，缩放后 > 1 的部分两边同样截断。原来只在光学开启时建表，EB 按标量平铺。
        std::array<std::vector<float>, 256> classGroundSpectrum;
        {
            for (int code = 0; code < 256; ++code) {
                if (!typeUsed[code]) continue;
                const auto& entry = classes.classes[code];
                if (entry.surface == SurfaceKind::Fill) continue;
                std::vector<float> fullSpectrum;
                if (!entry.groundSpectrumFile.empty()) {
                    try {
                        fullSpectrum = readReflectanceSpectrumFile(entry.groundSpectrumFile);
                    } catch (const std::exception& error) {
                        addRunWarning("地类 " + std::to_string(code) + " 的自定义地面光谱不可用（" + error.what() + "），回退内置光谱");
                    }
                } else if (entry.groundSpectrumPoints.size() >= 2) {
                    try {
                        fullSpectrum = resampleSpectrumToOpticalGrid(entry.groundSpectrumPoints);
                    } catch (const std::exception& error) {
                        addRunWarning("地类 " + std::to_string(code) + " 的自定义地面光谱点不可用（" + error.what() + "），回退内置光谱");
                    }
                }
                if (fullSpectrum.empty() && config.nonVegetationSpectra && entry.groundKind == GroundKind::Flat) {
                    if (entry.groundSurfaceKind == GroundSurfaceKind::Water || entry.surface == SurfaceKind::Water) {
                        fullSpectrum = builtinSurfaceSpectrum(SurfaceSpectrumKind::Water, 1.0f);
                    } else if (entry.groundSurfaceKind == GroundSurfaceKind::Snow) {
                        fullSpectrum = builtinSurfaceSpectrum(SurfaceSpectrumKind::Snow, entry.groundReflectance / 0.75f);
                    } else if (entry.groundSurfaceKind == GroundSurfaceKind::Impervious) {
                        fullSpectrum = builtinSurfaceSpectrum(SurfaceSpectrumKind::Impervious, entry.groundReflectance / 0.15f);
                    }
                }
                if (fullSpectrum.empty()) continue;
                // 2026-12-15：自定义光谱也在 1 nm 网格上限幅一次，光学与 EB 共用限幅后的同一条光谱。
                for (float& value : fullSpectrum) value = std::isfinite(value) ? std::clamp(value, 0.0f, 1.0f) : 0.0f;
                if (config.opticalEnabled) {
                    auto& target = classGroundBandReflectance[code];
                    target.reserve(weights.size());
                    for (const auto& bandWeights : weights)
                        target.push_back(std::clamp(bandAverage(fullSpectrum, bandWeights), 0.0, 1.0));
                }
                classGroundSpectrum[code] = std::move(fullSpectrum);
            }
        }
        // EB 短波的地面分档光谱：有地类地面光谱（平地面或自定义 ground.spectrum 的土壤地类）时由同一条光谱分箱，
        // 否则平地面按常数地面反射率平铺（与光学回退到标量 groundReflectance 相同）。
        // 2026-12-15：原来平地面一律按标量平铺，与光学的水体/冰雪/不透水面光谱不一致。
        for (const int code : leafTypes) {
            if (!classGroundSpectrum[code].empty())
                flatGroundBins[code] = binSpectrum(solarBins, classGroundSpectrum[code]);
            else if (classes.classes[code].groundKind == GroundKind::Flat)
                flatGroundBins[code] = std::vector<float>(solarBins.size(), classes.classes[code].groundReflectance);
        }
        // 2026-12-26：逐像元干土反照率 surface.soilAlbedo → 分档光谱表（ground_albedo.h）。普通土壤由反照率反推 BSM 亮度
        // （干土谱与亮度成正比），连续波谱与随含水量的变化仍由 BSM 给出；有给定波谱的土壤地类整体缩放该波谱。
        // 只建用到的（档, 含水量步）；上面 moistureUsed 全开（同化）时建所有含水量步。
        if (!soilAlbedoRaster.empty()) {
            groundAlbedo.level.assign(grid.size(), -1);
            const bool allSteps = std::all_of(moistureUsed.begin(), moistureUsed.end(), [](char used) { return used != 0; });
            std::vector<std::vector<char>> pairUsed(kGroundAlbedoLevels);
            std::map<int, std::vector<char>> classLevelUsed;
            long long soilPixels = 0, mappedPixels = 0;
            for (int row = startRow; row < endRow; ++row)
                for (int column = startColumn; column < endColumn; ++column) {
                    const size_t pixel = static_cast<size_t>(row) * grid.width + column;
                    const auto* entry = classes.find(type[pixel]);
                    if (!entry || entry->surface != SurfaceKind::Vegetation || entry->groundKind != GroundKind::Soil) continue;
                    ++soilPixels;
                    const int level = groundAlbedoLevel(soilAlbedoRaster[pixel]);
                    if (level < 0) continue;
                    ++mappedPixels;
                    groundAlbedo.level[pixel] = level;
                    const int code = static_cast<int>(std::lround(type[pixel]));
                    if (!classGroundSpectrum[code].empty()) {
                        auto& used = classLevelUsed[code];
                        used.resize(kGroundAlbedoLevels, 0);
                        used[level] = 1;
                        continue;
                    }
                    auto& used = pairUsed[level];
                    if (used.empty()) used.assign(kMoistureSteps + 1, allSteps ? 1 : 0);
                    used[moistureStep(std::isfinite(soilMoisture[pixel]) ? soilMoisture[pixel] : classes.defaultSoilMoisture)] = 1;
                }
            const auto bandValues = [&](const std::vector<float>& spectrum) {
                std::vector<double> values;
                values.reserve(weights.size());
                for (const auto& bandWeights : weights) values.push_back(std::clamp(bandAverage(spectrum, bandWeights), 0.0, 1.0));
                return values;
            };
            // BSM 亮度为 1 时的干土宽带反照率：亮度 = 目标反照率 / 它。
            SoilOptics unitSoil = classes.soilOptics;
            unitSoil.brightness = 1.0f;
            std::vector<float> unitSpectrum;
            bsm(opticalCoeff, unitSoil, 0.0f, unitSpectrum);
            const double unitAlbedo = solarWeightedBroadband(solarBins, binSpectrum(solarBins, unitSpectrum));
            groundAlbedo.soilBins.resize(kGroundAlbedoLevels);
            groundAlbedo.soilBands.resize(kGroundAlbedoLevels);
            std::vector<std::pair<int, int>> jobs;
            if (unitAlbedo > 0.0)
                for (int level = 0; level < kGroundAlbedoLevels; ++level) {
                    if (pairUsed[level].empty()) continue;
                    if (eb) groundAlbedo.soilBins[level].resize(kMoistureSteps + 1);
                    if (config.opticalEnabled) groundAlbedo.soilBands[level].resize(kMoistureSteps + 1);
                    for (int step = 0; step <= kMoistureSteps; ++step)
                        if (pairUsed[level][step]) jobs.push_back({level, step});
                }
            ParallelError errorsAlbedo;
            #pragma omp parallel for schedule(dynamic, 16)
            for (long long j = 0; j < static_cast<long long>(jobs.size()); ++j) {
                if (errorsAlbedo.failed()) continue;
                try {
                    const auto [level, step] = jobs[static_cast<size_t>(j)];
                    SoilOptics optics = classes.soilOptics;
                    optics.brightness = static_cast<float>(groundAlbedoOfLevel(level) / unitAlbedo);
                    std::vector<float> spectrum;
                    bsm(opticalCoeff, optics, static_cast<float>(step) / kMoistureSteps, spectrum);
                    for (float& value : spectrum) value = std::isfinite(value) ? std::clamp(value, 0.0f, 1.0f) : 0.0f;
                    if (eb) groundAlbedo.soilBins[level][step] = binSpectrum(solarBins, spectrum);
                    if (config.opticalEnabled) groundAlbedo.soilBands[level][step] = bandValues(spectrum);
                } catch (...) { errorsAlbedo.capture(); }
            }
            errorsAlbedo.rethrow("逐像元土壤反照率光谱");
            for (const auto& [code, used] : classLevelUsed) {
                const auto& base = classGroundSpectrum[code];
                const double baseAlbedo = solarWeightedBroadband(solarBins, binSpectrum(solarBins, base));
                if (!(baseAlbedo > 0.0)) continue;
                if (eb) groundAlbedo.classBins[code].resize(kGroundAlbedoLevels);
                if (config.opticalEnabled) groundAlbedo.classBands[code].resize(kGroundAlbedoLevels);
                for (int level = 0; level < kGroundAlbedoLevels; ++level) {
                    if (!used[level]) continue;
                    const float factor = static_cast<float>(groundAlbedoOfLevel(level) / baseAlbedo);
                    std::vector<float> spectrum = base;
                    for (float& value : spectrum) value = std::clamp(value * factor, 0.0f, 1.0f);
                    if (eb) groundAlbedo.classBins[code][level] = binSpectrum(solarBins, spectrum);
                    if (config.opticalEnabled) groundAlbedo.classBands[code][level] = bandValues(spectrum);
                }
            }
            log("土壤反照率按逐像元输入 surface.soilAlbedo（只定明暗，波谱形状与水分关系不变）：" + std::to_string(mappedPixels) + " / " +
                std::to_string(soilPixels) + " 个土壤像元有值，其余沿用地类光谱或 BSM 亮度；BSM 单位亮度的干土反照率 " + format(unitAlbedo, 4));
        }
        // 2026-12-15：城市屋顶 / 墙面未手填反射率时用内置物理光谱 UrbanRoof / UrbanWall：光学按波段卷积，
        // EB 用同一光谱分箱后的太阳加权宽带值（solarWeightedBroadband）。
        if (!urbanClasses.empty()) {
            const auto roof = builtinSurfaceSpectrum(SurfaceSpectrumKind::UrbanRoof);
            const auto wall = builtinSurfaceSpectrum(SurfaceSpectrumKind::UrbanWall);
            if (config.opticalEnabled)
                for (const auto& bandWeights : weights) {
                    urbanRoofBands.push_back(std::clamp(bandAverage(roof, bandWeights), 0.0, 1.0));
                    urbanWallBands.push_back(std::clamp(bandAverage(wall, bandWeights), 0.0, 1.0));
                }
            if (solarBins.size()) {
                urbanRoofAlbedo = solarWeightedBroadband(solarBins, binSpectrum(solarBins, roof));
                urbanWallAlbedo = solarWeightedBroadband(solarBins, binSpectrum(solarBins, wall));
            }
        }
    }

    // 步骤 5b（2026-12-16 前移）：地形辐射坡度/坡向场。Single：常数或栅格的单一坡；Facet：由 DEM 的 3×3 Sobel 算子求逐像元坡度与坡向。
    // 前移到光学 LAI/Cab 反演之前，使光学反演、LST/LSCT 反演、同化与正向成像共用同一份 TerrainFields。
    std::vector<float> terrainSlope, terrainAspect;
    if (config.terrainRadiation != TerrainRadiation::None && config.terrainRadiation != TerrainRadiation::Cones) {
        terrainSlope.assign(grid.size(), 0.0f);
        terrainAspect.assign(grid.size(), 0.0f);
        if (config.terrainRadiation == TerrainRadiation::Single) {
            terrainSlope.assign(grid.size(), static_cast<float>(config.terrainSlope));
            terrainAspect.assign(grid.size(), static_cast<float>(config.terrainAspect));
            if (config.terrainSlopeField.fromFile())
                terrainSlope = fieldRaster(config.terrainSlopeField, grid, "单一坡坡度", 0, false);
            if (config.terrainAspectField.fromFile())
                terrainAspect = fieldRaster(config.terrainAspectField, grid, "单一坡坡向", 0, false);
            long long invalid = 0;
            for (size_t p = 0; p < grid.size(); ++p) {
                if (!std::isfinite(terrainSlope[p]) || terrainSlope[p] < 0.0f || terrainSlope[p] > 90.0f ||
                    !std::isfinite(terrainAspect[p])) {
                    terrainSlope[p] = 0.0f;
                    terrainAspect[p] = 0.0f;
                    ++invalid;
                    continue;
                }
                while (terrainAspect[p] < 0.0f) terrainAspect[p] += 360.0f;
                while (terrainAspect[p] >= 360.0f) terrainAspect[p] -= 360.0f;
            }
            log("地形辐射：单一坡（逐像元一个坡度/坡向），常数或栅格" + (invalid ? "，无效像元 " + std::to_string(invalid) : ""));
        } else {
            if (!grid.hasTransform) throw std::runtime_error("面元法需要带地理参考的 DEM 与地表类型栅格");
            const double dx = grid.transform[1];
            const double dy = -grid.transform[5];
            if (!(dx > 0.0) || !(dy > 0.0)) throw std::runtime_error("面元法的 DEM 像元尺寸无效");
            const bool geographicGrid = gridIsGeographic(grid);
            if (geographicGrid) log("地形辐射：DEM 为经纬度坐标，像元尺寸按纬度换算为米");
            long long invalid = 0;
            for (int row = 1; row < grid.height - 1; ++row) {
                for (int column = 1; column < grid.width - 1; ++column) {
                    const size_t p = static_cast<size_t>(row) * grid.width + column;
                    double dxMetres = dx, dyMetres = dy;
                    if (geographicGrid) {
                        const double lat = latitude[p];
                        if (!std::isfinite(lat) || std::abs(lat) >= 89.9) { ++invalid; continue; }
                        dxMetres = dx * 111320.0 * std::cos(lat * kPi / 180.0);
                        dyMetres = dy * 110540.0;
                    }
                    const double z1 = dem[p - grid.width - 1], z2 = dem[p - grid.width], z3 = dem[p - grid.width + 1];
                    const double z4 = dem[p - 1], z6 = dem[p + 1];
                    const double z7 = dem[p + grid.width - 1], z8 = dem[p + grid.width], z9 = dem[p + grid.width + 1];
                    if (!(std::isfinite(z1) && std::isfinite(z2) && std::isfinite(z3) && std::isfinite(z4) &&
                          std::isfinite(z6) && std::isfinite(z7) && std::isfinite(z8) && std::isfinite(z9))) {
                        ++invalid;
                        continue;
                    }
                    const double dzdx = ((z3 + 2 * z6 + z9) - (z1 + 2 * z4 + z7)) / (8.0 * dxMetres);
                    const double dzds = ((z7 + 2 * z8 + z9) - (z1 + 2 * z2 + z3)) / (8.0 * dyMetres);
                    terrainSlope[p] = static_cast<float>(std::atan(std::hypot(dzdx, dzds)) * 180.0 / kPi);
                    double aspect = std::atan2(-dzdx, dzds) * 180.0 / kPi;
                    if (aspect < 0.0) aspect += 360.0;
                    terrainAspect[p] = static_cast<float>(aspect);
                }
            }
            log("地形辐射：面元法，逐像元坡度/坡向（DEM）" + (invalid ? "，无效像元 " + std::to_string(invalid) : ""));
            long long ring = 0;
            for (int row = startRow; row < endRow; ++row)
                for (int column = startColumn; column < endColumn; ++column)
                    if (row == 0 || column == 0 || row == grid.height - 1 || column == grid.width - 1) ++ring;
            if (ring) log("警告：面元法需要 8 邻域，栅格最外一圈的坡度保持 0（按平地处理），处理区域内有 " + std::to_string(ring) +
                          " 个这样的像元；如需地形，请让 DEM 比研究区大一圈");
        }
    }
    TerrainFields terrainFields;
    terrainFields.mode = config.terrainRadiation;
    terrainFields.slope = &terrainSlope;
    terrainFields.aspect = &terrainAspect;

    if (!config.opticalInversionReflectance.empty()) {
        const bool cab = config.retrieveCab;
        const std::string target = cab ? "cab" : "lai";
        const std::string label = cab ? "叶绿素反演" : "叶面积指数反演";
        if (config.atmosphere.enabled)
            addRunWarning(label + "按冠层顶（TOC）地表反射率口径计算，输入反射率须已完成大气校正（atmosphere.enabled 不作用于反演输入）");
        if (!urbanClasses.empty())
            addRunWarning(label + "按植被冠层模型计算，城市地类像元未采用城市几何模型");
        progress(24, label);
        const auto observations = openRaster(config.opticalInversionReflectance, "地表反射率");
        const int bands = static_cast<int>(config.opticalBands.size());
        if (observations->GetRasterCount() != bands)
            throw std::runtime_error("地表反射率栅格波段数须与光学波段表相同");
        std::vector<std::vector<float>> observed;
        for (int b = 1; b <= bands; ++b) observed.push_back(readBand(*observations, b, grid, "地表反射率"));
        const auto mask = config.opticalInversionMask.present() ? fieldRaster(config.opticalInversionMask, grid, "云与无效掩膜", 0, true) : std::vector<float>{};
        std::vector<float> retrieved(grid.size(), kNaN), qa(grid.size(), kNaN),
            residual(grid.size(), kNaN), used(grid.size(), kNaN);
        long long good = 0, invalid = 0, clouds = 0;
        const double opticalDiffuse = config.diffuseFraction >= 0.0 ? config.diffuseFraction : config.diffuseFractionFixed;
        const bool slopeMode = terrainFields.mode == TerrainRadiation::Single || terrainFields.mode == TerrainRadiation::Facet;
        // A3-5（健壮优先）：光学 LAI/Cab 反演改像元级容错（tolerate），单个像元抛异常仅标记 kQaRetrievalFailed 并继续。
        ParallelError errors;
        #pragma omp parallel for schedule(dynamic, 4) reduction(+:good,invalid,clouds)
        for (int row = startRow; row < endRow; ++row) {
            for (int column = startColumn; column < endColumn; ++column) {
                const size_t p = static_cast<size_t>(row) * grid.width + column;
                try {
                    if (!mask.empty() && std::isfinite(mask[p]) && mask[p] != 0) {
                        qa[p] = kQaCloud;
                        ++clouds;
                        continue;
                    }
                    const auto* entry = classes.find(type[p]);
                    if ((!mask.empty() && !std::isfinite(mask[p])) || !entry ||
                        entry->surface != SurfaceKind::Vegetation || !(vza[p] >= 0 && vza[p] < 90) ||
                        !(std::abs(vaa[p]) <= 360) || !std::isfinite(latitude[p]) || !std::isfinite(longitude[p]) ||
                        (entry->groundKind == GroundKind::Soil && !std::isfinite(soilMoisture[p]))) {
                        qa[p] = kQaInputInvalid;
                        ++invalid;
                        continue;
                    }
                    const auto sun = solarPosition(overpass, latitude[p], longitude[p], dem[p]);
                    if (!sun.ok || !(sun.zenith < 90)) {
                        qa[p] = kQaInputInvalid;
                        ++invalid;
                        continue;
                    }
                    const int code = static_cast<int>(std::lround(type[p]));
                    // 2026-12-16：LAI 反演使用逐像元叶片光谱键（含 Cab/Car/Anth/Cw/Cdm/N），与正向成像一致；
                    // Cab 反演自身遍历 Cab，仍取地类 Cab 查找表。
                    const int leafCode = cab ? code : leafSpectrumKey(p, code);
                    const auto& rho = leafBandReflectance.at(leafCode);
                    const auto& tau = leafBandTransmittance.at(leafCode);
                    // 2026-12-15：与光学波段上限 kMaxOpticalBands（512）一致，原固定 64 在高光谱下越界写栈。
                    std::array<int, kMaxOpticalBands> active{};
                    int count = 0;
                    bool hasCabBand = false;
                    for (int b = 0; b < bands; ++b) {
                        if (!(observed[b][p] >= 0 && observed[b][p] <= 1)) continue;
                        active[count++] = b;
                        const double center = config.opticalBands[b].center;
                        hasCabBand |= center >= 500 && center <= 750;
                    }
                    used[p] = static_cast<float>(count);
                    if (count < 2 || (cab && (!hasCabBand || !(lai[p] > 0) || !validLai(lai[p])))) {
                        qa[p] = kQaLowSupport;
                        ++invalid;
                        continue;
                    }
                    // 2026-12-16：光学反演接入与正向一致的地形坡面（single/facet）、垄行/树冠与统计锥算子。
                    const ConeTerrain* cone = coneTerrains[code];
                    const CanopyStructure* structure = canopyStructures[code].structured() ? &canopyStructures[code] : nullptr;
                    const RowHemisphere* rowTable = nullptr;
                    if (structure && structure->kind == CanopyKind::Row) {
                        const auto found = rowTables.find(code);
                        if (found != rowTables.end()) rowTable = &found->second;
                    }
                    const bool homSlopeOptical = !cone && !structure && config.opticalTerrainSlope && slopeMode &&
                        !terrainSlope.empty() && !terrainAspect.empty();
                    ThermalScene opticalScene;
                    if (cone) {
                        opticalScene.sza = sun.zenith;
                        opticalScene.saa = sun.azimuth;
                        opticalScene.vza = vza[p];
                        opticalScene.vaa = vaa[p];
                        opticalScene.hotspot = entry->canopy.hotspot;
                        opticalScene.cones = cone;
                        opticalScene.structure = structure;
                        opticalScene.rowTable = rowTable;
                    } else if (structure && slopeMode) {
                        if (!thermalSceneAt(terrainFields, p, sun.zenith, sun.azimuth, vza[p], vaa[p], opticalScene)) {
                            qa[p] = kQaInputInvalid;
                            ++invalid;
                            continue;
                        }
                        opticalScene.hotspot = entry->canopy.hotspot;
                        opticalScene.structure = structure;
                        opticalScene.rowTable = rowTable;
                    } else if (homSlopeOptical) {
                        const auto checkPre = pxd::px_opticalPrepareSlope(0.0, entry->canopy.hotspot, sun.zenith, sun.azimuth,
                            vza[p], vaa[p], terrainSlope[p], terrainAspect[p], opticalDiffuse, true);
                        if (!checkPre.facing) {
                            qa[p] = kQaInputInvalid;
                            ++invalid;
                            continue;
                        }
                    }
                    const auto* cabLut = cab ? &leafCabBands.at(code) : nullptr;
                    const auto& classGround = classGroundBandReflectance[code];
                    const bool hasClassGround = classGround.size() == static_cast<size_t>(bands);
                    const int soilStep = entry->groundKind == GroundKind::Soil ? moistureStep(soilMoisture[p]) : 0;
                    // 2026-12-26：surface.soilAlbedo 的分档光谱（没给时为空，照旧）。
                    const auto* albedoClass = hasClassGround && entry->groundKind == GroundKind::Soil ? groundAlbedo.classBandValues(p, code) : nullptr;
                    const auto* albedoSoil = !hasClassGround && entry->groundKind == GroundKind::Soil ? groundAlbedo.soilBandTable(p) : nullptr;
                    const auto objective = [&](double candidate) {
                        const double leafArea = cab ? lai[p] : candidate;
                        const double sample = candidate / cabStep;
                        const int lower = std::min(static_cast<int>(sample), cabSamples - 2);
                        const double fraction = sample - lower;
                        const bool useStructured = !cone && structure && leafArea > 0.0;
                        CanopyNodes nodes;
                        ThermalScene sceneLocal = opticalScene;
                        if (useStructured) {
                            nodes = structuredNodes(*structure, leafArea, rowTable);
                            sceneLocal.structureNodes = &nodes;
                        }
                        pxd::PxOpticalPre homPre{};
                        if (!cone && !useStructured) {
                            homPre = homSlopeOptical
                                ? pxd::px_opticalPrepareSlope(leafArea, entry->canopy.hotspot, sun.zenith, sun.azimuth,
                                                              vza[p], vaa[p], terrainSlope[p], terrainAspect[p], opticalDiffuse, true)
                                : pxd::px_opticalPrepare(leafArea, entry->canopy.hotspot, sun.zenith, sun.azimuth,
                                                         std::min<double>(vza[p], 89.9), vaa[p], opticalDiffuse, true);
                            if (!homPre.facing) return std::numeric_limits<double>::quiet_NaN();
                        }
                        double squared = 0;
                        for (int j = 0; j < count; ++j) {
                            const int b = active[j];
                            const double soil = albedoClass ? (*albedoClass)[b]
                                : albedoSoil && !(*albedoSoil)[soilStep].empty() ? (*albedoSoil)[soilStep][b]
                                : hasClassGround ? classGround[b]
                                : entry->groundKind == GroundKind::Flat ? entry->groundReflectance
                                : soilBandReflectance[soilStep][b];
                            double lr = rho[b], lt = tau[b];
                            if (cabLut) {
                                const auto& low = (*cabLut)[lower * bands + b];
                                const auto& high = (*cabLut)[(lower + 1) * bands + b];
                                lr = low[0] + fraction * (high[0] - low[0]);
                                lt = low[1] + fraction * (high[1] - low[1]);
                            }
                            const double ltClamped = std::min(lt, 1.0 - lr);
                            const double prediction = cone
                                ? coneSceneReflectance(sceneLocal, leafArea, lr, ltClamped, soil, opticalDiffuse, true)
                                : useStructured
                                ? (slopeMode
                                    ? structuredTerrainReflectance(sceneLocal, leafArea, lr, ltClamped, soil, opticalDiffuse, true)
                                    : structuredReflectance(*structure, nodes, leafArea, entry->canopy.hotspot, lr, ltClamped,
                                                            soil, std::min<double>(vza[p], 89.9), vaa[p], sun.zenith, sun.azimuth,
                                                            opticalDiffuse, true))
                                : pxd::px_opticalBand(homPre, lr, ltClamped, soil);
                            const double difference = prediction - observed[b][p];
                            squared += difference * difference;
                        }
                        return squared;
                    };

                    const double upper = cab ? (cabSamples - 1) * cabStep : 10;
                    const double step = cab ? 5 : 0.5;
                    double best = 0, bestCost = objective(0);
                    double worstCost = bestCost;
                    for (double candidate = step; candidate <= upper; candidate += step) {
                        const double cost = objective(candidate);
                        if (cost < bestCost) { best = candidate; bestCost = cost; }
                        worstCost = std::max(worstCost, cost);
                    }
                    if (!std::isfinite(bestCost) || worstCost - bestCost <= 1e-12) {
                        qa[p] = kQaLowSupport;
                        ++invalid;
                        continue;
                    }
                    double low = std::max(0., best - step), high = std::min(upper, best + step);
                    for (int iteration = 0; iteration < 24; ++iteration) {
                        const double a = low + (high - low) / 3, b = high - (high - low) / 3;
                        if (objective(a) <= objective(b)) high = b;
                        else low = a;
                    }
                    const double refined = (low + high) / 2, refinedCost = objective(refined);
                    if (refinedCost < bestCost) { best = refined; bestCost = refinedCost; }
                    retrieved[p] = static_cast<float>(best);
                    residual[p] = static_cast<float>(std::sqrt(bestCost / count));
                    qa[p] = 0;
                    ++good;
                } catch (...) {
                    errors.tolerate();
                    retrieved[p] = kNaN;
                    residual[p] = kNaN;
                    qa[p] = static_cast<float>(kQaRetrievalFailed);
                    ++invalid;
                }
            }
        }
        errors.report(label);
        progress(92, "写出反演结果与质量标记");
        const std::string bandName = cab ? "Cab (ug/cm2)" : "LAI (m2/m2)";
        const auto stats = bandStatistics(bandName, retrieved);
        writeTiff(config.outputDir / (target + ".tif"), grid, {std::move(retrieved)}, {bandName});
        writeTiff(config.outputDir / (target + "_qa.tif"), grid, {std::move(qa), std::move(residual), std::move(used)},
                  {"quality flags", "reflectance fit RMS", "observations used"});
        CPLJSONObject summary, result, counts, info;
        summary.Add("kind", "stream-image-result");
        summary.Add("schemaVersion", 2);
        summary.Add("overpass", formatUtc(overpass));
        info.Add("width", grid.width);
        info.Add("height", grid.height);
        summary.Add("grid", info);
        summary.Add("soilMoistureInput", moistureInfo);
        result.Add("target", target);
        result.Add("method", "canopy-reflectance");
        counts.Add("retrievedPixels", static_cast<GInt64>(good));
        counts.Add("failedPixels", static_cast<GInt64>(invalid));
        counts.Add("cloudPixels", static_cast<GInt64>(clouds));
        result.Add("counts", counts);
        CPLJSONArray statistics, products;
        statistics.Add(stats);
        result.Add("statistics", statistics);
        summary.Add("inversion", result);
        products.Add(target + ".tif");
        products.Add(target + "_qa.tif");
        summary.Add("products", products);
        // A3-4：早返回路径同样写出 warnings 与 degraded，与主路径 scene_summary.json 口径一致。
        {
            const auto warningList = runWarnings();
            CPLJSONArray warningArray;
            for (const auto& text : warningList) warningArray.Add(text);
            summary.Add("warnings", warningArray);
            summary.Add("degraded", !warningList.empty());
        }
        CPLJSONDocument document;
        document.SetRoot(summary);
        if (!document.Save(utf8FromPath(config.outputDir / "scene_summary.json")))
            throw std::runtime_error("无法写出 scene_summary.json");
        log(label + "有效像元 " + std::to_string(good) + "，云/掩膜 " + std::to_string(clouds) +
            "，输入无效或观测不足 " + std::to_string(invalid));
        progress(100, "完成");
        return 0;
    }

    const size_t pixels = grid.size();
    // 步骤 6：组分温度 [Tss, Tsh, Tcs, Tch]（土壤光照/阴影、叶片光照/阴影，K）。
    //         RT：读用户给定的栅格/常数；EB：逐像元求解四组分能量平衡并从起转起点推进到过境时刻。
    //         LSCT 反演与同化把这里得到的组分温度作为背景场。
    // ---------------- component temperatures ----------------
    std::array<std::vector<float>, 4> components;
    // LSCT inversion uses the run's component temperatures (RT input or EB solution) as its background.
    const bool lsctInversion = config.inversion.target == InversionTarget::Lsct;
    const bool assimilate = config.assimilation.enabled();
    const bool needComponents = config.thermalEnabled || config.microwaveEnabled || eb || lsctInversion || assimilate;
    const UtcTime overpassTime = utcFromSeconds(overpass);
    // 过境日在年内的序号（1 起）。
    const int dayOfYear = static_cast<int>(daysFromCivil(overpassTime.year, overpassTime.month, overpassTime.day) -
                                           daysFromCivil(overpassTime.year, 1, 1)) + 1;
    // （terrainSlope / terrainAspect / terrainFields 已在步骤 5b 构造，供光学反演、EB、热红外反演、同化与成像共用。）

    PixelEbProducts ebProducts;
    if (eb) {
        // 2026-12-15：附城市屋顶 / 墙面内置光谱的太阳加权宽带反照率（与光学同一光谱）。
        const PixelEbSpectra spectra{solarBins, leafRhoBins, leafTauBins, flatGroundBins, soilBins, urbanRoofAlbedo, urbanWallAlbedo};
        // 城市能量平衡（T5）：像元的建筑参数（地类值，或运行配置给的逐像元栅格）与缓存的视角因子。
        const auto urbanBuildingAt = [&](size_t pixel, int code) {
            UrbanBuilding building = urbanSpecs[code] ? urbanSpecs[code]->building : UrbanBuilding{};
            const int index = urbanOverride[code];
            if (index >= 0) {
                double* values[] = {&building.length, &building.width, &building.height, &building.density, &building.azimuth};
                for (int k = 0; k < 5; ++k)
                    if (!urbanRasters[index][k].empty() && std::isfinite(urbanRasters[index][k][pixel])) *values[k] = urbanRasters[index][k][pixel];
            }
            return building;
        };
        const auto urbanExchangeAt = [&](size_t, int code, const UrbanBuilding& building) {
            const auto cached = urbanExchanges.find(code);
            return cached != urbanExchanges.end() ? cached->second : urbanWallExchange(building, 0.0);
        };
        ebProducts = runPixelEb({ebScene, ebForcing, terrainFields, lai, dem, soilMoisture, spectra, dayOfYear,
                                 &canopyStructures, &rowTables, urbanClasses.empty() ? nullptr : &urbanSpecs,
                                 urbanBuildingAt, urbanExchangeAt, coneClasses.empty() ? nullptr : &coneEnergyShapes,
                                leafKey.empty() ? nullptr : &leafKey, vcmaxRaster.empty() ? nullptr : &vcmaxRaster,
                                heightRaster.empty() ? nullptr : &heightRaster,
                                 // 2026-12-12 像元 EB 的 GPU 版本：同化或生态碳水通量输出开启时 EB 走 CPU（保持同化重解与 GPP/NPP/ET 完整输出）。
                                 (config.assimilation.enabled() || config.outputEcoFluxes) ? 0
                                     : options.backend == stream_engine::Backend::Gpu ? 2
                                     : options.backend == stream_engine::Backend::Auto ? 1 : 0,
                                 soilDryField,
                                 groundAlbedo.level.empty() ? nullptr : &groundAlbedo}, components);
        if (ebProducts.convergenceStatus == stream_engine::EnergyConvergence::Aborted) {
            writePixelEbAbortedReport(config, ebProducts);
            return stream_engine::kEnergyConvergenceAbortExit;
        }
    } else if (needComponents) {
        components = readPixelRtTemperatures(config, grid);
    } else if (config.radarEnabled) {
        // 主动微波只在开阔水体（Klein & Swift 介电）用到水温：RT 给了组分温度就读取，保证与是否同时开热红外无关；
        // 读不到时不中止，水体按 293.15 K 计算并写 warning（健壮优先）。
        try {
            components = readPixelRtTemperatures(config, grid);
        } catch (const std::exception& error) {
            for (auto& band : components) band.clear();
            addRunWarning(std::string("主动微波：未能读取组分温度（") + error.what() + "），开阔水体按 293.15 K 计算后向散射");
        }
    }
    // 组分温度有效性：须为 K。2026-12-05 健壮优先：-90…90 之间的值几乎必然是 ℃（地表不可能是几十 K），
    // 换算为 K 并计数告警；其余不在 150–400 K 内（2026-12-08 参数统一，原 100–400，与服务端、反演搜索域相同）的值置为 NaN 并计数告警（原先静默置 NaN，产品为空也报“完成”）。
    if (needComponents || !components[0].empty()) {
        long long celsius = 0, rejected = 0, finite = 0;
        for (auto& band : components)
            for (auto& value : band) {
                if (!std::isfinite(value)) continue;
                ++finite;
                if (value >= -90.0f && value <= 90.0f) { value += 273.15f; ++celsius; }
                if (!(value >= kComponentInputLowK && value <= kComponentInputHighK)) { value = kNaN; ++rejected; }
            }
        if (celsius)
            addRunWarning("组分温度中 " + std::to_string(celsius) + " / " + std::to_string(finite) +
                          " 个值在 -90…90 之间，按 ℃ 换算为 K；组分温度应以 K 给出");
        if (rejected)
            addRunWarning("组分温度中 " + std::to_string(rejected) + " / " + std::to_string(finite) +
                          " 个值不在 150–400 K 内，已记为无效（对应像元的热红外产品为空值）");
    }

    // 步骤 7：热红外反射天空项的下行长波 L↓（W m-2）。来源：配置的栅格/常数；EB 取过境时刻的 strd；
    //         RT 的 auto 取 Swinbank 晴空公式。成像、反演、同化共用，且由背景状态一次确定。
    // ---------------- reflected sky ----------------
    // Downwelling longwave of the reflected-sky term of the thermal brightness (2026-11-20). One per-pixel field
    // shared by imaging, inversion and assimilation; it is fixed from the background state (not re-derived from
    // a posterior), so the retrieval and the image of its result use the same operator.
    std::vector<float> skyLongwave;
    bool skyFromObservations = false;
    std::string skySource = "none";
    if ((config.thermalEnabled || config.inversion.enabled() || assimilate) && config.skySource != ImageConfig::SkySource::None) {
        if (config.skySource == ImageConfig::SkySource::Field) {
            skyLongwave = fieldRaster(config.skyLongwave, grid, "下行长波 skyLongwave", 0, true);
            skySource = "configured";
        } else if (eb) {
            skyLongwave = ebProducts.forcing[kPixelEbLongwaveBand];
            skySource = "era5-strd";
        } else {
            // RT: Swinbank clear-sky L↓ with the shaded leaf (else shaded / sunlit soil) temperature as air proxy.
            skyLongwave.assign(pixels, kNaN);
            const auto at = [&](int k, size_t p) { return components[k].size() == pixels ? components[k][p] : kNaN; };
            for (size_t p = 0; p < pixels; ++p) {
                float proxy = at(3, p);
                if (!std::isfinite(proxy)) proxy = at(1, p);
                if (!std::isfinite(proxy)) proxy = at(0, p);
                skyLongwave[p] = static_cast<float>(swinbankLongwave(proxy));
            }
            skyFromObservations = true;  // plain LST retrieval without components: proxy = observed brightness
            skySource = "swinbank-shaded-component";
        }
        double sum = 0.0;
        long long count = 0;
        for (auto& value : skyLongwave) {
            if (!(std::isfinite(value) && value > 0.0f)) { value = kNaN; continue; }
            sum += value;
            ++count;
        }
        log("热红外反射天空项：下行长波来源 " + skySource + (count ? "，均值 " + format(sum / count, 1) + " W m⁻²" : "，无有效值"));
    }
    // 2026-12-09 方法选项（决定 #5）：skyAngularModel = angular 时反射天空取观测方向镜面对称方向的天空辐亮度（thermal_view.cpp
    // skyTemperatureForView）。半球发射率 ε_h = L↓/(σTa⁴) 用过境时刻气温（EB 强迫；RT 没有气温，用参考值 0.745）。
    std::vector<float> skyAirTemperature;
    if (!skyLongwave.empty() && config.skyAngularModel == stream::unified::SkyAngularModel::angular) {
        if (eb) skyAirTemperature = ebProducts.forcing[kPixelEbAirTemperatureBand];
        log("热红外反射天空项：天空亮温角度分布 angular（Unsworth & Monteith 1975，归一到半球积分 = L↓，镜面方向取天空辐亮度）");
    }
    const auto skyTemperatureAt = [&](size_t pixel, double viewZenithDeg) {
        if (skyLongwave.empty()) return std::numeric_limits<double>::quiet_NaN();
        const double air = skyAirTemperature.empty() ? -1.0 : static_cast<double>(skyAirTemperature[pixel]);
        return skyTemperatureForView(skyLongwave[pixel], viewZenithDeg, config.skyAngularModel, air);
    };

    // 步骤 8：成像准备：分配光学/热红外/太阳几何的输出缓冲，并为每个土壤地类建立
    //         Hapke 方向发射率表（干端与饱和端各一张）。
    // ---------------- imaging ----------------
    std::vector<std::vector<float>> optical(config.opticalBands.size(), std::vector<float>(config.opticalEnabled ? pixels : 0, kNaN));
    std::vector<std::vector<float>> brightness(config.thermalBands.size(), std::vector<float>(config.thermalEnabled ? pixels : 0, kNaN));
    std::vector<std::vector<float>> surfaceTemperature(config.thermalBands.size(), std::vector<float>(config.thermalEnabled ? pixels : 0, kNaN));
    std::vector<std::vector<float>> mwBrightness(config.microwaveEnabled ? 2 * config.microwaveBands.size() : 0,
                                                 std::vector<float>(config.microwaveEnabled ? pixels : 0, kNaN));
    std::vector<std::vector<float>> mwEmissivity(config.microwaveEnabled ? 2 * config.microwaveBands.size() : 0,
                                                 std::vector<float>(config.microwaveEnabled ? pixels : 0, kNaN));
    std::vector<float> mwClayRaster, mwRmsRaster, mwCorrRaster;
    if (config.microwaveEnabled) {
        if (config.microwaveClay.fromFile()) mwClayRaster = fieldRaster(config.microwaveClay, grid, "微波土壤黏粒比例", 0, false);
        if (config.microwaveRms.fromFile()) mwRmsRaster = fieldRaster(config.microwaveRms, grid, "微波表面均方根高度", 0, false);
        if (config.microwaveCorr.fromFile()) mwCorrRaster = fieldRaster(config.microwaveCorr, grid, "微波相关长度", 0, false);
        std::string interpList;
        for (const auto& band : config.microwaveBands) {
            bool interpolated = false;
            microwaveQhnQ(band.frequencyGHz, band.qOverride, &interpolated);
            if (interpolated)
                interpList += (interpList.empty() ? "" : "、") + band.name + "(" + format(band.frequencyGHz, 2) + " GHz)";
        }
        if (!interpList.empty())
            addRunWarning("微波波段 " + interpList + " 不在 L/C/X 三锚点（1.41/6.925/10.65 GHz ±0.5 GHz）窗口内，Q/H/N 极化混合系数按三锚点插值/钳位计算");
    }
    std::vector<std::vector<float>> sarBackscatterDb(config.radarEnabled ? 3 * config.radarBands.size() : 0,
                                                     std::vector<float>(config.radarEnabled ? pixels : 0, kNaN));
    std::vector<float> radarRmsRaster;
    if (config.radarEnabled && config.radarRms.fromFile())
        radarRmsRaster = fieldRaster(config.radarRms, grid, "主动微波表面均方根高度", 0, false);
    // 2026-12-15 微波大气（随 atmosphere.enabled，与光学同一 model / waterVapor / sensorAltitude）：
    // 未显式给出时，地面海拔取场景平均 DEM，EB 的近地面气温/气压取过境 ERA5 场景均值；每波段按天顶角预制查找表。
    std::vector<MicrowaveAtmosphereBand> mwAtmosphere, sarAtmosphere;
    std::vector<std::vector<float>> mwToa, sarToaDb;
    if ((config.microwaveEnabled || config.radarEnabled) && config.microwaveAtmosphere.enabled) {
        MicrowaveAtmosphereConfig mwa = config.microwaveAtmosphere;
        const auto sceneMean = [](const std::vector<float>& values, double lo, double hi) {
            double sum = 0.0; long long n = 0;
            for (float v : values) if (std::isfinite(v) && v >= lo && v <= hi) { sum += v; ++n; }
            return n ? sum / static_cast<double>(n) : std::numeric_limits<double>::quiet_NaN();
        };
        if (!config.microwaveAtmosphereAltitudeGiven) {
            const double meanDem = sceneMean(dem, -500.0, 8000.0);
            if (std::isfinite(meanDem)) mwa.surfaceAltitudeM = meanDem;
        }
        if (eb) {
            if (!config.microwaveAtmosphereTemperatureGiven && kPixelEbAirTemperatureBand < ebProducts.forcing.size())
                mwa.surfaceTemperatureK = sceneMean(ebProducts.forcing[kPixelEbAirTemperatureBand], 180.0, 340.0);
            if (!config.microwaveAtmospherePressureGiven && kPixelEbPressureBand < ebProducts.forcing.size())
                mwa.surfacePressureHpa = sceneMean(ebProducts.forcing[kPixelEbPressureBand], 300.0, 1100.0);
        }
        if (config.microwaveEnabled) {
            std::vector<double> freqs;
            for (const auto& b : config.microwaveBands) freqs.push_back(b.frequencyGHz);
            mwAtmosphere = buildMicrowaveAtmosphere(mwa, freqs);
            mwToa.assign(2 * config.microwaveBands.size(), std::vector<float>(pixels, kNaN));
            std::string opaque;
            for (size_t b = 0; b < mwAtmosphere.size(); ++b) {
                const double f = config.microwaveBands[b].frequencyGHz;
                if (mwAtmosphere[b].zenithOpticalDepth() > 3.0 || (f >= 50.0 && f <= 70.0))
                    opaque += (opaque.empty() ? "" : "、") + config.microwaveBands[b].name;
            }
            if (!opaque.empty())
                addRunWarning("微波大气：波段 " + opaque + " 位于 50–70 GHz 氧气吸收带或天顶光学厚度 > 3，"
                              "氧气 60 GHz 复合线按单线近似（吸收偏低），TOA 亮温仅作近似参考");
        }
        if (config.radarEnabled) {
            std::vector<double> freqs;
            for (const auto& b : config.radarBands) freqs.push_back(b.frequencyGHz);
            sarAtmosphere = buildMicrowaveAtmosphere(mwa, freqs);
            sarToaDb.assign(3 * config.radarBands.size(), std::vector<float>(pixels, kNaN));
        }
        log("微波大气：模式 " + mwa.model + "，水汽 " + format(mwa.waterVapor, 2) + " g/cm²，云液水 " +
            format(mwa.cloudLiquidWater, 2) + " kg/m²，地面海拔 " + format(mwa.surfaceAltitudeM, 0) + " m，近地面气温 " +
            (std::isfinite(mwa.surfaceTemperatureK) ? format(mwa.surfaceTemperatureK, 1) + " K" : std::string("模式缺省")) +
            "，地面气压 " + (std::isfinite(mwa.surfacePressureHpa) ? format(mwa.surfacePressureHpa, 1) + " hPa" : std::string("按海拔")) +
            "，传感器高度 " + format(mwa.sensorAltitudeM, 0) + " m");
    }
    std::vector<std::vector<float>> solar(2, std::vector<float>(pixels, kNaN));
    // One Hapke directional-emissivity table pair per soil class: dry anchor and saturation anchor.
    std::map<int, MoistureSoilEmissivity> soilEmissivityTables;
    if ((config.thermalEnabled || config.inversion.enabled() || assimilate) && config.hapkeSoilEmissivity) {
        for (int code = 0; code < 256; ++code) {
            if (!typeUsed[code]) continue;
            const auto& entry = classes.classes[code];
            if (entry.surface == SurfaceKind::Fill || entry.groundKind != GroundKind::Soil) continue;
            const double dry = std::clamp(static_cast<double>(entry.ground.emissivity), 1e-6, 1.0);
            soilEmissivityTables[code].build(config.hapkeSoilK, dry,
                soilSaturatedEmissivity(dry, config.soilEmissivityWet));
        }
        if (!soilEmissivityTables.empty()) {
            const auto& first = *soilEmissivityTables.begin();
            const auto& sample = first.second;
            log("土壤方向发射率：Hapke（K = " + format(config.hapkeSoilK, 2) + "），天底 " + format(sample.dry.at(0.0), 4) +
                "，视角 55° " + format(sample.dry.at(55.0), 4) + "，半球均值等于地类值");
            log("土壤发射率随含水量变化：干土（SMC ≤ " + format(kSoilDryWaterContent, 2) + "）" +
                format(sample.dry.at(0.0), 4) + "，饱和 " + format(sample.wet.at(0.0), 4) +
                "（天底；半球值同比例变化，可用 energy.soilEmissivityWet 指定饱和值）");
        }
    }
    // 步骤 9：LST/LSCT 反演（可选）。进度区间 [inversionStart, inversionStart+inversionSpan]；
    //         先构造地形观测算子的 TerrainFields（反演、同化与成像共用）。
    // ---------------- inversion ----------------
    // LST / LSCT retrieval from the configured thermal observations. For LSCT the posterior component temperatures
    // replace the background for imaging, so the simulated bands are the forward image of the retrieved state.
    const double inversionStart = eb ? 70 : 20, inversionSpan = config.inversion.enabled() ? (eb ? 10 : 35) : 0;
    InversionResult inversionResult;
    bool inversionRan = false;
    std::array<std::vector<float>, 4> ebComponents;  // EB solution kept for components.tif when LSCT replaces it
    if (config.inversion.enabled()) {
        if (config.atmosphere.enabled)
            addRunWarning("LST/LSCT 反演观测算子为冠层顶（TOC）口径，输入热红外观测须已完成大气校正（atmosphere.enabled 仅作用于正向 TOA 输出）");
        const InversionInputs inputs{config, classes, grid, type, lai, vza, vaa, latitude, longitude, dem, soilMoisture,
                                     soilEmissivityTables, startRow, endRow, startColumn, endColumn, overpass,
                                     inversionStart, inversionSpan, skyLongwave.empty() ? nullptr : &skyLongwave,
                                     skyFromObservations && config.skySource == ImageConfig::SkySource::Auto,
                                     &terrainFields,  // FIX(2026-11-21 S-1)
                                     skyAirTemperature.empty() ? nullptr : &skyAirTemperature,  // 2026-12-09 决定 #5
                                     structuredClasses.empty() ? nullptr : &canopyStructures,
                                     rowTables.empty() ? nullptr : &rowTables,
                                     coneClasses.empty() ? nullptr : &coneTerrains, soilDryField};
        // 2026-12-01 健壮优先：反演整段失败（观测读不到、波段数不符等）不中止整次运行，按“未反演”继续输出背景/正向结果，
        // 并在 warnings 与 inversion.skipped 里标注。
        // Robust-first: a failing retrieval stage is skipped (background / forward products are still written) and flagged.
        try {
            inversionResult = runInversion(inputs, components);
            inversionRan = true;
        } catch (const std::exception& error) {
            addRunWarning(std::string("LST/LSCT 反演已跳过，按背景场继续输出：") + error.what());
            inversionResult = InversionResult{};
            CPLJSONObject skipped;
            skipped.Add("skipped", true);
            skipped.Add("reason", std::string(error.what()));
            inversionResult.summary = skipped;
        }
        if (inversionRan && lsctInversion) {
            if (eb) ebComponents = components;
            components = inversionResult.components;
        }
    }

    // 步骤 10：同化（可选，与反演互斥）。分析场替换组分温度（及作为控制量的 LAI、土壤水分），
    //          背景场单独保留，以便输出与对比。
    // ---------------- assimilation ----------------
    // The analysis replaces the component temperatures (and LAI / soil moisture when they are controls), so every
    // simulated product of this run is the forward image of the analysed state; the background is kept separately.
    const double assimilationStart = eb ? 70 : 20, assimilationSpan = assimilate ? (eb ? 15 : 35) : 0;
    AssimilationResult assimilationResult;
    bool assimilationRan = false;
    std::vector<float> imagingLai = lai;
    // (Terrain fields of the thermal operator: built above, before the inversion — FIX(2026-11-21 S-1).)
    std::vector<double> thermalWavelengths;
    for (const auto& band : config.thermalBands) thermalWavelengths.push_back(band.center);
    if (assimilate) {
        if (config.atmosphere.enabled)
            addRunWarning("同化观测算子为冠层顶（TOC）口径，输入观测须已完成大气校正（atmosphere.enabled 仅作用于正向 TOA 输出）");
        const AssimilationInputs inputs{config, classes, grid, type, lai, vza, vaa, latitude, longitude, dem, soilMoisture,
                                        eb ? &ebProducts.diffuseFraction : nullptr,
                                        eb ? &ebProducts.forcing[kPixelEbShortwaveBand] : nullptr,
                                        soilEmissivityTables, terrainFields, leafBandReflectance, leafBandTransmittance,
                                        soilBandReflectance, startRow, endRow, startColumn, endColumn, overpass, eb,
                                        ebProducts.solver, assimilationStart, assimilationSpan,
                                        skyLongwave.empty() ? nullptr : &skyLongwave,
                                        skyAirTemperature.empty() ? nullptr : &skyAirTemperature,  // 2026-12-09 决定 #5
                                        vcmaxRaster.empty() ? nullptr : &vcmaxRaster,  // A3-3：逐像元 Vcmax 传给 EB 同化
                                        &classGroundBandReflectance,  // 2026-12-15：光学观测算子与正向同一地面光谱
                                        leafKey.empty() ? nullptr : &leafKey,  // 2026-12-16：逐像元叶片光谱键
                                        structuredClasses.empty() ? nullptr : &canopyStructures,
                                        rowTables.empty() ? nullptr : &rowTables,
                                        coneClasses.empty() ? nullptr : &coneTerrains,
                                        groundAlbedo.level.empty() ? nullptr : &groundAlbedo, soilDryField};
        // 2026-12-01 健壮优先：同化整段失败（观测文件缺失/波段数不符/协方差栅格有误等）不中止整次运行，
        // 退回背景场正向模拟并输出，在 warnings 与 assimilation.skipped 里标注；runMode 记为 simulation。
        // Robust-first: a failing assimilation stage falls back to the background simulation, flagged as skipped.
        try {
            assimilationResult = runAssimilation(inputs, components);
            assimilationRan = true;
        } catch (const std::exception& error) {
            addRunWarning(std::string("同化已跳过，退回背景场模拟：") + error.what());
            assimilationResult = AssimilationResult{};
            CPLJSONObject skipped;
            skipped.Add("skipped", true);
            skipped.Add("reason", std::string(error.what()));
            assimilationResult.summary = skipped;
        }
        if (assimilationRan) {
            if (eb) ebComponents = components;
            components = assimilationResult.components;
            for (size_t p = 0; p < pixels; ++p) {
                if (!assimilationResult.analysed[p]) continue;
                if (std::isfinite(assimilationResult.lai[p])) imagingLai[p] = assimilationResult.lai[p];
                if (std::isfinite(assimilationResult.soilMoisture[p])) soilMoisture[p] = assimilationResult.soilMoisture[p];
            }
        }
    }

    // 步骤 11：逐像元成像（按行并行）。进度区间 [imageStart, 90]。每个像元：检查输入 → 太阳位置 →
    //          光学方向反射率（canopyReflectance）→ 热红外亮温与表面温度（thermalPixel）。
    long long invalidInput = 0, invalidType = 0, waterPixels = 0, nightPixels = 0, opticalPixels = 0, thermalPixels = 0, thermalFailed = 0, solarFailed = 0;
    long long microwavePixels = 0, microwaveFailed = 0, microwaveAngleExceed = 0;
    long long radarPixels = 0, radarFailed = 0, radarAngleExceed = 0;
    long long structuredPixels = 0;  // 按垄行 / 树冠成像的像元数（2026-12-06）
    long long urbanPixels = 0, urbanInvalid = 0;  // 按城市模型成像的像元、逐像元建筑参数无效的像元（T4）
    std::vector<std::vector<float>> urbanBands(urbanClasses.empty() ? 0 : kUrbanComponents,
                                               std::vector<float>(urbanClasses.empty() ? 0 : grid.size(), kNaN));
    std::atomic<int> rowsDone{0}; int progressMark = 0;  // FIX(2026-11-24 E2): main thread only; reports whenever it finishes a row after enough rows are done
    const int rowCount = endRow - startRow;
    const double imageStart = assimilationSpan > 0 ? assimilationStart + assimilationSpan
                            : inversionSpan > 0 ? inversionStart + inversionSpan : (eb ? 70 : 25);
    const double imageSpan = 90 - imageStart;
    progress(imageStart, "逐像元成像");
    ParallelError errorsImaging;
    const int columnCount = endColumn - startColumn;
    // GPU 成像设备（2026-12-11）：gpu 显式请求总是尝试；auto 在场景小到 CPU 预计很快时直接用 CPU（GPU 设备初始化约 0.2 s
    // 抵消不了收益）。估计：均质像元单线程约 18 µs（光学 4 波段 + 热红外 1 波段，survey-pixelrt 实测），按 OpenMP 线程数折算。
    if (gpuRequested) {
        std::string reason;
#ifdef _OPENMP
        const double cpuThreads = std::max(1, omp_get_max_threads());
#else
        const double cpuThreads = 1.0;
#endif
        const double regionPixels = static_cast<double>(rowCount) * std::max(0, columnCount);
        // 2026-12-15：18 µs 是 4 个光学波段的实测；高光谱时按 max(1, 光学波段数 / 4) 加权（把整像元耗时按波段线性放大，
        // 是保守上界——几何前置每像元只算一次；高光谱单像元耗时未单独实测），避免把大波段数的小场景误判为“CPU 很快”。
        const double bandFactor = config.opticalEnabled
            ? std::max(1.0, static_cast<double>(config.opticalBands.size()) / 4.0) : 1.0;
        const double cpuEstimate = regionPixels * 18e-6 * bandFactor / cpuThreads;
        if (!config.thermalEnabled && !config.opticalEnabled) reason = "没有光学或热红外波段需要成像";
        else if (config.inversion.enabled() || config.assimilation.enabled()) reason = "反演或同化运行不使用（观测算子须与 CPU 重解一致）";
        else if (options.backend == stream_engine::Backend::Auto && cpuEstimate < 0.25)
            reason = "场景较小（CPU 预计 " + format(cpuEstimate, 2) + " s），auto 直接用 CPU";
        else {
            try {
                const auto gpuInitStart = std::chrono::steady_clock::now();
                gpuImaging = std::make_unique<PixelVulkan>();
                gpuInitSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - gpuInitStart).count();
                log("GPU 成像设备：" + gpuImaging->deviceName() + "（逐像元物理在 GPU 上算：均质、垄行 / 树冠、城市、统计锥）");
            } catch (const std::exception& error) {
                reason = error.what();
            }
        }
        if (!gpuImaging) {
            const std::string message = "GPU 成像不用（" + reason + "），改用 CPU 计算";
            if (options.backend == stream_engine::Backend::Gpu) addRunWarning(message);   // 同时写 stdout
            else log(message);
        }
    }    // GPU 成像的查找表（每次运行一次）：256 个地类参数、Hapke 表（干/湿）、叶片与土壤/非植被地表波段光谱（键 → 稠密槽）。
    std::vector<int> leafSlotOf, soilSlotOf(kMoistureSteps + 1, -1);
    std::array<int, 256> classGroundSlotOf;
    classGroundSlotOf.fill(-1);
    std::map<std::pair<int, int>, int> albedoSoilSlotOf, albedoClassSlotOf;  // 2026-12-26：（档, 含水量步）/（地类, 档）→ 槽
    std::array<int, 256> urbanExchangeSlot;
    urbanExchangeSlot.fill(-1);
    std::array<int, 256> coneSlotOf;  // 统计锥群表槽；−1 = 该地类的锥像元留在 CPU（没有锥、锥类超过 4 个或没有 GPU）
    coneSlotOf.fill(-1);
    bool coneOnCpu = false;
    // 各像元路径的 GPU 管线是否可用（编译失败或超时的路径交 CPU，其余仍在 GPU）。
    bool gpuStructuredOk = false, gpuUrbanOk = false, partialCpu = false;
    if (gpuImaging) {
        try {
            PixelGpuTables tables;
            tables.opticalBands = static_cast<std::uint32_t>(config.opticalBands.size());
            tables.classes.resize(256);
            std::map<int, int> hapkeSlot;
            for (const auto& [code, table] : soilEmissivityTables) {
                hapkeSlot[code] = static_cast<int>(hapkeSlot.size());
                for (const auto* half : {&table.dry, &table.wet})
                    for (const double value : half->values()) tables.hapke.push_back(static_cast<float>(value));
            }
            for (int code = 0; code < 256; ++code) {
                const auto& entry = classes.classes[code];
                PixelGpuClass& k = tables.classes[code];
                // 与 setThermalMaterial 相同的取值规则（thermal_view.cpp）。
                k.hotspot = static_cast<float>(entry.canopy.hotspot);
                k.leafEmissivity = static_cast<float>(std::clamp(1.0 - entry.leaf.reflTir - entry.leaf.transTir, 0.01, 1.0));
                k.soilFixed = static_cast<float>(std::clamp(static_cast<double>(entry.ground.emissivity), 0.01, 1.0));
                k.soilWet = static_cast<float>(config.soilEmissivityWet);
                k.groundReflectance = static_cast<float>(entry.groundReflectance);
                k.soil = entry.groundKind == GroundKind::Soil ? 1 : 0;
                const auto slot = hapkeSlot.find(code);
                k.hapkeSlot = config.hapkeSoilEmissivity && k.soil && slot != hapkeSlot.end() ? slot->second : -1;
                k.groundFlat = entry.groundKind == GroundKind::Flat ? 1 : 0;
                k.reference = config.referenceSurfaceTemperature ? 1 : 0;
            }
            int maxKey = 0;
            for (const auto& item : leafBandReflectance) maxKey = std::max(maxKey, item.first);
            leafSlotOf.assign(static_cast<size_t>(maxKey) + 1, -1);
            for (const auto& [key, values] : leafBandReflectance) {
                const auto transmittance = leafBandTransmittance.find(key);
                if (transmittance == leafBandTransmittance.end() || values.size() != config.opticalBands.size()) continue;
                leafSlotOf[key] = static_cast<int>(tables.leafReflectance.size() / std::max<size_t>(1, config.opticalBands.size()));
                for (size_t band = 0; band < values.size(); ++band) {
                    tables.leafReflectance.push_back(static_cast<float>(values[band]));
                    tables.leafTransmittance.push_back(static_cast<float>(transmittance->second[band]));
                }
            }
            for (int step = 0; step <= kMoistureSteps; ++step) {
                if (soilBandReflectance[step].size() != config.opticalBands.size() || config.opticalBands.empty()) continue;
                soilSlotOf[step] = static_cast<int>(tables.soilBands.size() / config.opticalBands.size());
                for (const double value : soilBandReflectance[step]) tables.soilBands.push_back(static_cast<float>(value));
            }
            for (int code = 0; code < 256; ++code) {
                if (classGroundBandReflectance[code].size() != config.opticalBands.size() || config.opticalBands.empty()) continue;
                classGroundSlotOf[code] = static_cast<int>(tables.soilBands.size() / config.opticalBands.size());
                for (const double value : classGroundBandReflectance[code]) tables.soilBands.push_back(static_cast<float>(value));
            }
            const auto addGroundSlot = [&](std::map<std::pair<int, int>, int>& slots, std::pair<int, int> key, const std::vector<double>& values) {
                if (values.size() != config.opticalBands.size() || config.opticalBands.empty()) return;
                slots[key] = static_cast<int>(tables.soilBands.size() / config.opticalBands.size());
                for (const double value : values) tables.soilBands.push_back(static_cast<float>(value));
            };
            for (size_t level = 0; level < groundAlbedo.soilBands.size(); ++level)
                for (size_t step = 0; step < groundAlbedo.soilBands[level].size(); ++step)
                    addGroundSlot(albedoSoilSlotOf, {static_cast<int>(level), static_cast<int>(step)}, groundAlbedo.soilBands[level][step]);
            for (const auto& [code, levels] : groundAlbedo.classBands)
                for (size_t level = 0; level < levels.size(); ++level)
                    addGroundSlot(albedoClassSlotOf, {code, static_cast<int>(level)}, levels[level]);
            for (const double wavelength : thermalWavelengths) tables.thermalWavelengths.push_back(static_cast<float>(wavelength));
            // 垄行 / 树冠：每个地类的冠层结构；垄行的半球间隙表（RowHemisphere，与 CPU 同一张）。
            tables.structures.resize(256);
            for (int code = 0; code < 256; ++code) {
                const pxd::PxStructure s = pixelStructure(canopyStructures[code]);
                PixelGpuStructure& g = tables.structures[code];
                g.kind = s.kind;
                g.rowWidth = static_cast<float>(s.rowWidth);
                g.rowBlank = static_cast<float>(s.rowBlank);
                g.rowHeight = static_cast<float>(s.rowHeight);
                g.rowAzimuth = static_cast<float>(s.rowAzimuth);
                g.crownDensity = static_cast<float>(s.crownDensity);
                g.crownVertical = static_cast<float>(s.crownVertical);
                g.crownHorizontal = static_cast<float>(s.crownHorizontal);
                g.crownBase = static_cast<float>(s.crownBase);
                const auto table = rowTables.find(code);
                if (table != rowTables.end() && table->second.ready()) {
                    g.rowTableSlot = static_cast<int>(tables.rowTables.size() / (2 * 401));
                    for (const auto* values : {&table->second.coveredTable(), &table->second.openedTable()})
                        for (const double value : *values) tables.rowTables.push_back(static_cast<float>(value));
                }
            }
            // 城市：每个地类的墙 / 屋顶 / 街道发射率与各光学波段反射率（街道缺省 NaN = 像元地面值），按地类缓存的视角因子。
            const size_t bandsN = config.opticalBands.size();
            tables.urbanClasses.assign(256 * (4 + 3 * bandsN), std::numeric_limits<float>::quiet_NaN());
            for (const int code : urbanClasses) {
                const UrbanSpec& spec = *urbanSpecs[code];
                const auto& entry = classes.classes[code];
                float* u = tables.urbanClasses.data() + static_cast<size_t>(code) * (4 + 3 * bandsN);
                u[0] = static_cast<float>(spec.wallEmissivity);
                u[1] = static_cast<float>(spec.roofEmissivity);
                u[2] = static_cast<float>(spec.streetEmissivity > 0.0 ? spec.streetEmissivity
                                                                      : std::clamp(static_cast<double>(entry.ground.emissivity), 0.01, 1.0));
                u[3] = 0.0f;
                for (size_t band = 0; band < bandsN; ++band) {
                    // 2026-12-15：未手填时取内置物理光谱 UrbanRoof / UrbanWall 的波段值（与 CPU 同一张表）。
                    u[4 + band] = static_cast<float>(UrbanSpec::at(spec.roofReflectance, band, bandsN, urbanRoofBands, 0.2));
                    u[4 + bandsN + band] = static_cast<float>(UrbanSpec::at(spec.wallReflectance, band, bandsN, urbanWallBands, 0.25));
                    u[4 + 2 * bandsN + band] = spec.streetReflectance.empty() ? std::numeric_limits<float>::quiet_NaN()
                        : static_cast<float>(UrbanSpec::at(spec.streetReflectance, band, bandsN, 0.0));
                }
            }
            for (const auto& [code, exchange] : urbanExchanges) {
                urbanExchangeSlot[code] = static_cast<int>(tables.urbanExchanges.size() / 35);
                for (int i = 0; i < 5; ++i)
                    for (int j = 0; j < 5; ++j) tables.urbanExchanges.push_back(static_cast<float>(exchange.matrix[i][j]));
                for (int i = 0; i < 5; ++i) tables.urbanExchanges.push_back(static_cast<float>(exchange.sky[i]));
                for (int k = 0; k < 4; ++k) tables.urbanExchanges.push_back(static_cast<float>(exchange.wallAreas[k]));
                tables.urbanExchanges.push_back(exchange.ok ? 1.0f : 0.0f);
            }
            // 统计锥：每个不同的锥群打包一次（同一锥群可被多个地类共用）；锥类超过 4 个的地类留在 CPU。
            {
                std::map<const ConeTerrain*, int> packedCones;
                std::vector<double> packed;
                for (int code = 0; code < 256; ++code) {
                    const ConeTerrain* terrain = coneTerrains[code];
                    if (!terrain || !typeUsed[code]) continue;
                    auto found = packedCones.find(terrain);
                    if (found == packedCones.end()) {
                        int slot = -1;
                        if (packConeTerrain(*terrain, packed)) {
                            slot = static_cast<int>(tables.coneData.size() / PX_CONE_STRIDE_FOR(kGpuConeShapes));
                            for (const double value : packed) tables.coneData.push_back(static_cast<float>(value));
                        }
                        found = packedCones.emplace(terrain, slot).first;
                    }
                    coneSlotOf[code] = found->second;
                    tables.structures[code].coneSlot = found->second;
                    if (found->second >= 0) tables.kernelMask |= 8u;
                    else coneOnCpu = true;
                }
                if (coneOnCpu) log("统计锥：锥类超过 4 个的地类在 CPU 上成像（GPU 核的锥群表最多 4 类锥）");
            }
            for (int code = 0; code < 256; ++code)
                if (typeUsed[code] && canopyStructures[code].structured()) tables.kernelMask |= 2u;
            if (!urbanClasses.empty()) tables.kernelMask |= 4u;
            gpuImaging->setTables(tables);
            gpuStructuredOk = gpuImaging->kernelAvailable(1);
            gpuUrbanOk = gpuImaging->kernelAvailable(2);
            const char* pathNames[4] = {"均质冠层", "垄行 / 树冠", "城市", "统计锥"};
            for (int kernel = 1; kernel < 4; ++kernel) {
                if (!(tables.kernelMask & (1u << kernel)) || gpuImaging->kernelAvailable(kernel)) continue;
                partialCpu = true;
                const std::string message = std::string(pathNames[kernel]) + "像元的 GPU 管线不可用（" + gpuImaging->kernelFailure(kernel) +
                                            "），这些像元改在 CPU 上成像，其余像元仍在 GPU";
                if (options.backend == stream_engine::Backend::Gpu) addRunWarning(message);
                else log(message);
            }
            if (!gpuImaging->kernelAvailable(3) && (tables.kernelMask & 8u)) {
                coneSlotOf.fill(-1);
                coneOnCpu = true;
            }
        } catch (const std::exception& error) {
            const std::string message = std::string("GPU 成像查找表上传失败（") + error.what() + "），改用 CPU 计算";
            if (options.backend == stream_engine::Backend::Gpu) addRunWarning(message);
            else log(message);
            gpuFallback = error.what();
            gpuImaging.reset();
        }
    }
    long long gpuPixels = 0;  // 在 GPU 上成像的像元（光学或热红外任一）
    // 一个分块的计数（GPU 中途失败时该分块整体用 CPU 重做，计数只在分块成功后并入）。
    struct TileCounts {
        long long invalidInput = 0, invalidType = 0, waterPixels = 0, nightPixels = 0, opticalPixels = 0, thermalPixels = 0,
                  thermalFailed = 0, microwavePixels = 0, microwaveFailed = 0, microwaveAngleExceed = 0,
                  radarPixels = 0, radarFailed = 0, radarAngleExceed = 0,
                  solarFailed = 0, structuredPixels = 0, urbanPixels = 0, urbanInvalid = 0, conePixels = 0,
                  gpuPixels = 0;
    };
    struct GpuTileFailure : std::runtime_error { using std::runtime_error::runtime_error; };
    // 2026-12-14：高光谱（最多 512 波段）按波段数自适应分块，单块 GPU 读回缓冲控制在 ~64 MB 以内，避免大场景 OOM。
    const size_t bandBudget = std::max<size_t>(1, std::max(config.opticalBands.size(), config.thermalBands.size()));
    const int maxTilePixels = gpuImaging
        ? std::clamp(static_cast<int>((16u << 20) / bandBudget), 4096, 1 << 20)
        : 65536;
    const int columnsPerTile = gpuImaging ? std::max(1, std::min(columnCount, maxTilePixels)) : std::max(1, columnCount);
    const int rowsPerTile = gpuImaging ? std::max(1, maxTilePixels / columnsPerTile) : std::max(1, rowCount);
    const int tileRows = rowCount > 0 ? 1 + (rowCount - 1) / rowsPerTile : 0;
    const int tileColumns = columnCount > 0 ? 1 + (columnCount - 1) / columnsPerTile : 0;
    const long long tileCount = static_cast<long long>(tileRows) * tileColumns;
    // GPU 路径在这里生成逐像元几何、光谱索引和温度记录；不走 GPU 的波段直接按像元完成传输与观测。
    const auto populateTile = [&](int rowStart, int rowEnd, int columnStart, int columnEnd, bool useGpu,
                                  std::vector<PixelGpuRecord>& gpuRecords, std::vector<PixelGpuUrbanRecord>& gpuUrban) -> TileCounts {
        long long invalidInput = 0, invalidType = 0, waterPixels = 0, nightPixels = 0, opticalPixels = 0, thermalPixels = 0,
                  thermalFailed = 0, microwavePixels = 0, microwaveFailed = 0, microwaveAngleExceed = 0,
                  radarPixels = 0, radarFailed = 0, radarAngleExceed = 0,
                  solarFailed = 0, structuredPixels = 0, urbanPixels = 0, urbanInvalid = 0, conePixels = 0;
        const std::size_t tileWidth = columnEnd - columnStart;
        #pragma omp parallel for schedule(dynamic, 4) reduction(+:invalidInput, invalidType, waterPixels, nightPixels, opticalPixels, thermalPixels, thermalFailed, microwavePixels, microwaveFailed, microwaveAngleExceed, radarPixels, radarFailed, radarAngleExceed, solarFailed, structuredPixels, urbanPixels, urbanInvalid, conePixels)
        for (int row = rowStart; row < rowEnd; ++row) {
            if (errorsImaging.failed()) continue;
            try {
            for (int column = columnStart; column < columnEnd; ++column) {
                try {
                const size_t pixel = static_cast<size_t>(row) * grid.width + column;
                const auto* entry = classes.find(type[pixel]);
                if (!entry) { ++invalidType; continue; }
                const float viewZenith = vza[pixel], viewAzimuth = vaa[pixel];
                float leafArea = imagingLai[pixel];  // analysed LAI when the assimilation controls it
                // FIX(2026-11-24 M1): water / fill pixels do not use LAI, so an invalid value there is no input error.
                if (entry->surface != SurfaceKind::Vegetation && !validLai(leafArea)) leafArea = 0.0f;
                // 2026-12-15：水体不带冠层。常数 LAI 或岸线混合 LAI 在水体上为正时，CPU 光学直接取水体光谱、GPU 却在水面上
                // 叠一层叶片反射/透射为 0 的冠层（差一个量级）；在这里统一置 0，光学、热红外的 CPU/GPU 路径都按无冠层水面。
                if (entry->surface == SurfaceKind::Water) leafArea = 0.0f;
                if (!image::validPixelLocation(latitude[pixel], longitude[pixel]) || !std::isfinite(viewZenith) || viewZenith < 0 || viewZenith >= 90 || !std::isfinite(viewAzimuth) ||
                    viewAzimuth < -360 || viewAzimuth > 360 || !validLai(leafArea)) { ++invalidInput; continue; }
                // 2026-12-08 公式统一（规范 §1.20）：SPA 折射；EB 时 p、T 取过境时刻的气象强迫（与 EB 过境节点同一太阳），
                // RT 没有气象时 solarPosition 取 1013.25 hPa、15 °C。
                const auto ebForcingAt = [&](size_t band) {
                    return eb && band < ebProducts.forcing.size() && pixel < ebProducts.forcing[band].size()
                        ? static_cast<double>(ebProducts.forcing[band][pixel]) : std::numeric_limits<double>::quiet_NaN();
                };
                const Sun sun = solarPosition(overpass, latitude[pixel], longitude[pixel], dem[pixel], ebForcingAt(kPixelEbPressureBand),
                                              ebForcingAt(kPixelEbAirTemperatureBand) - 273.15);
                // 2026-12-15 微波海面风速：显式给出 waterWindMs 时用配置值；否则 EB 取过境 ERA5 风速，RT 取缺省 4 m s⁻¹。
                const auto waterWindAt = [&](bool explicitWind, double configured) {
                    if (explicitWind) return configured;
                    const double w = ebForcingAt(kPixelEbWindBand);
                    return std::isfinite(w) && w >= 0.0 && w <= 60.0 ? w : configured;
                };
                if (!sun.ok) { ++solarFailed; continue; }
                const double sza = sun.zenith, saa = sun.azimuth;
                solar[0][pixel] = static_cast<float>(sza);
                solar[1][pixel] = static_cast<float>(saa);
                const double view = std::min<double>(viewZenith, 89.9);
                // Terrain-relative thermal geometry is handled by thermalSceneAt (thermal_view.cpp); the optical
                // reflectance keeps the horizontal geometry. (The former duplicate facet block here was unused.)
                // VAA convention (README): azimuth of the direction from the pixel to the sensor, degrees clockwise
                // from north, the same convention as the SPA solar azimuth; VAA = SAA is the hotspot.
                const double relative = std::fmod(viewAzimuth - saa, 360.0);
                const int code = static_cast<int>(std::lround(type[pixel]));
                const bool waterOrFill = entry->surface != SurfaceKind::Vegetation;
                // 垄行 / 树冠（2026-12-06）：有叶的平地植被像元按该地类的冠层结构成像。节点几何每个像元只建一次，
                // 光学各波段与热红外共用；垄行的半球间隙取查找表。其余像元 structure 为空，走原有的均质冠层路径。
                const CanopyStructure* structure = !waterOrFill && leafArea > 0.0f &&
                        canopyStructures[code].structured()
                    ? &canopyStructures[code] : nullptr;
                CanopyNodes structureNodes;
                if (structure && structure->structured()) {
                    const auto table = rowTables.find(code);
                    structureNodes = structuredNodes(*structure, leafArea, table != rowTables.end() ? &table->second : nullptr);
                    ++structuredPixels;
                }
                // 城市（2026-12-06，T4）：建筑参数（地类值或逐像元栅格）、街道植被（LAI 与该地类的冠层结构）、视角因子。
                const UrbanSpec* urban = !waterOrFill ? urbanSpecs[code] : nullptr;
                UrbanBuilding building;
                UrbanCanopy urbanCanopy;
                UrbanExchange pixelExchange;
                const UrbanExchange* urbanExchange = nullptr;
                std::array<double, kUrbanComponents> urbanTemperatures{};
                if (urban) {
                    building = urban->building;
                    const int index = urbanOverride[code];
                    if (index >= 0) {
                        double* values[] = {&building.length, &building.width, &building.height, &building.density, &building.azimuth};
                        for (int k = 0; k < 5; ++k)
                            if (!urbanRasters[index][k].empty() && std::isfinite(urbanRasters[index][k][pixel]))
                                *values[k] = urbanRasters[index][k][pixel];
                    }
                    if (!building.valid()) {
                        urban = nullptr;  // 无效的逐像元建筑参数：该像元按原模型
                        ++urbanInvalid;
                    } else {
                        urbanCanopy.lai = leafArea;
                        urbanCanopy.hotspot = entry->canopy.hotspot;
                        urbanCanopy.structure = structure;
                        urbanCanopy.nodes = structure ? &structureNodes : nullptr;
                        const auto cached = urbanExchanges.find(code);
                        if (cached != urbanExchanges.end()) urbanExchange = &cached->second;
                        else if (!building.empty()) { pixelExchange = urbanWallExchange(building, 0.0); urbanExchange = &pixelExchange; }
                        // 8 组分温度：temperature.urban 给出的值优先，其余由 4 组分映射。
                        // 只开光学（needComponents 为假）时 components 为空，按 NaN 兜底避免越界崩溃。
                        const auto componentAt = [&](int k) -> double {
                            return components[k].size() == pixels ? static_cast<double>(components[k][pixel]) : kNaN;
                        };
                        const std::array<double, 4> four{componentAt(0), componentAt(1), componentAt(2), componentAt(3)};
                        urbanTemperatures = urbanFromFour(four);
                        for (int k = 0; k < kUrbanComponents; ++k)
                            if (!urbanTemperatureInput[k].empty() && std::isfinite(urbanTemperatureInput[k][pixel]))
                                urbanTemperatures[k] = urbanTemperatureInput[k][pixel];
                        // 能量平衡（T5）：城市能量平衡的 8 组分解优先（反演 / 同化替换了 4 组分时仍以替换后的映射为准）。
                        if (eb && !assimilationRan && !(lsctInversion && inversionRan) && !ebProducts.urbanComponents.empty() &&
                            std::isfinite(ebProducts.urbanComponents[0][pixel]))
                            for (int k = 0; k < kUrbanComponents; ++k) urbanTemperatures[k] = ebProducts.urbanComponents[k][pixel];
                        for (int k = 0; k < kUrbanComponents; ++k) urbanBands[k][pixel] = static_cast<float>(urbanTemperatures[k]);
                        ++urbanPixels;
                    }
                }
                // 统计锥复合地形（T3b）：该地类有锥时，光学与热红外按 terrain_cones（冠层结构取地类的垄行 / 树冠，否则均质）。
                const ConeTerrain* cone = !waterOrFill && !urban ? coneTerrains[code] : nullptr;
                const CanopyStructure* coneStructure = cone && structure && structure->structured() ? structure : nullptr;
                const RowHemisphere* coneTable = nullptr;
                if (coneStructure && coneStructure->kind == CanopyKind::Row)
                    if (const auto table = rowTables.find(code); table != rowTables.end()) coneTable = &table->second;
                if (cone) ++conePixels;
                // GPU 成像（均质冠层像元）：本像元的输入写进记录，物理在分块末尾一次 dispatch；其余路径照常在 CPU 上算。
                const size_t recordIndex = static_cast<size_t>(row - rowStart) * tileWidth + (column - columnStart);
                // 每类像元交给对应的管线；该管线不可用（编译失败或超时）时留在 CPU。
                const bool gpuPath = cone ? coneSlotOf[code] >= 0 : urban ? gpuUrbanOk : (!structure || gpuStructuredOk);
                PixelGpuRecord* record = useGpu && gpuPath ? &gpuRecords[recordIndex] : nullptr;
                if (record) {
                    // bit3：垄行 / 树冠（GPU 上按结构化闭合，垄行半球间隙查同一张表）；bit4：城市（附加数据在 gpuUrban 同下标）；
                    // bit5：统计锥（锥群表槽在地类结构的 coneSlot）。
                    record->flags = (structure ? 8u : 0u) | (urban ? 16u : 0u) | (cone ? 32u : 0u);
                    if (urban) {
                        PixelGpuUrbanRecord& u = gpuUrban[recordIndex];
                        u.length = static_cast<float>(building.length);
                        u.width = static_cast<float>(building.width);
                        u.height = static_cast<float>(building.height);
                        u.density = static_cast<float>(building.density);
                        u.azimuth = static_cast<float>(building.azimuth);
                        u.exchangeSlot = urbanExchange && urbanExchange != &pixelExchange ? urbanExchangeSlot[code] : -1;
                        for (int k = 0; k < kUrbanComponents; ++k) u.temperatures[k] = static_cast<float>(urbanTemperatures[k]);
                    }
                    record->classSlot = code;
                    record->lai = leafArea;
                    record->sza = static_cast<float>(sza);
                    record->saa = static_cast<float>(saa);
                    record->vza = viewZenith;
                    record->vaa = viewAzimuth;
                    // 局地坡面（单坡 / DEM 面元；平地或统计锥为 NaN）：热红外的局地几何与垄行 / 树冠光学的坡面闭合共用。
                    const bool tilted = (terrainFields.mode == TerrainRadiation::Facet || terrainFields.mode == TerrainRadiation::Single) &&
                        terrainFields.slope && !terrainFields.slope->empty() && terrainFields.aspect && !terrainFields.aspect->empty();
                    record->slope = tilted ? (*terrainFields.slope)[pixel] : std::numeric_limits<float>::quiet_NaN();
                    record->aspect = tilted ? (*terrainFields.aspect)[pixel] : std::numeric_limits<float>::quiet_NaN();
                }

                if (config.opticalEnabled) {
                    const float moisture = soilMoisture[pixel];
                    // 2026-12-06（T3）：地形上的垄行 / 树冠按坡面局地几何（与热红外相同的局地视角）求光学反射率；
                    // 面元背向传感器时光学记为空值。均质冠层与平地像元保持原路径（逐位不变）。
                    ThermalScene opticalScene;
                    bool terrainOptical = false, opticalVisible = true;
                    if (cone) {
                        // T3b：统计锥复合地形（全部冠层类型，均质也走这里）。
                        terrainOptical = true;
                        opticalScene.sza = sza;
                        opticalScene.saa = saa;
                        opticalScene.vza = viewZenith;
                        opticalScene.vaa = viewAzimuth;
                        opticalScene.hotspot = entry->canopy.hotspot;
                        opticalScene.structure = coneStructure;
                        opticalScene.cones = cone;
                        opticalScene.rowTable = coneTable;
                    } else if (structure && !urban && config.terrainRadiation != TerrainRadiation::None &&
                               config.terrainRadiation != TerrainRadiation::Cones) {
                        terrainOptical = true;
                        opticalVisible = thermalSceneAt(terrainFields, pixel, sza, saa, viewZenith, viewAzimuth, opticalScene);
                        opticalScene.hotspot = entry->canopy.hotspot;
                        opticalScene.structure = structure;
                        opticalScene.structureNodes = &structureNodes;
                    }
                    // 光学：填充类跳过；水体在 nonVegetationSpectra 开启时按水体物理光谱成像（否则跳过）；
                    // 太阳在地平线以下的像元光学记为空值；土壤像元须有有效含水量。
                    const bool isFill = entry->surface == SurfaceKind::Fill;
                    const bool isWater = entry->surface == SurfaceKind::Water;
                    const bool skipOpticalWater = isWater && !config.nonVegetationSpectra && classGroundBandReflectance[code].empty();
                    if (isFill || skipOpticalWater) ++waterPixels;
                    else if (sza >= 90) ++nightPixels;
                    else if (isWater || entry->groundKind == GroundKind::Flat || std::isfinite(moisture)) {
                        const bool hasClassSpectrum = !classGroundBandReflectance[code].empty();
                        const int leafCode = isWater ? -1 : leafSpectrumKey(pixel, code);
                        const int leafSlot = record && leafCode >= 0 && leafCode < static_cast<int>(leafSlotOf.size()) ? leafSlotOf[leafCode] : -1;
                        // 2026-12-26：surface.soilAlbedo 的分档光谱；没给或该像元无效时两个指针都为空，照旧。
                        const bool soilGround = !isWater && entry->groundKind == GroundKind::Soil;
                        const auto* albedoClass = soilGround && hasClassSpectrum ? groundAlbedo.classBandValues(pixel, code) : nullptr;
                        const auto* albedoTable = soilGround && !hasClassSpectrum ? groundAlbedo.soilBandTable(pixel) : nullptr;
                        const auto* albedoSoil = albedoTable && !(*albedoTable)[moistureStep(moisture)].empty()
                            ? &(*albedoTable)[moistureStep(moisture)] : nullptr;
                        const auto* albedoBands = albedoClass ? albedoClass : albedoSoil;
                        const auto slotIn = [](const std::map<std::pair<int, int>, int>& slots, int first, int second) {
                            const auto found = slots.find({first, second});
                            return found != slots.end() ? found->second : -1;
                        };
                        const int soilSlot = albedoClass ? slotIn(albedoClassSlotOf, code, groundAlbedo.levelAt(pixel))
                            : albedoSoil ? slotIn(albedoSoilSlotOf, groundAlbedo.levelAt(pixel), moistureStep(moisture))
                            : hasClassSpectrum ? classGroundSlotOf[code]
                            : (entry->groundKind == GroundKind::Flat ? -1 : soilSlotOf[moistureStep(moisture)]);
                        const bool homSlopeOptical = !isWater && !urban && !cone && !structure && config.opticalTerrainSlope &&
                            (terrainFields.mode == TerrainRadiation::Single || terrainFields.mode == TerrainRadiation::Facet) &&
                            terrainFields.slope && !terrainFields.slope->empty() &&
                            terrainFields.aspect && !terrainFields.aspect->empty();
                        // 直/散分配比例：与波段无关，每像元算一次。
                        double diffuse = eb && std::isfinite(ebProducts.diffuseFraction[pixel])
                            ? ebProducts.diffuseFraction[pixel] : config.diffuseFraction;
                        if (!(diffuse >= 0.0 && diffuse <= 1.0))
                            diffuse = requestedDiffuseFraction(
                                eb && std::isfinite(ebProducts.forcing[kPixelEbShortwaveBand][pixel])
                                    ? ebProducts.forcing[kPixelEbShortwaveBand][pixel] : 0.0,
                                sza, config.diffuseFraction, dayOfYear);
                        const bool gpuReady = record && (isWater || leafSlot >= 0) &&
                            (entry->groundKind == GroundKind::Flat || isWater || soilSlot >= 0);
                        if (gpuReady) {
                            record->flags |= 1u;
                            if (homSlopeOptical) record->flags |= 64u;
                            record->leafSlot = leafSlot;
                            record->soilSlot = soilSlot;
                            record->diffuse = static_cast<float>(diffuse);
                            ++opticalPixels;
                        } else
                        try {
                            const auto* leafRPtr = isWater ? nullptr : &leafBandReflectance.at(leafCode);
                            const auto* leafTPtr = isWater ? nullptr : &leafBandTransmittance.at(leafCode);
                            // 均质冠层（平地或坡面）：与波段无关的几何与散射系数每像元只算一次（高光谱 10–20× 提速，与 GPU 单源同构）。
                            const bool useHomPre = !isWater && !urban && !terrainOptical && !structure;
                            pxd::PxOpticalPre homPre{};
                            if (useHomPre) {
                                homPre = homSlopeOptical
                                    ? pxd::px_opticalPrepareSlope(leafArea, entry->canopy.hotspot, sza, saa, viewZenith, viewAzimuth,
                                                                  (*terrainFields.slope)[pixel], (*terrainFields.aspect)[pixel], diffuse, sza < 90.0)
                                    : pxd::px_opticalPrepare(leafArea, entry->canopy.hotspot, sza, saa, view, viewAzimuth, diffuse, sza < 90.0);
                            }
                            physical_flow::forBands(config.opticalBands.size(), [&](size_t band) {
                                double ground, lr = 0.0, lt = 0.0, reflectance;
                                const auto prepareBand = [&] {
                                    ground = albedoBands ? (*albedoBands)[band]
                                        : hasClassSpectrum ? classGroundBandReflectance[code][band]
                                        : (entry->groundKind == GroundKind::Flat ? static_cast<double>(entry->groundReflectance)
                                                                                 : soilBandReflectance[moistureStep(moisture)][band]);
                                    if (!isWater) {
                                        lr = (*leafRPtr)[band];
                                        lt = std::min((*leafTPtr)[band], 1.0 - lr);
                                    }
                                };
                                const auto transport = [&] {
                                    reflectance = isWater ? ground : urban
                                        ? urbanReflectance(building, urbanCanopy,
                                                           UrbanSpec::at(urban->roofReflectance, band, config.opticalBands.size(), urbanRoofBands, 0.2),
                                                           UrbanSpec::at(urban->wallReflectance, band, config.opticalBands.size(), urbanWallBands, 0.25),
                                                           UrbanSpec::at(urban->streetReflectance, band, config.opticalBands.size(), ground),
                                                           lr, lt, view, viewAzimuth, sza, saa, diffuse, sza < 90.0, urbanExchange)
                                        : terrainOptical
                                        ? (!opticalVisible ? std::numeric_limits<double>::quiet_NaN()
                                           : cone ? coneSceneReflectance(opticalScene, leafArea, lr, lt, ground, diffuse, sza < 90.0)
                                                  : structuredTerrainReflectance(opticalScene, leafArea, lr, lt, ground, diffuse, sza < 90.0))
                                        : structure
                                        ? structuredReflectance(*structure, structureNodes, leafArea, entry->canopy.hotspot, lr, lt,
                                                                ground, view, viewAzimuth, sza, saa, diffuse, sza < 90.0)
                                        : (!homPre.facing ? std::numeric_limits<double>::quiet_NaN()
                                                          : pxd::px_opticalBand(homPre, lr, lt, ground));
                                };
                                physical_flow::runTransfer(prepareBand, transport, [&] { optical[band][pixel] = static_cast<float>(reflectance); });
                            });
                            // 2026-12-15：坡面背向传感器（!facing）或地形不可见的像元光学为 NaN，不计入有效光学像元。
                            if (config.opticalBands.empty() || std::isfinite(optical[0][pixel])) ++opticalPixels;
                        } catch (const std::exception&) { for (auto& band : optical) band[pixel] = kNaN; ++invalidInput; }
                    } else ++invalidInput;
                }

                // 被动微波：Mironov 介电 → Fresnel → Q/H/N 粗糙度 → τ–ω 植被辐射传输（全波段模型能力，独立于光学/热红外 GPU 路径）。
                // 放在热红外之前，避免热红外 GPU / 城市分支的 continue 跳过微波计算。
                if (config.microwaveEnabled && entry->surface != SurfaceKind::Fill) {
                    const auto meanTemp = [](double a, double b) -> double {
                        const bool fa = std::isfinite(a), fb = std::isfinite(b);
                        if (fa && fb) return 0.5 * (a + b);
                        return fa ? a : (fb ? b : std::numeric_limits<double>::quiet_NaN());
                    };
                    const double ts = meanTemp(components[0][pixel], components[1][pixel]);
                    const double tc = meanTemp(components[2][pixel], components[3][pixel]);
                    if (viewZenith > kMicrowaveMaxIncidenceDeg) {
                        ++microwaveAngleExceed;
                        ++microwaveFailed;
                    } else if (entry->surface == SurfaceKind::Water) {
                        // 开阔水面/海面：有有效温度时按盐水 Debye + 风浪几何光学粗糙面 + 白冠计算，无温度（如 PixelEB）时记为空值跳过。
                        if (std::isfinite(ts)) {
                            const double wind = waterWindAt(config.microwaveWaterWindGiven, config.microwaveWaterWindMs);
                            const auto atmSample = [&](size_t b) { return mwAtmosphere[b].at(viewZenith); };
                            bool okAll = true;
                            physical_flow::forBands(config.microwaveBands.size(), [&](size_t b) {
                                const auto r = microwaveWaterForward(ts, viewZenith, config.microwaveBands[b].frequencyGHz,
                                                                     wind, config.microwaveWaterSalinityPsu);
                                if (r.ok) {
                                    mwBrightness[2 * b][pixel] = static_cast<float>(r.tbH);
                                    mwBrightness[2 * b + 1][pixel] = static_cast<float>(r.tbV);
                                    mwEmissivity[2 * b][pixel] = static_cast<float>(r.emissivityH);
                                    mwEmissivity[2 * b + 1][pixel] = static_cast<float>(r.emissivityV);
                                    if (!mwAtmosphere.empty()) {
                                        const auto s = atmSample(b);
                                        mwToa[2 * b][pixel] = static_cast<float>(microwaveToaBrightness(r.tbH, r.emissivityH, 1.0, s));
                                        mwToa[2 * b + 1][pixel] = static_cast<float>(microwaveToaBrightness(r.tbV, r.emissivityV, 1.0, s));
                                    }
                                } else {
                                    mwBrightness[2 * b][pixel] = mwBrightness[2 * b + 1][pixel] = kNaN;
                                    mwEmissivity[2 * b][pixel] = mwEmissivity[2 * b + 1][pixel] = kNaN;
                                    okAll = false;
                                }
                            });
                            if (okAll) ++microwavePixels; else ++microwaveFailed;
                        }
                    } else {
                        const double pixelMoisture = std::isfinite(soilMoisture[pixel])
                            ? static_cast<double>(soilMoisture[pixel])
                            : static_cast<double>(classes.defaultSoilMoisture);
                        const double pixelClay = !mwClayRaster.empty() && std::isfinite(mwClayRaster[pixel])
                            ? static_cast<double>(mwClayRaster[pixel]) : std::numeric_limits<double>::quiet_NaN();
                        const double pixelRms = !mwRmsRaster.empty() && std::isfinite(mwRmsRaster[pixel])
                            ? static_cast<double>(mwRmsRaster[pixel]) : std::numeric_limits<double>::quiet_NaN();
                        const double pixelCorr = !mwCorrRaster.empty() && std::isfinite(mwCorrRaster[pixel])
                            ? static_cast<double>(mwCorrRaster[pixel]) : std::numeric_limits<double>::quiet_NaN();
                        bool okAll = true;
                        physical_flow::forBands(config.microwaveBands.size(), [&](size_t b) {
                            const auto& mb = config.microwaveBands[b];
                            const double clay = mb.clayOverride ? mb.clayFraction : (std::isfinite(pixelClay) ? pixelClay : mb.clayFraction);
                            const double rms = mb.rmsOverride ? mb.roughnessRmsMm : (std::isfinite(pixelRms) ? pixelRms : mb.roughnessRmsMm);
                            const double corr = mb.corrOverride ? mb.correlationLengthMm : (std::isfinite(pixelCorr) ? pixelCorr : mb.correlationLengthMm);
                            const auto r = microwaveForward(pixelMoisture, ts, tc, static_cast<double>(leafArea), viewZenith,
                                                            mb.frequencyGHz, clay, rms, corr, mb.omega, mb.bFactor, mb.vwcPerLai, mb.maxVwc, mb.qOverride);
                            if (r.ok) {
                                mwBrightness[2 * b][pixel] = static_cast<float>(r.tbH);
                                mwBrightness[2 * b + 1][pixel] = static_cast<float>(r.tbV);
                                mwEmissivity[2 * b][pixel] = static_cast<float>(r.emissivityH);
                                mwEmissivity[2 * b + 1][pixel] = static_cast<float>(r.emissivityV);
                                if (!mwAtmosphere.empty()) {
                                    const auto s = mwAtmosphere[b].at(viewZenith);
                                    mwToa[2 * b][pixel] = static_cast<float>(
                                        microwaveToaBrightness(r.tbH, r.emissivityH, r.canopyTransmissivity, s));
                                    mwToa[2 * b + 1][pixel] = static_cast<float>(
                                        microwaveToaBrightness(r.tbV, r.emissivityV, r.canopyTransmissivity, s));
                                }
                            } else {
                                mwBrightness[2 * b][pixel] = mwBrightness[2 * b + 1][pixel] = kNaN;
                                mwEmissivity[2 * b][pixel] = mwEmissivity[2 * b + 1][pixel] = kNaN;
                                okAll = false;
                            }
                        });
                        if (okAll) ++microwavePixels; else ++microwaveFailed;
                    }
                }

                // 主动微波 SAR：Oh (2004) 裸土 + Water Cloud 植被 + Bragg 水体（配置级全波段能力，独立于 GPU 路径）。
                if (config.radarEnabled && entry->surface != SurfaceKind::Fill) {
                    double localIncDeg = viewZenith;
                    bool radarShadow = false;
                    if (terrainFields.slope && !terrainFields.slope->empty() &&
                        terrainFields.aspect && !terrainFields.aspect->empty()) {
                        const float slp = (*terrainFields.slope)[pixel];
                        const float asp = (*terrainFields.aspect)[pixel];
                        if (std::isfinite(slp) && std::isfinite(asp) && slp > 0.0f) {
                            const double aRad = static_cast<double>(slp) * (kPi / 180.0);
                            const double vRad = viewZenith * (kPi / 180.0);
                            const double dPhi = (viewAzimuth - static_cast<double>(asp)) * (kPi / 180.0);
                            const double cosLoc = std::cos(vRad) * std::cos(aRad) +
                                                  std::sin(vRad) * std::sin(aRad) * std::cos(dPhi);
                            if (cosLoc <= 0.0) radarShadow = true;
                            else localIncDeg = std::acos(std::clamp(cosLoc, -1.0, 1.0)) * (180.0 / kPi);
                        }
                    }
                    if (radarShadow || localIncDeg > kRadarMaxIncidenceDeg) {
                        ++radarAngleExceed;
                        ++radarFailed;
                    } else {
                        const double pixelMoisture = std::isfinite(soilMoisture[pixel])
                            ? static_cast<double>(soilMoisture[pixel])
                            : static_cast<double>(classes.defaultSoilMoisture);
                        const double pixelRms = !radarRmsRaster.empty() && std::isfinite(radarRmsRaster[pixel])
                            ? static_cast<double>(radarRmsRaster[pixel]) : std::numeric_limits<double>::quiet_NaN();
                        // 水温与被动微波同一取法：土壤（水面）受光/阴影组分均值；无效时 293.15 K。
                        double waterTempK = 293.15;
                        if (components.size() >= 2 && components[0].size() > pixel && components[1].size() > pixel) {
                            const float a = components[0][pixel], c = components[1][pixel];
                            const bool fa = std::isfinite(a), fc = std::isfinite(c);
                            const double t = fa && fc ? 0.5 * (static_cast<double>(a) + c) : (fa ? a : (fc ? c : kNaN));
                            if (std::isfinite(t) && t >= 250.0 && t <= 350.0) waterTempK = t;
                        }
                        bool okAll = true;
                        physical_flow::forBands(config.radarBands.size(), [&](size_t b) {
                            const auto& rb = config.radarBands[b];
                            const double rms = rb.rmsOverride ? rb.roughnessRmsMm
                                : (std::isfinite(pixelRms) ? pixelRms : rb.roughnessRmsMm);
                            RadarSigma r;
                            if (entry->surface == SurfaceKind::Water) {
                                r = radarWaterSurface(rb.frequencyGHz, waterTempK, localIncDeg,
                                                      waterWindAt(rb.windOverride, rb.waterWindMs), false,
                                                      config.radarWaterSalinityPsu);
                            } else if (urban) {
                                // 城市/不透水面：混凝土复介电表面 + 街谷二面角增强，如有绿化 LAI 则叠加上层 WCM 冠层。
                                r = radarUrbanForward(static_cast<double>(leafArea), localIncDeg, rb.frequencyGHz, rms,
                                                      rb.wcmACo, rb.wcmACross, rb.wcmB, rb.vwcPerLai, rb.maxVwc);
                            } else {
                                r = radarLandForward(pixelMoisture, static_cast<double>(leafArea), localIncDeg,
                                                     rb.frequencyGHz, rms, rb.wcmACo, rb.wcmACross, rb.wcmB,
                                                     rb.vwcPerLai, rb.maxVwc);
                            }
                            if (r.ok) {
                                double vv = r.vv, vh = r.vh, hh = r.hh;
                                if (config.radarLooks > 0) {
                                    const std::uint64_t baseSeed = (static_cast<std::uint64_t>(pixel) << 16U) ^
                                                                   (static_cast<std::uint64_t>(b) * 0x9e3779b97f4a7c15ULL);
                                    vv *= radarSpeckleFactor(config.radarLooks, baseSeed + 1ULL);
                                    vh *= radarSpeckleFactor(config.radarLooks, baseSeed + 2ULL);
                                    hh *= radarSpeckleFactor(config.radarLooks, baseSeed + 3ULL);
                                }
                                sarBackscatterDb[3 * b][pixel] = static_cast<float>(radarLinearToDb(vv));
                                sarBackscatterDb[3 * b + 1][pixel] = static_cast<float>(radarLinearToDb(vh));
                                sarBackscatterDb[3 * b + 2][pixel] = static_cast<float>(radarLinearToDb(hh));
                                if (!sarAtmosphere.empty()) {
                                    // 双程大气衰减：σ⁰_toa = Γ²·σ⁰（沿视线，Γ 取观测天顶角）。
                                    const double t2 = std::pow(sarAtmosphere[b].at(viewZenith).transmittance, 2.0);
                                    sarToaDb[3 * b][pixel] = static_cast<float>(radarLinearToDb(vv * t2));
                                    sarToaDb[3 * b + 1][pixel] = static_cast<float>(radarLinearToDb(vh * t2));
                                    sarToaDb[3 * b + 2][pixel] = static_cast<float>(radarLinearToDb(hh * t2));
                                }
                            } else {
                                sarBackscatterDb[3 * b][pixel] = kNaN;
                                sarBackscatterDb[3 * b + 1][pixel] = kNaN;
                                sarBackscatterDb[3 * b + 2][pixel] = kNaN;
                                okAll = false;
                            }
                        });
                        if (okAll) ++radarPixels; else ++radarFailed;
                    }
                }

                // 热红外：用与反演、同化共用的观测算子合成各波段亮温与发射率归一化表面温度；填充类不成像；
                // 地形面元背向传感器或求值失败（如组分温度缺失）计入 thermalFailed。
                if (config.thermalEnabled && entry->surface != SurfaceKind::Fill) {
                    if (urban && record) {
                        // GPU：城市 8 组分有效发射率与观测合成在 pixel_imaging.comp（pixel_urban.h，与 CPU 同一份源码）。
                        record->flags |= 2u;
                        record->skyT = static_cast<float>(skyTemperatureAt(pixel, viewZenith));
                        continue;
                    }
                    // CPU：四组分和城市共用观测提交。求值失败不读取未完成的波段，仍按原约定清空该像元。
                    std::vector<double> bandBrightness, bandSurface;
                    const auto publishThermal = [&](bool ok) {
                        physical_flow::forBands(config.thermalBands.size(), [&](size_t band) {
                            brightness[band][pixel] = ok ? static_cast<float>(bandBrightness[band]) : kNaN;
                            surfaceTemperature[band][pixel] = ok ? static_cast<float>(bandSurface[band]) : kNaN;
                        });
                    };
                    if (urban) {
                        // 城市（T4）：8 组分有效发射率（physics/urban）+ 反射天空，CPU 合成；太阳在地平线以下时光照并入阴影。
                        std::array<double, 8> weights{};
                        const bool ok = physical_flow::runTransfer(
                            [&] {
                                const double leafE = std::clamp(1.0 - entry->leaf.reflTir - entry->leaf.transTir, 0.01, 1.0);
                                const double streetE = urban->streetEmissivity > 0.0 ? urban->streetEmissivity
                                    : std::clamp(static_cast<double>(entry->ground.emissivity), 0.01, 1.0);
                                weights = urbanThermalWeights(building, urbanCanopy, leafE, streetE, urban->wallEmissivity,
                                                              urban->roofEmissivity, viewZenith, viewAzimuth, std::min(sza, 89.0), saa, urbanExchange);
                                if (!(sza < 90.0))
                                    for (int k = 0; k < 8; k += 2) { weights[k + 1] += weights[k]; weights[k] = 0.0; }
                            },
                            [&] {
                                const double skyT = skyTemperatureAt(pixel, viewZenith);
                                return urbanThermalPixel(weights, urbanTemperatures, thermalWavelengths, skyT, bandBrightness, bandSurface);
                            },
                            [&] { publishThermal(true); });
                        if (ok) ++thermalPixels;
                        else { publishThermal(false); ++thermalFailed; }
                        continue;
                    }
                    // Shared observation operator (app/thermal_view.cpp): the assimilation evaluates exactly this code on
                    // dual numbers, so a simulated image and the analysis operator can never drift apart. Facet slope
                    // geometry is handled inside thermalSceneAt / thermalPixel; cone terrain through scene.cones.
                    // Physical value: wetter soil emits more, so the radiance synthesis uses the water-content value.
                    const double pixelMoisture = std::isfinite(soilMoisture[pixel])
                        ? static_cast<double>(soilMoisture[pixel])
                        : static_cast<double>(classes.defaultSoilMoisture);
                    const std::array<double, 4> temperatures{components[0][pixel], components[1][pixel],
                                                             components[2][pixel], components[3][pixel]};
                    if (record) {
                        // GPU：局地几何（thermalSceneAt）、材料（setThermalMaterial）、权重与观测合成都在 pixel_imaging.comp。
                        record->flags |= 2u;
                        record->moisture = static_cast<float>(pixelMoisture);
                        record->skyT = static_cast<float>(skyTemperatureAt(pixel, viewZenith));
                        // 2026-12-20：逐像元土壤干端发射率（NaN = 地类值；pixel_imaging.comp 用 reserved 字段）。
                        record->reserved = static_cast<float>(pixelSoilDryAt(soilDryField, pixel));
                        for (int k = 0; k < 4; ++k) record->t[k] = static_cast<float>(temperatures[k]);
                        continue;
                    }
                    ThermalScene scene;
                    if (!thermalSceneAt(terrainFields, pixel, sza, saa, viewZenith, viewAzimuth, scene)) { ++thermalFailed; continue; }
                    const bool ok = physical_flow::runTransfer(
                        [&] {
                            setThermalMaterial(scene, config, *entry, soilEmissivityTables, code, pixelSoilDryAt(soilDryField, pixel));
                            if (structure) {
                                scene.structure = structure;
                                scene.structureNodes = &structureNodes;
                            }
                            if (cone) {
                                scene.structure = coneStructure;
                                scene.structureNodes = nullptr;
                                scene.cones = cone;
                                scene.rowTable = coneTable;
                            }
                            scene.skyTemperature = skyTemperatureAt(pixel, viewZenith);
                        },
                        [&] {
                            return thermalPixel<double>(scene, temperatures, static_cast<double>(leafArea), pixelMoisture, thermalWavelengths,
                                                        bandBrightness, bandSurface);
                        },
                        [&] { publishThermal(true); });
                    if (ok) ++thermalPixels;
                    else { publishThermal(false); ++thermalFailed; }
                }
                } catch (...) {
                    // 2026-12-01 健壮优先：单个像元成像抛异常只让该像元的光学/热红外值为空，其余像元照常成像。
                    // Robust-first: a throwing pixel is blanked, the others are still imaged.
                    errorsImaging.tolerate();
                    const size_t bad = static_cast<size_t>(row) * grid.width + column;
                    if (useGpu) gpuRecords[static_cast<size_t>(row - rowStart) * tileWidth + (column - columnStart)].flags = 0u;
                    for (auto& band : optical) if (!band.empty()) band[bad] = kNaN;
                    for (auto& band : brightness) if (!band.empty()) band[bad] = kNaN;
                    for (auto& band : surfaceTemperature) if (!band.empty()) band[bad] = kNaN;
                    for (auto& band : mwBrightness) if (!band.empty()) band[bad] = kNaN;
                    for (auto& band : mwEmissivity) if (!band.empty()) band[bad] = kNaN;
                    for (auto& band : sarBackscatterDb) if (!band.empty()) band[bad] = kNaN;
                    for (auto& band : mwToa) if (!band.empty()) band[bad] = kNaN;
                    for (auto& band : sarToaDb) if (!band.empty()) band[bad] = kNaN;
                    ++invalidInput;
                }
            }
            if (columnEnd == endColumn) {
                const int done = std::min(++rowsDone, rowCount);
                if (isMainThread() && done >= progressMark + std::max(1, rowCount / 40) && (progressMark = done, true)) progress(imageStart + imageSpan * done / rowCount, "逐像元成像");
            }
            } catch (...) { errorsImaging.capture(); }
        }
        errorsImaging.rethrow("逐像元成像");
        return {invalidInput, invalidType, waterPixels, nightPixels, opticalPixels, thermalPixels, thermalFailed,
                microwavePixels, microwaveFailed, microwaveAngleExceed,
                radarPixels, radarFailed, radarAngleExceed,
                solarFailed, structuredPixels, urbanPixels, urbanInvalid, conePixels, 0};
    };
    const auto observeGpuTile = [&](int rowStart, int columnStart, size_t tileWidth, const std::vector<PixelGpuRecord>& gpuRecords,
                                    const PixelGpuOutput& result, TileCounts& counts) {
        const size_t records = gpuRecords.size();
        for (size_t i = 0; i < records; ++i) {
            const std::uint32_t flags = gpuRecords[i].flags & 3u;  // bit3（结构化冠层）只是 GPU 内部的分支标志
            if (!flags) continue;
            ++counts.gpuPixels;
            const size_t pixel = static_cast<size_t>(rowStart + i / tileWidth) * grid.width + columnStart + i % tileWidth;
            if (flags & 1u) {
                physical_flow::forBands(optical.size(), [&](size_t band) { optical[band][pixel] = result.optical[band * records + i]; });
                // 2026-12-15：记录时已计入 opticalPixels；坡面背向传感器（!facing）的像元 GPU 结果为 NaN，事后扣除（与 CPU 口径一致）。
                if (!optical.empty() && !std::isfinite(optical[0][pixel]) && counts.opticalPixels > 0) --counts.opticalPixels;
            }
            if (flags & 2u) {
                if (result.status[i] & 2u) {
                    physical_flow::forBands(brightness.size(), [&](size_t band) {
                        brightness[band][pixel] = result.brightness[band * records + i];
                        surfaceTemperature[band][pixel] = result.surface[band * records + i];
                    });
                    ++counts.thermalPixels;
                } else {
                    for (size_t band = 0; band < brightness.size(); ++band) brightness[band][pixel] = surfaceTemperature[band][pixel] = kNaN;
                    ++counts.thermalFailed;
                }
            }
        }
    };
    const auto processTile = [&](long long tile, bool useGpu) -> TileCounts {
        const int rowStart = startRow + static_cast<int>(tile / tileColumns) * rowsPerTile;
        const int columnStart = startColumn + static_cast<int>(tile % tileColumns) * columnsPerTile;
        const int rowEnd = rowStart + std::min(rowsPerTile, endRow - rowStart);
        const int columnEnd = columnStart + std::min(columnsPerTile, endColumn - columnStart);
        const std::size_t tileWidth = columnEnd - columnStart;
        std::vector<PixelGpuRecord> gpuRecords(useGpu ? tileWidth * (rowEnd - rowStart) : 0);
        std::vector<PixelGpuUrbanRecord> gpuUrban(useGpu && !urbanClasses.empty() ? gpuRecords.size() : 0);
        if (!useGpu) return populateTile(rowStart, rowEnd, columnStart, columnEnd, false, gpuRecords, gpuUrban);

        // GPU 传输失败时不发布记录或归并计数，调用方改用 CPU 重做本分块。
        TileCounts counts;
        PixelGpuOutput result;
        physical_flow::runTransfer(
            [&] { counts = populateTile(rowStart, rowEnd, columnStart, columnEnd, true, gpuRecords, gpuUrban); },
            [&] {
                try {
                    const auto renderStart = std::chrono::steady_clock::now();
                    gpuImaging->render(gpuRecords, gpuUrban, result);
                    gpuRenderSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - renderStart).count();
                } catch (const std::exception& error) {
                    throw GpuTileFailure(error.what());
                }
            },
            [&] { observeGpuTile(rowStart, columnStart, tileWidth, gpuRecords, result, counts); });
        return counts;
    };
    const auto imagingStart = std::chrono::steady_clock::now();
    for (long long tile = 0; tile < tileCount; ++tile) {
        TileCounts counts;
        try {
            counts = processTile(tile, gpuImaging != nullptr);
        } catch (const GpuTileFailure& error) {
            // 健壮优先：GPU 运行中途失败——本分块与其后全部分块改用 CPU；gpu 显式请求写 warning，auto 写日志。
            const std::string message = std::string("GPU 成像在运行中失败（") + error.what() + "），本分块及其后改用 CPU 计算";
            if (options.backend == stream_engine::Backend::Gpu) addRunWarning(message);
            else log(message);
            gpuFallback = error.what();
            gpuImaging.reset();
            counts = processTile(tile, false);
        }
        invalidInput += counts.invalidInput; invalidType += counts.invalidType; waterPixels += counts.waterPixels;
        nightPixels += counts.nightPixels; opticalPixels += counts.opticalPixels; thermalPixels += counts.thermalPixels;
        thermalFailed += counts.thermalFailed; microwavePixels += counts.microwavePixels;
        microwaveFailed += counts.microwaveFailed; microwaveAngleExceed += counts.microwaveAngleExceed;
        radarPixels += counts.radarPixels; radarFailed += counts.radarFailed; radarAngleExceed += counts.radarAngleExceed;
        solarFailed += counts.solarFailed; structuredPixels += counts.structuredPixels;
        urbanPixels += counts.urbanPixels; urbanInvalid += counts.urbanInvalid; conePixels += counts.conePixels;
        gpuPixels += counts.gpuPixels;
    }
    const double imagingSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - imagingStart).count();
    log("逐像元成像耗时 " + format(imagingSeconds, 3) + " s（" + (gpuPixels > 0 ? "GPU" : "CPU") + "）");

    errorsImaging.report("逐像元成像");  // 2026-12-01: one warning for all tiles

    // 步骤 12：写出结果。先写太阳几何；反演/同化的产品文件已由各自模块写出，这里只登记并并入 summary；
    //          再写光学、热红外，EB 的 components / eb_forcing / eb_fluxes，最后写 scene_summary.json。
    // ---------------- outputs ----------------
    progress(92, "写出结果影像");
    const fs::path& outputDir = config.outputDir;
    CPLJSONObject summary;
    summary.Add("kind", "stream-image-result");
    summary.Add("schemaVersion", 2);
    summary.Add("model", "STREAM image simulation: PROSPECT + BSM; TiRT standard four-component closure (hom3 node radiosity, hotspot); TIRTEB energy balance; NREL SPA");
    summary.Add("closure", "tirt-standard");
    CPLJSONObject execution;
    // 2026-12-11：GPU 成像覆盖逐像元物理（均质冠层的光学与热红外）；尚未移植的像元路径在 CPU。各阶段写实际后端：
    // gpu（全部在 GPU）、cpu、gpu+cpu（部分像元在 CPU）。gpuPixels / imagedPixels 给出覆盖比例；运行中途 GPU 失败写 gpuFallback。
    const std::string imagingBackend = gpuPixels == 0 ? "cpu" : ((coneOnCpu && conePixels > 0) || partialCpu || !gpuFallback.empty())
        ? "gpu+cpu" : "gpu";
    if (config.thermalEnabled) {
        execution.Add("thermalObservation", imagingBackend);
        execution.Add("thermalWeights", imagingBackend);
    }
    if (config.opticalEnabled) execution.Add("optical", imagingBackend);
    if (config.microwaveEnabled) execution.Add("microwave", "cpu");
    if (config.radarEnabled) execution.Add("radar", "cpu");
    if (eb) {
        // 2026-12-12：能量平衡的后端（gpu = 全部像元在 GPU；gpu+cpu = 部分像元在 CPU；cpu）。
        const auto& d = ebProducts.diagnostics;
        const bool cpuPixels = d.gpuPixels < d.solvedPixels + d.failedPixels;  // 城市像元的迭代也在 GPU（2026-12-12）
        execution.Add("energyBalance", d.gpuPixels == 0 ? "cpu" : (cpuPixels ? "gpu+cpu" : "gpu"));
        if (d.gpuPixels > 0) {
            execution.Add("energyBalanceGpuPixels", static_cast<GInt64>(d.gpuPixels));
            execution.Add("energyBalanceDevice", d.gpuDevice);
        }
        if (!d.gpuFallback.empty()) execution.Add("energyBalanceGpuFallback", d.gpuFallback);
        if (!d.gpuValidation.empty()) execution.Add("energyBalanceGpuValidation", d.gpuValidation);
    }
    execution.Add("gpuPixels", static_cast<GInt64>(gpuPixels));
    if (gpuPixels > 0) {
        execution.Add("gpuInitSeconds", gpuInitSeconds);
        execution.Add("gpuRenderSeconds", gpuRenderSeconds);
        log("GPU 成像：" + std::to_string(gpuPixels) + " 个像元，设备初始化 " + format(gpuInitSeconds, 2) + " s，成像核 " +
            format(gpuRenderSeconds, 3) + " s");
    }
    if (!gpuFallback.empty()) execution.Add("gpuFallback", gpuFallback);
    if (gpuImaging || gpuPixels > 0 || !gpuFallback.empty()) {
        if (gpuImaging) execution.Add("device", gpuImaging->deviceName());
        summary.Add("execution", execution);
    }
    CPLJSONObject stageReport;
    stageReport.Add("schemaVersion", 1);
    stageReport.Add("solver", eb ? "pixeleb" : "pixelrt");
    stageReport.Add("backend", gpuPixels > 0 ? "gpu" : "cpu");
    stageReport.Add("stages", execution);
    if (gpuImaging) stageReport.Add("device", gpuImaging->deviceName());
#ifdef _OPENMP
    stageReport.Add("threads", omp_get_max_threads());
#endif
    std::cout << "STREAM_STAGE_BACKENDS\t" << stageReport.Format(CPLJSONObject::PrettyFormat::Plain) << std::endl;
    // Reflected sky term of the thermal brightness temperature: source of L↓ ("none" = not applied).
    summary.Add("reflectedSky", skySource);
    summary.Add("overpass", formatUtc(overpass));
    CPLJSONObject gridInfo;
    gridInfo.Add("width", grid.width); gridInfo.Add("height", grid.height);
    gridInfo.Add("startRow", startRow); gridInfo.Add("endRow", endRow);
    gridInfo.Add("startColumn", startColumn); gridInfo.Add("endColumn", endColumn);
    summary.Add("grid", gridInfo);
    CPLJSONObject counts;
    counts.Add("opticalPixels", static_cast<GInt64>(opticalPixels));
    counts.Add("thermalPixels", static_cast<GInt64>(thermalPixels));
    if (config.microwaveEnabled) {
        counts.Add("microwavePixels", static_cast<GInt64>(microwavePixels));
        counts.Add("microwaveFailedPixels", static_cast<GInt64>(microwaveFailed));
    }
    if (config.radarEnabled) {
        counts.Add("radarPixels", static_cast<GInt64>(radarPixels));
        counts.Add("radarFailedPixels", static_cast<GInt64>(radarFailed));
    }
    counts.Add("invalidInputPixels", static_cast<GInt64>(invalidInput));
    counts.Add("laiOutOfRangePixels", static_cast<GInt64>(laiOutOfRange));  // vegetation, LAI outside [0, 20]
    counts.Add("laiNoDataPixels", static_cast<GInt64>(laiNoData));
    counts.Add("unknownTypePixels", static_cast<GInt64>(invalidType));
    counts.Add("waterOrFillPixels", static_cast<GInt64>(waterPixels));
    counts.Add("nightPixels", static_cast<GInt64>(nightPixels));
    counts.Add("solarFailedPixels", static_cast<GInt64>(solarFailed));
    counts.Add("thermalFailedPixels", static_cast<GInt64>(thermalFailed));
    summary.Add("counts", counts);
    summary.Add("soilMoistureInput", moistureInfo);
    summary.Add("vegetationParameters", vegetationSummary);
    CPLJSONObject temperatureInfo;
    temperatureInfo.Add("mode", eb ? "eb" : "rt");
    {
        // 2026-12-09 方法选项：本次实际使用的方法（统一键名与取值名，与 fe/ve/py 相同；见 unified_exchange.h 第 0b 节）。
        namespace ue = stream::unified;
        CPLJSONObject methods;
        if (eb) {
            methods.Add("stabilityCorrection", config.stabilityCorrection == ue::StabilityCorrection::on);
            methods.Add("heatRoughnessMethod", ue::optionName(config.heatRoughnessMethod));
            if (config.heatRoughnessMethod == ue::HeatRoughnessMethod::constant && config.heatRoughnessKb > 0.0)
                methods.Add("heatRoughnessKb", config.heatRoughnessKb);
            methods.Add("urbanRoughnessMethod", ue::optionName(config.urbanRoughnessMethod));
            methods.Add("longwaveFallback", ue::optionName(config.longwaveFallback));
            methods.Add("canopyResistanceNetwork", ue::optionName(config.canopyResistanceNetwork));
            methods.Add("soilHeatMethod", config.soilHeatMethod == SoilHeatMethod::Depth ? "depth"
                                          : config.soilHeatMethod == SoilHeatMethod::Direct ? "direct" : "surface");
            methods.Add("soilBottomBoundary", ue::optionName(config.soilBottomBoundary));
            if (std::isfinite(config.deepSoilTemperature)) methods.Add("deepSoilTemperature", config.deepSoilTemperature);
            methods.Add("soilResistanceMethod", config.soilResistanceMethodSet
                                                    ? (config.soilResistanceFromMoisture ? "sellers" : "constant") : "classTable");
            methods.Add("soilThermalMethod", config.soilThermalFromMoisture ? "johansen" : "constant");
            methods.Add("photosynthesisModel", ue::optionName(config.photosynthesisModel));
            if (config.photosynthesisModel == ue::PhotosynthesisModel::cb6f) methods.Add("cb6fVqmaxRatio", config.cb6fVqmaxRatio);
        }
        methods.Add("diffuseSplit", ue::optionName(config.diffuseSplit));
        if (config.diffuseSplit == ue::DiffuseSplit::fixed) methods.Add("diffuseFraction", config.diffuseFractionFixed);
        methods.Add("soilEmissivityModel", config.hapkeSoilEmissivity ? "hapke" : "constant");
        methods.Add("leafStressTarget", config.leafStressOnG0 ? "vcmaxG0" : "vcmax");
        methods.Add("skyAngularModel", ue::optionName(config.skyAngularModel));
        temperatureInfo.Add("methodOptions", methods);
    }
    CPLJSONArray products;
    // 2026-12-05 健壮优先：每个产品单独写，某个产品写失败（磁盘满、被占用等）只记 warning、不列入 products，
    // 其余产品与 scene_summary.json 照常写出；原先任一写失败都让整次运行失败且不列任何产品。
    long long failedProducts = 0;
    const auto writeProduct = [&](const std::string& name, const std::function<void()>& write) {
        try {
            write();
            return true;
        } catch (const std::exception& error) {
            ++failedProducts;
            addRunWarning("产品 " + name + " 未能写出：" + error.what());
            return false;
        }
    };

    const std::vector<std::string> geometryNames{"solar zenith angle (deg)", "solar azimuth angle (deg)"};
    if (writeProduct("solar_geometry.tif", [&] { writeTiff(outputDir / "solar_geometry.tif", grid, solar, geometryNames); }))
        products.Add("solar_geometry.tif");
    CPLJSONArray solarStats;
    for (size_t index = 0; index < solar.size(); ++index) solarStats.Add(bandStatistics(geometryNames[index], solar[index]));
    summary.Add("solarGeometry", solarStats);
    if (config.inversion.enabled()) {
        for (const auto& name : inversionResult.products) products.Add(name);
        summary.Add("inversion", inversionResult.summary);
        if (lsctInversion && inversionRan) temperatureInfo.Add("posterior", "lsct");
    }
    if (assimilate) {
        for (const auto& name : assimilationResult.products) products.Add(name);
        summary.Add("assimilation", assimilationResult.summary);
        if (assimilationRan) temperatureInfo.Add("posterior", "assimilation");
        summary.Add("runMode", assimilationRan ? "assimilation" : "simulation");  // skipped assimilation = background simulation
    } else summary.Add("runMode", "simulation");

    if (config.opticalEnabled) {
        std::vector<std::string> names;
        CPLJSONArray stats;
        for (size_t index = 0; index < config.opticalBands.size(); ++index) {
            names.push_back(config.opticalBands[index].name + " reflectance @ " + format(config.opticalBands[index].center, 0) + " nm");
            stats.Add(bandStatistics(names.back(), optical[index]));
        }
        if (writeProduct("optical_reflectance.tif", [&] { writeTiff(outputDir / "optical_reflectance.tif", grid, optical, names); }))
            products.Add("optical_reflectance.tif");
        summary.Add("optical", stats);
    }
    if (config.thermalEnabled) {
        std::vector<std::string> brightnessNames, surfaceNames;
        CPLJSONArray stats;
        for (size_t index = 0; index < config.thermalBands.size(); ++index) {
            const auto suffix = " @ " + format(config.thermalBands[index].center * 1000, 0) + " nm";
            brightnessNames.push_back(config.thermalBands[index].name + " brightness temperature (K)" + suffix);
            surfaceNames.push_back(config.thermalBands[index].name + " surface temperature (K)" + suffix);
            stats.Add(bandStatistics(brightnessNames.back(), brightness[index]));
            stats.Add(bandStatistics(surfaceNames.back(), surfaceTemperature[index]));
        }
        if (writeProduct("tir_brightness_temperature.tif", [&] { writeTiff(outputDir / "tir_brightness_temperature.tif", grid, brightness, brightnessNames); }))
            products.Add("tir_brightness_temperature.tif");
        if (writeProduct("tir_surface_temperature.tif", [&] { writeTiff(outputDir / "tir_surface_temperature.tif", grid, surfaceTemperature, surfaceNames); }))
            products.Add("tir_surface_temperature.tif");
        summary.Add("thermal", stats);
    }
    if (config.microwaveEnabled) {
        std::vector<std::string> tbNames, emNames;
        CPLJSONArray stats;
        for (size_t index = 0; index < config.microwaveBands.size(); ++index) {
            const auto& mb = config.microwaveBands[index];
            const auto suffix = " @ " + format(mb.frequencyGHz, 3) + " GHz";
            tbNames.push_back(mb.name + " H brightness temperature (K)" + suffix);
            tbNames.push_back(mb.name + " V brightness temperature (K)" + suffix);
            emNames.push_back(mb.name + " H surface emissivity" + suffix);
            emNames.push_back(mb.name + " V surface emissivity" + suffix);
            stats.Add(bandStatistics(tbNames[2 * index], mwBrightness[2 * index]));
            stats.Add(bandStatistics(tbNames[2 * index + 1], mwBrightness[2 * index + 1]));
            stats.Add(bandStatistics(emNames[2 * index], mwEmissivity[2 * index]));
            stats.Add(bandStatistics(emNames[2 * index + 1], mwEmissivity[2 * index + 1]));
        }
        if (writeProduct("mw_brightness_temperature.tif", [&] { writeTiff(outputDir / "mw_brightness_temperature.tif", grid, mwBrightness, tbNames); }))
            products.Add("mw_brightness_temperature.tif");
        if (writeProduct("mw_surface_emissivity.tif", [&] { writeTiff(outputDir / "mw_surface_emissivity.tif", grid, mwEmissivity, emNames); }))
            products.Add("mw_surface_emissivity.tif");
        summary.Add("microwave", stats);
        if (!mwToa.empty()) {
            std::vector<std::string> toaNames;
            CPLJSONArray toaStats;
            for (size_t index = 0; index < config.microwaveBands.size(); ++index) {
                const auto& mb = config.microwaveBands[index];
                const auto suffix = " @ " + format(mb.frequencyGHz, 3) + " GHz";
                toaNames.push_back(mb.name + " H TOA brightness temperature (K)" + suffix);
                toaNames.push_back(mb.name + " V TOA brightness temperature (K)" + suffix);
                toaStats.Add(bandStatistics(toaNames[2 * index], mwToa[2 * index]));
                toaStats.Add(bandStatistics(toaNames[2 * index + 1], mwToa[2 * index + 1]));
            }
            if (writeProduct("mw_toa_brightness_temperature.tif", [&] { writeTiff(outputDir / "mw_toa_brightness_temperature.tif", grid, mwToa, toaNames); }))
                products.Add("mw_toa_brightness_temperature.tif");
            summary.Add("microwaveToa", toaStats);
        }
    }
    if (config.radarEnabled) {
        std::vector<std::string> sarNames;
        CPLJSONArray stats;
        for (size_t index = 0; index < config.radarBands.size(); ++index) {
            const auto& rb = config.radarBands[index];
            const auto suffix = " @ " + format(rb.frequencyGHz, 3) + " GHz";
            sarNames.push_back(rb.name + " VV backscatter (dB)" + suffix);
            sarNames.push_back(rb.name + " VH backscatter (dB)" + suffix);
            sarNames.push_back(rb.name + " HH backscatter (dB)" + suffix);
            stats.Add(bandStatistics(sarNames[3 * index], sarBackscatterDb[3 * index]));
            stats.Add(bandStatistics(sarNames[3 * index + 1], sarBackscatterDb[3 * index + 1]));
            stats.Add(bandStatistics(sarNames[3 * index + 2], sarBackscatterDb[3 * index + 2]));
        }
        if (writeProduct("sar_backscatter_db.tif", [&] { writeTiff(outputDir / "sar_backscatter_db.tif", grid, sarBackscatterDb, sarNames); }))
            products.Add("sar_backscatter_db.tif");
        summary.Add("radar", stats);
        if (!sarToaDb.empty()) {
            std::vector<std::string> toaNames;
            CPLJSONArray toaStats;
            for (size_t index = 0; index < config.radarBands.size(); ++index) {
                const auto& rb = config.radarBands[index];
                const auto suffix = " @ " + format(rb.frequencyGHz, 3) + " GHz";
                toaNames.push_back(rb.name + " VV TOA backscatter (dB)" + suffix);
                toaNames.push_back(rb.name + " VH TOA backscatter (dB)" + suffix);
                toaNames.push_back(rb.name + " HH TOA backscatter (dB)" + suffix);
                for (size_t k = 0; k < 3; ++k) toaStats.Add(bandStatistics(toaNames[3 * index + k], sarToaDb[3 * index + k]));
            }
            if (writeProduct("sar_toa_backscatter_db.tif", [&] { writeTiff(outputDir / "sar_toa_backscatter_db.tif", grid, sarToaDb, toaNames); }))
                products.Add("sar_toa_backscatter_db.tif");
            summary.Add("radarToa", toaStats);
        }
    }
    // 2026-12-14（多光谱/高光谱第一要务）：可选大气传输 TOA 正演（复用三维引擎的 SMLUT001 MODTRAN LUT）。
    // 始终保留 TOC 产品，成功加载 LUT 时额外写出 optical_toa_reflectance.tif / tir_toa_brightness_temperature.tif。
    bool atmosphereToaApplied = false;
    if (config.atmosphere.enabled && (config.opticalEnabled || config.thermalEnabled)) {
        fs::path lutPath = config.atmosphere.lutFile;
        if (lutPath.empty()) {
            const fs::path rtDir = stream_engine::runtimeDirectory();
            const std::array<fs::path, 5> candidates{
                config.dataDir / "simple_modtran_lut.bin",
                config.dataDir.parent_path() / "assets" / "atmosphere" / "simple_modtran_lut.bin",
                rtDir / "assets" / "atmosphere" / "simple_modtran_lut.bin",
                rtDir.parent_path() / "assets" / "atmosphere" / "simple_modtran_lut.bin",
                rtDir.parent_path().parent_path().parent_path() / "assets" / "atmosphere" / "simple_modtran_lut.bin"
            };
            for (const auto& candidate : candidates) {
                if (fs::is_regular_file(candidate)) { lutPath = candidate; break; }
            }
        }
        PixelAtmosphereLut lut;
        if (lutPath.empty() || !lut.load(lutPath)) {
            addRunWarning("大气查找表（MODTRAN LUT）不可用" + (lutPath.empty() ? std::string{} : "：" + utf8FromPath(lutPath)) +
                          "，已跳过 TOA 大气校正并保留冠层顶（TOC）产品");
        } else if (!lut.hasModel(config.atmosphere.model, config.atmosphere.aerosol)) {
            // 2026-12-15：model / aerosol 拼写不在表中时，原先 16 角点全不命中、静默返回 T=1、L=0，写出与 TOC 相同的“TOA”。
            addRunWarning("大气查找表中没有大气模式 \"" + config.atmosphere.model + "\" 或气溶胶类型 \"" + config.atmosphere.aerosol +
                          "\"，已跳过 TOA 大气校正并保留冠层顶（TOC）产品");
        } else {
            const auto& atm = config.atmosphere;
            const double altKm = std::max(0.0, atm.sensorAltitude) / 1000.0;
            // 2026-12-15：下行太阳路径贯穿整层大气，与传感器高度无关——按表的最高高度格点取 T_down(sza)；
            // 上行按传感器高度取 T_up(vza)（低于表的最低格点时共用实现按路径长度归向无大气）。
            const double topKm = lut.topAltitudeKm();
            // 卫星（缺省 705 km）总是高于内置表的最高格点（10 km）：记日志与 atmosphereDetails.upwardPathTopKm，不作为警告。
            if (altKm > topKm + 1e-9)
                log("传感器高度 " + format(altKm, 1) + " km 高于大气查找表最高格点 " + format(topKm, 1) +
                    " km，上行路径按 " + format(topKm, 1) + " km 计（其上平流层吸收未计）");
            const auto interpZenith = [](const std::array<double, 91>& table, double zenDeg) -> double {
                const double z = std::clamp(std::abs(zenDeg), 0.0, 90.0);
                const int lo = std::min(static_cast<int>(z), 89);
                const double f = z - lo;
                return table[static_cast<size_t>(lo)] * (1.0 - f) + table[static_cast<size_t>(lo + 1)] * f;
            };
            if (config.opticalEnabled) {
                const size_t nBands = config.opticalBands.size();
                std::vector<std::array<double, 91>> bandTrans(nBands), bandTransDown(nBands);
                for (size_t b = 0; b < nBands; ++b) {
                    for (int z = 0; z <= 90; ++z) {
                        double tSum = 0.0, tDownSum = 0.0;
                        for (const auto& [idx, w] : weights[b]) {
                            const double wlNm = static_cast<double>(kFirstWavelength + idx);
                            tSum += w * static_cast<double>(lut.sample(atm.model, atm.aerosol, atm.waterVapor, atm.visibility, altKm, z, wlNm).transmittance);
                            tDownSum += w * static_cast<double>(lut.sample(atm.model, atm.aerosol, atm.waterVapor, atm.visibility, topKm, z, wlNm).transmittance);
                        }
                        bandTrans[b][static_cast<size_t>(z)] = std::clamp(tSum, 0.0, 1.0);
                        bandTransDown[b][static_cast<size_t>(z)] = std::clamp(tDownSum, 0.0, 1.0);
                    }
                }
                // 2026-12-15：内置 LUT 只有直射路径透过率（MODTRAN 热发射模式），不含太阳散射程辐射与球面反照率；
                // 光学 TOA 是“只计气体吸收与消光衰减”的近似，暗目标（水体、浓密植被）的蓝绿波段明显偏低。明确告知用户。
                // 2026-12-15：该近似为用户认可的口径，不再每次运行发 warning，只写日志（atmosphereDetails.opticalModel 保留说明）。
                log("光学 TOA 反射率为近似：只计大气透过率（T_down·T_up），未含瑞利/气溶胶程辐射与球面反照率，"
                    "暗目标蓝绿波段偏低；定量使用请以 TOC 产品为准");
                std::vector<std::vector<float>> opticalToa(nBands, std::vector<float>(grid.size(), kNaN));
                #pragma omp parallel for schedule(dynamic, 4)
                for (int row = startRow; row < endRow; ++row) {
                    for (int col = startColumn; col < endColumn; ++col) {
                        const size_t p = static_cast<size_t>(row) * grid.width + col;
                        const float szaVal = solar[0][p];
                        const float vzaVal = vza[p];
                        if (!std::isfinite(szaVal) || !std::isfinite(vzaVal)) continue;
                        for (size_t b = 0; b < nBands; ++b) {
                            const float toc = optical[b][p];
                            if (!std::isfinite(toc)) continue;
                            const double tDown = interpZenith(bandTransDown[b], szaVal);
                            const double tUp = interpZenith(bandTrans[b], vzaVal);
                            opticalToa[b][p] = static_cast<float>(toc * tDown * tUp);
                        }
                    }
                }
                std::vector<std::string> toaNames;
                CPLJSONArray toaStats;
                for (size_t b = 0; b < nBands; ++b) {
                    toaNames.push_back(config.opticalBands[b].name + " TOA reflectance @ " + format(config.opticalBands[b].center, 0) + " nm");
                    toaStats.Add(bandStatistics(toaNames.back(), opticalToa[b]));
                }
                if (writeProduct("optical_toa_reflectance.tif", [&] { writeTiff(outputDir / "optical_toa_reflectance.tif", grid, opticalToa, toaNames); }))
                    products.Add("optical_toa_reflectance.tif");
                summary.Add("opticalToa", toaStats);
            }
            if (config.thermalEnabled) {
                const size_t nTir = config.thermalBands.size();
                std::vector<std::array<double, 91>> tirTrans(nTir), tirPath(nTir);
                // 2026-12-15：中心波长超出 LUT 范围（350–14000 nm）的热红外波段不做 TOA（写 NaN 并告警），
                // 原先取 14 μm 端点值代入 15–20 μm 波段，结果物理上不对。
                std::vector<char> tirCovered(nTir, 1);
                std::string uncovered;
                for (size_t b = 0; b < nTir; ++b) {
                    const double wlNm = config.thermalBands[b].center * 1000.0;
                    for (int z = 0; z <= 90; ++z) {
                        const auto s = lut.sample(atm.model, atm.aerosol, atm.waterVapor, atm.visibility, altKm, z, wlNm);
                        if (!s.ok) tirCovered[b] = 0;
                        tirTrans[b][static_cast<size_t>(z)] = s.transmittance;
                        tirPath[b][static_cast<size_t>(z)] = s.pathRadiance;
                    }
                    if (!tirCovered[b]) uncovered += (uncovered.empty() ? "" : "、") + config.thermalBands[b].name;
                }
                if (!uncovered.empty())
                    addRunWarning("热红外波段 " + uncovered + " 超出大气查找表波长范围（350–14000 nm），这些波段的 TOA 亮温记为空值");
                std::vector<std::vector<float>> thermalToa(nTir, std::vector<float>(grid.size(), kNaN));
                #pragma omp parallel for schedule(dynamic, 4)
                for (int row = startRow; row < endRow; ++row) {
                    for (int col = startColumn; col < endColumn; ++col) {
                        const size_t p = static_cast<size_t>(row) * grid.width + col;
                        const float vzaVal = vza[p];
                        if (!std::isfinite(vzaVal)) continue;
                        for (size_t b = 0; b < nTir; ++b) {
                            if (!tirCovered[b]) continue;
                            const float bt = brightness[b][p];
                            if (!std::isfinite(bt) || !(bt > 0.0f)) continue;
                            const double wlUm = config.thermalBands[b].center;
                            const double lToc = planck(bt, wlUm);
                            const double tUp = interpZenith(tirTrans[b], vzaVal);
                            const double lPath = interpZenith(tirPath[b], vzaVal);
                            const double btToa = inversePlanck(lToc * tUp + lPath, wlUm);
                            if (std::isfinite(btToa)) thermalToa[b][p] = static_cast<float>(btToa);
                        }
                    }
                }
                std::vector<std::string> toaTirNames;
                CPLJSONArray toaTirStats;
                for (size_t b = 0; b < nTir; ++b) {
                    toaTirNames.push_back(config.thermalBands[b].name + " TOA brightness temperature (K) @ " + format(config.thermalBands[b].center * 1000, 0) + " nm");
                    toaTirStats.Add(bandStatistics(toaTirNames.back(), thermalToa[b]));
                }
                if (writeProduct("tir_toa_brightness_temperature.tif", [&] { writeTiff(outputDir / "tir_toa_brightness_temperature.tif", grid, thermalToa, toaTirNames); }))
                    products.Add("tir_toa_brightness_temperature.tif");
                summary.Add("thermalToa", toaTirStats);
            }
            CPLJSONObject atmInfo;
            atmInfo.Add("model", atm.model);
            atmInfo.Add("aerosol", atm.aerosol);
            atmInfo.Add("waterVapor", atm.waterVapor);
            atmInfo.Add("visibility", atm.visibility);
            atmInfo.Add("sensorAltitude", atm.sensorAltitude);
            atmInfo.Add("upwardPathTopKm", std::min(altKm, topKm));
            atmInfo.Add("lutFile", utf8FromPath(fs::path(lut.openedPath())));
            atmInfo.Add("opticalModel", "modtran-lut-two-way-transmittance (approximate: no path reflectance / spherical albedo)");
            atmInfo.Add("thermalModel", "modtran-lut-transmittance-and-path-radiance");
            summary.Add("atmosphereDetails", atmInfo);
            atmosphereToaApplied = true;
            log("大气 TOA 正演完成（" + atm.model + " / " + atm.aerosol + "，水汽 " + format(atm.waterVapor, 2) +
                " g cm⁻²，能见度 " + format(atm.visibility, 1) + " km，高度 " + format(altKm, 1) + " km）");
        }
    }
    summary.Add("atmosphere", atmosphereToaApplied ? "modtran-lut (TOC + TOA)" : "none (top-of-canopy)");
    if (eb) {
        const bool hasPosterior = !ebComponents[0].empty();
        writeProduct("能量平衡产品（components / eb_fluxes / eb_qa）", [&] {
            writePixelEbProducts(config, grid, ebForcing, ebProducts, hasPosterior ? ebComponents : components,
                                 hasPosterior ? &components : nullptr, summary, temperatureInfo, products);
        });
    }
    // 2026-12-06（TiRT 移植 T4）：城市 8 组分温度与城市地类的参数。
    if (!urbanClasses.empty()) {
        CPLJSONObject urbanInfo;
        urbanInfo.Add("model", "tirt-urban-standard");
        urbanInfo.Add("pixels", static_cast<GInt64>(urbanPixels));
        urbanInfo.Add("invalidBuildingPixels", static_cast<GInt64>(urbanInvalid));
        urbanInfo.Add("componentOrder", "roof sunlit, roof shaded, wall sunlit, wall shaded, street sunlit, street shaded, leaf sunlit, leaf shaded");
        urbanInfo.Add("fourComponentMapping",
                      "components.tif keeps 4 bands: soil sunlit/shaded = street sunlit/shaded; leaf sunlit/shaded = leaves "
                      "(without leaves: mean of roof and wall). Inputs with only 4 components give roof and wall = leaf "
                      "(soil when the leaf value is missing), street = soil, leaves = leaf.");
        urbanInfo.Add("temperatureSource", eb ? "urban energy balance (8 components, TiRT urban_energy)"
                                              : (!config.urbanTemperatureFile.empty() ? "temperature.urban file" : "4 components, mapped"));
        if (eb) urbanInfo.Add("energyBalancePixels", static_cast<GInt64>(ebProducts.diagnostics.urbanPixels));
        CPLJSONArray urbanList;
        for (const int code : urbanClasses) {
            const auto& spec = *urbanSpecs[code];
            CPLJSONObject item;
            item.Add("code", code);
            item.Add("source", urbanSources[code]);
            item.Add("length", spec.building.length);
            item.Add("width", spec.building.width);
            item.Add("height", spec.building.height);
            item.Add("density", spec.building.density);
            item.Add("azimuth", spec.building.azimuth);
            item.Add("roofEmissivity", spec.roofEmissivity);
            item.Add("wallEmissivity", spec.wallEmissivity);
            item.Add("streetEmissivity", spec.streetEmissivity > 0.0 ? spec.streetEmissivity : static_cast<double>(classes.classes[code].ground.emissivity));
            item.Add("perPixelBuilding", urbanExchanges.find(code) == urbanExchanges.end());
            urbanList.Add(item);
        }
        urbanInfo.Add("classes", urbanList);
        std::vector<std::string> urbanNames;
        for (int k = 0; k < kUrbanComponents; ++k) urbanNames.push_back(urbanComponentName(k));
        if (urbanPixels > 0 &&
            writeProduct("urban_components.tif", [&] { writeTiff(outputDir / "urban_components.tif", grid, urbanBands, urbanNames); }))
            products.Add("urban_components.tif");
        CPLJSONArray urbanStats;
        for (int k = 0; k < kUrbanComponents; ++k) urbanStats.Add(bandStatistics(urbanNames[k], urbanBands[k]));
        urbanInfo.Add("components", urbanStats);
        if (urbanInvalid > 0) addRunWarning(std::to_string(urbanInvalid) + " 个城市像元的逐像元建筑参数无效，按原模型成像");
        summary.Add("urban", urbanInfo);
    }
    // 2026-12-06（TiRT 移植 T3b）：统计锥复合地形实际用到的地类、锥参数与按平地处理的地类。
    if (config.terrainRadiation == TerrainRadiation::Cones) {
        CPLJSONObject coneInfo;
        coneInfo.Add("model", "tirt-statistical-cones");
        coneInfo.Add("pixels", static_cast<GInt64>(conePixels));
        if (eb) coneInfo.Add("energyBalancePixels", static_cast<GInt64>(ebProducts.diagnostics.conePixels));
        coneInfo.Add("note", (config.inversion.enabled() || config.assimilation.enabled())
                             ? "Poisson cone populations over a flat background (TiRT terrain_type 2). Imaging, retrievals and assimilation: terrain_forest "
                               "(effective emissivity weights) and optical_terrain_standard (reflectance per horizontal irradiance), every "
                               "cone class. Energy balance (and EB assimilation): terrain_energy (13 facet populations, reciprocal exchange), first cone class; "
                               "facet LAI and crown density = horizontal value * cos(slope); standard closure."
                             : "Poisson cone populations over a flat background (TiRT terrain_type 2). Imaging: terrain_forest "
                               "(effective emissivity weights) and optical_terrain_standard (reflectance per horizontal irradiance), every "
                               "cone class. Energy balance: terrain_energy (13 facet populations, reciprocal exchange), first cone class; "
                               "facet LAI and crown density = horizontal value * cos(slope); standard closure. Retrievals and the "
                               "assimilation treat these pixels as flat.");
        CPLJSONArray used, flatList, problems;
        for (const int code : coneClasses) {
            CPLJSONObject item;
            item.Add("code", code);
            item.Add("source", coneSources[code]);
            item.Add("occupied", coneTerrains[code]->occupied());
            CPLJSONArray shapes;
            for (const auto& shape : coneTerrains[code]->shapes()) {
                CPLJSONObject s;
                s.Add("height", shape.height);
                s.Add("radius", shape.radius);
                s.Add("density", shape.density);
                shapes.Add(s);
            }
            item.Add("shapes", shapes);
            used.Add(item);
        }
        for (const auto& [code, reason] : coneFlatClasses) {
            CPLJSONObject item;
            item.Add("code", code);
            item.Add("reason", reason);
            flatList.Add(item);
        }
        for (const auto& problem : config.coneProblems) problems.Add(problem);
        coneInfo.Add("classes", used);
        coneInfo.Add("flatClasses", flatList);
        coneInfo.Add("problems", problems);
        // 旧配置的 hill / ridge 换算记录（2026-12-06）：原模式、所用坡度与覆盖度、来源（常数 / 栅格平均）、是否截断。
        if (!config.legacyTerrainMode.empty()) {
            CPLJSONObject legacyInfo;
            legacyInfo.Add("mode", config.legacyTerrainMode);
            legacyInfo.Add("converted", legacyTerrain.used);
            legacyInfo.Add("source", legacyTerrain.raster ? "raster-mean" : "constant");
            if (std::isfinite(legacyTerrain.slope)) legacyInfo.Add("slopeDeg", legacyTerrain.slope);
            if (std::isfinite(legacyTerrain.cover)) legacyInfo.Add("cover", legacyTerrain.cover);
            if (legacyTerrain.used) {
                legacyInfo.Add("slopeUsedDeg", legacyTerrain.slopeUsed);
                legacyInfo.Add("coverUsed", legacyTerrain.coverUsed);
                legacyInfo.Add("nominalRadius", ImageConfig::kLegacyConeRadius);
                legacyInfo.Add("slopeClamped", legacyTerrain.slopeClamped);
                legacyInfo.Add("coverClamped", legacyTerrain.coverClamped);
            }
            if (legacyTerrain.raster) {
                legacyInfo.Add("validPixels", static_cast<GInt64>(legacyTerrain.validPixels));
                legacyInfo.Add("invalidPixels", static_cast<GInt64>(legacyTerrain.invalidPixels));
            }
            if (!legacyTerrain.problem.empty()) legacyInfo.Add("problem", legacyTerrain.problem);
            legacyInfo.Add("note", "retired terrain mode; converted to one cone class with the same facet slope and base cover "
                                   "(height = radius * tan(slope), density = cover / (pi * radius^2)); raster inputs are averaged "
                                   "over the valid pixels of the region (slope weighted by cover)");
            coneInfo.Add("legacy", legacyInfo);
        }
        summary.Add("terrainCones", coneInfo);
    }
    if (failedProducts) summary.Add("failedProducts", static_cast<GInt64>(failedProducts));
    summary.Add("temperature", temperatureInfo);
    // 2026-12-06（TiRT 移植 T1）：实际用于成像的冠层结构，以及给出了但没有用上的结构参数。
    // The canopy structure actually imaged, and any crown / row inputs that were not used.
    {
        CPLJSONObject structure;
        structure.Add("model", structuredClasses.empty() ? "homogeneous" : "structured");
        structure.Add("closure", "tirt-standard");
        structure.Add("structuredPixels", static_cast<GInt64>(structuredPixels));
        structure.Add("note", structuredClasses.empty()
            ? "every canopy is a homogeneous turbid medium"
            : "rows / crowns (TiRT standard closure, physics/structured_canopy) are used by the optical and thermal imaging and the "
              "energy balance (row3 / crown2 shortwave and longwave exchange); on terrain (single slope, DEM facets, cone "
              "facets) in the slope-local frame; the retrievals and the assimilation treat every canopy as homogeneous");
        if (eb) structure.Add("energyBalancePixels", static_cast<GInt64>(ebProducts.diagnostics.structuredPixels));
        CPLJSONArray usedClasses, fallbackClasses, ignoredClasses, ignoredKeys, problems;
        for (const int code : structuredClasses) {
            const auto& shape = canopyStructures[code];
            CPLJSONObject item;
            item.Add("code", code);
            item.Add("source", structureSources[code]);
            if (shape.kind == CanopyKind::Row) {
                item.Add("type", "row");
                item.Add("width", shape.rowWidth);
                item.Add("blank", shape.rowBlank);
                item.Add("height", shape.rowHeight);
                item.Add("azimuth", shape.rowAzimuth);
            } else {
                item.Add("type", "crown");
                item.Add("density", shape.crownDensity);
                item.Add("radius", shape.crownHorizontal);
                item.Add("halfHeight", shape.crownVertical);
                item.Add("baseHeight", shape.crownBase);
            }
            usedClasses.Add(item);
        }
        for (const auto& [code, reason] : homogeneousFallbackClasses) {
            CPLJSONObject item;
            item.Add("code", code);
            item.Add("reason", reason);
            fallbackClasses.Add(item);
        }
        for (const auto& [code, keys] : ignoredStructureClasses) {
            CPLJSONObject item;
            item.Add("code", code);
            item.Add("keys", keys);
            ignoredClasses.Add(item);
        }
        for (const auto& key : config.ignoredStructureKeys) ignoredKeys.Add(key);
        for (const auto& problem : config.structureProblems) problems.Add(problem);
        structure.Add("classes", usedClasses);
        structure.Add("homogeneousFallback", fallbackClasses);
        structure.Add("ignoredClassParameters", ignoredClasses);
        structure.Add("ignoredConfigKeys", ignoredKeys);
        structure.Add("configProblems", problems);
        summary.Add("canopyStructure", structure);
    }
    summary.Add("products", products);
    // 2026-12-01 健壮优先：本次运行中“可疑但已继续”的事件（像元级异常被容忍、阶段降级、收敛未达标等）。
    // degraded=true 表示至少有一项降级或可疑；不影响退出码，产品照常写出。
    // Suspicious-but-survived events of this run; products are written regardless.
    {
        // 已启用的产品整幅没有有效像元：产品是空的，必须在 warnings 里说明（2026-12-05；原先 degraded=false）。
        if (config.opticalEnabled && opticalPixels == 0)
            addRunWarning("光学产品没有任何有效像元（输入无效 " + std::to_string(invalidInput) + "、未知地类 " + std::to_string(invalidType) +
                          "、夜间 " + std::to_string(nightPixels) + "）；请核对 LAI、地类、观测角与过境时刻");
        if (config.thermalEnabled && thermalPixels == 0)
            addRunWarning("热红外产品没有任何有效像元（输入无效 " + std::to_string(invalidInput) + "、未知地类 " + std::to_string(invalidType) +
                          "）；请核对组分温度（须为 K）、LAI 与观测角");
        if (config.microwaveEnabled && microwaveAngleExceed > 0)
            addRunWarning("被动微波：有 " + std::to_string(microwaveAngleExceed) + " 个像元观测天顶角大于 70°（超出 τ–ω 有效入射角），对应微波产品记为空值");
        if (config.microwaveEnabled && microwavePixels == 0)
            addRunWarning("微波产品没有任何有效像元（输入无效 " + std::to_string(invalidInput) + "、未知地类 " + std::to_string(invalidType) +
                          "、微波失败 " + std::to_string(microwaveFailed) + "）；请核对组分温度（须为 K）、土壤水分、LAI 与观测角（0–70°）");
        if (config.radarEnabled && radarAngleExceed > 0)
            addRunWarning("主动微波：有 " + std::to_string(radarAngleExceed) + " 个像元处于雷达阴影或局地入射角大于 75°，对应 SAR 产品记为空值");
        if (config.radarEnabled && radarPixels == 0)
            addRunWarning("主动微波产品没有任何有效像元（输入无效 " + std::to_string(invalidInput) + "、未知地类 " + std::to_string(invalidType) +
                          "、雷达失败 " + std::to_string(radarFailed) + "）；请核对土壤水分、LAI 与观测角（0–75°）");
        const auto warningList = runWarnings();
        CPLJSONArray warningArray;
        for (const auto& text : warningList) warningArray.Add(text);
        summary.Add("warnings", warningArray);
        summary.Add("degraded", !warningList.empty());
    }
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    summary.Add("elapsedSeconds", elapsed);
    CPLJSONDocument output;
    output.SetRoot(summary);
    if (!output.Save(utf8FromPath(outputDir / "scene_summary.json"))) throw std::runtime_error("无法写出 scene_summary.json");

    log("光学有效像元 " + std::to_string(opticalPixels) + "，热红外有效像元 " + std::to_string(thermalPixels) +
        (config.microwaveEnabled ? "，微波有效像元 " + std::to_string(microwavePixels) : "") +
        (config.radarEnabled ? "，主动雷达有效像元 " + std::to_string(radarPixels) : "") + "，输入无效 " +
        std::to_string(invalidInput) + "，未知地类 " + std::to_string(invalidType) +
        (config.opticalEnabled ? "，水体/填充值 " + std::to_string(waterPixels) + "，夜间 " + std::to_string(nightPixels) : ""));
    if (config.opticalEnabled && nightPixels) log("警告：部分像元太阳在地平线以下，光学反射率记为空值");
    log("完成，耗时 " + format(elapsed, 1) + " 秒，输出 " + utf8FromPath(outputDir));
    progress(100, "完成");
    return ebProducts.convergenceStatus == stream_engine::EnergyConvergence::Warning
        ? stream_engine::kEnergyConvergenceWarningExit : 0;
}

}  // namespace stream
