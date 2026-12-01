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
#include "thermal_vulkan.h"
#include "../../pixeleb/pixeleb.h"
#include "../../pixeleb/pixelebio.h"
#include "../../pixelrt/pixelrtio.h"
#include "../io/utc.h"
#include "physics/brightness.h"
#include "physics/canopy.h"
#include "physics/constants.h"
#include "physics/hapke.h"
#include "physics/optics.h"
#include "../optics/leaf_optics.h"
#include "physics/radiosity.h"
#include "../../pixeleb/shortwave.h"
#include "physics/soil_emissivity.h"
#include "physics/spa.h"
#include "classes.h"
#include "../io/raster.h"

#include <cpl_json.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <fstream>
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

void log(const std::string& text) { std::cout << "[STREAM] " << text << '\n'; }

std::string format(double value, int digits)
{
    std::ostringstream stream;
    stream << std::fixed << std::setprecision(digits) << value;
    return stream.str();
}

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

// 作用：读取单列数值文本（参考太阳光谱 Esun_.dat / Esky_.dat，每行一个值），至少 minimumCount 个，
// 多余的截断；文件缺失或行数不足时抛出错误。
std::vector<float> readColumn(const fs::path& file, size_t minimumCount)
{
    std::ifstream input(file);
    if (!input) throw std::runtime_error("找不到太阳光谱：" + utf8FromPath(file));
    std::vector<float> values;
    double value;
    while (input >> value) values.push_back(static_cast<float>(value));
    if (values.size() < minimumCount) throw std::runtime_error("太阳光谱行数不足：" + utf8FromPath(file));
    values.resize(minimumCount);
    return values;
}

// 作用：光学波段 → 光谱采样点权重。输入波段（中心波长 nm、半高宽 FWHM）与参考辐照度；
// 输出每个波段一组（光谱索引, 归一化权重）：FWHM < 1 nm 视为单波长；否则取高斯响应
// σ = FWHM / (2√(2 ln 2))，只取 ±3.5σ 内、再乘参考太阳辐照度并归一化。
// Gaussian spectral response weighted by the reference solar irradiance (direct + diffuse).
std::vector<std::vector<std::pair<int, double>>> opticalWeights(const std::vector<SpectralBand>& bands, const std::vector<float>& irradiance)
{
    std::vector<std::vector<std::pair<int, double>>> result;
    for (const auto& band : bands) {
        std::vector<std::pair<int, double>> weights;
        if (band.fwhm < 1) {
            const int index = std::clamp(static_cast<int>(std::lround(band.center)) - kFirstWavelength, 0, kSpectralCount - 1);
            weights.push_back({index, 1.0});
        } else {
            const double sigma = band.fwhm / (2 * std::sqrt(2 * std::log(2.0)));
            double sum = 0;
            for (int index = 0; index < kSpectralCount; ++index) {
                const double distance = (kFirstWavelength + index - band.center) / sigma;
                if (std::abs(distance) > 3.5) continue;
                const double weight = std::exp(-0.5 * distance * distance) * std::max(0.0f, irradiance[index]);
                if (weight > 0) { weights.push_back({index, weight}); sum += weight; }
            }
            if (!(sum > 0)) throw std::runtime_error("光学波段 " + band.name + " 落在参考太阳光谱为零的区间");
            for (auto& item : weights) item.second /= sum;
        }
        result.push_back(std::move(weights));
    }
    return result;
}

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
    // Vulkan 加速按波段分流，不区分“光学/热红外”这类产品概念：配置里 3–20 µm 的波段交给 GPU 合成，
    // 其余波段、能量平衡、反演与同化都在 CPU 上计算。--backend gpu / auto 请求它；条件不满足（没有这类波段、
    // 地形模式或反演/同化不支持、设备不可用、构建时关闭）时回退 CPU 并标注原因，绝不因此失败（健壮优先）。
    // gpu 是显式请求，回退写进 warnings；auto 只写日志。
    std::unique_ptr<ThermalVulkan> gpuThermal;
    if (options.backend == stream_engine::Backend::Gpu || options.backend == stream_engine::Backend::Auto) {
        std::string reason;
        const auto terrain = config.terrainRadiation;
        if (!config.thermalEnabled || config.thermalBands.empty()) reason = "没有 3–20 µm 的波段需要加速";
        else if (terrain != TerrainRadiation::None && terrain != TerrainRadiation::Single && terrain != TerrainRadiation::Facet)
            reason = "当前地形模式不支持（只支持平地、单坡与 DEM 面元）";
        else if (config.inversion.enabled() || config.assimilation.enabled()) reason = "反演或同化运行不使用";
        else {
            try {
                gpuThermal = std::make_unique<ThermalVulkan>();
                log("Vulkan 加速设备：" + gpuThermal->deviceName() + "（3–20 µm 波段在 GPU 合成，其余波段在 CPU）");
            } catch (const std::exception& error) {
                reason = error.what();
            }
        }
        if (!gpuThermal) {
            const std::string message = "Vulkan 加速不可用（" + reason + "），改用 CPU 计算";
            if (options.backend == stream_engine::Backend::Gpu) addRunWarning(message);   // 同时写 stdout
            else log(message);
        }
    }
#ifdef _OPENMP
    const int threads = options.threads > 0 ? stream_engine::boundThreadCount(options.threads) : config.threads;
    if (threads > 0) omp_set_num_threads(threads);
    if (options.threads > 0) log("OpenMP thread budget: " + std::to_string(omp_get_max_threads()));
#endif
    if (config.splitWindow) return runSplitWindow(config, formatUtc(config.overpass));
    const bool eb = config.mode == TemperatureMode::Eb;
    ClassTable classes = loadClassTable(config.dataDir / "classes.json");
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

    // 步骤 4：土壤水分栅格。EB 且来源为强迫时取过境时刻 swvl1（限幅 0–1，无值像元用地类缺省值）；
    //         否则读用户栅格/常数（> 1 视为百分数，限幅 0.05–0.55，对应 BSM 的有效范围）。
    // ---------------- soil moisture ----------------
    std::vector<float> soilMoisture;
    if (eb && config.soilMoistureFromEra5) {
        soilMoisture = readPixelEbSoilMoisture(ebScene, ebForcing);
    } else {
        soilMoisture = fieldRaster(config.soilMoisture, grid, "土壤水分 SM", classes.defaultSoilMoisture, false);
        // DEFERRED[低] 物理: 用户土壤水分截断到 0.05–0.55，而 ERA5 路径（上面）截断到 0–1，两种来源对同一湿度的处理不一致；这个截断还会传入 EB（sellers 土壤阻抗、Johansen 热参数），并非只影响 BSM；另外"大于 1 视为百分比"的判据会把恰为 1.0（100%）或 0.x% 的输入误判；建议：BSM 的截断只在 bsm() 调用处做，EB 使用原值；百分比换算改为配置里的显式单位字段
        // Accept legacy percent input and keep BSM inside its 0.05-0.55 range.
        for (auto& value : soilMoisture) {
            if (!std::isfinite(value)) continue;
            if (value > 1.0f) value /= 100.0f;
            value = std::clamp(value, 0.05f, 0.55f);
        }
    }

    // 步骤 5：光谱准备。统计用到的地类 → 参考太阳光谱与光学波段权重 → PROSPECT 叶片光谱（按地类并行）
    //         → BSM 土壤光谱（按含水量分档并行，只算用到的档；同化时全部分档，因需相邻档求导）。
    //         光学成像用波段平均的反射率；EB 用按太阳光谱分组（solarBins）的光谱。
    // ---------------- spectra ----------------
    std::vector<char> typeUsed(256, 0);
    for (int row = startRow; row < endRow; ++row)
        for (int column = startColumn; column < endColumn; ++column) {
            const float value = type[static_cast<size_t>(row) * grid.width + column];
            if (classes.find(value)) typeUsed[static_cast<size_t>(std::lround(value))] = 1;
        }
    // FIX(2026-11-21 C9): crown / row structure parameters are not simulated; say so instead of ignoring them silently.
    std::vector<std::pair<int, std::string>> ignoredStructureClasses;
    for (int code = 0; code < 256; ++code)
        if (typeUsed[code] && !classes.classes[code].ignoredStructure.empty()) {
            ignoredStructureClasses.push_back({code, classes.classes[code].ignoredStructure});
            log("警告：地类 " + std::to_string(code) + "（" + classes.classes[code].name + "）配置了树冠/垄行结构参数 " +
                classes.classes[code].ignoredStructure + "，本版本未接入（physics/effective_lai.cpp 未调用），按均质冠层处理");
        }
    if (!config.ignoredStructureKeys.empty()) {
        std::string keys;
        for (const auto& key : config.ignoredStructureKeys) keys += (keys.empty() ? "" : "、") + key;
        log("警告：配置中的冠层结构参数 " + keys + " 本版本未接入，按均质冠层处理");
    }
    const bool needSpectra = config.opticalEnabled || eb;
    std::map<int, std::vector<float>> leafReflectance, leafTransmittance, leafRhoBins, leafTauBins, flatGroundBins;
    std::map<int, std::vector<double>> leafBandReflectance, leafBandTransmittance;
    constexpr double cabStep = 2;
    constexpr int cabSamples = 51;
    std::map<int, std::vector<std::array<double, 2>>> leafCabBands;
    std::vector<std::vector<double>> soilBandReflectance(kMoistureSteps + 1);
    std::vector<std::vector<float>> soilBins(kMoistureSteps + 1);
    std::vector<std::vector<std::pair<int, double>>> weights;
    SolarBins solarBins;
    if (needSpectra) {
        progress(5, "计算叶片光谱");
        const auto coeff = readOptCoeff(config.dataDir / "optipar_new.csv");
        const auto esun = readColumn(config.dataDir / "Esun_.dat", kSpectralCount);
        const auto esky = readColumn(config.dataDir / "Esky_.dat", kSpectralCount);
        std::vector<float> irradiance(kSpectralCount);
        for (int index = 0; index < kSpectralCount; ++index) irradiance[index] = esun[index] + esky[index];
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
        const leafoptics::ProspectCoefficients leafCoefficients{coeff.nr, coeff.kab, coeff.kw, coeff.kdm, coeff.ks};
        static_assert(kFirstWavelength == leafoptics::firstWavelength);
        static_assert(kSpectralCount == leafoptics::prospectSampleCount);
        ParallelError errorsLeafSpectra;
        #pragma omp parallel for schedule(dynamic, 1)
        for (int item = 0; item < static_cast<int>(leafTypes.size()); ++item) {
            if (errorsLeafSpectra.failed()) continue;
            try {
                const int code = leafTypes[item];
                const auto& leaf = classes.classes[code].leaf;
                auto spectrum = useLiberty(code) ? leafoptics::needleSpectrum({})
                    : leafoptics::prospect(leafCoefficients, {leaf.cab, leaf.cw, leaf.cdm, leaf.cs, leaf.n});
                leafReflectance.at(code) = std::move(spectrum.reflectance);
                leafTransmittance.at(code) = std::move(spectrum.transmittance);
                if (config.retrieveCab) {
                    auto& lut = leafCabBands.at(code);
                    lut.reserve(cabSamples * weights.size());
                    for (int sample = 0; sample < cabSamples; ++sample) {
                        const auto trial = leafoptics::prospect(leafCoefficients,
                            {static_cast<float>(sample * cabStep), leaf.cw, leaf.cdm, leaf.cs, leaf.n});
                        for (const auto& bandWeights : weights)
                            lut.push_back({std::clamp(bandAverage(trial.reflectance, bandWeights), 0.0, 1.0),
                                           std::clamp(bandAverage(trial.transmittance, bandWeights), 0.0, 1.0)});
                    }
                }
            } catch (...) { errorsLeafSpectra.capture(); }
        }
        errorsLeafSpectra.rethrow("叶片光谱");
        for (const int code : leafTypes) {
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
        log("叶片光谱：PROSPECT " + std::to_string(leafTypes.size() - libertyCount) +
            " 个地类，LIBERTY " + std::to_string(libertyCount) + " 个地类");

        progress(eb ? 7 : 20, "计算 BSM 土壤光谱");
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
            bsm(coeff, classes.soilOptics, static_cast<float>(step) / kMoistureSteps, spectrum);
            if (config.opticalEnabled) {
                std::vector<double> reflectance;
                for (const auto& bandWeights : weights) reflectance.push_back(std::clamp(bandAverage(spectrum, bandWeights), 0.0, 1.0));
                soilBandReflectance[step] = std::move(reflectance);
            }
            if (eb) soilBins[step] = binSpectrum(solarBins, spectrum);
            } catch (...) { errorsBsm.capture(); }
        }
        errorsBsm.rethrow("BSM 土壤光谱");
        // 平地面地类：把常数地面反射率铺成分档光谱（EB 短波用）。此循环遍历的是场景中出现的植被地类 leafTypes；
        // 只有植被地类会走到 groundBins()（水体在其之前直接取表皮温度，Fill/未定义地类被跳过），所以后面用 flatGroundBins.at(code) 读取不会缺项。
        for (const int code : leafTypes)
            if (classes.classes[code].groundKind == GroundKind::Flat)
                flatGroundBins[code] = std::vector<float>(solarBins.size(), classes.classes[code].groundReflectance);
    }

    if (!config.opticalInversionReflectance.empty()) {
        const bool cab = config.retrieveCab;
        const std::string target = cab ? "cab" : "lai";
        const std::string label = cab ? "叶绿素反演" : "叶面积指数反演";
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
        ParallelError errors;
        #pragma omp parallel for schedule(dynamic, 4) reduction(+:good,invalid,clouds)
        for (int row = startRow; row < endRow; ++row) {
            if (errors.failed()) continue;
            try {
                for (int column = startColumn; column < endColumn; ++column) {
                    const size_t p = static_cast<size_t>(row) * grid.width + column;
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
                    const auto& rho = leafBandReflectance.at(code);
                    const auto& tau = leafBandTransmittance.at(code);
                    std::array<int, 64> active{};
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
                    const auto* cabLut = cab ? &leafCabBands.at(code) : nullptr;
                    const auto objective = [&](double candidate) {
                        const double leafArea = cab ? lai[p] : candidate;
                        const double sample = candidate / cabStep;
                        const int lower = std::min(static_cast<int>(sample), cabSamples - 2);
                        const double fraction = sample - lower;
                        double squared = 0;
                        for (int j = 0; j < count; ++j) {
                            const int b = active[j];
                            const double soil = entry->groundKind == GroundKind::Flat ? entry->groundReflectance :
                                soilBandReflectance[moistureStep(soilMoisture[p])][b];
                            double lr = rho[b], lt = tau[b];
                            if (cabLut) {
                                const auto& low = (*cabLut)[lower * bands + b];
                                const auto& high = (*cabLut)[(lower + 1) * bands + b];
                                lr = low[0] + fraction * (high[0] - low[0]);
                                lt = low[1] + fraction * (high[1] - low[1]);
                            }
                            const double prediction = canopyReflectance(leafArea, entry->canopy.hotspot, sun.zenith,
                                sun.azimuth, vza[p], vaa[p], lr, std::min(lt, 1 - lr), soil,
                                config.diffuseFraction, true);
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
                }
            } catch (...) { errors.capture(); }
        }
        errors.rethrow(label);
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
    const bool needComponents = config.thermalEnabled || eb || lsctInversion || assimilate;
    const UtcTime overpassTime = utcFromSeconds(overpass);
    // 过境日在年内的序号（1 起）。
    const int dayOfYear = static_cast<int>(daysFromCivil(overpassTime.year, overpassTime.month, overpassTime.day) -
                                           daysFromCivil(overpassTime.year, 1, 1)) + 1;
    // 步骤 6a：地形辐射输入（可选）。Hill/Ridge：读坡度/密度（/走向）栅格并校验，无效像元置 0，坡度须在 0–90°；
    //          Single：常数或栅格的单一坡；Facet：由 DEM 的 3×3 Sobel 算子求逐像元坡度与坡向
    //          （坡向 = 下坡方向的方位角，自北起顺时针，度，0 = 朝北、90 = 朝东。栅格按
    //          经纬度坐标的 DEM 先按纬度把像元尺寸换算成米；栅格最外一圈无 8 邻域，坡度保持 0。
    // Optional receiving-surface orientation for the shortwave forcing: one plane, a per-pixel DEM
    // slope/aspect field, or a statistical cone + density composite. Elevation correction is independent.
    std::vector<float> terrainSlope, terrainAspect, coneSlope, coneDensity, ridgeSlope, ridgeAspect, ridgeDensity;
    if (config.terrainRadiation == TerrainRadiation::Hill) {
        coneSlope = fieldRaster(config.terrainSlopeField, grid, "山包坡度", 0, false);
        coneDensity = fieldRaster(config.terrainDensityField, grid, "山包密度", 0, false);
        long long invalid = 0;
        for (size_t p = 0; p < grid.size(); ++p) {
            if (!std::isfinite(coneSlope[p]) || coneSlope[p] < 0.0f || coneSlope[p] > 90.0f || !std::isfinite(coneDensity[p])) {
                coneSlope[p] = 0.0f;
                coneDensity[p] = 0.0f;
                ++invalid;
                continue;
            }
            coneDensity[p] = std::clamp(coneDensity[p], 0.0f, 1.0f);
        }
        // FIX(2026-11-21 B-S4): the shortwave forcing integrates max(0, cos i) analytically over the cone azimuths
        // (pixel_forcing.cpp); only the thermal view composite uses 12 azimuth facets (thermal_view.cpp).
        log("地形辐射：山包复合坡（短波按锥面方位解析积分 + 密度，热红外按 12 方位面元合成），坡度/密度来自栅格" + (invalid ? "，无效像元 " + std::to_string(invalid) : ""));
    } else if (config.terrainRadiation == TerrainRadiation::Ridge) {
        ridgeSlope = fieldRaster(config.terrainSlopeField, grid, "山脊坡度", 0, false);
        ridgeAspect = fieldRaster(config.terrainAspectField, grid, "山脊走向", 0, false);
        ridgeDensity = fieldRaster(config.terrainDensityField, grid, "山脊密度", 0, false);
        long long invalid = 0;
        for (size_t p = 0; p < grid.size(); ++p) {
            if (!std::isfinite(ridgeSlope[p]) || ridgeSlope[p] < 0.0f || ridgeSlope[p] > 90.0f ||
                !std::isfinite(ridgeAspect[p]) || !std::isfinite(ridgeDensity[p])) {
                ridgeSlope[p] = 0.0f;
                ridgeAspect[p] = 0.0f;
                ridgeDensity[p] = 0.0f;
                ++invalid;
                continue;
            }
            while (ridgeAspect[p] < 0.0f) ridgeAspect[p] += 360.0f;
            while (ridgeAspect[p] >= 360.0f) ridgeAspect[p] -= 360.0f;
            ridgeDensity[p] = std::clamp(ridgeDensity[p], 0.0f, 1.0f);
        }
        log("地形辐射：山脊复合坡（两坡面 + 走向 + 密度），来自栅格" + (invalid ? "，无效像元 " + std::to_string(invalid) : ""));
    } else if (config.terrainRadiation != TerrainRadiation::None) {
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
            // Geographic grids store pixel sizes in degrees; convert to metres with the local latitude so
            // dz/dx is not inflated by ~1e5 (which would make every slope ~90 degrees).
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
            // FIX(2026-11-24 L5): the 3 x 3 Sobel stencil needs eight neighbours, so the outermost ring of the grid keeps
            // slope 0 (flat). It used to be silent; it is now counted and reported.
            long long ring = 0;   // ring pixels inside the processed region
            for (int row = startRow; row < endRow; ++row)
                for (int column = startColumn; column < endColumn; ++column)
                    if (row == 0 || column == 0 || row == grid.height - 1 || column == grid.width - 1) ++ring;
            if (ring) log("警告：面元法需要 8 邻域，栅格最外一圈的坡度保持 0（按平地处理），处理区域内有 " + std::to_string(ring) +
                          " 个这样的像元；如需地形，请让 DEM 比研究区大一圈");
        }
    }

    // Terrain of the thermal observation operator, shared by the imaging loop, the inversion and the assimilation.
    // FIX(2026-11-21 S-1): built before the inversion (was after it) so the retrieval uses the same terrain operator.
    TerrainFields terrainFields;
    terrainFields.mode = config.terrainRadiation;
    terrainFields.slope = &terrainSlope;
    terrainFields.aspect = &terrainAspect;
    terrainFields.coneSlope = &coneSlope;
    terrainFields.coneDensity = &coneDensity;
    terrainFields.ridgeSlope = &ridgeSlope;
    terrainFields.ridgeAspect = &ridgeAspect;
    terrainFields.ridgeDensity = &ridgeDensity;
    terrainFields.endFraction = config.terrainEndFraction;

    PixelEbProducts ebProducts;
    if (eb) {
        const PixelEbSpectra spectra{solarBins, leafRhoBins, leafTauBins, flatGroundBins, soilBins};
        ebProducts = runPixelEb({ebScene, ebForcing, terrainFields, lai, dem, soilMoisture, spectra, dayOfYear}, components);
        if (ebProducts.convergenceStatus == stream_engine::EnergyConvergence::Aborted) {
            writePixelEbAbortedReport(config, ebProducts);
            return stream_engine::kEnergyConvergenceAbortExit;
        }
    } else if (needComponents) {
        components = readPixelRtTemperatures(config, grid);
    }
    // 组分温度有效性：不在 100–400 K 内的值置为 NaN（输入必须为 K）。
    if (needComponents)
        for (auto& band : components)
            // DEFERRED[低] 错误处理: RT 模式下若组分温度误给成 °C（如 25），会在这里静默变成 NaN，最后只体现为 thermalFailed 计数，没有任何单位提示；建议：统计被剔除的像元，大多数值落在 −50..60 时报错或警告"组分温度须为 K"
            for (auto& value : band) if (!(value >= 100 && value <= 400)) value = kNaN;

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

    // 步骤 8：成像准备：分配光学/热红外/太阳几何的输出缓冲，并为每个土壤地类建立
    //         Hapke 方向发射率表（干端与饱和端各一张）。
    // ---------------- imaging ----------------
    std::vector<std::vector<float>> optical(config.opticalBands.size(), std::vector<float>(config.opticalEnabled ? pixels : 0, kNaN));
    std::vector<std::vector<float>> brightness(config.thermalBands.size(), std::vector<float>(config.thermalEnabled ? pixels : 0, kNaN));
    std::vector<std::vector<float>> surfaceTemperature(config.thermalBands.size(), std::vector<float>(config.thermalEnabled ? pixels : 0, kNaN));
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
        const InversionInputs inputs{config, classes, grid, type, lai, vza, vaa, latitude, longitude, dem, soilMoisture,
                                     soilEmissivityTables, startRow, endRow, startColumn, endColumn, overpass,
                                     inversionStart, inversionSpan, skyLongwave.empty() ? nullptr : &skyLongwave,
                                     skyFromObservations && config.skySource == ImageConfig::SkySource::Auto,
                                     &terrainFields};  // FIX(2026-11-21 S-1)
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
        const AssimilationInputs inputs{config, classes, grid, type, lai, vza, vaa, latitude, longitude, dem, soilMoisture,
                                        eb ? &ebProducts.diffuseFraction : nullptr,
                                        eb ? &ebProducts.forcing[kPixelEbShortwaveBand] : nullptr,
                                        soilEmissivityTables, terrainFields, leafBandReflectance, leafBandTransmittance,
                                        soilBandReflectance, startRow, endRow, startColumn, endColumn, overpass, eb,
                                        ebProducts.solver, assimilationStart, assimilationSpan,
                                        skyLongwave.empty() ? nullptr : &skyLongwave};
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
    std::atomic<int> rowsDone{0}; int progressMark = 0;  // FIX(2026-11-24 E2): main thread only; reports whenever it finishes a row after enough rows are done
    const int rowCount = endRow - startRow;
    const double imageStart = assimilationSpan > 0 ? assimilationStart + assimilationSpan
                            : inversionSpan > 0 ? inversionStart + inversionSpan : (eb ? 70 : 25);
    const double imageSpan = 90 - imageStart;
    progress(imageStart, "逐像元成像");
    ParallelError errorsImaging;
    const int columnCount = endColumn - startColumn;
    constexpr int maxTilePixels = 65536;
    const int columnsPerTile = gpuThermal ? std::max(1, std::min(columnCount, maxTilePixels)) : std::max(1, columnCount);
    const int rowsPerTile = gpuThermal ? maxTilePixels / columnsPerTile : std::max(1, rowCount);
    const int tileRows = rowCount > 0 ? 1 + (rowCount - 1) / rowsPerTile : 0;
    const int tileColumns = columnCount > 0 ? 1 + (columnCount - 1) / columnsPerTile : 0;
    const long long tileCount = static_cast<long long>(tileRows) * tileColumns;
    for (long long tile = 0; tile < tileCount; ++tile) {
        const int rowStart = startRow + static_cast<int>(tile / tileColumns) * rowsPerTile;
        const int columnStart = startColumn + static_cast<int>(tile % tileColumns) * columnsPerTile;
        const int rowEnd = rowStart + std::min(rowsPerTile, endRow - rowStart);
        const int columnEnd = columnStart + std::min(columnsPerTile, endColumn - columnStart);
        const std::size_t tileWidth = columnEnd - columnStart;
        std::vector<ThermalVulkanSample> thermalSamples(gpuThermal ? tileWidth * (rowEnd - rowStart) : 0);
        #pragma omp parallel for schedule(dynamic, 4) reduction(+:invalidInput, invalidType, waterPixels, nightPixels, opticalPixels, thermalPixels, thermalFailed, solarFailed)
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
                if (!image::validPixelLocation(latitude[pixel], longitude[pixel]) || !std::isfinite(viewZenith) || viewZenith < 0 || viewZenith >= 90 || !std::isfinite(viewAzimuth) ||
                    viewAzimuth < -360 || viewAzimuth > 360 || !validLai(leafArea)) { ++invalidInput; continue; }
                const Sun sun = solarPosition(overpass, latitude[pixel], longitude[pixel], dem[pixel]);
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

                if (config.opticalEnabled) {
                    const float moisture = soilMoisture[pixel];
                    // 光学：水体/填充类不成像（只计数）；太阳在地平线以下的像元光学记为空值；土壤像元须有有效含水量。
                    if (waterOrFill) ++waterPixels;
                    else if (sza >= 90) ++nightPixels;
                    else if (entry->groundKind == GroundKind::Flat || std::isfinite(moisture)) {
                        const auto& leafR = leafBandReflectance.at(code);
                        const auto& leafT = leafBandTransmittance.at(code);
                        try {
                            for (size_t band = 0; band < config.opticalBands.size(); ++band) {
                                const double ground = entry->groundKind == GroundKind::Flat ? entry->groundReflectance : soilBandReflectance[moistureStep(moisture)][band];
                                // 叶片透射率上限取 1 − 反射率，保证叶片吸收率非负。
                                const double lr = leafR[band], lt = std::min(leafT[band], 1.0 - leafR[band]);
                                // 直/散分配比例：EB 取求解时记录的水平面比例，否则取配置值；配置为 −1（Erbs 反算）等越界值时，
                                // 由 requestedDiffuseFraction 按过境时刻水平面短波和太阳天顶角反算。
                                double diffuse = eb && std::isfinite(ebProducts.diffuseFraction[pixel])
                                    ? ebProducts.diffuseFraction[pixel] : config.diffuseFraction;
                                if (!(diffuse >= 0.0 && diffuse <= 1.0))
                                    diffuse = requestedDiffuseFraction(
                                        eb && std::isfinite(ebProducts.forcing[kPixelEbShortwaveBand][pixel])
                                            ? ebProducts.forcing[kPixelEbShortwaveBand][pixel] : 0.0,
                                        sza, config.diffuseFraction, dayOfYear);  // FIX(2026-11-21 C7): E0 of the overpass day
                                optical[band][pixel] = static_cast<float>(canopyReflectance(
                                    leafArea, entry->canopy.hotspot, sza, saa, view, viewAzimuth, lr, lt, ground,
                                    diffuse, sza < 90.0));
                            }
                            ++opticalPixels;
                        } catch (const std::exception&) { for (auto& band : optical) band[pixel] = kNaN; ++invalidInput; }
                    } else ++invalidInput;
                }

                // 热红外：用与反演、同化共用的观测算子合成各波段亮温与发射率归一化表面温度；填充类不成像；
                // 地形面元背向传感器或求值失败（如组分温度缺失）计入 thermalFailed。
                if (config.thermalEnabled && entry->surface != SurfaceKind::Fill) {
                    // Shared observation operator (app/thermal_view.cpp): the assimilation evaluates exactly this code on
                    // dual numbers, so a simulated image and the analysis operator can never drift apart. Facet slope
                    // geometry and hill / ridge sub-pixel composites are handled inside thermalSceneAt / thermalPixel.
                    ThermalScene scene;
                    if (!thermalSceneAt(terrainFields, pixel, sza, saa, viewZenith, viewAzimuth, scene)) { ++thermalFailed; continue; }
                    setThermalMaterial(scene, config, *entry, soilEmissivityTables, code);
                    scene.skyTemperature = skyLongwave.empty() ? std::numeric_limits<double>::quiet_NaN()
                                                               : skyTemperatureFromLongwave(skyLongwave[pixel]);
                    // Physical value: wetter soil emits more, so the radiance synthesis uses the water-content value.
                    const double pixelMoisture = std::isfinite(soilMoisture[pixel])
                        ? static_cast<double>(soilMoisture[pixel])
                        : static_cast<double>(classes.defaultSoilMoisture);
                    const std::array<double, 4> temperatures{components[0][pixel], components[1][pixel],
                                                             components[2][pixel], components[3][pixel]};
                    if (gpuThermal) {
                        std::array<double, 4> weights, fixed;
                        double reflectivity;
                        if (!thermalSceneWeights(scene, leafArea, pixelMoisture, weights, fixed, reflectivity)) {
                            ++thermalFailed;
                            continue;
                        }
                        ThermalVulkanSample sample;
                        bool valid = true;
                        double normalizer = 0.0;
                        for (std::size_t k = 0; k < weights.size(); ++k) {
                            if (!std::isfinite(temperatures[k]) && (weights[k] > 0.0 || fixed[k] > 0.0)) valid = false;
                            sample.weights[k] = static_cast<float>(weights[k]);
                            sample.temperaturesK[k] = std::isfinite(temperatures[k]) ? static_cast<float>(temperatures[k]) : 0.0f;
                            if (fixed[k] > 0.0) normalizer += fixed[k];
                        }
                        if (!valid) {
                            ++thermalFailed;
                            continue;
                        }
                        sample.observation = {static_cast<float>(std::clamp(normalizer, 1e-6, 1.0)), static_cast<float>(reflectivity),
                            std::isfinite(scene.skyTemperature) ? static_cast<float>(scene.skyTemperature) : 0.0f, 1.0f};
                        thermalSamples[(row - rowStart) * tileWidth + (column - columnStart)] = sample;
                        continue;
                    }
                    std::vector<double> bandBrightness, bandSurface;
                    if (thermalPixel<double>(scene, temperatures, static_cast<double>(leafArea), pixelMoisture, thermalWavelengths,
                                             bandBrightness, bandSurface)) {
                        for (size_t band = 0; band < config.thermalBands.size(); ++band) {
                            brightness[band][pixel] = static_cast<float>(bandBrightness[band]);
                            surfaceTemperature[band][pixel] = static_cast<float>(bandSurface[band]);
                        }
                        ++thermalPixels;
                    } else {
                        for (size_t band = 0; band < config.thermalBands.size(); ++band) brightness[band][pixel] = surfaceTemperature[band][pixel] = kNaN;
                        ++thermalFailed;
                    }
                }
                } catch (...) {
                    // 2026-12-01 健壮优先：单个像元成像抛异常只让该像元的光学/热红外值为空，其余像元照常成像。
                    // Robust-first: a throwing pixel is blanked, the others are still imaged.
                    errorsImaging.tolerate();
                    const size_t bad = static_cast<size_t>(row) * grid.width + column;
                    for (auto& band : optical) if (!band.empty()) band[bad] = kNaN;
                    for (auto& band : brightness) if (!band.empty()) band[bad] = kNaN;
                    for (auto& band : surfaceTemperature) if (!band.empty()) band[bad] = kNaN;
                    ++invalidInput;
                }
            }
            if (columnEnd == endColumn) {
                const int done = ++rowsDone;
                if (isMainThread() && done >= progressMark + std::max(1, rowCount / 40) && (progressMark = done, true)) progress(imageStart + imageSpan * done / rowCount, "逐像元成像");
            }
            } catch (...) { errorsImaging.capture(); }
        }
        errorsImaging.rethrow("逐像元成像");
        if (!gpuThermal) continue;
        const auto offset = static_cast<std::size_t>(rowStart) * grid.width + columnStart;
        gpuThermal->render(thermalSamples, thermalWavelengths, offset, grid.width, tileWidth, brightness, surfaceTemperature);
        for (std::size_t i = 0; i < thermalSamples.size(); ++i) {
            if (thermalSamples[i].observation[3] == 0.0f) continue;
            const auto pixel = offset + (i / tileWidth) * grid.width + i % tileWidth;
            bool valid = true;
            for (std::size_t band = 0; band < thermalWavelengths.size(); ++band)
                valid = valid && std::isfinite(brightness[band][pixel]) && std::isfinite(surfaceTemperature[band][pixel]);
            if (valid) ++thermalPixels;
            else {
                for (std::size_t band = 0; band < thermalWavelengths.size(); ++band)
                    brightness[band][pixel] = surfaceTemperature[band][pixel] = kNaN;
                ++thermalFailed;
            }
        }
    }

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
    if (config.thermalEnabled) {
        execution.Add("thermalObservation", gpuThermal ? "vulkan" : "cpu");
        execution.Add("thermalWeights", "cpu");
    }
    if (config.opticalEnabled) execution.Add("optical", "cpu");
    if (eb) execution.Add("energyBalance", "cpu");
    if (gpuThermal) {
        execution.Add("device", gpuThermal->deviceName());
        summary.Add("execution", execution);
    }
    CPLJSONObject stageReport;
    stageReport.Add("schemaVersion", 1);
    stageReport.Add("solver", eb ? "pixeleb" : "pixelrt");
    stageReport.Add("backend", gpuThermal ? "gpu" : "cpu");
    stageReport.Add("stages", execution);
    if (gpuThermal) stageReport.Add("device", gpuThermal->deviceName());
#ifdef _OPENMP
    stageReport.Add("threads", omp_get_max_threads());
#endif
    std::cout << "STREAM_STAGE_BACKENDS\t" << stageReport.Format(CPLJSONObject::PrettyFormat::Plain) << std::endl;
    summary.Add("atmosphere", "none (top-of-canopy)");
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
    counts.Add("invalidInputPixels", static_cast<GInt64>(invalidInput));
    counts.Add("laiOutOfRangePixels", static_cast<GInt64>(laiOutOfRange));  // vegetation, LAI outside [0, 20]
    counts.Add("laiNoDataPixels", static_cast<GInt64>(laiNoData));
    counts.Add("unknownTypePixels", static_cast<GInt64>(invalidType));
    counts.Add("waterOrFillPixels", static_cast<GInt64>(waterPixels));
    counts.Add("nightPixels", static_cast<GInt64>(nightPixels));
    counts.Add("solarFailedPixels", static_cast<GInt64>(solarFailed));
    counts.Add("thermalFailedPixels", static_cast<GInt64>(thermalFailed));
    summary.Add("counts", counts);
    CPLJSONObject temperatureInfo;
    temperatureInfo.Add("mode", eb ? "eb" : "rt");
    CPLJSONArray products;

    const std::vector<std::string> geometryNames{"solar zenith angle (deg)", "solar azimuth angle (deg)"};
    writeTiff(outputDir / "solar_geometry.tif", grid, solar, geometryNames);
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
        writeTiff(outputDir / "optical_reflectance.tif", grid, optical, names);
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
        writeTiff(outputDir / "tir_brightness_temperature.tif", grid, brightness, brightnessNames);
        writeTiff(outputDir / "tir_surface_temperature.tif", grid, surfaceTemperature, surfaceNames);
        products.Add("tir_brightness_temperature.tif");
        products.Add("tir_surface_temperature.tif");
        summary.Add("thermal", stats);
    }
    if (eb) {
        const bool hasPosterior = !ebComponents[0].empty();
        writePixelEbProducts(config, grid, ebForcing, ebProducts, hasPosterior ? ebComponents : components,
                             hasPosterior ? &components : nullptr, summary, temperatureInfo, products);
    }
    summary.Add("temperature", temperatureInfo);
    // FIX(2026-11-21 C9): the canopy structure actually simulated, and any crown / row inputs that were not used.
    {
        CPLJSONObject structure;
        structure.Add("model", "homogeneous");
        structure.Add("note", "crown / row structure (physics/effective_lai.cpp) is not connected in this version; every canopy is a homogeneous turbid medium");
        CPLJSONArray ignoredClasses, ignoredKeys;
        for (const auto& [code, keys] : ignoredStructureClasses) {
            CPLJSONObject item;
            item.Add("code", code);
            item.Add("keys", keys);
            ignoredClasses.Add(item);
        }
        for (const auto& key : config.ignoredStructureKeys) ignoredKeys.Add(key);
        structure.Add("ignoredClassParameters", ignoredClasses);
        structure.Add("ignoredConfigKeys", ignoredKeys);
        summary.Add("canopyStructure", structure);
    }
    summary.Add("products", products);
    // 2026-12-01 健壮优先：本次运行中“可疑但已继续”的事件（像元级异常被容忍、阶段降级、收敛未达标等）。
    // degraded=true 表示至少有一项降级或可疑；不影响退出码，产品照常写出。
    // Suspicious-but-survived events of this run; products are written regardless.
    {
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

    log("光学有效像元 " + std::to_string(opticalPixels) + "，热红外有效像元 " + std::to_string(thermalPixels) + "，输入无效 " +
        std::to_string(invalidInput) + "，未知地类 " + std::to_string(invalidType) +
        (config.opticalEnabled ? "，水体/填充值 " + std::to_string(waterPixels) + "，夜间 " + std::to_string(nightPixels) : ""));
    if (config.opticalEnabled && nightPixels) log("警告：部分像元太阳在地平线以下，光学反射率记为空值");
    log("完成，耗时 " + format(elapsed, 1) + " 秒，输出 " + utf8FromPath(outputDir));
    progress(100, "完成");
    return ebProducts.convergenceStatus == stream_engine::EnergyConvergence::Warning
        ? stream_engine::kEnergyConvergenceWarningExit : 0;
}

}  // namespace stream


