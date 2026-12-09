#include "pixeleb.h"

#include "pixelebio.h"
#include "energy.h"
#include "forcing/pixel_forcing.h"
#include "../shared/io/utc.h"
#include "shortwave.h"
#include "cone_energy.h"
#include "structured_shortwave.h"
#include "urban_energy.h"
#include "../shared/imaging/image.h"
#include "../shared/imaging/parallel_error.h"
#include "../shared/imaging/physics/constants.h"
#include "../shared/imaging/physics/soil_emissivity.h"
#include "../shared/imaging/physics/spa.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>

namespace stream {
namespace {

using image::format;
using image::isMainThread;
using image::kMoistureSteps;
using image::log;
using image::moistureStep;
using image::progress;

constexpr int kBaseFluxBands = 18;

bool validForcing(const Forcing& f)
{
    return std::isfinite(f.ta) && std::isfinite(f.ea) && std::isfinite(f.p) && std::isfinite(f.wind) &&
           std::isfinite(f.shortwave) && std::isfinite(f.longwave);
}

// 结构：单个像元 EB 推进到过境时刻的结果：过境节点诊断 result、进入过境节点前的状态 before
// （同化隐式导数需要冻结的土壤热历史）、过境节点的强迫 meteo 与短波吸收 shortwave、
// 射束入射角 sza（水平面 = 太阳天顶角）、时间步 dt（s）、是否受光 lit。
struct EbRun {
    EnergyDiagnostics result;
    double partitionLimited = 0.0, diffuse = std::numeric_limits<double>::quiet_NaN();
    EnergyState before;  // state entering the overpass node (soil heat history of the implicit derivative)
    Forcing meteo;
    ShortwaveAbsorption shortwave;
    double sza = 0.0, dt = 3600.0;  // sza: beam incidence angle of the receiving surface (= SZA when flat)
    bool lit = false;
};

double nodeDuration(const std::vector<double>& nodes, size_t node)
{
    return node == 0 ? 3600.0 : nodes[node] - nodes[node - 1];
}

// Keep exact warm-up state across the scene-wide barriers. Timing and allocation overhead are
// shared across the scene. Only the chosen soil method's history or profile is stored per pixel.
class PixelMarchState {
public:
    PixelMarchState(size_t pixels, SoilHeatMethod method, const std::vector<double>& nodes)
        : method_(method)
    {
        if (nodes.size() <= 1) return;
        if (method_ == SoilHeatMethod::Depth) {
            std::vector<double> profile;
            initializeColumn(profile, 0.0, 0.0, 0.0);
            soilSize_ = profile.size();
        } else if (method_ == SoilHeatMethod::Surface) {
            SoilThermalState history;
            history.history = {0.0};
            for (size_t node = 0; node + 1 < nodes.size(); ++node) {
                advanceThermalState(0.0, history, nodeDuration(nodes, node), {}, false);
                intervals_.push_back(history.intervals);
                soilSize_ = std::max(soilSize_, history.history.size());
            }
        }
        values_.resize(pixels * stride());
        active_.resize(pixels);
    }

    bool active(size_t pixel) const { return active_[pixel] != 0; }
    void retire(size_t pixel) { active_[pixel] = 0; }

    void store(size_t pixel, const EnergyState& state)
    {
        auto* values = values_.data() + pixel * stride();
        values[0] = state.leafSunlit;
        values[1] = state.leafShaded;
        values[2] = state.inverseObukhov;
        values[3] = state.sceneSensible;
        const auto storeSoil = [&](double* slot, double temperature, const SoilThermalState& soil) {
            if (method_ == SoilHeatMethod::Direct) {
                *slot = temperature;
            } else {
                const auto& profile = method_ == SoilHeatMethod::Depth ? soil.profile : soil.history;
                std::copy(profile.begin(), profile.end(), slot);
            }
        };
        storeSoil(values + 4, state.soilSunlit, state.soilSunState);
        storeSoil(values + 4 + soilSize_, state.soilShaded, state.soilShadeState);
        active_[pixel] = 1;
    }

    EnergyState load(size_t pixel, size_t previousNode) const
    {
        const auto* values = values_.data() + pixel * stride();
        EnergyState state;
        state.leafSunlit = values[0];
        state.leafShaded = values[1];
        state.inverseObukhov = values[2];
        state.sceneSensible = values[3];
        const auto loadSoil = [&](const double* slot, SoilThermalState& soil) {
            if (method_ == SoilHeatMethod::Depth) {
                soil.profile.assign(slot, slot + soilSize_);
            } else if (method_ == SoilHeatMethod::Surface) {
                soil.intervals = intervals_[previousNode];
                soil.history.assign(slot, slot + soil.intervals.size() + 1);
            }
            return *slot;
        };
        state.soilSunlit = loadSoil(values + 4, state.soilSunState);
        state.soilShaded = loadSoil(values + 4 + soilSize_, state.soilShadeState);
        return state;
    }

private:
    size_t stride() const { return 4 + 2 * soilSize_; }

    SoilHeatMethod method_;
    size_t soilSize_ = 1;
    std::vector<std::vector<double>> intervals_;
    std::vector<double> values_;
    std::vector<std::uint8_t> active_;
};

class PixelEbSolve {
public:
    explicit PixelEbSolve(const PixelEbInputs& inputs)
        : inputs_(inputs),
          initialLastHour_(std::min<int64_t>(inputs.forcing.marchStartHour + 23, inputs.forcing.source->lastHour()))
    {}

    PixelEbProducts solveScene(std::array<std::vector<float>, 4>& components);
    bool solveAtControls(size_t pixel, const EbControls& controls, EbOutcome& outcome);

private:
    PixelForcing pixelForcing(size_t pixel) const;
    EnergySurface buildSurface(const ClassParameters& entry, double leafArea, double moisture, double vcmax,
                               double height = std::numeric_limits<double>::quiet_NaN(),
                               double deepTemperature = std::numeric_limits<double>::quiet_NaN()) const;
    // 2026-12-09 方法选项（决定 #7）：本像元的深层土温（K）：deepSoilTemperature，否则起转起点的 ERA5 stl4，否则 NaN（保持初值）。
    double deepSoilTemperature(const PixelForcing& forcing) const;
    // 2026-12-08：逐像元植被参数（PixelEbInputs::leafKeys / vcmax / canopyHeight）；没给时返回地类值。
    int pixelLeafKey(size_t pixel, int code) const;
    double pixelVcmax(size_t pixel, double classValue) const;
    double pixelHeight(size_t pixel) const;
    const std::vector<float>& groundBins(const ClassParameters& entry, int code, double moisture) const;
    void leafBins(int code, const std::vector<float>*& rho, const std::vector<float>*& tau) const;
    EnergyState initialState(const PixelForcing& forcing, double temperatureCap);
    bool solveNode(size_t pixel, size_t node, const EnergySurface& surface, const OpticalSpectra& spectra,
                   const PixelForcing& forcing, EnergyState& state, EbRun& run, bool captureBefore = false,
                   const CanopyStructure* structure = nullptr, const CanopyNodes* structureNodes = nullptr,
                   const ConeShape* cone = nullptr, const CanopyStructure* coneStructure = nullptr,
                   const RowHemisphere* rowTable = nullptr) const;
    bool solveUrbanNode(size_t pixel, size_t node, const EnergySurface& surface, const UrbanEnergySetup& setup,
                        const std::vector<float>& rho, const std::vector<float>& tau, const PixelForcing& forcing,
                        UrbanEnergyState& state, UrbanEnergyResult& result, double& diffuse) const;

    const PixelEbInputs inputs_;
    const int64_t initialLastHour_;
    const std::vector<float> noSpectrum_;
    std::atomic<long long> initialLaterHour_{0}, initialDayMean_{0};
    // 2026-12-09 方法选项（决定 #2、#7）：运行结束时汇总成一条 warning 的情况。
    mutable std::atomic<bool> kbClamped_{false}, kbLegacyIgnored_{false};
    mutable std::atomic<long long> stl4Invalid_{0};
};

double PixelEbSolve::deepSoilTemperature(const PixelForcing& forcing) const
{
    const auto& config = inputs_.scene.config;
    if (config.soilHeatMethod != SoilHeatMethod::Depth || config.soilBottomBoundary != stream::unified::SoilBottomBoundary::fixedTemperature)
        return std::numeric_limits<double>::quiet_NaN();
    if (std::isfinite(config.deepSoilTemperature)) return config.deepSoilTemperature;
    if (inputs_.forcing.deepSoilFromStl4) {
        const double value = forcing.temperature("stl4", inputs_.forcing.marchStart);
        if (std::isfinite(value) && value > 200.0 && value < 350.0) return value;
        ++stl4Invalid_;
    }
    return std::numeric_limits<double>::quiet_NaN();
}

// 作用：构造某像元的 PixelForcing（强迫的空间双线性、时间线性插值）。有 z 且给出 DEM 时，
// 高程差 shift = DEM − 强迫网格海拔（orography = z / g），用于气温与气压的高程订正；
// 同时传入坡面（单一坡 / DEM 面元）的坡度、坡向与直射/散射分配比例。统计锥复合地形不经这里倾斜（见 solveNode 的 cone 分支）。
PixelForcing PixelEbSolve::pixelForcing(size_t pixel) const
{
    const auto& scene = inputs_.scene;
    const auto& terrain = inputs_.terrain;
    const auto& pack = *inputs_.forcing.source;
    const double latitude = scene.latitude[pixel];
    const double longitude = scene.longitude[pixel];
    double shift = 0.0;
    if (inputs_.forcing.elevationCorrection && std::isfinite(inputs_.dem[pixel])) {
        const double orography = pack.at("z", 0, pack.weights(latitude, longitude)) / kGravity;
        if (std::isfinite(orography)) shift = inputs_.dem[pixel] - orography;
    }
    const auto angle = [pixel](const std::vector<float>* field) {
        return field && !field->empty() ? (*field)[pixel] : 0.0;
    };
    return PixelForcing(pack, latitude, longitude, shift, angle(terrain.slope), angle(terrain.aspect),
                        scene.config.diffuseFraction);
}

// 作用：由地类参数、LAI、土壤含水量与 Vcmax 组装能量平衡输入 EnergySurface。
// 土壤地类：宽带发射率按含水量在干端与饱和端之间插值，导热率/体积热容与土壤阻抗取自配置
// （可选由含水量按 Johansen 公式给出）；冰雪地类设组分温度上限为融化点，多余能量记为融化热汇。
int PixelEbSolve::pixelLeafKey(size_t pixel, int code) const
{
    const auto* keys = inputs_.leafKeys;
    return keys && pixel < keys->size() && (*keys)[pixel] >= 0 ? (*keys)[pixel] : code;
}

double PixelEbSolve::pixelVcmax(size_t pixel, double classValue) const
{
    const auto* values = inputs_.vcmax;
    return values && pixel < values->size() && std::isfinite((*values)[pixel]) ? (*values)[pixel] : classValue;
}

double PixelEbSolve::pixelHeight(size_t pixel) const
{
    const auto* values = inputs_.canopyHeight;
    return values && pixel < values->size() && std::isfinite((*values)[pixel]) ? (*values)[pixel]
                                                                              : std::numeric_limits<double>::quiet_NaN();
}

EnergySurface PixelEbSolve::buildSurface(const ClassParameters& entry, double leafArea, double moisture, double vcmax, double height,
                                         double deepTemperature) const
{
    const auto& config = inputs_.scene.config;
    const auto& classes = inputs_.scene.classes;
    EnergySurface surface;
    surface.lai = leafArea;
    surface.height = std::isfinite(height) && height > 0.0 ? height : entry.canopy.height;  // 2026-12-08：逐像元冠层高度
    surface.leafWidth = entry.canopy.leafWidth;
    surface.hotspot = entry.canopy.hotspot;
    // 2026-12-08 参数统一：叶片发射率取地类值（与热红外成像同一个值；energy.leafEmissivity 写了时 image.cpp 已改写地类表）。
    surface.leafEmissivity = std::clamp(1.0 - entry.leaf.reflTir - entry.leaf.transTir, 0.01, 1.0);
    surface.soilMoisture = moisture;
    // 冰雪（15）：273.15 K 上限与融化通量已实现（2026-11-24 iceMelt，见下两行；超出部分能量记为融化通量）。
    // DEFERRED[低] 物理：饱和水汽压对冰面仍用水面 Tetens（energy.cpp），未改用冰面公式。
    surface.ground = entry.ground;
    // FIX(2026-11-24 ice melt): snow / ice grounds cannot exceed the melting point; the surplus is a melt flux.
    if (config.iceMelt && entry.ice) surface.temperatureCap = kKelvin;
    if (entry.groundKind == GroundKind::Soil) {
        // Wet soil emits more: the broadband emissivity follows the
        // pixel water content between the dry value and saturation. The dry value is the class
        // ground.emissivity (shared with the imaging; overridden by energy.soilEmissivity when given).
        surface.ground.emissivity = soilEmissivityAtMoisture(entry.ground.emissivity, config.soilEmissivityWet, surface.soilMoisture);
        // 2026-12-08：导热率、体积热容、表面阻抗及其方法缺省取地类表（classes.json soil.* / classTable，已在 entry.ground），
        // 只有运行配置写了 temperature.energy 的对应键才覆盖（此前总用配置缺省值，地类表与 classTable 的这几项不生效）。
        if (config.soilConductivitySet) surface.ground.conductivity = config.soilConductivity;
        if (config.soilVolumetricCapacitySet) surface.ground.volumetricCapacity = config.soilVolumetricCapacity;
        if (config.soilResistanceMethodSet) surface.ground.moistureResistance = config.soilResistanceFromMoisture;
        if (config.soilResistanceValueSet)
            surface.ground.fixedResistance = config.soilResistance;  // FIX(2026-11-21 B-S1): range-checked in config.cpp (0, 1e5]
        if (config.soilThermalFromMoisture)
            johansenSoilThermal<double>(surface.ground.saturatedMoisture, surface.soilMoisture,
                                        surface.ground.conductivity, surface.ground.volumetricCapacity);
    }
    surface.leaf = entry.photosynthesis;
    surface.leaf.vcmax = static_cast<float>(vcmax);
    // 2026-12-03: leaf water stress beta(theta) follows the soil moisture under the canopy (soil grounds only).
    surface.leaf.moistureStress = config.leafStressFromMoisture && entry.groundKind == GroundKind::Soil;
    surface.leaf.stressWiltingWetness = static_cast<float>(config.stressWiltingWetness);
    surface.leaf.stressCriticalWetness = static_cast<float>(config.stressCriticalWetness);
    surface.aero = classes.aerodynamics;
    surface.aero.minWindSpeed = config.minWindSpeed;
    surface.aero.maxResistance = config.maxAerodynamicResistance;
    // 2026-12-09 方法选项（决定 #2）：kB⁻¹ 的方法。surface.ground.heatRoughnessKb > 0 是进入阻抗的常数 kB⁻¹（覆盖公式），0 = 公式。
    //   constant：运行配置 heatRoughnessKb > 0 → 它；否则用户 classTable 旧写法 ground.heatRoughnessKb > 0 → 它；否则地类常数表
    //     ground.heatRoughnessKbConstant（classes.json，缺省 ln 10）；> 25 夹到 25（共用库 constantHeatRoughnessKb）并警告。
    //   没写方法键（缺省 formula）：用户 classTable 旧写法 ground.heatRoughnessKb > 0 仍按该地类常数覆盖（旧工程不变）。
    //   显式 formula：一律按公式，classTable 旧写法的值不用（警告）。
    {
        namespace ue = stream::unified;
        const double legacy = entry.ground.heatRoughnessKb;
        double kb = 0.0;
        if (config.heatRoughnessMethod == ue::HeatRoughnessMethod::constant) {
            const double value = config.heatRoughnessKb > 0.0 ? config.heatRoughnessKb : legacy > 0.0 ? legacy : entry.ground.heatRoughnessKbConstant;
            const auto constant = ue::constantHeatRoughnessKb(value);
            if (constant.fellBack && value > ue::kKbMax) kbClamped_ = true;
            kb = constant.value;
        } else if (!config.heatRoughnessMethodSet && legacy > 0.0) {
            if (legacy > ue::kKbMax) kbClamped_ = true;
            kb = std::min(legacy, ue::kKbMax);
        } else if (legacy > 0.0) kbLegacyIgnored_ = true;
        surface.ground.heatRoughnessKb = kb;
    }
    // 2026-12-09 方法选项（决定 #1、#6）。
    surface.stabilityCorrection = config.stabilityCorrection != stream::unified::StabilityCorrection::off;
    surface.canopyNetwork = config.canopyResistanceNetwork;
    // 2026-12-09 方法选项（决定 #7）：深层土柱（depth）固定温度下边界；deepTemperature 为 NaN 时保持起转初值（见 heat_conduction.cpp）。
    if (config.soilHeatMethod == SoilHeatMethod::Depth && config.soilBottomBoundary == stream::unified::SoilBottomBoundary::fixedTemperature) {
        surface.ground.fixedBottom = true;
        surface.ground.bottomTemperature = deepTemperature;
    }
    // 2026-12-08：参考高度缺省取地类表 atmosphere.referenceHeight（内置 15 m），配置写了 energy.referenceHeight 才覆盖。
    surface.referenceHeight = config.referenceHeightSet ? config.referenceHeight : classes.referenceHeight;
    surface.co2 = classes.co2;
    surface.o2 = classes.o2;
    surface.stomatalG0 = config.stomatalG0;
    surface.diffuseFraction = config.diffuseFraction;
    surface.enforceSolarLimit = config.enforceSolarLimit;
    surface.dayOfYear = inputs_.dayOfYear;
    surface.soilHeatMethod = config.soilHeatMethod;
    surface.robustTemperature = config.robustTemperature;
    surface.soilHeatFraction = config.soilHeatFraction;
    surface.maxIterations = config.maxIterations;
    return surface;
}

// 作用：地面反射率的分档光谱：平地面取该地类的常数谱，土壤按含水量分档取 BSM 谱。
const std::vector<float>& PixelEbSolve::groundBins(const ClassParameters& entry, int code, double moisture) const
{
    return entry.groundKind == GroundKind::Flat ? inputs_.spectra.flatGround.at(code)
        : inputs_.spectra.soil[moistureStep(static_cast<float>(moisture))];
}

void PixelEbSolve::leafBins(int code, const std::vector<float>*& rho, const std::vector<float>*& tau) const
{
    const auto& leafReflectance = inputs_.spectra.leafReflectance;
    const auto& leafTransmittance = inputs_.spectra.leafTransmittance;
    const auto leafRho = leafReflectance.find(code), leafTau = leafTransmittance.find(code);
    rho = leafRho != leafReflectance.end() ? &leafRho->second : &noSpectrum_;
    tau = leafTau != leafTransmittance.end() ? &leafTau->second : &noSpectrum_;
}

// 作用：EB 起转起点的初始温度。土壤、叶片与土壤热历史的初温全部取起点 2 m 气温 t2m；
// 起点值无效时依次退回起点后第一个有效 t2m、首个模拟日平均气温（计数，并只在日志警告一次）。
EnergyState PixelEbSolve::initialState(const PixelForcing& forcing, double temperatureCap)
{
    const auto& config = inputs_.scene.config;
    const auto& weather = inputs_.forcing;
    const double marchStart = weather.marchStart;
    const int64_t ebDayStartHour = weather.marchStartHour;
    // FIX(2026-11-24): every initial temperature of the EB march (soil sunlit/shaded, leaf sunlit/shaded, the soil heat
    // history of the semi-infinite method and every layer of the `depth` column) is the 2 m air temperature t2m at the
    // march start. The soil temperature is not known with certainty, so ERA5 skt/stl1/stl2 are deliberately not used
    // (the user's decision: all initial values from air temperature). With only a few spin-up nodes (default 7) the
    // air temperature at the start is closer to the state at the start than the mean air temperature of the whole day
    // (24 h from the start, mostly after the overpass), which was the former leaf start (the soil started from skt).
    // Fallbacks: the first valid t2m after the start, then the mean over the first simulated day (counted, logged once).
    const auto plausible = [](double value) { return std::isfinite(value) && value > 180.0 && value < 340.0; };
    double initial = forcing.temperature("t2m", marchStart);
    if (!plausible(initial)) {
        initial = std::numeric_limits<double>::quiet_NaN();
        for (int64_t hour = ebDayStartHour + 1; hour <= initialLastHour_ && !plausible(initial); ++hour) {
            const double value = forcing.temperature("t2m", static_cast<double>(hour) * 3600.0);
            if (plausible(value)) { initial = value; ++initialLaterHour_; }
        }
        if (!plausible(initial)) {
            double initialSum = 0.0;
            int initialCount = 0;
            for (int64_t hour = ebDayStartHour; hour <= initialLastHour_; ++hour) {
                const double value = forcing.temperature("t2m", static_cast<double>(hour) * 3600.0);
                if (std::isfinite(value)) { initialSum += value; ++initialCount; }
            }
            initial = initialCount > 0 ? initialSum / initialCount : forcing.temperature("t2m", marchStart);
            ++initialDayMean_;
        }
    }
    if (temperatureCap > 0.0 && initial > temperatureCap) initial = temperatureCap;
    EnergyState state;
    state.soilSunlit = state.soilShaded = initial;
    state.leafSunlit = state.leafShaded = initial;
    state.soilSunState.history = {initial};
    state.soilShadeState.history = {initial};
    if (config.soilHeatMethod == SoilHeatMethod::Depth) {
        // 2026-12-09 方法选项（决定 #7）：固定温度下边界且深层温度已知时，初始剖面线性过渡到 3 m 处的深层温度（否则均匀）。
        initializeColumn(state.soilSunState.profile, initial, initial, initial, deepSoilTemperature(forcing));
        state.soilShadeState.profile = state.soilSunState.profile;
    }
    return state;
}

// Solve one time node for a pixel. A failed input check leaves the state unchanged.
bool PixelEbSolve::solveNode(size_t pixel, size_t node, const EnergySurface& surface, const OpticalSpectra& spectra,
                             const PixelForcing& forcing, EnergyState& state, EbRun& run, bool captureBefore,
                             const CanopyStructure* structure, const CanopyNodes* structureNodes, const ConeShape* cone,
                             const CanopyStructure* coneStructure, const RowHemisphere* rowTable) const
{
    const auto& config = inputs_.scene.config;
    const auto& latitude = inputs_.scene.latitude;
    const auto& longitude = inputs_.scene.longitude;
    const auto& dem = inputs_.dem;
    const auto& nodes = inputs_.forcing.nodes;
    const auto& solarBins = inputs_.spectra.solar;
    const double leafArea = surface.lai;
    const double time = nodes[node];
    // 2026-12-08 公式统一（规范 §1.20）：SPA 做大气折射，气压与气温取本时次气象（无效时 solarPosition 内部取标准大气）。
    Forcing meteo = forcing.at(time);
    const Sun sun = solarPosition(time, latitude[pixel], longitude[pixel], dem[pixel], meteo.p, meteo.ta - 273.15);
    if (!sun.ok) return false;
    // FIX(2026-11-24 L4): each node uses its own day of year (E0 in Erbs / the clear-sky DNI limit); with a spin-up
    // that crosses 00 UTC the earlier nodes used to take the overpass day. The overpass node itself is unchanged.
    const UtcTime nodeTime = utcFromSeconds(time);
    const int dayOfYear = static_cast<int>(daysFromCivil(nodeTime.year, nodeTime.month, nodeTime.day) -
                                           daysFromCivil(nodeTime.year, 1, 1)) + 1;
    if (!validForcing(meteo)) return false;
    // Receiving-surface shortwave (2026-11-20). Terrain: split the horizontal flux (DNI limit at the true
    // SZA), tilt direct by cos i and diffuse by the sky view, then solve with that fixed share and the local
    // beam incidence angle (canopy extinction, sunlit fractions, longwave split). Flat: unchanged.
    const SurfaceShortwave surfaceFlux = forcing.surfaceShortwave(time, sun.zenith, dayOfYear, config.enforceSolarLimit, sun.azimuth);
    // FIX(2026-11-21 C10): the horizontal flux of the node uses the same SPA sun as the beam geometry below
    // (Forcing::shortwave decided "sun up" with the NOAA approximation).
    meteo.shortwave = surfaceFlux.horizontal;
    if (cone) {
        // 2026-12-06（TiRT 移植 T3b）：统计锥复合地形。水平面的全球短波按引擎的直散分配（DNI 上限在真实天顶角）
        // 分到 13 个面元群（平地 + 12 个锥面方位），各面元群按平面闭合（均质 hom3 / 垄行 row3 / 树冠 crown2，
        // 锥面 LAI 乘 cos β、垄行走向换到局地）求吸收，再加面元群之间的互易漫射交换（terrain_energy）。
        // 长波同样按面元群合成（ConeLongwaveLinear）；场景通量的土壤项按土壤表面积 / 水平面积加权。
        const double dt = nodeDuration(nodes, node);
        const bool lit = sun.zenith < 90.0;
        const CanopyStructure used = coneStructure ? *coneStructure : CanopyStructure{};
        ConeRadiation radiation;
        buildConeRadiation(radiation, *cone, used, leafArea, used.kind == CanopyKind::Row ? rowTable : nullptr, sun.zenith,
                           sun.azimuth);
        // Diagnostics (requested / admissible diffuse share, DNI limit, clearness) of the horizontal flux.
        ShortwaveAbsorption shortwave = absorbShortwave(solarBins, OpticalSpectra{}, leafArea, meteo.shortwave, sun.zenith,
                                                        dayOfYear, config.diffuseFraction, config.enforceSolarLimit, lit);
        const bool spectraReady = spectra.leafReflectance && spectra.leafTransmittance && spectra.soilReflectance &&
                                  solarBins.size() > 0 && solarBins.directTotal > 0.0 && solarBins.diffuseTotal > 0.0;
        const double fraction = meteo.shortwave > 0.0 ? shortwave.diffuseFraction : 1.0;
        const ShortwaveAbsorption parts = spectraReady
            ? coneShortwave(radiation, solarBins, *spectra.leafReflectance, *spectra.leafTransmittance, *spectra.soilReflectance,
                            meteo.shortwave, fraction, sun.zenith)
            : coneShortwave(radiation, solarBins, noSpectrum_, noSpectrum_, noSpectrum_, 0.0, fraction, sun.zenith);
        shortwave.soilDirect = parts.soilDirect;
        shortwave.leafDirect = parts.leafDirect;
        shortwave.soilDiffuseSun = parts.soilDiffuseSun;
        shortwave.soilDiffuseShade = parts.soilDiffuseShade;
        shortwave.leafDiffuseSun = parts.leafDiffuseSun;
        shortwave.leafDiffuseShade = parts.leafDiffuseShade;
        shortwave.soilMean = parts.soilMean;
        shortwave.leafMean = parts.leafMean;
        shortwave.parLeafDirect = parts.parLeafDirect;
        shortwave.parLeafDiffuse = parts.parLeafDiffuse;
        shortwave.parLeafDiffuseSun = parts.parLeafDiffuseSun;
        shortwave.parLeafDiffuseShade = parts.parLeafDiffuseShade;
        shortwave.soilSunlitFraction = parts.soilSunlitFraction;
        shortwave.laiSunlit = parts.laiSunlit;
        shortwave.albedo = parts.albedo;
        run.diffuse = shortwave.diffuseFraction;
        run.partitionLimited = shortwave.partitionLimited ? 1.0 : 0.0;
        const ConeLongwaveLinear longwave(radiation);
        EnergySurface coneSurface = surface;
        coneSurface.structured = nullptr;
        coneSurface.longwave = &longwave;
        coneSurface.soilArea = coneSoilArea(radiation);
        if (captureBefore) {
            run.before = state;
            run.meteo = meteo;
            run.shortwave = shortwave;
            run.sza = sun.zenith;
            run.lit = lit;
            run.dt = dt;
        }
        // 2026-12-08：1/L 括号法回退对所有时次启用（原只对过境节点），起转节点低风时同样需要它。
        run.result = solveEnergyNode(coneSurface, meteo, shortwave, sun.zenith, lit, dt, state, true);
        return true;
    }
    double beamZenith = sun.zenith;
    bool beamLit = sun.zenith < 90.0;
    ShortwaveAbsorption shortwave;
    const bool structured = structure && structureNodes && leafArea > 0.0 && structureNodes->count >= 2;
    // 2026-12-06（T3）：坡面（单一坡 / DEM 面元）上的垄行 / 树冠在坡面局地坐标中求辐射收支：太阳方位与垄行走向
    // 换到局地坐标（TiRT terrain_energy._patches）。
    double localSaa = sun.azimuth;
    CanopyStructure localStructure;
    const CanopyStructure* usedStructure = structure;
    if (structured && surfaceFlux.tilted) {
        const auto& terrain = inputs_.terrain;
        if ((terrain.mode == TerrainRadiation::Facet || terrain.mode == TerrainRadiation::Single) && terrain.slope &&
            terrain.aspect && pixel < terrain.slope->size() && pixel < terrain.aspect->size()) {
            const double slope = (*terrain.slope)[pixel], aspect = (*terrain.aspect)[pixel];
            if (std::isfinite(slope) && std::isfinite(aspect) && slope > 0.0) {
                localSaa = slopeDirection(sun.zenith, sun.azimuth, slope, aspect).azimuth;
                localStructure = slopeLocalStructure(*structure, slope, aspect);
                usedStructure = &localStructure;
            }
        }
    }
    if (surfaceFlux.tilted) {
        meteo.shortwave = surfaceFlux.global;
        beamLit = beamLit && surfaceFlux.cosIncidence > 1e-6;
        beamZenith = beamLit ? std::acos(std::clamp(surfaceFlux.cosIncidence, 0.0, 1.0)) * 180.0 / kPi : sun.zenith;
        shortwave = structured
            ? absorbShortwaveStructured(solarBins, spectra, *usedStructure, *structureNodes, leafArea, meteo.shortwave, beamZenith,
                                        localSaa, dayOfYear, std::clamp(surfaceFlux.diffuseShare, 0.0, 1.0), false, beamLit)
            : absorbShortwave(solarBins, spectra, leafArea, meteo.shortwave, beamZenith, dayOfYear,
                              std::clamp(surfaceFlux.diffuseShare, 0.0, 1.0), false, beamLit);
        shortwave.partitionLimited = surfaceFlux.limited;
        run.diffuse = surfaceFlux.horizontalDiffuseFraction;  // horizontal partition for the optical image
    } else {
        // FIX(2026-11-21 C10): resolved. meteo.shortwave now follows the SPA sun (above) and absorbShortwave /
        // shortwaveComponents put the whole flux into the diffuse term when the surface is not sunlit, so the
        // direct part is no longer dropped. (Original note kept for reference:)
        // DEFERRED[低] 物理: meteo.shortwave 由 NOAA 近似 cos(SZA) 决定是否大于 0，而这里的 sunlit 用的是 SPA 天顶角。日出日落附近可能出现 SPA SZA≥90 而短波>0 的情况；enforceSolarLimit=true 时直射上限为 0，会全部转成漫射，没有问题；但 enforceSolarLimit=false 时 absorbShortwave 在 !lit 下令 esun=0，直射部分 (1−fd)·SW 被直接丢掉，能量不守恒；建议：两处用同一套太阳位置，或者 !lit 时把直射全部计入漫射
        if (structured) {
            // 2026-12-06（TiRT 移植 T2）：平地的垄行 / 树冠像元按 row3 / crown2 节点求短波吸收（tirteb_radiation）。
            shortwave = absorbShortwaveStructured(solarBins, spectra, *structure, *structureNodes, leafArea, meteo.shortwave,
                                                  sun.zenith, sun.azimuth, dayOfYear, config.diffuseFraction,
                                                  config.enforceSolarLimit, sun.zenith < 90.0);
        } else {
            shortwave = absorbShortwave(
                solarBins, spectra, leafArea, meteo.shortwave, sun.zenith, dayOfYear, config.diffuseFraction,
                config.enforceSolarLimit, sun.zenith < 90.0);
        }
        run.diffuse = shortwave.diffuseFraction;
    }
    // 垄行 / 树冠的长波交换也按 row3 / crown2 节点：给能量平衡一份带节点布局的地表副本。
    StructuredRadiation radiation;
    const EnergySurface* used = &surface;
    EnergySurface structuredSurface;
    if (structured) {
        radiation.nodes = *structureNodes;
        radiation.layout = structuredLayout(*usedStructure, *structureNodes, leafArea, beamZenith, localSaa, beamLit);
        structuredSurface = surface;
        structuredSurface.structured = &radiation;
        used = &structuredSurface;
    }
    run.partitionLimited = shortwave.partitionLimited ? 1.0 : 0.0;
    const double dt = nodeDuration(nodes, node);
    // 最后一个节点即过境节点：保存进入该节点前的状态与该节点强迫，供同化的隐式导数使用。
    if (captureBefore) {
        run.before = state;
        run.meteo = meteo;
        run.shortwave = shortwave;
        run.sza = beamZenith;
        run.lit = beamLit;
        run.dt = dt;
    }
    // 最后一个参数 bracketFallback：2026-12-08 起所有时次都启用 1/L 括号法回退（原仅过境节点）。公式统一后低风时次（u* ~ 0.03–0.05 m s-1、
    // H ≈ 0）在起转节点的普通迭代里常在稳定 / 中性两支之间振荡；括号法只对 maxIterations 内未闭合的节点启用，已闭合节点逐位不变。
    run.result = solveEnergyNode(*used, meteo, shortwave, beamZenith, beamLit, dt, state, true);
    return true;
}

// 2026-12-06（TiRT 移植 T5）：城市像元一个时次的能量平衡。城市按平地（水平受光面）求解；短波按太阳光谱分组
// 分成每组的水平直射 / 天空辐照（与四组分相同的漫射份额与 DNI 上限），再交给 urbanShortwave / solveUrbanEnergyNode。
bool PixelEbSolve::solveUrbanNode(size_t pixel, size_t node, const EnergySurface& surface, const UrbanEnergySetup& setup,
                                  const std::vector<float>& rho, const std::vector<float>& tau, const PixelForcing& forcing,
                                  UrbanEnergyState& state, UrbanEnergyResult& result, double& diffuse) const
{
    const auto& config = inputs_.scene.config;
    const auto& nodes = inputs_.forcing.nodes;
    const auto& solar = inputs_.spectra.solar;
    const double time = nodes[node];
    Forcing meteo = forcing.at(time);  // 2026-12-08 公式统一（规范 §1.20）：SPA 折射用本时次 p、T
    const Sun sun = solarPosition(time, inputs_.scene.latitude[pixel], inputs_.scene.longitude[pixel], inputs_.dem[pixel], meteo.p,
                                  meteo.ta - 273.15);
    if (!sun.ok) return false;
    const UtcTime nodeTime = utcFromSeconds(time);
    const int dayOfYear = static_cast<int>(daysFromCivil(nodeTime.year, nodeTime.month, nodeTime.day) -
                                           daysFromCivil(nodeTime.year, 1, 1)) + 1;
    if (!validForcing(meteo)) return false;
    meteo.shortwave = forcing.surfaceShortwave(time, sun.zenith, dayOfYear, config.enforceSolarLimit, sun.azimuth).horizontal;
    const bool lit = sun.zenith < 90.0;
    double fraction = admissibleDiffuseFraction(meteo.shortwave, sun.zenith, dayOfYear, config.diffuseFraction, config.enforceSolarLimit);
    if (!lit || !std::isfinite(fraction)) fraction = 1.0;
    fraction = std::clamp(fraction, 0.0, 1.0);
    std::vector<double> beam(solar.size(), 0.0), sky(solar.size(), 0.0);
    if (meteo.shortwave > 0.0 && solar.directTotal > 0.0 && solar.diffuseTotal > 0.0)
        for (size_t bin = 0; bin < solar.size(); ++bin) {
            beam[bin] = meteo.shortwave * (1.0 - fraction) * solar.direct[bin] / solar.directTotal;
            sky[bin] = meteo.shortwave * fraction * solar.diffuse[bin] / solar.diffuseTotal;
        }
    const UrbanShortwave shortwave = urbanShortwave(setup, beam, sky, solar.photon, rho, tau, sun.zenith, sun.azimuth, lit);
    result = solveUrbanEnergyNode(setup, surface, meteo, shortwave, sun.zenith, sun.azimuth, lit, nodeDuration(nodes, node), state);
    diffuse = fraction;
    return true;
}

// 模块：EbSolver（供同化使用）。输入像元与控制量 controls（LAI、土壤水分、Vcmax），
// 输出过境时刻的组分温度、四个能量通量，以及组分温度对三个控制量的隐式导数 outcome.gradient（最多 4×3）。
// 只处理植被类（含裸地/冰雪等陆面）有效像元；返回 false 表示无法求解；
// 返回 true 而 gradientValid=false 表示温度有效但导数被拒绝（融化钳制、主元过小或非有限）。
// Assimilation: re-solve one pixel at the analysed controls and linearise the overpass energy balance.
// R(T, x) = 0 at the converged node, so dT/dx = -(dR/dT)^-1 dR/dx; R, dR/dT and dR/dx come from one Dual
// evaluation of the same component balances (soil moisture: soil emissivity, soil resistance, Johansen inertia,
// BSM soil albedo of the absorbed shortwave; Vcmax: stomatal resistance; LAI: hom3 radiation and fractions).
// The soil heat history before the overpass node is held fixed (derivative of the last node only).
bool PixelEbSolve::solveAtControls(size_t pixel, const EbControls& controls, EbOutcome& outcome)
{
    const auto& scene = inputs_.scene;
    const auto& config = scene.config;
    const auto& classes = scene.classes;
    const auto& type = scene.type;
    const auto& soilBins = inputs_.spectra.soil;
    const auto& solarBins = inputs_.spectra.solar;
    const double overpass = config.overpass;
    outcome.gradientValid = false;
    outcome.converged = outcome.meltLimited = outcome.stabilityLimited = false;
    const auto* entry = classes.find(type[pixel]);
    if (!entry || entry->surface != SurfaceKind::Vegetation || !image::validPixelLocation(scene.latitude[pixel], scene.longitude[pixel])) return false;
    // 步骤 1：按控制量重建地表，与正向相同地起转推进到过境时刻，得到收敛的组分温度与通量。
    const double leafArea = std::clamp(controls.lai, 0.0, kMaxLai);
    const double moisture = std::clamp(controls.moisture, 0.0, 1.0);
    const PixelForcing forcing = pixelForcing(pixel);
    if (!validForcing(forcing.at(overpass))) return false;
    const int code = static_cast<int>(std::lround(type[pixel]));
    const EnergySurface surface = buildSurface(*entry, leafArea, moisture, controls.vcmax, pixelHeight(pixel), deepSoilTemperature(forcing));
    const std::vector<float>& ground = groundBins(*entry, code, moisture);
    const std::vector<float>* rho = nullptr;
    const std::vector<float>* tau = nullptr;
    leafBins(pixelLeafKey(pixel, code), rho, tau);
    if ((leafArea > 0 && rho->empty()) || ground.empty()) return false;
    const OpticalSpectra spectra{rho, tau, &ground};
    EnergyState state = initialState(forcing, surface.temperatureCap);
    EbRun run;
    const size_t nodeCount = inputs_.forcing.nodes.size();
    for (size_t node = 0; node < nodeCount; ++node)
        if (!solveNode(pixel, node, surface, spectra, forcing, state, run, node + 1 == nodeCount)) return false;
    if (!run.result.valid) return false;
    const bool leaves = leafArea > 0.0;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    outcome.temperatures = {state.soilSunlit, state.soilShaded, leaves ? state.leafSunlit : nan, leaves ? state.leafShaded : nan};
    outcome.fluxes = {run.result.netRadiation, run.result.sensible, run.result.latent, run.result.ground};
    outcome.converged = run.result.converged;
    outcome.meltLimited = run.result.meltLimited;
    outcome.stabilityLimited = run.result.stabilityLimited;
    for (auto& row : outcome.gradient) row.fill(0.0);
    if (run.result.meltLimited) return true;   // a melt-capped component does not respond to the controls: no implicit derivative

    // 步骤 2：以收敛状态为展开点构造 Dual 输入：组分温度（种子 0–3）与控制量
    //         土壤水分（4）、Vcmax（5）、LAI（6）；土壤发射率与热惯量随土壤水分变化。
    const EnergyInputsT<double> base = energyInputs(surface, run.shortwave, state);
    EnergyInputsT<Ad> x;
    x.soilSunlit = Ad::seed(base.soilSunlit, 0);
    x.soilShaded = Ad::seed(base.soilShaded, 1);
    x.leafSunlit = Ad::seed(base.leafSunlit, 2);
    x.leafShaded = Ad::seed(base.leafShaded, 3);
    x.soilMoisture = Ad::seed(moisture, 4);
    x.vcmax = Ad::seed(base.vcmax, 5);
    x.lai = Ad::seed(leafArea, 6);
    const bool soil = entry->groundKind == GroundKind::Soil;
    x.soilEmissivity = soil ? soilEmissivityAtMoistureT<Ad>(entry->ground.emissivity, config.soilEmissivityWet, x.soilMoisture)
                            : Ad(surface.ground.emissivity);
    if (soil && config.soilThermalFromMoisture) {
        Ad conductivity, capacity;
        johansenSoilThermal<Ad>(surface.ground.saturatedMoisture, x.soilMoisture, conductivity, capacity);
        x.soilInertia = ad::sqrt(conductivity * capacity);
    } else x.soilInertia = Ad(base.soilInertia);
    // 有短波时重算各吸收分量（对 LAI 与土壤水分可微）；夜间不需要。
    if (run.meteo.shortwave > 0.0) {
        // BSM soil albedo per solar bin, with its moisture slope from the neighbouring tabulated steps.
        std::vector<Ad> soilSpectrum(ground.size());
        const int step = moistureStep(static_cast<float>(moisture));
        const int lower = std::max(step - 1, 0), upper = std::min(step + 1, kMoistureSteps);
        const bool slope = soil && upper > lower && soilBins[lower].size() == ground.size() && soilBins[upper].size() == ground.size();
        for (size_t bin = 0; bin < ground.size(); ++bin) {
            const double gradient = slope ? (soilBins[upper][bin] - soilBins[lower][bin]) * kMoistureSteps / (upper - lower) : 0.0;
            soilSpectrum[bin] = Ad(ground[bin]) + gradient * (x.soilMoisture - moisture);
        }
        const auto sw = shortwaveComponents<Ad, std::vector<Ad>>(solarBins, *rho, *tau, soilSpectrum, x.lai, run.meteo.shortwave,
                                                                 run.shortwave.diffuseFraction, run.sza, run.lit);
        x.soilDirect = sw.soilDirect;
        x.soilDiffuseSun = sw.soilDiffuseSun;
        x.soilDiffuseShade = sw.soilDiffuseShade;
        x.leafDirect = sw.leafDirect;
        x.leafDiffuseSun = sw.leafDiffuseSun;
        x.leafDiffuseShade = sw.leafDiffuseShade;
        x.parSun = sw.parLeafDirect + sw.parLeafDiffuseSun;
        x.parShade = sw.parLeafDiffuseShade;
        x.soilSunlitFraction = sw.soilSunlitFraction;
        x.laiSunlit = sw.laiSunlit;
    }
    // 步骤 3：用同一组分平衡的 Dual 残差 R 得到 ∂R/∂T（矩阵 a，有叶 4×4、无叶 2×2）
    //         与 −∂R/∂x（矩阵 b，三列对应三个控制量）。
    const auto residual = energyResiduals<Ad>(surface, x, run.meteo, run.sza, run.lit, run.dt, run.before,
                                              state.inverseObukhov, state.sceneSensible);
    const int size = leaves ? 4 : 2;
    double a[4][4]{}, b[4][3]{};
    for (int i = 0; i < size; ++i) {
        for (int j = 0; j < size; ++j) a[i][j] = residual[i].d[j];
        for (int c = 0; c < 3; ++c) b[i][c] = -residual[i].d[4 + c];
    }
    // 步骤 4：Gauss-Jordan（部分选主元）解 a · dT/dx = −∂R/∂x，即 dT/dx = −(∂R/∂T)⁻¹ ∂R/∂x；
    //         主元 ≤ 1e-9 或非有限时放弃导数（温度仍有效）。
    for (int column = 0; column < size; ++column) {
        int pivot = column;
        for (int row = column + 1; row < size; ++row)
            if (std::abs(a[row][column]) > std::abs(a[pivot][column])) pivot = row;
        if (!(std::abs(a[pivot][column]) > 1e-9) || !std::isfinite(a[pivot][column])) return true;  // temperatures valid, derivative rejected
        if (pivot != column) {
            for (int k = 0; k < size; ++k) std::swap(a[column][k], a[pivot][k]);
            for (int k = 0; k < 3; ++k) std::swap(b[column][k], b[pivot][k]);
        }
        for (int row = 0; row < size; ++row) {
            if (row == column) continue;
            const double factor = a[row][column] / a[column][column];
            for (int k = 0; k < size; ++k) a[row][k] -= factor * a[column][k];
            for (int k = 0; k < 3; ++k) b[row][k] -= factor * b[column][k];
        }
    }
    for (int i = 0; i < size; ++i)
        for (int c = 0; c < 3; ++c) {
            const double value = b[i][c] / a[i][i];
            if (!std::isfinite(value)) return true;
            outcome.gradient[i][c] = value;
        }
    outcome.gradientValid = true;
    return true;
}

PixelEbProducts PixelEbSolve::solveScene(std::array<std::vector<float>, 4>& components)
{
    const auto& [config, classes, grid, type, latitude, longitude, startRow, endRow, startColumn, endColumn] = inputs_.scene;
    const auto& lai = inputs_.lai;
    const auto& dem = inputs_.dem;
    const auto& soilMoisture = inputs_.soilMoisture;
    const double overpass = config.overpass;
    const int dayOfYear = inputs_.dayOfYear;
    const bool waterSkinMissing = inputs_.forcing.waterSkinMissing;

    PixelEbProducts outputs;
    const size_t pixels = grid.size();
    long long ebPixels = 0, ebConverged = 0, ebStable = 0, ebBracket = 0;
    long long ebWaterPixels = 0, ebFailed = 0, ebNoForcing = 0, ebClamped = 0;
    long long iceMeltPixels = 0, iceCappedPixels = 0, ebStructured = 0, ebUrban = 0, ebJointNodes = 0, ebCones = 0;
    // T6：用过联合求解后备的像元（任一时次），记入 scene_summary 的 jointSolverPixels。
    std::vector<unsigned char> jointTouched(static_cast<size_t>(std::max(endRow - startRow, 0)) * std::max(endColumn - startColumn, 0), 0);
    double iceMeltSum = 0.0;
    std::vector<double> rowIceMelt(static_cast<size_t>(std::max(grid.height, 0)), 0.0);
    bool iceInScene = false;

    // The optional nineteenth flux band is present only when the region contains snow or ice.
    if (config.iceMelt)
        for (int row = startRow; row < endRow && !iceInScene; ++row)
            for (int column = startColumn; column < endColumn; ++column) {
                const auto* entry = classes.find(type[static_cast<size_t>(row) * grid.width + column]);
                if (entry && entry->ice && entry->surface == SurfaceKind::Vegetation) { iceInScene = true; break; }
            }
    const int kFluxBands = kBaseFluxBands + (iceInScene ? 1 : 0);
    const int rowCount = endRow - startRow;
    const int columnCount = endColumn - startColumn;
    const auto& nodes = inputs_.forcing.nodes;
    PixelMarchState march(static_cast<size_t>(rowCount) * columnCount, config.soilHeatMethod, nodes);
    // 城市像元的逐时次状态（T5）：只给城市像元分配。
    bool urbanInScene = false;
    if (inputs_.urbanSpecs)
        for (int row = startRow; row < endRow && !urbanInScene; ++row)
            for (int column = startColumn; column < endColumn; ++column) {
                const float value = type[static_cast<size_t>(row) * grid.width + column];
                if (std::isfinite(value) && value >= 0 && value <= 255 && (*inputs_.urbanSpecs)[static_cast<int>(std::lround(value))]) {
                    urbanInScene = true;
                    break;
                }
            }
    std::vector<std::unique_ptr<UrbanEnergyState>> urbanStates(urbanInScene ? static_cast<size_t>(rowCount) * columnCount : 0);
    progress(10, "能量平衡求解");
    using stream_engine::EnergyConvergence;
    for (size_t node = 0; node < nodes.size(); ++node) {
        const bool finalNode = node + 1 == nodes.size();
        if (finalNode) {
            for (auto& band : components) band.assign(pixels, kNaN);
            outputs.diffuseFraction.assign(pixels, kNaN);
            outputs.forcing.assign(7, std::vector<float>(pixels, kNaN));
            outputs.fluxes.assign(kFluxBands, std::vector<float>(pixels, kNaN));
            if (urbanInScene) outputs.urbanComponents.assign(8, std::vector<float>(pixels, kNaN));
        }
        size_t totalUnits = 0, failedUnits = 0;
        std::atomic<int> rowsDone{0};
        int progressMark = 0;
        ParallelError errorsEb;
        #pragma omp parallel for schedule(dynamic, 2) reduction(+:totalUnits, failedUnits, ebPixels, ebConverged, ebStable, ebBracket, ebWaterPixels, ebFailed, ebNoForcing, ebClamped, iceMeltPixels, iceCappedPixels, ebStructured, ebUrban, ebJointNodes, ebCones)
        for (int row = startRow; row < endRow; ++row) {
            if (errorsEb.failed()) continue;
            try {
                for (int column = startColumn; column < endColumn; ++column) {
                    try {
                    const size_t pixel = static_cast<size_t>(row) * grid.width + column;
                    const size_t marchPixel = static_cast<size_t>(row - startRow) * columnCount + (column - startColumn);
                    const auto* entry = classes.find(type[pixel]);
                    if (!entry || entry->surface == SurfaceKind::Fill || !image::validPixelLocation(latitude[pixel], longitude[pixel])) continue;
                    const bool water = entry->surface == SurfaceKind::Water;
                    const float leafArea = lai[pixel];
                    if ((!water && !validLai(leafArea)) || (water && !finalNode)) continue;
                    // 2026-12-06（TiRT 移植 T5）：城市地类走城市能量平衡（8 组分），状态单独保存。
                    const int urbanCode = static_cast<int>(std::lround(type[pixel]));
                    const UrbanSpec* urbanSpec = !water && inputs_.urbanSpecs && urbanCode >= 0 && urbanCode < 256
                        ? (*inputs_.urbanSpecs)[urbanCode] : nullptr;
                    const auto active = [&] { return urbanSpec ? static_cast<bool>(urbanStates[marchPixel]) : march.active(marchPixel); };
                    if (!finalNode && node != 0 && !active()) continue;
                    const PixelForcing forcing = pixelForcing(pixel);
                    if (finalNode) {
                        const Forcing atOverpass = forcing.at(overpass);
                        if (!validForcing(atOverpass)) { ++ebNoForcing; continue; }
                        double overpassShortwave = atOverpass.shortwave;
                        if (const Sun sun = solarPosition(overpass, latitude[pixel], longitude[pixel], dem[pixel], atOverpass.p,
                                                          atOverpass.ta - 273.15); sun.ok)
                            overpassShortwave = forcing.surfaceShortwave(overpass, sun.zenith, dayOfYear, config.enforceSolarLimit,
                                                                        sun.azimuth).horizontal;
                        const double values[7] = {atOverpass.ta, atOverpass.ea, atOverpass.p, atOverpass.wind,
                                                  overpassShortwave, atOverpass.longwave, soilMoisture[pixel]};
                        for (int k = 0; k < 7; ++k) outputs.forcing[k][pixel] = static_cast<float>(values[k]);
                        if (water) {
                            const float skin = static_cast<float>(forcing.temperature(waterSkinMissing ? "t2m" : "skt", overpass));
                            if (!(skin >= 100 && skin <= 400)) { ++ebNoForcing; continue; }
                            for (auto& band : components) band[pixel] = skin;
                            ++ebWaterPixels;
                            continue;
                        }
                        if (node != 0 && !active()) { ++ebFailed; continue; }
                    }
                    const int code = static_cast<int>(std::lround(type[pixel]));
                    const double moisture = std::isfinite(soilMoisture[pixel]) ? soilMoisture[pixel] : classes.defaultSoilMoisture;
                    const EnergySurface surface = buildSurface(*entry, leafArea, moisture, pixelVcmax(pixel, entry->photosynthesis.vcmax),
                                                               pixelHeight(pixel), deepSoilTemperature(forcing));
                    const std::vector<float>& ground = groundBins(*entry, code, surface.soilMoisture);
                    const std::vector<float>* rho = nullptr;
                    const std::vector<float>* tau = nullptr;
                    leafBins(pixelLeafKey(pixel, code), rho, tau);
                    if ((leafArea > 0 && rho->empty()) || ground.empty()) {
                        if (finalNode) ++ebFailed;
                        continue;
                    }
                    const OpticalSpectra spectra{rho, tau, &ground};
                    if (urbanSpec) {
                        // 城市能量平衡（T5）：建筑参数（地类值或逐像元栅格）、街道植被、材料；一个时次的 8 组分求解。
                        UrbanEnergySetup setup;
                        setup.building = inputs_.urbanBuilding ? inputs_.urbanBuilding(pixel, code) : urbanSpec->building;
                        if (!setup.building.valid()) {
                            if (finalNode) ++ebFailed;
                            continue;
                        }
                        const CanopyStructure* urbanStructure = nullptr;
                        CanopyNodes urbanNodes;
                        if (inputs_.structures && leafArea > 0.0f && (*inputs_.structures)[code].structured()) {
                            urbanStructure = &(*inputs_.structures)[code];
                            const RowHemisphere* table = nullptr;
                            if (inputs_.rowTables)
                                if (const auto found = inputs_.rowTables->find(code); found != inputs_.rowTables->end()) table = &found->second;
                            urbanNodes = structuredNodes(*urbanStructure, leafArea, table);
                        }
                        setup.canopy.lai = leafArea;
                        setup.canopy.hotspot = entry->canopy.hotspot;
                        setup.canopy.structure = urbanStructure;
                        setup.canopy.nodes = urbanStructure ? &urbanNodes : nullptr;
                        const auto mean = [](const std::vector<double>& values, double fallback) {
                            if (values.empty()) return fallback;
                            double sum = 0.0;
                            for (const double v : values) sum += v;
                            return sum / values.size();
                        };
                        double groundMean = entry->groundReflectance;
                        if (entry->groundKind != GroundKind::Flat && !ground.empty()) {
                            double sum = 0.0;
                            for (const float v : ground) sum += v;
                            groundMean = sum / ground.size();
                        }
                        setup.roofReflectance = mean(urbanSpec->roofReflectance, 0.2);
                        setup.wallReflectance = mean(urbanSpec->wallReflectance, 0.25);
                        setup.streetReflectance = mean(urbanSpec->streetReflectance, groundMean);
                        setup.roofEmissivity = urbanSpec->roofEmissivity;
                        setup.wallEmissivity = urbanSpec->wallEmissivity;
                        setup.streetEmissivity = urbanSpec->streetEmissivity > 0.0 ? urbanSpec->streetEmissivity : surface.ground.emissivity;
                        setup.leafEmissivity = surface.leafEmissivity;
                        // 2026-12-08 公式统一（规范 §4、§1.7）：路面 kB⁻¹ 按 Kanda 公式，只有显式覆盖（classTable 写了
                        // ground.heatRoughnessKb，或运行配置 energy.heatRoughnessKb > 0，已在 surface.ground）时用覆盖值；
                        // 屋面 / 墙面用 DOE-2，不再加 rbs。
                        setup.heatRoughnessKb = surface.ground.heatRoughnessKb;
                        setup.roofConductivity = urbanSpec->roofConductivity;
                        setup.roofCapacity = urbanSpec->roofCapacity;
                        setup.roofThickness = urbanSpec->roofThickness;
                        setup.wallConductivity = urbanSpec->wallConductivity;
                        setup.wallCapacity = urbanSpec->wallCapacity;
                        setup.wallThickness = urbanSpec->wallThickness;
                        setup.indoorTemperature = urbanSpec->indoorTemperature;
                        setup.indoorHeatTransferCoefficient = urbanSpec->indoorHeatTransferCoefficient;  // 2026-12-08 公式统一（规范 §1.18）；2026-12-09 键名统一（决定 #14）
                        setup.urbanRoughnessMethod = config.urbanRoughnessMethod;  // 2026-12-09 方法选项（决定 #3）
                        if (inputs_.urbanExchange) setup.exchange = inputs_.urbanExchange(pixel, code, setup.building);
                        else setup.exchange = urbanWallExchange(setup.building, 0.0);
                        auto& urbanState = urbanStates[marchPixel];
                        if (node == 0 || !urbanState) {
                            urbanState = std::make_unique<UrbanEnergyState>();
                            initializeUrbanState(*urbanState, setup, initialState(forcing, 0.0).soilSunlit, config.soilHeatMethod,
                                                 surface.ground.bottomTemperature);
                        }
                        UrbanEnergyResult urbanResult;
                        double diffuseUsed = std::numeric_limits<double>::quiet_NaN();
                        if (!solveUrbanNode(pixel, node, surface, setup, *rho, *tau, forcing, *urbanState, urbanResult, diffuseUsed)) {
                            if (finalNode) ++ebFailed;
                            else urbanState.reset();
                            continue;
                        }
                        ++totalUnits;
                        if (!urbanResult.converged) ++failedUnits;
                        if (finalNode) ++ebUrban;
                        if (!finalNode) continue;
                        if (std::isfinite(diffuseUsed)) outputs.diffuseFraction[pixel] = static_cast<float>(diffuseUsed);
                        if (!urbanResult.valid) { ++ebFailed; continue; }
                        const auto& t = urbanState->temperatures;
                        for (int k = 0; k < 8; ++k) outputs.urbanComponents[k][pixel] = static_cast<float>(t[k]);
                        // components.tif 的 4 组分映射：土壤 ← 街道，叶片 ← 叶片（无叶时屋顶与墙面的平均）。
                        components[0][pixel] = static_cast<float>(t[4]);
                        components[1][pixel] = static_cast<float>(t[5]);
                        components[2][pixel] = static_cast<float>(leafArea > 0.0f ? t[6] : 0.5 * (t[0] + t[2]));
                        components[3][pixel] = static_cast<float>(leafArea > 0.0f ? t[7] : 0.5 * (t[1] + t[3]));
                        const double obukhov = std::isfinite(urbanResult.obukhovLength) ? urbanResult.obukhovLength : std::numeric_limits<double>::quiet_NaN();
                        double fluxes[kBaseFluxBands + 1] = {
                            urbanResult.netRadiation, urbanResult.sensible, urbanResult.latent, urbanResult.ground,
                            static_cast<double>(urbanResult.iterations), urbanResult.converged ? 1.0 : 0.0, obukhov, urbanResult.ustar,
                            urbanResult.stabilityResidual < 1e-3 ? 1.0 : 0.0, urbanResult.residual, urbanResult.stabilityResidual, 0.0,
                            urbanResult.gustResidual, urbanResult.airDensity, urbanResult.roughness, urbanResult.displacement, 0.0, 0.0,
                            std::numeric_limits<double>::quiet_NaN()};
                        for (int k = 0; k < kFluxBands; ++k) outputs.fluxes[k][pixel] = static_cast<float>(fluxes[k]);
                        ++ebPixels;
                        if (urbanResult.converged) ++ebConverged;
                        continue;
                    }
                    EnergyState state = node == 0 ? initialState(forcing, surface.temperatureCap) : march.load(marchPixel, node - 1);
                    EbRun run;
                    // 2026-12-06（TiRT 移植 T2）：垄行 / 树冠地类按结构化节点求辐射收支（节点只随 LAI 变，垄行取查找表）。
                    const CanopyStructure* structure = nullptr;
                    CanopyNodes structureNodes;
                    if (inputs_.structures && leafArea > 0.0f && code >= 0 && code < 256 && (*inputs_.structures)[code].structured()) {
                        structure = &(*inputs_.structures)[code];
                        const RowHemisphere* table = nullptr;
                        if (inputs_.rowTables)
                            if (const auto found = inputs_.rowTables->find(code); found != inputs_.rowTables->end()) table = &found->second;
                        structureNodes = structuredNodes(*structure, leafArea, table);
                        if (finalNode) ++ebStructured;
                    }
                    // 2026-12-06（TiRT 移植 T3b）：统计锥复合地形（地类有锥时）；冠层结构按地类（均质时为缺省结构）。
                    const ConeShape* cone = inputs_.coneShapes && code >= 0 && code < 256 ? (*inputs_.coneShapes)[code] : nullptr;
                    const CanopyStructure* coneStructure = nullptr;
                    const RowHemisphere* coneTable = nullptr;
                    if (cone) {
                        if (inputs_.structures && code >= 0 && code < 256) coneStructure = &(*inputs_.structures)[code];
                        if (inputs_.rowTables)
                            if (const auto found = inputs_.rowTables->find(code); found != inputs_.rowTables->end()) coneTable = &found->second;
                        if (finalNode) ++ebCones;
                    }
                    if (!solveNode(pixel, node, surface, spectra, forcing, state, run, false, structure, structure ? &structureNodes : nullptr,
                                   cone, coneStructure, coneTable)) {
                        if (finalNode) ++ebFailed;
                        else march.retire(marchPixel);
                        continue;
                    }
                    // Count EB attempts with valid inputs. A numerical failure still contributes to the failed fraction.
                    ++totalUnits;
                    if (!run.result.converged) ++failedUnits;
                    if (run.result.jointUsed) {
                        ++ebJointNodes;
                        if (!jointTouched.empty()) jointTouched[marchPixel] = 1;
                    }
                    if (!finalNode) {
                        march.store(marchPixel, state);
                        continue;
                    }
                    if (std::isfinite(run.diffuse)) outputs.diffuseFraction[pixel] = static_cast<float>(run.diffuse);
                    if (!run.result.valid) { ++ebFailed; continue; }
                    const EnergyDiagnostics& result = run.result;
                    const double partitionLimited = run.partitionLimited;
                    components[0][pixel] = static_cast<float>(state.soilSunlit);
                    components[1][pixel] = static_cast<float>(state.soilShaded);
                    components[2][pixel] = static_cast<float>(state.leafSunlit);
                    components[3][pixel] = static_cast<float>(state.leafShaded);
                    if (!(leafArea > 0.0f)) { components[2][pixel] = kNaN; components[3][pixel] = kNaN; }
                    const double obukhov = std::isfinite(result.obukhovLength) ? result.obukhovLength : std::numeric_limits<double>::quiet_NaN();
                    // eb_fluxes 波段顺序：1 Rn、2 H、3 LE、4 G、5 迭代次数、6 是否收敛、7 Obukhov 长度、8 u*、
                    // 9 稳定度是否收敛、10 能量残差、11 稳定度残差、12 稳定度限幅、13 阵风残差、14 空气密度、
                    // 15 气动粗糙度、16 位移高度、17 冠层权重、18 短波限幅标记；第 19 波段为融化热通量（仅含冰雪时）。
                    double fluxes[kBaseFluxBands + 1] = {
                        result.netRadiation, result.sensible, result.latent, result.ground,
                        static_cast<double>(result.iterations), result.converged ? 1.0 : 0.0,
                        obukhov, result.ustar, result.stabilityConverged ? 1.0 : 0.0,
                        result.residual, result.stabilityResidual, result.stabilityLimited ? 1.0 : 0.0,
                        result.gustResidual, result.airDensity, result.roughness, result.displacement,
                        result.canopyWeight, partitionLimited, std::numeric_limits<double>::quiet_NaN()};
                    if (iceInScene && surface.temperatureCap > 0.0) {
                        fluxes[kBaseFluxBands] = result.meltFlux;
                        ++iceCappedPixels;
                        if (result.meltLimited) { ++iceMeltPixels; rowIceMelt[row] += result.meltFlux; }
                    }
                    for (int k = 0; k < kFluxBands; ++k) outputs.fluxes[k][pixel] = static_cast<float>(fluxes[k]);
                    ++ebPixels;
                    if (result.converged) ++ebConverged;
                    if (result.stabilityConverged) ++ebStable;
                    if (result.fallbackUsed) ++ebBracket;   // 过境节点进入过 1/L 括号法回退的像元（不论最终是否闭合）
                    {   // FIX(2026-11-24 M2): a component pinned at a temperature limit means the solve is not trustworthy
                        const int count = leafArea > 0.0f ? 4 : 2;
                        for (int k = 0; k < count; ++k) {
                            const float t = components[k][pixel];
                            if (!(t > kComponentTemperatureMin + 0.01 && t < kComponentTemperatureMax - 0.01)) { ++ebClamped; break; }
                        }
                    }
                    } catch (...) {
                        // 2026-12-01 健壮优先：一个像元的求解抛异常只让该像元无效（过境节点计入失败，起转节点退出行进），其余像元继续。
                        // Robust-first: a throwing pixel only invalidates itself.
                        errorsEb.tolerate();
                        if (finalNode) ++ebFailed;
                        else march.retire(static_cast<size_t>(row - startRow) * columnCount + (column - startColumn));
                    }
                }
                const int done = ++rowsDone;
                if (isMainThread() && done >= progressMark + std::max(1, rowCount / 40)) {
                    progressMark = done;
                    progress(10 + 60.0 * (node + static_cast<double>(done) / rowCount) / nodes.size(), "能量平衡求解");
                }
            } catch (...) { errorsEb.capture(); }
        }
        errorsEb.rethrow("能量平衡求解");
        errorsEb.report("能量平衡求解");
        auto status = stream_engine::classifyEnergyConvergence(failedUnits, totalUnits, config.maxUnconvergedFraction);
        // 2026-12-01 健壮优先：未收敛比例超过阈值不再中止整次运行（原为 Aborted → 提前返回、无任何产品）。
        // 降为 Warning：照常输出（未收敛像元沿用最优迭代结果，eb_fluxes 第 6 波段标出），在日志、scene_summary.json 的
        // warnings 与 convergenceStatus=warning 里标注“结果可疑”，退出码为收敛警告码。
        // Robust-first: an excess of unconverged units marks the node as suspect instead of aborting the run.
        if (status == EnergyConvergence::Aborted) {
            addRunWarning("能量平衡第 " + std::to_string(node + 1) + " 个时次未收敛像元 " + std::to_string(failedUnits) + "/" + std::to_string(totalUnits) +
                          " 超过阈值 " + format(config.maxUnconvergedFraction * 100.0, 1) + "%，该时次结果可疑，已标注并继续运行");
            status = EnergyConvergence::Warning;
        }
        if (finalNode && ebPixels == 0 && ebWaterPixels == 0) {
            addRunWarning("能量平衡在过境时刻没有产生有效温度像元（无有效气象强迫 " + std::to_string(ebNoForcing) +
                          " 个，求解失败 " + std::to_string(ebFailed) + " 个）");
            status = EnergyConvergence::Warning;
        }
        outputs.convergenceNodes.push_back({nodes[node], failedUnits, totalUnits, status});
        logPixelEbConvergence(node, outputs.convergenceNodes.back(), config.maxUnconvergedFraction);
        if (status == EnergyConvergence::Warning) outputs.convergenceStatus = status;
    }
    for (const double value : rowIceMelt) iceMeltSum += value;
    log("能量平衡：" + std::to_string(ebPixels) + " 个像元，过境时刻收敛 " + std::to_string(ebConverged) + " 个（稳定度迭代收敛 " +
        std::to_string(ebStable) + " 个）" + (ebBracket ? "，其中 " + std::to_string(ebBracket) + " 个使用了 1/L 括号法回退" : "") + "，水体取" + (waterSkinMissing ? " 2 m 气温（数据包无 skt）" : " 气象强迫表皮温度") + " " +
        std::to_string(ebWaterPixels) + " 个" + (ebFailed ? "，未能求解 " + std::to_string(ebFailed) + " 个" : "") +
        (ebNoForcing ? "，气象强迫无有效值（如陆面产品的海面）跳过 " + std::to_string(ebNoForcing) + " 个" : ""));
    log("EB 初值：土壤、叶片与土壤热历史全部取起转起点 " + formatUtc(inputs_.forcing.marchStart) + " 的 2 m 气温（不使用 skt/stl1/stl2）");
    if (iceInScene)
        log("冰雪融化：" + std::to_string(iceCappedPixels) + " 个冰雪像元的组分温度上限为 273.15 K，其中过境时刻有融化热汇的 " + std::to_string(iceMeltPixels) +
            " 个（平均 " + format(iceMeltPixels ? iceMeltSum / iceMeltPixels : 0.0, 1) + " W m-2，eb_fluxes 第 19 波段）；energy.iceMelt=false 可恢复无上限的旧行为");
    if (initialLaterHour_ > 0 || initialDayMean_ > 0)
        log("警告：起转起点的 2 m 气温无效，初值改取起点后第一个有效时次 " + std::to_string(initialLaterHour_.load()) + " 个像元、改取首个模拟日平均气温 " +
            std::to_string(initialDayMean_.load()) + " 个像元");
    // 2026-12-09 方法选项：运行中发现的回退，各写一条 warning。
    if (kbClamped_) addRunWarning("方法选项：地类表的常数 kB⁻¹（heatRoughnessKbConstant 或 classTable ground.heatRoughnessKb）超过上限 25，已按 25 计算");
    if (kbLegacyIgnored_)
        addRunWarning("方法选项：heatRoughnessMethod = formula 时不使用用户地类表 ground.heatRoughnessKb（旧写法）；常数 kB⁻¹ 请写 heatRoughnessMethod = constant");
    if (stl4Invalid_ > 0)
        addRunWarning("方法选项：部分像元的 ERA5 stl4 无效（" + std::to_string(stl4Invalid_.load()) + " 次），土柱底部改为保持起转初值");
    outputs.diagnostics = {ebPixels, ebConverged, ebStable, ebBracket, ebWaterPixels, ebFailed, ebNoForcing, ebClamped,
                           iceMeltPixels, iceCappedPixels, iceMeltSum, iceInScene, ebStructured, ebUrban};
    for (const unsigned char touched : jointTouched) outputs.diagnostics.jointSolverPixels += touched;
    outputs.diagnostics.jointSolverNodes = ebJointNodes;
    outputs.diagnostics.conePixels = ebCones;
    if (ebCones > 0)
        log("能量平衡：" + std::to_string(ebCones) + " 个像元按统计锥复合地形求解（13 个面元群的短波 / 长波与互易交换；TiRT terrain_energy）");
    if (ebJointNodes > 0)
        log("能量平衡：联合求解后备（TiRT energy_solver）用于 " + std::to_string(outputs.diagnostics.jointSolverPixels) + " 个像元的 " +
            std::to_string(ebJointNodes) + " 个像元时次（标量迭代未闭合时启用）");
    if (ebUrban > 0)
        log("能量平衡：" + std::to_string(ebUrban) + " 个城市像元按 8 组分城市能量平衡求解（屋顶、墙面、街道、叶片；TiRT urban_energy）");
    if (ebStructured > 0)
        log("能量平衡：" + std::to_string(ebStructured) + " 个垄行 / 树冠像元的短波吸收与长波交换按 row3 / crown2 节点计算（TiRT standard 闭合）");
    return outputs;
}

}  // namespace

PixelEbProducts runPixelEb(const PixelEbInputs& inputs, std::array<std::vector<float>, 4>& components)
{
    auto solver = std::make_shared<PixelEbSolve>(inputs);
    auto products = solver->solveScene(components);
    if (inputs.scene.config.assimilation.enabled() && products.convergenceStatus != stream_engine::EnergyConvergence::Aborted) {
        products.solver = [solver](size_t pixel, const EbControls& controls, EbOutcome& outcome) {
            return solver->solveAtControls(pixel, controls, outcome);
        };
    }
    return products;
}

}  // namespace stream
