// 像元能量平衡调度：逐时次推进四组分或城市热状态，汇总过境温度、通量、收敛诊断和同化接口。

#include "pixeleb.h"

#include "pixelebio.h"
#include "energy.h"
#include "forcing/pixel_forcing.h"
#include "../shared/io/utc.h"
#include "shortwave.h"
#include "cone_energy.h"
#include "structured_shortwave.h"
#include "urban_energy.h"
#include "energy_gpu.h"
#include "energy_validate.h"
#include "../shared/io/engine_environment.h"
#include "energy_kernels.h"
#include "../shared/imaging/image.h"
#include "../shared/imaging/parallel_error.h"
#include "../shared/imaging/physics/constants.h"
#include "../shared/imaging/physics/soil_emissivity.h"
#include "../shared/imaging/physics/spa.h"
#include "../shared/physics/physical_flow.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <chrono>
#include <map>
#include <memory>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace stream {
// 以 DEM 减去强迫位势换算的海拔（m）；未启用订正或高程无效时不偏移。
static double elevationShift(const PixelEbScene& scene, const PixelEbForcing& forcing, size_t pixel, double dem)
{
    if (!forcing.elevationCorrection || !std::isfinite(dem)) return 0.0;
    const auto& pack = *forcing.source;
    const double orography = pack.at("z", 0, pack.weights(scene.latitude[pixel], scene.longitude[pixel])) / kGravity;
    return std::isfinite(orography) ? dem - orography : 0.0;
}

// 对指定时刻的 2 m 气温做时空插值，并应用与能量求解相同的高程订正。
double pixelEbAirTemperature(const PixelEbScene& scene, const PixelEbForcing& forcing, size_t pixel, double dem, double time)
{
    const PixelForcing weather(*forcing.source, scene.latitude[pixel], scene.longitude[pixel], elevationShift(scene, forcing, pixel, dem));
    return weather.temperature("t2m", time);
}

namespace {

using image::format;
using image::isMainThread;
using image::kMoistureSteps;
using image::log;
using image::moistureStep;
using image::progress;

constexpr int kBaseFluxBands = 18;

// 检查六项气象输入是否均为有限值，不在此处做物理范围裁剪。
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

// 首节点按一小时推进，此后使用相邻节点的实际间隔（秒）。
double nodeDuration(const std::vector<double>& nodes, size_t node)
{
    return node == 0 ? 3600.0 : nodes[node] - nodes[node - 1];
}

// Keep exact warm-up state across the scene-wide barriers. Timing and allocation overhead are
// shared across the scene. Only the chosen soil method's history or profile is stored per pixel.
class PixelMarchState {
public:
    // 按土壤方法规划跨节点缓存；单节点无需保存预热状态。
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

    // 判断像元是否有可供下一节点恢复的热状态。
    bool active(size_t pixel) const { return active_[pixel] != 0; }
    // 清除活动标志，使后续推进不再读取该像元的旧状态。
    void retire(size_t pixel) { active_[pixel] = 0; }

    // 写入组分温度和反馈量，按方法保留两份表温历史或一份共享土柱。
    void store(size_t pixel, const EnergyState& state)
    {
        auto* values = values_.data() + pixel * stride();
        values[0] = state.leafSunlit;
        values[1] = state.leafShaded;
        values[2] = state.inverseObukhov;
        values[3] = state.sceneSensible;
        if (method_ == SoilHeatMethod::Surface) {
            std::copy(state.soilSunState.history.begin(), state.soilSunState.history.end(), values + 4);
            std::copy(state.soilShadeState.history.begin(), state.soilShadeState.history.end(), values + 4 + soilSize_);
        } else {
            // depth 的 profile[0] 是混合边界，不能用它恢复两个不同的地表温度。
            values[4] = state.soilSunlit;
            values[5] = state.soilShaded;
            if (method_ == SoilHeatMethod::Depth)
                std::copy(state.soilSunState.profile.begin(), state.soilSunState.profile.end(), values + 6);
        }
        active_[pixel] = 1;
    }

    // 依照上一节点的间隔表或共享土柱恢复当前像元的初始状态。
    EnergyState load(size_t pixel, size_t previousNode) const
    {
        const auto* values = values_.data() + pixel * stride();
        EnergyState state;
        state.leafSunlit = values[0];
        state.leafShaded = values[1];
        state.inverseObukhov = values[2];
        state.sceneSensible = values[3];
        state.soilSunlit = values[4];
        state.soilShaded = values[method_ == SoilHeatMethod::Surface ? 4 + soilSize_ : 5];
        if (method_ == SoilHeatMethod::Depth) {
            state.soilSunState.profile.assign(values + 6, values + 6 + soilSize_);
            state.soilShadeState.profile = state.soilSunState.profile;
        } else if (method_ == SoilHeatMethod::Surface) {
            // 按历史间隔数加一恢复表温样本，忽略槽中未使用的空间。
            const auto loadHistory = [&](const double* slot, SoilThermalState& soil) {
                soil.intervals = intervals_[previousNode];
                soil.history.assign(slot, slot + soil.intervals.size() + 1);
            };
            loadHistory(values + 4, state.soilSunState);
            loadHistory(values + 4 + soilSize_, state.soilShadeState);
        }
        return state;
    }

private:
    // 计算单像元所占的 double 数，与状态读写采用相同的土壤布局。
    size_t stride() const { return method_ == SoilHeatMethod::Depth ? 6 + soilSize_ : 4 + 2 * soilSize_; }

    SoilHeatMethod method_;
    size_t soilSize_ = 1;
    std::vector<std::vector<double>> intervals_;
    std::vector<double> values_;
    std::vector<std::uint8_t> active_;
};

// 2026-12-12（方案步 6）：GPU 像元的逐光谱组短波吸收推迟到 GPU（pixel_energy_prep.comp）时，CPU 交给它的标量。
// mode：0 CPU 已算（不推迟）；1 组分（均质 / 垄行 / 树冠，按像元静态表）；2 统计锥。
struct ShortwaveJob {
    int mode = 0;
    double global = 0.0, fraction = 0.0, zenith = 0.0, azimuth = 0.0, rowAzimuth = 0.0;
    bool lit = false;
};

class PixelEbSolve {
public:
    // 借用场景输入，初始值统计的最后一小时不超过强迫窗口或起始日的末端。
    explicit PixelEbSolve(const PixelEbInputs& inputs)
        : inputs_(inputs),
          initialLastHour_(std::min<int64_t>(inputs.forcing.marchStartHour + 23, inputs.forcing.source->lastHour()))
    {}

    // gpu 非空时，非城市、非水体的植被像元（均质 / 垄行 / 树冠 / 统计锥）的能量平衡在 GPU 上求解（2026-12-12，单精度）；
    // GPU 求解失败时抛出，调用方（runPixelEb）整次改用 CPU 重算。
    PixelEbProducts solveScene(std::array<std::vector<float>, 4>& components, PixelEnergyGpu* gpu = nullptr);
    bool solveAtControls(size_t pixel, const EbControls& controls, EbOutcome& outcome);

private:
    PixelForcing pixelForcing(size_t pixel) const;
    EnergySurface buildSurface(size_t pixel, const ClassParameters& entry, double leafArea, double moisture, double vcmax,
                               double deepTemperature) const;
    // 2026-12-09 方法选项（决定 #7）：本像元的深层土温（K）：deepSoilTemperature，否则起转起点的 ERA5 stl4，否则 NaN（保持初值）。
    double deepSoilTemperature(const PixelForcing& forcing) const;
    // 2026-12-08：逐像元植被参数（PixelEbInputs::leafKeys / vcmax / canopyHeight）；没给时返回地类值。
    int pixelLeafKey(size_t pixel, int code) const;
    double pixelVcmax(size_t pixel, double classValue) const;
    double pixelHeight(size_t pixel) const;
    // 2026-12-20：逐像元土壤干端发射率（surface.soilEmissivity）；没给 / NaN / 越界时返回 NaN（buildSurface 用地类值）。
    double pixelSoilEmissivity(size_t pixel) const;
    const std::vector<float>& groundBins(const ClassParameters& entry, int code, double moisture, size_t pixel) const;
    void leafBins(int code, const std::vector<float>*& rho, const std::vector<float>*& tau) const;
    EnergyState initialState(const PixelForcing& forcing, double temperatureCap);
    bool solveNode(size_t pixel, size_t node, const EnergySurface& surface, const OpticalSpectra& spectra,
                   const PixelForcing& forcing, EnergyState& state, EbRun& run, bool captureBefore = false,
                   const CanopyStructure* structure = nullptr, const CanopyNodes* structureNodes = nullptr,
                   const ConeShape* cone = nullptr, const CanopyStructure* coneStructure = nullptr,
                   const RowHemisphere* rowTable = nullptr) const;
    // 一个时次的 CPU 准备（强迫插值、SPA、受光面短波、垄行 / 树冠与统计锥的辐射几何），准备好后调用
    // solve(用到的地表, 强迫, 短波吸收, 射束天顶角, 受光, dt, 锥群辐射或 nullptr, 结构化辐射或 nullptr)：
    // CPU（solveNode）在回调里直接求解；GPU（2026-12-12）在回调里打包记录。返回 false：输入无效（状态不变）。
    // deferShortwave（GPU，2026-12-12）：只算短波诊断（散射份额、DNI 上限），逐光谱组的组分吸收交给 GPU（回调的 ShortwaveJob）。
    template <class Solve>
    bool prepareNode(size_t pixel, size_t node, const EnergySurface& surface, const OpticalSpectra& spectra,
                     const PixelForcing& forcing, EbRun& run, const CanopyStructure* structure, const CanopyNodes* structureNodes,
                     const ConeShape* cone, const CanopyStructure* coneStructure, const RowHemisphere* rowTable, Solve&& solve,
                     bool deferShortwave = false) const;
    bool solveUrbanNode(size_t pixel, size_t node, const EnergySurface& surface, const UrbanEnergySetup& setup,
                        const std::vector<float>& rho, const std::vector<float>& tau, const PixelForcing& forcing,
                        UrbanEnergyState& state, UrbanEnergyResult& result, double& diffuse) const;
    // 城市一个时次的 CPU 准备（强迫、SPA、短波分配与 urbanShortwave），准备好后调用 solve(强迫, 短波, 天顶角, 方位角, 受光, dt)；
    // CPU 在回调里求解，GPU（2026-12-12）在回调里打包记录。返回 false：输入无效。
    template <class Solve>
    bool prepareUrbanNode(size_t pixel, size_t node, const UrbanEnergySetup& setup, const std::vector<float>& rho,
                          const std::vector<float>& tau, const PixelForcing& forcing, double& diffuse, Solve&& solve) const;

    const PixelEbInputs inputs_;
    const int64_t initialLastHour_;
    const std::vector<float> noSpectrum_;
    std::atomic<long long> initialLaterHour_{0}, initialDayMean_{0};
    // 2026-12-09 方法选项（决定 #2、#7）：运行结束时汇总成一条 warning 的情况。
    mutable std::atomic<bool> kbClamped_{false}, kbLegacyIgnored_{false};
    mutable std::atomic<long long> stl4Invalid_{0};
};

// 仅固定温度土柱需要深层温度；优先显式设置，其次取有效的起转时刻 stl4。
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

// 作用：构造某像元的 PixelForcing（空间权重由网格或站点源提供，时间插值按变量类型处理）。有 z 且给出 DEM 时，
// 高程差 shift = DEM − 强迫网格海拔（orography = z / g），用于气温与气压的高程订正；
// 同时传入坡面（单一坡 / DEM 面元）的坡度、坡向与直射/散射分配比例。统计锥复合地形不经这里倾斜（见 solveNode 的 cone 分支）。
PixelForcing PixelEbSolve::pixelForcing(size_t pixel) const
{
    const auto& scene = inputs_.scene;
    const auto& terrain = inputs_.terrain;
    const auto& pack = *inputs_.forcing.source;
    const double latitude = scene.latitude[pixel];
    const double longitude = scene.longitude[pixel];
    const double shift = elevationShift(scene, inputs_.forcing, pixel, inputs_.dem[pixel]);
    // 坡度和坡向共用此读取规则，未提供对应栅格时按零处理。
    const auto angle = [pixel](const std::vector<float>* field) {
        return field && !field->empty() ? (*field)[pixel] : 0.0;
    };
    return PixelForcing(pack, latitude, longitude, shift, angle(terrain.slope), angle(terrain.aspect),
                        scene.config.diffuseFraction);
}

// 逐像元叶片光谱键存在且非负时优先使用；缺失、越界或负值均回退到地类编码。
int PixelEbSolve::pixelLeafKey(size_t pixel, int code) const
{
    const auto* keys = inputs_.leafKeys;
    return keys && pixel < keys->size() && (*keys)[pixel] >= 0 ? (*keys)[pixel] : code;
}

// 有限的逐像元 Vcmax 优先，否则沿用地类设定。
double PixelEbSolve::pixelVcmax(size_t pixel, double classValue) const
{
    const auto* values = inputs_.vcmax;
    return values && pixel < values->size() && std::isfinite((*values)[pixel]) ? (*values)[pixel] : classValue;
}

// 读取逐像元冠层高度；缺失时返回 NaN，由地表构造阶段决定回退值。
double PixelEbSolve::pixelHeight(size_t pixel) const
{
    const auto* values = inputs_.canopyHeight;
    return values && pixel < values->size() && std::isfinite((*values)[pixel]) ? (*values)[pixel]
                                                                              : std::numeric_limits<double>::quiet_NaN();
}

// 仅接受 (0.8, 1] 范围内的土壤发射率，其他值按未提供处理。
double PixelEbSolve::pixelSoilEmissivity(size_t pixel) const
{
    return pixelSoilDryAt(inputs_.soilEmissivity, pixel);
}

// 将地类、叶面积、土壤含水量和逐像元覆盖值组装成节点求解的地表参数。
// 土壤发射率随含水量变化；地类若已指定热参数或阻抗，则对应的运行配置不再覆盖。
EnergySurface PixelEbSolve::buildSurface(size_t pixel, const ClassParameters& entry, double leafArea, double moisture, double vcmax,
                                         double deepTemperature) const
{
    const auto& config = inputs_.scene.config;
    const auto& classes = inputs_.scene.classes;
    const double height = pixelHeight(pixel);
    const double dryEmissivity = pixelSoilEmissivity(pixel);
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
        // 2026-12-20：surface.soilEmissivity 给了该像元的干端值时用它（如 ASTER GED 底图），否则用地类值。
        const double dry = std::isfinite(dryEmissivity) ? dryEmissivity : static_cast<double>(entry.ground.emissivity);
        surface.ground.emissivity = soilEmissivityAtMoisture(dry, config.soilEmissivityWet, surface.soilMoisture);
        // 2026-12-08：导热率、体积热容、表面阻抗及其方法缺省取地类表（classes.json soil.* / classTable，已在 entry.ground），
        // 只有运行配置写了 temperature.energy 的对应键才覆盖（此前总用配置缺省值，地类表与 classTable 的这几项不生效）。
        // 2026-12-26：地类 ground 块自己给了热参数 / 表面阻抗（内置：沙漠 16）时用地类值，配置的 soil* 键与 Johansen 只管其他土壤。
        if (!entry.groundResistanceGiven) {
            if (config.soilResistanceMethodSet) surface.ground.moistureResistance = config.soilResistanceFromMoisture;
            if (config.soilResistanceValueSet)
                surface.ground.fixedResistance = config.soilResistance;  // FIX(2026-11-21 B-S1): range-checked in config.cpp (0, 1e5]
        }
        if (!entry.groundThermalGiven) {
            if (config.soilConductivitySet) surface.ground.conductivity = config.soilConductivity;
            if (config.soilVolumetricCapacitySet) surface.ground.volumetricCapacity = config.soilVolumetricCapacity;
            if (config.soilThermalFromMoisture)
                johansenSoilThermal<double>(surface.ground.saturatedMoisture, surface.soilMoisture,
                                            surface.ground.conductivity, surface.ground.volumetricCapacity);
        }
    }
    surface.leaf = entry.photosynthesis;
    surface.leaf.vcmax = static_cast<float>(vcmax);
    // 2026-12-03: leaf water stress beta(theta) follows the soil moisture under the canopy (soil grounds only).
    surface.leaf.moistureStress = config.leafStressFromMoisture && entry.groundKind == GroundKind::Soil;
    surface.leaf.stressWiltingWetness = static_cast<float>(config.stressWiltingWetness);
    surface.leaf.stressCriticalWetness = static_cast<float>(config.stressCriticalWetness);
    surface.leaf.stressG0 = config.leafStressOnG0;  // 2026-12-20 方法选项 #15 leafStressTarget
    surface.leaf.cb6f = config.photosynthesisModel == stream::unified::PhotosynthesisModel::cb6f;
    surface.leaf.cb6fRatio = static_cast<float>(config.cb6fVqmaxRatio);
    surface.aero = classes.aerodynamics;
    if (entry.ground.soilBoundaryResistance > 0.0)
        surface.aero.soilBoundary = entry.ground.soilBoundaryResistance;
    if (!inputs_.forcing.warmWetland.empty() && inputs_.forcing.warmWetland[pixel])
        surface.aero.soilBoundary = entry.warmWetlandBoundaryResistance;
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

// 作用：地面反射率的分档光谱：有地类地面光谱（平地面内置/常数谱，或土壤地类自定义 ground.spectrum）时取该谱，
// 土壤按含水量分档取 BSM 谱。2026-12-15：先查 flatGround（与光学 classGroundBandReflectance 的优先级相同）。
// 2026-12-26：给了 surface.soilAlbedo 的土壤像元取按反照率分档的同一类光谱（ground_albedo.h），没有时照旧。
const std::vector<float>& PixelEbSolve::groundBins(const ClassParameters& entry, int code, double moisture, size_t pixel) const
{
    const auto found = inputs_.spectra.flatGround.find(code);
    if (inputs_.groundAlbedo && entry.groundKind == GroundKind::Soil) {
        if (found != inputs_.spectra.flatGround.end()) {
            if (const auto* scaled = inputs_.groundAlbedo->classBinValues(pixel, code)) return *scaled;
        } else if (const auto* table = inputs_.groundAlbedo->soilBinTable(pixel)) {
            const auto& bins = (*table)[moistureStep(static_cast<float>(moisture))];
            if (!bins.empty()) return bins;
        }
    }
    if (found != inputs_.spectra.flatGround.end()) return found->second;
    return entry.groundKind == GroundKind::Flat ? inputs_.spectra.flatGround.at(code)
        : inputs_.spectra.soil[moistureStep(static_cast<float>(moisture))];
}

// 按叶片键查找分组反射率与透射率，为短波吸收提供成对光谱。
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
    return prepareNode(pixel, node, surface, spectra, forcing, run, structure, structureNodes, cone, coneStructure, rowTable,
                       [&](const EnergySurface& used, const Forcing& meteo, const ShortwaveAbsorption& shortwave, double zenith, bool lit,
                           double dt, const ConeRadiation*, const StructuredRadiation*, const ShortwaveJob&) {
                           // 最后一个节点即过境节点：保存进入该节点前的状态与该节点强迫，供同化的隐式导数使用。
                           if (captureBefore) {
                               run.before = state;
                               run.meteo = meteo;
                               run.shortwave = shortwave;
                               run.sza = zenith;
                               run.lit = lit;
                               run.dt = dt;
                           }
                           // 最后一个参数 bracketFallback：2026-12-08 起所有时次都启用 1/L 括号法回退（原仅过境节点）。
                           run.result = solveEnergyNode(used, meteo, shortwave, zenith, lit, dt, state, true);
                       });
}

// 准备四组分节点的强迫和辐射输入，按选定路径即时求短波或生成 GPU 作业。
template <class Solve>
bool PixelEbSolve::prepareNode(size_t pixel, size_t node, const EnergySurface& surface, const OpticalSpectra& spectra,
                               const PixelForcing& forcing, EbRun& run, const CanopyStructure* structure,
                               const CanopyNodes* structureNodes, const ConeShape* cone, const CanopyStructure* coneStructure,
                               const RowHemisphere* rowTable, Solve&& solve, bool deferShortwave) const
{
    ShortwaveJob job;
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
        // GPU（deferShortwave）：面元群、短波、长波算子与土壤面积比都由 GPU 前置核求，这里不建。
        ConeRadiation radiation;
        if (!deferShortwave)
            buildConeRadiation(radiation, *cone, used, leafArea, used.kind == CanopyKind::Row ? rowTable : nullptr, sun.zenith,
                               sun.azimuth);
        // Diagnostics (requested / admissible diffuse share, DNI limit, clearness) of the horizontal flux.
        ShortwaveAbsorption shortwave = absorbShortwave(solarBins, OpticalSpectra{}, leafArea, meteo.shortwave, sun.zenith,
                                                        dayOfYear, config.diffuseFraction, config.enforceSolarLimit, lit);
        const bool spectraReady = spectra.leafReflectance && spectra.leafTransmittance && spectra.soilReflectance &&
                                  solarBins.size() > 0 && solarBins.directTotal > 0.0 && solarBins.diffuseTotal > 0.0;
        const double fraction = meteo.shortwave > 0.0 ? shortwave.diffuseFraction : 1.0;
        if (deferShortwave) {
            job.mode = 2;
            job.global = spectraReady ? meteo.shortwave : 0.0;
            job.fraction = fraction;
            job.zenith = sun.zenith;
            job.azimuth = sun.azimuth;
            job.lit = lit;
            job.rowAzimuth = used.rowAzimuth;
        }
        const ShortwaveAbsorption parts = deferShortwave ? ShortwaveAbsorption{}
            : spectraReady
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
        // 2026-12-08：1/L 括号法回退对所有时次启用（原只对过境节点），起转节点低风时同样需要它。
        solve(coneSurface, meteo, shortwave, sun.zenith, lit, dt, &radiation, static_cast<const StructuredRadiation*>(nullptr), job);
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
        // GPU（deferShortwave）：只算诊断，组分吸收按同样的短波、散射份额、射束天顶角、局地方位与局地垄行走向在 GPU 上求。
        shortwave = deferShortwave
            ? absorbShortwave(solarBins, OpticalSpectra{}, leafArea, meteo.shortwave, beamZenith, dayOfYear,
                              std::clamp(surfaceFlux.diffuseShare, 0.0, 1.0), false, beamLit)
            : structured
            ? absorbShortwaveStructured(solarBins, spectra, *usedStructure, *structureNodes, leafArea, meteo.shortwave, beamZenith,
                                        localSaa, dayOfYear, std::clamp(surfaceFlux.diffuseShare, 0.0, 1.0), false, beamLit)
            : absorbShortwave(solarBins, spectra, leafArea, meteo.shortwave, beamZenith, dayOfYear,
                              std::clamp(surfaceFlux.diffuseShare, 0.0, 1.0), false, beamLit);
        if (deferShortwave) {
            job.mode = 1;
            job.global = meteo.shortwave;
            job.fraction = shortwave.diffuseFraction;
            job.zenith = beamZenith;
            job.azimuth = localSaa;
            job.lit = beamLit;
            job.rowAzimuth = usedStructure ? usedStructure->rowAzimuth : 0.0;
        }
        shortwave.partitionLimited = surfaceFlux.limited;
        run.diffuse = surfaceFlux.horizontalDiffuseFraction;  // horizontal partition for the optical image
    } else {
        // FIX(2026-11-21 C10): resolved. meteo.shortwave now follows the SPA sun (above) and absorbShortwave /
        // shortwaveComponents put the whole flux into the diffuse term when the surface is not sunlit, so the
        // direct part is no longer dropped. (Original note kept for reference:)
        // DEFERRED[低] 物理: meteo.shortwave 由 NOAA 近似 cos(SZA) 决定是否大于 0，而这里的 sunlit 用的是 SPA 天顶角。日出日落附近可能出现 SPA SZA≥90 而短波>0 的情况；enforceSolarLimit=true 时直射上限为 0，会全部转成漫射，没有问题；但 enforceSolarLimit=false 时 absorbShortwave 在 !lit 下令 esun=0，直射部分 (1−fd)·SW 被直接丢掉，能量不守恒；建议：两处用同一套太阳位置，或者 !lit 时把直射全部计入漫射
        if (deferShortwave) {
            shortwave = absorbShortwave(solarBins, OpticalSpectra{}, leafArea, meteo.shortwave, sun.zenith, dayOfYear,
                                        config.diffuseFraction, config.enforceSolarLimit, sun.zenith < 90.0);
            job.mode = 1;
            job.global = meteo.shortwave;
            job.fraction = shortwave.diffuseFraction;
            job.zenith = sun.zenith;
            job.azimuth = sun.azimuth;
            job.lit = sun.zenith < 90.0;
            job.rowAzimuth = structure ? structure->rowAzimuth : 0.0;
        } else if (structured) {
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
    // 括号法只对 maxIterations 内未闭合的节点启用，已闭合节点逐位不变（2026-12-08 起所有时次都启用）。
    solve(*used, meteo, shortwave, beamZenith, beamLit, dt, static_cast<const ConeRadiation*>(nullptr), structured ? &radiation : nullptr, job);
    return true;
}

// 2026-12-06（TiRT 移植 T5）：城市像元一个时次的能量平衡。城市按平地（水平受光面）求解；短波按太阳光谱分组
// 分成每组的水平直射 / 天空辐照（与四组分相同的漫射份额与 DNI 上限），再交给 urbanShortwave / solveUrbanEnergyNode。
bool PixelEbSolve::solveUrbanNode(size_t pixel, size_t node, const EnergySurface& surface, const UrbanEnergySetup& setup,
                                  const std::vector<float>& rho, const std::vector<float>& tau, const PixelForcing& forcing,
                                  UrbanEnergyState& state, UrbanEnergyResult& result, double& diffuse) const
{
    return prepareUrbanNode(pixel, node, setup, rho, tau, forcing, diffuse,
                            [&](const Forcing& meteo, const UrbanShortwave& shortwave, double zenith, double azimuth, bool lit, double dt) {
                                result = solveUrbanEnergyNode(setup, surface, meteo, shortwave, zenith, azimuth, lit, dt, state);
                            });
}

// 为城市场景准备当前节点的气象、受光条件和八组分能量输入。
template <class Solve>
bool PixelEbSolve::prepareUrbanNode(size_t pixel, size_t node, const UrbanEnergySetup& setup, const std::vector<float>& rho,
                                    const std::vector<float>& tau, const PixelForcing& forcing, double& diffuse, Solve&& solve) const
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
        physical_flow::forBands(solar.size(), [&](size_t bin) {
            beam[bin] = meteo.shortwave * (1.0 - fraction) * solar.direct[bin] / solar.directTotal;
            sky[bin] = meteo.shortwave * fraction * solar.diffuse[bin] / solar.diffuseTotal;
        });
    const UrbanShortwave shortwave = urbanShortwave(setup, beam, sky, solar.photon, rho, tau, sun.zenith, sun.azimuth, lit);
    diffuse = fraction;
    solve(meteo, shortwave, sun.zenith, sun.azimuth, lit, nodeDuration(nodes, node));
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
    const auto* albedoBins = inputs_.groundAlbedo ? inputs_.groundAlbedo->soilBinTable(pixel) : nullptr;
    const auto& soilBins = albedoBins ? *albedoBins : inputs_.spectra.soil;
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
    const RowHemisphere* rowTable = nullptr;
    if (inputs_.rowTables && code >= 0 && code < 256)
        if (const auto found = inputs_.rowTables->find(code); found != inputs_.rowTables->end()) rowTable = &found->second;
    const ConeShape* cone = inputs_.coneShapes && code >= 0 && code < 256 ? (*inputs_.coneShapes)[code] : nullptr;
    const CanopyStructure* coneStructure = cone && inputs_.structures && code >= 0 && code < 256
        ? &(*inputs_.structures)[code] : nullptr;
    // 为当前叶面积选取地类冠层结构并生成节点；无可用结构时保留空指针。
    const auto resolveStructure = [&](double area, const CanopyStructure*& outStructure, CanopyNodes& outNodes) {
        outStructure = nullptr;
        if (inputs_.structures && area > 0.0 && code >= 0 && code < 256 && (*inputs_.structures)[code].structured()) {
            outStructure = &(*inputs_.structures)[code];
            outNodes = structuredNodes(*outStructure, area, rowTable);
        }
    };
    const CanopyStructure* structure = nullptr;
    CanopyNodes structureNodes;
    resolveStructure(leafArea, structure, structureNodes);
    const EnergySurface surface = buildSurface(pixel, *entry, leafArea, moisture, controls.vcmax, deepSoilTemperature(forcing));
    const std::vector<float>& ground = groundBins(*entry, code, moisture, pixel);
    const std::vector<float>* rho = nullptr;
    const std::vector<float>* tau = nullptr;
    leafBins(pixelLeafKey(pixel, code), rho, tau);
    if ((leafArea > 0 && rho->empty()) || ground.empty()) return false;
    const OpticalSpectra spectra{rho, tau, &ground};
    EnergyState state = initialState(forcing, surface.temperatureCap);
    EbRun run;
    const size_t nodeCount = inputs_.forcing.nodes.size();
    const bool reachedOverpass = physical_flow::forEnergyNodes(0, static_cast<int>(nodeCount), [&](size_t node) {
        if (solveNode(pixel, node, surface, spectra, forcing, state, run, node + 1 == nodeCount,
                      structure, structure ? &structureNodes : nullptr, cone, coneStructure, cone ? rowTable : nullptr))
            return true;
        if (node + 1 == nodeCount) return false;
        // A11-1（2026-12-14）：与正向推进相同，起转时次输入无效时跳过（保持状态），不放弃该像元。
        holdEnergyNode(surface, nodeDuration(inputs_.forcing.nodes, node), state);
        return true;
    });
    if (!reachedOverpass || !run.result.valid) return false;
    const bool leaves = leafArea > 0.0;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    outcome.temperatures = {state.soilSunlit, state.soilShaded, leaves ? state.leafSunlit : nan, leaves ? state.leafShaded : nan};
    outcome.fluxes = {run.result.netRadiation, run.result.sensible, run.result.latent, run.result.ground};
    outcome.ecoFluxes = {run.result.etMmH, run.result.transpirationMmH, run.result.soilEvaporationMmH, run.result.gpp, run.result.npp};
    outcome.converged = run.result.converged;
    outcome.meltLimited = run.result.meltLimited;
    outcome.stabilityLimited = run.result.stabilityLimited;
    for (auto& row : outcome.gradient) row.fill(0.0);
    if (run.result.meltLimited) return true;   // a melt-capped component does not respond to the controls: no implicit derivative

    // 2026-12-16：非均质冠层（垄行 / 离散树冠）与统计锥复合地形在同化重解中使用与正向一致的辐射与长波算子；
    // 过境节点导数 dT/d[moisture, Vcmax, LAI] 由同一单节点从 run.before 出发的中心差分求得（热历史冻结口径与均质隐式导数一致）。
    if (structure || cone) {
        const int size = leaves ? 4 : 2;
        // 限制含水量和叶面积的扰动范围后，试算过境节点的四组分温度。
        const auto evalOverpass = [&](double m, double v, double l, std::array<double, 4>& temps) -> bool {
            const double cm = std::clamp(m, 0.0, 1.0);
            const double cl = std::clamp(l, 0.0, kMaxLai);
            const EnergySurface trialSurface = buildSurface(pixel, *entry, cl, cm, v, deepSoilTemperature(forcing));
            const std::vector<float>& trialGround = groundBins(*entry, code, cm, pixel);
            if ((cl > 0.0 && rho->empty()) || trialGround.empty()) return false;
            const OpticalSpectra trialSpectra{rho, tau, &trialGround};
            const CanopyStructure* trialStructure = nullptr;
            CanopyNodes trialNodes;
            resolveStructure(cl, trialStructure, trialNodes);
            EnergyState trialState = run.before;
            EbRun trialRun;
            if (!solveNode(pixel, nodeCount - 1, trialSurface, trialSpectra, forcing, trialState, trialRun, false,
                           trialStructure, trialStructure ? &trialNodes : nullptr, cone, coneStructure, cone ? rowTable : nullptr))
                return false;
            if (!trialRun.result.valid || !trialRun.result.converged || trialRun.result.meltLimited) return false;
            temps = {trialState.soilSunlit, trialState.soilShaded, trialState.leafSunlit, trialState.leafShaded};
            for (int k = 0; k < size; ++k)
                if (!std::isfinite(temps[k])) return false;
            return true;
        };
        // 用上下扰动点的温度差构建雅可比的一列，任一试算失败即返回 false。
        const auto diffColumn = [&](int c, double baseVal, double loVal, double hiVal, auto&& evalAt) -> bool {
            if (!(hiVal > loVal)) return true;
            std::array<double, 4> tHi{}, tLo{};
            if (!evalAt(hiVal, tHi)) return false;
            if (loVal == baseVal) {
                tLo = outcome.temperatures;
            } else if (!evalAt(loVal, tLo)) {
                return false;
            }
            const double inv = 1.0 / (hiVal - loVal);
            for (int k = 0; k < size; ++k) {
                const double g = (tHi[k] - tLo[k]) * inv;
                if (!std::isfinite(g)) return false;
                outcome.gradient[k][c] = g;
            }
            return true;
        };
        // 列 0：土壤体积含水量（步长对齐 BSM 查表步长 1/kMoistureSteps m³/m³，避免跨半步时反照率斜率跳变）
        {
            const double hm = 1.0 / kMoistureSteps;
            const double lo = std::max(0.0, moisture - hm), hi = std::min(1.0, moisture + hm);
            if (!diffColumn(0, moisture, lo, hi, [&](double m, std::array<double, 4>& t) { return evalOverpass(m, controls.vcmax, leafArea, t); }))
                return true;
        }
        // 列 1：Vcmax（仅 C3/C4 有叶）
        if (leaves && controls.vcmax > 0.0 && (entry->photosynthesis.pathway == 3 || entry->photosynthesis.pathway == 4)) {
            const double hv = std::max(0.5, 0.01 * controls.vcmax);
            const double lo = std::max(1.0, controls.vcmax - hv), hi = controls.vcmax + hv;
            if (!diffColumn(1, controls.vcmax, lo, hi, [&](double v, std::array<double, 4>& t) { return evalOverpass(moisture, v, leafArea, t); }))
                return true;
        }
        // 列 2：LAI
        {
            const double hl = std::max(1e-3, 0.01 * leafArea);
            const double lo = leaves ? std::max(1e-4, leafArea - hl) : 0.0;
            const double hi = std::min(static_cast<double>(kMaxLai), leafArea + hl);
            if (!diffColumn(2, leafArea, lo, hi, [&](double l, std::array<double, 4>& t) { return evalOverpass(moisture, controls.vcmax, l, t); }))
                return true;
        }
        outcome.gradientValid = true;
        return true;
    }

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
    const double pixelDry = pixelSoilEmissivity(pixel);  // 2026-12-20：与 buildSurface 同一个干端值
    x.soilEmissivity = soil ? soilEmissivityAtMoistureT<Ad>(std::isfinite(pixelDry) ? pixelDry : static_cast<double>(entry->ground.emissivity),
                                                            config.soilEmissivityWet, x.soilMoisture)
                            : Ad(surface.ground.emissivity);
    if (soil && config.soilThermalFromMoisture && !entry->groundThermalGiven) {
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
        // 2026-12-15：土壤地类用自定义 ground.spectrum 时地面谱不随含水量变，不加 BSM 斜率。
        const bool customGround = inputs_.spectra.flatGround.count(code) > 0;
        const bool slope = soil && !customGround && upper > lower && soilBins[lower].size() == ground.size() && soilBins[upper].size() == ground.size();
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

// 逐节点推进全场，汇总收敛状态并把过境结果写回组分栅格和诊断产品。
PixelEbProducts PixelEbSolve::solveScene(std::array<std::vector<float>, 4>& components, PixelEnergyGpu* gpu)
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
    long long gpuSolvedPixels = 0, urbanGpuPixels = 0;
    // A11-1（2026-12-14）：起转时次输入无效而跳过（保持状态）的像元·时次数（CPU、GPU、城市合计），运行结束时写一条 warning。
    long long ebSpinupSkipped = 0;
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
    // ---- GPU（2026-12-12）：非城市、非水体的有效植被像元分到 GPU 槽；地表参数上传一次，状态留在 GPU 记录里跨时次推进。
    // 每个时次：CPU 照常做准备（强迫、SPA、短波、结构化 / 锥群辐射几何与长波算子）并打包记录，GPU 一次（两遍）求解，
    // 再按与 CPU 相同的规则写计数与过境产品。城市像元、准备失败的像元照常在 CPU（或按 CPU 规则退出）。
    struct GpuSlot {
        size_t pixel = 0;
        float leafArea = 0.0f;
        double temperatureCap = 0.0;
        bool active = true;
        double diffuse = kNaN, partitionLimited = 0.0;
    };
    std::vector<int> gpuSlotOf;
    std::vector<GpuSlot> gpuSlots;
    pxd::PxeIntervals gpuIntervals{};
    // 影子校验（STREAM_PIXELEB_VALIDATE ≥ 1，见 energy_validate.h）：每个时次抽样，同一份输入在 CPU 上用 double 单源核重解对照。
    std::unique_ptr<EnergyShadow> shadow;
    ShadowStatistics shadowTotal, shadowReference;
    if (gpu && energyShadowMode() >= 1) {
        long samples = 20000;
        if (const char* text = stream_engine::environment("STREAM_PIXELEB_VALIDATE_SAMPLES"); text && std::atol(text) > 0) samples = std::atol(text);
        shadow = std::make_unique<EnergyShadow>(static_cast<size_t>(samples));
    }
    bool gpuShortwave = false;
    // 方案步 6：GPU 像元的气象前置（强迫插值、太阳位置、直散分配、坡面短波）在 GPU 上（pixel_energy_meteo.comp），CPU 只在起点
    // 写初始状态、在过境时次写强迫产品与计数（gpuFinalPending：过境时次交给 GPU 的像元，GPU 未能准备时计入失败）。
    bool gpuMeteo = false;
    std::vector<unsigned char> gpuFinalPending;
    // 本时次在 GPU 上求解的槽（主机端记录：时次记录在显存里，CPU 不回读第 39 项）。
    std::vector<unsigned char> gpuSolve;  // 方案步 6：GPU 像元的逐光谱组短波吸收在 GPU 上算（静态表建好后为真）
    // 城市像元（2026-12-12）：每个时次 CPU 准备并紧排打包记录（record → 像元），GPU 求迭代，CPU 提交热状态与产品。
    // 提交需要的 setup / surface 按记录保存（街道植被的节点指针清空：提交只用围护结构与街道热学参数）。
    struct UrbanRecord {
        size_t pixel = 0, marchPixel = 0;
        int row = 0;
        float leafArea = 0.0f;
        double dt = 0.0, diffuse = kNaN, displacement = 0.0, roughness = 0.0;
        UrbanEnergySetup setup;
        EnergySurface surface;
    };
    std::vector<UrbanRecord> urbanRecords;
    std::atomic<size_t> urbanRecordCount{0};
    const bool urbanGpu = gpu && urbanInScene;
    if (urbanGpu) {
        size_t count = 0;
        for (int row = startRow; row < endRow; ++row)
            for (int column = startColumn; column < endColumn; ++column) {
                const float value = type[static_cast<size_t>(row) * grid.width + column];
                if (std::isfinite(value) && value >= 0 && value <= 255 && (*inputs_.urbanSpecs)[static_cast<int>(std::lround(value))]) ++count;
            }
        urbanRecords.resize(count);
        gpu->allocateUrban(count);
    }
    if (gpu) {
        gpuSlotOf.assign(static_cast<size_t>(rowCount) * columnCount, -1);
        for (int row = startRow; row < endRow; ++row)
            for (int column = startColumn; column < endColumn; ++column) {
                const size_t pixel = static_cast<size_t>(row) * grid.width + column;
                const auto* entry = classes.find(type[pixel]);
                if (!entry || entry->surface != SurfaceKind::Vegetation || !image::validPixelLocation(latitude[pixel], longitude[pixel])) continue;
                if (!validLai(lai[pixel])) continue;
                const int code = static_cast<int>(std::lround(type[pixel]));
                if (inputs_.urbanSpecs && code >= 0 && code < 256 && (*inputs_.urbanSpecs)[code]) continue;
                gpuSlotOf[static_cast<size_t>(row - startRow) * columnCount + (column - startColumn)] = static_cast<int>(gpuSlots.size());
                GpuSlot slot;
                slot.pixel = pixel;
                slot.leafArea = lai[pixel];
                gpuSlots.push_back(slot);
            }
        gpu->allocate(gpuSlots.size());
        // 前置计算的静态表（方案步 6）：像元静态 [槽][16]（叶片 / 土壤光谱偏移、是否有平地 / 锥面节点、锥形偏移、LAI、
        // 是否结构化、冠层结构 9 项）；节点表按槽 2i（平地）/ 2i+1（锥面）；光谱按容器地址去重。
        const SolarBins& solar = inputs_.spectra.solar;
        const int prepBins = static_cast<int>(solar.size());
        bool anyStructure = inputs_.coneShapes != nullptr;
        if (inputs_.structures)
            for (const auto& item : *inputs_.structures) anyStructure = anyStructure || item.structured();
        std::vector<float> slotTable(gpuSlots.size() * 18, 0.0f);
        std::vector<float> nodeTable(anyStructure ? gpuSlots.size() * 2 * kPrepNodeFloats : 0, 0.0f);
        std::vector<const std::vector<float>*> slotRho(gpuSlots.size(), nullptr), slotTau(gpuSlots.size(), nullptr),
            slotGround(gpuSlots.size(), nullptr);
        std::vector<const ConeShape*> slotCone(gpuSlots.size(), nullptr);
        ParallelError errorsSurface;
        #pragma omp parallel for schedule(dynamic, 64)
        for (long long s = 0; s < static_cast<long long>(gpuSlots.size()); ++s) {
            try {
                GpuSlot& slot = gpuSlots[static_cast<size_t>(s)];
                const auto* entry = classes.find(type[slot.pixel]);
                const PixelForcing forcing = pixelForcing(slot.pixel);
                const double moisture = std::isfinite(soilMoisture[slot.pixel]) ? soilMoisture[slot.pixel] : classes.defaultSoilMoisture;
                const EnergySurface surface = buildSurface(slot.pixel, *entry, slot.leafArea, moisture,
                                                           pixelVcmax(slot.pixel, entry->photosynthesis.vcmax), deepSoilTemperature(forcing));
                slot.temperatureCap = surface.temperatureCap;
                packEnergySurface(pixelEnergySurface(surface, 0), gpu->surface(static_cast<size_t>(s)));
                // 前置计算的像元静态数据（与逐像元循环里取光谱、冠层结构、节点的写法相同）。
                const size_t index = static_cast<size_t>(s);
                const int code = static_cast<int>(std::lround(type[slot.pixel]));
                const bool codeOk = code >= 0 && code < 256;
                slotGround[index] = &groundBins(*entry, code, surface.soilMoisture, slot.pixel);
                leafBins(pixelLeafKey(slot.pixel, code), slotRho[index], slotTau[index]);
                const RowHemisphere* table = nullptr;
                if (inputs_.rowTables)
                    if (const auto found = inputs_.rowTables->find(code); found != inputs_.rowTables->end()) table = &found->second;
                const ConeShape* cone = inputs_.coneShapes && codeOk ? (*inputs_.coneShapes)[code] : nullptr;
                const CanopyStructure* structure = inputs_.structures && slot.leafArea > 0.0f && codeOk && (*inputs_.structures)[code].structured()
                    ? &(*inputs_.structures)[code] : nullptr;
                CanopyStructure used = structure ? *structure : CanopyStructure{};
                if (cone) used = inputs_.structures && codeOk ? (*inputs_.structures)[code] : CanopyStructure{};
                slotCone[index] = cone;
                float* info = slotTable.data() + index * 18;
                info[5] = slot.leafArea;
                info[16] = static_cast<float>(surface.leafEmissivity);   // 统计锥长波算子（GPU）用
                info[17] = static_cast<float>(surface.ground.emissivity);
                const pxd::PxStructure packedStructure = pixelStructure(used);
                const double fields[9] = {static_cast<double>(packedStructure.kind), packedStructure.rowWidth, packedStructure.rowBlank,
                                          packedStructure.rowHeight, packedStructure.rowAzimuth, packedStructure.crownDensity,
                                          packedStructure.crownVertical, packedStructure.crownHorizontal, packedStructure.crownBase};
                for (int k = 0; k < 9; ++k) info[7 + k] = static_cast<float>(fields[k]);
                if (cone) {
                    const double area = slot.leafArea;
                    const bool present = area > 0.0 && !(used.kind == CanopyKind::Crown && !(used.crownDensity > 0.0));
                    if (present && used.kind != CanopyKind::Homogeneous) {
                        const ConeEnergyGeometry g = coneEnergyGeometry(*cone, 0.0, 0.0);
                        const double cb = g.compound ? std::cos(g.slope[1] * (kPi / 180.0)) : 1.0;
                        CanopyStructure facetStructure = used;
                        if (facetStructure.kind == CanopyKind::Crown) facetStructure.crownDensity *= cb;
                        const RowHemisphere* rows = used.kind == CanopyKind::Row ? table : nullptr;
                        packCanopyNodes(structuredNodes(used, area, rows), nodeTable.data() + (2 * index) * kPrepNodeFloats);
                        info[2] = 1.0f;
                        if (g.compound) {
                            packCanopyNodes(structuredNodes(facetStructure, area * cb, rows), nodeTable.data() + (2 * index + 1) * kPrepNodeFloats);
                            info[3] = 1.0f;
                        }
                    }
                } else if (structure) {
                    const CanopyNodes nodes = structuredNodes(*structure, slot.leafArea, table);
                    packCanopyNodes(nodes, nodeTable.data() + (2 * index) * kPrepNodeFloats);
                    info[2] = 1.0f;
                    info[6] = nodes.count >= 2 ? 1.0f : 0.0f;
                }
            } catch (...) {
                errorsSurface.tolerate();
                gpuSlots[static_cast<size_t>(s)].active = false;
            }
        }
        try {
            // 光谱表：偏移 0 为零光谱（缺光谱或分组数不符的像元，CPU 路径不会走到这里）；叶片 [ρ 组][τ 组]，土壤 [组]；锥形表按地址去重。
            std::vector<float> sunTable(3 * static_cast<size_t>(prepBins));
            for (int b = 0; b < prepBins; ++b) {
                sunTable[b] = static_cast<float>(solar.direct[b]);
                sunTable[prepBins + b] = static_cast<float>(solar.diffuse[b]);
                sunTable[2 * prepBins + b] = static_cast<float>(solar.photon[b]);
            }
            std::vector<float> leafTable(2 * static_cast<size_t>(prepBins), 0.0f), soilTable(static_cast<size_t>(prepBins), 0.0f), shapeTable;
            std::map<std::pair<const void*, const void*>, size_t> leafAt;
            std::map<const void*, size_t> soilAt, shapeAt;
            for (size_t s = 0; s < gpuSlots.size(); ++s) {
                float* info = slotTable.data() + s * 18;
                size_t leaf = 0, soil = 0;
                if (slotRho[s] && slotTau[s] && slotRho[s]->size() == static_cast<size_t>(prepBins) && slotTau[s]->size() == static_cast<size_t>(prepBins)) {
                    const auto [item, added] = leafAt.emplace(std::make_pair(static_cast<const void*>(slotRho[s]), static_cast<const void*>(slotTau[s])), leafTable.size());
                    if (added) {
                        leafTable.insert(leafTable.end(), slotRho[s]->begin(), slotRho[s]->end());
                        leafTable.insert(leafTable.end(), slotTau[s]->begin(), slotTau[s]->end());
                    }
                    leaf = item->second;
                }
                if (slotGround[s] && slotGround[s]->size() == static_cast<size_t>(prepBins)) {
                    const auto [item, added] = soilAt.emplace(slotGround[s], soilTable.size());
                    if (added) soilTable.insert(soilTable.end(), slotGround[s]->begin(), slotGround[s]->end());
                    soil = item->second;
                }
                info[0] = static_cast<float>(leaf);
                info[1] = static_cast<float>(soil);
                info[4] = -1.0f;
                if (slotCone[s]) {
                    const auto [item, added] = shapeAt.emplace(slotCone[s], shapeTable.size());
                    if (added) {
                        const std::vector<double> packed = packConeShapeTable(*slotCone[s]);
                        for (const double v : packed) shapeTable.push_back(static_cast<float>(v));
                    }
                    info[4] = static_cast<float>(item->second);
                }
            }
            if (leafTable.size() >= (1u << 24) || soilTable.size() >= (1u << 24) || shapeTable.size() >= (1u << 24))
                throw std::runtime_error("spectral tables too large for float offsets");
            gpu->setPrepTables(sunTable, prepBins, solar.directTotal, solar.diffuseTotal, leafTable, soilTable, slotTable, nodeTable, shapeTable);
            gpuShortwave = true;
        } catch (const std::exception& error) {
            log(std::string("能量平衡：GPU 短波前置不用（") + error.what() + "），短波吸收在 CPU 上算");
        }
        if (gpuShortwave) {
            try {
                const auto& pack = *inputs_.forcing.source;
                const size_t cells = pack.cellCount();
                if (cells == 0 || cells >= (static_cast<size_t>(1) << 24)) throw std::runtime_error("强迫源没有可上传的格点布局");
                const auto& terrain = inputs_.terrain;
                const bool solarReady = solar.size() > 0 && solar.directTotal > 0.0 && solar.diffuseTotal > 0.0;
                std::vector<float> meteoStatic(gpuSlots.size() * kMeteoStaticFloats, 0.0f), marching(gpuSlots.size(), 0.0f);
                ParallelError errorsMeteo;
                #pragma omp parallel for schedule(dynamic, 64)
                for (long long s = 0; s < static_cast<long long>(gpuSlots.size()); ++s) {
                    try {
                        const size_t index = static_cast<size_t>(s);
                        const GpuSlot& slot = gpuSlots[index];
                        const size_t pixel = slot.pixel;
                        const PixelForcing forcing = pixelForcing(pixel);
                        float* m = meteoStatic.data() + index * kMeteoStaticFloats;
                        const ForcingWeights& w = forcing.weights();
                        for (int k = 0; k < 4; ++k) {
                            m[k] = static_cast<float>(w.index[k]);
                            m[4 + k] = w.weight[k];
                        }
                        m[8] = static_cast<float>(latitude[pixel]);
                        m[9] = static_cast<float>(longitude[pixel]);
                        m[10] = static_cast<float>(std::isfinite(dem[pixel]) ? dem[pixel] : 0.0);
                        m[11] = static_cast<float>(forcing.elevationShift());
                        m[12] = static_cast<float>(forcing.slopeRadians());
                        m[13] = static_cast<float>(forcing.aspectRadians());
                        const int code = static_cast<int>(std::lround(type[pixel]));
                        const bool codeOk = code >= 0 && code < 256;
                        const CanopyStructure* structure = inputs_.structures && slot.leafArea > 0.0f && codeOk && (*inputs_.structures)[code].structured()
                            ? &(*inputs_.structures)[code] : nullptr;
                        const ConeShape* cone = inputs_.coneShapes && codeOk ? (*inputs_.coneShapes)[code] : nullptr;
                        const CanopyStructure* coneStructure = cone && inputs_.structures && codeOk ? &(*inputs_.structures)[code] : nullptr;
                        int flags = 0;
                        if (cone) flags |= 1;
                        if (slotTable[index * 18 + 6] != 0.0f) flags |= 2;
                        if (solarReady) flags |= 4;
                        if (structure && (terrain.mode == TerrainRadiation::Facet || terrain.mode == TerrainRadiation::Single) && terrain.slope &&
                            terrain.aspect && pixel < terrain.slope->size() && pixel < terrain.aspect->size()) {
                            const double slope = (*terrain.slope)[pixel], aspect = (*terrain.aspect)[pixel];
                            if (std::isfinite(slope) && std::isfinite(aspect) && slope > 0.0) {
                                flags |= 8;
                                m[14] = static_cast<float>(slope);
                                m[15] = static_cast<float>(aspect);
                                m[18] = static_cast<float>(slopeLocalStructure(*structure, slope, aspect).rowAzimuth);
                            }
                        }
                        const bool spectraMissing = (slot.leafArea > 0.0f && (!slotRho[index] || slotRho[index]->empty())) || !slotGround[index] ||
                                                    slotGround[index]->empty();
                        if (spectraMissing) flags |= 16;
                        m[16] = static_cast<float>(flags);
                        m[17] = static_cast<float>(structure ? structure->rowAzimuth : 0.0);
                        m[19] = static_cast<float>(coneStructure ? coneStructure->rowAzimuth : CanopyStructure{}.rowAzimuth);
                        marching[index] = slot.active ? 1.0f : 0.0f;
                    } catch (...) {
                        errorsMeteo.capture();
                    }
                }
                errorsMeteo.rethrow("GPU 气象前置的像元静态表");
                gpu->setMeteoStatic(meteoStatic, marching);
                // 时次记录的不变部分只写一次（统计锥 / 垄行树冠的长波算子与长波方式由短波前置核每个时次写入）。
                for (size_t s = 0; s < gpuSlots.size(); ++s) {
                    pxd::PxeNode blank{};
                    blank.soilArea = 1.0;
                    float* record = gpu->node(s);
                    packEnergyNode(blank, record);
                    record[39] = 0.0f;
                    record[40] = 0.0f;
                }
                gpuFinalPending.assign(gpuSlots.size(), 0);
                gpuMeteo = true;
            } catch (const std::exception& error) {
                log(std::string("能量平衡：GPU 气象前置不用（") + error.what() + "），强迫插值与太阳位置在 CPU 上算");
            }
        }
        log("能量平衡：" + std::to_string(gpuSlots.size()) + " 个像元在 GPU 上求解（" + gpu->deviceName() + "，单精度" + (urbanGpu ? "；另有城市像元的 8 组分迭代在 GPU、热状态提交在 CPU" : "") +
            (gpuMeteo ? "；强迫插值、太阳位置与短波吸收也在 GPU" : "") + "）");
    }
    // 过境时刻的产品与计数（CPU 与 GPU 像元共用；GPU 像元的温度来自 GPU 状态）。counters 为调用处的 OpenMP 归约变量。
    const auto finishOverpass = [&](size_t pixel, int row, float leafArea, double temperatureCap, const EnergyDiagnostics& result, double diffuse,
                                    double partitionLimited, const std::array<double, 4>& t, long long& failed, long long& solved,
                                    long long& converged, long long& stable, long long& bracket, long long& clamped, long long& capped,
                                    long long& melted) {
        if (std::isfinite(diffuse)) outputs.diffuseFraction[pixel] = static_cast<float>(diffuse);
        if (!result.valid) { ++failed; return; }
        components[0][pixel] = static_cast<float>(t[0]);
        components[1][pixel] = static_cast<float>(t[1]);
        components[2][pixel] = static_cast<float>(t[2]);
        components[3][pixel] = static_cast<float>(t[3]);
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
        if (iceInScene && temperatureCap > 0.0) {
            fluxes[kBaseFluxBands] = result.meltFlux;
            ++capped;
            if (result.meltLimited) { ++melted; rowIceMelt[row] += result.meltFlux; }
        }
        for (int k = 0; k < kFluxBands; ++k) outputs.fluxes[k][pixel] = static_cast<float>(fluxes[k]);
        if (!outputs.ecoFluxes.empty()) {
            outputs.ecoFluxes[0][pixel] = static_cast<float>(result.etMmH);
            outputs.ecoFluxes[1][pixel] = static_cast<float>(result.transpirationMmH);
            outputs.ecoFluxes[2][pixel] = static_cast<float>(result.soilEvaporationMmH);
            outputs.ecoFluxes[3][pixel] = static_cast<float>(result.gpp);
            outputs.ecoFluxes[4][pixel] = static_cast<float>(result.npp);
        }
        ++solved;
        if (result.converged) ++converged;
        if (result.stabilityConverged) ++stable;
        if (result.fallbackUsed) ++bracket;   // 过境节点进入过 1/L 括号法回退的像元（不论最终是否闭合）
        {   // FIX(2026-11-24 M2): a component pinned at a temperature limit means the solve is not trustworthy
            const int count = leafArea > 0.0f ? 4 : 2;
            for (int k = 0; k < count; ++k) {
                const float value = components[k][pixel];
                if (!(value > kComponentTemperatureMin + 0.01 && value < kComponentTemperatureMax - 0.01)) { ++clamped; break; }
            }
        }
    };
    // 城市像元过境时刻的产品与计数（CPU 与 GPU 共用）。
    const auto finishUrban = [&](size_t pixel, float leafArea, const UrbanEnergyResult& urbanResult, double diffuseUsed,
                                 const UrbanEnergyState& urbanState, long long& failed, long long& solved, long long& converged,
                                 int row, double streetCap, long long& capped, long long& melted) {
        if (std::isfinite(diffuseUsed)) outputs.diffuseFraction[pixel] = static_cast<float>(diffuseUsed);
        if (!urbanResult.valid) { ++failed; return; }
        const auto& t = urbanState.temperatures;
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
        if (iceInScene && streetCap > 0.0) {
            ++capped;
            fluxes[kBaseFluxBands] = urbanResult.meltFlux;
            if (urbanResult.meltFlux > 0.0) {
                ++melted;
                // GPU 回读按记录而非按行并行，同一行可能由多个线程处理。
                #pragma omp atomic
                rowIceMelt[row] += urbanResult.meltFlux;
            }
        }
        for (int k = 0; k < kFluxBands; ++k) outputs.fluxes[k][pixel] = static_cast<float>(fluxes[k]);
        ++solved;
        if (urbanResult.converged) ++converged;
    };
    progress(10, "能量平衡求解");
    using stream_engine::EnergyConvergence;
    double loopSeconds = 0.0, gpuSeconds = 0.0;  // 计时：逐像元循环（GPU 时为准备与打包）、GPU 求解（含提交与产品写出）
    // 与 forEnergyNodes 相同的半开区间；MSVC OpenMP 不允许对 lambda 捕获的跨时次计数器做 reduction。
    for (size_t node = 0; node < nodes.size(); ++node) {
        const auto loopStarted = std::chrono::steady_clock::now();
        const bool finalNode = node + 1 == nodes.size();
        if (finalNode) {
            for (auto& band : components) band.assign(pixels, kNaN);
            outputs.diffuseFraction.assign(pixels, kNaN);
            outputs.forcing.assign(7, std::vector<float>(pixels, kNaN));
            outputs.fluxes.assign(kFluxBands, std::vector<float>(pixels, kNaN));
            if (config.outputEcoFluxes) outputs.ecoFluxes.assign(5, std::vector<float>(pixels, kNaN));
            if (urbanInScene) outputs.urbanComponents.assign(8, std::vector<float>(pixels, kNaN));
        }
        size_t totalUnits = 0, failedUnits = 0;
        urbanRecordCount = 0;
        if (gpu) {
            #pragma omp parallel for schedule(static)
            for (long long s = 0; s < static_cast<long long>(gpuSlots.size()); ++s)
            {
                gpu->node(static_cast<size_t>(s))[39] = 0.0f;  // 本时次没打包的记录不求解
                gpu->prepJob(static_cast<size_t>(s))[0] = 0.0f;  // 也不做短波前置
            }
            gpuSolve.assign(gpuSlots.size(), 0);
        }
        std::atomic<int> rowsDone{0};
        int progressMark = 0;
        ParallelError errorsEb;
        #pragma omp parallel for schedule(dynamic, 2) reduction(+:totalUnits, failedUnits, ebPixels, ebConverged, ebStable, ebBracket, ebWaterPixels, ebFailed, ebNoForcing, ebClamped, iceMeltPixels, iceCappedPixels, ebStructured, ebUrban, ebJointNodes, ebCones, ebSpinupSkipped)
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
                    const int gpuSlot = gpuSlotOf.empty() ? -1 : gpuSlotOf[marchPixel];
                    // 按城市、GPU 槽或 CPU 状态缓存所在位置查询像元是否仍在推进。
                    const auto active = [&] {
                        if (urbanSpec) return static_cast<bool>(urbanStates[marchPixel]);
                        return gpuSlot >= 0 ? gpuSlots[static_cast<size_t>(gpuSlot)].active : march.active(marchPixel);
                    };
                    if (!finalNode && node != 0 && !active()) continue;
                    if (gpuMeteo && gpuSlot >= 0 && !finalNode && node != 0) continue;  // 起转时次：气象前置与求解都在 GPU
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
                    const EnergySurface surface = buildSurface(pixel, *entry, leafArea, moisture,
                                                               pixelVcmax(pixel, entry->photosynthesis.vcmax), deepSoilTemperature(forcing));
                    const std::vector<float>& ground = groundBins(*entry, code, surface.soilMoisture, pixel);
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
                        // 2026-12-15：屋顶 / 墙面未手填时用内置物理光谱 UrbanRoof / UrbanWall 的太阳加权宽带值（与光学同一光谱）；
                        // 街道缺省取地面分档光谱 ground（平地面内置谱或 BSM 土壤谱）的太阳加权宽带值，与光学街道缺省同一条光谱。
                        const double groundMean = solarWeightedBroadband(inputs_.spectra.solar, ground);
                        setup.roofReflectance = UrbanSpec::broadband(urbanSpec->roofReflectance, inputs_.spectra.urbanRoofAlbedo);
                        setup.wallReflectance = UrbanSpec::broadband(urbanSpec->wallReflectance, inputs_.spectra.urbanWallAlbedo);
                        setup.streetReflectance = UrbanSpec::broadband(urbanSpec->streetReflectance, groundMean);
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
                                                 surface.ground.bottomTemperature, surface.temperatureCap);
                        }
                        if (urbanGpu) {
                            double diffuseUsed = std::numeric_limits<double>::quiet_NaN();
                            const bool prepared = prepareUrbanNode(
                                pixel, node, setup, *rho, *tau, forcing, diffuseUsed,
                                [&](const Forcing& meteo, const UrbanShortwave& shortwave, double zenith, double azimuth, bool lit, double dt) {
                                    const size_t record = urbanRecordCount++;
                                    const pxd::PxeUrbanNode packed = packUrbanNode(setup, surface, meteo, shortwave, zenith, azimuth, lit, dt, *urbanState);
                                    packUrbanNode(packed, gpu->urbanNodes() + record * kUrbanNodeFloats);
                                    packUrbanState(pixelUrbanState(*urbanState), gpu->urbanStates() + record * kUrbanStateFloats);
                                    packEnergySurface(pixelEnergySurface(surface, 0), gpu->urbanSurfaces() + record * kEnergySurfaceFloats);
                                    UrbanRecord& item = urbanRecords[record];
                                    item.pixel = pixel;
                                    item.marchPixel = marchPixel;
                                    item.row = row;
                                    item.leafArea = leafArea;
                                    item.dt = dt;
                                    item.displacement = packed.displacement;
                                    item.roughness = packed.roughness;
                                    item.setup = setup;
                                    item.setup.canopy.structure = nullptr;
                                    item.setup.canopy.nodes = nullptr;
                                    item.surface = surface;
                                    item.diffuse = diffuseUsed;  // prepareUrbanNode 在回调前已写出
                                });
                            if (!prepared) {
                                // A11-1（2026-12-14）：起转时次输入无效时跳过该时次（城市状态自带热历史间隔，原样保留即可），不再 reset 退出行进。
                                if (finalNode) ++ebFailed;
                                else ++ebSpinupSkipped;
                            }
                            continue;
                        }
                        UrbanEnergyResult urbanResult;
                        double diffuseUsed = std::numeric_limits<double>::quiet_NaN();
                        if (!solveUrbanNode(pixel, node, surface, setup, *rho, *tau, forcing, *urbanState, urbanResult, diffuseUsed)) {
                            if (finalNode) ++ebFailed;
                            else ++ebSpinupSkipped;  // A11-1：同上，跳过该时次而不 reset
                            continue;
                        }
                        ++totalUnits;
                        if (!urbanResult.converged) ++failedUnits;
                        if (finalNode) ++ebUrban;
                        if (!finalNode) continue;
                        finishUrban(pixel, leafArea, urbanResult, diffuseUsed, *urbanState, ebFailed, ebPixels, ebConverged,
                                    row, surface.temperatureCap, iceCappedPixels, iceMeltPixels);
                        continue;
                    }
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
                    if (gpuSlot >= 0) {
                        // GPU：准备与 CPU 相同，回调里打包时次记录（长波：统计锥 / 垄行树冠给 4×5 线性算子，其余 hom3）。
                        GpuSlot& slot = gpuSlots[static_cast<size_t>(gpuSlot)];
                        float* record = gpu->node(static_cast<size_t>(gpuSlot));
                        if (node == 0 && slot.active)
                            packEnergyState(pixelEnergyState(initialState(forcing, surface.temperatureCap)),
                                            gpu->state(static_cast<size_t>(gpuSlot)));
                        if (gpuMeteo) {
                            // 时次记录与短波作业由 GPU 气象前置核写（runMeteo）；过境时次记下交给 GPU 的像元。
                            if (finalNode) gpuFinalPending[static_cast<size_t>(gpuSlot)] = 1;
                            continue;
                        }
                        const bool prepared = slot.active &&
                            prepareNode(pixel, node, surface, spectra, forcing, run, structure, structure ? &structureNodes : nullptr, cone,
                                        coneStructure, coneTable,
                                        [&](const EnergySurface& used, const Forcing& meteo, const ShortwaveAbsorption& shortwave, double zenith,
                                            bool lit, double dt, const ConeRadiation* coneRadiation, const StructuredRadiation* structuredRadiation,
                                            const ShortwaveJob& shortwaveJob) {
                                            pxd::PxeNode packed{};
                                            packed.forcing = pixelEnergyForcing(meteo);
                                            packed.shortwave = pixelEnergyShortwave(shortwave);
                                            packed.szaDeg = zenith;
                                            packed.sunlit = lit;
                                            packed.dtSeconds = dt;
                                            packed.soilArea = used.soilArea;
                                            int mode = 0;
                                            if (coneRadiation && shortwaveJob.mode == 2) {
                                                mode = 1;  // 算子与土壤面积比由 GPU 前置核写入
                                            } else if (coneRadiation) {
                                                coneLongwaveOperator(*coneRadiation, used.leafEmissivity, used.ground.emissivity, packed.operatorMatrix);
                                                mode = 1;
                                            } else if (structuredRadiation && used.lai > 0.0 && shortwaveJob.mode == 1) {
                                                mode = 1;  // 垄行 / 树冠的算子由 GPU 前置核按本时次节点布局写入
                                            } else if (structuredRadiation && used.lai > 0.0) {
                                                structuredLongwaveOperator(*structuredRadiation, used.leafEmissivity, used.ground.emissivity,
                                                                           packed.operatorMatrix);
                                                mode = 1;
                                            }
                                            packEnergyNode(packed, record);
                                            record[40] = static_cast<float>(mode);
                                            // 逐光谱组的短波吸收由 GPU 前置核写进 record[6..15]（方案步 6）。
                                            float* jobRecord = gpu->prepJob(static_cast<size_t>(gpuSlot));
                                            jobRecord[0] = static_cast<float>(shortwaveJob.mode);
                                            jobRecord[1] = static_cast<float>(shortwaveJob.global);
                                            jobRecord[2] = static_cast<float>(shortwaveJob.fraction);
                                            jobRecord[3] = static_cast<float>(shortwaveJob.zenith);
                                            jobRecord[4] = static_cast<float>(shortwaveJob.azimuth);
                                            jobRecord[5] = shortwaveJob.lit ? 1.0f : 0.0f;
                                            jobRecord[6] = static_cast<float>(shortwaveJob.rowAzimuth);
                                        },
                                        gpuShortwave);
                        if (!prepared) {
                            record[39] = 0.0f;
                            if (finalNode) ++ebFailed;
                            else if (slot.active) {
                                // A11-1（2026-12-14）：起转时次输入无效（prepareNode 只因此返回 false）不再让像元退出行进：
                                // 记录标 2 = 保持（GPU 不求解，组分温度不变，土壤热记忆按温度持平推进，见 pixel_energy.comp），与 CPU 的 holdEnergyNode 相同。
                                record[39] = 2.0f;
                                ++ebSpinupSkipped;
                            }
                        } else {
                            gpuSolve[static_cast<size_t>(gpuSlot)] = 1;
                            slot.diffuse = run.diffuse;
                            slot.partitionLimited = run.partitionLimited;
                        }
                        continue;
                    }
                    EnergyState state = node == 0 ? initialState(forcing, surface.temperatureCap) : march.load(marchPixel, node - 1);
                    if (!solveNode(pixel, node, surface, spectra, forcing, state, run, false, structure, structure ? &structureNodes : nullptr,
                                   cone, coneStructure, coneTable)) {
                        // A11-1（2026-12-14）：solveNode 只在本时次输入无效（SPA 失败 / 强迫非有限）时返回 false。原来起转时次一次无效就
                        // retire，像元永久退出、过境时记失败；改为跳过该时次：组分温度不推进，土壤热记忆按温度持平推进 dt
                        // （holdEnergyNode，与单源核求解无效时的提交同一写法），像元继续行进；只有过境时次本身无效才算失败。
                        if (finalNode) ++ebFailed;
                        else {
                            holdEnergyNode(surface, nodeDuration(nodes, node), state);
                            march.store(marchPixel, state);
                            ++ebSpinupSkipped;
                        }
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
                    finishOverpass(pixel, row, leafArea, surface.temperatureCap, run.result, run.diffuse, run.partitionLimited,
                                   {state.soilSunlit, state.soilShaded, state.leafSunlit, state.leafShaded}, ebFailed, ebPixels, ebConverged,
                                   ebStable, ebBracket, ebClamped, iceCappedPixels, iceMeltPixels);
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
        const auto gpuStarted = std::chrono::steady_clock::now();
        loopSeconds += std::chrono::duration<double>(gpuStarted - loopStarted).count();
        if (gpu && !gpuSlots.empty()) {
            // GPU 求解本时次（失败时抛出，由 runPixelEb 整次改用 CPU），再按 CPU 的规则写计数与过境产品。
            const double dt = nodeDuration(nodes, node);
            if (gpuMeteo) {
                // 本时次的强迫帧（逐格点标准量：瞬时量取整点 h、h+1，小时通量取小时中心 k、k+1）与按时刻量（NOAA、SPA 地心量、日序）。
                const auto& pack = *inputs_.forcing.source;
                const size_t cells = pack.cellCount();
                const double time = nodes[node];
                const double hours = time / 3600.0;
                const int64_t hour = static_cast<int64_t>(std::floor(hours));
                const double centre = time / 3600.0 + 0.5;
                const int64_t k = static_cast<int64_t>(std::floor(centre));
                float* frames = gpu->meteoFrames(7 * 2 * cells);
                static const char* const names[7] = {"t2m", "d2m", "sp", "u10", "v10", "ssrd", "strd"};
                #pragma omp parallel for schedule(static)
                for (long long c = 0; c < static_cast<long long>(cells); ++c) {
                    ForcingWeights unit;
                    for (int q = 0; q < 4; ++q) unit.index[q] = static_cast<int>(c);
                    unit.weight[0] = 1.0f;
                    for (int v = 0; v < 7; ++v)
                        for (int frame = 0; frame < 2; ++frame)
                            frames[(static_cast<size_t>(v) * 2 + frame) * cells + static_cast<size_t>(c)] =
                                v < 5 ? pack.at(names[v], hour + frame, unit) : pack.hourlyFlux(names[v], k + frame, unit);
                }
                float* shared = gpu->meteoShared();
                for (int q = 0; q < kMeteoSharedFloats; ++q) shared[q] = 0.0f;
                shared[0] = static_cast<float>(hours - static_cast<double>(hour));
                shared[1] = static_cast<float>(centre - static_cast<double>(k));
                const NoaaTime noaa[3] = {approximateSunTime(time), approximateSunTime((static_cast<double>(k) - 0.5) * 3600.0),
                                          approximateSunTime((static_cast<double>(k) + 0.5) * 3600.0)};
                for (int q = 0; q < 3; ++q) {
                    shared[2 + 3 * q] = static_cast<float>(noaa[q].declination);
                    shared[3 + 3 * q] = static_cast<float>(noaa[q].equation);
                    shared[4 + 3 * q] = static_cast<float>(noaa[q].minutes);
                }
                const SunGeocentric geo = solarGeocentric(time);
                shared[11] = static_cast<float>(geo.nu);
                shared[12] = static_cast<float>(geo.alpha);
                shared[13] = static_cast<float>(geo.delta);
                shared[14] = static_cast<float>(geo.r);
                shared[15] = geo.ok ? 1.0f : 0.0f;
                const UtcTime nodeTime = utcFromSeconds(time);
                shared[16] = static_cast<float>(daysFromCivil(nodeTime.year, nodeTime.month, nodeTime.day) - daysFromCivil(nodeTime.year, 1, 1) + 1);
                shared[17] = static_cast<float>(config.diffuseFraction);
                shared[18] = config.enforceSolarLimit ? 1.0f : 0.0f;
                shared[19] = static_cast<float>(pack.lapseRate());
                shared[20] = pack.stationWeights() ? 1.0f : 0.0f;
                shared[21] = static_cast<float>(cells);
                shared[22] = finalNode ? 1.0f : 0.0f;
                shared[23] = inputs_.spectra.solar.size() > 0 ? 1.0f : 0.0f;
            }
            physical_flow::runEnergyStep(
                [&] {
                    // 关闭前置核时，逐像元循环已由 CPU 准备好对应输入。
                    if (gpuMeteo) gpu->runMeteo();
                    if (gpuShortwave) gpu->prepare();
                    if (shadow) shadow->captureFour(*gpu, gpuSlots.size());
                },
                [&] { gpu->step(dt, gpuIntervals); },
                [&] {
                    if (shadow) {
                        ShadowStatistics reference;
                        const ShadowStatistics s = shadow->compareFour(*gpu, dt, gpuIntervals, &reference);
                        log("影子校验（单节点，时次 " + std::to_string(node + 1) + "）：" + s.describe() + (s.accepted() ? "" : "（本时次超出验收线）") +
                            "；参照（CPU double 对气温 1 个 float ulp 扰动的自身差异）：" + reference.describe());
                        shadowTotal.merge(s);
                        shadowReference.merge(reference);
                    }
                    // 各槽热历史由求解核更新；两遍都结束后再推进主机共用间隔表。
                    pxd::PxeIntervals next{};
                    pxd::pxe_advanceIntervals(gpuIntervals, dt, next);
                    gpuIntervals = next;
                });
            if (gpuMeteo) {
                // GPU 气象前置的结果。起转时次：是否求解取求解核的诊断标志（256 = 未求解，在主机缓存内存里，CPU 读得快）；
                // “仍在行进”留在 GPU 上（起转时次 CPU 不需要）。过境时次才把输出从显存整体拷回：仍在行进、漫射诊断，
                // 交给 GPU 却未能准备的计入失败。
                if (finalNode) {
                    std::vector<float> meteoOut;
                    gpu->copyMeteoOutputs(meteoOut);
                    for (size_t s = 0; s < gpuSlots.size(); ++s) {
                        const float* out = meteoOut.data() + s * kMeteoOutputFloats;
                        GpuSlot& slot = gpuSlots[s];
                        slot.active = out[3] != 0.0f;
                        gpuSolve[s] = out[0] != 0.0f ? 1 : 0;
                        slot.diffuse = out[1];
                        slot.partitionLimited = out[2];
                        if (gpuFinalPending[s] && out[0] == 0.0f) ++ebFailed;
                    }
                } else {
                    // A11-1（2026-12-14）：诊断标志 512 = 起转时次输入无效、保持状态（pixel_energy.comp），不算求解，计入跳过的像元·时次。
                    long long held = 0;
                    #pragma omp parallel for schedule(static) reduction(+:held)
                    for (long long s = 0; s < static_cast<long long>(gpuSlots.size()); ++s) {
                        const float flag = gpu->diagnostic(static_cast<size_t>(s))[17];
                        gpuSolve[static_cast<size_t>(s)] = flag != 256.0f && flag != 512.0f ? 1 : 0;
                        if (flag == 512.0f) ++held;
                    }
                    ebSpinupSkipped += held;
                    if (node + 2 == nodes.size()) {
                        // 过境前一个时次：把“仍在行进”拷回，过境时次的逐像元循环按它判断（与 CPU 路径相同的计数）。
                        std::vector<float> meteoOut;
                        gpu->copyMeteoOutputs(meteoOut);
                        for (size_t s = 0; s < gpuSlots.size(); ++s) gpuSlots[s].active = meteoOut[s * kMeteoOutputFloats + 3] != 0.0f;
                    }
                }
            }
            #pragma omp parallel for schedule(dynamic, 4) reduction(+:totalUnits, failedUnits, ebPixels, ebConverged, ebStable, ebBracket, ebFailed, ebClamped, iceMeltPixels, iceCappedPixels, ebJointNodes)
            for (int row = startRow; row < endRow; ++row)
                for (int column = startColumn; column < endColumn; ++column) {
                    const size_t marchPixel = static_cast<size_t>(row - startRow) * columnCount + (column - startColumn);
                    const int s = gpuSlotOf[marchPixel];
                    if (s < 0 || !gpuSolve[static_cast<size_t>(s)]) continue;
                    const GpuSlot& slot = gpuSlots[static_cast<size_t>(s)];
                    const EnergyDiagnostics result =
                        pixelEnergyDiagnostics(unpackEnergyDiagnostics(gpu->diagnostic(static_cast<size_t>(s))));
                    ++totalUnits;
                    if (!result.converged) ++failedUnits;
                    if (result.jointUsed) {
                        ++ebJointNodes;
                        if (!jointTouched.empty()) jointTouched[marchPixel] = 1;
                    }
                    if (!finalNode) continue;
                    const float* state = gpu->diagnostic(static_cast<size_t>(s)) + 18;  // 求解后的四组分温度
                    finishOverpass(slot.pixel, row, slot.leafArea, slot.temperatureCap, result, slot.diffuse, slot.partitionLimited,
                                   {state[0], state[1], state[2], state[3]}, ebFailed, ebPixels, ebConverged, ebStable, ebBracket, ebClamped,
                                   iceCappedPixels, iceMeltPixels);
                }
            gpuSolvedPixels = static_cast<long long>(gpuSlots.size());
        }
        if (urbanGpu && urbanRecordCount > 0) {
            // 城市像元：GPU 求本时次迭代，CPU 提交围护结构 / 街道热状态，再按 CPU 的规则写计数与过境产品。
            const size_t records = urbanRecordCount;
            if (shadow) shadow->captureUrban(*gpu, records);
            gpu->stepUrban(records);
            if (shadow) {
                const ShadowStatistics s = shadow->compareUrban(*gpu);
                log("影子校验（单节点，城市，时次 " + std::to_string(node + 1) + "）：" + s.describe() + (s.accepted() ? "" : "（本时次超出验收线）"));
                shadowTotal.merge(s);
            }
            #pragma omp parallel for schedule(dynamic, 16) reduction(+:totalUnits, failedUnits, ebUrban, ebFailed, ebPixels, ebConverged, iceCappedPixels, iceMeltPixels)
            for (long long r = 0; r < static_cast<long long>(records); ++r) {
                const UrbanRecord& item = urbanRecords[static_cast<size_t>(r)];
                pxd::PxeUrbanState solved{};
                unpackUrbanState(gpu->urbanStates() + static_cast<size_t>(r) * kUrbanStateFloats, solved);
                pxd::PxeUrbanNode roughness{};
                roughness.displacement = item.displacement;
                roughness.roughness = item.roughness;
                const UrbanEnergyResult result =
                    pixelUrbanResult(unpackUrbanResult(gpu->urbanResults() + static_cast<size_t>(r) * kUrbanResultFloats), roughness);
                UrbanEnergyState& state = *urbanStates[item.marchPixel];
                commitUrbanState(item.setup, item.surface, item.dt, solved, state);
                ++totalUnits;
                if (!result.converged) ++failedUnits;
                if (!finalNode) continue;
                ++ebUrban;
                finishUrban(item.pixel, item.leafArea, result, item.diffuse, state, ebFailed, ebPixels, ebConverged,
                            item.row, item.surface.temperatureCap, iceCappedPixels, iceMeltPixels);
            }
            urbanGpuPixels = std::max(urbanGpuPixels, static_cast<long long>(records));
        }
        gpuSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - gpuStarted).count();
        // 与 FacetEB、VoxelEB 共用节点判定；超过上限仍提交最优解，过境无结果另行警告。
        const auto decision = stream_engine::classifyEnergyConvergenceRobust(failedUnits, totalUnits, config.maxUnconvergedFraction);
        auto status = decision.status;
        if (decision.exceededMaximum) {
            addRunWarning("能量平衡第 " + std::to_string(node + 1) + " 个时次未收敛像元 " + std::to_string(failedUnits) + "/" + std::to_string(totalUnits) +
                          " 超过阈值 " + format(config.maxUnconvergedFraction * 100.0, 1) + "%，该时次结果可疑，已标注并继续运行");
        }
        if (finalNode && ebPixels == 0 && ebWaterPixels == 0) {
            addRunWarning("能量平衡在过境时刻没有产生有效温度像元（无有效气象强迫 " + std::to_string(ebNoForcing) +
                          " 个，求解失败 " + std::to_string(ebFailed) + " 个）");
            status = EnergyConvergence::Warning;
        }
        outputs.convergenceNodes.push_back({nodes[node], failedUnits, totalUnits, status, decision.exceededMaximum});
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
    // A11-1（2026-12-14）：起转时次输入无效时跳过（保持状态）而不是让像元退出行进；汇总一条 warning。
    if (ebSpinupSkipped > 0)
        addRunWarning("能量平衡：起转时次的气象强迫或太阳位置无效，" + std::to_string(ebSpinupSkipped) +
                      " 个像元·时次已跳过并继续行进（四组分像元：组分温度保持、土壤热记忆按温度持平推进；城市像元：状态原样保留）；"
                      "过境时次本身无效仍记为求解失败");
    outputs.diagnostics = {ebPixels, ebConverged, ebStable, ebBracket, ebWaterPixels, ebFailed, ebNoForcing, ebClamped,
                           iceMeltPixels, iceCappedPixels, iceMeltSum, iceInScene, ebStructured, ebUrban};
    for (const unsigned char touched : jointTouched) outputs.diagnostics.jointSolverPixels += touched;
    outputs.diagnostics.jointSolverNodes = ebJointNodes;
    outputs.diagnostics.conePixels = ebCones;
    outputs.diagnostics.gpuPixels = gpuSolvedPixels + urbanGpuPixels;
    if (shadow) {
        outputs.diagnostics.gpuValidation = "单节点 " + shadowTotal.describe();
        log("影子校验（单节点，全部时次）：" + shadowTotal.describe() + "；参照（CPU 自身对 1 个 float ulp 扰动）：" + shadowReference.describe());
        if (!shadowTotal.accepted())
            addRunWarning("能量平衡 GPU 影子校验（单节点）超出验收线（收敛标志一致率 ≥ 99.5%，两侧收敛像元 |ΔT| ≤ 0.05 K、|ΔH|、|ΔLE| ≤ 1 W m-2 "
                          "的比例 ≥ 99%）：" + shadowTotal.describe());
    }
    log("能量平衡耗时：" + std::to_string(nodes.size()) + " 个时次，逐像元循环 " + format(loopSeconds, 3) + " s" +
        (gpu ? "（CPU 准备与打包），GPU 求解与产品写出 " + format(gpuSeconds, 3) + " s" : "（CPU 求解）"));
    if (gpu && gpuSolvedPixels > 0) outputs.diagnostics.gpuDevice = gpu->deviceName();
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

// 选择能量后端；GPU 中途失败时丢弃部分结果并全场重算，影子对照不替换原解。
PixelEbProducts runPixelEb(const PixelEbInputs& inputs, std::array<std::vector<float>, 4>& components)
{
    // 土壤历史可装入 GPU 状态时，gpu 模式直接尝试；auto 还要求预计 CPU 用时 ≥ 1.5 s，
    // 以摊销设备初始化与首次驱动编译。估算按单线程每像元时次约 51 µs，再按线程数折算。
    std::string fallback;
    std::unique_ptr<PixelEnergyGpu> gpu;
    const bool explicitGpu = inputs.energyBackend == 2;
    if (inputs.energyBackend != 0) {
        const auto& scene = inputs.scene;
        const double pixels = static_cast<double>(std::max(scene.endRow - scene.startRow, 0)) * std::max(scene.endColumn - scene.startColumn, 0);
#ifdef _OPENMP
        const double threads = std::max(1, omp_get_max_threads());
#else
        const double threads = 1.0;
#endif
        const double estimate = pixels * static_cast<double>(inputs.forcing.nodes.size()) * 51e-6 / threads;
        // GPU 状态的土壤热历史只有 kGpuHistory 个（7 h 窗口）：步长短于 7 h / (kGpuHistory − 1) 时历史会超出，直接用 CPU。
        double shortest = 1e300;
        for (size_t k = 1; k < inputs.forcing.nodes.size(); ++k) shortest = std::min(shortest, nodeDuration(inputs.forcing.nodes, k));
        const bool historyFits = !(shortest < 25200.0 / (kGpuHistory - 1));
        if (!historyFits) {
            fallback = "强迫步长 " + format(shortest, 0) + " s 太短，7 h 土壤热历史超出 GPU 状态（" + std::to_string(kGpuHistory) + " 个）";
        } else if (!explicitGpu && estimate < 1.5) {
            fallback = "场景较小（CPU 预计 " + format(estimate, 2) + " s），auto 用 CPU";
        } else {
            try {
                gpu = std::make_unique<PixelEnergyGpu>();
            } catch (const std::exception& error) {
                fallback = error.what();
            }
        }
        if (!gpu) {
            const std::string message = "能量平衡的 GPU 求解不用（" + fallback + "），改用 CPU";
            if (explicitGpu) addRunWarning(message);
            else log(message);
        }
    }
    auto solver = std::make_shared<PixelEbSolve>(inputs);
    PixelEbProducts products;
    bool solved = false;
    if (gpu) {
        try {
            products = solver->solveScene(components, gpu.get());
            solved = true;
        } catch (const std::exception& error) {
            fallback = error.what();
            const std::string message = "能量平衡的 GPU 求解在运行中失败（" + fallback + "），整次改用 CPU 重算";
            if (explicitGpu) addRunWarning(message);
            else log(message);
            solver = std::make_shared<PixelEbSolve>(inputs);
            for (auto& band : components) band.clear();
        }
    }
    if (!solved) products = solver->solveScene(components);
    if (!fallback.empty() && products.diagnostics.gpuPixels == 0) products.diagnostics.gpuFallback = fallback;
    if (solved && products.diagnostics.gpuPixels > 0 && energyShadowMode() >= 2) {
        // 累积对照：CPU 完整重算一遍（跨时次累积后的差异），只比较、不替换结果。
        log("影子校验（累积）：CPU 完整重算一遍对照");
        std::array<std::vector<float>, 4> cpuComponents;
        auto cpuSolver = std::make_shared<PixelEbSolve>(inputs);
        cpuSolver->solveScene(cpuComponents);
        long long maskMismatch = 0;
        const ShadowStatistics s = compareComponentTemperatures(components, cpuComponents, maskMismatch);
        const std::string text = "累积（过境时刻四组分温度）" + s.describe() + "，有效掩膜不一致 " + std::to_string(maskMismatch) + " 个";
        log("影子校验：" + text);
        products.diagnostics.gpuValidation += (products.diagnostics.gpuValidation.empty() ? "" : "；") + text;
        if (!s.accepted() || maskMismatch > 0) addRunWarning("能量平衡 GPU 影子校验（累积）超出验收线：" + text);
    }
    if (inputs.scene.config.assimilation.enabled() && products.convergenceStatus != stream_engine::EnergyConvergence::Aborted) {
        // 按值持有求解器，保证返回产品后的同化回调仍能重算指定像元。
        products.solver = [solver](size_t pixel, const EbControls& controls, EbOutcome& outcome) {
            return solver->solveAtControls(pixel, controls, outcome);
        };
    }
    return products;
}

}  // namespace stream
