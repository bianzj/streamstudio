// ==========================================================================
// 文件：config.h
// 功能：STREAM 遥感像元尺度引擎的运行配置结构体与配置读取入口 readImageConfig。
// 主要模块：
//   1. 光谱波段 SpectralBand、温度来源模式 TemperatureMode（Rt = 组分温度输入，Eb = 能量平衡）
//   2. 反演配置：InversionObservation / InversionConfig（LST 与 LSCT 反演）
//   3. 同化配置：AssimilationObservation / AssimilationView / AssimilationConfig
//   4. 地形辐射模式 TerrainRadiation
//   5. ImageConfig：一次成像运行的全部输入栅格、光学/热红外波段、EB 物理选项、
//      反射天空长波、反演/同化子配置、线程数、EB 预热时长
// 数据流：运行配置 JSON → config.cpp 的 readImageConfig → ImageConfig →
//   主流程（成像、反演 inversion、同化 assimilation.cpp）读取。
// 约定：Field 为栅格场（scene/raster.h）；角度单位为度；温度 K；波长 μm（光谱波段中心/半宽
//   的单位见 config.cpp 的解析，待核对）；通量 W m-2；overpass 为自 1970-01-01 UTC 起的秒数。
// 说明：部分字段带 FIX(日期) 标记，说明其来源于某次问题修复，保持默认值以兼容旧工程。
// ==========================================================================

#pragma once
#include "../../pixeleb/energy.h"
#include "../physics/energy_convergence.h"
#include "../physics/unified_exchange.h"  // 2026-12-09 方法选项：取值编码（stream::unified 枚举）
#include "../io/raster.h"
#include "physics/microwave.h"
#include "physics/microwave_atmosphere.h"
#include "physics/radar.h"
#include "physics/structured_canopy.h"
#include "physics/terrain_cones.h"
#include "pixel_atmosphere.h"
#include "urban_spec.h"

#include <array>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace stream {

// 模块：一个光谱波段（名称、中心波长 center、半高全宽 fwhm、可选实测光谱响应曲线 srf [(wl_nm, weight), ...]）。
struct SpectralBand {
    std::string name;
    double center = 0, fwhm = 0;
    std::vector<std::pair<double, double>> srf;
};

// 温度来源：Rt = 由配置提供四个组分温度（辐射传输成像）；Eb = 由能量平衡求解。
enum class TemperatureMode { Rt, Eb };

// 2026-12-08 参数统一：反演与同化共用的缺省值只在这里定义一处（用户定：以界面为准）。
// 观测误差按观测类型：LST 1 K、亮温 0.5 K；组分温度先验 sd 5 K、组分间相关 0.25；LSCT 同地类窗口 3。
constexpr double kDefaultSigmaBrightnessK = 0.5;
constexpr double kDefaultSigmaLstK = 1.0;
constexpr double kDefaultTemperaturePriorSd = 5.0;
constexpr double kDefaultTemperatureCorrelation = 0.25;
constexpr int kDefaultInversionWindow = 3;
constexpr double kDefaultLstWavelengthUm = 10.5;
// A3-10：热红外波段、反演观测与同化 LST 代表波长统一合法范围（μm，3.0–20.0）。
constexpr double kThermalWavelengthMinUm = 3.0, kThermalWavelengthMaxUm = 20.0;
// 温度有效域（2026-12-08 参数统一，引擎、服务端、Python 同值）：
//   地表温度产品有效域 200–380 K（LST / LSCT / 同化 / 分裂窗 QA）；组分温度输入合理性检查 150–400 K（也是反演搜索域）。
constexpr double kProductValidLowK = 200.0, kProductValidHighK = 380.0;
constexpr double kComponentInputLowK = 150.0, kComponentInputHighK = 400.0;
// 土壤体积含水量进入 STREAM 的截断范围（m³ m⁻³，2026-12-08 参数统一）：用户栅格、强迫 swvl1、生长模块输出、StreamJAX、
// 同化控制量上下界共用；大于 1 的值一律按百分数（÷100）。
constexpr double kSoilMoistureMin = 0.05, kSoilMoistureMax = 0.55;

// One thermal observation used by the inversion: a brightness-temperature (or LST-product) band, its wavelength,
// 1-sigma error and view geometry (absent VZA/VAA reuse the scene view geometry).
// 反演观测种类：Brightness 亮温，Lst 地表温度产品；见上方 InversionObservation 说明。
enum class ObservationKind { Brightness, Lst };
struct InversionObservation {
    std::string name;
    ObservationKind kind = ObservationKind::Brightness;
    Field value;              // K
    double wavelength = kDefaultLstWavelengthUm; // um
    double sigma = kDefaultSigmaBrightnessK;     // K (LST observations default to kDefaultSigmaLstK, see config.cpp)
    Field vza, vaa;           // degrees
};

// 反演设置（InversionConfig）：目标 None / Lst（一个辐射温度）/ Lsct（四个组分温度 Tss/Tsh/Tcs/Tch）；
// 先验标准差 priorSd（K）与组分相关系数、LST 发射率误差、LSCT 共享窗口 window（奇数）、
// 最大迭代次数与收敛阈值 tolerance（K）。观测见 InversionObservation（亮温或 LST 产品）。
// Retrieval of LST (one radiometric temperature) or LSCT (four component temperatures, MAP Gauss-Newton with the
// temperature source of the run as background). The posterior replaces the component temperatures used for imaging.
enum class InversionTarget { None, Lst, Lsct };
struct InversionConfig {
    InversionTarget target = InversionTarget::None;
    std::vector<InversionObservation> observations;
    Field mask;                    // optional; non-zero = cloud / unusable
    double priorSd = kDefaultTemperaturePriorSd;              // K, background error of each component
    double priorCorrelation = kDefaultTemperatureCorrelation; // between components of one pixel (2026-12-08: 0 → 0.25)
    double emissivitySd = 0.01;    // LST: emissivity error propagated into the uncertainty
    int window = kDefaultInversionWindow;  // LSCT: odd s x s window of same-class pixels sharing the components (2026-12-08: 1 → 3)
    int maxIterations = 20;
    double tolerance = 1e-3;       // K
    bool enabled() const { return target != InversionTarget::None; }
};
struct SplitWindowTiRT {
    Field lai, soilShort, soilLong, leafShort, leafLong, sza, saa, vaa;
    double hotspot = 0.2;  // 2026-12-08: 0.1 → 0.2 (kDefaultHotspot, physics/constants.h)
};

struct SplitWindowConfig {
    std::filesystem::path coefficients;
    Field btShort, btLong, emissivityShort, emissivityLong, waterVapour, vza, mask;
    std::optional<SplitWindowTiRT> tirt;
};

// 同化配置：AssimilationObservation 选择观测种类（None 不同化）；AssimilationView 为一个观测
// 视角（数据、视角几何、可选不确定度与 QA 栅格）；AssimilationConfig 汇总观测数据、光学观测、
// 默认观测误差（K 或反射率）、QA 剔除位、观测层级与来源标识。下面为英文原注释。
// Run mode "同化": optional observation errors/QA override compatible defaults.
//   brightness: brightness temperatures, one band per thermal band (scene view; optional extra views)
//   lst       : one radiometric LST band (10.5 um, fixed class emissivity convention)
//   components: four component temperatures Tss/Tsh/Tcs/Tch
// RT runs control the four component temperatures; EB runs control soil moisture and Vcmax (temperatures follow
// from the energy balance by implicit differentiation). An optional reflectance file adds LAI as a control.
enum class AssimilationObservation { None, Brightness, Lst, Components };
struct AssimilationView {
    std::string data;  // one band per thermal band
    Field vza, vaa;
    std::string uncertainty, qa;  // optional 1-sigma / QA rasters
};
struct AssimilationConfig {
    bool joint = false;
    AssimilationObservation observation = AssimilationObservation::None;
    std::string data;
    std::vector<AssimilationView> views;  // brightness only
    std::string optical;                  // optional: one band per optical band
    std::string uncertainty, covariance, qa, opticalUncertainty, opticalQa;
    double sigmaBrightnessK = kDefaultSigmaBrightnessK, sigmaLstK = kDefaultSigmaLstK, sigmaComponentK = 2.0, sigmaReflectance = 0.02;
    double lstWavelengthUm = kDefaultLstWavelengthUm;
    // rejectQaBits = 895 = 二进制 1101111111：剔除 QA 第 0–6、8–9 位被置位的观测，第 7 位不剔除；
    // 各位定义见 README
    unsigned rejectQaBits = 895;  // invalid/ill-conditioned/low-support/not-converged; bits 0-6,8-9 except bit 7
    // adoptRejectBits（2026-12-01）：输出侧掩膜。分析结果的 QA 带这些位之一时，该像元不采用分析场，
    // 组分温度/LAI/土壤水分回退为背景，analysis_qa.tif 的“analysis adopted”波段为 0。缺省 20 = 位 2（越界/控制量触界）
    // + 位 4（病态）；位 8/9/10/11 仅标注、仍采用。0 恢复旧行为（总是采用）。
    // Output-side mask: a pixel whose analysis carries any of these QA bits keeps the background (default bits 2 and 4);
    // 0 restores the earlier "always adopt" behaviour.
    unsigned adoptRejectBits = 20;
    std::string observationLevel;  // canopy (brightness), surface (LST/components); no TOA operator
    std::vector<std::string> sourceIds, priorSourceIds;
    bool enabled() const { return observation != AssimilationObservation::None; }
};

// 地形辐射模式：None 水平面；Single 全场景单一坡面；Facet 由 DEM 逐像元坡度/坡向；
// Cones 统计锥复合地形（TiRT terrain_type 2：Poisson 锥群 + 平地背景，T3b）。
// 2026-12-06 按“每项能力只放一个参考实现”精简：复合地形只留 Cones，引擎自己的山包（hill）与山脊（ridge）
// 子面元模型已去掉；旧配置的 mode = "hill" / "ridge" 换算成同坡度、同覆盖度的锥群并写 warning（见 legacyTerrainMode）。
// Surface orientation used by the shortwave forcing: none (horizontal), one plane for the whole scene,
// a per-pixel slope/aspect facet field from the DEM (facet method), or the statistical cone terrain.
enum class TerrainRadiation { None, Single, Facet, Cones };

// 模块：一次成像运行的完整配置（输入栅格、波段、EB 物理选项、反演与同化子配置）。
// 各字段分组：场景栅格 → 土壤亮度 → 分区范围 → 波段 → 温度来源 → EB 强迫与地形
// → TIRTEB 对齐的能量平衡选项 → 发射率/土壤热参数 → 迭代与预热。
struct ImageConfig {
    std::filesystem::path outputDir, dataDir;
    double overpass = 0;  // seconds since 1970-01-01 UTC
    Field type, lai, soilMoisture, dem, latitude, longitude, vza, vaa;
    // 2026-12-08：逐像元植被参数（常数或栅格；NaN / 缺省的像元用地类参数）。叶片 PROSPECT-D 的 Cab（μg cm⁻²）、
    // Car/Cca（μg cm⁻²）、Anth/Cant（μg cm⁻²）、Cw（cm）、Cdm（g cm⁻²）、结构参数 N，光合 Vcmax25（μmol m⁻² s⁻¹）与植被高度（m）。
    Field cab, car, anth, cw, cdm, leafN, vcmax, canopyHeight;
    // 2026-12-20：逐像元土壤（干端）宽带发射率 surface.soilEmissivity（常数或栅格，例如 ASTER GED 裸土发射率底图）。
    //   NaN / 越界（≤0.8 或 >1）的像元用地类值；EB 与热红外成像共用（湿端仍按 soilEmissivityWet 规则，Hapke 角度形状按地类表缩放）。
    Field soilEmissivityField;
    // 2026-12-26：逐像元干土短波反照率 surface.soilAlbedo（常数或静态栅格，例如 HR-GACD 裸土反照率底图），只定明暗：
    //   普通土壤反推 BSM 亮度，有给定波谱的土壤地类（沙漠 16）整体缩放波谱；NaN / 越界（<0.02 或 >0.80）的像元沿用原光谱。
    //   能量平衡与光学共用同一张表（ground_albedo.h）。
    Field soilAlbedoField;
    // 2026-12-08：用户地类参数（classTable.file / classTable.entries），按地类码深度合并到内置 classes.json。
    std::filesystem::path classTableFile;
    std::string classTableEntries;
    bool libertyForNeedleleaf = false;
    // BSM soil brightness of this scene; <= 0 keeps classes.json. The table holds one global value (0.25, the
    // TiRT template setting), which is far too dark for bright arid targets such as the Heihe Gobi.
    double soilBrightness = -1.0;
    bool region = false;
    int startRow = 0, endRow = 0, startColumn = 0, endColumn = 0;
    bool opticalEnabled = false, thermalEnabled = false, microwaveEnabled = false, radarEnabled = false;
    // 2026-12-14（多光谱/高光谱第一要务）：
    //   - nonVegetationSpectra（缺省 true）：水体（IGBP 17）、冰雪（IGBP 15）、不透水面（IGBP 13）使用 400–2500 nm 物理光谱；
    //     设为 false 恢复旧版水体跳过/非土壤平坦常数行为；
    //   - opticalTerrainSlope（缺省 true）：均质冠层在 single/facet 地形下同步启用坡面局地光学几何与辐照投影；
    //   - atmosphere：可选 MODTRAN LUT 大气传输（复用 assets/atmosphere/simple_modtran_lut.bin），额外写出 TOA 产品。
    // 2026-12-15（全波段优先，模型/配置级能力，不在界面显式展示）：
    //   - microwaveEnabled / microwaveBands：被动微波 τ–ω（Mironov → Fresnel → Q/H/N → τ–ω）正演通道；
    //   - microwaveClay / microwaveRms / microwaveCorr：可选的场景级土壤黏粒比例、均方根高度（mm）、相关长度（mm）常数或栅格；
    //   - radarEnabled / radarBands：主动微波 SAR 后向散射 σ⁰（Oh 2004 + Water Cloud + Bragg，VV/VH/HH dB）正演通道。
    //   - microwaveAtmosphere：微波大气（被动 TOA 亮温 / 主动双程衰减），随 atmosphere.enabled 启用，与光学共用
    //     model / waterVapor / sensorAltitude；另可选 surfaceTemperatureK、surfacePressureHpa、cloudLiquidWater、
    //     cloudBaseKm、cloudTopKm、surfaceAltitudeM（缺省取场景平均 DEM；EB 时气温/气压缺省取过境 ERA5 场景均值）；
    //   - waterWindMs / waterSalinityPsu：海面风速与盐度（被动粗糙海面发射率、主动 Bragg/准镜面共用缺省 4 m s⁻¹ / 0 psu；
    //     未显式给出风速且为 EB 时逐像元取过境 ERA5 风速）。
    bool nonVegetationSpectra = true;
    bool opticalTerrainSlope = true;
    PixelAtmosphereConfig atmosphere;
    MicrowaveAtmosphereConfig microwaveAtmosphere;
    bool microwaveAtmosphereTemperatureGiven = false, microwaveAtmospherePressureGiven = false,
         microwaveAtmosphereAltitudeGiven = false;
    std::vector<SpectralBand> opticalBands, thermalBands;
    std::vector<MicrowaveBand> microwaveBands;
    Field microwaveClay, microwaveRms, microwaveCorr;
    double microwaveWaterWindMs = kDefaultWaterWindMs, microwaveWaterSalinityPsu = kDefaultWaterSalinityPsu;
    bool microwaveWaterWindGiven = false;
    std::vector<RadarBand> radarBands;
    Field radarRms;
    int radarLooks = 0;
    double radarWaterSalinityPsu = kDefaultWaterSalinityPsu;
    bool radarWaterWindGiven = false;
    TemperatureMode mode = TemperatureMode::Rt;
    // RT: a 4-band components.tif (Tss, Tsh, Tcs, Tch) or one field per component.
    std::string componentsFile;
    std::array<Field, 4> components;
    // EB
    std::filesystem::path era5Pack;             // gridded forcing pack index (temperature.forcing.pack or temperature.era5.pack)
    std::string forcingMetadata;                // preset name, metadata file path or inline JSON; empty = preset of the pack product
    std::filesystem::path forcingBaseDir;       // relative metadata / station file paths resolve against it
    std::vector<std::filesystem::path> forcingFiles;  // station CSV files (temperature.forcing.files)
    bool soilMoistureFromEra5 = true;
    bool elevationCorrection = true;
    TerrainRadiation terrainRadiation = TerrainRadiation::None;
    double terrainSlope = 0.0;   // degrees from the horizontal, single-slope mode
    double terrainAspect = 0.0;  // degrees clockwise from north (downslope), single-slope mode
    Field terrainSlopeField, terrainAspectField;  // single slope: slope (deg), aspect (deg); constant or raster
    // 旧配置兼容（2026-12-06）：surface.terrain.mode 为 "hill" 或 "ridge" 时 terrainRadiation = Cones，
    // legacyTerrainMode 记原模式名，legacySlopeField（度）与 legacyDensityField（锥底 / 山脊覆盖度，0–1）为原来的
    // 坡度、密度（常数或栅格）。image.cpp 取处理区域内有效像元的平均值（坡度按覆盖度加权），换算成一类锥：
    // 名义锥底半径 kLegacyConeRadius，height = radius·tan(slope)，数密度 = 覆盖度 / (π·radius²)，并写 warning。
    // 缺参数或文件读不了时按平地并写 warning（不抛异常）。ridge 的走向与端面比例不再使用。
    std::string legacyTerrainMode;
    Field legacySlopeField, legacyDensityField;
    static constexpr double kLegacyConeRadius = 10.0;     // m, nominal (the cone model is scale-free at fixed slope and cover)
    static constexpr double kLegacyConeMaxCover = 0.9;    // cone-base cover is clamped below 1 (the model needs Σ n·π·r² < 1)
    static constexpr double kLegacyConeMaxSlope = 80.0;   // degrees; steeper legacy slopes are clamped (tan diverges at 90)
    // 2026-12-06（TiRT 移植 T3b）：统计锥复合地形 surface.terrain = {"mode": "cones", height, radius, density | shapes,
    // classes: [{"classes": [地类码…], height, radius, density | shapes, enabled}]}。coneShapes 为全局锥群（可多类），
    // coneOverrides 按地类覆盖；coneProblems 为不可用条目的原因（相应地类按平地，写入 warnings）。
    struct ConeTerrainOverride {
        std::vector<int> classes;
        std::vector<ConeShape> shapes;
        bool enabled = true;
        std::string source;
    };
    std::vector<ConeShape> coneShapes;
    bool coneGlobalGiven = false;
    std::vector<ConeTerrainOverride> coneOverrides;
    std::vector<std::string> coneProblems;
    // TIRTEB-aligned energy-balance options (defaults follow input_tirteb.csv).
    // 2026-12-09 方法选项（决定 #12）：diffuseFraction 是求解实际用的“请求值”（−1 = Erbs，否则固定比例），由
    // temperature.energy.diffuseSplit（erbs 推荐、缺字段即 erbs | fixed）与 diffuseFraction（固定比例，缺省 0.2）换算得到；
    // 旧写法 diffuseFraction = −1 是 erbs 的别名，只写正数是 fixed。RT 没有短波输入，只能用固定比例（见 config.cpp）。
    double diffuseFraction = -1.0;
    stream::unified::DiffuseSplit diffuseSplit = stream::unified::DiffuseSplit::erbs;
    double diffuseFractionFixed = 0.2;  // fixed 的比例值（erbs 时也记下，供没有短波的路径用，如光学 LAI/Cab 反演）
    bool enforceSolarLimit = true;
    SoilHeatMethod soilHeatMethod = SoilHeatMethod::Surface;
    bool robustTemperature = true;
    // 2026-12-03 (2.2.0): the soil moisture now reaches the temperatures by default. Sellers surface resistance,
    // Johansen soil thermal properties and the leaf water-stress factor follow the pixel moisture; the old behaviour
    // is soilResistance {"method": "constant"}, soilThermal "constant", leafWaterStress "constant".
    bool soilResistanceFromMoisture = true;
    double soilResistance = 200.0;
    // 2026-12-08: the soil surface resistance, conductivity, heat capacity and the reference height are taken from
    // the class table (classes.json soil / atmosphere, overridable through classTable) unless the run configuration
    // gives them explicitly; the *Set flags record which ones were given. The values above are then the overrides.
    bool soilResistanceMethodSet = false;
    bool soilResistanceValueSet = false;
    bool soilConductivitySet = false;
    bool soilVolumetricCapacitySet = false;
    bool referenceHeightSet = false;
    // Leaf water stress beta(theta) multiplies Vcmax: 0 below stressWiltingWetness, 1 above stressCriticalWetness,
    // linear in between, wetness = soil moisture / class saturatedMoisture. Soil grounds only.
    bool leafStressFromMoisture = true;
    double stressWiltingWetness = 0.2;
    double stressCriticalWetness = 0.6;
    // 2026-12-20（方法选项 #15）：temperature.energy.leafStressTarget = vcmaxG0（推荐）| vcmax（原做法）。
    bool leafStressOnG0 = true;
    double stomatalG0 = 0.01;
    double minWindSpeed = 0.05;
    double maxAerodynamicResistance = 400.0;
    double referenceHeight = 15.0;  // override only when referenceHeightSet; else classes.json atmosphere.referenceHeight
    double heatRoughnessKb = -1.0;  // >0 overrides the kB^-1 formula (2026-12-08 formula unification) and any classTable value
                                    // FIX(2026-11-21 B4): bare-soil path only (LAI < 0.5), see energy.h Ground
    // 2026-12-09 方法选项（docs/param-audit/method-options-decisions.md，决定 #1–#7、#11、#13）：temperature.energy 下的
    // 统一方法键（取值名、编码与 fe/ve/py 相同，见 shared/physics/unified_exchange.h 第 0b 节；缺省 = 推荐值）。
    //   stabilityCorrection：on（true，MOST）| off（false，中性 ψ = 0）；prescribedL 对 st 无意义，按 on 并警告。
    //   heatRoughnessMethod：formula | constant（值 heatRoughnessKb > 0，否则地类表 ground.heatRoughnessKbConstant；上限 25，超出夹取并警告）。
    //     没写方法键而 heatRoughnessKb > 0 → constant（旧义：全局覆盖）；heatRoughnessMethodSet 记录是否写了方法键。
    //   urbanRoughnessMethod：macdonald | ruleOfThumb（Grimmond & Oke 1999 d = 0.7h、z0 = 0.1h）。
    //   longwaveFallback：prata | brutsaert | swinbank | none（气象强迫缺 L↓ 时的晴空式；优先于强迫元数据的旧键
    //     variables.longwaveDown.fallback；none = 缺 L↓ 时报错）。longwaveFallbackSet = 运行配置写了该键。
    //   skyAngularModel：isotropic | angular（只影响方向成像的反射天空项；能量平衡的 L↓ 不变）。
    //   canopyResistanceNetwork：ground | scope（SCOPE (LAI+1) 放大）。
    //   soilBottomBoundary：zeroFlux | fixedTemperature（只对 soilHeatMethod = depth 有效）；fixed 的深层温度依次取
    //     deepSoilTemperature（K）、ERA5 stl4、起转初值（警告）。
    //   photosynthesisModel：collatz | md12 | cb6f；st 没有 md12 实现，按 collatz 并警告（photosynthesisModel 记录实际用的值）。
    stream::unified::StabilityCorrection stabilityCorrection = stream::unified::StabilityCorrection::on;
    stream::unified::HeatRoughnessMethod heatRoughnessMethod = stream::unified::HeatRoughnessMethod::formula;
    bool heatRoughnessMethodSet = false;
    stream::unified::UrbanRoughnessMethod urbanRoughnessMethod = stream::unified::UrbanRoughnessMethod::macdonald;
    stream::unified::LongwaveFallback longwaveFallback = stream::unified::LongwaveFallback::prata;
    bool longwaveFallbackSet = false;
    stream::unified::SkyAngularModel skyAngularModel = stream::unified::SkyAngularModel::isotropic;
    stream::unified::CanopyResistanceNetwork canopyResistanceNetwork = stream::unified::CanopyResistanceNetwork::ground;
    stream::unified::SoilBottomBoundary soilBottomBoundary = stream::unified::SoilBottomBoundary::zeroFlux;
    double deepSoilTemperature = std::numeric_limits<double>::quiet_NaN();  // K; NaN = not given
    stream::unified::PhotosynthesisModel photosynthesisModel = stream::unified::PhotosynthesisModel::collatz;
    double cb6fVqmaxRatio = 3.5;  // photosynthesisModel = cb6f：Vqmax25 / Vcmax25
    // 方法键的提示：optionWarnings 进入运行 warning（scene_summary.json warnings，未实现 / 不可用的取值、夹取等）；
    // optionNotes 只写日志（旧键名 / 旧取值按别名读取，不算降级）。
    std::vector<std::string> optionWarnings, optionNotes;
    // Soil emissivity (dry end). When `soilEmissivitySet` (energy.soilEmissivity given) it replaces
    // ground.emissivity of every soil class, so the EB balance and the imaging / retrieval use one value;
    // otherwise both use the class value of classes.json (0.955 for all soil classes).
    double soilEmissivity = 0.955;
    bool soilEmissivitySet = false;
    // Emissivity of saturated soil. Negative keeps the built-in dry-to-wet gain
    // (soilEmissivity + 0.03, capped at 0.995), see physics/soil_emissivity.h.
    double soilEmissivityWet = -1.0;
    // 2026-12-08 参数统一：叶片宽带发射率缺省 = 地类 1 − reflTir − transTir（内置 0.975），EB 与成像共用；
    // leafEmissivitySet（写了 energy.leafEmissivity）时替换所有植被地类的叶片发射率（image.cpp），两边仍共用。
    double leafEmissivity = 0.975;
    bool leafEmissivitySet = false;
    // Thermal imaging: soil directional emissivity from the Hapke rough-surface model, anchored to the class
    // hemispherical value so the broadband balance is unchanged. "constant" keeps the flat class value.
    bool hapkeSoilEmissivity = true;
    double hapkeSoilK = 1.0;
    // "retrieval" (default): directional surface temperature = physical radiance / fixed class emissivity, the
    // convention of MODIS/AHI/SLSTR LST products, so the view-angle response survives. "directional": normalise by
    // the directional emissivity, which removes the angular signal for an isothermal bare soil.
    bool referenceSurfaceTemperature = true;
    double soilConductivity = 1.55;       // override only when soilConductivitySet; else the class ground value
    double soilVolumetricCapacity = 1.298e6;  // override only when soilVolumetricCapacitySet; else the class value
    // "moisture": soil conductivity / heat capacity from the pixel soil moisture (Johansen, coarse soil);
    // "constant": the class values (or soilConductivity / soilVolumetricCapacity when given) for every soil pixel.
    bool soilThermalFromMoisture = true;  // 2026-12-03 default "moisture" (was "constant")
    double soilHeatFraction = 0.35;  // 2026-11-28 统一：0.25 → 0.35（与 stream-engine 的 GST、FacetEB 直接法相同）
    int solarBinWidth = 50;  // nm, energy-balance shortwave grouping (1 = full 1 nm integration)
    int maxIterations = 50;
    // 联合求解后备（TiRT energy_solver）没有开关：固定为只对主求解未闭合的像元 / 时次启用（2026-12-06 精简，
    // 原 energy.jointSolver 的 true / false 已去掉；旧配置里的该键忽略并写 warning）。
    double maxUnconvergedFraction = stream_engine::kDefaultMaxUnconvergedFraction;
    bool iceMelt = true;  // FIX(2026-11-24): snow / ice classes are capped at 273.15 K (melt flux); false restores the old behaviour
    // （energy.maxStabilityIterations 已不使用，2026-12-06 删去该字段；配置里给了只写 warning，见 config.cpp。）
    // Reflected sky of the thermal brightness (2026-11-20). "skyLongwave": {"mode": "auto" | "none"} or a
    // constant / raster field {"value": W m-2} / {"file": ..., "band": n}. auto: EB uses ERA5 strd at the
    // overpass; RT uses the Swinbank clear-sky L↓ of the shaded component temperature. none: legacy (no term).
    enum class SkySource { Auto, None, Field } skySource = SkySource::Auto;
    Field skyLongwave;
    InversionConfig inversion;
    std::optional<SplitWindowConfig> splitWindow;
    std::string opticalInversionReflectance;
    Field opticalInversionMask;
    bool retrieveCab = false;
    // 2026-12-16：多参数生理生化 + LAI 光学联合反演（inversion.target = "biochem"）。
    bool retrieveBiochem = false;
    std::vector<std::string> biochemParameters;   // 空时取默认 {lai, cab, cw, cdm}
    double biochemSigmaReflectance = 0.015;
    // 2026-12-16：EB 额外写出生态碳水通量栅格 eb_eco_fluxes.tif（ET, Ec, Es, GPP, NPP）；缺省 false 保持旧基线逐位不变。
    bool outputEcoFluxes = false;
    AssimilationConfig assimilation;
    int threads = 0;
    // 忽略的冠层/行结构键：配置中给出但无法用于计算的键（2026-12-06 起可用的结构进入 canopyStructures）；
    // 运行时警告，并在 scene_summary.json 的 canopyStructure 里记录。
    // FIX(2026-11-21 C9): crown / row structure keys given in the run config (surface.*) that could not be used.
    std::vector<std::string> ignoredStructureKeys;
    // 2026-12-06（TiRT 移植 T1）：运行配置给出的冠层结构，覆盖地类表里同一地类的结构。
    //   surface.canopyStructure：一个对象或对象数组，每项 {"type": "row"|"crown"|"homogeneous", "classes": [地类码…], 参数…}；
    //   surface.rows / surface.cropRows、surface.crown：同上的简写（type 由键名决定）。
    //   省略 classes 时：垄行作用于 IGBP 12、14（农田），树冠作用于 IGBP 1–5（森林）。参数见 classes.h 的 parseCanopyStructure。
    // Canopy structures of the run configuration; they override the class table for the listed class codes.
    struct CanopyStructureOverride {
        std::vector<int> classes;
        CanopyStructure structure;
        std::string source;  // configuration key, for the summary
    };
    std::vector<CanopyStructureOverride> canopyStructures;
    std::vector<std::string> structureProblems;  // unusable structure entries (the run continues homogeneous)
    // 2026-12-06（单一参考原则）：旧配置里已取消的选项（surface.canopyClosure、结构条目的 closure、
    // temperature.energy.jointSolver）。这些键被忽略，每条在运行开始时写成一条 warning；不影响计算，也不报错。
    std::vector<std::string> retiredOptionWarnings;
    // 2026-12-06（TiRT 移植 T4）：运行配置的城市参数 surface.urban（对象或对象数组），覆盖地类表的 "urban"。
    //   每项 {"classes": [地类码…]（省略时 IGBP 13）, length, width, height, density, azimuth, roof/wall/street
    //   Reflectance、Emissivity…}（见 urban_spec.h）；length、width、height、density、azimuth 也可写成栅格
    //   {"file": …, "band": n}（逐像元建筑参数）。enabled = false 关掉该项。
    struct UrbanOverride {
        std::vector<int> classes;
        UrbanSpec spec;
        std::string source;
        Field length, width, height, density, azimuth;  // optional per-pixel rasters (fromFile)
    };
    std::vector<UrbanOverride> urbanSpecs;
    std::vector<std::string> urbanProblems;  // unusable urban entries (those classes keep the previous model)
    // temperature.urban（RT 模式）：城市 8 组分温度，一个 8 波段文件（顺序见 urban_scene.h）或按 roofSunlit、roofShaded、
    // wallSunlit、wallShaded、streetSunlit、streetShaded、leafSunlit、leafShaded 分别给出；缺省由 4 组分映射。
    std::string urbanTemperatureFile;
    std::array<Field, 8> urbanTemperatures;
    // FIX(2026-11-21 B10, 2026-11-24): EB spin-up = number of whole-hour ERA5 nodes before the overpass
    // (temperature.spinupHours, default 7, 0–240). The march starts at the whole hour that is the spinupHours-th node
    // counted backwards from the last whole hour before the overpass (nodes within 5 min before the overpass do not
    // count); if the ERA5 pack does not cover it, at the earliest covered hour (warning). The first version started at
    // 00 UTC of the overpass day, 2026-11-21 used 24 h (default).
    int spinupHours = 7;
};

// 作用：读取运行配置 JSON（路径 path）并返回 ImageConfig；实现见 config.cpp。
ImageConfig readImageConfig(const std::string& path, std::optional<TemperatureMode> expectedMode = std::nullopt);

}  // namespace stream
