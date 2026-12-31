// ==========================================================================
// 文件：shared/physics/unified_exchange.h
// 功能：StreamStudio 统一公式库（C++，header-only，namespace stream::unified）。
//       2026-12-08 公式统一（规范 §0、§1；docs/param-audit/formula-spec.md）：同一物理关系在
//       原生求解器中以此库为公共入口；像元单源核另有 pxe_ 版本，着色器另有 ue_ 版本。
// 对应实现：GLSL  shared/shader/histream/unified_exchange.glsl（前缀 ue_，逐式对应）
//           Python python/stream-jax/streamjax/physics/unified_exchange.py（常数读 defaults.toml
//                  [common.param.unified]）
//           测试向量 tests/unified/unified_exchange_vectors.txt（Python 生成，
//                  tests/unified/unified_exchange_check.cpp 比对，相对容差 1e-12）
// 标量类型：所有物理函数都是模板，标量可为 double 或 st 的前向自动微分类型 stream::Dual<N>（Ad）。
//       多参数函数按“任一参数为 Dual 则结果为 Dual”提升（unified::Scalar<...>），所以 double 与 Ad
//       可以混合传入；只传 double 时就是普通 double 函数（fe/ve CPU 直接用）。分支按值选择，
//       导数取被选中分支（与 dual.h 约定一致）。
// 健壮性（规范 §0）：不抛异常；非有限或越界输入给出注释中写明的回退值。调用方如需统计/标注，
//       可在调用前用 unified::allFinite(...) 检查输入。
// 单位：温度 K；气压 p 为 Pa（只有 ν(T,p) 用到）；水汽压 hPa；风速 m s-1；长度 m；阻抗 s m-1；
//       换热系数 W m-2 K-1；通量 W m-2；导度（Ball–Berry）mol m-2 s-1；CO2 ppm（µmol mol-1）；
//       同化速率 µmol m-2 s-1。
// 2026-12-09 方法选项（docs/param-audit/method-options-decisions.md）：新增方法选项编码（第 0b 节：enum class +
//       字符串/旧别名解析）、Brutsaert 1975 与按方法分派的晴空 L↓、城市经验比例 d/z0 与分派、天空方向辐亮度
//       skyAngularRadiance、SCOPE (LAI+1) 冠层阻抗网络与分派、constant kB⁻¹ 缺省 2.3026 与上限 25。
// ==========================================================================
#pragma once

#include "../imaging/physics/dual.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <string_view>
#include <type_traits>
#include <vector>

namespace stream::unified {

// ==========================================================================
// 0. 常数（全部 constexpr；与 GLSL 的 UE_*、defaults.toml [common.param.unified] 数值一一相同）
// ==========================================================================
// 基本物理常数（与 shared/imaging/physics/constants.h、physical_constants.h 相同）
constexpr double kPi = 3.14159265358979323846;
constexpr double kKarman = 0.4;                    // von Kármán 常数
constexpr double kGravity = 9.80665;               // m s-2（标准重力）
constexpr double kCpAir = 1004.0;                  // J kg-1 K-1（引擎统一值）
constexpr double kSigma = 5.670374419e-8;          // W m-2 K-4（CODATA 2018）
constexpr double kKelvin = 273.15;

// §1.1 稳定度：Paulson (1970) 不稳定 / Dyer (1974) 线性稳定；ζ 一律夹到 [−5, 1]
constexpr double kZetaMin = -5.0;
constexpr double kZetaMax = 1.0;
constexpr double kUnstableGamma = 16.0;            // x = (1 − 16ζ)^¼（Paulson 1970；Dyer 1974）
constexpr double kStableBeta = 5.0;                // ψ = −5ζ（Dyer 1974）
constexpr double kLogMin = 0.1;                    // 含 ψ 的对数项下限（取自 fe energyphysics.h u* 的 0.1）
constexpr double kUstarMin = 0.001;                // u* 一般下限（st energy.cpp）

// §1.3 阵风：Deardorff (1970) 对流速度；有效风速 U_eff = √(U² + w*²)
constexpr double kBoundaryLayerHeight = 1000.0;    // zi，m（st energy.cpp 现行值）
constexpr double kMinWind = 0.05;                  // m s-1，最小风速（三引擎原值）

// §1.4 空气运动黏度 ν(T,p) = 1.327e-5·(101325/p)·(T/273.15)^1.81（CLM5 技术文档写法）
constexpr double kNu0 = 1.327e-5;                  // m2 s-1
constexpr double kNuPressure0 = 101325.0;          // Pa
constexpr double kNuTemperature0 = 273.15;         // K
constexpr double kNuExponent = 1.81;
constexpr double kNuFallbackTemperature = 288.15;  // 输入无效时按 15 °C、101325 Pa 计算 ν

// §1.4 kB⁻¹ = ln(z0m/z0h)
constexpr double kUstarMinKb = 0.01;               // kB⁻¹ 公式里的 u* 下限（规范 §4）
constexpr double kKbMin = 0.0;
constexpr double kKbMax = 25.0;
constexpr double kKbFallback = 2.302585092994046;  // 输入非有限时的回退值 ln 10（z0h = 0.1 z0，Garratt & Hicks 1973）
// 2026-12-09 方法选项（决定 #2）：heatRoughnessMethod = constant 无值时的 kB⁻¹ = 2.3026（= ln 10，z0h = 0.1 z0m；
// c9dd762 classes.json Ground 缺省；与 kKbFallback 同值，见下面 static_assert）。上限与 formula 相同，统一为 kKbMax = 25。
constexpr double kKbConstantDefault = 2.302585092994046;
// Yang et al. (2008, JAMC 47:276) 式：z0h = (Re_c ν/u*)·exp(−β u*^½ |T*|^¼)，Re_c = 70，β = 7.2 s^½ m^-½ K^-¼（SI；
// Yang et al. 2002 QJRMS 原取 β = 10，2008 改为 7.2；见 Noah-MP / CCPP module_sf_noahmplsm.F90 yang_2008 注释）
constexpr double kYangReynolds = 70.0;
constexpr double kYangBeta = 7.2;
// 2026-12-08（主代理决定）：|T*|^¼ 写成 pow(max(|T*|, 1e-12), ¼)，三种语言同一安全写法——H = 0 时 |T*|^¼ 在 0 处导数无穷
// （JAX 给 NaN 梯度）；值的变化不超过 (1e-12)^¼ = 1e-3 K^¼，对 z0h 的影响可忽略。
constexpr double kYangTstarMin = 1.0e-12;          // K
// Kanda et al. (2007, JAMC 46:1067)：kB⁻¹ = 1.29·Re*^¼ − 2（TEB 选项 KAND07）
constexpr double kKandaA = 1.29;
constexpr double kKandaB = 2.0;
// 水面（光滑面）：Brutsaert (1975, JAS 32:2029；1982《Evaporation into the Atmosphere》§5)：
//   z0h = 30 (ν/u*)·exp(−13.6 κ Pr^⅔)，Pr = 0.71 → z0h ≈ 0.395 ν/u*
//   （粗面 z0+ > 2 用 7.4 z0 exp(−7.3 κ Re*^¼ Pr^½)，本库水面只用光滑面式，见规范 §4）
constexpr double kBrutsaertSmoothA = 30.0;
constexpr double kBrutsaertSmoothB = 13.6;
// 2026-12-08 公式统一（规范 §4 水面，主代理决定）：Charnock z0m 在低风时小于光滑面 z0h，水面 kB⁻¹ 允许为负，
// 不做下限夹取；只保证 z0h 有限且 ≤ 0.01 m（上限仍为 kKbMax）。
constexpr double kWaterZ0hMax = 0.01;              // m
constexpr double kPrandtlAir = 0.71;

// §1.5 整体阻抗 bulkResistance（st energy.cpp 同式）的保护值
constexpr double kBulkHeightMin = 1.01;            // m，z − d 下限（st）
constexpr double kBulkZ0Min = 1.0e-5;              // m，z0m 下限（st 原 1e-4；水面 Charnock z0 ~ 1e-5，故放宽）
constexpr double kZ0hMin = 1.0e-12;                // m
constexpr double kResistanceMin = 1.0e-3;          // s m-1
constexpr double kProfileRatioMin = 1.01;          // ln((z−d)/z0) 中比值下限（st）
constexpr double kWindFloor = 0.01;                // m s-1，廓线换算后的风速下限（st U_h 下限）

// §1.6 Macdonald, Griffiths & Hall (1998, Atmos. Environ. 32:1857) 交错阵列
constexpr double kMacdonaldA = 4.43;               // d/h = 1 + A^(−λp)(λp − 1)
constexpr double kMacdonaldBeta = 1.0;             // 交错阵列 β = 1.0（方阵 3.59 / 0.55）
constexpr double kMacdonaldCd = 1.2;               // 立方体拖曳系数
constexpr double kLambdaPMax = 0.99;
constexpr double kUrbanHeightMin = 0.1;            // m
constexpr double kUrbanZ0Min = 0.01;               // m（λp → 0 时 z0 → 0，用裸地 z0 兜底）
constexpr double kUrbanZ0Max = 5.0;                // m（Masson 2000 的 z0_town 上限）
// 2026-12-09 方法选项（决定 #3）：urbanRoughnessMethod = ruleOfThumb，Grimmond & Oke (1999, JAM 38:1262) 经验比例
// d = 0.7h、z0 = 0.1h（原 fe/ve 的 2h/3 与 h/10 合并为这一个）；h 下限与 z0 夹取同 Macdonald。
constexpr double kRuleOfThumbDisplacement = 0.7;
constexpr double kRuleOfThumbRoughness = 0.1;
constexpr double kStreetWidthMin = 0.1;            // m
// Masson (2000, BLM 94:357) 街谷风：U_can = (2/π)·exp(−h/(4W))·U_top
constexpr double kMassonFactor = 2.0 / kPi;
constexpr double kMassonDecay = 0.25;

// §1.7 DOE-2 外表面对流（EnergyPlus Engineering Reference “DOE-2”；MoWiTT 系数 Booten et al. 2012；
//      TARP 自然对流 Walton 1983）
constexpr double kDoe2WindwardA = 3.26;            // 迎风：h_glass 强迫项 a·V^b（V 为面心高度局地风）
constexpr double kDoe2WindwardB = 0.89;
constexpr double kDoe2LeewardA = 3.55;             // 背风
constexpr double kDoe2LeewardB = 0.617;
constexpr double kTarpVertical = 1.31;             // 立面 h_n = 1.31|ΔT|^⅓（ASHRAE）
constexpr double kTarpUnstableA = 9.482;           // 不稳定 9.482|ΔT|^⅓/(7.238 − |cosΣ|)
constexpr double kTarpUnstableB = 7.238;
constexpr double kTarpStableA = 1.810;             // 稳定 1.810|ΔT|^⅓/(1.382 + |cosΣ|)
constexpr double kTarpStableB = 1.382;
// 粗糙度放大 R_f（EnergyPlus 表 Roughness Multiplier）
constexpr double kRoughnessVeryRough = 2.17;
constexpr double kRoughnessRough = 1.67;
constexpr double kRoughnessMediumRough = 1.52;     // 缺省：混凝土/砖/一般物体
constexpr double kRoughnessMediumSmooth = 1.13;    // 涂层
constexpr double kRoughnessSmooth = 1.11;          // 金属
constexpr double kRoughnessVerySmooth = 1.00;      // 玻璃
constexpr int kExposureWindward = 0;
constexpr int kExposureLeeward = 1;
constexpr int kExposureAverage = 2;                // 风向未知：迎/背风 h_c 取平均

// §1.8 Churchill & Bernstein (1977, J. Heat Transfer 99:300) 圆柱
constexpr double kCbA = 0.3;
constexpr double kCbB = 0.62;
constexpr double kCbC = 0.4;
constexpr double kCbRe = 282000.0;
constexpr double kAirConductivity = 0.0257;        // W m-1 K-1
constexpr double kCylinderDiameterDefault = 0.1;   // m
constexpr double kCylinderDiameterMin = 1.0e-4;    // m

// §1.9 叶片边界层 rb = 70·√(w/u)（双面合计、按单面叶面积；SCOPE resistances.m / Wallace & Verhoef 2000）
constexpr double kLeafBoundaryCoefficient = 70.0;
constexpr double kLeafWindMin = 0.01;              // m s-1（st）
constexpr double kLeafRatioMin = 1.0e-8;           // w/u 下限（st）
constexpr double kLaiMin = 1.0e-6;

// §1.11 晴空长波：Prata (1996, QJRMS 122:1127)；Swinbank (1963, QJRMS 89:339)
constexpr double kPrataXi = 46.5;                  // ξ = 46.5·e/T（e hPa，T K，ξ 单位 cm）
constexpr double kPrataA = 1.2;
constexpr double kPrataB = 3.0;
constexpr double kSwinbank = 5.31e-13;             // L↓ = 5.31e-13·T⁶
// 2026-12-09 方法选项（决定 #4）：Brutsaert (1975, WRR 11:742) ε = 1.24·(e/T)^(1/7)（e hPa，T K）；
// e 下限 0.01 hPa（c9dd762 pixeleb/forcing/forcing_metadata.cpp:761 原式）。
constexpr double kBrutsaertSkyA = 1.24;
constexpr double kBrutsaertVapourMin = 0.01;       // hPa
// 2026-12-09 方法选项（决定 #5）：天空方向辐亮度 skyAngularModel = angular。Unsworth & Monteith (1975, QJRMS 101:13)
// ε(θ) = a + b·ln(u·secθ)，英格兰 46 次晴空扫描均值 a = 0.70 ± 0.05、b = 0.090 ± 0.002（u 为折算可降水 cm）。
// secθ 截断到 kSkySecantMax（θ ≤ 84.26°，地平线附近有界）；归一化用的半球发射率夹到 [kSkyEmissivityMin, 1]。
constexpr double kUnsworthA = 0.70;
constexpr double kUnsworthB = 0.090;
constexpr double kSkySecantMax = 10.0;
constexpr double kSkyEmissivityMin = 0.1;

// §1.13 Ball–Berry（Ball, Woodrow & Berry 1987；叶面湿度与叶面 CO2；Collatz et al. 1991）
constexpr double kTetensA = 6.107;                 // es = 6.107·10^(7.5c/(237.3+c)) hPa（引擎统一 Tetens）
constexpr double kTetensB = 7.5;
constexpr double kTetensC = 237.3;
constexpr double kBoundaryCo2Ratio = 1.37;         // 边界层 H2O/CO2 导度比
constexpr double kStomatalCo2Ratio = 1.6;          // 气孔 H2O/CO2 导度比
constexpr int kBallBerryMaxIterations = 40;        // 2026-12-08 主代理决定：数值控制三处统一（原 24，fe LEAF_STOMATAL_MAX_ITERATIONS）
constexpr double kBallBerryTolerance = 1.0e-6;     // ppm，Ci 二分容差（2026-12-08 主代理决定，原 0.01；消除 double 残差的量化台阶）
constexpr double kConductanceMin = 1.0e-6;         // mol m-2 s-1
constexpr double kCsMin = 1.0e-3;                  // ppm
constexpr double kVapourMin = 1.0e-6;              // hPa
constexpr double kMolarMassAir = 28.96e-3;         // kg mol-1

// §1.14 Sellers et al. (1992, JGR 97:18345) 土壤表面阻抗 rss = exp(8.206 − 4.255·θ/θs)
constexpr double kSellersA = 8.206;
constexpr double kSellersB = 4.255;
constexpr double kSaturationMin = 1.0e-6;

// §1.16 Johansen (1975) 土壤热物性（st energy.cpp johansenSoilThermal 参数原样；水热容统一 4.186e6）
constexpr double kJohansenPorosityMin = 0.2;
constexpr double kJohansenPorosityMax = 0.7;
constexpr double kSoilSolidDensity = 2700.0;       // kg m-3
constexpr double kJohansenDryA = 0.135;            // λ_dry = (0.135ρb + 64.7)/(2700 − 0.947ρb)
constexpr double kJohansenDryB = 64.7;
constexpr double kJohansenDryC = 0.947;
constexpr double kSoilSolidConductivity = 3.0;     // λ_sat = 3^(1−n)·0.57^n
constexpr double kWaterConductivity = 0.57;
constexpr double kKerstenSlope = 0.7;              // Ke = 0.7·log10(Sr) + 1（粗质土）
constexpr double kKerstenThreshold = 0.05;         // Sr ≤ 0.05 时 Ke = 0
constexpr double kSoilSolidCapacity = 2.0e6;       // J m-3 K-1
constexpr double kWaterCapacity = 4.186e6;         // J m-3 K-1（规范 §16 统一值）

// §1.17 深层土柱：顶层 1 cm，逐层 ×1.3 到 3 m，下边界零通量
constexpr double kColumnTopLayer = 0.01;
constexpr double kColumnGrowth = 1.3;
constexpr double kColumnDepth = 3.0;

// §1.18 墙体室内 Robin 边界：h_in = 1/Rsi = 1/0.13 = 7.69 W m-2 K-1（ISO 6946，含室内辐射的综合值）
constexpr double kIndoorConvection = 7.69;
constexpr double kIndoorTemperature = 295.15;      // K，建筑供暖缺省 22 °C

// §1.19 水面 Charnock (1955) z0 = α u*²/g + 0.11 ν/u*（α = 0.011，Smith 1988 光滑项 0.11）
constexpr double kCharnockAlpha = 0.011;
constexpr double kCharnockSmooth = 0.11;
constexpr int kCharnockIterations = 8;
constexpr double kCharnockStartZ0 = 1.0e-4;

// kB⁻¹ 方案编号（与 GLSL UE_KB_*、Python KB_* 相同）
constexpr int kKbYang2008 = 0;        // 自然土壤/裸地/冰雪
constexpr int kKbKanda2007 = 1;       // 不透水面/屋面/路面/城市
constexpr int kKbBrutsaertSmooth = 2; // 水面

static_assert(kKbConstantDefault == kKbFallback, "constant kB-1 default must stay ln 10 (= kKbFallback)");

// ==========================================================================
// 0b. 方法选项编码（2026-12-09 方法选项，决定 #1–#13；docs/param-audit/method-options-decisions.md）
// ==========================================================================
// 每个键一个 enum class。取值名（canonical）是工程/元数据里写出的字符串；旧值只作别名读取（决定的用户规则 5）。
// 整数编码：已有 GPU 缓冲/控制字段整数的键沿用原整数（soilResistanceMethod = 材质 rssMethod、soilThermalMethod =
// 材质 thermalMethod、soilHeatMethod = soilTemperatureMethod、photosynthesisModel = vegetationTemperatureMethod、
// diffuseSplit = shortwave_split::kMode*），其余键推荐值 = 0。GLSL #define UE_*（unified_exchange.glsl）与 Python
// unified_exchange.OPTIONS 的 code 数值相同（tests/unified 逐项核对）。
// 未知取值 → 推荐值并置 fellBack（调用方警告，不报错退出；用户规则 4）。indoorHeatTransferCoefficient（#14）只有数值，
// 即 kIndoorConvection，没有枚举。
enum class StabilityCorrection : int { off = 0, on = 1, prescribedL = 2 };              // #1 "true"|"false"|"prescribedL"(隐藏)
enum class HeatRoughnessMethod : int { formula = 0, constant = 1 };                       // #2
enum class UrbanRoughnessMethod : int { macdonald = 0, ruleOfThumb = 1 };                 // #3
enum class LongwaveFallback : int { prata = 0, brutsaert = 1, swinbank = 2, none = 3 };   // #4
enum class SkyAngularModel : int { isotropic = 0, angular = 1 };                          // #5
enum class CanopyResistanceNetwork : int { ground = 0, scope = 1 };                       // #6
enum class SoilBottomBoundary : int { zeroFlux = 0, fixedTemperature = 1 };               // #7
enum class SoilResistanceMethod : int { constant = 0, sellers = 1 };                      // #8（= 材质 rssMethod）
enum class SoilThermalMethod : int { constant = 0, johansen = 1 };                        // #9（= 材质 thermalMethod）
enum class SoilHeatMethod : int { direct = 0, surface = 1, depth = 2 };                   // #10（= soilTemperatureMethod）
enum class PhotosynthesisModel : int { collatz = 0, md12 = 1, cb6f = 2 };                           // #11（= vegetationTemperatureMethod）
enum class DiffuseSplit : int { fixed = 0, erbs = 1 };                                    // #12（= shortwave_split::kMode*）
enum class SoilEmissivityModel : int { hapke = 0, constant = 1 };                         // #13
// #15（2026-12-20，FLUXNET 205 站 2000–2014 验证）：土壤水分胁迫 β(θ) 作用的对象。vcmaxG0（推荐）：β 同时乘 Vcmax 与
// Ball–Berry 残余导度 g0（土壤干到 β = 0 时不再留 g0 × LAI 的残余蒸腾）；vcmax：只乘 Vcmax（2026-12-03 起的原做法，逐位复现）。
enum class LeafStressTarget : int { vcmaxG0 = 0, vcmax = 1 };                            // #15

// 名表项；表以 {nullptr, …} 结尾。names 按“推荐、备选、隐藏”排列，names[0] 即推荐值（默认）。
template <class E> struct OptionEntry {
    const char* text;
    E value;
};
template <class E> struct OptionTraits;

template <> struct OptionTraits<StabilityCorrection> {
    static constexpr const char* key = "stabilityCorrection";
    static constexpr OptionEntry<StabilityCorrection> names[] = {
        {"true", StabilityCorrection::on}, {"false", StabilityCorrection::off},
        {"prescribedL", StabilityCorrection::prescribedL}, {nullptr, StabilityCorrection::on}};
    static constexpr OptionEntry<StabilityCorrection> aliases[] = {
        {"1", StabilityCorrection::on}, {"0", StabilityCorrection::off}, {nullptr, StabilityCorrection::on}};
};
template <> struct OptionTraits<HeatRoughnessMethod> {
    static constexpr const char* key = "heatRoughnessMethod";
    static constexpr OptionEntry<HeatRoughnessMethod> names[] = {
        {"formula", HeatRoughnessMethod::formula}, {"constant", HeatRoughnessMethod::constant},
        {nullptr, HeatRoughnessMethod::formula}};
    static constexpr OptionEntry<HeatRoughnessMethod> aliases[] = {{nullptr, HeatRoughnessMethod::formula}};
};
template <> struct OptionTraits<UrbanRoughnessMethod> {
    static constexpr const char* key = "urbanRoughnessMethod";
    static constexpr OptionEntry<UrbanRoughnessMethod> names[] = {
        {"macdonald", UrbanRoughnessMethod::macdonald}, {"ruleOfThumb", UrbanRoughnessMethod::ruleOfThumb},
        {nullptr, UrbanRoughnessMethod::macdonald}};
    static constexpr OptionEntry<UrbanRoughnessMethod> aliases[] = {{nullptr, UrbanRoughnessMethod::macdonald}};
};
template <> struct OptionTraits<LongwaveFallback> {
    static constexpr const char* key = "longwaveFallback";
    static constexpr OptionEntry<LongwaveFallback> names[] = {
        {"prata", LongwaveFallback::prata}, {"brutsaert", LongwaveFallback::brutsaert},
        {"swinbank", LongwaveFallback::swinbank}, {"none", LongwaveFallback::none}, {nullptr, LongwaveFallback::prata}};
    // st 旧键 variables.longwaveDown.fallback 的取值 none | brutsaert 与新取值同名（brutsaert 按字面实现 Brutsaert）。
    static constexpr OptionEntry<LongwaveFallback> aliases[] = {{nullptr, LongwaveFallback::prata}};
};
template <> struct OptionTraits<SkyAngularModel> {
    static constexpr const char* key = "skyAngularModel";
    static constexpr OptionEntry<SkyAngularModel> names[] = {
        {"isotropic", SkyAngularModel::isotropic}, {"angular", SkyAngularModel::angular}, {nullptr, SkyAngularModel::isotropic}};
    static constexpr OptionEntry<SkyAngularModel> aliases[] = {{nullptr, SkyAngularModel::isotropic}};
};
template <> struct OptionTraits<CanopyResistanceNetwork> {
    static constexpr const char* key = "canopyResistanceNetwork";
    static constexpr OptionEntry<CanopyResistanceNetwork> names[] = {
        {"ground", CanopyResistanceNetwork::ground}, {"scope", CanopyResistanceNetwork::scope},
        {nullptr, CanopyResistanceNetwork::ground}};
    static constexpr OptionEntry<CanopyResistanceNetwork> aliases[] = {{nullptr, CanopyResistanceNetwork::ground}};
};
template <> struct OptionTraits<SoilBottomBoundary> {
    static constexpr const char* key = "soilBottomBoundary";
    static constexpr OptionEntry<SoilBottomBoundary> names[] = {
        {"zeroFlux", SoilBottomBoundary::zeroFlux}, {"fixedTemperature", SoilBottomBoundary::fixedTemperature},
        {nullptr, SoilBottomBoundary::zeroFlux}};
    static constexpr OptionEntry<SoilBottomBoundary> aliases[] = {{nullptr, SoilBottomBoundary::zeroFlux}};
};
template <> struct OptionTraits<SoilResistanceMethod> {
    static constexpr const char* key = "soilResistanceMethod";
    static constexpr OptionEntry<SoilResistanceMethod> names[] = {
        {"sellers", SoilResistanceMethod::sellers}, {"constant", SoilResistanceMethod::constant},
        {nullptr, SoilResistanceMethod::sellers}};
    static constexpr OptionEntry<SoilResistanceMethod> aliases[] = {{nullptr, SoilResistanceMethod::sellers}};
};
template <> struct OptionTraits<SoilThermalMethod> {
    static constexpr const char* key = "soilThermalMethod";
    static constexpr OptionEntry<SoilThermalMethod> names[] = {
        {"johansen", SoilThermalMethod::johansen}, {"constant", SoilThermalMethod::constant}, {nullptr, SoilThermalMethod::johansen}};
    // st 旧键 soilThermal 的取值 moisture 即 Johansen。
    static constexpr OptionEntry<SoilThermalMethod> aliases[] = {
        {"moisture", SoilThermalMethod::johansen}, {nullptr, SoilThermalMethod::johansen}};
};
template <> struct OptionTraits<SoilHeatMethod> {
    static constexpr const char* key = "soilHeatMethod";
    static constexpr OptionEntry<SoilHeatMethod> names[] = {
        {"surface", SoilHeatMethod::surface}, {"depth", SoilHeatMethod::depth}, {"direct", SoilHeatMethod::direct},
        {nullptr, SoilHeatMethod::surface}};
    // fe/ve 旧键 control.soilTemperatureMethod / 材质 params.method：1 = surface，2 = depth，0 = direct。
    static constexpr OptionEntry<SoilHeatMethod> aliases[] = {
        {"1", SoilHeatMethod::surface}, {"2", SoilHeatMethod::depth}, {"0", SoilHeatMethod::direct}, {nullptr, SoilHeatMethod::surface}};
};
template <> struct OptionTraits<PhotosynthesisModel> {
    static constexpr const char* key = "photosynthesisModel";
    static constexpr OptionEntry<PhotosynthesisModel> names[] = {
        {"collatz", PhotosynthesisModel::collatz}, {"md12", PhotosynthesisModel::md12}, {"cb6f", PhotosynthesisModel::cb6f}, {nullptr, PhotosynthesisModel::collatz}};
    // fe/ve 旧键 vegetationTemperatureMethod：0 = collatz，1 = md12。
    static constexpr OptionEntry<PhotosynthesisModel> aliases[] = {
        {"0", PhotosynthesisModel::collatz}, {"1", PhotosynthesisModel::md12}, {nullptr, PhotosynthesisModel::collatz}};
};
template <> struct OptionTraits<DiffuseSplit> {
    static constexpr const char* key = "diffuseSplit";
    static constexpr OptionEntry<DiffuseSplit> names[] = {
        {"erbs", DiffuseSplit::erbs}, {"fixed", DiffuseSplit::fixed}, {nullptr, DiffuseSplit::erbs}};
    // fe/ve 旧键 light.diffuseFractionMode 取值同名；st 旧 diffuseFraction = −1 / 正数 由调用方按数值换算。
    static constexpr OptionEntry<DiffuseSplit> aliases[] = {{nullptr, DiffuseSplit::erbs}};
};
template <> struct OptionTraits<SoilEmissivityModel> {
    static constexpr const char* key = "soilEmissivityModel";
    static constexpr OptionEntry<SoilEmissivityModel> names[] = {
        {"hapke", SoilEmissivityModel::hapke}, {"constant", SoilEmissivityModel::constant}, {nullptr, SoilEmissivityModel::hapke}};
    // fe/ve 旧键 Scene.backgroundHeterogeneity：Hapke → hapke（大小写不敏感即可），None / Lambert → constant。
    static constexpr OptionEntry<SoilEmissivityModel> aliases[] = {
        {"None", SoilEmissivityModel::constant}, {"Lambert", SoilEmissivityModel::constant}, {nullptr, SoilEmissivityModel::hapke}};
};
template <> struct OptionTraits<LeafStressTarget> {
    static constexpr const char* key = "leafStressTarget";
    static constexpr OptionEntry<LeafStressTarget> names[] = {
        {"vcmaxG0", LeafStressTarget::vcmaxG0}, {"vcmax", LeafStressTarget::vcmax}, {nullptr, LeafStressTarget::vcmaxG0}};
    static constexpr OptionEntry<LeafStressTarget> aliases[] = {{nullptr, LeafStressTarget::vcmaxG0}};
};

// 解析结果：value 为取值；fellBack = 未知取值已回退到推荐值（调用方警告）；alias = 用了旧值/大小写不同的写法
// （调用方可提示“请改用 canonical 名”）。空串视为未给出：推荐值，两个标志都为 false。
template <class E> struct ParsedOption {
    E value;
    bool fellBack = false;
    bool alias = false;
};

namespace detail {
// 删除选项文本两端空白，返回指向原字符串的视图。
inline std::string_view trimOption(std::string_view s)
{
    const auto space = [](char c) { return std::isspace(static_cast<unsigned char>(c)) != 0; };
    while (!s.empty() && space(s.front())) s.remove_prefix(1);
    while (!s.empty() && space(s.back())) s.remove_suffix(1);
    return s;
}
// 逐字符忽略大小写比较选项值，长度不同直接判为不匹配。
inline bool equalsNoCase(std::string_view a, const char* b)
{
    const std::string_view bv(b);
    if (a.size() != bv.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (std::tolower(static_cast<unsigned char>(a[i])) != std::tolower(static_cast<unsigned char>(bv[i]))) return false;
    return true;
}
}  // namespace detail

// 推荐值（= names[0]，即默认值）。
template <class E> constexpr E optionRecommended() { return OptionTraits<E>::names[0].value; }
// 统一键名（叶子名）。
template <class E> constexpr const char* optionKey() { return OptionTraits<E>::key; }
// 整数编码（= GLSL UE_* = Python OPTIONS[key]["codes"]）。
template <class E> constexpr int optionCode(E value) { return static_cast<int>(value); }

// 字符串 → 取值：先比 canonical 名（区分大小写），再不区分大小写比 canonical 名与别名；都不中 → 推荐值 + fellBack。
template <class E>
ParsedOption<E> parseOption(std::string_view text)
{
    using Tr = OptionTraits<E>;
    const std::string_view t = detail::trimOption(text);
    if (t.empty()) return {optionRecommended<E>(), false, false};
    for (const auto* e = Tr::names; e->text; ++e)
        if (t == e->text) return {e->value, false, false};
    for (const auto* e = Tr::names; e->text; ++e)
        if (detail::equalsNoCase(t, e->text)) return {e->value, false, true};
    for (const auto* e = Tr::aliases; e->text; ++e)
        if (detail::equalsNoCase(t, e->text)) return {e->value, false, true};
    return {optionRecommended<E>(), true, false};
}

// 整数编码 → 取值（GPU/旧整数字段）；不在表中 → 推荐值 + fellBack。
template <class E>
ParsedOption<E> optionFromCode(int code)
{
    for (const auto* e = OptionTraits<E>::names; e->text; ++e)
        if (static_cast<int>(e->value) == code) return {e->value, false, false};
    return {optionRecommended<E>(), true, false};
}

// 取值 → canonical 名（写工程/元数据用）；非法枚举值 → 推荐值的名。
template <class E>
const char* optionName(E value)
{
    for (const auto* e = OptionTraits<E>::names; e->text; ++e)
        if (e->value == value) return e->text;
    return OptionTraits<E>::names[0].text;
}

// 按键名解析（配置读取处的通用入口、测试用）：code 为整数编码；未知键 → code = −1、fellBack、knownKey = false。
struct OptionParse {
    int code = -1;
    bool fellBack = true;
    bool alias = false;
    bool knownKey = false;
};
namespace detail {
// 仅当键与当前枚举匹配时解析值并写入统一结果。
template <class E>
bool parseOptionKey(std::string_view key, std::string_view text, OptionParse& out)
{
    if (key != OptionTraits<E>::key) return false;
    const ParsedOption<E> p = parseOption<E>(text);
    out = {static_cast<int>(p.value), p.fellBack, p.alias, true};
    return true;
}
}  // namespace detail
// 根据配置键选择对应枚举的解析器，统一处理各类方法选项。
inline OptionParse parseOptionByKey(std::string_view key, std::string_view text)
{
    OptionParse out;
    (void)(detail::parseOptionKey<StabilityCorrection>(key, text, out) || detail::parseOptionKey<HeatRoughnessMethod>(key, text, out) ||
           detail::parseOptionKey<UrbanRoughnessMethod>(key, text, out) || detail::parseOptionKey<LongwaveFallback>(key, text, out) ||
           detail::parseOptionKey<SkyAngularModel>(key, text, out) || detail::parseOptionKey<CanopyResistanceNetwork>(key, text, out) ||
           detail::parseOptionKey<SoilBottomBoundary>(key, text, out) || detail::parseOptionKey<SoilResistanceMethod>(key, text, out) ||
           detail::parseOptionKey<SoilThermalMethod>(key, text, out) || detail::parseOptionKey<SoilHeatMethod>(key, text, out) ||
           detail::parseOptionKey<PhotosynthesisModel>(key, text, out) || detail::parseOptionKey<DiffuseSplit>(key, text, out) ||
           detail::parseOptionKey<SoilEmissivityModel>(key, text, out) || detail::parseOptionKey<LeafStressTarget>(key, text, out));
    return out;
}

// 带回退标志的结果（方法分派函数用）：fellBack = 缺数据或未知方法，已按注释回退（调用方警告）。
template <class T> struct WithFallback {
    T value{};
    bool fellBack = false;
};

// ==========================================================================
// 标量工具
// ==========================================================================
namespace detail {
template <class T> struct ScalarOf { using type = double; };
template <int N> struct ScalarOf<Dual<N>> { using type = Dual<N>; };
template <class A, class B> struct Join { using type = std::conditional_t<std::is_same_v<A, double>, B, A>; };
template <class... Ts> struct Promote;
template <class T> struct Promote<T> { using type = typename ScalarOf<std::decay_t<T>>::type; };
template <class T, class... Ts> struct Promote<T, Ts...> {
    using type = typename Join<typename ScalarOf<std::decay_t<T>>::type, typename Promote<Ts...>::type>::type;
};
}  // namespace detail

// 提升后的标量：任一参数为 Dual<N> 则为 Dual<N>，否则 double。
template <class... Ts> using Scalar = typename detail::Promote<Ts...>::type;

// 普通双精度值无需拆解，直接用于分支判断。
inline double val(double x) { return x; }
// 取对偶数的原值作比较，不将导数带入控制流。
template <int N> double val(const Dual<N>& x) { return x.v; }
// 只检查标量原值是否有限，不检验导数各分量。
template <class T> bool finite(const T& x) { return std::isfinite(val(static_cast<Scalar<T>>(x))); }
// 逐项检查参数包，任一标量非有限即返回假。
template <class... Ts> bool allFinite(const Ts&... xs) { return (finite(xs) && ...); }

// ==========================================================================
// §1.1 稳定度（A2/A3）
// ==========================================================================
// ζ = (z − d)/L = (z − d)·(1/L)，夹到 [−5, 1]；非有限 → 0（中性）。
template <class A, class B>
Scalar<A, B> zeta(const A& zMinusD, const B& inverseObukhov)
{
    using T = Scalar<A, B>;
    const T z = T(zMinusD) * T(inverseObukhov);
    if (!finite(z)) return T(0.0);
    return ad::clamp(z, kZetaMin, kZetaMax);
}

// 动量 ψm(ζ)：不稳定 Paulson (1970)，稳定 −5ζ；ζ 先夹到 [−5, 1]；非有限 → 0。
template <class Z>
Scalar<Z> psim(const Z& zeta0)
{
    using T = Scalar<Z>;
    T z(zeta0);
    if (!finite(z)) return T(0.0);
    z = ad::clamp(z, kZetaMin, kZetaMax);
    if (val(z) >= 0.0) return -kStableBeta * z;
    const T x = ad::pow(1.0 - kUnstableGamma * z, 0.25);
    return 2.0 * ad::log((1.0 + x) / 2.0) + ad::log((1.0 + x * x) / 2.0) - 2.0 * ad::atan(x) + kPi / 2.0;
}

// 热量 ψh(ζ)：不稳定 2 ln((1 + x²)/2)，稳定 −5ζ；ζ 先夹到 [−5, 1]；非有限 → 0。
template <class Z>
Scalar<Z> psih(const Z& zeta0)
{
    using T = Scalar<Z>;
    T z(zeta0);
    if (!finite(z)) return T(0.0);
    z = ad::clamp(z, kZetaMin, kZetaMax);
    if (val(z) >= 0.0) return -kStableBeta * z;
    const T x = ad::pow(1.0 - kUnstableGamma * z, 0.25);
    return 2.0 * ad::log((1.0 + x * x) / 2.0);
}

// 热量无量纲梯度 φh(ζ)：稳定 1 + 5ζ，不稳定 (1 − 16ζ)^(−½)；非有限 → 1。
template <class Z>
Scalar<Z> phih(const Z& zeta0)
{
    using T = Scalar<Z>;
    T z(zeta0);
    if (!finite(z)) return T(1.0);
    z = ad::clamp(z, kZetaMin, kZetaMax);
    if (val(z) >= 0.0) return 1.0 + kStableBeta * z;
    return 1.0 / ad::sqrt(1.0 - kUnstableGamma * z);
}

// 1/L = −κ g H/(ρ cp T u*³)，ζ = (z − d)/L 夹到 [−5, 1] 后再换算回 1/L（fe energyphysics.h 做法）。
// 回退：任一输入非有限或 ρ、T ≤ 0 → 0（中性）。u* 下限 kUstarMin，z − d 下限 1e-3 m。
template <class H, class R, class Ta, class U, class Z>
Scalar<H, R, Ta, U, Z> inverseObukhov(const H& sensible, const R& density, const Ta& airTemperature, const U& ustar,
                                      const Z& zMinusD)
{
    using T = Scalar<H, R, Ta, U, Z>;
    if (!allFinite(sensible, density, airTemperature, ustar, zMinusD)) return T(0.0);
    if (!(val(T(density)) > 0.0) || !(val(T(airTemperature)) > 0.0)) return T(0.0);
    const T u = ad::max(T(ustar), kUstarMin);
    const T height = ad::max(T(zMinusD), 1.0e-3);
    const T raw = -kKarman * kGravity * T(sensible) / (T(density) * kCpAir * T(airTemperature) * u * u * u);
    return ad::clamp(raw * height, kZetaMin, kZetaMax) / height;
}

// ==========================================================================
// §1.2 粗糙子层（A4）：Garratt φ*（st energy.cpp Similarity::phstar 原样，ζ 改用统一限幅）
// ==========================================================================
// φ*(z)：ζ = z·(1/L)（按 st 原式用离地高度 z，不是 z − d）。不稳定 (z − d)/(zr − d)·(x² − 1)/(x² + 1)，
// x = (1 − 16ζ)^¼；稳定 −5ζ；中性 0。
template <class Zh, class Zr, class D, class L>
Scalar<Zh, Zr, D, L> phstar(const Zh& height, const Zr& sublayerTop, const D& displacement, const L& inverseObukhovValue)
{
    using T = Scalar<Zh, Zr, D, L>;
    const T z(height);
    const T zt = zeta(z, inverseObukhovValue);
    if (val(zt) < 0.0) {
        const T x = ad::pow(1.0 - kUnstableGamma * zt, 0.25);
        return (z - T(displacement)) / ad::max(T(sublayerTop) - T(displacement), 1.0e-9) * ((x * x - 1.0) / (x * x + 1.0));
    }
    return -kStableBeta * zt;
}

// 粗糙子层阻抗 rar = [(zr − hc)/(zr − d) − φ*(zr) + φ*(hc)]/(κ u*)（st energy.cpp 原式）。
// u* 下限 kUstarMin；非有限输入 → 0。
template <class U, class Zr, class Hc, class D, class L>
Scalar<U, Zr, Hc, D, L> roughnessSublayerResistance(const U& ustar, const Zr& sublayerTop, const Hc& canopyHeight,
                                                    const D& displacement, const L& inverseObukhovValue)
{
    using T = Scalar<U, Zr, Hc, D, L>;
    if (!allFinite(ustar, sublayerTop, canopyHeight, displacement)) return T(0.0);
    const T u = ad::max(T(ustar), kUstarMin);
    const T zr(sublayerTop), hc(canopyHeight), d(displacement);
    return 1.0 / (kKarman * u) * ((zr - hc) / ad::max(zr - d, 1.0e-6) -
                                  phstar(zr, zr, d, inverseObukhovValue) + phstar(hc, zr, d, inverseObukhovValue));
}

// 冠顶涡扩散系数 Kh = κ u* (zr − d)，稳定度修正（st 现行）：不稳定 ×√(1 − 16ζh)，稳定 ÷(1 + 5ζh)，
// ζh = (hc − d)/L（统一限幅）。下限 1e-6；非有限输入 → 1e-6。
template <class U, class Zr, class Hc, class D, class L>
Scalar<U, Zr, Hc, D, L> canopyTopKh(const U& ustar, const Zr& sublayerTop, const Hc& canopyHeight, const D& displacement,
                                    const L& inverseObukhovValue)
{
    using T = Scalar<U, Zr, Hc, D, L>;
    if (!allFinite(ustar, sublayerTop, canopyHeight, displacement)) return T(1.0e-6);
    const T u = ad::max(T(ustar), kUstarMin);
    T kh = kKarman * u * ad::max(T(sublayerTop) - T(displacement), 1.0e-6);
    const T zh = zeta(T(canopyHeight) - T(displacement), inverseObukhovValue);
    if (val(zh) < 0.0) kh = kh * ad::sqrt(ad::max(1.0 - kUnstableGamma * zh, 1.0e-6));
    else if (val(zh) > 0.0) kh = kh / (1.0 + kStableBeta * zh);
    return ad::max(kh, 1.0e-6);
}

// ==========================================================================
// §1.3 阵风（A5）：Deardorff w* 与有效风速
// ==========================================================================
// w* = (g·zi·max(H, 0)/(ρ cp T))^⅓；H ≤ 0 或输入无效 → 0。
template <class H, class R, class Ta>
Scalar<H, R, Ta> convectiveVelocity(const H& sensible, const R& density, const Ta& airTemperature,
                                    double mixedLayerHeight = kBoundaryLayerHeight)
{
    using T = Scalar<H, R, Ta>;
    if (!allFinite(sensible, density, airTemperature) || !std::isfinite(mixedLayerHeight)) return T(0.0);
    if (!(val(T(sensible)) > 0.0) || !(val(T(density)) > 0.0) || !(val(T(airTemperature)) > 0.0)) return T(0.0);
    return ad::cbrt(kGravity * mixedLayerHeight * T(sensible) / (T(density) * kCpAir * T(airTemperature)));
}

// U_eff = √(max(U, 0.05)² + w*²)；U 非有限 → 0.05；w* 非有限或 < 0 → 0。
template <class U, class W>
Scalar<U, W> effectiveWind(const U& wind, const W& wstar)
{
    using T = Scalar<U, W>;
    const T u = finite(wind) ? ad::max(T(wind), kMinWind) : T(kMinWind);
    const T w = finite(wstar) ? ad::max(T(wstar), 0.0) : T(0.0);
    return ad::sqrt(u * u + w * w);
}

// ==========================================================================
// §1.4 空气运动黏度与 kB⁻¹（A13）
// ==========================================================================
// ν(T, p) = 1.327e-5·(101325/p)·(T/273.15)^1.81，p 单位 Pa；T 或 p 无效 → 按 288.15 K、101325 Pa。
template <class Ta, class P>
Scalar<Ta, P> airKinematicViscosity(const Ta& airTemperature, const P& pressurePa)
{
    using T = Scalar<Ta, P>;
    if (!allFinite(airTemperature, pressurePa) || !(val(T(airTemperature)) > 0.0) || !(val(T(pressurePa)) > 0.0))
        return T(kNu0 * std::pow(kNuFallbackTemperature / kNuTemperature0, kNuExponent));
    return kNu0 * (kNuPressure0 / T(pressurePa)) * ad::pow(T(airTemperature) / kNuTemperature0, kNuExponent);
}

namespace detail {
// 将 kB⁻¹ 限制到物理范围，非有限值改用统一备用常数。
template <class T>
T clampKb(const T& kb)
{
    if (!finite(kb)) return T(kKbFallback);
    return ad::clamp(kb, kKbMin, kKbMax);
}
}  // namespace detail

// Yang et al. (2008)：z0h = (70ν/u*)·exp(−7.2·u*^½·|T*|^¼)，T* = −H/(ρ cp u*)；kB⁻¹ = ln(z0m/z0h) ∈ [0, 25]。
// u* 下限 0.01；z0m ≤ 0、ρ ≤ 0、ν ≤ 0 或非有限 → kKbFallback。
template <class Z0, class U, class H, class R, class Nu>
Scalar<Z0, U, H, R, Nu> kbYang2008(const Z0& z0m, const U& ustar, const H& sensible, const R& density, const Nu& viscosity)
{
    using T = Scalar<Z0, U, H, R, Nu>;
    if (!allFinite(z0m, ustar, sensible, density, viscosity) || !(val(T(z0m)) > 0.0) || !(val(T(density)) > 0.0) ||
        !(val(T(viscosity)) > 0.0))
        return T(kKbFallback);
    const T u = ad::max(T(ustar), kUstarMinKb);
    const T tstar = -T(sensible) / (T(density) * kCpAir * u);
    const T z0h = kYangReynolds * T(viscosity) / u * ad::exp(-kYangBeta * ad::sqrt(u) * ad::pow(ad::max(ad::abs(tstar), kYangTstarMin), 0.25));
    return detail::clampKb(T(ad::log(T(z0m) / z0h)));
}

// Kanda et al. (2007)：kB⁻¹ = 1.29·Re*^¼ − 2，Re* = u*·z0m/ν；∈ [0, 25]；u* 下限 0.01。
template <class Z0, class U, class Nu>
Scalar<Z0, U, Nu> kbKanda2007(const Z0& z0m, const U& ustar, const Nu& viscosity)
{
    using T = Scalar<Z0, U, Nu>;
    if (!allFinite(z0m, ustar, viscosity) || !(val(T(z0m)) > 0.0) || !(val(T(viscosity)) > 0.0)) return T(kKbFallback);
    const T u = ad::max(T(ustar), kUstarMinKb);
    const T reynolds = u * T(z0m) / T(viscosity);
    return detail::clampKb(T(kKandaA * ad::pow(reynolds, 0.25) - kKandaB));
}

// 水面光滑面 Brutsaert (1975/1982)：z0h = min(30(ν/u*)·exp(−13.6 κ Pr^⅔), 0.01 m)；kB⁻¹ = ln(z0m/z0h) ≤ 25，
// 可为负（2026-12-08 公式统一，规范 §4 水面：不夹下限）；u* 下限 0.01。
template <class Z0, class U, class Nu>
Scalar<Z0, U, Nu> kbBrutsaertSmooth(const Z0& z0m, const U& ustar, const Nu& viscosity)
{
    using T = Scalar<Z0, U, Nu>;
    if (!allFinite(z0m, ustar, viscosity) || !(val(T(z0m)) > 0.0) || !(val(T(viscosity)) > 0.0)) return T(kKbFallback);
    const T u = ad::max(T(ustar), kUstarMinKb);
    const T z0h = ad::min(T(kBrutsaertSmoothA * T(viscosity) / u *
                            std::exp(-kBrutsaertSmoothB * kKarman * std::pow(kPrandtlAir, 2.0 / 3.0))),
                          kWaterZ0hMax);
    const T kb = ad::log(T(z0m) / z0h);
    if (!finite(kb)) return T(kKbFallback);
    return ad::min(kb, kKbMax);
}

// 按方案选 kB⁻¹；overrideKb > 0（运行配置 energy.heatRoughnessKb 或用户 classTable ground.heatRoughnessKb）为显式覆盖。
// scheme：kKbYang2008 / kKbKanda2007 / kKbBrutsaertSmooth；未知方案 → Yang。
template <class Z0, class U, class H, class R, class Nu>
Scalar<Z0, U, H, R, Nu> heatRoughnessKb(int scheme, const Z0& z0m, const U& ustar, const H& sensible, const R& density,
                                        const Nu& viscosity, double overrideKb = 0.0)
{
    using T = Scalar<Z0, U, H, R, Nu>;
    if (std::isfinite(overrideKb) && overrideKb > 0.0) return T(overrideKb);
    if (scheme == kKbKanda2007) return T(kbKanda2007(z0m, ustar, viscosity));
    if (scheme == kKbBrutsaertSmooth) return T(kbBrutsaertSmooth(z0m, ustar, viscosity));
    return T(kbYang2008(z0m, ustar, sensible, density, viscosity));
}

// z0h = z0m·exp(−kB⁻¹)，下限 1e-12。
template <class Z0, class K>
Scalar<Z0, K> heatRoughness(const Z0& z0m, const K& kb)
{
    using T = Scalar<Z0, K>;
    return ad::max(T(z0m) * ad::exp(-T(kb)), kZ0hMin);
}

// 2026-12-09 方法选项（决定 #2）：heatRoughnessMethod = constant 的 kB⁻¹（值取 st classes.json heatRoughnessKbConstant /
// energy.heatRoughnessKb，fe/ve 材质或控制项）。value 非有限或 ≤ 0（未给）→ kKbConstantDefault = 2.3026，fellBack；
// > kKbMax = 25 → 25，fellBack（夹到 25 并警告，不报错）；否则原值。
inline WithFallback<double> constantHeatRoughnessKb(double value)
{
    if (!std::isfinite(value) || !(value > 0.0)) return {kKbConstantDefault, true};
    if (value > kKbMax) return {kKbMax, true};
    return {value, false};
}

// ==========================================================================
// §1.5 对数廓线与整体阻抗
// ==========================================================================
// u* = κU/[ln((z − d)/z0m) − ψm((z − d)/L) + ψm(z0m/L)]；保护同 bulkResistance：z − d ≥ 1.01，z0m ∈ [1e-5, (z−d)/2]，
// U ≥ 0.05，对数项 ≥ 0.1；结果 ≥ 0.001。非有限 → 0.001·…（按保护值计算，U 非有限 → 0.05）。
template <class U, class Z, class Z0, class L>
Scalar<U, Z, Z0, L> frictionVelocity(const U& wind, const Z& zMinusD, const Z0& z0m, const L& inverseObukhovValue)
{
    using T = Scalar<U, Z, Z0, L>;
    const T height = finite(zMinusD) ? ad::max(T(zMinusD), kBulkHeightMin) : T(kBulkHeightMin);
    const T z0 = finite(z0m) ? ad::clamp(T(z0m), T(kBulkZ0Min), height / 2.0) : T(kBulkZ0Min);
    const T u = finite(wind) ? ad::max(T(wind), kMinWind) : T(kMinWind);
    const T momentum = ad::log(height / z0) - psim(zeta(height, inverseObukhovValue)) + psim(zeta(z0, inverseObukhovValue));
    return ad::max(kKarman * u / ad::max(momentum, kLogMin), kUstarMin);
}

// 廓线换算风速：U(z) = U_ref·[ln((z−d)/z0) − ψm(ζ) + ψm(ζ0)]/[ln((zref−d)/z0) − ψm(ζref) + ψm(ζ0)]（比值下限 1.01，
// 分母 ≥ 0.1，z0 ≥ 1e-5，U_ref ≥ 0.05；结果 ≥ 0.01）。用于屋顶风、fe 面心高度风换算。
template <class U, class Zr, class Z, class Z0, class L>
Scalar<U, Zr, Z, Z0, L> windAtHeight(const U& referenceWind, const Zr& referenceMinusD, const Z& zMinusD, const Z0& z0m,
                                     const L& inverseObukhovValue)
{
    using T = Scalar<U, Zr, Z, Z0, L>;
    if (!allFinite(referenceMinusD, zMinusD)) return T(kWindFloor);
    const T uref = finite(referenceWind) ? ad::max(T(referenceWind), kMinWind) : T(kMinWind);
    const T z0 = finite(z0m) ? ad::max(T(z0m), kBulkZ0Min) : T(kBulkZ0Min);
    const T psi0 = psim(zeta(z0, inverseObukhovValue));
    const T top = ad::log(ad::max(T(zMinusD) / z0, kProfileRatioMin)) - psim(zeta(T(zMinusD), inverseObukhovValue)) + psi0;
    const T bottom = ad::log(ad::max(T(referenceMinusD) / z0, kProfileRatioMin)) -
                     psim(zeta(T(referenceMinusD), inverseObukhovValue)) + psi0;
    return ad::max(uref * top / ad::max(bottom, kLogMin), kWindFloor);
}

// 整体阻抗 ra = [ln((z−d)/z0m) − ψm + ψm0]·[ln((z−d)/z0h) − ψh + ψh0]/(κ² U)，z0h = z0m·e^(−kB⁻¹)（st energy.cpp 同式）。
// 裸土、路面、水面共用；U 传有效风速 U_eff。保护：z − d ≥ 1.01，z0m ∈ [1e-5, (z−d)/2]，U ≥ 0.05，z0h ≥ 1e-12，
// 两个对数项各 ≥ 0.1，ra ≥ 1e-3。kB⁻¹ 非有限 → kKbFallback。
template <class Z, class Z0, class K, class U, class L>
Scalar<Z, Z0, K, U, L> bulkResistance(const Z& zMinusD, const Z0& z0m, const K& kb, const U& wind,
                                      const L& inverseObukhovValue)
{
    using T = Scalar<Z, Z0, K, U, L>;
    const T height = finite(zMinusD) ? ad::max(T(zMinusD), kBulkHeightMin) : T(kBulkHeightMin);
    const T z0 = finite(z0m) ? ad::clamp(T(z0m), T(kBulkZ0Min), height / 2.0) : T(kBulkZ0Min);
    const T u = finite(wind) ? ad::max(T(wind), kMinWind) : T(kMinWind);
    const T kbValue = finite(kb) ? T(kb) : T(kKbFallback);
    const T z0h = ad::max(z0 * ad::exp(-kbValue), kZ0hMin);
    const T momentum = ad::log(height / z0) - psim(zeta(height, inverseObukhovValue)) + psim(zeta(z0, inverseObukhovValue));
    const T heat = ad::log(height / z0h) - psih(zeta(height, inverseObukhovValue)) + psih(zeta(z0h, inverseObukhovValue));
    return ad::max(ad::max(momentum, kLogMin) * ad::max(heat, kLogMin) / (kKarman * kKarman * u), kResistanceMin);
}

// ==========================================================================
// §1.6 城市形态（A15）：Macdonald 1998 d、z0；Masson 街谷风
// ==========================================================================
// 迎风面积指数 λf = 密度·高·(宽 + 长)/2（风向未知：两组立面平均）；密度单位 m-2（建筑个数/地面面积）。无效 → −1（表示未知）。
template <class Dn, class W, class Ln, class Hh>
Scalar<Dn, W, Ln, Hh> frontalAreaIndex(const Dn& density, const W& width, const Ln& length, const Hh& height)
{
    using T = Scalar<Dn, W, Ln, Hh>;
    if (!allFinite(density, width, length, height) || !(val(T(density)) >= 0.0)) return T(-1.0);
    return T(density) * T(height) * (ad::max(T(width), 0.0) + ad::max(T(length), 0.0)) / 2.0;
}

// d = h·[1 + 4.43^(−λp)(λp − 1)]（从地面起算），λp ∈ [0, 0.99]，h ≥ 0.1。非有限 λp → 0。
template <class Hh, class P>
Scalar<Hh, P> macdonaldDisplacement(const Hh& height, const P& planAreaIndex)
{
    using T = Scalar<Hh, P>;
    const T h = finite(height) ? ad::max(T(height), kUrbanHeightMin) : T(kUrbanHeightMin);
    const T lp = finite(planAreaIndex) ? ad::clamp(T(planAreaIndex), 0.0, kLambdaPMax) : T(0.0);
    return h * (1.0 + ad::pow(kMacdonaldA, -lp) * (lp - 1.0));
}

// z0 = h·(1 − d/h)·exp{−[0.5·β·(C_D/κ²)·(1 − d/h)·λf]^(−½)}，β = 1.0、C_D = 1.2；λf < 0 或非有限 → 取 λf = λp。
// 结果夹到 [0.01, 5] m。
template <class Hh, class P, class F>
Scalar<Hh, P, F> macdonaldRoughness(const Hh& height, const P& planAreaIndex, const F& frontalArea)
{
    using T = Scalar<Hh, P, F>;
    const T h = finite(height) ? ad::max(T(height), kUrbanHeightMin) : T(kUrbanHeightMin);
    const T lp = finite(planAreaIndex) ? ad::clamp(T(planAreaIndex), 0.0, kLambdaPMax) : T(0.0);
    const T lf = finite(frontalArea) && val(T(frontalArea)) >= 0.0 ? T(frontalArea) : lp;
    const T ratio = 1.0 - macdonaldDisplacement(h, lp) / h;
    const T argument = 0.5 * kMacdonaldBeta * (kMacdonaldCd / (kKarman * kKarman)) * ratio * lf;
    if (!(val(argument) > 0.0)) return T(kUrbanZ0Min);
    const T z0 = h * ratio * ad::exp(-1.0 / ad::sqrt(argument));
    return ad::clamp(z0, kUrbanZ0Min, kUrbanZ0Max);
}

// 城市 d 与 z0（从地面起算，m）。
template <class T> struct UrbanRoughness {
    T displacement{};
    T z0m{};
};

// 2026-12-09 方法选项（决定 #3）：Grimmond & Oke (1999, JAM 38:1262) 经验比例 d = 0.7h、z0 = 0.1h；
// h ≥ 0.1 m（非有限 → 0.1），z0 夹到 [0.01, 5] m（同 macdonaldRoughness）。
template <class Hh>
UrbanRoughness<Scalar<Hh>> urbanRoughnessRuleOfThumb(const Hh& height)
{
    using T = Scalar<Hh>;
    const T h = finite(height) ? ad::max(T(height), kUrbanHeightMin) : T(kUrbanHeightMin);
    return {kRuleOfThumbDisplacement * h, ad::clamp(T(kRuleOfThumbRoughness * h), kUrbanZ0Min, kUrbanZ0Max)};
}

// 按 urbanRoughnessMethod 分派：macdonald → {macdonaldDisplacement(h, λp), macdonaldRoughness(h, λp, λf)}；
// ruleOfThumb → urbanRoughnessRuleOfThumb(h)（不用 λp、λf）。未知枚举值 → macdonald。
template <class Hh, class P, class F>
UrbanRoughness<Scalar<Hh, P, F>> urbanDisplacementRoughness(UrbanRoughnessMethod method, const Hh& height, const P& planAreaIndex,
                                                            const F& frontalArea)
{
    using T = Scalar<Hh, P, F>;
    if (method == UrbanRoughnessMethod::ruleOfThumb) {
        const auto r = urbanRoughnessRuleOfThumb(T(height));
        return {r.displacement, r.z0m};
    }
    return {macdonaldDisplacement(T(height), T(planAreaIndex)), macdonaldRoughness(T(height), T(planAreaIndex), T(frontalArea))};
}

// 屋顶风：参考风按对数廓线（含 ψm）换到屋顶高度 h：U_top = windAtHeight(U_ref, zref − d, h − d, z0, 1/L)。
template <class U, class Zr, class Hh, class D, class Z0, class L>
Scalar<U, Zr, Hh, D, Z0, L> roofWind(const U& referenceWind, const Zr& referenceHeight, const Hh& height, const D& displacement,
                                     const Z0& z0m, const L& inverseObukhovValue)
{
    using T = Scalar<U, Zr, Hh, D, Z0, L>;
    return windAtHeight(T(referenceWind), T(referenceHeight) - T(displacement), T(height) - T(displacement), T(z0m),
                        inverseObukhovValue);
}

// Masson (2000) 街谷风 U_can = (2/π)·exp(−h/(4W))·U_top，U_top 用 Macdonald d、z0（roofWind）。W ≥ 0.1。
template <class U, class Zr, class Hh, class W, class D, class Z0, class L>
Scalar<U, Zr, Hh, W, D, Z0, L> massonCanyonWind(const U& referenceWind, const Zr& referenceHeight, const Hh& height,
                                                const W& streetWidth, const D& displacement, const Z0& z0m,
                                                const L& inverseObukhovValue)
{
    using T = Scalar<U, Zr, Hh, W, D, Z0, L>;
    const T top = roofWind(T(referenceWind), T(referenceHeight), T(height), T(displacement), T(z0m), inverseObukhovValue);
    const T w = finite(streetWidth) ? ad::max(T(streetWidth), kStreetWidthMin) : T(kStreetWidthMin);
    const T h = finite(height) ? ad::max(T(height), 0.0) : T(0.0);
    return kMassonFactor * ad::exp(-kMassonDecay * h / w) * top;
}

// ==========================================================================
// §1.7 DOE-2 外表面对流（A14）
// ==========================================================================
// TARP 自然对流 h_n（Walton 1983 / EnergyPlus CalcASHRAETARPNatural）。ΔT = T_surf − T_air（K）；
// cosTilt = cos Σ，Σ 为表面外法线与竖直向上的夹角（屋面朝上 1，立面 0，朝下 −1）。ΔT = 0 或非有限 → 0。
template <class Dt, class C>
Scalar<Dt, C> tarpNaturalConvection(const Dt& deltaT, const C& cosTilt)
{
    using T = Scalar<Dt, C>;
    if (!allFinite(deltaT, cosTilt) || val(T(deltaT)) == 0.0) return T(0.0);
    const T dt(deltaT), c(ad::clamp(T(cosTilt), -1.0, 1.0));
    const T a = ad::cbrt(ad::abs(dt));
    const double dv = val(dt), cv = val(c);
    if ((dv > 0.0 && cv > 0.0) || (dv < 0.0 && cv < 0.0)) return kTarpUnstableA * a / (kTarpUnstableB - ad::abs(c));
    if ((dv > 0.0 && cv < 0.0) || (dv < 0.0 && cv > 0.0)) return kTarpStableA * a / (kTarpStableB + ad::abs(c));
    return kTarpVertical * a;
}

// DOE-2 强迫项 a·V^b（V ≥ 0.05；exposure = 迎风/背风；非有限 V → 0.05）。
template <class V>
Scalar<V> doe2ForcedTerm(const V& wind, int exposure)
{
    using T = Scalar<V>;
    const T v = finite(wind) ? ad::max(T(wind), kMinWind) : T(kMinWind);
    if (exposure == kExposureLeeward) return kDoe2LeewardA * ad::pow(v, kDoe2LeewardB);
    return kDoe2WindwardA * ad::pow(v, kDoe2WindwardB);
}

// DOE-2 外表面对流换热系数 h_c = h_n + R_f·(√(h_n² + (aV^b)²) − h_n)（纯对流，W m-2 K-1）。
// exposure：kExposureWindward（水平屋面按迎风）/ kExposureLeeward / kExposureAverage（风向未知，两者 h_c 取平均）。
// V 为面心高度局地风；R_f 缺省 MediumRough 1.52（R_f 非有限或 ≤ 0 → 1.52）。
template <class Dt, class C, class V>
Scalar<Dt, C, V> doe2Convection(const Dt& deltaT, const C& cosTilt, const V& wind, double roughnessMultiplier = kRoughnessMediumRough,
                                int exposure = kExposureAverage)
{
    using T = Scalar<Dt, C, V>;
    const double rf = std::isfinite(roughnessMultiplier) && roughnessMultiplier > 0.0 ? roughnessMultiplier : kRoughnessMediumRough;
    const T hn = tarpNaturalConvection(deltaT, cosTilt);
    const auto one = [&](int side) {
        const T forced = doe2ForcedTerm(T(wind), side);
        return T(hn + rf * (ad::sqrt(hn * hn + forced * forced) - hn));
    };
    if (exposure == kExposureWindward) return one(kExposureWindward);
    if (exposure == kExposureLeeward) return one(kExposureLeeward);
    return 0.5 * (one(kExposureWindward) + one(kExposureLeeward));
}

// ==========================================================================
// §1.8 枝干：Churchill–Bernstein 圆柱
// ==========================================================================
// Nu = 0.3 + 0.62 Re^½ Pr^⅓/[1 + (0.4/Pr)^⅔]^¼ · [1 + (Re/282000)^⅝]^⅘；Re < 0 或非有限 → 0.3。
template <class Re>
Scalar<Re> cylinderNusselt(const Re& reynolds, double prandtl = kPrandtlAir)
{
    using T = Scalar<Re>;
    if (!finite(reynolds) || !(val(T(reynolds)) >= 0.0)) return T(kCbA);
    const double pr = std::isfinite(prandtl) && prandtl > 0.0 ? prandtl : kPrandtlAir;
    const T re(reynolds);
    return kCbA + kCbB * ad::sqrt(re) * std::cbrt(pr) / std::pow(1.0 + std::pow(kCbC / pr, 2.0 / 3.0), 0.25) *
                      ad::pow(1.0 + ad::pow(re / kCbRe, 0.625), 0.8);
}

// 圆柱对流换热 h = Nu·k_air/D，Re = V·D/ν；V ≥ 0.05，D ≤ 0 或非有限 → 0.1 m（D ≥ 1e-4）；ν 无效 → 15 °C 值。
template <class V, class Dd, class Nu>
Scalar<V, Dd, Nu> cylinderConvection(const V& wind, const Dd& diameter, const Nu& viscosity,
                                     double conductivity = kAirConductivity, double prandtl = kPrandtlAir)
{
    using T = Scalar<V, Dd, Nu>;
    const T v = finite(wind) ? ad::max(T(wind), kMinWind) : T(kMinWind);
    const T d = finite(diameter) && val(T(diameter)) > 0.0 ? ad::max(T(diameter), kCylinderDiameterMin) : T(kCylinderDiameterDefault);
    const T nu = finite(viscosity) && val(T(viscosity)) > 0.0 ? T(viscosity) : T(airKinematicViscosity(-1.0, -1.0));
    return cylinderNusselt(v * d / nu, prandtl) * conductivity / d;
}

// ==========================================================================
// §1.9 叶片边界层与 §1.10 冠层阻抗网络（A1）
// ==========================================================================
// 单片叶（按单面叶面积、双面合计）rb = 70·√(w/u)，u ≥ 0.01，w/u ≥ 1e-8；不要再乘 2。非有限 → 按下限值。
template <class W, class U>
Scalar<W, U> leafBoundaryResistance(const W& leafWidth, const U& leafWind)
{
    using T = Scalar<W, U>;
    const T u = finite(leafWind) ? ad::max(T(leafWind), kLeafWindMin) : T(kLeafWindMin);
    const T w = finite(leafWidth) ? T(leafWidth) : T(0.0);
    return kLeafBoundaryCoefficient * ad::sqrt(ad::max(w / u, kLeafRatioMin));
}

// 冠层（地面面积制）叶片边界层 70/LAI·√(w/u)，LAI ≥ 1e-6。
template <class W, class U, class A>
Scalar<W, U, A> canopyLeafBoundaryResistance(const W& leafWidth, const U& leafWind, const A& lai)
{
    using T = Scalar<W, U, A>;
    const T area = finite(lai) ? ad::max(T(lai), kLaiMin) : T(kLaiMin);
    return leafBoundaryResistance(T(leafWidth), T(leafWind)) / area;
}

// 土壤路径（地面面积制）r_soil = above + rws + rbs，下限 1e-3（above = rai + rar + rac）。
template <class A, class Rw, class Rb>
Scalar<A, Rw, Rb> soilPathResistance(const A& above, const Rw& soilProfile, const Rb& soilBoundary)
{
    using T = Scalar<A, Rw, Rb>;
    return ad::max(T(above) + T(soilProfile) + T(soilBoundary), kResistanceMin);
}

// 叶片路径（地面面积制，st 冠层通量用）r_leaf = above + 70/LAI·√(w/u)，下限 1e-3。
template <class A, class L, class W, class U>
Scalar<A, L, W, U> leafPathResistanceGround(const A& above, const L& lai, const W& leafWidth, const U& leafWind)
{
    using T = Scalar<A, L, W, U>;
    return ad::max(T(above) + canopyLeafBoundaryResistance(T(leafWidth), T(leafWind), T(lai)), kResistanceMin);
}

// 叶片路径（单片叶面积制，fe 面元叶 / ve 每面）r = LAI·above + 70·√(w/u)，下限 1e-3（地面面积制 × LAI；
// 每面换算按现有面数约定，不重复计）。
template <class A, class L, class W, class U>
Scalar<A, L, W, U> leafPathResistancePerLeaf(const A& above, const L& lai, const W& leafWidth, const U& leafWind)
{
    using T = Scalar<A, L, W, U>;
    const T area = finite(lai) ? ad::max(T(lai), 0.0) : T(0.0);
    return ad::max(area * T(above) + leafBoundaryResistance(T(leafWidth), T(leafWind)), kResistanceMin);
}

// --------------------------------------------------------------------------
// 2026-12-09 方法选项（决定 #6）：canopyResistanceNetwork = scope（隐藏选项）。
// SCOPE（van der Tol et al. 2009, Biogeosciences 6:3109；resistances.m / ebal.m，Wallace & Verhoef 2000）：冠层公共路径
// above = rai + rar + rac 由 LAI 个叶单元与 1 个土壤单元共享，按 (LAI + 1) 放大。参数与 ground 网络相同（above、rws、rbs、
// 叶宽 w、叶面风 u），LAI 非有限或 < 0 → 0。下限 1e-3。
// 土壤（地面面积制）r = (LAI + 1)·(above + rws + rbs)：c9dd762 shared/physics/energyphysics.h:407
//   (area + 1)·(raa + rws + 10) 与 voxeleb/shader/aeresist.comp:653 (laimax + 1)·(rai + rar + rac + rwcs + rbs) 同式
//   （= SCOPE ebal.m ras = (LAI+1)(raa + raws)，raws = rws + rbs；rbs 在括号内，rac 也在公共路径内）。
//   对应 ground 网络 soilPathResistance(above, rws, rbs) = above + rws + rbs。
template <class A, class L, class Rw, class Rb>
Scalar<A, L, Rw, Rb> scopeSoilResistance(const A& above, const L& lai, const Rw& soilProfile, const Rb& soilBoundary)
{
    using T = Scalar<A, L, Rw, Rb>;
    const T area = finite(lai) ? ad::max(T(lai), 0.0) : T(0.0);
    return ad::max((area + 1.0) * (T(above) + T(soilProfile) + T(soilBoundary)), kResistanceMin);
}

// 叶片（单片叶面积制，fe 面元叶 / ve 每面）r = (LAI + 1)·above + 70·√(w/u)：c9dd762 energyphysics.h:405 原式
//   （(LAI + 1) 只放大公共路径，叶边界层不放大）。对应 ground 网络 leafPathResistancePerLeaf = LAI·above + 70·√(w/u)，
//   两者只差公共路径系数 LAI → LAI + 1。（c9dd762 aeresist.comp:698 为 SCOPE 严格式 (LAI + 1)·(above + 70/LAI·√(w/u))，
//   多出 70/LAI·√(w/u) 一项；按决定 #6 取 energyphysics.h 写法，见 options-lib-report.md。）
template <class A, class L, class W, class U>
Scalar<A, L, W, U> scopeLeafResistance(const A& above, const L& lai, const W& leafWidth, const U& leafWind)
{
    using T = Scalar<A, L, W, U>;
    const T area = finite(lai) ? ad::max(T(lai), 0.0) : T(0.0);
    return ad::max((area + 1.0) * T(above) + leafBoundaryResistance(T(leafWidth), T(leafWind)), kResistanceMin);
}

// 叶片（地面面积制，st 冠层通量用）r = [(LAI + 1)·above + 70·√(w/u)]/LAI，LAI ≥ 1e-6；即 scopeLeafResistance/LAI，
//   与 ground 网络 leafPathResistanceGround = leafPathResistancePerLeaf/LAI 对应。
template <class A, class L, class W, class U>
Scalar<A, L, W, U> scopeLeafResistanceGround(const A& above, const L& lai, const W& leafWidth, const U& leafWind)
{
    using T = Scalar<A, L, W, U>;
    const T area = finite(lai) ? ad::max(T(lai), kLaiMin) : T(kLaiMin);
    return ad::max(((area + 1.0) * T(above) + leafBoundaryResistance(T(leafWidth), T(leafWind))) / area, kResistanceMin);
}

// 按 canopyResistanceNetwork 分派（未知枚举值 → ground）。
template <class A, class L, class Rw, class Rb>
Scalar<A, L, Rw, Rb> canopySoilResistance(CanopyResistanceNetwork network, const A& above, const L& lai, const Rw& soilProfile,
                                          const Rb& soilBoundary)
{
    using T = Scalar<A, L, Rw, Rb>;
    if (network == CanopyResistanceNetwork::scope) return scopeSoilResistance(T(above), T(lai), T(soilProfile), T(soilBoundary));
    return soilPathResistance(T(above), T(soilProfile), T(soilBoundary));
}
// 按选定的阻抗网络计算单位叶面积的冠层叶片阻抗。
template <class A, class L, class W, class U>
Scalar<A, L, W, U> canopyLeafResistancePerLeaf(CanopyResistanceNetwork network, const A& above, const L& lai, const W& leafWidth,
                                               const U& leafWind)
{
    using T = Scalar<A, L, W, U>;
    if (network == CanopyResistanceNetwork::scope) return scopeLeafResistance(T(above), T(lai), T(leafWidth), T(leafWind));
    return leafPathResistancePerLeaf(T(above), T(lai), T(leafWidth), T(leafWind));
}
// 按网络选择计算折算至单位地表面积的叶片阻抗。
template <class A, class L, class W, class U>
Scalar<A, L, W, U> canopyLeafResistanceGround(CanopyResistanceNetwork network, const A& above, const L& lai, const W& leafWidth,
                                              const U& leafWind)
{
    using T = Scalar<A, L, W, U>;
    if (network == CanopyResistanceNetwork::scope) return scopeLeafResistanceGround(T(above), T(lai), T(leafWidth), T(leafWind));
    return leafPathResistanceGround(T(above), T(lai), T(leafWidth), T(leafWind));
}

// ==========================================================================
// §1.11 晴空长波（A6/A7）
// ==========================================================================
// Prata (1996) 晴空发射率 ε = 1 − (1 + ξ)·exp(−√(1.2 + 3ξ))，ξ = 46.5·e/T（e hPa，T K）。e < 0 → 0；T ≤ 0 → NaN 不会出现（回退 0.7）。
template <class E, class Ta>
Scalar<E, Ta> prataEmissivity(const E& vapourPressure, const Ta& airTemperature)
{
    using T = Scalar<E, Ta>;
    if (!allFinite(vapourPressure, airTemperature) || !(val(T(airTemperature)) > 0.0)) return T(0.7);
    const T xi = kPrataXi * ad::max(T(vapourPressure), 0.0) / T(airTemperature);
    return 1.0 - (1.0 + xi) * ad::exp(-ad::sqrt(kPrataA + kPrataB * xi));
}

// Prata 晴空 L↓ = ε σ T⁴。
template <class E, class Ta>
Scalar<E, Ta> prataLongwave(const E& vapourPressure, const Ta& airTemperature)
{
    using T = Scalar<E, Ta>;
    const T t = finite(airTemperature) ? T(airTemperature) : T(0.0);
    return prataEmissivity(vapourPressure, airTemperature) * kSigma * (t * t * t * t);
}

// Swinbank (1963) L↓ = 5.31e-13·T⁶（只有气温时）。
template <class Ta>
Scalar<Ta> swinbankLongwave(const Ta& airTemperature)
{
    using T = Scalar<Ta>;
    const T t = finite(airTemperature) ? ad::max(T(airTemperature), 0.0) : T(0.0);
    const T t2 = t * t;
    return kSwinbank * (t2 * t2 * t2);
}

// 晴空 L↓ 回退：e ≥ 0 且有限时 Prata，否则（e < 0 表示缺测）Swinbank。
template <class E, class Ta>
Scalar<E, Ta> clearSkyLongwave(const E& vapourPressure, const Ta& airTemperature)
{
    using T = Scalar<E, Ta>;
    if (finite(vapourPressure) && val(T(vapourPressure)) >= 0.0) return prataLongwave(vapourPressure, airTemperature);
    return T(swinbankLongwave(airTemperature));
}

// 2026-12-09 方法选项（决定 #4）：Brutsaert (1975, WRR 11:742) 晴空发射率 ε = 1.24·(max(e, 0.01)/T)^(1/7)
// （e hPa，T K；c9dd762 pixeleb/forcing/forcing_metadata.cpp:761 原式）。e 或 T 非有限、T ≤ 0 → 0.7（同 prataEmissivity）。
template <class E, class Ta>
Scalar<E, Ta> skyEmissivityBrutsaert1975(const E& vapourPressure, const Ta& airTemperature)
{
    using T = Scalar<E, Ta>;
    if (!allFinite(vapourPressure, airTemperature) || !(val(T(airTemperature)) > 0.0)) return T(0.7);
    return kBrutsaertSkyA * ad::pow(ad::max(T(vapourPressure), kBrutsaertVapourMin) / T(airTemperature), 1.0 / 7.0);
}

// Brutsaert 晴空 L↓ = ε σ T⁴（T 非有限 → 0）。
template <class E, class Ta>
Scalar<E, Ta> brutsaertLongwave(const E& vapourPressure, const Ta& airTemperature)
{
    using T = Scalar<E, Ta>;
    const T t = finite(airTemperature) ? T(airTemperature) : T(0.0);
    return skyEmissivityBrutsaert1975(vapourPressure, airTemperature) * kSigma * (t * t * t * t);
}

// 按 longwaveFallback 分派的晴空 L↓（W m-2）。有效湿度 = e 有限且 ≥ 0（e < 0 表示缺测）。
//   prata / brutsaert：有湿度 → 该式；无湿度 → Swinbank，fellBack。
//   swinbank：Swinbank，不置 fellBack。
//   none 或未知枚举值：按 prata 计算并置 fellBack（fe/ve 的 none 视为 prata 并警告；st 的 none = 缺 L↓ 报错，由调用方在调用前处理）。
template <class E, class Ta>
WithFallback<Scalar<E, Ta>> clearSkyLongwave(LongwaveFallback method, const E& vapourPressure, const Ta& airTemperature)
{
    using T = Scalar<E, Ta>;
    const bool humid = finite(vapourPressure) && val(T(vapourPressure)) >= 0.0;
    if (method == LongwaveFallback::swinbank) return {T(swinbankLongwave(airTemperature)), false};
    if (!humid) return {T(swinbankLongwave(airTemperature)), true};
    if (method == LongwaveFallback::brutsaert) return {T(brutsaertLongwave(vapourPressure, airTemperature)), false};
    return {T(prataLongwave(vapourPressure, airTemperature)), method != LongwaveFallback::prata};
}

// 等效天空温度 T_sky = (L↓/σ)^¼；L↓ ≤ 0 或非有限 → 0。
template <class Lw>
Scalar<Lw> skyTemperature(const Lw& longwave)
{
    using T = Scalar<Lw>;
    if (!finite(longwave) || !(val(T(longwave)) > 0.0)) return T(0.0);
    return ad::pow(T(longwave) / kSigma, 0.25);
}

// RT 模式：用户给 T_sky 时 L↓ = σ T_sky⁴。
template <class Ts>
Scalar<Ts> skyLongwave(const Ts& skyTemperatureValue)
{
    using T = Scalar<Ts>;
    const T t = finite(skyTemperatureValue) ? ad::max(T(skyTemperatureValue), 0.0) : T(0.0);
    return kSigma * (t * t * t * t);
}

// 2026-12-09 方法选项（决定 #5）：天空方向辐亮度 L(θ)（W m-2 sr-1），只用于方向成像的反射天空项；能量平衡用的 L↓ 不变。
//   longwave = 半球 L↓（W m-2）；cosTheta = 天顶角余弦；airTemperature = 屏蔽高度气温 K（可选，≤ 0 或非有限表示未知）。
// isotropic：L = L↓/π。
// angular：Unsworth & Monteith (1975, QJRMS 101:13) ε(θ) = a + b·ln(u·secθ) = ε_z + b·ln secθ（ε_z 为天顶发射率），
//   L(θ) = ε(θ)σT_a⁴/π。secθ 截断到 S = kSkySecantMax（cosθ ≤ 1/S，含地平线以下，按 secθ = S，有界）。
//   截断后半球积分解析：∫₀¹ 2μ·ln min(1/μ, S) dμ = (1 − 1/S²)/2，所以半球发射率 ε_h = ε_z + b(1 − 1/S²)/2，且
//     L(θ) = (L↓/π)·[1 + (b/ε_h)·(ln min(secθ, S) − (1 − 1/S²)/2)]
//   对任意 ε_h 都精确满足 ∫ L(θ) cosθ dΩ = L↓（与能量平衡一致）。ε_h = L↓/(σT_a⁴)（给出 T_a 时；此时 L(θ) 即
//   U&M 原式），否则取参考值 a + b/2 = 0.745（u = 1 cm）；ε_h 夹到 [kSkyEmissivityMin, 1] 保证 L > 0。
// L↓ ≤ 0 或非有限 → 0；cosθ 非有限 → 各向同性值；未知枚举值 → isotropic。
template <class Lw, class C, class Ta = double>
Scalar<Lw, C, Ta> skyAngularRadiance(const Lw& longwave, const C& cosTheta, SkyAngularModel model, const Ta& airTemperature = -1.0)
{
    using T = Scalar<Lw, C, Ta>;
    if (!finite(longwave) || !(val(T(longwave)) > 0.0)) return T(0.0);
    const T lw(longwave);
    const T isotropic = lw / kPi;
    if (model != SkyAngularModel::angular || !finite(cosTheta)) return isotropic;
    const double muMin = 1.0 / kSkySecantMax;
    const T mu = ad::clamp(T(cosTheta), muMin, 1.0);
    T emissivity = T(kUnsworthA + 0.5 * kUnsworthB);
    if (finite(airTemperature) && val(T(airTemperature)) > 0.0) {
        const T t(airTemperature);
        emissivity = lw / (kSigma * t * t * t * t);
    }
    emissivity = ad::clamp(emissivity, kSkyEmissivityMin, 1.0);
    const double mean = 0.5 * (1.0 - muMin * muMin);
    return isotropic * (1.0 + kUnsworthB / emissivity * (-ad::log(mu) - mean));
}

// ==========================================================================
// §1.13 Ball–Berry（A9/A10）与 §1.15 凝露
// ==========================================================================
// Tetens 饱和水汽压（hPa），输入 K。
template <class Ta>
Scalar<Ta> saturationVapourPressure(const Ta& kelvin)
{
    using T = Scalar<Ta>;
    const T c = T(kelvin) - kKelvin;
    return kTetensA * ad::pow(10.0, kTetensB * c / (kTetensC + c));
}

// 叶面水汽压 e_s = (gb·ea + gs·ei)/(gb + gs)，ei = es(Tl)；gb、gs 为同一单位的水汽导度。
template <class Gb, class Gs, class Ea, class Ei>
Scalar<Gb, Gs, Ea, Ei> leafSurfaceVapourPressure(const Gb& gb, const Gs& gs, const Ea& ea, const Ei& ei)
{
    using T = Scalar<Gb, Gs, Ea, Ei>;
    const T b = ad::max(T(gb), kConductanceMin), s = ad::max(T(gs), 0.0);
    return (b * ad::max(T(ea), 0.0) + s * T(ei)) / (b + s);
}

// 叶面 CO2 Cs = Ca − 1.37·A/gb（ppm；A µmol m-2 s-1，gb mol m-2 s-1 水汽）；下限 1e-3 ppm。
template <class Ca, class A, class Gb>
Scalar<Ca, A, Gb> leafSurfaceCO2(const Ca& ca, const A& assimilation, const Gb& gb)
{
    using T = Scalar<Ca, A, Gb>;
    return ad::max(T(ca) - kBoundaryCo2Ratio * T(assimilation) / ad::max(T(gb), kConductanceMin), kCsMin);
}

// Ball–Berry 直接式 gs = g0 + m·A·RH_s/Cs（A ≤ 0 → g0）。
template <class A, class Cs, class H, class G0, class M>
Scalar<A, Cs, H, G0, M> ballBerryConductance(const A& assimilation, const Cs& cs, const H& rhs, const G0& g0, const M& slope)
{
    using T = Scalar<A, Cs, H, G0, M>;
    const T base = ad::max(T(g0), 0.0);
    if (!(val(T(assimilation)) > 0.0)) return base;
    return base + T(slope) * T(assimilation) * ad::clamp(T(rhs), 0.0, 1.0) / ad::max(T(cs), kCsMin);
}

// 与叶面湿度自洽的 Ball–Berry gs（mol m-2 s-1）：gs = g0 + k·RH_s(gs)，k = m·A/Cs，
// RH_s = (gb·ea + gs·ei)/((gb + gs)·ei) → gs² + (gb − g0 − k)gs − gb(g0 + k·ea/ei) = 0 取正根（数值稳定式）。
// ea ≥ ei（叶面饱和/凝露）时 RH_s = 1，gs = g0 + k。A ≤ 0 → g0。
template <class A, class Cs, class Gb, class Ea, class Ei, class G0, class M>
Scalar<A, Cs, Gb, Ea, Ei, G0, M> ballBerryStomatalConductance(const A& assimilation, const Cs& cs, const Gb& gb, const Ea& ea,
                                                              const Ei& ei, const G0& g0, const M& slope)
{
    using T = Scalar<A, Cs, Gb, Ea, Ei, G0, M>;
    const T base = ad::max(T(g0), 0.0);
    if (!(val(T(assimilation)) > 0.0) || !finite(assimilation)) return base;
    const T k = T(slope) * T(assimilation) / ad::max(T(cs), kCsMin);
    const T b0 = ad::max(T(gb), kConductanceMin);
    const T eiv = ad::max(T(ei), kVapourMin);
    const T eav = ad::max(T(ea), 0.0);
    if (!(val(eav) < val(eiv))) return base + k;
    const T b = b0 - base - k;
    const T c = -b0 * (base + k * eav / eiv);
    const T root = ad::sqrt(ad::max(b * b - 4.0 * c, 0.0));
    const T gs = val(b) > 0.0 ? -2.0 * c / (b + root) : (-b + root) / 2.0;
    return ad::max(gs, base);
}

// 给定 A 的目标 Ci = max(Ci_min, Cs − 1.6·A/gs)，Cs = Ca − 1.37A/gb，gs 为自洽 Ball–Berry 导度。
// A ≤ 0：g0 > 0 时 Cs − 1.6A/g0（≥ Cs），g0 = 0 时 Cs。
template <class A, class Ca, class Gb, class Ea, class Ei, class G0, class M, class Cm>
Scalar<A, Ca, Gb, Ea, Ei, G0, M, Cm> ballBerryCiTarget(const A& assimilation, const Ca& ca, const Gb& gb, const Ea& ea, const Ei& ei,
                                                       const G0& g0, const M& slope, const Cm& ciMin)
{
    using T = Scalar<A, Ca, Gb, Ea, Ei, G0, M, Cm>;
    const T a(assimilation);
    const T cs = leafSurfaceCO2(T(ca), a, T(gb));
    if (!(val(a) > 0.0)) {
        const T base = ad::max(T(g0), 0.0);
        return ad::max(T(ciMin), val(base) > 0.0 ? T(cs - kStomatalCo2Ratio * a / base) : cs);
    }
    const T gs = ballBerryStomatalConductance(a, cs, T(gb), T(ea), T(ei), T(g0), T(slope));
    return ad::max(T(ciMin), cs - kStomatalCo2Ratio * a / ad::max(gs, kConductanceMin));
}

// 二分一步（三处共用的同一步骤；GLSL ue_bbBisectUpdate 逐式对应）：收敛返回 true，否则收窄括号。
inline bool ballBerryBisectUpdate(double ci, double target, double& lower, double& upper,
                                  double tolerance = kBallBerryTolerance)
{
    if (std::abs(ci - target) <= tolerance || upper - lower <= tolerance) return true;
    if (ci > target) upper = ci;
    else lower = ci;
    return false;
}

template <class T>
struct BallBerryParams {
    T ca{400.0};             // 环境（或 ve 局地）CO2，ppm
    T gb{1.0};               // 叶片边界层水汽导度，mol m-2 s-1
    T ea{10.0};              // 空气水汽压，hPa
    T ei{20.0};              // 叶内饱和水汽压 es(Tl)，hPa
    T g0{0.01};              // Ball–Berry 截距，mol m-2 s-1
    T slope{9.0};            // Ball–Berry 斜率 m
    double ciMinFraction{0.3};  // Ci 下限 = 分数·Ca（C3 0.3，C4 0.1；common.param.collatz.min_ci_*）
    int maxIterations{kBallBerryMaxIterations};
    double tolerance{kBallBerryTolerance};
};

template <class T>
struct BallBerryResult {
    T ci{}, cs{}, gs{}, a{}, es{}, rhs{};  // ppm, ppm, mol m-2 s-1, µmol m-2 s-1, hPa, —
    int iterations = 0;
    bool converged = false;
    bool closed = false;                   // A(Ca) ≤ 0：不光合，gs = g0
};

// Ball–Berry 自洽求解（st、fe、ve 共用）：对 Ci 二分（最多 40 次，容差 1e-6 ppm；2026-12-08 主代理决定，原 24 次 / 0.01 ppm），
// assimilation 为调用方提供的光合回调 A(Ci)（Ci ppm → A µmol m-2 s-1，可为 Collatz / Farquhar；须接受标量 T）。
// 步骤：A(Ca) ≤ 0 → 闭合（Ci = Ca，gs = g0）；否则在 [Ci_min, Ca] 上二分 F(Ci) = Ci − target(A(Ci))；
//       最后 gs ≥ 1.6A/(Cs − Ci_min)（fe 现行下限，保证 Ci ≥ Ci_min）。
// 自动微分（T = Dual）：二分只用值；收敛点按隐函数定理传导数 dCi = −(∂F/∂x)/(∂F/∂Ci)（∂F/∂Ci 用中心差分），
//       值与 double 版完全相同。
template <class T, class Assim>
BallBerryResult<T> ballBerrySolve(const Assim& assimilation, const BallBerryParams<T>& p)
{
    BallBerryResult<T> r;
    const T ca = finite(p.ca) ? ad::max(p.ca, kCsMin) : T(kCsMin);
    const T ciMin = p.ciMinFraction * ca;
    const auto aOf = [&](const T& ci) -> T {
        const T a = assimilation(ci);
        return finite(a) ? a : T(0.0);
    };
    const auto targetOf = [&](const T& a) -> T { return ballBerryCiTarget(a, ca, p.gb, p.ea, p.ei, p.g0, p.slope, ciMin); };
    const auto finish = [&](const T& ci, const T& a) {
        r.ci = ci;
        r.a = a;
        r.cs = leafSurfaceCO2(ca, a, p.gb);
        T gs = ballBerryStomatalConductance(a, r.cs, p.gb, p.ea, p.ei, p.g0, p.slope);
        if (val(a) > 0.0) gs = ad::max(gs, kStomatalCo2Ratio * a / ad::max(r.cs - ciMin, kCsMin));
        r.gs = ad::max(gs, 0.0);
        r.es = leafSurfaceVapourPressure(p.gb, r.gs, p.ea, p.ei);
        r.rhs = ad::clamp(r.es / ad::max(p.ei, kVapourMin), 0.0, 1.0);
    };
    const T aCa = aOf(ca);
    if (!(val(aCa) > 0.0)) {
        r.closed = true;
        r.converged = true;
        finish(ca, aCa);
        return r;
    }
    double lower = val(ciMin), upper = val(ca), ci = upper;
    const int maxIterations = std::max(p.maxIterations, 1);
    for (r.iterations = 0; r.iterations < maxIterations;) {
        ci = 0.5 * (lower + upper);
        const double target = val(targetOf(aOf(T(ci))));
        ++r.iterations;
        if (ballBerryBisectUpdate(ci, target, lower, upper, p.tolerance)) {
            r.converged = true;
            break;
        }
    }
    T ciT(ci);
    if constexpr (!std::is_same_v<T, double>) {
        const T residual = ciT - targetOf(aOf(ciT));
        const double step = std::max(1.0e-6 * std::abs(ci), 1.0e-6);
        const double plus = (ci + step) - val(targetOf(aOf(T(ci + step))));
        const double minus = (ci - step) - val(targetOf(aOf(T(ci - step))));
        const double slopeF = (plus - minus) / (2.0 * step);
        if (std::isfinite(slopeF) && std::abs(slopeF) > 1.0e-12) ciT = ciT - (residual - T(val(residual))) / slopeF;
    }
    finish(ciT, aOf(ciT));
    return r;
}

// 摩尔导度 ↔ 速度导度：g[m s-1] = g[mol m-2 s-1]·M_air/ρ（引擎统一的 ρ_air/M_air 换算）。
template <class G, class R>
Scalar<G, R> molarToVelocity(const G& molar, const R& density)
{
    using T = Scalar<G, R>;
    return T(molar) * kMolarMassAir / ad::max(T(density), 1.0e-6);
}
// 根据空气密度把速度导度转换为摩尔导度，密度设正下限。
template <class G, class R>
Scalar<G, R> velocityToMolar(const G& velocity, const R& density)
{
    using T = Scalar<G, R>;
    return T(velocity) * ad::max(T(density), 1.0e-6) / kMolarMassAir;
}

// §1.15 凝露：水汽通量的阻抗。表面饱和水汽压 es_surf ≤ 空气水汽压 ea（凝露，LE < 0）时绕过气孔/土壤表面阻抗，
// 只用空气动力/边界层阻抗 ra；否则 ra + rs。下限 1e-3。
template <class Ra, class Rs, class Ea, class Es>
Scalar<Ra, Rs, Ea, Es> vapourResistance(const Ra& ra, const Rs& rs, const Ea& ea, const Es& esSurface)
{
    using T = Scalar<Ra, Rs, Ea, Es>;
    if (val(T(ea)) >= val(T(esSurface))) return ad::max(T(ra), kResistanceMin);
    return ad::max(T(ra) + ad::max(T(rs), 0.0), kResistanceMin);
}

// ==========================================================================
// §1.14 土壤表面阻抗（A11）
// ==========================================================================
// Sellers (1992)：rss = exp(8.206 − 4.255·θ/θs)，θ/θs 夹到 [0, 1]；θs ≤ 0 → 1e-6；θ 非有限 → 0（最干）。
template <class Th, class Ts>
Scalar<Th, Ts> sellersSoilResistance(const Th& moisture, const Ts& saturatedMoisture)
{
    using T = Scalar<Th, Ts>;
    const T saturation = finite(saturatedMoisture) ? ad::max(T(saturatedMoisture), kSaturationMin) : T(kSaturationMin);
    const T theta = finite(moisture) ? T(moisture) : T(0.0);
    return ad::exp(kSellersA - kSellersB * ad::clamp(theta / saturation, 0.0, 1.0));
}

// ==========================================================================
// §1.16 土壤热物性（A16）：Johansen
// ==========================================================================
template <class T>
struct SoilThermal {
    T conductivity{};       // W m-1 K-1
    T volumetricCapacity{}; // J m-3 K-1
};

// Johansen（粗质土，st energy.cpp johansenSoilThermal 参数原样，水热容 4.186e6）：
// n = clamp(θs, 0.2, 0.7)，θ ∈ [0, n]，ρb = (1 − n)·2700，λ_dry = (0.135ρb + 64.7)/(2700 − 0.947ρb)，
// λ_sat = 3^(1−n)·0.57^n，Ke = clamp(0.7·log10(θ/n) + 1, 0, 1)（θ/n ≤ 0.05 → 0），λ = λ_dry + Ke(λ_sat − λ_dry)，
// C = (1 − n)·2e6 + θ·4.186e6。θ 非有限 → 0；θs 非有限 → 0.45。
template <class Ts, class Th>
SoilThermal<Scalar<Ts, Th>> johansenSoilThermal(const Ts& saturatedMoisture, const Th& moisture)
{
    using T = Scalar<Ts, Th>;
    const double porosity = std::clamp(finite(saturatedMoisture) ? val(T(saturatedMoisture)) : 0.45, kJohansenPorosityMin,
                                       kJohansenPorosityMax);
    const T theta = finite(moisture) ? ad::clamp(T(moisture), 0.0, porosity) : T(0.0);
    const double bulk = (1.0 - porosity) * kSoilSolidDensity;
    const double dry = (kJohansenDryA * bulk + kJohansenDryB) / (kSoilSolidDensity - kJohansenDryC * bulk);
    const double saturated = std::pow(kSoilSolidConductivity, 1.0 - porosity) * std::pow(kWaterConductivity, porosity);
    const T saturation = theta / porosity;
    const T kersten = val(saturation) > kKerstenThreshold ? ad::clamp(kKerstenSlope * ad::log10(saturation) + 1.0, 0.0, 1.0)
                                                          : T(0.0);
    SoilThermal<T> out;
    out.conductivity = dry + kersten * (saturated - dry);
    out.volumetricCapacity = (1.0 - porosity) * kSoilSolidCapacity + theta * kWaterCapacity;
    return out;
}

// ==========================================================================
// §1.17 深层土柱网格（A17）
// ==========================================================================
// 层厚（m）：顶层 1 cm，逐层 ×1.3，直到总深 3 m；最后剩余厚度小于最后一层时并入最后一层，否则单独成层
// （st heat_conduction.cpp columnLayers 同一做法）。下边界零通量由求解器实现。
inline std::vector<double> soilColumnLayers(double topLayer = kColumnTopLayer, double growth = kColumnGrowth,
                                            double depth = kColumnDepth)
{
    if (!(topLayer > 0.0) || !(growth >= 1.0) || !(depth > 0.0) || !std::isfinite(topLayer + growth + depth)) {
        topLayer = kColumnTopLayer;
        growth = kColumnGrowth;
        depth = kColumnDepth;
    }
    std::vector<double> layers;
    double total = 0.0, thickness = topLayer;
    while (total + thickness < depth - 1.0e-9) {
        layers.push_back(thickness);
        total += thickness;
        thickness *= growth;
    }
    const double remainder = depth - total;
    if (!layers.empty() && remainder < layers.back()) layers.back() += remainder;
    else layers.push_back(remainder);
    return layers;
}

// ==========================================================================
// §1.18 墙体室内 Robin 边界（A18）
// ==========================================================================
// 内表面向室内的热流 q = h_in·(T_in_surface − T_indoor)，h_in = 7.69 W m-2 K-1。
template <class Ts, class Ti>
Scalar<Ts, Ti> indoorSurfaceFlux(const Ts& innerSurfaceTemperature, const Ti& indoorTemperature)
{
    using T = Scalar<Ts, Ti>;
    return kIndoorConvection * (T(innerSurfaceTemperature) - T(indoorTemperature));
}

// ==========================================================================
// §1.19 水面（A19）：Charnock z0
// ==========================================================================
// z0 = 0.011·u*²/g + 0.11·ν/u*；u* ≥ 0.001；ν 无效 → 15 °C 值。
template <class U, class Nu>
Scalar<U, Nu> charnockRoughness(const U& ustar, const Nu& viscosity)
{
    using T = Scalar<U, Nu>;
    const T u = finite(ustar) ? ad::max(T(ustar), kUstarMin) : T(kUstarMin);
    const T nu = finite(viscosity) && val(T(viscosity)) > 0.0 ? T(viscosity) : T(airKinematicViscosity(-1.0, -1.0));
    return kCharnockAlpha * u * u / kGravity + kCharnockSmooth * nu / u;
}

template <class T>
struct WaterRoughness {
    T ustar{};
    T z0m{};
};

// 水面 u* 与 Charnock z0 的固定次数不动点（从 z0 = 1e-4 起，8 次；frictionVelocity 的保护同 bulkResistance）。
template <class U, class Z, class L, class Nu>
WaterRoughness<Scalar<U, Z, L, Nu>> charnockSolve(const U& wind, const Z& zMinusD, const L& inverseObukhovValue,
                                                  const Nu& viscosity, int iterations = kCharnockIterations)
{
    using T = Scalar<U, Z, L, Nu>;
    WaterRoughness<T> out;
    out.z0m = T(kCharnockStartZ0);
    out.ustar = frictionVelocity(T(wind), T(zMinusD), out.z0m, T(inverseObukhovValue));
    for (int i = 0; i < std::max(iterations, 1); ++i) {
        out.ustar = frictionVelocity(T(wind), T(zMinusD), out.z0m, T(inverseObukhovValue));
        out.z0m = charnockRoughness(out.ustar, T(viscosity));
    }
    return out;
}

}  // namespace stream::unified
