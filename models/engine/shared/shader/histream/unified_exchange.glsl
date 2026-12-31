// ==========================================================================
// 文件：shared/shader/histream/unified_exchange.glsl（StreamStudio 统一公式库，GLSL 版）
// 功能：2026-12-08 公式统一（规范 §0、§1；docs/param-audit/formula-spec.md）。与 C++
//       shared/physics/unified_exchange.h（namespace stream::unified）逐式对应，只放着色器会用到的关系；
//       常数与 C++ constexpr、python defaults.toml [common.param.unified] 数值相同。
// 引用：构建时 shared/shader/histream/* 被复制到着色器暂存根目录，faceteb/、voxeleb/ 着色器在其子目录，
//       所以 fe、ve 着色器都写  #include "../unified_exchange.glsl"（需 GL_GOOGLE_include_directive）。
//       本文件不依赖 global.glsl / functions.glsl，可在其前后 include；全部标识符以 ue_ / UE_ 开头，
//       不与 global.glsl 的宏（PI、CP、KAPPA、R、CD 等）重名，也不使用这些宏名作局部变量。
// 精度：float（GLSL 超越函数只有 float）。Ball–Berry 的纯算术辅助式另有 double 版（后缀 _d），
//       只在 include 前 #define UE_FP64 时编译（fe energy.comp 已启用 GL_ARB_gpu_shader_fp64）。
// 健壮性：与 C++ 相同的回退值（非有限输入不产生 NaN 传播，见各函数注释）。
// 单位：K、Pa（ν）、hPa（水汽压）、m s-1、m、s m-1、W m-2 K-1、mol m-2 s-1、ppm、µmol m-2 s-1。
// 2026-12-09 方法选项：方法取值整数编码 #define UE_*（与 C++ enum class 一致），Brutsaert 1975 与按方法分派的晴空 L↓、
//       城市经验比例 d/z0、天空方向辐亮度、SCOPE (LAI+1) 冠层网络、constant kB⁻¹。返回“值 + 回退标志”的函数返回 vec2。
// ==========================================================================
#ifndef UE_UNIFIED_EXCHANGE_GLSL
#define UE_UNIFIED_EXCHANGE_GLSL

// --------------------------------------------------------------------------
// 常数（出处见 unified_exchange.h 第 0 节）
// --------------------------------------------------------------------------
const float UE_PI = 3.14159265358979323846;
const float UE_KARMAN = 0.4;
const float UE_GRAVITY = 9.80665;
const float UE_CP_AIR = 1004.0;
const float UE_SIGMA = 5.670374419e-8;
const float UE_KELVIN = 273.15;
// §1.1 稳定度
const float UE_ZETA_MIN = -5.0;
const float UE_ZETA_MAX = 1.0;
const float UE_UNSTABLE_GAMMA = 16.0;
const float UE_STABLE_BETA = 5.0;
const float UE_LOG_MIN = 0.1;
const float UE_USTAR_MIN = 0.001;
// §1.3 阵风
const float UE_BOUNDARY_LAYER_HEIGHT = 1000.0;
const float UE_MIN_WIND = 0.05;
// §1.4 ν 与 kB⁻¹
const float UE_NU0 = 1.327e-5;
const float UE_NU_PRESSURE0 = 101325.0;
const float UE_NU_TEMPERATURE0 = 273.15;
const float UE_NU_EXPONENT = 1.81;
const float UE_NU_FALLBACK_TEMPERATURE = 288.15;
const float UE_USTAR_MIN_KB = 0.01;
const float UE_KB_MIN = 0.0;
const float UE_KB_MAX = 25.0;
const float UE_KB_FALLBACK = 2.302585092994046;
// 2026-12-09 方法选项（决定 #2）：heatRoughnessMethod = constant 无值时的 kB⁻¹ = 2.3026（= ln 10，同 UE_KB_FALLBACK）
const float UE_KB_CONSTANT_DEFAULT = 2.302585092994046;
const float UE_YANG_REYNOLDS = 70.0;
const float UE_YANG_BETA = 7.2;
const float UE_YANG_TSTAR_MIN = 1.0e-12;  // 2026-12-08：|T*|^¼ 的安全下限（与 C++ / Python 相同）
const float UE_KANDA_A = 1.29;
const float UE_KANDA_B = 2.0;
const float UE_BRUTSAERT_SMOOTH_A = 30.0;
const float UE_BRUTSAERT_SMOOTH_B = 13.6;
const float UE_WATER_Z0H_MAX = 0.01;   // 2026-12-08 公式统一（规范 §4 水面）：水面 z0h 上限 m
const float UE_PRANDTL_AIR = 0.71;
const int UE_KB_YANG2008 = 0;
const int UE_KB_KANDA2007 = 1;
const int UE_KB_BRUTSAERT_SMOOTH = 2;
// §1.5 整体阻抗保护值
const float UE_BULK_HEIGHT_MIN = 1.01;
const float UE_BULK_Z0_MIN = 1.0e-5;
const float UE_Z0H_MIN = 1.0e-12;
const float UE_RESISTANCE_MIN = 1.0e-3;
const float UE_PROFILE_RATIO_MIN = 1.01;
const float UE_WIND_FLOOR = 0.01;
// §1.6 Macdonald 1998 / Masson 2000
const float UE_MACDONALD_A = 4.43;
const float UE_MACDONALD_BETA = 1.0;
const float UE_MACDONALD_CD = 1.2;
const float UE_LAMBDA_P_MAX = 0.99;
const float UE_URBAN_HEIGHT_MIN = 0.1;
const float UE_URBAN_Z0_MIN = 0.01;
const float UE_URBAN_Z0_MAX = 5.0;
// 2026-12-09 方法选项（决定 #3）：Grimmond & Oke 1999 经验比例 d = 0.7h、z0 = 0.1h
const float UE_RULE_OF_THUMB_DISPLACEMENT = 0.7;
const float UE_RULE_OF_THUMB_ROUGHNESS = 0.1;
const float UE_STREET_WIDTH_MIN = 0.1;
const float UE_MASSON_FACTOR = 0.63661977236758134; // 2/π
const float UE_MASSON_DECAY = 0.25;
// §1.7 DOE-2 / TARP
const float UE_DOE2_WINDWARD_A = 3.26;
const float UE_DOE2_WINDWARD_B = 0.89;
const float UE_DOE2_LEEWARD_A = 3.55;
const float UE_DOE2_LEEWARD_B = 0.617;
const float UE_TARP_VERTICAL = 1.31;
const float UE_TARP_UNSTABLE_A = 9.482;
const float UE_TARP_UNSTABLE_B = 7.238;
const float UE_TARP_STABLE_A = 1.810;
const float UE_TARP_STABLE_B = 1.382;
const float UE_ROUGHNESS_VERY_ROUGH = 2.17;
const float UE_ROUGHNESS_ROUGH = 1.67;
const float UE_ROUGHNESS_MEDIUM_ROUGH = 1.52;
const float UE_ROUGHNESS_MEDIUM_SMOOTH = 1.13;
const float UE_ROUGHNESS_SMOOTH = 1.11;
const float UE_ROUGHNESS_VERY_SMOOTH = 1.00;
const int UE_EXPOSURE_WINDWARD = 0;
const int UE_EXPOSURE_LEEWARD = 1;
const int UE_EXPOSURE_AVERAGE = 2;
// §1.8 Churchill–Bernstein
const float UE_CB_A = 0.3;
const float UE_CB_B = 0.62;
const float UE_CB_C = 0.4;
const float UE_CB_RE = 282000.0;
const float UE_AIR_CONDUCTIVITY = 0.0257;
const float UE_CYLINDER_DIAMETER_DEFAULT = 0.1;
const float UE_CYLINDER_DIAMETER_MIN = 1.0e-4;
// §1.9 叶片边界层
const float UE_LEAF_BOUNDARY_COEFFICIENT = 70.0;
const float UE_LEAF_WIND_MIN = 0.01;
const float UE_LEAF_RATIO_MIN = 1.0e-8;
const float UE_LAI_MIN = 1.0e-6;
// §1.11 长波
const float UE_PRATA_XI = 46.5;
const float UE_PRATA_A = 1.2;
const float UE_PRATA_B = 3.0;
const float UE_SWINBANK = 5.31e-13;
// 2026-12-09 方法选项（决定 #4）：Brutsaert 1975 ε = 1.24(e/T)^(1/7)，e 下限 0.01 hPa
const float UE_BRUTSAERT_SKY_A = 1.24;
const float UE_BRUTSAERT_VAPOUR_MIN = 0.01;
// 2026-12-09 方法选项（决定 #5）：Unsworth & Monteith 1975 ε(θ) = a + b ln(u secθ)，secθ ≤ 10，ε_h ∈ [0.1, 1]
const float UE_UNSWORTH_A = 0.70;
const float UE_UNSWORTH_B = 0.090;
const float UE_SKY_SECANT_MAX = 10.0;
const float UE_SKY_EMISSIVITY_MIN = 0.1;
// §1.13 Ball–Berry
const float UE_TETENS_A = 6.107;
const float UE_TETENS_B = 7.5;
const float UE_TETENS_C = 237.3;
const float UE_BOUNDARY_CO2_RATIO = 1.37;
const float UE_STOMATAL_CO2_RATIO = 1.6;
const int UE_BB_MAX_ITERATIONS = 40;   // 2026-12-08 主代理决定（原 24）
const float UE_BB_TOLERANCE = 1.0e-6;  // ppm（2026-12-08 主代理决定，原 0.01；float 下低于 ulp，FP32 循环通常跑满 40 次上限；FP64 版可达到）
const float UE_CONDUCTANCE_MIN = 1.0e-6;
const float UE_CS_MIN = 1.0e-3;
const float UE_VAPOUR_MIN = 1.0e-6;
const float UE_MOLAR_MASS_AIR = 28.96e-3;
// §1.14 Sellers
const float UE_SELLERS_A = 8.206;
const float UE_SELLERS_B = 4.255;
const float UE_SATURATION_MIN = 1.0e-6;
// §1.16 Johansen
const float UE_JOHANSEN_POROSITY_MIN = 0.2;
const float UE_JOHANSEN_POROSITY_MAX = 0.7;
const float UE_SOIL_SOLID_DENSITY = 2700.0;
const float UE_JOHANSEN_DRY_A = 0.135;
const float UE_JOHANSEN_DRY_B = 64.7;
const float UE_JOHANSEN_DRY_C = 0.947;
const float UE_SOIL_SOLID_CONDUCTIVITY = 3.0;
const float UE_WATER_CONDUCTIVITY = 0.57;
const float UE_KERSTEN_SLOPE = 0.7;
const float UE_KERSTEN_THRESHOLD = 0.05;
const float UE_SOIL_SOLID_CAPACITY = 2.0e6;
const float UE_WATER_CAPACITY = 4.186e6;
// §1.18 墙体室内 Robin 边界
const float UE_INDOOR_CONVECTION = 7.69;
const float UE_INDOOR_TEMPERATURE = 295.15; // 建筑供暖 22 °C，与 kIndoorTemperature 一致
// §1.19 Charnock
const float UE_CHARNOCK_ALPHA = 0.011;
const float UE_CHARNOCK_SMOOTH = 0.11;
const int UE_CHARNOCK_ITERATIONS = 8;
const float UE_CHARNOCK_START_Z0 = 1.0e-4;

// --------------------------------------------------------------------------
// 2026-12-09 方法选项（决定 #1–#13）：取值整数编码，与 C++ unified_exchange.h 第 0b 节 enum class、Python
// unified_exchange.OPTIONS[key]["codes"] 数值相同（tests/unified 核对）。已有 GPU 字段整数的键沿用原整数。
// --------------------------------------------------------------------------
#define UE_STABILITY_OFF 0                  // stabilityCorrection = "false"
#define UE_STABILITY_ON 1                   // "true"（推荐）
#define UE_STABILITY_PRESCRIBED_L 2         // "prescribedL"（隐藏，ve 旧工程）
#define UE_HEAT_ROUGHNESS_FORMULA 0         // heatRoughnessMethod
#define UE_HEAT_ROUGHNESS_CONSTANT 1
#define UE_URBAN_MACDONALD 0                // urbanRoughnessMethod
#define UE_URBAN_RULE_OF_THUMB 1
#define UE_LONGWAVE_PRATA 0                 // longwaveFallback
#define UE_LONGWAVE_BRUTSAERT 1
#define UE_LONGWAVE_SWINBANK 2
#define UE_LONGWAVE_NONE 3
#define UE_SKY_ISOTROPIC 0                  // skyAngularModel
#define UE_SKY_ANGULAR 1
#define UE_CANOPY_GROUND 0                  // canopyResistanceNetwork
#define UE_CANOPY_SCOPE 1
#define UE_SOIL_BOTTOM_ZERO_FLUX 0          // soilBottomBoundary
#define UE_SOIL_BOTTOM_FIXED_TEMPERATURE 1
#define UE_SOIL_RESISTANCE_CONSTANT 0       // soilResistanceMethod（= 材质 rssMethod）
#define UE_SOIL_RESISTANCE_SELLERS 1
#define UE_SOIL_THERMAL_CONSTANT 0          // soilThermalMethod（= 材质 thermalMethod）
#define UE_SOIL_THERMAL_JOHANSEN 1
#define UE_SOIL_HEAT_DIRECT 0               // soilHeatMethod（= soilTemperatureMethod）
#define UE_SOIL_HEAT_SURFACE 1
#define UE_SOIL_HEAT_DEPTH 2
#define UE_PHOTOSYNTHESIS_COLLATZ 0         // photosynthesisModel（= vegetationTemperatureMethod）
#define UE_PHOTOSYNTHESIS_MD12 1
#define UE_PHOTOSYNTHESIS_CB6F 2            // 只有 STREAM 实现
#define UE_DIFFUSE_FIXED 0                  // diffuseSplit（= shortwave_split::kMode*）
#define UE_DIFFUSE_ERBS 1
#define UE_SOIL_EMISSIVITY_HAPKE 0          // soilEmissivityModel
#define UE_SOIL_EMISSIVITY_CONSTANT 1

// --------------------------------------------------------------------------
// 工具
// --------------------------------------------------------------------------
bool ue_finite(float x) { return !(isnan(x) || isinf(x)); }
// 用符号与绝对值计算实立方根，避免负数直接取分数次幂。
float ue_cbrt(float x) { return x == 0.0 ? 0.0 : sign(x) * pow(abs(x), 1.0 / 3.0); }

// --------------------------------------------------------------------------
// §1.1 稳定度
// --------------------------------------------------------------------------
// ζ = (z − d)·(1/L) 夹到 [−5, 1]；非有限 → 0。C++ zeta。
float ue_zeta(float zMinusD, float inverseObukhov) {
    float z = zMinusD * inverseObukhov;
    if (!ue_finite(z)) return 0.0;
    return clamp(z, UE_ZETA_MIN, UE_ZETA_MAX);
}
// ψm(ζ)：Paulson 不稳定 / −5ζ 稳定。C++ psim。
float ue_psim(float zeta0) {
    if (!ue_finite(zeta0)) return 0.0;
    float z = clamp(zeta0, UE_ZETA_MIN, UE_ZETA_MAX);
    if (z >= 0.0) return -UE_STABLE_BETA * z;
    float x = pow(1.0 - UE_UNSTABLE_GAMMA * z, 0.25);
    return 2.0 * log((1.0 + x) / 2.0) + log((1.0 + x * x) / 2.0) - 2.0 * atan(x) + UE_PI / 2.0;
}
// ψh(ζ)。C++ psih。
float ue_psih(float zeta0) {
    if (!ue_finite(zeta0)) return 0.0;
    float z = clamp(zeta0, UE_ZETA_MIN, UE_ZETA_MAX);
    if (z >= 0.0) return -UE_STABLE_BETA * z;
    float x = pow(1.0 - UE_UNSTABLE_GAMMA * z, 0.25);
    return 2.0 * log((1.0 + x * x) / 2.0);
}
// φh(ζ)。C++ phih。
float ue_phih(float zeta0) {
    if (!ue_finite(zeta0)) return 1.0;
    float z = clamp(zeta0, UE_ZETA_MIN, UE_ZETA_MAX);
    if (z >= 0.0) return 1.0 + UE_STABLE_BETA * z;
    return 1.0 / sqrt(1.0 - UE_UNSTABLE_GAMMA * z);
}
// 1/L（ζ 限幅后换回）。C++ inverseObukhov。
float ue_inverseObukhov(float sensible, float density, float airTemperature, float ustar, float zMinusD) {
    if (!(ue_finite(sensible) && ue_finite(density) && ue_finite(airTemperature) && ue_finite(ustar) && ue_finite(zMinusD))) return 0.0;
    if (!(density > 0.0) || !(airTemperature > 0.0)) return 0.0;
    float u = max(ustar, UE_USTAR_MIN);
    float height = max(zMinusD, 1.0e-3);
    float raw = -UE_KARMAN * UE_GRAVITY * sensible / (density * UE_CP_AIR * airTemperature * u * u * u);
    return clamp(raw * height, UE_ZETA_MIN, UE_ZETA_MAX) / height;
}

// --------------------------------------------------------------------------
// §1.2 粗糙子层（Garratt φ*，st 现行）
// --------------------------------------------------------------------------
// φ*(z)：ζ = z·(1/L)（离地高度）。C++ phstar。
float ue_phstar(float height, float sublayerTop, float displacement, float inverseObukhov) {
    float zt = ue_zeta(height, inverseObukhov);
    if (zt < 0.0) {
        float x = pow(1.0 - UE_UNSTABLE_GAMMA * zt, 0.25);
        return (height - displacement) / max(sublayerTop - displacement, 1.0e-9) * ((x * x - 1.0) / (x * x + 1.0));
    }
    return -UE_STABLE_BETA * zt;
}
// rar。C++ roughnessSublayerResistance。
float ue_roughnessSublayerResistance(float ustar, float sublayerTop, float canopyHeight, float displacement, float inverseObukhov) {
    if (!(ue_finite(ustar) && ue_finite(sublayerTop) && ue_finite(canopyHeight) && ue_finite(displacement))) return 0.0;
    float u = max(ustar, UE_USTAR_MIN);
    return 1.0 / (UE_KARMAN * u) * ((sublayerTop - canopyHeight) / max(sublayerTop - displacement, 1.0e-6) -
        ue_phstar(sublayerTop, sublayerTop, displacement, inverseObukhov) + ue_phstar(canopyHeight, sublayerTop, displacement, inverseObukhov));
}
// 冠顶 Kh。C++ canopyTopKh。
float ue_canopyTopKh(float ustar, float sublayerTop, float canopyHeight, float displacement, float inverseObukhov) {
    if (!(ue_finite(ustar) && ue_finite(sublayerTop) && ue_finite(canopyHeight) && ue_finite(displacement))) return 1.0e-6;
    float u = max(ustar, UE_USTAR_MIN);
    float kh = UE_KARMAN * u * max(sublayerTop - displacement, 1.0e-6);
    float zh = ue_zeta(canopyHeight - displacement, inverseObukhov);
    if (zh < 0.0) kh = kh * sqrt(max(1.0 - UE_UNSTABLE_GAMMA * zh, 1.0e-6));
    else if (zh > 0.0) kh = kh / (1.0 + UE_STABLE_BETA * zh);
    return max(kh, 1.0e-6);
}

// --------------------------------------------------------------------------
// §1.3 阵风
// --------------------------------------------------------------------------
// Deardorff w*（zi = 1000 m）。C++ convectiveVelocity。
float ue_convectiveVelocity(float sensible, float density, float airTemperature) {
    if (!(ue_finite(sensible) && ue_finite(density) && ue_finite(airTemperature))) return 0.0;
    if (!(sensible > 0.0) || !(density > 0.0) || !(airTemperature > 0.0)) return 0.0;
    return ue_cbrt(UE_GRAVITY * UE_BOUNDARY_LAYER_HEIGHT * sensible / (density * UE_CP_AIR * airTemperature));
}
// U_eff = √(max(U,0.05)² + w*²)。C++ effectiveWind。
float ue_effectiveWind(float wind, float wstar) {
    float u = ue_finite(wind) ? max(wind, UE_MIN_WIND) : UE_MIN_WIND;
    float w = ue_finite(wstar) ? max(wstar, 0.0) : 0.0;
    return sqrt(u * u + w * w);
}

// --------------------------------------------------------------------------
// §1.4 ν 与 kB⁻¹
// --------------------------------------------------------------------------
// ν(T, p[Pa])。C++ airKinematicViscosity。
float ue_airKinematicViscosity(float airTemperature, float pressurePa) {
    if (!(ue_finite(airTemperature) && ue_finite(pressurePa)) || !(airTemperature > 0.0) || !(pressurePa > 0.0))
        return UE_NU0 * pow(UE_NU_FALLBACK_TEMPERATURE / UE_NU_TEMPERATURE0, UE_NU_EXPONENT);
    return UE_NU0 * (UE_NU_PRESSURE0 / pressurePa) * pow(airTemperature / UE_NU_TEMPERATURE0, UE_NU_EXPONENT);
}
// 将 kB⁻¹ 夹到统一范围，非有限值采用缺省粗糙度比。
float ue_clampKb(float kb) { return ue_finite(kb) ? clamp(kb, UE_KB_MIN, UE_KB_MAX) : UE_KB_FALLBACK; }
// Yang 2008（裸土/冰雪）。C++ kbYang2008。
float ue_kbYang2008(float z0m, float ustar, float sensible, float density, float viscosity) {
    if (!(ue_finite(z0m) && ue_finite(ustar) && ue_finite(sensible) && ue_finite(density) && ue_finite(viscosity)) ||
        !(z0m > 0.0) || !(density > 0.0) || !(viscosity > 0.0)) return UE_KB_FALLBACK;
    float u = max(ustar, UE_USTAR_MIN_KB);
    float tstar = -sensible / (density * UE_CP_AIR * u);
    float z0h = UE_YANG_REYNOLDS * viscosity / u * exp(-UE_YANG_BETA * sqrt(u) * pow(max(abs(tstar), UE_YANG_TSTAR_MIN), 0.25));
    return ue_clampKb(log(z0m / z0h));
}
// Kanda 2007（不透水面/城市）。C++ kbKanda2007。
float ue_kbKanda2007(float z0m, float ustar, float viscosity) {
    if (!(ue_finite(z0m) && ue_finite(ustar) && ue_finite(viscosity)) || !(z0m > 0.0) || !(viscosity > 0.0)) return UE_KB_FALLBACK;
    float u = max(ustar, UE_USTAR_MIN_KB);
    float reynolds = u * z0m / viscosity;
    return ue_clampKb(UE_KANDA_A * pow(reynolds, 0.25) - UE_KANDA_B);
}
// 水面 Brutsaert 光滑面。C++ kbBrutsaertSmooth。
// 2026-12-08 公式统一（规范 §4 水面）：kB⁻¹ 允许为负，不夹下限；z0h ≤ UE_WATER_Z0H_MAX，上限 UE_KB_MAX。
float ue_kbBrutsaertSmooth(float z0m, float ustar, float viscosity) {
    if (!(ue_finite(z0m) && ue_finite(ustar) && ue_finite(viscosity)) || !(z0m > 0.0) || !(viscosity > 0.0)) return UE_KB_FALLBACK;
    float u = max(ustar, UE_USTAR_MIN_KB);
    float z0h = min(UE_BRUTSAERT_SMOOTH_A * viscosity / u * exp(-UE_BRUTSAERT_SMOOTH_B * UE_KARMAN * pow(UE_PRANDTL_AIR, 2.0 / 3.0)),
                    UE_WATER_Z0H_MAX);
    float kb = log(z0m / z0h);
    return ue_finite(kb) ? min(kb, UE_KB_MAX) : UE_KB_FALLBACK;
}
// 方案选择；overrideKb > 0 为显式覆盖。C++ heatRoughnessKb。
float ue_heatRoughnessKb(int scheme, float z0m, float ustar, float sensible, float density, float viscosity, float overrideKb) {
    if (ue_finite(overrideKb) && overrideKb > 0.0) return overrideKb;
    if (scheme == UE_KB_KANDA2007) return ue_kbKanda2007(z0m, ustar, viscosity);
    if (scheme == UE_KB_BRUTSAERT_SMOOTH) return ue_kbBrutsaertSmooth(z0m, ustar, viscosity);
    return ue_kbYang2008(z0m, ustar, sensible, density, viscosity);
}
// 由动量粗糙度与 kB⁻¹ 转换为热力粗糙度。
float ue_heatRoughness(float z0m, float kb) { return max(z0m * exp(-kb), UE_Z0H_MIN); }
// 2026-12-09 方法选项（决定 #2）：constant kB⁻¹；返回 vec2(kB⁻¹, 回退标志 0/1)：≤ 0 或非有限 → 2.3026，> 25 → 25。
// C++ constantHeatRoughnessKb。
vec2 ue_constantHeatRoughnessKb(float value) {
    if (!ue_finite(value) || !(value > 0.0)) return vec2(UE_KB_CONSTANT_DEFAULT, 1.0);
    if (value > UE_KB_MAX) return vec2(UE_KB_MAX, 1.0);
    return vec2(value, 0.0);
}

// --------------------------------------------------------------------------
// §1.5 对数廓线与整体阻抗
// --------------------------------------------------------------------------
// u*。C++ frictionVelocity。
float ue_frictionVelocity(float wind, float zMinusD, float z0m, float inverseObukhov) {
    float height = ue_finite(zMinusD) ? max(zMinusD, UE_BULK_HEIGHT_MIN) : UE_BULK_HEIGHT_MIN;
    float z0 = ue_finite(z0m) ? clamp(z0m, UE_BULK_Z0_MIN, height / 2.0) : UE_BULK_Z0_MIN;
    float u = ue_finite(wind) ? max(wind, UE_MIN_WIND) : UE_MIN_WIND;
    float momentum = log(height / z0) - ue_psim(ue_zeta(height, inverseObukhov)) + ue_psim(ue_zeta(z0, inverseObukhov));
    return max(UE_KARMAN * u / max(momentum, UE_LOG_MIN), UE_USTAR_MIN);
}
// 廓线换算风速。C++ windAtHeight。
float ue_windAtHeight(float referenceWind, float referenceMinusD, float zMinusD, float z0m, float inverseObukhov) {
    if (!(ue_finite(referenceMinusD) && ue_finite(zMinusD))) return UE_WIND_FLOOR;
    float uref = ue_finite(referenceWind) ? max(referenceWind, UE_MIN_WIND) : UE_MIN_WIND;
    float z0 = ue_finite(z0m) ? max(z0m, UE_BULK_Z0_MIN) : UE_BULK_Z0_MIN;
    float psi0 = ue_psim(ue_zeta(z0, inverseObukhov));
    float top = log(max(zMinusD / z0, UE_PROFILE_RATIO_MIN)) - ue_psim(ue_zeta(zMinusD, inverseObukhov)) + psi0;
    float bottom = log(max(referenceMinusD / z0, UE_PROFILE_RATIO_MIN)) - ue_psim(ue_zeta(referenceMinusD, inverseObukhov)) + psi0;
    return max(uref * top / max(bottom, UE_LOG_MIN), UE_WIND_FLOOR);
}
// 整体阻抗 ra。C++ bulkResistance。
float ue_bulkResistance(float zMinusD, float z0m, float kb, float wind, float inverseObukhov) {
    float height = ue_finite(zMinusD) ? max(zMinusD, UE_BULK_HEIGHT_MIN) : UE_BULK_HEIGHT_MIN;
    float z0 = ue_finite(z0m) ? clamp(z0m, UE_BULK_Z0_MIN, height / 2.0) : UE_BULK_Z0_MIN;
    float u = ue_finite(wind) ? max(wind, UE_MIN_WIND) : UE_MIN_WIND;
    float kbValue = ue_finite(kb) ? kb : UE_KB_FALLBACK;
    float z0h = max(z0 * exp(-kbValue), UE_Z0H_MIN);
    float momentum = log(height / z0) - ue_psim(ue_zeta(height, inverseObukhov)) + ue_psim(ue_zeta(z0, inverseObukhov));
    float heat = log(height / z0h) - ue_psih(ue_zeta(height, inverseObukhov)) + ue_psih(ue_zeta(z0h, inverseObukhov));
    return max(max(momentum, UE_LOG_MIN) * max(heat, UE_LOG_MIN) / (UE_KARMAN * UE_KARMAN * u), UE_RESISTANCE_MIN);
}

// --------------------------------------------------------------------------
// §1.6 城市形态
// --------------------------------------------------------------------------
// λf = 密度·高·(宽 + 长)/2；无效 → −1。C++ frontalAreaIndex。
float ue_frontalAreaIndex(float density, float width, float length, float height) {
    if (!(ue_finite(density) && ue_finite(width) && ue_finite(length) && ue_finite(height)) || !(density >= 0.0)) return -1.0;
    return density * height * (max(width, 0.0) + max(length, 0.0)) / 2.0;
}
// Macdonald d。C++ macdonaldDisplacement。
float ue_macdonaldDisplacement(float height, float planAreaIndex) {
    float h = ue_finite(height) ? max(height, UE_URBAN_HEIGHT_MIN) : UE_URBAN_HEIGHT_MIN;
    float lp = ue_finite(planAreaIndex) ? clamp(planAreaIndex, 0.0, UE_LAMBDA_P_MAX) : 0.0;
    return h * (1.0 + pow(UE_MACDONALD_A, -lp) * (lp - 1.0));
}
// Macdonald z0（λf < 0 → λp）。C++ macdonaldRoughness。
float ue_macdonaldRoughness(float height, float planAreaIndex, float frontalArea) {
    float h = ue_finite(height) ? max(height, UE_URBAN_HEIGHT_MIN) : UE_URBAN_HEIGHT_MIN;
    float lp = ue_finite(planAreaIndex) ? clamp(planAreaIndex, 0.0, UE_LAMBDA_P_MAX) : 0.0;
    float lf = (ue_finite(frontalArea) && frontalArea >= 0.0) ? frontalArea : lp;
    float ratio = 1.0 - ue_macdonaldDisplacement(h, lp) / h;
    float argument = 0.5 * UE_MACDONALD_BETA * (UE_MACDONALD_CD / (UE_KARMAN * UE_KARMAN)) * ratio * lf;
    if (!(argument > 0.0)) return UE_URBAN_Z0_MIN;
    return clamp(h * ratio * exp(-1.0 / sqrt(argument)), UE_URBAN_Z0_MIN, UE_URBAN_Z0_MAX);
}
// 2026-12-09 方法选项（决定 #3）：Grimmond & Oke 1999 d = 0.7h、z0 = 0.1h；返回 vec2(d, z0)。C++ urbanRoughnessRuleOfThumb。
vec2 ue_urbanRoughnessRuleOfThumb(float height) {
    float h = ue_finite(height) ? max(height, UE_URBAN_HEIGHT_MIN) : UE_URBAN_HEIGHT_MIN;
    return vec2(UE_RULE_OF_THUMB_DISPLACEMENT * h, clamp(UE_RULE_OF_THUMB_ROUGHNESS * h, UE_URBAN_Z0_MIN, UE_URBAN_Z0_MAX));
}
// 按 urbanRoughnessMethod（UE_URBAN_*）分派，返回 vec2(d, z0)；未知 → macdonald。C++ urbanDisplacementRoughness。
vec2 ue_urbanDisplacementRoughness(int method, float height, float planAreaIndex, float frontalArea) {
    if (method == UE_URBAN_RULE_OF_THUMB) return ue_urbanRoughnessRuleOfThumb(height);
    return vec2(ue_macdonaldDisplacement(height, planAreaIndex), ue_macdonaldRoughness(height, planAreaIndex, frontalArea));
}
// 屋顶风。C++ roofWind。
float ue_roofWind(float referenceWind, float referenceHeight, float height, float displacement, float z0m, float inverseObukhov) {
    return ue_windAtHeight(referenceWind, referenceHeight - displacement, height - displacement, z0m, inverseObukhov);
}
// Masson 街谷风（Macdonald d、z0）。C++ massonCanyonWind。
float ue_massonCanyonWind(float referenceWind, float referenceHeight, float height, float streetWidth, float displacement,
                          float z0m, float inverseObukhov) {
    float top = ue_roofWind(referenceWind, referenceHeight, height, displacement, z0m, inverseObukhov);
    float w = ue_finite(streetWidth) ? max(streetWidth, UE_STREET_WIDTH_MIN) : UE_STREET_WIDTH_MIN;
    float h = ue_finite(height) ? max(height, 0.0) : 0.0;
    return UE_MASSON_FACTOR * exp(-UE_MASSON_DECAY * h / w) * top;
}

// --------------------------------------------------------------------------
// §1.7 DOE-2 外表面对流
// --------------------------------------------------------------------------
// TARP 自然对流；deltaT = T_surf − T_air，cosTilt：屋面朝上 1、立面 0、朝下 −1。C++ tarpNaturalConvection。
float ue_tarpNaturalConvection(float deltaT, float cosTilt) {
    if (!(ue_finite(deltaT) && ue_finite(cosTilt)) || deltaT == 0.0) return 0.0;
    float c = clamp(cosTilt, -1.0, 1.0);
    float a = ue_cbrt(abs(deltaT));
    if ((deltaT > 0.0 && c > 0.0) || (deltaT < 0.0 && c < 0.0)) return UE_TARP_UNSTABLE_A * a / (UE_TARP_UNSTABLE_B - abs(c));
    if ((deltaT > 0.0 && c < 0.0) || (deltaT < 0.0 && c > 0.0)) return UE_TARP_STABLE_A * a / (UE_TARP_STABLE_B + abs(c));
    return UE_TARP_VERTICAL * a;
}
// a·V^b。C++ doe2ForcedTerm。
float ue_doe2ForcedTerm(float wind, int exposure) {
    float v = ue_finite(wind) ? max(wind, UE_MIN_WIND) : UE_MIN_WIND;
    if (exposure == UE_EXPOSURE_LEEWARD) return UE_DOE2_LEEWARD_A * pow(v, UE_DOE2_LEEWARD_B);
    return UE_DOE2_WINDWARD_A * pow(v, UE_DOE2_WINDWARD_B);
}
// 2026-12-08 参数统一：水平屋面朝上侧按迎风，其余风向未知取平均（同 facetphysics::doe2Exchange）。
int ue_urbanExposure(bool urbanRoof, float cosTilt) {
    return urbanRoof && cosTilt >= 1.0 - 1.0e-6 ? UE_EXPOSURE_WINDWARD : UE_EXPOSURE_AVERAGE;
}
// DOE-2 h_c 与 d(h_c·ΔT)/dT 一起按同一暴露计算，FacetEB、VoxelEB 共用。
float ue_doe2Convection(float deltaT, float cosTilt, float wind, float roughnessMultiplier, int exposure, out float slope) {
    float rf = (ue_finite(roughnessMultiplier) && roughnessMultiplier > 0.0) ? roughnessMultiplier : UE_ROUGHNESS_MEDIUM_ROUGH;
    float hn = ue_tarpNaturalConvection(deltaT, cosTilt);
    float fw = ue_doe2ForcedTerm(wind, UE_EXPOSURE_WINDWARD);
    float fl = ue_doe2ForcedTerm(wind, UE_EXPOSURE_LEEWARD);
    float rw = sqrt(hn * hn + fw * fw), rl = sqrt(hn * hn + fl * fl);
    float hw = hn + rf * (rw - hn), hl = hn + rf * (rl - hn);
    float pw = 1.0 + rf * ((rw > 0.0 ? hn / rw : 0.0) - 1.0);
    float pl = 1.0 + rf * ((rl > 0.0 ? hn / rl : 0.0) - 1.0);
    float h = exposure == UE_EXPOSURE_WINDWARD ? hw : exposure == UE_EXPOSURE_LEEWARD ? hl : 0.5 * (hw + hl);
    float dhdhn = exposure == UE_EXPOSURE_WINDWARD ? pw : exposure == UE_EXPOSURE_LEEWARD ? pl : 0.5 * (pw + pl);
    slope = h + dhdhn * hn / 3.0;
    return h;
}
float ue_doe2Convection(float deltaT, float cosTilt, float wind, float roughnessMultiplier, int exposure) {
    float slope;
    return ue_doe2Convection(deltaT, cosTilt, wind, roughnessMultiplier, exposure, slope);
}

// --------------------------------------------------------------------------
// §1.8 Churchill–Bernstein 圆柱
// --------------------------------------------------------------------------
float ue_cylinderNusselt(float reynolds, float prandtl) {
    if (!ue_finite(reynolds) || !(reynolds >= 0.0)) return UE_CB_A;
    float pr = (ue_finite(prandtl) && prandtl > 0.0) ? prandtl : UE_PRANDTL_AIR;
    return UE_CB_A + UE_CB_B * sqrt(reynolds) * ue_cbrt(pr) / pow(1.0 + pow(UE_CB_C / pr, 2.0 / 3.0), 0.25) *
        pow(1.0 + pow(reynolds / UE_CB_RE, 0.625), 0.8);
}
// h = Nu·k/D（k = 0.0257，Pr = 0.71）。C++ cylinderConvection。
float ue_cylinderConvection(float wind, float diameter, float viscosity) {
    float v = ue_finite(wind) ? max(wind, UE_MIN_WIND) : UE_MIN_WIND;
    float d = (ue_finite(diameter) && diameter > 0.0) ? max(diameter, UE_CYLINDER_DIAMETER_MIN) : UE_CYLINDER_DIAMETER_DEFAULT;
    float nu = (ue_finite(viscosity) && viscosity > 0.0) ? viscosity : ue_airKinematicViscosity(-1.0, -1.0);
    return ue_cylinderNusselt(v * d / nu, UE_PRANDTL_AIR) * UE_AIR_CONDUCTIVITY / d;
}

// --------------------------------------------------------------------------
// §1.9 叶片边界层、§1.10 阻抗网络
// --------------------------------------------------------------------------
float ue_leafBoundaryResistance(float leafWidth, float leafWind) {
    float u = ue_finite(leafWind) ? max(leafWind, UE_LEAF_WIND_MIN) : UE_LEAF_WIND_MIN;
    float w = ue_finite(leafWidth) ? leafWidth : 0.0;
    return UE_LEAF_BOUNDARY_COEFFICIENT * sqrt(max(w / u, UE_LEAF_RATIO_MIN));
}
// 按叶面积折算叶片边界层阻抗。
float ue_canopyLeafBoundaryResistance(float leafWidth, float leafWind, float lai) {
    float area = ue_finite(lai) ? max(lai, UE_LAI_MIN) : UE_LAI_MIN;
    return ue_leafBoundaryResistance(leafWidth, leafWind) / area;
}
// 串联冠层上方、土壤廓线和边界层的阻抗。
float ue_soilPathResistance(float above, float soilProfile, float soilBoundary) {
    return max(above + soilProfile + soilBoundary, UE_RESISTANCE_MIN);
}
// 按地表面积合并叶片路径与冠层上方的阻抗。
float ue_leafPathResistanceGround(float above, float lai, float leafWidth, float leafWind) {
    return max(above + ue_canopyLeafBoundaryResistance(leafWidth, leafWind, lai), UE_RESISTANCE_MIN);
}
// 将冠层上方与叶片边界项统一到单位叶面积。
float ue_leafPathResistancePerLeaf(float above, float lai, float leafWidth, float leafWind) {
    float area = ue_finite(lai) ? max(lai, 0.0) : 0.0;
    return max(area * above + ue_leafBoundaryResistance(leafWidth, leafWind), UE_RESISTANCE_MIN);
}
// 2026-12-09 方法选项（决定 #6）：SCOPE (LAI+1) 冠层网络（隐藏选项）。出处与原式见 C++ scopeSoilResistance 等。
// 土壤（地面面积制）(LAI+1)(above + rws + rbs)。C++ scopeSoilResistance。
float ue_scopeSoilResistance(float above, float lai, float soilProfile, float soilBoundary) {
    float area = ue_finite(lai) ? max(lai, 0.0) : 0.0;
    return max((area + 1.0) * (above + soilProfile + soilBoundary), UE_RESISTANCE_MIN);
}
// 叶片（单片叶面积制）(LAI+1)·above + 70√(w/u)。C++ scopeLeafResistance。
float ue_scopeLeafResistance(float above, float lai, float leafWidth, float leafWind) {
    float area = ue_finite(lai) ? max(lai, 0.0) : 0.0;
    return max((area + 1.0) * above + ue_leafBoundaryResistance(leafWidth, leafWind), UE_RESISTANCE_MIN);
}
// 叶片（地面面积制）[(LAI+1)·above + 70√(w/u)]/LAI。C++ scopeLeafResistanceGround。
float ue_scopeLeafResistanceGround(float above, float lai, float leafWidth, float leafWind) {
    float area = ue_finite(lai) ? max(lai, UE_LAI_MIN) : UE_LAI_MIN;
    return max(((area + 1.0) * above + ue_leafBoundaryResistance(leafWidth, leafWind)) / area, UE_RESISTANCE_MIN);
}
// 按 canopyResistanceNetwork（UE_CANOPY_*）分派；未知 → ground。C++ canopySoilResistance / canopyLeafResistancePerLeaf /
// canopyLeafResistanceGround。
float ue_canopySoilResistance(int network, float above, float lai, float soilProfile, float soilBoundary) {
    if (network == UE_CANOPY_SCOPE) return ue_scopeSoilResistance(above, lai, soilProfile, soilBoundary);
    return ue_soilPathResistance(above, soilProfile, soilBoundary);
}
// 按方法编码选择地表网络或 SCOPE 网络，返回单位叶面积阻抗。
float ue_canopyLeafResistancePerLeaf(int network, float above, float lai, float leafWidth, float leafWind) {
    if (network == UE_CANOPY_SCOPE) return ue_scopeLeafResistance(above, lai, leafWidth, leafWind);
    return ue_leafPathResistancePerLeaf(above, lai, leafWidth, leafWind);
}
// 选择同一冠层网络，返回单位地表面积的叶片阻抗。
float ue_canopyLeafResistanceGround(int network, float above, float lai, float leafWidth, float leafWind) {
    if (network == UE_CANOPY_SCOPE) return ue_scopeLeafResistanceGround(above, lai, leafWidth, leafWind);
    return ue_leafPathResistanceGround(above, lai, leafWidth, leafWind);
}

// --------------------------------------------------------------------------
// §1.11 晴空长波与天空温度
// --------------------------------------------------------------------------
float ue_prataEmissivity(float vapourPressure, float airTemperature) {
    if (!(ue_finite(vapourPressure) && ue_finite(airTemperature)) || !(airTemperature > 0.0)) return 0.7;
    float xi = UE_PRATA_XI * max(vapourPressure, 0.0) / airTemperature;
    return 1.0 - (1.0 + xi) * exp(-sqrt(UE_PRATA_A + UE_PRATA_B * xi));
}
// 按 Prata 晴空发射率与空气温度求下行长波。
float ue_prataLongwave(float vapourPressure, float airTemperature) {
    float t = ue_finite(airTemperature) ? airTemperature : 0.0;
    return ue_prataEmissivity(vapourPressure, airTemperature) * UE_SIGMA * (t * t * t * t);
}
// 仅用空气温度估算 Swinbank 晴空长波。
float ue_swinbankLongwave(float airTemperature) {
    float t = ue_finite(airTemperature) ? max(airTemperature, 0.0) : 0.0;
    float t2 = t * t;
    return UE_SWINBANK * (t2 * t2 * t2);
}
// e ≥ 0 → Prata；e < 0（缺测）→ Swinbank。C++ clearSkyLongwave。
float ue_clearSkyLongwave(float vapourPressure, float airTemperature) {
    if (ue_finite(vapourPressure) && vapourPressure >= 0.0) return ue_prataLongwave(vapourPressure, airTemperature);
    return ue_swinbankLongwave(airTemperature);
}
// 2026-12-09 方法选项（决定 #4）：Brutsaert 1975 ε = 1.24(max(e, 0.01)/T)^(1/7)；无效 → 0.7。C++ skyEmissivityBrutsaert1975。
float ue_skyEmissivityBrutsaert1975(float vapourPressure, float airTemperature) {
    if (!(ue_finite(vapourPressure) && ue_finite(airTemperature)) || !(airTemperature > 0.0)) return 0.7;
    return UE_BRUTSAERT_SKY_A * pow(max(vapourPressure, UE_BRUTSAERT_VAPOUR_MIN) / airTemperature, 1.0 / 7.0);
}
// 按 Brutsaert 水汽压关系求晴空下行长波。
float ue_brutsaertLongwave(float vapourPressure, float airTemperature) {
    float t = ue_finite(airTemperature) ? airTemperature : 0.0;
    return ue_skyEmissivityBrutsaert1975(vapourPressure, airTemperature) * UE_SIGMA * (t * t * t * t);
}
// 按 longwaveFallback（UE_LONGWAVE_*）分派；返回 vec2(L↓, 回退标志 0/1)。无湿度（e < 0 或非有限）时 prata/brutsaert
// → Swinbank 并置标志；none 或未知 → prata 并置标志。C++ clearSkyLongwave(method, e, T)。
vec2 ue_clearSkyLongwave(int method, float vapourPressure, float airTemperature) {
    bool humid = ue_finite(vapourPressure) && vapourPressure >= 0.0;
    if (method == UE_LONGWAVE_SWINBANK) return vec2(ue_swinbankLongwave(airTemperature), 0.0);
    if (!humid) return vec2(ue_swinbankLongwave(airTemperature), 1.0);
    if (method == UE_LONGWAVE_BRUTSAERT) return vec2(ue_brutsaertLongwave(vapourPressure, airTemperature), 0.0);
    return vec2(ue_prataLongwave(vapourPressure, airTemperature), method == UE_LONGWAVE_PRATA ? 0.0 : 1.0);
}
// T_sky = (L↓/σ)^¼。C++ skyTemperature。
float ue_skyTemperature(float longwave) {
    if (!ue_finite(longwave) || !(longwave > 0.0)) return 0.0;
    return pow(longwave / UE_SIGMA, 0.25);
}
// 从等效天空温度按黑体关系还原下行长波。
float ue_skyLongwave(float skyTemperature) {
    float t = ue_finite(skyTemperature) ? max(skyTemperature, 0.0) : 0.0;
    return UE_SIGMA * (t * t * t * t);
}
// 2026-12-09 方法选项（决定 #5）：天空方向辐亮度（W m-2 sr-1），model = UE_SKY_*；airTemperature ≤ 0 表示未知。
// isotropic：L↓/π；angular：Unsworth & Monteith 1975，L = (L↓/π)[1 + (b/ε_h)(ln min(secθ, 10) − (1 − 0.01)/2)]，
// 半球积分 ∫L cosθ dΩ = L↓ 精确成立（推导见 C++ skyAngularRadiance）。C++ skyAngularRadiance。
float ue_skyAngularRadiance(float longwave, float cosTheta, int model, float airTemperature) {
    if (!ue_finite(longwave) || !(longwave > 0.0)) return 0.0;
    float isotropic = longwave / UE_PI;
    if (model != UE_SKY_ANGULAR || !ue_finite(cosTheta)) return isotropic;
    float muMin = 1.0 / UE_SKY_SECANT_MAX;
    float mu = clamp(cosTheta, muMin, 1.0);
    float emissivity = UE_UNSWORTH_A + 0.5 * UE_UNSWORTH_B;
    if (ue_finite(airTemperature) && airTemperature > 0.0)
        emissivity = longwave / (UE_SIGMA * airTemperature * airTemperature * airTemperature * airTemperature);
    emissivity = clamp(emissivity, UE_SKY_EMISSIVITY_MIN, 1.0);
    float mean = 0.5 * (1.0 - muMin * muMin);
    return isotropic * (1.0 + UE_UNSWORTH_B / emissivity * (-log(mu) - mean));
}
// 为未传入全部参数的调用方提供方向性天空辐亮度入口。
float ue_skyAngularRadiance(float longwave, float cosTheta, int model) {
    return ue_skyAngularRadiance(longwave, cosTheta, model, -1.0);
}

// --------------------------------------------------------------------------
// §1.13 Ball–Berry 辅助式与 §1.15 凝露
// --------------------------------------------------------------------------
float ue_saturationVapourPressure(float kelvin) {
    float c = kelvin - UE_KELVIN;
    return UE_TETENS_A * pow(10.0, UE_TETENS_B * c / (UE_TETENS_C + c));
}
// 按边界层和气孔导度加权空气与叶内水汽压。
float ue_leafSurfaceVapourPressure(float gb, float gs, float ea, float ei) {
    float b = max(gb, UE_CONDUCTANCE_MIN), s = max(gs, 0.0);
    return (b * max(ea, 0.0) + s * ei) / (b + s);
}
// 由环境 CO₂、同化量与边界层导度估算叶面 CO₂。
float ue_leafSurfaceCO2(float ca, float assimilation, float gb) {
    return max(ca - UE_BOUNDARY_CO2_RATIO * assimilation / max(gb, UE_CONDUCTANCE_MIN), UE_CS_MIN);
}
// 按净同化量、湿度和叶面 CO₂ 估计气孔导度。
float ue_ballBerryConductance(float assimilation, float cs, float rhs, float g0, float slope) {
    float base = max(g0, 0.0);
    if (!(assimilation > 0.0)) return base;
    return base + slope * assimilation * clamp(rhs, 0.0, 1.0) / max(cs, UE_CS_MIN);
}
// 与叶面湿度自洽的 gs（正根）。C++ ballBerryStomatalConductance。
float ue_bbStomatalConductance(float assimilation, float cs, float gb, float ea, float ei, float g0, float slope) {
    float base = max(g0, 0.0);
    if (!(assimilation > 0.0) || !ue_finite(assimilation)) return base;
    float k = slope * assimilation / max(cs, UE_CS_MIN);
    float b0 = max(gb, UE_CONDUCTANCE_MIN);
    float eiv = max(ei, UE_VAPOUR_MIN);
    float eav = max(ea, 0.0);
    if (!(eav < eiv)) return base + k;
    float b = b0 - base - k;
    float c = -b0 * (base + k * eav / eiv);
    float root = sqrt(max(b * b - 4.0 * c, 0.0));
    float gs = b > 0.0 ? -2.0 * c / (b + root) : (-b + root) / 2.0;
    return max(gs, base);
}
// 目标 Ci。C++ ballBerryCiTarget。
float ue_bbCiTarget(float assimilation, float ca, float gb, float ea, float ei, float g0, float slope, float ciMin) {
    float cs = ue_leafSurfaceCO2(ca, assimilation, gb);
    if (!(assimilation > 0.0)) {
        float base = max(g0, 0.0);
        return max(ciMin, base > 0.0 ? cs - UE_STOMATAL_CO2_RATIO * assimilation / base : cs);
    }
    float gs = ue_bbStomatalConductance(assimilation, cs, gb, ea, ei, g0, slope);
    return max(ciMin, cs - UE_STOMATAL_CO2_RATIO * assimilation / max(gs, UE_CONDUCTANCE_MIN));
}
// 二分一步：收敛返回 true，否则收窄 [lower, upper]。C++ ballBerryBisectUpdate。
// 调用方的循环（与 C++ ballBerrySolve 相同；A(Ci) 由各着色器自己的光合函数给出）：
//   if (!(A(ca) > 0)) { 闭合：ci = ca, gs = g0 }
//   float lower = ciMinFraction*ca, upper = ca, ci = upper;
//   for (int i = 0; i < UE_BB_MAX_ITERATIONS; ++i) {
//       ci = 0.5*(lower + upper);
//       float a = A(ci);
//       if (ue_bbBisectUpdate(ci, ue_bbCiTarget(a, ca, gb, ea, ei, g0, m, lower0), lower, upper)) break;
//   }
//   a = A(ci); cs = ue_leafSurfaceCO2(ca, a, gb); gs = ue_bbStomatalConductance(a, cs, gb, ea, ei, g0, m);
//   if (a > 0) gs = max(gs, 1.6*a/max(cs - ciMin, UE_CS_MIN));
bool ue_bbBisectUpdate(float ci, float target, inout float lower, inout float upper) {
    if (abs(ci - target) <= UE_BB_TOLERANCE || upper - lower <= UE_BB_TOLERANCE) return true;
    if (ci > target) upper = ci; else lower = ci;
    return false;
}
// 利用空气密度将摩尔导度换算为速度导度。
float ue_molarToVelocity(float molar, float density) { return molar * UE_MOLAR_MASS_AIR / max(density, 1.0e-6); }
// 将速度导度换算为摩尔导度，限制过低的空气密度。
float ue_velocityToMolar(float velocity, float density) { return velocity * max(density, 1.0e-6) / UE_MOLAR_MASS_AIR; }
// 凝露：ea ≥ es_surf 时绕过 rs。C++ vapourResistance。
float ue_vapourResistance(float ra, float rs, float ea, float esSurface) {
    if (ea >= esSurface) return max(ra, UE_RESISTANCE_MIN);
    return max(ra + max(rs, 0.0), UE_RESISTANCE_MIN);
}

#ifdef UE_FP64
// Ball–Berry 纯算术辅助式的 double 版（fe energy.comp 的 FP64 气孔求解用）。
double ue_leafSurfaceVapourPressure_d(double gb, double gs, double ea, double ei) {
    double b = max(gb, double(UE_CONDUCTANCE_MIN)), s = max(gs, 0.0lf);
    return (b * max(ea, 0.0lf) + s * ei) / (b + s);
}
// 在双精度气孔迭代中估算叶面 CO₂ 浓度。
double ue_leafSurfaceCO2_d(double ca, double assimilation, double gb) {
    return max(ca - 1.37lf * assimilation / max(gb, double(UE_CONDUCTANCE_MIN)), double(UE_CS_MIN));
}
// 用双精度求解叶面湿度与气孔导度的一致关系。
double ue_bbStomatalConductance_d(double assimilation, double cs, double gb, double ea, double ei, double g0, double slope) {
    double base = max(g0, 0.0lf);
    if (!(assimilation > 0.0lf) || isnan(assimilation) || isinf(assimilation)) return base;
    double k = slope * assimilation / max(cs, double(UE_CS_MIN));
    double b0 = max(gb, double(UE_CONDUCTANCE_MIN));
    double eiv = max(ei, double(UE_VAPOUR_MIN));
    double eav = max(ea, 0.0lf);
    if (!(eav < eiv)) return base + k;
    double b = b0 - base - k;
    double c = -b0 * (base + k * eav / eiv);
    double root = sqrt(max(b * b - 4.0lf * c, 0.0lf));
    double gs = b > 0.0lf ? -2.0lf * c / (b + root) : (-b + root) / 2.0lf;
    return max(gs, base);
}
// 从当前净同化量和气孔导度求双精度胞间 CO₂ 目标值。
double ue_bbCiTarget_d(double assimilation, double ca, double gb, double ea, double ei, double g0, double slope, double ciMin) {
    double cs = ue_leafSurfaceCO2_d(ca, assimilation, gb);
    if (!(assimilation > 0.0lf)) {
        double base = max(g0, 0.0lf);
        return max(ciMin, base > 0.0lf ? cs - 1.6lf * assimilation / base : cs);
    }
    double gs = ue_bbStomatalConductance_d(assimilation, cs, gb, ea, ei, g0, slope);
    return max(ciMin, cs - 1.6lf * assimilation / max(gs, double(UE_CONDUCTANCE_MIN)));
}
// 根据当前胞间浓度与目标值的相对位置收紧双精度二分区间。
bool ue_bbBisectUpdate_d(double ci, double target, inout double lower, inout double upper) {
    if (abs(ci - target) <= double(UE_BB_TOLERANCE) || upper - lower <= double(UE_BB_TOLERANCE)) return true;
    if (ci > target) upper = ci; else lower = ci;
    return false;
}
#endif

// --------------------------------------------------------------------------
// §1.14 Sellers、§1.16 Johansen、§1.18 室内边界、§1.19 Charnock
// --------------------------------------------------------------------------
float ue_sellersSoilResistance(float moisture, float saturatedMoisture) {
    float saturation = ue_finite(saturatedMoisture) ? max(saturatedMoisture, UE_SATURATION_MIN) : UE_SATURATION_MIN;
    float theta = ue_finite(moisture) ? moisture : 0.0;
    return exp(UE_SELLERS_A - UE_SELLERS_B * clamp(theta / saturation, 0.0, 1.0));
}
// 返回 vec2(导热率 W m-1 K-1, 体积热容 J m-3 K-1)。C++ johansenSoilThermal。
vec2 ue_johansenSoilThermal(float saturatedMoisture, float moisture) {
    float porosity = clamp(ue_finite(saturatedMoisture) ? saturatedMoisture : 0.45, UE_JOHANSEN_POROSITY_MIN, UE_JOHANSEN_POROSITY_MAX);
    float theta = ue_finite(moisture) ? clamp(moisture, 0.0, porosity) : 0.0;
    float bulk = (1.0 - porosity) * UE_SOIL_SOLID_DENSITY;
    float dry = (UE_JOHANSEN_DRY_A * bulk + UE_JOHANSEN_DRY_B) / (UE_SOIL_SOLID_DENSITY - UE_JOHANSEN_DRY_C * bulk);
    float saturated = pow(UE_SOIL_SOLID_CONDUCTIVITY, 1.0 - porosity) * pow(UE_WATER_CONDUCTIVITY, porosity);
    float saturation = theta / porosity;
    float kersten = saturation > UE_KERSTEN_THRESHOLD ? clamp(UE_KERSTEN_SLOPE * log2(saturation) * 0.30102999566398120 + 1.0, 0.0, 1.0) : 0.0;
    return vec2(dry + kersten * (saturated - dry), (1.0 - porosity) * UE_SOIL_SOLID_CAPACITY + theta * UE_WATER_CAPACITY);
}
// 用内表面与室内温差计算边界换热通量。
float ue_indoorSurfaceFlux(float innerSurfaceTemperature, float indoorTemperature) {
    return UE_INDOOR_CONVECTION * (innerSurfaceTemperature - indoorTemperature);
}
// 合并风浪与黏性项，求水面的动量粗糙度。
float ue_charnockRoughness(float ustar, float viscosity) {
    float u = ue_finite(ustar) ? max(ustar, UE_USTAR_MIN) : UE_USTAR_MIN;
    float nu = (ue_finite(viscosity) && viscosity > 0.0) ? viscosity : ue_airKinematicViscosity(-1.0, -1.0);
    return UE_CHARNOCK_ALPHA * u * u / UE_GRAVITY + UE_CHARNOCK_SMOOTH * nu / u;
}
// 返回 vec2(u*, z0m)。C++ charnockSolve。
vec2 ue_charnockSolve(float wind, float zMinusD, float inverseObukhov, float viscosity) {
    float z0 = UE_CHARNOCK_START_Z0;
    float ustar = ue_frictionVelocity(wind, zMinusD, z0, inverseObukhov);
    for (int i = 0; i < UE_CHARNOCK_ITERATIONS; ++i) {
        ustar = ue_frictionVelocity(wind, zMinusD, z0, inverseObukhov);
        z0 = ue_charnockRoughness(ustar, viscosity);
    }
    return vec2(ustar, z0);
}

#endif // UE_UNIFIED_EXCHANGE_GLSL
