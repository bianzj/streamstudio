// ==========================================================================
// 文件：constants.h
// 功能：STREAM 物理核心共用的常数与输入有效性判据
// 主要内容：
//   1. 数学常数（kPi、角度转弧度 kRad）
//   2. 空气与水的物性（密度、比热、摩尔质量、气体常数）、重力、von Kármán 常数
//   3. Stefan–Boltzmann 常数（EB、辐射度、热红外成像与气象强迫的长波共用同一值）
//   4. LAI 有效范围（kMaxLai、validLai）与光谱网格尺寸
// 约定：单位见各常数行尾注释；温度 K，通量 W m-2，角度除非注明为弧度（kRad 换算）
//       数据流中均以度传递
// ==========================================================================

#pragma once

#include <cmath>

namespace stream {

// 模块：数学常数与几何缺省。kRad 取 0.01745329（比 π/180 略短），为与原有内核
//       逐位一致而保留，不要改成精确值（与 π/180 = 0.0174532925 的相对差约 1.4e-8，对角度换算无实际影响）。
constexpr double kPi = 3.14159265358979323846;
constexpr double kRad = 0.01745329;          // degrees to radians, same rounding as the original kernels
// 叶片投影系数 G：TiRT 标准闭合（节点容量 4τ = 2G·LAI）按球面叶倾角推导，G = 0.5。2026-12-08 起所有辐射内核
// （canopy / radiosity / structured_canopy / pixeleb shortwave / cone_energy / urban_energy）只用这一处定义；
// 地类表 canopy.leafProjection 写其他值时 image.cpp 警告并仍按 0.5 计算。
constexpr double kLeafProjection = 0.5;
constexpr float kDefaultLeafProjection = static_cast<float>(kLeafProjection);
// 2026-12-08 参数统一：不知道地类时的热点参数回退值（与 types.h、classes.cpp 回退、Python 一致）；知道地类时用地类值。
constexpr double kDefaultHotspot = 0.2;

// 模块：空气/水物性与基本物理常数（固定值，单位见行尾）。
constexpr double kAirDensity = 1.2047;       // kg m-3
constexpr double kAirHeatCapacity = 1004.0;  // J kg-1 K-1
constexpr double kMolarMassAir = 28.96;      // g mol-1
constexpr double kMolarMassWater = 18.0;     // g mol-1
constexpr double kStefanBoltzmann = 5.670374419e-8; // W m-2 K-4 (CODATA 2018; FIX 2026-11-24 T1: one value for EB, radiosity, TIR view and forcing)
constexpr double kVonKarman = 0.4;
constexpr double kGravity = 9.80665;
constexpr double kDryAirGasConstant = 287.05;
constexpr double kKelvin = 273.15;
// 2026-11-28 stream-engine / STREAM 统一（与 models/histream/src/base/physical_constants.h 保持一致）：
// 水汽压 → 比湿的分子量比 ε，以及 PAR 光量子换算 N_A·h·c（CODATA 2018 精确值，J nm µmol-1）。
constexpr double kVaporMassRatio = kMolarMassWater / kMolarMassAir;
constexpr double kPhotonDivisor = 119.626565638697;

// 模块：LAI 有效范围。有效 = 有限、>= 0 且 <= kMaxLai；超出的（含 nodata、负值）按无效输入处理。
// FIX(2026-11-24 M1): largest LAI accepted as valid input (m2 m-2). The former 100 let packed-integer fill codes
// (e.g. MODIS LAI 249-254 x 0.1 = 24.9-25.4 when the file does not declare nodata) through as real canopies.
// nodata, negative and larger values are invalid; LAI = 0 (bare ground) stays valid.
constexpr double kMaxLai = 20.0;
// 只接受从零到模型上限之间的有限叶面积指数。
inline bool validLai(double lai) { return std::isfinite(lai) && lai >= 0.0 && lai <= kMaxLai; }

// 模块：光学光谱网格。
//   - kSpectralCount = 2001：optipar_new.csv 与 EB 短波积分网格（400–2400 nm，1 nm 间隔）；
//   - kOpticalSpectralCount = 2101：多光谱 / 高光谱光学成像网格（400–2500 nm，1 nm 间隔）；
//   - kMaxOpticalBands = 512：高光谱波段数上限（覆盖 EnMAP 224、PRISMA 239、GF-5 330 等）。
constexpr int kSpectralCount = 2001;         // 400-2400 nm at 1 nm (optipar_new.csv / EB shortwave)
constexpr int kOpticalSpectralCount = 2101;  // 400-2500 nm at 1 nm (multispectral / hyperspectral imaging)
constexpr int kFirstWavelength = 400;
constexpr int kLastOpticalWavelength = 2500;
constexpr int kMaxOpticalBands = 512;
constexpr int kMaxThermalBands = 64;

}  // namespace stream
