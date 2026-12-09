// ==========================================================================
// 文件：physical_constants.h
// 功能：stream-engine 各模式（FacetEB、VoxelEB 及其 CPU 参考路径）共用的物理常数，header-only。
// 统一约定（2026-11-28，stream-engine / STREAM 统一）：
//   1. 基本物理常数取 CODATA 2018（σ、N_A·h·c）与标准重力 9.80665；
//   2. 材料与经验常数取 SCOPE / TiRT 的值（cp、M_air、M_H2O、R_d），STREAM 已与之对齐；
//   3. 着色器里的同名常数（shader/global.glsl、shader/faceteb/energy.comp、energy_math.glsl）
//      与 STREAM 的 models/stream/physics/constants.h 必须与本文件保持一致。
// 数值、来源与三个引擎的对照：C:\work\streamsim\diffinv\settings\defaults.toml（common / hs 段）。
// ==========================================================================

#pragma once

namespace physconst {

inline constexpr double kStefanBoltzmann = 5.670374419e-8;   // W m-2 K-4, CODATA 2018
inline constexpr double kGravity = 9.80665;                  // m s-2, standard gravity
inline constexpr double kVonKarman = 0.4;
inline constexpr double kAirHeatCapacity = 1004.0;           // J kg-1 K-1, dry air (SCOPE / TiRT)
inline constexpr double kDryAirGasConstant = 287.05;         // J kg-1 K-1
inline constexpr double kMolarMassAir = 28.96;               // g mol-1 (SCOPE)
inline constexpr double kMolarMassWater = 18.0;              // g mol-1 (SCOPE)
inline constexpr double kVaporMassRatio = kMolarMassWater / kMolarMassAir;  // vapour pressure -> specific humidity
// W m-2 x wavelength [nm] / kPhotonDivisor = umol photons m-2 s-1; N_A h c with the exact CODATA 2018 values.
inline constexpr double kPhotonDivisor = 119.626565638697;
// 2026-12-08 参数统一：ln10 用精确值，取代各处的 2.3026 近似。
inline constexpr double kLn10 = 2.302585092994046;
inline constexpr double kHalfPi = 1.5707963267948966;        // ψm 中的 π/2（取代 1.557963）

}  // namespace physconst
