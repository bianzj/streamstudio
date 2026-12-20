# 公式统一 第 1 阶段：共用公式库 报告（2026-12-08）

依据：`formula-spec.md` §0、§1。只新增文件，另外给 `defaults.toml` 加了一节。**没有改动任何现有引擎或 Python 的计算逻辑，也没有改 CMake 或着色器列表**（原因见 §4）。

## 1. 交付文件

| 文件 | 说明 |
|---|---|
| `models/engine/shared/physics/unified_exchange.h`（1040 行） | C++ header-only，`namespace stream::unified`。仅依赖 `shared/imaging/physics/dual.h` 和 std。可按 C++17（stream-engine）和 C++20（stream_pixel）编译，`/W4 /permissive-` 下无警告 |
| `models/engine/shared/shader/histream/unified_exchange.glsl`（549 行） | GLSL 版，前缀 `ue_` / `UE_`，带 include guard。不依赖 global.glsl |
| `python/stream-jax/streamjax/physics/unified_exchange.py`（836 行）、`streamjax/physics/__init__.py` | 用 numpy 实现，JAX 可选。常数从 TOML 读取 |
| `python/stream-jax/settings/defaults.toml` 第 129–259 行 `[common.param.unified]` | 新增 110 个键，是唯一改动的现有文件。`engine_settings.py check` 通过（OK） |
| `models/engine/tests/unified/gen_unified_exchange_vectors.py` | 生成测试向量，并核对 C++ constexpr、GLSL `UE_*` 与 TOML 是否一致 |
| `models/engine/tests/unified/unified_exchange_vectors.txt` | 324 行，覆盖 56 个函数，共 439 个输出值 |
| `models/engine/tests/unified/unified_exchange_check.cpp`、`build-check.ps1` | C++ 检查程序。直接用 MSVC 编译，不链接 GDAL |

## 2. 函数清单（C++ / GLSL / Python 对照）

C++ 函数全部是模板，参数可以混合传 `double` 和 `Ad`；只要有一个参数是 `Dual<N>`，结果就是 `Dual<N>`（类型提升为 `unified::Scalar<...>`）。只传 double 时就是普通的 double 函数。GLSL 一栏为“—”表示规范 §1 没要求着色器提供。下表“行”指 `unified_exchange.h` 的行号。

| 规范 | C++（行） | GLSL | Python | 说明 |
|---|---|---|---|---|
| §1.1 | `zeta(zMinusD, invL)` (225) | `ue_zeta` | `zeta` | ζ 夹到 [−5, 1]；输入非有限时返回 0 |
| | `psim(ζ)` (235) / `psih(ζ)` (248) / `phih(ζ)` (261) | `ue_psim/psih/phih` | `psim/psih/phih` | 不稳定用 Paulson，稳定用 −5ζ。函数内部会再夹一次 ζ |
| | `inverseObukhov(H, ρ, T, u*, z−d)` (274) | `ue_inverseObukhov` | `inverse_obukhov` | 做法同 fe：先把 ζ 夹到范围内，再换回 1/L |
| §1.2 | `phstar(z, zr, d, invL)` (292) | `ue_phstar` | `phstar` | 照搬 st 原式，ζ = z·(1/L)，z 是离地高度 |
| | `roughnessSublayerResistance(u*, zr, hc, d, invL)` (307) | `ue_roughnessSublayerResistance` | `roughness_sublayer_resistance` | rar，st 原式 |
| | `canopyTopKh(u*, zr, hc, d, invL)` (321) | `ue_canopyTopKh` | `canopy_top_kh` | 不稳定乘 √(1−16ζh)，稳定除以 (1+5ζh) |
| §1.3 | `convectiveVelocity(H, ρ, T[, zi=1000])` (339) | `ue_convectiveVelocity` | `convective_velocity` | Deardorff w*；H ≤ 0 时为 0 |
| | `effectiveWind(U, w*)` (350) | `ue_effectiveWind` | `effective_wind` | √(max(U, 0.05)² + w*²) |
| §1.4 | `airKinematicViscosity(T, p[Pa])` (363) | `ue_airKinematicViscosity` | `air_kinematic_viscosity` | **p 的单位是 Pa**；输入无效时取 15 °C、101325 Pa 的值 |
| | `kbYang2008(z0m, u*, H, ρ, ν)` (383) | `ue_kbYang2008` | `kb_yang2008` | 适用于裸土、冰雪 |
| | `kbKanda2007(z0m, u*, ν)` (397) | `ue_kbKanda2007` | `kb_kanda2007` | 适用于不透水面、城市 |
| | `kbBrutsaertSmooth(z0m, u*, ν)` (408) | `ue_kbBrutsaertSmooth` | `kb_brutsaert_smooth` | 适用于水面 |
| | `heatRoughnessKb(scheme, z0m, u*, H, ρ, ν, override=0)` (421) | `ue_heatRoughnessKb` | `heat_roughness_kb` | override > 0 时直接用 override（对应规范 §4 的显式覆盖）。scheme 取 `kKbYang2008=0`、`kKbKanda2007=1`、`kKbBrutsaertSmooth=2` |
| | `heatRoughness(z0m, kB)` (433) | `ue_heatRoughness` | `heat_roughness` | z0h = z0m·e^(−kB) |
| §1.5 | `frictionVelocity(U, z−d, z0m, invL)` (445) | `ue_frictionVelocity` | `friction_velocity` | 保护值与 bulk 相同 |
| | `windAtHeight(Uref, zref−d, z−d, z0, invL)` (458) | `ue_windAtHeight` | `wind_at_height` | 带 ψm 的对数廓线换算（fe 换到面心高度、屋顶风都用它） |
| | `bulkResistance(z−d, z0m, kB, U_eff, invL)` (476) | `ue_bulkResistance` | `bulk_resistance` | 与 st energy.cpp 同式 |
| §1.6 | `frontalAreaIndex(n, W, L, h)` (495) | `ue_frontalAreaIndex` | `frontal_area_index` | λf = n·h·(W+L)/2；输入无效返回 −1 |
| | `macdonaldDisplacement(h, λp)` (504) / `macdonaldRoughness(h, λp, λf)` (515) | `ue_macdonald*` | `macdonald_*` | λf < 0 时取 λp；z0 夹到 [0.01, 5] m |
| | `roofWind(U, zref, h, d, z0, invL)` (530) / `massonCanyonWind(U, zref, h, W, d, z0, invL)` (540) | `ue_roofWind` / `ue_massonCanyonWind` | `roof_wind` / `masson_canyon_wind` | U_can = (2/π)·e^(−h/4W)·U_top |
| §1.7 | `tarpNaturalConvection(ΔT, cosΣ)` (557) | `ue_tarpNaturalConvection` | `tarp_natural_convection` | ΔT = T_surf − T_air；cosΣ 取值：屋面朝上 1，立面 0，朝下 −1 |
| | `doe2ForcedTerm(V, exposure)` (571) / `doe2Convection(ΔT, cosΣ, V, R_f=1.52, exposure=Average)` (583) | `ue_doe2*`（GLSL 要求 R_f 和 exposure 都必须给） | `doe2_*` | exposure：`kExposureWindward=0`、`Leeward=1`、`Average=2`；R_f 常数为 `kRoughness*` |
| §1.8 | `cylinderNusselt(Re, Pr)` (603) / `cylinderConvection(V, D, ν)` (615) | `ue_cylinder*` | `cylinder_*` | D ≤ 0 时取 0.1 m |
| §1.9 | `leafBoundaryResistance(w, u)` (630) / `canopyLeafBoundaryResistance(w, u, LAI)` (640) | 同名 `ue_*` | `leaf_boundary_resistance` / `canopy_leaf_boundary_resistance` | 70√(w/u)，不要再乘 2 |
| §1.10 | `soilPathResistance(above, rws, rbs)` (649)、`leafPathResistanceGround(above, LAI, w, u)` (657)、`leafPathResistancePerLeaf(above, LAI, w, u)` (666) | 同名 `ue_*` | `soil_path_resistance` 等 | 按地面面积计 / 按单片叶面积计 = LAI·above + 70√(w/u) |
| §1.11 | `prataEmissivity`/`prataLongwave(e, T)` (678/688)、`swinbankLongwave(T)` (697)、`clearSkyLongwave(e, T)` (707)、`skyTemperature(L)` (716)、`skyLongwave(Tsky)` (725) | 同名 `ue_*` | `prata_*`、`swinbank_longwave`、`clear_sky_longwave`、`sky_temperature`、`sky_longwave` | e < 0 表示缺测，此时改用 Swinbank |
| §1.13 | `saturationVapourPressure(K)` (737)、`leafSurfaceVapourPressure(gb, gs, ea, ei)` (746)、`leafSurfaceCO2(Ca, A, gb)` (755)、`ballBerryConductance(A, Cs, RH, g0, m)` (763)、`ballBerryStomatalConductance(A, Cs, gb, ea, ei, g0, m)` (775)、`ballBerryCiTarget(A, Ca, gb, ea, ei, g0, m, Ci_min)` (796)、`ballBerryBisectUpdate(ci, target, lo, hi)` (811)、`ballBerrySolve(assim, BallBerryParams<T>)` (848)、`molarToVelocity`/`velocityToMolar`、`vapourResistance(ra, rs, ea, es_surf)`（§15 凝露） | 除 Solve 外同名 `ue_*`，另有 `ue_bbBisectUpdate`；`#define UE_FP64` 后提供 double 版 `ue_*_d` | `ball_berry_*`、`ball_berry_solve(assim, ...)` 等 | 见 §3.3 |
| §1.14 | `sellersSoilResistance(θ, θs)` (928) | `ue_sellersSoilResistance` | `sellers_soil_resistance` | 不对 θ < 0.03 截断 |
| §1.16 | `johansenSoilThermal(θs, θ)` → `SoilThermal{conductivity, volumetricCapacity}` (950) | `ue_johansenSoilThermal` → `vec2` | `johansen_soil_thermal` → `(k, C)` | 水的体积热容取 4.186e6 |
| §1.17 | `soilColumnLayers()` (973) | — | `soil_column_layers()` | 共 17 层，层厚 0.01, 0.013, … 0.5119, 0.8153 m，合计 3 m |
| §1.18 | 常数 `kIndoorConvection=7.69`、`kIndoorTemperature=297.15`，`indoorSurfaceFlux(Ts, Ti)` (999) | `UE_INDOOR_*`、`ue_indoorSurfaceFlux` | `indoor_surface_flux` | |
| §1.19 | `charnockRoughness(u*, ν)` (1010)、`charnockSolve(U, z−d, invL, ν)` (1026) | `ue_charnockRoughness`、`ue_charnockSolve`（返回 vec2） | `charnock_roughness`、`charnock_solve` | 从 z0 = 1e-4 起做 8 次不动点迭代 |
| 工具 | `Scalar<...>`、`val(x)`、`finite(x)`、`allFinite(...)` | `ue_finite`、`ue_cbrt` | `HAVE_JAX`、`C`、`load_constants(settings)` | |

常数：C++ 的 constexpr 集中在头文件第 0 节，每个都注了文献；GLSL 对应 `UE_*`；Python 对应 `C.<snake_case>`，来自 `[common.param.unified]`。生成脚本会逐个核对三处数值（C++ 110 个，GLSL 107 个，缺的 3 个是土柱网格常数，GLSL 不需要）。

## 3. 第 2 阶段集成说明

### 3.1 st（PixelEB，Ad）

```cpp
#include "../shared/physics/unified_exchange.h"
namespace ue = stream::unified;
// energy.cpp aerodynamicResistances：w* 与有效风速
const double wstar = ue::convectiveVelocity(sceneSensible, density, forcing.ta);
const double wind0 = ue::effectiveWind(std::max({forcing.wind, surface.aero.minWindSpeed}), wstar);
// 冠层（T 为 Ad）：u*、Kh、rar
const T ustar = ue::frictionVelocity(T(wind0), z - displacement, roughness, invL);
const T kh = ue::canopyTopKh(ustar, zr, hc, displacement, invL);
const T rar = ue::roughnessSublayerResistance(ustar, zr, hc, displacement, invL);
result.leaf = ue::leafPathResistanceGround(above, lai, surface.leafWidth, windLeaf);
result.soil = ue::soilPathResistance(above, soilProfile, surface.aero.soilBoundary);
// 裸土：kB⁻¹（Yang），并保留覆盖
const double nu = ue::airKinematicViscosity(forcing.ta, forcing.p * 100.0);   // hPa → Pa
const double kb = ue::heatRoughnessKb(ue::kKbYang2008, 0.01, ustar, sceneSensible, density, nu,
                                      overrideKb /* energy.heatRoughnessKb 或地类覆盖，>0 才生效 */);
const double ra = ue::bulkResistance(z, 0.01, kb, wind0, invL);
// 土壤阻抗与热物性（Ad）
const T rss = ue::sellersSoilResistance(moisture, surface.ground.saturatedMoisture);
const auto th = ue::johansenSoilThermal(surface.ground.saturatedMoisture, moisture);  // th.conductivity / th.volumetricCapacity
```

城市（urban_energy.cpp）：λp → `macdonaldDisplacement`；`frontalAreaIndex(density, W, L, h)` → `macdonaldRoughness(h, λp, λf)`；`roofWind`/`massonCanyonWind` 代替现有 uh/uCan；路面用 `bulkResistance` 配 `kbKanda2007`；墙和屋面用 `doe2Convection(Tsurf−Ta, cosΣ, V, kRoughnessMediumRough)`；墙体内表面用 Robin 边界 `kIndoorConvection`。`urban_energy.cpp:213-251` 里自带的 `Stability`/`bulkResistance` 删除，改为调用本库。

### 3.2 fe / ve（CPU double，GPU 用 GLSL）

- fe `energyphysics.h`：psiM/psiH/phiH 换成 `ue::psim/psih/phih`；φH 积分与 rar 换成 st 形式的 `roughnessSublayerResistance`、`canopyTopKh`（规范 §2 指定 st 形式）；删除 `(LAI+1)`，叶片用 `leafPathResistancePerLeaf`，土壤用 `soilPathResistance`；删除 Kondo–Ishida，改为 `effectiveWind(U, convectiveVelocity(...))`；`inverseObukhov` 直接调用 `ue::inverseObukhov`。
- 着色器：`#include "../unified_exchange.glsl"`（见 §4），例如 `ue_bulkResistance(z, 0.01, ue_heatRoughnessKb(UE_KB_YANG2008, ...), ue_effectiveWind(u, wstar), invL)`。墙、屋面、物体用 `ue_doe2Convection(dT, cosTilt, V, UE_ROUGHNESS_MEDIUM_ROUGH, UE_EXPOSURE_AVERAGE)`；枝干用 `ue_cylinderConvection`；水面用 `ue_charnockSolve` 加 `ue_kbBrutsaertSmooth`，再接 `ue_bulkResistance`。
- 天空：`ue_clearSkyLongwave(e or −1, Ta)` → `ue_skyTemperature(L)`。删除 250 K 回退和程序化角度项。

### 3.3 Ball–Berry（三处共用接口）

C++（st 用 Ad，fe/ve CPU 用 double）：

```cpp
ue::BallBerryParams<T> p;
p.ca = co2ppm; p.gb = gbMol; p.ea = ea; p.ei = ue::saturationVapourPressure(Tl);
p.g0 = g0; p.slope = m; p.ciMinFraction = c4 ? 0.1 : 0.3;
auto A = [&](const T& ciPpm) -> T { return collatzNetAssimilation(ciPpm, ...); };  // 调用方的光合函数，µmol m-2 s-1
const auto r = ue::ballBerrySolve(A, p);   // r.ci, r.cs, r.gs (mol m-2 s-1), r.a, r.es, r.rhs, r.iterations, r.converged, r.closed
const T rs = 1.0 / ue::molarToVelocity(r.gs, density);   // s m-1（调用方再按引擎现行 [1, 625000] 限幅）
```

- 算法：如果 A(Ca) ≤ 0，判为闭合，gs = g0。否则在 [Ci_min, Ca] 上对 Ci 二分，最多 24 次，容差 0.01 ppm（与 fe 相同）。每一步的目标 Ci = max(Ci_min, Cs − 1.6A/gs)，其中 Cs = Ca − 1.37A/gb，gs 是与叶面湿度自洽的二次方程正根，即 gs² + (gb − g0 − k)gs − gb(g0 + k·ea/ei) = 0，k = mA/Cs。收敛后施加 fe 现行下限 gs ≥ 1.6A/(Cs − Ci_min)。
- Ad：二分只用值。收敛点按隐函数定理传导数，∂F/∂Ci 用中心差分，值与 double 版逐位相同。检查程序中 dgs/dVcmax、dgs/dea 与差分一致（容差 1e-4）。
- GLSL 没有回调，调用方写循环，每步调用 `ue_bbCiTarget(...)` 和 `ue_bbBisectUpdate(ci, target, lower, upper)`。循环模板写在 unified_exchange.glsl 的 Ball–Berry 一节注释里；fe 着色器（FP64）先 `#define UE_FP64`，再用 `ue_bbCiTarget_d` / `ue_bbBisectUpdate_d`。
- Python：`ball_berry_solve(assim, ca, gb, ea, ei, g0, slope, ci_min_fraction)`，assim 接受数组，向量化二分。JAX 下同样做隐函数导数。
- 凝露（§15）：`vapourResistance(ra, rs, ea, es_surface)`，ea ≥ es 时只用 ra。

### 3.4 Python

```python
from streamjax.physics import unified_exchange as ue
ra = ue.bulk_resistance(z, 0.01, ue.kb_yang2008(0.01, us, H, rho, nu), ue.effective_wind(U, ue.convective_velocity(H, rho, Ta)), inv_l)
```

传入 jax 数组时自动用 `jax.numpy`（先开 `jax_enable_x64`）；未安装 JAX 时用 numpy。`load_constants(settings)` 可换用户 settings；模块级 `C` 默认来自 `default_settings("st")`，common 层对三个引擎都一样。

## 4. GLSL include 方式（已核实，构建清单不用改）

- `cmake/stage-histream-shaders.cmake` 把 `shared/shader/histream/*`（GLOB_RECURSE，带 CONFIGURE_DEPENDS）复制到暂存根目录，`faceteb/shader/*`、`voxeleb/shader/*` 复制到 `faceteb/`、`voxeleb/` 子目录。glslc 按“相对包含文件”解析 include（现有着色器就是这样写 `#include "../global.glsl"`）。
- 所以 fe 和 ve 都写 `#include "../unified_exchange.glsl"`，需要 `GL_GOOGLE_include_directive`（两边已启用）。新文件会被 glob 自动暂存，也会进入 `HISTREAM_SHARED_SHADER_DEPENDENCIES`，**不用改 CMake**；重新 configure 后生效（因为有 CONFIGURE_DEPENDS）。
- 编译检查：用 VulkanSDK 1.3.275 的 glslc（`--target-env=vulkan1.2`，与构建相同），在临时暂存目录里检查，已全部通过：
  - 一个只 include 本文件并调用全部 `ue_*` 的测试着色器：FP32 版和 `UE_FP64` 版分别放在 faceteb 和 voxeleb 子目录下编译。FP32 版的 SPIR-V 只含 `Capability Shader`，没有引入 Float64。
  - 在真实着色器的临时副本里加入本 include 后编译：voxeleb `aeresist.comp`（中性和 `-DVOXELEB_MOST` 两种）、`evapo.comp`、`budget.comp -DVOXELEB_MOST`、`biochemical.comp`、`voxelrad_image.comp`，以及 faceteb `energy.comp`（加 `UE_FP64`）。原文件和加 include 后都是 exit 0，没有与 global.glsl、functions.glsl 的宏或函数重名。临时目录已删除，源文件未改。

## 5. 测试结果

- `powershell -File models/engine/tests/unified/build-check.ps1`（MSVC，`/std:c++17 /W4 /permissive-`）的结果：

  ```
  vectors: 324 lines, 439 values, 56 functions, 0 failures (relative tolerance 1.0e-12; 0 values passed only via the 1e-13 absolute floor); worst relative difference 0.000e+00
  Ad checks: 29, failures 0
  ```

  C++ 与 Python（numpy）逐位一致。29 项 Ad 检查都满足两条：值与 double 版逐位相同，导数与中心差分一致。
- `/std:c++20 /Zs` 语法检查通过。
- 向量覆盖了任务要求的边界：ζ 超限（−20、3、±inf）、u* 极小（1e-6）、H < 0 和 H = 0、λp = 0/0.2/0.3/0.5/1.2（超限）、ΔT = 0、V = 0、NaN 输入、D ≤ 0、θs = 0、LAI = 0、ea ≥ ei（叶面饱和）、g0 = 0、A ≤ 0（闭合）、Cs 被下限截断等。
- 数值与文献调研一致：DOE-2 立面 ΔT = 10 K 时迎风 2.84/8.67/19.73（U = 0/2/5），背风 7.85/13.72；Macdonald d/h = 0.406/0.552/0.762，z0/h = 0.133/0.109/0.053（λp = 0.2/0.3/0.5）；Kanda 在 z0 = 1、u* = 0.4 时得 14.6；Yang 在示例工况得 4.48；圆柱 h = 34.5/16.4/10.4（D = 0.02/0.1/0.3）；Prata 在 e = 15 hPa、293 K 时得 339 W m⁻²。
- `engine_settings.py check` 结果为 OK；py_compile 通过。本机没有 pytest 和 JAX，未运行 stream-jax 全部测试，也**未实测 JAX 分支**（只在 numpy 下验证）。
- 重新生成向量：`python models/engine/tests/unified/gen_unified_exchange_vectors.py`。它先核对三处常数，不一致时返回 1。

## 6. soilwat（BSM 湿土）共享方案（规范 §1.12，本阶段不复制实现）

- 现状：`shared/imaging/physics/optics.cpp` 里的 `stream::bsm(const OptCoeff&, const SoilOptics&, float, std::vector<float>&)` 编译在 `stream_pixel` 静态库中（`cmake/stream/CMakeLists.txt:10-42`，C++20，PRIVATE 链接 GDAL/NetCDF）。stream-engine 只在 `if (TARGET stream_pixel)` 成立时才链接它（`cmake/histream/CMakeLists.txt:26-29`），不能当作 fe/ve 的必然依赖。它的参数类型 `OptCoeff`/`SoilOptics` 来自 `shared/imaging/physics/types.h`，而 fe/ve 的 `shared/histream/compo.cpp` 用的是 histream 自己的 `bsmCoeff`（`gsv1_`、`kw_`、`nw_`）和 `bsm.SMC`。所以 compo.cpp **不能直接调用** `stream::bsm`：链接上不保证有这个目标，类型也不同。
- 推荐接法：两边都已链接 `engine_leaf_optics`（`CMakeLists.txt:21`，`shared/optics/*`，C++17；stream_pixel 和 stream-engine 都链接它，optics.cpp 也已经 include 了 `../../optics/leaf_optics.h`）。
  1. 新建 `shared/optics/bsm_soil.h`（header-only 或 .h/.cpp 放进 `engine_leaf_optics`），提供逐波长内核：
     `float soilwatReflectance(float rdry, float kw, float nw, float smc)`。内容是 optics.cpp:82-105 的 rbac/p/Rw、mu 与 k = 1..6 水膜 Poisson 混合，原样搬过去；另加一个 `float normalizeSoilMoisture(float smc)`，大于 1 时按百分数处理，再夹到 [0.05, 0.55]。
  2. `optics.cpp::bsm` 改为在循环里调用它（结果逐位不变，可用 tirt-parity 验证）。`compo.cpp:470-519` 删除旧闭式（单程 tw、Radd），改为调用同一函数，SMC 先经 `normalizeSoilMoisture`。
  3. 如果放 .cpp，要在根 `CMakeLists.txt:21` 的 `add_library(engine_leaf_optics ...)` 里加这个文件（一行）；用 header-only 则不用改构建清单。
  4. Python `streamjax/optics/soil.py` 已经镜像 soilwat，只需把 hs 变体指向同一实现。

## 7. 核实的文献系数与出处（web 内容为外部数据）

| 关系 | 系数 | 出处 / 核实情况 |
|---|---|---|
| Yang et al. 2008 | z0h = (70ν/u*)exp(−β u*^½ |T*|^¼)，**β = 7.2**（SI：u* m s⁻¹、T* K，所以 β 的单位是 s^½ m^-½ K^-¼）；Re_c = 70；2002 年原文 β = 10 | CCPP/Noah-MP 源码注释 “beta was originally = 10 (2002 paper) but was revised to 7.2 (in 2008 paper)… ht = renc*visc/ustar, renc = 70”（[CCPP SciDoc yang_2008](https://dtcenter.ucar.edu/GMTB/v6.0.0/sci_doc/group__mynn__sfc_ga88e66f3d997ca4200b1063c3186e5109.html)，[module_sf_noahmplsm.F90](https://raw.githubusercontent.com/ufs-community/ccpp-physics/2a50cccd916cceafaf031f4cd14f2ecef277be8f/physics/SFC_Models/Land/Noahmp/module_sf_noahmplsm.F90)）。JAMC 原文 PDF 未取到；适用的 z0m 下限没有核到，仍未决 |
| Brutsaert 光滑面（水面） | z0h = 30(ν/u*)·exp(−13.6κPr^⅔)，κ = 0.4、Pr = 0.71，即 z0h ≈ 0.395ν/u*；适用 z0+ < 0.13。粗面（z0+ > 2）为 7.4z0·exp(−7.3κRe*^¼Pr^½)，两者之间按权重过渡 | Brutsaert (1975, JAS 32:2029)、Brutsaert & Chan (1977)、Brutsaert (1982) 的二手转引：筑波大学 ERC 报告式 (19)–(21)（[PDF](https://www.ied.tsukuba.ac.jp/wordpress/wp-content/uploads/pdf_papers/ercbull20/2055.pdf)）。WRF sfclay 用的是同一理论的粗面形式 0.40(7.3Re*^¼√0.71 − 5)（[module_sf_sfclay.F](https://raw.githubusercontent.com/DOI-USGS/COAWST/main/WRF/phys/module_sf_sfclay.F)）。原书未取到，系数 30/13.6 由两处二手材料和数值 0.395 交叉印证 |
| Kanda 2007 | 1.29Re*^¼ − 2 | 沿用 formula-literature.md §3(b) |
| Macdonald 1998 | A = 4.43、β = 1.0、C_D = 1.2（交错阵列） | 沿用 formula-literature.md §2(a) |
| DOE-2 / TARP / R_f | 3.26/0.89、3.55/0.617；1.31、9.482/7.238、1.810/1.382；R_f = 2.17…1.00 | EnergyPlus 工程参考，沿用 formula-literature.md §1；TARP 分支判据按 EnergyPlus `CalcASHRAETARPNatural`（ΔT·cosΣ 同号为不稳定）。cosΣ = 0 时两式都连续趋于约 1.31 |
| Churchill–Bernstein | 0.3、0.62、0.4、282000、⅝、⅘ | 沿用 formula-literature.md §1(f) |
| Prata 1996 | ξ = 46.5e/T，ε = 1 − (1+ξ)exp(−√(1.2+3ξ)) | 规范 §11（e 单位 hPa、T 单位 K，ξ 单位 cm） |
| ISO 6946 | Rsi = 0.13 m²K/W，h_in = 7.69 | 规范 §18 |

## 8. 与现行引擎代码的差别（第 2 阶段替换时会出现的数值变化）

1. **稳定侧限幅**：st 现行的 `stableInverse = min(1/L, 1/zref)` 改为统一的 ζ ∈ [−5, 1]。不稳定侧原来不限幅，现在夹到 −5（规范 §1.1）。`phstar` 仍按 st 的写法用离地高度 z 计算 ζ。
2. **bulkResistance 保护值**：z0m 下限从 1e-4 放宽到 1e-5，因为水面 Charnock z0 只有约 1e-5，原下限会使水面阻抗偏大。st 陆地 z0 = 0.01，不受影响。另外两个对数项各设下限 0.1（取自 fe），防止强不稳定时对数项变号；st 原来没有这一保护。
3. **frictionVelocity**：保护值与 bulk 统一（z − d ≥ 1.01、z0 ≤ (z−d)/2、对数项 ≥ 0.1）。st 冠层原式是 `max((z−d)/z0, 1.01)` 加 1e-6 下限，只在极端情况下有差别。
4. **Johansen**：水的热容 4.18e6 改为 4.186e6，其余参数不变。
5. **土柱**：st 现行总深 2 m，改为 3 m，层数从约 16 层变为 17 层。
6. **Ball–Berry**：st 原式 RH = ea/es(Tl)、Cs = Ca，改为叶面湿度与叶面 CO₂ 自洽求解；fe 的二分上限由 Cs（= Ca）改为 Ca，而 Cs 随 A 变化。
7. **水面 kB⁻¹**：Charnock z0m 中的光滑项 0.11ν/u* 小于 Brutsaert 光滑面 z0h ≈ 0.395ν/u*，所以中低风速（u* ≲ 0.2，例如 U = 3 m/s）时 ln(z0m/z0h) < 0，被夹成 0（z0h = z0m），要到 u* ≳ 0.3 才为正（向量中 U = 10 m/s 时约 1.6）。这是“光滑面式 + Charnock”组合的自然结果；如需更合理的低风速 kB，应改用 Brutsaert 光滑/粗面过渡式，属规范层面的决定，见 §9。

## 9. 未决问题

1. **gb 很小时 Cs 被截断**：如果 1.37A/gb > Ca（向量中 gb = 0.05 那一例），Cs 被夹到 1e-3 ppm，二分停在 Ci_min，得到的 gs 极大（约 2.9e5 mol）。现有三引擎都有 Ci 下限，因此行为相似；调用方需按现行 rs ∈ [1, 625000] s/m 限幅。是否改为供给受限的完整解（同时满足 A = g_tot(Ca − Ci)），需要再定。
2. **水面 kB⁻¹**：规范只要求光滑面式，结果见 §8.7。是否改用 Brutsaert 光滑/粗面过渡式（z0+ 在 0.13–2 之间加权）待定。
3. **JAX 分支未实测**：本机无 JAX，numpy 分支已与 C++ 逐位一致；`jnp` 分支只用到常见 API（where/clip/cbrt/power/broadcast_to），建议在有 JAX 的环境跑一次 `jax_enable_x64` 下的对比。
4. **GLSL 精度**：GLSL 版是 float，没有数值比对，只做了编译检查。Ball–Berry 只给了算术辅助式的 double 版。如果 fe 需要整套 FP64（ψ、对数等超越函数），要用 energy_math.glsl 的 dexp/dlog 另写 `_d` 版本，第 2 阶段视需要再加。
5. **阻抗网络的分段上限**：st 现行有 `maxResistance` 分段上限（above、boundary 各自 min cap）。库里的网络函数不含 cap，由调用方在传入 above 和边界层项前自行处理。
6. **h_c 与 ra 的口径**：DOE-2 的 h_c 是换热系数（W m⁻² K⁻¹）。fe/ve 若要换成阻抗，用 ra = ρcp/h_c 即可；库里没有加这个换算函数。
7. **Yang 2008 的 z0m 适用下限**未从原文核到（formula-literature.md 待核第 4 项仍未关闭）；β 的单位已确认是 SI。
8. **文献与规范的冲突**：规范 §11 定的是 Prata；formula-inventory.md A6 原建议 Brutsaert 1975，st 强迫中仍有 Brutsaert 1.24(e/T)^⅐。按规范实现了 Prata，第 2 阶段替换 st 强迫回退时会有几 W m⁻² 的变化。
