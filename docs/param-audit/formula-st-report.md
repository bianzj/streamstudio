# 公式统一 第 2 阶段：STREAM / PixelEB（st）报告（2026-12-08，unify-st）

依据：`formula-spec.md`、`formula-lib-report.md`、`formula-inventory.md`。仓库 `C:\work\streamstudio`（路径下文相对 `models/engine/`）。
改动处都注了 `2026-12-08 公式统一（规范 §n）`。没有运行 `tools/build-engine.ps1`。

## 0. 验证结果（先看这里）

| 检查 | 结果 |
|---|---|
| TiRT 对照 `powershell -ExecutionPolicy Bypass -File tools/tirt-parity/build-check.ps1 -Output …\param-audit\parity2` | **exit 0**：`2438 cases, tolerance 1.0e-09, 0 failed checks (300 report-only differences: 2026-12-08 公式统一后有意偏离 TiRT)`。日志 `parity2\run.log`。说明：改动前的基线已经有 126 项失败（urban aerodynamic resistances，来自上午“参数统一”把城市 kB⁻¹ 改为地类值），见 `parity2-baseline` |
| 共用库检查 `tests/unified/build-check.ps1`（水面 kB⁻¹ 与 Ball–Berry 容差修改后重新生成向量） | `vectors: 325 lines, 440 values, 56 functions, 0 failures … worst relative difference 0`；`Ad checks: 29, failures 0`；常数核对 C++ 111 / GLSL 108 / TOML 111 一致；`/std:c++20 /Zs /W4 /permissive-` 无告警 |
| GLSL：glslc（Vulkan SDK 1.3.275，vulkan1.2）编译 include `unified_exchange.glsl` 的测试着色器：FP32 版调用 `ue_kbBrutsaertSmooth` / `UE_WATER_Z0H_MAX`；FP64 版（`#define UE_FP64`）跑 `UE_BB_MAX_ITERATIONS` 次 `ue_bbCiTarget_d` / `ue_bbBisectUpdate_d` 循环 | 都是 exit 0 |
| Python：`py_compile unified_exchange.py`；`settings/engine_settings.py check` | 通过 / OK |
| `jacobian_check`（单独 MSVC 编译：jacobian_check.cpp + energy/heat_conduction/shortwave/canopy/radiosity/structured_canopy，**不加任何宏**） | **0 failed gradient checks**（日志 `st-checks\jacobian_check.log`），Ball–Berry 二分为 40 次 / 1e-6 ppm（§1b）。过程记录：0.01 ppm 时 41 项失败、1e-4 ppm 时 9 项失败（都是叶片组分，double 残差的二分量化台阶污染中心差分，Ad 本身正确）。改动前基线 0 失败 |
| soilwat 共享内核与旧 `optics.cpp::bsm` 逐位比较（optipar 全部 2001 波长 × 3 个 rdry × 8 个含水量） | 48024 次比较，0 处差异（`st-checks\bsm_check.cpp`） |
| `spaDeltaT` 与原 `Utils::calculateDeltaT`（−1000…2300 年、每 7 年 × 12 月） | 0 处差异；2026-12 ΔT = 75.667 s |
| 语法检查 `/Zs /std:c++20 /W4`（GDAL 头取 vcpkg）：pixeleb.cpp、energy.cpp、urban_energy.cpp、heat_conduction.cpp、shortwave.cpp、config.cpp、classes.cpp、image.cpp、urban_scene.cpp、thermal_view.cpp、optics.cpp、spa.cpp、forcing_metadata.cpp、forcing_resample.cpp、era5.cpp、assimilation.cpp、inversion.cpp、audit_numeric_check.cpp | 无错误；唯一告警是 forcing_resample.cpp:195 原有的 C4459 |
| histream 的 `shared/histream/utils.cpp`、`shared/geometry/geometry.cpp` | **没能做完整语法检查**（需要 opencv、nanovdb/tbb 等完整 histream 构建环境）。改动只有：utils.cpp 加 `#include "../imaging/physics/spa.h"` 并把函数体改为 `return spaDeltaT(year, month);`；geometry.cpp 用 `kSpaAtmosphericRefraction`（spa.h 已由 geometry.h 引入）与 `elevation = 0`。两者的新符号都已在独立程序里编译验证。请主代理构建时留意 |

辅助程序与日志都在 `C:\work\streamsim\scratch\param-audit\st-checks\`（impact.cpp 给出下面的量级数字，sun.cpp 给出太阳位置变化）。

## 1. 共用库的唯一授权修改：水面 kB⁻¹（规范 §4）

| 处 | 旧 | 新 |
|---|---|---|
| `shared/physics/unified_exchange.h:80-82`（新常数 `kWaterZ0hMax = 0.01`）、`kbBrutsaertSmooth` ≈ :410-424 | `clampKb(ln(z0m/z0h))` ∈ [0, 25]，低风时被夹成 0 | z0h = min(30ν/u*·e^(−13.6κPr^⅔), 0.01 m)；kB⁻¹ = ln(z0m/z0h)，**不夹下限**，只保留上限 25；非有限 → 回退 ln10 |
| `shared/shader/histream/unified_exchange.glsl:53`（`UE_WATER_Z0H_MAX`）、`ue_kbBrutsaertSmooth` ≈ :272 | 同上 | 同上（float） |
| `python/stream-jax/streamjax/physics/unified_exchange.py` `kb_brutsaert_smooth` | 同上 | 同上（`xp.minimum`） |
| `python/stream-jax/settings/defaults.toml` `[common.param.unified]` | — | 新键 `water_z0h_max = 0.01` |
| `tests/unified/gen_unified_exchange_vectors.py` + 重新生成 `unified_exchange_vectors.txt` | 324 行 | 325 行（新增 z0h 被 0.01 m 截断的一例）。U=3 m/s 水面例由 0 变为 −0.83；u*=1e-6 例由 0 变为 −4.08 |

## 1b. 共用库：Ball–Berry 二分参数（主代理决定，数值控制三处统一）

| 处 | 旧 | 新 |
|---|---|---|
| `shared/physics/unified_exchange.h` `kBallBerryMaxIterations` / `kBallBerryTolerance` | 24 / 0.01 ppm | 40 / 1e-6 ppm（280 ppm 的区间二分 40 次可到 2.5e-10 ppm，所以 1e-6 能达到） |
| `unified_exchange.glsl` `UE_BB_MAX_ITERATIONS` / `UE_BB_TOLERANCE`；`ue_bbBisectUpdate_d` | 24 / 0.01；FP64 版写死 `0.01lf` | 40 / 1e-6；FP64 版改用 `double(UE_BB_TOLERANCE)`。FP32 着色器到不了 1e-6 ppm（Ci≈300 时 ulp≈3e-5），会跑满 40 次，只多开销 |
| `defaults.toml` `ball_berry_max_iterations` / `ball_berry_tolerance`；`unified_exchange.py` 文档串 | 24 / 0.01 | 40 / 1e-6 |
| 测试向量 | — | 重新生成（325 行），C++ 与 Python 0 差异 |
| 测试专用宏 `STREAM_TEST_BALL_BERRY_TOLERANCE`（energy.cpp、cmake/stream、jacobian_check 注释） | 上一版加入 | 已删除 |

通知：已 send_message 给 unify-hs2、unify-pyf2（接手原 unify-hs、unify-pyf），请他们把着色器循环上限改用 `UE_BB_MAX_ITERATIONS`，并把注释里的“24 次 / 0.01 ppm”改掉（faceteb/shader/energy_math.glsl:121、shared/physics/leafbiochemistry.h:69、facetrtcore.cpp:1628、streamjax/leaf/photosynthesis.py:17）。soilwat 共享函数也再告知了 unify-hs2。

## 2. st 侧逐项（旧式 → 新式、位置、预期影响）

行号为改后文件的大致位置。

### 2.1 稳定度、粗糙子层、阵风、阻抗网络（§1.1–1.5、§1.9、§1.10）— `pixeleb/energy.cpp`

| 内容 | 旧 | 新 |
|---|---|---|
| ψm、ψh（:105-111 `Similarity` 薄包装） | 自带 Paulson/Dyer；不稳定侧不限幅（只 `1−16ζ ≥ 1e-8`）；稳定侧 1/L 取 min(1/L, 1/zref) | `ue::psim/psih(ue::zeta(z, 1/L))`，ζ 一律 [−5, 1] |
| `limited` 诊断 | 1/L·zref > 1 | 参考高度 ζ 超出 [−5, 1] |
| w*、U_eff（:195-197） | 自写 cbrt + hypot | `ue::convectiveVelocity`、`ue::effectiveWind`（U 下限 0.05） |
| u*（裸土 :211、冠层 :250、稀疏混合 :285） | 自写，log 项下限 1e-6 | `ue::frictionVelocity`（log 项 ≥ 0.1，z−d ≥ 1.01） |
| 冠顶 Kh（:251） | √(1−16ζ) / (1 + 5ζ·min(1/L,1/zref)) | `ue::canopyTopKh`（同式，统一限幅） |
| 冠顶风速（:252） | u*/κ·(ln((hc−d)/z0) − ψm(hc−d))（缺 +ψm(z0)） | `ue::windAtHeight`（与 u* 同一分母，含 ψm(z0)；中性完全相同） |
| rar（:257） | 自写 phstar | `ue::roughnessSublayerResistance` |
| 叶 / 土路径（:267-273） | `above + min(70/LAI√(w/u), cap)`、`above + min(rws + rbs, cap)` | `ue::canopyLeafBoundaryResistance`、`ue::leafPathResistanceGround`、`ue::soilPathResistance`；分段上限仍在调用方施加（库不含上限） |
| rai | 保留（库没有这一段），ψh 改走库 | — |
| 裸土整体阻抗（:131-141 `bareSoilResistance`） | 本文件 `bulkResistance`（z0 下限 1e-4），kB⁻¹ = 地类常数 | `ue::bulkResistance` + `ue::heatRoughnessKb(scheme, 0.01, u*, H_scene, ρ, ν(T,p), override)` |

影响：中性 / 弱稳定度下与原式只差保护值（≤1e-6 量级）；强不稳定（ζ < −5）或 ζ_ref > 1 的稳定时次 ψ 被夹，u* 变化约百分之几。

### 2.2 kB⁻¹（§4）— 地类表与覆盖

| 处 | 旧 | 新 |
|---|---|---|
| `resources/stream/classes.json` | 18 个地类写 `ground.heatRoughnessKb`（裸土/城市 5、稀疏灌丛 3、短植被 2、森林 1.5、冰雪 2、水 2） | 全部删除；`description` 记录改为公式（Yang / Kanda / Brutsaert）与覆盖规则、旧值留作历史 |
| `shared/imaging/classes.cpp:57-68` `readGround` | 读地类值 | 读 `heatRoughnessKb`（负值按 0）：内置表不写 → 0 = 公式；用户 classTable（文件或 entries，经合并后同一解析）写了 >0 → 该地类显式覆盖；按 `ground.surface` 设方案：soil/snow/ice/glacier → Yang，water → Brutsaert，其他（impervious 等）→ Kanda |
| `pixeleb/energy.h:54-63, 86` | `Ground::heatRoughnessKb = 2.3026`；`Aerodynamics::heatRoughnessKb`（未使用的副本） | `Ground::heatRoughnessKb = 0`、新 `heatRoughnessScheme`；删除 Aerodynamics 副本；新常数 `kHeatRoughnessYang/Kanda/Brutsaert` |
| `pixeleb/pixeleb.cpp:262` | `energy.heatRoughnessKb > 0` 覆盖 | 不变（仍覆盖） |
| `shared/imaging/config.cpp:767,777`、`config.h` | 文字“<=0 按地类” | “<=0 按公式” |

影响（`st-checks\impact.exe`，z = 15 m、z0 = 0.01 m、U = 3 m/s、ρ = 1.18）：

| 工况 | Yang kB⁻¹ | ra(Yang) | 旧 ra(kB=5，裸地 16) | 旧 ra(kB=2，草地) |
|---|---|---|---|---|
| 中性，H = 0 | 0.44 | 118 | 188 | 142 |
| 中性，H = 200 | 3.38 | 163 | 188 | 142 |
| 1/L = −0.02，H = 200 | 3.53 | 137 | 157 | 116 |
| 1/L = +0.02（夜），H = 0 | 0.25 | 167 | 254 | 199 |

即裸地（原 kB 5）白天 ra 降 10–15 %、夜间降约 35 %；草地等原 kB 2 的稀疏像元白天 ra 升约 15 %、夜间降约 15 %。只影响 LAI < 0.5 的像元（LAI ≥ 0.5 由冠层网络决定）。

### 2.3 Sellers、凝露、Johansen、土柱（§1.14–1.17）

| 处 | 旧 | 新 | 影响 |
|---|---|---|---|
| `energy.cpp` `soilSurfaceResistanceT` ≈ :398 | 自写 exp(8.206 − 4.255θ/θs) | `ue::sellersSoilResistance`（同式；st 本来没有 θ<0.03 截断） | 无 |
| `energy.cpp` `balances` 潜热 ≈ :509 | ρλ(qi − qa)/(ra + rs)（已允许负值） | 分母 `ue::vapourResistance(ra, rs, ea, es(T))`：ea ≥ es(T) 时只用 ra | 晴夜凝露 LE 绝对值变大（叶片 rs 常为 g0 限制的 ~4000 s m⁻¹ → 只剩 ra），量级几到几十 W m⁻² |
| `energy.cpp` `updateTemperature` ≈ :625 | 导数用 ra + rs | 凝露时 rs = 0，与通量一致 | 收敛性 |
| `energy.cpp` `johansenSoilThermal` ≈ :685 | 自写，水热容 4.18e6 | `ue::johansenSoilThermal`，4.186e6 | θ=0.3 时 C 增 0.08 % |
| `pixeleb/heat_conduction.cpp:33` `columnLayers` | 2 m、16 层 | `ue::soilColumnLayers()`：3 m、17 层，零通量（求解器原样） | `depth` 方法（隐藏选项）多日起转下层储热略增；日循环振幅差 < 1 % |

### 2.4 Ball–Berry 叶面湿度 / 叶面 CO₂ 自洽（§1.13）— `energy.cpp` `stomatalResistanceT` ≈ :289-386

| 旧 | 新 |
|---|---|
| RH = ea/es(Tl)，Cs = Ca，闭式 Ci = Cs(1 − 1.6/(m·RH))，gs = 1.6A/(Cs − Ci)，下限 g0，rs 不限幅 | 光合 A(Ci) 作为回调交给 `ue::ballBerrySolve`：e_s = (gb·ea + gs·ei)/(gb + gs)、Cs = Ca − 1.37A/gb，对 Ci 二分（最多 40 次、1e-6 ppm，三处同一数值控制，见 §1b）；gb = 叶片到参考空气的水汽导度 = `velocityToMolar(1/(LAI·ra_leaf), ρ)`（每单位叶面积，与潜热路径一致）；gs 下限 g0，rs 限幅 [1, 625000] s m⁻¹；Ad（同化）由库按隐函数定理传导数 |

签名变化：`stomatalResistanceT(…, leafAero)`、`leafStomatalResistance(surface, T, par, forcing, θ, leafAeroResistance)`（energy.h:204），调用方 `balances`（传 `raLeaf·LAI`）与 `urban_energy.cpp`（传 `ra·LAI`）已改。

影响（jacobian_check 的合成场景，过境节点，旧 → 新）：作物 C3 LAI 3 正午：光照叶 305.89 → 303.15 K（−2.7 K）、阴影叶 −1.2 K、场景 H 177 → 42 W m⁻²；稀疏作物 LAI 1：光照叶 −1.0 K、H 144 → 106；森林 LAI 4：叶 −0.1…−0.2 K、H 146 → 105；C4 草地：叶 −0.4…−1.0 K、H 12 → 2。即原式明显低估 gs（与 inventory A9 结论一致），白天叶温降 0.1–3 K、显热降 20–75 %、潜热相应升高。
计算量：每次叶片阻抗由 1 次光合评估变为约 28 次（二分到 1e-6 ppm）+ Ad 时 3 次；四组分 EB 每像元时次多约 2×50×28 次廉价光合计算，预计 EB 段耗时增加明显（未实测整景，请主代理构建后看 scene_summary 的耗时）。

**jacobian_check 说明**：0.01 ppm 时，二分在 |Ci − target| ≤ 0.01 ppm 就停，double 残差随 LAI/θ 有约 3e-3 W m⁻² 的台阶，检查程序的中心差分（步长 1e-3·LAI、1e-4 θ）被污染，叶片组分差 1–15 %、41 项失败（Ad 正确：用极小容差重编时 0 失败）。主代理决定改为 40 次 / 1e-6 ppm（见 §1b），不加任何宏时 0 失败。T6 联合 LM 后备的有限差分雅可比原先有同样的风险，现在噪声小 4 个数量级，已无实际影响。
### 2.5 长波回退（§1.11）

| 处 | 旧 | 新 | 影响（Ta 293 K） |
|---|---|---|---|
| `pixeleb/forcing/forcing_metadata.cpp:758` `forcingBrutsaertLongwave` → 改名 `forcingClearSkyLongwave`（.h 同步） | Brutsaert 1.24(e/T)^⅐σT⁴ | `ue::clearSkyLongwave`：Prata 1996；水汽压非有限时 Swinbank | e=5 hPa：290 → 305；e=15：339 → 339；e=25：365 → 362 W m⁻² |
| `pixeleb/forcing/forcing_resample.cpp:265` | 露点缺测 → NaN | 露点缺测而气温有效 → Swinbank（健壮）；警告文字改为 Prata | — |
| 配置键 `variables.longwaveDown.fallback` | 值 `"brutsaert"` | **值名不变**（兼容旧元数据、schema、GUI），含义改为“晴空参数化（Prata）” | — |
| `shared/imaging/thermal_view.cpp:349` `swinbankLongwave`、:316 `skyTemperatureFromLongwave` | 自写 | 经 `ue::swinbankLongwave`、`ue::skyTemperature`（保留原 NaN 约定） | 无 |

### 2.6 soilwat 共享（§1.12）

| 处 | 内容 |
|---|---|
| 新 `shared/optics/bsm_soil.h`（header-only，namespace leafoptics，随 engine_leaf_optics 的 PUBLIC include 目录可用；**不需要改 CMake**） | `float normalizeSoilMoisture(float smc)`（>1 ÷100，夹 [0.05, 0.55]，非有限 → 0.05）；`float soilwatReflectance(float rdry, float kw, float nw, float smc)`（optics.cpp 原逐波长代码原样搬入） |
| `shared/imaging/physics/optics.cpp:69` `bsm` | 只合成 rdry 并逐波长调用共享内核；逐位不变（见 §0） |
| 通知 | 已用 send_message 通知 `unify-hs`：头文件路径、签名、用法（替换 compo.cpp:470-519 旧闭式） |

行为差异：含水量 > 1（百分数）现在 ÷100（原被夹成 0.55）；NaN 含水量现在给干土（原输出 NaN）。

### 2.7 城市（§1.6、§1.7、§1.18、§1.3）— `pixeleb/urban_energy.cpp/.h`

| 内容 | 旧（TiRT 城市分支） | 新 |
|---|---|---|
| 自带 `Stability`、`bulkResistance` 副本（原 :213-251） | 存在 | 删除，全部调用库（:218 注释） |
| d、z0（:466-469） | d = h[1 + 4^(−λp)(λp − 1)]，z0 = 0.1h | `ue::macdonaldDisplacement`（4.43）、`ue::macdonaldRoughness`，λf = `ue::frontalAreaIndex(密度, 宽, 长, h)`（两立面平均） |
| 屋顶风 / 街谷风（:470-476） | uh 由 u* 反推；U_can 用 Masson 但 log 比值相消 | `ue::roofWind`（参考有效风按对数廓线到屋顶）；`ue::massonCanyonWind`（U_top 取不含 w* 的参考风），再 `√(U_can² + w*²)`（Masson 街谷的合成方式，w* 用场景 H 的 Deardorff 值，规范 §1.3）；W 仍取建筑宽（TiRT 原样） |
| 屋面（k = 0,1） | 整体阻抗 bulk(z−d, 0.1h, kB) + rbs | `surfaceResistance()`（:505）= ρcp/h_c，h_c = `ue::doe2Convection(T−Ta, cosΣ=1, V=屋顶风, R_f 1.52, 迎风)`，随组分温度变化，上限 maxAerodynamicResistance |
| 墙面（k = 2,3） | 街谷整体阻抗 + rbs（≥ 1.05×屋顶） | 同上，cosΣ = 0，V = √(U_can² + w*²)，迎 / 背风平均 |
| 路面（k = 4,5） | 同墙面 | 对数律 `ue::bulkResistance(h/2, z0 = 0.05 m, kB = Kanda(z0, u*_road, ν) 或显式覆盖, V_can, 1/L)`（TEB 路面 z0 0.05 m），不再加 rbs |
| 街道树叶片 | canyon + min(70/LAI√, cap) | 街谷湍流段（同上对数律、kB = 0）+ `ue::leafPathResistanceGround`；叶处风 U_can·e^(−0.5LAI) 原样 |
| 叶片气孔 / 潜热 | 原式 | §2.4 新 Ball–Berry（gb = LAI·ra）与 §2.3 凝露旁路，牛顿导数同步 |
| 围护结构（:218 `implicitProfile`、`envelopeFlux`） | 内部节点后向 Euler，最后节点 = 室内温度（Dirichlet） | 最后节点为内表面温度（半控制体储热）+ Robin q = h_in(T_n − T_in)，h_in = 7.69（`UrbanEnergySetup::indoorConvection`；`urban_spec.h:38` 新键 `indoorConvection`，`urban_scene.cpp:88` 解析，非正 / 非有限 / >1000 回退 7.69，不使城市参数失效；`pixeleb.cpp:833` 传入） |
| `UrbanEnergySetup` | `heatRoughnessKb = ln10`、`boundaryResistance = 10` | `heatRoughnessKb = 0`（公式；pixeleb 传 surface.ground 的显式覆盖）；删除 `boundaryResistance`（pixeleb.cpp 不再传 rbs） |
| `UrbanResistances` | roof, canyon, leaf, … | roof、wall（ΔT=0 的 DOE-2 参考值，仅诊断）、street、leaf、roofWind、canyonWind、…；`urbanResistances` 多一个可选参数 pressureHPa（ν 用） |

影响（TiRT t5 的 uaero 算例，impact.exe）：TiRT 的屋顶 / 街谷整体阻抗对应 h = 10–60 W m⁻² K⁻¹；新 DOE-2 在 ΔT = 10 K 时屋面 3.6–13.6、墙面 3.0–7.9 W m⁻² K⁻¹，路面对数律 ra 150–400 s m⁻¹（h 3–8）。**城市表面与空气的显热交换系数整体降 3–8 倍**：白天屋面、墙面、路面温度会明显升高（预计几 K 到 10 K 以上，取决于风与日照），更多能量进入 G 与长波。墙体内边界：0.5 m 混凝土墙外表 310 K 持续 48 h，表面热流 Dirichlet 稳态 38.6 W m⁻² → Robin 27.9 W m⁻²（−28 %），单个时次与 TiRT 差 0.12 %。
路面按 TEB 做法（主代理决定保持不改）：从路面（z0 = 0.05 m）到 h/2，参考风为 √(U_can² + w*²)。微风、无对流时 u* 很小，路面 ra 受运行配置 `maxAerodynamicResistance`（缺省 400 s m⁻¹，即 h ≥ ρcp/400 ≈ 3 W m⁻² K⁻¹）上限约束；屋面、墙面的 DOE-2 阻抗同样受这一上限约束。

### 2.8 太阳位置（§1.20）

| 处 | 旧 | 新 |
|---|---|---|
| `thirdparty/histream/src/spa.cpp/.h` | 第二份 SPA（CMake 已 REMOVE_ITEM，未编译；代码去注释后与 imaging 份逐行相同） | **删除**。工程备份不含 thirdparty/，删除前未单独备份；同源 NREL 原文件（29835 B）已从 `C:\work\streamstudio-native-cpu\models\histream\src\thirdparty\` 拷到 `param-audit\st-deleted-thirdparty-spa\` 留档（未逐字节核对是否与被删文件相同）。`cmake/histream/CMakeLists.txt:126` 的 `REMOVE_ITEM …/spa.cpp` 已按主代理指示删除，换成一行说明注释 |
| `shared/imaging/physics/spa.h:148-155`、`spa.cpp:1099-` | — | 新 `double spaDeltaT(int year, int month)`（Espenak–Meeus，原样搬自 utils.cpp）；常数 `kSpaStandardPressure 1013.25`、`kSpaStandardTemperature 15`、`kSpaAtmosphericRefraction 0.5667` |
| `shared/histream/utils.cpp:686-689` `Utils::calculateDeltaT` | 多项式本体 | `return spaDeltaT(year, month);`（FacetEB / VoxelEB 仍调用它，结果逐位相同） |
| `shared/imaging/thermal_view.cpp:35-60` `solarPosition`（.h:44 新增可选参数 pressureHPa = 1013.25、temperatureC = 15） | ΔT = 69 s，pressure = 0（不折射），海拔 DEM | ΔT = spaDeltaT，做折射（p、T 越界 / 非有限 → 标准大气），海拔 DEM |
| `pixeleb/pixeleb.cpp:355, 512, 751` | 无气象 | 各 EB 时次与过境输出用本时次 `meteo.p`、`meteo.ta − 273.15` |
| `shared/imaging/image.cpp:1416`（过境成像） + `pixeleb.h` 新 `kPixelEbAirTemperatureBand = 0`、`kPixelEbPressureBand = 2` | 无气象 | EB 时取过境强迫栅格的 p、Ta（与 EB 过境节点同一太阳）；RT 无气象 → 标准大气 |
| `image.cpp:961`、`inversion.cpp:212`、`assimilation.cpp:274` | — | 用缺省标准大气（这些路径没有逐像元气象；EB 场景下与 EB 太阳的折射差 ≤ 千分之几度） |
| `shared/geometry/geometry.cpp:813-819`（VoxelEB） | 海拔固定 100 m | 0 m（VoxelEB 输入没有场景海拔字段；规范“没有时 0 m”；SPA 中海拔只进视差，天顶角差 < 1e-5°）；原 DEFERRED 注释保留夜间 / kdoy 部分 |
| `pixeleb/shortwave.cpp:43` `orbitalFactor` | 自写 Spencer 级数 | 调 `shared/physics/shortwave_split.h::eccentricityFactor`（同一实现，逐位不变） |

影响（北京 39.9°N，sun.exe）：天顶角 17°：−0.005°；50°：−0.02°；66°：−0.04°；80°：−0.09°；87.4°：−0.26°；≥ 90° 不变（ΔT 由 69 s 改为 ≈75.7 s 的影响 < 0.001°）。对冬季早晚低太阳的短波分配与热点几何有小影响。
未改：`shared/physics/facetrtcore.cpp:6240-6257`（FacetEB 的海拔 100 m 与其 p、T 取法）不在我的范围；其 ΔT 经 `Utils::calculateDeltaT` 已与 st 一致。`pixeleb/forcing/pixel_forcing.cpp` 的 NOAA 赤纬级数按规范保留（只用于插值权重；C++ 中只有这一份）。

### 2.9 Hapke（§1.22）
st 现行 K = 1.0（`config.cpp` `soilEmissivityK` 缺省 1.0，`hapkeSoilK`），无需改动。

### 2.10 TiRT 对照程序 — `tests/stream/tirt_parity_check.cpp`
`Tally` 新字段 `informational`；`uaero`（城市空气动力阻抗：屋面参考阻抗、路面阻抗、叶片、u*）与 `uenv`（围护结构表面通量与剖面）两组改名加后缀“(2026-12-08 公式统一后有意偏离 TiRT)”，只报告最大差与超容差个数，不计入失败与退出码；汇总行另报 report-only 差异数。其余组（比例、权重、反射率、短波 / 长波吸收、锥群几何等）仍按 1e-9 判定。

## 2.11 新引擎主求解收敛（主代理 20:4x 反馈后，只改求解控制，不改物理公式）

**现象**：006 区域（runs3 的 noenergy 配置），02:00 起转节点主求解未收敛比例由 18 %（step2）升到 42 %（step3），平均迭代 10→15。

**诊断**：在临时调试版里打印未闭合节点的迭代轨迹；调试代码已全部删除。
- 未闭合节点全是低风像元：ERA5 10 m 风 0.15–0.42 m/s，u* 0.03–0.05 m/s。新的 Ball–Berry 使叶片蒸腾增强，场景显热 H 降到 ≈ 0（中位数 1–3 W m⁻²，部分为负）。
- 这时目标 1/L = −κgH/(ρcpTa u*³) 对 H 极敏感，约 0.24 m⁻¹ 每 W m⁻²。而 H 本身只收敛到阵风容差 1–2 W m⁻²，原判据“|1/L − 目标| ≤ 1e-4 + 0.02|目标|”实际不可达。
- 迭代于是在稳定支（1/L ≈ +0.5、u* 0.04）与中性支（u* 0.15–0.25）之间以约 13 步的周期振荡，ra 在 80–480 s/m 之间跳，组分残差上百 W m⁻²。另外 w* ∝ H^⅓ 在 H → 0 处斜率无穷，阵风与显热之间是正反馈，近零处有多个平衡点（括号法的二分会停在跳变处）。
- 不是 kB⁻¹ 引起的：这些像元 LAI 都 ≥ 0.5，不经过裸土路径。单独对阵风显热做自适应欠松弛试过，反而更差（48 %）。

**改动**（`pixeleb/energy.cpp`、`pixeleb/energy.h`、`pixeleb/pixeleb.cpp`）：
1. 1/L 收敛容差（迭代、最佳估计评分、最终验收三处一致）：max(1e-4 + 0.02|目标|, |b|·ΔH/u*³)·因子，b = −κg/(ρcpTa)，ΔH = 阵风容差（迭代 1 W m⁻²；验收与评分取 ×2）。
   - 理由：目标 1/L 由 H 给出，而 H 只收敛到 ΔH，所以对 1/L 的要求不应严于 ΔH 对应的量；这与联合后备 LM 的稳定度残差（W m⁻²）是同一尺度。
   - u* = 0.3 时第二项约 4e-4 m⁻¹，不改变正常像元。
   - 这是**收敛判据的改动**，请你知悉。
2. 1/L 括号法回退对所有时次启用（pixeleb.cpp 两处 `solveEnergyNode(…, true)`；原来只对过境节点）。只有 maxIterations 内没闭合的节点才进入括号法，已闭合节点逐位不变。
3. 括号法预算 `kBracketBudget` 4 → 8（× maxIterations）。

**复测**：用 scratch 下的 STREAM-only 构建（`param-audit/st-build`、`st-bin`，没有覆盖 bin_x64），runs3 的同一 run-config（关闭光学成像以节省时间），结果在 `param-audit/runs-st/fin_*`：

| 配置 | 02:00 未收敛：step2 / step3（改前）/ 现在 | 过境节点平均迭代：step2 / step3 / 现在 | 过境组分温度均值相对 step3 |
|---|---|---|---|
| noenergy | 18.1 % / 41.9 % / **1.2 %** | 10.3 / 15.0 / **12.9** | Tcs −0.003 K，H −0.0，LE +0.25 W m⁻² |
| asis | 13.2 % / 37.6 % / **0.7 %** | 9.7 / 12.9 / **11.5** | — |
| classtable | 0.2 % / 13.3 % / **0.3 %**（26 个像元，比 step2 多 9 个；预算为 4 时是 6.3 %） | 9.5 / 11.4 / **10.8** | — |
| classtable_cfg | 18.1 % / 41.9 % / **1.2 %** | — | 同 noenergy |

其余节点仍为 0；全部像元最终闭合；运行时间不变（区域约 0.6 s）。改动后重跑 TiRT 对照（0 失败）与 jacobian_check（不加宏，0 失败）。

单独看各项的效果（noenergy）：只改容差 10.0 %；只把括号法扩到所有时次 25.7 %；两者合用 1.3 %；再把预算加到 8 为 1.2 %，并使 classtable 从 6.3 % 降到 0.3 %。

**库是否需要改**：主代理已接受上面的 1/L 判据（fe/ve 按各自求解器结构处理，不通知）。另：unify-pyf2 指出 `kbYang2008` 在 H = 0 时 |T*|^¼ 的导数无穷（JAX 下梯度为 NaN）。主代理决定库里三种语言统一改写：
- 写法：|T*|^¼ = pow(max(|T*|, 1e-12), ¼)。
- 新常数：C++ `kYangTstarMin`、GLSL `UE_YANG_TSTAR_MIN`、TOML `yang_tstar_min = 1.0e-12`。
- 检查：测试向量已重新生成（C++ 112 / GLSL 109 / TOML 112 个常数一致），unified 0 失败；Ad 检查 31 项 0 失败，新增 H = 0 时 d/du*、d/dH 两项；glslc FP32/FP64 编译通过。
- 值的变化：只在 H = 0 附近，kB⁻¹ 变化约 0.004（例 1.0768 → 1.0808），可忽略。
- 已通知 unify-pyf2 删掉它在 `_yang` 调用处加的包装，改为直接调库。

## 3. docs/*.md 的修改建议（主代理统一改）

已直接改：`models/engine/docs/stream.md`（`soilHeatMethod` 3 m、`heatRoughnessKb` 行、新增“公式统一（2026-12-08）”一节、强迫长波回退、城市阻抗 / 热通量、城市参数表 `indoorConvection`、T5 对照说明）与 `models/engine/docs/stream-porting.md`（optics、heat_conduction、urban_energy 表行；kB⁻¹、气动、气孔、土壤热条目）。

建议主代理在 `docs/` 下补：
1. `docs/forcing-metadata.md:130`：把“`"brutsaert"`（Brutsaert 1975 晴空参数化：LW = εσTa⁴，ε = 1.24(ea/Ta)^(1/7)）”改为“`"brutsaert"`（键名沿用；2026-12-08 起按 Prata 1996：ε = 1 − (1+ξ)exp(−√(1.2+3ξ))，ξ = 46.5·ea/Ta；无湿度时 Swinbank 5.31e-13·Ta⁶）”；:220 警告文字改为“没有向下长波，按晴空参数化（Prata 1996）估算（不含云，阴天偏低）”。`docs/forcing-metadata.schema.json` 与 GUI `forcing-panel.js` 的枚举值可保持 `brutsaert`（或另加同义值 `clearsky`，需同时改 forcing_metadata.cpp:524、station_source.cpp:382、era5.cpp:815、forcing_metadata.cpp:527/881/918 的比较）。
2. `docs/code-modules.md:2802`：`forcingBrutsaertLongwave` → `forcingClearSkyLongwave`；新增 `shared/optics/bsm_soil.h`（soilwat 共享内核）；`shared/imaging/physics/spa.*` 增加 `spaDeltaT`；`thirdparty/histream/src/spa.*` 已删除。
3. `docs/runtime-principles.md`（STREAM EB 部分）：稳定度 ζ ∈ [−5, 1]；kB⁻¹ 公式与覆盖规则；Ball–Berry 叶面湿度自洽与凝露旁路；depth 3 m；城市 Macdonald / DOE-2 / 路面对数律 + Kanda / Robin 7.69；SPA 折射与 ΔT；:2264 “有 Brutsaert 回退的长波” → “有晴空（Prata）回退的长波”。
4. `docs/theory-manual.md`：同上的公式（可直接引用 stream.md 新节）；水面 kB⁻¹ 允许为负、z0h ≤ 0.01 m（库层面，fe/ve 水面用）。
5. `docs/user-manual.md`：`energy.heatRoughnessKb` 的含义改为“>0 全局覆盖公式”；classTable 的 `ground.heatRoughnessKb` 为地类覆盖；城市新参数 `indoorConvection`；结果变化提示（叶温、城市表面温度）。
6. Python 文档 / 镜像：`python/stream-jax` 的 st 变体（`streamjax/aero/resistance.py`、`flux/latent.py`、`forcing/sky_longwave.py`、`registry/modules.md:35` 等）仍是旧 st 公式，需要 Python 阶段对齐（不在本代理范围）。

## 4. 未做项与理由

1. **Ball–Berry 二分容差**：已按主代理决定改为 40 次 / 1e-6 ppm（§1b），测试宏已删。
2. **路面参考风 / 参考高度**：主代理决定保持 TEB 做法，微风时路面 ra 受 `maxAerodynamicResistance` 上限约束（§2.7）。**Masson 街宽**仍取建筑宽 W（TiRT 原样），更合理的取法（1/√密度 − √(长·宽)）未改。
3. **气象参考高度问题**（energy.cpp 原 DEFERRED：ERA5 10 m 风 / 2 m 气温当作 z 处的值）未动，不属于本次公式。
4. **水体 EB**：st 仍用 ERA5 skt（规范 §19 保留），水面 kB⁻¹ 方案虽已按地面类型设置（Brutsaert），st 不会用到。
5. **histream 侧完整编译**：utils.cpp / geometry.cpp 未能在本机做完整语法检查（见 §0），请主代理构建时确认。
6. **整景回归**：没有跑北京算例 / 整景 EB（不允许构建引擎）；§2 的量级来自独立小程序与 jacobian_check 合成场景。建议主代理构建后用 `tests/007-beijing-multisensor` 做一次 RT / EB 对比，特别关注城市像元与叶温。
7. `facetrtcore.cpp` 的太阳位置海拔仍是 100 m：不在我的范围，留给主代理 / unify-hs2。
