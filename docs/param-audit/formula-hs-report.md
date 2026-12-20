# 公式统一 第 2 阶段：FacetEB（fe）/ VoxelEB（ve）报告（unify-hs2 接手 unify-hs，2026-12-08）

仓库 `C:\work\streamstudio`，路径下文相对 `models/engine/`。改动处注释 `2026-12-08 公式统一（规范 §n）`。没有运行 `tools/build-engine.ps1`。
辅助脚本、diff 与检查日志在 `C:\work\streamsim\scratch\param-audit\`（`hs-prev.diff`、`hs-glsl-check.ps1`、`hs-zs-check.ps1`、`hs-checks\`、`hs_patch_*.py`）。

## 0. 验证结果（先看这里）

| 检查 | 结果 |
|---|---|
| glslc（VulkanSDK 1.3.275，`--target-env=vulkan1.2`，按 CMake 暂存布局：shared/shader/histream → 根，faceteb/facetrt/voxeleb/voxelrt/raytracing → 子目录） | `hs-glsl-check.ps1`：**28 个着色器 0 失败**，含 faceteb `energy.comp`、facetrt `spectral.comp`、voxeleb 全部 `.comp`（aeresist/budget/evapo 另编 `-DVOXELEB_MOST=1`，scattering 另编 `-DSCATTER_TRACE_STAGE=1`）、voxelrt 3 个、raytracing 4 个 |
| MSVC `/Zs /std:c++17 /utf-8 /permissive-`（包含路径与宏取自 `build/engine/cmake/histream/histream.vcxproj` Release，外加 Vulkan/vcpkg 外部头） | `hs-zs-check.ps1`：`facetrtcore.cpp`、`fileio.cpp`、`fileio_json.cpp`、`projectjson.cpp`、`compo.cpp`、`voxeleb.cpp`、`command.cpp`、`buffer.cpp`、`cpu_voxeleb.cpp` **全部 0 错误**（覆盖 energyphysics.h、leafbiochemistry.h、urban_aerodynamics.h、atmosphere_lut.h、structs.h/structs_cg.h 及其 static_assert） |
| `tests/histream/cpu_voxel_soil_test.cpp` + `voxeleb/cpu_soil_energy.cpp`（单独 MSVC 编译运行） | **通过**（断言按新公式改写，见 §1.12）。输出：白天方法 0 光照面 327.23 K（旧 318.36 K）、阴影 297.53 K、13 次迭代；凝露例 LE = −56.2 W m⁻²；方法 2 光照面 309.36 K、底层保持 25 °C（零通量）；MOST 开 320.56 K |
| `tests/histream/cpu_voxel_fluid_test.cpp` | 通过（回归，未改） |
| 前任改动 | 已逐项核对（§0.1）；前任未做任何编译检查，本次全部补做 |

**注意（需主代理构建时留意）**：
1. `FluidParameters` 由 144 B 增为 176 B（新增 `unifiedExchange`、`urbanWinds` 两个 vec4），`SoilSet` 末尾新增 `rssMethod`、`thermalMethod` 两个 int；C++（structs_cg.h）与 GLSL（parameters.h）已同步，static_assert 已更新。
2. VoxelEB 温度缓冲 `voxelTlasts` 每体元由 8 槽改为 `TLAST_STRIDE = 17` 槽（方法 2 土柱 17 层），**显存增加约 2.1 倍（每体元 136 B）**；方法 1 历史与船体钢板仍只用前 8 槽。
3. `voxeleb` 能量过程输出的 `soilProfile` 由 8 层变为 17 层（元数据 `layerCount/depths/offsets` 动态给出，server.mjs 按元数据读取，已核对无需改）。
4. 没有跑任何整景 GPU 算例（不允许构建）；数值影响来自独立小程序与公式估算。

## 0.1 前任（unify-hs）进度盘点（第一步）

方法：范围内目录与备份逐文件 SHA256 比较 + difflib 统一 diff（`hs-prev.diff`，2099 行）+ grep 注释。前任改了 15 个文件（fe 为主），**ve 着色器、voxeleb/voxelrt/raytracing C++、tests 全未动**；且删除了 `facetphysics::groundExchange` 与 `urban::neutralExchange/surfaceCoefficient/convectiveVelocity`，导致 `voxeleb/command.cpp`、`voxeleb/cpu_soil_energy.cpp` 当时**编译不过**（本次已修）。

| 规范 | fe CPU（前任） | fe GPU（前任） | ve（前任） |
|---|---|---|---|
| §1.1 ψ、ζ∈[−5,1] | 完成 | 不需（主机算） | 未开始 → **本次完成** |
| §1.23 MOST 缺省开 | 完成 | — | 部分（structs.h、fileio_json）→ **本次完成**（着色器管线、CPU 回退） |
| §1.2 Garratt φ* | 完成 | — | 未开始 → **完成** |
| §1.3 w*、删 Kondo–Ishida、街谷 w* | 完成 | 完成 | 未开始 → **完成** |
| §1.4 kB⁻¹、smoothstep | 完成 | — | 未开始 → **完成** |
| §1.5 bulkResistance | 完成 | — | 未开始 → **完成** |
| §1.6 Macdonald | 完成 | — | 部分（λp/λf 解析）→ **完成** |
| §1.7 DOE-2 | 完成 | 完成 | 未开始 → **完成** |
| §1.8 枝干 CB | — | — | 未开始 → **完成** |
| §1.10 去 (LAI+1) | 完成 | — | 未开始 → **完成** |
| §1.11 长波回退/反射天空 | 完成 | 不需（主机传天空） | 未开始 → **完成** |
| §1.12 soilwat | 完成（compo.cpp，fe/ve 共用） | — | 同左 |
| §1.13 Ball–Berry | 完成（Collatz+MD12） | 完成 | 未开始 → **完成**（Collatz + MD12） |
| §1.14 Sellers、删干土截断 | 完成 | 完成 | 未开始 → **完成** |
| §1.15 凝露旁路 | 完成 | 完成 | 未开始 → **完成** |
| §1.16 Johansen 4.186e6 | 完成 | — | 未开始 → **完成** |
| §1.17 土柱 3 m 零通量 | 完成 | 不需（线性响应） | 未开始 → **完成** |
| §1.18 h_in 7.69 | 完成 | — | 船体完成 |
| §1.19 水面 Charnock | 完成 | 完成 | 未开始 → **完成** |
| §1.20 SPA 海拔 | **未开始** → **本次完成** | — | unify-st 已改 0 m |
| §1.22 Hapke K=1.0 | 完成（CPU、spectral.comp、background_hapke.glsl） | 完成 | 共享 background_hapke.glsl 已覆盖 ve/voxelrt/raytracing；本次复查无其他 1.5 |

前任遗留的小问题已修：`facetrtcore.cpp` 两处行拼接；“24 次、0.01 ppm”注释改为“最多 40 次、1e-6 ppm（共用库常数）”（facetrtcore.cpp、leafbiochemistry.h、energy_math.glsl）；`compo.cpp` 一处 CRLF 混入。

## 1. 逐项改动（旧式 → 新式，文件:行号为改后大致位置）

### fe（前任完成的部分，本次核对后保留；仅列要点）
- `shared/physics/energyphysics.h`：ψ→库（:327-331）；`aerodynamics()`（:350-421）裸地 Yang kB⁻¹ + bulkResistance、Garratt φ*、canopyTopKh、去 (LAI+1)、smoothstep(LAI/0.5)；删除 groundExchange；`doe2Exchange`（:431-455）；土柱 18 界零通量（:70-86、:136-170）；WallSlab h_in 7.69（:205）。
- `shared/physics/facetrtcore.cpp`：长波回退 Prata/Swinbank（:7555-7570）；物体 DOE-2（objectExchange，R_f 按材料：一般 1.52、玻璃/光伏 1.00、金属/船/车 1.11）、水面 Charnock+Brutsaert（:7600-7680）；Deardorff w*（updateStability，:8140-8185）；Ball–Berry `ballBerrySolve`（:1625-1690）；凝露（latentHeatFlux :1560-1606）；Sellers/Johansen 读入时求（:4690-4710）；MOST 缺省开（:3907、:6061）；街谷 Macdonald + DOE-2 + 路面对数律+Kanda（:7585、:7805-7830）；热红外反射天空 (L↓/σ)^¼（:9605）。
- `faceteb/shader/energy.comp`、`energy_math.glsl`：DOE-2（doe2Exchange）、凝露、删 Kondo–Ishida/干土截断、Ball–Berry 自洽（`UE_BB_MAX_ITERATIONS`）。
- `shared/physics/leafbiochemistry.h`：MD12 → ballBerrySolve。`shared/physics/urban_aerodynamics.h`：`macdonaldExchange`、新 `canyonAirTemperature(outlet, …)`。

### 本次（unify-hs2）

| 规范 | 位置 | 旧 | 新 | 预期影响 |
|---|---|---|---|---|
| §1.20 | `facetrtcore.cpp:4273-4276`（新可选 `meteo.elevation` → `<Elevation>`）、`:6253-6300` | SPA 海拔固定 100 m | 工程海拔（有限且 −500…9000 m）否则 0 m（与 ve 一致） | 天顶角差 < 1e-5° |
| §1.11 | `shared/io/fileio.cpp:2112-2124、:2160-2163` | ve 缺 Rli → 置 0（cpu 路径校验、成像 (Rli/σ)^¼=0） | 缺测（≤0/非有限）→ `clearSkyLongwave(ea 或缺测, Ta)`（Prata，无湿度 Swinbank），stderr 汇总告警，不报错 | 无 Rli 的 ve 工程可运行；L↓ 约 300–360 W m⁻² |
| §1.11 | `shared/shader/histream/functions.glsl:93-99` `proceduralSkyTemperature` | T_sky + 8(1−cosθ) + 22·云量 | 各向同性 T_sky（ve/voxelrt/raytracing 共用） | 天空像元亮温不再随方向变（地平线原 +8 K、云 +22 K） |
| §1.11 | `voxeleb/shader/voxelrad_image.comp:292-300`、`voxeleb/voxeleb.cpp:795-806` | 天空像元用工程 skyTemperature | 有 Rli 时 T_sky = (Rli/σ)^¼（与能量平衡同一 L↓），否则工程值 | 在 L↓≈340 W m⁻² 时天空亮温 ≈278 K（原缺省 250 K） |
| §1.11 | `shared/physics/atmosphere_lut.h:415-424` `atmosphereSkyOutputValue` | LUT 不可用时经验方向天空（天顶发射率 0.72、按 cosθ 插值） | 各向同性 Planck(T_sky)，T_sky 由调用方给（ve EB 为 (Rli/σ)^¼） | voxelrt/raytracing 的天空像元同样变为各向同性 |
| §1.1/§1.23 | `voxeleb/shader/aeresist.comp:56-100`、`fluid_coupling.glsl:378-392` | MOST 变体自带 mostPsiM/H/PhiH；中性变体 legacy psim/psih/phstar（|L|≥500 视为中性、不夹 ζ） | 两变体统一用 `ue_psim/ue_psih`（ζ∈[−5,1]）；legacy 变体只保留“1/L 取 XML L（0<|L|<500）”这一兼容点 | 显式关 MOST 的旧工程不再逐位重现（ψ 夹限只在 |ζ|>5 或 >1 时有差别） |
| §1.2 | `aeresist.comp:331-336` | MOST：8 点 φH 积分；Kh = kh0/φH | `ue_roughnessSublayerResistance`、`ue_canopyTopKh`（与 st/fe 同） | 不稳定 ζ=−1 时 rar 差 10–20 % |
| §1.3 | `aeresist.comp:263`、`voxeleb/command.cpp:690-735、:814-878`、`budget.comp:445-463` | 无 w*；Kondo–Ishida 自由对流（土/水/建筑，MOST 取大、中性并联）；街谷 Masson 局地 w* | U_eff = hypot(max(U,0.05), w*)，w* = 场景平均显热的 Deardorff 值（每轮更新，0.5 欠松弛，|Δw*|≤0.05 且 |ΔH|≤5 W m⁻² 收敛；收敛前重算气动阻抗）；删除自由对流 | 午间低风时所有组分交换增强；地面在静风暖面时不再有 Kondo–Ishida 下限（裸土白天温度上升，CPU 例 +9 K 中性 / +2 K MOST） |
| §1.4/§1.5 | `aeresist.comp:313-330` | 裸地 d=z0=zr=0.01、z0h=z0、raa 无效取 50 | d=0、z0m=0.01、z=max(zref,2)，`ue_heatRoughnessKb(YANG2008, …, 场景 H, ρ, ν(T,p), control.heatRoughnessKb)` + `ue_bulkResistance` | 中性 H=0 时 ra 由 111 升至约 118 s m⁻¹，午间 H=200 约 163 s m⁻¹（st 报告同工况） |
| §1.4 | `aeresist.comp:362-370` | 冠下土壤在 hc≤0.01 时硬切换 | smoothstep(LAI/0.5) 在冠层网络与裸地之间混合（u*、z−d 同权重上报） | LAI<0.5 的稀疏地面连续过渡 |
| §1.10 | `aeresist.comp:362-395` | 土 (LAI+1)(rai+rar+rac+rwcs+rbs)；叶每面 2(LAI+1)(rai+rar+rac+70/LAI√) | 土 above + rws + rbs（`ue_soilPathResistance`）；叶每面 2·(LAI·above + 70√(w/u_z0))（`ue_leafPathResistancePerLeaf`），林下植被 above 加 rwcs | h=1、LAI=3、U=3 时土壤阻抗 380 → ≈95 s m⁻¹（÷4），单叶面积叶阻抗 172 → ≈129 s m⁻¹（−25 %） |
| §1.6 | `aeresist.comp:268-300`（城市气动条目）、`command.cpp:690-725` | d=2h/3、z0=max(h/10,0.01)；街谷 neutralExchange（Masson） | Macdonald d、z0（λp、λf 来自 `fluidParameters.unifiedExchange.zw`：工程 `urbanAerodynamics.planAreaIndex/frontalAreaIndex`，缺省 0.3/λp）；街谷 `urban::macdonaldExchange`（与 fe 同函数）给路面系数、U_can、屋顶风、outlet | h=15、λp=0.3：d 10.0 → 8.3 m；屋顶风 +20 % 左右 |
| §1.7 | `fluid_coupling.glsl:317-371`（`voxelDoe2Coefficient`、`surfaceExchangeRaa`、`surfaceSensibleSlope`）、`aeresist.comp:120-150`、`evapo.comp:168-196`、`budget.comp:248-300、:508-530` | 建筑/物体 8.3+4.1·max(uh, 0.5u_local)；船体 min(·, 8.3+4.1U_rel)；街谷墙 Rowley 11.8+4.2√(U_can²+(u*+w*)²)；屋面 Masson 系数 | DOE-2 h(ΔT, cosΣ, V, R_f)，按每个状态的 ΔT 求（aeresist 把面心局地风 V 编码为 raa = −V）；V：流场开时贴面解析风，否则冠内指数廓线/冠上对数廓线换到面心高度；街谷墙 V=U_can、屋面 V=屋顶风；船体 V=相对风；R_f：船体 1.11，其余 1.52；乘材质 convectiveScale；斜率含 h_n 随 ΔT 项；街谷气温由各面自己的 g_i 闭合（EBState.urbanTemperature/urbanHeat 改为 Σg(T−Ta)、Σg） | U=3、ΔT=10 K 立面：20.6 → 约 10–12 W m⁻² K⁻¹（−45 %）；城市墙/屋面较 Rowley 降 2–3 倍，白天表面升温数 K |
| §1.7 路面 | `command.cpp`、`evapo.comp:183`、`budget.comp:256` | Rowley 墙/路共用系数 | 路面 ρcp/ra_road（对数律 h/2、z0=0.05、Kanda kB⁻¹，风 U_can；`urban_aerodynamics.h`） | 与 st 路面同法 |
| §1.8 | `aeresist.comp:120-133` | 枝干 scale·(18+8U) | Churchill–Bernstein `ue_cylinderConvection(V, D=0.1, ν)`·scale | U=3：42 → 约 16–20 W m⁻² K⁻¹ |
| §1.13 | `voxeleb/shader/biochemical.comp:85-205、:300-320、:340-395` | RH = evapo 更新的叶面水汽压/es、Cs = 叶面 CO2、Ci = Cs(1−1.6/(mRH)) 闭式、g0 并联 | `ballBerryLeaf(P, T, Q, Ca_局地, ea, gb)`：Ci 二分（`ue_bbCiTarget/ue_bbBisectUpdate`，`UE_BB_MAX_ITERATIONS`），e_s、Cs 自洽，gb = velocityToMolar(2/raa_每面)；阳叶朝向类的叶能量平衡在凝露时绕过 rcw | 与 st/fe 同法：白天 gs 增大（st 报告叶温 −0.1…−3 K）；夜间凝露 LE 增大 |
| §1.13 MD12 | `voxeleb/shader/biochemical_m12.comp:55-110（m12Net）、:395-450` | Ci 闭式 Cs(1−1.6/(m·RH·胁迫))、无 g0 | 同一 Ball–Berry 自洽二分（斜率 m·胁迫，Ci 下限 Γ*/9.9 ppm，g0 = leafBio.BallBerry），光合按 Ci 反复求值 | 同上；MD12 首次计入 g0（与 fe MD12 一致） |
| §1.14 | `fluid_coupling.glsl:56-82` `localSoilResistance`、`evapo.comp:186-196`、`budget.comp:278-290` | 常数 rss × 参考SMC/局部SMC；θ<0.03 LE=0 | 缺省 Sellers `exp(8.206−4.255θ/θs)`（θs=SatWater）；`rssMethod="constant"` 为材质常数（不再缩放，与 fe/st/Python 一致）；删干土截断 | θ=0.10：500 → 1424 s m⁻¹；θ=0.30：167 → 215 s m⁻¹ |
| §1.15 | `evapo.comp:191`、`budget.comp:282-286`、`biochemical.comp`（叶能量平衡） | LE = ρ/(ra+rss)…（已带符号） | e_a ≥ e_s(T) 时 r = ra（`ue_vapourResistance`） | 晴夜凝露 |LE| 增大数到数十 W m⁻² |
| §1.16 | `fluid_coupling.glsl:84-104` `localSoilThermal`、`evapo.comp`/`budget.comp`/`updateTp.comp` 方法 1/2 | 方法 1：常数 cs·ρ、λ；方法 2：C + 4.195e6(θ−θref) | 土壤缺省 Johansen（k、C 随局部 θ），`thermalMethod="constant"` 为材质常数（孔隙水热容 4.186e6） | θ 0.1→0.3：k 约 0.6→1.4 W m⁻¹ K⁻¹ |
| §1.17 | `functions.glsl:1801-1860`（`soilColumnThickness`、`Soilheatflux`、`soilHeatFluxSurfaceDerivative`）、`global.glsl:92-96`/`structs.h:56-61`（`SOIL_COLUMN_LAYERS=17`、`TLAST_STRIDE=17`）、`evapo.comp:336-350`、`updateTp.comp:216-248`、`buffer.cpp:131、:939-990`、`voxeleb.cpp:1078-1081、:1393-1440、:1505-1528` | 8 节点 0–1 m，底部 Dirichlet（Tsoil），表面半格储热 | 17 个单元（1 cm×1.3 到 3 m，与 fe/st 同），单元中心有限体积，上边界 Ts（半层距离），下边界零通量；G = k/(½Δz₀)(Ts−T₀)；初值按单元中心深度/3 m 由表面线性过渡到 Tsoil | 多日起转后不再被 1 m 处固定温度钳住；首个时间步 G 较大（CPU 例 372 W m⁻²，从均匀初值起步） |
| §1.19 | `aeresist.comp:152-160`（`waterRaa`）、`:302-310` | 水面走裸地/冠下分支 z0h=z0m | `ue_charnockSolve` + `ue_kbBrutsaertSmooth` + `ue_bulkResistance`（z−d=max(zref,2)），所有水体 | U=3 m/s 时 ra 约 111 → 与 fe 相同口径（库：中低风 kB⁻¹ 可为负） |
| §1.4 覆盖 | `structs.h:398-399`、`fileio_json.cpp:295-299`、`voxelebio.h:203-207`、`voxeleb.cpp:246`、`command.cpp:702` | ve 无覆盖 | `control.heatRoughnessKb>0`（≤25）覆盖裸土 kB⁻¹（与 fe 同键），经 `urbanWinds.w` 传入 | — |
| §1.14/§1.16 键 | `structs_cg.h:625-630`、`parameters.h:460-463`、`fileio_json.cpp:806-810` | — | 材质 `rssMethod`（缺省 sellers）、`thermalMethod`（缺省 johansen），与 fe soilSet 同键 | — |
| CPU 回退 | `voxeleb/cpu_soil_energy.cpp/.h`（重写）、`voxeleb/cpu_voxeleb.cpp:333-336、:398-414、:458-460` | 中性对数廓线 z0h=z0、Kondo–Ishida（已被删除的 groundExchange，编译不过）、θ<0.03 截断、8 节点 1 m Dirichlet；要求 MOST 关 | 与 GPU 同公式：Yang kB⁻¹ + bulkResistance、Deardorff w*、可选 MOST（平坦土壤即场景）、凝露旁路、无截断、17 层零通量；Sellers/Johansen 在 cpu_voxeleb 按材质求；**不再要求 MOST 关**（否则 MOST 缺省开后平坦土壤工程会失去 CPU 回退） | 见 §0 测试输出 |
| 诊断 | `voxeleb.cpp:1247-1256` | — | energy_balance 诊断新增 `sceneConvectiveVelocity_m_s`、`sceneMeanSensibleHeat_W_m2`、`urbanCanyonWind_m_s`、`urbanRoofWind_m_s` | — |
| 测试 | `tests/histream/cpu_voxel_soil_test.cpp` | 逐位断言 318.358 K、6 次迭代、底部 Dirichlet | 物理一致性断言（收敛、零通量平衡、凝露 LE<0、方法 2 顶层升温且底层不变、MOST 不升温） | — |

## 2. GUI / 工程缺省需改之处（建议，src/ 与 python/ 不在本代理范围）
1. `project-schema.js`：`control.stabilityCorrection` 缺省 true（fe/ve 引擎已缺省开；GUI 新工程已开，但旧工程缺字段时现在也开）；新可选键 `control.heatRoughnessKb`（0 = 公式，>0 覆盖，fe/ve 通用）；`meteo.elevation`（m，FacetEB SPA 视差）。
2. 土壤材质（fe soilSet、ve Soil）新键 `Satwater`（θs）、`rssMethod`（`sellers`|`constant`）、`thermalMethod`（`johansen`|`constant`）；GUI 宜给下拉选项，缺省 sellers/johansen。原 `rss`、`lambdas`、`cs·rhos` 只在 constant 时生效，界面提示应改。
3. fe 物体材质新键 `roughnessMultiplier`（DOE-2 R_f，0 = 按类别：一般 1.52、玻璃/光伏 1.00、金属/船/车 1.11）；`convectiveScale` 含义变为 DOE-2 h 的附加乘数。
4. `urbanAerodynamics.planAreaIndex`、`frontalAreaIndex`（可选，缺省 λp=0.3、λf=λp；fe 无值时由几何推算）。
5. `indoorHeatTransferCoefficient` 缺省 7.69（fe 墙体、ve 船体钢板）。
6. ve 结果面板“多层土壤温度”现为 17 层、到 3 m（元数据动态，无须改代码，但说明文字“0–1 m 8 层”应改）。
7. `light.skyTemperature` 只在无气象的 RT 模式使用；ve/fe EB 的天空温度改由 L↓ 推出，界面说明宜同步。

## 3. docs 修改建议（主代理统一改）
- `docs/runtime-principles.md`（FacetEB/VoxelEB 部分）：MOST 缺省开、ζ∈[−5,1]；Deardorff w*（场景平均 H）替代 Kondo–Ishida；裸土 Yang kB⁻¹ + 整体阻抗、smoothstep(LAI/0.5)；阻抗网络去 (LAI+1)；Garratt φ*；DOE-2（墙/屋面/物体/车辆/船体，R_f 表）、枝干 Churchill–Bernstein、路面对数律+Kanda；Macdonald d/z0；水面 Charnock+Brutsaert；Sellers、Johansen、凝露旁路；方法 2 土柱 17 层到 3 m 零通量；h_in 7.69；长波回退 Prata/Swinbank、天空 (L↓/σ)^¼ 各向同性；Ball–Berry 叶面湿度/CO₂ 自洽（40 次、1e-6 ppm）；Hapke K=1.0；SPA 海拔。
- `docs/theory-manual.md`：上述公式与出处（可引用 formula-lib-report.md §7）。
- `docs/user-manual.md`：§2 的新键与缺省；结果变化提示（裸土白天升温、城市表面升温、叶温降低、ve 土壤剖面 17 层）。
- `docs/code-modules.md`：`facetphysics::groundExchange`、`urban::neutralExchange/surfaceCoefficient/convectiveVelocity` 已删除；新 `facetphysics::doe2Exchange`、`urban::macdonaldExchange`；`fluid_coupling.glsl` 新函数 `surfaceExchangeRaa/surfaceSensibleSlope/voxelDoe2Coefficient/localSoilThermal`；`FluidParameters.unifiedExchange/urbanWinds`、`SoilSet.rssMethod/thermalMethod`、`TLAST_STRIDE/SOIL_COLUMN_LAYERS`；`cpu_soil_energy` 新字段。
- `docs/forcing-metadata.md`：VoxelEB 气象文件 Rli 缺测（≤0）时按晴空参数化（Prata/Swinbank）补，不再报错。

## 4. 未做项、风险与理由
1. **ve legacy 管线不再逐位兼容**：规范要求 legacy 只为旧工程兼容；为保证“各引擎同一公式”，本次只保留 1/L 取 XML L 这一点，ψ、网络、kB 等均为新式（与 fe 关 MOST 时一致）。
2. **DOE-2 斜率与风向**：ve 无风向，迎/背风取平均；ve 建筑“面数”恒为 1（体元面），fe 薄壳为 2。ve 枝干直径无数据，用 D=0.1 m。
3. **ve 显存**：`TLAST_STRIDE=17` 使温度缓冲约 ×2.1；若大场景显存紧，可改为只给方法 2 土壤体元单独分配土柱缓冲（需新绑定，未做）。
4. **w* 迭代成本**：ve 每轮 EB 都读回 EBState，w*/场景 H 未收敛时重算一次 aero（一次 dispatch）；对大场景多几次 aero 派发。
5. **fe 地类级 kB⁻¹ 覆盖**（classTable `ground.heatRoughnessKb`）只对 st 有意义；fe/ve 只支持全局 `control.heatRoughnessKb`。
6. **ve 局地闭合（fluid.localExchange）**的叶 140√(w/u) 与土 ln² 近似（B10 方法选项）未改；该模式下 MOST 仍被关闭（原逻辑）。
7. **未整景回归**：建议主代理构建后跑 VoxelEB 城市、植被、水体、船体各一例与 FacetEB 城市/作物例，重点看：裸土与城市表面白天温度、叶温、夜间凝露 LE、ve 土壤剖面输出与 GUI 显示。
8. **Python 镜像**（stream-jax 的 fe/ve 变体）由 unify-pyf2 跟进；已告知其 ve 的 w* 不论 MOST 开关都更新、constant rss 不缩放等约定。
9. 共用库未改（unified_exchange.h/.glsl 只读）。
