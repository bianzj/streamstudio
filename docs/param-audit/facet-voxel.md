# StreamStudio 参数外置审计：faceteb / facetrt / voxeleb / voxelrt / raytracing / shared

路径都相对于 `C:\work\streamstudio\models\engine\`。本次只读，没有改动任何文件。

## 1. 总体结论

这几个引擎读取的外置参数集中在工程 JSON（`fileio_json.cpp`、`facetrtcore.cpp` 把 JSON 转成 XML 的段落）和 `light`/`meteo`/`control` 几节。classes.json 和运行配置（`config.cpp`）只被 STREAM 影像模拟使用，FacetEB、VoxelEB、RayTracing 都不读它们。

所以 classes.json 已有的很多参数在这里各自又写死了一份，例如空气动力学系数、O₂、土壤储热比例、参考高度。有几处数值已经不一致：
- 稳定度函数 ψm 用的常数：VoxelEB 中性分支是 1.557963，其他地方是 π/2；
- Stefan–Boltzmann 常数 σ 有三种取值；
- VoxelEB 与 FacetEB 的缺省 Vcmax 和 m 不同；
- 土壤缺省热惯量与 classes.json 不同；
- VoxelEB 的 CPU 和 GPU 对初始土壤温度 Tsold 的有效范围不同。

光合（Collatz、MD12）、自由对流、叶边界层等经验常数在 C++、GLSL、VoxelEB 着色器里各抄一份。目前数值一致，但没有统一来源，改一处就会出现分歧。

建议新增一个引擎共用的物性/经验参数资源（例如 `resources/shared/engine_physics.json`，分为 aerodynamics、photosynthesis、soil、convection、hapke 几节），再给 EB 引擎的运行配置增加 `numerics` 节。

## 2. 写死参数清单

| 优先级 | 类别 | 文件:行号 | 参数/常数 | 当前值 | 含义 | 建议外置到哪里 |
|---|---|---|---|---|---|---|
| 高 | A·绕过 | faceteb/shader/energy_math.glsl:112、:176；shared/physics/facetrtcore.cpp:1609 | 大气 O₂ | 209（‰） | Collatz 与 Farquhar 的氧分压 | 推送常量新增 o2，取值来自 `meteo.Oa`；classes.json 的 `atmosphere.o2` 已有同一参数 |
| 高 | A·绕过 | shared/io/fileio_json.cpp:903（只读 Ca）；shared/histream/structs.h:503；shared/io/fileio.cpp:2069 | VoxelEB 的 Oa | 209，JSON 和 XML 都不读 | 着色器用 `ubom.meteo.Oa`，但这个值从来没有被赋值 | `meteo.Oa` 配置键（同上） |
| 高 | A·绕过 | shared/physics/energyphysics.h:347、:367、:370、:407、:353 | cd、cr、cssoil、cd1、psicor、土壤边界层阻抗 rbs、裸地 z0 | 0.2、0.35、0.01、20.6、0.2、10、0.01 | FacetEB 冠层空气动力学 | 共用资源的 `aerodynamics` 节；classes.json 的 `aerodynamics.*` 已有同名项 |
| 高 | A·绕过 | shared/shader/histream/global.glsl:169-173；voxeleb/shader/aeresist.comp:365、:473 | CD、CR、CD1、PSICOR、CSSOIL、rbs、z0m | 同上 | VoxelEB 用的是全局宏；aeresist.comp:387-393 本来按 `aeros[aeroId]` 逐类取值的代码被注释掉了 | 同上，在 GPU 侧给 AeroCond 补字段 |
| 高 | A·绕过 | faceteb/shader/energy.comp:227；facetrtcore.cpp:7961；global.glsl:28（GST）、budget.comp:210、:348；voxeleb/cpu_soil_energy.cpp:15 | 简单法土壤储热比例 G/Rn | 0.35 | 土壤温度方法 0 | 运行配置已有 `temperature.energy.soilHeatFraction`（imaging/config.cpp:782），EB 引擎应读同一个键 |
| 高 | A·不一致 | shared/io/fileio_json.cpp:779 对比 facetrtcore.cpp:4165-4166、shared/physics/leafbiochemistry.h:33-34 | 叶片缺省 Vcmax 和 m | VoxelEB 80 / 9；FacetEB 60 / 8 | 物化参数缺字段时的回退值 | 共用的缺省材料库，例如 `resources/shared/default_materials.json` |
| 高 | A·不一致 | facetrtcore.cpp:4006-4008、fileio_json.cpp:794 对比 facetrtcore.cpp:266-269 和 classes.json `soil.*` | 土壤 rss、cs、rhos、λ | 2000；1180×1800（Γ≈1814）；OBJ 直接输入时 rss=120；classes.json 中 rss=200、热惯量 Γ=1418.4（C=1.298e6，见 config.cpp:753） | 土壤蒸发阻抗与热惯量 | 缺省材料库，并与 classes.json 对齐 |
| 高 | A·不一致 | facetrtcore.cpp:4230、:6480；imaging/classes.cpp:364 对比 fileio_json.cpp:897、structs.h:507、classes.json:22、imaging/config.h:209 | 参考高度 z | 10 对 15 | 空气动力学参考高度的缺省值 | 统一为 `meteo.z` 一个缺省值 |
| 高 | A·不一致 | voxeleb/cpu_voxeleb.cpp:345 对比 voxeleb/voxeleb.cpp:286、facetrtcore.cpp:6485；缺省值见 fileio_json.cpp:898 与 structs.h:510 | Tsold 有效范围与缺省值 | CPU 220–373 K；GPU 150–400 K；统一后的温度限幅是 175–380 K；缺省 300（K）对结构体初值 25（注释写的是 °C） | 初始土壤温度 | 统一范围；缺省值写进文档和 schema |
| 高 | A·绕过 | facetrtcore.cpp:998-999；shared/shader/histream/background_hapke.glsl:107；facetrt/shader/spectral.comp 中 Hapke 段 | Hapke 参数 B0、h、g | 1、0.1、0 | 背景方向性反射 | SoilSet 已有 hapkeB0/H/G 字段（structs_cg.h:595-597），但只有 XML 路径读取（fileio.cpp:449），JSON 路径和背景权重函数都不读；应改为读材料参数 |
| 高 | A·不一致 | faceteb/shader/energy.comp:140 对比 aeresist.comp:674、voxeleb/shader/fluid_coupling.glsl:222 | 物体/建筑/船体的强迫对流换热系数 | FacetEB 用 5.8+4.1√U；VoxelEB 用 8.3+4.1U，枝干用 18+8U（aeresist.comp:681） | 同一类对象两个引擎用了不同的经验式 | 共用资源的 `convection` 节（系数和公式类型都外置） |
| 中 | A | energy_math.glsl:118-130；facetrtcore.cpp:1620-1633；voxeleb/shader/biochemical.comp:102-132 | Collatz 常数：Kc25 350e-6、Ko25 450e-3、特异性因子 2600、Q10 为 2.1/1.2/1.8/0.75、Kpep=Vcmax/56、θ 为 0.8/0.98、Kf 0.05、Kp 4、Kd 线性式、minCi 0.3/0.1、Rd 高温项 1.3 | — | 三份抄写，目前一致 | `resources/shared/photosynthesis.json` 的 collatz 节 |
| 中 | A/D | energy_math.glsl:178-203；biochemical_m12.comp:240-307；leafbiochemistry.h（CPU 实现） | MD12 Farquhar 参数：活化/失活能、熵项、404.9/278.4/2862、2.68、2.33、gbs 0.0207/0.4806、Vpr 80 等 | — | 三份抄写 | 同上，md12 节，按 C3/C4 分表 |
| 中 | A | facetrtcore.cpp:7946、:8094；budget.comp:320；evapo.comp:202 | 干土判据 | 含水量 < 0.03 | 低于此值不蒸发 | soil 节（`dryMoistureThreshold`） |
| 中 | A | energy_math.glsl:253、:264；energyphysics.h:430、:436；fluid_coupling.glsl:306、:316 | 自由对流系数 0.0025，温差上限 60 K | — | Kustas & Norman 型地面自由对流 | convection 节 |
| 中 | A | energyphysics.h:400；aeresist.comp:353（写作 140=2×70）、:622、:722 | 叶边界层系数 | 70 | rb = 70·√(w/u) | aerodynamics 节 |
| 中 | A | aeresist.comp:421-423 | 城市冠层 d、z0m、zr | 2h/3、h/10（下限 0.01）、2h | 城市粗糙度 | aerodynamics.urban 节 |
| 中 | A | facetrtcore.cpp:4024、:271 | 缺省单位面积热容 | 光伏 12000、叶片 1000、其他 60000 J m⁻² K⁻¹ | 薄壳储热 | 缺省材料库 |
| 中 | A·不一致 | facetrtcore.cpp:3967、fileio_json.cpp:666、shared/histream/compo.cpp:330 对比 facetrtcore.cpp:262 和 classes.json `leaf.reflTir` | 热红外反射率缺省值 | 0.05；结构体初值 0.03；classes.json 0.025 | 发射率约 0.95 / 0.97 / 0.975 | 缺省材料库 |
| 中 | A·不一致 | facetrtcore.cpp:3973、:4534；fileio_json.cpp:683 对比 classes.json `soil.optics.brightness` | BSM 亮度缺省值 | 0.5 对 0.25 | 土壤光学 | 缺省材料库 |
| 中 | A | compo.cpp:477-478、:506 | BSM 模型常数 SMCp、水膜厚度、干阈值 | 0.25、0.015、0.05 | 湿土反射率 | soil.bsm 节 |
| 中 | D·重复 | facetrtcore.cpp:226-233 与 shared/shader/histream/mwir_solar.glsl:43-49；kMwirSkySolarRatio 见 facetrtcore.cpp:233 与 mwir_solar.glsl:58 | 2.5–6 µm 太阳光谱形状表（36 点）及天空比 0.0847 | — | 由 Esun_.dat 离线换算后写进代码 | 运行时从 `resources/shared/Esun_.dat` 计算，或单独存成资源文件 |
| 中 | A·不一致 | mwir_solar.glsl:84 对比 facetrtcore.cpp:210-211、:901 | 缺省短波总量 | Haurwitz 公式 1098·cos·e^(−0.057/cos)；FacetRT 用 700·cos+50 | 未设 `light.shortwaveIrradiance` 时的回退值（文档有说明） | `light` 节统一缺省模型 |
| 中 | A·不一致 | shared/shader/histream/water_brdf.glsl:47 对比 shared/shader/histream/surface_brdf.glsl:55 | Cox–Munk 斜率方差 | 固定 0.01324；另一处为 0.003+0.00512U | structs_cg.h:638 注释写的是 "≤0 时由风速推导" | 水体材料参数 |
| 中 | A·需确认 | shared/histream/structs.h:437、fileio_json.cpp:918 对比 global.glsl:169 | 流体拖曳系数 | 0.3，而冠层 CD 已在 2026-11-28 统一为 0.2 | 含义可能不同，需要确认 | `fluid.dragCoefficient` 已是配置键，只需统一缺省值 |
| 中 | B | energy_math.glsl:22-24、:140、:145、:232 | 气孔二分 24 次、ln rs 容差 0.01；Ci 二分 24 次、容差 0.01；叶温牛顿 32 次、容差 0.01 K | — | FacetEB 叶片求解 | `control.numerics.leaf` |
| 中 | B·重复 | energy.comp:237-238 与 energyphysics.h:39、:43、:50；cpu_soil_energy.cpp:16 | 能量闭合判据 | 2 W m⁻²、0.5 K、0.1 % | GPU 和 CPU 各写一份 | `control.numerics.energy` |
| 中 | B | energy.comp:105、:192；global.glsl:180；cpu_soil_energy.cpp:21 | 牛顿单步限幅 | ±5 K | 温度更新阻尼 | 同上 |
| 中 | B | voxeleb/command.cpp:672、:751；cpu_soil_energy.cpp:158；budget.comp:287-288 | VoxelEB 生理迭代 25 次、能量迭代 50 次、阻尼表 0.5/0.3/0.2 与 0.9/0.5/0.25 | — | 不读 `temperatureRelaxation` | `control.numerics.voxelEnergy` |
| 中 | B | shared/physics/facetrt_vulkan.cpp:3189-3190；facetrtcore.cpp:208 | 长波 Jacobi 迭代：冷启动 64、热启动 16；kIterations 64 | — | 辐射度求解 | numerics |
| 低 | B | facetrtcore.cpp:196-209 | 可见性光栅 1024 / 64 层；大场景 2048 / 16 层；大场景阈值 1000 m；半球方向 40；补地面格数 48 | — | 部分可用环境变量覆盖 | `control.facetVisibility.*` |
| 低 | B | facetrt_vulkan.cpp:57-58、:2746；facetrtcore.cpp:6491 | 可见性射线 3×24；太阳抖动 4×4；冠层柱边长 = 范围/256，不小于 1 m | — | 采样数 | numerics |
| 低 | B | raytracing/shader/offline.rgen:532、:542、:552；raytracing/cpu_raytracing.cpp:214-215、:219 | 俄罗斯轮盘从第 3 次反弹开始、存活率下限 0.05；射线 ε 1e-4、1e-3 | — | 路径追踪 | `control.rr*` |
| 低 | B | voxeleb/buffer.cpp:320-321；voxeleb/shader/fluid_lbm.comp:72、:283；voxeleb/cpu_fluid_lbm.cpp:200 | LBM 格子速度上限 0.18、入口 0.08；松弛时间 τ ∈ [0.52, 1.95] | — | 稳定性约束 | `fluid.numerics` |
| 低 | B | facetrtcore.cpp:1714；global.glsl:89、:92 | 土壤记忆模态：12 个，时间尺度 3.15e8 s 至 30/(n·dt)；TLASTNUM 8 | — | 土壤方法 1 的历史项 | numerics，需同步 structs.h |
| 低 | B | aeresist.comp:513、:656、:684；cpu_soil_energy.cpp:72 | raa 非法时回退 | 50 s m⁻¹ | 降级用的回退值 | 应标注为回退值，并写进诊断输出 |
| 低 | A | shared/histream/structs_cg.h:63-64、:68 | LightSet 缺省：direct 0.9、diffuse 0.1、天空温度 150.1 K | JSON 缺省为 0.8 / 250 K | 代码里已标 DEFERRED | 与 `light` 缺省统一 |
| 低 | A | compo.cpp:214；voxelrt/buffer.cpp:94；compo.cpp:445 | 热状态回退 300/300 K（JSON 缺省 305/295）；水体占位：混合层 1.0 m（引擎回退 0.5、新工程 2） | — | 无对应条目时的占位 | 缺省材料库 |

## 3. 不一致与重复清单

1. **ψm 中的 π/2**：global.glsl:88 的 `PID2=1.557963` 被 aeresist.comp:113（VoxelEB 中性分支）使用；energyphysics.h:319 和 fluid_coupling.glsl:363（VoxelEB 的 MOST 分支）用的是 1.5707963。代码注释（aeresist.comp:110-111）已承认 ψm 因此偏小 0.0128，但至今没改。这属于 C 类常数，应改回 π/2。
2. **σ 有三种取值**：
   - 5.670374419e-8：physical_constants.h:16、global.glsl:163、facet_thermal_shared.h:9；
   - 5.6704e-8：functions.glsl:435、:440（`Stefen_Boltzmann`）、shared/histream/energy_output.h:68、cpu_voxeleb.cpp:35；
   - 5.67e-8：cpu_soil_energy.cpp:13。

   budget.comp 在同一次牛顿迭代里混用：:180 的发射项用 5.6704，:397 的导数用 SIGMASB。
3. **O₂**：classes.json 和 `MeteoMeta.Oa` 都有，但 FacetEB 写死 209（三处），VoxelEB 从不读取 Oa。
4. **空气动力学系数**：classes.json、global.glsl、energyphysics.h 各一份，目前数值一致；VoxelEB 原本逐类取值的代码被注释掉了。
5. **土壤储热比例 0.35**：四份写死，另有一份在 STREAM 侧可配置。
6. **叶片缺省参数**：VoxelEB 用 Vcmax 80、m 9；FacetEB 和 leafbiochemistry.h 用 60、8。Tcor 缺省为 0，而 classes.json 的 `temperatureCorrection` 缺省为 true（引擎不同，但同名参数的缺省方向相反）。
7. **土壤缺省参数**：rss 有 2000（JSON）、120（OBJ 直接输入）、200（classes.json）三个值；热惯量 1814 对 1418.4；BSM 亮度 0.5 对 0.25；热红外反射率 0.05、0.03、0.025 三个值。
8. **参考高度**：10 对 15（classes.cpp 自身的回退值 10 也和 classes.json 的 15 不同）。
9. **Tsold**：有效范围 220–373（VoxelEB CPU）、150–400（GPU）、175–380（统一后的温度限幅）；缺省值 300 K 与结构体初值 25（°C）不一致。
10. **饱和水汽压限幅**：energy_math.glsl:67 和 facetrtcore.cpp:1522 用 [175, 380] K；fluid_coupling.glsl:39 仍是 ±80 °C；functions.glsl:190-196 的 `es_fun` 不限幅。
11. **对流换热式**：FacetEB 5.8+4.1√U，VoxelEB 8.3+4.1U。
12. **Collatz、MD12、自由对流 0.0025、叶边界层 70、干土阈值 0.03**：都是 3–4 份抄写，目前数值一致。
13. **MWIR 光谱表和 0.0847**：C++ 和 GLSL 各一份（注释要求手工保持一致）。
14. **结构常数的重复**：
    - `MAX_FRAGMENTS 256` 在 faceteb 与 facetrt 的着色器里共 6 处；
    - `kMaximumRasterLayers` 在 facetrtcore.cpp:200 是 64，在 facetrt_vulkan.cpp:54 是 256，名字相同、值不同；facetrtcore.cpp:201-204 的注释写 256，实际的 `kMaximumCpuRasterLayers` 却是 128；
    - 半球方向数 40 在 facetrtcore.cpp:207 和 facetrt_vulkan.cpp:1401 各写一次；
    - `NUM_VNIR 2001 / NUM_BAND 2002` 在 7 个着色器、global.glsl:94 和 :130（另有 `BANDNUM 2162`）、cpu_voxeleb.cpp 里都有定义。
15. **C 类常数的重复写法**：
    - cp=1004 / κ / g：在 voxeleb/command.cpp:232 和 cpu_soil_energy.cpp:14、:67 重新定义；
    - 水汽分子量比 0.62154…：在 energy.comp:63 和 facetrtcore.cpp:216 写成字面量；
    - M_air：energy_math.glsl:155、:210-211 写成 0.02896 / 28.96；
    - 气体常数 R=8.31：global.glsl:167、energy_math.glsl:159、leafbiochemistry.h:90 各一份，且不在 physical_constants.h 里（这是 SCOPE 的取值）；
    - Planck c1、c2：facetrtcore.cpp:942-943、voxeleb.cpp:65-66、voxelrt.cpp:42-43、functions.glsl:381-406 各一份；
    - 湿空气密度中的 287.05 / 0.378：global.glsl:133 和 cpu_soil_energy.cpp:27 各一份；
    - 汽化潜热 L(T)：energy_math.glsl:74、facetrtcore.cpp:1546、budget.comp:272、evapo.comp:171 各一份。

    这些数值都一致，建议都从 physical_constants.h 取值，或者由它生成 GLSL 头文件。
16. **失效引用**：physical_constants.h:9 指向 `C:\work\streamsim\diffinv\settings\defaults.toml`，这个文件不存在。

## 4. 配置键存在，但缺省值只写在代码里或与文档不符

- 文档已经覆盖：`couplingIterations`、`temperatureTolerance`、`temperatureRelaxation`、`spectralAccelerationWidth`、`facetSensitivity*`、`Tsold`、水体和船舶参数，都在 docs/runtime-principles.md 和 user-manual 里。
- 只有键名、没有缺省值：user-manual.md:937 列出了 `m`、`BallBerry`、`kV`、`Rdparam`、`Tyear`、`beta`、`qLs`、`kNPQs`、`Tcor`，但没写缺省值，而且两个引擎的缺省值不同（见第 2 节）。
- 在 docs/*.md 里搜不到：`BSMBrightness`、`BSMlat`、`BSMlon`、`refTirWet`、`hapkeB0/H/G`（且只有 XML 路径读取）、FacetEB 缺省热容 12000/1000/60000。
- docs/runtime-principles.md:1970 仍写 VoxelEB 温度限幅为 [220, 373] K，代码早已是 [175, 380] K（global.glsl:178-179）。另一处应当保持写死的 220–373 出现在 cpu_voxeleb.cpp:345 的 Tsold 校验里，见第 3 节第 9 条。

## 5. 建议保持写死的项目

- **数学常数与几何求积**：π 系列；`DIFFUSE_DIRECTIONS[64]`（global.glsl:222，下标顺序被 `Canopy.diffuseG` 依赖）；LIDF 的 cos/sin 表；D3Q19 速度与权重（fluid_lbm.comp:38-61、buffer.cpp:506）；黄金角、Gauss–Legendre 节点。这些是算法本身的一部分，不是参数。
- **数据布局和协议**：绑定号 `B_*`、PNanoVDB、`EMPTY_KEY`、`REPLICA_BIT`、工作组尺寸、EB 状态定点缩放（1e4、100、10）、P/I/F 槽位。改了会破坏 C++ 与 GLSL 的二进制约定。
- **光谱网格与单位约定**：400–2400 nm、1 nm 间隔；2.5 µm 光学/热红外分界；"大于 50 视为 nm"；PAR 截断下标 301。这些是结构常量。重复定义的问题应集中到一个头文件解决，而不是做成配置。
- **真正的物理常数**：σ、c1/c2、g、κ、N_A·h·c、cp、M_air、M_H2O、R_d、273.15。值留在代码里，但只保留一个来源（第 3 节第 2、15 条）。
- **数值安全常数**：dexp/dlog 的级数项数、溢出阈值（energy_math.glsl:32-50）、判别式相对容差 1e-12、各种防除零下限（1e-6、0.05 m/s 风速下限等）。研究人员不会调这些，外置反而增加出错面。
- **标准算法系数**：ΔT 多项式（shared/histream/utils.cpp:689-721，Espenak–Meeus）、sRGB/Rec.709 系数（reflectance_texture.cpp:37-39、:235）、HDRF 参考辐照度里的 0.5·diffuse 约定（offline.rgen:291），都来自外部标准或公开约定。
