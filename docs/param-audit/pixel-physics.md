# StreamStudio 能量平衡与光学模块：写死参数审计（pixeleb / shared/physics / shared/optics）

## 1. 总体结论

主要问题不是"没有外置机制"，而是 **classes.json 里已有的几项参数，在代码里被别处的值覆盖或绕过**：
- 土壤 EB 用的热物性和表面阻抗来自运行配置的写死缺省值，classes.json 的 `soil.conductivity / thermalInertia / surfaceResistance / resistance` 对土壤 EB 不起作用。
- `canopy.leafProjection` 和 `atmosphere.referenceHeight` 能解析，但没有任何地方使用。
- 城市模型自带 kB⁻¹、土壤边界层阻抗和重力值，不读地类表。

PixelEB 的大量经验系数仍写在 energy.cpp 和 urban_energy.cpp 里，包括 Raupach 阻抗网络的辅助系数、Collatz 光合常数、Sellers 和 Johansen 系数，以及土柱几何。其中 Sellers 和 Johansen 是当前缺省路径（`sellers` / `moisture`），直接决定土壤潜热和储热，最值得优先外置。

FacetEB（energyphysics.h、leafbiochemistry.h）的 `aerodynamics()` 和 MD12 系数完全写死，与 classes.json、global.glsl 各存一份，目前数值一致，但没有单一来源。

`python/stream-jax/settings/defaults.toml` 已经按节列出了上述大部分系数并注明 C++ 出处，但 C++ 引擎不读它。最省事的做法是让引擎读同一份参数资源。

---

## 2. 写死参数清单

类别：A 模型参数 / B 数值控制 / C 物理常数 / D 数据表。

| 优先级 | 类别 | 文件:行号 | 参数/常数 | 当前值 | 含义 | 建议外置到哪里 |
|---|---|---|---|---|---|---|
| 高 | A·绕过 | pixeleb/pixeleb.cpp:241-244（缺省见 config.cpp:746,768-769、config.h:199） | 土壤导热率、体积热容、表面阻抗、阻抗方法 | 1.55 / 1.298e6 / 200 / 缺省 sellers | 土壤地类一律用运行配置值覆盖 classes.json `soil.*` | 改为"配置给了才覆盖，否则用地类值"，与 `heatRoughnessKb` 的写法一致（pixeleb.cpp:258） |
| 高 | A·绕过 | pixeleb.cpp:245-247 → energy.cpp:707-715 | Johansen 系数：孔隙度 0.2–0.7、颗粒密度 2700、干土式 0.135/64.7/0.947、固体与水导热 3.0/0.57、Kersten 0.05/0.7、热容 2e6/4.18e6 | 见左 | 缺省 `soilThermal: moisture`（config.h:233），会覆盖上一行 | classes.json `soil.johansen{}`（可逐类覆盖） |
| 高 | A | energy.cpp:425 | Sellers 型 rs = exp(a − b·θ/θs) | a=8.206，b=4.255 | 缺省方法，直接控制裸土 LE | classes.json `soil.sellers{a,b}` 或 `ground.sellers` |
| 高 | A·绕过 | pixeleb/shortwave.cpp:31；cone_energy.cpp:18；urban_energy.cpp:20 | kG（叶投影系数 G） | 0.5 | 消光和光照叶面积；classes.json 的 `canopy.leafProjection` 已解析（classes.cpp:391），但没有任何代码使用 | 改用 `entry.canopy.leafProjection` |
| 高 | A·不一致 | pixeleb.cpp:229（config.cpp:767） | EB 叶片宽带发射率 | 0.985 | 同一次运行中热红外成像用 1−reflTir−transTir = 0.975（thermal_view.cpp:138） | 缺省改为由地类 `leaf.reflTir/transTir` 推导，`energy.leafEmissivity` 只作显式覆盖 |
| 高 | A·死键 | classes.cpp:364；pixeleb.cpp:259 | 气象参考高度 | classes.json 写 15，代码缺省 10，实际使用 config 的 15（config.cpp:758） | classes.json `atmosphere.referenceHeight` 没有被使用 | 二选一：删掉该键，或作为 config 缺省值的来源 |
| 高 | A·绕过 | urban_energy.cpp:245 | 城市整体阻抗 z0h | 0.1·z0（kB⁻¹≈2.3） | 不读地类 13 的 `ground.heatRoughnessKb` = 5 | 用 `surface.ground.heatRoughnessKb` |
| 高 | A·绕过 | urban_energy.cpp:516 | 屋顶和街谷边界层阻抗 rbs | 10 s m⁻¹ | 不读 `aerodynamics.soilBoundaryResistance` | 用 `surface.aero.soilBoundary` |
| 高 | C·不一致 | urban_energy.cpp:483, 644 | 重力 | 9.81 | 全项目其他地方已统一为 9.80665 | 用 `kGravity` |
| 高 | A | energy.cpp:245, 307, 308, 312 | 裸土动量粗糙度 z0 | 0.01 m | LAI=0 和稀疏冠层的整体阻抗、u* | classes.json `ground.roughness`（缺省 0.01） |
| 中 | A | energy.cpp:290 | 叶片边界层系数 | 70 | 70/LAI·√(w/u) | classes.json `aerodynamics.leafBoundaryCoefficient` |
| 中 | A | energy.cpp:260 / :262 | G1 下限 / 粗糙子层顶倍数 | 3.3 / 2.5·hc | Raupach 公式 | `aerodynamics.g1Min`、`aerodynamics.roughnessSublayerFactor` |
| 中 | A | energy.cpp:231 | 阵风 w* 用的对流边界层高度 | 1000 m | 自由对流阵风 | `aerodynamics.gustBoundaryLayerHeight` |
| 中 | A | energy.cpp:76 | 稀疏冠层过渡 LAI | 0.5 | 裸土路径与冠层路径的 smoothstep 过渡 | `aerodynamics.sparseLai` |
| 中 | A | energy.cpp:237；urban_energy.cpp:488 | 参考高度相对冠层顶的余量 | +0.1 m | 冠层高于测风高度时抬高 z | `aerodynamics.referenceMargin` |
| 中 | A | energy.cpp:353-358, 363-370, 385, 390, 392-396, 408-409 | Collatz 常数：effcon 1/5、1/6；kc25 350e-6；ko25 450e-3；Kpep 除数 56；Kd 0.8738/0.0301/0.0773；Q10 2.1/1.2/1.8/0.75；specificity 2600；Rd 高温系数 1.3；minCi 0.3/0.1；θ 0.8/0.98 | 见左 | 叶片气孔阻抗，决定 LE | classes.json 顶层新增 `photosynthesisConstants{}`（defaults.toml `[common.param.collatz]` 已有同名条目） |
| 中 | A | energy.cpp:88, 333；urban_energy.cpp:608, 668 | 汽化潜热 | 2.501e6 − 2361·(T−273.15) | 经验物性 | 可留在代码，但应收成一个函数（见第 3 节） |
| 中 | A/B | heat_conduction.cpp:29-32 | 表面温度历史窗口、土柱深度、顶层厚度、层厚增长比 | 7 h / 2 m / 0.01 m / 1.3 | G 的 surface 和 depth 方法 | 运行配置 `energy.soilColumn{depth,topLayer,growth}`、`energy.heatHistoryHours` |
| 中 | A | urban_energy.cpp:490-492, 497 | 城市位移高度（Macdonald A=4）、z0=0.1h、town z0=min(5, 0.1h) | 见左 | 城市气动参数 | classes.json `urban.aerodynamics{}`（urban_spec.h 已有 `urban` 节） |
| 中 | A | urban_energy.cpp:519, 521, 524-525 | 街谷尺度 0.05·√(wl)、街谷阻抗下限 1.05·roof、街谷风衰减 exp(−0.5·LAI)、70 | 见左 | 街谷阻抗 | 同上 |
| 中 | A | energyphysics.h:347, 367, 370 | FacetEB 的 cd、cr、cssoil、cd1、psicor | 0.2 / 0.35 / 0.01 / 20.6 / 0.2 | 与 classes.json `aerodynamics` 和 global.glsl:169-173 各写一份 | FacetEB 的 XML 材料或共享参数资源，`aerodynamics()` 改为接收参数结构 |
| 中 | A | energyphysics.h:353, 400, 407 | FacetEB 裸地 z0、叶边界层系数、土壤边界层阻抗 | 0.01 / 70 / 10 | 裸地热量与动量共用 z0（相当于 kB⁻¹=0） | 同上，并补上 kB⁻¹ |
| 中 | A | energyphysics.h:430 | 自由对流导度系数、温差上限 | 0.0025 / 60 K | Kondo & Ishida | defaults.toml `[hs.param.free_convection]` 已有，引擎应读取 |
| 中 | A·不一致 | energyphysics.h:182, 190 | 墙体缺省 0.2 m / 1.4 / 2.024e6，室内 295.15 K，h_in 8 | 见左 | FacetEB 墙体（XML 可覆盖，facetrtcore.cpp:5535 缺省 22 °C） | 与城市 T5 缺省（见第 3 节）统一为一个资源 |
| 中 | A·绕过 | leafbiochemistry.h:94 | O₂ 分压 | 209 ‰ | classes.json 有 `atmosphere.o2`，PixelEB 读它（pixeleb.cpp:261），FacetEB 写死 | 作为参数传入 `farquhar` |
| 中 | A | leafbiochemistry.h:106-114, 119, 122, 132, 146-149 | MD12 活化能（46.39、37.83、71.51 等）、2862、kf 3e7、kd 1e8、1.95e8、C4 下限 9.9 ppm、Vpmax 2.33、80、gbs 0.0207/0.4806 | 见左 | 叶片生理 | 新资源 `biochemistry_md12.json` |
| 中 | A | leafbiochemistry.h:33-45 | LeafBiochemistry 缺省：vcmax25 60、m 8、tparam {…, 288, 313, …}、kV 0.6396、Tyear 25、β 0.507 | 见左 | 与 PixelEB 缺省不同（见第 3 节） | 缺省值改由资源提供 |
| 中 | A | soil_tir_emissivity.h:46-49 | 干阈值、湿度尺度、干→湿发射率增量、发射率上限 | 0.05 / 0.25 / 0.03 / 0.995 | 含水量对发射率的修正；PixelEB 侧可用 `soilEmissivityWet` 覆盖，FacetEB 侧不能 | `soil.emissivityMoisture{}` |
| 中 | A | pixeleb/shortwave.cpp:55-56 | Meinel 晴空 DNI 0.7^(AM^0.678)、Kasten–Young 系数 | 见左 | `enforceSolarLimit` 的上限 | `energy.solarLimit{base,exponent}` |
| 中 | D | shortwave.cpp:45-46, 134-138；shortwave_split.h:60-61, 67-71 | Spencer 级数、Erbs 分段多项式 | 见左 | 两处各一份 | 合并成一个共享头文件（数值不必外置） |
| 中 | A | atmosphere_lut.h:398-412, 430；:387 | 无 LUT 时的经验天空：(550/λ)^1.8、0.10、0.025、23/vis、0.55、0.008、天顶发射率 0.72；天空温度缺省 250 K | 见左 | 天空像元的取值 | 运行配置 `atmosphere.empiricalSky{}` |
| 低 | A | atmosphere_lut.h:131 | v1 LUT 的缺省水汽 | 2.0 | 兼容旧格式 | 写进文档即可 |
| 低 | A | urban_aerodynamics.h:34, 39-40, 48, 65 | 屋顶粗糙度 0.15、d=h/3、z0=h/10 且 ≤5、Rowley 11.8+4.2U | 见左 | Masson 城市方案 | defaults.toml `[hs.param.urban]` 已有，引擎应读取 |
| 低 | A | urban_energy.h:39 | 围护结构差分层数 | 3 | 不可配置 | urban_spec 增加 `envelopeLayers` |
| 低 | A | pixeleb.cpp:807-808 | 屋顶和墙面反射率回退值 | 0.2 / 0.25 | 与 urban_spec.h:29 重复 | 删掉，直接用 `UrbanSpec` 的缺省 |
| 低 | A | energy.cpp:856-860；urban_energy.cpp:675 | 温度非有限时的回退 | Ta+2 K / Ta+1 K | 健壮性回退 | `solver.fallbackOffsets` |
| 低 | B | energy.cpp:52-69, 77-78 | 迭代容差、松弛和步长：0.5 W、1.0 W、1e-4、0.02、0.5/0.02/0.5/1.1、±5 m⁻¹、5 K、0.25、4 倍预算 | 见左 | 收敛控制 | 运行配置 `energy.solver{}` |
| 低 | B | energy.cpp:983-984, 992, 1001 | LM 后备：λ₀ 1e-3、预算 4×maxIterations、差分步长 1e-6、8 次尝试 | 见左 | 联合求解后备 | 同上 |
| 低 | B·不一致 | urban_energy.cpp:645, 658, 663, 677, 697 | 城市迭代上限 2×maxIterations、容差 0.5/1.0/1e-4/0.02、温度钳位 180 K、固定松弛 0.5、终验 2.0 | 见左 | 另写一份，钳位与 175 K 不同 | 共用 `energy.solver{}` 常量 |
| 低 | B | energyphysics.h:39, 43, 483, 494, 517-518, 528, 553-554 | 残差阈值 2 W、0.5 K、叶温容差 0.01 K、32 次、24 次、ln 容差 0.01、阻抗范围 1–625000 | 见左 | FacetEB 收敛控制 | FacetEB 配置的 solver 节 |
| 低 | B | energyphysics.h:73, 174 | FacetEB 土柱 12 层 3 m 的层界、墙体 10 单元分布 | 见左 | 网格 | 可以不外置 |
| 低 | B | pixelebio.cpp:203-210, 217；pixeleb.cpp:304 | 强迫质检阈值：190–335 K、300–1100 hPa、60 m/s、80–600 W、1400·μ、5 %；初温合理区间 180–340 K | 见左 | 只用于警告 | `forcing.qc{}`（低优先级） |
| 低 | B | pixelebio.cpp:135, 177；pixeleb.cpp:57 | 过境替换窗口 300 s、首节点 3600 s | 见左 | 时间离散 | 可以不外置 |
| 低 | 缺省只在代码 | liberty.h:8-16 | LIBERTY 缺省参数（cellDiameter 40 等） | 见左 | 已可配置（readParameters），但只有 stream-jax/README 提到 | 写进 engine/docs/stream.md |
| 低 | 缺省只在代码 | terrain_environment.h:36-37 | co2ValleyExcess / co2ScaleHeight | 0 / 500 | runtime-principles.md:640 只列到 soilScaleHeight | 补充文档 |
| 低 | D | liberty_coefficients.h:13 起（421 行 × 5 列）；liberty.cpp:42 | LIBERTY 吸收系数表；折射率 1.4891−0.0005·i | 见左 | 编译进二进制的数据表 | 改成 `resources/shared/liberty_coefficients.csv`，与 optipar_new.csv 同样处理 |

---

## 3. 不一致与重复（单列）

### 3.1 同一参数多处各写一份，且数值或行为不一致

1. **叶片发射率**：EB 用 0.985（pixeleb.cpp:229、config.cpp:767、stream-jax defaults.toml:847、inversion.py:84）；TIR 成像用 0.975（thermal_view.cpp:138）。docs 已说明是"有意"，但同一像元的能量平衡和成像发射率差 0.01，约 0.6 K 量级。
2. **kB⁻¹（热量粗糙度）**，三套模型三个值：
   - PixelEB 用地类值 2–5（energy.cpp:174）；
   - 城市固定 ln10≈2.3（urban_energy.cpp:245）；
   - FacetEB 为 0，热量和动量共用 z0（energyphysics.h:354-355）。
3. **重力**：urban_energy.cpp:483、644 用 9.81，其他地方都是 9.80665（physical_constants.h:17、imaging constants.h:32）。
4. **组分温度下限**：城市 Newton 用 180 K（urban_energy.cpp:663），四组分用 175 K（energy.h:64、energyphysics.h:34、global.glsl:178）。
5. **稳定度函数**：
   - 城市方案有一段用 Businger–Dyer 系数 4.7/15/9，算完即丢弃（urban_energy.cpp:498-510，`(void)k; (void)psi1; (void)psi2`），属于死系数，建议删除；
   - 其余地方用 Paulson 5/16（energy.cpp:121-144、energyphysics.h:315-329、urban_energy.cpp:222-235，后者是第三份拷贝）。
6. **城市位移高度**：urban_energy.cpp:491 用 Macdonald 公式（A=4）；urban_aerodynamics.h:39 用 d=h/3。两套城市方案的 d 不同（z0 都是 h/10，上限 5）。
7. **光合缺省值**，PixelEB 与 FacetEB 不同：

   | 参数 | PixelEB（energy.h:36-44） | FacetEB（leafbiochemistry.h:33-41） |
   |---|---|---|
   | vcmax | 50 | 60 |
   | Ball-Berry 斜率 | 9 | 8 |
   | temperature 第 3、4 项 | 281 / 308 | 288 / 313 |

   classes.json 逐类给值时不受影响，但地类缺字段时两个引擎落到不同缺省。
8. **室内温度和墙体物性**：FacetEB 用 295.15 K、1.4、2.024e6、0.2 m（energyphysics.h:182, 190）；城市 T5 用 297.15 K、1.5、1e6、0.5 m（urban_energy.h:36-38、urban_spec.h:33-36）。
9. **SMC 写法的兼容行为**：soil_tir_emissivity.h:56 把大于 1 的值当百分数（×0.01）；imaging/physics/soil_emissivity.h:54 直接钳到 1（25 会被当成饱和）。常数相同，行为不同。
10. **饱和水汽压导数**：energy.cpp:84 和 urban_energy.cpp:667 用 2.3026 近似 ln10。只影响 Newton 分母，影响很小，但应写成 `std::log(10.0)`。
11. **气体常数 R**：leafbiochemistry.h:90 和 global.glsl:167 用 8.31，CODATA 值为 8.314462。若要对齐 SCOPE，需要核对。

### 3.2 classes.json 或配置里已有，但代码另写死或绕过

- `soil.conductivity / thermalInertia / surfaceResistance / resistance` → 被 pixeleb.cpp:241-244 覆盖。stream-porting.md:73 已说明，但仍是死键，而且 `resistance: "constant"` 与实际缺省 `sellers` 相反。
- `canopy.leafProjection` → 解析后无人使用，kG=0.5 写死在 3 处（shortwave.cpp:31、cone_energy.cpp:18、urban_energy.cpp:20）。
- `atmosphere.referenceHeight` → 解析后无人使用；代码缺省 10，与 config 的 15 不一致。
- `aerodynamics.soilBoundaryResistance` 和 `ground.heatRoughnessKb` → 城市分支不读（urban_energy.cpp:516, 245）。
- `atmosphere.o2` → FacetEB 写死 209（leafbiochemistry.h:94）。
- `aerodynamics.cd/cd1/cr/psicor/cssoil`（classes.json:24-31）→ FacetEB 的 `aerodynamics()` 另写一份（energyphysics.h:347, 367, 370），global.glsl:169-173 再写一份；classes.cpp:366-371 和 energy.h:51 的结构体缺省又是两份。目前 6 处数值一致。

### 3.3 物理常数和经验公式的重复定义（数值目前一致）

- **σ / κ / g / π / 273.15**：physical_constants.h:16-18 与 imaging/physics/constants.h:21-34 两个头文件并存。另有局部副本：energy.cpp:45-48（cp、Rd、M_air、M_H2O）、urban_energy.cpp:21-23、urban_aerodynamics.h:33（κ）和 :57（g）。
- **Planck c1/c2**：atmosphere_lut.h:298-299 和 :314-315 在同一文件内重复，facetrtcore.cpp、voxeleb.cpp、brightness.h、functions.glsl 中还有副本，共 7 处以上。
- **Tetens**：energy.cpp:36、energy.cpp:329、terrain_environment.h:65。
- **Erbs / Spencer / 太阳常数 1367 / 低太阳 cos 0.0175**：shortwave.cpp:36-38 与 shortwave_split.h:39-41。shortwave.cpp 里 `kSolarConstant` 和 `kMeanSolarConstant` 两个名字都是 1367。
- **土壤发射率常数**：soil_tir_emissivity.h:46-49 与 imaging soil_emissivity.h:43-46，注释称 models/stream 还有第三份。
- **stream-jax/settings/defaults.toml** 是第四份拷贝，部分出处行号已过期：例如写 `energyphysics.h:358`，实际 cd1 在 :367。

---

## 4. 建议保持写死的项目

- **基本物理常数**（σ、N_A·h·c、标准重力、卡门常数、Planck c1/c2、273.15）：留在 physical_constants.h。只需把 imaging/physics/constants.h、urban_energy.cpp、urban_aerodynamics.h、atmosphere_lut.h 里的副本合并引用，不要外置。
- **标准经验公式的系数**（Tetens 6.107/7.5/237.3、虚温 0.378、汽化潜热线性式、Spencer 级数、Erbs 多项式、Kasten–Young、Paulson 的 5/16、PROSPECT 界面角 59°（leaf_optics.cpp:108））：属于公式本身，研究者改的是"换哪个公式"，不是系数。建议做成可选方法名，而不是逐个系数外置。
- **数值保护下限**（1e-6、1e-8、1e-12、1e-300、风速 0.01、logRatio 的 50）：只防除零和溢出，外置没有意义。
- **网格和接口常数**（光谱 400 nm 起、2001 点、PAR 700 nm、LIBERTY 5 nm × 421、`kBaseFluxBands`=18、输出波段号、protocol 退出码）：与数据格式和输出布局绑定。退出码已在 protocol/engine.json 外置。
- **energy_convergence.h 的阈值**：已由 protocol/engine.json 生成，无需再动。
- **Newton 括号范围 175–380 K**：作为物理合理域可以留在代码，但所有模块应引用同一个常量（城市分支的 180 K 要改）。

**按健壮优先原则的落地建议**：新增参数资源（或直接让引擎读 defaults.toml 的 `common.*` / `st.*` 节）时，缺键或值越界应回退到代码内置缺省，并在 `scene_summary.json` 里标注"参数回退"，不要像现在的 `soilResponse` / `WallSlab::validate` 那样抛异常中止（energyphysics.h:128-130, 204-205）。
