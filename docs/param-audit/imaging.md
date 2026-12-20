## StreamStudio 影像模块（imaging）参数外置审计结论

审计范围：`models/engine/shared/imaging/`，含其下 `physics/` 子目录和全部 `models/engine/cli/`。为了核对 classes.json 和配置是否被绕过，另外查看了 `pixeleb/pixeleb.cpp`、`server/stream/config.mjs`、`python/stream-jax/settings/defaults.toml` 和 `docs/stream.md`。全程只读，没有改任何文件。

下文路径按以下约定缩写：
- `imaging/` = `C:\work\streamstudio\models\engine\shared\imaging\`
- `physics/` = `imaging/physics/`

### 1. 总体结论

- **反演可配，同化全写死。** 反演（LST/LSCT）的先验和迭代参数已有配置键。同化的先验、相关系数、上下界、迭代次数、容差、低支持阈值全部写死在 `assimilation.cpp:56-66`，而且与反演的同名参数取值不同（温度相关 0.5 对 0.0，低支持 DFS 0.2 对 1.0）。
- **两处"已外置却不生效"，属于静默失效：**
  - classes.json 的 `canopy.leafProjection` 能读入，但整个引擎没有任何地方使用；三个辐射内核各自写死 G = 0.5。
  - EB 对土壤地类无条件使用 `energy.*` 的代码缺省值（导热率、热容、表面阻抗、参考高度）。classes.json 的 `soil.conductivity`、`thermalInertia`、`surfaceResistance`、`atmosphere.referenceHeight` 以及 classTable 对这些键的覆盖，对土壤地类全部无效。
- **土壤水分和 BSM 的同一套物理量各写一份，范围互相矛盾。** 同化的上界 0.60 高于 classes.json 的饱和含水量 0.45，BSM 截断用的是 0.05–0.55。
- **反演的数据表只外置了一半。** 分裂窗系数已经在外部文件，但旧版 SLSTR 表的视角节点和水汽箱写死在代码里，产品有效范围 220–365 K 也写死，并与 LST/LSCT 的 200–380 K 不一致。
- **物理常数基本集中在 `constants.h`，但有几处问题：** π 和度→弧度有 5 种以上写法且精度不同；Vulkan 着色器的 Planck 常数由 CPU 通过 push constant 传入，没有重复，这一点做得好。
- **缺省值三份并存。** C++ 引擎、服务端 JS、Python 的 `defaults.toml` 各有一份，目前数值一致，但没有单一来源。

### 2. 写死参数清单

| 优先级 | 类别 | 文件:行号 | 参数/常数 | 当前值 | 含义 | 建议外置到哪里 |
|---|---|---|---|---|---|---|
| 高 | A | imaging/assimilation.cpp:56-60 | kTemperatureSd、kTemperatureCorrelation、kMoistureSd/Low/High、kVcmaxRelativeSd/MinSd/Low/High、kLaiRelativeSd/MinSd/High | 5 K、0.5、0.10 [0.02, 0.60]、0.3/10 [5, 250]、0.3/0.5 [0, 10] | 同化背景误差 B、组分相关、控制量上下界 | 运行配置新增 `assimilation.prior.{temperature:{sd,correlation}, moisture:{sd,min,max}, vcmax:{relativeSd,minSd,min,max}, lai:{relativeSd,minSd,max}}`，缺省值放进共享资源（见第 2 节末尾） |
| 高 | A | imaging/assimilation.cpp:57 对 config.cpp:519、config.h:67 | 组分温度相关系数 | 同化 0.5（写死），反演 0.0（可配） | 同一物理量两套缺省 | 统一缺省；同化读 `assimilation.prior.temperature.correlation` |
| 高 | A | imaging/assimilation.cpp:65、imaging/inversion.cpp:584 | 低支持 DFS 阈值 | 同化 0.2，LSCT 1.0（都写死） | QA 位 8 判据 | `assimilation.lowSupportDfs`、`inversion.lowSupportDfs` |
| 高 | A（绕过 classes.json） | physics/canopy.cpp:30、physics/radiosity.cpp:31、physics/structured_canopy.cpp:29 | kG | 0.5 | 叶片投影 G（消光 k = G/cosθ） | 改为读 `entry.canopy.leafProjection`。目前 classes.cpp:391 读入后无人使用，constants.h:23 的 kDefaultLeafProjection 也没被引用 |
| 高 | A（绕过 classes.json） | pixeleb/pixeleb.cpp:241-244、259（缺省值来自 imaging/config.cpp:746、758、768-769） | 土壤导热率、体积热容、表面阻抗、参考高度 | 1.55、1.298e6、200、15 | EB 土壤热学和气象参考高度 | 配置缺省改成"未给 = 用地类值"的哨兵（仿照 soilEmissivitySet 的做法），否则 classTable 对土壤地类的这些键无效 |
| 高 | A（不一致） | imaging/config.cpp:767 对 imaging/thermal_view.cpp:138、imaging/image.cpp:1535 | 叶片发射率 | EB 用 0.985；成像、反演、同化用 1 − reflTir − transTir = 0.975（classes.json） | 同一叶片两个值 | EB 也取地类值；只有显式给出 `energy.leafEmissivity` 时才覆盖 |
| 高 | A（不一致） | imaging/assimilation.cpp:58；physics/optics.cpp:87；imaging/image.cpp:362-373；classes.json `soil.saturatedMoisture` | 土壤水分上下界 | 同化 0.02–0.60；BSM 及用户栅格 0.05–0.55；饱和含水量 0.45 | 同化可能给出超过饱和的含水量 | 同化上界取地类 saturatedMoisture；BSM 范围外置（见下一行） |
| 高 | B（正确性） | imaging/image.h:28 与 imaging/assimilation.cpp:66 | kMoistureSteps | 两处都是 1000 | assimilation.cpp:482-489 用自己的值去索引 image.cpp 按 image.h 建的 in.soilBandReflectance 表 | 不外置，只保留一处定义（assimilation 引用 image.h），否则改动一处就会越界 |
| 中 | A | physics/optics.cpp:71-72、87-88 | BSM 的 SMCp、水膜厚度、干阈值、截断上限 | 0.25、0.015、0.05、0.55 | BSM 含水量响应 | classes.json `soil.optics.{smcp, filmThickness, dryMoisture, maxMoisture}` |
| 中 | A（重复） | physics/soil_emissivity.h:43-44 | kSoilDryWaterContent、kSoilWaterContentScale | 0.05、0.25 | 注释说与 BSM 共用，实际是 optics.cpp 之外的第二份 | 与上一行同源，从同一张表读取 |
| 中 | A | physics/soil_emissivity.h:45-46 | 干→湿发射率增益、发射率上限 | 0.03、0.995 | 湿土发射率 | classes.json `soil.emissivityWetGain` / `soil.emissivityMax`（配置已有 soilEmissivityWet，但增益本身不可改） |
| 中 | A | imaging/config.cpp:161、config.h:76 | 分裂窗 TiRT 热点 | 0.1 | 有效发射率计算用 | 与地类热点（classes.json 0.2/0.5、physics/types.h:28 的 0.2）不一致；缺省改取地类值，并写入文档 |
| 中 | D | imaging/inversion.cpp:762-763 | 旧版 SLSTR 表的视角节点 {0, 3, 14.9, 38.6, …, 80}、水汽箱 {0, 1.25, …, 5.25, 100} | 写死 | 系数表的轴 | 把旧表转成已支持的 JSON 格式（viewZenithNodesDeg / waterVapourEdgesCm），不再保留写死的轴 |
| 中 | A | imaging/inversion.cpp:894 | 分裂窗 LST 有效范围 | 220–365 K | QA 位 2 | 写进系数 JSON（`validRangeK`）或 `splitWindow.validRange` |
| 中 | A | imaging/inversion.cpp:48-49、imaging/assimilation.cpp:61-62 | 温度搜索域、产品有效域 | 150–400 K、200–380 K（两份） | GN 截断和 QA 越界 | 运行配置 `inversion.temperatureLimits`，同化共用同一来源 |
| 中 | B | imaging/assimilation.cpp:63-64 | kMaxIterationsRt/Eb、kStepTolerance | 20/10、1e-3（单位为先验 sd） | 同化迭代控制 | `assimilation.maxIterations`、`assimilation.tolerance`（反演已有 maxIterations） |
| 中 | A（重复） | physics/canopy.cpp:71、physics/structured_canopy.cpp:286 | 两层近似经验式 0.82 − 0.08·LAI，下限 0.02 | 两份 | TiRT 热点两层亮叶分配 | 先合并成一个常量；如需可改，放 classes.json 新节 `radiativeTransfer.twoLayer{a,b,min}` |
| 中 | A（缺省只在代码） | imaging/urban_spec.h:29-36、physics/urban.h:29；imaging/image.cpp:1510-1511 | 屋顶/墙面反射率 0.20/0.25，发射率 0.95/0.92，导热率 1.5，热容 1e6，厚度 0.5，室内温度 297.15 K，建筑 10×10×20 m、密度 0.0015 | 写死 | 城市 TiRT 缺省 | 键已存在（classes.json 的 `urban` / `surface.urban`），但 classes.json 地类 13 没有 `urban` 节；建议给地类 13 补 `urban` 节作为缺省，并删掉 image.cpp 里 0.2/0.25 的重复兜底 |
| 中 | A（绕过 classes.json） | imaging/image.cpp:745 | LIBERTY 针叶地类 | IGBP 1、3 写死 | 针叶光谱模型适用地类 | classes.json `leaf.needleleaf: true`，否则自定义地类码时会失效 |
| 中 | A | imaging/thermal_view.cpp:346 | Swinbank 系数、气温下限 | 5.31e-13·Ta⁶、Ta > 150 K | RT 模式自动天空长波 | classes.json `atmosphere.swinbankCoefficient`（Python defaults.toml:766、915 已有同值） |
| 中 | B（键缺失） | imaging/config.h:71 | inversion.tolerance | 1e-3 K | 反演收敛阈值 | 结构体里有这个字段，但 config.cpp 没有对应键；Python stream_project.py:771 却读取 `inversion.tolerance`，两边行为不同。补上键 |
| 低 | A/B | imaging/image.cpp:985-986、711-712、1000 | 光学反演网格：LAI 0–10、步长 0.5；Cab 0–100（51 点 × 2）、步长 5；三分法 24 次 | 写死 | LAI/Cab 反演 | `inversion.optical.{laiMax, laiStep, cabMax, cabStep, refineIterations}`。LAI 上限 10 与 kMaxLai 20 也不一致 |
| 低 | A | imaging/image.cpp:950、953 | Cab 敏感波段窗、最少波段数 | 500–750 nm、2 | 光学反演可用性判据 | `inversion.optical.cabBandNm`、`minBands` |
| 低 | A（不一致） | imaging/image.cpp:298-299 | Vcmax25 栅格截断、植被高度截断 | 0–300、0.01–100 m | 逐像元输入清洗 | 与同化 Vcmax 界 5–250 统一，放进同一来源 |
| 低 | B | imaging/image.cpp:752、774-777、751 | PROSPECT 输入截断（Cab 0–150、Cw/Cdm 1e-5–0.1、N 1–4）、量化步长 {0.5, 2e-4, 1e-4, 0.02}、变体上限 60000 | 写死 | 逐像元叶片光谱 | 配置 `numerics.leafVariants` 节 |
| 低 | A | imaging/image.cpp:1188-1189 | 把 −90…90 视为 ℃，组分温度有效域 100–400 K | 写死 | 输入纠错 | `numerics.componentTemperatureRange` |
| 低 | A | imaging/assimilation.cpp:711 | "被约束控制量"判据 | 后验 σ / 先验 σ < 0.9 | QA 第 11 波段 | `assimilation.identifiedSigmaRatio` |
| 低 | B | imaging/inversion.cpp:50 | kAbsentWeight | 1e-4 | 视为"未观测"的组分权重 | 放 numerics |
| 低 | B（重复） | imaging/inversion.cpp:540、548；imaging/assimilation.cpp:577、589、595 | 回溯步长、代价下降容差 | {1, 1/2, 1/4}、1e-12·(1+J) | MAP 线搜索 | 合并成共享常量，可选放 numerics |
| 低 | B | imaging/image.cpp:139、147 | 单色判据、光谱响应截断 | FWHM < 1 nm、±3.5σ | 光学波段权重 | numerics |
| 低 | B | imaging/config.cpp:78 | 热红外带宽上限 | 2·(center − 0.1) | 注释写着"待核对" | 先核对；不必外置 |
| 低 | B/D | imaging/thermal_view.cpp:42 | SPA 的 ΔT | 69 s | TT − UT1 | 可放配置，或改成按年份的资源表（影响约 1e-4°） |
| 低 | B（重复） | physics/radiosity.cpp:475、physics/structured_canopy.cpp:838 | 消光的太阳天顶角上限 | 85° | 防止掠射发散 | 合并成一个常量 |

**共享资源的建议：** 新建 `models/engine/resources/stream/solver_defaults.json`，内容包括 inversion、assimilation 的先验，温度限值和 numerics。C++、server/stream/config.mjs、python defaults.toml 三方都从它读取。Python 的 `[st.param.inversion]`、`[st.param.assimilation]`、`[st.tol]` 已经是现成的结构，可以直接作为模板。

### 3. 不一致与重复清单

1. **温度相关系数：** 同化 0.5（assimilation.cpp:57），反演缺省 0.0（config.cpp:519、config.h:67、config.mjs:415、defaults.toml:953）。
2. **低支持 DFS：** 同化 0.2（assimilation.cpp:65），LSCT 1.0（inversion.cpp:584）。docs/stream.md:371 把两者都写进了文档，但两者都改不了。
3. **温度有效域四套：**
   - LST/LSCT 和同化：200–380 K（inversion.cpp:49、assimilation.cpp:62）
   - 分裂窗：220–365 K（inversion.cpp:894）
   - 组分输入：100–400 K（image.cpp:1189）
   - 文档所述的 EB 限值：175–380 K（stream.md:122）
4. **土壤水分范围三套：**
   - 同化：0.02–0.60（assimilation.cpp:58）
   - BSM 和用户输入：0.05–0.55（optics.cpp:87、image.cpp:362-373）
   - classes.json 饱和含水量：0.45
   - 另外，干阈值 0.05 和 SMCp 0.25 在 optics.cpp:71、88 和 soil_emissivity.h:43-44 各写一份。
5. **叶片发射率：** EB 用 0.985（config.cpp:767、config.h:220），成像用 0.975（由 classes.json 的 reflTir 0.025 推出）。
6. **土壤发射率 0.955 写了 7 处：** config.h:215、config.cpp:765、config.cpp:834、soil_emissivity.h:65、80、98、thermal_view.h:101，外加 classes.json 的 `soil.emissivity`。代码里的兜底值应改为取 classes.json。
7. **热点缺省：** 分裂窗 TiRT 0.1（config.cpp:161）；physics/types.h:28、thermal_view.h:100、physics/urban.h:38、physics/terrain_cones.h:31、physics/terrain_cones.cpp:117 都是 0.2；classes.json 各地类 0.2 或 0.5。
8. **参考高度：** classes.cpp:364 和 classes.h:80 的兜底是 10；classes.json 写 15；config.cpp:758 缺省 15。而 `ClassTable::referenceHeight` 全引擎没有任何引用，是死参数，EB 只用配置值。
9. **G = 0.5 写了 4 处：** physics/canopy.cpp:30、physics/radiosity.cpp:31、physics/structured_canopy.cpp:29、physics/constants.h:23（这一处未使用）。classes.json 的 `leafProjection` 能读入但不生效。
10. **LAI 上限：** 有效性 kMaxLai 20（constants.h:44）；同化 kLaiHigh 10（assimilation.cpp:60）；光学反演 10（image.cpp:985）。
11. **Vcmax 范围：** 栅格截断 0–300（image.cpp:298），同化 5–250（assimilation.cpp:59）。
12. **kMoistureSteps 1000 两处定义**（image.h:28、assimilation.cpp:66），而且跨模块共用同一张表，见第 2 节"正确性"那一行。
13. **配置缺省在 config.h 和 config.cpp 里各写一遍：** priorSd 5.0（config.h:66 / config.cpp:518）、diffuseFraction 0.2（config.h:192 / config.cpp:726、838）、soilResistance 200（config.h:200 / config.cpp:746）等。服务端 server/stream/config.mjs:415-417、943、970 又写了一遍。服务端还总是显式写出 `soilResistance.value = 200`，等于又一次绕过了 classes.json 的 `soil.surfaceResistance`。
14. **同化默认误差 σ 三份：** config.h:107（0.5 / 1.0 / 2.0 / 0.02）、python stream_assimilation.py:46、78、defaults.toml:971-974。目前数值一致。
15. **π 和度→弧度写法不一，属于 C 类重复且精度不同：**
    - constants.h:21 kPi（精确）
    - constants.h:22 kRad = 0.01745329（截短，有意为之）
    - physics/optics.cpp:73 用 3.1415926/180
    - physics/structured_canopy.cpp:951 tirtPi = 3.1415926（为对齐 TiRT 有意照搬）
    - physics/spa.cpp:25 `#define PI`
    - physics/urban.cpp:25、physics/terrain_cones.cpp:25、physics/structured_canopy.cpp:31 各自定义 kDeg/kDegree

    其中 optics.cpp 的 3.1415926 没有注释说明是有意为之，建议改用 kPi/180，或像 kRad 那样注明原因。
16. **掠射角截断取值不一：** 89.9°（thermal_view.cpp:107、356；image.cpp:1394；assimilation.cpp:492）、89.0°（thermal_view.cpp:386、395；image.cpp:1539）、89.999°（canopy.cpp:33；hapke.h:36）。建议统一成具名常量。

**配置键存在、缺省只在代码里、文档没写的项：**
- `inversion.prior.sd` / `prior.correlation` / `emissivitySd` / `window` / `maxIterations` / `observations[].sigma`（config.cpp:508-523）
- `splitWindow.tirt.hotspot`（config.cpp:161）
- `assimilation.sigmaBrightnessK` / `sigmaLstK` / `sigmaComponentK` / `sigmaReflectance` / `lstWavelengthUm`（config.h:107-108）
- 城市全部参数（urban_spec.h，只在头文件注释里有）

以上这些在 docs/stream.md 里都没有"键名 + 缺省值"的表格。同化的缺省值只在 stream.md:176 的正文里出现过，没有键名；`inversion.tolerance` 连配置键都没有。

### 4. 建议保持写死的项目

- **物理常数** physics/constants.h:26-38（ρ、cp、摩尔质量、σ CODATA、κ = 0.4、g、R_d、K、N_A·h·c）和 physics/brightness.h:24、29 的 Planck C1、C2。已集中定义，Vulkan 着色器经 push constant 从 CPU 取值（thermal_vulkan.cpp:246-247），没有重复。
- **SPA 周期项表** physics/spa.cpp:48-360：NREL 标准算法数据，改动就不再是 SPA。
- **为对齐 TiRT 逐项比对而保留的离散化：**
  - Gauss 节点数：canopy 64、structured 32
  - kHemisphereAzimuths 24
  - terrain_cones.cpp:26-29 的 kParts、kFacets、kHemisphere、kShareTheta/kSharePhi
  - urban.cpp:336 的 720 个方向、urban.cpp:449 的 10° × 30° 天空网格
  - hapke.h:44、98 的 180 / 900 表分辨率
  - kRad、tirtPi 的截短值

  这些改了会破坏 tirt_parity 的 1e-9 级测试，属于算法结构而不是模型参数。
- **结构尺寸和位定义：** kComponents、kUrbanComponents、kHomNodes、kStructuredNodes、kMaxControls、kAdSize、QA 位（inversion.h:41-60）、kSpectralCount 和 kFirstWavelength（与 optipar、Esun、Esky 数据文件的行数绑定）。
- **纯数值保护，与物理无关：** 1e-12 相对主元阈值（inversion.cpp:98）、exp 截断 700（inversion.cpp:82）、各处的 1e-6 / 1e-300 下限。
- **性能、工程和协议常量：** Vulkan 的 groupSize 64 和 targetBatchSize 262144（thermal_vulkan.cpp:27-28）、GPU 分块 65536（image.cpp:1361）、网格上限 4e8（image.cpp:265、inversion.cpp:826）、进度百分比、CLI 退出码（cli/*.cpp，与 server 协议共用）。CLI 中没有发现模型参数。
- **其他：**
  - 经纬度换算米：111320 / 110540（image.cpp:1112-1113）。
  - 旧配置兼容用的 kLegacyCone*（config.h:175-177）。
  - kMaxLai 20：输入有效性判据，可以留在代码，但应让同化和光学反演的上限引用它，或在文档里说明为什么不同。
