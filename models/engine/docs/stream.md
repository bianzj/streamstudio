# STREAM 遥感影像模拟引擎（stream-engine.exe）

`stream-engine` 的像元成像模式：一次运行对应一个过境时刻，输出整景光学反射率、热红外亮温与方向温度。组分温度有两种来源：

- **RT**：已知组分温度，直接给出 Tss/Tsh/Tcs/Tch（常数、单波段/24 波段栅格，或 4 波段 `components.tif`）；
- **EB**：未知温度，由逐小时气象强迫（一天到一年的数据包；以 ERA5 / ERA5-Land 为用例，见下文“气象强迫来源”一节）驱动，从过境前 `temperature.spinupHours` 个整点时次（缺省 7；2026-11-21 FIX B10 起相对过境往前启动，此前固定从过境当天 00 UTC 起算；2026-11-24 缺省由 24 h 改为 7 个时次）逐时次求解四组分能量平衡到过境时刻，再成像。物理与默认值对齐 TiRT/TIRTEB：`hom3` 节点辐射度全阶长波与短波、均匀冠层标准热点闭合、Raupach 气动阻抗（含对流阵风与 400 s m⁻¹ 分段限幅）、Farquhar 气孔 `g0` 下限、1/L 自适应松弛稳定度、7 h 表面热历史或 2 m 土柱。

STREAM 源码位于原生引擎的 [Pixel 模式和共用模块](../README.md)。物理基准与模块对照见 [移植说明](stream-porting.md)。

## 目录

| 目录 | 内容 |
| --- | --- |
| `pixelrt/` | 读取给定组分温度 |
| `pixeleb/` | 四组分能量平衡、短波分配、土壤热和逐时推进 |
| `pixeleb/forcing/` | 强迫数据包、站点 CSV、气象重采样与像元插值 |
| `shared/imaging/` | 配置、逐像元产品、光学与热红外、可选的反演和同化 |
| `shared/io/` | 网格、GeoTIFF 与 UTC 时间 |
| `resources/stream/` | IGBP 地类参数与 PROSPECT/BSM 系数 |
| `resources/shared/` | 参考太阳与天空光谱 |

## 构建

`npm run build:engine` 通过一个 CMake 项目构建 stream-engine。也可选择仅构建 PixelRT 和 PixelEB。

```powershell
cmake -S models/engine -B build/engine-stream -DENGINE_BUILD_3D=OFF -DCMAKE_TOOLCHAIN_FILE=<vcpkg>/scripts/buildsystems/vcpkg.cmake
cmake --build build/engine-stream --config Release --target stream-engine
```

编译依赖 GDAL 与 netCDF。地类表、光学系数和共用光谱部署至运行目录下的 `stream-defined/`。

## 命令行

```text
stream-engine run <run-config.json>
stream-engine era5-register <pack.json> [--product auto|era5|era5-land] <file.nc>...
stream-engine forcing-register <pack.json> --metadata <预设|元数据.json> <file.nc>...
stream-engine forcing-preset [名称]
stream-engine forcing-check <预设|元数据.json> [--data 数据包.json|站点.csv ...] [--json]
```

配置由 `server/stream/config.mjs` 生成；进度以 `STREAM\tprogress\t<百分比>\t<阶段>` 写到 stdout，日志行以 `[STREAM]` 开头。

### stream-image-config v2

```jsonc
{
  "kind": "stream-image-config", "schemaVersion": 2,
  "outputDir": "D:\\out\\image01_...", "dataDir": "<engine>\\stream-defined",
  "overpass": "2019-07-15T02:30:00Z",
  "surface": { "type": { "file": "..." }, "lai": { "file": "..." }, "soilMoisture": { "value": 0.25 }, "dem": { "file": "..." } },
  "view": { "vza": { "value": 0 }, "vaa": { "value": 0 } },
  "optical": { "enabled": true, "bands": [{ "name": "B4", "center": 655, "fwhm": 37 }] },
  "thermal": { "enabled": true, "bands": [{ "name": "B10", "center": 10.9, "fwhm": 0.6 }] },
  "temperature": { "mode": "rt", "components": { "file": "components.tif" },
                   "energy": { "soilEmissivityModel": "hapke", "surfaceTemperatureNormalisation": "retrieval" } },
  // 或 { "mode": "eb", "era5": { "pack": "...\\pack.json" }, "soilMoisture": { "source": "era5" },
  //      "elevationCorrection": true, "energy": { "scheme": "tirt", "soilHeatMethod": "surface",
  //      "temperatureMethod": "robust", "diffuseFraction": 0.2, "enforceSolarLimit": true,
  //      "soilResistance": { "method": "sellers" }, "soilThermal": "moisture", "leafWaterStress": "moisture" } }
  "skyLongwave": { "mode": "auto" },   // 可选：反射天空项的下行长波，见下文“热红外观测算子”
  "region": { "startRow": 0, "endRow": 100, "startColumn": 0, "endColumn": 100 },
  "threads": 0
}
```

`view.vaa` 是从像元指向传感器的方位角（北起顺时针，与 SPA 太阳方位同一约定），VAA = 太阳方位角时为热点方向；“传感器看向像元”的方位需先加 180°。VZA、VAA、纬度、经度为常数时须分别在 [0, 90)、[−360, 360]、[−90, 90]、[−180, 360] 内，否则配置报错。

### 热红外观测算子

正向成像、LST/LSCT 反演与同化共用 `shared/imaging/thermal_view.cpp`。四组分权重 w_k 由 TiRT 比例、发射率及 `hom3` 多次散射决定。冠层顶辐亮度为

L = Σ w_k B(T_k) + (1 − Σ w_k) · B(T_sky)，T_sky = (L↓/σ)^¼

像元模式的 Vulkan 加速按波段分流：`--backend gpu`（或 `auto`）时，配置里 3–20 µm 的波段在 GPU 上合成，支持平地、单坡和 DEM 面元；其余波段、PixelEB 能量求解、反演与同化都在 CPU 上执行。加速默认编译进引擎（`tools/build-engine.ps1 -DisableStreamVulkan` 才关闭）；设备不可用、没有这类波段、地形模式或反演/同化不支持时自动回退 CPU 并在日志与 `scene_summary.json` 的 `warnings` 里写明原因（`--backend gpu` 写警告，`auto` 只写日志），不会因此失败。引擎 `--capabilities` 的 `pixelVulkan` 与 `pixelVulkanRequirements` 描述这一能力。服务端目前不传 `--backend`，影像运行仍走 CPU。

第二项是各向同性天空长波的反射（Kirchhoff：方向—半球反射率 = 1 − 方向有效发射率，2026-11-20 起加入）。`tir_surface_temperature.tif`（LST 产品约定）仍为 Σ w_k B(T_k) / ε，不含反射天空。L↓ 来源由 `skyLongwave` 决定：

| 配置 | L↓ |
| --- | --- |
| 省略或 `{ "mode": "auto" }` | EB：过境时刻气象强迫的 `strd`；RT：Swinbank 晴空公式 5.31×10⁻¹³ T⁶，T 取阴影叶片温度（无叶取阴影/光照土壤温度）代替气温；只做 LST 反演且没有组分温度时取该像元观测亮温的均值 |
| `{ "value": 350 }` 或 `{ "file": "...", "band": 1 }` | 指定常数 / 同网格栅格（W m⁻²，0 表示该像元不计） |
| `{ "mode": "none" }` | 不计反射天空（2026-11-20 之前的行为） |

L↓ 由背景状态一次确定，反演/同化改变组分温度后不再重算，保证反演与其结果的正向图像用同一算子。宽带 L↓ 折算为黑体天空温度会高估大气窗区（8–13 μm）的天空辐亮度，对 ε≈0.97 的地表约多出 0.1–0.2 K；需要更精确时请给出窗区等效的 L↓。`scene_summary.json` 的 `reflectedSky` 记录来源。

太阳在（局地坡面）地平线以下时没有光照组分：光照土壤/叶片的权重并入阴影组分（与光学路径一致），有效发射率不变。`soilEmissivityModel`、`soilEmissivityK`、`surfaceTemperatureNormalisation`、`soilEmissivity`、`soilEmissivityWet` 写在 `temperature.energy` 下，EB 与 RT 两种模式都读取。

### 能量平衡参数（`energy`）

| 键 | 默认 | 含义 |
| --- | --- | --- |
| `scheme` | `tirt` | 仅接受 `tirt`（兼容旧值 `tirt-analytic`） |
| `soilHeatMethod` | `surface` | `surface` 7 h 温度历史；`depth` 2 m 土柱；`direct` 净辐射比例 |
| `temperatureMethod` | `robust` | `robust`（0.8 阻尼牛顿，单步最多 5 K）或 `direct`（含潜热导数的近似导数） |
| `diffuseFraction` | `0.2` | 直/散分配；`-1` 为 Erbs 反算（仅 EB，需要短波输入）。RT 模式（2026-11-24 C5）也读取该字段（只影响光学成像的直/散分配，0–1，缺省 0.2），RT 没有短波输入，`-1` 或越界明确报错 |
| `enforceSolarLimit` | `true` | 晴空 DNI 上限，超出直射转漫射 |
| `soilResistance.method` | `sellers` | `sellers`（rs = exp(8.206 − 4.255·θ/θs)，含水量关系）或 `constant`。2026-12-03（2.2.0）起缺省为 `sellers`；只写 `value` 不写 `method` 时仍按 `constant`，旧工程不变 |
| `soilResistance.value` | `200` | 常数土壤阻抗 s m⁻¹（仅 `constant` 使用）；须为 (0, 100000] 的数值，否则报错（2026-11-21 FIX B-S1） |
| `soilThermal` | `moisture` | `moisture`：土壤导热率与体积热容按像元含水量（Johansen）；`constant`：用 `soilConductivity` / `soilVolumetricCapacity`。2026-12-03 起缺省 `moisture`（原 `constant`） |
| `leafWaterStress` | `moisture` | 叶片水分胁迫 β(θ) 乘到 Vcmax 上（再乘地类表的 `stress`）：相对含水量 θ/θs 低于 `stressWiltingWetness`（缺省 0.2）为 0，高于 `stressCriticalWetness`（缺省 0.6）为 1，中间线性；只作用于土壤地面的像元；对同化的土壤水分控制量可微。`constant` 只用地类表的 `stress`（2026-12-03 之前的行为） |
| `stomatalG0` | `0.01` | 气孔导度下限 mol m⁻² s⁻¹ |
| `minWindSpeed` / `maxAerodynamicResistance` | `0.05` / `400` | 风与分段气动阻抗限制 |
| `referenceHeight` | `15` | 气象参考高度 m（冠层更高时抬到冠层顶以上 0.1 m） |
| `soilEmissivity` / `leafEmissivity` | 地类值 / `0.985` | EB 宽带发射率（**`leafEmissivity` 只作用于 EB 的能量平衡**；热红外成像/反演的叶片发射率取地类的 `1 − reflTir − transTir`，2026-11-24 C6 说明）；`soilEmissivity` 是干端值，给出时同时替换 `classes.json` 中所有土壤地类的 `ground.emissivity`，能量平衡与成像/反演共用；省略时两者都用地类值（表内土壤均为 0.955） |
| `soilEmissivityWet` | 干端 +0.03（≤0.995） | 饱和土壤发射率；土壤发射率按像元含水量在干端值与该值之间插值（见 `physics/soil_emissivity.h`） |
| `soilConductivity` / `soilVolumetricCapacity` | `1.55` / `1.298e6` | 土壤热参数（仅土壤地类，仅 `soilThermal: "constant"` 时使用） |
| `soilHeatFraction` | `0.35` | 仅 `direct` 方法使用（2026-11-28 由 0.25 统一为 0.35） |
| `spectralBinNm` | `50` | EB 短波分组宽度（nm）；默认 50 nm（约 41 个波段），可设 `1` 做 1 nm 全谱，或设 10 折中 |
| `maxIterations` | `50` | 温度与 1/L 联合迭代上限 |
| `maxStabilityIterations` | — | 已不使用（温度与 1/L 共用 `maxIterations`），保留只为兼容旧配置；2026-11-24 起不再参与取值范围校验（C4，此前 <1 报错） |
| `iceMelt` | `true` | 冰雪地类（`classes.json` 中 `ground.surface` 为 `snow`/`ice`/`glacier`，内置类 15）的组分温度上限 273.15 K，多余能量记为融化热汇；`false` 恢复无上限的旧行为（2026-11-24，见下“冰雪融化”） |
| `heatRoughnessKb` | 地类值 | 裸土整体阻抗的 kB⁻¹=ln(z0/z0h)；只作用于 LAI<0.5 的裸土路径（LAI≥0.5 无效，与 TiRT 相同，2026-11-21 FIX B4 说明） |

起转节点数 `temperature.spinupHours`（与 `era5` 同级，**缺省 7**，范围 0–240，单位是逐小时气象强迫的**时次个数**，不是固定时刻或固定时长；2026-11-21 FIX B10 引入，2026-11-24 缺省由 24 h 改为 7 个时次）：能量平衡从过境前第 N 个整点时次开始逐时推进。取整规则（向前取整到整点，沿用 B10 的整点实现）：先取严格早于“过境前 5 min”的最后一个整点（过境 02:55 → 02:00；过境 03:00 → 02:00；过境 03:06 → 03:00），再往前数 N 个整点（含它自己），该整点就是起点；时次序列为起点…该整点，加上过境时刻本身，共 N+1 个时次。例：过境 02:55，N=7 → 起点前一日 20:00，共 8 个时次；起点永远相对过境往前数，不是固定的 00 UTC 或固定的 24 h。N=0 只求解过境时刻 1 个时次；非整数向上取整。数据包不覆盖起点时从数据包连续覆盖的最早时次开始并警告（ERA5-Land 起点前还需一小时），同时在 `scene_summary.json` 的 `temperature.notes` 写“起转不足”提示；过境时刻之前没有任何整点时次时（N>0）报错。`scene_summary.json` 记录 `spinupNodesRequested`/`spinupNodesUsed`（不含过境时刻的整点时次数）、`ebNodeCount`（含过境时刻）、`marchStart`、`spinupHoursUsed`（过境减起点，小时）。缺省 7 的理由：2 m 气温已对结果约束很强，不需要起转太久；7 与 TIRTEB 表面热历史保留的 7 h 对应（过境时历史恰好填满）；相对过境计数，与经度无关。兼容性：旧工程未写该字段时，缺省由 24 h 改为 7 个时次，结果会变化（见 docs/release-next-draft.md）；显式写了值的工程仍按其值，但含义由“小时”变为“时次个数”，过境不在整点时相差最多 1 个时次（例：过境 02:55、值 24，旧版 25 个整点时次，现为 24 个）；旧版的小数值现在向上取整。初值（2026-11-24 起）：土壤（光照/阴影）、叶片、土壤热历史（半无限方法的 `history`）与 `depth` 土柱各层的初温**全部取起转起点时刻的 2 m 气温 `t2m`**（土柱各层同温）；起点 `t2m` 无效时退回起点后第一个有效 `t2m`，再退回首个模拟日（起点起至多 24 h）的平均气温，并在日志警告。不再用 ERA5 `skt`/`stl1`/`stl2` 初始化土壤：土壤温度并不确切已知，初值统一用空气温度。起转只有几个节点，起点气温比“当天平均气温”更接近起点的实际状态。旧做法（2026-11-24 之前）：土壤取起点 `skt`、`depth` 土柱按 `stl1`/`stl2`、叶片取起点起至多 24 h 的平均气温。兼容性：旧工程重算结果会变化（见 docs/release-next-draft.md）；`inverseObukhov`、`sceneSensible` 等其他初值不变；水体像元仍取过境时刻的 ERA5 `skt`（数据包没有 `skt` 时水体改取过境时刻 2 m 气温并警告，`notes` 记“水体降级”）。

**节点 0 的 dt 与等温起点（2026-11-24 补充说明）**：起转起点（节点 0）的时间步长固定为 3600 s，且假定地表和土壤热历史从“起点前 1 h 起一直等温于起点 2 m 气温”开始（历史数组 = [起点 t2m]）；只有过境时刻节点（N=0）时同样取 dt = 3600 s。所以 N 很小时，土壤热通量 G 的量级由这一假设决定，而不是由真实的前期温度历史决定；需要更真实的 G 时请增大 `spinupHours`。

**温度限值与未收敛（2026-11-24）**：四组分温度被限制在 175–380 K（原下限 240 K 会把极地/高寒冬夜像元钳在 240 K 且不收敛；成像侧仍以 100 K 过滤）。LAI 有效范围为 0–20：nodata、负值与大于 20 的值（常见于未声明 nodata 的整型填充码，如 MODIS LAI 249–254 × 0.1 = 24.9–25.4）按无效输入处理（植被像元，日志警告并计入 `scene_summary.json` 的 `counts.laiOutOfRangePixels` / `laiNoDataPixels`），LAI = 0 的裸地仍有效；水体与填充类不受 LAI 影响，水体像元的 LAI 为 nodata 时照样取 `skt`。过境时刻仍有未收敛像元时，日志与 `temperature.warning` 给出警告，`temperature.nonConvergedPixels`、`temperatureLimitedPixels`（有组分温度停在限值上的像元数）给出统计；逐像元见 `eb_fluxes.tif` 的 `converged` 波段。**1/L 括号法回退（2026-11-24）**：过境时刻节点在 `maxIterations` 次迭代后仍未闭合时（强不稳定的农田/阔叶林：温度、阵风与 1/L 的极限环），继续最多 4 × `maxIterations` 次迭代的括号模式——先在冻结的 1/L 下用欠松弛（0.25）的温度/阵风更新使能量残差与阵风闭合，再对 1/L 用扩展 + 二分法求 target(1/L) − 1/L 的根；若结果不比原迭代终点更好则保留原终点。在 `maxIterations` 内闭合的节点与像元逐位不变，起转节点（只影响热历史）不使用回退；这些像元的 `eb_fluxes.tif` `iterations` 波段可达 250。

**冰雪融化（2026-11-24，缺省开启，`energy.iceMelt=false` 恢复旧行为）**：冰雪类（`ground.surface` 为 `snow`/`ice`/`glacier`，内置冰雪 15）的四个组分温度被限制在 273.15 K 以内。组分在上限上且 Rn − H − LE − G > 0 时，多余能量不再升温，而记为融化热汇 melt（W m⁻²，场景加权方式与 H、LE 相同），组分平衡写为 Rn − H − LE − G − melt = 0 并视为闭合；上限上能量为负时温度照常下降。起转起点气温高于 273.15 K 时冰雪像元的初温（含土壤热历史）取 273.15 K。含冰雪类的场景，`eb_fluxes.tif` 追加第 19 波段 `ice melt heat flux (W m-2)`（冰雪像元外为 NaN），`scene_summary.json` 的 `temperature` 增加 `iceMelt`、`iceCappedPixels`、`iceMeltPixels`、`iceMeltMeanFluxWm2`，日志打印“冰雪融化”一行；场景里没有冰雪类（或 `iceMelt=false`）时输出与原来逐位相同、仍为 18 个波段。同化：过境时刻有组分被融化上限钳住的像元，温度已是上限、对控制量无响应，隐式导数被拒绝（QA 位 4 病态），分析保持背景。局限：饱和水汽压仍用水面 Tetens（未改冰面公式）；只限制温度，不模拟雪水当量与融化后地类变化。合成验证（北京 1 日包、23329 个冰雪像元，ERA5 整体降温 30/20/15 K，即 −30 K 场景及其 +10、+15 K 升温）：iceMelt 开时 Tss 全部 ≤ 273.15 K（有叶片时叶温同），含 melt 的能量闭合残差 ≤ 0.5 W m⁻²，melt 均值 144–560 W m⁻²；关时 Tss 为 274–292 K。极稳定层结（1/L 触及 5 m⁻¹ 限值，L ≈ 0.3 m）下的冰雪像元会出现 `converged = 0`（稳定度极限，与融化无关）。

数值型配置字段（`temperature.energy` 下的 `diffuseFraction`、`minWindSpeed`、`maxAerodynamicResistance`、`maxIterations` 等，以及栅格字段的 `value`）必须是 JSON 数字，字符串/布尔/对象会报错（此前被静默当作 0）；`skyLongwave` 必须是对象（`{"value":300}`、`{"file":…}` 或 `{"mode":"none"}`）。

**2026-11-24 的小修正**：① 起转节点各自取自己的日序数（Erbs 与晴空 DNI 上限的日地距离修正 E0；此前所有节点用过境日，起转跨 00 UTC 时前一日的节点有 <0.1 % 的 E0 误差；北京 2 日包 Ts 变化 12330 个像元，多为单精度末位、>0.01 K 仅 4 个、最大 0.125 K，1 日包与 MODIS 示例逐位不变）（L4）；② Stefan–Boltzmann 常数统一为 5.670374419e-8 W m⁻² K⁻⁴（EB、辐射度、热红外成像与气象强迫的长波共用 `constants.h`，此前 EB/辐射度用 5.67e-8，相对差 6.6e-6；北京示例 Rn +0.03 W m⁻²、Ts 中位数 1.8e-4 K、最大 0.2–0.7 K 出现在未收敛像元）（T1）；③ 面元法（`terrain.mode = facet`）需要 8 邻域，栅格最外一圈像元的坡度保持 0（按平地）；处理区域内有这样的像元时日志警告并给出个数，请让 DEM 比研究区大一圈（L5）；④ `energy.cpp` 中从不执行的 `hc > z` 分支清理（L3，结果不变）。

地形（``surface.terrain`` 为 single / facet / hill / ridge）时，水平气象强迫短波先按 `diffuseFraction` 与晴空 DNI 上限（按真实太阳天顶角）分为直射/漫射，再把直射乘局地入射余弦 cos i / cos θs、漫射乘天空视角因子得到坡面短波；能量平衡以该坡面短波、固定的坡面漫射份额和局地入射角 i（冠层直射消光、光照组分比例、长波光照/阴影划分）求解，复合地形取面积平均的 max(0, cos i)。水平像元保持原算法。`eb_forcing.tif` 的下行短波为水平值。

纬度、经度省略时由地表类型栅格的地理参考换算为 WGS84。

## 气象强迫：元数据机制（ERA5 为用例）

EB 的物理核心只用六个量：近地面气温 Ta（K）、水汽压 ea（hPa）、气压 p（hPa）、风速（m s⁻¹）、水平面向下短波（W m⁻²）与向下长波（W m⁻²）。2026-11-24 起，引擎不再写死 ERA5 的变量名与单位：用一份**气象强迫元数据**（JSON）描述“数据里每个物理量叫什么、什么单位、测在多高、怎么随时间取值”，**标准化层**把任何来源转成内部标准量（ERA5 命名、SI 单位：`t2m d2m sp u10 v10 ssrd strd`，可选 `skt swvl1 z`），物理核心不变。完整规格、字段表、预设、换算公式与校验消息见 [`docs/forcing-metadata.md`](../../../docs/forcing-metadata.md)，JSON Schema 见 `docs/forcing-metadata.schema.json`。

| 来源 | 形态 | 元数据 | 说明 |
| --- | --- | --- | --- |
| ERA5 | 网格 NetCDF，逐小时 | 预设 `era5` | 缺省（旧工程只写 `temperature.era5.pack` 时按数据包的 `product` 取预设）；逐小时累积 J m⁻²，原路径读取，结果与引入元数据前逐字节相同 |
| ERA5-Land | 网格，逐小时 | 预设 `era5-land` | 辐射自 00 UTC 累积，逐时差分 |
| GLDAS-2.x Noah | 网格，3 小时 | 预设 `gldas-noah-0.25` / `gldas-noah-1.0` | 比湿→水汽压、时段平均辐射（W m⁻²，时段终点戳）、3 h→逐小时（短波按太阳高度分配、长波按中点线性，时段能量守恒）；**变量名、参考高度、时间戳约定按产品文档推断，尚未用真实 GLDAS 数据验证**（引擎测试用合成数据） |
| 气象站 CSV | 单站/多站 | 预设 `station-csv` | 逐小时重采样、累积差分、最近站/IDW（≤4 站）、可选站点海拔订正；预设故意不写观测高度，请在元数据里补 `height_m` |
| 其他 | 网格或站点 | 自定义元数据 | 改 `source`/`unit`/`kind`/`height_m`、湿度 `type`（露点/比湿/混合比/相对湿度/水汽压）、风 `type`（分量/风速风向/仅风速）、气压 `type`（地面/海平面/无）等；可写 `{"preset": "...", ...}` 只覆盖差异 |

配置：`temperature.forcing = { "pack": "…/pack.json", "files": ["站点.csv"], "metadata": "预设名 | 元数据.json 路径 | 内联对象" }`（`temperature.forcingMetadata` 为 `forcing.metadata` 的简写）；旧字段 `temperature.era5.pack` 继续有效。数据包用 `stream-engine era5-register`（ERA5）或 `stream-engine forcing-register`（其他网格来源，索引里带元数据）登记，站点 CSV 无需登记。

**命令**：`stream-engine forcing-preset [名称]`（列出预设 / 输出预设 JSON）、`stream-engine forcing-check <预设名|元数据.json|JSON 文本> [--data 数据包索引.json | 站点.csv ...] [--json]`（校验元数据，加 `--data` 时再按元数据打开数据：变量/列、时间解析、站点位置；`--json` 输出 `{ok, errors, warnings, notes, resolved}`）、`stream-engine forcing-register <索引.json> --metadata <预设|元数据.json> <文件.nc>...`。

**运行记录**：日志写出所用元数据与警告；`scene_summary.json` 的 `temperature.forcing` 记录元数据名与来源、各量的源变量/单位/高度、高度订正、换算（`derived`）、忽略项（`ignored`）、被 `missing`/`range` 剔除的值数（`valuesRemoved`）与警告；`temperature.era5` 保持原样。

**EB 的参考高度**仍按 ERA5 约定（风 10 m、气温/露点 2 m）；元数据的 `heightCorrection` 只负责把源数据高度折算到这个约定（风对数律，气温可选递减率），`energy.cpp` 里把它们当作气动阻抗高度处的值是已知近似，本机制不改变它。

**3 小时（粗时间分辨率）强迫下的语义。** EB 的节点是 EB 自己的整点时间栅格（`marchStart + 3600 s × k`），表面热历史是 7 h 的**时间窗**，所以 `spinupHours` 的“时次个数”= 小时数，与强迫数据的时间步无关。粗步长数据由标准化层重采样到逐小时（瞬时量线性插值，缺口超过 `max(6 h, 2×步长)` 视为缺测；通量量守恒分配）；此时 7 个节点只跨约 2–3 个强迫时次，起点气温是插值值而不是观测，建议把 `spinupHours` 调到 ≥ 12。不建议把 EB 节点直接改为 3 h。

**限制**：网格数据须为整点记录（步长为整数小时），亚小时网格数据请先重采样；GRIB 请先转 NetCDF；`precipitation`、直射/散射短波只解析校验、EB 不使用；无向下长波时可选 Brutsaert 晴空参数化（`longwaveDown.fallback`，不含云，阴天偏低，强制警告）；无向下短波无法运行。
## 同化（直接模拟 / 同化）

配置块 `assimilation`（`stream-image-config` v2，可选）。只需给出观测是什么和数据文件，其余（观测/背景误差、迭代、控制变量）是 `app/assimilation.cpp` 的内置默认值：

```json
"assimilation": {
  "observation": "brightness",
  "data": "D:\\obs\\bt.tif",
  "optical": "D:\\obs\\reflectance.tif",
  "views": [{ "data": "D:\\obs\\bt_oblique.tif", "vza": { "value": 55 }, "vaa": { "value": 90 } }]
}
```

- `observation`：`brightness`（波段数 = 热红外波段数，需启用热红外）、`lst`（1 波段，固定发射率约定，10.5 μm）、`components`（4 波段 Tss/Tsh/Tcs/Tch）；NaN 为缺测；
- `optical`（可选）：波段数 = 光学波段数，给出时 LAI 也作为控制变量；`views` 只用于亮温；
- 控制变量：RT 背景为四组分温度；EB 背景为土壤水分 + Vcmax（组分温度由过境时刻能量平衡的隐式微分 dT/dx = −(∂R/∂T)⁻¹∂R/∂x 给出）；不含发射率；
- 雅可比来自模型内置的可微算子：物理核为标量类型模板，同化以 `Dual<8>`（`physics/dual.h`）前向自动微分运行与成像相同的代码；
- 输出 `analysis_components.tif`、`background_components.tif`、`analysis_uncertainty.tif`、`analysis_qa.tif`（质量位、O−B、O−A、O−A RMS、DFS、观测数、迭代、MAP 代价 J_b、J_a；质量位见下文“温度反演”一节的 QA 表），EB 或有光学时加 `analysis_controls.tif`、`background_controls.tif`，EB 加 `analysis_fluxes.tif`；本次 `optical_*`/`tir_*` 为分析场的正向图像。

默认值：σ_o 亮温 0.5 K、LST 1.0 K、组分 2.0 K、反射率 0.02；σ_b 组分温度 5 K（相关 0.5）、土壤水分 0.10、Vcmax 30%、LAI 30%；RT 20 次、EB 10 次迭代。每个 Gauss–Newton 步都要在候选点求值、确认 MAP 代价下降后才接受，否则依次回溯到 1/2、1/4（2026-11-21 FIX S-5）。EB 背景的雅可比只是过境节点的隐式导数，不含热历史，GN 方向不一定是下降方向，因此多数 EB 像元以“线搜索停滞”（位 10，代价已下降，默认不拒收）结束。**准牛顿说明（2026-11-24）**：隐式导数在已收敛状态上冻结了 1/L（Monin–Obukhov 稳定度）与对流阵风热通量，所以 x（Vcmax、土壤水分、LAI）改变时经稳定度反馈引起的温度变化没有进入雅可比；2026-11-24（M3）起气动阻抗、位移高度、粗糙度、u*、rac、叶边界层对 LAI 的偏导已进入雅可比（此前 LAI 只通过辐射与通量面积缩放起作用，叶光照 dT/dLAI 偏 +80 %）。冻结 1/L 与阵风的影响（合成作物场景）：LAI 的叶光照 dT/dLAI 比全非线性有限差分仍偏 +40 %，Vcmax25 的叶光照梯度偏约 +55 %，土壤光照梯度符号可能相反；因此 EB 同化的增量是“方向近似”，以 MAP 代价下降（线搜索）为准。联合隐函数求导（把 1/L 与阵风并入未知量）的评估与不实现的理由见 `docs/model-remaining-issues-20261005.md`。

## 地表温度的分裂窗反演

在 STREAM 顶部选择 **反演 → 地表温度反演**。一次计算一个视角，短波段亮温定义参考网格。长波段亮温、可选云掩膜和所有栅格辅助量须与参考网格一致。两波段输入为大气顶亮温（K），柱水汽为 cm，角度为度，掩膜非零剔除。

选择 **TiRT 均匀冠层**时填写 LAI、两个波段各自的土壤和叶片发射率、太阳天顶角/方位角和观测方位角。STREAM 的 TiRT 四组分长波权重之和作为方向有效发射率。选择 **导入 TiRT 发射率**时填写两个波段分别计算好的有效发射率。分裂窗以短、长波段亮温顺序运行，对水汽分箱，对观测天顶角线性插值，超出系数域的像元记为无效。

系数可用 JSON 字段 `viewZenithNodesDeg`、`waterVapourEdgesCm` 和 `coefficients`，数组顺序为 `[角度节点][水汽箱][c0…c7]`。也可使用 SLSTR 的 66 行、15 列旧版 TXT 表，使用第 3 至 10 列。选择与传感器、波段顺序和昼夜条件匹配的表。

输出 `lst.tif`（K）、`lst_qa.tif`（质量位、短波段有效发射率、长波段有效发射率）及运行摘要。质量位 1 表示输入无效或超出系数域，2 表示云/掩膜，4 表示温度超出 220–365 K。

## 叶面积指数反演

选择 **反演 → 叶面积指数反演** 打开配置窗口。选择已做大气校正的多波段地表方向反射率和同网格 IGBP 地类，填写过境时刻与观测角度。反射率的波段数和顺序须与光学波段表一致。可提供同网格的土壤水分、高程和云掩膜。

PixelRT 使用地类叶片光谱、BSM 土壤光谱和均匀冠层反射率算子，在 0–10 m²/m² 范围内拟合 LAI。每个反演像元至少使用两个 0–1 反射率波段。输出 `lai.tif`（m²/m²）及 `lai_qa.tif`（质量位、反射率拟合 RMS、使用波段数）。

## 叶绿素反演

选择 **反演 → 叶绿素反演**。提供已做大气校正的多波段地表反射率、地类、LAI 和观测几何。至少使用两个光学波段，其中至少一个波段的中心位于 500–750 nm。以 PROSPECT 的叶片光谱和均匀冠层方向反射率共同约束 Cab，搜索范围为 0–100 μg/cm²。输出叶片 Cab 的 `cab.tif` 和质量与拟合残差 `cab_qa.tif`。

## 温度反演（LST / LSCT）

选择 **反演 → 地表组分温度反演** 打开四组分反演窗口。添加同网格的热红外观测并填写各自的角度、波长和误差，再设置四组分背景与同地类窗口。分裂窗 LST 和已完成大气校正的冠层顶亮温各有独立观测类型。窗口调用原生 `inversion.target = "lsct"`，共用正向成像的四组分权重。双视角下四组分解依赖背景或邻域信息，应结合 `lsct_qa.tif` 的信号自由度、质量位和后验不确定度判断支持程度。脚本入口也支持单温度 LST。

- `target: "lst"`：每像元一个辐射温度，1/σ² 加权 Gauss–Newton，发射率误差并入不确定度；输出 `lst.tif`、`lst_uncertainty.tif`、`lst_qa.tif`；
- `target: "lsct"`：以 RT 输入或 EB 解为背景的 MAP Gauss–Newton，可选同地类 s×s 窗口；输出 `lsct.tif`、`lsct_uncertainty.tif`（后验 1σ）、`lsct_qa.tif`（质量位、残差、DFS、观测数、迭代、MAP 代价 J_b、J_a）、`lsct_fractions.tif`（中心像元首个有效观测的四组分归一化有效权重 w_k/Σw，不是几何面积比例）、`lsct_radiance_fractions.tif`（同一观测按后验温度计算的发射辐亮度贡献比例 w_k B(T_k)/Σ w_j B(T_j)，不含反射天空），后验组分温度同时用于本次热红外成像。

亮温观测的模型值含反射天空项（同上节），LST 产品观测不含；EB 运行时 `scene_summary.json` 的 `components` 统计与 `components.tif` 一致（EB 解），被反演/同化后验替换时另有 `posteriorComponents`。

质量位 0–8 与 LS4T `base/quality.py` 一致，位 9–11 为 STREAM 扩展。反演（`lst_qa.tif`/`lsct_qa.tif` 第 1 波段）与同化（`analysis_qa.tif` 第 1 波段）共用同一套定义（2026-11-21 FIX S-5 QA 调整）：

| 位 | 值 | 含义 | 默认拒收（`rejectQaBits=895`） |
| --- | --- | --- | --- |
| 0 | 1 | 输入无效 | 是 |
| 1 | 2 | 云/掩膜 | 是 |
| 2 | 4 | 超出合理范围（反演 200–380 K；同化控制量停在边界） | 是 |
| 3 | 8 | 反演失败（背景点算子求值失败等；该像元不计入分析，分析场为背景） | 是 |
| 4 | 16 | 病态（法方程奇异、EB 隐式导数无效） | 是 |
| 5 | 32 | LS4T 归一化失败（STREAM 不设置） | 是 |
| 6 | 64 | LS4T 廓线不匹配（STREAM 不设置） | 是 |
| 7 | 128 | LS4T 融合拒收（STREAM 不设置） | 否 |
| 8 | 256 | 信息量不足（LSCT DFS < 1；同化 DFS < 0.2） | 是 |
| 9 | 512 | 未收敛：达到迭代上限时代价仍在下降，或每个试探步长上算子都求值失败；同化中法方程奇异时也置位 9（同时置位 4）。LSCT 反演中法方程奇异置位 3 与 4、不置位 9；LST 反演（单温度）只有迭代上限一种 | 是 |
| 10 | 1024 | 线搜索停滞：至少一个 Gauss–Newton 步已降低 MAP 代价，之后沿 GN 方向（步长 1、1/2、1/4）无法再降低；输出代价最低的已求值状态 | 否 |
| 11 | 2048 | 未更新：没有任何步长能降低代价，分析 = 背景（J_a = J_b） | 否 |
| 12 | 4096 | 无可用观测或无控制量（仅同化；2026-11-24 A2）。总与位 0 同时出现，位 0 单独出现才表示输入无效（几何/LAI/太阳位置）；分析 = 背景 | 否（位 0 已拒收） |

位 3 与位 4 的区分（2026-11-24 I1）：LSCT 反演在背景状态处观测算子求值失败（例如组分温度极低使 Planck 辐亮度为 0）只置位 3，不置位 4、不计入 `illConditionedPixels`；位 4 只用于法方程/背景协方差奇异。位 9 的像元在 `scene_summary.json` 里（仅 LSCT 反演与同化；LST 反演不拆分）分为 `iterationLimitPixels`（达到迭代上限）与 `stepEvaluationFailedPixels`（每个试探步长上算子都求值失败）（2026-11-24 I2，与同化 `stopReasons.iterationLimit/stepEvaluationFailed` 一致；`notConvergedPixels` 仍是两者之和）。反演产品中，凡是 `lst/lsct` 为 NaN 的像元，`*_qa.tif` 第 1 波段要么非零（云/输入无效/失败/越界，可据此判断原因），要么与产品一同为 NaN（填充地类，不处理）（I3，核对为预期行为）。同化与反演的法方程奇异判据统一为相对阈值：主元 ≤ 1e-12 × 矩阵最大元即视为奇异（2026-11-24 A3；同化原为绝对 1e-14，示例结果逐位不变）。

**健壮优先：可疑就标注，不中止（2026-12-01）**：STREAM 引擎的原则是“中间出错也要有结果”。(1) **像元级**：成像、EB 求解、LST/LSCT 反演、同化的逐像元循环里，一个像元抛异常只让该像元无效（产品为空值或回退背景，QA 位 3“求解失败”），其余像元照常计算（`ParallelError::tolerate`）；阶段级失败（读不到输入栅格等）才走 `capture/rethrow`。(2) **阶段级降级**：同化或 LST/LSCT 反演整段失败（观测文件缺失、波段数不符、协方差栅格有误）时，退回背景场正向模拟并照常输出，`scene_summary.json` 的 `assimilation.skipped`（或 `inversion.skipped`）为 true 并给出 `reason`，`runMode=simulation`。(3) **PixelEB 收敛**：未收敛像元比例超过 `maxUnconvergedFraction` 不再中止，降为警告（见上）。(4) **标注**：所有可疑事件登记到进程内的 `warnings` 列表，写入日志（“警告：”前缀，服务端显示为 warning 级）与 `scene_summary.json` 的 `warnings` 数组，`degraded` 为 true 表示至少有一项降级或可疑；这些都不改变退出码（PixelEB 收敛警告仍为 `2`），产品照常写出。(5) 服务端提交期的可恢复问题（取值越界、可选文件缺失、互斥选项同时给出）同样不再拒绝，在拷贝上钳位/回缺省/忽略，并由 `sceneWarnings` 返回提示。仍然拒绝的只有无法继续的输入：过境时刻非法、必需的地表栅格缺失或无效、没有任何任务。

**同化质量位与分析场的采用（2026-11-24 澄清，2026-12-01 修订）**：上表“默认拒收”只作用于**输入观测**的 QA 掩膜（`rejectQaBits`）。同化**输出**另有一道掩膜 `assimilation.adoptRejectBits`（缺省 20 = 位 2 + 位 4）：分析结果的 QA 带有这些位之一（位 2：分析温度超出 200–380 K 或控制量触到搜索边界；位 4：病态）时，该像元**不采用分析场**，组分温度、LAI、土壤水分、Vcmax 回退为背景，`analysis_fluxes.tif` 置 NaN，成像用背景状态，`analysis_qa.tif` 第 12 波段“analysis adopted”记 0，`scene_summary.json` 的 `assimilation.rejectedAnalysisPixels` 计数；QA 与 O−B、O−A、DFS、代价等诊断量照常保留以便检查。位 8/9/10/11（信息量不足、未收敛、线搜索停滞、未更新）仍只标注、照常采用。`adoptRejectBits=0` 恢复 2026-12-01 之前“总是采用”的行为；也可按需加入位 8、9。**兼容性**：此前带位 2 或位 4 的像元现在回退背景，EB 同化里控制量（土壤水分 0.02/0.60、Vcmax、LAI）触界的像元可能不少，对比旧结果时先设 `adoptRejectBits=0` 以排除这一项。

**EB 背景节点未闭合的像元不做同化（2026-12-01）**：EB 同化的隐式导数以过境节点 R(T,x)=0 为前提。`EbOutcome` 现在带 `converged`、`meltLimited`、`stabilityLimited`；过境节点未在 `maxIterations` 与括号法内闭合的状态，无论在背景还是在迭代候选点，都按“不可线性化”处理——背景处未闭合则该像元不分析（`scene_summary.json` 的 `assimilation.ebBackgroundRejectedPixels`，该计数也包含背景求解直接失败的像元），候选点未闭合则回溯线搜索把它当作评估失败。1/L 触及限幅（`stabilityLimited`）只作信息：此时 1/L 对控制量是常数，冻结线性化与之自洽。

**同化一致性诊断（2026-12-01）**：`scene_summary.json` 的 `assimilation.consistency` 给出 `meanCostPerObservation`（ΣJ_a/Σm）、`observationCostPerFreeObservation`（ΣJ_o/Σ(m−DFS)，Desroziers）与 `rmsOmbK`。代价取 χ² 形式（无 ½）；线性高斯问题且 B、R 正确时前两者的期望都是 1。显著大于 1 说明 B 或 R 偏小、观测与模型存在控制量无法解释的偏差，或线性化不可信（EB 的准牛顿雅可比会推高它）；显著小于 1 说明 B 或 R 偏大。`analysis_qa.tif` 追加 3 个波段：10 `RMS O-B thermal (K)`、11 `controls with analysis sigma < 0.9 background sigma`（逐控制量的“被约束”个数；DFS 对所有控制量求和，一个组合被约束就接近 1，掩盖其余控制量完全没有信息）、12 `analysis adopted`。前 9 个波段含义与顺序不变。

“收敛”的判据是 GN 步长：每个控制量的步长都小于 1e-3 倍背景 σ（LSCT 为 1e-3 K）。MAP 代价 J = Σ(y−h)ᵀR⁻¹(y−h) + (x−x_b)ᵀB⁻¹(x−x_b) 写在 `analysis_qa.tif` 第 8/9 波段（背景/分析）和 `lsct_qa.tif` 第 6/7 波段。线搜索保证 J_a ≤ J_b。各停止原因的像元数记在 `scene_summary.json` 中：同化为 `assimilation.stopReasons`，反演为 `inversion.counts`。字段说明与配置示例见 [地表温度与组分温度反演：方法与接口](../../../docs/lst-lsct-inversion.md) 第 6 节。卫星分裂窗 LST 与产品链由 LS4T 承担。

## 反演原型

`python/stream-inv/examples/autograd-demo/` 是“stream-engine 生成样本、STREAM 做反演”的可微单像元原型：用 autograd 复刻本文的 `hom3` 节点辐射度与 Planck 链，做梯度校验和合成 LAI/组分温度反演。当前只支持均匀冠层、单像元、多波段亮温与视角间隙；完整 BRF、大气、EB 时间序列和多像元矢量化尚未接入。见 [python/stream-inv/examples/autograd-demo/README.md](../../../python/stream-inv/examples/autograd-demo/README.md)。

LST（分裂窗）与 LSCT（组分温度）反演的算法、产品字段、数据契约与已知缺口见 [地表温度与组分温度反演：方法与接口](../../../docs/lst-lsct-inversion.md)。

## 输出

| 文件 | 内容 |
| --- | --- |
| `optical_reflectance.tif` | 各光学波段冠层顶方向反射率 |
| `tir_brightness_temperature.tif`、`tir_surface_temperature.tif` | 各热红外波段亮温、发射率归一化方向温度（K） |
| `solar_geometry.tif` | 过境时刻太阳天顶角、方位角 |
| `components.tif` + `components.json` | EB：过境时刻 Tss、Tsh、Tcs、Tch（K），可直接作为 RT 的组分温度文件 |
| `eb_forcing.tif` | EB：过境时刻气温、水汽压、气压、风速、下行短波（水平面）、下行长波、土壤水分 |
| `eb_fluxes.tif` | EB：净辐射、显热、潜热、土壤热通量（W m⁻²）、迭代次数、是否收敛、Obukhov 长度（m）、摩擦速度 u*（m s⁻¹）、稳定度是否收敛；以及能量残差、稳定度残差、稳定度限幅、阵风残差、空气密度、气动粗糙度/位移/冠层权重、短波限幅标记 |
| `scene_summary.json` | 像元计数、各波段统计、EB 时次、收敛像元数、反射天空来源（`reflectedSky`）等 |

GeoTIFF 沿用地表类型栅格的网格和坐标系，空值为 NaN。
