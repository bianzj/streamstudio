# STREAM 遥感影像模拟引擎（stream-engine.exe）

`stream-engine` 的像元成像模式：一次运行对应一个过境时刻，输出整景光学反射率、热红外亮温与方向温度。组分温度有两种来源：

- **RT**：已知组分温度，直接给出 Tss/Tsh/Tcs/Tch（常数、单波段/24 波段栅格，或 4 波段 `components.tif`）；
- **EB**：未知温度，由逐小时气象强迫（一天到一年的数据包；以 ERA5 / ERA5-Land 为用例，见下文“气象强迫来源”一节）驱动，从过境前 `temperature.spinupHours` 个整点时次（缺省 7；2026-11-21 FIX B10 起相对过境往前启动，此前固定从过境当天 00 UTC 起算；2026-11-24 缺省由 24 h 改为 7 个时次）逐时次求解四组分能量平衡到过境时刻，再成像。物理与默认值对齐 TiRT/TIRTEB：`hom3` 节点辐射度全阶长波与短波、均匀冠层标准热点闭合、Raupach 气动阻抗（含对流阵风与 400 s m⁻¹ 分段限幅）、Farquhar 气孔 `g0` 下限、1/L 自适应松弛稳定度、7 h 表面热历史或 3 m 土柱。

STREAM 源码位于原生引擎的 [Pixel 模式和共用模块](../README.md)。物理基准与模块对照见 [移植说明](stream-porting.md)。

## 三维栅格参数（土壤含水量、LAI、冠层高度、逐列叶片参数、组分温度）

2026-12-15：体元引擎（VoxelRT、VoxelEB；GPU 与原生 CPU）可用一张俯视栅格给每个地面列 (x, z) 赋值。只有三个量（2026-12-16 另加 VoxelRT 的逐列叶片 PROSPECT 参数，见表与下文），没有逐高度层的三维输入，界面不显示。共用实现 `shared/geometry/surface_raster.*`（重采样、nodata 回落、时间插值、LAI → 逐体元 LAD 只此一份）。

| 键（`configuration.scene.*`） | 含义 | 有效范围 |
| --- | --- | --- |
| `soilMoisture` | 土壤体积含水量（m³/m³），作用于背景土壤体元 | 0–1（再夹到材质饱和含水量） |
| `lai` | 叶面积指数（m²/m²），作用于湍流植被体元 | 0–20 |
| `vegetationHeight` | 冠层顶高度（m，地面以上） | 0–1000 |
| `vegetationBase` | 冠层底高度（m，地面以上，缺省 0） | 0–1000 |
| `ladFile` | 兼容入口：逐列 LAD 栅格（m²/m³，整列同一密度；旧 `background.ladfile`） | 0–100 |
| `cab` | 叶绿素（μg cm⁻²），逐列叶片 PROSPECT-D，只 VoxelRT（2026-12-16） | 0–150 |
| `car`（别名 `cca`） | 类胡萝卜素（μg cm⁻²），同上 | 0–60 |
| `anth`（别名 `cant`） | 花青素（μg cm⁻²），同上 | 0–30 |
| `cw` | 等效水厚（cm），同上 | 1e-5–0.1 |
| `cdm` | 干物质（g cm⁻²），同上 | 1e-5–0.1 |
| `leafN` | 叶结构参数 N，同上 | 1–4 |
| `componentTemperatures.{soilSunlit, soilShaded, leafSunlit, leafShaded}` | 组分温度（K），只 VoxelRT（2026-12-16）；组分名同 PixelEB `temperature.components` | 150–400 |

每个键的取值结构与 PixelEB 的 `surface.*` 相同：`{"file": "…", "band": n}` 或 `{"value": x}`，另可写 `source: "constant" | "raster"` 显式选择；可选 `times`（每个波段的时刻，与气象节点 t 同一格式：年积日小数；第 band … band+n−1 波段依次对应，按节点时刻线性插值，区间外取端值；不给只用 `band`）与 `resample`（`bilinear` 缺省 / `nearest`，只用于按地理参考重采样）。相对路径相对工程目录。

- **栅格与地面列的对应**：栅格与场景 DEM 都带地理参考时，列中心按 DEM 在场景中的实际摆放（`demHeightAboveMinimum`）换到 DEM 地图坐标，再按栅格自身的地理参考取值（坐标系不同时转换），与地形逐列对齐；其余情形整幅覆盖场景、俯视北上（影像列 = x，影像第 0 行 = 最大 z，与 `soil_water_T=*.tif`、`surface_rasters.tif` 同一方向），尺寸与列网格相同时一一对应，不同时按比例最近邻并写 warning。
- **回落**：文件读不了、波段不存在、值超出有效范围、nodata / 非有限值、列在栅格范围外 → 该列保留原值（土壤：地形经验场或材质 smc / BSM SMC；植被：冠层参数 density），写 `SURFACE_RASTER warning`，不中止。
- **土壤含水量的优先级**：`soilWater` 开启时以水量平衡为准，栅格只作水柱表层初值（深层按 soilWater 现有初值规则缩放）；否则 栅格 > `terrainEnvironment` 经验场 > 材质 smc。作用：VoxelEB 的土壤阻抗（Sellers）与热性质（Johansen）、热红外发射率（GPU `voxelAirs.soilMoisture`；原生 CPU 逐体元材质，与 soilWater 同一函数 `soilAtMoisture`）；BSM 土壤光谱按列含水量取变体行（与 soilWater per-column 同一变体表，步长 0.01；背景不是 BSM 时不变并提示）；被动 / 主动微波与毫米波的逐体元含水量。VoxelRT 只用于 BSM 光谱与微波（没有能量平衡）；VoxelRT 没有气象时刻，取第一层（或 `band`）。
- **LAI 与冠层高度**：列内 LAD = LAI / (vegetationHeight − vegetationBase)，体元按与 [base, height] 的重叠比例取值（列 LAI 与体元厚度无关），范围外的体元标为无叶（`VoxelLink.leafDensity < 0` → 密度 0）；未给高度时取该列已有植被体元的高度范围。只作用于已存在的湍流植被体元（Vegetation、冠层 structureType = canopy、无 HEX 介质）：栅格不新建体元，列中没有植被体元或体元不覆盖 [base, height] 时写 warning；场景没有这类体元时 warning 说明 LAI 栅格未使用。LAI 的时间维只取运行起始节点。
- **LAI 垂直分配 `lai.profile`（2026-12-16）**：`uniform`（缺省，上面的均匀分配）；`scale`（保留体元已有叶面积密度分布——`leafDensity > 0` 或冠层 density——整列乘同一因子到目标 LAI，原列 LAI 为 0 的列退回 uniform 并 warning）；`beta`（`profileA` / `profileB` > 0，缺省 2 / 2：相对高度 t = (z − base)/(top − base) 上按 Beta(a, b) 分配，体元权重 = 体元区间的 Beta CDF 之差，列 LAI 守恒）。作用对象同上（OBJ 体元化的树叶在内，HEX 体元不改并计数）。非 uniform 时诊断另写原有列 LAI 与 LAD 重心高度（前 / 后）。
- **输出**：`surface_rasters.tif`（俯视北上：土壤输入 / 作用值，LAI 输入 / 作用值（Σ LAD × 层厚）、冠层高度、底高）与 `diagnostics/surface_rasters.json`（来源、统计、warning）。未配置任何键时不写，结果逐位不变。
- **逐列叶片参数（2026-12-16，只 VoxelRT）**：`cab` / `car` / `anth` / `cw` / `cdm` / `leafN`（键名、单位、范围同 PixelEB `surface.*`）作用于湍流植被体元（判据同 LAI）中网格光谱为 Prospect 的体元：给出的参数按步长量化（Cab 0.5、Car 0.25、Anth 0.05、Cw 0.0005、Cdm 0.0002、N 0.01），没给或 nodata 的取网格光谱自己的参数（Car / Anth 为 0），量化后与网格光谱相同则用网格光谱；不同组合去重后各算一次 PROSPECT-D（`Compo::resolveSpectrals`），变体行追加到 `spectrals`，逐体元行号写 `voxelSpectralRows`（GPU binding 18，与 BSM 土壤变体共用；着色器 `voxelSpectralId`，湍流叶片的反射 / 透射在 `voxelrad_image.comp`、`voxelrad_diffuse_single.comp` 中都经它取，原生 CPU 经 `materialOf`）。实现 `voxelrt/host_scene.cpp` `assignLeafRows`；日志 `SURFACE_RASTER leafSpectrum`，诊断加各参数输入波段与 json `leaf`。VoxelEB 暂不支持：给了只 warning 并忽略（结果逐位不变）。时间维只取第一层。
- **逐列组分温度（2026-12-16，只 VoxelRT）**：`componentTemperatures` 为嵌套对象，四个子键取值结构同上。背景土壤体元（meshId 0 且 Soil）的向阳 / 背阴温度取 `soilSunlit` / `soilShaded`，湍流植被体元（判据同 LAI）取 `leafSunlit` / `leafShaded`，替代材质 thermals，按向阳比例混合的规则不变；缺失 / nodata / 越界的组分用材质值并 warning，其它体元不变。逐体元覆盖 `VoxelrtIO::voxelTemperatures`（每体元 2 个 float，≤ 0 = 材质值）→ GPU binding 19（着色器 `voxelTemperature`）/ 原生 CPU `materialOf` / `voxelrt.bin` 导出，未配置时只有占位、逐位不变。日志 `SURFACE_RASTER componentTemperature`，诊断加各组分输入波段与 json `componentTemperatures`。VoxelEB 不支持（温度来自能量平衡），给了只 warning 并忽略。
- **限制**：工作台运行时工程（`.stream-runtime-*`）不会改写这些键的路径，引擎在运行时目录里找不到相对路径时回到原工程目录。

## VoxelEB 热启动切线敏感度（control.voxelSensitivity）

2026-12-16：`control.voxelSensitivity = {iterations = 24, step = 0.05, groups: [{name, parameter, mask?, step?}]}`，只 VoxelEB（GPU 与原生 CPU 冠层路径；平坦土壤 CPU 路径跳过并 warning）。`parameter`：`soilMoisture`（相对；mask 列的背景土壤体元含水量，阻抗 / 热性质 / 热红外发射率随之变化，逐列 BSM 光谱变体可用时同时重取光谱行并重算短波）、`vcmax`（相对；mask 列的植被体元，GPU binding 42 逐体元倍数 / CPU 材质副本）、`airTemperature`（绝对 K，全场）、`windScale`（相对，全场）。`mask` 与三维栅格参数同格式（逐列 ≥ 0.5 选中，最近邻），省略为全场。

只在最后一个节点：原流程收敛、写完全部原产品（逐位不变）后，每组从收敛态热启动（温度历史取上一节点），两侧各做固定 K 次耦合迭代 + 收尾，不按收敛判据退出，各成像一次；写 `sensitivity/<组名>_<原影像名>`（(Y₊ − Y₋)/(2h)，相对参数 dY/d ln θ、气温 dY/dK，与原影像同尺寸同波段）与 `sensitivity/index.json`。冻结：节点间热历史、场景 1/L、Deardorff w*、场景显热、街谷气温与船体水温（气动阻抗按扰动后的气象重算一次）。结束时恢复快照并重新提交历史，运行末状态与未配置相同。实现：`voxeleb/voxel_sensitivity.h`（共用）、`Voxeleb::runSensitivity`、`Command::runShortwave / runEnergyFixed / commitHistory`、`cpu_canopy_run.h`。与外部重跑差分的对比见 `docs/release-next-draft.md` 同日一节（土壤组 GPU 相差 3%；冻结稳定度使气温 / Vcmax 偏 10–40%，风速组不宜直接用于反演）。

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
  //      "temperatureMethod": "robust", "diffuseSplit": "erbs", "enforceSolarLimit": true,
  //      "soilResistanceMethod": "sellers", "soilThermalMethod": "johansen", "leafWaterStress": "moisture" } }
  "skyLongwave": { "mode": "auto" },   // 可选：反射天空项的下行长波，见下文“热红外观测算子”
  "region": { "startRow": 0, "endRow": 100, "startColumn": 0, "endColumn": 100 },
  "threads": 0
}
```

`view.vaa` 是从像元指向传感器的方位角（北起顺时针，与 SPA 太阳方位同一约定），VAA = 太阳方位角时为热点方向；“传感器看向像元”的方位需先加 180°。VZA、VAA、纬度、经度为常数时须分别在 [0, 90)、[−360, 360]、[−90, 90]、[−180, 360] 内，否则配置报错。

### 热红外观测算子

正向成像、LST/LSCT 反演与同化共用 `shared/imaging/thermal_view.cpp`。四组分权重 w_k 由 TiRT 比例、发射率及 `hom3` 多次散射决定。冠层顶辐亮度为

L = Σ w_k B(T_k) + (1 − Σ w_k) · B(T_sky)，T_sky = (L↓/σ)^¼

像元模式的 GPU 版本（2026-12-11 起，逐像元物理在 GPU 上算，GLSL/C++ 单源核 `shared/shader/stream/pixel_canopy.h`、`pixel_structured.h`、`pixel_urban.h`、`pixel_cones.h`、`pixel_energy.h`）：`--backend gpu`（或 `auto`）时，
  - 成像：均质冠层、垄行 / 树冠（平地、单坡、DEM 面元）、城市、统计锥像元的光学与热红外都在 GPU 上成像（平地锥群、锥类超过 4 类时那几类像元留 CPU）；
  - PixelEB 能量平衡（2026-12-12，单精度）：四组分（含垄行 / 树冠与统计锥，长波按 4×5 线性算子）与城市 8 组分的迭代在 GPU 上求解，状态跨时次留在 GPU；强迫插值、SPA、短波准备与城市热状态提交在 CPU。单精度结果与 CPU double 的差：组分温度 p99.9 约 0.02 K，约十万分之五的长尾像元差 > 1 K；
  - 反演与同化在 CPU（同化开启时能量平衡也走 CPU）。
  `auto` 在场景小到 CPU 更快时直接用 CPU（成像：CPU 预估 < 0.25 s；能量平衡：CPU 预估 < 1.5 s）。加速默认编译进引擎（`tools/build-engine.ps1 -DisableStreamVulkan` 才关闭）；设备不可用、没有这类波段、地形模式或反演/同化不支持时自动回退 CPU 并在日志与 `scene_summary.json` 的 `warnings` 里写明原因（`--backend gpu` 写警告，`auto` 只写日志），不会因此失败。引擎 `--capabilities` 的 `pixelVulkan` 与 `pixelVulkanRequirements` 描述这一能力。服务端按工程 `computeBackend`（缺省 `auto`）传 `--backend`。

第二项是各向同性天空长波的反射（Kirchhoff：方向—半球反射率 = 1 − 方向有效发射率，2026-11-20 起加入）。`tir_surface_temperature.tif`（LST 产品约定）仍为 Σ w_k B(T_k) / ε，不含反射天空。L↓ 来源由 `skyLongwave` 决定：

| 配置 | L↓ |
| --- | --- |
| 省略或 `{ "mode": "auto" }`（推荐，缺省） | EB：过境时刻气象强迫的 `strd`；RT：Swinbank 晴空公式 5.31×10⁻¹³ T⁶，T 取阴影叶片温度（无叶取阴影/光照土壤温度）代替气温；只做 LST 反演且没有组分温度时取该像元观测亮温的均值 |
| `{ "value": 350 }` 或 `{ "file": "...", "band": 1 }` | 指定常数 / 同网格栅格（W m⁻²，0 表示该像元不计）（隐藏：只能写在配置里） |
| `{ "mode": "none" }` | 不计反射天空（2026-11-20 之前的行为；与 `{ "value": 0 }` 效果相同）（隐藏） |

L↓ 由背景状态一次确定，反演/同化改变组分温度后不再重算，保证反演与其结果的正向图像用同一算子。宽带 L↓ 折算为黑体天空温度会高估大气窗区（8–13 μm）的天空辐亮度，对 ε≈0.97 的地表约多出 0.1–0.2 K；需要更精确时请给出窗区等效的 L↓。`scene_summary.json` 的 `reflectedSky` 记录来源。

太阳在（局地坡面）地平线以下时没有光照组分：光照土壤/叶片的权重并入阴影组分（与光学路径一致），有效发射率不变。`soilEmissivityModel`、`soilEmissivityK`、`surfaceTemperatureNormalisation`、`soilEmissivity`、`soilEmissivityWet` 写在 `temperature.energy` 下，EB 与 RT 两种模式都读取。取值与层级（推荐 = 缺省、排第一；备选 = 界面可选；隐藏 = 只能写配置，见下节开头）：`soilEmissivityModel` 为 `hapke`（推荐，缺省）或 `constant`（备选；旧值 `None` 为别名）；`skyAngularModel` 见下表；`surfaceTemperatureNormalisation` 为 `retrieval`（推荐）或 `directional`（隐藏）；针叶林（IGBP 1、3）叶片光谱 `surface.needleLeafModel` 为 `Prospect`（推荐）或 `Liberty`（备选，STREAM 工作台“针叶林光谱”下拉框；Cab 反演时固定用 PROSPECT）。

### 地类参数表（`classTable`）与逐像元植被参数

地类参数写在引擎外：内置表是运行目录 `stream-defined/classes.json`（源文件 `resources/stream/classes.json`，IGBP 0–17 的 `canopy` / `leaf` / `photosynthesis` / `ground` 与顶层 `soil` / `atmosphere` / `aerodynamics`）。运行配置根键 `classTable`（路径字符串，或 `{ "file": "...", "entries": {…} }`）给出的文件与内置表格式相同，只写要改的地类与字段：对象逐键深度合并，标量 / 数组整项替换，新的 `code` 加入；合并后不能通过校验的项跳过并写 warning，不中止。逐像元的 `surface.cab / cw / cdm / leafN / vcmax / vegetationHeight`（常数或栅格，NaN 按地类）优先于地类表。

2026-12-20（FLUXNET 205 站 2000–2014 验证定版）：内置表 Vcmax25 改为 Luo 等 Vcmax25_RF 按 2014 MCD12C1 地类的面积中位数（含 C4）；Ball–Berry 斜率 C3 = 9、C4 = 4（草地保留 4）；叶片 PROSPECT 加类胡萝卜素 Car = Cab/4.5，常绿/混交/落叶阔叶林 Cdm、常绿/落叶阔叶林与草地 N、草地 Cab 调整；叶片热红外发射率（1 − reflTir）取 MODIS 地类库 `IGBP_Emi.txt`（b31/b32 平均：森林 0.990，落叶阔叶 0.973，灌丛/混交 0.9815，草地/湿地/农田 0.9865）。逐像元 `surface.soilEmissivity`（常数或栅格，例如 ASTER GED 裸土发射率底图）给出土壤干端宽带发射率：能量平衡与热红外成像（CPU / GPU）共用，NaN 或不在 (0.8, 1] 的像元用地类值；湿端仍按 `soilEmissivityWet` 规则，Hapke 方向发射率按 像元值/地类值 缩放（保留角度形状）。同化与 LST/LSCT 反演的观测算子仍按地类值；StreamJAX 尚未接入此输入（写了只告警）。

2026-12-08 起，能量平衡真正读取地类表的土壤 `conductivity`、`volumetricCapacity` / `thermalInertia`、`surfaceResistance`、`resistance`（`sellers` 缺省 / `constant`）以及 `atmosphere.referenceHeight`；下表中 `energy` 的同名键只在写了时覆盖它们（此前 PixelEB 总用配置缺省值覆盖，地类表与 `classTable` 的这几项不生效）。`canopy.leafProjection` 必须为 0.5：TiRT 标准闭合按球面叶倾角推导，写其他值时引擎警告并仍按 0.5 计算。

2026-12-26 起，沙漠/裸地（16）与冰雪（15）各用一组给定参数：`ground.spectrum`（波谱库）、`conductivity` + `thermalInertia`、`surfaceResistance`；公式不变，其他土壤仍由 BSM 与含水量计算。某个地类的 `ground` 块自己写了热参数或 `surfaceResistance` 时，以地类值为准，下表的 `soilResistance*`、`soilThermalMethod`、`soilConductivity`、`soilVolumetricCapacity` 只作用于其他土壤地类。要让 16 回到普通土壤，在 `classTable` 里写 `{"code": 16, "ground": {"surface": "soil"}}`。

**永久湿地（IGBP 11，PixelEB）**：仍求解植被和土壤温度。土壤地面且过境气温（含高程订正）≥ 273.15 K 时，起转和过境的背景含水量取输入与饱和值（默认 0.45 m³/m³）中较大者，仍受含水量上限 0.55 约束。`ground.warmWetlandBoundaryResistance`（内置仅 11 设置，10 s/m）覆盖全局土壤边界层空气动力学阻抗，不替换 Sellers 蒸发阻抗。设为 0 可关闭整条湿地规则。低温和冰雪地面不启用；PixelEB 不自行推断季节性雪盖，外部分数混合时应对有雪像元的土壤分量也关闭此规则。同化可调整背景含水量。

### 能量平衡参数（`energy`）

多选一的方法按三层组织：**推荐**＝缺省值，在下表与报错信息里排第一；**备选**＝界面上可以选（STREAM 工作台“能量平衡方法”折叠块）；**隐藏**＝只能写在配置里（工程 JSON / 接口）。2026-12-09 起方法键与 FacetEB / VoxelEB / StreamJAX 用同一键名、同一取值名、同一缺省（共用库 `unified_exchange.h` 的 `parseOption` 解析）：旧键、旧取值只作别名读取（日志写 note），未知取值改用推荐值并写 warning，不报错；`scene_summary.json` 的 `temperature.methodOptions` 写出本次实际使用的方法（统一键名）。

| 键 | 默认 | 含义 |
| --- | --- | --- |
| `scheme` | `tirt` | 只有 `tirt`。旧值 `tirt-analytic`（`tirt` 的旧名）按 `tirt` 计算并写 warning（2026-12-06 起；此前静默接受） |
| `soilHeatMethod` | `surface` | `surface`（推荐）7 h 温度历史；`depth`（备选）每像元一根 3 m 土柱（顶层 1 cm、×1.3 加厚；下边界见 `soilBottomBoundary`）。向阳、阴影土表分别求温度和热通量，共用上一时刻剖面，按当前土壤向阳面积比例加权土表温度推进一次，每个深度只有一个模拟土温。缺测保持时沿用上次混合边界。`direct`（隐藏）净辐射比例。旧整数 `1`/`2`/`0` 是 surface/depth/direct 的别名 |
| `soilBottomBoundary` | `zeroFlux` | 只对 `depth` 有效（其他方法下写了只警告）。`zeroFlux`（推荐）零通量；`fixedTemperature`（隐藏）底层 Dirichlet，初始剖面线性过渡到底温。底温依次取 `deepSoilTemperature`（K，200–350）→ 起转起点的 ERA5 `stl4` → 都没有时保持初值并警告 |
| `stabilityCorrection` | `true` | `true`（推荐）MOST 稳定度修正；`false`（隐藏）纯中性，ψ = 0、1/L 恒为 0。`"prescribedL"`（VoxelEB 旧工程用）在 STREAM 按 `true` 计算并警告 |
| `temperatureMethod` | `robust` | `robust`（推荐，0.8 阻尼牛顿，单步最多 5 K）或 `direct`（隐藏，含潜热导数的近似导数） |
| `diffuseSplit` / `diffuseFraction` | `erbs` / `0.2` | 直/散拆分：`erbs`（推荐，EB 缺字段即 erbs，Erbs 反算，需要短波输入）或 `fixed`（备选，比例 `diffuseFraction`，0–1，缺省 0.2）。旧写法：没有 `diffuseSplit` 时 `diffuseFraction = -1` 读作 erbs、0–1 读作 fixed（旧工程结果不变）。RT 模式没有短波输入，总按 fixed；显式要求 erbs 时改用 fixed 并警告（原为报错） |
| `enforceSolarLimit` | `true` | 晴空 DNI 上限，超出直射转漫射 |
| `soilResistanceMethod` | 地类表（内置 `sellers`） | `sellers`（推荐，rs = exp(8.206 − 4.255·θ/θs)）或 `constant`（备选，值为 `soilResistance.value`）。旧键 `soilResistance.method` 是别名；只写 `soilResistance.value` 不写方法时按 `constant`（旧工程不变）；都不写时取地类表 `soil.resistance`（可由 `classTable` 改） |
| `soilResistance.value` | 地类表（内置 `200`） | 常数土壤阻抗 s m⁻¹（仅 `constant` 使用）；须为 (0, 100000] 的数值，否则报错（2026-11-21 FIX B-S1）。不写时取地类表 `soil.surfaceResistance` |
| `soilThermalMethod` | `johansen` | `johansen`（推荐）：土壤导热率与体积热容按像元含水量（Johansen）；`constant`（备选）：用 `soilConductivity` / `soilVolumetricCapacity`。旧键 `soilThermal`（旧值 `moisture` = johansen）是别名 |
| `leafWaterStress` | `moisture` | `moisture`（推荐）：叶片水分胁迫 β(θ) 乘到 Vcmax 上（再乘地类表的 `stress`）：相对含水量 θ/θs 低于 `stressWiltingWetness`（缺省 0.2）为 0，高于 `stressCriticalWetness`（缺省 0.6）为 1，中间线性；只作用于土壤地面的像元；对同化的土壤水分控制量可微。`constant`（隐藏）只用地类表的 `stress`（2026-12-03 之前的行为）。STREAM 与 StreamJAX 的 STREAM 路径有此选项（2026-12-20 起 StreamJAX 同式实现；FacetEB / VoxelEB 没有） |
| `leafStressTarget` | `vcmaxG0` | 2026-12-20 方法选项 #15（只在 `leafWaterStress = moisture` 时起作用）：`vcmaxG0`（推荐）β(θ) 同时乘 Vcmax 与 Ball–Berry 残余导度 `stomatalG0`，土壤干到 β = 0 时不再留 g0 × LAI 的残余蒸腾（FLUXNET 205 站：草地 LE RMSE 58.9 → 51.8 W/m²，草地 LST 3.88 → 3.80 K）；`vcmax`（隐藏）只乘 Vcmax（原做法，逐位复现）。CPU、GPU、同化（Ad）与 StreamJAX STREAM 路径同式 |
| `photosynthesisModel` | `collatz` | `collatz`（推荐）；`cb6f`（备选，2026-12-27）：Johnson & Berry (2021) 细胞色素 b6f 模型，只替换 C3 叶片的光限制速率，Rubisco 限制、第三限制、平滑、呼吸、Ball–Berry、水分胁迫和全部 C4 不变；只实现稳态光合，不输出荧光。CPU 与 GPU 同一核函数。STREAM 没有 `md12` 实现：写 `md12` 时按 collatz 计算并警告 |
| `cb6fVqmaxRatio` | `3.5` | 只用于 `cb6f`（隐藏）：Vqmax25 / Vcmax25，有效 0.1–50，超出时警告并取 3.5。3.5 为原文示例参数 350/100，没有全球观测图可用 |
| `stomatalG0` | `0.01` | 气孔导度下限 mol m⁻² s⁻¹ |
| `minWindSpeed` / `maxAerodynamicResistance` | `0.05` / `400` | 风与分段气动阻抗限制 |
| `referenceHeight` | 地类表（内置 `15`） | 气象参考高度 m（冠层更高时抬到冠层顶以上 0.1 m）。2026-12-08 起不写时取地类表 `atmosphere.referenceHeight`，写了才覆盖 |
| `soilEmissivity` / `leafEmissivity` | 地类值 / 地类值（内置 0.975） | 宽带发射率。2026-12-08 参数统一：叶片发射率只有一个值 = 地类 `1 − reflTir − transTir`（内置 0.975），能量平衡与热红外成像/反演/同化共用（此前 EB 用 0.985）；写了 `leafEmissivity` 时替换所有植被地类的叶片发射率，两边仍共用；`soilEmissivity` 是干端值，给出时同时替换 `classes.json` 中所有土壤地类的 `ground.emissivity`，能量平衡与成像/反演共用；省略时两者都用地类值（表内土壤均为 0.955） |
| `soilEmissivityWet` | 干端 +0.03（≤0.995） | 饱和土壤发射率；土壤发射率按像元含水量在干端值与该值之间插值（见 `shared/imaging/physics/soil_emissivity.h`） |
| `soilConductivity` / `soilVolumetricCapacity` | 地类表（内置 `1.55` / 热惯量 1418.4 换算的 ≈`1.298e6`） | 土壤热参数（仅土壤地类，仅 `soilThermalMethod: "constant"` 时使用）。2026-12-08 起不写时取地类表 `soil.conductivity` / `volumetricCapacity`（或 `thermalInertia` 换算），写了才覆盖 |
| `soilHeatFraction` | `0.35` | 仅 `direct` 方法使用（2026-11-28 由 0.25 统一为 0.35） |
| `spectralBinNm` | `50` | EB 短波分组宽度（nm）；默认 50 nm（约 41 个波段），可设 `1` 做 1 nm 全谱，或设 10 折中 |
| `maxIterations` | `50` | 温度与 1/L 联合迭代上限 |
| `maxStabilityIterations` | — | 已不使用（温度与 1/L 共用 `maxIterations`）。2026-12-06 起任何取值（含非整数、字符串）都忽略并写 warning，不再报错（此前写成 `1.5`、`"x"` 会让整次运行报错）；服务端不再转发 |
| `iceMelt` | `true` | `true`（推荐）：冰雪地类（`classes.json` 中 `ground.surface` 为 `snow`/`ice`/`glacier`，内置类 15）的光照和阴影地面温度上限 273.15 K，叶温不受此限，多余能量记为融化热汇；`false`（隐藏）为无上限的旧行为（2026-11-24，见下“冰雪融化”） |
| `heatRoughnessMethod` / `heatRoughnessKb` | `formula` | kB⁻¹ = ln(z0/z0h)。`formula`（推荐）按地面类型的公式：自然土壤 / 冰雪 Yang et al. 2008，不透水面（含城市路面）Kanda et al. 2007，水面 Brutsaert 光滑面（可为负）。`constant`（备选）用常数，取值顺序：`heatRoughnessKb`（>0）→ 用户 `classTable` 的 `ground.heatRoughnessKb` → 内置 `classes.json` 的 `heatRoughnessKbConstant`（2026-12-09 恢复的地类常数表，按 IGBP 0–17 为 2.0 1.5 1.5 1.5 1.5 1.5 2.0 3.0 3.0 3.0 2.0 2.0 2.0 5.0 2.5 2.0 5.0 2.0；表外地类 2.302585 = ln 10，即 z0h = 0.1 z0m）。超过 25 时夹到 25 并警告（原上限 20、超出报错）。没写方法键但写了 `heatRoughnessKb > 0`（旧写法）按 `constant`；没写方法键时用户 `classTable` 旧写法 `ground.heatRoughnessKb > 0` 仍作该地类的常数覆盖，显式 `formula` 时不用它（警告）。只作用于 LAI<0.5 的裸土路径与城市路面 |
| `canopyResistanceNetwork` | `ground` | `ground`（推荐）采用地面面积制网络，叶和地面共享冠层空气感热节点，水汽使用完整路径（见下文“PixelEB 地面传热与季节积雪”）。`scope`（隐藏）使用 SCOPE 的 (LAI+1) 放大：叶 [(LAI+1)·above + 70√(w/u)]/LAI，土 (LAI+1)·(above + 地面支路阻抗)，其中 above = rai + rar + rac |
| `urbanRoughnessMethod` | `macdonald` | 城市 d、z0：`macdonald`（推荐）Macdonald et al. 1998；`ruleOfThumb`（备选）Grimmond & Oke 1999 经验比例 d = 0.7h、z0 = 0.1h（z0 限 [0.01, 5] m，λp、λf 不参与） |
| `longwaveFallback` | `prata` | 强迫缺向下长波时的晴空估算：`prata`（推荐）Prata 1996；`brutsaert`（备选）Brutsaert 1975，ε = 1.24·(e/T)^(1/7)，e 为 hPa（下限 0.01 hPa）；`swinbank`（隐藏）Swinbank 1963；`none`（隐藏）缺长波时报错。prata / brutsaert 没有湿度时退到 swinbank 并警告。用了估算都写警告（不含云，阴天偏低）。旧键：forcing 元数据 `variables.longwaveDown.fallback`（`none` / `brutsaert`），本键优先 |
| `skyAngularModel` | `isotropic` | 方向成像反射天空项的天空辐亮度角分布（EB 与 RT 都读）：`isotropic`（推荐）L↓/π；`angular`（备选）Unsworth & Monteith 1975 ε(θ) = a + b·ln secθ（a = 0.70、b = 0.090，secθ 截断 10），归一化使半球积分 ∫L(θ)cosθ dΩ = L↓。只改反射天空项（镜面方向取值，正向成像、反演、同化同一算子），EB 用的 L↓ 不变 |

**与 FacetEB / VoxelEB 的已知差异（2026-12-09）**：STREAM 水体温度只取强迫（ERA5 `skt`），没有水体能量平衡（三维引擎相反，只有水体能量平衡）；叶片水分胁迫 `leafWaterStress` 只有 STREAM 有；STREAM 没有 MD12 光合模型（`md12` 回退 collatz）；Hapke 土壤发射率 STREAM 按半球归一（反求 w 使半球发射率等于基础发射率，不混合），三维引擎按天底归一、再以强度 0.5 与朗伯值混合，两者不等价。

**地表交换公式**：STREAM/PixelEB 复用 `shared/physics/unified_exchange.h` 中的基础函数；冠层空气感热节点和季节积雪参数由 PixelEB 单独实现。
- 稳定度：Paulson / Dyer ψ，ζ 限制在 [−5, 1]。粗糙子层的积分上界、冠层内传热网络和无叶极限见下文；Deardorff w*（zi = 1000 m）与有效风速不变。
- 裸土 kB⁻¹：见上表 `heatRoughnessMethod`（缺省按地面类型的公式；2026-12-09 起地类常数表作为 `constant` 恢复）。
- 叶片气孔：Ball–Berry 改用叶面湿度 e_s = (gb·ea + gs·ei)/(gb + gs) 与叶面 CO₂ Cs = Ca − 1.37A/gb 的自洽求解（对 Ci 二分，最多 40 次、1e-6 ppm，与 FacetEB / VoxelEB 同一数值控制），gb 取叶片到参考空气的水汽导度（LAI × 地面面积制叶片阻抗）；同化（Ad）按隐函数定理传导数。原 RH = ea/es(Tl)、Cs = Ca 的闭式解低估 gs。气孔阻抗限幅 [1, 625000] s m⁻¹。
- 凝露：ea ≥ es(T) 时潜热为负且绕过气孔 / 土壤表面阻抗，只用空气动力阻抗（牛顿步同此）。
- 土壤：Sellers rss、Johansen 热物性调用库（水的体积热容 4.18e6 → 4.186e6）；`depth` 土柱 3 m（见上表）。
- 长波：强迫缺长波时的晴空估算缺省 Prata 1996（无湿度时 Swinbank）；2026-12-09 起 Brutsaert 1975 按字面恢复为备选（`longwaveFallback`，见上表）。RT 反射天空的 Swinbank 估计与 T_sky = (L↓/σ)^¼ 经库函数，公式不变。
- 湿土反射率：SCOPE soilwat 逐波长内核位于 `shared/optics/bsm_soil.h`（`leafoptics::soilwatReflectance`），FacetEB / VoxelEB 共用；只接收体积分数（典型 0.25 m³/m³），短波响应限至 0.05–0.55。
- 太阳位置：只保留一份 NREL SPA（`shared/imaging/physics/spa.cpp`，删除 `thirdparty/histream/src/spa.*`）；ΔT 用 Espenak–Meeus 多项式（`spaDeltaT`，一处定义；原固定 69 s）；做大气折射（原不做），p、T 取气象（EB 各时次与过境成像），RT 无气象时 1013.25 hPa、15 °C；海拔取 DEM。天顶角变化约 −0.005°（高太阳）到 −0.26°（天顶角 87°）。
- 城市：见“城市 / 能量平衡”（Macdonald、DOE-2、路面对数律 + Kanda、Robin 室内边界）。
- 求解控制（不改物理）：公式统一后低风时次（u* ~ 0.03–0.05 m s⁻¹、H ≈ 0）的普通迭代常在稳定 / 中性两支间振荡。1/L 的收敛容差加一项 |κg/(ρcpTa)|·ΔH/u*³（ΔH 为阵风显热容差，与联合后备 LM 的稳定度残差同一尺度；u* 大时可忽略）；1/L 括号法回退对所有时次启用（原只对过境节点），预算 4 × → 8 × `maxIterations`。006 示例区（91×91）02:00 起转节点未收敛比例：改前 18 %，公式统一初版 42 %，现 1.2 %；过境节点平均迭代 10.3 → 12.9。2026-12-09 起 H 空间判据再加**符号保护**（与 FacetEB / VoxelEB 一致）：用 H 判据判收敛时还要求 sign(1/L)·H ≤ ΔH/4 或 |ζ| ≤ 0.1，防止 u* 很小时停在与 H 符号矛盾的稳定支；迭代判据与最终验收（2 倍容差）都用它。006 示例 8043 个像元中 4–7 个像元因此变化（|ΔTss| ≤ 0.05 K）。城市求解只有 ζ 判据，不受影响。
- Hapke 热红外粗糙度 K = 1.0（STREAM 原值即规范值，不变；规范 §22 要求 FacetEB / VoxelEB 同为 1.0）。逐项旧式 → 新式与影响量级见 `docs/param-audit/formula-st-report.md`。


起转节点数 `temperature.spinupHours`（与 `era5` 同级，**缺省 7**，范围 0–240，单位是逐小时气象强迫的**时次个数**，不是固定时刻或固定时长；2026-11-21 FIX B10 引入，2026-11-24 缺省由 24 h 改为 7 个时次）：能量平衡从过境前第 N 个整点时次开始逐时推进。取整规则（向前取整到整点，沿用 B10 的整点实现）：先取严格早于“过境前 5 min”的最后一个整点（过境 02:55 → 02:00；过境 03:00 → 02:00；过境 03:06 → 03:00），再往前数 N 个整点（含它自己），该整点就是起点；时次序列为起点…该整点，加上过境时刻本身，共 N+1 个时次。例：过境 02:55，N=7 → 起点前一日 20:00，共 8 个时次；起点永远相对过境往前数，不是固定的 00 UTC 或固定的 24 h。N=0 只求解过境时刻 1 个时次；非整数向上取整。数据包不覆盖起点时从数据包连续覆盖的最早时次开始并警告（ERA5-Land 起点前还需一小时），同时在 `scene_summary.json` 的 `temperature.notes` 写“起转不足”提示；过境时刻之前没有任何整点时次时（N>0）报错。`scene_summary.json` 记录 `spinupNodesRequested`/`spinupNodesUsed`（不含过境时刻的整点时次数）、`ebNodeCount`（含过境时刻）、`marchStart`、`spinupHoursUsed`（过境减起点，小时）。缺省 7 的理由：2 m 气温已对结果约束很强，不需要起转太久；7 与 TIRTEB 表面热历史保留的 7 h 对应（过境时历史恰好填满）；相对过境计数，与经度无关。兼容性：旧工程未写该字段时，缺省由 24 h 改为 7 个时次，结果会变化（见 docs/release-next-draft.md）；显式写了值的工程仍按其值，但含义由“小时”变为“时次个数”，过境不在整点时相差最多 1 个时次（例：过境 02:55、值 24，旧版 25 个整点时次，现为 24 个）；旧版的小数值现在向上取整。初值（2026-11-24 起）：土壤（光照/阴影）、叶片、土壤热历史（半无限方法的 `history`）与 `depth` 土柱各层的初温**全部取起转起点时刻的 2 m 气温 `t2m`**（土柱各层同温）；起点 `t2m` 无效时退回起点后第一个有效 `t2m`，再退回首个模拟日（起点起至多 24 h）的平均气温，并在日志警告。不再用 ERA5 `skt`/`stl1`/`stl2` 初始化土壤：土壤温度并不确切已知，初值统一用空气温度。起转只有几个节点，起点气温比“当天平均气温”更接近起点的实际状态。旧做法（2026-11-24 之前）：土壤取起点 `skt`、`depth` 土柱按 `stl1`/`stl2`、叶片取起点起至多 24 h 的平均气温。兼容性：旧工程重算结果会变化（见 docs/release-next-draft.md）；`inverseObukhov`、`sceneSensible` 等其他初值不变；水体像元仍取过境时刻的 ERA5 `skt`（数据包没有 `skt` 时水体改取过境时刻 2 m 气温并警告，`notes` 记“水体降级”）。

**节点 0 的 dt 与等温起点（2026-11-24 补充说明）**：起转起点（节点 0）的时间步长固定为 3600 s，且假定地表和土壤热历史从“起点前 1 h 起一直等温于起点 2 m 气温”开始（历史数组 = [起点 t2m]）；只有过境时刻节点（N=0）时同样取 dt = 3600 s。所以 N 很小时，土壤热通量 G 的量级由这一假设决定，而不是由真实的前期温度历史决定；需要更真实的 G 时请增大 `spinupHours`。

**温度限值与未收敛（2026-11-24）**：四组分温度被限制在 175–380 K（原下限 240 K 会把极地/高寒冬夜像元钳在 240 K 且不收敛；成像侧仍以 100 K 过滤）。LAI 有效范围为 0–20：nodata、负值与大于 20 的值（常见于未声明 nodata 的整型填充码，如 MODIS LAI 249–254 × 0.1 = 24.9–25.4）按无效输入处理（植被像元，日志警告并计入 `scene_summary.json` 的 `counts.laiOutOfRangePixels` / `laiNoDataPixels`），LAI = 0 的裸地仍有效；水体与填充类不受 LAI 影响，水体像元的 LAI 为 nodata 时照样取 `skt`。过境时刻仍有未收敛像元时，日志与 `temperature.warning` 给出警告，`temperature.nonConvergedPixels`、`temperatureLimitedPixels`（有组分温度停在限值上的像元数）给出统计；逐像元见 `eb_fluxes.tif` 的 `converged` 波段。**1/L 括号法回退（2026-11-24；2026-12-08 起对所有时次启用、预算 8 × `maxIterations`，见上“求解控制”）**：节点在 `maxIterations` 次迭代后仍未闭合时（强不稳定的农田/阔叶林：温度、阵风与 1/L 的极限环），继续括号模式——先在冻结的 1/L 下用欠松弛（0.25）的温度/阵风更新使能量残差与阵风闭合，再对 1/L 用扩展 + 二分法求 target(1/L) − 1/L 的根；若结果不比原迭代终点更好则保留原终点。在 `maxIterations` 内闭合的节点与像元不进入回退；这些像元的 `eb_fluxes.tif` `iterations` 波段可超过 `maxIterations`。

### PixelEB 地面传热与季节积雪

`ground` 网络在冠层空气处汇合叶片与地面的感热通量。共享段为 `smoothstep(LAI / 0.5) × (rai + rar + rac)`，按各支路热导和组分面积求冠层空气温度。水汽仍用完整路径计算。粗糙子层只积到参考高度和 2.5 倍冠高中的较低者，整条廓线共用限制后的逆 Obukhov 长度。LAI 趋零时采用对数极限，无叶时只走裸地整体阻抗。`scope` 不启用共享空气节点。此改动会改变已有工程的模拟值；不改变已训练的神经代理权重。

| 条件 | 内置设置与覆盖 |
|---|---|
| 无雪 | IGBP 6、7、10 的 `ground.soilBoundaryResistance` 为 150 s/m，其他地类继承 `aerodynamics.soilBoundaryResistance`（10 s/m）。正值按类覆盖，0 恢复继承。暖湿地规则仍单独判定。 |
| 林下积雪（1–5） | `aerodynamics.forestSnow`：`roughness` 为 0.0024 m，`canopyAirResistance` 直接指定地面至冠层空气的整段阻抗；地表比气温高至少 1 K 时取 `unstable` 67 s/m，低至少 1 K 时取 `stable` 220 s/m，中间三次平滑过渡。 |
| 其他植被积雪（6–12、14） | `aerodynamics.lowSnow`：`roughness` 为 0.0024 m，`boundaryKb` 为 ln(10)，边界层阻抗为 `boundaryKb / (0.4 × max(u*, 0.01))`。它不是裸地热粗糙度参数 `heatRoughnessKb`。 |

`ground` 可逐类覆盖上述雪面参数。`roughness` 范围 (0, 0.1] m，`boundaryKb` 范围 [0, 25]，`canopyAirResistance` 须成对指定，两项均为 0 或均在 (0, 100000] s/m；整段阻抗和正的 `boundaryKb` 互斥。更换方案时，须在同一条目中将原方案的参数置零。错误条目沿用地类表的逐项警告和回退机制。

例如覆盖文件 `{"classes":[{"code":1,"ground":{"surface":"snow"}},{"code":10,"ground":{"surface":"snow"}}]}` 为常绿针叶林和草地换雪面，保留冠层。切换到 `snow` 时继承内置 15 类雪面光谱与热物性，切回原地面时恢复该类内置地面参数，再应用当前条目的显式设置。程序不根据气温推断雪盖；部分积雪仍由外部按雪比例混合两次独立模拟。论文方向模拟选择 `temperature.energy.soilHeatMethod = depth`、`temperature.spinupHours = 7`，不更改旧工程的土壤热方法缺省值。

**冰雪融化（缺省开启，`energy.iceMelt=false` 关闭）**：冰雪类（`ground.surface` 为 `snow`/`ice`/`glacier`）只限制光照和阴影地面温度不超过 273.15 K，冠层叶片可高于融点。组分在上限上且 Rn − H − LE − G > 0 时，多余能量不再升温，而记为融化热汇 melt（W m⁻²，场景加权方式与 H、LE 相同），组分平衡写为 Rn − H − LE − G − melt = 0 并视为闭合；上限上能量为负时温度照常下降。起转起点气温高于 273.15 K 时冰雪像元的初温（含土壤热历史）取 273.15 K。含冰雪类的场景，`eb_fluxes.tif` 追加第 19 波段 `ice melt heat flux (W m-2)`（冰雪像元外为 NaN），`scene_summary.json` 的 `temperature` 增加 `iceMelt`、`iceCappedPixels`、`iceMeltPixels`、`iceMeltMeanFluxWm2`，日志打印“冰雪融化”一行；场景里没有冰雪类（或 `iceMelt=false`）时输出与原来逐位相同、仍为 18 个波段。同化：过境时刻有组分被融化上限钳住的像元，温度已是上限、对控制量无响应，隐式导数被拒绝（QA 位 4 病态），分析保持背景。局限：饱和水汽压仍用水面 Tetens（未改冰面公式）；只限制温度，不模拟雪水当量与融化后地类变化。极稳定层结（1/L 触及 5 m⁻¹ 限值，L ≈ 0.3 m）下的冰雪像元会出现 `converged = 0`（稳定度极限，与融化无关）。

数值型配置字段（`temperature.energy` 下的 `diffuseFraction`、`minWindSpeed`、`maxAerodynamicResistance`、`maxIterations` 等，以及栅格字段的 `value`）必须是 JSON 数字，字符串/布尔/对象会报错（此前被静默当作 0）；`skyLongwave` 必须是对象（`{"value":300}`、`{"file":…}` 或 `{"mode":"none"}`）。

**2026-11-24 的小修正**：① 起转节点各自取自己的日序数（Erbs 与晴空 DNI 上限的日地距离修正 E0；此前所有节点用过境日，起转跨 00 UTC 时前一日的节点有 <0.1 % 的 E0 误差；北京 2 日包 Ts 变化 12330 个像元，多为单精度末位、>0.01 K 仅 4 个、最大 0.125 K，1 日包与 MODIS 示例逐位不变）（L4）；② Stefan–Boltzmann 常数统一为 5.670374419e-8 W m⁻² K⁻⁴（EB、辐射度、热红外成像与气象强迫的长波共用 `constants.h`，此前 EB/辐射度用 5.67e-8，相对差 6.6e-6；北京示例 Rn +0.03 W m⁻²、Ts 中位数 1.8e-4 K、最大 0.2–0.7 K 出现在未收敛像元）（T1）；③ 面元法（`terrain.mode = facet`）需要 8 邻域，栅格最外一圈像元的坡度保持 0（按平地）；处理区域内有这样的像元时日志警告并给出个数，请让 DEM 比研究区大一圈（L5；`surface.terrain.mode` 的取值为 `none`（缺省）、`single`、`facet`、`cones`；旧名 `composite` 就是 `facet`，2026-12-06 起按 `facet` 计算并写 warning，此前静默接受）；④ `energy.cpp` 中从不执行的 `hc > z` 分支清理（L3，结果不变）。

地形（``surface.terrain`` 为 single / facet）时，水平气象强迫短波先按 `diffuseSplit`（erbs 或固定比例）与晴空 DNI 上限（按真实太阳天顶角）分为直射/漫射，再把直射乘局地入射余弦 cos i / cos θs、漫射乘天空视角因子得到坡面短波；能量平衡以该坡面短波、固定的坡面漫射份额和局地入射角 i（冠层直射消光、光照组分比例、长波光照/阴影划分）求解。水平像元保持原算法。`eb_forcing.tif` 的下行短波为水平值。复合地形只有统计锥群（`cones`），它不走这条路径，按 13 个面元群分别求解（见“统计锥复合地形”一节；2026-12-06 起原来的山包 `hill`、山脊 `ridge` 复合坡已去掉，旧配置换算成锥群，规则见同一节）。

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

**限制**：网格数据须为整点记录（步长为整数小时），亚小时网格数据请先重采样；GRIB 请先转 NetCDF；`precipitation`、直射/散射短波只解析校验、EB 不使用；无向下长波时按 `temperature.energy.longwaveFallback` 晴空估算（缺省 `prata`，可选 `brutsaert`、`swinbank`；`none` 时报错；元数据旧键 `longwaveDown.fallback` 只作别名，2026-12-09 起旧值 `brutsaert` 按字面用 Brutsaert 1975，元数据没有 `longwaveDown` 块也不再报错；不含云，阴天偏低，强制警告）；无向下短波无法运行。
## 同化（直接模拟 / 同化）

配置块 `assimilation`（`stream-image-config` v2，可选）。只需给出观测是什么和数据文件，其余（观测/背景误差、迭代、控制变量）是 `shared/imaging/assimilation.cpp` 的内置默认值：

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

默认值：σ_o 亮温 0.5 K、LST 1.0 K、组分 2.0 K、反射率 0.02；σ_b 组分温度 5 K（相关 0.25，2026-12-08 与反演统一，原 0.5）、土壤水分 0.10（上下界 0.05–0.55，与 STREAM 输入截断相同，原 0.02–0.60）、Vcmax 30%、LAI 30%；RT 20 次、EB 10 次迭代。每个 Gauss–Newton 步都要在候选点求值、确认 MAP 代价下降后才接受，否则依次回溯到 1/2、1/4（2026-11-21 FIX S-5）。EB 背景的雅可比只是过境节点的隐式导数，不含热历史，GN 方向不一定是下降方向，因此多数 EB 像元以“线搜索停滞”（位 10，代价已下降，默认不拒收）结束。**准牛顿说明（2026-11-24）**：隐式导数在已收敛状态上冻结了 1/L（Monin–Obukhov 稳定度）与对流阵风热通量，所以 x（Vcmax、土壤水分、LAI）改变时经稳定度反馈引起的温度变化没有进入雅可比；2026-11-24（M3）起气动阻抗、位移高度、粗糙度、u*、rac、叶边界层对 LAI 的偏导已进入雅可比（此前 LAI 只通过辐射与通量面积缩放起作用，叶光照 dT/dLAI 偏 +80 %）。冻结 1/L 与阵风的影响（合成作物场景）：LAI 的叶光照 dT/dLAI 比全非线性有限差分仍偏 +40 %，Vcmax25 的叶光照梯度偏约 +55 %，土壤光照梯度符号可能相反；因此 EB 同化的增量是“方向近似”，以 MAP 代价下降（线搜索）为准。联合隐函数求导（把 1/L 与阵风并入未知量）的评估与不实现的理由见 `docs/model-remaining-issues-20261005.md`。

## 地表温度的分裂窗反演

在 STREAM 顶部选择 **反演 → 地表温度反演**。一次计算一个视角，短波段亮温定义参考网格。长波段亮温、可选云掩膜和所有栅格辅助量须与参考网格一致。两波段输入为大气顶亮温（K），柱水汽为 cm，角度为度，掩膜非零剔除。

选择 **TiRT 均匀冠层**时填写 LAI、两个波段各自的土壤和叶片发射率、太阳天顶角/方位角和观测方位角。STREAM 的 TiRT 四组分长波权重之和作为方向有效发射率。选择 **导入 TiRT 发射率**时填写两个波段分别计算好的有效发射率。分裂窗以短、长波段亮温顺序运行，对水汽分箱，对观测天顶角线性插值，超出系数域的像元记为无效。

系数可用 JSON 字段 `viewZenithNodesDeg`、`waterVapourEdgesCm` 和 `coefficients`，数组顺序为 `[角度节点][水汽箱][c0…c7]`。也可使用 SLSTR 的 66 行、15 列旧版 TXT 表，使用第 3 至 10 列。选择与传感器、波段顺序和昼夜条件匹配的表。

输出 `lst.tif`（K）、`lst_qa.tif`（质量位、短波段有效发射率、长波段有效发射率）及运行摘要。质量位 1 表示输入无效或超出系数域，2 表示云/掩膜，4 表示温度超出 200–380 K（2026-12-08 与 LST/LSCT/同化的产品有效域统一，原 220–365 K）。TiRT 有效发射率的热点参数 `tirt.hotspot` 缺省 0.2（原 0.1，与地类表回退值统一）。

## 叶面积指数反演

选择 **反演 → 叶面积指数反演** 打开配置窗口。选择已做大气校正的多波段地表方向反射率和同网格 IGBP 地类，填写过境时刻与观测角度。反射率的波段数和顺序须与光学波段表一致。可提供同网格的土壤水分、高程和云掩膜。

PixelRT 使用地类叶片光谱、BSM 土壤光谱和均匀冠层反射率算子，在 0–10 m²/m² 范围内拟合 LAI。每个反演像元至少使用两个 0–1 反射率波段。输出 `lai.tif`（m²/m²）及 `lai_qa.tif`（质量位、反射率拟合 RMS、使用波段数）。

## 叶绿素反演

选择 **反演 → 叶绿素反演**。提供已做大气校正的多波段地表反射率、地类、LAI 和观测几何。至少使用两个光学波段，其中至少一个波段的中心位于 500–750 nm。以 PROSPECT 的叶片光谱和均匀冠层方向反射率共同约束 Cab，搜索范围为 0–100 μg/cm²。输出叶片 Cab 的 `cab.tif` 和质量与拟合残差 `cab_qa.tif`。

## 冠层结构：垄行与离散树冠

2026-12-06 起，平地像元的光学方向反射率、热红外成像和能量平衡可以按垄行或离散树冠计算（TiRT 的 standard 闭合，`shared/imaging/physics/structured_canopy.*`）。界面暂时没有入口，在工程文件、接口请求或地类表里给出结构参数即可。

**在运行配置里给出**（覆盖地类表）：

```json
"surface": {
  "canopyStructure": [
    { "type": "row", "classes": [12, 14], "width": 0.5, "blank": 0.5, "height": 1.0, "azimuth": 30 },
    { "type": "crown", "classes": [1, 4], "density": 0.02, "radius": 3.0, "halfHeight": 3.0, "baseHeight": 3.0 }
  ]
}
```

| 类型 | 参数 | 含义 |
| --- | --- | --- |
| `row` | `width` | 行宽，m |
| | `blank`（或 `spacing`） | 行间空白，m；给 `spacing`（行距）时行间 = 行距 − 行宽 |
| | `height` | 行高，m |
| | `azimuth` | 垄行走向，度，自北顺时针，缺省 0 |
| `crown` | `density` | 株密度，株 m⁻² |
| | `radius` | 树冠水平半径，m |
| | `halfHeight`（或 `crownHeight`） | 树冠垂直半轴，m；给 `crownHeight`（冠高）时取一半 |
| | `baseHeight` | 冠底高，m，缺省取垂直半轴 |

`classes` 是适用的地类码；省略时垄行作用于 IGBP 12、14，树冠作用于 IGBP 1–5。`surface.rows`（或 `cropRows`）、`surface.crown` 是单个条目的简写。

**在地类表里给出**：`classes.json` 的地类条目里写 `"structure": {"type": …}`、`"rows": {…}` 或 `"crown": {…}`，参数同上；旧的 `canopy.treeStand`（株 m⁻²）、`canopy.canopyHeight`（冠高）、`canopy.crownShape`（冠高 / 冠径）三元组也能用。

**当前范围**（未覆盖的情形都会降级并标注，不中止运行）：

- 地形（2026-12-06，T3）：单一坡、DEM 面元（`facet`）上的垄行、树冠都按结构计算，按 TiRT 单一坡的做法（`run._slope_result`、`optical.reflectance` 的 slope 分支、`terrain_energy`）把观测、太阳方向和垄行走向旋转到坡面局地坐标（`physicsF.slope1`），再用平面闭合（统计锥复合地形上的垄行、树冠见下一节）：
  - 热红外：每个像元一个坡面，在局地坐标中计算；太阳在坡面之下时光照组分并入阴影组分。
  - 光学：坡面反射率以水平面总辐照为参照，直射 (1 − f)·max(cos i, 0)/cos θs × 局地 BRF + 天空 f·(1 + cos β)/2 × 局地 HDRF。面元背向传感器时光学为空值。（均质冠层在地形上的光学仍是原来的水平几何，不受影响。）
  - 能量平衡：坡面上的短波吸收与长波交换用局地入射角（与均质冠层相同的受光面短波）、局地太阳方位与局地垄行走向。
  - 叶面积指数按坡面面积理解（与 TiRT 单一坡相同；统计锥地形按 TiRT 把锥面 LAI 乘 cos β）。
- 能量平衡（2026-12-06，T2）：垄行、树冠像元的短波吸收与长波交换按 TiRT 的 row3（覆盖土壤 + 开阔土壤 + 冠层）/ crown2（土壤 + 冠层）节点表计算（`tirteb_radiation`：光束首先到达各节点的份额、光照土壤份额与光照叶面积、逐光谱组的全阶短波吸收、全阶长波交换），实现在 `structured_canopy.*`（节点与吸收核）与 `pixeleb/structured_shortwave.*`（短波分组）。气动阻抗、气孔、土壤热通量与均质冠层相同。`eb_fluxes.tif` 等产品不变；`scene_summary.json` 的 `canopyStructure.energyBalancePixels` 给出按结构求解的像元数。
- 反演与同化的观测算子仍是均质冠层；同化时对分析后控制量的能量平衡重解也按均质冠层（不可自动微分）。
- 参数不可用的条目按均质冠层处理。
- 以上各种情况都写进 `scene_summary.json` 的 `warnings`；`canopyStructure` 块列出实际使用的地类与参数（`classes`）、按均质处理的地类及原因（`homogeneousFallback`）和像元数（`structuredPixels`）。

**与 TiRT 的对照**：`tests/stream/data/tirt_parity_t1.txt` 是用 TiRT 的 Python 代码生成的 1360 个算例（均质、垄行、树冠；四组分比例、有效发射率权重、方向反射率、多次散射项）。检查程序 `stream_tirt_parity_check` 逐项比对，容差 1e-9；`tools/tirt-parity/build-check.ps1` 不经过 CMake 直接编译运行，`tools/tirt-parity/generate_t1.py` 重新生成参考值。只比无量纲量：引擎的 Planck 常数与 TiRT 不同，亮温不逐位相同。T2 的参考值 `tirt_parity_t2.txt`（`generate_t2.py`，135 个算例：5 种垄行、4 种树冠 × LAI 0.3/1.5/4 × 5 个太阳位置，含不受光）比对能量平衡的辐射收支：场景权重、各组分短波吸收与 PAR、短波反照率按 1e-9 的相对差（|差|/max(1,|参考值|)），长波吸收传入 TiRT 的 σ = 5.67e-8 后同样按 1e-9；实测最大相对差 9e-15。组分温度不与 TiRT 逐项比：引擎的能量平衡（σ、日地距离、DNI 上限、土壤热通量等）本来就有文档化的有意差异（见 `stream-porting.md`），T2 移植的只是辐射收支，这一部分已逐项闭合。T3 的参考值 `tirt_parity_t3.txt`（`generate_t3.py`，390 个算例：3 种垄行、2 种树冠 × 5 个坡面 × LAI 0.5/2.5 × 8 组几何，含太阳在坡面之下；背向传感器的 10 组按 TiRT 跳过）比对坡面的四组分有效发射率权重（TiRT `run._surface_result(surface="slope")` 端到端：全部组分 250 K 为基准、逐个升到 330 K，由辐亮度增量反求权重）和坡面方向反射率（`optical.reflectance`），容差 1e-9，实测最大差 4e-16。

## 统计锥复合地形（`cones`）

2026-12-06 起（TiRT 移植 T3b），`surface.terrain.mode = "cones"` 是 TiRT 的统计锥复合地形（`terrain_type = 2`）：像元内是 Poisson 分布的圆锥（锥高、锥底半径、密度，可多类锥）加平地背景，锥面与平地上可以是均质、垄行或树冠冠层（冠层结构按地类，见上一节）。`cones` 的参数是常数（全局或按地类），光学、热红外和能量平衡都包含锥面之间、锥面与平地之间的交换。它是引擎里唯一的复合地形模型：2026-12-06 按“每项能力只放一个参考实现”的原则，引擎原来自己的山包（`hill`）、山脊（`ridge`）子面元模型已去掉，旧配置按本节末尾的规则换算成锥群。

```json
"surface": {
  "terrain": { "mode": "cones", "height": 20, "radius": 10, "density": 0.001,
               "classes": [ { "classes": [12, 14], "shapes": [ { "height": 8, "radius": 6, "density": 0.002 },
                                                              { "height": 20, "radius": 10, "density": 0.0005 } ] },
                            { "classes": [13], "enabled": false } ] }
}
```

| 键 | 含义 |
| --- | --- |
| `height`、`radius`、`density` | 锥高 m、锥底半径 m、密度（个 m⁻²）；作用于全部非水体、非城市地类。锥底覆盖 Σ density·π·radius² 须小于 1 |
| `shapes` | 多类锥：`[{height, radius, density}, …]`，代替上面三个键 |
| `classes` | 按地类覆盖：每项 `{"classes": [地类码…], height / radius / density 或 shapes, "enabled"}`；`enabled: false` 表示这些地类按平地 |

- 成像：热红外四组分有效发射率按 `terrain_forest`（直接项 + 冠层散射 + 地形一次交换，能量预算截断），光学方向反射率按 `optical_terrain_standard`（以水平面总辐照为参照：一次散射 + 各部分的冠层节点辐射度 + 地形一次交换），用全部锥类；锥面上的 LAI 与树冠密度乘 cos β（按面元面积折算，与 TiRT 相同）；standard 闭合。实现在 `shared/imaging/physics/terrain_cones.*`。
- 能量平衡：按 TiRT `terrain_energy` 的复合分支，13 个面元群（平地 + 12 个锥面方位），每个面元群用局地太阳方向、局地垄行走向和平面闭合（hom3 / row3 / crown2）求短波吸收与长波，再加面元群之间的互易漫射交换；场景通量的土壤项按土壤表面积 / 水平面积加权。TiRT 的能量平衡只支持一类锥，给了多类锥时用每个地类的第一类锥（警告）。实现在 `pixeleb/cone_energy.*`；长波每个时次建一次线性算子（`ConeLongwaveLinear`）。
- 降级（健壮优先，都写进 `warnings`，不中止）：参数缺失 / 非正 / 锥底覆盖 ≥ 1 的地类按平地；水体按平地；城市地类按平地（TiRT 城市模型只有平地）；密度全为 0 的地类即平地；反演与同化的观测算子按平地（警告）。GPU 成像与能量平衡支持统计锥（2026-12-12；平地锥群像元的成像留 CPU）。
- `scene_summary.json` 的 `terrainCones` 块：`pixels`（按锥地形成像的像元）、`energyBalancePixels`、`classes`（地类、来源、锥底覆盖、锥形）、`flatClasses`（按平地的地类及原因）、`problems`（配置里不可用的条目）；由旧 `hill` / `ridge` 换算来的运行另有 `legacy`（原模式、坡度与覆盖度、来源 `constant` / `raster-mean`、是否截断、有效像元数）。
- 服务端（`server/stream/config.mjs`）原样转发上述键（数字字符串转成数，其他值转 null 由引擎判断）；界面暂无入口。
- 对照：`tests/stream/data/tirt_parity_t3b.txt`（`tools/tirt-parity/generate_t3b.py`，221 个算例：均质 / 垄行 / 树冠 × 单类、两类锥的有效发射率权重与方向反射率；能量平衡几何——面积、直射分配、天空视角、13×13 交换因子；能量平衡的场景权重、各组分短波吸收与反照率、长波吸收及其线性形式），容差 1e-9，实测最大差 1.6e-13（长波，相对差）。
- 北京算例（592×598，锥高 20 m、半径 10 m、密度 0.001，锥底覆盖 0.31）：180,408 个像元全部按锥地形成像和求解，没有无效像元、过境时刻全部收敛；RT 耗时 1.6 s（均质）/ 2.3 s（垄行 + 树冠）/ 4.5 s（两类锥），平地 0.5–0.6 s；EB 6.9 s（均质）/ 8.1 s（垄行 + 树冠），平地 1.4–1.6 s。相对平地：RT（给定组分温度）亮温 +0.2–0.4 K、近红外反射率 −0.03～−0.04；EB 下 Rn +26～+30 W m⁻²、H −10、LE +22～+24、G +14～+16 W m⁻²，亮温 −0.5～−0.6 K。试算在 `D:\cases\streamstudio\tirt-port-t3b`。

### 旧配置 `hill` / `ridge` 的换算（2026-12-06）

山包（`mode: "hill"`，坡度 `slope` + 覆盖度 `density`）与山脊（`mode: "ridge"`，另有走向 `aspect`、端面比例 `endFraction`）已从引擎去掉。旧工程里还写着这两种模式时**不报错**，引擎换算成一类统计锥并在 `warnings` 里写明（服务端提交时也给出同样的提示）：

| 旧模式 | 换算 |
| --- | --- |
| `hill` | 等价锥群：锥面坡度相同、锥底覆盖度相同。取名义锥底半径 R = 10 m，锥高 = R·tan(坡度)，数密度 = 覆盖度 / (π R²)。锥群模型在坡度与覆盖度固定时与 R 无关（R 取 10 m 与 50 m：RT 逐位相同，EB 只有舍入级差别，≤ 4e-6 W m⁻²） |
| `ridge` | 没有严格等价的锥群，按同坡度、同覆盖度的锥群近似（同上式）；走向与端面比例不再使用 |

- 坡度、覆盖度是常数时直接换算；是栅格时锥群只支持按地类 / 全局给参数，所以取处理区域内有效像元（坡度 0–90°、覆盖度有值）的平均值：覆盖度取算术平均（先限到 0–1），坡度按覆盖度加权平均，逐像元的差别不再保留，`warnings` 里写明所用的数和有效像元数。
- 锥群要求锥底覆盖 < 1：覆盖度超过 0.9 截到 0.9；坡度超过 80° 截到 80°（tan 在 90° 发散）；截断写进 `warnings`。
- 缺坡度或覆盖度、栅格文件读不了、坡度或覆盖度为 0：按平地并写 `warnings`，不中止。
- 换算后的运行与直接写成等价 `cones` 的运行逐位相同（`scene_summary.json` 的 `terrainCones.legacy` 记录换算）。
- 同化与反演：锥群没有可求导的观测算子，按平地处理并警告（现有规则）。原来的 `hill` / `ridge` 在同化、反演里用与成像相同的子面元算子；去掉之后，**复合地形上的同化与反演能力不再有**，需要时改用单一坡或 DEM 面元（这两种仍与成像共用算子）。
- 旧工程重算会变多少（北京 300 m 算例，592×598，原模型用精简前的引擎计算，差值为换算后 − 原模型）：

| 旧配置 | RT（给定组分温度） | EB |
| --- | --- | --- |
| `hill`，坡度 25°、覆盖度 0.4 | 亮温平均 +0.10 K（最大 0.14 K）；近红外反射率 −0.004（最大 0.006） | Rn +27、H +9、LE +14、G +4 W m⁻²；光照土壤温度 +0.11 K（最大 0.92 K）；亮温平均 +0.13 K（95 分位 0.20、最大 0.32 K） |
| `ridge`，坡度 30°、走向 45°、覆盖度 0.5、端面 0.1 | 亮温 +0.12 K（最大 0.19 K）；近红外 −0.007（最大 0.011） | Rn +73、H +26、LE +36、G +11 W m⁻²；光照土壤温度 +0.49 K（最大 1.7 K）；亮温 +0.34 K（95 分位 0.57、最大 1.06 K） |
| `hill`，坡度栅格 10–35°、覆盖度栅格 0.1–0.6（平均 22.5°、0.34） | 亮温 +0.07 K（最大 0.20 K）；近红外 −0.002 | Rn +19（最大 42）W m⁻²；亮温 +0.10 K（95 分位 0.24、最大 0.70 K） |

  差别主要来自模型本身：原山包 / 山脊模型按坡面面积平均入射角给一个受光面的短波（Rn 比平地低 23–66 W m⁻²），四个组分温度共用、没有面元间交换；锥群按 13 个面元群分别求解并计入锥间遮挡与交换，场景通量按土壤表面积 / 水平面积加权（Rn 比平地高 4–7 W m⁻²）。耗时：RT 0.6 → 1.9 s，EB 1.7 → 6.9 s。试算在 `D:\cases\streamstudio\single-reference-slim\engine`（`L-*`、`X-*`）。

## 冠层闭合级别与能量平衡联合求解后备

2026-12-06 按“业务产品每项能力只放一个参考实现”的原则精简（多版本对比在 TiRT / LS4T 里做）：

- **闭合级别只有 standard**（TiRT `canopy_closure` 的 standard 级别：补偿双尺度热点的四组分比例 + hom3 / row3 / crown2 节点辐射度）。同日早些时候移植的 upgrade 级别（T6：`physics/canopy_upgrade.cpp`、`surface.canopyClosure`、结构条目与地类表的 `"closure"`、对照文件 `tirt_parity_t6.txt`）已去掉；`legacy` 级别从未移植。旧配置里的 `surface.canopyClosure` 与条目的 `closure`（不论取值）**忽略并写一条 warning**，不报错，结果与不写这些键逐位相同。原来写 `upgrade` 的工程重算会回到 standard：北京算例（垄行 + 树冠）近红外反射率平均 −0.005～−0.008（最大 0.015），亮温平均 −0.02～−0.06 K（最大 0.31 K）。
- **联合求解后备没有开关**：行为固定为原来的 `auto`——与 TiRT `pipeline.run_node` 相同，只在标量迭代与 1/L 括号法都没闭合的像元时次启用：把组分温度、阵风显热与 1/L 一起作为未知量，用有界 Levenberg–Marquardt（有限差分雅可比，最多 4 × maxIterations 次评估）求解残差 [组分能量残差, H(x) − H, H(x) + ρcpTa/(κg)·u*³·(1/L)]（`energy_solver.solve_coupled`），结果更好才采用，否则保留原估计；已闭合的像元时次不受影响。原来的 `temperature.energy.jointSolver`（`true` / `false`）已去掉，旧配置里的该键（不论取值）**忽略并写一条 warning**，不报错。`scene_summary.json` 的 `temperature` 块仍记 `jointSolver`（恒为 `"auto"`）、`jointSolverPixels`（任一时次用过后备的像元）与 `jointSolverNodes`。北京算例（均质冠层）：用过后备的像元 29,722 个；原来写 `false` 的工程重算时只有这些像元变化（光照土壤温度全景平均 |Δ| 0.017 K、最大 0.75 K，亮温最大 0.17 K，过境时刻未收敛像元 7 → 0），其余 150,686 个像元逐位相同；原来写 `true` 的工程变化同量级（亮温最大 0.17 K）。
## 城市：建筑、街道、墙面、屋顶

2026-12-06 起（TiRT 移植 T4），城市地类可以按 TiRT 的城市模型成像（standard 闭合，`shared/imaging/physics/urban.*`）：单一建筑类（长、宽、高、密度、朝向）的屋顶、墙面、街道，街道上可有植被（均质、垄行或树冠，与平地冠层同一套闭合，LAI 取 LAI 栅格）。缺省不启用，不给城市参数时结果与以前逐位相同。

**在运行配置里给出**（覆盖地类表；`classes` 省略时作用于 IGBP 13）：

```json
"surface": {
  "urban": { "classes": [13], "length": 20, "width": 12, "height": 24, "density": 0.0012, "azimuth": 30,
             "roofReflectance": 0.18, "wallReflectance": 0.28, "streetReflectance": [0.10, 0.11, 0.12, 0.13, 0.15, 0.18, 0.17],
             "roofEmissivity": 0.94, "wallEmissivity": 0.91, "streetEmissivity": 0.95 }
}
```

| 参数 | 含义 | 缺省 |
| --- | --- | --- |
| `length`、`width`、`height` | 建筑长、宽、高，m；也可写成栅格 `{"file": …, "band": n}`（逐像元） | 10、10、20 |
| `density` | 建筑密度，栋 m⁻²；屋顶覆盖 density × length × width 须小于 1；可为栅格 | 0.0015 |
| `azimuth` | 长边法向方位，度，自北顺时针；可为栅格 | 0 |
| `roofReflectance`、`wallReflectance`、`streetReflectance` | 可见–短波红外反射率，一个数或与光学波段一一对应的数组 | 0.20、0.25、地类 `ground.reflectance` |
| `roofEmissivity`、`wallEmissivity`、`streetEmissivity` | 热红外发射率 | 0.95、0.92、地类 `ground.emissivity` |
| `roofConductivity`、`wallConductivity`、`roofCapacity`、`wallCapacity`、`roofThickness`、`wallThickness`、`indoorTemperature` | 能量平衡的围护结构热学参数（W m⁻¹ K⁻¹、J m⁻³ K⁻¹、m、K） | 1.5、1.5、1e6、1e6、0.5、0.5、297.15 |
| `indoorHeatTransferCoefficient` | 室内 Robin 边界的综合换热系数 h_in（W m⁻² K⁻¹，隐藏参数；非正 / 非有限 / >1000 时回退缺省）。旧键 `indoorConvection` 是别名，两者都写时以新键为准 | 7.69 |
| `enabled` | `false` 关掉该项 | true |

地类表里在地类条目下写 `"urban": {…}`，参数同上（不支持栅格）。

**组分温度**（用户 2026-12-06 定）：`components.tif` 保持 4 组分，城市的 8 组分另写 `urban_components.tif`，波段顺序为屋顶光照、屋顶阴影、墙面光照、墙面阴影、街道光照、街道阴影、叶片光照、叶片阴影（城市以外的像元为空值）。映射规则：
- 4 组分 → 8 组分（RT 模式没有给 `temperature.urban`，或能量平衡只有 4 组分时）：屋顶、墙面 ← 叶片光照 / 阴影（叶片温度无效时用土壤），街道 ← 土壤光照 / 阴影，叶片 ← 叶片（TiRT `tirteb_tirt.tirt_config` 的取法）。
- 8 组分 → 4 组分（`components.tif`，城市能量平衡）：土壤 ← 街道，叶片 ← 叶片；没有叶时叶片位放屋顶与墙面的平均（TiRT `rebalance_urban`）。
- RT 模式可以在 `temperature.urban` 里给 8 波段文件 `{"file": …}`，或按 `roofSunlit`、`roofShaded`、`wallSunlit`、`wallShaded`、`streetSunlit`、`streetShaded`、`leafSunlit`、`leafShaded` 逐个给常数或栅格；没给的组分按上面映射。

**物理**：热红外为 8 组分有效发射率（`urban_veg` 的几何光学一次项 + `urban_radiosity` 的街道与四面墙全阶交换 + 街道植被的节点辐射度散射）加反射天空 (1 − Σw)·B(T_sky)，表面温度产品按 Σw 归一化；光学为 `optical_urban`（无植被）或 `optical_urban_layer`（有植被：植被作为街道边界与墙面、街道的辐射度耦合）。

**能量平衡**（2026-12-06，T5，`pixeleb/urban_energy.*`）：EB 模式下城市像元按 8 组分求解，结果写 `urban_components.tif`，`components.tif` 按上面的规则映射，`eb_fluxes.tif` 的 Rn、H、LE、G 为按组分面积加权的场景通量（屋顶、墙面、街道每单位地面的面积，TiRT `scene_fluxes.urban_weights`）。
- 短波：按太阳光谱分组，街道（或街道植被：hom3 / row3 / crown2 节点算子）+ 四面墙的全阶辐射度，屋顶只吸收（`urban_energy.shortwave_inputs`）；屋顶、墙面、街道反射率取各自数组的平均作为宽带值。
- 长波：植被 / 街道边界的发射与反射加墙面辐射度（`longwave_inputs`），屋顶只看天空。
- 阻抗（2026-12-08 公式统一，规范 §1.3、§1.6、§1.7，有意偏离 TiRT）：位移高度与粗糙度缺省按 Macdonald et al. 1998 交错阵列（λp = 建筑覆盖率，λf = 密度·高·(长 + 宽)/2），`energy.urbanRoughnessMethod = "ruleOfThumb"` 时用 Grimmond & Oke 1999 经验比例 d = 0.7h、z0 = 0.1h；屋面与墙面用 DOE-2 外表面对流换热系数（EnergyPlus 缺省，R_f = 1.52；屋面 V = 对数廓线换到屋顶高度的风、按迎风，墙面 V = Masson 街谷风与场景 w* 合成 √(U_can² + w*²)、风向未知取迎 / 背风平均；h_c 随组分温度变化）；街道路面按对数律从路面（z0 = 0.05 m）到 h/2，kB⁻¹ 用 Kanda 2007（TEB 做法）；街道植被叶片 = 街谷湍流段 + 70/LAI·√(w/u)。原 TiRT 城市分支（屋顶 / 街谷整体阻抗 + rbs）已删除。阻抗上限仍为 `maxAerodynamicResistance`。
- 热通量：屋顶、墙面为围护结构隐式差分（3 层；2026-12-08 公式统一，规范 §1.18：室内侧由 Dirichlet 改为 Robin 边界，最后一个节点为内表面温度，h_in = `indoorHeatTransferCoefficient`，缺省 7.69 W m⁻² K⁻¹，ISO 6946 Rsi = 0.13）；街道按 `energy.soilHeatMethod`（与土壤相同的 direct / surface / depth）。城市表面没有潜热，街道植被叶片按四组分能量平衡的气孔阻抗。
- 迭代：每个组分带阻尼的牛顿步（TiRT `rebalance_urban`），与对流阵风、1/L 一起松弛迭代；未收敛时取迭代中残差最小的状态并在 `eb_fluxes` 的收敛标志里标注（健壮优先）。
- 同化与反演仍按 4 组分均质冠层。

**与 TiRT 的对照**（T5）：`tirt_parity_t5.txt`（`generate_t5.py`）比对城市能量平衡的组成部分——64 组短波吸收（8 组分直射 / 漫射、叶片 PAR、街道冠层场景权重、逸出 / 入射）与 64 组长波吸收（σ 传入 TiRT 的 5.67e-8）、72 组城市空气动力学阻抗（屋顶、峡谷、叶片、u*）、12 组围护结构热传导（表面通量与新剖面），全部按相对差 1e-9，实测最大 5.5e-14。**2026-12-08 公式统一后**：城市空气动力学阻抗与围护结构传导两组在检查程序里标为“2026-12-08 公式统一后有意偏离 TiRT”，只报告差值、不计失败（阻抗改为 Macdonald / DOE-2 / 路面对数律 + Kanda，室内边界改为 Robin；ΔT = 0 时 DOE-2 参考阻抗比 TiRT 整体阻抗大 2–10 倍，即换热系数从 TiRT 的 10–60 W m⁻² K⁻¹ 降到 3–14 W m⁻² K⁻¹；围护结构表面通量差约 0.1 %（一个时次））；短波、长波吸收等辐射部分仍按 1e-9 对照，0 失败。组分温度不做端到端逐项对照：引擎能量平衡的迭代控制、σ（CODATA）、街道热通量方法与 TiRT 有文档化的差异；σ 的相对差 6.6e-6 本身只带来 < 0.01 K 的差，但迭代与热历史的差异没有逐项验证，列为已知未做项。2026-12-06（T3b 时）补做端到端粗对照：同一站点、同一逐时气象（TiRT 气象按引擎每个时次的实际强迫写出）、同一建筑与材料参数，引擎与 TiRT `tirteb_run` 城市入口各跑约 2 天。缺省参数下屋顶、墙面差 ≤ 0.2 K，街道低 0.5–0.9 K、G 多 20–45 W m⁻²（引擎街道取地类 13 的不透水地面热参数：导热率 1.5、热惯量 2000；TiRT 街道用土壤参数 1.55、1418），街道植被叶片光照正午高约 2.8 K（地类 13 的 Vcmax 60、高温抑制 311 K 与 TiRT 输入缺省 80、313 K 不同）；把这两组参数改成 TiRT 的值后，全部 8 组分 ≤ 0.25 K、Rn / H / LE / G ≤ 4 W m⁻²。要与 TiRT 城市结果对齐，可在地类表里把地类 13 的 `ground.conductivity` / `thermalInertia` 与光合参数改成 TiRT 的取值。脚本与结果在 `D:\cases\streamstudio\tirt-port-t3b\urban-e2e`。

**当前范围**（未覆盖的情形降级并标注，不中止）：
- 城市像元不考虑地形（TiRT 的城市模型只有平地），给了地形时按平地成像并警告。
- 反演与同化的观测算子仍是均质冠层 4 组分。
- GPU 成像：平地锥群、锥类超过 4 类时那几类像元留在 CPU（其余像元仍在 GPU，写日志）；能量平衡的 GPU 求解在运行中失败时整次改用 CPU 重算。
- 参数不可用的条目（如屋顶覆盖 ≥ 1）、逐像元建筑参数无效的像元按原模型（冠层 + 不透水地面）成像，`warnings` 与 `scene_summary.json` 的 `urban` 块（`pixels`、`invalidBuildingPixels`、各地类参数、映射说明、8 组分统计）里写明。

**与 TiRT 的对照**：`tests/stream/data/tirt_parity_t4.txt`（`tools/tirt-parity/generate_t4.py`，120 个算例：无植被、均质（LAI 1.5、0.4）、垄行、树冠 × 4 种建筑（含密度 0 的空建筑）× 6 组几何（含天底与热点））。8 组分有效发射率由 TiRT `run._surface_result(surface="urban")` 端到端反求（全部组分 250 K 为基准，逐个升到 330 K），方向反射率取 `brightness.urban_directional_reflectance`；容差 1e-9，实测最大差 3e-16。

## 温度反演（LST / LSCT）

选择 **反演 → 地表组分温度反演** 打开四组分反演窗口。添加同网格的热红外观测并填写各自的角度、波长和误差，再设置四组分背景与同地类窗口。分裂窗 LST 和已完成大气校正的冠层顶亮温各有独立观测类型。窗口调用原生 `inversion.target = "lsct"`，共用正向成像的四组分权重。双视角下四组分解依赖背景或邻域信息，应结合 `lsct_qa.tif` 的信号自由度、质量位和后验不确定度判断支持程度。脚本入口也支持单温度 LST。

- `target: "lst"`：每像元一个辐射温度，1/σ² 加权 Gauss–Newton，发射率误差并入不确定度；输出 `lst.tif`、`lst_uncertainty.tif`、`lst_qa.tif`；
- `target: "lsct"`：以 RT 输入或 EB 解为背景的 MAP Gauss–Newton，可选同地类 s×s 窗口；输出 `lsct.tif`、`lsct_uncertainty.tif`（后验 1σ）、`lsct_qa.tif`（质量位、残差、DFS、观测数、迭代、MAP 代价 J_b、J_a）、`lsct_fractions.tif`（中心像元首个有效观测的四组分归一化有效权重 w_k/Σw，不是几何面积比例）、`lsct_radiance_fractions.tif`（同一观测按后验温度计算的发射辐亮度贡献比例 w_k B(T_k)/Σ w_j B(T_j)，不含反射天空），后验组分温度同时用于本次热红外成像。

亮温观测的模型值含反射天空项（同上节），LST 产品观测不含；EB 运行时 `scene_summary.json` 的 `components` 统计与 `components.tif` 一致（EB 解），被反演/同化后验替换时另有 `posteriorComponents`。

缺省值（2026-12-08 参数统一，以界面为准，引擎、服务端、StreamJAX 同值，定义在 `shared/imaging/config.h`）：背景场 `prior.sd` 5 K、`prior.correlation` 0.25（原 0）、同地类窗口 `window` 3（原 1）；观测误差 `sigma` 按观测类型——LST 1 K、亮温 0.5 K（与同化相同；原一律 0.5 K）；代表波长 10.5 µm。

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

**同化质量位与分析场的采用（2026-11-24 澄清，2026-12-01 修订）**：上表“默认拒收”只作用于**输入观测**的 QA 掩膜（`rejectQaBits`）。同化**输出**另有一道掩膜 `assimilation.adoptRejectBits`（缺省 20 = 位 2 + 位 4）：分析结果的 QA 带有这些位之一（位 2：分析温度超出 200–380 K 或控制量触到搜索边界；位 4：病态）时，该像元**不采用分析场**，组分温度、LAI、土壤水分、Vcmax 回退为背景，`analysis_fluxes.tif` 置 NaN，成像用背景状态，`analysis_qa.tif` 第 12 波段“analysis adopted”记 0，`scene_summary.json` 的 `assimilation.rejectedAnalysisPixels` 计数；QA 与 O−B、O−A、DFS、代价等诊断量照常保留以便检查。位 8/9/10/11（信息量不足、未收敛、线搜索停滞、未更新）仍只标注、照常采用。`adoptRejectBits=0` 恢复 2026-12-01 之前“总是采用”的行为；也可按需加入位 8、9。**兼容性**：此前带位 2 或位 4 的像元现在回退背景，EB 同化里控制量（土壤水分 0.05/0.55，2026-12-08 前为 0.02/0.60、Vcmax、LAI）触界的像元可能不少，对比旧结果时先设 `adoptRejectBits=0` 以排除这一项。

**EB 背景节点未闭合的像元不做同化（2026-12-01）**：EB 同化的隐式导数以过境节点 R(T,x)=0 为前提。`EbOutcome` 现在带 `converged`、`meltLimited`、`stabilityLimited`；过境节点未在 `maxIterations` 与括号法内闭合的状态，无论在背景还是在迭代候选点，都按“不可线性化”处理——背景处未闭合则该像元不分析（`scene_summary.json` 的 `assimilation.ebBackgroundRejectedPixels`，该计数也包含背景求解直接失败的像元），候选点未闭合则回溯线搜索把它当作评估失败。1/L 触及限幅（`stabilityLimited`）只作信息：此时 1/L 对控制量是常数，冻结线性化与之自洽。

**同化一致性诊断（2026-12-01）**：`scene_summary.json` 的 `assimilation.consistency` 给出 `meanCostPerObservation`（ΣJ_a/Σm）、`observationCostPerFreeObservation`（ΣJ_o/Σ(m−DFS)，Desroziers）与 `rmsOmbK`。代价取 χ² 形式（无 ½）；线性高斯问题且 B、R 正确时前两者的期望都是 1。显著大于 1 说明 B 或 R 偏小、观测与模型存在控制量无法解释的偏差，或线性化不可信（EB 的准牛顿雅可比会推高它）；显著小于 1 说明 B 或 R 偏大。`analysis_qa.tif` 追加 3 个波段：10 `RMS O-B thermal (K)`、11 `controls with analysis sigma < 0.9 background sigma`（逐控制量的“被约束”个数；DFS 对所有控制量求和，一个组合被约束就接近 1，掩盖其余控制量完全没有信息）、12 `analysis adopted`。前 9 个波段含义与顺序不变。

“收敛”的判据是 GN 步长：每个控制量的步长都小于 1e-3 倍背景 σ（LSCT 为 1e-3 K）。MAP 代价 J = Σ(y−h)ᵀR⁻¹(y−h) + (x−x_b)ᵀB⁻¹(x−x_b) 写在 `analysis_qa.tif` 第 8/9 波段（背景/分析）和 `lsct_qa.tif` 第 6/7 波段。线搜索保证 J_a ≤ J_b。各停止原因的像元数记在 `scene_summary.json` 中：同化为 `assimilation.stopReasons`，反演为 `inversion.counts`。字段说明与配置示例见 [地表温度与组分温度反演：方法与接口](../../../docs/lst-lsct-inversion.md) 第 6 节。卫星分裂窗 LST 与产品链由 LS4T 承担。

## 反演原型

`python/stream-inv/examples/autograd-demo/` 是“stream-engine 生成样本、STREAM 做反演”的可微单像元原型：用 autograd 复刻本文的 `hom3` 节点辐射度与 Planck 链，做梯度校验和合成 LAI/组分温度反演。当前只支持均匀冠层、单像元、多波段亮温与视角间隙；完整 BRF、大气、EB 时间序列和多像元矢量化尚未接入。见 [python/stream-inv/examples/autograd-demo/README.md](../../../python/stream-inv/examples/autograd-demo/README.md)。

LST（分裂窗）与 LSCT（组分温度）反演的算法、产品字段、数据契约与已知缺口见 [地表温度与组分温度反演：方法与接口](../../../docs/lst-lsct-inversion.md)。

## 被动微波正演（配置级全波段能力，不在界面显式展示）

2026-12-15 起，PixelRT / PixelEB 在光学（400–2500 nm）与热红外（3–20 μm）之外支持被动微波 τ–ω 正演（`shared/imaging/physics/microwave.h`，MWRTM/MIT 许可，与 `stream_core.hpp` / `microwave.py` 及 `streamjax.obs.microwave` 公式同源）：

- 物理链路：Mironov (2009) 土壤复介电模型 → Fresnel 功率反射率（H/V）→ Q/H/N 粗糙度（$h = 1.3972(s/l)^{0.5879}$，$Q$ 在 1.41/6.925/10.65 GHz ±0.5 GHz 窗口与 `stream_core` 逐位一致，其余频段在三锚点间插值/钳位并写 warning，也支持波段内显式 `q`）→ τ–ω 植被传输（$\text{VWC}=\min(\text{LAI}\cdot\text{vwcPerLai},\text{maxVwc})$）。开阔水体在有有效温度时按纯水 Debye 介电 + 光滑 Fresnel 计算。
- 仅在配置（`stream-image-config v2` 或 `stream-project.json`）中通过 `microwave` 节启用，不在桌面工作台界面显式展示；`microwave.enabled` 缺省为 `false`。
- 配置示例：

```jsonc
"microwave": {
  "enabled": true,
  "clayFraction": 0.30,         // 可选：常数或栅格 {file, band}
  "roughnessRmsMm": 20.0,       // 可选：常数或栅格
  "correlationLengthMm": 200.0, // 可选：常数或栅格
  "omega": 0.05, "bFactor": 0.10, "vwcPerLai": 0.50, "maxVwc": 5.0,
  "bands": [
    { "name": "L-1.41", "frequencyGHz": 1.41 },
    { "name": "C-6.925", "frequencyGHz": 6.925 },
    { "name": "X-10.65", "frequencyGHz": 10.65 }
  ]
}
```

- 有效入射角为 0–70°；超界像元微波记为 NaN 并写 warning，不中止整景运行。可单独启用（仅跑微波）或与光学、热红外同景全波段并行运行。
- **三维体元 / 面元被动微波**（`VoxelRT` / `VoxelEB` / `FacetRT` / `FacetEB`，同样仅配置级启用、不在界面显式展示）：在三维工程 JSON 的 `configuration.microwave` 中配置与上文同源的 `enabled` 与 `bands`（另可选 `soilMoisture`、`skyBrightnessK`、`buildingPermittivity`、`woodPermittivity`、`metalPermittivity`、`samples`、`maxLeafHits`）。体元沿 NanoVDB DDA 逐格积分植被 $\tau\text{–}\omega$ 与表面 Fresnel 极化反射，输出 `*_v_mw.tif`；面元将叶片按半透明 $\tau\text{–}\omega$（按 $1/|\mathbf{n}\cdot\mathbf{d}|$ 保持任意叶倾角分布光深守恒）穿透积分、大尺度土壤/水体/建筑/金属面元按局部 Fresnel + 极化基旋转 + 一次镜面反射计算，输出 `*_f_mw.tif`。均质平地场景下精确退化为与像元版一致的 $\tau\text{–}\omega$ 结果。
- **RayTracing 被动 / 主动微波**（2026-12-15，同样仅配置级）：在 RayTracing 工程的 `configuration.microwave` / `configuration.radar` 中配置（键与三维面元相同）。在光学同一三角网场景（CPU `TriangleBvh`）上做确定性射线行进，算法与面元版相同（叶片半透明片、不透明面 Fresnel/Oh/Bragg + 极化基旋转 + 一次镜面二次射线 / 二面角），物理全部调用共享算子；正射视角用与光学影像同一正射重采样，透视与 UAV 航点直接输出原始栅格（每航点 `_P=k`）。输出 `*_mw.tif`、`*_sar.tif`（无 `_v`/`_f` 模式后缀，与 RayTracing 光学命名一致；启用大气为 `*_mw_a.tif`、`*_sar_a.tif`）。GPU 与原生 CPU 后端结果相同。微波类别按对象类别推断：`Ship`/`Vehicle` 或金属名 → 金属，木质 energyModel/材质 → 木质，`Fire`/`Fog` → 对微波透明，背景按 `materialType`（`Water` → 水面）；土壤含水量取 BSM 光谱的 `SMC`，其他取 0.25。未启用微波时光学/热红外输出逐位不变。

### 传感器波段预设（被动 / 主动共用，配置级）

`microwave` 与 `radar` 节（像元配置与三维 `configuration.*`）在没有显式 `bands` 时可写 `"preset"`，引擎按 `shared/imaging/physics/microwave_presets.h`（唯一定义处）展开波段，并沿用节内的全局物理参数；显式 `bands` 优先。键名忽略大小写与 `-`、`_`、空格（如 `"Sentinel-1"` = `"sentinel1"`）。没有 `bands` 也没有 `preset`，或预设名未知时不中止：被动回退 `stream`（1.41 / 6.925 / 10.65 GHz），主动回退 `sentinel1`，并写 warning。

| 类别 | 预设键 |
| --- | --- |
| 被动微波（H/V 亮温） | `stream`、`smap`、`smos`、`amsr2`（7 频）、`amsre`、`fy3mwri`、`gmi`、`ssmis`、`windsat`、`cimr`（> 100 GHz 的通道不收录） |
| 主动微波 SAR（VV/VH/HH） | `sentinel1`、`gf3`、`radarsat2`、`rcm`、`alos2`、`lutan1`、`nisar`（L + S）、`terrasarx`、`cosmoskymed`、`iceye`、`biomass`（P）、`smapradar`、`multiband`（P/L/S/C/X/Ku/Ka） |

## 主动微波 SAR 后向散射正演（配置级全波段能力，不在界面显式展示）

2026-12-15 起，像元（PixelRT / PixelEB）与三维（VoxelRT / VoxelEB / FacetRT / FacetEB / RayTracing）支持非相干功率域后向散射系数 $\sigma^0$（VV / VH / HH，dB）正演，物理核为 `shared/imaging/physics/radar.h`，与 `streamjax.obs.radar`（可微）逐项一致，并与被动微波共用 Mironov 土壤介电、Klein & Swift 水体介电、Fresnel、非土壤固体复介电常数与 VWC 参数（`vwcPerLai`、`maxVwc`、土壤 RMS 缺省 20 mm 均与被动微波同值）：

- 裸土：Oh (2004) 半经验极化模型；植被：Water Cloud Model，$\sigma^0_p = A_p\cos\theta(1-\tau^2) + \tau^2\sigma^0_{\text{soil},p}$，$\tau^2 = \exp(-2B\,\text{VWC}/\cos\theta)$；开阔水体：一阶 Bragg（SPM）+ 低入射角 Cox–Munk 准镜面；城市像元：混凝土粗糙面 + 街谷二面角经验抬升（HH > VV），有绿化 LAI 时叠加 WCM 冠层。
- 像元版按 DEM 坡度/坡向求局地入射角；背向雷达（雷达阴影）或局地入射角 > 75° 的像元记为 NaN 并写 warning，不中止。水温与被动微波同一取法（土壤受光/阴影组分均值）；RT 只开 SAR 时也尝试读取组分温度，读不到时水体按 293.15 K 并写 warning。
- 三维版：体元沿雷达视线 DDA 累积植被双向衰减与体散射，命中不透明表面后按局地法向求 $\sigma^0$ 并经极化基旋转（保持 Span = HH + VV + 2VH 守恒）；沿镜面方向追二次射线，命中第二面且再反射回雷达方向时计入二面角（树干/墙面/船体–地面/水面）强回波。面元版用同一套表面算子与二面角权重，叶片按半透明 WCM 片穿透（与被动微波同一 $1/|\mathbf{n}\cdot\mathbf{d}|$ 投影）。输出 `*_v_sar.tif`、`*_f_sar.tif`；RayTracing 用与面元版相同的算法，输出 `*_sar.tif`。
- 可选多视相干斑 `looks`（Gamma(L, 1/L)，缺省 0 = 关闭，确定性物理 $\sigma^0$）。
- 频率范围 0.3–100 GHz（2026-12-15 由 40 GHz 放宽，与被动微波上限一致，服务端 `config.mjs` 与 `streamjax.obs.radar` 同步）。高于 40 GHz 时土壤 Oh/Mironov 与 Water Cloud 缺省系数均为外推，解析时写 warning。
```jsonc
"radar": {
  "enabled": true,
  "preset": "sentinel1",          // 或给出 bands（显式优先）
  "roughnessRmsMm": 20.0,         // 像元版可为常数或栅格 {file, band}
  "wcmACo": 0.25, "wcmACross": 0.055, "wcmB": 0.12,
  "vwcPerLai": 0.50, "maxVwc": 5.0, "waterWindMs": 4.0, "looks": 0,
  // 仅三维：soilMoisture、buildingPermittivity、woodPermittivity、metalPermittivity、otherPermittivity、
  //         solidRoughnessRmsMm、dihedralGain（缺省 6）、dihedralSigma（缺省 0.04）、samples、maxLeafHits
  "bands": [ { "name": "S1-C", "frequencyGHz": 5.405 }, { "name": "L", "frequencyGHz": 1.26 } ]
}
```

## 海面与微波大气（被动 / 主动共用，配置级能力，不在界面显式展示）

2026-12-15 起补齐微波的海面（风浪、盐度）与大气传输，物理核为 `shared/imaging/physics/microwave.h`（海面）与 `microwave_atmosphere.h`（大气），像元与三维、被动与主动共用同一份实现。

**海面 / 水面**

- 介电：Stogryn (1971) 盐水 Debye 模型（Ulaby & Long 2014），盐度 0 时与原纯水模型逐位一致；`streamjax.obs.radar.water_dielectric` 同式。
- 被动发射率 `microwaveSeaSurface`：大尺度波浪几何光学（各向同性 Gaussian 斜率，总均方斜率 = Cox–Munk $0.003 + 5.12\times10^{-3}U$ × Wilheit (1979) 频率因子 $\min(1, 0.3+0.02f)$，10×10 Gauss–Hermite 积分，逐面元 Fresnel + 极化基旋转）+ 白冠（Monahan 覆盖率 $2.95\times10^{-6}U^{3.52}$ × Stogryn (1972) 泡沫发射率）。$U = 0$ 精确退化为光滑 Fresnel。未计入风向方位调制与两尺度 Bragg 修正。
- 主动：Bragg + Cox–Munk 准镜面，准镜面项为各向同性 Kirchhoff 形式 $\sigma^0 = R(0)\,e^{-\tan^2\theta/s^2}/(s^2\cos^4\theta)$（$s^2$ 为总均方斜率，与被动同一斜率分布；Ku 天底 6 m/s 约 12.6 dB）。2026-12-15 修正了此前误用 $2s^2$ 导致中等入射角海面 $\sigma^0$ 偏高、对风速过敏的问题。Bragg 量级仍为经验常数，C 波段 35° 的绝对值低于 CMOD 类经验模型约数 dB。
- 配置键（`microwave` 与 `radar` 节同键名、同缺省；三维在 `configuration.microwave` / `configuration.radar`）：`waterWindMs`（缺省 4 m/s；像元 PixelEB 未显式给出时逐像元取过境 ERA5 风速）、`waterSalinityPsu`（缺省 0 = 内陆淡水，海洋场景请设 35）。缺省风速由 0 改为 4 m/s 后，被动水体亮温较旧版高约 0.3–0.8 K（H 极化），陆地像元不变。

**微波大气**

- 随 `atmosphere.enabled` 启用，与光学 TOA 共用 `model`（midlatitude-summer / midlatitude-winter / tropical，未知回退 midlatitude-summer 并写 warning）、`waterVapor`（g/cm²）与传感器高度（像元 `atmosphere.sensorAltitude`；三维 `sensor.height`，与三维光学大气校正同一取值）。
- 吸收：水汽 22.235 GHz 线 + 连续吸收、氧气 60 GHz 单线近似、云液水 Rayleigh（Ulaby, Moore & Fung 1981）；不含降雨散射。50–70 GHz 波段写 warning（单线近似吸收偏低）。L 波段天顶光学厚度约 0.008 Np，天底天空亮温约 4.8 K（含 2.725 K 宇宙背景）。
- 剖面：模式大气地面气温 + 递减率 + 对流层顶 + 平流层；静力学气压；水汽按 2 km 标高；可选云层。像元版地面海拔缺省取场景平均 DEM，PixelEB 的近地面气温/气压缺省取过境 ERA5 场景均值。
- 微波专有可选键（写在 `atmosphere` 节，界面不提供）：`surfaceTemperatureK`、`surfacePressureHpa`、`surfaceAltitudeM`、`cloudLiquidWater`（kg/m²）、`cloudBaseKm`、`cloudTopKm`（距地面，缺省 1 / 2 km）。
- 被动 TOA：$T_{B,\text{toa}} = T_{\text{up}} + \Gamma\,[T_{B,\text{toc}} + \gamma^2(1-e_p)\,T_{\text{dn}}]$；主动 TOA：$\sigma^0_{\text{toa}} = \Gamma^2\sigma^0$。像元版保留 TOC 产品不变，另写 `mw_toa_brightness_temperature.tif`、`sar_toa_backscatter_db.tif`（`scene_summary.json` 增加 `microwaveToa`、`radarToa`）。三维版与三维光学同一约定，启用大气时只写 `*_mw_a.tif` / `*_sar_a.tif`：二次反射射线朝上时的天空项取方向相关的 $T_{\text{dn}}$（未启用时仍为 `skyBrightnessK`，缺省 0 K）。

## 三维激光雷达点云与全波形模拟（配置级，不在界面显式展示）

2026-12-15 起，RayTracing（`eRaytracing`）工程可在 `configuration.lidar` 中启用激光雷达模拟。核心在 `shared/physics/lidar.{h,cpp}`（与求解模式无关，只依赖 CPU `TriangleBvh`），配置结构在 `shared/physics/lidar_config.h`，解析在 `ProjectJson::lidarConfig`，RayTracing 适配在 `raytracing/raytracing_lidar.cpp`。GPU 与原生 CPU 后端都在全部观测角完成后运行一次（与观测角、太阳角无关）；未启用时零开销，失败只写 warning，不影响光学/热红外/微波产品与退出码。2026-12-16 起 FacetRT / FacetEB 与 VoxelRT / VoxelEB 也接入（同一核心，见下文“面元模式”“体元模式”）；像元模式启用时只提示一次、不计算。

**物理**（单次散射激光雷达方程）

- 光斑：高斯光束，1/e² 全角发散角 $\gamma$，角分布 $\sigma_\theta=\gamma/4$；每个脉冲取 $N$ 条等权子射线（Vogel 螺旋，径向按高斯分位数 $\sigma_\theta\sqrt{-2\ln(1-q_i)}$，每脉冲随机旋转）。
- 命中：沿子射线逐次命中（最多 `maxInteractions` 次），贡献 $c=\frac1N\,(\prod\tau)^2\,\rho\,|\cos\theta|\;T_{\text{atm}}^2\,(R_{\text{ref}}/R)^2$；$\rho,\tau$ 为激光波长处的材质反射率/透射率（`Compo::resolveSpectrals`，与光学波段同一套 PROSPECT/LIBERTY/BSM/导入光谱/面板数值规则；面板数值只给到传感器波段时取最近波段值并写 warning）。只有植被叶片按 $\tau$ 继续前进（`leafTransmission`），其余固体不透明；火焰/雾等参与介质对激光透明。表面类别沿用 RayTracing 的 `microwaveKindByMesh`，背景网格为地面。
- 波形：全部命中与高斯脉冲（半高全宽 `pulseWidthNs`）在距离域卷积，采样间隔 `binNs`。振幅以“参考距离处、法向入射、充满光斑的 100% 朗伯目标”为 1。
- 离散回波：超过 `detectionThreshold` 的局部峰（抛物线细化），按时间顺序最多 `maxReturns` 个（≤7）；两目标距离小于约一个脉宽时合并为一个回波（死区）。点位 = 发射点 + 光轴方向 × (峰值距离 + 高斯测距噪声 `rangeNoiseM`)。
- 不含：多次散射、镜面（水面）回波、强度饱和与接收机噪声、大气散射回波。

**平台与扫描**

| `platform` | 几何 | 主要键（`airborne` / `terrestrial` / `spaceborne` 子节） | 缺省 |
| --- | --- | --- | --- |
| `airborne`（别名 `uav`/`als`） | 沿航线匀速飞行，`pattern` = `oscillating`（摆镜往复，缺省）/ `line`（多面镜单向）/ `conic`（圆锥） | `altitudeM`（相对场景中心地面）、`speedMs`、`pulseRateHz`、`scanRateHz`（扫描线/秒，圆锥为圈/秒）、`scanAngleDeg`（±半视场，圆锥为离天底角）、`headingDeg`、`overlap`、`lines`（`[[north0,east0,north1,east1],…]`，省略时按场景自动布平行航带、蛇形往返） | 60 m、8 m/s、50 kHz、40 线/s、±30°、重叠 0.3 |
| `terrestrial`（别名 `tls`） | 站点全景，方位 × 高度角栅格 | `stations`（`[[north,east,离地高度],…]`）、`azimuthStartDeg/EndDeg`、`elevationMinDeg/MaxDeg`、`angularStepDeg`、`pulseRateHz`（只用于 GPS 时间） | 场景中心 1.5 m、0–360°、−60–90°、0.2° |
| `spaceborne`（别名 `gedi`） | 天底（可跨轨侧摆）大光斑网格，光斑中心落在场景内、以场景中心对称 | `altitudeM`、`footprintDiameterM`（1/e² 直径，发散角由它换算）、`alongTrackSpacingM`、`crossTrackSpacingM`、`headingDeg`、`offNadirDeg` | 500 km、25 m、60 m × 60 m |

公共键：`enabled`、`wavelengthNm`（缺省 1064）、`beamDivergenceMrad`（缺省机载 0.5、地基 0.35）、`pulseWidthNs`（机载/地基 4、星载 14）、`footprintSamples`（机载 16、地基 4、星载 400）、`maxReturns`（5）、`detectionThreshold`（机载/地基 0.02、星载 0.005）、`referenceRangeM`（机载航高、地基 100 m、星载轨道高度）、`maxRangeM`、`rangeNoiseM`（0.02）、`binNs`（0.5）、`atmosphereTransmittance`（单程，1）、`leafTransmission`（true）、`maxInteractions`（32）、`seed`（1）、`waveform`（星载缺省写、其余不写）、`maxPulses`（2000 万；超过时按比例降低脉冲频率/放宽角分辨率/放大光斑间距并写 warning）、`originEast`/`originNorth`/`originHeight`、`epsg`、`fileName`（缺省 `lidar`）。非法值限幅或回退缺省并写入摘要的 `warnings`。

示例：

```json
"lidar": {
  "enabled": true, "platform": "airborne", "wavelengthNm": 905,
  "airborne": { "altitudeM": 60, "speedMs": 8, "pulseRateHz": 30000, "scanRateHz": 40, "scanAngleDeg": 30, "pattern": "oscillating" }
}
```

**输出**（写在运行输出目录）

| 文件 | 内容 |
| --- | --- |
| `<fileName>.las` | LAS 1.2、点格式 1：X = 东、Y = 北、Z = 高（m，场景西南角为原点，加 `origin*`；`epsg` > 0 时写 GeoKey，须为米制投影坐标系）；强度 = 距离与大气归一化后的表观反射率 × 65535；分类 2 地面、3/4/5 低/中/高植被（离地 <0.5 / <2 / ≥2 m）、6 建筑、9 水体、1 其他；user data = 表面类别；点源 ID = 航线/站点/轨道序号；GPS 时间为自扫描开始的秒数 |
| `<fileName>_summary.json` | 实际采用的参数、脉冲/点数、按回波号与分类计数、点密度、范围、航线/站点/轨道、文件列表、warnings |
| `<fileName>_waveforms.bin` | 全波形（`waveform` 为真时）：小端二进制，布局写在摘要的 `waveformLayout` |
| `<fileName>_footprints.csv` | 星载写波形时的光斑指标：地面高程、RH25/50/75/95/98（自波形远端累计能量）、RH100（信号起点）、模态数 |

内置案例 `tests/011-lidar-forest/`：同一森林场景的无人机、地基、星载三个变体。

## 三维主动毫米波雷达点云（配置级，不在界面显式展示）

2026-12-15 起，RayTracing（`eRaytracing`）工程可在 `configuration.mmwave` 中启用 FMCW 成像雷达（缺省 77 GHz 车载前向雷达）的点云模拟。核心在 `shared/physics/mmwave_radar.{h,cpp}`，配置结构 `mmwave_config.h`，解析 `ProjectJson::mmwaveConfig`，RayTracing 适配 `raytracing/raytracing_mmwave.cpp`。与激光雷达共用 CPU 射线场景（`shared/physics/ray_scene.*`）与产品写出（`pointcloud_io.*`：LAS、float TIFF）。全部观测角之后运行一次；未启用时零开销，失败只写 warning。FacetRT / FacetEB 与 VoxelRT / VoxelEB 同样支持（见下文“面元模式”“体元模式”）；像元模式启用时只提示一次。

**物理**

- 射线：在 ±`fovAzimuthDeg` × ±`fovElevationDeg` 视场内按 `raySpacingDeg`（缺省 min(角分辨率)/8）分层随机抖动布射线，每条射线代表立体角 $d\Omega=\Delta\alpha\,\Delta\varepsilon\cos\varepsilon$。
- 散射：与三维主动微波（`radar` 节）同一套算子和键名。不透明面按局地入射角取 $\sigma^0$（土壤 Oh、水面 Bragg + Cox–Munk、建筑/木质/金属/其他复介电粗糙面），经极化基旋转后取 `polarization`（VV/VH/HH）；RCS 贡献 $\sigma=\sigma^0R^2d\Omega/\cos\theta$。植被叶片按 Water Cloud 计体散射 $\tau^2(1-e^{-2Bm/\mu})A\,R^2d\Omega$ 并双程衰减。`multipath` 开启时沿镜面方向追二次射线，回到雷达方向的二面角回波（`dihedralGain`、`dihedralSigma`）按半程长度定位（地面参与时可能出现在地下的多径虚像，CSV 的 `multipath` 列为 1）。
- 雷达方程：$P=C\,g^2\sigma T/R^4$，$C=P_tG^2\lambda^2/((4\pi)^3L)$；$g$ 为单程高斯方向图（半功率半宽 `beamwidth*Deg`，缺省 = 视场半角）；$T=\exp(-\kappa\cdot\text{路径长})$，$\kappa$ 为水平路径的氧气 + 水汽 + 雾液水 Rayleigh 吸收（与微波大气同一组算子；地面气温/水汽缺省取 `atmosphere.model` 与 `atmosphere.waterVapor`/2 km 标高，77 GHz 约 1.2 dB/km 双程）。噪声 $N=kT_0F/T_{\text{int}}$。
- 成像：斜入射面元的距离向脚印 $R\,\Delta\theta\tan\theta$ 拆成多个随机相位散射点（地面杂波连续）；按距离分辨率 $c/2B$、方位/俯仰角分辨率以高斯点扩散（功率半高宽 = 1 个单元）写入距离 × 方位 × 俯仰数据立方体；`coherent`（缺省开）时按相位 $2\pi\cdot$路径长$/\lambda$ 复数叠加，形成相干斑与目标闪烁；`thermalNoise`（缺省开）加复高斯热噪声。
- 检测：沿距离向 CA-CFAR（`cfarGuardCells` 2、`cfarTrainingCells` 8、`pfa` 1e-6）+ 绝对门限 `minSnrDb`（10 dB）+ 3×3×3 局部极大，抛物线细化距离/角度；RCS 由雷达方程反算（扣除噪声）；径向速度 = $-\mathbf v_{\text{平台}}\cdot\hat{\mathbf d}$（场景静止）。每帧最多 `maxDetections` 点。
- 不含：多普勒维分辨、旁瓣与栅瓣、MIMO 通道误差、降雨与沙尘衰减、三次及以上多径、动目标。表面算子在 40 GHz 以上为外推。

**平台**（`platform`）：`vehicle`（缺省；离地 0.8 m、10 m/s）、`station`（固定站，每个路径点一帧，离地 1.5 m，视轴缺省正北）、`uav`（离地 30 m、8 m/s、俯仰 −45°）。`path` 为 `[[north, east], …]`；车载/无人机沿折线按 `speedMs`/`frameRateHz` 等距取帧，超过 `maxFrames`（20）时放大帧间距并写 warning。视轴方位 = `boresightAzimuthDeg`（缺省沿行进方向）+ `mountAzimuthDeg`，俯仰 `tiltDeg`。

**雷达参数缺省**：`frequencyGHz` 77、`bandwidthGHz` 1（15 cm）、`maxRangeM` 150、视场 ±60° × ±15°、角分辨率 1.5° × 3°、`transmitPowerDbm` 12、`antennaGainDbi` 20、`noiseFigureDb` 12、`integrationTimeMs` 20、`systemLossDb` 3（100 m 处最小可检测 RCS 约 −23 dBsm）。传播：`airTemperatureK`、`airPressureHpa`（1013.25）、`waterVaporDensityGm3`、`fogLiquidWaterGm3`（0）。表面参数键与 `radar` 节相同（`soilMoisture`、`roughnessRmsMm`、各 `*Permittivity`、`solidRoughnessRmsMm`、`wcmACo/wcmACross/wcmB`、`vwcPerLai`、`maxVwc`、`waterWindMs`、`waterSalinityPsu`、`dihedralGain`、`dihedralSigma`）。其余：`seed`、`rangeAzimuthMap`（true）、`origin*`、`epsg`、`fileName`（`mmwave`）。

```json
"mmwave": {
  "enabled": true, "platform": "vehicle", "frequencyGHz": 77, "bandwidthGHz": 1,
  "maxRangeM": 100, "path": [[5, 21.75], [55, 21.75]], "heightM": 0.8, "speedMs": 10, "frameRateHz": 10, "maxFrames": 11
}
```

**输出**

| 文件 | 内容 |
| --- | --- |
| `<fileName>.las` | 全部帧的检测点（LAS 1.2 点格式 1）：强度 = RCS（−40…+40 dBsm → 0…65535）；分类同激光雷达，热噪声虚警为 7；user data = 表面类别；点源 ID = 帧号 + 1；GPS 时间 = 帧时间 |
| `<fileName>_points.csv` | 逐点：帧、时间、XYZ、距离、方位、俯仰、径向速度、RCS（dBsm）、SNR（dB）、表面类别、分类、多径标记、传感器位置 |
| `<fileName>_ra_fNNN.tif` | 逐帧距离–方位 SNR 图（dB，俯仰取最大；第 0 行为最远距离） |
| `<fileName>_summary.json` | 实际参数、数据立方体尺寸、噪声底、最小可检测 RCS、比衰减、逐帧位姿与点数、warnings |

内置案例 `tests/012-mmwave-road/`：街道场景（轿车、SUV、公交车、两侧房屋与灌木）的车载前向雷达与路侧固定雷达两个变体。

### 面元模式（FacetRT / FacetEB）中的激光雷达与毫米波雷达

2026-12-16 起，`configuration.lidar` 与 `configuration.mmwave` 在 FacetRT / FacetEB 中同样生效，键名、缺省与输出与 RayTracing 完全相同（同一核心 `lidar.cpp`、`mmwave_radar.cpp`），实现为 `facetrtcore.cpp` 的 `runFacetActiveSensors`：

- 几何：面元世界坐标三角形（与面元求解、成像同一份顶点，含预裁切与 DEM 背景）；地面面元（`leafFacetCount` 之后）为地面。面元按光学/表面属性分组成若干网格。
- 激光波长光学：取材质 400–2400 nm、1 nm 间隔的宽谱反射/透射（`energyReflectance` / `energyTransmittance`，与成像波段同一 `Compo::resolveSpectrals`），线性插值；高于 2400 nm 取 2400 nm 并写 warning。只有植被面元按透射率穿透。
- 表面类别：与面元被动/主动微波同一分类（`facetSurfaceKind`：水体、植被、土壤、金属、木质、建筑、其他）；土壤水分取材质 `soilMoisture`。
- 毫米波水体温度：FacetRT 取材质受光/阴影温度；**FacetEB 取最后一个已完成节点的正面受光/阴影温度**（能量平衡求解结果）。
- 时机：FacetRT 在成像之后、FacetEB 在全部节点之后各运行一次；与 `sensor.image` 无关。失败只写 warning，面元结果与退出码不受影响。
- 与 RayTracing 的一致性（012 街道，同一工程切换模式）：激光雷达点数 35.6 万 / 35.8 万、毫米波检测点 1149 / 1146；单车 RCS 相差约 1–3 dB（面元网格经预裁切/落地，三角形与 RayTracing 不完全相同，相干叠加对此敏感）。

### 体元模式（VoxelRT / VoxelEB）中的激光雷达与毫米波雷达

2026-12-16 起，两节在 VoxelRT / VoxelEB（GPU 与原生 CPU 后端）中同样生效，键名、缺省与输出与 RayTracing 相同。扫描、波形、回波检测、雷达方程、成像与 CFAR 全部复用同一核心；体元只替换“射线行进”（`shared/physics/voxel_active.cpp`，NanoVDB 逐格 DDA，与体元被动/主动微波同一套体元解析 `mw3d::voxelscene`）：

- **植被为浑浊介质**（体元里没有单片叶子）。激光雷达：每段按光深 $G(\mu)\,\text{LAD}\,\Delta s$ 分子步（每步 ≤ 0.05），子步截获比例 $p=1-e^{-G\,\text{LAD}\,ds}$，回波 $=w\,T^2\rho\,\kappa(\mu)\,p$，$\kappa$ 为截获叶片平均 $|\cos|$（常数 G/球形分布 2/3；SAIL 分布按 13 类精确求 $E[\cos^2]/G$），与三角面元叶片 $\rho|\cos|$ 的期望一致；透过 $=e^{-G\,\text{LAD}\,ds}+p\,\tau$。毫米波：沿射线叶面积 = LAD × 段长（与体元 SAR 同一折算），距离向展宽 = 段长。
- **不透明体元**（土壤、水体、建筑、刚体木质、金属）：按体元面法向取 $\rho|\cos|$（激光）或局地入射角的 $\sigma^0$（毫米波），火焰/雾透明。
- **表面类别**：对象的每网格类别（`Ship`/`Vehicle` 或金属名 → 金属、木质 → 木质、Fire/Fog → 透明）现在也写入体元网格（`MeshIO::microwaveKinds`），与 RayTracing、面元同一规则；体元被动/主动微波随之受益（此前体元里车辆不按金属处理）。
- **温度与土壤水分**：VoxelEB（GPU 与原生 CPU 同一口径，2026-12-15）在全部节点后交出最后节点的能量平衡体元温度；启用逐体元土壤水柱（工程键 `configuration.scene.soilWater`，内容同 `water.json`，见 `docs/crop-twin.md`；兼容环境变量 `STREAM_ENGINE_VOXEL_WATER`）时同时交出最后节点求解时刻的逐体元表层含水量（每个地面土壤体元柱一根三层水柱，叶片归下方柱；2026-12-15 起缺省有列间侧向汇流与冠层截留，见下方“VoxelEB 逐体元土壤水”），供毫米波水体介电与土壤介电使用；未启用时土壤水分取材质/BSM 值（GPU 有地形经验场时取经验场）。VoxelRT 取材质值。毫米波摘要的 `sceneDiagnostics.soilMoisture`（体元模式）写明土壤含水量来源（`per-voxel soil water columns` / `material / BSM SMC`）、土壤体元数与 min/max/mean。
- **时机**：全部节点/观测之后运行一次（`Engine::run`）；失败只写 warning。
- **一致性**：011 森林无人机（VoxelRT，0.5 m 体元）点数 120 万 vs RayTracing 100 万，多次回波比例更高（浑浊介质内连续截获）、冠层顶高度一致；1550 nm 地基 75 万 vs 45 万点。012 街道毫米波 958 vs 1146 点；车辆体元为轴对齐方块，掠射时 RCS 低于网格模型、远处车辆可能被前车体元遮挡。001 玉米 VoxelEB 地基激光雷达在原生 CPU 与 GPU 后端结果相同（25.0 万点）。

### VoxelEB 逐体元土壤水（`configuration.scene.soilWater`，2026-12-15）

每个地面土壤体元柱 (x,z) 一根三层水柱（物理只在 `voxeleb/cpu_water_column.h`），逐柱模块 `voxeleb/voxel_water_field.*` 由原生 CPU 与 GPU 后端共用（水量平衡、侧向汇流、截留都在主机端，两后端同一份实现）。参数与诊断字段详见 `docs/crop-twin.md`“体元三层水分”。方法选项（同一键名、取值、缺省；取值无效时 warning 并用缺省）：

| 键 | 取值（缺省） | 说明 |
| --- | --- | --- |
| `lateralFlow` | `none` / `routing`（缺省） | 列间侧向汇流：列高程 = 最高土壤体元顶面（`voxel_ground_height.h`，与地形经验场同一函数）；8 邻域多方向流（Quinn et al. 1991，tanβ·L 加权，只流向更低柱）。地表径流在 begin 内按高程从高到低作为下游柱本节点来水（台面沿等高柱流向最近出口；无出口时 `ponding: none` 计为边界出流，缺省 fill-spill 时在洼地蓄积）；浅层壤中流在 finish 后按 Darcy 运动波近似 q = Ks·tanβ·(W/(θs−θfc))·L/Δx（TOPMODEL / Sloan & Moore 1984），只移动超过田间持水量的水，三层各自流向下游同层，显式子步。平地两项为 0，与 `none` 逐位相同。原生 CPU 只支持平坦土壤，地形汇流只在 GPU 起作用。 |
| `lateralConductivityMmDay` | 缺省 = 土壤 Ks（`percolation: capped` 时 = `drainageMmDay`） | 壤中流饱和侧向导水率（mm/d，各向同性；2026-12-15 第四批起与 Green–Ampt、Campbell 下渗同一个 Ks）。 |
| `interception` | `none` / `bucket`（缺省） | 冠层截留：容量 = `interceptionPerLai`（缺省 0.2 mm，Noilhan & Planton 1989）× 该列 LAI；降雨先充满截留库；`wetCanopy: none` 时叶片潜热先由截留水供给（湿叶蒸发）、余为蒸腾，缺省 `deardorff` 时由能量平衡分出湿叶部分；叶面凝露先进截留库。`irrigationAboveCanopy`（缺省 false）为 true 时灌溉也经截留。 |
| `soilSpectrum` | `field-mean` / `per-column`（缺省） | BSM 土壤光谱随该列表层含水量（量化步长 `soilSpectrumStep`，缺省 0.01 m³/m³）：`SoilSpectrumVariants`（`cpu_water_optics.h`）在建 GPU 缓冲 / CPU 辐射缓存前于 `spectrals` 与 `fixedSpectrals` 末尾预留变体行，按需解析；CPU 用 `VoxelebIO::voxelSpectralRows`，GPU 用 `VoxelAir.soilSpectrum`（行号 + 1，0 = 网格光谱，着色器 `voxelSpectralId`）。非 BSM 背景时保持固定光谱。积水深 > `pondSpectrumMm`（缺省 1 mm）的列按饱和含水量取变体（2026-12-15 第三批）。 |
| `ponding` | `fill-spill`（缺省）/ `none` | 2026-12-15 第三批。地表积水 `pondMm`（逐柱状态）：入渗剩余先留作微地形蓄水（`depressionStorageMm` 缺省 2 mm，SWMM / HEC-HMS 常用 1.3–5 mm），超出部分有下游时交下游柱（同节点入渗），边缘出口流出，无出口柱在节点内按水面高程蓄积：Priority-Flood（Barnes et al. 2014）从洼地按邻柱水面高程从低到高淹没、湖面持平，低于湖面的邻柱为溢出口、余水顺下游，同高两湖合并（Fill-Spill-Merge，Barnes et al. 2020）。有积水（≥ 0.01 mm）的列 rss = 0、蒸发上限 = 积水 + 表层可蒸发水、先耗积水（CPU `soilAtMoisture`，GPU `localSoilResistance` 读 `VoxelAir.wetFraction`）。`none` = 原行为（无出口径流计为边界出流）。 |
| `boundary` | `open`（缺省）/ `closed` | fill-spill 的场景边界：`open` 时柱范围边缘、无更低邻柱的柱为出口（外侧视为同高，只有超过微地形蓄水的积水流出）；`closed` 不出流。 |
| `infiltration` | `green-ampt`（缺省）/ `constant` | Green–Ampt（Green & Ampt 1911；Mein & Larson 1973）f = Ks(1 + ψΔθ/F)，Δθ = θs − θ0，F 为事件累计入渗（逐柱状态，无供水节点后清零）；节点内 150 s 子步、积水条件用精确积分式求 F，入渗再与储水能力取小。`saturatedConductivityMmDay` 缺省 = `infiltrationMmDay`，`wettingFrontSuctionMm` 缺省 110 mm（Rawls et al. 1983：砂壤土 110.1 mm、壤土 88.9 mm）。`constant` = 原行为（`infiltrationMmDay` × 节点天数）。 |
| `wetCanopy` | `deardorff`（缺省）/ `none` | 湿叶/干叶（需 `bucket` 截留）：fwet = (S/Smax)^(2/3)（Deardorff 1978）；LE = min(fwet·LE(rs = 0), 截留量上限) + min((1 − fwet)·LE(rs), 根区供水上限)，斜率按未受限部分求和。CPU `cpu_canopy_balance.h` budget，GPU `evapo.comp` / `budget.comp`（`VoxelAir.wetFraction`、`wetLimit`、`wetLatent[2]`），同一公式；节点末湿叶部分从截留库扣。`none` = 原行为（潜热先由截留水供给，不改能量平衡）。 |
| `overlandFlow` | `kinematic`（缺省）/ `instant` | 2026-12-15 第四批。地表漫流（只在 `routing` + `fill-spill` 时起作用），状态仍是逐柱 `pondMm`。节点内显式子步：Courant 条件 Δt ≤ Δx/c（c = 5/3·v）且 ≤ 150 s；超过 `depressionStorageMm` 的水深 d 按 Manning 单宽流量 q = (1/n)·d^(5/3)·S^(1/2) 流出（S 为水面坡度、取最陡方向，出流宽度 Δx，Quinn 权重 S·L 分给水面更低的 8 邻柱；每子步 ≤ 可动水，按两柱水面高差的 1/16 限幅防平地振荡），坡面上即运动波、平地上为零惯性形式，不设坡度下限；随后本子步降雨/灌溉到达并按 Green–Ampt 子步公式（`greenAmptPotentialMm`，与 `greenAmptInfiltrationMm` 同一份）入渗，上游来水在下游柱同一子步开始入渗。`open` 边界：边缘出口柱向场景外按同一 Manning 公式出流（外侧同高、无积水，S = d/距离）；`closed` 不出流。洼地：水按水面坡度流入，升到溢出口后按 Manning 流出（fill-spill 的过程形式）。子步 > 20000 时本节点降级为 `instant` 并标注（`overlandDegraded`）。无积水滞留、无列间交换的柱与 `instant` 逐位相同。`instant` = 第三批的节点内瞬时汇流（逐位复现）。 |
| `manningN` | 0.1 | Manning 糙率（s m⁻¹ᐟ³）。Engman (1986) 坡面漫流：休耕地 0.05、传统耕作 0.06–0.22、天然草场 0.13、短草 0.15；取农田/稀疏草地 0.1，全场一个值。 |
| `percolation` | `campbell`（缺省）/ `capped` | 2026-12-15 第四批。层间重力下渗：`campbell` 时各层排水 = 非饱和导水率 K(θ) = Ks·(θ/θs)^(2b+3)（Campbell 1974），单位梯度，节点内按 dθ/dt = −K/d 的解析解积分，只排田间持水量以上的水；Ks 与 Green–Ampt 同一个 `saturatedConductivityMmDay`（未给时取 `infiltrationMmDay`）；储水能力按各层从饱和开始的排水量自下而上计算，来水后不会超过饱和。`capped` = 原行为（每个界面每节点 ≤ `drainageMmDay` × 天数，逐位复现）；`campbell` 时给了不同的 `drainageMmDay` 会提示它只用于 `capped`。 |
| `campbellB` | 5.39 | Campbell / Clapp–Hornberger b（Clapp & Hornberger 1978：砂土 4.05、砂壤土 4.90、壤土 5.39、粉壤土 5.30、黏壤土 8.52），缺省壤土。 |

`VoxelAir` 自 2026-12-15 第三批起 64 字节（加 `wetFraction`、`wetLimit`、`wetLatent[2]`，未启用时 −1 / 0，逐位不变；`structs_cg.h` 与 `parameters.h` 同步）。四个新选项都取原方法（`infiltration: "constant"`、`ponding: "none"`、`wetCanopy: "none"`）时与上一批结果逐位相同。

全场闭合 `balanceResidualMm`：土壤 + 截留 + 待入流地表水 + 积水的储量变化 = 降雨 + 灌溉 + 凝结 − 土面蒸发 − 积水蒸发 − 蒸腾 − 湿叶蒸发 − 深层排水 − 边界出流。原生 CPU 断点水量格式 v6（2026-12-15 第四批；记录同 v5：每柱 θ×3、截留量、待入流地表水、积水深（kinematic 时即漫流中的地表水）、Green–Ampt 累计入渗），旧 v2–v5 冷启动并提示。逐柱产品第 11 波段为节点末积水深。原生 CPU 只支持平坦土壤，地形积水与汇流只在 GPU 起作用。第四批诊断新增 `overlandFlowMethod` / `overlandFlowEffective`、`manningN`、`percolationMethod`、`campbellB`、`percolationConductivityMmDay`、`overlandDegraded`，kinematic 节点另有 `overland`（`substeps`、`minStepSeconds`、`maxVelocityMs`、`maxCourant`、`boundaryOutflowMm`，以及每 150 s 的 `boundaryOutflowSeriesMm`、`pondSeriesMm`、`infiltrationSeriesMm`，全场平均 mm）。

## 输出

| 文件 | 内容 |
| --- | --- |
| `optical_reflectance.tif` | 各光学波段冠层顶方向反射率 |
| `tir_brightness_temperature.tif`、`tir_surface_temperature.tif` | 各热红外波段亮温、发射率归一化方向温度（K） |
| `mw_brightness_temperature.tif`、`mw_surface_emissivity.tif` | 各被动微波波段 H/V 极化亮温（K）与地表有效发射率（仅配置启用 `microwave.enabled=true` 时写出） |
| `sar_backscatter_db.tif` | 各主动微波波段 VV / VH / HH 后向散射系数（dB）（仅配置启用 `radar.enabled=true` 时写出） |
| `mw_toa_brightness_temperature.tif`、`sar_toa_backscatter_db.tif` | 微波大气顶亮温 / 双程大气衰减后的后向散射（同时启用 `atmosphere.enabled` 时写出） |
| `solar_geometry.tif` | 过境时刻太阳天顶角、方位角 |
| `components.tif` + `components.json` | EB：过境时刻 Tss、Tsh、Tcs、Tch（K），可直接作为 RT 的组分温度文件 |
| `eb_forcing.tif` | EB：过境时刻气温、水汽压、气压、风速、下行短波（水平面）、下行长波、土壤水分 |
| `eb_fluxes.tif` | EB：净辐射、显热、潜热、土壤热通量（W m⁻²）、迭代次数、是否收敛、Obukhov 长度（m）、摩擦速度 u*（m s⁻¹）、稳定度是否收敛；以及能量残差、稳定度残差、稳定度限幅、阵风残差、空气密度、气动粗糙度/位移/冠层权重、短波限幅标记 |
| `scene_summary.json` | 像元计数、各波段统计、EB 时次、收敛像元数、反射天空来源（`reflectedSky`）等 |

GeoTIFF 沿用地表类型栅格的网格和坐标系，空值为 NaN。
