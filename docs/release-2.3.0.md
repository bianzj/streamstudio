# Stream Studio 2.3.0 发布说明

状态：2026-12-09 发布。版本由 2.2.0 升到 2.3.0：地表交换公式统一、方法选项与缺省值有用户可见的变化，旧工程重算结果会变。用户交付目录 D:/releases/streamstudio/2.3.0；安装包 `Stream-Studio-Setup-2.3.0-x64-slim.exe` 已做桌面冒烟与包内服务端运行检查（见“验证范围”），**干净机器上的安装与升级未实测**。2.2.0 之后、2.3.0 之前的逐条开发记录见文末“变更内容”。

## 概要

- **公式统一（2026-12-08）**：同一物理关系在 STREAM（PixelEB）、FacetEB、VoxelEB 与 StreamJAX 只保留一种做法，调用同一共用公式库（C++ / GLSL / Python 逐值对照）。稳定度、阵风、kB⁻¹、阻抗网络、城市形态、对流换热、Ball–Berry、土壤阻抗与热物性、深层土柱、长波回退、太阳位置等都改了，**结果会变**。公式与出处见《理论手册》7.2“统一交换公式”。
- **开 MOST 的收敛修复（2026-12-08）**：低风、显热接近 0 时 1/L 的极限环振荡已解决，VoxelEB / FacetEB 示例开 MOST 全部收敛；关 MOST 结果逐位不变。
- **方法选项恢复与键名统一（2026-12-09）**：主流上有不同做法的关系保留为明确选项，14 个方法键在各引擎同一键名、取值、缺省，推荐 / 备选 / 隐藏三层；公式统一时删除的 6 个方法作为选项恢复；旧键只作别名，旧工程照常打开。
- **新增**：STREAM 垄行与离散树冠成像；植被参数可写在引擎外（`classTable`）或逐像元给；Python 植被生长模块 `python/stream-growth`（作物、果园、森林、草地，整景与对接影像模拟）。
- **健壮性**：2026-12-04 全代码审阅的 25 项修复（节点级隔离、气象修补告警、产品原子写出、GPU 能力检查与回退、打开工程容错、未保存提示与三维草稿等）；安装包随带引擎运行库。
- 手册 PDF 未随本版重写；现行说明以 `docs/*.md` 为准。

## 行为变化与缺省值变化（对旧工程的影响与恢复方法）

恢复旧行为时在工程里显式写出下表“恢复写法”。键位置：三维工程在 `configuration.control.*`（`diffuseSplit` 在 `light`，`soilEmissivityModel` 在 `scene.background`，土壤方法在 Soil 材质 `params`）；STREAM 在 `temperature.energy.*`。

| 变化 | 影响的旧工程 | 结果变化（量级） | 恢复写法 |
|---|---|---|---|
| `diffuseSplit` 缺字段由 `fixed` 改为 `erbs`（2026-12-09） | 三维工程没有 `diffuseFractionMode`；STREAM 工程既没有 `diffuseSplit` 也没有 `diffuseFraction` | STREAM 006 示例：Tss −1.01 K、Rn +3.0 W m⁻²、LST −0.12 K；三维作物（VoxelEB）亮温 −0.01 K，城市 FacetEB 土柱表面温度约 −0.1 K | `"diffuseSplit": "fixed"`（比例：三维 `light.direct`，STREAM `"diffuseFraction": 0.2`）。STREAM 旧写法 `diffuseFraction` 0–1 仍读作 fixed，结果不变 |
| 三维 `soilEmissivityModel` 缺字段由 `constant` 改为 `hapke`（2026-12-09） | 没有 `heterogeneityEnabled` 的三维工程（界面存过的工程一般写了 `false`，不受影响） | 背景土壤方向发射率随角度变化，亮温 0.0x K 量级 | `"soilEmissivityModel": "constant"` |
| 三维新工程 `soilHeatMethod` 由 depth（2）改为 surface（2026-12-09） | 只影响新建工程；旧工程写了 `soilTemperatureMethod` 的照旧 | 作物示例缺省配置亮温 +0.3 K | `"soilHeatMethod": "depth"` |
| STREAM 强迫没有向下长波时由报错改为按 prata 估算并警告（2026-12-09） | 元数据没有 `longwaveDown`、也没写 `fallback` 的工程 | 原来不能运行，现在能跑（阴天 L↓ 偏低） | `"longwaveFallback": "none"`（缺长波时报错） |
| 元数据旧值 `fallback: "brutsaert"` | 写了该值的工程 | 与 2.2.0 相同（2.2.0 按 Brutsaert；12-08 曾改按 Prata，12-09 恢复按字面 Brutsaert） | 无需改；新工程写 `"longwaveFallback": "brutsaert"` |
| kB⁻¹ 由地类常数 / ln 10 改为按公式（Yang 2008 / Kanda 2007 / Brutsaert，2026-12-08） | 所有工程（裸土、城市路面、水面） | STREAM 原 kB⁻¹ = 5 的裸地白天 ra −10–15 %、夜间约 −35 % | `"heatRoughnessMethod": "constant"`（STREAM 无值时用恢复的地类常数表，三维无值用 ln 10，也可写 `"heatRoughnessKb"`）。上限由 20（报错）改为 25（夹到 25 并警告） |
| 冠层阻抗网络删除 SCOPE (LAI+1) 放大（2026-12-08） | 有植被的工程 | STREAM 006 示例改回 scope 时：Tss +3.0 K、H −17、LE −20、G +31 W m⁻²、LST +1.2 K | `"canopyResistanceNetwork": "scope"`（隐藏选项） |
| 城市 d、z0 改 Macdonald 1998（2026-12-08） | 城市工程 | 城市像元 H、G 小幅变化 | `"urbanRoughnessMethod": "ruleOfThumb"`（d = 0.7h、z0 = 0.1h；与旧的 2h/3、h/10 写法相近但不完全相同） |
| 深层土柱下边界改为零通量、3 m 17 层（2026-12-08） | 用 depth / 方法 2 的工程 | 日内影响小（3 m 深） | `"soilBottomBoundary": "fixedTemperature"`（隐藏；网格仍为 3 m 17 层，不恢复旧的 VoxelEB 1 m 8 节点或 FacetEB 12 层） |
| MOST 缺省开（2026-12-08），缺字段也按开 | 没写 `stabilityCorrection` 的三维工程 | 夜间交换、白天温度明显变化 | `"stabilityCorrection": false`（纯中性） |
| VoxelEB `stabilityCorrection = false` 改为纯中性（2026-12-09） | 依赖“取 XML 的 L”的 VoxelEB XML 工程（内置示例都不依赖） | JSON 工程不变 | `"stabilityCorrection": "prescribedL"`（隐藏） |
| 三维土壤阻抗 / 热物性缺省 Sellers / Johansen（2026-12-08） | 没写方法的三维工程 | 土壤 LE、G 变化 | Soil 材质 `"soilResistanceMethod": "constant"`、`"soilThermalMethod": "constant"` |
| Ball–Berry 叶面自洽、DOE-2 对流、Deardorff 阵风（删除 Kondo–Ishida 自由对流）、Churchill–Bernstein 枝干、水面 Charnock、Hapke K = 1.0、SPA 折射与海拔、晴空长波 Prata（2026-12-08） | 所有工程 | 白天叶温 −0.1 至 −3 K；城市表面显热交换系数降 3–8 倍、白天升温数 K 到 10 K 以上；静风午间裸土升温；VoxelEB 过程文件土壤剖面 17 层 | **不能恢复**（单一公式，未保留旧式） |
| 开 MOST 的收敛控制（2026-12-08） | 开 MOST 的 VoxelEB / FacetEB / STREAM 工程 | 原收敛节点 ≤ 0.015 K；原未收敛节点 0.2–1.2 K；STREAM 符号保护只影响少数像元（006 示例 8043 个中 4–7 个，≤ 0.05 K） | 不能恢复（收敛判据）；关 MOST 时逐位不变 |
| 缺省计算后端由 `gpu` 改为 `auto`（2026-12-05） | 新工程与缺字段工程；内置工程已改 | 无 GPU 时自动回退 lavapipe / CPU，数值不变 | `"computeBackend": "gpu"`、`"facetBackend": "gpu"` |
| STREAM 复合地形去掉 `hill` / `ridge`，冠层闭合去掉 `upgrade`，联合求解后备去掉开关（2026-12-06） | 写了这些配置的工程 | hill 亮温约 +0.1 K、ridge 约 +0.1–0.3 K（最大 1.06 K）；复合地形上的同化与反演能力取消 | 不能恢复（旧配置换算并警告） |
| FacetEB 收敛判据改用 99.9 % 分位数（2026-12-05） | FacetEB 工程 | 结果变化 ≤ 3×10⁻⁶ | 不能恢复 |
| VoxelEB 原生 CPU 路径与 GPU 对齐（2026-12-05） | 只影响 `--native-cpu` | 单元测试例光照面 315.774 → 318.358 K | 不能恢复 |
| 未旋转的基元建筑补最顶层体元（2026-12-05） | 没有 OBJ 的 Building 对象 | 补上顶层侧面 | 不能恢复 |

界面与服务端只写新键；旧键（`soilTemperatureMethod`、`vegetationTemperatureMethod`、`diffuseFractionMode`、`heterogeneityEnabled`、`rssMethod`、`thermalMethod`、STREAM `soilThermal`、`soilResistance.method`、`indoorConvection`、元数据 `longwaveDown.fallback`）打开时转换，保存后不再出现。写错的方法取值按推荐值运行并警告，不报错。

## 新增与恢复的选项（2026-12-09）

| 键 | 推荐（缺省） | 备选 | 隐藏 |
|---|---|---|---|
| `stabilityCorrection` | `true` | — | `false`、`"prescribedL"` |
| `heatRoughnessMethod`（+`heatRoughnessKb`） | `formula` | `constant`（恢复） | — |
| `urbanRoughnessMethod` | `macdonald` | `ruleOfThumb`（恢复，Grimmond & Oke 1999） | — |
| `longwaveFallback` | `prata` | `brutsaert`（恢复，Brutsaert 1975） | `swinbank`、`none` |
| `skyAngularModel` | `isotropic` | `angular`（恢复，Unsworth & Monteith 1975，半球积分归一到 L↓） | — |
| `canopyResistanceNetwork` | `ground` | — | `scope`（恢复，SCOPE (LAI+1)） |
| `soilBottomBoundary` | `zeroFlux` | — | `fixedTemperature`（恢复） |
| `soilResistanceMethod` | `sellers` | `constant` | — |
| `soilThermalMethod` | `johansen` | `constant` | — |
| `soilHeatMethod` | `surface` | `depth` | `direct` |
| `photosynthesisModel` | `collatz` | `md12`（STREAM 回退 collatz） | — |
| `diffuseSplit` | `erbs` | `fixed` | — |
| `soilEmissivityModel` | `hapke` | `constant` | 三维强度 `angularEffectStrength`（0.5） |
| `indoorHeatTransferCoefficient` | 7.69 | — | 数值隐藏 |

界面：推荐项排第一并标“推荐”；新增晴空长波、kB⁻¹ 方法（选常数时出现数值框）、城市 d/z0、天空角度 4 个备选下拉；STREAM 工作台新增“能量平衡方法”折叠块；隐藏项只在旧工程用到时出现（“旧工程设置”）；室内换热系数、Hapke 强度滑块与逐材质“方法”输入框移除。引擎把实际使用的方法写进诊断（STREAM `scene_summary.json` 的 `temperature.methodOptions`，VoxelEB / FacetEB 的 `methodOptions`）。键表与别名见《运行原理》2.3.1，公式与出处见《理论手册》7.2。

## 修复

- 开 MOST 的能量平衡收敛：显热空间判据 + 符号保护 + 自适应欠松弛；VoxelEB 括号法回退、FacetEB 冻结 1/L 阶段；新诊断字段 `bracketFallbackIterations`、`iterationLimit`、`stabilityFrozenPhase`、`stabilityUnconvergedColumns`，服务端汇总为运行清单 `diagnostics.stabilityFallbackNodes`。001-maize 作物算例 6/47 节点不收敛 → 47/47；003-urban FacetEB 5/5 不闭合 → 全部闭合。
- STREAM：1/L 判据补符号保护；RT 模式显式 erbs 由报错改为固定比例并警告；kB⁻¹ 超上限由报错改为夹取；旧元数据 `fallback: "brutsaert"` 恢复按字面计算。
- 2026-12-04 审阅的 25 项（详见“变更内容”）：三维收尾不丢结果、删除先确认、冠层相函数热点 NaN、反演面板刷新、三维 / 二维切换误同步、关窗前提示与三维草稿、验收与回归门禁对齐、节点级隔离（FacetEB / VoxelEB）、气象修补告警、量纲可疑告警、产品原子写出与文件名不覆盖、三维反演健壮化、打开工程容错、GPU 能力检查与无窗口运行、当前工程一致、基元建筑顶层、规模护栏、FacetEB 分位数判据、测试入口、VoxelEB CPU 对齐与 LBM 限幅标注、Python 跟上 C++（部分）。
- 安装包随带 VC++ 运行库与 `vulkan-1.dll`（2.2.0 安装包在没有显卡驱动或 VC++ 运行库的机器上无法运行任何计算）。

## 已知限制

- **安装包不带 Python 解释器**（按 2026-12-06 的决定：反演用的 Python 库由用户自行安装）。安装包只带 StreamStudio 的 Python 包（`resources/python/stream-packages`）；需要 Python 任务时安装 Python 并把环境变量 `STREAM_PYTHON` 指向其 `python.exe`，服务端会自动把这些包加入 `PYTHONPATH`（2026-12-09 起支持）。没有 Python 时，有引擎实现的任务改由引擎执行，其余任务提示缺 Python。打包时 `npm run stage:package` 仍会从开发机 miniconda 降级挑选运行时（自检未通过），2.3.0 打包时手工删去了解释器与 site-packages，只留 `stream-packages`。
- 引擎间的已知差异（不做的新功能）：STREAM 水体温度只取强迫（ERA5 `skt`），FacetEB / VoxelEB 只有水体能量平衡；叶片水分胁迫 `leafWaterStress` 只有 STREAM 有；STREAM 没有 MD12，选 `md12` 回退 collatz；FacetEB / VoxelEB 的 Hapke 按天底归一并以强度 0.5 混合，与 STREAM 的半球归一不等价；FacetEB / FacetRT 的面元图像没有天空像元，`skyAngularModel = angular` 不起作用（警告）。
- VoxelEB 缺 L↓ 且 `longwaveFallback = brutsaert` 时，001-maize 节点 35（傍晚转稳定、低风）用满 450 次迭代仍有 1533/3476 个单元未收敛（状态可疑，退出码 2，输出照常写出）；同节点基线 147 次、prata 216 次、swinbank 58 次。属 VoxelEB 稳定转换时段的已知脆弱点，求解器未再改。
- StreamJAX（Python）：14 个方法键与恢复的方法已同步（键名、取值、缺省与引擎相同）；开 MOST 的收敛控制（显热判据、括号法回退）未同步。镜像的已准备强迫里没有 ERA5 `stl4`，`soilBottomBoundary = fixedTemperature` 只用 `deepSoilTemperature`，没给时保持起转底温并警告；强迫元数据旧键 `variables.longwaveDown.fallback` 在 Python 侧不读，只认 `temperature.energy.longwaveFallback`；STREAM 城市能量平衡不在镜像里（`urbanRoughnessMethod`、`indoorHeatTransferCoefficient` 只读不用）。12-08 公式统一后 StreamJAX 的原生对照与黄金数据需重生成，叶片水分胁迫 β(θ) 仍未移植。
- STREAM 的 ERA5 `stl4`（固定温度下边界的底温来源）路径未实测（测试数据包没有 stl4）；旧键说明只写日志、不进 `scene_summary.json`；L↓ 由晴空估算时 `reflectedSky` 仍写 `era5-strd`。
- `tests/007-beijing-multisensor/run_all.mjs` 的缺省热物性仍为 constant（保持 reference 不变），与服务端新工程缺省 johansen 不同。
- 2.2.0 及以前记录的限制仍在：像元引擎大影像未分块；复合地形同化与反演能力已取消；三维参数反演只支持 FacetEB；LBM 松弛时间限幅只标注不改计算；三维反演未用真实引擎端到端复测。
- 手册 PDF 未重写（仍为旧版内容）。
- 内置森林示例（002-rainforest/forest，约 1640 万面元）改用 FacetRT 时，在 GPU 图构建（约 1027 万条有向边）之后长时间没有输出，两次都在单次运行上限 15 分钟时被终止、没有产品；同一示例用推荐的 VoxelEB 正常。文档记录的该组合以前约 100–140 s，是否为回退尚未定位（疑在 CPU 补采样阶段）。大场景用 FacetRT 前请先用少量节点试算。
- 小问题：EB 进度文字仍显示“温度方法：土壤按材质 0/1/2”的内部编号；VoxelRT 运行会误报 `unknown soil property name 'soilset'`（结果正常）；内置 005 MODIS ERA5 示例缺省就带“ERA5 包无海拔、跳过高程订正”和“起转只有 3 个时次”两条警告。

## 验证范围

已做（按各报告的实际记录）：

- 共用公式库：`models/engine/tests/unified/build-check.ps1`（MSVC /W4）0 失败：534 行向量、596 个值、70 个函数，最大相对差 0；Ad 检查 43 项、选项与天空归一化单元检查 111 项；常数 C++ / GLSL / TOML 一致；GLSL 用 glslc 编译通过（只检查语法和类型，GPU 数值未单独跑）。
- STREAM（tests/006 Landsat 北京 EB，8043 个陆面像元）：缺省配置相对改前只有 erbs 缺省一项变化；显式写旧值只差 4 个像元（来自符号保护，去掉保护后逐位相同）；旧键与新键写法逐位相同；14 个选项每个跑一次，退出码 0、数值合理、警告正确；tests/007 工程经服务端生成配置运行，旧键与新键逐位相同。`stream_tirt_parity_check` 2438 例 0 失败（300 项有意偏离只报告），`stream_audit_numeric_check` 通过，`stream_jacobian_check` 0 失败。
- 三维（001-maize crop_gpp_npp VoxelEB、003-urban urban_block VoxelEB / FacetEB）：旧工程原样与改前逐位相同（49/49、17/17、7/7 个输出文件）；新键写旧值逐位相同；缺省配置只因三处缺省变化而变且全部收敛；各新选项都能跑（例外见已知限制）；`tests/histream` 7 个 CPU 测试通过。开 MOST 收敛修复：crop 47/47 收敛，关 MOST 的 crop / urban_block 输出逐位不变，FacetEB GPU 与 CPU 能量路径一致闭合。
- StreamJAX（Python）：新增 `tests/test_method_options.py` 9 项通过（新键与旧键别名、无效值回退、kB⁻¹ constant、三种晴空长波、长波补齐与 none 报错、angular 半球积分等于 L↓、体素相机天空因子）；各目录 pytest 的失败 / 错误名单与改前逐条相同（多为缺原生可执行文件或旧黄金数据）；两个 io 测试因缺省改变显式写回旧取值（`soilEmissivityModel: constant`、`diffuseSplit: fixed`）。
- 界面与服务端：`npm run build:gui` 通过；4 个自检脚本通过（新工程缺省、旧工程别名、隐藏值保留、无效值回退、幂等、XML 导出、STREAM 别名、内置示例转换与保存往返、Electron 隐藏窗口检查各面板下拉）。
- 2.3.0 安装包冒烟（2026-12-09，用 electron-builder 解包目录 `release/win-unpacked`，未静默安装）：桌面程序 `--smoke-test` 退出码 0；包内服务端（node 模式，需设 `STREAM_STUDIO_RESOURCE_ROOT=<安装目录>\resources`）`/api/defaults` 返回 2.3.0；按界面接口顺序运行：内置 urban_block VoxelRT、crop_gpp_npp VoxelEB（47/47 节点收敛）/ FacetEB / FacetRT 均 completed，forest VoxelEB 为 non_converged（节点 38 有 3.8% 单元未收敛，结果保留，属设计行为）；影像 MODIS-LSCT、Landsat-LSCT（2.2.0 外部案例）与内置 005 MODIS ERA5 EB 整景（17240/17241 像元收敛）完成；含旧键的工程打开时转成新键，旧键原样提交也能跑；2.2.0 外部三维案例 Grassland-Pine（VoxelEB）、Beijing-Urban（VoxelRT）打开并跑完。包内引擎与构建产物 SHA256 相同（`d0b3229e…`）。
- 12-05 / 12-06 两批修复的验证见“变更内容”（当时与 2.2.0 引擎的回归对比，`tools/regression` 指定算例通过）。

没做：

- 2.3.0 安装包的真实（静默）安装、覆盖 2.2.0 升级与卸载。
- 干净环境（无显卡驱动、无 VC++ 运行库的虚拟机）安装与 2.2.0 → 2.3.0 升级。
- 12-08 / 12-09 之后的全量回归（`tools/regression` 全部算例）与全部测试入口；回归基线需按新物理重生成。
- SCOPE 对比、科学精度验证。
- VoxelRT / FacetRT 的天空角度选项单独运行（VoxelRT 天空项与 VoxelEB 同一着色器，只做了编译）；RayTracing 求解器打包后运行；真实安装 / 卸载与界面点击；ERA5 `stl4` 路径；城市街谷 + 开 MOST 的括号法分支；VoxelEB 局地闭合模式。
- JAX 分支的共用库新函数与 StreamJAX 方法选项未在 JAX 环境实测（本机无 JAX，只跑了 numpy 路径与 pytest 的非 JAX 部分）。

## 变更内容

### 方法选项恢复与键名统一（2026-12-09，引擎 + 共用库 + 界面 + 服务端；**三处缺省变化会改变旧工程结果**）

- 依据：用户规则“同一参数各模块同值；主流上确有不同方法的保留为明确选项，各引擎同一键名、取值、缺省；推荐 / 备选 / 隐藏三层；出错降级不中止；旧键只作别名”。14 个方法键在 STREAM、FacetEB/FacetRT、VoxelEB/VoxelRT 与 StreamJAX 统一：`stabilityCorrection`、`heatRoughnessMethod`(+`heatRoughnessKb`)、`urbanRoughnessMethod`、`longwaveFallback`、`skyAngularModel`、`canopyResistanceNetwork`、`soilBottomBoundary`、`soilResistanceMethod`、`soilThermalMethod`、`soilHeatMethod`、`photosynthesisModel`、`diffuseSplit`、`soilEmissivityModel`、`indoorHeatTransferCoefficient`。键表、取值与旧键别名见《运行原理》2.3.1、《用户手册》5.2“方法选项”。
- 共用库：`unified_exchange.h` / `.glsl` / `.py` 新增方法编码（C++ enum = GLSL `UE_*` = Python `OPTIONS`）与解析函数 `parseOption` / `parseOptionByKey` / `parse_option`（规范名正常；大小写不同或旧别名照常用并提示；未知值回退推荐值并警告），以及恢复方法的公式函数。现有函数与旧测试向量不变。
- 恢复为选项的 6 个方法（2026-12-08 公式统一时删除）：Brutsaert 1975 晴空长波（`longwaveFallback = brutsaert`，备选；旧元数据 `fallback: "brutsaert"` 恢复按字面计算）；kB⁻¹ 常数（`heatRoughnessMethod = constant`，备选；三维无值 ln 10，STREAM 恢复地类常数表 `classes.json` `heatRoughnessKbConstant`；上限统一 25，超出夹到 25 并警告）；城市经验比例 Grimmond & Oke 1999 d = 0.7h、z0 = 0.1h（`urbanRoughnessMethod = ruleOfThumb`，备选）；天空角分布 Unsworth & Monteith 1975，半球积分归一到 L↓（`skyAngularModel = angular`，备选，只影响方向成像）；SCOPE (LAI+1) 阻抗网络（`canopyResistanceNetwork = scope`，隐藏）；土柱固定温度下边界（`soilBottomBoundary = fixedTemperature`，隐藏，只对 depth；STREAM 取 `deepSoilTemperature` → ERA5 `stl4` → 初值）。
- **缺省变化**：三维新工程 `soilHeatMethod` 由 depth（2）改为 surface；`diffuseSplit` 缺字段由 fixed 改为 erbs（三维与 STREAM）；三维 `soilEmissivityModel` 缺字段由 constant 改为 hapke。STREAM 强迫缺向下长波时，原来没写 `fallback` 即报错，现在按 prata 估算并警告。
- 其他：STREAM `stabilityCorrection = false` 为纯中性；VoxelEB `false` 也为纯中性，取 XML 的 L 只在 `"prescribedL"`（JSON 工程的 L 恒为 0，示例结果不变）；STREAM `md12` 回退 collatz 并警告；STREAM RT 显式要求 erbs 改为固定比例并警告（原报错）；STREAM 1/L 判据补符号保护（与三维一致）；引擎把实际使用的方法写进诊断（STREAM `temperature.methodOptions`、VoxelEB/FacetEB `methodOptions`）。
- 界面与服务端：只写新键；打开旧工程、统一工程、旧 XML 时转换旧键（幂等）；推荐项排第一并标“推荐”，隐藏项只在旧工程用到时显示为“旧工程设置”；新增 4 个备选下拉（晴空长波、kB⁻¹ 方法与常数框、城市 d/z0、天空角度），STREAM 工作台新增“能量平衡方法”折叠块；室内换热系数、Hapke 强度滑块、逐材质“方法”输入框移除；元数据编辑器不再写 `longwaveDown.fallback`；运行清单新增 `diagnostics.stabilityFallbackNodes`，VoxelEB 运行质量去掉硬写的“/50”。
- 已知差异（不做的新功能）：STREAM 只有强迫水温、三维只有水体能量平衡；叶片水分胁迫 `leafWaterStress` 只有 STREAM；STREAM 无 MD12；三维 Hapke 按天底归一加强度 0.5，与 STREAM 半球归一不等价（强度缺省保留 0.5）。
- 验证：共用库 `build-check.ps1` 534 行向量 / 43 项 Ad / 111 项选项与归一化单元检查 0 失败，GLSL 编译通过；STREAM（tests/006 Landsat 北京 8043 像元）缺省配置相对改前只有 erbs 缺省一项变化，显式写旧值只差 4 个像元（来自符号保护，去掉保护后逐位一致），旧键与新键写法逐位一致，每个新选项都能跑、数值合理，TiRT 对照 2438 例 0 失败、`stream_jacobian_check` 0 失败；三维（001-maize crop_gpp_npp、003-urban urban_block 的 VoxelEB / FacetEB）旧工程原样与改前逐位相同，新键写旧值逐位相同，各新选项都能跑，`tests/histream` 7 个 CPU 测试通过；界面 `npm run build:gui` 通过、4 个自检脚本通过。例外：缺 L↓ 用 brutsaert 时 001-maize 节点 35 用满 450 次未完全收敛（1533/3476 单元，状态可疑，输出照常写出）。未验证：ERA5 `stl4` 路径（数据包没有）、VoxelRT/FacetRT 单独运行、JAX 环境。各部分报告：`scratch/param-audit/options-{lib,st,hs,gui,py}-report.md`（仓库外）。

### 开 MOST 后的能量平衡收敛修复（2026-12-08，VoxelEB / FacetEB；只改收敛控制，关 MOST 结果逐位不变）

- 问题：公式统一后开 MOST 时，001-maize crop_gpp_npp（VoxelEB）47 个节点中 6 个未收敛（4、32、33、35、37、38），003-urban urban_block FacetEB 5/5 节点未闭合。原因：低风时 1/L 在稳定 / 不稳定两支间做极限环振荡（固定 0.5 欠松弛），w* 在 H → 0 处斜率无穷形成正反馈；FacetEB 街道树柱的 1/L 每轮都在变。
- 修改（三引擎同一思路）：1/L 用显热空间判据（|H − H(1/L)| ≤ 1 W m⁻²）加符号保护（sign(1/L)·H ≤ ΔH/4 或 |ζ| ≤ 0.1）；自适应欠松弛（变号减半、下限 0.02，同号 ×1.1、上限 0.5）；已收敛的柱/场景不再移动 1/L。VoxelEB 50 轮未闭合时括号法回退（冻结 1/L 闭合温度，再扩展 + 二分，最多再 8 × 50 轮）；FacetEB 开 MOST 时迭代上限 2 × `couplingIterations`，超出原预算冻结 1/L 只闭合温度。CPU 回退路径同判据。
- 新诊断字段（只在开 MOST 时）：VoxelEB `stability.bracketFallbackIterations`、`stability.convergence`；FacetEB 节点 `iterationLimit`、`stabilityFrozenPhase`、`stabilityUnconvergedColumns`。迭代数可超过 50 / 60，判断预算用完看这些字段（服务端已改，见上一条）。
- 结果：crop 开 MOST 47/47 收敛（最多 234 次迭代），原收敛节点亮温差 ≤ 0.015 K，原未收敛节点变化 0.2–1.2 K（更接近关 MOST 的结果）；urban_block FacetEB 开 MOST GPU 与 CPU 能量路径都 5/5 闭合；关 MOST 的 crop（239 个文件）、urban_block VoxelEB（44）、FacetEB GPU / CPU（各 28）逐位相同；`cpu_voxel_soil_test` 新增 153 个低风开 MOST 用例全部闭合。未覆盖：VoxelEB 局地闭合、城市街谷 + 开 MOST 的括号法分支；Python 镜像未同步。报告 `scratch/param-audit/formula-ve-conv-report.md`（仓库外）。

### 公式统一：同一物理关系在 STREAM、FacetEB、VoxelEB 只保留一种做法（2026-12-08，引擎 + Python + 界面；**结果会变**）

（2026-12-09 补注：下文“删除”的 Brutsaert 回退、kB⁻¹ 地类常数与 ln 10、(LAI+1) 网络、城市经验比例、天空角度项（改为 Unsworth–Monteith 归一化，原程序化式不恢复）、固定温度下边界已作为方法选项恢复，缺省仍为下文的统一做法；新键 `rssMethod`/`thermalMethod`、`indoorConvection` 已改名为 `soilResistanceMethod`/`soilThermalMethod`、`indoorHeatTransferCoefficient`，旧名作别名，见上一条。）

- 三个引擎与 StreamJAX 改为调用同一共用公式库（C++ `shared/physics/unified_exchange.h`、GLSL `unified_exchange.glsl`、Python `streamjax/physics/unified_exchange.py`，测试向量逐值比对）。公式与文献出处见《理论手册》7.2“统一交换公式”。
- 主要变化：稳定度 ζ 一律夹 [−5, 1]、MOST 缺省开；Deardorff 阵风 w* 替代 Kondo–Ishida 地面自由对流；裸土/城市/水面 kB⁻¹ 改为 Yang 2008 / Kanda 2007 / Brutsaert 公式（删除地类常数与 ln 10 缺省）；冠层阻抗网络删除 (LAI+1)；城市 d、z0 用 Macdonald 1998；墙、屋面、物体、车辆、船体对流用 DOE-2（删除 5.8 + 4.1√U、8.3 + 4.1U、Rowley 11.8 + 4.2U），枝干用 Churchill–Bernstein，路面对数律 + Kanda；水面 Charnock + Brutsaert；晴空长波回退 Prata 1996 / Swinbank，天空温度一律 (L↓/σ)^¼（删除 Brutsaert 回退、固定 250 K、VoxelEB 缺 Rli 报错与天空角度项）；湿土 soilwat 唯一实现；Ball–Berry 叶面湿度/CO₂ 自洽（40 次、1e-6 ppm）；Sellers rss（删除 θ < 0.03 截断与 θref/θ 缩放）与凝露旁路；Johansen 热物性（水热容 4.186e6）；深层土柱 3 m、17 层、零通量（VoxelEB 原 1 m、8 层）；墙体室内 h_in 7.69（ISO 6946）；SPA 唯一一份、折射、海拔 0 m 或工程值；Hapke 热红外 K = 1.0。
- 新键：三维工程土壤 `rssMethod`/`thermalMethod`、物体 `roughnessMultiplier`（DOE-2 R_f）、`urbanAerodynamics.planAreaIndex/frontalAreaIndex`、`control.heatRoughnessKb`、FacetEB `meteo.elevation`；STREAM 城市 `indoorConvection`。界面：新建工程与缺字段的旧工程都开 MOST；材质编辑增加土壤阻抗/热物性方法下拉框与 DOE-2 R_f；TEB 街谷可填 λp、λf；天空温度说明改为“仅无气象的 RT 模式使用”。
- 结果变化提示（详见《用户手册》5.2“公式统一（2026-12-08）”）：白天叶温降 0.1–3 K；城市表面显热交换系数降 3–8 倍、白天升温数 K；静风午间裸土升温；VoxelEB 过程文件土壤剖面 17 层（记录 27 个 float），温度缓冲显存约 ×2.1。引擎重建后需重生成 StreamJAX 原生对照数据与黄金数据。
- 验证：共用库测试向量（C++ / GLSL / Python 逐值，0 失败）；TiRT 对照 2438 例 0 失败（300 项为有意偏离、只报告）；`stream_jacobian_check` 0 失败；三维 28 个着色器 glslc 编译通过、`cpu_voxel_soil_test` / `cpu_voxel_fluid_test` 通过；Python 冒烟 44 项通过，StreamJAX pytest 与旧引擎黄金数据 / 原生结果比对的用例失败（物理改了，需重生成），另有环境类错误（缺 `c++`、源码哈希守卫）。当时各代理没有跑整景 GPU 算例，整景运行见上一条收敛修复与 12-09 方法选项的验证。
- 各部分改动清单：`scratch/param-audit/formula-{lib,st,hs,py,docs}-report.md`（仓库外）。

### STREAM 影像引擎：植被参数可按地类写在引擎外，或按栅格逐像元给（2026-12-08，引擎 + 服务端；界面暂无入口）

- **按地类、写在引擎外**：工程的 `classTable`（文件路径或 `{file, entries}`）给出用户地类参数，格式同 `classes.json`、只写要改的地类与字段，引擎按地类码深度合并到内置表。改参数不必改引擎。
- **按栅格逐像元**：`surface.cab`、`cw`、`cdm`、`leafN`、`vcmax`、`vegetationHeight`（常数或栅格，NaN 按地类）。叶片参数量化去重后算 PROSPECT，用于光学成像与能量平衡短波；Vcmax 与植被高度用于能量平衡。
- 健壮优先：读不到的文件、不可用的条目、越界值逐项跳过或截断并标注；`scene_summary.json` 新增 `vegetationParameters`。不给这些键时结果与以前逐位相同（北京 Landsat 工程已核对）。反演与同化（含 StreamJAX）仍按内置地类参数。

### 新增 STREAM 植被生长模块：作物、果园、森林、草地分支，整景入口与对接影像模拟（2026-12-08，Python 任务；不改引擎与界面）

- 新包 `python/stream-growth`（`streamgrowth`），自有实现，三个任务：
  - `growth.crop`（作物分支）：WOFOST 式物候（积温、日长、春化）与按发育期的分配，光能利用率驱动的干物质生产，开花后茎储备转运，储藏器官转化效率，LINTUL 式叶片衰老，根区水桶（FAO-56 参考蒸散；雨养、自动灌溉、定时灌溉、水田）。逐日输出发育期、生育期、绿叶 / 枯叶 LAI、茎 / 穗面积、株高、根区含水量、水分胁迫、器官干重、产量（棉花另报皮棉），以及引擎用的 Cab、Vcmax25、Cdm、Cw、PROSPECT N。按典型农时与产量量级标定：冬 / 春小麦、夏 / 春玉米、单季稻 / 东北粳稻 / 双季早晚稻、春 / 夏大豆、新疆膜下滴灌棉花；其他作物用通用 C3 / C4 参数并标注。点模式输出 CSV 与 `stream_states.json`；给了栅格输入时逐像元计算，按输出日期写多波段 GeoTIFF（100 万像元一季约 100 s）。
  - `growth.orchard`（果园分支）：多年生果树，木质结构按经营水平给定，冠层与果实逐年循环；积温物候与采收窗口，落叶果树按日长 / 霜冻落叶，常绿果树春梢更替；成行树冠截获；与作物分支共用根区水桶。苹果（黄土高原）、柑橘（赣南脐橙）已标定；点模式与栅格模式。
  - `growth.forest`（森林分支，3-PG）：与 r3PG 逐月对照一致（除材积外相对差 ≤ 1×10⁻⁸）；国内树种杉木、马尾松、桉树（尾巨桉）、杨树（欧美杨）、栎类（蒙古栎）按典型生长量级标定，功能型缺省改为国内树种；新增 `startYear` / `endYear`（如只跑一个轮伐期）。核心逐像元向量化（与原逐点实现相对差 ≤ 1.2×10⁻¹²），新增栅格模式（林龄、株数、胸径、LAI、肥力、可用水、树种编号图等栅格输入；100 万像元 23 年约 150 s）；月末状态按日插值输出，土壤水分换成与作物同口径的体积含水量。
  - 三个分支的输出对齐：`stream_states.json` 改为 schemaVersion 3，逐日、共用一套字段（LAI、枯叶 LAI、冠层高、覆盖度、土壤水分、水分胁迫、物候、Cab、Vcmax25、Cdm、Cw、N）；作物新增覆盖度（1 − e^(−0.5·GAI)），果园栅格新增覆盖度与树高；原有数值不变。
  - `growth.grass`（草地分支，新增）：多年生草本与灌丛，积温返青、日长 / 霜冻枯黄、储藏库、立枯物、放牧与刈割；典型草原、高寒草甸、灌丛、湿地、城市草坪已标定。
  - `growth.scene`（整景，新增）：按土地覆盖（缺省 IGBP，`classMap` 可改，作物可写轮作）把像元分派到四个分支，按输出日期写统一字段的 GeoTIFF。
  - `growth.stream`（对接影像模拟，新增）：读 STREAM 影像工程，按其地表类型栅格与过境日期生成 LAI、根区土壤水分与逐像元植被参数（Cab、Cw、Cdm、Vcmax25、植被高度）栅格，并写出新的影像工程（EB 土壤水分来源改为用户栅格，可带地类参数文件）；北京 Landsat 300 m 工程已用引擎实际跑通。
  - 落叶树（森林分支）的展叶、落叶改为按积温与日长逐日计算（有逐日气象时），只影响输出的叶量与物候阶段。
- 同日最早接入的 WOFOST（经 PCSE）+ SAFY 降级方案已撤下：PCSE 只在代码里核对物候实现（同一套物候参数下出苗、开花、成熟日期差 1–3 天），SAFY 并入作物分支。不依赖 PCSE（EUPL）与 WOFOST 参数文件，安装包里能跑。
- 暂无界面；三维场景（器官级植株、树冠）与生长状态的对接、逐像元 Cab / Vcmax 进引擎是后续工作。测试工程 `tests/008-growth`（28 个请求，14 个站点的 NASA POWER 气象）。`summary.json` 现在能写日期类型的结果字段。详见 [Python 任务](python-tasks.md) 3.6 节。

### 神经代理目录改名为 python/stream-sim（2026-12-06，仅目录与文字；代码逻辑不变）

- `python/stream-proxy/` 改名为 `python/stream-sim/`，统称“StreamSim 神经代理”，按求解器和场景分版本扩展；现有的 FacetEB `feb_crop` 场景级类别均值代理是其中一个版本。
- 同步修改引用：README、AGENTS.md、各文档、StreamJAX 的 `hsml_reference.py` 与模块注册表、界面“原生物理与研究工具”说明及其英文翻译（原英文条目的中文原文已与界面不一致，一并改正）。包内模块名 `hsml`、模型文件名 `surrogate.pt` / `surrogate.json` 与 NPZ 格式标识 `streamjax.hsml.v1` 不变，已训练的模型和导出文件照常可用。
- `python/stream-sim/README.md` 第 0 步原用的 `tools/regression/prepare.mjs` 已随回归工具删除，改为写明冻结输入的来源（`tests/001-maize/crop_gpp_npp`、eFacetEB、气象节点 23–25）与取回该脚本的提交。

### 垄行与离散树冠的光学、热红外成像（2026-12-06，像元引擎；不给结构参数时结果逐位不变）

- 背景：像元引擎只实现了 TiRT 的均质冠层。地类表或配置里写了垄行、树冠参数时只打警告，按均质冠层算。这是把 TiRT 全部场景移植进引擎的第一批（T1：平地垄行、树冠，standard 闭合）。
- 新增 `models/engine/shared/imaging/physics/structured_canopy.h/.cpp`：垄行与树冠的方向间隙率、四组分比例、节点辐射度多次散射（垄行 3 个节点，树冠 2 个节点）、热红外有效发射率权重和方向反射率。对应 TiRT 的 `canopy_closure`、`row_closure`、`crown_parametric`、`node_radiosity`、`gap`、`hotspot`。
- 接入：`classes.json` 的地类条目（`structure` / `rows` / `crown`，或旧的 `treeStand`、`canopyHeight`、`crownShape`）和运行配置的 `surface.canopyStructure`（及 `rows`、`cropRows`、`crown`）现在被读取并使用；服务端 `server/stream/config.mjs` 把这些键转给引擎。平地像元的光学各波段与热红外（CPU 与 Vulkan 两条路径）按结构计算。参数说明见 `models/engine/docs/stream.md`“冠层结构”。界面没有入口。
- 范围之外的情形降级并标注，不中止：地形场景下的结构、不是植被的地类、参数不可用的条目按均质冠层处理；能量平衡仍按均质冠层求组分温度；反演与同化的观测算子仍是均质冠层。这些都写进 `scene_summary.json` 的 `warnings`，`canopyStructure` 块列出实际使用的地类、参数和像元数。
- 核验：
  - 与 TiRT 对照：`tools/tirt-parity/generate_t1.py` 用 TiRT 的 Python 代码生成 1360 个算例，`stream_tirt_parity_check` 比对四组分比例、有效发射率权重、方向反射率和多次散射项，最大差 4e-14，0 项超出 1e-9 的容差。引擎原有的均质冠层实现也在其中，与当前 TiRT 一致。
  - 回归：北京 300 m 算例（`tests/007-beijing-multisensor`，能量平衡）不给结构参数时，新引擎与已部署引擎的全部产品逐位相同。
  - 整景试算：同一算例给农田垄行、森林树冠，观测天顶角 30°，118,570 个像元按结构成像，耗时 0.7 s（均质 0.6 s）；未给结构的地类结果不变；Vulkan 路径与 CPU 路径的亮温差小于 1e-4 K。
  - 降级路径：能量平衡加结构、单一坡加结构、参数错误的条目、地类表里的垄行，四种情形都正常跑完并给出对应的警告。
  - 新增 `tools/test-stream-canopy-structure.mjs`（服务端转发）。
- 未做：新引擎只在单独的目录里构建和试算，`models/bin_x64` 里界面使用的引擎没有重新构建。垄行、树冠的能量平衡，地形上的垄行、树冠，城市是后续批次（同日已完成，见 `models/engine/docs/stream.md`）；upgrade 闭合级别按下一条的原则不放进引擎。

### 像元引擎按“每项能力只放一个参考实现”精简（2026-12-06，像元引擎与服务端；保留的场景结果逐位不变）

- 原则：StreamStudio 是业务产品，每项能力只放一个参考实现，不放并列版本；多版本对比在 TIRT / LS4T 里做。
- 冠层闭合只留 standard：去掉 upgrade 级别（`physics/canopy_upgrade.cpp`、`surface.canopyClosure`、结构条目与地类表的 `closure`、对照文件 `tirt_parity_t6.txt` 与 `generate_t6.py`）。
- 能量平衡联合求解后备没有开关：固定为只对主求解未闭合的像元/时次启用（原 `energy.jointSolver` 的 `auto`），去掉 `true` / `false`；`scene_summary.json` 的 `jointSolverPixels` / `jointSolverNodes` 保留。
- 复合地形只留统计锥群 `cones`：去掉山包 `hill` 与山脊 `ridge`（配置解析、短波强迫的两个分支、热红外与光学的子面元枚举、同化与反演里对应的算子）。
- 旧配置不报错（健壮优先）：`canopyClosure`、`closure`、`jointSolver` 忽略并各写一条 warning；`hill` 换算成等价锥群（同坡度、同锥底覆盖度），`ridge` 按同坡度、同覆盖度的锥群近似，栅格参数取有效像元平均，缺参数按平地，都写 warning。规则见 `models/engine/docs/stream.md`“旧配置 hill / ridge 的换算”。
- 能力变化：锥群没有可求导的观测算子，同化与反演按平地处理并警告；去掉 hill / ridge 后**复合地形上的同化与反演能力不再有**（单一坡、DEM 面元不受影响）。
- 旧工程重算的变化（北京 300 m 算例）：hill（25°、覆盖 0.4）亮温平均 +0.10 K（RT）/ +0.13 K（EB，最大 0.32 K），EB 的 Rn +27 W m⁻²；ridge（30°、覆盖 0.5）亮温 +0.12 K / +0.34 K（最大 1.06 K），Rn +73 W m⁻²；原写 upgrade 的工程近红外反射率 −0.005～−0.008、亮温最大 0.31 K；原写 `jointSolver: false` 的工程只有用到后备的 29,722 个像元变化（亮温最大 0.17 K）。
- 核验：与 TIRT 对照 2438 个算例（T1–T5、T3b）0 项超差；北京算例的平地、单一坡、DEM 面元、垄行/树冠、城市、统计锥群共 21 组（RT 与 EB），新引擎与精简前的引擎全部产品逐位相同，锥群另与 T3b 的存档结果逐位相同；旧的 hill、ridge、upgrade、jointSolver 配置都能跑完并带 warning；`tools/run-all-tests.mjs` 49 通过、0 失败、1 跳过。界面没有这些选项的入口，不需要重建。`python/stream-jax` 里的 hill / ridge 没有动。

修复依据：2026-12-04 全代码审阅（审阅报告在项目外 `C:\work\streamsim\review_20261204\`），按推荐顺序逐项修改。

### 安装包随带引擎运行库（2026-12-05，打包；不改引擎与数值）

- 问题：2.2.0 安装包里的 `stream-engine.exe` 静态导入 `vulkan-1.dll`、`vcruntime140.dll`、`vcruntime140_1.dll`、`msvcp140.dll`、`msvcp140_2.dll`、`vcomp140.dll`，`opencv_core2.dll` 还导入 `concrt140.dll`，`resources/engine/` 里都没有。开发机 System32 恰好都有，所以冒烟通过；没装显卡驱动（虚拟机、云桌面、服务器）或没装 VC++ 运行库的机器上，界面能开，但任何运行（含纯 CPU 的影像运行和随包的 lavapipe）都以“找不到 DLL”结束。
- 修改：`npm run stage:package`（`tools/stage-package-assets.mjs`）新增一步，读引擎目录每个 exe/dll 的导入表（新模块 `tools/pe-imports.mjs`），把既不随引擎、也不是 Windows 自带的 DLL 复制到 `.packaging/engine-runtime/`，`electron-builder.yml` 把它并入 `<resources>/engine`。来源：VC++ 运行库取 Visual Studio 可再发行目录的最高版本（`STREAM_VC_REDIST_DIR` 可指定），`vulkan-1.dll` 依次取 `STREAM_VULKAN_LOADER`、`%VULKAN_SDK%\Bin`、`System32`。找不到来源或出现未知的导入时中止打包并列出缺哪个、被谁引用，不再产出缺件的安装包。清单写在 `engine/runtime-redist.txt`。
- 核验：本机整理出 7 个 DLL；把 2.2.0 安装包的 `engine/` 目录复制到临时目录并放入这 7 个文件后运行 `stream-engine.exe --list-devices`，进程加载的是目录内的 7 个 DLL（不是 System32 的），GPU 与 lavapipe 均枚举正常；人为让 VC++ 来源为空时打包中止并列出缺失项；新增 `tools/test-pe-imports.mjs` 进 `npm test`。**尚未在没有显卡驱动、没有 VC++ 运行库的干净虚拟机上安装验证**，下次正式打包前需要做一次。

### 三维运行收尾不再丢结果（2026-12-05，服务端；不改引擎与数值）

- 面元出图失败不再删除结果：FacetRT（及不逐节点出图的 FacetEB）算完后若出图失败（出图线程起不来、超时、改名被占用等），原来 `finally` 会删掉引擎刚写出的面元结果，整轮判失败。现在只要面元结果可读，就保留它（清单 `retainedFacetResult` 记录文件名，可在三维结果中查看），运行状态按引擎结果判定，出图失败作为 `warnings` 提示；面元结果本身不可读时仍判失败。
- FacetEB 逐节点出图：某个节点出图失败不再发 `FACET_ERROR` 中止整轮，而是记警告、照常回 `FACET_ACK`，该节点的 `.facet_steps/energy_T=*.bin` 与面元几何一起保留，后续节点继续计算（清单 `failedImageNodes` 计数）。只有协议异常和出图超时仍中止。
- 附带步骤只警告：每节点写运行清单、统计表 `result_statistics_*.csv`（例如运行中被 Excel 打开）、删除节点临时文件、清理临时面元结果失败，都不再让运行失败；“冻结输入在运行后被修改”改为警告（`runWarnings`），不再拒绝出图，且冻结资源只比较修改时间与大小（不含 ctime）。
- 最终清单写失败时仍发 `closed` 事件，界面不会停在“运行中”。
- 清单、统计表、TIFF 发布的改名遇 `EPERM/EBUSY/EACCES`（杀毒软件、同步盘短暂占用）时短暂重试（新模块 `server/fs-retry.mjs`，最多约 1.5 s）。
- 核验：`tools/test-histream-run-diagnostics.mjs` 新增两例（引擎算完后出图失败保留结果；两个节点出图都失败时握手仍回 ACK、几何保留），这两例在改动前的代码上失败、改动后通过；`npm test` 全部通过。

### 删除操作先确认（2026-12-05，仅界面）

- 结果对话框“删除所有结果”与对象卡片“删除”原来一次点击即生效（前者删除输出目录全部 TIFF 与统计表或全部三维输出，后者移除对象并立即保存工程），且没有撤销。现在都先弹确认框，写明删除范围或对象名。

### 冠层相函数热点几何不再产生 NaN（2026-12-05，共享着色器；数值在舍入误差内不变）

- `shared/shader/histream/functions.glsl` 的球形叶散射相函数（未指定 LIDF 时的缺省路径，VoxelRT / VoxelEB 的单次散射与成像都会用到）原来由 `acos(y)`、`atan2` 重建球面坐标再用球面三角公式求散射角余弦，浮点舍入会让它略大于 1；观测方向与太阳方向重合或相反（热点、逆热点）时 `acos` 得 NaN。改为两单位向量点积并钳位到 [-1, 1]，`sin a` 由 `sqrt(1 − cos²a)` 求得；同文件另一个同类函数一并修改。
- 核验：主机端双精度模拟 20 万组方向，旧公式在重合/相反方向上约 2% 得 NaN，新公式 0 个，其余方向两者差 ≤ 1.2e-14；重新构建引擎（48 个着色器，0 个过期）后用 `tools/regression` 跑 `vrt_urban`、`vrt_forest`、`vrt_forest_g03`、`vrt_urban_multiview`，与 2.2.0 安装包引擎相比所有 TIFF 波段均值的最大相对变化 1.2e-8。另把 `vrt_forest` 的观测方向设在热点与逆热点各跑一次，新旧引擎都没有出现 NaN（这两个设置没有复现原问题，修复依据是公式本身与上面的模拟）。

### 三维参数反演面板再次进入时正常刷新（2026-12-05，仅界面）

- `facet-inversion-panel.js` 在面板已渲染后再次进入时，调用的是本次调用里尚未初始化的 `$`、`timer`（暂时性死区），每次都以未处理的 `ReferenceError` 结束，“回到面板时刷新状态”不生效。改为调用第一次渲染时登记的刷新函数。新增 `tools/test-facet-inversion-panel.mjs`（改动前失败、改动后通过）。

### 三维 / 二维切换不再把整个工程的经纬度、观测角当成改动推给另一侧（2026-12-05，仅前端逻辑）

- 共用信息（纬度、经度、时区、观测天顶角、观测方位角）按“自上次同步以来改过”才推给另一侧，但“上次同步”的快照只在启动时取自缺省配置，打开工程后不更新：启动后什么都不改按 F7，就会把三维工程的五个值写进二维工程（反方向会改三维的太阳几何与观测方向）。现在打开或新建三维、二维工程后都把该侧快照重置为刚载入的值，只有真正的编辑才会被同步。
- 二维工作台尚未渲染时接收同步会抛 `TypeError`（值已写入，主界面却记成“同步失败”），一并修正。新增 `tools/test-stream-workspace-shared.mjs`（改动前失败、改动后通过）。

### 三维工程关窗、重新载入前提示未保存修改（2026-12-05，界面与桌面壳）

- 原来只有打开其他工程、新建工程、打开示例时确认；关闭窗口、Ctrl+R 重新载入、浏览器里刷新页面会静默丢掉三维工程的未保存修改（二维工作台有草稿，三维没有）。现在页面注册 `beforeunload`；桌面版在 `will-prevent-unload` 弹中文确认框（“放弃修改并继续 / 取消”），从菜单退出程序时也先关窗口走同一确认，取消则窗口与本地服务都保持原样。本地服务崩溃后自动重启需要重新载入页面，此时不再询问（旧服务已无法保存）——这种情况下三维未保存修改仍会丢失，要彻底解决需要三维草稿（审阅清单第 19 项）。
- 核验：桌面冒烟测试（`electron . --smoke-test`）通过；确认框本身需要人工操作，未做自动化验证。

### 验收与回归门禁判据与“健壮优先”对齐（2026-12-05，工具）

- `tools/acceptance/run-acceptance.mjs`：三维项原来只要求有 TIFF，引擎中途崩溃但保留了部分节点 TIFF 的 `failed` 运行（以及 `timeout`、`stopped`）会被记成“通过（带标注）”，与 README 判据相反。现在还要求终态是 `completed / non_converged / convergence_aborted / audit_mismatch` 之一。
- `tools/regression/run.mjs` 与 `compare.py`：退出码 2（未收敛但保留结果）原来被当作失败，`compare.py --tolerance` 不比较这些算例的数值且必然失败，全量回归只能不带门禁跑。现在 0 与 2 都视为正常结束并比较数值，两边退出码不同只作提示。`tools/test-regression-run.mjs` 新增退出码 2（成功）与 3（失败）两例；`compare.py` 用一对退出码均为 2 的假算例手工核对 `--tolerance 1e-4` 通过。

---

以下为第二批（审阅清单第 9–17 项，2026-12-05）。引擎已重新构建（48 个着色器，0 个过期）。**数值核验**：`tools/regression` 的 `veb_urban`、`veb_forest`、`veb_urban_night`、`feb_urban`、`feb_crop`、`frt_crop`、`rt_urban`、`vrt_urban` 与 2.2.0 安装包引擎对比，`compare.py --tolerance 1e-4` 通过，所有比较量的最大相对变化为 0（逐位相同）；影像 PixelEB / PixelRT 正向（`tools/acceptance` 的 `px-eb-fwd`、`px-rt-fwd`）通过，真实 ERA5 输入没有触发新的量级告警。即：正常输入下数值不变，变化只在出错与可疑输入的路径上。

### 缺省计算后端改为“自动”，并报告实际用了哪个后端（第 9 项）

- 新工程与缺字段/非法值的工程，`control.computeBackend` 与 `control.facetBackend` 缺省由 `gpu` 改为 `auto`（`project-schema.js`；引擎侧 `fileio_json.cpp`、`engine.cpp`、`structs.h`、`facet_backend.h` 的缺省同步）；`tests/` 下 20 个内置工程里显式写着 `gpu` 的改为 `auto`。`auto` 优先用 GPU：Voxel/RayTracing 没有合格 GPU 时回退 Mesa lavapipe，GPU 序号越界时改用 GPU 0；Facet 的 GPU 初始化失败时回退 CPU 栅格，GPU 能量平衡资源建不起来（显存不足等）时保留 GPU 辐射、改用 CPU 能量平衡（原先能量资源创建失败会让整个 GPU 后端失败）。显式选 `gpu` 时行为不变（不回退，直接报错）。
- 引擎在设备选好后打印一行 `STREAM_ENGINE_BACKEND`（请求、实际 GPU/CPU、设备名、Facet 的辐射/能量分别在哪、回退原因）；服务端（新模块 `server/engine-backend.mjs`）写进运行清单与 `closed` 事件的 `computeDevice`，发生回退时在 `runWarnings` 首条提示“计算后端已自动回退，本次实际使用 …”，界面日志显示实际后端。
- 核验：新增 `test-histream-run-diagnostics.mjs` 一例（假引擎报告回退 → 清单与提示正确）；本机实跑 FacetEB 输出 `{"requested":"auto","kind":"gpu","radiation":"gpu","energy":"gpu"}`。没有在无 GPU 的机器上验证回退路径。

### FacetEB 节点级隔离（第 10 项）

- 节点循环原来没有任何隔离：任一节点出错（或服务端回复 `FACET_ERROR`、握手中断）整次运行以退出码 1 结束，最终汇总 `faceteb.json` 不写。现在：出错的节点停下后续计算，照常用最后一个已提交节点写出汇总与运行索引（`faceteb_run.json` 的 `status: failed`、`stopped: {node, reason}`），退出码 1，服务端按“引擎中途失败、保留已有结果”处理；一个节点都没提交时仍按原样失败。
- 收敛点切线敏感度（可选产品）任何失败只丢弃本节点的敏感度并记入 `sensitivityFailures`，不再让本节点与之后的节点丢失。主机/GPU 未收敛面元数相差超过 1% 时不再中止，取较大值并告警。运行索引改为临时文件 + 改名写出，节点内写不进去只告警；节点诊断文件写失败只告警。
- 核验：用真实引擎实跑握手——第一个节点回 ACK、第二个节点回 `FACET_ERROR`，引擎以 1 退出，`faceteb_run.json` 为 failed 并记录停止节点，`faceteb.json` 写出了最后提交节点（DOY214_12-20）的汇总。

### VoxelEB 节点级隔离（第 11 项）

- 主机端状态校验发现未被着色器回退的无效体元、短波散射统计出现无效值，原来都抛异常中止整轮（前者还排在本节点出图之前）。现在只把该节点标为“状态可疑”（收敛状态记为 warning、退出码 2），诊断文件照常写出，节点照常出图，运行继续。
- 过程/诊断文件、单个观测影像、收敛诊断写失败只告警并继续其余节点，结束时以退出码 1 报告“有输出未写出”（已算完的节点产品保留）。

### 气象与强迫输入：修补并告警，不再中止（第 12 项）

- VoxelEB / FacetEB 气象表：首行节点数与实际行数不符 → 以实际行数为准；坏行（列不足、非数值）→ 沿用上一有效行；气温在 150–350 之间（开尔文）→ 换算为 °C；气温超出 [−90, 70] °C、气压 ≤ 0 → 沿用上一有效值；水汽压、风速、短波、长波为负或非有限（如夜间短波的零点偏置）→ 置 0。修补计数打印为 `METEO_REPAIRED` 一行并在 stderr 汇总告警。FacetEB 请求的节点超出气象行数时截短到可用行数。
- 年积日越界（跨年序列、0 起算）原来在该节点抛异常，现在按一年天数回绕并告警一次；SPA 太阳位置的气压/气温输入夹到其有效范围（只影响折射修正）。
- PixelEB：数据包终点不覆盖过境后一小时（如按天 00–23 UTC 的包、过境在 22:00 UTC 之后）改为退到最后覆盖的时次并告警；土壤水分来源为强迫但数据里没有 `swvl1`（站点 CSV 通常没有）改用地类缺省含水量并告警；站点 CSV 个别行时间无法解析时跳过该行并汇总成一条警告。这些都写进 `scene_summary.json` 的 `warnings`。
- 核验：构造损坏的气象表（首行 999、一行写开尔文、一行负短波、一行乱码）实跑 VoxelEB 与 FacetEB：新引擎退出码 0 并给出修补计数；2.2.0 引擎分别以退出码 4 和 1 中止。PixelEB 的这三条降级路径没有构造专门数据实跑。

### 量纲可疑时告警（第 13 项）

- PixelEB：强迫载入后按抽样像元 × 全部节点统计 2 m 气温、气压、风速、向下长波越出合理范围的比例，以及白天短波顶到 1400·cosθ 上限的比例，任一超过 5% 就写一条 warning，说明常见原因（℃/K、Pa/hPa、J m⁻²/W m⁻² 混用）。只告警、不改值。
- 像元 RT 组分温度：落在 −90…90 之间的值按 ℃ 换算为 K 并告警（原先静默置为无效，产品为空也报“完成”）；其余不在 100–400 K 的值置无效并计数告警。光学或热红外产品整幅没有有效像元时也写 warning（`degraded=true`）。
- FacetEB / VoxelEB 的气温量纲问题由上一项的气象修补处理（开尔文自动换算、离谱值沿用前值并告警），不再被钳到 340 K 后照常“收敛”。

### 产品写出：先写临时名再改名、逐个容错、文件名不覆盖（第 14、15 项）

- 像元引擎：每个产品单独写，某个产品写失败只记 warning、不列入产品清单，其余产品与 `scene_summary.json` 照常写出（原先任一写失败整次运行失败且不列任何产品）；`writeTiff` 先写 `<名>.partial` 再改名，并启用 `BIGTIFF=IF_SAFER`（超 4 GiB 的大产品不再在收尾时失败）。
- 三维引擎（`FileIO::writeTIFData`，VoxelRT / VoxelEB / RayTracing 共用）：同样先写 `.partial` 再改名（引擎被中止时不再留下“看起来完整”的半截 TIFF）、写前创建输出目录、检查 `FlushCache`/`GDALClose` 的返回值；同一次运行里文件名重复（时间标签只到分钟：步长 < 60 s 或跨年）时改用带 `_N2` 等后缀的名字并告警，不再覆盖。
- VoxelRT 的写盘失败原来被忽略、退出码 0；现在单个观测失败只告警并继续其余观测，结束时退出码 1。可选的三维辐射场导出改到影像之后，且失败不再导致一张影像都没有。RayTracing 一个视角写盘失败不再中止其余视角。
- 未做：服务端的 ENVI→TIFF 转换路径（对真实引擎已是死路径，测试的假引擎仍在用）暂时保留。

### 三维参数反演健壮化（第 16 项）

- 接入非 ASCII 路径别名（与 `/api/run` 相同的 `prepareAsciiRun`），中文路径下的反演/OSSE 不再“背景运行失败”。
- 单次评估里的任何异常（清理目录被占用、写工程失败、结果文件截断）转成“该步失败”（拒绝该步、加大阻尼），不再让整个反演抛出；临时目录清理带重试并忽略失败；读取二进制结果时检查文件长度，截断不再静默读成 0。
- 背景运行后与每接受一步，就把当前估计原子写入 `inversion.json`（`partial: true`），中途失败、被停止也有结果；最终结果同样原子写入。
- 反演的引擎子进程登记在案：服务关闭（`stopEngines`）、“重置”都会结束它们；超时会等进程真正退出再开下一次运行。
- 核验：现有 `test-facet-inversion.mjs` 通过；**没有用真实引擎端到端跑反演/OSSE**（需要经服务端准备冻结输入），下次在界面里跑一次 OSSE 自检确认。

### 打开工程容错与校验分级（第 17 项）

- `normalizeProject`：残缺/手改工程（数组里有 `null`、数组写成对象、整节是 `null` 或字符串、根不是对象）不再抛 `TypeError` 导致工程打不开，而是剔除无效条目或取默认值，修补说明可由 `projectNormalizationWarnings()` 取得。正常工程不受影响。
- 未收敛可疑阈值的各种写法（字符串 `"0.3"`、百分数 `50` 或 `"20%"`、低于 1%、0、负数）在规整时修正，不再让工程被拒。
- `validateProject` 分级：新增 `warnings`。没有被背景或任何对象引用的材质（光伏、薄膜、墙体、车辆、船舶、水体）参数问题、未启用的地形水热场参数不自洽、缺失或无效的运行模式，都降为提示，不再阻断打开与运行；被引用的材质参数问题仍阻断。
- 核验：新增 `tools/test-project-open-tolerance.mjs`（11 种残缺输入不抛异常；正常工程无改动无提示；未引用材质只提示、被引用时阻断）；`test-review-fixes-20261126.mjs` 中按旧的严格行为写的断言改为新行为。

全部第二批改动后 `npm test` 173 项通过，GUI 已重新构建。

补记（第三批时发现）：第 17 项让“未被引用的材质参数问题”降为提示后，原先不在 `npm test` 里的 `tools/test-vehicle-parts.mjs` 有一条断言仍按旧行为要求报错而失败；已改为“未引用时提示、被对象引用时阻断”两条断言。

---

以下为第三批（审阅清单第 18–25 项，2026-12-05）。引擎已重新构建。**数值核验**：回归算例 `feb_urban`、`feb_crop`、`feb_urban_shadow`、`veb_urban`、`veb_forest`、`vrt_urban`、`rt_urban`、`frt_crop` 与新增的 `feb_crop_day` 对比 2.2.0 安装包引擎，`compare.py --tolerance 1e-4`（本批起含 FacetEB 数值门禁）通过，所有比较量的最大相对变化 2.9×10⁻⁶。有意改变结果的只有第 20 项（未旋转的基元建筑，见下）与第 24 项（仅原生 CPU 体元路径）。

### GPU 能力检查与无窗口运行（第 18 项）

- 设备筛选：除扩展是否存在外，还检查体元/光线追踪着色器实际用到的特性（`shaderInt64`、`bufferDeviceAddress`、`scalarBlockLayout`、`accelerationStructure`、`rayQuery`、`shaderBufferFloat32AtomicAdd`）。缺特性的设备不再被选中后在建管线或运行时失败：`auto` 改用下一块 GPU 或 CPU（回退原因写进 `STREAM_ENGINE_BACKEND`），`gpu` 时报出缺哪项特性。
- 面元着色器改用线性线程下标，主机按每维 65535 组拆成二维派发：原先 2048² 栅格的可见性/直射解算派发 65536 组，在上限恰为 65535 的设备上属未定义行为。体元模式原已有派发上限检查。
- 去掉装饰性 double：`functions.glsl` 的 Planck 原来把 float 结果存进 double 再转回 float（数值完全相同），却让每个包含它的体元/光追着色器都依赖 `shaderFloat64`；RayTracing 删除未使用的 `clockRealtimeEXT` 计时（它让管线依赖 shader clock）。shader clock 与 swapchain 扩展改为可选。FacetEB 的 double（能量平衡求根）是真用到的，原已按设备能力降级。
- 不强求窗口：GLFW 起不来（无桌面会话、服务账户、部分远程会话）或表面建不起来时改为无窗口运行，不再“窗口初始化失败”退出。
- 核验：引擎设备枚举照常列出本机 GPU 与 lavapipe；全部回归算例照常跑在 GPU 上，结果不变。没有在缺特性的显卡或无桌面会话下实测回退路径。

### 前端与服务端的“当前工程”一致、运行事件比对、反演前先保存、保存不丢字段、三维草稿（第 19 项）

- 当前工程分叉（D4）：界面在导入 OBJ/气象/波谱/纹理、写实例分布、生成篷布、读取场景资源与图像、保存时都带上自己打开的 `projectPath`，服务端按它定位工程（新函数 `requestProject`），不再依赖服务端记的“当前工程”。运行中“新建工程”改为在界面先拦下（原先服务端已切到新工程、界面却拒绝载入）。新增 `tools/test-project-context.mjs`：服务端当前工程是 B、界面在 A 时，导入落在 A、保存 A 成功。
- 运行事件（D5）：`closed` 事件带的 `runId` 不是界面正在跟踪的那次运行时只记日志，不再改输出目录、打开结果；刷新页面时如果有运行在进行，不再把运行态抹成“待命”，并照常重新打开上次的工程（原先因“运行中不能换工程”而打不开）。
- 三维反演（D6）：开始前若有未保存修改，询问并先保存，否则不开始（反演读的是磁盘上的工程）。
- 保存不丢字段（D8）：旧工程 ↔ 统一工程转换保留自定义顶层键、不认识的配置节（如 `voxelization`）、`folders` 的额外键；经纬度保留 9 位小数（原 6 位，每次保存都改动用户输入）。新增 `tools/test-project-unified-extras.mjs`。
- 三维草稿（第 7 项遗留）：有未保存修改时把待保存的工程文本防抖写进本地存储；保存、打开或新建其他工程时清除；下次启动打开同一工程时询问是否恢复（恢复后保持“未保存”）。本地服务崩溃自动重载、关窗时选“放弃”的修改都能找回。超过 4 MB 的工程不写草稿，只提示一次。
- 核验：上述两个新测试通过；草稿恢复、刷新接管运行、反演前保存这几条交互没有自动化测试，需要在界面里点一遍。

### 未旋转的基元建筑补最顶层体元（第 20 项）

- 原因：墙体网格只生成到倒数第二层（最顶层交给屋顶网格），而未旋转的放置只登记墙体体元，于是少最顶一层、顶层侧面没有墙面；旋转/缩放路径取墙体与屋顶体元的并集，含顶层。同一栋建筑旋转与否高度不同，高度 ≤ 1 格的建筑没有体元。现在墙体覆盖全部层（`voxeldesigner.cpp`），旋转路径的结果不变。
- 只影响没有 OBJ 的 Building 对象（手写或脚本工程）；内置示例与原有回归算例都没有这类对象，结果不变。
- 新增回归算例 `vrt_urban_prim_building` / `_rot90`（12 m 立方体、2 m 体元，未旋转与旋转 90°）：2.2.0 引擎体元链接数 66564 对 66744（差 180 = 顶层 36 格 × 5），新引擎两者都是 66744。

### 规模护栏（第 21 项）

- VoxelEB 流体网格：按显存（40 %）、单个缓冲上限与 32 位下标估算可容纳的单元数，超出时自动加粗流体间距并告警（原先只查 32 位下标、超限直接中止，显存不够时在分配处崩溃）。
- OBJ 体元化：先估算要检查的格数；很大时打印估算与进度，明显不可能完成（> 5×10¹⁰）或坐标超出 int 范围时立即给出原因（提示检查毫米/米单位或加大体元），不再跑到运行超时才被杀。
- 显存/内存分配与读回：VoxelRT、VoxelEB、RayTracing 的全部 nvvk 缓冲分配与映射读回都检查空句柄/空指针（新头文件 `buffercheck.h`），失败时给出位置并按“资源不足”（退出码 3）结束，或在单个观测的输出处被第 15 项的逐观测容错接住；原先空句柄会在之后访问违规。
- `create()` 失败后不再调用 `destroy()`（会解引用空指针，退出码 3 变成崩溃）；运行成功但释放资源失败只告警，不再把成功的运行改判为失败。
- 未做：像元引擎的大影像分块（约 380 B/像元，整景 Landsat 约 21 GB）改动面大，留待后续。

### FacetEB 收敛判据改用分位数（第 22 项）

- 节点迭代的停止条件由“超限面元 < 0.1 % 且全场最大等效温度残差 ≤ 0.5 K”改为“超限面元 < 0.1 % 且等效温度残差 > 0.5 K 的面元也 < 0.1 %”（99.9 % 分位数），最大值只进诊断（节点记录新增 `energyEquivalentFailingFacets`）。GPU（`energy.comp` 新增计数 `stats[7]`）与 CPU 路径同一口径。
- 新增回归算例 `feb_crop_day`（作物全天 48 个节点）：12 个白天节点中有 4 个提前一轮结束（12 → 11 次迭代），其余仍跑满 12 次，说明这些节点等效残差 > 0.5 K 的面元超过 0.1 %，不只是“少数几片叶子”；最终结果变化 ≤ 3×10⁻⁶。节点收敛状态都不变。审阅建议的“记住上一轮 rs、在附近找根”没有做。

### 测试入口与 FacetEB 回归数值门禁（第 23 项）

- `npm test` 新增 7 个原来游离的 Node 测试文件（含 2.2.0 改过的 `test-stream-server-tools-20261124.mjs`）与本批新测试，共 230 项。
- 新增聚合入口 `npm run test:all`（`tools/run-all-tests.mjs`）：逐个运行全部 `tools/test-*.mjs` 与 `tools/test*.py`（Python 取 `STREAM_PYTHON`，缺省 `C:\work\miniconda\python.exe`）；需要引擎的两个 Python 测试在给出 `--engine <目录>` 时运行，需要 `cl.exe` 的 `test-facet-collatz.py` 不在开发者命令行时跳过；`--pytest` 另跑 `python/stream-jax`、`python/stream-proxy` 的 pytest。本机 Python 部分 12 项通过、1 项跳过。
- `compare.py` 的 `--tolerance` 起对 FacetEB 也做数值判定：最终节点 `faceteb.json` 的物体/地面平均温度、净辐射、显热、潜热，以及各节点过程文件的温度、净辐射（原先 FacetEB 只打印收敛信息）。
- 发现并修正：`tools/test-forcing-metadata.py` 因第 12 项“站点 CSV 坏时间行跳过”而失败——所有数据行时间都解析不了时，现在报出首个坏行（与原来的提示一致），而不是笼统的“没有数据行”。

### VoxelEB 原生 CPU 与 GPU 对齐、LBM 限幅标注（第 24 项）

- 原生 CPU 土壤能量平衡（`--native-cpu`）：温度限幅 [175, 380] K（原 220–373 K）、空气密度改用与 GPU 相同的湿空气公式（原常数 1.2047 kg m⁻³）、牛顿单步限幅 ±5 K（原无限幅），与 GPU 一致。**这会改变原生 CPU 路径的结果**：单元测试里 839 hPa、24 °C 的日间光照面温度由 315.774 K 升到 318.358 K（空气密度约 0.976 对 1.2047），测试期望值已相应更新。GPU 路径不变。
- 原生 CPU 的 LBM 遇到非有限的速度/标量/分布函数时，与 GPU 一样置零、退回上一步或重置为平衡态继续，不再抛异常中止整次运行；单元测试原先把“抛异常、回滚本步”固化为预期，已改为“该步完成且全部单元保持有限”。
- LBM 松弛时间限幅（审阅 C6）：引擎按着色器同式算出 τ，限幅生效时告警并写进流体切片元数据（`relaxationTime: {requested, used, clamped}`）。`urban_block` 示例中 τ = 0.50036 被限到 0.52，等效粘度约为配置值的 55 倍（审阅估计约 11 倍，实际更大）。只标注，不改计算。
- 构建：CPU 单元测试目标改为与引擎一样按 UTF-8 编译（否则 MSVC 按本地代码页读源码，中文结尾的注释行可能吞掉下一行代码，测试的程序与引擎不同）。`histream_cpu_voxel_soil_test`、`histream_cpu_voxel_fluid_test` 本机通过。

### Python 跟上 C++（第 25 项，部分）

- StreamJAX：EB 未收敛比例超过上限时只告警（`RuntimeWarning`）并保留整景结果，产品标签记 `convergence_status=warning` 与 `exceeded_nodes`（与 C++ 2026-12-01 起的行为一致；原测试用 `pytest.raises` 把“抛异常”固化为预期，已改）。
- StreamJAX 精确求解：没开 x64 时，把 1e-10 的容差放宽到当前精度能达到的 64 ulp 并告警一次（原先 float32 下全部像元静默失败，QA = 8）。
- stream-proxy：`osse_engine.py` 单个真值的反演失败只记一行并继续，每完成一个真值就原子写盘（`partial: true`）；README 的环境变量名改正为代码实际读取的 `STREAM_ENGINE_DIR`。
- **验证（12-05 补）**：在 WSL2 新建 conda 环境 `streamjax`（Python 3.12、JAX 0.7.2 + CUDA 12，与 `docs/architecture-unified-solvers.md` 记的测试环境一致）跑了 StreamJAX 全部测试：396 通过、3 失败、176 错误、3 跳过、2 项单独跑。改动直接相关的 `test_pixel_eb_inverse.py::test_native_eb_project_analysis[snow_water]`（超限只告警）通过。其余失败与错误都与本次改动无关，已逐类核对：
  - 176 个错误全是“原生源码哈希守卫”：测试钉住了 C++/GLSL 源文件的 SHA-256，源文件一变就要求重新核对抄写。被触发的 11 个源文件在 HEAD（本批改动之前）就已与钉住的哈希不符，其中 5 个本批也改过，但 HEAD 已不符。这正是审阅 G 节说的“C++ 改了而 JAX 没跟”，要逐个重新核对公式后才能更新哈希，不能直接改哈希。
  - 3 个失败在 HEAD 版本上同样失败：原生 LBM 对照（`test_voxel_fluid.py`，用 HEAD 的 `cpu_fluid_lbm.cpp` 编译结果相同）与光谱分箱梯度的 1e-13 级舍入差（`test_facet_window_reference.py`）。
  - 单独跑的 2 项 `test_native_eb_analysis`、`test_native_eb_project_analysis[crop]` 与参考值差 0.8 K，在 HEAD 版本上结果相同：参考夹具早于 2.2.0 的缺省物理（审阅 G4，测试本身也提示 `leafWaterStress=moisture` 未移植）。
- WSL2 上 JAX ≥ 0.10 的 GPU 内存分配走 CUDA 虚拟内存接口，WSL2 不支持，任何 GPU 运算都报 `CUDA_ERROR_UNKNOWN` / “Out of memory”（[jax-ml/jax#40558](https://github.com/jax-ml/jax/issues/40558)）；0.9.2 及以前可用。本机按文档固定 0.7.2。
- 未做：EB 同化拒绝条件比 C++ 严（G2）、2.2.0 缺省物理 β(θ)/Sellers 阻抗未移植（G4）、`osse_stats.py` / `train_surrogate.py` 的逐步落盘。

全部第三批改动后 `npm test` 230 项通过，GUI 已重新构建，桌面冒烟测试通过。
