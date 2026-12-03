# Stream Studio 2.2.0 发布说明

状态：2026-12-03 构建安装包并整理用户交付（D:/releases/streamstudio/2.2.0）。版本由 2.1.0 升到 2.2.0：失败行为与缺省值有用户可见的变化，并新增三维参数反演。安装器的应用标识（cn.stream.studio）不变，可覆盖安装 2.1.0；**干净机器上的升级未实测**（安装后冒烟见“版本 2.2.0 安装包”一节）。

## 用户须知（摘要）

- **健壮优先**：能量平衡（PixelEB / FacetEB / VoxelEB）未收敛比例超过阈值不再中止，照常出结果并标注“可疑”（退出码 2）；引擎中途失败保留已写出的节点结果；单像元异常只让该像元无效；同化/反演整段失败时退回背景场正向并标注。此前会中止的运行现在会跑完（耗时更长）。
- **runs/ 自动清理**：每次新运行开始时，默认只保留最新 30 次、总量 ≤ 50 GB 的运行（`STREAM_STUDIO_RUNS_KEEP` / `STREAM_STUDIO_RUNS_MAX_GB` 可改，都设 0 关闭）。
- **结果会变（PixelEB 缺省工程）**：土壤水分缺省进入温度（Sellers 土壤阻抗、含水量土壤热参数、叶片水分胁迫 β(θ)）；工程里显式写 `constant` 的不变（随附 ERA5 影像案例即如此）。
- **新增**：三维场景参数反演（FacetEB，引擎残差 + 引擎切线，附 OSSE 自检）；非 ASCII 路径的三维运行；Pixel 3–20 µm 波段的 Vulkan 合成（服务端暂不启用，影像运行仍走 CPU）；开发侧验收清单（`tools/acceptance`）与二维同化 OSSE（`tools/osse`）。
- 手册 PDF 未随本版重写（仍为 2.1.0 内容）；新功能见本说明与 `docs/facet-inversion.md`。
## 变更内容
### 三维场景参数反演（FacetEB）与 OSSE 自检（2026-12-03，新功能）

此前三维场景里选“反演”只显示“尚未接入引擎”。现在 FacetEB 下右栏是参数反演面板（说明见 [facet-inversion.md](facet-inversion.md)）：

- **方法**：引擎残差 + 引擎内切线敏感度（`control.facetSensitivity`）的 Levenberg–Marquardt；参数为全场景叶片 Vcmax、Ball-Berry 斜率、土壤表面阻抗、土壤导热率的乘性缩放（对数坐标、先验倍数缺省 2），后验为 Laplace 近似。观测为逐节点叶片/地面类别均值（温度、光照/阴影部分温度、潜热、显热、净辐射、表面热通量），CSV 粘贴或读文件。不依赖 Python，也不用神经代理。
- **服务端**：`/api/inversion3d/start|osse|status|stop|parameters`，与 `/api/run` 互斥；输入按 `/api/run` 相同的运行时场景冻结到 `<输出目录>/inversions/<id>/input`，结果 `inversion.json`，另写 `analysis-project/project.json`（参数已替换，打开即可运行出影像）。
- **健壮优先**：试探运行失败只拒绝该步；GPU 切线不可用时改有限差分并标注；节点未收敛照常使用并记警告；缩放到边界标“可疑”；不合法的观测行跳过并记警告。
- **OSSE 自检**（同一面板一键）：已知缩放运行真值 → 加噪声生成 `observations.csv` → 反演 → 与真值比较（判据：|误差| ≤ 2 个后验 σ 且 χ²/m < 4）。`crop_gpp_npp` 两节点：Vcmax ×1.3 → ×1.84（z = 0.98），土壤阻抗 ×0.7 → ×0.68（z = −0.25），4 次引擎运行约 50 s。
- **帮助 → 模型与运行方式**：新增“三维参数反演”；神经代理标明为命令行研究原型、只对训练场景有效；Aoyun 帧代理注明与神经代理无关。
- 检查：`tools/test-facet-inversion.mjs` 4 项（加入 `npm test`，共 161 项通过）；直接调用与经服务端各做 OSSE（3 参数与 2 参数）；用 OSSE 观测经 `/api/inversion3d/start` 反演并运行分析工程（completed，2 张 TIFF）；无头 Edge 真实鼠标走查（VoxelEB 下只提示、FacetEB 下出现面板、缺观测提示、OSSE 跑完并显示结果表、无脚本异常）。
- 局限：只支持 FacetEB；观测只有类别均值（没有影像像元观测算子）；切线冻结节点间热历史；左栏仍显示二维反演设置；新增界面文字未加英文翻译。

### 二维影像同化的一键 OSSE（2026-12-03，`tools/osse/`）

`node tools/osse/pixel-osse.mjs`：以 005（北京 MODIS，真实 ERA5）30×30 窗口为底，土壤水分真值 θ = 0.12、背景 0.25，真值 PixelEB 正向的地表温度加 N(0, 0.5 K) 作观测，经服务端走 PixelEB 背景同化，与真值比较；同时用旧开关（三项 constant）跑对照组。

| 组 | θ RMSE 背景 → 分析 | 误差下降 | 2σ 覆盖 | χ²/m | 平均 DFS | 信号 rms(真值−背景) |
|---|---|---|---|---|---|---|
| 2.2.0 缺省 | 0.130 → 0.069 | 46.9% | 91.3% | 1.49 | 0.65 | 1.47 K |
| 旧开关 | 0.130 → 0.129 | 1.1% | 100% | 0.95 | 0.16 | 0.09 K |

- 判据：分析 RMSE < 背景 RMSE、2σ 覆盖 ≥ 80%，且误差下降 ≥ 25%（最后一条是看到对照组结果后补的：只用前两条时对照组“分析几乎不动、σa≈σb”也能满足；阈值未为主组调整）。换种子 7 复跑：下降 44.5%、2σ 覆盖 89.3%。
- 发现：主组只恢复一半（633/807 像元以线搜索停滞结束，与 EB 准牛顿雅可比冻结 1/L 与阵风相符）；1σ 覆盖 54%、χ²/m 1.49，后验 σ 偏乐观；只有温度观测时 Vcmax 被动漂移 5–9%；GUI 不暴露 `sigmaLstK`、`lstWavelengthUm`。均未改，列入后续。

### 验收清单脚本（2026-12-03，`tools/acceptance/`）

`node tools/acceptance/run-acceptance.mjs` 经服务端 HTTP 接口（与界面相同路径）跑 16 项：三维 VoxelRT、VoxelEB×2、FacetRT、FacetEB、RayTracing×2；影像 PixelEB / PixelRT 正向，分裂窗、LSCT、LAI、叶绿素反演，PixelEB / PixelRT 背景同化与协同同化（反演与同化的观测取本次正向输出，清单里注明“用模拟当观测”）。首次运行（2.2.0 引擎）16 项全部跑到终态：12 项通过、4 项带收敛警告通过。说明见 `tools/acceptance/README.md`。验收中记录的可疑点（未改）：GUI 对 LSCT/LAI/叶绿素反演强制整景、LST 同化波长不可设、部分反演的 `scene_summary.json` 缺 `runMode`、RT 同化在裁剪区域外仍写组分温度、EB 地表温度同化信号自由度约 0.09（005 工程显式使用常数土壤阻抗）。

### 土壤水分默认进入温度：Sellers 土壤阻抗、含水量土壤热参数、叶片水分胁迫 β(θ)（2026-12-03，PixelEB；改变缺省工程的数值）

依据 2026-12-01 评审 P0-2：此前 `soilResistance.method` 与 `soilThermal` 缺省都是 `constant`，叶片 `stress` 为地类常数，土壤水分只进 BSM 反照率与发射率；EB 同化里的“土壤水分”控制量实际在吸收发射率/反照率误差，符号还可能与物理相反。

- **新缺省**（引擎 `config.cpp`、服务端 `server/stream/config.mjs` 同步）：`soilResistance.method = "sellers"`（rs = exp(8.206 − 4.255·θ/θs)）、`soilThermal = "moisture"`（Johansen）、新增 `leafWaterStress = "moisture"`：β(θ) 乘到 Vcmax（再乘地类表 `stress`），相对含水量低于 `stressWiltingWetness`（0.2）为 0、高于 `stressCriticalWetness`（0.6）为 1、中间线性，只作用于土壤地面像元。β 对同化的土壤水分控制量可微（自动微分列已有检查）。
- **旧开关保留**：`soilResistance: {"method": "constant"}`、`soilThermal: "constant"`、`leafWaterStress: "constant"` 恢复旧行为；`soilResistance` 只写 `value` 不写 `method` 时仍按常数（旧工程不变）。内置示例 005/006/007 工程里显式写了 `"method": "constant"`，**本次未改**，结果与以前相同。
- **效果（北京 MODIS 示例 20×20 窗口，真实 ERA5，θ 取常数 0.08 与 0.35 对比）**：旧缺省 LST 差 −0.09 K（干土反而略冷）、潜热差 −1 W m⁻²；新缺省 LST 差 +2.43 K、光照土壤 +4.21 K、光照叶片 +2.69 K、潜热 −212 W m⁻²，方向与物理一致。θ = 0.35 时新旧 LST 相差 0.2 K 以内。
- **StreamJAX**：`stream_project` 的土壤阻抗与土壤热参数缺省随引擎改为 sellers / moisture；β(θ) 尚未移植，`leafWaterStress = moisture` 时给出警告并只用地类 `stress`（干像元叶温与引擎不一致）。JAX 测试本机未跑（JAX 在 WSL）。
- 检查：引擎重建通过；`stream_jacobian_check` 新增土壤水分列（Sellers + β 打开，3 个场景 × 1/7 节点，Ad 与中心差分一致，0 失败）；`tools/test-stream-server-tools-20261124.mjs` 改为新缺省并新增“显式 constant / 只给 value 仍为常数”的断言；服务端相关 Node 测试 53 项、Python 测试（tools/ 下 12 个文件）全部通过（`test-assimilation-contract.py` 中跨仓库 LS4T 用例起初在 numpy 的 cholesky 处进程崩溃，原因是 conda 环境未激活、`Library\bin` 不在 PATH；补上 PATH 后 24 项全部通过）。脚本：`C:\work\streamsim\scratch\release22\soil_moisture_chain.py`（不进仓库）。

### 版本 2.2.0 安装包（2026-12-03）

- 版本号改为 2.2.0（`package.json`）；引擎与 GUI 重建，`release/Stream-Studio-Setup-2.2.0-x64-slim.exe`。
- 打包时 electron-builder 访问 GitHub 超时（`connect ETIMEDOUT`）。Electron 38.8.6 的压缩包已在本机缓存，改为解压后用 `npx electron-builder --win nsis -c.electronDist=<解压目录>` 打包，不再联网下载。
- 安装后冒烟（静默安装到临时目录）：桌面 `--smoke-test` 输出就绪标记；安装后的服务端（asar 内 `server.mjs`）`/api/defaults` 报 2.2.0；真实运行三维 `urban_block`（VoxelRT）completed、影像 `005`（PixelEB，17241 像元）跑完并写出 7 个产品（过境 1% 像元未收敛，按健壮优先标注为 non_converged）；静默卸载正常。注意：DSH 等 Electron 宿主会给子进程设 `ELECTRON_RUN_AS_NODE=1`，在这种 shell 里直接运行 `StreamStudio.exe` 会以 node 模式启动（报 `bad option`），需先清除该变量。
- 测试：`npm test` 157 项通过；`tools/` 下 Python 测试首次在本机用带 GDAL 的环境（`C:\work\miniconda\envs\python311`）按各文件说明的方式全部跑过。
### 三维场景格式名统一为 stream-engine-project，修复 FacetRT 补采样中止（2026-12-02）

- **格式名。** 三维场景工程（引擎输入 `seproject.json` 里 `modes.<模式>` 的场景段、前端内存中的三维工程）的 `format` 由过渡名 `stream-engine-scene`（更早为 `histream-project`）统一改为 `stream-engine-project`，与引擎输入文件同名。两者按结构区分：引擎输入有 `modes`、没有 `configuration`；场景工程有 `configuration`。服务端（`server/engine-project.mjs` 的 `isEngineProject`）、前端格式识别（`projectFormatOf`）、Python（`histream_rt._project_config`）都改为按结构判断。**兼容**：引擎、前端、Python 继续读取 `stream-engine-scene` 与 `histream-project`，前端读入后改写为新名；`tests/` 下以 `histream-project` 存盘的工程不改。
- **FacetRT 补采样不再中止运行。** 缺采样补算（`completeMissingVisibility`）遇到“分母为 0 但可见性表里已有边”的面元会抛错，整个 FacetRT 运行失败（周期边界下小面元只在复制瓦片里被栅格化时出现，`urban_block` 可复现）。现在补算成功的面元整行替换，补算无结果的原样保留；单元测试 `stream_facet_missing_visibility_test` 新增两种情形。
- 检查：引擎重建通过；`npm test` 通过；用旧格式名与新格式名分别运行同一工程。

### 六项收尾：超阈值不再中止、Pixel Vulkan 按波段并默认开启、面元 JSON 的 nan、大结果流式读取、runs/ 保留策略、非 ASCII 路径（2026-12-01）

仍**不碰安装包**（`release/` 仍是 2.1.0 的 11-27 产物；`electron-builder.yml`、`stage:package`、`pack:win` 未动）。前四项与上一节同一原则：健壮优先，可疑就标注，不中止。

- **FacetEB / VoxelEB 超过未收敛阈值不再中止（改变失败行为，不改收敛的数值）。** 与 PixelEB（12-01 早些时候已改）一致：未收敛比例 > `maxUnconvergedFraction`（缺省 50%）的节点降为 warning（“结果可疑”），照常提交本节点状态、写出本节点产品，后面的节点继续；退出码 2。`energy_convergence.h` 新增 `classifyEnergyConvergenceRobust`（Aborted → Warning 并带 `exceededMaximum`），FacetEB（`facetrtcore.cpp`）、VoxelEB GPU（`command.cpp`/`voxeleb.cpp`）、VoxelEB 原生 CPU（`cpu_voxeleb.cpp`）都用它；节点诊断与 `faceteb_run.json` 新增 `exceedsMaxUnconvergedFraction`，VoxelEB 的 `ENERGY_CONVERGENCE` 行多一个 `exceedsMax=`。服务端把这些节点汇总成 `exceededNodes` 写进清单与 `closed` 事件，界面提示“节点 … 未收敛比例超过阈值，结果可疑（已保留并继续）”。**退出码 6 与 `convergence_aborted` 状态保留**（旧清单、旧引擎仍识别），现在没有任何模式产生它。界面“未收敛中止阈值”改称“未收敛可疑阈值”，说明文字同步。**兼容性**：此前会在阈值处中止的运行现在会跑完全部节点（耗时更长，结果带标注）；极端不收敛的节点会把可疑的热状态传给后面的节点，这是“能跑出来优先”的代价，已在节点诊断里标出。
  - 检查：同一案例旧引擎 vs 新引擎，阈值压到 1%。FacetEB（feb_crop，`couplingIterations=2`）旧引擎在第 1 个节点中止、退出码 6、完成节点 0；新引擎完成全部 2 个节点、退出码 2，两个节点都标 `exceedsMaxUnconvergedFraction=true`（90.5% 与 94.7% 面元未收敛）。VoxelEB GPU（veb_urban_day）旧引擎退出码 6、114 张 TIFF；新引擎退出码 2、144 张（全部节点），其中 1 个节点标记超阈值、48 个节点状态已提交。FacetEB 的 JSON 输出除多出该字段外与旧引擎逐字节相同。
- **Pixel Vulkan：不再叫“热红外”，按波段分流，默认开启，不可用时回退 CPU。** 原来的 Vulkan 阶段只移植了 3–20 µm 波段的辐亮度/亮温合成，所以被命名为“热红外观测”；这是实现范围，不是产品概念。现在：CMake 选项 `STREAM_ENABLE_THERMAL_VULKAN`（缺省 OFF）改为 `STREAM_ENABLE_VULKAN`（缺省 **ON**），宏 `STREAM_PIXEL_VULKAN`，构建脚本改为 `-DisableStreamVulkan` 显式关闭（`-EnableStreamVulkan` 保留为空操作）；`--capabilities` 的 `pixelVulkanThermal` 改为 `pixelVulkan`，要求里写成 `bandsMicrometres:[3,20]`、`otherBands:"cpu"`、`fallback:"cpu"`；`--backend gpu|auto` 时 3–20 µm 的波段在 GPU 合成，其余波段、能量平衡、反演、同化在 CPU；**以前这些情形直接抛错（没有 3–20 µm 波段、地形模式不支持、启用了反演/同化），现在回退 CPU，`--backend gpu` 在日志与 `scene_summary.json` 的 `warnings` 里写明原因，`auto` 只写日志**；设备不可用或构建时关闭同样回退。构建清单 `build-manifest.json` 新增 `capabilities`（含 `pixelVulkan`），构建脚本在加速缺失时告警，防止发版时静默降级。旧参数 `--thermal-vulkan` 仍可用。
  - 检查：`--capabilities` 报 `pixelVulkan:true`；3 个 3–20 µm 波段、2×2 像元的小场景，GPU（NVIDIA RTX PRO 6000）与 CPU 的亮温最大差 3.1e-5 K；只有光学波段时 `--backend gpu` 退出码 0、日志与 warnings 写明“没有 3–20 µm 的波段需要加速，改用 CPU 计算”；`test-native-engine-options.mjs` 新增 2 项。
  - **注意**：服务端运行影像时不传 `--backend`，所以产品里的影像运行**仍走 CPU**（数值与以前一致）；只有命令行或今后让服务端传 `--backend auto` 才会用到加速。是否默认走 GPU 需要你决定（GPU 为 float32，与 CPU 的差在 1e-5 K 量级）。
- **面元 JSON 里的 `nan`。** FacetEB 的 JSON 输出格式（`facetOutputFormat: json`）写出 NaN/Inf 时原先是非法 JSON（`nan`），整个结果前端无法解析；现在写成 `null`，读取端（下一条）把 `null`/`nan`/`inf` 读成 NaN/无穷。有限值的输出与以前完全相同（多出的只有上面的 `exceedsMaxUnconvergedFraction` 字段）。二进制格式（缺省）本来就原样保存 float，不受影响。
- **大结果文件流式/分片读取。** `server/facet-result.mjs` 的 JSON 读取器与抽样读取器改为按块（缺省 8 MiB，`STREAM_STUDIO_FACET_READ_CHUNK_BYTES`）顺序读盘、增量解析，不再把整个文件放进一个 Buffer；三维过程数据 `.bin`、FacetEB 耦合节点 `energy_T=*.bin`（逐节点出图，可超过 2 GiB）改为按偏移只读用到的记录；ENVI→TIFF 转换分块读入。二进制格式本来就分片，未改。解析结果与改前逐位一致；读取器容忍非有限值（`null`、`nan`、`inf` 等读成 NaN/∞），真正的截断/缺数组/个数不符仍报错并指出数组名与位置。数组出现顺序不再要求。更严格的两处：`wavelengths` 数组中途被截断、抽样时最后一个被选数值被截断，改前静默读出部分值，现在报“数据不完整”。
  - 检查：合成结果、独立子进程、5 ms 采样 RSS。JSON 400 MB 完整读取额外峰值 543 → 151 MB（数组本身 139 MB），2.5 GB JSON 3393 → 882 MB（数组 870 MB），用时 53 s → 9.7 s；400 MB JSON 三维抽样 713 → 288 MB；二进制不变。新增 `tools/test-facet-result-streaming.mjs` 17 项（与改前算法逐位对照、块大小 1…64 字节逐一验证、非有限值、逐位置截断、记录分片读取、过程结果与节点出图端到端，节点出图改前改后 TIFF 逐字节相同）；9 处关键逻辑临时改坏后均有测试失败。脚本 `tools/measure-facet-reader-memory.mjs`（不进 `npm test`）。
  - 未做：没有真实引擎输出、GB 级过程数据/节点文件没有实测；TIFF/ENVI 预览的整文件缓存读取、OBJ 与 DEM 读取未改；`MAX_RESULT_BYTES`（8 GiB）对 JSON 与过程数据仍保留；JSON 路径的 `iterations` 取文件里第一个出现的值（会取到波段迭代数），与二进制不一致，沿用旧行为。`docs/code-modules.md`、`docs/runtime-principles.md`、`docs/facet-binary-output.md` 里关于“整文件 Buffer 扫描”的旧描述未更新。
- **`runs/` 保留策略（默认会自动删除旧运行）。** 新模块 `server/run-retention.mjs`：每次新运行开始时（三维 `/api/run` 与影像运行）在后台清理，**默认保留最新 30 次运行、总大小不超过 50 GB，任一超出就从最旧的开始删，但至少保留最新的一次**。`STREAM_STUDIO_RUNS_KEEP`（整数，0 = 不按数量）与 `STREAM_STUDIO_RUNS_MAX_GB`（数字，0 = 不按容量）覆盖，两者都为 0 即完全关闭；非法取值回退默认并在运行日志里提示。安全规则：只处理 `runs/` 的直接子目录，且必须有可解析的 `run-manifest.json`、类型是本程序的运行（`stream-3d-run`/`stream-image-run`/`stream-scene-run`）；跳过当前运行、清单状态非终态的运行（超过 48 小时没更新的“运行中”视为崩溃遗留）、清单 `pinned: true` 的运行、符号链接/junction 目录；删除前重新读清单并确认仍在 `runs/` 之内；单个目录删除失败只记日志并继续。新增 `POST /api/project/runs/pin`（`{workspace, projectPath, outputDir, pinned}`）固定/取消固定一次运行，运行历史行多一个 `pinned` 字段（**没有界面**）。清理时向运行日志发一行“已清理 N 个旧运行（释放 X GB）：…”。影像的输出根如果被多个工程共用，数量/容量上限按整个输出根计算。
  - 检查：`tools/test-run-retention.mjs` 12 项（数量、容量、两者同时、pinned/protect/运行中/无清单/异类清单不动、junction 内的哨兵文件幸存、删除失败继续、环境变量、固定 API），`tools/test-run-retention-server.mjs` 2 项（假引擎连续 4 次运行 + `STREAM_STUDIO_RUNS_KEEP=2` 只剩最新 2 次；固定的运行在后续运行后仍在）；多层防护逐层做了变异检查（两处都关掉才会失败，均已还原）。
- **三维运行支持含非 ASCII 字符的路径（Windows）。** 三维引擎内部按本地代码页（ANSI）读写路径：工程/输出/安装目录或引用资源的路径里有当前代码页无法表示的字符（英文系统上的中文目录、含中文用户名的安装目录、中文系统上的 emoji/生僻字）时运行失败，而且报错里是 `??` 乱码。现在：**服务端**（`server/ascii-path.mjs`）在启动三维引擎前为含非 ASCII 的目录建立纯 ASCII 的目录联接（junction，NTFS 本地卷无需管理员），引擎通过别名读写，结果仍在真实目录，日志/结果列表/清单里显示真实路径，`run-manifest.json` 的 `asciiAlias` 记录对应关系；运行结束（含失败、停止、超时）后别名即删除（只删联接本身，不触及目标内容），启动时清理遗留的过期联接；路径全是 ASCII 时行为与以前完全一致；创建失败（FAT/exFAT、网络盘、无权限）沿用原路径并在运行日志给出一条警告，不中止；`STREAM_STUDIO_ALIAS_ROOT` 指定别名位置，`STREAM_STUDIO_ASCII_ALIAS=0` 关闭。冻结到 `input/assets/` 的外部文件副本改用纯 ASCII 文件名（原路径仍记录在清单里）。**引擎入口**（`engine_main.cpp`）：路径里的字符在当前代码页无法表示时，不再静默变成 `?`，而是立即报明确的错误并建议办法（直接用命令行运行时会看到它；经 Stream Studio 运行不会走到这里）。
  - 检查：真实引擎（备份的旧引擎与当前新引擎各跑一遍），四种布局（ASCII 基线；工程目录含 `😀中文`；引擎目录含 `😀中文`；安装根与工程目录都含）经服务端 `/api/run` 运行：别名关闭时三种非 ASCII 布局失败（复现问题），默认开启时全部成功，TIFF 与 ASCII 基线逐字节相同（sha256 前缀 `8004d008`）；其他模式（FacetRT、FacetEB 的逐节点握手、VoxelRT）同样通过。新增 `tools/test-ascii-path.mjs` 31 项；脚本 `tools/check-non-ascii-run.mjs`（集成检查，不进 `npm test`）。新引擎直接用命令行跑 emoji 路径：退出码 1 与明确的说明（旧引擎：退出码 4，路径变成 `??`）。
  - 未做：没有英文代码页的系统（本机 936，只能用 GBK 之外的 U+1F600 模拟）；exFAT/网络盘没有真机验证；服务进程被强杀时会留下 junction 与仍是别名路径的 `input/seproject.json`（junction 下次启动清理，冻结工程文件不会自动恢复）；引擎自己写进结果文件里的路径不会被改写；影像（Pixel）链路本来就是 UTF-8，未动。
- **总检查。** 引擎增量构建通过（`pixelVulkan:true`，0 个过期着色器）。同 12 个回归案例（raytracing、VoxelRT、VoxelEB、FacetRT、FacetEB，含默认阈值下的正常运行），备份的旧引擎 vs 最终引擎：1076 个 TIFF/`.bin` 输出**逐字节相同**，12 个案例的退出码一致（两个城市 VoxelEB 案例两边都是 2）。Node：`npm test` 142 项（含新增三个测试文件）、另 7 个专项文件 50 项全部通过；`npm run build:gui` 通过。`package.json` 的 `test` 脚本新增 `tools/test-facet-result-streaming.mjs`、`tools/test-run-retention.mjs`、`tools/test-run-retention-server.mjs`、`tools/test-ascii-path.mjs`。**没有跑 Python 测试**（本机没有带 GDAL 的 Python）；前端提示没有做截图核对。


### 明确缺陷修复：引擎中途失败仍保留结果、服务进程级兜底、DEM 缓存中毒、结构体零初始化（2026-12-01，不改正常运行的数值）

按“健壮优先”处理上一轮排查里证据明确的缺陷；**不碰安装包**（`release/`、`electron-builder.yml`、`stage:package`、`pack:win` 均未动，`release/` 仍是 2.1.0 的 11-27 产物）。

- **引擎中途失败时，已写出的节点结果不再丢。** 此前引擎以退出码 1 等非警告码结束（崩溃、设备丢失），服务端不做任何后处理，界面只显示“模拟异常结束”，即使前面节点的结果已经写在磁盘上。现在（`server.mjs` 的 `completeHistreamRun`）：非用户停止、非超时、非参数用法错误的失败，仍把已写出的 ENVI 节点转成 TIFF（转换全部失败只作警告，不盖掉引擎自己的失败原因），记录已完成节点；状态**仍是 `failed`**，清单与 `closed` 事件多一个 `partialResults: true`。前端（`main.js`）对“失败/超时但有结果”写出“已保留已完成的结果”，并自动打开结果。没有任何已写出结果时与以前完全一样。
- **服务进程级兜底。** 全仓库此前没有 `unhandledRejection` / `uncaughtException` 处理，一个后台 Promise 的拒绝就会让整个本地服务退出，连带丢掉所有进行中的运行监视与后处理。新增 `installProcessGuards()`（`server.mjs` 导出）：只记日志、服务继续；独立运行时在监听前安装，桌面版由 `desktop/server-process.mjs` 在导入后安装；只装一次、仅主线程，测试导入 `server.mjs` 时不会自动安装（否则会吞掉测试进程里的真实失败）。**已知取舍**：`uncaughtException` 之后进程状态理论上不保证一致，这里选择继续服务（单用户本地工具，重启会丢进行中的运行）。
- **DEM 缓存中毒（`scene.cpp` 的 `demHeightField`）。** 路径在读取成功**之前**就写进缓存；读取抛异常后，同一路径的后续调用命中半成品缓存，静默返回 `valid=false`，`demHeightAboveMinimum` 返回 0，**DEM 被当作平地且不报错**。静态缓存还没有锁。现在读取只写局部对象，成功后整体放进缓存；失败时记住路径与错误信息，之后同一路径的每次调用重复抛同一个错误（不再重读文件）；缓存读写加互斥锁。第一次读取失败时的行为不变（仍然抛错、退出码 4）。
- **结构体零初始化（`structs.h`）。** `FluspectParam`、`SpectralXml`（`type`/`tau_tir`/`refl_tir`）、`SensorXml`、`LightXml`、`Background`、`MeteoMeta`、`Shape`、`PrimEntity::type`、`ObjMesh`、`PrimMesh` 的成员原先无初始值，以 `T x;` 或 `new` 构造时读到栈上垃圾；现在一律零值（`Background::sceneSize` 取原注释写明的 100×10×100，步长 1 m）。已经写成 `T x{}` 的路径此前就是零值，行为不变。**没有发明物理缺省值**（如 PROSPECT 的 N=1.5）：缺项仍由解析层决定。
- **检查（最低级，有数字）。**
  - 引擎增量构建通过，`--capabilities` 七模式齐全（当时的 Pixel Vulkan 开关见下一节，已改名并默认开启）。
  - 前后对比：备份的旧引擎与新引擎在 12 个回归案例（覆盖 raytracing、VoxelRT、VoxelEB、FacetRT、FacetEB）上输出的 1076 个 TIFF/`.bin` 文件**逐字节相同**，退出码一致，`compare.py` 最大相对变化 0。
  - DEM：同一 VoxelRT 案例在“有效 DEM / 不存在的路径 / 不是栅格的文件”三种输入下，新旧引擎的退出码、错误信息、输出文件哈希全部相同；有 DEM 的输出确与无 DEM 不同（路径确实走到）。
  - Node：`npm test` 80 项（新增 4 项：VoxelEB 与 FacetEB 中途失败保留结果、无结果时仍是普通失败、进程级兜底），另 7 个专项文件 48 项全部通过；把 `engineFailed` 临时置假后，两条保留结果的用例确实失败，还原后通过。`npm run build:gui` 通过。
- **未做 / 未覆盖。**
  - DEM 中毒本身没有稳定的复现入口（需要异常被捕获后继续），只做了代码推演与“行为不变”对比，没有单元测试。
  - 回归集没有带 DEM 的案例。
  - 前端“失败但有结果”的提示没有做界面截图核对，只做了语法检查与构建。
  - 回归只比较了引擎输出，没有跑 Python 测试（本机没有带 GDAL 的 Python）。
- **本节当时有意没改、随后在同日“六项收尾”一节处理的：** FacetEB / VoxelEB 超过未收敛阈值仍中止、面元 JSON 里的 `nan`、面元结果整文件读入、`runs/` 无清理、非 ANSI 路径、`build:engine` 默认关闭 Pixel Vulkan。

### 同化窗格精简：去掉运行方式切换与说明文字（2026-12-01，仅界面）

- 同化窗格里原来有“运行方式：直接模拟 / 同化 / 协同同化”三选一和一段说明，现在整组去掉，同化与反演一致：只从“反演”“同化”菜单进入，窗格顶部一个“返回直接模拟”；协同同化仍由菜单项“协同同化…”选择（只用 PixelEB），分组标题右侧写“PixelEB · 协同”。
- “同化设置”里所有说明文字都删了（场景行、“更新的量”下面的解释、观测下面的提示段、摘要与提示），只留设置本身：背景模型（PixelRT | PixelEB，选项名不再带解释）→ 更新的量（标签）→ 观测（类型、数据、光学反射率、附加视角）；输入框占位提示缩短为“亮温 GeoTIFF”“地表温度 GeoTIFF（K）”“组分温度 GeoTIFF（4 波段，K）”“必填 / 可选”。
- 仍保留：协同同化时改选 PixelRT 会退回普通同化并提示；直接模拟的左栏不变（顶部“模拟模式”卡片）。**没动**：下面“背景场”组里气象强迫那几段说明（它与直接模拟的 EB“温度来源”是同一个组，改它会影响两处）。
- 检查：`npm run build:gui` 通过，`npm test` 76 项通过；`check_assim_models`（新增：窗格里没有三选一切换、没有 .sw-hint、有“返回直接模拟”）、`check_layout`、`check_left`、`check_shell` 全部通过，并看了截图。

### 三维场景里的反演/同化：左栏跟着操作走，只换中间窗格（2026-12-01，前端结构调整，不改引擎与数值）

- **问题。** 选了“地表温度反演”再点“三维场景”，左栏变成三维正向模拟的那一套（计算模型卡片、场景输入、仿真模拟），看起来就是“跳转到了正向模拟”。上一节的修正只是让操作在切换时不丢，并在左栏顶部加了一个提示块，布局本身仍是正向模拟的。用真实鼠标事件复现确认操作并没有重置，但画面确实像跳转。
- **现在。** 界面由两个互相独立的值决定：场景类型（三维 / 二维）和操作（模拟 / 反演 / 同化）：
  - **直接模拟 × 三维场景**：原来的三维布局，不变（左栏计算模型与场景输入，中间三维视口，右栏检查器）。
  - **其余所有组合**（二维影像的任何操作；三维场景的反演/同化）：同一个“操作外壳”——左栏 = 该操作的设置，右栏 = 运行与检查；**切换三维/二维只换中间窗格**：二维影像地图 ↔ 三维视口。选了地表温度反演再点“三维场景”，左栏仍是反演设置（与二维时 innerHTML 逐字一致），中间是三维视口。
  - 三维视口是把原来的三维窗格（`.viewport-panel`）整个搬进外壳中间，不是重画：三维的渲染与交互保持原样，返回经典布局时搬回原位。
  - 三维场景的反演/同化目前没有引擎能力：外壳右栏显示“尚未接入引擎”说明卡片（标题含当前三维模型，如“地表温度反演 · 三维场景 · VoxelEB”，换模型时刷新），带“返回模拟”和“在二维影像中进行”；运行按钮、`F5` 都不会去跑二维或正向模拟，`Ctrl+S` 在三维中间时保存的是三维工程。标题栏在三维中间时显示“三维场景”与三维工程名，二维专用的“气象强迫数据”按钮与二维统计卡片隐藏。
  - 入口：中间窗格顶部（三维视口里、二维地图上方两处）的 `三维场景 | 二维影像` 开关、`F7`、“像元模型”卡片与菜单；操作入口：“反演”“同化”菜单、右栏“返回模拟”、二维里的“直接模拟”。操作只被这几处改变，选模型/场景不改操作。
  - 启动时主界面采用工作台草稿里保存的操作（此前刷新后两边不一致：二维仍是上次的反演，主界面却当作“模拟”）；场景类型默认三维。
- **代码。** `main.js` 新增 `viewKind` 与 `applyLayout()`（唯一决定显示什么、搬动三维窗格的地方）、`mountViewport()`；`workspace.js` 新增 `setCenter()`、`onOperationChange` 回调、`centerKind`（三维中间时运行禁用、F5/Ctrl+S 交给主界面）；删除上一版的左栏顶部提示块（`#operationBlock`）及其样式。
- **检查。** `npm run build:gui` 通过，`npm test` 76 项通过。无头 Edge 用**真实鼠标事件**（`Input.dispatchMouseEvent`，之前用 `element.click()` 没复现出体验问题）走查 `check_layout`：经典三维布局；二维里选地表温度反演→点“三维场景”：外壳保持、中间换成三维视口、左栏与二维时一致、三维视口尺寸与画布正常、右栏说明卡片、无模型卡片；点回二维后三维窗格回到页面；三维视口里的开关；三维里用菜单换面元模型仍保持反演；F5 不运行；F7 往返；右栏“返回模拟”回到经典布局且三维窗格回原位、画布有尺寸；同化×三维/二维；共用信息同步；刷新后（草稿里带反演）一致；整个过程无页面异常。并更新了左栏、同化、场景切换三个旧脚本。**未做**：三维场景自己的输入（场景尺寸、对象、材质、气象）在“三维场景的反演/同化”布局下暂时进不去（左栏是反演设置，右栏是说明卡片），需要时点“返回模拟”回到经典布局——这块等三维反演/同化的设置定下来再放进外壳；三维场景的反演/同化设置与引擎；真实数据的完整运行；英文界面核对。

### 修正：选三维模型不再把操作重置成模拟，F5 也不再绕过（2026-12-01，仅前端逻辑）

> **已被取代（同日）：** 本节里“左栏顶部的操作提示块”这一做法已被上面“三维场景里的反演/同化：左栏跟着操作走，只换中间窗格”替换：现在三维场景里选反演/同化时使用同一个操作外壳，说明卡片在右栏，不再有左栏顶部提示块。其余内容（操作与场景类型独立、选模型不改操作、F5 守卫、共用信息同步）仍然有效。

- **问题。** 选了“地表温度反演”之后再选三维场景，会立刻掉回正向模拟——“三维场景绑定了正向模拟”。原因有两处，都是前一版留下的：(1) 左栏的 面元/体元 模型卡片和“模拟”菜单里的模型项，点击后会把操作强制重置为“模拟”（代码里写着“选了三维计算模型 = 回到模拟”）；中间的 `三维场景 | 二维影像` 切换本身是对的。(2) 三维里选了反演/同化后，运行按钮虽然禁用、标成“运行反演”，但 **F5 仍直接调用正向模拟的 `runSimulation`**。
- **现在。** 选模型/场景（面元、体元、像元、光线追踪；左栏卡片与“模拟”菜单，三维或二维里选都一样）只决定场景，不改当前操作。操作只会被这几处改变：“反演”“同化”菜单、提示块里的“返回模拟”、二维里的“直接模拟”。F5 与运行按钮共用的入口增加了守卫：三维场景里当前操作是反演/同化时不运行，提示“三维场景的这项操作尚未接入引擎”。提示块标题之前只在进入时写一次，换模型后仍显示旧模型名（如换成面元后还写 VoxelEB），现在随模型刷新；提示块与按钮新增的文字补了英文翻译。
- **检查。** 复现脚本三条路径（二维选反演→切三维；三维选反演→点体元卡片；二维选反演→菜单选面元）修复前后两条会掉回模拟、修复后全部保持反演；`check_shell` 新增 8 项（卡片换模型、菜单换模型、F5 不运行、二维里用菜单回三维、只有“返回模拟”才回到模拟、标题随模型变化），`npm test` 76 项、左栏与同化脚本全部通过。**仍未做**：三维场景的反演/同化设置与引擎。

### 同化窗格按“场景 → 背景模型”重组（2026-12-01，仅界面，不改引擎与数值）

- **问题。** 同化窗格是在没有 PixelRT / PixelEB 这两个独立求解器的年代做的：左栏顶部的“模拟模式”RT/EB 卡片与同化各自为政，“同化观测”分组只有观测类型和文件，被更新的量和背景模型都藏在说明文字与引擎默认值里。
- **现在。** 同化时左栏是：运行方式 → **同化设置** → 背景场 → 共用的正向输入。“同化设置”按“场景 → 背景模型 → 更新的量 → 观测”组织：
  - 场景：二维影像（操作与场景类型是两个独立维度，每种场景有自己的模型；三维场景的同化在三维视图里）。
  - 背景模型：**PixelRT · 给定组分温度 | PixelEB · 气象强迫能量平衡**（即原来顶部的“模拟模式”卡片，同化时并入这里；直接模拟时卡片仍在顶部）。分组标题右侧显示“二维影像 · PixelEB”。
  - 更新的量（随模型变化）：PixelRT → Tss、Tsh、Tcs、Tch；PixelEB → 土壤水分、Vcmax25（只更新 C3/C4 且 LAI > 0 的植被像元）；有光学反射率观测时两者都再加 LAI；协同同化 → LAI、土壤水分、Vcmax25，四组分温度由能量平衡给出。
  - 观测：观测类型（亮温 / 地表温度 / 组分温度）、观测数据、光学反射率、附加视角。**观测类型对两个模型都可用，所以不按模型过滤**（引擎两种背景都支持这三类）；差别在更新的量、背景场的来源，以及协同同化只用 PixelEB。
  - “背景场”（原“温度来源”）紧跟在同化设置后面，随背景模型显示 RT 的四组分输入或 EB 的气象强迫。
- **协同同化。** 只用 PixelEB：点“协同同化”仍会自动选 PixelEB；协同同化时改选 PixelRT，则退回普通同化并提示“已改为普通同化”。
- **三维一侧。** 三维场景里选同化的提示块标题改为“同化 · 三维场景 · <当前三维模型>”（如 VoxelEB），不再叫“像元同化”（那是二维影像里 PixelRT/PixelEB 的叫法）。三维场景的同化设置项仍待引擎接入。
- **检查。** `npm run build:gui` 通过，`npm test` 76 项通过；无头 Edge 脚本走查：直接模拟顶部仍是模拟模式卡片、同化时卡片并入同化设置、分组顺序、PixelRT/PixelEB 两个模型下“更新的量”与背景场随之变化、有光学反射率时加 LAI、协同同化→改选 PixelRT 退回普通同化并提示、观测设置仍可用、切回直接模拟后模型选择保持、切到三维后提示块标题；并重跑了此前的左栏与场景切换脚本。**未做**：三维场景的同化设置；背景误差、观测误差、迭代参数等仍是引擎内置默认值，界面不暴露（背景误差与迭代参数在引擎里是常量，暴露需要改引擎）；用真实数据跑一次完整同化。

### 操作 × 场景类型：三维场景 / 二维影像只是场景的描述（2026-12-01，仅界面与前端逻辑，不改引擎与数值）

> **已被取代（同日）：** 本节里“左栏顶部的操作提示块”这一做法已被上面“三维场景里的反演/同化：左栏跟着操作走，只换中间窗格”替换：现在三维场景里选反演/同化时使用同一个操作外壳，说明卡片在右栏，不再有左栏顶部提示块。其余内容（操作与场景类型独立、选模型不改操作、F5 守卫、共用信息同步）仍然有效。

- **想法。** 模拟、反演、同化是**操作**；三维场景、二维影像只是**场景的描述**。不是“模拟只有三维、反演只有二维”，同一个操作可以基于三维场景，也可以基于二维影像。
- **场景切换。** 两个视图的中间窗格顶部都有 `三维场景 | 二维影像` 切换（`F7` 同样切换）。顶栏标识旁原来的“遥感影像 ›”按钮、二维标题栏里的“← 三维场景”按钮都去掉了；“像元模型”卡片与“模拟”菜单里的像元项仍可进入二维。
- **操作对当前场景生效，并随场景保持。** “反演”“同化”菜单作用于当前场景：二维影像里直接在左栏配置（见上一节）；三维场景里**不再自动跳到二维**，而是在左栏顶部显示“操作”提示块，运行按钮改为“运行反演/运行同化”并暂时禁用，提示块里有“返回模拟”和“在二维影像中进行”。切换场景类型时操作保持不变：在三维里选了反演，切到二维就是那个反演；在二维里做着同化，切到三维会看到“像元同化 · 三维场景”提示。选三维模型只决定场景、不改操作（见下面的修正）。**三维场景的反演与同化目前没有引擎能力**，所以只留位置与提示（设置项接入后出现在该提示块的位置）。
- **共用信息同步。** 切换场景类型时，把离开的一侧自上次同步以来**改过**的共用字段带到另一侧：纬度、经度、时区、观测天顶角、观测方位角（三维：`meteo.latitude/longitude/timezone`、`sensor.vza/vaa`；二维：常数形式的 `surface.latitude/longitude`、`displayTimezone`、`view.vza/vaa`，已指向栅格文件的字段不动）。另一侧自己的值不会被默认值覆盖（用每侧各一份“上次同步后”的快照判断是否改过；页面重新加载后二维草稿的值同样保留）。同步时弹出“已同步共用信息”提示。规则与测试见 `src/renderer/src/shared-sync.js`、`tools/test-shared-sync.mjs`。**没有同步的**：过境时刻（只存在于二维影像，三维只有年份与手动太阳角）、天空（二维按过境时刻逐像元算太阳，没有手动太阳角）、DEM 文件（三维读取 DEM 有载入副作用，暂不跨视图推送）、年份与其余输入。
- **统一工程。** 修复 `project-unified.js` 的 `streamSceneToEngine`：此前不带 `inversion` 与 `assimilation`，统一工程一旦接通 STREAM 段就会丢掉反演与同化设置（`runtime-principles.md` 标为“若接通即 P0”）；现在带上，并有回归测试。统一工程的 STREAM 转换仍没有生产调用点，本次同步没有走统一工程文件，而是在内存里按同一份共享层定义做字段级同步。
- **界面文字。** 三维“地理与时间”面板提示、二维“位置与过境时刻”“观测几何”提示、“场景输入”和“影像模拟输入”的小标签改为与上述同步规则一致；三维视口里的“计算域 X…”标签从顶部居中移到工具栏下方靠左（切换使工具栏变宽，会盖住它）。
- **检查。** `npm run build:gui` 通过，`npm test` 76 项通过（新增 `test-shared-sync.mjs` 8 项：读写与对账规则、不覆盖栅格字段、往返不回弹、统一工程不丢反演/同化）。无头 Edge 脚本走查：场景切换双向、顶栏按钮与返回按钮已去掉、三维里选反演不跳转并出现提示块且运行按钮禁用、“在二维影像中进行”带着该反演过去、二维同化切到三维保持并切回仍在、“返回模拟”恢复运行按钮、共用信息双向同步与“不被默认值覆盖”、重新加载后二维草稿保留、`F7` 与“像元模型”卡片；并重跑了左栏分组检查（6 个入口无额外窗体、无重复输入）。**未做**：三维场景的反演/同化设置与引擎、过境时刻与天空的同步、DEM 同步、英文界面下的完整核对、窗口宽度小于 1280 px 时的目视核对。

### 反演、同化的设置并入左栏，不再另开窗体（2026-12-01，仅界面，不改引擎与数值）

- **结构。** 遥感影像工作台的左栏统一为：[该分析特有的设置] + [与正向模拟共用的输入]。点“反演”：左栏顶部是“返回直接模拟”，接着是该反演的设置分组，再是共用输入；点“同化”：左栏是“运行方式”，紧接着“同化观测”分组，再是完整的正向输入。中间影像区、右侧结果区保持不变。此前反演是居中的模态弹窗（`showModal`），左栏是空的，弹窗里还自带一份与正向模拟重复的时间、观测几何、地表输入和光学波段；同化则嵌在“运行方式”里。（本日先做过一版“停靠在左栏右侧的窗口”，随后按要求改为直接放左栏，该版已移除。）
- **各分析的分工。** 反演特有设置 / 与正向共用的输入（每项只出现一份）：
  - 地表温度反演（分裂窗）：分裂窗系数、各观测栅格、热红外发射率 / 位置与过境时刻。
  - 地表组分温度反演：热红外观测（含掩膜）、四组分温度背景与先验 / 位置与过境时刻、地表输入。
  - 叶面积指数、叶绿素反演：地表反射率与掩膜 / 位置与过境时刻、观测几何、地表输入（叶面积指数反演里不含 LAI）、光学波段。
  - 同化与协同同化：观测类型、观测数据、光学反射率、附加视角 / 完整正向输入。
- **反演不再提供“输入经纬度”。** 反演运行时位置固定按地表类型栅格的地理参考换算、经纬度输入被丢弃（`runPayload`），原反演窗体里也没有这一项；反演时左栏的“位置与过境时刻”只显示过境日期、时刻和显示时区。
- **其他。** 顶部运行按钮在反演时由“配置反演”改为“运行反演”；输入不全时点运行，问题列在右侧“运行前检查”里，并跳到第一个出错的输入。`tools/test-stream-lai.mjs` 的断言由“使用 `showModal()`”改为“工作台里没有 `<dialog>`，反演设置是左栏的分组”。
- **检查。** `npm run build:gui` 通过，`npm test` 68 项通过。无头 Edge 逐个点击 6 个入口（地表温度、地表组分温度、叶面积指数、叶绿素反演，同化，协同同化）：工作台内没有任何 dialog，左栏内输入没有重复项，影像区紧贴左栏、宽度正常；交互检查——LSCT 里添加热红外观测、输入不全时点运行右侧列出问题、返回直接模拟后左栏恢复完整正向输入、同化切换后“同化观测”出现在“运行方式”下面并随观测类型更新提示、切回直接模拟后消失。**未做**：真实数据的完整反演/同化运行（只验证界面）、窗口宽度小于 1280 px 时的目视核对、英文界面（本工作台的新增文字沿用现状，没有加翻译）。

### 界面标识改为 STREAM STUDIO（2026-12-01，仅界面文字，不改引擎与数值）

- 蓝红标识原来是蓝色“RTLab”+ 红色“stream-engine”（三维场景工作台、关于对话框、模型布局页为“STREAM”）；统一改为蓝色“STREAM”+ 红色“STUDIO”，同时改了无障碍标签（`aria-label`）。涉及 `src/renderer/index.html`、`src/renderer/public/model-layout/parallel.html`、`src/renderer/src/stream/workspace.js`、`src/renderer/src/main.js` 四处；样式类名不变。页脚署名“出品: RTLab”未改。已执行 `npm run build:gui`，产物里是新标识；未做截图核对。
- 引擎状态与相关文字去掉引擎名：左下角“stream-engine 待命 / stream-engine Facet 待命”改为“SE 待命 / SE Facet 待命”（SE = 引擎），“正在检测 stream-engine...”改为“正在检测引擎...”，遥感影像工作台右上角“STREAM 就绪”改为“SE 就绪”，标题“遥感影像模拟 · STREAM”改为“遥感影像模拟”，侧栏“stream-engine 专用”改为“三维专用”，参考页小标题“STREAM / stream-engine”改为“Stream Studio”，“定义 stream-engine 对象属性”改为“定义对象属性”，以及关于对话框、引擎路径提示、日志、服务端“不允许的引擎路径”报错里的对应字样；`i18n.js` 的键与正则同步修改。**未改**：气象路径占位值“stream-engine 内置气象数据”（`server.mjs`、`histream_weather.py` 按它判断，是数据标识不是显示文字）、工程文件格式里的 `HiStreamProject`、`engines.scene` 等内部名称，以及少数说明段落里的“STREAM”字样。
- 顶部两行对调：第一行是标识与工程名（及运行/停止等按钮），第二行是菜单栏（项目、模拟、反演、同化、结果、分析、帮助）。`index.html` 里 `<header class="topbar">` 移到 `<nav class="menubar">` 之前（键盘 Tab 顺序随之改变）；`styles.css` 的 `#app` 行高由 `30px 58px 1fr 28px` 改为 `58px 30px 1fr 28px`。遥感影像工作台原来盖在菜单栏之下（`inset:30px`），现在盖住整个窗口：第 1 行是它自己的标题栏，第 2 行留给浮在其上的菜单栏（`z-index:18`），第 3 行是工作区；浏览器窄屏（< 980 px，桌面版最小宽度 1100 不受影响）标题栏会换行变高，此时工作台退回到两行之下。检查：`npm run build:gui` 通过，无头 Edge 实测主界面各行纵向位置为 标识行 0–58、菜单行 58–88、内容 88 起，遥感影像工作台为 标题栏 0–58、菜单 58–88、工作区 88 起，两种界面下菜单下拉都正常显示；`npm test` 68 项通过。
- 顶栏标识右边的“遥感影像 ›”跳转按钮去掉；遥感影像工作台从“反演”“同化”菜单进入（原本这些菜单项就打开它），`F7` 与“模拟 → 像元模型”仍可进入。`main.js` 里对该按钮的禁用逻辑一并删除。
- 检查：`npm run build:gui` 通过，构建产物里不再含上述旧字样；`npm test` 68 项通过；用无头 Edge 经 DevTools 协议截图核对：主界面左下角为“SE 待命”，顶栏没有“遥感影像”按钮，从“同化 → 配置像元同化…”进入工作台，标题为“遥感影像模拟”、状态为“SE 就绪”、标识为 STREAM | STUDIO。


### 同化：EB 背景拒收、输出侧采用掩膜与一致性诊断（2026-12-01，改变数值，仅影响被标记的像元）

依据 2026-12-01 对模拟、反演、同化流程的评审（`C:\work\streamsim\streamstudio-sim-inv-da-review-2026-12-01.md`）的近期项。

- **EB 背景未闭合不做同化。** `EbOutcome`（`assimilation.h`）新增 `converged`、`meltLimited`、`stabilityLimited`，由 `pixeleb.cpp` 的 `solveAtControls` 填充。隐式导数以过境节点 R(T,x)=0 为前提，未闭合的节点按“不可线性化”处理：背景处未闭合则该像元不分析，候选点未闭合则回溯线搜索视为评估失败。`scene_summary.json` 的 `assimilation.ebBackgroundRejectedPixels` 计数（含背景求解直接失败的像元）。
- **QA 联动采用。** 新增 `assimilation.adoptRejectBits`（缺省 20 = 位 2 越界/控制量触界 + 位 4 病态；服务端透传并校验为 uint16）：分析 QA 带这些位的像元不采用分析场，组分温度、LAI、土壤水分、Vcmax 回退背景，`analysis_fluxes.tif` 置 NaN，成像用背景状态；位 8/9/10/11 仍只标注。`adoptRejectBits=0` 恢复旧行为。**兼容性**：此前带位 2/4 的像元现在回退背景。合成检查（北京 MODIS 示例 10×10 窗口、EB、LST 观测）：观测 = 背景 LST + 3 K 与 −15 K 时没有像元被回退，产品与旧引擎逐位相同；+15 K 时 99 个同化像元中 41 个因控制量触界回退背景，`adoptRejectBits=0` 时与旧引擎逐位相同。
- **一致性诊断。** `scene_summary.json` 的 `assimilation.consistency`：`meanCostPerObservation`（ΣJ_a/Σm）、`observationCostPerFreeObservation`（ΣJ_o/Σ(m−DFS)）、`rmsOmbK`，期望值约 1；同一窗口观测 = 背景 + 3 K 时前两者为 8.55 与 8.86，指出“一个控制量无法解释的整体偏差”。另新增 `adoptedPixels`、`rejectedAnalysisPixels`。`analysis_qa.tif` 由 9 个波段追加到 12 个：10 O−B RMS、11 σ 缩小到 0.9 以下的控制量个数（DFS 对控制量求和，掩盖了其余控制量没有信息）、12 是否采用；前 9 个波段不变（`tools/test-assimilation-contract.py`、`test-stream-fixes-20261121.py` 的波段数断言已改为 12）。
- **服务端。** 同化与 LST/LSCT 反演同时请求时以同化为准、忽略反演并在 `warnings` 里提示（此前静默丢弃 `inversion`；本批先改成报错、随后按健壮优先改为 warning，见下一节）。
- **文档更正。** `lst-lsct-inversion.md` 称旧反演设置打开时转为同化，核对代码为死代码（`workspace.js:320` 把同化模式压回模拟），没有静默改结果的路径，已更正。
- **检查（最低级）。** 引擎 Release 增量构建通过；`tools/test-assimilation-contract.py` 24 项通过（含新增 3 项：越界分析不采用/`adoptRejectBits=0` 恢复、线性高斯问题下代价与 O−B RMS 手算核对）；EB 用例 `test_eb_assimilation_cost_and_stop_classes` 通过。未跑：全量回归、`test-stream-jacobian.py`（导数代码未改）、GUI 构建。

### 健壮优先：可疑就标注，不中止（2026-12-01，STREAM；改变失败行为，不改正常运行的数值）

依据“工业级 = 中间出错也要有结果，能跑出来是第一要务，精度与细节闭合不追求”的定义。原则：**可疑处标注（warnings / QA 位 / skipped / degraded），但不退出。**

- **PixelEB 收敛不再中止。** 未收敛像元比例超过 `maxUnconvergedFraction`（缺省 50%）时，原先整次运行中止（退出码 6、无产品）；现在降为警告，照常输出，`convergenceStatus=warning`，`warnings` 写明时次与比例，退出码 2。实测：标准示例 005（MODIS 北京 EB，3×3）的第 3 个起转时次 6/9 像元未收敛，**旧引擎在这里就以退出码 6 失败、没有任何产品**，新引擎照常出产品并标注。FacetEB/VoxelEB 仍按原语义中止，未改。
- **像元级容错。** `ParallelError` 增加 `tolerate/report`：成像、PixelEB 求解（起转节点出错则该像元退出行进）、LST 与 LSCT 反演、同化的逐像元循环里，单个像元抛异常只让该像元无效（空值或回退背景，QA 位 3），其余像元继续。此前任一像元抛异常，整阶段的其余像元全部跳过并中止。
- **阶段级降级。** 同化或 LST/LSCT 反演整段失败（观测文件缺失、波段数不符等）时退回背景场正向模拟并照常输出：`assimilation.skipped`/`inversion.skipped`=true 与 `reason`，`runMode=simulation`。
- **运行标注。** `scene_summary.json` 新增 `warnings`（数组）与 `degraded`（布尔）；引擎日志的“警告：”行在服务端显示为 warning 级。不改退出码。
- **提交期宽容（服务端 `sanitizeScene`）。** 可恢复问题不再拒绝提交，而是在拷贝上修复并由 `sceneWarnings` 返回：`temperature.energy` 越界/非法取值（忽略，用缺省）、RT 下 `diffuseFraction=-1`、`spinupHours` 越界、同化的 σ/波长/QA 位掩码/观测层级/来源标识/可选文件缺失/`uncertainty` 与 `covariance` 同给/重复视角、协同同化缺条件（改普通同化）、同化观测文件不可用（退回直接模拟）、反演与同化同给（以同化为准）。仍然拒绝：过境时刻非法、必需的地表栅格缺失或无效、没有任何任务。**兼容性**：此前会被拒绝的提交现在会运行；旧的“越界则抛错”的测试已改为“越界则告警”。
- **未做。** 单像元异常没有自然的注入手段，只有代码审查与对称实现，未做注入测试；面元法缺地理参考 DEM 等仍抛错（回退为水平面需要改 `const` 配置）；stream-engine 侧的同类改动。服务端“失败运行不列产品”（S6）保持原样。
- **检查（最低级）。** 引擎增量构建通过；新增 `tools/test-stream-robustness-20261201.py` 6 项（超阈值不中止、缺观测文件降级、波段数不符降级、缺反演观测降级、单像元 RT 干净运行不误报 degraded、标准示例带标注运行）全部通过；既有 `test-assimilation-contract.py` 24 项、`test-stream-fixes-20261121.py` + `test-stream-review-20261124.py` + `test-stream-bugs-20261124.py` 共 52 项、`npm test` 68 项通过；`test-assimilation-config.mjs`（11 项）与 4 个服务端 Node 测试文件通过（把“越界抛错”的断言改成“越界告警”）。未跑：全量回归、`test-stream-jacobian.py`、GUI 构建、stream-engine 引擎回归。

### 工程目录合并到 tests/（2026-11-27，不改引擎与数值）

- 内置示例（`assets/examples`）与研究案例（`tests/research-cases`）合并到 `tests/`，不再区分回归、示例或研究案例：`001-maize`（含 `crop_gpp_npp/`）、`002-rainforest`（含 `forest/`）、`003-urban`（含 `urban_block/`）、`004-yanqing`、`005-modis-beijing-eb`、`006-landsat-beijing-eb`、`007-beijing-multisensor`，共享输入 `tests/inputs/`，内置示例索引 `tests/catalog.json`。正向与反演（同化）测试放在同一个案例目录里，由工程 JSON 区分。详见 `tests/README.md`。
- 服务端 `EXAMPLES_ROOT` 由 `<资源根>/assets/examples` 改为 `<资源根>/tests`；目录清单条目新增可选 `folder`（用户目录里副本的文件夹名，005–007 沿用 `modis_beijing_eb` 等旧名）。`tools/stage-package-assets.mjs` 按 `tests/catalog.json` 把示例整理到 `.packaging/tests/`，`electron-builder.yml` 增加 `.packaging/tests → tests`。**已发布的 2.1.0 安装包仍按旧布局（`resources/assets/examples`）**，从下一个安装包起读新布局；旧安装包与新源码不能混用资源。
- `tools/regression/cases.mjs` 新增 `EXAMPLE_DIRS`（示例名 → `tests/` 下目录），`prepare.mjs` 据此取示例；`007-beijing-multisensor/run_all.mjs` 的仓库根由上三级改为上两级。`docs/cases/manifest.json` 的 925 项路径与哈希已同步。
- 检查：27 个工程用当前引擎在 scratch 副本里各跑通一遍——17 个 stream-engine 工程与 4 个旧格式（`stream-studio-project` v1，经服务端 `/api/run` 转换）工程退出码 0（取各自气象窗口的前 3 个节点，RT 工程开成像）；005、006 全图运行失败像元为 0；007 的 24 次运行全部成功；示例接口列出 6 个并能打开；打包整理（stage）通过，内容与 2.1.0 包内示例逐文件相同（除 007 的 README 与 `run_all.mjs` 的路径改动）。不需要升级任何工程格式。未检查：运行结果的数值与旧结果的对比，D 盘外部工程（按要求暂不测试）。
