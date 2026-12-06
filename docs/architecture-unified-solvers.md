# Stream Studio 统一架构设计（详细版）

**七个求解器 × CPU/GPU 并行 · stream-jax 可微重构 · stream-proxy 神经代理**

| 项 | 内容 |
|---|---|
| 状态 | 2026-11-29 设计基线。第 2 章记录设计时的源码快照，第 3 章起描述目标方案。当前实现入口见下方说明。 |
| 日期 | 2026-11-29 |
| 范围 | 引擎执行层重整、CPU/GPU 双后端、可微重构、神经代理、反演层接口、服务端与 GUI 的配套改动、迁移路线 |
| 依据 | 第 2 章的现状全部来自读源码与现有文档（带 `文件:行号` 或函数名）；第 3 章以后都是方案。工作量、性能数字凡未注明"实测"的都是估计 |
| 相关文档 | `docs/code-modules.md`（运行链）、`docs/runtime-principles.md`、`docs/streamjax-refactor-plan.md`、`docs/differentiable-inversion-and-surrogate.md`、`docs/stream-unified-workflow.md`、`docs/stream-scope.md`、[JAX 统一模块说明](../python/stream-jax/docs/unified-modules.md)和[JAX 模块注册表](../python/stream-jax/registry/modules.md) |

2026-12-01 的[源码入口索引](../README.md#源码与模型入口)记录已落地的目录。生产运行统一调用 `models/engine/` 构建的 `stream-engine.exe`。可微物理与当前 JAX 反演 API 位于 `python/stream-jax/`，FacetEB 代理训练与导出位于 `python/stream-proxy/`。早期 autograd 对照在 `python/stream-inv/examples/`。下文保留设计时的拆分方案和迁移映射。

---

## 目录

- [0. 阅读说明与术语](#0-阅读说明与术语)
- [1. 目标、非目标与约束](#1-目标非目标与约束)
- [2. 现状](#2-现状)
- [3. 总体架构](#3-总体架构)
- [4. 统一数据模型与切口](#4-统一数据模型与切口)
- [5. 统一阶段流水线与七个求解器的阶段映射](#5-统一阶段流水线与七个求解器的阶段映射)
- [6. stream-engine：原生引擎](#6-stream-engine原生引擎)
- [7. 各求解器的 CPU / GPU 详细方案](#7-各求解器的-cpu--gpu-详细方案)
- [8. 命令行、协议、运行清单与构建](#8-命令行协议运行清单与构建)
- [9. 工程格式、服务端与 GUI](#9-工程格式服务端与-gui)
- [10. stream-jax：可微重构](#10-stream-jax可微重构)
- [11. stream-proxy：神经代理](#11-stream-proxy神经代理)
- [12. stream-inv：反演与同化](#12-stream-inv反演与同化)
- [13. 统一算子契约](#13-统一算子契约)
- [14. 验证与测试体系](#14-验证与测试体系)
- [15. 性能与规模](#15-性能与规模)
- [16. 迁移路线](#16-迁移路线)
- [17. 风险与对策](#17-风险与对策)
- [18. 需要确认的决定](#18-需要确认的决定)
- [附录 A 名称映射](#附录-a-名称映射)
- [附录 B 源文件迁移映射](#附录-b-源文件迁移映射)
- [附录 C 环境变量与控制字段映射](#附录-c-环境变量与控制字段映射)
- [附录 D 单源核示例](#附录-d-单源核示例)

---

## 0. 阅读说明与术语

### 0.1 读法

- 只想知道"最终长什么样"：读 1、3、4、5 章与 6.1 节。
- 要动原生引擎：读 6、7、8 章与附录 B、D。
- 做可微与代理：读 4、10、11、12、13 章。
- 排期：读 16、18 章。

### 0.2 术语

| 术语 | 含义 |
|---|---|
| 求解器（solver） | 一种可独立运行的正向模型：`facetrt`、`faceteb`、`voxelrt`、`voxeleb`、`raytracing`、`pixelrt`、`pixeleb` |
| 族（family） | 共享同一容器与交换结构的求解器组：Facet、Voxel、Pixel；Ray 单列 |
| RT / EB | RT：组分温度给定，只做辐射传输与成像；EB：组分温度由能量平衡与时间推进求得 |
| 实现（impl） | 同一求解器的三种实现：`engine`（原生 C++）、`jax`（可微）、`proxy`（神经代理） |
| 后端（backend） | 原生实现的执行设备：`cpu`、`gpu`、`auto`；诊断用 `vk-cpu`（lavapipe） |
| 容器 | 计算的基本几何单位：三角面元（两侧）、体元、像元 |
| 单元类别 | 容器内部的物理类别：叶、地面、墙板、薄壳、水面、光伏、船体（面元）；植被、土壤、建筑、水体（体元）；土壤、叶（像元） |
| 状态 | 日照 / 阴影（STREAM 称光照 / 阴影） |
| 切口（cut point） | 阶段之间的数据交接面，编号 C0–C5（第 4.4 节）；三种实现在切口上可以互换 |
| 单源核（single-source kernel） | 同一份源文件同时编译为 GLSL（GPU）与 C++（CPU）的逐单元计算函数 |
| 宿主钩子（host hook） | 单源核需要、但两端实现不同的函数（求交、遍历、随机数），由各端在包含核之前提供 |
| 逐位相同 | 输出文件的每个浮点数二进制完全相同 |
| V0–V5 | 验证阶梯，沿用 `unified-modules.md` 第 7 节；V0 编译与烟测，V1 解析或文献，V2 对引擎值，V3 梯度对差分，V4 端到端对引擎运行，V5 跨引擎同输入 |

---

## 1. 目标、非目标与约束

### 1.1 目标

| 编号 | 目标 | 完成的标志 |
|---|---|---|
| G1 | 执行层统一为 7 个求解器，STREAM 的 RT / EB 改为 `pixelrt` / `pixeleb` | GUI、服务端、命令行、运行清单、结果目录都只出现这 7 个名字（兼容入口除外） |
| G2 | 每个求解器有**真正的** CPU 并行版本与 GPU 并行版本 | 7 × 2 = 14 个组合都能对第 14 章的对照用例跑通，并满足对应的一致性判据 |
| G3 | CPU 与 GPU 共享物理代码，不再出现两份手写的同一公式 | 逐单元物理在 `engine/kernels/` 只有一份；CI 能检测出某个核只被一端使用 |
| G4 | 可微重构 stream-jax 覆盖 7 个求解器，按同一套阶段与切口组织 | `streamjax.solvers.<name>.run()` 可从任一切口开始、在任一切口停止；与引擎的 V2/V4 记录在注册表 |
| G5 | 神经代理 stream-proxy，有单元级、场景级、跨尺度三种粒度 | 至少一个单元级 EB 代理与一个场景级代理带代理卡片、误差协方差和越域检测 |
| G6 | 三种实现经同一个算子契约互换，反演层只认契约 | `stream-inv` 中没有 `import` 任何实现内部模块 |
| G7 | 重整过程中软件始终可用 | 每个迁移阶段结束时旧入口仍能跑、回归用例通过 |

### 1.2 非目标

- 不新增物理过程（植被生长、水碳收支、降水、新的城市六组分模型等）。
- 不改变物理结果。凡是会改变数值的地方（例如 FacetRT 的 CPU 从栅格可见性换成 Embree 可见性），都单列成开关，默认值的变化要单独决定。
- 不做多 GPU、分布式集群调度（只保留设备选择）。
- 不做 out-of-core（超出主机内存的场景）；列为 17 章的后续研究项。
- 不做几何（顶点位置、体元占据）的可微；可微只沿固定拓扑对连续参数求导。

### 1.3 约束（来自用户既有决定与现有工程规则）

1. **场景规模与运行效率优先于精度**（2026-11-26 用户决定）。CPU 版本的首要价值之一是越过显存上限。
2. **结果可追溯**：沿用 `write-build-manifest.mjs` 的源码哈希与引擎哈希、运行清单的 `execution` 字段。
3. **重构不改数值**：拆分、搬家、单源化每一步都要求与改前逐位相同，做不到的写明原因（如浮点重结合）。
4. **工程文件向后兼容**：磁盘上的 `stream-studio-project` 与 STREAM 的 `stream-image-config v2` 旧工程都必须能打开、能跑。
5. **JAX 侧的规则不变**：一个 ID 一个公开函数、设置进 `defaults.toml`、`mode="engine"` / `"exact"` 两种求解模式、面积口径只在适配函数里换算（`unified-modules.md` 第 4、8 节）。
6. **测试环境**：Python / JAX 在 WSL2 中运行（JAX 0.7.2 + CUDA 12.9，不升级），本机 `python` 是应用商店占位程序。

---

## 2. 现状

### 2.1 仓库与进程结构

```
前端 src/renderer ──HTTP/SSE──> server.mjs + server/* ──spawn──> stream-engine.exe（C++/Vulkan，models/engine）
                                                    └──spawn──> stream-engine.exe  （C++/OpenMP，models/stream）
```

- 两个引擎是两个独立的 CMake 工程。`models/engine` 依赖 Vulkan、GDAL、Eigen、OpenCV、OpenMP、nvpro_core；`models/stream` 依赖 GDAL、netCDF、OpenMP，不依赖 Vulkan。
- 服务端与引擎只通过四种方式耦合：命令行与环境变量、运行目录中的输入文件、stdout 行协议、退出码（`code-modules.md` 1.3 节）。
- 三维模式 的工程：磁盘上是 `stream-studio-project`，运行时由服务端转为 `stream-engine-project`；面元核心再经 `facetInputView` 把 JSON 在内存里转成旧式 XML 标签读取（`facetrtcore.cpp` FC:3787）。
- GUI 的模式表 `PROJECT_MODES = ['eVoxelEB','eFacetEB','eFacetRT','eVoxelRT','eRaytracing']`（`project-schema.js:31`）；STREAM 走独立的 `/api/stream/*` 路由（`server/stream/index.mjs:701`）。

### 2.2 七个求解器的现状

#### 2.2.1 FacetRT

- 入口 `runFacetRTCore`（`facetrtcore.cpp` FC:5816），`facetrtcore.cpp` 单文件 9387 行、619 KB。
- 运行链：`loadProjectScene` → `facetRTParametersFromInput` → 后端分支 → `writeWebResult`。GPU：`initialize → setGeometry → setGroundFacets → buildVisibilityGraph(40 方向) → computeSunlitFraction → fillUnsampledSunlit → solve / runGpuSpectral`。CPU：`buildCpuGraph → computeCpuSunlit → fillUnsampledSunlit → solveCpu / incidentIrradianceCpu`（`code-modules.md` 6.5 节）。
- 后端：`cpu | gpu | auto`，`auto` 在 GPU 抛异常时回退 CPU（FC:5880-5895）。
- **CPU 与 GPU 的可见性算法不同**：GPU 默认 `auto`（ray query 优先，不支持时回退栅格）；CPU 只有栅格（A-buffer，溢出时扩层重跑）。两者约有 1% 的采样差异（2026-11 实测记录）。
- CPU 可见性图构建与线程数无关（按 key 排序后展开 CSR）。

#### 2.2.2 FacetEB

- 入口 `runFacetEBCore`（FC:5890–9385，约 3500 行的单个函数，节点内逻辑靠 lambda 闭包共享状态）。
- 节点循环：太阳位置 → `computeSunlit` → 受光 / 阴影状态面积守恒转移 → 短波分窗口求解 → 耦合迭代（GPU 路径：`evaluateEnergy` 的 phase 2 长波光学 → 长波 Jacobi → phase 0 通量残差 → phase 1 牛顿更新；CPU 路径：阻尼牛顿，±5 K，夹在 [220, 360] K）→ 节点后处理（土壤闭合、车辆舱室、墙板、船体反馈、光伏、成像波段、节点文件）。
- 收敛判据：失败面元占比 < 0.1 %、最大等效温度残差 ≤ 0.5 K、集总体残差 < 2 W m⁻²。
- **物理写了两份**：CPU `src/facetrt/energyphysics.h`（命名空间 `facetphysics`，36 KB）与 GPU `shader/faceteb/energy_math.glsl`（19 KB，自实现 FP64 `dexp/dlog/dpow`），只靠文件首行注释 "Keep aligned with facetrt/energyphysics.h" 维持一致。
- 已有一个**CPU/GPU 影子审计**机制：`STREAM_ENGINE_FACET_VALIDATE_ENERGY=1|2` 用 CPU 复算 GPU 的能量评估并比较（FC:6291-6296）。这是本设计 CPU/GPU 对照工具的先例。
- 集总热质量、或 `STREAM_ENGINE_FACET_ENERGY_BACKEND=cpu` 时，能量平衡强制走 CPU（辐射仍可用 GPU）；GPU 能量内核要求 `shaderFloat64`。
- 退出码：影子审计不一致 3、全部收敛 0、有未收敛 2、异常 1。注意 **3 与"资源创建失败"同码**（`code-modules.md` 1.4 节已记录为缺陷）。

#### 2.2.3 VoxelRT

- 主控类 `Voxelrt`，3 条计算管线：`gap`（`voxelrad_solar.comp`，每体元一线程）、`diffuse`（`voxelrad_diffuse_single.comp`，1290 行，逐波段 × 逐碰撞阶数提交）、`out`（`voxelrad_image.comp`，每像素一线程）。
- 太阳角不变时复用 gap 与 diffuse，只重跑 out。
- **只有 GPU 代码**。`computeBackend=cpu` 只是让 Vulkan loader 加载 Mesa lavapipe（`appsetting.cpp` `registerLavapipe`，仅 Windows 随包提供，`kLavapipeMaxThreads = 32`），即"在 CPU 上模拟 GPU"。
- 规模：每体元显存 48 B（3 波段），上限约 8950 万体元（2026-11 优化后实测）。
- 已知问题：1D 派发组数超过 `maxComputeWorkGroupCount[0]` 未定义（`command.cpp:103` DEFERRED）；推送常量范围按 `VoxelLstSetting` 声明而实际推 `VoxelRTSetting`。

#### 2.2.4 VoxelEB

- 主控类 `Voxeleb`，15 条计算管线，19 个 SPIR-V（含 3 个 `_most` 变体与 1 个 `scatteringTrace` 变体）。
- `runEB` 调用链（`code-modules.md` 5.4.4 节）：

```
gap → directVNIR → scatteringTrace(stage0)
  → 按光谱组：scatteringTrace(1|4) → 对散射阶数：scatteringVNIR(2) → scatteringTrace(3)
directTIR（已禁用）→ aero
for kiter in 0..49:  diffuseTIR → [kiter<25] bio → evapo → clearEnergyState → budget → [MOST] 更新 1/L, aero
收尾 budget(energyFinalize=1) → updateTp
```

- 迭代上限 50 与生理迭代 25 硬编码（`command.cpp:655,724`）；`updateL` 管线创建但从未派发。
- 可选流体：D3Q19 BGK LBM（`fluid_lbm.comp`），每 32 步合并一个命令缓冲。
- **只有 GPU 代码**，CPU 同样是 lavapipe。
- 规模：64 位索引后上限约 6700 万体元，受 `TLAST` 缓冲限制；平坦土壤场景超过约 2000 万体元时顶点缓冲超 4 GiB 而崩溃（每个表面体元 6 个不共享顶点）。

#### 2.2.5 RayTracing

- 1 条光线追踪管线：`offline.rgen`（947 行，每线程一个像素的多样本路径追踪）、`closestHit.rchit`（只写 payload）、`rmiss`、`shadow.rmiss`；周期边界启用时阴影查询改用内联 `rayQuery`。
- 采样器：Owen 置乱 Sobol（缺省）或 legacy，`STREAM_ENGINE_RT_SAMPLER`；自适应采样有侦察遍 + 正式遍；特化常量 `RT_MAX_WAVE` 取 {16,32,64,128,800}。
- 按行分块提交，每块约 65536 像素并按 120 ms 目标自调，用于避开 Windows TDR。
- 同一引擎、同一种子下重复运行逐位相同（`tools/regression/README.md`）。
- **只有 GPU 代码**，CPU 是 lavapipe。回调式光追管线在 CPU 上没有直接对应物。

#### 2.2.6 STREAM（将拆为 PixelRT / PixelEB）

- 命令 `stream run <config.json>`，`ImageConfig.TemperatureMode {Rt, Eb}` 选模式；另有 `era5-register`、`forcing-register`、`forcing-preset`、`forcing-check` 子命令。
- 主流程 `app/image.cpp::runImage`（image.cpp:189-1649，约 1500 行的单一函数，可复用逻辑写成 lambda）分 12 步：

| 步骤 | 内容 | 行号 |
|---|---|---|
| 1 | 读配置与地类表，覆盖 BSM 亮度与土壤干端发射率 | 191-222 |
| 2 | 读地表栅格、确定区域、统计无效 LAI | 224-287 |
| 3 | 建强迫源、起转节点序列、载入强迫（仅 EB） | 289-426 |
| 4 | 土壤水分（强迫的 swvl1 或用户栅格） | 428-461 |
| 5 | PROSPECT 叶片光谱、BSM 土壤光谱（含水量 1000 档缓存） | 463-567 |
| 6 | 地形；RT 读入组分温度或 EB 逐像元推进（`marchNodes` → `solveEnergyNode`） | 591-1173 |
| 7 | 反射天空下行长波 | 1180-1217 |
| 8 | 成像缓冲与 Hapke 表 | 1219-1246 |
| 9–10 | LST/LSCT 反演或 MAP 同化 | 1267-1306 |
| 11 | 逐像元成像（光学 `canopyReflectance`、热红外 `thermalPixel`） | 1308-1411 |
| 12 | 写 GeoTIFF 与 `scene_summary.json` | 1413-1647 |

- 并行：OpenMP 按行，异常经 `ParallelError` 汇总重抛；物理为 `double`。
- 物理核 `canopy`、`radiosity`、`shortwave`、`energy`、`heat_conduction` 写成标量类型模板，显式实例化 `double` 与 `Ad = Dual<8>`；`double` 实例化逐位复现原正向代码（`dual.h:9-13`）。不用 `Ad` 的：`solveEnergyNode`（只 `double`）、`optics`（`float`）、`spa`、`inversion.cpp`。
- 同化 EB 雅可比冻结 1/L 与对流阵风（准牛顿），README 记录的后果：叶片 dT/dLAI 偏 +40 %、Vcmax 梯度偏约 +55 %。
- **没有 GPU 版本**。
- 退出码：0 成功、1 运行时异常、**2 用法错误**、3 校验或登记失败——与 三维模式（2 = 有未收敛、64 = 用法错误）**冲突**。
- 进度协议：`STREAM\tprogress\t百分比\t阶段`，与 三维模式 的 `PROGRESS\t百分比\t阶段` 不同。

#### 2.2.7 汇总

| 求解器 | GPU | 原生 CPU | 物理源码形态 | 规模瓶颈 |
|---|---|---|---|---|
| FacetRT | 有 | 有，但可见性算法不同 | C++ 单文件 + GLSL | 2000 万三角面（可配置），ray query 约 53 B/三角面 |
| FacetEB | 有 | 有 | **两份手写**（`energyphysics.h` / `energy_math.glsl`） | 同上 |
| VoxelRT | 有 | **无**（lavapipe） | GLSL | 约 8950 万体元 |
| VoxelEB | 有 | **无**（lavapipe） | GLSL（381 KB） | 约 6700 万体元；地面约 2000 万体元时顶点缓冲崩溃 |
| RayTracing | 有（RT 管线） | **无**（lavapipe） | GLSL rgen/rchit | 显存 |
| PixelRT | **无** | 有 | C++ 模板 | 主机内存 |
| PixelEB | **无** | 有 | C++ 模板 | 主机内存、CPU 时间 |

### 2.3 已有的 CPU/GPU 共享机制

| 机制 | 位置 | 说明 |
|---|---|---|
| GLSL/C++ 公共子集头文件 | `shader/lidf_common.h` | 用 `LIDF_FN`、`LIDF_OUT`、`LIDF_ARRAY`、`LIDF_TABLE` 宏，同时被 VoxelRT/VoxelEB 着色器、宿主 `compo.cpp` 与 `tools/test-lidf-gamma.cpp` 包含，"数值检验跑的就是 GPU 执行的代码" |
| 共享数据布局 | `shader/settings.h`、`parameters.h`、`bindingLayout.h`、`src/base/structs_cg.h` | 推送常量与结构体 C++/GLSL 同序，部分结构有 `static_assert` 偏移 |
| 可移植体元格式 | `shader/PNanoVDB.h` | NanoVDB 的 C/GLSL 可移植实现，本身可在 CPU 编译 |
| CPU 影子审计 | FacetEB `STREAM_ENGINE_FACET_VALIDATE_ENERGY` | 逐面元比较 CPU 与 GPU 能量评估 |
| 线程数无关的图构建 | FacetRT `buildCpuGraph` | 先分片、再按 key 排序 |

### 2.4 可微与代理的现状

| 部分 | 位置 | 状态 |
|---|---|---|
| JAX 物理 | `python/stream-jax/streamjax`（`diffinv/` 是兼容层） | 注册表 197 行；`st` 71 行 done 50，`fe` 48/30，`hs` 33/6，`ve` 42/1；路线 J 176、K 15、N 2、X 4 |
| JAX 求解器装配 | `streamjax/solve/stream_forward.py`、`facet_forward.py`、`voxel_forward.py`、`time_march.py`、`facet_time_march.py`、`voxel_time_march.py`、`implicit_jacobian.py` | 已有单像元 STREAM、面元 EB、体元 EB 的端到端正向，接口各自定义 |
| JAX 辐射 | `radiation/facet_rt.py`、`voxel_rt.py`、`raytracing.py`、`voxel_eb.py`、`hom3.py`、`facet_graph.py` | 已有；几何求交在 `geometry/triangle_rays.py`、`voxel_rays.py` |
| 反演接口 | `streamjax/inv/operator.py` | 38 行：`ForwardOperator(parameters, observations, forward, jacobian, gradient)` |
| 代理原型 | `python/stream-proxy` | PyTorch MLP 集成（线性旁路 + 3 层 SiLU，5 成员）、ONNX、交叉验证误差协方差；只覆盖 FacetEB `feb_crop`；未接服务端 |
| 引擎梯度 | FacetEB `control.facetSensitivity`（G2a，4 个参数的收敛点切线敏感度）；STREAM `Dual<8>` | 互不相通 |
| 单像元反演原型 | `python/stream-inv/examples/autograd-demo` | autograd 梯度校验通过 |

### 2.5 问题清单（本设计要解决的）

| 编号 | 问题 | 影响 | 对应章节 |
|---|---|---|---|
| P1 | Voxel、RayTracing 没有原生 CPU 版本 | 无 GPU 不能用；显存决定规模上限 | 6、7 |
| P2 | Pixel 没有 GPU 版本 | 大影像 EB 慢 | 7.6、7.7 |
| P3 | FacetEB 两份物理 | 改一处忘一处，结果悄悄不一致 | 6.2、7.2 |
| P4 | FacetRT CPU/GPU 可见性算法不同 | CPU/GPU 结果差约 1% | 7.1 |
| P5 | `facetrtcore.cpp` 9387 行、`runFacetEBCore` 3500 行、`runImage` 1500 行 | 难以替换阶段、难以导出中间量 | 6.9、7.2、7.6 |
| P6 | 两个引擎的进度协议、退出码、命令行不同 | 服务端两套驱动 | 8 |
| P7 | 三个 Vulkan 模块的同名类与相同头文件保护宏（`FIELD_BUFFER_H` 等） | ODR 隐患 | 6.9 |
| P8 | 着色器目录 `shader/RayTracing` 与 CMake 小写 `shader/raytracing` | 区分大小写的系统会失败 | 8.6 |
| P9 | 引擎没有阶段中间量导出 | JAX 的 V4、代理训练、CPU/GPU 分叉定位都缺数据 | 4.5 |
| P10 | 三种梯度来源（JAX、G2a、`Dual<8>`）没有共同接口 | 反演层要写三套 | 12、13 |
| P11 | STREAM 反演与同化嵌在 `runImage` 里 | 求解器与反演耦合 | 7.6、12 |
| P12 | 代理只覆盖一个场景 | 不能复用 | 11 |

---

## 3. 总体架构

### 3.1 分层

```
┌──────────────────────────────────────────────────────────────────────────────┐
│  Stream Studio：GUI（src/renderer）+ 服务端（server.mjs、server/*）              │
│  运行请求 = {solver, impl, backend, project}                                    │
└───────────────────────────────┬──────────────────────────────────────────────┘
                                │
══════════════════ 统一契约：场景包 · 阶段 · 切口 C0–C5 · 变量字典 · 算子契约 ══════════════════
        │                              │                              │
┌───────▼────────────┐      ┌──────────▼───────────┐      ┌───────────▼──────────┐
│ stream-engine       │      │ stream-jax           │      │ stream-proxy          │
│ C++ / Vulkan        │      │ JAX                  │      │ JAX(Equinox)/PyTorch  │
│ 7 求解器 × cpu/gpu   │ ref  │ 7 求解器的可微装配    │ data │ 单元级 / 场景级 / 跨尺度│
│ 参考真值、生产计算    │◄─────│ V2–V5 对引擎核验      │◄─────│ 从引擎与 jax 学习      │
└───────┬────────────┘      └──────────┬───────────┘      └───────────┬──────────┘
        └──────────────────────┬───────┴──────────────────────────────┘
                               │ 只经算子契约
                      ┌────────▼─────────┐
                      │ stream-inv        │  MAP / Laplace / LM / L-BFGS / OSSE / 同化
                      └──────────────────┘
```

### 3.2 依赖规则

1. `stream-engine` 不依赖上层任何东西。它是数值的参考。
2. `stream-jax` 只在测试里依赖引擎（作 V2/V4 参考），运行时可以读入引擎导出的切口数据（路线 D）。
3. `stream-proxy` 依赖引擎和 stream-jax 生成训练数据；推理时不依赖二者。
4. `stream-inv` 只依赖算子契约（第 13 章），不 `import` 任何实现的内部模块。
5. 服务端只通过命令行与文件驱动引擎；驱动 jax 与 proxy 时通过一个 Python 工作进程（第 9.5 节），协议与引擎相同。

### 3.3 目标仓库布局

```
streamstudio/
├─ engine/                          # 原 models/engine + models/stream，见第 6.9 节
│  ├─ core/  kernels/  trace/  exec/  solvers/  app/  backends/vk/
│  ├─ shaders/                      # 着色器"薄壳"（main 与调度），物理在 kernels/
│  └─ tests/                        # C++ 单元与核测试（含单源核的 CPU 实例化测试）
├─ python/
│  ├─ stream-jax/                   # 原 C:\work\streamsim\diffinv（若决定 3 同意）
│  ├─ stream-proxy/                 # 原 tools/stream-proxy 推广
│  └─ stream-inv/                   # 原 streamjax/inv + tools/stream-inverse + STREAM 反演/同化逻辑
├─ server.mjs  server/              # 服务端
├─ src/renderer/                    # 前端
├─ tools/regression/                # 回归与 CPU/GPU 对照（扩展）
└─ docs/
```

`models/nvpro_core`（第三方）、`models/bin_x64/Release`（构建产物）位置不变，构建产物里的可执行文件名见第 8.1 节。

### 3.4 命名

| 层 | 名字 |
|---|---|
| 产品 | Stream Studio |
| 原生引擎 | stream-engine（可执行文件 `stream-engine.exe`，见决定 2） |
| 求解器 | `facetrt` `faceteb` `voxelrt` `voxeleb` `raytracing` `pixelrt` `pixeleb`（小写，命令行与文件里都用这个） |
| 显示名 | FacetRT、FacetEB、VoxelRT、VoxelEB、RayTracing、PixelRT、PixelEB |
| Python 包 | `streamjax`、`streamproxy`、`streaminv` |
| 环境变量 | 引擎新变量前缀 `STREAM_ENGINE_*`；旧 `HISTREAM_*` 全部保留为别名（附录 C） |

---

## 4. 统一数据模型与切口

### 4.1 容器 × 单元类别 × 状态

| 族 | 容器 | 单元类别 | 状态 | 温度个数 |
|---|---|---|---|---|
| Facet | 三角面元，两侧 | 叶、地面、墙板、薄壳、水面、光伏、船体、车辆部件、集总体 | 日照 / 阴影 | 物体两侧共用 1 个；地面每侧 1 个（朝下侧复制朝上侧） |
| Voxel | 规则体元（NanoVDB，异质体元可选） | 植被（浑浊介质）、土壤、建筑、水体、介质（雾、火焰） | 日照 / 阴影 | 每状态 1 个 |
| Pixel | 像元 | 土壤、冠层叶片 | 光照 / 阴影 | 4：Tss、Tsh、Tcs、Tch |
| Ray | 三角网格（与 Facet 同几何） | 材料 | — | 由上游 EB 或输入给出 |

统一表示为三维数组 `[cell, state, field]` 外加单元类别索引 `category[cell]`；Pixel 的像元按"两个单元（土壤、叶）× 两个状态"展开，与 Facet / Voxel 同形状。这沿用 `unified-modules.md` 第 2 节的做法。

### 4.2 变量字典与单位

切口上的变量名与单位**全部取自** `streamjax/core/variables.py`（`unified-modules.md` 第 3 节），引擎导出、JAX、代理三方一致。要点：

- 温度 K（VoxelEB 内部土壤历史用 ℃ 存储，只在适配层换算）；气压、水汽压 hPa；风 m s⁻¹；通量 W m⁻²，向上与进入地面为正；PAR µmol m⁻² s⁻¹；波长接口一律 nm；角度接口一律度。
- 单位有歧义的量必须带后缀（`wavelength_nm`、`g_mol`）。

### 4.3 面积口径

| 族 | 引擎内部口径 | 切口口径 |
|---|---|---|
| Facet | 面元面积，物体两侧净辐射相加 | **单元单侧面积** |
| Voxel | 单侧叶面积；`budget` 乘 2 | 单元单侧面积 |
| Pixel | 地面面积；叶入射乘 LAI，发射乘 2·LAI | 单元单侧面积；需要地面面积时字段名带 `_ground` |

口径换算只写在每个求解器的"切口适配器"里，并单独测试（极限：LAI → 0、大 LAI、单侧 / 双侧）。

### 4.4 切口定义

| 切口 | 位置 | 内容（每单元、每状态，波段维可选） | 形状 |
|---|---|---|---|
| **C0 场景包** | Load 之后 | 几何（顶点 / 体元 / 栅格网格）、单元类别、材料编号、材料参数、强迫序列、观测几何、波段定义 | 见 4.6 |
| **C1 光学** | Optics 之后 | 谱反射 `rho_lambda`、透射 `tau_lambda`、长波 `rho_tir` `tau_tir` `eps` | `[material 或 cell, band]` |
| **C2 交换结构** | Exchange 之后 | Facet：可见性图 CSR（`row_offsets` `edges` `weights` `sky` `ground`）+ 日照比例；Voxel：太阳可见度、方向路径缓存（可选）；Pixel：hom3 交换矩阵、四组分比例、一次散射系数 | 族相关 |
| **C3 辐射** | Radiation 之后 | 吸收短波 `sw_abs`、其中直射 `sw_direct_abs`、入射短波 `sw_inc`、`par_abs`、入射长波 `lw_in` | `[cell, state]`（逐节点） |
| **C4 状态** | Solve 之后 | 温度 `t`、通量 `rn h le g pv melt`、阻抗 `ra rb rs`、收敛标志、迭代数 | `[cell, state]`（逐节点） |
| **C5 观测** | Observe 之后 | 辐亮度 / 亮温 / BRF 影像，或类别统计；附观测几何 | `[view, band, y, x]` |

C1–C4 与 `unified-modules.md` 第 1.3 节一致；本设计补上 C0（场景包，三种实现的共同输入）与 C5（观测影像，反演的比较对象、RayTracing 的输出、场景级代理的目标）。

### 4.5 切口导出（引擎侧，需决定 4）

工程控制字段：

```json
"control": {
  "dumpCutpoints": ["C2", "C3", "C4"],
  "dumpNodes": "all" ,                // 或 [0, 23, 24] 节点号列表
  "dumpPrecision": "float32"          // float32 | float64（float64 只在 CPU 后端可用）
}
```

输出目录 `cutpoints/`：

```
cutpoints/
  manifest.json                       # 求解器、后端、引擎与核哈希、单元数、类别表、口径声明
  C2.bin + C2.json                    # 节点无关的量只写一次
  C3_T=<token>.bin + .json            # token 沿用 FacetEB 的 DOYddd_hh-mm
  C4_T=<token>.bin + .json
```

`.json` 沿用 FacetBinary 的数组描述符：`{name, dtype, shape, offset, unit, areaBasis, category?}`，读取端复用 `server/facet-result.mjs` 与 `tools/facet_result.py` 已有的二进制读取逻辑。

用途：

1. stream-jax 的 V4（从引擎 C3 起跑 JAX 的 Solve，与引擎 C4 逐单元比）。
2. 单元级代理的训练数据（C3 + forcing → C4）。
3. CPU/GPU 对照时定位分叉发生在哪一段。

### 4.6 场景包（C0）

- 三种实现读的都是**运行时输入**（服务端生成的求解器工程），不是 GUI 的 `stream-studio-project`。这保证三者看到的输入完全相同，规范化、实例筛选、裁切、冻结气象只在服务端做一次（与 `tools/regression/prepare.mjs` 同一流程）。
- 统一的运行时工程格式 `stream-run-input v1`（新）：

```json
{
  "kind": "stream-run-input", "schemaVersion": 1,
  "solver": "faceteb",
  "backend": "auto",
  "scene":   { ... },          // 族相关：facet 为 OBJ/放置/DEM；voxel 为体元化参数与 NanoVDB；pixel 为栅格路径
  "materials": { ... },
  "forcing": { ... },          // 统一 STREAM 的元数据强迫与 三维模式 meteo（第 6.9.2 节）
  "observation": { ... },      // 传感器、角度、波段、UAV 航点
  "control": { ... },          // 迭代、容差、采样、可见性后端、dumpCutpoints 等
  "provenance": { "project": "...", "serverVersion": "...", "createdAt": "..." }
}
```

- 迁移期间，`stream-engine-project` 与 `stream-image-config v2` 由兼容读取器转成内存中的 `stream-run-input`；`facetInputView`（JSON → 内存 XML）在 Facet 核心改为直接读结构体后删除。

---

## 5. 统一阶段流水线与七个求解器的阶段映射

### 5.1 阶段定义

```
Load ─C0─> Optics ─C1─> Exchange ─C2─> Radiation ─C3─> Solve ─C4─> Observe ─C5─> Write
                                         ▲                │
                                         └── EB：节点内耦合迭代（长波依赖温度）
RT：Solve 由"读入温度"代替；EB：Solve = 能量平衡 + 时间推进
```

| 阶段 | 职责 | 输入 | 输出 | 是否依赖温度 |
|---|---|---|---|---|
| Load | 读运行时输入，构建几何、类别、材料、强迫、观测 | 运行时工程 | C0 | 否 |
| Optics | 材料谱光学（PROSPECT、BSM、表、Hapke 参数） | 材料参数、波段 | C1 | 否（叶片 TIR 例外时显式标注） |
| Exchange | 只由结构与方向决定的系数 | 几何、太阳与观测方向 | C2 | 否 |
| Radiation | 半球能量量：吸收短波、PAR、入射长波 | C1、C2、源、（EB：当前温度） | C3 | 长波依赖 |
| Solve | 能量平衡、耦合迭代、时间推进 | C3、强迫、状态历史 | C4 | — |
| Observe | 沿观测方向合成辐亮度、亮温、BRF | C1、C2、C4、观测几何 | C5 | 是 |
| Write | 产品与诊断写出 | C4、C5 | 文件 | — |

EB 的节点内循环：`Radiation(长波部分) ↔ Solve` 迭代，直到收敛；短波部分每个节点只算一次。这是 FacetEB（phase 2 长波 → phase 0 → phase 1）、VoxelEB（`diffuseTIR → bio → evapo → budget`）、PixelEB（`balances` 内 `homLongwave`）共同的结构。

### 5.2 七个求解器的阶段映射（现有代码 → 阶段）

#### FacetRT / FacetEB

| 阶段 | 现有代码 |
|---|---|
| Load | `loadProjectScene`（FC:5231）、`facetInputView`、`loadSurfaceParameters`、`readObjGeometry`、`readDemHeightField`、`appendProjectGround` |
| Optics | `makeOptics`、`makeSpectralOptics`、`makeEnergyShortwaveOptics`、`makeEnergyLongwaveOptics`、`HapkeAlbedoTable`、`prepareGpuSpectral`；GPU `spectral.comp` |
| Exchange | GPU `buildVisibilityGraph`（`visibility.vert/frag` 栅格或 `visibility_rayquery.comp`、`visibility_resolve.comp`、`graph_build.comp`）、`computeSunlitFraction`（`direct_rayquery.comp`、`direct_resolve.comp`）；CPU `buildCpuGraph`、`computeCpuSunlit`、`fillUnsampledSunlit` |
| Radiation | GPU `radiosity.comp`、`incident.comp`、`ground_mean.comp`；CPU `solveCpu`、`incidentIrradianceCpu`；EB 短波窗口循环（FC:7080-7320） |
| Solve（EB） | GPU `energy.comp` + `energy_math.glsl`；CPU `evaluateEnergyFluxes`、`measureEnergyResidual`、`updateStability`、`energyphysics.h`、`leafbiochemistry.h`、`lumpedthermal.h`；节点后处理（车辆、墙板、船体、光伏） |
| Observe | FacetRT 表观反射率 / 辐亮度（FC:3138）；FacetEB 成像波段（FC:8866-8950）；可接 RayTracing |
| Write | `writeWebResult`、`BinarySidecar`、过程产品 `writeProcessMetadata`、`faceteb_run.json` |

#### VoxelRT / VoxelEB

| 阶段 | 现有代码 |
|---|---|
| Load | `Scene::createPrimObjScene`、`voxelmerge::report`、`Geometry::createGeometry`、`uploadMeteo`、`uploadAero` |
| Optics | `Compo::createCompOptical` / `createCompProperty`、`lidf_common.h` |
| Exchange | `gap`（`voxelrad_solar.comp`） |
| Radiation | VoxelRT：`diffuse`（`voxelrad_diffuse_single.comp`）；VoxelEB：`directVNIR`、`scatteringVNIR`、`scatteringTrace`、`diffuseTIR` |
| Solve（EB） | `aero`（`aeresist.comp`）、`bio`（`biochemical*.comp`）、`evapo`、`budget`、`updateTp`、可选 `fluidLbm` |
| Observe | `out`（`voxelrad_image.comp`） |
| Write | `output`、`outputTxt`、`outputVoxel`、`outputRadiationProcess`、`outputFluidSlices` |

#### PixelRT / PixelEB

| 阶段 | 现有代码 |
|---|---|
| Load | `runImage` 步骤 1、2（配置、地类表、地表栅格、区域）；EB 另有步骤 3、4（强迫、起转、土壤水分） |
| Optics | 步骤 5：`optics::prospect`、`optics::bsm`（含水量 1000 档缓存）、波段权重 |
| Exchange | `HomCanopyT<T>`（hom3 交换因子、到达矩阵）、`canopyFractionsT`、`sphericalCoefficients` |
| Radiation | `absorbShortwave` / `shortwaveComponents<T>`、`homLongwave`、`surfaceShortwave`（坡面） |
| Solve（EB） | `marchNodes` → `solveEnergyNode`（`aerodynamicResistances`、`balances`、`stomatalResistanceT`、`updateTemperature`、1/L 松弛、括号回退）、`advanceThermalState` |
| Observe | 步骤 7、8、11：下行长波、Hapke 表、`canopyReflectanceT`、`thermalPixel<T>` |
| Write | 步骤 12：GeoTIFF、`scene_summary.json` |

#### RayTracing

| 阶段 | 现有代码 |
|---|---|
| Load | `Scene::createObjScene`、`Geometry::createGeometry`、`buildPhysicalTextureFactors` |
| Optics | `Compo::createCompOptical`、`surface_brdf.glsl`、`specular_brdf.glsl`、`water_brdf.glsl`、`background_hapke.glsl` |
| Exchange / Radiation / Solve | 无（路径追踪把它们合在 Observe 里） |
| Observe | `offline.rgen`（`PathTrace`、`SamplePixel`、`AdaptivePass`）、`sampler_qmc.glsl` |
| Write | `output`、`outputOrth`、`outputAlbedo` |

### 5.3 族内复用与跨族组合

- **EB = RT 的全部阶段 + 强迫 + Solve**。FacetEB 已经复用 FacetRT 核心；VoxelEB 与 VoxelRT 目前是两套独立着色器（`shader/voxelrt/voxelrad_image.comp` 与 `shader/voxeleb/voxelrad_image.comp` 各一份，45 KB 与 52 KB），重整时合并为同一个 Observe 核，EB 只多传温度场与图像环境系数。PixelEB 复用 PixelRT 的 Optics / Exchange / Observe。
- **RayTracing 是观测渲染器**，可以接在任一 EB 之后：

| 上游 | 温度传递 | 说明 |
|---|---|---|
| FacetEB | 逐三角面、逐侧温度，几何相同，直接传 | 现在 FacetEB 自己也能出成像波段；RayTracing 用于高保真多次散射、透视相机 |
| VoxelEB | 体元温度经体元代理网格（`docs/voxel-proxy-geometry.md`）映射到三角面 | 需要定义映射规则（就近体元 / 面积加权） |
| PixelEB | 不适用 | Pixel 没有三维几何 |

- 组合运行以"运行链"表示：`faceteb → raytracing`，服务端按顺序调用，上游的 C4 作为下游的输入（第 9.4 节）。

---

## 6. stream-engine：原生引擎

### 6.1 核心原则：物理单源、遍历双实现、调度抽象

| 类别 | 例子 | 处理方式 | 理由 |
|---|---|---|---|
| **逐单元物理**（占物理代码大头） | 光学、Hapke、BSDF、阻抗、光合气孔、通量、储热、土壤柱、节点平衡、牛顿步、Planck、hom3、球面叶片系数、采样器、方向集 | **单源核**：GLSL/C++ 公共子集，一份源码两端编译 | 消除 P3 那种漂移；CPU 实例化直接就是 GPU 代码的参考 |
| **遍历与加速结构** | 三角面求交、BVH / TLAS 构建、体元 HDDA、可见性栅格 | **双实现、同一接口**（宿主钩子） | GPU 有硬件 ray query 和光栅；CPU 用 Embree 和 PNanoVDB，两端各用最快的实现 |
| **调度、内存、归约** | 派发、缓冲、原子加、前缀和、排序、时间推进外循环、节点间状态 | **执行器抽象** `Executor` | 外循环逻辑在 C++ 里只写一份，换执行器就换后端 |

外循环（节点循环、耦合迭代、收敛判断、文件写出）**在 C++ 中只写一份**，两种后端都由它驱动；差别只在"派发一个核"这一步交给 CPU 线程池还是 Vulkan。这与现在 FacetEB 的结构一致（CPU 与 GPU 共用节点循环，`solveRadiation` 等 4 个 lambda 统一了两条路径，FC:6222-6271），本设计把它推广到全部求解器。

### 6.2 单源核规范

#### 6.2.1 语言适配层 `engine/kernels/ss_lang.h`

把 `lidf_common.h` 的宏方案推广为通用规范：

| 宏 / 类型 | C++ 展开 | GLSL 展开 | 用途 |
|---|---|---|---|
| `SS_FN` | `static inline` | （空） | 函数修饰 |
| `SS_OUT(T)` | `T&` | `out T` | 输出参数 |
| `SS_INOUT(T)` | `T&` | `inout T` | 输入输出参数 |
| `SS_IN_ARRAY(T,N)` | `const std::array<T,N>&` | `T[N]` | 数组参数 |
| `SS_ARRAY(T,N)` | `std::array<T,N>` | `T[N]` | 局部数组 |
| `SS_CONST` | `static constexpr` | `const` | 常量 |
| `SS_TABLE(T,N,name)` | `static constexpr std::array<T,N> name =` | `const T name[N] =` | 常量表 |
| `real` | 模板参数 `Real` | `float` 或 `double`（由着色器变体 `-DSS_REAL_DOUBLE` 决定） | 物理标量 |
| `vec2/3/4`、`ivec*`、`uvec*` | glm 类型 | 内建 | 向量 |
| `ss_exp/ss_log/ss_pow/ss_sqrt` | `std::` 或 `ad::`（Dual） | 内建（float）；double 用 `dexp/dlog/dpow`（现 `energy_math.glsl` 的实现移入 `ss_math64.glsl`） | 超越函数 |
| `ss_select(c,a,b)` | `c ? a : b` | `c ? a : b` | 分支选择；Dual 下导数取选中分支 |
| `SS_PRECISE` | （空，配合编译选项） | `precise` | 禁止 FMA 融合与重结合（对照时用） |

#### 6.2.2 C++ 侧的模板包装

GLSL 没有模板，所以核文件写成"以 `real` 为标量的普通函数"，C++ 侧把它包进一个模板结构体：

```cpp
// engine/kernels/ss_instantiate.h
template <class Real, class Hooks>
struct Kernels {
    using real = Real;
    #include "aero/resistance.inc"
    #include "leaf/collatz.inc"
    #include "solve/node_balance_fe.inc"
    ...
};
using KernelsF  = Kernels<float,  CpuHooks>;   // 与 GPU float 同精度，做逐位或 1e-6 对照
using KernelsD  = Kernels<double, CpuHooks>;   // CPU 参考
using KernelsAd = Kernels<Dual<8>, CpuHooks>;  // Pixel 同化雅可比（保留 Dual 能力）
```

- `.inc` 里的函数在 C++ 中成为 `static` 成员函数，常量成为 `static constexpr` 成员。
- Pixel 的现有模板（`canopyFractionsT<T>`、`HomCanopyT<T>`、`energyResiduals<T>` 等）迁移后由 `Kernels<double>` 与 `Kernels<Dual<8>>` 实例化，**同化雅可比能力不丢**，且 `double` 实例化要求与迁移前逐位相同（`dual.h` 已保证 `ad::` 对 `double` 与 `std::` 行为一致）。

#### 6.2.3 宿主钩子

单源核需要、但两端实现不同的函数，由包含方在 `#include` 之前提供：

| 钩子 | 作用 | GPU 实现 | CPU 实现 |
|---|---|---|---|
| `ss_trace_closest(ray, tmin, tmax) → Hit` | 三角面最近命中 | `rayQueryEXT` | `rtcIntersect1`（Embree） |
| `ss_trace_any(ray, tmin, tmax) → bool` | 遮挡查询 | `rayQueryEXT` + `TerminateOnFirstHit` | `rtcOccluded1` |
| `ss_voxel_march(ray, cb)` | 体元 HDDA 步进 | PNanoVDB（GLSL） | PNanoVDB（C，同一头文件） |
| `ss_rng(cell, sample, dim) → float` | 计数式随机数 | 同一份哈希（单源） | 同一份哈希 |
| `ss_load_param(cell, k)` | 读单元参数 | SSBO | 结构体数组 |

C++ 侧钩子以 `Hooks` 模板参数传入（`Hooks::trace_closest(...)`），GLSL 侧以同名函数在包含前定义。Pixel 与 Facet 的能量核不需要求交钩子。

#### 6.2.4 子集约束（CI 检查）

1. 不用指针、引用返回、递归、动态分配、异常、虚函数、函数指针、`goto`。
2. 循环必须有静态上界（迭代上限是参数，但最大值是编译期常量）。
3. 错误用状态码或 NaN 返回，不抛异常；CPU 外循环负责把状态码转成异常与诊断。
4. 核不直接读写缓冲；输入输出通过参数与返回结构体，缓冲访问只在着色器薄壳与 CPU 包装里。
5. 共享结构体按 std430 布局，C++ 侧对每个字段 `static_assert(offsetof(...))`（目前只有部分结构有，`VoxelRTSetting` 缺逐字段断言，`structs_cg.h:240`）。
6. 不在核里写物理常数、限幅、容差：从参数结构体读入（与 JAX 侧"数值从设置取"规则对齐，便于 V2 对照）。

CI 用两条编译检查：每个 `.inc` 必须能被 `glslangValidator` 以 float 与 double 两种 `real` 编译通过，且能被 C++ 以 `float/double/Dual<8>` 实例化编译通过。

#### 6.2.5 着色器薄壳

```glsl
// engine/shaders/faceteb/energy_eval.comp
#version 460
#extension GL_EXT_shader_explicit_arithmetic_types_float64 : require
#define SS_REAL_DOUBLE 1
#include "ss_lang.h"
#include "ss_math64.glsl"
layout(local_size_x = 128) in;
layout(std430, binding = 0) readonly buffer Params  { float P[]; };
layout(std430, binding = 1) readonly buffer Inputs  { float I[]; };
layout(std430, binding = 2) writeonly buffer Fluxes { float F[]; };
#include "solve/node_balance_fe.inc"       // 单源核
void main() {
    uint side = gl_GlobalInvocationID.x;
    if (side >= pc.sideCount) return;
    NodeInputs in_ = loadInputs(side);       // 薄壳负责缓冲 → 结构体
    NodeFluxes out_ = node_balance_fe(in_, loadParams(side), pc.constants);
    storeFluxes(side, out_);
}
```

CPU 侧对应的包装：

```cpp
exec.forEach(sideCount, [&](size_t side) {
    auto in = loadInputs(buffers, side);
    auto out = KernelsD::node_balance_fe(in, loadParams(buffers, side), constants);
    storeFluxes(buffers, side, out);
});
```

附录 D 给出一个完整的小核示例。

#### 6.2.6 单源化的范围

不追求把每一行着色器都单源化。判断标准：

| 内容 | 是否单源 |
|---|---|
| 逐单元物理函数（输入是一个单元的值、输出是这个单元的值） | **是** |
| 一个单元内部的多方向 / 多样本循环（如 VoxelRT 的 64 漫射方向、RayTracing 一个像素的路径） | **是**，遍历通过钩子 |
| 共享内存、子组操作、工作组同步（如 `scatteringVNIR` 的 16 KiB 共享内存核） | **否**，留在 GLSL 薄壳；CPU 侧写等价的分块循环，二者调用同一个单源内层函数 |
| 原子累加、归约、前缀和 | **否**，由 `Executor` 提供 |
| 栅格可见性（`visibility.vert/frag`） | **否**，图形管线；CPU 侧有 `CpuRasterizer`（保留为可选算法） |

### 6.3 执行器 `Executor`

```cpp
// engine/exec/executor.h
namespace ss {
enum class Backend { Cpu, Gpu };

struct DispatchInfo { uint32_t count; uint32_t groupSize = 128; const char* label; };

class Executor {
public:
    virtual ~Executor() = default;
    virtual Backend backend() const = 0;

    // 缓冲：CPU 是主机内存；GPU 是设备缓冲（可选主机可见暂存）
    virtual BufferId alloc(size_t bytes, BufferUsage) = 0;
    virtual void upload(BufferId, const void*, size_t bytes, size_t offset = 0) = 0;
    virtual void download(BufferId, void*, size_t bytes, size_t offset = 0) = 0;

    // 派发：kernelId 在 GPU 上对应一条计算管线，在 CPU 上对应一个注册的 C++ 函数
    virtual void dispatch(KernelId, const DispatchInfo&, const Bindings&, const PushConstants&) = 0;

    // 集合操作（确定性版本见 6.7 节）
    virtual void reduceSum(BufferId in, BufferId out, size_t n, ReduceMode) = 0;
    virtual void exclusiveScan(BufferId in, BufferId out, size_t n) = 0;
    virtual void sortByKey(BufferId keys, BufferId values, size_t n) = 0;

    virtual void barrier() = 0;     // GPU：全局内存屏障；CPU：空操作（parallel_for 已同步）
    virtual void finish() = 0;      // GPU：等 fence；CPU：空操作
    virtual ExecutionInfo info() const = 0;   // 写进运行清单
};
}
```

- **CPU 执行器**：OpenMP `parallel for schedule(dynamic, chunk)`（与现有 STREAM、`facetrtcore.cpp:125` 一致；是否换 TBB 见 17 章），`KernelId → std::function` 注册表；缓冲就是对齐的主机内存，`upload/download` 为空拷贝或直接映射；线程数 `--threads` 或 `STREAM_ENGINE_THREADS`。
- **GPU 执行器**：包装现有 Vulkan 代码（`nvvk` 分配器、命令池、fence）；`KernelId → VkPipeline`；按行 / 按块切分大派发避开 TDR（沿用 RayTracing 的 120 ms 自调策略，推广到所有长核）；1D 派发自动拆成多维以避开 `maxComputeWorkGroupCount[0]`（修掉 VoxelRT 的 DEFERRED 问题）。
- 绑定与推送常量用同一套 C++ 结构描述，两个执行器各自解释；GPU 侧由此生成描述符布局，取代三个模块各自手写的 `Descriptor` 类。

### 6.4 遍历器 `Tracer`

```cpp
// engine/trace/tracer.h
class TriangleTracer {               // Facet 可见性、日照、RayTracing、体元代理几何
public:
    virtual void build(const TriangleMesh&, const Instances&, BuildFlags) = 0;
    virtual void refit(const TriangleMesh&) = 0;           // 几何不变、只动顶点时
    virtual size_t memoryBytes() const = 0;                 // 进预检与运行清单
};
class VoxelTracer {                  // VoxelRT / VoxelEB
public:
    virtual void build(const NanoGrid&, const HexVoxels* = nullptr) = 0;
};
```

| 实现 | 后端 | 说明 |
|---|---|---|
| `VkRayQueryTracer` | GPU | 现有 BLAS/TLAS 构建（`accelstruct.cpp`）；核内用 `rayQueryEXT` |
| `VkRasterVisibility` | GPU | 现有栅格可见性，只服务 Facet，作为可选算法 |
| `EmbreeTracer` | CPU | Embree 4（Apache-2.0）；BVH 质量设 `RTC_BUILD_QUALITY_HIGH`；实例化用 Embree instance；周期边界与 GPU 相同的"有限副本"方式 |
| `CpuRasterVisibility` | CPU | 现有 `CpuRasterizer`，保留为可选算法 |
| `PNanoVDBTracer` | CPU/GPU | `PNanoVDB.h` 两端同一份；体元空块跳过（`voxelEmptySkip`）在单源 HDDA 中实现 |

### 6.5 随机数与采样的一致性

CPU/GPU 能做统计对照、甚至逐位对照的前提是**同一单元、同一样本拿到同一个随机数**，与线程调度无关：

1. 所有随机数由计数式函数产生：`u = ss_rng(cellOrPixelId, sampleIndex, dimension, passSeed)`，实现为 PCG 风格整数哈希 + Owen 置乱 Sobol（现有 `sampler_qmc.glsl` 移入 `kernels/sample/`，单源）。
2. 禁止"每线程一个随机状态、顺序消耗"的写法；现有着色器若有这种写法，单源化时改掉，并单列一次"随机序列变更"的回归（与 2026-11-26 Sobol 切换的做法相同：`legacy` 开关保留旧序列以便与旧基线逐位比）。
3. VoxelRT/VoxelEB 的方向旋转（`voxelDirectionRotation=legacy|rot`）、自适应采样的侦察遍都按单元号决定。
4. 浮点：同一随机数在 CPU float 与 GPU float 上产生的路径，只在命中判断附近（`t` 的末位差异）可能分叉；这是蒙特卡罗求解器只能做统计对照的根本原因（14.2 节）。

### 6.6 内存与规模

| 项 | GPU | CPU |
|---|---|---|
| 上限来源 | 显存；单个存储缓冲 `maxStorageBufferRange`（常见 4 GiB） | 主机内存；单块分配无 4 GiB 限制 |
| 索引宽度 | 现已改 64 位（VoxelEB） | 64 位 |
| 预检 | 服务端 `runPreflight` 估显存（Facet 按 ray query 53 B/三角面或 A-buffer；Voxel 按 5% 活动体元 × 每体元字节） | 同一公式估主机内存，按 `MemAvailable` 判断 |
| 超限行为 | 明确报错（已做到，给出体元数与上限） | 同 |

- 表面体元"6 个不共享顶点"导致的 4 GiB 顶点缓冲问题（约 2000 万地面体元），在 GPU 端要改共享顶点的紧凑格式才能解决；CPU 端 Embree 没有 4 GiB 单缓冲限制，但同样应改紧凑格式以省内存。紧凑格式作为 E4 的子任务（16 章）。
- CPU 内存估计（按现有 GPU 每体元字节数推算，**未实测**）：VoxelEB 6 波段约 792 B/体元，1 亿体元约 80 GB；256 GB 主机约可到 3 亿体元。实际上限在 E4 阶段实测后写进手册。

### 6.7 归约与确定性

| 模式 | GPU | CPU | 用途 |
|---|---|---|---|
| `fast`（缺省） | 原子加 | 线程本地累加 + 合并 | 生产 |
| `deterministic` | 分块：每块固定顺序求和写中间数组，再对中间数组固定顺序求和 | 同样的分块与顺序 | CPU/GPU 逐位对照、回归基线 |

控制字段 `control.deterministic: true|false`（缺省 `false`）。FacetRT 的可见性图构建已经是线程数无关的（先分片后排序），VoxelEB 的 `EBState.count`、散射统计等计数类原子操作是整数，本来就确定；需要改的是浮点原子累加（漫射吸收、PAR 累加器等）。

### 6.8 精度策略

| 求解器 | GPU 缺省精度 | CPU 缺省精度 | 说明 |
|---|---|---|---|
| FacetEB 能量 | FP64（现状，要求 `shaderFloat64`） | double | 不变 |
| PixelEB 能量 | **待 E2 实测**：先 FP64；若 FP32 + 补偿求和满足 0.05 K 则 FP32 | double（现状） | 消费级 GPU FP64 吞吐很低 |
| 其余辐射与成像 | FP32 | **float（与 GPU 同）**；`--precision double` 可选 | CPU 缺省用 float 是为了与 GPU 对照；double 作参考 |
| 累加器 | FP32，确定性模式可选 Kahan | 同 | |

对照时 GLSL 用 `precise`、C++ 用 `/fp:precise`（MSVC）或 `-ffp-contract=off`（GCC/Clang），关闭 FMA 融合；生产构建不强制。

### 6.9 目标代码结构

#### 6.9.1 目录

```
engine/
├─ core/                    # 不依赖 Vulkan
│  ├─ project/              # stream-run-input 读取；stream-engine-project、stream-image-config v2 兼容读取器
│  ├─ scene/                # 三角网格、实例、DEM、体元化（原 base/scene.cpp、voxeldesigner、hexvoxel）、栅格（原 stream/scene）
│  ├─ forcing/              # 统一强迫：STREAM 元数据强迫 + 三维模式 meteo（6.9.2）
│  ├─ materials/            # 材料表、光学表、地类表 classes.json
│  ├─ io/                   # FacetBinary、GeoTIFF、ENVI、过程产品、切口导出、运行清单
│  ├─ protocol/             # 进度行、标记行、退出码
│  └─ util/                 # 单位、时间（UTC、SPA）、日志
├─ kernels/                 # 单源核（.inc）与 ss_lang.h；按域与 streamjax 一致
│  ├─ optics/  geometry/  radiation/  aero/  leaf/  flux/  storage/  solve/  obs/  sample/  bsdf/  hom3/
├─ trace/
│  ├─ cpu/                  # EmbreeTracer、CpuRasterVisibility
│  ├─ vk/                   # VkRayQueryTracer、VkRasterVisibility、AS 构建
│  └─ nanovdb/              # PNanoVDB 封装（两端共用）
├─ exec/
│  ├─ cpu/                  # CpuExecutor
│  └─ vk/                   # VkExecutor、管线缓存、描述符生成
├─ solvers/
│  ├─ facet/  rt.cpp  eb.cpp  stages/{load,optics,exchange,radiation,solve,observe,write}.cpp
│  ├─ voxel/  rt.cpp  eb.cpp  stages/...  fluid/
│  ├─ pixel/  rt.cpp  eb.cpp  stages/...  tasks/{invert,assimilate}.cpp（过渡期）
│  └─ ray/    raytracing.cpp
├─ shaders/                 # 着色器薄壳，按求解器分目录，全部小写
├─ app/                     # stream-engine 命令行（含兼容入口）
├─ backends/vk/             # 编译为 stream_vk.dll（见决定 2）
└─ tests/
```

#### 6.9.2 强迫统一

三维模式 的气象是工程内的逐节点表（`meteo`，`Ta` 为 ℃），STREAM 是元数据驱动的 ERA5 / GLDAS / 站点数据源（`ForcingSource` 接口）。统一为：

- `core/forcing` 以 STREAM 的 `ForcingSource` 抽象为基础（它已有元数据、标准化、覆盖检查、空间插值）；三维模式 的逐节点表实现为一种新的数据源 `TableSource`（点源，时间轴为节点）。
- 对求解器暴露统一的 `ForcingAt(cell 或 pixel, time) → Forcing{ta_K, ea_hPa, p_hPa, u, sw_down, lw_down, diffuse_fraction, co2_ppm, ...}`。
- Facet / Voxel 场景尺度小，整个场景用一个点（与现在一样）；Pixel 逐像元插值。
- 太阳位置统一用 SPA（两边现已都用 SPA）。

#### 6.9.3 头文件与命名空间

- 全部新代码用 `#pragma once` 与命名空间 `ss::<family>`；三个 Vulkan 模块的 `Buffer/Descriptor/Pipeline/Command` 同名类与 `FIELD_*_H` 宏随 `Executor` 抽象一起退役（修 P7）。
- `RaytracingIO`、`VoxelrtIO`、`VoxelebIO` 中标注"遗留、不使用"的成员（`_rt`、`_et`、`_eb` 等）在迁移时删除。

---

## 7. 各求解器的 CPU / GPU 详细方案

每个求解器按"目标阶段 → 核清单 → GPU → CPU → 一致性判据 → 特殊问题 → 工作量"展开。工作量：小 = 半天到 1 天，中 = 2–5 天，大 = 1–3 周，特大 = 3 周以上（估计）。

### 7.1 FacetRT

**目标阶段与核**

| 阶段 | 单源核 | GPU | CPU |
|---|---|---|---|
| Optics | `optics/facet_spectral.inc`（原 `spectral.comp` 的逐面元部分 + `makeSpectralOptics`） | 薄壳 `spectral.comp` | `parallel_for` |
| Exchange：可见性 | `geometry/hemisphere_dirs.inc`（40 方向，原 `makeHemisphereDirections`）、`geometry/visibility_sample.inc`（原 `visibility_rayquery.glsl` 的逐样本逻辑） | ray query（缺省）或栅格 | **Embree（新，缺省）** 或 CPU 栅格 |
| Exchange：图构建 | `geometry/graph_merge.inc`（键编码、闭合检验） | `graph_build.comp` | 现有分片 + 排序 |
| Exchange：日照 | `geometry/sunlit_sample.inc`、`geometry/sunlit_fill.inc`（原 `fillUnsampledSunlit`） | `direct_rayquery.comp` / `direct_resolve.comp` | Embree |
| Radiation | `radiation/radiosity_jacobi.inc`、`radiation/incident.inc`、`radiation/ground_mean.inc` | 对应 `.comp` | `parallel_for`，按 CSR 行 |
| Observe | `obs/facet_apparent.inc`（表观反射率、辐亮度、MWIR 太阳项 `mwir_solar`） | 新薄壳 | `parallel_for` |

**关键变化：CPU 默认改用 Embree 可见性**。用与 ray query 完全相同的方向集、样本点生成与排序容差（相对包围球半径 1e-6），使 CPU 与 GPU 的缺省算法相同（修 P4）。CPU 栅格保留为 `control.facetVisibility=raster`。这会改变 CPU 后端的缺省结果（约 1% 采样差异的量级），需要单列为一次缺省值变更（18 章决定 7 的一部分）。

**一致性判据**：同算法下可见性图边集一致率 ≥ 99.99%、权重相对差 ≤ 1e-5；类别均值辐射 ≤ 1e-4 相对；逐面元差异的分位数报告（50/99/99.9%）。

**特殊问题**：ray query 排序容差在 ≥ 10 km 场景可能与 1 cm 厚地面混淆（2026-11 优化方案已记录），CPU 侧照搬同一容差与同一回退规则。

**工作量**：中（Embree 可见性）+ 中（拆出 FacetRT 阶段）。

### 7.2 FacetEB

**目标阶段与核**：在 FacetRT 之上：

| 阶段 | 单源核 | 说明 |
|---|---|---|
| 状态转移 | `solve/sunlit_transfer.inc`（原 `sunlitStateTransfer` / `applySunlitStateTransfer`） | 温度、土壤历史、剖面同权移动 |
| 短波窗口 | `radiation/shortwave_window.inc` | 按 `spectralAccelerationWidth` 分窗，窗口平均光学 |
| 长波光学 | `optics/longwave_fe.inc`（`energy.comp:79-87`） | |
| 节点平衡 | `solve/node_balance_fe.inc`：叶（`coupledLeaf`、`stomatalRoot`、`temperatureRoot`）、地面、薄壳、墙板、水面、光伏、船体 | **合并 `energyphysics.h` 与 `energy_math.glsl`** |
| 阻抗 | `aero/most.inc`（`psiM/psiH/phiH`）、`aero/canopy_fe.inc`、`aero/free_convection.inc`、`aero/urban_canyon.inc` | |
| 光合 | `leaf/collatz.inc`、`leaf/farquhar.inc`（原 `leafbiochemistry.h`，需改成状态码返回，不再抛异常） | |
| 储热 | `storage/soil_column12.inc`（`soilResponse`）、`storage/soil_memory.inc`、`storage/wall.inc`（`wallResponse`）、`storage/lumped.inc`（`solveLumpedCore`） | 集总体上 GPU |
| 牛顿步 | `solve/newton_fe.inc`（±5 K、[220, 360] K、叶片用联立步长） | |
| 稳定度 | `solve/stability_fe.inc`（`inverseObukhov`、`updateStability`） | 场景级归约由执行器做 |
| 收敛 | `solve/convergence_fe.inc`（失败占比、等效温度残差） | 计数归约 |

**合并两份物理的步骤**（每一步都要求逐位相同）：

1. 以 `energyphysics.h` 为蓝本，逐函数改写为 `.inc`，C++ 端 `Kernels<double>` 实例化，替换 CPU 路径的调用，跑 FacetEB 回归，要求**逐位相同**。
2. 对照 `energy_math.glsl` 的每个函数与新 `.inc` 的差异（分支、容差、NaN 传播、FP64 超越函数）。已知差异：GPU 自实现 `dexp/dlog/dpow`（16 项泰勒级数），与 `std::exp` 末位不同。处理：`ss_math64.glsl` 保留 GPU 的实现，C++ 端 `Kernels<double>` 用 `std::`；另提供 `Kernels<double, Ss64Math>` 变体用同一套泰勒实现，供 CPU/GPU 逐位对照。
3. GPU 薄壳切换到 `.inc`，跑回归，要求与切换前 GPU **逐位相同**（若因 `dexp` 实现调整而不同，记录差异量级并单独确认）。
4. 删除 `energy_math.glsl` 中已迁移的部分；`STREAM_ENGINE_FACET_VALIDATE_ENERGY` 影子审计保留，改为调用 `Kernels<double>`。

**集总热质量上 GPU**：`solveLumpedCore` 是每个集总体的向后欧拉，体数少（一般 < 100），GPU 上一个工作组处理全部即可；或者保留在 CPU、只在节点之间与 GPU 交换（数据量小）。建议后者，改动最小，并取消"含集总体就整个能量平衡走 CPU"的限制。

**拆 `runFacetEBCore`**：按 `code-modules.md` 6.6.1 的区段表拆成 `solvers/facet/eb.cpp` 中的成员函数（`initState`、`beginNode`、`transferStates`、`solveShortwave`、`coupleEnergy`、`postProcessNode`、`writeNode`、`finish`），闭包共享的状态收进 `FacetEbState` 结构体。每拆一个区段跑一次回归。

**一致性判据**：确定性；CPU double 对 GPU FP64 温度 ≤ 1e-6 K（同一套 `dexp` 时）或 ≤ 0.01 K（引擎温度容差）；收敛标志一致；节点迭代数差 ≤ 1。

**工作量**：大。

### 7.3 VoxelRT

**目标阶段与核**

| 阶段 | 单源核 | 现着色器 |
|---|---|---|
| Exchange（gap） | `geometry/voxel_solar.inc`：沿太阳方向 HDDA 追踪、建筑多起点（`solar.comp:146-209`） | `voxelrad_solar.comp`（225 行） |
| Radiation（diffuse） | `radiation/voxel_diffuse.inc`：64 漫射方向、碰撞阶数、`cumulated/induced` 交替槽位、空块跳过、方向旋转 | `voxelrad_diffuse_single.comp`（1290 行） |
| Observe（out） | `obs/voxel_image.inc`：视线追踪、覆盖加权、4×4 补采样、热红外 `(R+T)·环境 + ε·B(T)` | `voxelrad_image.comp`（790 行） |
| 公共 | `geometry/lidf.inc`（原 `lidf_common.h`，已是单源）、`bsdf/voxel_phase.inc`、`kernels/sample/dirs64.inc` | |

**GPU**：现有三条管线改为薄壳 + 单源核；`runRTAccelerated` 的波段批处理（`spectralBatchSize` 1–4）保留在外循环。

**CPU**：外循环与 GPU 相同（太阳角不变时复用 gap 与 diffuse）。每个阶段 `parallel_for` 遍历体元 / 像素；HDDA 用 PNanoVDB C 版本。碰撞阶数之间是全局依赖（下一阶读上一阶的全场），所以每一阶是一个并行区。

**一致性判据**：gap 与 diffuse 在 `voxelDirectionRotation=legacy` 下是确定的（方向集固定），CPU float 对 GPU float 每体元相对差 ≤ 1e-5；out 阶段含补采样，同样确定。开启 `rot` 后随机数按单元号，判据同上（随机数相同），若仍有分叉则退到统计判据。

**特殊问题**：`maxIteration` 主机端从未赋值、沿用缺省 3，着色器旧路径用 `maxIteration > 1` 作开关（`code-modules.md` 5.3.2）——单源化时把这种隐式开关改为显式参数，并在回归里保证缺省行为不变。

**工作量**：大。

### 7.4 VoxelEB

体量最大（19 个 SPIR-V、381 KB），按依赖顺序分批单源化，每批完成后 GPU 逐位回归、CPU 对照：

| 批次 | 内容 | 单源核 | 现着色器（行数） |
|---|---|---|---|
| V-a 太阳与直射 | gap、directVNIR | `geometry/voxel_solar.inc`（与 VoxelRT 共用）、`radiation/voxel_direct_vnir.inc` | `voxelrad_solar.comp`（257）、`voxelrad_direct_VNIR.comp`（148） |
| V-b 短波多次散射 | scatteringVNIR stage 2、scatteringTrace stage 0/1/3/4 | `radiation/voxel_scatter_source.inc`、`radiation/voxel_scatter_trace.inc` | `voxelrad_scattering_VNIR.comp`（709，含 16 KiB 共享内存核） |
| V-c 长波 | diffuseTIR | `radiation/voxel_diffuse_tir.inc`（与 VoxelRT diffuse 共享方向循环） | `voxelrad_diffuse_TIR_single.comp`（665） |
| V-d 阻抗 | aero（含 MOST 变体） | `aero/voxel_column.inc`（扫描上方体元柱）、`aero/most.inc`（与 Facet 共用） | `aeresist.comp`（701） |
| V-e 生理 | bio | `leaf/collatz.inc`、`leaf/farquhar_m12.inc`（与 Facet 共用同族） | `biochemical.comp`（427）、`biochemical_m12.comp`（562） |
| V-f 通量与牛顿 | evapo、budget、updateTp | `flux/voxel_fluxes.inc`、`solve/newton_ve.inc`、`storage/voxel_history.inc`、`storage/soil_memory.inc` | `evapo.comp`（370）、`budget.comp`（498）、`updateTp.comp`（250） |
| V-g 流体 | fluidLbm、fluidCommit | `fluid/d3q19_bgk.inc`、`fluid/coupling.inc` | `fluid_lbm.comp`（302）、`fluid_lbm_commit.comp`（39）、`fluid_coupling.glsl` |
| V-h 成像 | out | `obs/voxel_image.inc`（**与 VoxelRT 合并**，EB 额外传温度与图像环境系数） | `voxelrad_image.comp`（922） |

**散射核的共享内存**：`scatteringVNIR` 的 16 KiB 共享内存部分保留在 GLSL 薄壳；把它调用的逐单元内层计算抽成单源函数。CPU 侧用"每线程处理一个工作组大小的块、块内局部数组代替共享内存"的写法调用同一个内层函数。

**耦合迭代外循环**（`kiter` 0..49、生理 25 次、MOST 1/L 更新、收尾评估）移到 C++ 外循环，**迭代上限与生理迭代数从硬编码改为参数**（缺省值不变：50、25），删除从未派发的 `updateL`。

**LBM**：D3Q19 每格独立更新（拉格朗日步 + 碰撞），非常适合 CPU 的 SIMD；CPU 侧按 z 层并行，A/B 双缓冲保持。

**一致性判据**：

| 量 | 判据 |
|---|---|
| 短波吸收（确定性部分） | CPU float 对 GPU float 每体元 ≤ 1e-5 相对 |
| 类别均温（7 类场景） | ≤ 1e-4 K（与 2026-11 空块跳过的验收口径一致：类均温 < 1e-5 K 的量级） |
| 最终未收敛状态数 | 相同，或差 ≤ 总数的 0.01% |
| 流体 | 每步速度场 ≤ 1e-5 相对，100 步后统计量（均值、方差）≤ 1e-4 相对 |

**工作量**：特大（全设计中最大的一块）。

### 7.5 RayTracing

**目标结构**：把 `offline.rgen` 的路径追踪循环抽成单源核 `obs/path_trace.inc`，由宿主钩子 `ss_trace_closest` / `ss_trace_any` 求交：

```
PathTrace(pixel, sample) — 单源
  ├─ 生成相机光线（透视 / 正射 / UAV）
  ├─ for depth < maxDepth:
  │    hit = ss_trace_closest(ray)                ← 钩子
  │    材料、纹理因子、BSDF 采样（surface_brdf / specular / water / hapke）— 单源
  │    直射：ss_trace_any(shadow ray)            ← 钩子（周期边界：逐副本）
  │    俄罗斯轮盘、光谱吞吐（RT_MAX_WAVE 分档）
  └─ 写像素各波段 HDRF / 辐亮度 / 亮温
```

**GPU 两种选择**（E5 先测性能再定）：

| 方案 | 做法 | 优点 | 缺点 |
|---|---|---|---|
| R1 ray query 计算着色器 | 一个 `.comp` 薄壳调用 `PathTrace`，钩子用 `rayQueryEXT` | CPU/GPU 同一份路径循环，结构最简 | 可能比 RT 管线慢（无 SBT 调度、发散更大） |
| R2 保留 RT 管线 | `offline.rgen` 调用单源的 BSDF/采样/光谱函数，路径循环仍在 rgen | 性能不变 | 路径循环两份（rgen 与 CPU） |

判据：R1 在 `rt_urban`、`rt_forest`、`rt_crop` 三个回归用例上等样本耗时不超过 R2 的 1.15 倍，就选 R1；否则选 R2，并把路径循环的结构对照写进测试（两边对同一像素、同一样本输出路径事件序列，逐事件比较）。

**CPU**：`EmbreeTracer`；按图块（例如 16×16）`parallel_for`，块内按扫描线；Embree 的 packet 接口（`rtcIntersect8/16`）作为后续优化。自适应采样（侦察遍 → sigma → 二分缩放 → 正式遍）在 C++ 外循环，两端共用。

**一致性判据**（蒙特卡罗）：同采样器、同种子规则下，逐像素 `z = (μ_cpu − μ_gpu) / sqrt(σ²_cpu/n + σ²_gpu/n)`，|z| > 4 的像素占比 ≤ 0.1%，全图均值差在 3 个联合标准误以内；另外在 `samples=1`、`maxDepth=1` 的确定性配置（只算一次直射）下要求逐像素 ≤ 1e-5 相对，用来排除系统性 BSDF 差异。

**工作量**：大。

### 7.6 PixelRT

**从 `runImage` 拆出的阶段**

| 阶段 | 来源步骤 | 单源核 | GPU | CPU |
|---|---|---|---|---|
| Load | 1、2 | — | — | 现有代码搬到 `solvers/pixel/stages/load.cpp` |
| Optics | 5 | `optics/prospect.inc`（2001 波长，按地类算一次）、`optics/bsm.inc`（含水量 1000 档缓存） | 地类数 × 波长很小，**留在 CPU**，结果作为表上传 | 同 |
| Exchange | — | `hom3/exchange.inc`（`HomCanopyT` 构造、`split`）、`geometry/canopy_fractions.inc`、`geometry/spherical_coeff.inc`（64 点 Gauss） | 每像素一线程 | `parallel_for` 按行 |
| Observe | 7、8、11 | `obs/canopy_reflectance.inc`、`obs/thermal_pixel.inc`（含反射天空；hill 12 锥面、ridge 两翼 + 端面的子面元合成已于 2026-12-06 从像元引擎去掉，复合地形只有统计锥群）、`obs/planck.inc`、`optics/hapke_table.inc`（0.1° 表，CPU 建表、上传） | 每像素一线程 | `parallel_for` 按行 |
| Write | 12 | — | 回读 | 现有 |

- RT 读入组分温度（四组分常数 / 栅格 / 4 波段文件）是 Load 的一部分。
- `thermalPixel<T>` 当前同时被成像、反演、同化使用（`thermal_view` 是"单一实现"，`thermal_view.h:19-22`），单源化后这个性质保持：`Kernels<double>` 给成像，`Kernels<Dual<8>>` 给同化，GPU 给批量成像。
- GPU 数据布局：每像素的输入按 SoA 打包（LAI、地类码、含水量档、观测几何、地形参数、四组分温度），地类相关的光谱表与 Hapke 表作为只读缓冲。

**一致性判据**：确定性；GPU float 对 CPU double：BRF ≤ 1e-5 相对，亮温 ≤ 0.01 K；CPU 重构前后 double **逐位相同**。

**工作量**：中。

### 7.7 PixelEB

**阶段**：PixelRT 的全部 + 强迫 + Solve。

| 部分 | 单源核 | 说明 |
|---|---|---|
| 强迫插值 | — | `PixelForcing` 留在 CPU：对每像素、每节点预先生成 `Forcing` 数组（SoA `[node, pixel, var]`），上传 GPU。节点数约 8（起转 7 + 过境），变量约 10，开销小 |
| 坡面短波 | `forcing/surface_shortwave.inc` | 每像素每节点 |
| 短波吸收 | `radiation/shortwave_components.inc`（50 nm 分组约 41 bin） | |
| 阻抗 | `aero/raupach.inc`、`aero/resistance_st.inc`（每段 ≤ 400 s m⁻¹、LAI < 0.5 smoothstep）、`aero/most.inc`（稳定侧 `min(1/L, 1/zref)`） | |
| 气孔 | `leaf/farquhar_bb_st.inc`（g0 = 0.01 下限） | |
| 土壤热 | `storage/history7h.inc`（`surfaceHeatFluxT`）、`storage/column16.inc`（`depthHeatFlux`）、`storage/ratio.inc` | |
| 节点求解 | `solve/energy_node_st.inc`：`balances`、`updateTemperature`（阻尼 0.8、单步 ≤ 5 K、[175, 380] K）、1/L 自适应松弛（0.5 起、变号 ×0.5、同号 ×1.1、下限 0.02）、**括号回退**（只在过境节点、最多 4 × maxIterations）、冰雪温度上限与融化热汇、最终验收 | 整个节点求解在一个线程内完成 |
| 时间推进 | `solve/march_st.inc` | 每像素一线程，节点循环在核内 |

**GPU 实现要点**：

1. 一个像素一个线程，核内完成全部起转节点的推进（约 8 节点 × 最多 50 次迭代 + 括号回退）。线程间无依赖，没有同步。
2. 括号回退导致线程发散：大多数像素不进回退。做法是两遍：第一遍所有像素做常规迭代，记录未闭合像素；第二遍只对这些像素启动回退（压缩索引列表）。
3. 状态（土壤热历史 7 h、16 节点土柱）放在每像素的私有数组；寄存器压力过大时放全局内存 SoA。
4. 精度：先 FP64 跑通；再试 FP32，验收是四组分温度与 FP64 的差 ≤ 0.05 K 且收敛标志一致率 ≥ 99.9%。达不到就保留 FP64，或只在残差与 1/L 更新处用 FP64（混合精度）。

**CPU**：现有 OpenMP 逐行并行保留（`schedule(dynamic, 2)`），核换成单源 `Kernels<double>`，**要求与迁移前逐位相同**。

**同化（`ebSolver`）**：过渡期保留在原生任务 `pixel-assimilate` 中，用 `Kernels<Dual<8>>`；S4 联合隐式微分在 stream-jax 完成后，再决定原生同化是否也改为联合版本（12 章）。

**一致性判据**：确定性迭代：GPU FP64 对 CPU double 温度 ≤ 1e-6 K；GPU FP32 ≤ 0.05 K；收敛标志、回退标志、QA 位一致率 ≥ 99.9%；`scene_summary.json` 的计数项（`ebConverged`、`ebBracket`、`iceMeltPixels` 等）差 ≤ 0.1%。

**工作量**：中到大。

### 7.8 后端组合汇总

| 求解器 | GPU 遍历 | CPU 遍历 | 单源核数（估） | 外循环 | 判据类型 | 工作量 |
|---|---|---|---|---|---|---|
| FacetRT | ray query / 栅格 | Embree / CPU 栅格 | 约 10 | 共用 | 确定（同算法） | 中 |
| FacetEB | 同上 | 同上 | 约 20 | 共用 | 确定迭代 | 大 |
| VoxelRT | PNanoVDB + TLAS | PNanoVDB + Embree | 约 8 | 共用 | 确定 / 统计 | 大 |
| VoxelEB | 同上 | 同上 | 约 25 | 共用 | 确定迭代 / 统计 | 特大 |
| RayTracing | RT 管线或 ray query | Embree | 约 10 | 共用 | 统计 | 大 |
| PixelRT | 无 | 无 | 约 8 | 共用 | 确定 | 中 |
| PixelEB | 无 | 无 | 约 15 | 共用 | 确定迭代 | 中–大 |

### 7.9 lavapipe 的位置

降级为诊断后端 `--backend vk-cpu`：在没有 GPU 的机器上跑 GPU 代码路径本身，用于复现 SPIR-V 层面的问题、确认着色器行为。不再作为产品的 CPU 版本，不参与性能承诺，不进 `auto` 的候选。

---

## 8. 命令行、协议、运行清单与构建

### 8.1 命令行

```
stream-engine run <solver> <input.json> [output_dir]
              [--backend cpu|gpu|auto|vk-cpu] [--device N] [--threads N]
              [--precision float|double] [--deterministic]
              [--dump C2,C3,C4] [--dump-nodes all|0,23,24]
    solver ∈ facetrt faceteb voxelrt voxeleb raytracing pixelrt pixeleb

stream-engine chain <input.json> faceteb raytracing          # 运行链（5.3 节）

stream-engine task pixel-invert     <input.json>             # 过渡期：原 STREAM 步骤 9
stream-engine task pixel-assimilate <input.json>             # 过渡期：原 STREAM 步骤 10

stream-engine list-devices [--json]
stream-engine preflight <solver> <input.json> [--backend ...]   # 估内存 / 显存，给出 auto 的选择
stream-engine selftest --parity <solver> <input.json> [--report out.json]
stream-engine selftest --kernels                             # 单源核 CPU 实例化单元测试

stream-engine era5-register | forcing-register | forcing-preset | forcing-check ...   # 原 stream-engine.exe 子命令，原样保留
```

**兼容入口**（保留至少一个版本）：

| 旧命令 | 转成 |
|---|---|
| `histream eFacetRT <project.json> [out]` | `stream-engine run facetrt <project.json>`（兼容读取器读 `stream-engine-project`） |
| `histream eFacetEB / eVoxelRT / eVoxelEB / eRaytracing ...` | 同理 |
| `histream --list-devices` | `stream-engine list-devices` |
| `stream run <config.json>` | `mode=rt` → `run pixelrt`；`mode=eb` → `run pixeleb`；配置含反演 → `task pixel-invert`；含同化 → `task pixel-assimilate` |

兼容入口可以是同一个可执行文件按 `argv[0]` 或首个参数识别，也可以是两个很小的转发程序（决定 2）。

### 8.2 后端选择 `auto`

```
auto:
  1. 枚举设备（Vulkan 物理设备；排除 lavapipe）
  2. 对每个 GPU：estimateGpuBytes(solver, input) ≤ 0.85 × 可用显存，且满足特性要求
     （FacetEB/PixelEB-FP64 需要 shaderFloat64；ray query 需要 VK_KHR_ray_query；RayTracing R2 需要 RT 管线）
     → 选第一个满足的 GPU
  3. 否则 estimateHostBytes ≤ 0.8 × MemAvailable → CPU
  4. 否则报错（退出码 3），给出两种估计值与上限
运行清单写明：候选列表、每个候选的估计值、选择与原因
```

估算公式与服务端 `runPreflight` 用同一份（迁到引擎里，服务端调用 `stream-engine preflight`，不再自己维护一套；修 `server.mjs:1182` 与引擎估算不一致的风险）。

### 8.3 退出码（统一）

| 码 | 含义 | 旧 三维模式 | 旧 STREAM |
|---|---|---|---|
| 0 | 成功 | 0 | 0 |
| 1 | 运行失败 | 1 | 1 |
| 2 | 完成但有未收敛单元（结果保留） | 2（FacetEB） | —（STREAM 的 2 是用法错误） |
| 3 | 资源创建失败（含内存 / 显存不足） | 3 | — |
| 4 | 初始化失败（输入无效） | 4 | 3（校验或登记失败） |
| 5 | 设备查询失败 | 5 | — |
| 6 | **CPU/GPU 影子审计不一致**（新，原 FacetEB 用 3，与资源失败冲突） | 3（FacetEB） | — |
| 64 | 用法错误 | 64 | 2 |

PixelEB 的未收敛像元也返回 2。兼容入口 `stream run` 按旧 STREAM 码表映射回去，保证旧脚本不受影响。

### 8.4 stdout 行协议（统一）

| 行 | 格式 | 来源 |
|---|---|---|
| 进度 | `PROGRESS\t<0-100>\t<阶段文本>` | 三维模式 现有格式；STREAM 的 `STREAM\tprogress\t…` 在兼容入口转换 |
| 阶段 | `STAGE\t<solver>\t<stage>\t<begin|end>\t<ms>\t<backend>` | 新；供服务端显示与计时 |
| 结果 | `RESULT\t<文件>` | 现有 |
| 过程产品 | `PROCESS\t<路径>` | 现有 |
| 观测 | `OBSERVATION\t...` | 现有 |
| 节点握手 | `FACET_STEP` / `FACET_ACK` → 推广为 `NODE_STEP\t<solver>\t<节点>\t<token>\t...` / `NODE_ACK\t<节点>` | 现有 FacetEB 机制推广到全部 EB |
| 诊断 | `ENERGY_BALANCE`、`SHORTWAVE_*`、`FACET_CONVERGENCE`、`PASS_TIMING` 等 | 现有，保留 |
| 日志 | 其他行，原样转给前端 | |

### 8.5 运行清单 `run-manifest.json`

把 FacetRT/FacetEB 已有的 `execution` 字段推广到全部求解器：

```json
{
  "kind": "stream-run-manifest", "schemaVersion": 1,
  "solver": "voxeleb", "chain": null,
  "status": "completed",                     // running | completed | non_converged | failed
  "exitCode": 0,
  "engine": { "version": "3.0.0", "binarySha256": "...", "kernelSourcesSha256": "...", "shaderSha256": "..." },
  "input": { "path": "...", "sha256": "..." },
  "backend": {
    "requested": "auto", "selected": "cpu",
    "reason": "estimated GPU memory 31.2 GiB > 0.85 × 24 GiB; host 31.9 GiB ≤ 0.8 × 256 GiB",
    "candidates": [ { "device": "RTX ...", "estimateBytes": 33500000000, "accepted": false } ],
    "threads": 64, "precision": "float", "deterministic": false
  },
  "stages": [
    { "stage": "exchange",  "backend": "cpu", "tracer": "pnanovdb", "ms": 1830 },
    { "stage": "radiation", "backend": "cpu", "ms": 52100 },
    { "stage": "solve",     "backend": "cpu", "ms": 20450, "iterations": [12, 9] },
    { "stage": "observe",   "backend": "cpu", "ms": 4100 }
  ],
  "cutpoints": ["C3", "C4"],
  "quality": { "nonConvergedCells": 0, "warnings": [] },
  "settings": { "sha256": "...", "nonDefault": { "control.voxelEmptySkip": true } }
}
```

### 8.6 构建

| 目标 | 内容 | 依赖 |
|---|---|---|
| `ss_core`（静态库） | `engine/core` | GDAL、netCDF、Eigen（按需） |
| `ss_kernels_cpu`（静态库） | 单源核的 C++ 实例化 | 无 |
| `ss_exec_cpu`、`ss_trace_cpu` | CPU 执行器与 Embree 遍历器 | OpenMP、Embree 4 |
| `stream_vk`（**动态库**） | Vulkan 执行器、遍历器、着色器管线 | Vulkan、nvpro_core |
| `stream-engine`（可执行） | 求解器与命令行 | 以上；运行时按需加载 `stream_vk.dll` |
| `shaders`（自定义目标） | glslc 编译 SPIR-V；include 路径含 `engine/kernels` | glslc |
| `ss_kernel_tests` | 单源核测试（CPU 实例化 + `glslangValidator` 编译检查） | GoogleTest 或现有轻量测试写法 |

- `stream_vk.dll` 做成动态加载：CPU 运行不加载 Vulkan，坏掉的 GPU 驱动不会阻塞 CPU 运行（现在用 `VK_DRIVER_FILES` 限定 lavapipe 达到类似效果，`appsetting.cpp:83-89`）。
- 着色器目录全部小写，修 P8（`shader/RayTracing` → `shaders/raytracing`）。
- OpenCV 只被部分 三维模式 代码使用，迁移时确认用途；能用 GDAL 替代的去掉，以减小包体（待查）。
- 打包：`electron-builder.yml` 与 `tools/stage-package-assets.mjs` 增加 `embree4.dll`、`tbb12.dll`（若用 TBB）；lavapipe 继续随包（作为 `vk-cpu`）。

---

## 9. 工程格式、服务端与 GUI

### 9.1 工程字段

`stream-studio-project`（磁盘）增加：

```json
"execution": {
  "solver": "faceteb",            // 取代 mode: "eFacetEB"
  "impl": "engine",               // engine | jax | proxy（jax、proxy 在 X3/J 阶段之后开放）
  "backend": "auto",              // 取代 control.computeBackend
  "chain": ["raytracing"]         // 可选：下游观测渲染器
}
```

- 读取旧工程：`mode: eFacetEB` → `solver: faceteb`；`control.computeBackend` → `execution.backend`（旧字段保留读取，写回时写新字段，并保留旧字段一个版本以便降级打开）。
- `project-schema.js` 的 `PROJECT_MODES` 改为 `SOLVERS = ['facetrt','faceteb','voxelrt','voxeleb','raytracing','pixelrt','pixeleb']`；`normalizeProject` 加旧值映射。
- STREAM 的 `stream-image-config v2` 由 `server/stream/config.mjs` 生成；改为生成 `stream-run-input`（`solver: pixelrt|pixeleb`），旧格式由兼容读取器读。

### 9.2 服务端

| 改动 | 现状 | 目标 |
|---|---|---|
| 运行入口 | `/api/run`（三维模式）与 `/api/stream/*`（STREAM）两套 | 统一 `/api/run`，请求体 `{solver, impl, backend, chain}`；`/api/stream/*` 中与运行无关的（强迫数据包、栅格预览）保留 |
| 引擎驱动 | `server.mjs` 与 `server/stream/index.mjs` 各自 spawn、各自解析进度 | 一个 `server/engine-runner.mjs`：spawn `stream-engine`、解析统一协议、映射统一退出码 |
| 预检 | `runPreflight`（`server.mjs:1182`）自己估显存 | 调用 `stream-engine preflight`，前端显示 GPU / CPU 的估计与 auto 的选择 |
| 结果读取 | 面元 `server/facet-result.mjs`，体元 / RT 读 ENVI 转 TIFF，STREAM 读 GeoTIFF | 不变；加切口读取（与 `facet-result.mjs` 共享数组描述符解析） |
| 结果目录后缀 | `_f`、`_v`（`server.mjs:1410`） | 按族：`_facet`、`_voxel`、`_pixel`、`_ray`；旧目录可读 |
| 统计标签 | `STATISTICS_MODE_LABELS`（`server.mjs:3072`） | 改为求解器显示名表 |
| 任务池 | `server/task-pool.mjs` | 增加"CPU 后端任务占用线程数"的调度，避免同时跑多个 CPU 求解器把机器打满 |

### 9.3 GUI

- 解决方案菜单：7 个求解器分三族加 RayTracing 显示；"像元辐射传输 / 像元能量平衡"改名 PixelRT / PixelEB。
- `stream-unified-workflow.md` 的"组分温度来源：给定 / 能量平衡 / 由观测反演"保留，内部分别对应 `pixelrt` / `pixeleb` / `stream-inv`。
- 运行面板加"计算设备：自动 / GPU / CPU"，显示预检结果（例如"GPU 显存不足，将使用 CPU，预计内存 31.9 GiB"）。
- 运行结果页显示运行清单里的阶段耗时与后端。
- i18n：新增词条走 `i18n.js`，沿用 `review_now/i18ncheck.js` 一类检查。

### 9.4 运行链

`faceteb → raytracing`：服务端先跑 FacetEB，取最后节点（或指定节点）的 C4 温度，写入 RayTracing 的运行时输入（`materials.temperatures.fromRun`），再跑 RayTracing。RayTracing 的热红外成像因此与 FacetEB 的温度场一致。VoxelEB → RayTracing 的映射规则在 E5 之后定。

### 9.5 Python 工作进程（jax / proxy 执行）

`impl=jax|proxy` 时，服务端 spawn `python -m streamjax.run <solver> <input.json>` 或 `python -m streamproxy.run ...`，协议与引擎相同（`PROGRESS`、`RESULT`、退出码、运行清单）。Windows 本机 Python 是占位程序，所以这条路径在 Windows 上需要一个打包的 Python 环境，或者只在 WSL / Linux 上开放；GUI 上的"快速预览"（X3）用 ONNX Runtime 在 Node 进程内推理，不依赖 Python。

---

## 10. stream-jax：可微重构

### 10.1 定位

stream-jax 是**同样 7 个求解器的可微版本**，按同样的阶段与切口组织。它不替代原生引擎做生产计算，提供四样引擎给不了或给得不好的东西：

1. 反向模式梯度（参数多、观测多时比前向 `Dual<8>` 省）；
2. 隐式微分与联合隐式微分（修 STREAM 同化冻结 1/L 的缺陷）；
3. GPU 上的大批量 `vmap`（参数扫描、集合、代理训练标签）；
4. 和代理、反演在同一个自动微分框架里联立。

### 10.2 包结构

```
streamjax/
├─ core/ forcing/ optics/ geometry/ radiation/ aero/ leaf/ flux/ storage/ solve/ obs/   # 已有，按域，注册表管理
├─ io/                         # 已有：读引擎运行时工程与输出；新增 stream_run_input.py、cutpoints.py（读引擎切口导出）
├─ cutpoints.py                # 新：C0–C5 的 NamedTuple 类型
├─ solvers/                    # 新：7 个求解器的装配
│  ├─ base.py                  # Solver 协议、阶段注册、from_cut / to_cut 调度
│  ├─ facetrt.py  faceteb.py  voxelrt.py  voxeleb.py  raytracing.py  pixelrt.py  pixeleb.py
├─ params.py                   # 新：参数集（名称、单位、变换、范围），与 stream-proxy 的参数空间同一份定义
└─ run.py                      # 新：命令行工作进程（9.5 节）
```

已有的 `solve/stream_forward.py`、`facet_forward.py`、`voxel_forward.py`、`*_time_march.py` 不删，作为 `solvers/*.py` 的内部实现被调用；`solvers/` 只负责统一接口与切口。

### 10.3 切口类型

```python
# streamjax/cutpoints.py
class C1Optics(NamedTuple):
    rho: jax.Array            # [material|cell, band]
    tau: jax.Array
    rho_tir: jax.Array        # [material|cell]
    tau_tir: jax.Array
    eps: jax.Array
    band_nm: jax.Array

class C3Radiation(NamedTuple):
    sw_abs: jax.Array         # [node, cell, state]，单侧面积口径
    sw_direct_abs: jax.Array
    sw_inc: jax.Array
    par_abs: jax.Array
    lw_in: jax.Array
    category: jax.Array       # [cell]，静态

class C4State(NamedTuple):
    t: jax.Array              # [node, cell, state]
    rn: jax.Array; h: jax.Array; le: jax.Array; g: jax.Array
    ra: jax.Array; rs: jax.Array
    converged: jax.Array      # [node, cell] bool，不可导

class C5Observation(NamedTuple):
    value: jax.Array          # [view, band, y, x] 或 [view, band, category]
    quantity: tuple[str, ...] # 每波段："brf" | "radiance" | "bt"
    band_nm: jax.Array
```

`C2Exchange` 按族不同（`FacetGraph`、`VoxelPaths`、`Hom3Exchange`），统一放在 `C2Exchange.payload`，带 `family` 标签。

### 10.4 求解器接口

```python
# streamjax/solvers/base.py
class Solver(Protocol):
    name: str                                     # "pixeleb"
    stages: tuple[str, ...]                       # ("load","optics","exchange","radiation","solve","observe")

    def load(self, run_input: str | Path, *, settings=None) -> Case: ...
    def default_params(self, case: Case) -> ParamSet: ...
    def run(self, case: Case, params: ParamSet, *,
            from_cut: Literal["C0","C1","C2","C3","C4"] = "C0",
            to_cut:   Literal["C1","C2","C3","C4","C5"] = "C5",
            given: dict[str, Any] | None = None,   # from_cut 之前的切口数据（例如引擎导出的 C2）
            mode: Literal["engine","exact"] = "exact") -> RunResult: ...
    def operator(self, case: Case, parameters: Sequence[str],
                 observations: Sequence[str], **kw) -> ForwardOperator: ...
```

用法示例：

```python
from streamjax.solvers import faceteb, pixeleb

# 1) PixelEB 端到端可微
case = pixeleb.load("run/pixeleb/input.json")
p = pixeleb.default_params(case)
out = pixeleb.run(case, p.replace(lai=2.5, smc=0.2), to_cut="C5")
op = pixeleb.operator(case, ["lai", "smc", "vcmax"], ["bt_b10", "bt_b11", "brf_b4", "brf_b5"])
J = op.evaluate_jacobian(op.pack(p))

# 2) FacetEB：从引擎导出的 C2（可见性图）开始，只对能量平衡求导
case = faceteb.load("run/faceteb/input.json")
c2 = streamjax.io.cutpoints.read("run/faceteb/out/cutpoints", "C2")
res = faceteb.run(case, faceteb.default_params(case), from_cut="C2", to_cut="C4", given={"C2": c2})
```

### 10.5 各求解器的路线

J = JAX 实现；D = 读引擎导出的固定量；"—"表示该求解器没有这个阶段。

| 求解器 | C1 | C2 | C3 | Solve | C5 | 可导的参数 | 不可导（固定拓扑） | 现有基础 |
|---|---|---|---|---|---|---|---|---|
| PixelRT | J | J（hom3） | — | 读入 T | J | 叶片光谱参数、LAI、热点、土壤光谱与含水量、温度、发射率 | 地类码、地形类别 | `st` 50/71 done；`stream_forward.py` |
| PixelEB | J | J | J | J；隐式微分；S4 联合 `(T, 1/L, w*)` | J | 上述 + Vcmax、Ball-Berry 斜率、rss、土壤热参数、强迫 | 起转节点选择 | 同上 + `time_march.py`、`stream_implicit_jacobian.py` |
| FacetRT | J | D 或 J（`facet_graph.py`） | J（辐射度） | — | J | 光学、温度、光源 | 面元位置、可见性边集 | `facet_rt.py`、`facet_graph.py` |
| FacetEB | J | D 或 J | J | J；收敛点隐式微分；与 G2a 对照 | J | 上述 + 生理、土壤、墙板、强迫 | 同上；单元类别 | `fe` 30/48；`facet_forward.py`、`implicit_jacobian.py` |
| VoxelRT | J | D 或 J（`voxel_rays.py`） | J | — | J | LAD、光学、LIDF 参数、温度 | 体元占据 | `voxel_rt.py` |
| VoxelEB | J | D 或 J | J | J（`ve` 线，**1/42 done，最大缺口**） | J | LAD、光学、生理、土壤 | 体元占据；LBM 不求导（流体场作固定输入） | `voxel_eb.py`、`voxel_forward.py` |
| RayTracing | J | — | — | — | J（公共随机数下的路径权重导数） | 材料光学、温度 | 几何（不做边缘采样） | `raytracing.py`、`raytracing_sampling.py` |

### 10.6 求导策略

| 情形 | 做法 |
|---|---|
| 闭式公式 | 直接自动微分；kink、死区、钳位在模块说明里列出，不计入 V3 阈值 |
| 收敛点（节点平衡） | `jax.custom_vjp` / `custom_jvp` 包住前向求解（`mode="exact"` 求到机器精度），反向用 `dT/dθ = −(∂R/∂T)⁻¹ ∂R/∂θ`；`∂R/∂T` 是逐单元小块（Facet 每侧 1×1、Pixel 4×4、加 1/L 与阵风时 6×6），用 `jax.jacfwd` + `jnp.linalg.solve` |
| 场景耦合（长波、1/L） | 场景级隐式微分：未知量 = 所有单元温度 + 场景 1/L；用 Krylov（GMRES）解伴随方程，矩阵向量积由 `jax.jvp` 给出，不显式形成大矩阵 |
| 时间推进 | `lax.scan` + `jax.checkpoint`（每 k 个节点一个检查点）；长序列（48 节点以上）再评估离散伴随 |
| 蒙特卡罗（RayTracing、VoxelRT 方向采样） | 固定随机数（与原生同一采样器和种子规则）下的路径导数；梯度方差用多种子估计并报告 |
| 引擎迭代复刻 | `mode="engine"`：复刻引擎阻尼、上限、括号回退，只用于值对照与误差归因，不用于求导 |

### 10.7 精度与规模

- 核验（V2、V3）用 float64；批量生产与代理训练标签用 float32。
- 按单元分块 `vmap`，块大小按显存自动选；雅可比 `n × bands × params` 必须分块写盘（README 已记录 200 k 叶片 float64 雅可比在 116 GB 上失败）。
- 大场景 Facet / Voxel：C2（可见性图、路径）从引擎导出，JAX 只做 C2 之后的计算；多 GPU 用 `shard_map` 按单元分片（后续）。

### 10.8 与引擎的核验

| 级别 | 内容 | 单源化带来的变化 |
|---|---|---|
| V2 | 模块值对引擎代码 | 单源核可直接编译成 C++ 参考程序（`Kernels<double>`），**不再需要切片 + SHA-256 的转写参考**；引擎一改，参考跟着变，测试立刻暴露差异 |
| V3 | 梯度对中心差分 | Pixel 另对 `Kernels<Dual<8>>` 逐列对比 |
| V4 | 端到端：从引擎切口起跑 JAX，与引擎下一个切口逐单元比 | 依赖切口导出（4.5 节） |
| V5 | 跨引擎同输入 | 同一个单源核被 Facet 与 Voxel 共用时（如 `aero/most.inc`），V5 自动成立 |

注册表 `registry/modules.md` 继续是 JAX 模块状态的唯一来源；新增一列 `kernel`，记录对应的引擎单源核文件（`engine/kernels/aero/most.inc`），`check_registry.py` 校验该文件存在。

### 10.9 与 `streamjax-refactor-plan.md` 的关系

该文档的 F 线（FacetEB：F1 单元内闭式件 → F2 全类别节点平衡 → F3 强迫与吸收 → F4 隐式雅可比 + V4）与 S 线（STREAM：S0–S5）**照常执行**，是本设计 J1、J2 的内容。两处调整：

1. 该文档第 3.6 条"不改引擎 C++"只约束 JAX 工作本身；本次重整要改引擎，切口导出随 E0 完成，F4 的 V4 不再被阻塞。
2. 引擎核单源化之后，F/S 线里"新写转写参考（`ref/energy_ref.cpp` 新增 `LWOPT`、`NET`……）"的工作改为"直接链接 `Kernels<double>`"，工作量下降。单源化之前完成的转写参考保留，单源化后逐个退役。

---

## 11. stream-proxy：神经代理

### 11.1 三种粒度

| 粒度 | 学什么 | 输入 → 输出 | 适用范围 | 用途 | 例 |
|---|---|---|---|---|---|
| **单元级** | 一个切口区间的局部物理 | C3 + 强迫 + 单元参数 + 状态历史 → C4（温度与通量） | **与场景无关**，训练一次可用于任意场景 | 替换 Solve，加速 EB；可嵌入原生或 JAX 流水线 | FacetEB 叶片 / 地面节点平衡代理；PixelEB 四组分节点代理 |
| **场景级** | 固定场景下参数到观测 | 参数向量 → C5 或类别均值 | 只对一个场景 | 反演、OSSE、敏感性分析 | 现有 `stream-proxy` 的 `feb_crop` |
| **跨尺度残差** | 粗模型与三维模型之差 | PixelEB 输出 + 结构描述（LAI、覆盖度、高度、行距、聚集） → (FacetEB/VoxelEB 聚合 − PixelEB) | 训练覆盖的结构类型 | 像元亮温的三维结构修正（STREAM-NET，`stream-scope.md` 第 1 节） | |

推荐优先做单元级，理由：输入维度低（单元 C3 约 5 个量 + 强迫约 8 个 + 参数约 6–10 个），训练数据可以从任何引擎运行的切口导出里取，一次训练多场景复用；输出有物理约束（能量闭合）可以作为训练正则。

### 11.2 包结构

```
streamproxy/
├─ spaces/            # 参数空间定义（由 stream-proxy/hsml/params.py 推广），与 streamjax/params.py 同一份
├─ datagen/
│  ├─ sample.py       # Sobol / LHS 采样
│  ├─ engine.py       # 调 stream-engine（cpu 或 gpu 后端；--dump C3,C4）
│  ├─ jax_labels.py   # 调 stream-jax 产出雅可比标签
│  └─ store.py        # 数据集格式（Parquet / Zarr），带来源哈希
├─ models/
│  ├─ mlp.py          # 线性旁路 + SiLU MLP（沿用原型结构）
│  ├─ cell.py         # 单元级：逐单元网络，天然 vmap
│  └─ ensemble.py     # 集成（缺省 5 成员）
├─ train/
│  ├─ fit.py          # 值 + 导数的 Sobolev 损失
│  └─ physics.py      # 物理正则：能量闭合残差、单调性（可选）
├─ uq/
│  ├─ covariance.py   # 交叉验证残差 → 代理误差协方差（沿用原型）
│  └─ domain.py       # 适用域：输入超盒 + 马氏距离 + 集成离散度阈值
├─ export/onnx.py     # ONNX 导出（服务端 / GUI 推理）
├─ cards/             # 代理卡片
└─ run.py             # 命令行工作进程（9.5 节）
```

### 11.3 参数空间定义（示例）

```yaml
# streamproxy/spaces/faceteb_cell_v1.yaml
id: faceteb-cell-v1
solver: faceteb
granularity: cell
category: leaf
inputs:
  - { name: sw_abs,   unit: W m-2,          range: [0, 1000],  transform: none,  source: C3 }
  - { name: par_abs,  unit: umol m-2 s-1,   range: [0, 2200],  transform: none,  source: C3 }
  - { name: lw_in,    unit: W m-2,          range: [150, 600], transform: none,  source: C3 }
  - { name: ta,       unit: K,              range: [253, 318], transform: none,  source: forcing }
  - { name: ea,       unit: hPa,            range: [0.5, 50],  transform: log,   source: forcing }
  - { name: u,        unit: m s-1,          range: [0.1, 15],  transform: log,   source: forcing }
  - { name: vcmax,    unit: umol m-2 s-1,   range: [10, 150],  transform: log,   source: param }
  - { name: bb_slope, unit: "-",            range: [4, 14],    transform: none,  source: param }
  - { name: leaf_width, unit: m,            range: [0.01, 0.5], transform: log,  source: param }
outputs:
  - { name: t,  unit: K }
  - { name: h,  unit: W m-2 }
  - { name: le, unit: W m-2 }
  - { name: rs, unit: s m-1, transform: log }
constraints:
  - energy_closure: "sw_abs + eps*lw_in - eps*sigma*t^4 - h - le = 0"   # 作为软约束
```

- 已有空间（`stream-proxy` 的 v1、v2）原样保留，只加 `id` 与 `solver` 字段；规则沿用原型："不要改已有空间，否则旧数据与模型对不上"。

### 11.4 训练

- **Sobolev 训练**：损失 = 值的白化残差 + λ × 导数残差，导数标签来自 stream-jax（单元级精确可得；场景级用 JAX 端到端或引擎 G2a）。原型只拟合值，梯度精度是反演里代理路线的短板（`differentiable-inversion-and-surrogate.md` 6.2 节有代理梯度对引擎差分的对比）。
- **物理正则**（单元级）：能量闭合残差进损失，权重小，主要防止外推时明显违反守恒。
- **数据量**：单元级可以从一次 FacetEB 运行得到 `单元数 × 节点数` 个样本（`feb_crop` 一次就有数万），但样本高度相关；用参数空间采样覆盖强迫与参数，再从切口导出里按类别抽样。
- **框架**（决定 5）：单元级用 JAX（Equinox），可嵌进 stream-jax 的可微链；场景级可继续 PyTorch；统一导出 ONNX。

### 11.5 不确定性、适用域与回退

| 机制 | 做法 |
|---|---|
| 误差协方差 | K 折交叉验证残差 → 输出协方差（原型已有），反演时按完整协方差白化 |
| 集成离散度 | 5 成员标准差，作为逐样本不确定性 |
| 适用域 | 输入超盒（训练范围）+ 训练分布的马氏距离 + 离散度阈值；三者之一超限即"越域" |
| 回退 | 越域时返回 `status=out_of_domain`，调用方回退到引擎或 jax；在原生流水线中嵌入时由外循环对越域单元调用单源核 |
| 引擎校正 | 保留原型 `refine_with_engine`：代理给初值，引擎做最后几步 |

### 11.6 代理卡片

```json
{
  "kind": "stream-proxy-card", "schemaVersion": 1,
  "id": "faceteb-cell-v1-leaf-2026-12",
  "solver": "faceteb", "granularity": "cell", "category": "leaf",
  "space": "faceteb-cell-v1",
  "training": {
    "engine": { "version": "3.0.0", "kernelSourcesSha256": "..." },
    "backend": "cpu", "samples": 200000, "datasetSha256": "...",
    "scenes": ["feb_crop", "feb_urban"], "nodes": "0-48"
  },
  "model": { "type": "mlp-ensemble", "members": 5, "hidden": [128, 128, 128], "activation": "silu", "framework": "equinox" },
  "metrics": {
    "test": { "t_rmse_K": null, "le_rmse_Wm2": null },
    "gradient": { "dt_dvcmax_rel_err_p50": null },
    "coverage_95": null
  },
  "domain": { "box": "spaces/faceteb_cell_v1.yaml", "mahalanobis_max": null, "spread_max_K": null },
  "export": { "onnx": "faceteb-cell-v1-leaf.onnx", "opset": 17 }
}
```

（`null` 处在训练与评估后填写；卡片缺任一指标时不允许进入 GUI 的可选列表。）

### 11.7 集成点

| 集成点 | 方式 |
|---|---|
| 原生引擎 | 求解器 Solve 阶段可选 `control.solveProxy: <卡片 id>`；引擎用 ONNX Runtime（CPU）或把小 MLP 写成单源核（GPU，权重作为缓冲）推理；越域单元回到物理核 |
| stream-jax | `solvers/faceteb.run(..., solve="proxy:<id>")`，代理是 JAX 函数，可求导 |
| stream-inv | 场景级代理导出 `ForwardOperator(impl="proxy")` |
| GUI | X3 "快速预览"：服务端 ONNX 推理，几秒出结果，界面标明"代理预测，非引擎结果"，越域时提示并建议跑引擎 |
| 注册表 | 代理以路线 `N` 登记到 `registry/modules.md`，`note` 列写卡片 id |

---

## 12. stream-inv：反演与同化

### 12.1 范围

只依赖算子契约（第 13 章）。包含：求解器（Gauss–Newton、Levenberg–Marquardt、L-BFGS-B、MAP + Laplace 后验）、先验（高斯、截断、对数变换）、观测误差模型、可辨识性分析（Fisher 信息、后验相关）、OSSE（统计覆盖率）、回引擎复核（在 `impl=engine` 上重算最终解）。

### 12.2 梯度来源

| 来源 | 算子 `impl` | `gradient` | 说明 |
|---|---|---|---|
| stream-jax 自动微分 | `jax` | `autodiff` | 精确；反向模式 |
| 引擎 FacetEB G2a | `engine` | `provided` | 4 个参数的收敛点切线敏感度（`control.facetSensitivity`）；不支持的参数用引擎差分补列 |
| 引擎 Pixel `Dual<8>` | `engine` | `provided` | 当前冻结 1/L；S4 之后可选联合版本 |
| 代理自动微分 | `proxy` | `autodiff` | 快；带代理误差协方差 |
| 有限差分 | 任意 | `finite_difference` | 退路；步长按引擎停止误差选（FacetEB 叶片 rs 约 1.3% 台阶的教训） |

### 12.3 迁移

| 来源 | 去向 |
|---|---|
| `models/stream/app/inversion.cpp`（LST / LSCT） | `streaminv.lst`（LST）；组分温度（LSCT）的推荐实现是 Python 任务 `inv.lsct2`（SLSTR2.2，`streamsensors.slstr.slstr_lsct2_*`）与 `inv.lsct3`（SLSTR3.2，`streaminv.lsct3_staged`）；`streaminv.lsct` 仍同步在代码里，但没有任务入口，不是推荐实现（2026-12-06，见 `docs/python-tasks.md` 第 2 节末与 3.5 节）；过渡期保留原生 `task pixel-invert` |
| `models/stream/app/assimilation.cpp`（MAP 高斯-牛顿同化） | `streaminv.assimilate`；过渡期保留 `task pixel-assimilate` |
| `streamjax/inv/*`（`map.py`、`errors.py`、`stream.py`、`operator.py`） | `streaminv` 主体 |
| `tools/stream-proxy/hsml/inversion.py` | `streaminv.map`（torch 依赖改为通过算子契约） |
| `tools/stream-inverse` | `streaminv` 示例与测试 |

原生任务退役的条件：Python 版对同一组 STREAM 示例（`tests/005-modis-beijing-eb`、`006-landsat-beijing-eb`）的产品与原生版在 QA 一致率 ≥ 99.9%、LST 差 ≤ 0.05 K。

---

## 13. 统一算子契约

```python
# streaminv/operator.py（由 streamjax/inv/operator.py 扩展而来）
from dataclasses import dataclass, field
from typing import Callable, Literal

@dataclass(frozen=True)
class Parameter:
    name: str                     # 变量字典名，如 "lai"、"vcmax"
    unit: str
    lower: float | None = None
    upper: float | None = None
    transform: Literal["none", "log", "logit"] = "none"
    per: Literal["scene", "category", "cell", "pixel"] = "scene"   # 参数的空间粒度

@dataclass(frozen=True)
class Quantity:
    name: str                     # "bt_b10"、"brf_b4"、"t_leaf_mean"
    unit: str
    cut: Literal["C4", "C5"]
    description: str = ""

@dataclass(frozen=True)
class Domain:
    box: dict[str, tuple[float, float]]
    check: Callable | None = None   # 返回逐样本 in/out

@dataclass(frozen=True)
class Provenance:
    solver: str
    impl: Literal["engine", "jax", "proxy"]
    backend: str                   # engine: cpu/gpu；jax: cpu/gpu；proxy: onnx/jax/torch
    engine_version: str | None = None
    kernel_sha256: str | None = None
    settings_sha256: str | None = None
    proxy_card: str | None = None
    run_input_sha256: str | None = None

@dataclass(frozen=True)
class ForwardOperator:
    parameters: tuple[Parameter, ...]
    observations: tuple[Quantity, ...]
    forward: Callable                              # x[n_param] -> y[n_obs]（可批量）
    provenance: Provenance
    jvp: Callable | None = None
    vjp: Callable | None = None
    jacobian: Callable | None = None
    gradient: Literal["none", "autodiff", "provided", "finite_difference"] = "none"
    error_covariance: Callable | None = None       # x -> Σ[n_obs, n_obs]；proxy 必填；engine 可给停止误差
    domain: Domain | None = None                   # proxy 必填

    def pack(self, params) -> "Array": ...         # ParamSet -> 变换后的向量
    def unpack(self, x) -> "ParamSet": ...
    def evaluate_jacobian(self, x): ...            # 按 gradient 选择实现
```

**互换规则**：同一个求解器的三种实现导出的算子，`parameters` 与 `observations` 必须逐项相同（名字、单位、粒度）；`stream-inv` 用 `provenance` 判断两次结果是否可比，并在报告里列出。

---

## 14. 验证与测试体系

### 14.1 关系矩阵

| 关系 | 判据 | 工具 | 频率 |
|---|---|---|---|
| 重构后 ↔ 重构前（同后端） | 逐位相同；做不到的写明原因与量级 | `tools/regression`（`prepare.mjs`、`run.mjs`、`compare.py`） | 每次拆分 / 搬家 / 单源化提交 |
| CPU ↔ GPU | 14.2 节 | `stream-engine selftest --parity`，接 `tools/regression` | 每个求解器单源化完成时；之后每周 |
| 单源核（CPU 实例化） | 解析值、极限、kink 用例 | `stream-engine selftest --kernels`、`ss_kernel_tests` | 每次提交 |
| jax ↔ 引擎 | V2–V5 | `diffinv/tests`、`check_registry.py` | 每个 JAX 批次 |
| proxy ↔ 引擎 | 测试集误差、梯度误差、后验覆盖率、越域检出率 | `streamproxy` 评估脚本、OSSE | 每次训练 |
| 产品 ↔ 旧版本 | STREAM 示例的 GeoTIFF 与 summary | `tests/00x-*` | 每个 Pixel 阶段 |

### 14.2 CPU/GPU 一致性判据

| 核类型 | 判据 |
|---|---|
| 确定性、同精度（CPU float 实例化 vs GPU float，`precise` / 关 FMA） | 逐位相同；不同处列出单元与原因 |
| 确定性、不同精度（CPU double vs GPU float） | 相对误差 ≤ 1e-5；温度 ≤ 0.01 K；报告最大误差单元 |
| 确定性迭代求解 | 温度差 ≤ 引擎停止误差（FacetEB 0.01 K 温度容差、叶片 rs 约 1.3% 台阶；PixelEB FP32 ≤ 0.05 K）；收敛标志一致率 ≥ 99.9%；迭代数差 ≤ 1 |
| 蒙特卡罗 | 同采样器、同种子规则；逐像素 |z| > 4 的占比 ≤ 0.1%，全图均值差 ≤ 3 个联合标准误；另加 `samples=1, maxDepth=1` 的确定性子测试 |
| 并行归约 | `deterministic=true` 下逐位相同；`fast` 下相对 ≤ 1e-6 |

### 14.3 对照报告格式

```json
{
  "kind": "stream-parity-report", "solver": "voxeleb", "case": "veb_forest",
  "backends": ["cpu", "gpu"], "deterministic": true,
  "cutpoints": {
    "C3": { "fields": { "sw_abs": { "maxRel": 3.1e-6, "p99Rel": 4e-7, "worstCell": 18342 } } },
    "C4": { "fields": { "t": { "maxAbsK": 2.0e-5 } }, "convergedAgreement": 1.0 }
  },
  "products": { "tir_bt": { "maxAbsK": 3e-5 } },
  "verdict": "pass",
  "timing": { "cpu": { "totalMs": 412000, "threads": 64 }, "gpu": { "totalMs": 9100 } }
}
```

报告按切口逐段比较，第一个不满足判据的切口就是分叉位置。

### 14.4 回归用例分配

现有 `tools/regression/cases.mjs` 约 90 个用例（`frt_*`、`feb_*`、`vrt_*`、`veb_*`、`rt_*`）。CPU/GPU 对照用的子集（建议，按运行时间挑）：

| 求解器 | 对照用例 |
|---|---|
| FacetRT | `frt_crop`、`frt_crop_periodic`、`frt_urban_mwir`、`frt_crop_hapke` |
| FacetEB | `feb_crop`、`feb_urban`、`feb_urban_water`、`feb_urban_wall_layered`、`feb_urban_ship`、`feb_urban_vehicle_ac`、`feb_urban_soil_m1_2d` |
| VoxelRT | `vrt_urban`、`vrt_forest`、`vrt_forest_periodic`、`vrt_urban_mwir`、`vrt_urban_rot30` |
| VoxelEB | `veb_urban`、`veb_forest`、`veb_urban_night`、`veb_urban_ship`、`veb_urban_soil_m1_2d`、一个流体用例（待加） |
| RayTracing | `rt_urban`、`rt_forest`、`rt_crop`、`rt_urban_street`、`rt_forest_periodic` |
| PixelRT / PixelEB | `tests/001-maize`、`003-urban`、`005-modis-beijing-eb`、`006-landsat-beijing-eb`（**`cases.mjs` 目前没有 STREAM 用例，需新增**） |

### 14.5 性能基准

固定一组规模递增的场景（小：回归用例；中：森林 1580 万面元、forest 体元；大：重庆分块的复制件，只复制到 scratch，不动用户数据），每个求解器在 CPU（记录核数）与 GPU（记录型号）上记录各阶段耗时，写入 `docs/performance-baseline.md`，每个迁移阶段结束时更新。

---

## 15. 性能与规模

### 15.1 期望（估计，需在各阶段实测）

| 求解器 | GPU 相对现状 | CPU 相对 GPU | CPU 的主要价值 |
|---|---|---|---|
| FacetRT / FacetEB | 不变（不允许变慢 > 5%） | 慢（可见性与辐射度是带宽型；面元能量平衡本来就有 CPU 版本可对比） | 显存放不下的大场景；无 GPU |
| VoxelRT / VoxelEB | 不变（不允许变慢 > 5%） | 预计慢 10–50 倍（未测） | **越过 6700 万 / 8950 万体元的显存上限** |
| RayTracing | R1 方案不超过 R2 的 1.15 倍 | 预计慢 10–30 倍（Embree，未测） | 无 GPU；参考解 |
| PixelRT | 新增；预计比 CPU 快一个数量级以上（像元独立） | 现状 | — |
| PixelEB | 新增；FP64 在消费级卡上收益有限，FP32 收益大 | 现状 | — |

GPU 侧"不允许变慢 > 5%"是单源化的硬约束：薄壳 + 单源核若在某个核上变慢超过 5%，先查寄存器压力与内联，必要时为该核保留 GPU 专用实现（仍调用单源的内层函数）。

### 15.2 规模上限（目标）

| 求解器 | GPU 上限（现状） | CPU 上限（目标，按 256 GB 主机估） |
|---|---|---|
| FacetRT / FacetEB | 2000 万三角面（可配置） | 约 1 亿三角面（待测） |
| VoxelRT | 约 8950 万体元 | 约 3 亿体元（待测） |
| VoxelEB | 约 6700 万体元；地面约 2000 万体元崩溃（待紧凑顶点格式） | 约 3 亿体元（待测，需紧凑格式） |
| RayTracing | 显存 | 主机内存 |
| PixelRT / PixelEB | — | 主机内存（现状） |

---

## 16. 迁移路线

四条线：**E** 原生引擎、**W** 服务端与 GUI、**J** stream-jax、**X** stream-proxy。E 线的每一步都保持旧入口可用、回归通过。

### 16.1 依赖图

```
E0 ──┬─> E1 ──> E2
     │    └───> E3 ──> E4 ──> E5 ──> E6
     ├─> W0 ──> W1 ──> W2
     ├─> J0 ──> J1 ──> J2 ──> J3 ──> J4
     │                        ▲
     │               (E4 同步)┘
     └─> X0 ──> X1 ──> X2 ──> X3
               (J1 给 Pixel 雅可比标签；E0 给切口导出)
```

### 16.2 E 线：原生引擎

| 阶段 | 任务 | 验收 | 量级 |
|---|---|---|---|
| **E0 契约与骨架** | 1. 新建 `engine/` 目录与 CMake 骨架；`stream-engine` 可执行文件先做**转发层**，内部调用现有 三维模式 与 STREAM 代码（同进程链接或子进程）。2. 统一进度协议、退出码（8.3 节，含 FacetEB 影子审计改 6）、`run-manifest.json`。3. 切口导出 `control.dumpCutpoints`：先在 FacetEB（C2、C3、C4）与 PixelEB（C3、C4）实现，Voxel 在 E4 补。4. `stream-engine preflight`（把 `runPreflight` 公式搬进引擎）。5. 兼容入口 `histream …`、`stream run …` | 7 个求解器名都能从命令行跑；全部回归用例逐位不变；旧命令仍可用 | 中 |
| **E1 Pixel 拆分 + 单源层** | 1. `ss_lang.h`、`ss_instantiate.h`、子集 CI 检查。2. 拆 `runImage` 为 `solvers/pixel/rt.cpp`、`eb.cpp` 与 `stages/*`，反演与同化移入 `tasks/`。3. Pixel 物理（`canopy`、`radiosity`、`shortwave`、`energy`、`heat_conduction`、`soil_emissivity`、`hapke`、`brightness`、`thermal_view` 的权重部分）改写为 `.inc`，由 `Kernels<double>`、`Kernels<Dual<8>>` 实例化。4. `tests/jacobian_check.cpp` 改用新实例化 | STREAM 示例 `tests/001`–`007` 的产品**逐位相同**；`Dual` 雅可比逐位相同；同化 / 反演产品逐位相同 | 中 |
| **E2 Pixel GPU** | 1. `CpuExecutor`、`VkExecutor` 的最小实现（dispatch、buffer、reduce）。2. PixelRT GPU（成像）。3. PixelEB GPU（FP64），两遍括号回退。4. FP32 精度试验，决定缺省精度 | 14.2 节判据；PixelEB FP32 ≤ 0.05 K 或保留 FP64 的结论写进文档；性能基准 | 中–大 |
| **E3 Facet 统一** | 1. 拆 `runFacetRTCore`、`runFacetEBCore` 为阶段函数（逐位）。2. 合并 `energyphysics.h` 与 `energy_math.glsl` 为单源核（7.2 节四步）。3. `EmbreeTracer` 与 CPU Embree 可见性（作为新算法，缺省值变更单独决定）。4. 集总热质量不再强制整个能量平衡走 CPU。5. `facetInputView`（JSON → XML）改为直接读结构体 | FacetEB/FacetRT 回归逐位（步骤 1、2、5）；CPU/GPU 对照（步骤 3、4） | 大 |
| **E4 Voxel CPU** | 1. VoxelRT 三个核单源化（GPU 逐位）。2. VoxelRT CPU。3. VoxelEB 按 V-a 到 V-h 分批单源化（每批 GPU 逐位），最后 LBM。4. VoxelEB CPU。5. VoxelRT/VoxelEB 成像核合并。6. 表面体元紧凑共享顶点格式。7. Voxel 切口导出。8. 迭代上限参数化、删 `updateL` | 每批 GPU 逐位；CPU/GPU 对照；CPU 上跑通一个超过 GPU 上限的场景（例如 1 亿体元）并记录内存与耗时 | 特大 |
| **E5 RayTracing CPU** | 1. 抽单源 BSDF、采样、光谱函数。2. R1 ray query 计算着色器原型，与 R2 比性能，按 7.5 节判据选择。3. 单源路径循环 + Embree CPU。4. 运行链 `faceteb → raytracing` | 统计判据；GPU 性能不退化 > 5%（R2）或 ≤ 1.15 倍（R1） | 大 |
| **E6 收尾** | 1. lavapipe 降级为 `vk-cpu`。2. 删除三个 Vulkan 模块的遗留类与 `FIELD_*_H` 宏。3. 着色器目录小写。4. 合并为一个可执行文件（若决定 2 同意），兼容入口保留一个版本后删除。5. 更新 `code-modules.md`、`runtime-principles.md`、用户手册、理论手册中涉及后端的段落 | 文档与代码一致；打包与安装测试 | 中 |

### 16.3 W 线：服务端与 GUI

| 阶段 | 任务 | 依赖 |
|---|---|---|
| W0 | `server/engine-runner.mjs` 统一驱动；`/api/run` 接受 `{solver, backend}`；STREAM 运行改走统一入口；预检调用 `stream-engine preflight`；退出码映射 | E0 |
| W1 | 工程字段 `execution.*`、旧工程映射；GUI 求解器菜单与改名；运行面板计算设备选择与预检显示；运行清单展示 | W0 |
| W2 | 运行链 UI；`impl=jax|proxy` 入口（X3 之后）；CPU 任务的线程调度 | E5、X3 |

### 16.4 J 线：stream-jax

| 阶段 | 任务 | 依赖 |
|---|---|---|
| J0 | 包位置与名称（决定 3）；`cutpoints.py`、`solvers/base.py`、`params.py`；扩展算子契约；读 `stream-run-input` 与引擎切口导出的 IO | E0 |
| J1 | `pixelrt`、`pixeleb` 装配（`st` 已 done 50/71，最接近端到端）；`streamjax-refactor-plan.md` 的 S1–S5，其中 S4 联合隐式微分 `(T, 1/L, w*)` 是核心价值点 | J0 |
| J2 | `facetrt`、`faceteb` 装配；F1–F4；FacetEB V4（从引擎 C3 起跑，比 C4） | J0、E0 的切口导出 |
| J3 | `ve` 线（VoxelEB，最大缺口），与 E4 同步：每单源化一批 Voxel 核，就把它作为对应 JAX 模块的 V2 参考 | E4 |
| J4 | `voxelrt`、`raytracing` 的固定拓扑可微；蒙特卡罗梯度方差报告 | E5 |

### 16.5 X 线：stream-proxy

| 阶段 | 任务 | 依赖 |
|---|---|---|
| X0 | `stream-proxy` 推广为 `streamproxy`：参数空间按求解器通用化、数据生成支持 CPU 后端与切口导出、数据集格式带来源哈希、代理卡片 | E0（切口导出）；可先用现有 FacetEB 输出开工 |
| X1 | 单元级 EB 代理：先 PixelEB 四组分（J1 提供雅可比标签），再 FacetEB 叶片与地面；Sobolev 训练；越域检测；嵌入 stream-jax | J1、J2 |
| X2 | 跨尺度残差代理（PixelEB → FacetEB / VoxelEB 聚合），即 STREAM-NET；需要成对的三维样本与像元样本 | E2、E4 |
| X3 | GUI 快速预览：服务端 ONNX 推理，越域回退 | X1、W1 |

### 16.6 建议的里程碑顺序

1. **M1（E0 + W0 + J0 + X0）**：统一入口与契约，GUI 上看到 7 个求解器，旧功能不变。
2. **M2（E1 + E2 + J1）**：Pixel 完整：CPU/GPU 双后端、可微、联合隐式微分。单源方案在这里被验证。
3. **M3（E3 + J2 + X1）**：Facet 统一：一份 EB 物理、CPU/GPU 同算法、FacetEB V4、单元级代理。
4. **M4（E4 + J3）**：Voxel CPU 与越过显存上限、`ve` 线。
5. **M5（E5 + J4 + X2 + X3 + W2）**：RayTracing CPU、运行链、STREAM-NET、快速预览。
6. **M6（E6）**：收尾。

若更急着越过显存上限，把 M4 提到 M2 之后（决定 6）。

---

## 17. 风险与对策

| 风险 | 影响 | 对策 |
|---|---|---|
| 单源子集限制写法，大着色器（`voxelrad_diffuse_single.comp` 1290 行、`offline.rgen` 947 行、`voxelrad_image.comp` 922 行）改写量大 | 工期 | 只单源化逐单元函数与单元内循环；共享内存、子组操作留在薄壳；一次一个核，逐位对照 |
| 单源化后 GPU 变慢（内联、寄存器压力） | 性能退化 | 每个核单源化后跑 GPU 性能基准，> 5% 退化则调查；必要时为该核保留 GPU 专用外层 |
| GPU 与 CPU 浮点差异（FMA、超越函数实现、`dexp` 泰勒级数） | 逐位对照做不到 | 判据分级（14.2 节）；对照构建用 `precise` 与 `-ffp-contract=off`；FP64 超越函数提供同实现的 CPU 版本 |
| 消费级 GPU FP64 吞吐低，PixelEB 用 FP64 慢 | 收益小 | E2 先测；FP32 + 补偿求和；混合精度 |
| Embree 增加依赖与包体 | 包大小 | 只在 CPU 后端链接；Apache-2.0 许可；可作为可选组件 |
| 原子归约顺序不定 | 对照末位抖动 | `control.deterministic` |
| 拆 9387 行 `facetrtcore.cpp`、3500 行 `runFacetEBCore`、1500 行 `runImage` 引入回归 | 结果变化 | 每次只搬一个区段，搬完跑逐位回归；先拆后改，不在同一提交里既搬家又改逻辑 |
| FacetRT CPU 缺省改用 Embree 可见性会改变 CPU 结果 | 用户结果变化 | 作为单独的缺省值变更，先发布为可选，验证后再决定（决定 7） |
| 随机序列改为计数式会改变 VoxelRT/RayTracing 结果 | 与旧基线不可逐位比 | `legacy` 开关保留旧序列（与 2026-11-26 Sobol 切换同样做法） |
| 合并两个引擎影响 STREAM 用户的脚本 | 兼容性 | 兼容入口 `stream run …` 保留，退出码按旧表映射 |
| 三条线同时推进互相等待 | 进度 | J、X 只依赖 E0 的契约与切口导出；E0 先做且量小 |
| CPU Voxel 运行时间很长（大场景可能数小时） | 用户体验 | 预检给出预计耗时；节点握手支持中途查看；进度行细化 |
| `ve` 线 JAX 与 E4 同时改同一批物理 | 冲突 | J3 跟在 E4 每一批之后，JAX 以单源核为 V2 参考，不反向要求引擎改动 |
| out-of-core（超出主机内存） | 超大场景仍不可行 | 不在本设计范围；后续研究：体元分块 + 边界辐射交换的区域分解 |
| CPU 执行器用 OpenMP 还是 TBB | 嵌套并行、任务调度 | 先 OpenMP（现有代码都用 OpenMP，Eigen 并行已按文件隔离）；遇到嵌套并行需求时再评估 TBB |

---

## 18. 需要确认的决定

| 编号 | 决定 | 选项 | 建议 |
|---|---|---|---|
| 1 | 单源方案 | A：GLSL/C++ 公共子集 + 模板包装（`lidf_common.h` 已有先例，工具链零新增）；B：Slang（泛型，编译到 SPIR-V / CUDA / CPU，自带自动微分，但要引入新编译器，与现有 GLSL 的兼容要先试点） | **A 为主线**；另选一个小核（Planck 或 hom3）做 Slang 试点，再决定是否扩大 |
| 2 | 可执行文件 | A：合并为一个 `stream-engine.exe`，Vulkan 后端为 `stream_vk.dll`；B：保留 `stream-engine.exe` 与 `stream-engine.exe`，只共享 `core` 与 `kernels` 静态库 | **A**；兼容入口保留一个版本 |
| 3 | stream-jax 位置 | A：迁入仓库 `python/stream-jax/`（包名仍为 `streamjax`），`diffinv` 兼容层保留一个版本后删除；B：继续放在仓库外 `C:\work\streamsim\diffinv` | **A**（单源核做 V2 参考时，两边在一个仓库里最方便） |
| 4 | 切口导出 | 同意在引擎里加 `control.dumpCutpoints`（会改 C++，之前 JAX 工作的规则是"不改引擎 C++"） | **同意**；随 E0 完成 |
| 5 | 代理框架 | A：单元级用 JAX（Equinox），场景级可继续 PyTorch，统一导出 ONNX；B：维持 PyTorch，单元级代理不进可微链 | **A** |
| 6 | 先后顺序 | A：M1 → M2（Pixel）→ M3（Facet）→ M4（Voxel）→ M5；B：M4 提到 M2 之后，先越过显存上限 | **A**（Pixel 先验证单源方案）；如果大场景需求更急就选 B |
| 7 | FacetRT/FacetEB 的 CPU 缺省可见性 | A：CPU 缺省改为 Embree（与 GPU ray query 同算法）；B：CPU 缺省保留栅格 | **A**，但作为单独发布的缺省值变更，先可选一个版本 |
| 8 | PixelEB GPU 缺省精度 | E2 实测后定：FP32（满足 0.05 K 时）/ FP64 / 混合 | E2 结束时决定 |
| 9 | RayTracing GPU 结构 | R1 ray query 计算着色器 / R2 保留 RT 管线 | E5 按性能判据决定 |

---

## 附录 A 名称映射

| 旧 | 新 |
|---|---|
| `eFacetRT` | `facetrt` / FacetRT |
| `eFacetEB` | `faceteb` / FacetEB |
| `eVoxelRT` | `voxelrt` / VoxelRT |
| `eVoxelEB` | `voxeleb` / VoxelEB |
| `eRaytracing` | `raytracing` / RayTracing |
| STREAM `temperature.mode = rt` | `pixelrt` / PixelRT |
| STREAM `temperature.mode = eb` | `pixeleb` / PixelEB |
| STREAM 配置含 `inversion` | `task pixel-invert`（过渡）→ `stream-inv` |
| STREAM 配置含 `assimilation` | `task pixel-assimilate`（过渡）→ `stream-inv` |
| `stream-engine.exe` / `stream-engine.exe` | `stream-engine.exe`（决定 2） |
| `control.computeBackend` | `execution.backend` |
| `stream-engine-project`（运行时） | `stream-run-input`（运行时） |
| `stream-image-config v2` | `stream-run-input`（`solver: pixelrt|pixeleb`） |
| `diffinv` / `streamjax` | `streamjax`（`python/stream-jax/`） |
| `tools/stream-proxy` | `streamproxy`（`python/stream-proxy/`） |
| `streamjax/inv`、`tools/stream-inverse` | `streaminv`（`python/stream-inv/`） |

## 附录 B 源文件迁移映射

| 现有 | 目标 |
|---|---|
| `models/engine/main.cpp` | `engine/app/main.cpp`（兼容入口逻辑保留） |
| `models/stream/app/main.cpp` | `engine/app/stream_compat.cpp`（`era5-register` 等子命令） |
| `历史三维源码/engine.*`、`appsetting.*` | `engine/app/`、`engine/exec/vk/`（设备枚举） |
| `models/engine/shared/geometry/scene.cpp`、`geometry.*`、`objloader.*`、`voxeldesigner.*`、`hexvoxel.*` | `engine/core/scene/` |
| `历史三维源码/fileio*.cpp`、`projectjson.*`、`xmlexamples.*` | `engine/core/project/`（XML 示例只保留给 `--builtin-example`） |
| `历史三维源码/compo.*`、`reflectance_texture.*` | `engine/core/materials/` |
| `历史三维源码/accelstruct.*` | `engine/trace/vk/` |
| `models/engine/shared/histream/structs_cg.h`、`shader/settings.h`、`bindingLayout.h`、`parameters.h` | `engine/kernels/layout/`（std430 布局 + `static_assert`） |
| `models/engine/shared/physics/shortwave_split.h`、`soil_tir_emissivity.h`、`urban_aerodynamics.h`、`terrain_environment.h`、`radiation_spectrum.h`、`atmosphere_lut.h` | `engine/kernels/forcing/`、`optics/`、`aero/`、`obs/`（单源化） |
| `models/engine/shared/physics/facetrtcore.cpp` | `engine/solvers/facet/{rt,eb}.cpp` + `stages/*` + `engine/kernels/*` |
| `models/engine/shared/physics/energyphysics.h`、`leafbiochemistry.h`、`lumpedthermal.h` + `shader/faceteb/energy_math.glsl` | `engine/kernels/{solve,aero,leaf,storage}/*.inc`（合并） |
| `models/engine/shared/physics/facetrt_vulkan.*` | `engine/exec/vk/` + `engine/trace/vk/` + `engine/solvers/facet/` |
| `models/engine/voxelrt/*`、`voxeleb/*`、`raytracing/*` | `engine/solvers/{voxel,ray}/`；Buffer/Descriptor/Pipeline/Command 由执行器取代 |
| `models/engine/shared/shader/facetrt/*`、`faceteb/*` | `engine/shaders/facet/`（薄壳）+ `engine/kernels/` |
| `models/engine/shared/shader/voxelrt/*`、`voxeleb/*` | `engine/shaders/voxel/` + `engine/kernels/` |
| `models/engine/shared/shader/RayTracing/*` | `engine/shaders/raytracing/` + `engine/kernels/obs/path_trace.inc` |
| `models/engine/shared/shader/lidf_common.h` | `engine/kernels/geometry/lidf.inc` |
| `models/engine/shared/shader/PNanoVDB.h` | `engine/trace/nanovdb/PNanoVDB.h` |
| `models/engine/shared/shader/sampler_qmc.glsl`、`random.glsl`、`sampling.glsl` | `engine/kernels/sample/` |
| `models/engine/shared/shader/*brdf*.glsl`、`bsdf.glsl`、`background_hapke.glsl` | `engine/kernels/bsdf/` |
| `models/stream/physics/*` | `engine/kernels/{optics,hom3,geometry,radiation,aero,leaf,storage,solve,obs}/` + `engine/core/util/spa` |
| `models/stream/forcing/*` | `engine/core/forcing/` |
| `models/stream/scene/*` | `engine/core/scene/raster`、`engine/core/materials/classes` |
| `models/stream/app/image.cpp` | `engine/solvers/pixel/{rt,eb}.cpp` + `stages/*` |
| `models/stream/app/thermal_view.*` | `engine/kernels/obs/thermal_pixel.inc` + `engine/solvers/pixel/stages/observe.cpp` |
| `models/stream/app/inversion.*`、`assimilation.*` | `engine/solvers/pixel/tasks/`（过渡）→ `python/stream-inv/` |
| `models/stream/tests/jacobian_check.cpp` | `engine/tests/pixel_jacobian.cpp` |
| `历史三维源码/xmlexamples.*`、`shader/cases/*` | 评估后删除或移入 `engine/legacy/`（`shader/cases` 是旧案例着色器，CMake 未编译，待核实） |

## 附录 C 环境变量与控制字段映射

所有旧变量保留为别名，优先级：命令行 > `STREAM_ENGINE_*` > `HISTREAM_*` > 工程 `control.*` > 缺省。

| 旧 | 新 | 说明 |
|---|---|---|
| `control.computeBackend` | `execution.backend`；`--backend` | |
| `STREAM_ENGINE_FACET_BACKEND` | `STREAM_ENGINE_BACKEND` | |
| `STREAM_ENGINE_FACET_ENERGY_BACKEND` | `STREAM_ENGINE_STAGE_BACKEND=solve:cpu` | 按阶段指定后端（调试用） |
| `STREAM_ENGINE_FACET_SPECTRAL_BACKEND` | `STREAM_ENGINE_STAGE_BACKEND=optics:cpu` | |
| `STREAM_ENGINE_FACET_VISIBILITY` / `control.facetVisibility` | 不变（`auto|raster|rayquery|embree`） | 新增 `embree` 值（CPU） |
| `STREAM_ENGINE_FACET_VALIDATE_ENERGY` | `STREAM_ENGINE_SHADOW_AUDIT=solve:1|2` | 推广到全部求解器的确定性阶段 |
| `STREAM_ENGINE_FACET_STEP_SYNC` | `STREAM_ENGINE_NODE_SYNC` | 推广到全部 EB |
| `STREAM_ENGINE_RT_SAMPLER`、`STREAM_ENGINE_RT_SEED`、`STREAM_ENGINE_RT_ADAPTIVE*` | 不变 | |
| `STREAM_ENGINE_VOXEL_SKIP` / `control.voxelEmptySkip` | 不变 | |
| `STREAM_ENGINE_VOXEL_DIRROT*` / `control.voxelDirectionRotation*` | 不变 | |
| `STREAM_ENGINE_VOXEL_PASS_TIMING`、`STREAM_ENGINE_GPU_DIAGNOSTICS` | `STREAM_ENGINE_STAGE_TIMING` | 由 `STAGE` 行统一输出 |
| — | `control.deterministic` | 新：确定性归约 |
| — | `control.dumpCutpoints`、`dumpNodes`、`dumpPrecision` | 新：切口导出 |
| — | `control.solveProxy` | 新：Solve 阶段代理 |
| — | `STREAM_ENGINE_THREADS`、`--threads` | 新：CPU 线程数；STREAM 的 `threads` 字段映射到这里 |
| STREAM `temperature.mode` | `execution.solver` | |
| `STREAM_STUDIO_MAX_FACET_TRIANGLES` / `control.maxFacetTriangles` | 不变，按后端分别给缺省（GPU 2000 万；CPU 按内存估算） | |

## 附录 D 单源核示例

以 Planck 辐亮度与逆 Planck 为例（当前 `models/stream/physics/brightness.h` 与 三维模式 `planckRadiance` 各有一份）：

```c
// engine/kernels/obs/planck.inc  —— GLSL 4.60 / C++17 公共子集
// 约定：wavelength_nm 为 nm；输出 W m-2 sr-1 um-1；温度 K。
// 常数取自参数（与 STREAM 的 kPlanckC2 = 14388.291040407 一致，见 brightness.h:25-29）。

struct PlanckConstants {
    real c1;   // W um^4 m-2 sr-1
    real c2;   // um K
};

SS_FN real planck(real wavelength_nm, real t, PlanckConstants k) {
    real um = wavelength_nm * real(1.0e-3);
    real x  = k.c2 / (um * t);
    return k.c1 / (ss_pow(um, real(5.0)) * (ss_exp(x) - real(1.0)));
}

SS_FN real inverse_planck(real wavelength_nm, real radiance, PlanckConstants k) {
    real um = wavelength_nm * real(1.0e-3);
    return ss_select(radiance > real(0.0),
                     k.c2 / (um * ss_log(real(1.0) + k.c1 / (ss_pow(um, real(5.0)) * radiance))),
                     real(0.0));
}
```

C++ 实例化与测试：

```cpp
#include "ss_instantiate.h"   // 内含 #include "obs/planck.inc"
static_assert(sizeof(KernelsF::PlanckConstants) == 8);

TEST(planck, roundtrip) {
    KernelsD::PlanckConstants k{1.191042972e8, 14388.291040407};
    for (double t : {200.0, 300.0, 350.0})
        for (double wl : {3800.0, 10900.0, 12000.0})
            EXPECT_NEAR(KernelsD::inverse_planck(wl, KernelsD::planck(wl, t, k), k), t, 1e-9);
}
TEST(planck, dual_derivative) {
    using Ad = Dual<8>;
    KernelsAd::PlanckConstants k{1.191042972e8, 14388.291040407};
    Ad t = Ad::seed(300.0, 0);
    Ad b = KernelsAd::planck(Ad(10900.0), t, k);
    // dB/dT 与解析式 planckDerivative 比较
}
```

GLSL 薄壳（PixelRT 成像核里）：

```glsl
#define SS_REAL_DOUBLE 0
#include "ss_lang.h"
#include "obs/planck.inc"
...
float bt = inverse_planck(band_nm[b], radiance, pc.planck);
```

同一份 `planck.inc` 由此被 CPU（float / double / Dual）、GPU 与 stream-jax 的 V2 参考共同使用；JAX 的 `obs.planck@st` 只需对 `KernelsD::planck` 做 V2，不再需要对 `brightness.h` 与 三维模式 各做一次。
