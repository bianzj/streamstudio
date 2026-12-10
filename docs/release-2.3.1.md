# Stream Studio 2.3.1 发布说明

状态：2026-12-10 发布。修订版（2.3.0 → 2.3.1）：修复内置森林示例用 FacetRT 卡死，安装包不再打包 Python。物理公式、方法选项与缺省值与 2.3.0 相同。用户交付目录 D:/releases/streamstudio/2.3.1；安装包 `Stream-Studio-Setup-2.3.1-x64-slim.exe`（188,889,099 字节，SHA256 `28c7eeb6…`，未签名）已做桌面冒烟与包内服务端运行检查，**干净机器上的安装与升级未实测**（见“验证范围”）。

## 概要

- **森林示例用 FacetRT 不再卡死**：缺采样补算原来被静默编译成单线程（约 5.8 小时），现在多线程运行，并按 GPU 边表容量限定补算范围；森林 FacetRT 1 节点 6 波段约 80 s 完成。2.3.0 已知限制中的这一条已解决。
- **FacetRT 可见性提示更准**：服务端改用补采样之后仍没有样本的占比（`unresolvedVisibilitySamples`），森林示例不再误报“这些面被当作开阔天空”。
- **安装包不打包 Python**：不带解释器，也不带 StreamStudio 的 Python 包（`stream-packages`）。需要 Python 任务时由用户自行安装（见“已知限制”）。

## 行为变化

- 普通场景的 FacetRT / FacetEB 结果与 2.3.0 逐位相同（crop_gpp_npp FacetRT、urban_block FacetEB 已核对）；只是补算从单线程变为多线程，作物 FacetRT 整次 2.4 s → 0.7 s。
- 超大场景（缺采样侧多到边表放不进 GPU 单次分配时）补算每侧射线数会从 72 降到 48 或 24（每个原点 24 条仍是完整的余弦加权半球样本，结果无偏，逐面元噪声增大），并打印 warning；仍放不下时按侧号顺序补到容量为止，其余侧保持无样本并 warning。`facetrt.json` / `faceteb_run.json` 的 `quality` 新增 `resampleRaysPerSide`、`resampleSkippedSides`、`unresolvedVisibilitySamples`。

## 变更内容

### 森林示例用 FacetRT 卡死（2026-12-09）

- **问题**：内置森林示例（`tests/002-rainforest/forest`，约 1640 万面元）切到 FacetRT 后，在 `graph build gpu ... 10267850 directed edges` 之后长时间无输出，只占 1 个 CPU 核，15 分钟时被服务端终止，没有产品（2.3.0 发布说明“已知限制”）。2.2.0 引擎对同一输入同样卡住，不是 2.3.0 的改动引入的。
- **原因**：
  1. 缺采样补算 `completeMissingVisibility`（`models/engine/shared/physics/facetrt_vulkan.cpp`，随 2.2.0 发布）用 `histream::cpu::parallelRanges` 多线程追踪 CPU 射线，但该文件不在 `cmake/histream/CMakeLists.txt` 的 `/openmp` 文件列表里，`#pragma omp parallel` 被静默忽略，整段单线程执行。森林在 1024² 下 82% 的接收侧（2591 万侧）没有栅格样本，每侧 72 条射线，单线程约需 5.8 小时。
  2. 并行后又暴露第二个问题：每侧 72 条射线全量补算后边表 8.28 亿条有向边（6.6 GB），超过 GPU 单次分配上限（4 GB），GPU 后端整体失败，回退 CPU 光栅后端，只得到宽波段结果。
- **修改**：
  - `facetrt_vulkan.cpp` 加入 `/openmp` 文件列表；`cpu_executor.h` 的 `parallelRanges` 在调用方未按 OpenMP 编译时编译报错（`static_assert`），防止再次静默退化为单线程。
  - 补算加进度输出：开始（缺采样侧数、占比、线程数、边表容量）、BVH 建好、每 10 s 一行进度与预计剩余时间、结束（射线数、补充边数、耗时）。
  - 补算按边表容量限定范围：GPU 路径的容量取 `maxStorageBufferRange`、`maxMemoryAllocationSize` 与最大显存堆 1/4 的最小值。最坏情况也放得下时照旧每侧 72 条射线；否则先抽约 1.6 万个缺采样侧试算，取放得下的最多射线数（72/48/24）并 warning；试算偏小时按侧号顺序补到容量为止，其余侧保持无样本并 warning。
  - 服务端提示：`zeroVisibilitySamples` 是补采样前的占比（森林为 82%），会误报。引擎在 `quality` 里另写 `unresolvedVisibilitySamples`（补采样之后仍没有样本的占比，森林为 0），服务端有它就用它、旧引擎退回 `zeroVisibilitySamples`；提示文字改为“（含补采样之后）”。
- **核验**（开发版）：森林 FacetRT（1 节点、6 波段）引擎直接运行 71 s 完成（补算 2591 万侧 × 24 条射线 53 s，补充 3.10 亿条边，GPU 谱段求解），经服务端完整流程 81 s、`completed`、4 个产品；crop_gpp_npp FacetRT、urban_block FacetEB 与修复前引擎相比产品逐位相同；`stream_facet_missing_visibility_test`（新增容量受限情形）、`histream_cpu_executor_test`、`histream_cpu_voxel_fluid_test`、`histream_cpu_ray_bvh_test`、`histream_facet_backend_test`、`stream_voxel_placement_check` 通过。

### 安装包不打包 Python（2026-12-09，打包）

- 不带解释器，也不带 StreamStudio 的 Python 包（`stream-packages`）。`electron-builder.yml` 不再引用 `.packaging/python`；`npm run stage:package` 只删除旧的 `.packaging/python`（`--python-only` 仍可单独整理，供开发者自用）。

## 已知限制

- **安装包不打包 Python**：需要 Python 任务时，安装 Python 3.11/3.12 与所需库，用 pip 安装仓库 `python/stream-*` 下的 StreamStudio 包，并把环境变量 `STREAM_PYTHON` 指向该 `python.exe`。没有 Python 时，有引擎实现的任务改由引擎执行，其余任务提示缺 Python。
- 2.3.0 发布说明“已知限制”中除森林 FacetRT 卡死以外的各条仍在（引擎间已知差异、VoxelEB brutsaert 节点 35 未完全收敛、StreamJAX 未同步部分、ERA5 `stl4` 未实测、手册 PDF 未重写、几处小提示问题等）。

## 验证范围

已做（2026-12-10，安装包 `Stream-Studio-Setup-2.3.1-x64-slim.exe`，用 electron-builder 解包目录 `release/win-unpacked`，未静默安装）：

- 构建：GUI 与引擎在提交 6106a24 上重建，构建清单 `dirty=false`，48 个着色器 0 过期；包内引擎与构建产物 SHA256 相同（`abd8a42a…`）；包内没有 `python` 目录。
- 桌面程序 `--smoke-test` 退出码 0。
- 包内服务端（node 模式，设 `STREAM_STUDIO_RESOURCE_ROOT=<安装目录>\resources`）`/api/defaults` 返回 2.3.1，列出 6 个内置示例。按界面接口顺序运行：
  - **内置森林示例 FacetRT**（2.3.0 两次在 15 分钟上限超时）：completed，4 个产品，88.8 s；补采样按边表容量用每侧 24 条射线并打印 warning（设计行为）。
  - 内置 crop_gpp_npp VoxelEB / FacetEB / FacetRT、urban_block VoxelRT：均 completed。
  - 2.2.0 外部三维案例 Grassland-Pine（VoxelEB）、Beijing-Urban（VoxelRT）：completed。
  - 影像 MODIS-LSCT、Landsat-LSCT（2.2.0 外部案例）与内置 005 MODIS ERA5 EB 整景（17240/17241 像元收敛）：completed。

没做：

- 2.3.1 安装包的真实（静默）安装、覆盖 2.3.0 升级与卸载；干净环境（无显卡驱动、无 VC++ 运行库）安装。
- 全量回归（`tools/regression` 全部算例）、SCOPE 对比与科学精度验证。
- 没有 Python 时 Python 任务的提示与引擎替代路径未单独检查。
