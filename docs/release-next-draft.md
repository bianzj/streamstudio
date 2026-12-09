# 下一版本更新说明（草稿，测试中）

状态：开发版测试阶段，**未发布**。2.3.0（2026-12-09）之前的全部变更已写入 [Stream Studio 2.3.0 发布说明](release-2.3.0.md)。本文件记录 2.3.0 之后、尚未发布的变更；版本号保持 2.3.0，发布时再定新版本号并改写为正式发布说明。

## 变更内容

### 森林示例用 FacetRT 卡死（2026-12-09）

- **问题**：内置森林示例（`tests/002-rainforest/forest`，约 1640 万面元）切到 FacetRT 后，在 `graph build gpu ... 10267850 directed edges` 之后长时间无输出，只占 1 个 CPU 核，15 分钟时被服务端终止，没有产品（2.3.0 发布说明“已知限制”一节）。2.2.0 引擎对同一输入同样卡住，不是 2.3.0 的改动引入的。
- **原因**：
  1. 缺采样补算 `completeMissingVisibility`（`models/engine/shared/physics/facetrt_vulkan.cpp`，12-01/12-02 批次加入，随 2.2.0 发布）用 `histream::cpu::parallelRanges` 多线程追踪 CPU 射线，但 `facetrt_vulkan.cpp` 不在 `cmake/histream/CMakeLists.txt` 的 `/openmp` 文件列表里，`#pragma omp parallel` 被编译器静默忽略，整段单线程执行。森林在 1024² 下 82% 的接收侧（2591 万侧）没有栅格样本，每侧 72 条射线，单线程约 1250 侧/秒，需约 5.8 小时。
  2. 并行后（128 线程约 15 分钟 → 150 s）又暴露第二个问题：每侧 72 条射线全量补算后边表 8.28 亿条有向边（6.6 GB），超过 GPU 单次分配上限（`maxMemoryAllocationSize` 4 GB），GPU 后端整体失败，回退 CPU 光栅后端，只得到宽波段结果、没有谱段求解。
- **修改**：
  - `facetrt_vulkan.cpp` 加入 `/openmp` 文件列表；`cpu_executor.h` 的 `parallelRanges` 在调用方未按 OpenMP 编译时编译报错（`static_assert`，只在实例化时检查），防止再次静默退化为单线程。
  - 补算加进度输出：开始（缺采样侧数、占比、线程数、边表容量）、BVH 建好、追踪中每 10 s 一行（已完成/总数、百分比、预计剩余秒数）、结束（射线数、补充边数、耗时）。
  - 补算按边表容量限定范围：GPU 路径的容量取 `maxStorageBufferRange`、`maxMemoryAllocationSize` 与最大显存堆 1/4 的最小值（本机 5.37 亿条边）。最坏情况也放得下时照旧每侧 72 条射线；否则先等距抽约 1.6 万个缺采样侧试算，取放得下的最多射线数（72/48/24；每个原点 24 条本身是完整的余弦加权半球样本，结果无偏、逐面元噪声增大），并打印 warning；试算偏小时按侧号顺序补到容量为止，其余侧保持无样本并打印 warning。`facetrt.json`/`faceteb_run.json` 的 `quality` 增加 `resampleRaysPerSide`、`resampleSkippedSides`。
- **核验**：
  - 森林 FacetRT（1 节点、6 波段）：引擎直接运行 71 s 完成（补算 2591 万侧 × 24 条射线 53 s，补充 3.10 亿条边，试算估计 3.26 亿含 5% 余量；GPU 谱段求解）；经服务端完整流程 81 s，`completed`、4 个产品。修复前 HEAD 与 2.2.0 引擎均卡在补算（单线程，采样调用栈落在 CPU BVH 遍历 `Bounds::entry`/`nextafter`）。
  - crop_gpp_npp FacetRT、urban_block FacetEB 与修复前引擎相比 `facetrt.bin`、`faceteb.bin`、`faceteb.json`、光伏 CSV 逐位相同，JSON 除时间戳与新增的两个诊断字段外相同；作物补算从单线程变为多线程，FacetRT 整次 2.4 s → 0.7 s。
  - `stream_facet_missing_visibility_test`（新增容量受限情形：射线数、截断、闭合、已测量行不变、容量充足时与不限容量逐位相同）、`histream_cpu_executor_test`、`histream_cpu_voxel_fluid_test`、`histream_cpu_ray_bvh_test`、`histream_facet_backend_test`、`stream_voxel_placement_check` 通过。
  - 遗留：服务端对 `zeroVisibilitySamples` > 5% 的提示仍写“这些面被当作开阔天空”，补算之后已不准确（`server.mjs:1263-1267`），未在本次修改。