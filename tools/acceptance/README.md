# 真实示例验收（tools/acceptance）

用仓库自带的内置示例，把 Stream Studio 的主要操作**真实跑一遍**：三维五种计算模式、二维影像正向（PixelEB / PixelRT）、四种反演和三种同化。每项都走服务端 HTTP 接口，路径和 GUI 一样，不直接拼引擎 JSON。最后生成一份验收清单。脚本只看“能不能跑到终态、有没有写出预期产品”，**不评价科学精度**。

| 文件 | 作用 |
| --- | --- |
| `run-acceptance.mjs` | 验收主脚本（Node 24、ESM、无第三方依赖） |
| `make_observation.py` | 从正向输出的 GeoTIFF 取波段并加偏移，生成“观测”栅格（rasterio + numpy） |
| `README.md` | 本说明 |

## 运行

```powershell
cd C:\work\streamstudio
node tools/acceptance/run-acceptance.mjs                       # 工作目录缺省 .test/acceptance/<时间戳>
node tools/acceptance/run-acceptance.mjs --work D:\tmp\acc     # 指定工作目录
node tools/acceptance/run-acceptance.mjs --list                # 列出全部验收项
node tools/acceptance/run-acceptance.mjs --work <同一目录> --only as-joint,feb-crop   # 只重跑几项
```

| 参数 | 缺省 | 说明 |
| --- | --- | --- |
| `--work <目录>` | `.test/acceptance/<时间戳>` | 工作目录。`.test/` 已被 gitignore；不允许放在 `tests/` 下 |
| `--port <端口>` | 4392 | 服务端端口。被占用时往后找，最多找 20 个 |
| `--only a,b` | 全部 | 只跑指定项，并自动带上它依赖的正向项。结果并入工作目录里已有的 `acceptance.json` / `acceptance.md`，其余项保留上次的结果 |
| `--skip-3d` / `--skip-pixel` | — | 跳过三维项或影像项；结果同样并入已有清单 |
| `--retries N` | 1 | 失败后自动重试的次数。重试后才通过的项会标注“第 n 次尝试”，比如引擎在运行时被重新构建替换的情况 |
| `--fresh` | — | 重新复制示例。缺省会复用工作目录里已有的副本 |
| `--python <exe>` | `C:\work\miniconda\envs\python311\python.exe`（或环境变量 `ACCEPTANCE_PYTHON`） | 运行 `make_observation.py` 的解释器。脚本自动设置 `GDAL_DATA`，并把 conda 的 `Library\bin` 加到 PATH 上；不加的话，未激活的 conda 环境里 numpy/GDAL 的 DLL 会延迟加载失败 |
| `--scene-timeout-min` / `--pixel-timeout-min` | 40 / 20 | 单项的等待上限。超时后脚本调用停止接口，该项记为失败 |

有任一项“失败”时，进程退出码为 1。

### 脚本做了什么

1. 把用到的示例从 `tests/` 复制到 `<work>/examples/`，复制时跳过 `output/`。所有运行输出都写在副本的 `output/` 下，绝不写到 `tests/` 里。
2. 启动服务端：执行 `node server.mjs`，设置 `STREAM_STUDIO_PORT=<端口>`、`STREAM_STUDIO_DATA_ROOT=<work>/data`。服务端输出记在 `<work>/server.log`。脚本同时订阅 `/api/events`（三维）和 `/api/stream/events`（影像）两个 SSE 通道，把每项的引擎日志写到 `<work>/logs/<编号>.log`。
3. 逐项提交并等待终态：
   - **三维**：`POST /api/run`，请求体 `{ mode, inputPath }`。脚本轮询返回的 `outputDir/run-manifest.json`，直到状态为 `completed / non_converged / convergence_aborted / audit_mismatch / failed / stopped / timeout` 之一。如果上一项的后处理还没释放运行槽位，脚本等待后重新提交。
   - **影像**：先 `POST /api/stream/project/open` 读入工程，再按 GUI `src/renderer/src/stream/workspace.js` 中 `runPayload()` 的规则组 scene：删除 `optical/thermal.preset`；不是 `locationSource=input` 时删除经纬度；`outputRoot` 取工程目录下的 `output`；温度反演、LAI、叶绿素等反演分支删除 `assimilation`；LSCT 强制 RT、组分来自 fields、关闭光学与热红外成像；LSCT、LAI 和叶绿素反演删除 `region`；不是同化时删除 `assimilation`；`spinupHours` 缺省填 7（与 GUI 表单相同）。组好后 `POST /api/stream/run`，请求体 `{ scene: { ...scene, projectPath } }`（与 `api.js` 相同），然后轮询 `GET /api/stream/status`，并读取输出目录里的 `run-manifest.json` 和 `scene_summary.json`。每项实际提交的负载保存在 `<work>/payloads/<编号>.json`。
4. 记录每项的状态、退出码、用时（脚本计时和服务端计时）、产品文件数，以及 `scene_summary.json` 里的各类标注：`convergenceStatus`、EB 收敛像元数、`degraded`、`warnings`、`inversion/assimilation.skipped`、`runMode`、同化诊断；三维项另记 manifest 里的 `convergenceStatus`、超阈值节点和失败节点。
5. 输出 `<work>/acceptance.md`（表格加逐项明细）、`<work>/acceptance.json`，并在控制台打印表格。结束时用 `taskkill /T /F` 关闭服务端进程树。

## 判据

| 结论 | 条件 |
| --- | --- |
| 通过 | 运行到终态 `completed`，退出码 0，写出了全部预期产品，且没有任何标注 |
| 通过（带标注） | 写出了全部预期产品，但有收敛警告（退出码 2、`non_converged`、`convergenceStatus=warning`）、`degraded`、提交期警告、未收敛超阈值节点、重试后才通过等情况之一 |
| 失败 | 没有到达可用终态（`failed`、`timeout`、`stopped`、提交被拒、等待超时），或缺少预期产品。同化或反演被引擎“跳过”、退回直接模拟时，缺少分析或反演产品，也判为失败 |

预期产品：三维项要求 manifest 的 `completed.products` 里至少有一个 `.tif`。影像项逐项列出必需文件，见下表。

## 覆盖的操作

| 编号 | 操作 | 示例与设置 | 预期产品 |
| --- | --- | --- | --- |
| `vrt-urban` | 三维 VoxelRT | `tests/003-urban/urban_block` | ≥1 个 TIFF |
| `veb-crop` | 三维 VoxelEB | `tests/001-maize/crop_gpp_npp`，气象节点 1–48（原样） | ≥1 个 TIFF |
| `veb-forest` | 三维 VoxelEB | `tests/002-rainforest/forest`，节点 1–48（原样） | ≥1 个 TIFF |
| `frt-crop` | 三维 FacetRT | `crop_gpp_npp` | ≥1 个 TIFF |
| `feb-crop` | 三维 FacetEB | `crop_gpp_npp`，节点 1–48（原样） | ≥1 个 TIFF |
| `rt-forest` / `rt-urban` | 三维 RayTracing | `forest` / `urban_block` | ≥1 个 TIFF |
| `px-eb-fwd` | 影像 PixelEB 正向 | `tests/005-modis-beijing-eb` 原工程，整景 215×170，真实 MODIS LAI/地类/DEM 和真实 ERA5 | 反射率、亮温、方向温度、`components.tif`、`solar_geometry.tif` |
| `px-rt-fwd` | 影像 PixelRT 正向 | 同上，`temperature.mode=rt`，组分温度取常数 315/303/305/300 K | 反射率、亮温、方向温度 |
| `inv-sw` | 地表温度反演（分裂窗） | 用 `px-eb-fwd` 的 B31/B32 亮温；柱水汽为常数 2.0 cm；发射率用 TiRT 计算（LAI 取 `inputs/lai.tif`，SZA/SAA 取正向的 `solar_geometry.tif`）；系数为**合成示意值** | `lst.tif`、`lst_qa.tif` |
| `inv-lsct` | 地表组分温度反演（LSCT） | 用 `px-rt-fwd` 的 B31/B32 亮温（σ 0.5 K）；背景比生成观测的“真值”高 3 K；3×3 窗口 | `lsct.tif`、`lsct_uncertainty.tif`、`lsct_qa.tif` |
| `inv-lai` | LAI 反演 | 用 `px-eb-fwd` 的 7 波段 MODIS 反射率 | `lai.tif`、`lai_qa.tif` |
| `inv-cab` | 叶绿素反演 | 同上，LAI 取 `inputs/lai.tif` | `cab.tif`、`cab_qa.tif` |
| `as-eb-lst` | 同化：PixelEB 背景 + 地表温度 | 观测为 `px-eb-fwd` 的 `tir_surface_temperature` 第 1 波段 +2 K | `analysis_components.tif`、`analysis_qa.tif`、`analysis_controls.tif` |
| `as-rt-bt` | 同化：PixelRT 背景 + 亮温 | 背景为 RT 常数组分温度，观测为 `px-eb-fwd` 的两波段亮温 | `analysis_components.tif`、`analysis_qa.tif` |
| `as-joint` | 协同同化（PixelEB） | 观测为 `px-eb-fwd` 亮温 +1 K 和 7 波段反射率 | 再加 `analysis_joint.tif` |

所有正向运行都在 2 分钟内完成（FacetEB、VoxelEB 森林各约 1 分钟），所以**没有缩短任何三维示例的气象节点**。需要缩短时，参考 `tools/regression/prepare.mjs`，在副本的 `project.json` 里改 `configuration.meteo.start/end`，并在清单的说明里注明。

## 哪些是“用模拟当观测”

反演和同化各项的观测**全部来自本次正向模拟的输出**，不是真实卫星观测，清单的“说明”里逐项标明：

- 分裂窗、LAI、叶绿素和三种同化的观测来自 `px-eb-fwd`；LSCT 的观测来自 `px-rt-fwd`。
- `as-eb-lst` 的观测是方向温度 +2 K，`as-joint` 的观测是亮温 +1 K，人为加入偏移，让分析场有增量可看。生成的栅格在 `<work>/observations/`。
- 分裂窗系数 `observations/split_window_synthetic_coefficients.json` 是 Wan–Dozier 形式的示意值，**未经任何传感器标定**，只用来驱动接口和引擎跑通。
- 正向输入（地类、LAI、DEM、ERA5）是真实数据；“真实示例”指的是这一点。

## 已知限制

- 同化三项把 `region` 裁成 20×20 像元（行 60–80、列 140–160，含 11 个地类、31 个水体像元），只为缩短运行时间。分裂窗不支持 `region`。LSCT、LAI 和叶绿素按 GUI 的做法删除了 `region`，整景运行。
- 地表温度同化沿用 GUI 的负载，不传 `lstWavelengthUm`，引擎按缺省的 10.5 μm 约定处理；观测实际取自 11.03 μm（B31）的方向温度。
- 判定只看“有没有到达终态并写出文件”，不检查数值是否合理。例如 `as-eb-lst` 的 O−A 只比 O−B 小约 5%，这属于 EB 同化的已知特性（只控制土壤水分和 Vcmax、DFS 很低），脚本不会据此判为失败。
- 服务端的 STREAM 文档根目录（ERA5 数据包登记目录）没有改到工作目录；本验收不登记数据包，所以不受影响。
- 运行期间若有人重新构建引擎，个别项可能失败。脚本会记录引擎文件的大小和修改时间；发现变化时加标注“运行期间引擎文件发生变化”，并按 `--retries` 重试。也可以用 `--only` 单独重跑。
