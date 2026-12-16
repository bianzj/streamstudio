# tests：随程序打包的全功能轻量内置案例

本目录只存放**一定会随安装包一起打包进程序**的小体积内置示例（全部 16 个注册示例 + 1 个并列反演工程，合计仅约 **6.2 MB**，安装后位于 `resources/tests/`，界面“打开示例”直接列出；其中 011、012 的 5 个变体在 `catalog.json` 中标 `"hidden": true`，2026-12-15 起暂不在界面列出，仍随包并用于回归与命令行）。

设计目标：**体积小、运行快、全覆盖**——用最轻量的工程完整覆盖 Stream Studio 的全部核心计算模式、物理方法与应用场景；所有通用 OBJ、DEM、纹理与大气查找表均直接引用 `assets/` 通用数据库，不重复存放大文件。大体积研究案例与完整参考产物另放外部发布目录 `D:/releases/streamstudio/cases/`。

## 功能与方法覆盖矩阵

| 编号 | 目录 | 引擎 / 模式 | 覆盖的主要功能与物理方法 | 体积 | 实测耗时 |
| --- | --- | --- | --- | --- | --- |
| 001a | `001-maize/crop_gpp_npp/` | `eVoxelEB` | 体元能量平衡、冠层光合 GPP/NPP、土壤热传导、分层土壤水（`water.json`） | ~0.03 MB | ~17 s |
| 001b | `001-maize/maize_faceteb/` | `eFacetEB` | 面元能量平衡、叶片生理/气孔阻抗、面元长短波辐射、日变化 | ~0.08 MB | ~3 s |
| 002 | `002-rainforest/forest/` | `eVoxelEB` | 多树种真实枝叶 OBJ 森林冠层辐射与能量平衡 | ~0.07 MB | ~10 s |
| 003 | `003-urban/urban_block/` | `eVoxelRT` | 城市建筑街区、行道树、体元阴影与热红外辐射传输 | ~0.10 MB | ~1.5 s |
| 004 | `004-mountain-wind/` | `eVoxelEB` | **DEM 起伏地形**、**地形气象/土壤湿度修正**、**LIBERTY 针叶光学**、**LBM 三维流体风场与气温切片** | ~0.04 MB | ~2.7 s |
| 005 | `005-modis-beijing-eb/` | `STREAM EB` | 区域像元能量平衡、ERA5 网格强迫、MODIS 光学 7 波段 + 热红外 B31/B32 | ~1.21 MB | ~0.6 s |
| 006 | `006-modis-assimilation/` | `STREAM 同化 / 反演` | **热红外亮温变分同化**（`project.json`）+ **四组分温度 LSCT 反演**（`project-lsct.json`） | ~0.46 MB | ~0.2 s |
| 007 | `007-beijing-multisensor/` | `STREAM RT / EB` | 区域像元 RT 正演、7 传感器波段、16 个多角度（热点/前向/后向）变体、300 m→1 km 聚合 | ~3.63 MB | ~0.4 s |
| 008 | `008-tilted-pv/` | `eFacetRT` | **面元辐射传输**、**镜面/高光 BRDF**、**太阳主平面多角度观测**、光伏板阵列 | ~0.07 MB | ~1.3 s |
| 009 | `009-ship-sea/` | `eRaytracing` | **三维路径追踪**、**海面 Cox–Munk BRDF**、船舶目标、**半球多角度**、**大气 MODTRAN LUT** | ~0.05 MB | ~7.7 s |
| 010 | `010-uav-target/` | `eVoxelRT` | **UAV 中心透视投影（`perspective`）**、**物理纹理**、车辆目标、**火焰/雾参与介质**、中波/热红外 | ~0.04 MB | ~1.0 s |
| 011 | `011-lidar-forest/{airborne,terrestrial,spaceborne}/` | `eRaytracing` + LiDAR | **激光雷达点云模拟**（配置级 `configuration.lidar`）：无人机摆镜线扫、地基全景、星载大光斑全波形；LAS 1.2 点云、全波形、RH 指标 | ~0.17 MB | ~1.5–7 s |
| 012 | `012-mmwave-road/{vehicle,station}/` | `eRaytracing` + 毫米波 | **77 GHz 毫米波雷达点云**（配置级 `configuration.mmwave`）：车载前向多帧、路侧固定站；CA-CFAR 检测、RCS/径向速度、二面角多径、距离–方位图 | ~0.2 MB | ~1.3–4 s |
| 013 | `013-scene-retrieval/{crop-plots,osse-crop,osse-crop-thermal,osse-crop-eb,osse-tree}/` | `eVoxelRT` / `eVoxelEB` 反演 | **三维场景驱动多尺度反演**（`tools/scene-retrieval.mjs run｜osse`，`docs/scene-retrieval.md`）：`crop-plots` 为业务格式输入（CSM 栅格 + 10 m 多光谱 + `retrieval.json`），其余为 OSSE 配置（作物地块光学 / +2 m 热红外组分温度 / +VoxelEB 能量平衡，林分 2 m 光学）。不是三维工程，不进 `catalog.json`、不随安装包 | ~0.23 MB | 3–6 min |

## 规则

- 本目录中每个示例均完全自包含（自有输入仅放极小的气象/位置/1 km 栅格，共享模型/DEM/纹理/大气 LUT 引用 `assets/` 通用数据库），不再使用已迁出的 `tests/inputs/`。
- 运行输出写入工程目录下的 `output/`（已被 `.gitignore` 忽略，打包时跳过）。
- 引擎最小回归（`tools/regression/run.mjs`）的全部 21 个算例及 `--facet-checks`、`--voxel-checks` 均直接基于本目录内的小案例运行，输出写到 `.test/regression/`。
- 大体积研究案例（玉米多生育期、高模雨林、城市对照、延庆大地形风场、Python 植被生长与作物孪生、北京 300 m 完整参考图）均已归档至 `D:/releases/streamstudio/cases/`。
