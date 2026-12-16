# 011 森林激光雷达点云（eRaytracing + LiDAR）

同一森林场景（与 002 相同的 20 株蓝花楹 + 200 株岩漆树，100 m × 100 m）在 RayTracing 模式下做三种激光雷达模拟。LiDAR 为配置级能力（`configuration.lidar`），界面不显示其参数；运行后在输出目录得到点云与摘要。

| 变体 | 目录 | 平台 / 波长 | 主要设置 | 主要输出 |
| --- | --- | --- | --- | --- |
| 无人机 | `airborne/` | 机载摆镜线扫，905 nm | 航高 60 m、8 m/s、30 kHz、40 线/s、±30°，自动布 3 条航带 | `lidar.las`（约 100 万点、约 100 点/m²、最多 5 次回波）、`lidar_summary.json` |
| 地基 | `terrestrial/` | 林下单站全景，1550 nm | 站点 (50, 50) 离地 1.5 m，0.25° 角分辨率 | `lidar.las`（约 45 万点）、`lidar_summary.json` |
| 星载 | `spaceborne/` | GEDI 类大光斑全波形，1064 nm | 500 km、25 m 光斑、30 m × 30 m 网格（9 个光斑） | `lidar.las`、`lidar_waveforms.bin`、`lidar_footprints.csv`（RH 指标）、`lidar_summary.json` |

- 叶片在激光波长的反射率/透射率由 PROSPECT 现算（如 905 nm 阔叶约 0.44 / 0.45）；木质为面板数值光谱，取最近传感器波段并在摘要中给出 warning。
- 光学影像缩为 128 × 128、3 个波段、8 样本，只作为 RayTracing 的常规产品顺带输出。
- 开发机实测总耗时（含光学影像，后端 auto）：无人机约 7 s、地基约 2.5 s、星载约 1.5 s。
- 位置文件与气象文件放在本目录的 `positions/`、`meteorology/`，三个变体以相对路径共用；树木 OBJ 引用 `assets/obj-library/vegetation/realistic/`。
- 参数与输出格式说明见 `models/engine/docs/stream.md` 的“三维激光雷达点云与全波形模拟”。
- 同一工程把 `mode` 改为 `eVoxelRT` / `eVoxelEB`（植被按浑浊介质逐格积分）或 `eFacetRT` / `eFacetEB` 也能模拟，输出相同。开发机：VoxelRT 无人机约 120 万点（4.7 s）、地基约 75 万点；面元模式本森林案例未实测。
