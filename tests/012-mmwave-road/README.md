# 012 街道毫米波雷达点云（eRaytracing + mmWave）

120 m × 40 m 街道场景：沥青路面，车道上有 3 辆轿车（前车、对向车、路边停车）、1 辆 SUV、1 辆公交车，两侧各 2 栋房屋和 5 丛灌木。在 RayTracing 模式下做 77 GHz FMCW 成像雷达点云模拟。毫米波雷达是配置级能力（`configuration.mmwave`），界面不显示其参数；运行后在输出目录得到点云与距离–方位图。

| 变体 | 目录 | 平台 | 主要设置 | 开发机结果 |
| --- | --- | --- | --- | --- |
| 车载 | `vehicle/` | 前向雷达，离地 0.8 m | 沿车道从北 5 m 行驶到 55 m，10 m/s，11 帧（每 5 m 一帧）；视场 ±60° × ±15°；1 GHz 带宽（15 cm） | 约 1100 个检测点；前车约 16 dBsm、SUV 约 13 dBsm、对向轿车约 9 dBsm；约 4 s |
| 路侧 | `station/` | 固定雷达，离地 5 m，视轴北偏东 10°，下俯 3° | 单帧 | 38 个检测点，含车辆、房屋与地面多径虚像；约 1.3 s |

- 输出：`mmwave.las`、`mmwave_points.csv`（距离、方位、俯仰、径向速度、RCS、SNR、表面类别、多径标记）、`mmwave_ra_fNNN.tif`（逐帧距离–方位 SNR 图）、`mmwave_summary.json`。
- 77 GHz 高于主动微波表面算子的标定范围（≤40 GHz），摘要里会有外推 warning；路径帧数超过 `maxFrames` 时也会提示帧间距放大。
- 光学影像缩为 120 × 40、3 个波段、4 样本，只作为 RayTracing 的常规产品顺带输出。
- 车辆、房屋与灌木 OBJ 引用 `assets/obj-library/`；位置文件在本目录 `positions/`，两个变体以相对路径共用。
- 参数与输出格式见 `models/engine/docs/stream.md` 的“三维主动毫米波雷达点云”。
- 同一工程把 `mode` 改为 `eFacetRT` 也能模拟（同一核心与输出）：开发机上点数与 RayTracing 相差 <1%，单车 RCS 相差约 1–3 dB。FacetEB 需要气象输入，本案例未提供。
