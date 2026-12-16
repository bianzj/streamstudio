# 004 山地地形与三维风场（eVoxelEB + DEM + Fluid）

内置轻量化起伏山地与三维流体风场示例，覆盖：
- **DEM 起伏地形**：直接引用通用数据库 `assets/dem-library/hill/central_hill_65x65.asc`（64 m × 64 m 山丘）
- **地形气象与土壤湿度修正**：开启 `terrainEnvironment`（海拔温度直减率、水汽标高与坡位土壤水分）
- **三维流体风场（LBM）**：开启 `fluid.enabled = true`，输出风场与气温水平切片
- **山地林木能量平衡（eVoxelEB）**：16 株松树（`assets/obj-library/vegetation/tree_pine.obj`）覆盖 5 个日间时次，几秒内可完成
