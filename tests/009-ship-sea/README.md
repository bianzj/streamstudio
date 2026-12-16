# 009 船舶与海面（eRaytracing）

内置轻量化三维路径追踪（`eRaytracing`）示例，覆盖：
- **蒙特卡洛路径追踪（eRaytracing）**：多波段光学（475–842 nm）与热红外（10.5 μm）
- **海面 Cox–Munk 水体 BRDF**：300 m × 300 m 海面水体与现代集装箱船目标
- **半球多角度观测**：`hemisphere = true`
- **大气 MODTRAN 查找表校正**：启用 `assets/atmosphere/simple_modtran_lut.bin`

船体模型直接引用安装包通用数据库 `assets/obj-library/ship/typical/modern_container_ship.obj`，无重复大文件。
