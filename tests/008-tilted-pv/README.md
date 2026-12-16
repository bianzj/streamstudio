# 008 倾斜光伏板（eFacetRT）

内置轻量化面元辐射传输（`eFacetRT`）示例，覆盖：
- **面元辐射传输（eFacetRT）**：精确三角面元可见性与多次散射
- **镜面/高光 BRDF**：光伏玻璃镜面反射（`specularEnabled = true`）
- **主平面多角度观测**：同时输出太阳主平面方向反射率与热红外亮温（`principalPlane = true`）

几何模型直接引用安装包通用数据库 `assets/obj-library/solar/solar_panel_single_tilted.obj`。
