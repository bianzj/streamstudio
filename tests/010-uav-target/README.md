# 010 无人机透视与目标/参与介质（eVoxelRT）

内置轻量化无人机中心透视成像与特殊物理要素示例，覆盖：
- **中心透视投影（UAV Perspective）**：`projection = "perspective"`（视场角 55°、飞行高度 18 m），覆盖可见光、中红外（3.8 μm）与热红外（10.5 μm）
- **物理空间纹理**：路面沥青与车身金属启用 `physicalTexture.enabled = true`（引用 `assets/texture-library/`）
- **局部参与介质**：高温火焰（`Fire`，1100 K）与局部雾团（`Fog`）

车辆模型与物理纹理均直接引用安装包通用数据库，整个工程不足 50 KB。
