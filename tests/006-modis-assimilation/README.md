# 006 北京市 MODIS 1 km · 热红外同化与组分温度反演（STREAM）

内置轻量化区域遥感反演与同化示例（1 km 网格，共 17,352 像元，整景运行约 1 秒，总大小约 0.45 MB）：

- **`project.json`（默认入口）**：STREAM 变分同化（`assimilation.observation = "brightness"`），融合 MODIS B31/B32 亮温观测与背景组分温度，输出分析场与 QA/DFS 诊断。
- **`project-lsct.json`（并列反演工程）**：STREAM 四组分温度反演（`inversion.target = "lsct"`），由双通道亮温观测与先验约束反演土壤/冠层光照与阴影四组分温度。
