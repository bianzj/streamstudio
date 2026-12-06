# -*- coding: utf-8 -*-
"""StreamFusion：多传感器融合（fusion）、时间合成与月合成（composite）。来自 LS4T，tools/sync-ls4t.py 同步。

依赖 streamnormal（归一化配置 NormalizationProfile）与 streamcore。LS4T 的月合成函数 composite.monthly_paired 需要 rasterio
（可选依赖，缺失时 composite 照常导入，调用 monthly_paired 时给出明确的错误）；任务 fusion.monthly 用 GDAL 重写了同一算术，不需要 rasterio。
"""

__version__ = "0.1.0"
