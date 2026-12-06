# -*- coding: utf-8 -*-
"""StreamCore：StreamStudio Python 包的最底层。

- 来自 LS4T 的公共模块（tools/sync-ls4t.py 同步，算法不改）：quality、product、radiometry、raster、
  files、data、dates、parameters、metrics、stream_exchange、stream_era5。
- StreamStudio 自有模块：optional（可选依赖）、geotiff（GeoTIFF 读写）、summary（结果摘要）、
  tasks（任务注册表）、run（命令行入口 ``python -m streamcore.run <request.json>``）。

依赖方向：streamcore 不导入其他 stream* 包；streaminv、streamnormal、streamapps 只依赖它，
streamfusion 依赖 streamnormal，streamsensors 在最上层。
"""

__version__ = "0.1.0"
