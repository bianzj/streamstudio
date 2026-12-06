# -*- coding: utf-8 -*-
"""StreamSensors：七类传感器（AATSR、AHI、ASTER、MODIS、MSG、SLSTR、VIIRS）原始数据的读取、
投影、拼接与逐景处理，以及 dual_thermal（双通道热红外通用流程）与 spatial（裁剪、拼接、投影）。
来自 LS4T，tools/sync-ls4t.py 同步。

本包在最上层，依赖 streamcore、streaminv、streamnormal。部分原始产品读取另需的库（不在任务的必需库里，读到该格式时才导入，
缺失时读取失败并写明缺什么）：SLSTR 原始产品需要 netCDF4，AATSR 需要 pyepr，MSG 需要 satpy；SLSTR 批处理用 numba 加速（缺失时退回纯 Python）。
"""

__version__ = "0.1.0"
