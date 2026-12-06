# -*- coding: utf-8 -*-
"""StreamInv：面向卫星产品的地表温度与组分温度反演（LS4T 代码由 tools/sync-ls4t.py 同步）。

- lst：分裂窗地表温度；calibration：分裂窗系数读写；rt：冠层辐射传输辅助（均质冠层）。
- lsct3_staged：三组分温度的参考实现 SLSTR3.2（StreamStudio 自有模块，取自 LS4T 的 EVO 案例脚本；LS4T base/ 暂无 3.2 模块）。
  两组分温度的参考实现 SLSTR2.2 在 streamsensors.slstr.slstr_lsct2_v2_2（LS4T 同步代码）。
- lsct、lsct_window、component_map、fitting：LS4T 的线性、窗口与有先验组分温度变体。按单一参考原则它们不再对应任何任务，
  仍同步只是因为 SLSTR2.2 的逐景模块 slstr_lsct2_scene 从 lsct 导入 cal_fvc_from_lai，而 lsct 在模块级导入另外三个。

用 STREAM 正向算子的反演与同化在 python/stream-jax（streamjax.inv）里，C++ 实现在引擎里。
本包只依赖 streamcore。原 stream-inv 目录里的 autograd 单像元演示保留在 examples/autograd-demo。
"""

__version__ = "0.1.0"
