# StreamInv：卫星产品的地表温度与组分温度反演

`streaminv/` 是 Python 包（2026-12-06 起）。来自 LS4T、由 `tools/sync-ls4t.py` 同步的部分（算法代码不改，只改导入）：分裂窗地表温度 `lst`、系数读写 `calibration`、冠层辐射辅助 `rt/`。调用方式和任务见 [docs/python-tasks.md](../../docs/python-tasks.md)。

组分温度按单一参考原则只有两个参考实现，没有并列变体：三组分是本包的 `lsct3_staged`（SLSTR3.2：阳照土壤优先的窗口分阶段反演 + 两个阶段的温差硬边界；StreamStudio 自有模块，取自 LS4T 的 EVO 案例脚本，LS4T `base/` 入库后改为同步），对应任务 `inv.lsct3`；两组分是 `streamsensors.slstr.slstr_lsct2_v2_2`（LS4T 的 SLSTR2.2），对应任务 `inv.lsct2`。包里的 `lsct`、`lsct_window`、`component_map`、`fitting` 是 LS4T 的线性、窗口与有先验变体，不对应任何任务，仍同步只是因为 SLSTR2.2 的逐景模块从 `lsct` 导入 `cal_fvc_from_lai`（见 docs/python-tasks.md 2.2 节）；多版本的对比在 LS4T 里做。

[autograd 单像元示例](examples/autograd-demo/README.md) 用多角度亮温与视角间隙联合估计 LAI 和四个组分温度，含合成样本与梯度校验（原 stream-inv 目录的内容，保留在 examples/ 下）。

应用到 STREAM 工程栅格的 LST、LSCT 和能量平衡参数同化由 [StreamJAX](../stream-jax/README.md) 提供。FacetEB 类别均值代理训练与 OSSE 位于 [stream-proxy](../stream-proxy/README.md)。
