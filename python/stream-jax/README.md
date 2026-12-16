# StreamJAX

`streamjax/` 是 Python 包目录。叶片光谱可以独立计算，两个模型从各自的模块导入。

工程文件、栅格和原生结构由 `streamjax.io` 读取。物理求解、观测和反演入口及核验范围见
[`registry/modules.md`](registry/modules.md)。JIT、梯度和原生数据的使用边界见
[统一模块说明](docs/unified-modules.md#12-实现与求导边界)。

| 模型 | 入口 | 输入参数顺序 |
| --- | --- | --- |
| PROSPECT | `streamjax.optics.prospect.prospect` | `N, Cab, Cw, Cdm, Cs` |
| LIBERTY | `streamjax.optics.liberty.liberty` | `cellDiameter, airSpace, needleThickness, baselineAbsorption, albinoAbsorption, chlorophyll, water, ligninCellulose, nitrogen` |

在本目录下使用现有 JAX 环境。两套系数均读取 StreamStudio 的原生光谱源文件。

```python
import jax
import jax.numpy as jnp

from streamjax.optics.prospect import prospect
from streamjax.optics.tables import make_tables
from streamjax.optics.liberty import liberty, liberty_default_parameters, make_liberty_tables

jax.config.update("jax_enable_x64", True)

broadleaf = jnp.array([1.5, 40, 0.01, 0.01, 0])
needle = liberty_default_parameters()

r_leaf, t_leaf = jax.jit(prospect)(broadleaf, make_tables())

needle_tables = make_liberty_tables()
r_needle, t_needle = jax.jit(liberty)(needle, needle_tables)
dr_dparams = jax.jacfwd(lambda p: liberty(p, needle_tables)[0])(needle)
```

PROSPECT 返回 400–2400 nm 的 1 nm 光谱；`make_tables(..., optical_grid=True)`（2026-12-15）按 C++ `extendOptCoeffToOpticalGrid` 把系数外延到 400–2500 nm，供像元多光谱 / 高光谱成像（光学波段 ≤ 512 个，可带外部实测 `srf`）。像元 PROSPECT 也接受 PROSPECT-D 的 7 参数 `N, Cab, Cw, Cdm, Cs, Car, Anth`。LIBERTY 返回 400–2500 nm 的 5 nm 光谱，`liberty_resampled` 支持指定波长网格。LIBERTY 厚度梯度按当前层区间定义，层数在整数厚度切换。

像元工程可在 `surface.needleLeafModel` 选择 `Prospect`（默认）或 `Liberty`。PixelRT 和 PixelEB 的 JAX 工程入口只对 IGBP 1、3 的植被像元启用 LIBERTY。

在 Linux 或 WSL 的现有 JAX 环境中运行 `python -m pytest -q tests/optics/test_shared_leaf.py`。测试需要 C++17 编译器，直接编译当前原生叶片光谱核作数值对照，并用有限差分核验梯度。

