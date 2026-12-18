# 三维模式 / STREAM 统一模块体系（v2）

本文记录 StreamJAX 的模块规则和验证流程。物理过程和验证级别见
[`registry/modules.md`](../registry/modules.md)，当前统计由
[`tools/check_registry.py`](../tools/check_registry.py) 生成。实现位于 `streamjax/`，
历史调用可经 `diffinv/` 兼容层访问。注册表保留原有模块编号和引擎源码索引。
差异记号以 `?` 结尾时，相应数值对照仍待验证。

## 1. 体系

### 1.1 流水线

```
forcing ─> optics ─┐
                   ├─> radiation ─> [ aero · leaf · flux · storage ] ─solve─> 状态 T、通量
         geometry ─┤                                                          │
                   └──────────────────────────────> obs <─────────────────────┘ ─> inv
```

| 域 | 职责 | 依赖 |
|---|---|---|
| `forcing` | 气象与太阳强迫的物理变换（直散拆分、谱分组、空气状态、坡面短波） | 输入数据 |
| `optics` | 材料的谱光学性质（叶、土、长波） | 材料参数 |
| `geometry` | 只由结构和方向决定的系数（日照比例、交换结构、观测方向比例、一次散射几何） | 结构、太阳与观测方向 |
| `radiation` | 能量侧的半球量：吸收短波、PAR、入射长波、净辐射 | geometry + optics + 源 |
| `aero` `leaf` `flux` `storage` | 局部能量平衡的四类过程（阻抗、光合气孔、通量、储热与历史） | radiation + forcing |
| `solve` | 组装与求解：牛顿步、耦合、稳定度、时间推进、隐式导数 | 上述全部 |
| `obs` | 观测侧的方向量：辐亮度、亮温、BRF | geometry + optics + 状态 |
| `inv` | 反演、同化、代理；只通过 `inv.operator` 看正向层 | 正向层 |
| `core` `scene` `io` `run` | 支撑：常数、变量、场景、读写、编排 | — |

### 1.2 归属规则（遇到新模块按此判断）

1. **几何、辐射、观测三分**：只依赖结构与方向 → `geometry`；用到光学性质、输出半球能量量 → `radiation`；沿某个观测方向合成 → `obs`。按这条规则，STREAM 的 `hom3` 节点几何（只依赖 LAI）与 三维模式 的可见性图同属 `geometry.exchange`，二者都是辐射度求解所在的"交换结构"。
2. **公式与迭代分开**：物理公式放过程域；任何迭代、阻尼、不动点、时间推进放 `solve`。例如 VoxelEB 的阻抗几何平均（旧 P6）放 `solve.relaxation`，1/L 外层迭代（旧 A8）放 `solve.stability`。
3. **数据读取放 `io`**：强迫元数据、重采样、站点读取是 `io.forcing`；对强迫做物理变换的才属于 `forcing`。
4. **一个旧模块可以拆到多个 ID**（STREAM 的 `balances` 拆成 `radiation.net`、`flux.latent`、`flux.sensible`、`storage.soil.ratio`、`solve.node_balance`、`solve.temperature_cap`），**一个 ID 可以合并多个引擎的同类过程**（变体）。

### 1.3 切口

切口是可以把两侧分别换成引擎、JAX 或代理的接口，也是误差归因的分段点（第 9 节）：

| 切口 | 位置 | 内容（第 3 节变量） |
|---|---|---|
| C1 | optics → radiation/obs | 谱反射、透射，长波 ρ、τ、ε |
| C2 | geometry → radiation/obs | 日照比例、交换结构、观测方向比例 |
| C3 | radiation → 局部平衡 | 每单元每状态的吸收短波、PAR、入射长波 |
| C4 | solve → obs | 每单元每状态的温度 |

## 2. 数据模型

| 引擎 | 容器 | 单元类别 | 状态 | 温度 |
|---|---|---|---|---|
| `fe` FacetEB | 面元（两侧） | 叶、地面、墙板、薄壳、水面、光伏、船体 | 日照 / 阴影 | 物体两侧共用 1 个；地面每侧 1 个 |
| `ve` VoxelEB | 体元 | 植被、土壤、建筑、水体 | 日照 / 阴影 | 每状态 1 个 |
| `st` STREAM | 像元 | 土壤、冠层叶片 | 光照 / 阴影 | 4 个：Tss = 土壤·光照，Tsh = 土壤·阴影，Tcs = 叶·光照，Tch = 叶·阴影 |

统一表示：**容器 × 单元类别 × 状态**。STREAM 的像元就是两个单元（土壤、叶）× 两个状态，与 三维模式 一个面元/体元的两个状态同构；所以 `solve.node_balance` 的输入输出可以对三个引擎写成同一形状。

**面积口径是两个引擎最容易混淆的地方**，现状：

| 引擎 | 叶片通量的面积口径 | 位置 |
|---|---|---|
| `fe` | 面元面积，物体两侧净辐射相加、两面发射率相加 | `H:shader/faceteb/energy.comp:117,162` |
| `ve` | 单侧叶面积、每个面；`budget` 中乘 2 | `H:shader/voxeleb/evapo.comp:154-156`、`budget.comp:379-392` |
| `st` | 地面面积；叶片入射乘 LAI，发射乘 2·LAI，表面阻抗除以 LAI | `S:physics/energy.cpp:480-503` |

规则：**切口上的量一律按单元的单侧面积**；需要地面面积时名字带 `_ground`。口径换算只写在各引擎的适配函数里，并单独测试。

## 3. 变量与单位字典（`core.variables`）

| 变量 | 单位 | 含义 |
|---|---|---|
| `t` | K | 单元温度（VoxelEB 的历史用 °C 存，适配时换算） |
| `ta` `ea` `p` | K、hPa、hPa | 气温、水汽压、气压（STREAM 强迫的 `sp` 为 Pa，在 `forcing` 换算） |
| `u` | m s⁻¹ | 参考高度风速 |
| `co2_ppm` `o2_permil` | ppm、‰ | |
| `rho_air` | kg m⁻³ | 空气密度（三个引擎算法不同，见 `forcing.air_state`） |
| `sw_down` `lw_down` | W m⁻² | 水平面向下短波、长波 |
| `sw_abs` `sw_inc` `sw_direct_abs` | W m⁻² | 吸收短波、入射短波、其中直射吸收（C3） |
| `par_abs` | µmol m⁻² s⁻¹ | 吸收 PAR 光子通量（C3） |
| `lw_in` | W m⁻² | 入射长波；吸收 = ε·`lw_in`（C3） |
| `rho_lambda` `tau_lambda` | – | 谱反射、透射（C1） |
| `rho_tir` `tau_tir` `eps` | – | 长波反射、透射、发射率（C1） |
| `f_sun` | – | 日照比例（C2） |
| `rn` `h` `le` `g` `pv` `melt` | W m⁻² | 净辐射、显热、潜热、储热、光伏、融化热汇；向上与进入地面为正 |
| `ra` `rb` `rs` | s m⁻¹ | 空气动力、边界层、表面（气孔）阻抗 |
| `g_mol` | mol m⁻² s⁻¹ | 摩尔导度（必须带后缀） |
| `an` | µmol m⁻² s⁻¹ | 净同化 |
| `inv_l` | m⁻¹ | 逆 Obukhov 长度 |
| `radiance` `bt` `lst` `brf` | W m⁻² sr⁻¹ µm⁻¹、K、K、– | 观测量（C4 之后） |
| `wavelength_nm` | nm | 接口一律用 nm；µm 只在 `obs.planck` 内部 |
| 角度 | 度 | 接口用度，内部可用弧度 |

单位有歧义的量名字必须带单位后缀（`wavelength_nm`、`g_mol`）。

## 4. 命名、变体与路径

**ID**：`<域>.<过程>[.<子过程>]`，小写加下划线，最多三级。

**变体标签**：

| 标签 | 含义 |
|---|---|
| `hs` | 三维模式 两个后端共用的代码（`src/base/`，如 `compo.cpp`、`shortwave_split.h`） |
| `fe` | FacetEB（C++ 与 GPU 着色器算同一变体，二者差异写在模块说明里） |
| `ve` | VoxelEB |
| `st` | STREAM |
| `*` | 与引擎无关（接口、常数集） |

文中写作 `aero.resistance.canopy@st`。方法级区分（如土壤柱的 12 层 / 8 节点 / 16 节点）写在注册表 `note` 列，不进标签。

**差异记号**（模块级，`?` 表示待数值验证）：

| 记号 | 含义 | 实现方式 |
|---|---|---|
| `同` | 公式相同 | 共用一个实现；但每个引擎各自做 V2 后才能定为 `同` |
| `参` | 只有常数或限幅不同 | 共用实现，数值从引擎设置取（第 4.1 节） |
| `构` | 结构不同 | 各变体分别实现，共用接口 |
| `独H` / `独S` | 只在 三维模式 / STREAM | |
| `新` | 两个引擎都没有，新建 | |

多引擎内核通过 `variant` 选择公式。引擎参数、限幅、容差和迭代上限由具体设置提供，公式自身的固定系数可以随公式保留。对外接口也包括工程适配器、场景构建器和组合求解器，具体入口以注册表及函数文档为准。`engine` 模式复现原生迭代策略；`exact` 模式的收敛条件和求导范围由各求解器单独定义。

**函数与参数名**：Python 一律 `snake_case`；函数名取 ID 的最后一级（`aero.resistance.canopy` → `canopy`），私有变体加 `_<变体>` 后缀；参数与返回值用第 3 节的变量名。引擎源码里的名字（C++ 的 camelCase、GLSL 的大写宏、FacetEB 的 `P[]`/`I[]`/`F[]` 缓冲下标、STREAM 的 `k` 前缀常数）不改，对应关系写在引擎设置的 `names` 里。

**路径**：同一个 ID 在各处用同一个相对路径。

| 用途 | 路径 | 例 |
|---|---|---|
| JAX 实现 | `<pkg>/<域>/<过程>.py` | `<pkg>/aero/resistance.py::canopy` |
| 参考 | `ref/<变体>/<域>_<过程>.*` | `ref/fe/aero_resistance.cpp` |
| 测试 | `tests/<域>/test_<过程>.py` | `tests/aero/test_resistance.py` |
| 模块说明 | `docs/modules/<域>.md`，每个 ID 一节 | |
| 引擎设置 | `settings/defaults.toml`，加载器 `settings/engine_settings.py` | |

参考的做法：三维模式 沿用原文切片 + SHA-256（`ref/energy_ref.cpp`、`ref/voxeleb_ref.cpp` 的办法）；STREAM 的物理核本身是模板头文件，直接 `#include` 并用 `double` 实例化，不需要切片。

### 4.1 引擎设置（`core.settings`）

**哪些统一、哪些按引擎给默认值**：

| 内容 | 处理 |
|---|---|
| 模块命名、函数命名、变量命名 | **一套**，不随引擎变；引擎内部的名字通过 `names` 映射 |
| 物理常数、模型参数、限幅、收敛阈值、过程控制、方法选择 | **按引擎给默认值**，写在 `settings/defaults.toml` |
| 结构不同的算法（叶阻抗组合、三种土壤柱、三种传输求解） | 用 `variant=` 选实现；设置里的 `method.*` 记录各引擎缺省用哪一个 |

**七类键**：`const` 物理常数、`param` 模型参数、`limit` 限幅、`tol` 收敛阈值、`control` 过程控制（方案、迭代上限、阻尼表、各步更新频率）、`method` 方法选择、`names` 变量名映射。同一含义在三个引擎用同一个键，例如 `limit.temperature_max` 在 fe、ve、st 分别是 360、373、380 K。

**分层**（后者覆盖前者）：

```
fe: common → hs → fe ┐
ve: common → hs → ve ├→ 用户文件 → 调用时 overrides
st: common → st     ┘
```

`common` 放三个引擎相同的值（如 von Kármán 常数、Raupach 的 cd1、Collatz/SCOPE 常数、土壤热红外的含水量权重）；`hs` 放 三维模式 两个后端共用的值（如重力 9.81、PAR 光子常数 119.7117122；地面自由对流 2026-12-08 已删除）。用户文件与默认文件同样的布局，只写要改的键；用户文件与 overrides **只能改已存在的键且类型相同**，拼错键名会报错。

**用法**：

```python
from engine_settings import load
st = load("st")                                    # STREAM 默认
fe = load("fe", "my_run.toml", overrides={"control.max_iterations": 100})
fe["limit.temperature_max"], fe.origin("limit.temperature_max")   # 360.0, 'defaults:fe'
st.schedule("control.damping_leaf", iteration)    # 阻尼表按迭代数取值
```

```
python settings/engine_settings.py check             # 校验默认文件
python settings/engine_settings.py show st --set control.max_iterations=100
python settings/engine_settings.py diff ve st --category control
python settings/engine_settings.py where const.cp_air
```

**JAX 里的用法**：设置在追踪前解析成 Python 数，作为静态参数传给函数；数组不从设置里来。这样同一函数换一份设置就是另一个引擎的默认，也可以拿 STREAM 的公式配 FacetEB 的阈值做对照（V5 的一种做法）。

**规则**：每个值的注释写引擎源码位置；没读到的值不写，在注释里标"未读"（校验脚本拒绝 `"未读"` 这类占位值）。

### 4.1 共用公式库与 2026-12-08 公式统一

同一个物理关系在三个引擎、三种语言里只有一种做法（`scratch/param-audit/formula-spec.md`）。Python 的唯一实现是 `streamjax/physics/unified_exchange.py`（与 C++ `models/engine/shared/physics/unified_exchange.h`、GLSL `shared/shader/histream/unified_exchange.glsl` 逐式相同；常数在 `[common.param.unified]`，三处由 `models/engine/tests/unified/gen_unified_exchange_vectors.py` 核对，测试向量 `unified_exchange_vectors.txt`）。传入 jax 数组时用 `jax.numpy`，否则 numpy。各 `variant` 只保留几何与离散上真正不同的部分：

| 关系（规范） | 各引擎现在的做法 | StreamJAX 位置 |
|---|---|---|
| 稳定度（§1.1、§1.23） | Paulson/Dyer，ζ 夹 [−5, 1]；三引擎缺省开 MOST；VoxelEB 显式关 MOST 的旧工程只换 1/L 来源（XML 的 L），ψ 相同 | `aero/stability.py` |
| 粗糙子层、冠顶 Kh（§1.2） | Garratt φ*（st 原式），fe/ve 的 φH 中点积分删除 | `aero/resistance.py canopy_core` |
| 阵风（§1.3） | U_eff = hypot(max(U, 0.05), w*)，Deardorff w*（zi = 1000 m，场景平均 H）；Kondo–Ishida 地面自由对流删除；城市街谷同一个 w* | `aero/resistance.gust`；fe `solve/facet_coupling.py`（w* 随 1/L 迭代，精确模式作为第三组未知量）、ve `solve/voxel_time_march.py`、st `solve/stream_node_balance.py` |
| kB⁻¹（§1.4） | 裸土 / 冰雪 Yang 2008，不透水 Kanda 2007，水面 Brutsaert 光滑面（可为负，z0h ≤ 0.01 m）；`heat_roughness_kb > 0` 为显式覆盖；st 按地类 `ground.surface` 选方案（`StreamSurface.heat_roughness_scheme`）；LAI < 0.5 的 smoothstep 过渡三引擎相同 | `aero/resistance.bare_heat_roughness_kb` |
| 整体阻抗（§1.5） | `ue.bulk_resistance`；fe/ve 裸地 z = max(z_ref, 2)、d = 0、z0 = 0.01 | `aero/resistance.py`、`aero/voxel.py` |
| 城市形态（§1.6） | Macdonald 1998 d、z0（λp 缺省 0.3，λf 缺省 λp），屋顶风对数廓线，Masson 街谷风 | `aero/urban_canyon.py`、`aero/voxel.py` |
| 固体外表面（§1.7） | DOE-2（TARP h_n + 强迫项，R_f：一般 1.52、玻璃 1.00、金属 1.11，风向未知取迎/背风平均）；路面对数律 + Kanda | `aero/resistance.forced_object` / `doe2`、`solve/node_balance.py`（`ObjectEnv.roughness`、`cos_tilt`） |
| 枝干（§1.8） | Churchill–Bernstein 圆柱（D 缺省 0.1 m） | `aero/voxel.py` |
| 叶边界层、阻抗网络（§1.9、§1.10） | 70√(w/u)；地面面积串联网络，删除 SCOPE 的 (LAI+1)；fe 每片叶 LAI·above + 70√(w/u)，ve 每面再 ×2，st 按地面面积 | `aero/resistance.py`、`aero/voxel.py` |
| 长波（§1.11） | 缺测 L↓：有水汽压 Prata 1996，否则 Swinbank；T_sky = (L↓/σ)^¼ 与能量平衡同一值；RT 模式用户 skyTemperature；fe 固定 250 K 回退删除 | `forcing/sky_longwave.py`、`solve/facet_forward.py`、`io/histream_voxel_eb.py` |
| 湿土反射率（§1.12） | SCOPE soilwat（`[common.param.bsm]`） | `optics/soil.py` |
| Ball–Berry（§1.13） | 叶面湿度 / 叶面 CO₂ 自洽，对 Ci 二分（40 次、1e-6 ppm，库缺省）；ve Ca 用局地 CO₂ | `leaf/photosynthesis.ball_berry` |
| 土壤表面阻抗（§1.14）、凝露（§1.15） | Sellers 1992（材质 `rssMethod = "constant"` 可选），删除 θ < 0.03 干土截断；凝露时绕过表面 / 气孔阻抗 | `flux/soil_resistance.py`、`flux/latent.py` |
| 土壤热物性（§1.16）、土柱（§1.17） | Johansen（水热容 4.186e6，材质 `thermalMethod = "constant"` 可选）；1 cm × 1.3 到 3 m、零通量底 | `storage/soil.py`、`io/histream_facet_eb.py`、`io/histream_voxel_eb.py` |
| 墙体室内边界（§1.18） | Robin，h_in = 7.69 | `storage/wall.py` |
| 水面（§1.19） | 对数律 + Charnock z0m + Brutsaert kB⁻¹（fe、ve）；ψ 用所在柱（fe）/ 场景（ve）的 1/L | `aero/resistance.water_resistance` |
| Hapke 热红外粗糙度（§1.22） | K = 1.0 | `defaults.toml` |

收尾（unify-pyf3）补齐的几处（与引擎同式）：

- fe 非叶物体的 V：参考有效风 U_eff 按所在柱 d、z0 与 1/L 的对数廓线换到面心离地高度（`aero/resistance.facet_column_profile` / `object_wind`，`solve/facet_coupling.column_object_winds`，`ColumnBoundary.facet_height_above_ground`）；水面 V = U_eff，ψ 用柱 1/L（`ObjectEnv.inverse_l`）。
- fe 城市街谷：只有一个场景 w*（全部面元显热 / 场景占地面积），先并入参考风再求屋顶风、U_can、outlet、路面；冠层柱 aero 与物体风也用它；墙/屋面按各面元 DOE-2（V = U_can / 屋顶风），街谷气温用各墙面元自己的 g_i（`solve/facet_canyon.py`）。
- ve 城市行道树：公共路径为动量型城市整体阻抗（kB⁻¹ = 0，植被公共路径不含 kB⁻¹，同 st 冠层网络），每片叶 LAI·above + 70√(w/u_leaf)，每面 ×2，u_leaf 为体元高度处的城市廓线风；ve 固体：面心局地风（冠内指数 / 冠上对数 / 裸地对数 / 流场贴面风 / 城市廓线、街谷墙 U_can、屋面屋顶风），DOE-2 按每个受光/阴影状态的 ΔT 求 h 与斜率，R_f 按 thermalClass（船体 1.11），乘 max(convectiveScale, 0.1)（`aero/voxel.py`、`solve/voxel_node.py`、`VoxelAeroOptions.height_above_ground`）。
- ve 土壤 Johansen：λ、c·ρ 按局部含水量求（`storage/voxel_history.prepare_history(johansen=...)`、`VoxelGroup.johansen`）。

stream-growth 不依赖 StreamJAX，包内 `atmosphere.py` 有与引擎同式的 Tetens 与 NOAA / Spencer 级数（规范 §1.21，见 `docs/python-tasks.md` 3.6）。

## 5. 注册表

字段定义在注册表文件头。几条约束由校验脚本强制：`(id, 变体)` 唯一；同一 ID 的 `kind`、`diff` 一致；`jax=done` 必须至少有一个验证级别；`K`/`D`/`X` 路线不能排在 P0–P3；两份旧文档的 132 个旧编号除 SB5、EX4 外都必须有去处。

## 6. 实现路线

原生引擎、JAX 物理实现和代理可独立存在。注册表的 `route` 记录当前工作路线，`jax` 记录 JAX 代码覆盖，`verify` 单列验证。已有代理或原生导出可继续作为独立入口、固定几何输入或对照。

| 路线 | 含义 | 适用 | 要求 |
|---|---|---|---|
| `J` | JAX 物理重构 | 公式、隐式求解、几何追踪和成像 | 数值与梯度对照分别记录 V2 和 V3 |
| `D` | 从引擎导出为数据 | 只依赖结构的几何量（可见性图、日照比例） | 每个场景导出一次；对结构参数没有梯度 |
| `N` | 神经代理 | 需要低成本预测的模块 | 学习引擎输出、提供误差协方差，适用范围由训练和评估确定 |
| `K` | 原生引擎 | 当前由引擎提供的功能 | |
| `X` | 不做 | 专用场景或未被调用 | |

固定几何可在 JAX 中构建或从原生读取。连续物理参数可沿既定拓扑求导，遮挡和命中切换的梯度边界由各模块说明。

## 7. 验证阶梯

| 级别 | 对照对象 | 建议阈值 |
|---|---|---|
| V1 | 自洽或独立参考：守恒、解析解、极限情形、上游实现（TiRT、SCOPE、Octave） | 视情形 |
| V2 | 引擎自己的代码，固定输入；参考带哈希，引擎源码一变测试就失败 | 双精度对双精度 ≤1e-12 相对；对 float32 引擎 ≤1e-5 相对，否则说明来源 |
| V3 | 梯度：自动微分对中心差分 | ≤1e-5 相对；kink、死区、钳位在模块说明里列出，不计入 |
| V4 | 引擎闭环：从真实 `stream-engine.exe` / `stream-engine.exe` 运行导出切口量，单元级对比 | 不超过引擎自身停止误差（如 FacetEB 叶片 rs 的 1.3% 台阶、0.01 K 温度容差） |
| V5 | 跨引擎：同一输入下 `fe`/`ve`/`st` 变体的差异 | 不要求相等；每项差异归因到差异表 |
| V6 | 观测：站点、UAV、卫星 | RMSE 与偏差 |

级别不必按顺序取得，注册表记录已通过的集合。引擎源码变化导致参考哈希测试失败时，对应行撤销 V2、V4，重核后恢复。

## 8. 单个模块的工作流程

1. **登记**：在注册表加行（ID、变体、legacy、source、route、phase），跑校验脚本。
2. **读源码，写说明**：`docs/modules/<域>.md` 一节，写公式、输入输出与面积口径、分支与 kink、与其他变体的差异。
3. **写参考**：`ref/<变体>/…`。
4. **实现**：公开函数 + 变体私有函数，数值从引擎设置取；新出现的常数、阈值先写进 `settings/defaults.toml`（带源码位置），再在代码里用。
5. **测试**：V1（有条件时）、V2、V3。
6. **更新注册表**：`jax`、`verify`，跑校验脚本。
7. **后续**：V4 在所在阶段的闭环里做，V5 在跨引擎报告里做。

**完成** = `jax=done` 且有 V2、V3。现有标 `done` 但只有 V2 的条目（如 MOST、冠层阻抗、土壤柱）按此定义还差 V3；暂不降级，在 P0 补梯度测试。

## 9. 研究流程：误差归因

正向结果和参照不一致时，按这个顺序查：

1. **先分清对谁的误差**。对引擎的误差（代理或 JAX 的问题）和对观测的误差（模型结构的问题）处理方式完全不同；后者必须先排除前者。
2. **对引擎**：沿切口 C1 → C2 → C3 → C4 逐段用引擎导出量替换，找到第一个超出 V4 阈值的切口；切口内再按注册表模块细分。若是代理误差：补采样、用引擎残差平移代理，或把 JAX 闭式段嵌进代理，让它只学非闭式部分。
3. **对观测**：用 JAX 梯度做敏感度与可辨识性；用 V5 的跨引擎差异判断问题是否结构性（`fe`/`ve`/`st` 哪个更接近观测）；最后才改参数化或结构。
4. **梯度另查**：反演用的是梯度，值准不代表梯度准。代理雅可比定期对照 JAX 精确梯度和引擎切线（`solve.implicit_jacobian`）。

V5 的跨引擎差异同时是反演的模型误差先验（`docs/stream-scope.md` B3 的"记录偏差边界"）。

## 10. 阶段计划

当前排期和状态以注册表为准。

| 阶段 | 内容 | 交付与验收 |
|---|---|---|
| **P0 基础** | `core.settings`（已有初版）、`core.variables`、`inv.operator`；包目录骨架；参考切片工具按变体泛化；现有 JAX 文件按第 12 节迁移，并把其中写死的常数改成从设置取 | 迁移后数值逐位不变，现有 134 项测试全过 |
| **P1 STREAM 全链** | 全部 `@st` 闭式模块，以及与之同族的 `leaf.photosynthesis.collatz@ve`、`leaf.depth_decline@ve` | JAX 版"光谱参数、LAI、SMC、Vcmax → 四组分温度 → 亮温/BRF"；V2 对 STREAM C++，V4 对 `stream-engine.exe` 一个示例 |
| **P2 FacetEB 单元闭环** | `solve.node_balance@fe` 覆盖全部单元类别；吸收积分、窗口光学；`energy.comp` + `energy_math.glsl` 原文切片 | V4：`feb_crop` 导出每面元的输入缓冲与报告的温度、通量对比；`implicit_jacobian@fe` 对照 `facetSensitivity` |
| **P3 VoxelEB 闭式** | `@ve` 的阻抗、土壤柱、阳叶分类、牛顿与松弛、通量 | V2 对着色器原文 |
| **P4 辐射与耦合** | FacetEB 可见性图和隐式伴随，VoxelEB 规则网格辐射，场景耦合、稳定度及节点推进 | 准备好的场景可运行 JAX 参数到温度的前向链路 |
| **P5 观测与反演** | 大气、波段响应、地形观测；STREAM 反演与同化移到 `inv.operator` 上；代理接入 | |

**建议 P1 在 P2 之前**，理由：

- STREAM 的辐射链是闭式的（`hom3`），P1 结束就有一条完整可微的"参数 → 亮温"链；三维模式 要到 P4 才有。
- STREAM 物理核已是模板，V2 参考几乎不用写。
- P1 直接修正一个已记录的问题：STREAM 同化的隐式导数冻结了 1/L 与对流阵风，README 记录叶片 dT/dLAI 偏 +40%、Vcmax 梯度偏约 +55%、土壤梯度可能反号。JAX 里把 1/L 与阵风并入未知量做联合隐式微分即可。
- `leaf.photosynthesis.collatz@ve` 与 `@st` 同族，P1 顺带补上 VoxelEB 默认光合。

若 三维模式 优先，P2 可以和 P1 对调；二者只共同依赖 P0。P3 依赖 P1 的 `collatz@ve`。跨引擎 V5 报告从第一个有两个变体完成的模块开始做（候选：`aero.resistance.canopy` 的 `fe` 与 `st`）。

## 11. 体系直接引出的研究问题

| # | 问题 | 依赖的模块与阶段 |
|---|---|---|
| Q1 | 两个引擎同一过程差多少，差异来自哪里 | V5；`aero.resistance.canopy`、`leaf.photosynthesis.collatz`、`storage.soil.*`、`optics.soil.bsm`（2026-12-08 起后三者三引擎同式，差异只剩几何） |
| Q2 | 一维均匀冠层（STREAM）相对三维（三维模式）的结构误差与适用边界 | C2/C3 切口对比：`geometry.exchange@st` 对 三维模式 导出的辐射场；P1 + P4 |
| Q3 | 冻结 1/L 的同化雅可比偏差有多大 | `solve.implicit_jacobian@st` 的 JAX 联合版对 STREAM 现有版；P1 |
| Q4 | 哪些参数能从亮温、BRF、多角度、时间序列中反演 | P1 全链雅可比；已有的光谱可辨识性结果；`python/stream-inv/examples/autograd-demo` 的结论（单组分温度仅靠多波段亮温不可分） |
| Q5 | 引擎求解误差对外部差分与反演的污染 | `mode="engine"` 对 `mode="exact"`；FacetEB 叶片 rs 台阶已量化，推广到 STREAM 联合迭代、VoxelEB 50 次上限 |
| Q6 | 代理放在哪一段最划算 | `N` 路线模块；代理误差协方差对 V5 差异 |

## 12. 实现与求导边界

工程 JSON、栅格、光学表和已确定的可见性或采样结构在主机端准备。配套的 JAX 数组内核接收前向和反演共享的物理输入。保留按引擎区分的时间积分、空气阻抗和历史更新路径，有助于逐项用原生模型定位误差。

| 路径 | 调用约定 |
|---|---|
| FacetEB 辐射 | 固定可见性图。精确模式对收敛解作隐式求导，未收敛通量保留最后一个值并停止对应梯度。引擎模式沿配置的迭代路径传播。 |
| 三角网格与体素追踪 | 固定命中面、遍历顺序和采样分支时，交点或传播长度可按具体内核分段求导。移动网格后需要重建加速结构。遮挡、采样、周期遍历和 LOD 切换有离散边界。 |
| 能量平衡 | 原生 Newton 斜率服务数值迭代。对反演使用的完整算子求导时，以函数说明中的分支、收敛和状态规则为准。历史状态在接受一个节点后推进。 |
| STREAM 观测和反演 | 在确定的分类、有效像元掩码和光谱窗口内传播连续参数的梯度。先按观测算子合成辐亮度，再计算 BT 或 LST。 |

**VoxelRT / VoxelEB 修改记录（2026-12-18）**

体元、像元与方向支持分批并行；VoxelEB 合并标量短波首阶遍历，压缩长波传输表并复用于温度迭代和成像。新增显式传输计划，固定场景换参时可分别复用几何和消光权重。以下设置使用 `ve` 配置，不自动切换设备。

- `param.voxel_rt.map_batch = 2048`：体元或像元的批大小上限，0 表示串行。`map_batch_bytes` 默认 8 GB，用于估算批大小，不限制总显存。环境变量 `STREAMJAX_MAP_BATCH` 可覆盖批大小设置。
- `param.voxel_rt.compact_receivers = true`：工程加载器提供 NumPy 材质索引时，预选有效接收体元，保留追加的建筑面，输出恢复原始索引。JAX 数组或动态拓扑不读回主机。批量估算使用实际射线步数上限；顺序扫描的短波方向按单方向临时量加各方向保留量计费。整批可容纳时直接 `vmap`。
- `param.voxel_rt.direction_batch = -1`：GPU 对 RT 散射、EB 标量短波天空项、长波建表及未命中缓存的长波查询联合分批，批内方向并行、求和保留方向顺序。自动模式最多 64 个方向，按射线容量、波段包、字长及分配器预算缩小接收者批次，目标每批不超过 32768 条射线。CPU 和无显存统计的设备默认逐方向执行；0/1 强制逐方向，正数大于 1 指定方向上限。`map_batch=0` 禁用两个轴的并行。HEX、含场外叶片或周期遍历的 EB 角查询保留原方向循环；方向性短波闭合的逐方向场单独调度，不改变闭合模式。
- `param.voxel_eb_radiation.longwave_cache_bytes = -1`：自动模式在 JAX 追踪时取默认 GPU 分配器 `(bytes_limit - bytes_in_use) / 8`，最多 8 GiB；CPU 或无法查询时取 256 MiB。正数固定表预算，0 禁用。不是物理剩余显存或峰值上限；同一编译产物不随设备负载重算。共享显卡可手动调低预算后重新编译。
- 默认 `voxel_forward` 一次调用内复用长波路径和传输权重，仍按节点更新天空、日照比例和热源。需要最终成像且全场接收行数不超过能量组行数的 125% 时优先尝试用完整索引建表；否则仅缓存能量组，成像重新查询全场。表超出预算则逐次追踪。不裁剪辐射源，不截断 LAD 梯度。缓存和重新追踪的方向归约可能有浮点舍入差异。跨调用复用需要显式传入下述 `transport`。
- `control.ci_loop_unroll = 4`：VoxelEB Collatz 的 Ci 二分先执行两步稳定广播形状，再分组展开 `fori_loop`；设为 0 使用原 Python 展开。迭代上限、容差和隐式求导不变。

- `param.voxel_eb_radiation.longwave_compact = true`：仅压缩 OBJ 叶片代理或生成建筑面的长波表，按几何命中顺序保留事件，包括对 LAD 导数有贡献的零消光事件。容量不足时回退到逐次追踪；设为 `false` 使用未压缩表。

长波表含几何、消光、方向和遮挡关系，不写盘。天况、温度和日照组分随节点重算。标量短波在同一节点内复用天空透过率，每个波段包首阶把未碰撞天空场作为入射场，与直射源合并遍历，后续阶仍按原序累加；不合并波长，不复用长波代理命中规则，不更改方向性闭合。

**固定网格多次正演：显式传输计划。** 单次正演不需要建计划。对同一场景反复换参，使用 `streamjax.radiation.voxel_transport.prepare_voxel_transport(scene, optics, wavelength_nm, ...)`；`VoxelOptics` 为 RT，`VoxelEBOptics` 为 EB，两者接收点规则不同，不能混用。`voxel_rt`、`voxel_radiation`、`voxel_eb_shortwave`、`voxel_eb_longwave`、`voxel_eb_radiation`、`voxel_forward` 均接受 `transport=plan`。EB 工程例：

```python
import jax
import jax.numpy as jnp
from streamjax.io.histream_voxel_eb import (
    prepare_voxel_eb_project, prepare_voxel_eb_transport, run_voxel_eb_project,
)

project = prepare_voxel_eb_project(path)
plan = prepare_voxel_eb_transport(project, fixed_extinction=True)
print(plan.status, plan.nbytes)

@jax.jit
def thermal(scale, transport):
    nodes = tuple(n._replace(light=n.light._replace(sky_longwave=n.light.sky_longwave * scale))
                  for n in project.nodes)
    return run_voxel_eb_project(project._replace(nodes=nodes), transport=transport).march.steps[-1].temperature

for x in (1., 1.02, .98):
    temperatures = jax.block_until_ready(thermal(jnp.float32(x), plan))
```

- `fixed_extinction=False`（默认）：只保存漫射射线穿过的体元、长度、出入位置和截断标记。改变 LAD、介质消光或叶倾角时按当前输入重新计算权重，适合求导。`True` 还尝试保存光学厚度与 EB 全场灰体长波表。改变材质反射/透射光谱、热源、气象仍重算相应源项，不复用上次辐射结果。太阳直射与相机不读取漫射表；EB 末次 RT 成像可另传 `image_options={'transport': rt_plan}`。
- `plan.status` 报告建表结果：`geometry`、`geometry+depth`、`geometry+depth+longwave`，或 `disabled`、`over-budget`、`unsupported-geometry`、`unsupported-grid`、`dynamic-input`。未命中不修改计划。`budget_bytes` 只限制常驻表，省略时沿用长波自动预算；0 关闭跨调用计划，不影响普通正演内部临时缓存。无全局引用，使用完释放调用方持有的对象即可。
- 在 jit 外建立计划；用普通数组参数传计划，不要把数 GiB 的表捕获为闭包常量。几何键包含模式、网格、材料位置、面、遮挡、方向集、步数和精度；失配或几何为 tracer 时自动走常规追踪。光学键失配或相关参数为 tracer 时只复用几何。校验在普通调用或 JAX 追踪时执行，具体数组可能读回主机。已编译函数捕获的工程属于静态常量，换工程请重建闭包，不要原地改写闭包数组。HEX、方向旋转、EB 周期遍历保留常规求解。计划仅缓存传输，改变会影响气动剖面或能量分组的工程参数时仍须同步更新相应工程输入。

手工构造 FacetEB 批次时，输入索引必须是所覆盖面元状态的排列。常用入口
[`pack_facets`](../streamjax/solve/facet_coupling.py) 生成满足该约定的批次。
建筑原生案例的两个节点均使用全日照面；分数日照的温度与长波混合另有解析回归，见
[`test_voxel_faces.py`](../tests/radiation/test_voxel_faces.py)。

现有 JAX 文件的归位：

| 现文件 | 归入 |
|---|---|
| `optics.py` | `optics/tables`、`optics/leaf`（prospect、pigments_extra）、`optics/soil`（bsm、tir） |
| `fluorescence.py` | `optics/leaf`（fluorescence） |
| `leaf.py` | `leaf/photosynthesis`（farquhar、collatz@fe）、`leaf/depth_decline`、`flux/vapor`、`flux/latent` |
| `aero.py` | `aero/stability`（most、inverse_obukhov）、`aero/resistance`（canopy@fe、bulk@fe；free_convection 2026-12-08 删除，见 4.1） |
| `soil.py` | `storage/soil`（column@fe）、`storage/lumped_body` |
| `wall.py` | `storage/wall`、`storage/sunlit_transfer` |
| `surface.py` | `storage/soil`（inertia@fe）、`storage/history`、`flux/water_evap`、`flux/photovoltaic` |
| `leafbalance.py` | `solve/leaf_root`、`solve/stomatal_bisect`、`solve/node_balance`（叶片入口） |

## 13. 维护规则

1. 注册表是状态的唯一来源；其他文档只引用 ID，不复制状态。
2. ID 不复用；改名时在 `note` 写原 ID；`legacy` 列永久保留。
3. 新模块先登记、再写代码；每次改注册表都跑 `tools/check_registry.py`。
4. 差异记号去掉 `?` 必须有 V5 的数值依据。
5. 引擎源码哈希变化时，撤销对应行的 V2、V4。

## 14. 已定与待定

本版按建议定下、可推翻的：

1. 取消 v1 的 `canopy` 域，按 1.2 的三分规则分到 `geometry` 与 `obs`。
2. 公式与迭代分开、数据读取放 `io`。
3. 增加 `hs` 变体标签。
4. 代码形态：公开函数 + 变体私有函数 + 引擎设置（`settings/defaults.toml`，分层 common → hs → 引擎 → 用户 → overrides）+ `mode`。
5. 不改引擎 C++ 源码，映射全部在注册表。
6. 切口上按单元单侧面积。

需要你定的：

1. **P1（STREAM）与 P2（FacetEB）谁先**。我建议 P1 先，理由见第 10 节。
