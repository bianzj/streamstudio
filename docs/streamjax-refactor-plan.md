# StreamJAX 可微重构：设计与实施方案（STREAM 核 + FacetEB）

状态：**设计与方案，未实施**（2026-11-28）。本文只规定做什么、按什么顺序、怎么验收；第 2 节如实记录本轮已经动过的代码，其余各节的内容都还没有执行。
当前开发包位于 [python/stream-jax](../python/stream-jax)（包名 `streamjax`，`diffinv/` 是兼容层）。叶片光谱模块的入口和验证见该目录的 README。下文保留原重构计划和当时的记录。

## 1. 目标、范围与现状

**目标**：把两个引擎里能写成公式或隐式方程的物理核，重写成 JAX 可微模块，满足：值对引擎自己的代码一致（V2）、梯度对中心差分一致（V3）、可批量化到像元 / 面元 / 体元，最终串成「参数 → 状态 → 观测」的可微链，供反演使用。辐射传输追踪、可见性图、LBM、渲染不在范围内（路线 D / N / K，见注册表 `route` 列）。

**本方案的两条线**（用户要求先修问题，再补 STREAM 核和 FacetEB）：

| 线 | 范围 | 起点 |
|---|---|---|
| F 线 FacetEB（`fe`） | `solve.node_balance@fe` 覆盖全部单元类别；吸收积分与窗口光学；V4 闭环；`implicit_jacobian@fe` | fe 45 行中 done 19、part 3（本轮前统计） |
| S 线 STREAM（`st`） | 全部 `@st` 闭式模块，串成「光谱参数、LAI、SMC、Vcmax → 四组分温度 → 亮温 / BRF」 | st 61 行全部 none |

**现状**（来自注册表和 `tools/check_registry.py`，本轮前）：189 行，done 25、part 6（其中 JAX 部分实现 4 行）、none 158；`fe` 19 done、`hs` 5 done、`ve` 1 done、`st` 0。只有 3 行通过 V4（`optics.leaf.prospect@hs`、`optics.soil.bsm@hs`、`optics.soil.tir@hs`）；局部能量平衡全部没有闭环。

**重构的价值要先说清**：STREAM 的物理核已经是模板（`models/stream/physics/dual.h` 的 `Dual<N>`，别名 `Ad`、8 维），正向成像用 `double`，同化用 `Ad` 跑同一份代码，已有精确的前向雅可比。所以 S 线重写 JAX 的收益**不是**「第一次有梯度」，而是：反向模式（参数多、观测多时更省）、GPU 批量、与 stream-engine 在同一框架里联立，以及**修掉同化雅可比的一个已记录缺陷**（冻结 1/L 与对流阵风，见 5.6）。方案据此取舍：能和 stream-engine 共用实现的先共用，真正新写的集中在 hom3 辐射与联合隐式微分。

## 2. 已经做了什么（本轮，如实记录）

> 这一节是事实记录，不是方案。位置都在 `C:\work\streamsim\diffinv`。

**已完成并有测试通过**

| 项 | 内容 | 验证 |
|---|---|---|
| `flux.sensible@fe` | 新建 `streamjax/flux/sensible.py`（`sensible`、`leaf_conductance`）；`solve/node_balance.py` 改为调用它；`ref/energy_ref.cpp` 加 `SENS` 命令（转写 `facetrtcore.cpp:7679-7689`，用引擎的 `kAirCp`）；注册表该行补 `D:` 源与 V2、V3；README 与 `flux/__init__.py` 同步 | `tests/flux/test_sensible.py` 3 项；`tests/flux`、`tests/solve`、`tests/test_compat.py` 合计 100 项通过 |
| 零色素梯度 | `optics/leaf.py::_prospect_hs` 用 `custom_jvp`：原值逐分支不变，切线取在距零点一个 `PIGMENT_FLOOR` 处；`test_leaf.py` 的 strict `xfail` 改成正向测试；README 已知限制 1 与下一步 3 已改 | `tests/optics` 全过（156 项，含 Octave 对照与有限差分）；改测试后 `test_leaf.py` 59 项通过 |

**已写但未验证（草稿，不要当成完成）**

| 项 | 状态 |
|---|---|
| `streamjax/aero/resistance.py::forced_object`（`aero.resistance.forced_object@fe`） | 代码已写，**无测试、无 C++ 参考、注册表未改** |
| `streamjax/optics/longwave.py`（`optics.longwave@fe`：`emissivity`、`emission`） | 同上 |
| `streamjax/radiation/net.py`（`radiation.net@fe`：`net`、`object_net`、`emission_faces`、`slope`） | 同上；`object_net` 是在对照 `energy.comp:123,127,133` 后更正过的（墙板只取外侧，非叶物体乘 `P[24]`） |

**已知的遗留问题（本轮发现，未处理）**

1. `tools/p0_fingerprint.py` 在当前代码上已不能运行（`collatz()` 在 2026-11-28 统一时新增了 `air_density`，工具没跟上）。它的基线是统一之前的数值，统一有意改变了数值，所以「逐位不变」只描述迁移那一次提交。README 已加说明。
2. `check_registry.py` 在改完 `flux.sensible` 一行之后**没有重跑**。
3. 荧光的叶绿素份额 `kchlrel` 仍有自己的 `Kall > 0` 分支，Cab = 0 处梯度为 0（零色素修复没有覆盖它）。
4. 全量测试（`tools/pytest_all.sh`，约 5 分钟）本轮没有跑；只跑了上面列出的子集。
5. 本机 `python` 是应用商店占位程序；测试与脚本一律在 WSL2 里跑（`tools/pytest.sh`、`tools/run.sh`，JAX 0.7.2 + CUDA 12.9）。

## 3. 设计原则（沿用 `unified-modules.md`，这里只列执行时最容易踩的）

1. **一个 ID 一个公开函数**，`variant=` 选实现，每个变体一个私有函数（`_xxx_fe`、`_xxx_st`）；函数体内不写常数、限幅、容差，全部取 `settings/defaults.toml`（`common → hs → fe/ve` 或 `common → st` 分层）。新常数先进 toml（带源码位置），再进代码。
2. **公式与迭代分开**：求根、阻尼、不动点放 `solve`。求解类模块有两种 `mode`：`"engine"` 复刻引擎迭代与容差（用于对照和误差归因），`"exact"` 求到机器精度并用隐函数求导（用于梯度）。已有先例：FacetEB 叶片 rs 只能取约 1.3 % 间隔的值，引擎有限差分在小步长下恒为 0（README「Two modes」一节）。
3. **面积口径只在适配函数里换算**：切口上的量一律按单元单侧面积；`fe` 面元面积（两侧相加）、`ve` 单侧乘 2、`st` 地面面积（入射乘 LAI、发射乘 2·LAI）。口径换算单独测试。
4. **验证阶梯**：完成 = `jax=done` 且有 V2 与 V3。V2 的参考必须是引擎自己的代码，并带源文件哈希（引擎一改测试就失败）；转写式参考（如 `PV`、`WATER`、`SENS`）要在注释里写源行号，并在注册表 `note` 里注明是转写。
5. **kink、死区、钳位**在模块说明里列出，不计入 V3 阈值（例：MOST 在 1/L = 0 的斜率跳变、Ball-Berry 死区、叶温根被钳在 [175, 380] K 外）。
6. **不改引擎 C++**（`unified-modules.md` 第 14 节已定）。凡是需要引擎导出新量的地方，在第 8 节列为「需要你定」。
7. **数值精度**：引擎在 float32，JAX 默认 float64；对 float32 引擎的 V2 阈值是 ≤ 1e-5 相对，达不到要写明来源（如 C++ 在 float 里做 `es − e`）。

## 4. 阶段总览与顺序

```
A 收尾 ──> F1 单元内闭式件 ─> F2 全单元类别 node_balance ─> F3 forcing/吸收 ─> F4 隐式雅可比 + V4 闭环
      └─> S0 探路 ─> S1 与 hs 同构的快赢 ─> S2 光学/几何/hom3 辐射 ─> S3 能量平衡 ─> S4 联合隐式微分 ─> S5 观测链 + V4
                     (S1 与 F1 共享实现，先做)
```

**建议的执行顺序**：A → F1 与 S0 并行 → S1 → F2 → S2 → S3 → S4 → F3 → F4 → S5。理由：F1 已有草稿，S1 的 9 行「同」可以直接复用现成实现，二者都是低风险快赢；F2 要在 F1 之上组装；S2 是 S 线最大块，放在快赢之后；联合隐式微分（S4）依赖 S3 的完整平衡；F4 的 V4 需要引擎导出面元缓冲，决策点在第 8 节，先不阻塞别的工作。

每个批次默认 **3 到 5 个相关模块**，做到「代码 + 测试 + 注册表 + `check_registry`」再回头确认，不在批次中间叠加新批次。

## 5. 方案

### 5.1 阶段 A：收尾（先于一切新模块）

| 编号 | 事项 | 做法 | 验收 |
|---|---|---|---|
| A1 | 重跑校验 | WSL 里 `python3 tools/check_registry.py` | 输出 `OK`，统计里 `fe done` 数不变（sensible 本来就记为 done，改的是证据列） |
| A2 | 处理草稿 | 对 `forced_object`、`optics.longwave`、`radiation.net` 要么走完 F1 的完整流程，要么撤回；不允许留在树里不进注册表 | 无「代码在、注册表没有」的模块；`tests/` 无对应用例的公开函数为 0 |
| A3 | `p0_fingerprint.py` | 建议**退役**：移到 `tools/legacy/` 并在 README 标明；改用「当前树为基线的回归指纹」（P1/P2 每个批次结束时对新旧代码跑一次，只用于逐位确认**不该变的**函数没变） | README 与注册表不再引用一个跑不起来的工具 |
| A4 | 荧光 `kchlrel` | 同零色素修复的办法：在 `_prospect_hs` 的 jvp 路径里一并给出 `kchlrel` 的单侧切线；或在文档里写明「荧光在 Cab = 0 处梯度为 0」 | 二选一并有测试，README 已知限制与之一致 |
| A5 | 全量回归 | `tools/pytest_all.sh`（约 5 分钟，日志在 `out/pytest_all.log`） | 全过；记录用例数写进 README 的测试行 |
| A6 | 能量平衡 V4 的可行性评估 | 只读：核对引擎已有输出（`energy_output.h`、`faceteb_run.json`、`process/*.bin`）能否重建 `I[]/P[]/F[]` 的输入；若不能，列出缺哪些量 | 一页结论，进第 8 节决策 |

### 5.2 F 线：FacetEB 单元闭环

引擎里的对应物是 `shader/faceteb/energy.comp`（GPU，按面元一个线程）与 `facetrtcore.cpp` 的 CPU 路径，二者算同一变体。`energy.comp` 的结构是后续拆分的依据：

| 行段 | 内容 | 模块 ID |
|---|---|---|
| 79-87 | phase 2：长波光学，ε、发射 | `optics.longwave@fe` |
| 111-118 | 各侧净辐射 | `radiation.net@fe` |
| 122-133 | 物体：合并两侧，墙板取外侧，非叶乘 `P[24]`，热源 `P[23]` | `radiation.net@fe`（`object_net`）、`solve.node_balance@fe` |
| 136 | 非叶物体显热导度 | `aero.resistance.forced_object@fe` |
| 142-147 | 浸没 / 城市实体 / 屋顶 / 街谷墙的导度与参照温度覆盖 | 适配器输入，不单列模块 |
| 148-149、150-196 | 显热、储热、光伏、水面潜热、叶片耦合 | `flux.sensible`、`storage.*`、`flux.photovoltaic`、`flux.water_evap`、已有 `solve.node_balance.leaf` |
| 199-224 | 地面侧：自由对流、街道覆盖、潜热、土壤储热 | `aero.resistance.free_convection`、`flux.latent`、`storage.soil.ratio` / `inertia` / `column` |
| 95-109、227-235 | 牛顿步、残差与响应、能量违例统计 | `solve.newton_step@fe`、`solve.relaxation@fe` |

**F1 批次（单元内闭式件，5 个模块）**

| 模块 | 函数 | V2 参考 | V3 | 备注 |
|---|---|---|---|---|
| `optics.longwave@fe` | `emissivity`、`emission` | `energy_ref.cpp` 新增 `LWOPT` 转写 `energy.comp:81-87` | 对 `rho`、`tau`、两个温度的梯度；`clip` 外为 0 斜率，列为 kink | 草稿已有 |
| `radiation.net@fe` | `net`、`object_net`、`emission_faces`、`slope` | 新增 `NET` 转写 `:111-118` 与 `:97-99` | 同上 | 草稿已有；`T` 在 `pow(T, 3)` 里不钳位，与引擎一致 |
| `aero.resistance.forced_object@fe` | `forced_object` | 新增 `FORCED` 转写 `:136` | 对风速（含 `wind_min = 0.1` 下的零斜率）| 草稿已有；VoxelEB 的 `8.3 + 4.1 U` 形式留给 P3 |
| `storage.soil.ratio@fe` | `ratio`：`G = 0.35·Rn`，斜率 0 | 解析（公式即定义）；与 `energy.comp:223` 对照 | 平凡 | 系数取 `param.soil.ratio` |
| `solve.newton_step@fe` | `newton_step`、`residual`、`response` | 新增 `NEWT` 转写 `:97-103` | 值上有限差分；`clip` 处记 kink | 松弛只作用于非叶；叶片步长由叶片解给出 |

**F2 批次：`solve.node_balance@fe` 覆盖全部单元类别**（现状只有叶片入口）

- 新增三个入口：`ground`（地面侧）、`shell`（薄壳、水面、光伏、船体等非叶物体）、`wall`（墙板，外侧净辐射 + 导热斜率与偏移）。组装顺序按 `energy.comp` 的步骤 3 到 6，输出 `F[0..11]` 对应的命名字段（净辐射、显热、导度、潜热、潜热斜率、储热、储热斜率、光伏、光伏斜率、牛顿步、失配、热源）。
- **批量化**：面元的类别是静态数据。做法是主机端按类别分组，每组调用对应入口再散回，而不是在一个函数里对所有分支做 `jnp.where`（那样每个面元付所有分支的代价，也让 NaN 保护更难）。
- 引擎的城市 / 浸没覆盖（`P[30]`、`P[31]`、`pc.canyonSurface`、`pc.canyonAir`）作为输入传入，不在 JAX 里复刻街谷模型（`aero.urban_canyon` 是 P2 的另一个模块，单独排）。
- V2：按类别构造随机面元，C++ 参考把 `energyphysics.h` 里已有的函数与 `energy.comp` 转写串起来（`ref/energy_ref.cpp` 新增 `NODE_GROUND`、`NODE_SHELL`、`NODE_WALL`）。验收：F 槽位逐项相对误差 ≤ 1e-5（float 转写处例外并写明）。
- V3：对 `Vcmax`、`m`、`rss`、`λ_soil`、`scale` 等用 `mode="exact"` 的隐函数导数对中心差分；`engine` 模式只用于值对照。

**F3 批次（强迫与吸收）**

| 模块 | 说明 |
|---|---|
| `forcing.air_state@fe` | 湿空气密度 ρ = p(1 − 0.378 e/p)/(287.05 T)（2026-11-28 统一后的形式），气温限幅 [220, 340]；源 `facetrtcore.cpp:7380-7397` |
| `forcing.sky_longwave@fe` | 下行长波缺测代换（天空等效温度黑体）；源 `:7372-7390` |
| `radiation.shortwave.absorption@fe` | PAR 光子乘 λ/119.626565638697（CODATA 2018）；源 `:7336-7358` |
| `storage.water_layer@fe` | 水体混合层储热，注册表标「未细读」，**先读源码写说明再开工** |
| `aero.urban_canyon@hs` | Masson 2000；独立批次，不与上面混做 |

**F4：隐式雅可比与 V4 闭环**

- `solve.implicit_jacobian@fe`：对应引擎已实现的 G2a（`docs/differentiable-inversion-and-surrogate.md`：收敛点切线敏感度，4 个参数 `leaf.vcmax`、`leaf.ballBerrySlope`、`ground.surfaceResistance`、`ground.thermalConductivity`，两侧各 24 次热启动迭代，`h = 0.05`）。JAX 版在**同样的冻结条件**（辐射场、可见性图、气象不重算）下对收敛点做隐函数微分 `dT/dθ = −(∂R/∂T)⁻¹ ∂R/∂θ`，与 G2a 逐面元对比。该文档记录的局限（节点间热历史冻结、1/L 冻结）要原样复现后再比，否则差异无法归因。
- **V4**：从真实 `stream-engine.exe` 的 `feb_crop` 运行取每面元输入（吸收短波、入射长波、气象、阻抗输入）和输出（T、各通量），喂给 JAX 的 `node_balance`，单元级对比。阈值不超过引擎自身停止误差（叶片 rs 的 1.3 % 台阶、0.01 K 温度容差）。能否取得输入见 A6 与第 8 节。

### 5.3 S 线：STREAM 核

**S0 探路（只读 + 一个小编译试验，先于任何实现）**

1. 逐个读 `models/stream/physics/*.h/.cpp`（共约 25 个文件），确认哪些是模板（`canopy`、`radiosity`、`soil_emissivity`、`shortwave`、`energy` 按 `dual.h` 头注释是），哪些不是（`spa.cpp`、`optics.cpp` 的 `float` 路径、`heat_conduction.cpp` 需确认）。
2. 试编译：能否在 WSL 里用 `g++` 单独编译 `physics/*.cpp` 成静态库，并 `#include` 模板头文件用 `double` 与 `Ad` 实例化？这决定 V2 与 V3 的参考怎么建（见下）。**这一步目前没有验证**，结果决定 S 线工作量。
3. 登记 STREAM 引擎源文件的 SHA-256 清单（沿用 `build_energy_ref.py` 的做法），任一变化使对应行的 V2、V4 失效。

**参考的建法**（`unified-modules.md` 第 4 节已写：STREAM 的物理核本身是模板，直接 `#include` 并用 `double` 实例化，不需要切片）：新建 `ref/st/stream_ref.cpp`，命令行协议与 `energy_ref.cpp` 相同（一行一个用例，输出浮点数）。**V3 的第二种参考**：同一份 C++ 用 `Ad` 实例化，直接得到引擎自己的精确前向雅可比，可以和 JAX 自动微分逐列对比（比有限差分更严）。

**S1 批次：与 `hs` 同构的快赢（注册表 diff 列为「同」的 `st` 行，9 个）**

| 模块 | `st` 与 `hs` 的差别（来自注册表 note） | 做法 |
|---|---|---|
| `optics.tables@st`、`optics.leaf.prospect@st` | 同一份 optipar，STREAM 为 float | 共用实现，`variant="st"` 通过设置；V2 对 STREAM C++ |
| `optics.soil.tir@st` | STREAM 作用于发射率，stream-engine 作用于反射率，权重公式一致 | 共用权重函数，两个薄适配 |
| `flux.vapor@st` | 不钳位；单元温度本就在限幅内，等价 | 共用 |
| `storage.soil.ratio@st` | `f = 0.35`，牛顿斜率 `−f·4εσT³`（fe 为 0） | 共用，斜率差异进设置或适配 |
| `obs.planck@st` | 常数同（CODATA 2018），仅数值实现不同 | 共用公式；V2 对 `brightness.h` |
| `optics.longwave@st`、`radiation.net@st` | 面积口径不同：`st` 按地面面积，叶片入射乘 LAI，发射乘 2·LAI | **口径适配函数单独写、单独测**，核心公式共用 |
| `aero.stability.inverse_obukhov@st` | 只用场景显热；注册表记为「同?」（待验证） | 先做 V5（fe 与 st 同输入对比），再决定是否去掉 `?` |

这一批的验收：`optics.*@st` 的 V2 阈值与 `hs` 一致（对 float32 引擎 ≤ 1e-5）；`radiation.net@st` 在 LAI → 0 与大 LAI 极限下与 `fe` 的结果满足面积换算关系。

**S2 批次：forcing、几何与 hom3 辐射（S 线最大块，拆成三个子批次，每个 3 到 5 个模块）**

| 子批次 | 模块 | 要点 |
|---|---|---|
| S2a 强迫 | `forcing.shortwave_split@st`、`forcing.spectral_bins@st`、`forcing.air_state@st`、`forcing.terrain_profile@st`、`forcing.sky_longwave@st` | Erbs 部分已与 hs 统一（太阳常数 1367、Spencer、cos SZA < 0.0175 全漫射），但 `st` 多一个 Meinel 晴空 DNI 上限与缺省 0.2，所以记为「构」；太阳位置（`spa.cpp`）是输入，路线 K，不重写 |
| S2b 光学与几何 | `optics.soil.bsm@st`、`optics.material.resolve@st`、`optics.window_average@st`、`geometry.leaf_angle@st`、`geometry.sunlit_fraction@st` | `bsm@st` 是 SCOPE soilwat（k = 0..6 Poisson），与 `hs` 的一致性**未测**，先做 V5 再决定共用与否；球面叶倾角 G = 0.5 |
| S2c hom3 辐射 | `geometry.exchange@st`（3 节点 5 状态，X(τ) = 1 − 2E3(τ)）、`radiation.shortwave.transfer@st`、`radiation.shortwave.absorption@st`、`radiation.longwave.transfer@st`、`geometry.view_fractions@st`、`geometry.single_scatter@st` | 这是 S 线里唯一真正新写的辐射部分；`radiosity.cpp` 459 行、`canopy.cpp` 203 行；`E3` 需要自己的 JAX 实现（可复用 `optics.leaf.e1` 的 `custom_jvp` 写法，递推 `E3 = (e^−x − x E2)/2`、`E2 = e^−x − x E1`） |

V2 参考：`radiosity.h` / `canopy.h` 的模板实例化；V3 参考：同一份用 `Ad` 实例化。验收：四组分吸收、观测方向四组分比例、一次散射系数 `ks, ko, sob, sof` 逐项 ≤ 1e-12 相对（STREAM 是 double 模板，应能做到比 hs 严得多）。

**S3 批次：能量平衡（`st` 的 `solve.node_balance`，四组分）**

按依赖顺序（每行一个小批次，3 到 5 个模块）：

1. 阻抗：`aero.stability.most@st`（稳定侧 `−5·z·min(1/L, 1/zref)`）、`aero.resistance.bulk@st`（kB⁻¹，LAI < 0.5 smoothstep 过渡）、`aero.resistance.canopy@st`、`aero.resistance.gust@st`（边界层 1000 m 假设）、`flux.soil_resistance@st`。`canopy@st` 与 `fe` 的差异（`cd = 0.2` 三引擎已统一、每段 ≤ 400）可作第一份 **V5 跨引擎报告**。
2. 叶片：`leaf.photosynthesis.collatz@st`（与 `@ve` 同族，`max(gs, g0)`，阻抗 ρ/(Mair·1e-3)/gs）；`leaf.depth_decline@ve` 顺带（`unified-modules.md` P1 的约定）。
3. 通量与储热：`flux.latent@st`、`flux.sensible@st`（`energy.cpp:484-496`）、`storage.soil.inertia@st`（7 h 窗口，无更早记忆）、`storage.soil.column@st`（16 节点到 2 m，下边界零通量）、`storage.soil.thermal_props@st`（Johansen，**启用条件注册表标「未查」，先查**）、`storage.history@st`。
4. 求解：`solve.newton_step@st`（阻尼 0.8、±5 K、[175, 380]）、`solve.relaxation@st`（1/L 自适应松弛：0.5 起、最小 0.02、变号 ×0.5、同号 ×1.1）、`solve.temperature_cap@st`（冰雪 273.15 K 与融化热汇，**kink**）、`solve.node_balance@st`（四组分）。

`mode="engine"` 必须复刻上面这些阻尼与自适应松弛、括号回退（`bracket_budget_factor = 4`）；`mode="exact"` 用隐函数求导，不带回退。二者之差就是 STREAM 求解器自身的误差（注册表研究问题 Q5：引擎求解误差对外部差分与反演的污染，对 FacetEB 已量化过，STREAM 联合迭代尚未）。

**S4：`solve.implicit_jacobian@st` 与联合隐式微分（S 线的核心价值点）**

问题（`unified-modules.md` 第 10 节引 README 的记录）：STREAM 同化的隐式导数冻结了 1/L 与对流阵风，记录的后果是叶片 dT/dLAI 偏 +40 %、Vcmax 梯度偏约 +55 %、土壤梯度可能反号。

设计：把外层未知量并入联合方程。未知量 `u = (Tss, Tsh, Tcs, Tch, 1/L, w*)`（6 维），方程

```
F(u, θ) = [ R_i(T, 1/L, w*; θ),  i = 1..4      四组分能量残差
            1/L − g_L(T, w*; θ),               Obukhov 长度的不动点
            w*  − g_w(T, 1/L; θ) ]  = 0        对流阵风的不动点
```

则 `du/dθ = −(∂F/∂u)⁻¹ ∂F/∂θ`。JAX 里：`∂F/∂u` 用 `jax.jacfwd`（6×6，很小），线性求解用 `jnp.linalg.solve`，包在 `jax.custom_vjp`（反向）与 `custom_jvp`（前向）里，前向求解仍用 `mode="exact"` 的迭代。**两种模式并存**：`frozen=True` 复刻引擎现有的冻结版本（用于量化 Q3），`frozen=False` 为联合版本（新）。

验收：
- `frozen=True` 与 STREAM 的 `Ad` 雅可比（`energy.cpp:619-659` 的准牛顿）一致到引擎精度；
- `frozen=False` 对中心差分（`mode="exact"` 前向，步长按 5.1 里的 rs 台阶教训选）≤ 1e-5；
- 在 README 记录的几组情形（叶片 dT/dLAI、Vcmax、土壤）上给出两个版本的偏差表，回答 Q3「冻结 1/L 的同化雅可比偏差有多大」。

**S5：观测链与端到端**

`obs.planck@st`（S1 已做）、`obs.thermal@st`（L = Σw·B(T) + (1 − Σw)·B(T_sky)）、`obs.thermal.multiple_scatter@st`、`obs.optical@st`（BRF，一次散射 + hom3 多次散射）、`obs.optical.multiple_scatter@st`、`obs.reflected_sky@st`、`obs.band_response@st`（热红外只用中心波长）。`inv.operator`（`*` 变体，P0 遗留）在这里定接口：参数说明、`forward`、可选 `jacobian`、梯度性质声明。

**端到端验收（V4）**：「光谱参数、LAI、SMC、Vcmax → 四组分温度 → 亮温 / BRF」一条链，在 `tests/` 里选一个 STREAM 示例工程（沿用 AGENTS.md 的 `NNN-名称` 案例编号约定，不新建独立目录），对 `stream-engine.exe` 的输出逐像元比较。`stream-engine.exe` 是否可由测试驱动，S0 阶段一并确认。

### 5.4 模块清单与阶段的映射（便于对注册表）

| 阶段 | 注册表行（ID@变体） |
|---|---|
| F1 | `optics.longwave@fe`、`radiation.net@fe`、`aero.resistance.forced_object@fe`、`storage.soil.ratio@fe`、`solve.newton_step@fe` |
| F2 | `solve.node_balance@fe`（part → done）、`solve.relaxation@fe` |
| F3 | `forcing.air_state@fe`、`forcing.sky_longwave@fe`、`radiation.shortwave.absorption@fe`、`storage.water_layer@fe`、`aero.urban_canyon@hs` |
| F4 | `solve.implicit_jacobian@fe`；V4 加到 F1、F2 的行上 |
| S1 | 见上表 9 行 |
| S2 | `forcing.*@st`（5）、`optics.soil.bsm@st`、`optics.material.resolve@st`、`optics.window_average@st`、`geometry.*@st`（5）、`radiation.*@st`（4） |
| S3 | `aero.*@st`（5）、`leaf.photosynthesis.collatz@st`、`flux.*@st`（含 `soil_resistance`）、`storage.*@st`（5）、`solve.*@st`（5） |
| S4 | `solve.implicit_jacobian@st`、`solve.stability@st` |
| S5 | `obs.*@st`（8）、`inv.operator@*`、`inv.errors@st` |

## 6. 每个模块的完成清单（照抄 `unified-modules.md` 第 8 节，加上本轮的教训）

1. 注册表**先登记**（ID、变体、legacy、source、route、phase），`check_registry.py` 通过。
2. 读源码，在 `docs/modules/<域>.md` 写一节：公式、输入输出与面积口径、分支与 kink、与其他变体的差异。**注意：该目录在 `diffinv/docs/` 里目前还不存在**，第一次需要建。
3. 写参考（`ref/<变体>/<域>_<过程>.*`，带源文件哈希）。
4. 实现：公开函数 + 变体私有函数，数值从设置取。
5. 测试 V1（有条件时）、V2、V3；kink 单独列用例。
6. 更新注册表的 `jax` 与 `verify`，重跑 `check_registry`。
7. 把统计数字更新到 README，**不要在文档里复制状态**（注册表是唯一来源）。
8. 本轮教训：写完公开函数不进注册表、不写测试，等于没做；README 的「Verified results」只记已跑过的结果，不记计划。

## 7. 风险与对策

| 风险 | 影响 | 对策 |
|---|---|---|
| STREAM 物理核在 WSL 里不能单独编译（依赖 `spa.cpp` 等） | V2 与 V3 参考建不起来，S 线工作量翻倍 | S0 先做编译试验；退路：只抽模板头文件，或按 `build_energy_ref.py` 的办法切片 |
| STREAM 已有前向 `Ad` 梯度，JAX 版收益被质疑 | 方案被认为重复 | 第 1 节已说明价值（反向模式、批量、联合隐式微分、与 stream-engine 联立）；S4 的缺陷修复是最强理由，**S4 排在 S3 之后但不应被无限推迟** |
| `hs` 与 `st` 标「同」的模块实际不同（常数已统一，但数值实现、边界处理未必） | 共用实现后 V2 在 `st` 上失败 | 每个「同」都要各自做 V2 才能定为同（`unified-modules.md` 差异记号表）；失败就拆成 `构` |
| 面积口径换算出错（LAI、2·LAI、单侧） | 能量平衡整体偏差，且不易定位 | 口径适配函数单独写单独测，极限情形（LAI → 0、大 LAI）与 `fe` 对照 |
| float32 引擎与 float64 JAX 的差异被误判为 bug | 浪费调试时间 | V2 阈值按引擎精度设；超出时先看 C++ 参考是否在 float 里做了抵消（如 `es − e`） |
| 引擎源码变化使参考失效 | 测试突然失败 | 哈希守卫已是既有做法；失败时对应行撤销 V2、V4，重核后恢复（`unified-modules.md` 第 13 节） |
| XLA 显存（雅可比输出 `n × bands × params`） | 大批量 OOM | 分块；对 S 线先用较小批量；README 已记录 200 k float64 叶片在 116 GB 上失败 |
| 全量测试 5 分钟，批次内反复跑拖慢节奏 | 开发效率 | 批次内只跑受影响域（`tools/pytest.sh tests/<域>`），批次结束再跑全量 |
| JAX 版本：0.12.1 在本环境 `cuMemAlloc` 失败 | 环境被误升级 | 固定 0.7.2 + CUDA 12.9（README 环境一节），不升级 |
| 本轮留下的未验证草稿 | 树里有无测试的公开函数 | A2 先处理 |

## 8. 需要你确认的决定

1. **F4 的 V4 能不能要求引擎导出每面元的输入缓冲？** 不改 C++ 是已定原则；如果现有输出（A6 评估）不够重建 `I[]/P[]`，需要在引擎里加一个类似 `STREAM_ENGINE_FACET_DUMP_GRAPH` 的调试导出环境变量。这要你同意，我不会自行改引擎。
2. **STREAM 的 V4 用哪个示例工程？** 建议 `tests/` 里已有的 STREAM 案例之一；请指定编号，或授权我从中挑一个最小的。
3. **S 线与 F 线的并行度**：第 4 节建议 F1 与 S0 并行、之后 S1 优先。若你希望先把 F 线做到 V4 再动 S 线，顺序可以对调（`unified-modules.md` 第 10 节说过二者只共同依赖 P0）。
4. **`diffinv/` 包名与兼容层**：`unified-modules.md` 第 14 节遗留的问题（名字不再贴切）。本方案不改名；新模块一律进 `streamjax/`，兼容层不再新增。
5. **`p0_fingerprint.py` 退役**（A3）：同意即执行。

## 9. 验收总表

| 里程碑 | 完成的标志 |
|---|---|
| A 收尾 | `check_registry` 为 OK；全量测试全过；无无测试的公开函数；README 与代码一致 |
| F1 | 5 行 `jax=done`，各有 V2、V3；`energy_ref.cpp` 增加 `LWOPT`、`NET`、`FORCED`、`NEWT` |
| F2 | `solve.node_balance@fe` 由 part 变 done，覆盖叶、地面、薄壳 / 水 / 光伏、墙板；各类别 V2 |
| F4 | `implicit_jacobian@fe` 与 G2a 逐面元一致（冻结条件相同）；`feb_crop` 上至少叶片与地面两类单元通过 V4 |
| S1 | 9 行「同」各自通过 `st` 上的 V2，差异记号去掉 `?` 的有 V5 依据 |
| S2 | hom3 吸收、观测方向比例、一次散射系数对 STREAM 模板 `double` 实例化 ≤ 1e-12，对 `Ad` 实例化梯度 ≤ 1e-9 |
| S3 | 四组分温度对 STREAM C++ 一致；`engine` 与 `exact` 模式之差已量化 |
| S4 | 联合隐式雅可比对中心差分 ≤ 1e-5；Q3 的偏差表写入报告 |
| S5 | 端到端链在一个示例上对 `stream-engine.exe` 的像元亮温 / BRF 达到引擎停止误差内；`inv.operator` 接口定稿 |
| 总 | 注册表统计里 `st` 行不再是 0，`fe` 的 `none` 行数下降，统计由 `check_registry.py` 给出 |

## 10. 参考

- `C:\work\streamsim\diffinv\docs\unified-modules.md`（规则、验证阶梯、阶段计划）
- `C:\work\streamsim\diffinv\registry\modules.md`（模块状态唯一来源）
- `C:\work\streamsim\diffinv\README.md`（环境、已验证结果、已知限制）
- `C:\work\streamsim\diffinv\docs\engine-unification.md`（三引擎常数与限幅的统一与待定项）
- `docs/differentiable-inversion-and-surrogate.md`（G2a 收敛点切线敏感度，F4 的对照对象）
- `docs/faceteb-gpu-energy.md`（FacetEB GPU 能量平衡）、`docs/stream-scope.md`、`docs/stream-lst-lsct-requirements.md`
- 引擎源：`models/engine/shared/shader/faceteb/energy.comp`、`energy_math.glsl`、`src/facetrt/energyphysics.h`、`facetrtcore.cpp`；`models/stream/physics/`（`dual.h`、`energy.h/.cpp`、`radiosity.*`、`canopy.*`、`shortwave.*`）
