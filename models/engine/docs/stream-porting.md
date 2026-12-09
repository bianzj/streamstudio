# STREAM 物理模块来源与改动

本目录是 STREAM 的唯一源码。2026-10 起物理基准为 `C:\work\tirt` 的 TiRT / TIRTEB 工作树（`tirteb_run.py`、`base/pipeline.py`、`base/aerodynamic.py`、`base/eb.py`、`base/heat_conduction.py`、`base/tirteb_radiation.py`、`base/node_radiosity.py`、`base/canopy_closure.py`）。第一版曾按 StreamEarth 的 `tirt_analytic` 移植（见历史提交），此后只在本目录开发。

## 模块对照

路径相对 `models/engine/`（2026-12-06 按现行目录更正：原表的 `physics/energy.*`、`physics/shortwave.*`、`physics/heat_conduction.*`、`scene/classes.*`、`classes/classes.json`、`app/image.cpp` 都是搬迁前的旧路径）。逐项对照 TiRT 的批次见 `tests/stream/data/tirt_parity_t*.txt`（下表“对照”列），替换流程见文末“研究 → 业务替换流程”。

| 本目录 | 参考来源 | 处理 | 对照 |
| --- | --- | --- | --- |
| `shared/imaging/physics/optics.*` | `base/leafopt.py` fluspect、`base/soilopt.py` BSM、`scifuns.cpp` calctav | 数值逐项保留；BSM 湿土于 2026-11-20 改为 SCOPE soilwat（k = 0..6 水膜 Poisson 混合、双程 tw），与 `soilopt._soilwat` 相差 < 2×10⁻⁶；2026-12-08 公式统一：soilwat 逐波长内核移到 `shared/optics/bsm_soil.h`（FacetEB / VoxelEB 共用），逐位不变 | — |
| `shared/imaging/physics/radiosity.*` | `base/node_radiosity.py` 的 `hom3` 调度、`base/canopy_closure.py` | 均匀冠层两层的 5 状态节点系统：交换因子、全阶短波/长波、有效发射率、方向多次散射 | T1 |
| `shared/imaging/physics/canopy.*` | `base/canopy_closure.py` fractions/reflectance、`base/hotspot.py`、`base/row_closure.py`、`base/vnir.py` | 均匀冠层标准闭合：双尺度热点、两层光照叶近似、球面叶片一次散射系数（标量模板，可自动微分，平地均质像元与反演 / 同化用） | T1 |
| `shared/imaging/physics/structured_canopy.*` | `base/gap.py`、`base/row_closure.py`、`base/crown_parametric.py`、`base/hotspot.py`、`base/canopy_closure.py`、`base/node_radiosity.py` | 垄行（row3）、离散树冠（crown2）的四组分比例、有效发射率、方向反射率（2026-12-06，T1；坡面局地坐标 T3），只有 double 版本 | T1、T3 |
| `pixeleb/shortwave.*` | `base/tirteb_radiation.py` `_plane_prepare_shortwave`、`base/radiation.py` 直散分配 | 默认 50 nm 分组（约 41 个波段）节点辐射度吸收，`spectralBinNm` 可设 1 做 1 nm 全谱；0.8/0.2 直散分配、晴空 DNI 限幅、PAR | T2（经 structured_shortwave） |
| `pixeleb/structured_shortwave.*` | `base/tirteb_radiation.py` 的 row3 / crown2 节点表 | 垄行、树冠能量平衡的场景权重、短波与长波收支（2026-12-06，T2） | T2 |
| `pixeleb/energy.*` | `base/pipeline.py`、`base/aerodynamic.py`、`base/eb.py`、`base/biochemical.py`、`base/evapo.py`、`base/energy_solver.py` | TIRTEB 组件能量平衡、气动/气孔阻抗、温度修正、1/L 松弛求解、联合求解后备（有界 LM） | 无（四组分能量平衡核心没有 TiRT 参考值） |
| `pixeleb/heat_conduction.*` | `base/heat_conduction.py` | `surface` 7 h 温度历史卷积（与 TIRTEB `HISTORY_SECONDS` 相同）、`depth` 土柱（2026-12-08 公式统一：3 m、17 层，顶层 1 cm ×1.3，零通量；原 2 m 16 层），向后欧拉 | 城市围护结构部分 T5 |
| `shared/imaging/physics/brightness.h` | `base/brightness.py` / TiRT c1、c2 | Planck 辐亮度与反演亮温 | — |
| `pixeleb/forcing/*` | 无（TiRT 读 CSV 气象） | 气象强迫元数据驱动：ERA5 / ERA5-Land（原路径）、GLDAS 风格 3 h 网格、气象站 CSV，统一标准化为 ERA5 命名的 SI 标准量（`docs/forcing-metadata.md`） | — |
| `shared/imaging/physics/terrain_cones.*`、`pixeleb/cone_energy.*` | `base/terrain_exchange.py`、`base/terrain_forest.py`、`base/optical_terrain_standard.py`、`base/terrain_energy.py` | 统计锥复合地形（2026-12-06，T3b）：成像与能量平衡逐句移植，standard 闭合，只有 double 版本 | T3b |
| `shared/imaging/physics/urban.*`、`shared/imaging/urban_scene.*`、`shared/imaging/urban_spec.h` | `base/optical_urban.py`、`base/urban_veg.py`、`base/urban_radiosity.py`、`base/optical_urban_layer.py` | 城市 8 组分（屋顶、墙面、街道、街道植被）的有效发射率与方向反射率（2026-12-06，T4） | T4 |
| `pixeleb/urban_energy.*` | `base/urban_energy.py`、`base/aerodynamic.py` 城市分支、`base/heat_conduction.py` `implicit_profile`、`base/evapo.py` `urban_evapotranspiration`、`base/eb.py` `rebalance_urban` | 城市能量平衡：辐射收支、城市阻抗、围护结构热传导（2026-12-06，T5）；2026-12-08 公式统一后阻抗（Macdonald / DOE-2 / 路面对数律 + Kanda）与围护结构室内边界（Robin h_in = 7.69）有意偏离 TiRT | T5（辐射部分；阻抗与围护结构只报告差值） |
| `shared/imaging/classes.*`、`resources/stream/classes.json` | `base/io.py` `read_defined`、`defined.txt` | IGBP 参数表，带单位说明；地类条目的冠层结构键（`structure`、`rows`、`crown`、旧三元组）解析成 `CanopyStructure` | — |
| `shared/imaging/image.cpp`、`shared/imaging/thermal_view.*`、`pixeleb/pixeleb.*`、`pixelrt/pixelrtio.*` | 成像链路 | 逐像元 EB 时序与方向成像 | — |

## 能量平衡（`pixeleb/energy.*`）

与 TIRTEB 现行默认值一致：

- **短波**：`shortwave_diffuse_fraction=0.2`；`-1` 时按 Erbs 反算（晴空指数含日地距离因子 E0，与 TiRT `radiation.py` 一致，2026-11-21 FIX C7；太阳在地平线以下时散射比取 1）。启用 `shortwave_enforce_solar_limit`：晴空 DNI（Meinel，Kasten–Young 大气质量、年内日地修正）为直射上限，超出的直射功率转为漫射，总短波保持不变。受光面不被照亮（SPA 天顶角 ≥ 90° 或坡面背光）时全部短波按漫射分配，不再丢弃直射部分；节点短波与冠层直射几何使用同一 SPA 太阳位置（2026-11-21 FIX C10）。
- **气孔温度修正**（2026-11-21 FIX B3）：所有 C3/C4 地类开启 Vcmax/Rd/Kc/Ko 温度修正（TiRT `tcor=1`、StreamEarth `Tcor=1`），`classes.json` 省略 `temperatureCorrection` 时缺省为 true。此前只有草地开启，且 PORTING 未将其列为有意差异。
- **kB⁻¹**（2026-11-21 FIX B4 说明）：kB⁻¹ 只作用于裸土整体阻抗（LAI=0 全部、LAI<0.5 按 1−smoothstep 权重），LAI≥0.5 时由冠层阻抗网络决定。2026-12-08 公式统一（规范 §4）：不再用 TiRT 的 z0h=0.1·z0 或地类常数，改为公式（土壤 / 冰雪 Yang 2008，不透水面 Kanda 2007，水面 Brutsaert），`heatRoughnessKb>0`（配置或用户 classTable）为显式覆盖；与 TiRT 有意不同。
- **长波**：`hom3` 节点辐射度全阶，土壤—冠层互易；节点发射按光照/阴影温度四次方与面积份额混合。
- **气动**：Raupach `d`、`z0`（`G1=max(3.3,(Cs+Cr·LAI/2)^-1/2)`），冠层上方/叶边界/冠层内到土壤分段阻抗，每段上限 400 s m⁻¹；有效风速 `sqrt(u²+wstar²)`，`wstar` 由场景显热；LAI<0.5 时按 smoothstep 混合到裸土；稳定层结全廓线统一 `xeff=min(1/L,1/zref)`（2026-12-08 公式统一后改为 ζ 一律夹到 [−5, 1]，ψ、φ*、u*、Kh、rar、整体阻抗与阻抗网络调用 `shared/physics/unified_exchange.h`，有意偏离 TiRT）。
- **气孔**：Farquhar/Ball-Berry，净光合 ≤0 时不再取 625000 s m⁻¹，而是 `stomatal_g0=0.01 mol m⁻² s⁻¹` 下限；阻抗换算用 `rho_air/M_air`。2026-12-08 公式统一（规范 §13）：TiRT 的 RH = ea/es(Tl)、Cs = Ca 闭式解改为叶面湿度与叶面 CO₂ 自洽求解（`ue::ballBerrySolve`，与 FacetEB / VoxelEB 同一函数），阻抗限幅 [1, 625000] s m⁻¹；凝露时绕过气孔 / 土壤表面阻抗（规范 §15）。有意偏离 TiRT。
- **温度修正**：默认 `temperature_method=robust`（0.8 阻尼、单步上限 5 K，最多 50 次迭代），可设 `direct`（含潜热导数的近似导数）；温度保护范围 175–380 K（2026-11-24 起；原下限 240 K 会把极寒像元钳死且不收敛）。节点在 `maxIterations` 内未闭合时，继续最多 8 × `maxIterations` 次迭代的 1/L 括号法回退（先在冻结的 1/L 下用 0.25 欠松弛的温度/阵风更新闭合残差，再对 1/L 扩展 + 二分；不比原终点更好则保留原终点）。移植时该回退只作用于过境节点；2026-12-08 起对所有时次启用、预算由 4 × 改为 8 × `maxIterations`（公式统一后低风起转节点 u* ~ 0.03–0.05 m s⁻¹、H ≈ 0 时普通迭代在稳定 / 中性两支间振荡；在 maxIterations 内闭合的节点不受影响）。LAI 有效范围 0–20（nodata、负值、>20 视为无效输入）。同化的 EB 雅可比对 LAI 包含气动阻抗、位移高度、粗糙度、u*、rac 与叶边界层的偏导（`aerodynamicResistances` 对标量类型模板化），1/L 与阵风仍冻结。
- **稳定度**：`1/L` 松弛更新，限制在 ±5 m⁻¹（2026-11-24：松弛系数自适应，初值 0.5，1/L 误差变号时减半、下限 0.02，同号时每步增长 10%、上限 0.5。固定 0.5 对强不稳定冠层——u* 约 0.05–0.2 m s⁻¹、LAI 2–3、目标映射斜率远小于 −1——会进入 6 周期极限环，50 次迭代不收敛），目标仅使用 H（`-κgH/(ρcpTa u*³)`）。迭代中要求组分最大能量残差 ≤0.5 W m⁻²、阵风显热残差 ≤1 W m⁻²、稳定度残差 ≤ max(`1e-4+0.02|target|`, `|κg/(ρcpTa)|·ΔH/u*³`) m⁻¹，ΔH 为阵风显热容差（迭代 1、验收 2 W m⁻²；第二项 2026-12-08 加入：目标 1/L 由 H 给出，H 只收敛到 ΔH，1/L 的要求不应严于它，等价于联合后备 LM 的稳定度残差以 W m⁻² 计 ≤ ΔH；u* 大时第二项可忽略，结果不变）。返回前重新计算，最终验收分别使用 2 W m⁻²（2026-11-28 起与 stream-engine 统一，原为 5 W m⁻²）、2 W m⁻²及两倍上述稳定度容差；最终 QA 与迭代提前退出条件不同。
- **土壤热**：默认 `surface`（7 h 温度历史卷积，保存真实时间间隔）；`depth` 为 3 m 土柱（2026-12-08 公式统一，原 2 m），表层通量含半格储热；`direct` 为 `G = f·Rn`。
- **初值与起转**（2026-11-21 FIX B9/B10 更正）：能量平衡从过境前第 `temperature.spinupHours` 个整点时次（**缺省 7，2026-11-24 由 24 h 改为 7 个时次**；起点相对过境往前数，不是固定的 00 UTC 或 24 h；向前取整到整点：最后一个早于“过境前 5 min”的整点往前数 N 个）开始逐时推进。改 7 的理由：2 m 气温已对结果约束很强，不需要起转太久；7 与 TIRTEB 表面热历史保留的 7 h 对应；相对过境计数，与经度无关。ERA5 数据包不覆盖该起点时退回数据包连续覆盖的最早时次并给出警告，`scene_summary.json` 的 `temperature.notes` 写“起转不足”，`spinupNodesRequested`/`spinupNodesUsed`/`spinupHoursUsed`/`marchStart` 记录实际起转。**初值（2026-11-24 改为全部用空气温度）**：土壤（光照/阴影）、叶片、土壤热历史（半无限方法 `history`）与 `depth` 土柱各层（同温）的初温都取起转起点时刻的 2 m 气温 `t2m`；起点 `t2m` 无效时退回起点后第一个有效 `t2m`，再退回首个模拟日（起点起至多 24 h）平均气温并在日志警告。理由：土壤温度并不确切已知（用户决定：EB 所有初值都用空气温度，不用 ERA5 `skt`/`stl1`/`stl2` 初始化土壤）；起转只有 7 个左右的节点，起点气温比“当天平均气温”更接近起点的实际状态。**旧做法**：土壤取起转起点的 `skt`（无效时退回首日平均气温），`depth` 土柱按 `stl1`/`stl2` 初始化，叶片取起点起至多 24 h 平均气温。`inverseObukhov`、`sceneSensible` 等其他初值不变。此前文档写“土壤与叶片取首日平均气温”与代码（`image.cpp` initialState）不符；此前起点固定为过境当天 00 UTC，东亚上午过境只积分约 2.5 h；2026-11-21 改为过境前 24 h，2026-11-24 改为过境前 7 个整点时次。
- **水体（17）**：不求能量平衡，四组分取过境时刻插值的 ERA5 `skt`（`skt` 现为可选变量；数据包没有 `skt` 时水体改取过境时刻 2 m 气温并警告，`scene_summary.json` 的 `temperature.notes` 记“水体降级”）。

## 方向成像（`shared/imaging/image.cpp`、`shared/imaging/thermal_view.cpp`）

- **光学**：`canopyReflectance` = 一次散射（球面叶片系数、热点四组分）+ 节点辐射度多次散射（直射与天空）。不再使用 StreamEarth 的二流核。
- **热红外**：`fractions × 发射率 + homThermalScatter` 得到四组分有效发射率，按 Planck 在波段中心波长合成发射辐亮度，加反射天空项 (1 − Σw)·B(T_sky)（T_sky 由下行长波换算，见 README“热红外观测算子”）后反演亮温；方向温度 = 发射辐亮度/有效发射率反演，不含反射天空。太阳在局地地平线以下时，光照组分的权重并入阴影组分。半高宽只记录，不参与积分（与 TiRT 观测一致）。
- **波段发射率**：叶片 `1−reflTir−transTir`；土壤/不透水面/冰雪/水体用 `classes.json` 的 `ground.emissivity`；EB 宽带叶片发射率另取 `leafEmissivity=0.985`，土壤干端发射率与成像共用地类值（配置 `energy.soilEmissivity` 时两者同时替换）。土壤发射率随像元含水量在干端值与该值的饱和端之间插值（`shared/imaging/physics/soil_emissivity.h`，与 BSM 共用 `SMC ≥ 0.05`、`SMCp = 0.25` 的几何，缺省增益 +0.03、上限 0.995，`energy.soilEmissivityWet` 可覆盖饱和值）；不透水面与冰雪不随含水量变化。

## 与 TIRTEB 的有意差异

1. **短波光谱分组**：EB 默认按 50 nm 分组（约 41 个波段），与 TIRTEB 当前默认一致；`energy.spectralBinNm` 可设为 1 做 1 nm 全谱（叶片/土壤反射率取组内均值，太阳谱按组积分）。成像按波段中心单色计算。
2. **土壤热历史窗**：STREAM 与 TIRTEB 均只保留最近 7 h（`pixeleb/heat_conduction.cpp` 的 `kHistorySeconds`）；更早的清晨温度不再进入表面热通量卷积。
3. **城市**：2026-12-06 前为不透水地面 + 绿地冠层的四组分简化；T4 / T5 起城市地类可按 TiRT 的屋顶 / 墙面 / 街道 8 组分成像与求解能量平衡（见下条与 `docs/stream.md`“城市”），不给城市参数时仍是原来的简化。
4. **几何**：2026-12-06 起平地像元的光学与热红外成像支持垄行、离散树冠（TiRT standard 闭合，`physics/structured_canopy.*`，与 TiRT 逐项对照，见 `docs/stream.md`“冠层结构”）；同日（T2）平地垄行、树冠的能量平衡辐射收支也按 row3 / crown2 节点表（`tirteb_radiation`，`pixeleb/structured_shortwave.*`）；同日（T3）单一坡、DEM 面元上的垄行、树冠按 TiRT 单一坡的局地坐标做法（`slope1` 旋转观测、太阳与垄行走向；光学按水平面辐照投影），三个过程都接入；反演与同化仍按均质冠层，DEM 光线追踪未移植；TiRT 的统计锥复合地形（`terrain_forest`、`terrain_veg`、`terrain_exchange`、`optical_terrain*`，锥高、锥半径、锥密度描述的 Poisson 锥群与面元间交换）同日（T3b）作为地形模式 `surface.terrain.mode = "cones"` 移植（`physics/terrain_cones.*`：`terrain_exchange` 一次交换几何、`terrain_forest` 有效发射率、`optical_terrain_standard` 反射率；`pixeleb/cone_energy.*`：`terrain_energy` 13 个面元群与互易交换；均质 / 垄行 / 树冠三种冠层、三个过程，与 TiRT 逐项对照 221 例，见 `docs/stream.md`“统计锥复合地形”），能量平衡与 TiRT 一样只用第一类锥，闭合只有 standard。同日（T4）城市（建筑、街道、墙面、屋顶，街道植被）的光学与热红外按 TiRT standard 闭合移植（`physics/urban.*`、`urban_scene.*`，见 `docs/stream.md`“城市”），8 组分温度写 `urban_components.tif`，`components.tif` 保持 4 组分；同日（T5）城市能量平衡（`pixeleb/urban_energy.*`：8 组分、围护结构热传导、城市阻抗）接入 EB 模式；同日（T6）能量平衡联合求解后备移植（与 TiRT 相同，只对主求解未闭合的像元时次启用；没有开关）。同日晚些时候按“业务产品每项能力只放一个参考实现”的原则精简：T6 一并移植的升级闭合级别（`physics/canopy_upgrade.cpp`、`surface.canopyClosure`）、联合求解后备的 `energy.jointSolver` true / false 开关、引擎自己的山包 / 山脊复合坡已去掉——闭合只有 standard（legacy 也不移植），复合地形只有 `cones`；旧配置里的这些键忽略或换算并写 warning（见 `docs/stream.md`）。这些情形降级为均质冠层并在 `scene_summary.json` 里标注。原来已编译但无调用者的旧结构冠层实现 `physics/effective_lai.*`（及只供它用的 `Canopy::treeStand/canopyHeight/crownShape` 字段、`CropRows`）、StreamEarth 观测核心的参考副本 `physics/stream_core.hpp`、无使用者的非线性锥群长波钩子 `ConeLongwave` 于 2026-12-06 删去（审计 A6；结果逐位不变）。地形（2026-11-21 FIX B-S4 更正，此前写“单坡、复合地形未移植”与代码不符）：已实现单一坡（single）、DEM 面元（facet）与统计锥复合地形（cones，2026-12-06）——单一坡 / 面元的短波按坡面入射与天空视角（`forcing/pixel_forcing.cpp`），热红外在坡面局地坐标中计算（天顶角与相对方位角，2026-11-21 FIX S-2，`shared/imaging/thermal_view.cpp`）；LST/LSCT 反演与同化对单一坡 / 面元使用同一地形观测算子（2026-11-21 FIX S-1），对统计锥复合地形按平地并警告。单一坡 / 面元不计他山遮挡与周围地面反射。原有的山包（hill）、山脊（ridge）复合坡于 2026-12-06 去掉，旧配置换算成同坡度、同覆盖度的锥群（`docs/stream.md`“旧配置 hill / ridge 的换算”）；它们原来在同化、反演里可用的子面元算子随之没有了。
5. **冠层上方阻抗 rar**：稳定度修正项 phstar 放在 1/(κu*) 括号内（2026-11-20 修正；TIRTEB `aerodynamic.py` 与 SCOPE resistances.m 把它直接减在 s m⁻¹ 量纲的阻抗上）。中性层结无差别；北京 Landsat 300 m 示例白天不稳定像元组分温度平均降低约 0.02–0.27 K，个别像元达 5–6 K。
6. **联合后备求解**：标量温度/稳定度不收敛时保留结果并标记 `converged=false`；2026-12-06（T6）起对未闭合的像元时次用有界 LM 联合求解 T / H / 1/L（没有开关；原 `energy.jointSolver` 的 true / false 同日精简时去掉，旧配置的该键忽略并警告）（TiRT `energy_solver.solve_coupled` 用 scipy 信赖域反射法，迭代路径不同）。
7. **土壤阻抗默认值**：`input_tirteb.csv` 的 `soil_rss=200` 常数模式；STREAM 自 2.2.0（2026-12-03）起缺省为 `sellers` 含水量关系（`energy.soilResistance.method`，`shared/imaging/config.cpp`、`docs/stream.md`），写 `{"method": "constant"}`（或只给 `value` 不给 `method` 的旧写法）时才是常数，常数值缺省 200 s m⁻¹。（2026-12-06 更正：此前写“STREAM 同为常数 200，可在配置中改为 sellers”，与 2.2.0 起的缺省相反。）土壤水分仍驱动 BSM 光谱；用户输入的土壤水大于 1 时按百分数除以 100，BSM 内限制在 0.05–0.55。
8. **叶片发射率**：EB 宽带取 0.985；成像按 `1−reflTir−transTir`（现表为 0.975）。TIRTEB 同样区分宽带与观测波段发射率。

## 气象强迫（`forcing/*`；ERA5 为用例）

- 2026-11-24 起变量名/单位/高度/时间步由气象强迫元数据描述（`forcing_metadata`、`forcing_source`、`forcing_resample`、`station_source`，规格见 `docs/forcing-metadata.md`）；ERA5 / ERA5-Land 布局（预设 `era5`、`era5-land`）仍走原读取路径，结果逐字节不变，以下细节指这一原路径。GLDAS 预设未经真实数据验证。

- 数据包：任意时段逐小时数据，可多文件；登记时写 `kind = stream-era5-pack` 索引，`complete` 表示必需变量逐小时连续，`fullYear` 表示覆盖整年。
- 必需 `u10 v10 t2m d2m sp ssrd strd`，可选 `skt`（仅水体像元用）、`stl1 stl2`（不再使用，可有可无）、`swvl1 z`（2026-11-24 前 `skt stl1` 为必需）；兼容 CDS 新旧 NetCDF 与 ERA5-Land 累积辐射差分。
- 空间双线性、时间线性；短波按 `通量/cos(太阳天顶角)` 插值再乘当前 `cos`；水汽压由露点按 Tetens 换算。
- 高程订正（有 `z` 且给 DEM）：温度 6.5 K km⁻¹、气压压高公式，水汽压不变且不超过饱和值。

## 地类参数（`resources/stream/classes.json`）

数值来自 TiRT/TIRTEB 的 `read_defined` 默认值与 StreamEarth 地类表，以下为有意调整：

- 土壤：`emissivity=0.955`（干端值，实际发射率按像元含水量升到饱和端）、`conductivity=1.55`、热惯量 1418.4（`volumetricCapacity` 由 `I²/λ` 换算为 1.298e6）、`surfaceResistance=200`、`resistance: "sellers"`（2026-12-08 由从未生效的 `"constant"` 改为引擎实际缺省）。2026-12-08 起能量平衡对土壤地类读取地类表的这几项（`pixeleb/pixeleb.cpp` buildSurface），只有运行配置写了 `energy.soilResistance`（method / value）、`energy.soilConductivity`、`energy.soilVolumetricCapacity` 才覆盖；`soilThermal: "moisture"`（缺省）时导热率与热容仍由 Johansen 按含水量计算。（2026-12-06 曾记录：此前配置缺省值总是覆盖地类表，表里这几项对土壤 EB 不起作用。）
- 城市（13）：不透水地面（反射率 0.15、发射率 0.95、表面阻抗 3662.86 s m⁻¹、热惯量 2000、导热率 1.5）+ 输入 LAI 的城市绿地（C3，Vcmax 60）。
- 冰雪（15）：地面反射率 0.75、发射率 0.985、表面阻抗 100 s m⁻¹、导热率 0.5、热惯量 600；不进行光合作用。

  - 2026-11-24：冰雪类的组分温度上限 273.15 K，多余能量记为融化热汇（`energy.iceMelt`，缺省开启；TiRT/TIRTEB 没有此限制，这是 STREAM 的物理新增）；`leafEmissivity` 只作用于 EB，成像/反演用地类 1 − reflTir − transTir。
- 裸地（16）、未分类（0）：光合途径为 `none`（代码中为 0），按无气孔处理（叶片阻抗 625000 s m⁻¹）；裸地叶片结构参数 N = 1.5（PROSPECT 要求 N ≥ 1，加载时校验）。
- 水体（17）：`ground.surface = water`，按平面地面处理，发射率 0.99 不随土壤水分变化，不建 Hapke 角度表。
- 填充值 18 与 255 一律视为填充。

## 未移植

植被生长（CTSM）、水碳收支、EnKF 同化、降水、`legacy` 能量平衡方案与闭合级别（不移植）。TiRT 统计锥复合地形已于 2026-12-06 移植为 `cones` 地形模式（T3b，见上文“几何”）。TIRTEB 的联合信赖域后备已于 2026-12-06 以有界 LM 移植（只对未闭合的像元时次启用，没有开关）。TiRT 的 upgrade 闭合级别不放在引擎里（2026-12-06 精简，多级别对比在 TiRT 里做）。（2026-11-21 FIX B-S4：删去此处“参数化山体与单一坡面”，二者已实现。）

## 研究 → 业务替换流程（TIRT → 引擎）

适用：TIRT（`C:\work\tirt`，研究库，本流程只读不改）里有了比引擎现行实现更好的正向或逆向模型，或要把 TIRT 的一项新能力带进 StreamStudio。原则：运行时**默认用推荐的参考实现**，保证业务能跑；研究库有了更好的，就把它变成引擎的默认（推荐层，排第一）；其余方法按“备选 / 隐藏”分层（见第 3 步）。算法修改先进研究库，再按下面的步骤进入引擎。命令都在仓库根目录 `C:\work\streamstudio` 运行；Python 用 `C:\work\miniconda\python.exe -X utf8 -B`（conda 未激活时先把 `C:\work\miniconda\Library\bin` 加进 PATH）。

1. **记录 TIRT 版本**：TIRT 里定稿并提交，记下提交号：`git -C C:\work\tirt rev-parse HEAD`、`git -C C:\work\tirt status --porcelain`（应无与本次模型相关的未提交改动）。TIRT 目录可用环境变量 `STREAM_TIRT_ROOT` 指定。
2. **生成参考值**：已有批次用 `tools/tirt-parity/generate_t1.py`、`generate_t2.py`、`generate_t3.py`、`generate_t3b.py`、`generate_t4.py`、`generate_t5.py` 重新生成（`python tools/tirt-parity/generate_tN.py [--tirt <TIRT 目录>]`，输出 `models/engine/tests/stream/data/tirt_parity_tN.txt`）；新模型新开一个批次（照现有脚本写 `generate_tN.py`，并在 `tests/stream/tirt_parity_check.cpp` 加对应的行标签与列数）。文件头由 `tools/tirt-parity/tirt_provenance.py` 自动写：`# tirt-commit`、`# tirt-worktree`（是否有未提交改动）和本次实际读到的全部 TIRT 文件（导入闭包，含函数体里的延迟导入，以及运行时打开的文件）的 `# sha256`。TIRT 不在时脚本以退出码 2 给出提示。只想确认参考值是否仍对应当前 TIRT：`node tools/tirt-parity/check-hashes.mjs`（不一致即失败）。
3. **改引擎：先定层级，更好的实现设为默认并排第一**。TIRT 对 StreamStudio 的支持可以是全面的，但进入 StreamStudio 的每个方法先定属于哪一层：① **推荐**——缺省值，在候选里排第一（报错信息、`docs/stream.md` 表格、`server/stream/config.mjs` 的候选列表、界面下拉都按“推荐在前”列出），保证业务能跑；② **备选**——界面上可以选；③ **隐藏**——不在界面上体现，只在代码 / 配置里可用。哪些进界面由我们决定。研究库有了更好的，就把它设为推荐（默认、排第一）；原来的推荐实现视情况删除，或降为备选 / 隐藏（配置键取值不变、只改缺省值），并在 `docs/stream.md` 对应选项旁标注层级、在本文件登记两者的关系。TIRT 里为对比准备的多个版本（a–d 之类）不需要都进来，对比在 TIRT / LS4T 里做。源码里写 TIRT 溯源注释（模块 + 函数，如 `structured_canopy.cpp` 文件头），并注明参考值批次。
4. **对照 0 失败**：`powershell -ExecutionPolicy Bypass -File tools/tirt-parity/build-check.ps1`（不经 CMake 编译 `tirt_parity_check` 并对全部 `tirt_parity_t*.txt` 运行，容差 1e-9，退出码 = 失败项数；未知行、列数不符的行、一个参考文件里 0 行被检查都算失败），或 CMake 目标 `stream_tirt_parity_check`（`cmake --build <build> --config Release --target stream_tirt_parity_check`，运行 `stream_tirt_parity_check models/engine/tests/stream/data/tirt_parity_t*.txt`）。涉及同化雅可比时另跑 `stream_jacobian_check <引擎目录>/stream-defined`（输出须含 `0 failed gradient checks`）。
5. **回归**：单独构建到临时目录（不动 `models/bin_x64`）：`cmake -S models/engine -B <build> -DOUTPUT_PATH=<bin> ...` 后 `--build <build> --config Release --target stream-engine`（做法见 `docs/development-and-release.md` 与 TiRT 移植记录）。然后（测试只用 `tests/` 下的编号工程；原 `tools/run-all-tests.mjs`、`tools/regression` 已于 2026-12-06 删除）：
   - 北京算例 `tests/007-beijing-multisensor`：新引擎与已部署引擎（`models/bin_x64/Release`）在 RT 与 EB、平地 / 单坡 / DEM 面元 / 城市 / 结构化冠层 / 锥群各跑一次，逐位比较全部产品（未改到的场景必须逐位相同；改到的场景记录差异的均值、p95、最大值，按地类分开）；
   - 三维引擎相关改动另用 `tests/` 下的三维编号工程，新旧引擎各跑一次并逐位比较产品。
6. **登记有意差异**：引擎与 TIRT 不一致而有意保留的地方（数值常数、求解器、业务侧的物理处理等）写进本文件“与 TIRTEB 的有意差异”，注明业务侧有意差异的理由与影响范围；替换后不再成立的条目删掉或改写。
7. **旧配置键**：被取代的配置键、取值按“忽略或映射，并写 warning”处理，不报错、不中止：引擎在 `shared/imaging/config.cpp` 写 `retiredOptionWarnings`（进入 `scene_summary.json` 的 `warnings` 与日志），服务端在 `server/stream/config.mjs` 的 `sanitizeScene` 第 5 步登记 warning 并不再转发（例：`composite` → `facet`、`energy.scheme = "tirt-analytic"`、`energy.maxStabilityIterations`、`energy.jointSolver`）；同时更新 `docs/stream.md` 的说明。
8. **构建、构建清单、部署**：`npm run build:engine`（`tools/build-engine.ps1`：构建到 `models/bin_x64/Release` 并调用 `node tools/write-build-manifest.mjs` 写 `build-manifest.json`，记录源码哈希与 git 提交 / 是否有未提交改动）；部署后再用 `tests/` 下的编号工程跑一遍（同第 5 步）。
9. **发布说明**：在 `docs/release-next-draft.md` 写：替换了什么（对应 TIRT 提交号、参考值批次）、默认是否改变、旧工程重算会变化的场景与幅度（第 5 步的回归数字）、旧配置键的处理（第 7 步）。
