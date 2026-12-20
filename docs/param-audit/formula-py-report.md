# 公式统一 第 2 阶段：Python（StreamJAX 镜像 + stream-growth）报告（2026-12-08，unify-pyf2 接手 unify-pyf）

> 状态：**完成**（2026-12-08 21:40）。第 0 节为接手时的盘点（保留原样），第 1 节为最终逐项状态，第 3 节为测试结果。第 2 节 1–5 项已由 unify-pyf3 补齐，见第 6 节“收尾”。

## 0. 接手盘点（unify-pyf 中断时的进度）

方法：
- `python/` 与 `backup-20261208-before-formula` 逐文件哈希比较；另与 unify-pyf 自己的起点备份 `backup-20261208-pyf-start` 做逐行 diff（脚本 `param-audit/pyf2_diff.py`，结果 `pyf2_prev.diff`，2943 行）。
- grep `2026-12-08 公式统一` 与 `unified_exchange` 调用；unify-pyf 遗留脚本：`pyf_toml.py`（defaults.toml 改键）、`pyf_tmp.py`（stream-growth）、`pyf_edit_photosynthesis.py`、`pyf_keyrefs.py`（被删键引用检查）、`pyf_unused.py`、`pyf_bom.py`、`fakejax/`（numpy 版 jax 替身，供无 JAX 冒烟）。
- 本代理接手时另做备份 `backup-20261208-pyf2-start/python`。
- 接手时检查：py_compile stream-jax / stream-growth / stream-core 共 245 个 .py，**0 失败**；`engine_settings.py check` **OK**；`pyf_keyrefs.py` 只报 `aero/voxel.py:190,194` 两处（`limit.friction_velocity_min`、`limit.canopy_wind_min` 只从 fe 删，ve 仍有，属误报）。

unify-pyf 改过的文件（30 个）：stream-growth `atmosphere.py`、`threepg.py`、`weather.py`；stream-jax `settings/defaults.toml`、`diffinv/{aero,leaf,soil}.py`、`streamjax/aero/{__init__,resistance,stability,urban_canyon,voxel}.py`、`flux/{latent,soil_resistance}.py`、`forcing/sky_longwave.py`、`io/{histream_facet_eb,histream_voxel_eb,stream_project}.py`、`leaf/{photosynthesis,sunlit_classes}.py`、`optics/soil.py`、`solve/{facet_canyon,facet_forward,node_balance,stream_node_balance,voxel_node}.py`、`storage/{facet_history,soil,voxel_history}.py`。`physics/unified_exchange.py` 的改动是 unify-st 的（水面 kB⁻¹、Ball–Berry 40 次 / 1e-6 ppm docstring）。tests/、docs/、registry/ **未动**。

| 规范 | 接手时状态 | 说明 |
|---|---|---|
| §1.1 稳定度 | 已完成 | `aero/stability.py` ψ/φ/1/L 全走 `ue`；fe/ve `zeta_min/max`、st `stable_zeta_form` 等键已删 |
| §1.2 粗糙子层 | 已完成 | `aero/resistance.py canopy_core`（st 形式 φ*、canopy_top_kh），fe/ve φH 中点积分删除 |
| §1.3 阵风 | **部分** | `canopy/bulk/voxel_*` 都接受 `gust_speed`，Kondo–Ishida 删除，街谷 w* 统一；但 fe（`solve/facet_coupling.py`）、ve（`solve/voxel_time_march.py`）求解器**没有传 w\*** |
| §1.4 kB⁻¹ | 部分 | 裸地 Yang、城市 Kanda、水面 Brutsaert 已接；`stream_project.py` kB ≤ 0 → 公式；st 按地类 `ground.surface` 选方案未查 |
| §1.5 整体阻抗 | 已完成 | `ue.bulk_resistance` |
| §1.6 城市形态 | 已完成 | `urban_canyon.py`、`voxel.py` Macdonald；`histream_facet_eb` 读 planAreaIndex / frontalAreaIndex |
| §1.7 DOE-2 | 部分 | fe 物体、ve 平面已换 DOE-2；R_f 固定 1.52（引擎按材料：玻璃 1.00、金属 1.11、用户 roughnessMultiplier），fe V 仍是参考风 |
| §1.8 枝干 | 已完成 | ve Churchill–Bernstein |
| §1.9/§1.10 叶边界层、阻抗网络 | 已完成 | (LAI+1) 删除，fe per_leaf、ve per_face、st ground |
| §1.11 长波 | 已完成 | `forcing/sky_longwave.py`、`facet_forward.py`、`histream_voxel_eb.py`；Python 无程序化天空项 |
| §1.12 BSM | 已完成 | `optics/soil.py` 三变体走 soilwat，`[common.param.bsm]` |
| §1.13 Ball–Berry | 部分 | 三变体走 `ball_berry` → `ue.ball_berry_solve`；docstring 仍写 24 次 / 0.01 ppm，fe engine 模式仍传旧 `tol.collatz_ci_ppm` |
| §1.14 Sellers | 已完成 | `flux/soil_resistance.py`，干土截断删除 |
| §1.15 凝露 | 已完成 | `flux/latent.py _path` |
| §1.16 Johansen | 部分 | `storage/soil.thermal_props` 三变体可用；ve 土柱水热容 4.186e6；fe/ve io 未接 moisture 选项 |
| §1.17 土柱 | 已完成 | `storage/soil.column_layers/edges`，fe/ve/st 零通量 |
| §1.18 室内 7.69 | 部分 | toml 已改；`storage/wall.py` docstring 仍写 8 |
| §1.19 水面 | 部分 | ve 已接 Charnock + Brutsaert；**fe 水面未做**（仍走 DOE-2 物体式） |
| §1.21 stream-growth | 已完成（待验证） | Tetens 唯一实现 `atmosphere.saturation_vapour_pressure_hpa`，NOAA 赤纬 / Spencer 距离 |
| §1.22 Hapke K | 已完成 | toml fe/ve 1.0 |
| §1.23 MOST 缺省 | 已完成 | toml fe/ve `stability_correction = true`，io 读缺省 |
| tests/ | 未开始 | `tests/aero/test_facet_resistance.py`、`test_voxel_aerodynamics.py` 等仍引用已删函数 |
| 文档 | 未开始 | `docs/unified-modules.md`、`registry/modules.md`、`docs/python-tasks.md` |
| 运行验证 | 未开始 | |

## 1. 逐项结果（接手后的最终状态）

行号为改后文件。路径相对 `python/stream-jax/streamjax/`（另注明的除外）。“前任”= unify-pyf 已做、本代理核对过；“本代理”= unify-pyf2 新做或改正。

| 规范 | 状态 | 位置与内容 |
|---|---|---|
| §1.1 稳定度 | 完成 | `aero/stability.py:31-105` ψm/ψh/φh/1/L → `ue.*`，ζ ∈ [−5, 1]（前任）。本代理：`aero/voxel.py:107,148` VoxelEB 显式关 MOST 的旧工程也用 ue ψ，只换 1/L 来源（同 unify-hs2 `aeresist.comp:57-95`），删除 `_legacy_similarity` 与键 `ve.param.aero.neutral_pid2` |
| §1.2 粗糙子层 | 完成 | `aero/resistance.py:130 canopy_core`（Garratt φ*、`ue.canopy_top_kh`；fe/ve φH 中点积分删除，键 `control.roughness_sublayer_points` 删除）（前任） |
| §1.3 阵风 | 完成 | 前任：`canopy/bulk/voxel_*` 接受 `gust_speed`，Kondo–Ishida 删除（`node_balance.py:356`、`voxel_node.py:178`、`diffinv/aero.py`），街谷 w* 统一（`aero/urban_canyon.py:95`、`solve/facet_canyon.py:132`）。**本代理**：fe 求解器接 w*——`solve/facet_stability.py:15,100`（场景平均 H → w*，`FacetStabilityStep.convective_velocity`，0.5 欠松弛、计入 maximum_stability_change，不论 MOST 开关，同 `facetrtcore.cpp:8150-8176`），`solve/facet_coupling.py:346-420`（引擎模式随 1/L 迭代；精确模式 w* 作为第三组未知量）；ve 求解器接 w*——`solve/voxel_stability.py:23,89`、`solve/voxel_time_march.py:122-310`（:262 gust_ready、:272 gust_target、:303 收敛）（域平均 H，0.5 欠松弛，|Δw*| ≤ 0.05 m/s 计入收敛，不论 MOST 开关，同 unify-hs2 command.cpp） |
| §1.4 kB⁻¹ | 完成 | 前任：`aero/resistance.py:74 bare_heat_roughness_kb`（Yang/Kanda/Brutsaert，>0 覆盖），`io/stream_project.py:298`。**本代理**：方案码可为逐像元数组；`StreamSurface.heat_roughness_scheme`（`solve/stream_node_balance.py:28-47,186`）按地类 `ground.surface` 选（soil/snow/ice/glacier → Yang，water → Brutsaert，其他 → Kanda，同 `classes.cpp:62-66`），`io/stream_project.py:301`、`canopy(..., heat_roughness_scheme=)`；fe/ve LAI 过渡改为 smoothstep(LAI/0.5)（`aero/resistance.py:190 _canopy_fe`、`aero/voxel.py:194`，`fe.param.aero.sparse_lai` 0.01 → 0.5，新键 `ve.param.aero.sparse_lai = 0.5`），同 `energyphysics.h:356-411`、`aeresist.comp:379-389` |
| §1.5 整体阻抗 | 完成 | `ue.bulk_resistance`（前任）。本代理：fe 裸地 z = max(2, z_ref)（原 −0.01，同 `energyphysics.h:364`） |
| §1.6 城市形态 | 完成 | `aero/urban_canyon.py:68-115`、`aero/voxel.py:100`、`io/histream_facet_eb.py:516`（planAreaIndex / frontalAreaIndex）（前任） |
| §1.7 DOE-2 | 完成（V 有简化） | 前任：`aero/resistance.py:309 forced_object`、`aero/voxel.py:233`、`solve/node_balance.py:416`。**本代理**：`aero/resistance.py:333 doe2`（R_f 可为逐面元数组；库函数只收标量 R_f）；`ObjectEnv.roughness`（`solve/node_balance.py:205-220`），`io/histream_facet_eb.py:370-377`（光伏 1.00、`roughnessMultiplier` 覆盖、其余 1.52，同 `facetrtcore.cpp:7607-7612 roughnessOf`）；`io/histream_facet_eb.py:409-428 _batch` 按面元法向设 cosΣ（水面 |ny|、墙板按外侧取号）；`aero/voxel.py:247` 裸地柱中的固体也走 DOE-2 / 圆柱式（原取裸地 ra） |
| §1.8 枝干 | 完成 | `aero/voxel.py:233`（前任） |
| §1.9/§1.10 叶边界层、网络 | 完成 | (LAI+1) 删除；fe per_leaf、ve per_face、st ground（前任） |
| §1.11 长波 | 完成 | `forcing/sky_longwave.py:14-44`、`solve/facet_forward.py:303,367`、`io/histream_voxel_eb.py:445`（前任）；Python 无程序化天空项 |
| §1.12 BSM | 完成 | `optics/soil.py:39`，`[common.param.bsm]`（前任） |
| §1.13 Ball–Berry | 完成 | 前任：`leaf/photosynthesis.py:211 ball_berry` → `ue.ball_berry_solve`，st/fe/ve/Farquhar 都用，ve Ca 局地 CO₂。**本代理**：fe engine 模式改用库缺省（40 次、1e-6 ppm；删除键 `fe.tol.collatz_ci_ppm`、`fe.control.collatz_ci_max_iterations`），`photosynthesis.py:14-26` 文档改为 40 次 / 1e-6 ppm |
| §1.14 Sellers | 完成 | 前任：`flux/soil_resistance.py:45`，干土截断删除。**本代理**：fe `io/histream_facet_eb.py:346-358` 改按材质 `Satwater`（θs，> 1 按百分数、夹 [0.05, 1]）、`rssMethod`（缺省 sellers）读取，同 `facetrtcore.cpp:4687-4696`；ve `solve/voxel_node.py:26-36,158-166`（`VoxelSurface.sellers/saturated_moisture`）+ `io/histream_voxel_eb.py:286-310`，土壤 rss = Sellers(局部 θ, Satwater)，`rssMethod = "constant"` 为材质常数（unify-hs2 已确认 GLSL 也去掉了 θref/θ 缩放） |
| §1.15 凝露 | 完成 | `flux/latent.py:22 _path`（前任） |
| §1.16 Johansen | 完成（ve 近似） | 前任：`storage/soil.py:54 thermal_props` 三变体、ve 水热容 4.186e6。**本代理**：fe `io/histream_facet_eb.py:355-357`（材质 `thermalMethod` 缺省 johansen → λ、c·ρ 取 Johansen）；ve `io/histream_voxel_eb.py:290-302`（土壤 λ = Johansen k，rhos = C/cs）。ve 近似：Johansen 在材质参考含水量求值，局部含水量偏离由土柱的 4.186e6·(θ − θref) 计入（正好是 Johansen C 对 θ 的导数），λ 不随局部含水量变（引擎按局部 θ 算 λ） |
| §1.17 土柱 | 完成 | **本代理**：`solve/voxel_time_march.py:131-147` 建筑材质选方法 2 时也按 18 节点土柱初始化（原只看 soil；旧 8 节点土柱与 8 个历史节点恰好同数才没暴露，新网格下 io 测试报 “needs 18 depth nodes”）。前任：`storage/soil.py:65-70,161,214`（17 层到 3 m、零通量；fe 单元中心、ve 18 层界面节点），`storage/facet_history.py:65`、`voxel_history.py:107`、`diffinv/soil.py:16`（前任） |
| §1.18 室内 7.69 | 完成 | toml 7.69（前任）。**本代理**：`io/histream_facet_eb.py:281` 墙材质缺省 8 → `param.wall.indoor_coefficient_default`（7.69，同 `facetrtcore.cpp:4079,5590`），`storage/wall.py:121` 文档 |
| §1.19 水面 | 完成 | ve：`aero/voxel.py:126 _water`（前任接 Charnock；**本代理**：改为一律走 Charnock（原冠下水面走土壤路径），z − d = max(z_ref, 2)，ν 用气温/气压，同 `aeresist.comp:130-138,327-334`）。**fe（本代理新做）**：`aero/resistance.py:350 water_resistance`、`:362 water_conductance`，`solve/node_balance.py:416-424` 水面导热 = scale·ρcp/ra_water（对数律 + Charnock + Brutsaert，同 `facetrtcore.cpp:7637-7644`），`ObjectEnv.reference_height` 由 `io/histream_facet_eb.py:375` 取气象参考高度 |
| §1.21 stream-growth | 完成（已验证） | `python/stream-growth/streamgrowth/atmosphere.py:8-16,48-77`（唯一 Tetens `saturation_vapour_pressure_hpa`、`solar_declination` NOAA、`inverse_relative_distance` Spencer，系数同 `pixel_forcing.cpp:55-56`、`shortwave_split.h:59-62`），`weather.py:151`、`threepg.py:109,117` 调用它（前任）。本代理用独立公式逐点核对（见 §3） |
| §1.22 Hapke K | 完成 | toml fe/ve 1.0（前任） |
| §1.23 MOST 缺省 | 完成 | toml fe/ve `stability_correction = true`，`io/histream_facet_eb.py:533`、`io/histream_voxel_eb.py:603` 读缺省（前任） |

### 1.1 defaults.toml 变化（本代理部分）

删除：`fe.tol.collatz_ci_ppm`、`fe.control.collatz_ci_max_iterations`、`ve.param.aero.neutral_pid2`（原处留 `# 2026-12-08 公式统一：… 已删除` 注释）。改：`fe.param.aero.sparse_lai` 0.01 → 0.5。新增：`ve.param.aero.sparse_lai = 0.5`；`st.tol.collatz_ci_ppm_exact = 1e-10`、`st.control.collatz_ci_max_iterations_exact = 80`（STREAM 精确模式收紧 Ball–Berry 二分，使有限差分与隐函数导数一致；engine 模式仍用库缺省，见 `leaf/photosynthesis.py _collatz_st`、`solve/stream_node_balance.py:149,200,428,458`）。`[common.param.unified]` 未动（Ball–Berry 40 次 / 1e-6 ppm 与 `water_z0h_max` 由 unify-st 改，C++ 头文件同值；任务书写的 1e-4 ppm 与库不同，按“以 unify-st 为准”保持 1e-6）。前任删改的键见 `pyf_toml.py`（约 80 个）。`engine_settings.py check`：OK；被删键的引用检查（`pyf_keyrefs.py`）：只剩 2 处误报（ve 仍有该键）。

### 1.2 tests/、文档

- `tests/aero/test_facet_resistance.py`：删除 Kondo–Ishida `groundExchange` 对照与梯度测试（原生探针的 `ground` 分支一并删）；稀疏切换测试改为 smoothstep 连续性测试；冠层对照仍编译原生 `energyphysics.h`（unify-hs2 已改为共用库）。
- `tests/aero/test_voxel_aerodynamics.py`：删除 legacy ψ 与自由对流测试；固体参考式改为按规范独立写出的 DOE-2 / Churchill–Bernstein；新增旧工程 1/L 选择测试。**着色器哈希未重钉**（unify-hs2 仍在改 VoxelEB，需其完成后再钉）。
- `tests/flux/test_histream_soil_surface.py`：参考式改为 Sellers（θs 0.45）、无干土截断；jit 与 eager 末位差改用 rtol 1e-13。哈希同上未重钉。
- `tests/flux/test_voxel_fluxes.py`：参考式加凝露绕过 rs、删 Kondo–Ishida、删干土截断与 θref/θ 缩放。
- `tests/solve/test_voxel_node.py`：参考式删 Kondo–Ishida；水面与土壤 LE 凝露绕过 rss；土壤（θ = 0.02）不再 LE = 0。
- `tests/solve/test_voxel_stability.py`：`VoxelStabilityStep` 多了第 9 项 w*，比较前 8 项。
- 其余对照测试（`faceteb_reference/native.json`、`voxeleb_reference/*.json`、各 `test_native_*`、`test_facet_history_kernels` 等）是旧引擎的二进制输出或现场编译的原生程序，**需在主代理重建引擎后重新生成 / 重新钉哈希**，本代理没有改。
- 文档：`docs/python-tasks.md` 3.6 节加 stream-growth 统一说明；`python/stream-jax/docs/unified-modules.md` 新增 4.1 节（共用库与各关系在 StreamJAX 的位置），并改两处旧引用；`python/stream-jax/registry/modules.md` 34 行加注（自由对流两行改 route X / none / V0，其余注明新式并标“V2 待引擎重建后重新对照”）；`tools/check_registry.py` 只报一个原有错误（`geometry.effective_lai@st` 源路径不存在，与本次无关）。

## 2. 未做与理由

1. **fe 非叶固体的 V 仍是参考风**（引擎用 `windAtHeight` 把有效风换到面心高度；墙用 U_can、屋面用屋顶风）。Python 的 `ObjectEnv.wind` 由 `facet_forward._attach_boundary` 填参考风，没有面元高度与所在柱的 d、z0；改要在求解器里加逐面元廓线换算，量大，留作后续。水面已用对数律（不受影响）。
2. **fe 城市街谷路径（`solve/facet_canyon.py`）中的冠层柱 aero 不用 w\***：街谷闭合自带 w*（墙、路面用），冠层柱阻抗的求值函数签名不带 w*；只影响有城市街谷且有植被柱的场景。
3. **水面 1/L 取中性**（fe 水面 ra 与 ve 水面都用调用处给的 1/L；fe 物体核内没有柱 1/L，取 0）。
4. **VoxelEB 城市行道树**：引擎为 bulk(kB = 0) + 每片叶边界层 ×2、叶处风取 `windAtHeight`；Python 仍用城市整体阻抗（没有体元离地高度输入）。船体 R_f 1.11（引擎 thermalClass 2）Python 未区分，用 1.52。
5. **ve Johansen 的 λ 不随局部含水量变**（见 §1 表 §1.16）。
6. **原生对照测试与黄金数据**：见 §1.2，需引擎重建后统一重生成。
7. A21（stream-inv LSCT）按要求未动；§1.20（SPA）不在本阶段 Python 范围。

## 3. 测试结果

环境：无 JAX 的 `C:\work\miniconda\python.exe`；另外发现本机有 JAX 环境 `C:\work\streamsim\scratch\py\jax-env`（jax 0.8.3，见 `docs/python-tasks.md` 3.4），也用它跑了 StreamJAX 测试。日志都在 `param-audit/`。

| 检查 | 结果 |
|---|---|
| `py_compile` stream-jax / stream-growth / stream-core 全部 245 个 .py | 0 失败 |
| `settings/engine_settings.py check` | OK |
| 被删键引用检查 `pyf_keyrefs.py`（对比 pyf-start 备份，89 个被删键） | 代码中 0 处引用 |
| `tests/test_core_contracts.py`（不依赖 JAX，pytest） | 8 passed |
| `tools/check_registry.py` | 只有 1 个原有错误（`geometry.effective_lai@st` 源文件不存在，与本次无关） |
| 冒烟 `pyf2_smoke.py`（numpy 路径；fakejax 替身） | **44 passed / 0 failed**：`unified_exchange` numpy 与 `models/engine/tests/unified/unified_exchange_vectors.txt` 逐值比对 440 个值 0 失败、最大相对差 0（含 unify-st 最后一次改库后重新生成的向量）；C++ 112 / GLSL 109 个常数与 `[common.param.unified]` 一致；fe/st/ve 冠层、kB⁻¹ 方案数组、水面 Charnock、DOE-2、圆柱、城市街谷、Collatz（fe engine/exact、ve、st）、Farquhar、凝露、Sellers、长波回退、土柱、Johansen、设置缺省；stream-growth Tetens（−10/0/20/35 °C）与 NOAA 赤纬、Spencer 距离（doy 1/80/172/266/355）与引擎式逐点一致到 1e-12 |
| 同一冒烟在真 JAX 下（`PYF2_REALJAX=1`） | 44 passed / 0 failed |
| 冒烟 `pyf2_smoke2.py`（fakejax） | FacetEB 水面 H = scale·ρcp/ra_water·ΔT 与 `water_conductance` 一致；fe 柱稳定度给出有限 w* |
| ue.ball_berry_solve 的 JAX 隐函数导数 vs 收紧容差（1e-13 ppm）的中心差分 | 相对差 ≤ 8e-9（导数正确；用 1e-6 ppm 容差的有限差分会有 1e-4–1e-3 的量化噪声） |
| H = 0 时 fe/st/ve 冠层阻抗的 jacfwd / jacrev | 全部有限（unify-st 改库后，`pow(max(|T*|, 1e-12), ¼)`） |
| pytest（JAX，`-p pyf2_rehash`：把测试里钉住的引擎源码哈希改为当前文件的哈希，只为让数值断言能跑） `tests/aero tests/flux tests/leaf tests/solve/test_voxel_node.py tests/solve/test_voxel_stability.py` | **109 passed，0 failed**，55 errors 全是收集/准备阶段：31 个现场编译原生程序需要 `c++`（本机只有 MSVC），24 个是写在函数里的源码哈希守卫（`aeresist.comp`、`energy.comp`，插件改不到） |
| pytest 其余目录（同样方式） | forcing 38 passed / 36 errors，storage 3 / 43 errors，optics 16 / 22 errors，obs 29 / 31 errors，radiation 23 passed / 4 failed / 3 errors，inv 7 passed / 3 failed / 3 errors，io 53 passed / 11 failed，solve（全目录）20 passed / 16 failed / 8 errors。errors 都是 `c++` 缺失或哈希守卫；failed 分三类：(1) 与旧引擎的黄金输出 / 原生 GPU 结果比对（`test_native_building_energy`、`test_native_voxel_eb_project`、`test_native_voxel_canopy_project`、`test_native_pixel_raster`、`test_facet_project_native`、`test_pixel_eb_inverse` 的 crop / snow_water，后者在 12-06 的基线里已经失败），物理改了必然不同，需引擎重建后重生成；(2) 环境问题：`gbk` 解码 UTF-8 文件、缺 `tools/test-diffuse-directions.cpp`（radiation、inv 各一部分）；(3) `test_stream_time_march.py::test_exact_time_march_differentiates_through_soil_history[depth]`：80 个元素中 2 个相对差 3.9e-5（容差 1e-5；绝对差 4.4e-7，低于同测试对小元素用的 5e-7），属于 FD 噪声边缘；`[surface]` 在加了 STREAM 精确模式的 Ball–Berry 收紧容差后通过（修之前 surface / depth 都有 0.06–0.4 % 的差，来自 1e-6 ppm 二分的量化） |
| 改过的测试单独复跑 | `test_facet_resistance.py` 13 passed（另 1 个需 `c++`）；`test_voxel_aerodynamics.py`、`test_histream_soil_surface.py`、`test_voxel_fluxes.py`、`test_voxel_node.py`、`test_voxel_stability.py` 全部通过 |

## 4. 与其他代理的协调

- unify-st：Ball–Berry 40 次 / 1e-6 ppm（Python 不写死，engine 模式用库缺省）、`water_z0h_max`；本代理报告了 `kb_yang2008` 在 H = 0 时 JAX 导数为 NaN，主代理决定三语言统一改为 `pow(max(|T*|, 1e-12), ¼)`（新键 `yang_tstar_min`），Python 侧原先加的停梯度包装已按要求删除，改为直接调库，复验 H = 0 梯度有限。
- unify-hs2：确认 ve 常数 rss 不再按 θref/θ 缩放（与 Python 一致）、w* 不论 MOST 开关每轮更新并 0.5 欠松弛（Python fe/ve 已同样实现）、λp/λf 缺省 0.3/λp、Ball–Berry gb = velocityToMolar(2/raa_perface)（Python 取每面阻抗的一半作每片叶阻抗，一致）。
- 遗留给主代理：引擎重建后重钉 StreamJAX 测试里的源码哈希、重生成 `faceteb_reference/`、`voxeleb_reference/`、`pixel_*` 等黄金数据，再跑一遍原生对照（需要 POSIX 风格 `c++`）。

## 5. 产物与脚本

`param-audit/`：`pyf2_diff.py`（与备份逐行 diff）、`pyf2_prev.diff`（前任改动）、`pyf2_edit.py`（字面替换工具）、`pyf2_registry.py`（注册表加注）、`pyf2_smoke.py` / `pyf2_smoke2.py`（冒烟）、`pyf2_rehash.py`（pytest 插件：重钉哈希）、`fakejax/`（前任的 numpy 版 jax，本代理加了 `jax.ops`）、`pyf2-pytest-*.log`。备份：`backup-20261208-pyf-start`（前任起点）、`backup-20261208-pyf2-start`（本代理起点）。

## 6. 收尾（unify-pyf3，2026-12-08 22:40）

补齐第 2 节 1–5 项（第 6、7 项不变）。路径相对 `python/stream-jax/streamjax/`，行号为改后文件。

| 第 2 节 | 引擎依据 | Python 改动 |
|---|---|---|
| 1. fe 非叶物体 V | `facetrtcore.cpp:7621-7646 updateObjectExchange`：V = `windAtHeight(U_eff, a.effectiveHeight, 面心高 − 柱地面 − d, z0, 柱 1/L)`；墙 U_can、屋面屋顶风；每次稳定度/w* 更新后重算（:8171-8176） | `aero/resistance.py` 新 `facet_column_profile`（z − d、d、z0，与 `_canopy_fe` 同一 smoothstep 混合，= energyphysics.h:403-409）、`object_wind`；`solve/facet_coupling.py` `column_object_winds`、`_replace_resistances`（ShellEnv/WallEnv 的 `body.wind` 随柱 aero 每次求值更新）；`ColumnBoundary.facet_height_above_ground`（`solve/facet_time_march.py`），io 在 `_column_layout` 里按 `column_structure` 同一柱地面求出（`io/histream_facet_eb.py`）；`facet_forward._attach_boundary` 只给参考风初值（文档已注明）。不给面元高度时保留输入的物体风（旧 API 行为） |
| 2. fe 街谷冠层柱 aero 的 w* | 引擎只有一个 w*（场景平均显热，:8148-8172），街谷交换 `macdonaldExchange(…, effectiveWind())`，冠层柱、物体都用它 | `solve/facet_canyon.py` 重写：闭合未知量（街谷气温, w*）中的 w* 改为场景 w*（全部面元代表面显热 × 面积 / 场景占地面积，`FacetUrbanBoundary.footprint_area`，有柱边界时 = Σ柱面积；参考气温取环境气温；0.5 欠松弛）；`canyon_engine_sweep` 与精确路径（`couple_with_stability(gust_speed=…)` 固定 w*，不再另解一个 w*）的冠层柱 aero、物体风都用它。顺带与引擎同式：w* 先并入参考风再求屋顶风 / U_can / outlet / 路面（`aero/urban_canyon.py`，原 hypot(U_can, w*) 第二种做法删除，outlet 改 ρcp/bulkResistance(kB⁻¹ = 0)，路面 ν 用气温气压）；墙、屋面改为逐面元 DOE-2（V = U_can / 屋顶风，各自 ΔT、cosΣ、R_f、convectiveScale、面数），不再用统一覆盖系数；街谷气温闭合用各墙面元 g_i（= facetrtcore.cpp:7811-7828），收敛只看街谷气温。toml 删除 `fe.tol.urban_relative_conductance`、`fe.control.urban_surface_relaxation`（留注释） |
| 3. 水面 1/L | 水面 ra 用所在柱 `columnInverseL`（:7627、:7640-7643） | `ObjectEnv.inverse_l`（`solve/node_balance.py`），由 `_replace_resistances` 按柱填入；`_object_flux_fe` 的 `water_conductance(..., body.inverse_l)`；水面 V = 参考有效风 U_eff。ve 水面原本就用场景 1/L（与 `aeresist.comp waterRaa` 相同），未改 |
| 4. VoxelEB 城市行道树 | `aeresist.comp:313-320`：公共路径 `ue_bulkResistance(z − d, z0m, 0, u, invL)`（植被 kB⁻¹ = 0），raa = 2·(LAI·above + 70√(w/u_leaf))，u_leaf = `windAtHeight(u, z − d, heightAboveGround − d, z0m, invL)`；heightAboveGround = max((voxelId.y + 0.5)·scale, 0.01)（:290） | `aero/voxel.py _voxel_aerodynamics_ve` “行道树”段，同式；新 `VoxelAeroOptions.height_above_ground`（io 由体元行号求：`max((iy − 0.5)·depth, 0.01)`，iy 比引擎 voxelId.y 多一格，结果相同；未给时叶处高度取冠高）。**kB⁻¹ = 0 的理由**（主代理裁定，引擎不改）：规范 §1.4 的 kB⁻¹ 只用于裸土 / 不透水面 / 水面的整体阻抗；植被叶片的公共路径是动量型，与 st 冠层网络 rai + rar + rac 不含 kB⁻¹ 同一做法；城市地面仍用 Kanda。我先按 Kanda 实现并报告了 :316，主代理回复后已改回 kB⁻¹ = 0 |
| 4b. 船体 R_f | `fluid_coupling.glsl:336-352 voxelDoe2Coefficient`：thermalClass 2 → 1.11，其余 1.52，乘 max(convectiveScale, 0.1)，h 与斜率按每个状态的 ΔT | `aero/voxel.py` 新 `solid_roughness(thermal_class)`、`voxel_doe2_exchange`（h 与 d(hΔT)/dT，同 GLSL 斜率式，经 JAX 自动微分核对）；`_forced_conductance_ve` 平面也乘 max(scale, 0.1)（原缺）；`VoxelAeroInput.thermal_class`、`cos_tilt`；`VoxelForcing.solid_wind / cos_tilt / roughness / convective_scale`，`solve/voxel_node._fluxes` 对 building 按状态 ΔT 求 DOE-2（原固定 ΔT = 0、cosΣ = 0）；io：枝干 thermalClass 1，其余 0（船体材质本适配器仍不支持），cosΣ 按 faceId（1–4 → 0，5 → 1，中心体元无网格法线取引擎回退 1，`io/histream_voxel_eb._cos_tilt`）。同一关系的 V：ve 固体也改为面心局地风（`VoxelAero.solid_wind`：流场贴面风 / 冠内指数 / 冠上与裸地对数廓线 / 城市廓线，城市墙、屋面可给 `canyon_wind`、`roof_wind`，同 aeresist.comp:121-128、:301-307、:346-348、:390-393）。fe io 的 R_f 也补了吃水线 / 航速材质 1.11（roughnessOf） |
| 5. ve Johansen λ | `fluid_coupling.glsl:87-102 localSoilThermal`：λ、C 按局部 θ，referenceMoisture = θ | `storage/voxel_history.prepare_history(johansen=…)`：土壤方法 1/2 用局部含水量求 Johansen k、C（rhos = C/cs），参考含水量取局部 θ（不再叠加 4.186e6·(θ − θref)）；`VoxelGroup.johansen`，io 对 thermalMethod = johansen 的土壤置 True |

文档：`python/stream-jax/docs/unified-modules.md` 4.1 节表后加“收尾”四条；水面一行注明 1/L 来源。测试：`tests/aero/test_voxel_aerodynamics.py` 的平面参考式补 max(scale, 0.1)（与引擎 voxelDoe2Coefficient 一致）。

检查（日志 `param-audit/pyf3-*`）：

| 检查 | 结果 |
|---|---|
| py_compile stream-jax / stream-growth / stream-core 245 个 .py | 0 失败 |
| `settings/engine_settings.py check` | OK（删 2 键后） |
| `tests/test_core_contracts.py`（无 JAX） | 8 passed |
| `tools/check_registry.py` | 只有原有 1 个错误（effective_lai 源路径） |
| `pyf3_smoke.py`（JAX x64） | 12/12 PASS：裸地柱 V 与 `ue.wind_at_height` 逐位相同；`facet_column_profile` 的 z − d 与 `canopy()` 相同；fe 物体 / 水面 × engine / exact 都收敛，w*、柱 1/L 有限；6 m 面心 V（2.91）< U_eff（3.13）；街谷 engine / exact 收敛，exact 路径 dT/dU 的 jacfwd 与中心差分一致；`urban_canyon(gust)` = `urban_canyon(U_eff)` |
| `pyf3_smoke2.py`（JAX x64） | 10/10 PASS：行道树 raa 与按引擎式独立写出的值相等（93.479685）；城市固体 V、非城市冠内 / 冠上 / 裸地固体 V 与引擎式相等；DOE-2 斜率 = 自动微分 d(hΔT)/dT（R_f 1.52、1.11）；局部 Johansen 的 λ、C 与 `ue.johansen_soil_thermal(θs, θ)` 相等，constant 不变 |
| pytest（JAX，`-p pyf2_rehash`）tests/aero | 56 passed，28 errors（与 pyf2 基线相同，均为缺 `c++` / 函数内哈希守卫）；改 `test_voxel_aerodynamics.py` 参考式前 4 个平面用例因 scale 失败，改后通过 |
| tests/flux、tests/leaf | 26 passed / 16 errors，7 passed / 11 errors（与基线完全相同） |
| tests/solve（全目录，22 min） | 32 passed，4 failed，8 errors（基线 20 / 16 / 8）。4 个失败：`test_facet_project_native` 3 个（与旧引擎黄金输出比对，基线即失败，需引擎重建后重生成）与 `test_stream_time_march[depth]`（基线已有的 FD 噪声边缘，与本次无关）；8 errors 为 `c++` 缺失 / PixelEB 源码哈希守卫 |
| tests/io（9 min） | 53 passed，11 failed：与 pyf2 基线同一组 11 个（`test_native_building_energy`、`test_native_pixel_raster`、`test_native_voxel_canopy_project`、`test_native_voxel_eb_project`、`test_voxel_nanovdb`），全是与旧引擎黄金输出的 AssertionError 或缺 `c++`，没有新的异常；VoxelEB / FacetEB 工程路径都跑通了改过的代码 |

仍未做：第 2 节 6（原生对照与黄金数据重生成，等引擎重建）、7（A21、§1.20 不在本阶段）；Python VoxelEB 仍不支持城市街谷闭合与船体材质（io 拒绝，行为未变），城市墙 / 屋面风只能经 `VoxelAeroOptions.canyon_wind / roof_wind` 由调用方给出。