# Python 侧参数统一报告（unify-py，2026-12-08）

依据：`scratch/param-audit/canonical.md`（含主代理补充：热红外观测 σ 按类型取 lst 1 K / brightness 0.5 K；STREAM 光合回退 60 / 8 / [0.2, 0.3, 288, 313, 328]，vcmax 按光合途径 C3/C4 → 60、none → 0）。
范围：`C:\work\streamstudio\python\` 各包（未碰 vendor、site-packages、`__pycache__`）与 `docs/python-tasks.md`。未改 `models/`、`server/`、`src/`、`classes.json`。
所有改动处都有 `2026-12-08 参数统一` 注释。行号是改后的行号。

## 一、单一定义

| 新增 / 改造 | 内容 |
|---|---|
| `python/stream-core/streamcore/unified_params.py`（新文件） | Python 侧（stream-core / inv / sensors / normal）共用缺省：`LEAF_EMISSIVITY 0.975`、`SOIL_EMISSIVITY 0.955`、`HOTSPOT 0.2`、`SCATTERING_FACTOR 0.05`、`LST_WAVELENGTH_UM 10.5`、`ATMOSPHERE_CO2_PPM 380`、`PRODUCT_TEMPERATURE_RANGE_K (200, 380)`、`COMPONENT_INPUT_RANGE_K (150, 400)`、`SOIL_MOISTURE_RANGE (0.05, 0.55)`。纯常数，无第三方依赖 |
| `streamcore/radiometry.py:11–14` | Planck 常数唯一定义 `C1_UM = 1.19104297239718841e8`、`C2_UM_K = 14387.768775039338`（CODATA 2018 全精度） |
| `streamgrowth/atmosphere.py:17–36` | `ATMOSPHERE_CO2_PPM`：从源码树读 `models/engine/resources/stream/classes.json` 的 `atmosphere.co2`，读不到或不合理（不在 150–2000）时回退 380，不报错。stream-growth 不依赖 streamcore，所以单独放这里 |
| stream-jax | 仍以 `settings/defaults.toml` 为单一定义；字面量改为读 toml |

## 二、改动清单

### 1. Planck 常数（CODATA 2018）
| 变量 | 旧值 → 新值 | 文件:行号 | 影响 |
|---|---|---|---|
| `C1_UM`、`C2_UM_K` | 1.191042972e8 / 1.438776877e4（截断）→ 全精度 CODATA | `stream-core/streamcore/radiometry.py:11–14` | 数值差 < 1e-9 相对，可忽略 |
| `planck_c1`、`planck_c2`（TiRT 旧值） | 11910.439340652 / 14388.291040407 → `C1_UM/1e4`、`C2_UM_K` | `radiometry.py:67–71` | LSCT2 / LSCT3 全链（`component_tasks`、`lsct_window`、`lsct3_scene_kernel`、`slstr_lsct2_batch`）都引用它；10 µm、300 K 亮温约差 0.011 K |
| physicsF 的 c1、c2 | 同上 TiRT 旧值 → 引用 `streamcore.radiometry` | `stream-inv/streaminv/rt/physicsF.py:9–11,15–16,30–31` | `rt/hom.py`（LSCT 的均质冠层）随之改变 |
| numba 磁盘缓存 | — | `stream-sensors/streamsensors/slstr/slstr_lsct2_batch.py:26–27`（加注释） | 改变文件时间戳，使冻结了旧 C1/C2（TiRT、10.8 µm）的 `cache=True` 缓存失效 |

### 2. 发射率缺省
| 变量 | 旧值 → 新值 | 文件:行号 | 影响 |
|---|---|---|---|
| 分裂窗缺叶片发射率时的常数 | 0.985 → 0.975（`LEAF_EMISSIVITY`），降级消息同步 | `stream-core/streamcore/tasks/inversion.py:84–89` | `inv.split_window` 只给土壤发射率 + LAI 时 |
| `inv.lsct2/lsct3` `defaultEmissivitySoil` / `defaultEmissivityLeaf` | 0.96 / 0.98 → 0.955 / 0.975 | `stream-core/streamcore/tasks/__init__.py:236,240–241` | 缺发射率输入时的组分温度 |
| `Hom.emissivity_leaf` 类缺省 | 0.985 → 0.975 | `stream-inv/streaminv/rt/hom.py:48–49` | 只在调用方不 `set_optical` 时生效 |
| toml `st.param.leaf.emissivity_broadband` | 0.985 → 0.975 | `stream-jax/settings/defaults.toml:847` | `stream_surface()` 无地类时的缺省（`stream_node_balance.py:52`） |
| StreamJAX EB 叶片发射率规则 | EB 原用 toml 0.985、成像用地类 1 − reflTir − transTir → EB 与成像都用地类 1 − reflTir − transTir（回退 0.025 / 0 → 0.975）；`energy.leafEmissivity` 写了才覆盖，并同时作用于 EB 与热红外成像 / 反演 | `stream-jax/streamjax/io/stream_project.py:285–293` | EB 叶温、LST、反演 / 同化的观测算子 |
| autograd demo 叶片发射率 | 0.985 → 0.975 | `stream-inv/examples/autograd-demo/stream_inverse.py:335,343` | 只影响 demo |

### 3. 热点参数
| 变量 | 旧值 → 新值 | 文件:行号 | 影响 |
|---|---|---|---|
| `lsct3_staged.HOTSPOT` | 0.25 → 0.2（`HOTSPOT`） | `stream-inv/streaminv/lsct3_staged.py:57` | `inv.lsct3` 三组分权重；整景核与逐窗口路径同源 |
其余：`rt/hom.py:42` 已是 0.2；StreamJAX 按地类（toml 回退 0.2），未改。

### 4. 多次散射因子
| 变量 | 旧值 → 新值 | 文件:行号 | 影响 |
|---|---|---|---|
| `effective_emissivity(scattering_factor=)`、`retrieve_dual_channel_lst(scattering_factor=)` | 0.75 → 0.05 | `stream-inv/streaminv/lst.py:14–15,152,195` | 分裂窗混合像元发射率（传感器 LST 流程） |
| `inv.split_window` 参数 `scatteringFactor` | 0.75 → 0.05 | `stream-core/streamcore/tasks/__init__.py:202–203` | 同上（任务入口） |
| `lsct.cal_rad_from_lst`、`cal_rad_from_lst_fvc` 的 `F` | 0.75 → 0.05 | `stream-inv/streaminv/lsct.py:242,353` | LS4T 线性 / 窗口组分温度（无任务入口） |

### 5. LST 代表波长
| 变量 | 旧值 → 新值 | 文件:行号 | 影响 |
|---|---|---|---|
| `slstr_lsct2_v2_0.WL` | 10.8 → 10.5 | `stream-sensors/streamsensors/slstr/slstr_lsct2_v2_0.py:17` | SLSTR2.x 全部；`slstr_lsct2_scene` 从这里导入 |
| `component_tasks.LS4T_WAVELENGTH_UM` | 10.8 → 10.5（与 `v20.WL` 一致，整景核走磁盘缓存的快路径），文档字符串同步 | `stream-core/streamcore/tasks/component_tasks.py:39,188,192,221–223,243` | — |
| `inv.lsct2/lsct3` 参数 `wavelengthUm` | 10.8 → 10.5 | `stream-core/streamcore/tasks/__init__.py:237` | 组分温度任务 |
| `lsct3_staged.DEFAULT_WAVELENGTH_UM` | 10.8 → 10.5 | `stream-inv/streaminv/lsct3_staged.py:56` | 同上 |
| `physicsF.planck / inv_planck` 缺省 | 10.8 → 10.5 | `physicsF.py:14,29` | 只影响不传波长的调用 |
| `lsct.py` / `lsct_window.py` 约束函数 `wl` 缺省 | 10.8 → 10.5 | `lsct.py:378,403,447,476`；`lsct_window.py:49,74,118` | 同上 |
| StreamJAX 同化 `lstWavelengthUm` 缺省 | 字面量 10.5 → 读 toml `lst_wavelength_nm`（值不变） | `stream_project.py:823`；`stream_assimilation.py:45` | 无数值变化 |

### 6. 反演 / 同化缺省（StreamJAX）
| 变量 | 旧值 → 新值 | 文件:行号 | 影响 |
|---|---|---|---|
| `[st.param.inversion] prior_correlation` | 0.0 → 0.25 | `defaults.toml:953` | `retrieve_components` 缺省先验 |
| `[st.param.inversion] window`（新键） | 代码写死 1 → 3 | `defaults.toml:954`；`stream_project.py:458,752` | 未写 `inversion.window` 的 LSCT 工程改为 3×3 同地类窗口 |
| 观测 σ 缺省 | 单一 `sigma = 0.5`（toml）与工程 `observations[].sigma` 缺省 0.5 → 按类型：lst 1 K、brightness 0.5 K（新键 `sigma_lst`、`sigma_brightness`，删除旧键 `sigma`） | `defaults.toml:956–958`；`stream_project.py:482–485`；`streamjax/inv/stream.py:207–210,226–227,314` | 未写 σ 的 LST 观测权重减半；brightness 不变 |
| 先验 sd / correlation 校验缺省 | 字面量 5.0 / 0.0 → 读 toml（5 / 0.25） | `stream_project.py:460–463` | 只影响校验 |
| `[st.param.assimilation] temperature_correlation` | 0.5 → 0.25 | `defaults.toml:963` | `assimilation_prior` 温度先验相关 |
| 同化观测 σ、反射率 σ 缺省 | 字面量 2 / 0.5 / 1 / 0.02 → 读 toml（值不变） | `stream_assimilation.py:42–50,83` | 无数值变化 |

### 7. CO₂（生长模块）
| 变量 | 旧值 → 新值 | 文件:行号 | 影响 |
|---|---|---|---|
| `CropConfig.co2` | 415 → 380 | `stream-growth/streamgrowth/crop.py:54` | 作物 RUE 的 CO2 修正 |
| `cropgrow` setup `co2` | 415 → 380 | `cropgrow.py:127` | 同上 |
| `GrassSetup.co2` | 415 → 380 | `grass.py:77` | 草地 |
| 果园两处 `co2` | 415 → 380 | `orchard.py:78,339` | 果园 |
| `run_scene(co2=)` | 415 → 380 | `scene.py:35–36,139` | 整景 |
| 3-PG `Site.co2`、`simulate(co2=)` | 400 → 380 | `threepg.py:34–35,98,234` | 森林 |
| 任务参数 `co2`（growth.crop / orchard / forest / grass / scene / stream 共 6 处） | 415 / 400 → 380 | `stream-core/streamcore/tasks/__init__.py:30`（`_CO2_PPM`）及各任务 `co2` 参数 | 任务缺省 |
施肥参考浓度 360（`cropgrow.py:200`、`grass.py:123`、`orchard.py:130`）是另一个变量，未改。

### 8. 温度有效域
| 变量 | 旧值 → 新值 | 文件:行号 | 影响 |
|---|---|---|---|
| `SplitWindowModel.valid_temperature_range_k` | (220, 365) → (200, 380) | `stream-inv/streaminv/lst.py:29` | 分裂窗 LST 的 OUT_OF_RANGE 判定 |
| `legacy_split_window_model` 缺省、`load_split_window_model` 缺元数据时 | (220, 365) → (200, 380) | `stream-inv/streaminv/calibration.py:10–11,22,84` | 同上 |
| `inv.split_window` / `sensors.read` 参数 `validRangeK` | [220, 365] → [200, 380] | `tasks/__init__.py:202,207,444–445` | 同上 |
| `inv.lsct3` 参数 `validRangeK`、`lsct3_staged.OUTPUT_RANGE_K` | [285, 400] → [200, 380] | `tasks/__init__.py:276–277`；`lsct3_staged.py:69` | 三组分终解验收；`inputMinimumK` 285（白天输入筛选）未改 |
| `lsct3_staged.INPUT_RANGE_K`（单视角输入 LST 基本有效范围） | (200, 360) → (200, 380) | `lsct3_staged.py:70` | 360–380 K 的输入 LST 不再判无效 |
| LST 角度归一化工作台 | 220–365 → 200–380（输入与结果检查） | `stream-normal/streamnormal/workbench.py:11–12,45,90–91` | 这里越界会报错，放宽后中止更少 |
| StreamJAX 组分温度输入检查 | 100–400 → 150–400 | `stream-jax/streamjax/io/stream_project.py:359–360` | 100–150 K 的组分温度输入当 NaN |

### 9. 土壤含水量截断
| 变量 | 旧值 → 新值 | 文件:行号 | 影响 |
|---|---|---|---|
| StreamJAX 土壤含水量范围（新键，单一定义） | — → `[st.limit] soil_moisture_min = 0.05`、`soil_moisture_max = 0.55`（对应引擎 config.h kSoilMoistureMin/Max） | `stream-jax/settings/defaults.toml:903–907` | 下面三处共用 |
| StreamJAX 用户栅格 `_user_moisture` | 写死 0.05 / 0.55 → 读 `st.limit.soil_moisture_min/max`（大于 1 按百分数，规则不变） | `stream-jax/streamjax/io/stream_project.py:410–416,632,648` | 无数值变化 |
| StreamJAX 强迫 swvl1（ERA5）路径 | 不截断 → 与用户栅格同一规则（大于 1 按百分数，截到 0.05–0.55） | `stream_project.py:629–630` | 强迫土壤水分在 0.05–0.55 之外的像元，EB 结果会变（与引擎一致） |
| 同化控制量上下界 | `[st.param.assimilation] moisture_min / max` 0.02 / 0.60 → 删去两键，改读 `st.limit.soil_moisture_min/max`（0.05 / 0.55） | `defaults.toml:969`（删除说明）；`stream-jax/streamjax/inv/stream.py:439–440` | 同化土壤水分控制量的上下界 |
| growth.stream 写给 STREAM 的土壤水分栅格 | `clip(0.01, 0.6)` → 大于 1 按百分数 ÷100，再 `clip(0.05, 0.55)`（streamcore `SOIL_MOISTURE_RANGE`） | `stream-core/streamcore/tasks/growth_tasks.py:1195–1199` | 生成的影像工程土壤水分 |

### 10. 3D 回退值镜像（对齐 fileio_json.cpp / facetrtcore.cpp 的新回退值）与 σ
| 变量 | 旧值 → 新值 | 文件:行号 | 影响 |
|---|---|---|---|
| VoxelEB 叶片 Vcmax / m / Tcor | 80 / 9 / 0 → 60 / 8 / 1 | `stream-jax/streamjax/io/histream_voxel_eb.py:98–102` | 工程缺字段时 |
| VoxelEB 土壤 rss / rhos | 2000 / 1800 → 200 / 1100（cs×rhos = 1.298e6） | `histream_voxel_eb.py:283–288` | 同上 |
| FacetEB 叶片 Tcor | 0 → 1 | `stream-jax/streamjax/io/histream_facet_eb.py:260` | 同上 |
| FacetEB 单层墙 厚度 / λ / ρ / cp / 室内温度 | 0.2 / 1.4 / 2300 / 880 / 22 ℃ → 0.5 / 1.5 / 1000 / 1000 / 24 ℃ | `histream_facet_eb.py:271–279` | 同上 |
| FacetEB 土壤 rss / rhos | 2000（无定义材料 120）/ 1800 → 200 / 1100 | `histream_facet_eb.py:339–342` | 同上 |
| HiStream refTir 回退 | 0.05 → 0.025 | `stream-jax/streamjax/io/histream_rt.py:194–195` | 缺 refTir 的光谱材质，热红外发射率 0.95 → 0.975 |
| HiStream BSM brightness 回退 | 0.5 → 0.25 | `histream_rt.py:168` | 缺字段的 BSM 土壤光谱 |
| toml 水体混合深度 `fe/ve.param.water.mixing_depth` | 0.5 → 2.0 | `defaults.toml:333,656` | 镜像引擎新回退值（canonical 未列，属回退值镜像） |
| toml `fe.param.wall.indoor_temperature_default` | 295.15 → 297.15 K | `defaults.toml:396` | `make_slab` 缺省室内温度，与墙体回退 24 ℃ 一致 |
| toml `[st.param.class_defaults]` vcmax25 / ball_berry_slope / temperature_params | 50 / 9 / [0.2, 0.3, 281, 308, 328] → 60 / 8 / [0.2, 0.3, 288, 313, 328] | `defaults.toml:896–900` | 主代理确认 energy.h 同步改 |
| STREAM 地类缺 `photosynthesis.vcmax` 时 | 一律 0 → C3 / C4 用 class_defaults.vcmax25（60），光合途径 none 仍 0 | `stream_project.py:256–259` | 与 classes.cpp 新规则一致 |
| VoxelEB 发射 σ | `σ_CODATA × (5.6704 / 5.670374419)` → `σ_CODATA`（5.670374419e-8） | `stream-jax/streamjax/radiation/net.py:61–65` | 对应着色器统一为 5.670374419e-8 |
| 复刻着色器 σ 的测试参考值 | 5.6704 → 5.670374419 | `stream-jax/tests/leaf/test_voxel_physiology.py:176`、`tests/solve/test_voxel_node.py:61,68,148`、`tests/radiation/test_voxel_directions.py:81,125`、`tests/radiation/test_voxel_column_transfer.py:47`、`tests/radiation/test_voxel_faces.py:105` | 需要 JAX 才能运行；`test_voxel_physiology` 会编译着色器函数，所以要等着色器改动落地后才会通过 |

### 11. 文档 `docs/python-tasks.md`
- `:263` `inv.lsct3` 的 `validRangeK` 缺省 285–400 → 200–380。
- `:272` 缺省组分发射率 0.96 / 0.98 → 0.955 / 0.975。
- `:278` `wavelengthUm` 缺省 10.8 → 10.5；模块常数改为 10.5；`inv.lsct3` 热点参数缺省 0.2。
- `:300` 批处理核波长说明改为“`v20.WL`（2026-12-08 起 10.5，原 10.8）”。
- 验证记录（`:287`、`:328` 等）里的 10.8 µm 是当时的实测条件，保留原样。

### 12. ln10、π/2 与 σ 的旧近似值（主代理复查补充）

引擎已在 energy.cpp、urban_energy.cpp、functions.glsl、energy_math.glsl、cpu_soil_energy.cpp 改用精确 ln10，在 global.glsl PID2 与 aeresist.comp 中性分支改用精确 π/2。Python 侧对应修改如下：

| 变量 | 旧值 → 新值 | 文件:行号 | 影响 |
|---|---|---|---|
| es 斜率里的 ln10 | `fe/ve/st.param.vapor.slope_ln10 = 2.3026` 三份 → 合并为一个 `common.param.vapor.slope_ln10 = 2.302585092994046`（精确 ln10），原三处只留删除说明 | `stream-jax/settings/defaults.toml:49–51`（新键）、`:275`、`:538`、`:758`（删除说明） | `streamjax/flux/vapor.py:54` 读同名键，引用不变；FacetEB、VoxelEB、STREAM 的潜热 Newton 斜率约小 1.3e-5 相对 |
| 中性变体 ψm 的 π/2 | `ve.param.aero.legacy_pid2 = 1.557963` → 改名 `neutral_pid2 = 1.5707963267948966`（精确 π/2），来源注释更新 | `defaults.toml:546`；引用处 `stream-jax/streamjax/aero/voxel.py:63–64` | VoxelEB 不稳定层结的 ψm 增大约 0.0128 |
| 测试里镜像旧近似的参考公式 | 2.3026 → `np.log(10.)` / `f(2.302585092994046)`；1.557963 → `math.pi / 2` | `tests/solve/test_voxel_node.py:134`、`tests/leaf/test_voxel_physiology.py:179`、`tests/flux/test_voxel_fluxes.py:54`、`tests/flux/test_facet_surface_fluxes.py:61`、`tests/aero/test_voxel_aerodynamics.py:100` | 与引擎新值一致 |
| FacetEB 斜率断言 | “Newton 斜率比精确导数略大（0 < 差 < 1e-3）” → `assert_allclose(engine_slope, exact, rtol=1e-6)` | `tests/flux/test_facet_surface_fluxes.py:147–148` | 原断言依赖 2.3026 > ln10，引擎改精确值后不再成立 |
| autograd demo 的 σ（及 C1、C2） | `SIGMA = 5.67e-8` → 引用 `streamcore.unified_params.STEFAN_BOLTZMANN`（新增，5.670374419e-8，与 toml `common.const.stefan_boltzmann` 同值）；C1、C2 引用 `streamcore.radiometry`（值不变）。找不到 streamcore 时用同值常数，保证 demo 能单独运行 | `stream-inv/examples/autograd-demo/stream_inverse.py:67–76`；`stream-core/streamcore/unified_params.py:11–12` | 只影响 demo |

## 三、未改项和理由
1. **radiometry.py / physicsF.py 的“温度 < 100 当摄氏度”**（`radiometry.py:75,91,98`、`physicsF.py:18,23`）：与模块文档“Celsius is never guessed”矛盾。按要求只报告，不改。
2. **单位检查类的范围**：`streamcore/product.py:87` 150–400 K（不满足就抛“must use kelvin”），`slstr_data.py:134` 100–400、`dual_thermal.py:111` 100–500（大气顶亮温解码检查，同样抛错）。这些是单位检查，不是产品有效域；收紧会新增中止，未改。
3. **150–400 K 筛选（主代理已裁定保持）**：TVDI 输入（`tasks/applications.py:45`）和 stream-normal 的角度 / 时间 / 年循环 / 降尺度有效判定（`angle.py:80–81,113`、`time.py:56–57,81`、`kernels.py:162,189`、`annual.py:111,132`、`downscale.py:104`）都按“输入合理性检查 150–400 K”处理，不改。
4. **其它非产品有效域的范围**：StreamJAX 反演观测 150–400（`stream_project.py:740`，与 toml `temperature_search_min/max` 一致）、lsct3 `NUMERICAL_TEMPERATURE_RANGE_K` (120, 550)（优化变量的数值范围）、`INPUT_LST_MIN_K` 285（白天筛选）、FacetEB 初始气温夹 220–340 K（`histream_facet_eb.py:288,298,315`）。含义不同，未改。
5. **分裂窗 `defaultEmissivityShort/Long` 0.97 / 0.975**：这是两个波段的“有效发射率”常数，不是叶片发射率，canonical 没有列，未改。
6. **ERA5 土壤水分**：已按主代理补充处理，见第二节第 9 小节。
7. **growth 的凋萎点 / 田持参数截断** `0.01–0.6` 等（`growth_tasks.py:850`）：这是土壤参数，不是含水量输入，未改。
8. **外部参考模型常数**：3-PG λ 2.46e6、ρ 1.2；CO2 施肥参考 360；SPA；网络结构。按要求不改。
9. **stream-sim 的 OSSE 参数空间**（`hsml/params.py:52` soil_rss 500–6000、中心 2000；脚本 `--prior-sd 0.5`）：这是先验 / 训练域，不是缺字段回退值，未改。
10. **同化 `sigmaComponentK` 2 K**：主代理说明同化 σ 不变，只改为从 toml 读。
11. **HiStream PROSPECT 回退 Cw / Cdm 0.01**（`histream_rt.py:157`）与 STREAM 0.015 / 0.005 不同：canonical 未列，与引擎 fileio_json.cpp 一致，未改。
12. **生长库 Vcmax / Cab 与 classes.json 不一致**（审计第 8 条）、森林初始林分缺省（审计第 9 条）：canonical 未列，未改。
13. **LS4T 同步登记（已处理）**：经主代理授权，在 `tools/sync-ls4t-map.json` 的 `intentionalFixes` 末尾新增 25 条 `unify-20261208-*`，原因写“2026-12-08 参数统一，见 scratch/param-audit/canonical.md：……”。文件头 comment 也补了一句。登记覆盖 10 个 LS4T 来源文件：
    - `base/radiometry.py`、`base/rt/physicsF.py`、`base/rt/hom.py`；
    - `base/lst.py`、`base/calibration.py`、`base/lsct.py`、`base/lsct_window.py`；
    - `base/normalization/workbench.py`；
    - `base/slstr/slstr_lsct2_v2_0.py`、`base/slstr/slstr_lsct2_batch.py`。

    每条按源文件原文匹配 `find` / `replace`（带 `count`），重新同步时会重新施加。

    只读检查 `python -X utf8 tools/sync-ls4t.py --check`：登记前“目标与重新生成结果不同 10”、退出码 1；登记后“源文件变化 0，新增 0，移除 0；目标与重新生成结果不同 0”，退出码 0，有意修改 30 处（原 5 + 新 25）。没有执行真正的同步。

    为使目标与生成结果逐字节一致，对两个文件写入了生成器的输出（我先核对过：去掉换行和空行差异后内容相同）：
    - `streaminv/lst.py`：恢复 `SplitWindowModel` 一段被 edit 工具改成 LF 的 CRLF 行尾；
    - `streaminv/rt/physicsF.py`：导入后多一个空行，行尾同源文件。

    `python/sync-manifests/ls4t.json` 只在真正同步时重写，其中的 `targetSha256` 与 `intentionalFixes` 摘要暂时还是旧的，下次同步会更新。
14. **对照基准不再逐位一致**：`lsct3_staged` 原先与 EVO 案例脚本逐位一致（`docs/python-tasks.md:290`）。现在缺省为 10.5 µm、hotspot 0.2、输出域 200–380，要复现须显式传入原值（文件头注释已写明）。
15. **其它语言的 220–365**：stream-normal 工作台可能有 JS 对应实现（`src/`），不在本次范围。
16. **换行符**：`stream-jax/tests/radiation/test_voxel_directions.py` 改前检测到含 CRLF（可能是 CRLF 与 LF 混用）。用 edit 工具改后全文是 LF。edit 工具对纯 CRLF 文件会保留 CRLF（已用临时文件验证），所以这里可能是混用文件被统一成了 LF。原状无法恢复核对（没有 git），请留意。其余改动文件未见换行变化；改动前单独检查过的文件都是无 BOM 的 UTF-8 + LF。

## 四、测试结果（`C:\work\miniconda\python.exe`，本机没有 JAX）
- **py_compile**：36 个改动过的 .py 全部通过（0 失败）。`defaults.toml` 用 tomllib 解析通过。
- **stream-jax 设置**：`pytest tests/test_core_contracts.py` 8 passed；`python settings/engine_settings.py check` 输出 OK（fe 378 / ve 344 / st 342 键）。
- **冒烟脚本** `scratch/param-audit/unify_py_smoke.py`：23/23 PASS。检查了 Planck 常数与往返、physicsF 与 radiometry 一致、散射因子缺省、分裂窗有效域、Hom 发射率、lsct3 常数、`v20.WL` 与 `LS4T_WAVELENGTH_UM` 一致、任务注册表各缺省（含 6 个 co2 = 380）、生长模块 CO2 = 380（读到 classes.json）、工作台接受 375 K、lsct3 逐窗口合成场。lsct3 的 25 个窗口都有效，与真值差 ≤ 0.31 K；这是分阶段算法本身的近似误差，阈值按 0.5 K 设。
- **组分温度整景核自检**（一次性探针脚本，跑完已删除；需要 numba，本机有）：
  - `inv.lsct2` 在 10.5 µm 用 LS4T 批处理核（磁盘缓存路径），与标量函数最大差 0.0 K；
  - 10.8 µm 走重编译路径，最大差 0.0 K；
  - `inv.lsct3` 的 `self_test(10.5)` 最大差 2.2e-7 K。

  这说明新常数与新波长下整景核的缓存已正确失效并重建。
- **未运行**：依赖 JAX 的 stream-jax 测试（stream_project / 反演 / 同化 / HiStream / VoxelEB 相关）。其中 5 个测试文件的 σ 参考值已改为 5.670374419（见第二节第 10 小节），需在有 JAX 的环境、且着色器改动落地后再跑。强迫 swvl1 截断与同化上下界改动也只能在有 JAX 的环境验证。
- **补充改动之后复测**：
  - 4 个再次改动的文件 py_compile 通过；
  - `test_core_contracts` 8 passed，`engine_settings.py check` 输出 OK，`where limit.soil_moisture_min` 给出 st 0.05；
  - 冒烟脚本仍是 23/23；
  - `tools/sync-ls4t.py --check` 退出码 0。
- **ln10 / π/2 / σ 补充之后复测**：
  - 8 个改动文件 py_compile 通过；
  - `engine_settings.py check` 输出 OK；`where param.vapor.slope_ln10` 在 fe / ve / st 都给出 2.302585092994046（来自 defaults:common），`where param.aero.neutral_pid2` 在 ve 给出 1.5707963267948966；
  - `test_core_contracts` 8 passed；冒烟脚本 23/23；
  - `stream_inverse.py --demo` 跑通（success true，梯度相对误差 1.3e-8）。
  - 修改过的 5 个 JAX 测试需要 JAX，本机无法运行；`test_voxel_physiology` 会编译着色器源，要等着色器的 ln10 改动落地后才能通过。
