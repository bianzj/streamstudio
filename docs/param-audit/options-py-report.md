# 方法选项恢复与键名统一 —— Python 部分报告（opt-py，2026-12-09）

仓库 `C:\work\streamstudio`，起点 `895a946`，未提交。前任代理（两次因额度中断，未写报告）完成了大部分改动；本报告覆盖前任的改动（按 grep 逐键核对）和本轮补完的部分。`streamjax/physics/unified_exchange.py` 由 lib 代理负责，本轮未改。

## 1. 结构

- **取值表、整数编码、旧值别名只在共用库** `ue.OPTIONS` / `ue.parse_option`（lib 代理）。
- **`streamjax/core/method_options.py`（新建，前任写，本轮小改）**：工程键 → 规范取值的读取，一律调用 `ue.parse_option`：
  - `method(key, value, alias, default, implemented)`：新键优先 → 旧键/旧值别名 → `defaults.toml` 缺省（= 推荐值）；无效取值或本镜像未实现的取值 → 回退推荐值并 `warnings.warn`，不抛异常。
  - `stability`（含 `"prescribedL"`：没有给定 L 时，fe/ve 回退中性，st 回退 true，都发警告）、`heat_roughness`（只写正数 kB 视为 constant；constant 缺值时依次取地类常数，再取 `kb_constant_default` = 2.302585092994046；超过 25 夹到 25 并警告）、`deep_soil_temperature`、`soil_emissivity_model`、`soil_heat_method`、`stream_diffuse_split`。
  - `histream_project_methods(config, s, engine=)` 和 `stream_project_methods(energy, s)` 生成设置覆盖，由 `with_methods` 并入 Settings。
- **`settings/defaults.toml` `[common.method]`**：13 个方法键与工程键同名、同值、同默认：stabilityCorrection true，heatRoughnessMethod formula，urbanRoughnessMethod macdonald，longwaveFallback prata，skyAngularModel isotropic，canopyResistanceNetwork ground，soilBottomBoundary zeroFlux，soilResistanceMethod sellers，soilThermalMethod johansen（原 st constant），soilHeatMethod surface，photosynthesisModel collatz，diffuseSplit erbs（原 fixed），soilEmissivityModel hapke。
  - #14 的值只在 `[common.param.unified] indoor_convection = 7.69` 一处（重复的 `fe.param.wall.indoor_coefficient_default` 已删）。
  - 另新增 `kb_constant_default`、`rule_of_thumb_*`、`brutsaert_*`、`unsworth_*`、`sky_secant_max`、`sky_emissivity_min`，以及 `[common.param.aero] heat_roughness_kb`（三引擎共用，原只在 st）。
- **`core/settings.py` `KEY_ALIASES`**：旧 toml 键只作别名读取（`method.stability_correction`、`vegetation_temperature_method`、`soil_resistance`、`soil_thermal`、`soil_heat`、`param.shortwave_split.mode`、`param.wall.indoor_coefficient_default`），旧值经 `parse_option` 换成新取值名（0/1 → collatz/md12，moisture → johansen）。

## 2. 逐键接通情况（✓ = 读取并影响求解；含旧键别名）

| # | 键 | 读取位置（fe/ve 工程 · STREAM 工程） | 求解路径 |
|---|---|---|---|
| 1 | stabilityCorrection | `control.stabilityCorrection` · `temperature.energy.stabilityCorrection` | ✓ facet_stability / facet_coupling / facet_canyon / voxel_stability / voxel_time_march / stream_node_balance `_most` |
| 2 | heatRoughnessMethod (+heatRoughnessKb) | control · energy；只写正数 kB → constant；st 还读地类 `heatRoughnessKbConstant` | ✓ `param.aero.heat_roughness_kb` → `aero.resistance.bare_heat_roughness_kb`（fe/ve/st），st 走 `surface.heat_roughness_kb` |
| 3 | urbanRoughnessMethod | control · energy（只读：StreamJAX 没有 STREAM 城市能量平衡） | ✓ `aero/urban_canyon.py`、`aero/voxel.py` → `ue.urban_displacement_roughness`（ruleOfThumb：d = 0.7h，z0 = 0.1h） |
| 4 | longwaveFallback | control · energy | ✓ `forcing/sky_longwave.py`（fe facet_forward、ve `_sky_flux`）→ `ue.clear_sky_longwave_method`；fe/ve 的 none 当 prata 处理并警告。**本轮**：STREAM EB 已准备强迫缺 L↓ 时补齐（`stream_project._fill_longwave`），none → 报错（st 原义） |
| 5 | skyAngularModel | control · energy | **本轮**：STREAM 正向热成像、LST/LSCT 反演行、同化的反射天空项（`sky_longwave_for_view`，在 `stream_forward.py` 和 `stream_project.py` 三处）；VoxelEB / VoxelRT 相机天空像元（`radiation/voxel_rt.py`）。FacetEB / FacetRT 没有天空像元 → angular 回退 isotropic 并警告（引擎同样警告“无效果”） |
| 6 | canopyResistanceNetwork | control · energy | ✓ `ue.canopy_*` 分派：fe（resistance.py:226）、ve（voxel.py:171）、st（resistance.py:342，`scope_leaf_resistance_ground`） |
| 7 | soilBottomBoundary (+deepSoilTemperature) | control · energy | ✓ `storage/soil.column`：fe/ve 取材质 Tsoil（`deep_soil_temperature`，175–380 K 之外警告），st 取 `deepSoilTemperature`（K），没给则保持起转初始剖面的底温并警告（已准备强迫里没有 ERA5 stl4） |
| 8 | soilResistanceMethod | 材质 `params.soilResistanceMethod`（旧 rssMethod）· energy（旧 soilResistance.method；只写 value → constant；地类表） | ✓ `flux/soil_resistance.py` |
| 9 | soilThermalMethod | 材质 `params.soilThermalMethod`（旧 thermalMethod）· energy（旧 soilThermal，moisture → johansen） | ✓ fe/ve 材质 johansen 开关，st `stream_node_balance:166` |
| 10 | soilHeatMethod | `control.soilHeatMethod`（旧 soilTemperatureMethod、材质 params.method 0/1/2）· energy | ✓ fe/ve 逐材质方法码，st `stream_node_balance:171`、`time_march:94` |
| 11 | photosynthesisModel | control（旧 vegetationTemperatureMethod）· energy | ✓ node_balance / voxel_node；st 选 md12 → collatz 并警告（st 没有 md12，不新增实现） |
| 12 | diffuseSplit (+diffuseFraction) | `light.diffuseSplit`（旧 diffuseFractionMode）· energy（旧 diffuseFraction −1 → erbs，0–1 → fixed） | ✓ `histream_weather.py`、`forcing/shortwave_split.py`、stream_project（fixed 比例无效 → 0.2 并警告；RT 模式始终用固定比例） |
| 13 | soilEmissivityModel | `scene.background.soilEmissivityModel`（旧 heterogeneityEnabled / backgroundHeterogeneity）· energy | ✓ `histream_geometry`（hapke → 强度 angularEffectStrength，缺省 0.5；constant → 0）、stream_project `use_hapke` |
| 14 | indoorHeatTransferCoefficient | 材质 `params.indoorHeatTransferCoefficient`（fe）；缺省 `param.unified.indoor_convection` | ✓ `storage/wall.py`、`histream_facet_eb.py:293`；STREAM `surface.urban[]` 在 StreamJAX 里没有对应的能量平衡（镜像原本没有，不新增） |

## 3. 本轮补完的内容

1. **`forcing/sky_longwave.py`**：新增 `sky_longwave_for_view(longwave, view_zenith_deg, model=None, air_temperature=None)`。
   - isotropic：原样返回 L↓（逐位不变）。
   - angular：返回 π·L(θ)，L(θ) 由 `ue.sky_angular_radiance` 计算（Unsworth & Monteith 1975，归一使 ∫L cosθ dΩ = L↓），对应 C++ `skyTemperatureForView`。气温缺失时用参考半球发射率。
   - L↓ 无效或天顶角非有限时原样返回。
2. **`solve/stream_forward.py`**：热成像的 `sky_longwave` 改走 `sky_longwave_for_view`（观测天顶角，末节点气温）。
3. **`io/stream_project.py`**（STREAM 路径）：
   - `_fill_longwave`：已准备强迫里 L↓ 非有限或 ≤ 0、但气温有效的节点，按 longwaveFallback 用 `ue.clear_sky_longwave_method(…, xp=np)` 补齐并警告；none → `ValueError`（st 原义）。原先这类像元会被判为强迫无效、不推进。
   - 反射天空按 (L↓, 过境气温) 成对逐像元传入；EB 的气温取 `weather[0][..., -1]`，RT 为 NaN，与 C++ image.cpp 一致（EB 用 `ebProducts.forcing` 的气温，RT 没有气温）。
   - 正向热成像用观测天顶角；LST/LSCT 反演行用逐样本天顶角（inversion.cpp）；同化用逐观测方向（assimilation.cpp）。
   - 前任已接通的部分本轮核对无误：`stream_project_methods`、diffuseSplit、`_deep_soil_temperature`、逐地类的 #2/#8/#9。
4. **`radiation/voxel_rt.py`**：`voxel_rt(…, sky_angular_model=None, sky_air_temperature=None)`。angular 且 include_sky 时，天空像元的热红外 Planck 项乘因子 L(θ)/(L↓/π)，L↓ = σT_sky⁴，对应 `sky_angular.glsl`。只改热红外部分，MWIR 太阳漫射不乘。isotropic 不变。
5. **`io/histream_voxel_eb.py`**：相机选项加 `sky_air_temperature = rows[-1].air_temperature`，对应 voxelrad_image.comp 的 `ubom.meteo.Ta`。
6. **`io/histream_rt.py`**：
   - VoxelRT 读 `control.skyAngularModel` 并传给 voxel_rt（RT 没有气温）。
   - FacetRT / RayTracing 选 angular 时警告并回退（面元图像的天空项不按方向分配）。
7. **`core/method_options.py`**：skyAngularModel 只在 FacetEB 回退 isotropic，VoxelEB 现在支持 angular（前任原先对 fe/ve 一律回退）。
8. **测试**：
   - 新增 `tests/test_method_options.py`（9 项）：缺省 = 推荐值；STREAM / HiStream 新键、旧键别名、无效值警告回退；kB⁻¹ constant 缺省 ln10 与上限 25；旧 toml 键别名；Prata / Brutsaert / Swinbank 公式；`_fill_longwave`（prata、brutsaert、none 报错）；angular 反射天空的半球积分 = L↓（相对误差 2e-4，数值积分），isotropic 原样；VoxelRT 天空像元因子等于库函数值，isotropic 两方向相同。
   - 两个回归测试改为显式写旧缺省（理由见 §4）：
     - `tests/io/test_histream_project.py`：ground_config 的 background 加 `soilEmissivityModel: "constant"`。该测试断言平地朗伯反射率 0.28，原生参考按无 Hapke 生成。
     - `tests/io/test_native_voxel_canopy_project.py`：fixture 的 light 加 `diffuseSplit: "fixed"`。原生参考按 light.direct = 0.8 的固定比例生成。

## 4. 验证

- `py_compile`：python/ 下 30 个改动的 .py 全部通过（另含本轮新增的测试文件）。
- pytest：用 `optpy_runtests.ps1`（jax-env，`-p pyf2_rehash`），日志 `optpy-opt3-*.log`。对照基线为 `optpy-base-*`、`pyf3-pytest-*`，inv 对照 `pyf2-pytest-inv`：

| 目录 | 本轮 | 基线 | 失败/错误名单 |
|---|---|---|---|
| test_core_contracts | 8 passed | 8 passed | — |
| test_method_options（新） | 9 passed | — | — |
| aero | 56 passed, 28 errors | 同 | 同（errors 都是缺原生可执行文件：FileNotFoundError） |
| flux | 26 passed, 16 errors | 同 | 同 |
| forcing | 38 passed, 36 errors | 同 | 同 |
| storage | 3 passed, 43 errors | 同 | 同 |
| obs | 29 passed, 31 errors | 同 | 同 |
| optics | 16 passed, 22 errors | 同 | 同 |
| leaf | 7 passed, 11 errors | 同 | 同 |
| radiation | 4 failed, 23 passed, 3 errors | 同 | 名单逐条相同 |
| solve | 4 failed, 32 passed, 8 errors | pyf3 同 | 名单逐条相同 |
| io | 第一次 19 failed / 45 passed → 改两个测试的工程后重跑这两个文件（`optpy-opt3-io-rerun.log`）：25 passed、2 failed，2 个都在 pyf3 名单里 → 折合 11 failed | pyf3 11 failed | 多出的 8 个都由预定的默认值变化引起：4 个 flat_soil_rt（soilEmissivityModel 改 hapke），4 个 diffuse_fluxes（diffuseSplit 改 erbs）。工程显式写旧取值后通过，见 §3.8 |
| inv | 3 failed, 7 passed, 3 skipped, 3 errors | pyf2 3 failed, 7 passed, 3 skipped, 3 errors | 名单逐条相同 |

- 没有失败数增加（io 按上表的默认值说明处理）。

## 5. 已知差异与说明（需要主代理知悉）

- **st 的 ERA5 stl4**：StreamJAX 的 `PreparedStreamForcing` 不含深层土温，fixedTemperature 只能用 `deepSoilTemperature`；没给时保持起转初始剖面的底温并警告。引擎在有 stl4 时会用 stl4。
- **st 的 forcing 元数据旧键** `variables.longwaveDown.fallback`：Python 没有元数据读取层（强迫是调用方已准备好的），只读 `temperature.energy.longwaveFallback`。
- **STREAM 水体像元的 angular 反射天空**用 EB 过境气温，与 C++ 相同。
- **VoxelEB / VoxelRT 天空像元**：引擎还乘 `proceduralSkyTemperature(direction, T)`，Python 镜像原本就没有这一项，不新增；angular 因子按库函数逐方向乘。
- **st 的 urbanRoughnessMethod 与 surface.urban[].indoorHeatTransferCoefficient**：StreamJAX 没有 STREAM 城市能量平衡，只读取，不新增。
- **`python/stream-core/streamcore/unified_params.py` 未改**：stream-core 里没有方法选项或相关键（已 grep diffuseFraction / longwave / soilThermal / soilHeat / heatRoughness / stabilityCorrection 等，均无结果）。现有 7.69、ln10 等单一定义已在 defaults.toml。
- **警告频率**：jit/vmap 下，`sky_longwave_for_view` 对无效的 model 值每次追踪都可能警告一次。正常路径下取值已由 `stream_project_methods` / `histream_project_methods` 规范化，不会触发。

## 6. 改动文件

- **前任**：`settings/defaults.toml`、`core/settings.py`、`core/method_options.py`（新）、`aero/{resistance,urban_canyon,voxel}.py`、`flux/soil_resistance.py`、`forcing/{shortwave_split,sky_longwave}.py`、`io/{histream_facet_eb,histream_geometry,histream_voxel_eb,histream_weather,stream_project}.py`、`solve/{facet_canyon,facet_coupling,facet_stability,facet_time_march,node_balance,stream_node_balance,time_march,voxel_node,voxel_stability,voxel_time_march}.py`、`storage/{facet_history,soil,wall}.py`。
- **本轮**：`forcing/sky_longwave.py`、`solve/stream_forward.py`、`io/stream_project.py`、`radiation/voxel_rt.py`、`io/histream_voxel_eb.py`、`io/histream_rt.py`、`core/method_options.py`、`tests/test_method_options.py`（新）、`tests/io/test_histream_project.py`、`tests/io/test_native_voxel_canopy_project.py`。
- 所有改动处注释 `2026-12-09 方法选项（决定 #n）`。
