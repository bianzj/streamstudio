# 方法选项恢复与键名统一 — STREAM / PixelEB（st）报告

opt-st2（接手 opt-st，2026-12-09）。仓库 `C:\work\streamstudio`，起点 `895a946`，未提交。
验证工件：`C:\work\streamsim\scratch\param-audit\opt-st\`（`run_opt.mjs`、`run_007.mjs`、`compare.py`、`diffpix.py`、`warnings.mjs`、`check_run_all.mjs`；对比输出 `cmp_options.txt`、`cmp_default.txt`、`cmp_signguard.txt`、`cmp_urban_lw.txt`、`cmp_007.txt`、`warnings.txt`；各运行在 `runs/<case>/`）。

## 1. 结论

- 清单 14 项 + 1/L 符号保护在 st 引擎里都已实现（前任 opt-st 改完，本次逐项核对过代码）。本次补上了 `tests/007-beijing-multisensor/run_all.mjs` 改用新键。`models/engine/tests/stream/**` 里没有旧 JSON 键，不需要改。
- 缺省配置相对基线（`engine-before.exe` = 895a946）的差异：
  - 只有 **diffuseSplit 缺字段改为 erbs** 这一项默认值变化（before_default → after_default：Tss −1.01 K、Rn +3.0 W m⁻²、LST −0.12 K，全部 8043 个像元都变，属预期）。
  - 显式 `diffuseSplit = fixed`（或旧写法 `diffuseFraction = 0.2`）时，只有 **4/8043 个像元**不同（最大 |ΔTss| 0.034 K、|ΔLE| 0.64 W m⁻²、|ΔLST| 0.008 K）。用 erbs 比较是 7 个像元。**这些差异全部来自新增的 1/L 符号保护**：把 energy.cpp 的保护临时去掉，只重编 energy.cpp 得到 `engine-nosign.exe`，它和基线逐位一致（`before_default → nosign_fixed: identical`；tests/007 同样 identical）。
- 旧键与新键写法结果逐位一致：diffuseSplit、soilThermal、soilResistance.method、soilEmissivityModel=None、heatRoughnessKb>0、variables.longwaveDown.fallback、indoorConvection、soilHeatMethod=1。
- 每个新选项都跑了一次，exit 0、数值合理、警告正确。tests/stream 三个检查程序全部通过。

## 2. 改动（文件:行号）

### 配置读取 `models/engine/shared/imaging/config.cpp`（共用库 `parseOption` / `parseOptionByKey`；未知取值改用推荐值并写 warning；旧键只写日志 note，见 image.cpp:184）
| # | 键 | 位置 | 说明 |
|---|---|---|---|
| 4 | longwaveFallback | config.cpp:754–762 | prata（缺省）\| brutsaert \| swinbank \| none；新键优先，旧键是元数据 `variables.longwaveDown.fallback` |
| 10 | soilHeatMethod | :801–806 | surface（缺省）\| depth \| direct；旧整数 0/1/2 是别名 |
| 12 | diffuseSplit | :812–829；RT :1000–1011 | 缺字段时用 erbs；旧写法 −1 读作 erbs，0–1 读作 fixed（写 note）；RT 显式要求 erbs 时改用 fixed 0.2 并警告（原来报错） |
| 8 | soilResistanceMethod | :831–860 | 旧键 soilResistance.method 是别名；只写 value 时读作 constant（旧义）；都不写时仍用地类表 |
| 2 | heatRoughnessMethod | :871–888 | formula \| constant；>25 时夹到 25 并警告（原来上限 20、超出报错）；没写方法键但 heatRoughnessKb>0 时读作 constant |
| 1 | stabilityCorrection | :889–896 | true \| false（中性）；prescribedL 读作 true 并警告 |
| 3、6 | urbanRoughnessMethod、canopyResistanceNetwork | :897–899 | |
| 7 | soilBottomBoundary + deepSoilTemperature | :900–910 | 只在 depth 下生效，其他方法下写了就警告；deepSoilTemperature 须在 200–350 K |
| 11 | photosynthesisModel | :911–915 | md12 改按 collatz 并警告 |
| 9 | soilThermalMethod | :927 起 | 旧键 soilThermal（moisture = johansen）是别名 |
| 13 | soilEmissivityModel | :1017 | 缺省 hapke；旧值 None → constant |
| 5 | skyAngularModel | :1020–1022 | |
| — | 汇总 | image.cpp:1764 | scene_summary `temperature.methodOptions` 写出本次实际使用的方法（统一键名） |

### 物理实现
- **#1 中性**：energy.cpp:747–750（1/L 恒为 0，不走括号法）、:966–979（联合后备 1/L 固定为 0）；城市 urban_energy.cpp:638–653。
- **1/L 符号保护**：energy.cpp:775–787，`stabilityClosedAt`。判据为原 ζ 容差，或者 H 空间容差，再加 `sign(1/L)·H ≤ ΔH/4` 或 `|ζ| ≤ 0.1`；迭代判据（:831）和最终验收（:911，2×）都用它。城市求解（urban_energy.cpp:653–658）只有 ζ 型判据、没有 H 空间判据，所以不需要加。
- **#2 constant kB⁻¹**：pixeleb.cpp:283–300。取值顺序：运行配置 heatRoughnessKb>0 → 用户 classTable ground.heatRoughnessKb → classes.json `heatRoughnessKbConstant`，超过 25 的夹到 25 并汇总警告（:1052）。地类常数表在 classes.cpp:59–68 和 energy.h:93–96（Ground 缺省 2.302585092994046 = kKbConstantDefault）。
- **classes.json**：18 个地类的 `heatRoughnessKbConstant` 与 c9dd762 的 `heatRoughnessKb` 逐项相同：2.0 1.5 1.5 1.5 1.5 1.5 2.0 3.0 3.0 3.0 2.0 2.0 2.0 5.0 2.5 2.0 5.0 2.0。formula 时不用。
- **#3**：urban_energy.cpp:470（共用库分派 macdonald / ruleOfThumb），pixeleb.cpp:885。
- **#4**：forcing_metadata.cpp:523–541（旧键 fallback 按库解析；元数据没有 longwaveDown 时不再报错）、:770–790（按方法分派 `ue::clearSkyLongwave`，Brutsaert 1975 按字面实现）、:918（只有 none 时长波是必需的）、:957；era5.cpp:610、:823；station_source.cpp:382；forcing_resample.cpp:265；pixelebio.cpp:27（运行配置优先于元数据旧键）。
- **#5**：thermal_view.cpp:329（`ue::skyAngularRadiance`，镜面方向）、thermal_view.h:133；image.cpp:1268、1324、1365、1595、1625；inversion.cpp:236；assimilation.cpp:288。只影响方向成像和反演、同化的反射天空项，EB 用的 L↓ 不变。
- **#6**：energy.cpp:255–262（`ue::canopyLeafResistanceGround` / `ue::canopySoilResistance`，按 network 分派；ground 时和原来逐位相同）。
- **#7**：heat_conduction.cpp:63、:134（Dirichlet 底边界，初始剖面线性过渡到深层温度）；pixeleb.cpp:155–191（取值顺序 deepSoilTemperature → 起转起点的 ERA5 stl4 → NaN 即保持初值），:306、:383，:1055（stl4 无效时汇总警告）；pixelebio.cpp:172–182（读 stl4，没有就警告）；era5.cpp:389–392（stl4 加入可读变量）；urban_energy.h:107（街道土柱）。
- **#14**：urban_spec.h:39–40、urban_scene.cpp:64–66（先读旧键 indoorConvection，再读新键，两者都写时以新键为准）、:92–93；urban_energy.h:41–42、urban_energy.cpp:225–230，pixeleb.cpp:884。

### 本次（opt-st2）新改
- `tests/007-beijing-multisensor/run_all.mjs:103–143`：emission 增加 skyAngularModel，工程写了才转发；EB 的 energy 改写 `diffuseSplit`（+`diffuseFraction`，仅 fixed 时）、`soilThermalMethod`、`soilResistanceMethod` + `soilResistance.value`；工程里的旧键只作别名读取；工程写了的其余方法键（#1–#4、#6、#7、#11）原样转发。取值与改前逐项相同（本脚本缺省仍是 fixed 0.2、constant 热物性、constant 200），reference/ 不受影响。验证（`check_run_all.mjs`）：对 tests/007 project.json，新旧 buildRunConfig 的 energy 按别名规则等价，其余字段逐字相同；`node --check` 通过。
- energy.cpp 曾为归因实验临时去掉保护，已复原并重建：当前 Release 的 stream-engine.exe（18:26:32）与 engine-after.exe 的 `current_default → after_default` 逐位相同；源码里没有遗留的临时标记。

## 3. 验证数字（tests/006 Landsat 北京 EB，region 90×90 = 8043 个陆面像元；对比用 `compare.py`）

缺省与别名：
| 对比 | 结果 |
|---|---|
| before_default → after_fixed（显式 fixed） | 4 px：max\|ΔTss\| 0.034 K、\|ΔH\| 0.14、\|ΔLE\| 0.64 W m⁻²、\|ΔLST\| 0.008 K（全部来自符号保护） |
| before_default → nosign_fixed | **identical** |
| before_erbs（旧 −1）→ after_default | 7 px，max\|ΔTss\| 0.049 K（符号保护）；nosign_default → after_default 同样是这 7 px |
| before_default → after_default（缺省改 erbs） | 全部像元：Tss −1.01、Tsh +0.55 K，Rn +3.0、H −2.4、LE +3.9 W m⁻²，LST −0.12 K，B4 反射率 −0.0011 |
| after_fixed ↔ after_legacy_fixed，after_default ↔ after_legacy_erbs，thermal_constant ↔ thermal_legacy_constant，rs_sellers ↔ rs_legacy_sellers，emis_constant ↔ emis_legacy_none，lw_brutsaert ↔ lw_legacy_brutsaert，urban_after ↔ urban_after_legacy，after_default ↔ heat_alias_1，after_default ↔ bad_value | 全部 **identical** |
| tests/007 工程（服务端 buildEngineConfig）：p007_before → p007_nosign；p007_after ↔ p007_after_legacykeys；p007_before → p007_after | identical；identical；4 px（同上） |
| 城市 urban_before → nosign_urban_legacy；urban_before → urban_after_legacy | identical；7 px（符号保护） |

新选项（均 exit 0；Δ 为相对 after_default 的场景均值）：
| 选项 | 结果 |
|---|---|
| stabilityCorrection=false | H −17.6、G +25.3 W m⁻²，LST +1.49 K，迭代 12.1→6.6；城市场景 LST +0.72 K |
| stabilityCorrection=prescribedL | 与 true 逐位相同，带警告 |
| heatRoughnessMethod=constant（地类表） | 只影响 214 个裸土 / LAI<0.5 像元：max\|ΔH\| 43 W m⁻²，max\|ΔLST\| 1.49 K |
| heatRoughnessKb=30 | 夹到 25 并警告；比地类表 max\|ΔH\| 再大 66 W m⁻² |
| heatRoughnessKb=5（旧写法）→ constant | 与基线 kb_before_5 只差 7 px（符号保护） |
| urbanRoughnessMethod=ruleOfThumb | 2814 个城市像元：H −0.39、G +0.48 W m⁻²，LST +0.03 K |
| longwaveFallback（strd 缺失）prata / brutsaert / swinbank | prata 与缺省逐位相同；brutsaert Rn +1.93 W m⁻²（−2.5 到 +2.5），swinbank Rn −0.77；都有“按晴空参数化（…）估算”警告 |
| 旧元数据 fallback=brutsaert | 基线引擎实际按 Prata 计算；现在按字面 Brutsaert，与 lw_brutsaert 逐位相同（Rn +1.93） |
| 元数据完全没有 longwaveDown 块 | 缺省 prata 放行并警告（与 lw_prata 逐位相同）；brutsaert 同样；none 时 exit 1，报“没有向下长波……longwaveFallback = none” |
| 元数据 fallback=none、运行配置 longwaveFallback=swinbank | 运行配置优先，与 lw_swinbank 逐位相同 |
| longwaveFallback=none 且有 strd | 与缺省逐位相同 |
| skyAngularModel=angular | EB 不变；B10/B11 BT 平均 −0.038/−0.039 K（max 0.16 K）；RT 模式 −0.044 K |
| canopyResistanceNetwork=scope | Tss +3.0 K，H −16.8、LE −20.3、G +31.0 W m⁻²，LST +1.21 K |
| soilBottomBoundary=fixedTemperature（depth）+290 K | H −1.4、G +2.8 W m⁻²，LST −0.027 K |
| 同上但没有 deepSoilTemperature（本数据包只有 stl1、没有 stl4） | 降级为起转初值并警告；3 h 起转内对结果没有影响（与 zeroFlux 逐位相同） |
| fixedTemperature + surface | 警告“只对 depth 有效”，结果逐位相同 |
| photosynthesisModel=md12 | 按 collatz 计算并警告，结果逐位相同 |
| soilEmissivityModel=constant | 只影响 TIR，LST −0.043 K |
| soilThermalMethod=constant | G −14.3、LE +10.1 W m⁻²，LST +0.10 K |
| soilResistanceMethod=sellers | LE +9.0 W m⁻²，LST −0.10 K |
| indoorHeatTransferCoefficient=20 | 城市像元 G +0.04 W m⁻²，LST −0.002 K |
| 非法取值（foo / xyz） | 改用推荐值，两条警告，结果与缺省逐位相同 |

tests/stream 检查程序（本轮构建的可执行文件）：
- `stream_tirt_parity_check`（data/*.txt）：2438 例，容差 1e-9，**0 失败**（另有 300 项“仅报告”的差异，是 2026-12-08 公式统一后有意偏离 TiRT）。
- `stream_audit_numeric_check`：exit 0。
- `stream_jacobian_check stream-defined`：**0 failed gradient checks**。

## 4. 未做 / 需要主代理处理
1. **ERA5 stl4 路径未实测**：tests/006 数据包只有 stl1，没有 stl4。实测只覆盖了 deepSoilTemperature 和“没有 stl4 → 用初值并警告”两条路径。
2. **构建脚本环境问题（不是我的文件）**：`tools/build-engine.ps1` 每次都以 exit 1 结束。原因是 vcpkg 的 applocal 后处理步骤调用了 CMake 缓存里的 pwsh 路径（`C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime…\pwsh.exe`），这个路径已经不存在。编译和链接都成功（exe 照常更新），但 write-build-manifest.mjs 因此不会运行，构建清单是旧的。修法：重新配置时把 pwsh 指到有效路径，或关闭 `VCPKG_APPLOCAL_DEPS`。
3. **旧键提示只写日志**：旧键、旧取值的说明（如“diffuseFraction = 0.2 没有 diffuseSplit，按旧义读作 fixed”）只写到 stdout，不进 scene_summary.json；回退和夹取才写 warnings。如需在 GUI 展示，要另加字段。
4. **反射天空来源标签**：scene_summary 的 `reflectedSky` 和日志在 L↓ 由晴空参数化估算时仍写 `era5-strd`（image.cpp:1245，改动前就是这样）。这个字段可能被 server / GUI 解析，所以没有改。
5. **run_all.mjs 的缺省热物性**：沿用脚本原来的缺省 `soilThermalMethod = constant`，以保持 reference/ 不变。服务端新工程缺省是 johansen（推荐）。是否把示例脚本缺省改成 johansen，并重写 reference/，请主代理决定。
6. **文档**：models/engine/docs（stream.md、forcing-metadata.md）里的键名说明不在我负责的范围内，没有改。
