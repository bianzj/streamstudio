# 方法选项：决定与统一键名（2026-12-09，按 method-options.md 的推荐执行）

仓库 `C:\work\streamstudio`（git 可用：`C:\Users\jiank\AppData\Local\GitHubDesktop\app-3.6.5\resources\app\git\cmd\git.exe`，不在 PATH）。
- `c9dd762` = 2026-12-08 公式统一**之前**的代码（被并掉的旧做法从这里取：`git show c9dd762:<path>`）。
- `895a946` = 公式统一 + MOST 收敛修复之后（本轮起点）。
- 依据：`C:\work\streamsim\scratch\param-audit\method-options.md`（矩阵，含文件:行号）、`formula-spec.md`（统一规范）、`formula-ve-conv-report.md`（收敛修复）。

## 用户规则（必须遵守）
1. 同一个变量/参数在各模块、各语言（C++、GLSL、JS、Python、classes.json）用同一个值；同一关系不允许近似重复写法。
2. 主流上确有不同方法的，保留为明确的方法选项：各引擎用**同一组选项、同一键名、同一取值名、同一默认**，并写清楚。
3. 产品分三层：推荐（排第一、作默认）、备选（界面可选）、隐藏（只在配置/代码里）。
4. 健壮优先：出错/缺数据时降级回退并标注（警告），不中止。未实现的取值 → 回退到推荐值并给警告，不报错退出。
5. 旧键名、旧取值只作**别名**读取，旧工程照样能打开；新写出的工程/元数据一律用新键名、新取值名。

## 统一键名（键名是叶子名；容器按各引擎现有结构：st=`temperature.energy.*`，fe/ve=`control.*` 或材质级，py=对应 toml 节）

| # | 键名 | 取值（第一个为默认/推荐） | 层级 | 旧键/旧值别名 | 说明 |
|---|---|---|---|---|---|
| 1 | `stabilityCorrection` | `true` \| `false` | 推荐 true；false 隐藏 | — | st 补上此键（false=中性 ψ=0）。fe/ve 已有。false 在三处都表示纯中性；ve 旧的“取 XML L”只在显式 `"prescribedL"` 时使用（隐藏，旧工程兼容），检查内置示例是否依赖它，依赖就让示例显式写 prescribedL |
| 2 | `heatRoughnessMethod` | `formula` \| `constant` | formula 推荐；constant 备选 | 只写正数 `heatRoughnessKb` 而无方法键 → 视为 constant | constant 的值用 `heatRoughnessKb`；上限三处统一 **25**（夹到 25 并警告，不报错）。st 恢复旧地类常数表（c9dd762 的 classes.json：5/3/2/1.5/2，Ground 缺省 2.3026）作为 constant 的数据表（写在 classes.json 新字段 `heatRoughnessKbConstant`，formula 时不用）。fe/ve 的 constant 无值时用 2.3026 |
| 3 | `urbanRoughnessMethod` | `macdonald` \| `ruleOfThumb` | macdonald 推荐；ruleOfThumb 备选 | — | ruleOfThumb = Grimmond & Oke 1999：d=0.7h，z0=0.1h（旧 2h/3 与 h/10 合并为这一个），z0 上限 5 m 同 macdonald |
| 4 | `longwaveFallback` | `prata` \| `brutsaert` \| `swinbank` \| `none` | prata 推荐；brutsaert 备选；swinbank、none 隐藏 | st 旧 `variables.longwaveDown.fallback`（none\|brutsaert） | brutsaert = Brutsaert 1975：ε=1.24(e/T)^(1/7)，e 用 hPa（取 c9dd762 的 forcing_metadata.cpp:761 原式）。旧值 `brutsaert` 按字面实现 Brutsaert。无湿度时 prata/brutsaert 都退到 swinbank 并警告。`none`：st 缺 L↓ 时报错（保持原义）；fe/ve 的 none 视为 prata 并警告（健壮）。fe/ve/py 补上此键 |
| 5 | `skyAngularModel` | `isotropic` \| `angular` | isotropic 推荐；angular 备选 | — | angular：天空亮温随天顶角变化，文献式 ε(θ)=ε_z + (1−ε_z)·… 或 Unsworth–Monteith a+b·ln(secθ)（按文献核实一种并注明出处），**归一化使半球积分 ∫L(θ)cosθ dΩ/π = L↓**（与能量平衡一致）。只影响方向成像的反射天空项；EB 用的 L↓ 不变。原 +8(1−cosθ)+22·云量 程序化式不恢复 |
| 6 | `canopyResistanceNetwork` | `ground` \| `scope` | ground 推荐；scope 隐藏 | — | scope = SCOPE resistances.m 的 (LAI+1) 放大（取 c9dd762 的 energyphysics.h:398-408 / aeresist.comp:651,695 原式）：叶 `(LAI+1)(rai+rar+rac)+rb`，土 `(LAI+1)(rai+rar+rws)+rbs`。st、fe、ve、py 都提供 |
| 7 | `soilBottomBoundary` | `zeroFlux` \| `fixedTemperature` | zeroFlux 推荐；fixedTemperature 隐藏 | — | 只对深层土柱方法（soilHeatMethod=depth）有效。fixed：fe/ve 取材质 Tsoil；st 取 `deepSoilTemperature`（K，给了就用），否则 ERA5 stl4（有就用），否则起转初值并警告 |
| 8 | `soilResistanceMethod` | `sellers` \| `constant` | sellers 推荐；constant 备选 | st `soilResistance.method`；fe/ve 材质 `rssMethod`；st 只写 `soilResistance.value` → constant | 常数值键保持各自现状（st `soilResistance.value`、fe/ve 材质 `rss`） |
| 9 | `soilThermalMethod` | `johansen` \| `constant` | johansen 推荐；constant 备选 | st `soilThermal`（值 `moisture`=johansen）；fe/ve 材质 `thermalMethod` | py toml 缺省改为 johansen |
| 10 | `soilHeatMethod` | `surface` \| `depth` \| `direct` | **surface 推荐（默认，三引擎和 GUI 新工程都用它）**；depth 备选；direct 隐藏 | fe/ve `control.soilTemperatureMethod` 与材质 `params.method`：1=surface，2=depth，0=direct | 用户已选 surface 作统一默认。GUI 新工程不要再写 2 |
| 11 | `photosynthesisModel` | `collatz` \| `md12` | collatz 推荐；md12 备选 | fe/ve `vegetationTemperatureMethod`：0=collatz，1=md12 | st 读此键；st 没有 md12 实现 → 回退 collatz 并警告（不新增实现） |
| 12 | `diffuseSplit` | `erbs` \| `fixed` | erbs 推荐；fixed 备选 | st `diffuseFraction=-1` → erbs，正数 → fixed；fe/ve `light.diffuseFractionMode` | 固定比例值统一用 `diffuseFraction`（缺省 0.2）。有实测直散列时优先实测（现有行为保留）。三处缺字段默认都是 erbs |
| 13 | `soilEmissivityModel` | `hapke` \| `constant` | hapke 推荐；constant 备选 | fe/ve `Scene.backgroundHeterogeneity`（Hapke→hapke，None→constant） | 三处默认 hapke。fe/ve 的强度 `backgroundAngularStrength` 为隐藏参数；核对 st Hapke 与 fe/ve 是否同一模型，若 st 等价于强度 1.0，则 fe/ve 缺省强度改为 1.0，否则保留并在报告说明 |
| 14 | `indoorHeatTransferCoefficient` | 数值 7.69 | 隐藏参数 | st `indoorConvection` | 无方法选项 |

**本轮不做（新增功能，不是修正）**：st 水体能量平衡（`waterTemperatureMethod`）、st 的 md12 实现、fe/ve/py 的叶片水分胁迫 moisture、对流换热 TARP/ISO 备选。在文档“已知差异”里写明 st 只有 forcing 水温、fe/ve 只有能量平衡、叶片水分胁迫只有 st 有。

**另外一并做**：
- st 的 1/L 显热判据补“符号保护”（见 formula-ve-conv-report.md §4），三引擎判据一致。
- server / GUI 如有用“迭代数 == 预算”判断预算用尽的，改看新字段（`iterationLimit`、`bracketFallbackIterations`、`stabilityFrozenPhase`）。

## 共用库（先由 lib 代理加，再由各引擎调用）
C++ `models/engine/shared/physics/unified_exchange.h`、GLSL `models/engine/shared/shader/histream/unified_exchange.glsl`、Python `python/stream-jax/streamjax/physics/unified_exchange.py`，测试向量 `models/engine/tests/unified/`（`gen_unified_exchange_vectors.py` 生成，`build-check.ps1` 检查，容差 1e-12）。新增函数：
- `skyEmissivityBrutsaert1975(e_hPa, T)`；按方法分派的 `clearSkyLongwave(method, e_hPa, T)`（prata/brutsaert/swinbank，带回退标志）
- `urbanRoughnessRuleOfThumb(h)` → d, z0；按方法分派 `urbanDisplacementRoughness(method, …)`
- `skyAngularRadiance(L_down, theta, model)`（isotropic 返回 L↓/π；angular 返回归一化后的方向辐亮度）
- `scopeLeafResistance(...)`、`scopeSoilResistance(...)`（SCOPE (LAI+1) 网络）
- 方法名常量/枚举（C++ enum + 字符串解析函数、GLSL `#define` 整数编码、Python 字符串）——取值编码三处一致：GLSL 整数编码写在库里一处
- 键名别名解析的小工具可放在各引擎的配置读取处，不必进库

## 协作规则
- 构建锁：运行 `tools/build-engine.ps1` 前先原子创建 `C:\work\streamsim\scratch\build.lock`（`New-Item -ItemType File` 已存在则失败 → 等 30 s 重试），构建完删除。构建方式：`cmd /c "powershell -NoProfile -ExecutionPolicy Bypass -File tools\build-engine.ps1 > <log> 2>&1"`（不要在 PowerShell 里对它用 2>&1）。
- 只改自己负责的文件；需要改别人负责的文件时写进报告的“需要主代理处理”。
- 改动处注释 `2026-12-09 方法选项（决定 #n）`。
- 验证：缺省配置下（不写新键）对内置示例 `tests/` 的结果，除默认值确实改变的项（soilHeatMethod 改 surface、diffuseSplit 缺字段改 erbs、soilEmissivityModel fe/ve 改 hapke）外应不变；新选项各跑一次确认能跑、数值合理。
- 报告写到 `C:\work\streamsim\scratch\param-audit\options-<代理名>-report.md`。

## 补充（2026-12-09 主代理，lib 完成后）
- 共用库新函数与编码表见 options-lib-report.md（C++ enum = GLSL #define UE_* = Python codes）。各引擎一律调用库里的解析函数 parseOption / parseOptionByKey（Python parse_option），不要自己再写一套别名表。
- SCOPE 网络按 lib 实现：土 (LAI+1)(rai+rar+rac+rws+rbs)，叶 (LAI+1)(rai+rar+rac)+70√(w/u)（单叶面积），st 用 scopeLeafResistanceGround。
- kB⁻¹ 常数缺省写 2.302585092994046（或用库常量 kKbConstantDefault），不要写 2.3026。
- st 的 longwaveFallback=none：在调用库之前自己处理（缺 L↓ 时报错，保持原义）。
- GUI 写出的键位置（opt-gui 已定，引擎必须读这些新键，同时接受旧键别名）：
  - 三维 project.json → modes[mode].configuration：control.stabilityCorrection（true|false|"prescribedL"）、control.heatRoughnessMethod + control.heatRoughnessKb、control.urbanRoughnessMethod、control.longwaveFallback、control.skyAngularModel、control.canopyResistanceNetwork、control.soilBottomBoundary、control.soilHeatMethod（旧 control.soilTemperatureMethod 0/1/2 与材质 params.method 只读不写）、control.photosynthesisModel（旧 control.vegetationTemperatureMethod）、light.diffuseSplit（旧 light.diffuseFractionMode；fixed 比例仍用 light.direct/light.diffuse）、scene.background.soilEmissivityModel（旧 heterogeneityEnabled；强度 angularEffectStrength 隐藏）、Soil 材质 params.soilResistanceMethod / params.soilThermalMethod（旧 rssMethod / thermalMethod）、params.indoorHeatTransferCoefficient。
  - STREAM 引擎 JSON temperature.energy.*：stabilityCorrection、heatRoughnessMethod(+heatRoughnessKb)、urbanRoughnessMethod、longwaveFallback、skyAngularModel、canopyResistanceNetwork、soilBottomBoundary(+deepSoilTemperature)、soilResistanceMethod(+soilResistance.value)、soilThermalMethod、soilHeatMethod、photosynthesisModel、diffuseSplit(+diffuseFraction)、soilEmissivityModel；城市 surface.urban[].indoorHeatTransferCoefficient（旧 indoorConvection）。forcing 元数据 variables.longwaveDown.fallback 仍作旧别名读取；temperature.energy.longwaveFallback 优先。
