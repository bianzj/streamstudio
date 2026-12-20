# 方法选项：共用公式库新增（lib 代理，2026-12-09）

依据：`method-options-decisions.md`“共用库”一节。仓库 `C:\work\streamstudio`，未提交。

## 改动文件（仅这 7 个）

| 文件 | 内容 |
|---|---|
| `models/engine/shared/physics/unified_exchange.h` | 新常数 9 个；第 0b 节方法选项编码（13 个 enum class、名表/别名表、解析函数）；新函数 15 个（全部模板，支持 Ad） |
| `models/engine/shared/shader/histream/unified_exchange.glsl` | 同名常数 `UE_*`；方法编码 `#define UE_*`（30 个）；逐式对应的新函数 |
| `python/stream-jax/streamjax/physics/unified_exchange.py` | 字符串常量、`OPTIONS` 取值表（编码、GLSL 宏名、别名），解析函数，新函数（numpy / jax.numpy） |
| `python/stream-jax/settings/defaults.toml` `[common.param.unified]` | 只新增 9 个键（见“常数”） |
| `models/engine/tests/unified/gen_unified_exchange_vectors.py` | 新函数的向量；新增 GLSL 编码核对、天空辐亮度归一化核对、`option` 解析行 |
| `models/engine/tests/unified/unified_exchange_check.cpp` | 新函数入表；`option` 行比对；13 个 Ad 检查；111 项单元检查（枚举往返、旧整数编码、归一化积分） |
| `models/engine/tests/unified/unified_exchange_vectors.txt` | 重新生成：只新增 210 行，旧行逐字节不变（`git diff` 无删除行） |

改动处都有注释 `2026-12-09 方法选项（决定 #n）`。现有函数一行未改，旧向量全部通过。

## 新常数（C++ `k*` = GLSL `UE_*` = TOML 键）

| C++ | TOML | 值 | 出处 |
|---|---|---|---|
| `kKbConstantDefault` | `kb_constant_default` | 2.302585092994046 | 决定 #2：constant 无值时用 2.3026（= ln 10，z0h = 0.1z0m；与 `kKbFallback` 同值，加了 `static_assert`） |
| `kRuleOfThumbDisplacement` | `rule_of_thumb_displacement` | 0.7 | Grimmond & Oke 1999, JAM 38:1262 |
| `kRuleOfThumbRoughness` | `rule_of_thumb_roughness` | 0.1 | 同上 |
| `kBrutsaertSkyA` | `brutsaert_sky_a` | 1.24 | Brutsaert 1975, WRR 11:742；c9dd762 forcing_metadata.cpp:761 |
| `kBrutsaertVapourMin` | `brutsaert_vapour_min` | 0.01 hPa | c9dd762 forcing_metadata.cpp:761 原有的下限 |
| `kUnsworthA` | `unsworth_a` | 0.70 | Unsworth & Monteith 1975, QJRMS 101:13（英格兰 46 次扫描均值 0.70 ± 0.05） |
| `kUnsworthB` | `unsworth_b` | 0.090 | 同上（0.090 ± 0.002） |
| `kSkySecantMax` | `sky_secant_max` | 10 | secθ 截断（θ ≤ 84.26°）。这是数值保护，取值是我定的 |
| `kSkyEmissivityMin` | `sky_emissivity_min` | 0.1 | 归一化所用 ε_h 的下限（上限 1），保证 L > 0。这是数值保护，取值是我定的 |

kB⁻¹ 上限原本就是 `kKbMax = 25`，没有改动（决定 #6 的要求）。

## 方法取值编码（C++ enum = GLSL #define = Python `OPTIONS[key]["codes"]`）

编码规则：已有 GPU 缓冲或控制字段整数的键沿用原来的整数，其余键的推荐值为 0。名表按“推荐、备选、隐藏”排列，第一个就是默认值。

| # | 键 | 取值 = 编码（GLSL 宏） | 推荐 | 旧值别名（大小写不敏感） |
|---|---|---|---|---|
| 1 | `stabilityCorrection` | `true`=1 `UE_STABILITY_ON`，`false`=0 `UE_STABILITY_OFF`，`prescribedL`=2 `UE_STABILITY_PRESCRIBED_L` | true | `1`→true，`0`→false |
| 2 | `heatRoughnessMethod` | `formula`=0，`constant`=1（`UE_HEAT_ROUGHNESS_*`） | formula | —（“只给正数 heatRoughnessKb 而无方法键 → constant”按数值判断，由配置读取处处理） |
| 3 | `urbanRoughnessMethod` | `macdonald`=0，`ruleOfThumb`=1（`UE_URBAN_MACDONALD`、`UE_URBAN_RULE_OF_THUMB`） | macdonald | — |
| 4 | `longwaveFallback` | `prata`=0，`brutsaert`=1，`swinbank`=2，`none`=3（`UE_LONGWAVE_*`） | prata | st 旧值 none、brutsaert 与新名相同 |
| 5 | `skyAngularModel` | `isotropic`=0，`angular`=1（`UE_SKY_ISOTROPIC`、`UE_SKY_ANGULAR`） | isotropic | — |
| 6 | `canopyResistanceNetwork` | `ground`=0，`scope`=1（`UE_CANOPY_*`） | ground | — |
| 7 | `soilBottomBoundary` | `zeroFlux`=0，`fixedTemperature`=1（`UE_SOIL_BOTTOM_*`） | zeroFlux | — |
| 8 | `soilResistanceMethod` | `sellers`=1，`constant`=0（`UE_SOIL_RESISTANCE_*`，= 材质 rssMethod） | sellers | — |
| 9 | `soilThermalMethod` | `johansen`=1，`constant`=0（`UE_SOIL_THERMAL_*`，= 材质 thermalMethod） | johansen | `moisture`→johansen |
| 10 | `soilHeatMethod` | `surface`=1，`depth`=2，`direct`=0（`UE_SOIL_HEAT_*`，= soilTemperatureMethod） | surface | `1`→surface，`2`→depth，`0`→direct |
| 11 | `photosynthesisModel` | `collatz`=0，`md12`=1（`UE_PHOTOSYNTHESIS_*`，= vegetationTemperatureMethod） | collatz | `0`→collatz，`1`→md12 |
| 12 | `diffuseSplit` | `erbs`=1，`fixed`=0（`UE_DIFFUSE_*`，= shortwave_split::kMode*） | erbs | —（st 的 diffuseFraction −1/正数按数值换算，由配置读取处处理） |
| 13 | `soilEmissivityModel` | `hapke`=0，`constant`=1（`UE_SOIL_EMISSIVITY_*`） | hapke | `Hapke`→hapke，`None`→constant，`Lambert`→constant（facetrtcore.cpp:3939 会写出 Lambert） |
| 14 | `indoorHeatTransferCoefficient` | 只有数值 `kIndoorConvection` = 7.69，没有枚举 | — | — |

解析规则（三处相同）：先去掉首尾空白。与 canonical 名完全相同 → `alias=false`。大小写不同、或命中旧别名 → `alias=true`，调用方可以提示改用新名。空串或 None 视为没给 → 推荐值，不置任何标志。其他值 → 推荐值并置 `fellBack=true`（调用方发警告，不报错退出）。未知整数编码同样回退到推荐值并置 fellBack。

### 接口

- **C++（`stream::unified`）**
  - `enum class StabilityCorrection / HeatRoughnessMethod / UrbanRoughnessMethod / LongwaveFallback / SkyAngularModel / CanopyResistanceNetwork / SoilBottomBoundary / SoilResistanceMethod / SoilThermalMethod / SoilHeatMethod / PhotosynthesisModel / DiffuseSplit / SoilEmissivityModel : int`
  - `OptionTraits<E>`：`key`、`names[]`、`aliases[]`
  - `ParsedOption<E>{E value; bool fellBack; bool alias;} parseOption<E>(std::string_view)`
  - `ParsedOption<E> optionFromCode<E>(int)`
  - `const char* optionName(E)`：写出 canonical 名
  - `int optionCode(E)`
  - `E optionRecommended<E>()`
  - `const char* optionKey<E>()`
  - `OptionParse{int code; bool fellBack, alias, knownKey;} parseOptionByKey(key, text)`：按键名的通用入口，未知键返回 code = −1
  - `WithFallback<T>{T value; bool fellBack;}`
- **GLSL**：上表中的 `#define UE_*` 整数。
- **Python**
  - 字符串常量，如 `LONGWAVE_PRATA = "prata"`、`SOIL_HEAT_SURFACE = "surface"` 等
  - `OPTIONS[key] = {names, codes, glsl, aliases}`
  - `parse_option(key, value) -> (name, fell_back, alias)`：接受 str、bool、整数，以及整数值的 float；未知键返回 `(None, True, False)`
  - `option_code(key, name)`
  - `option_from_code(key, code) -> (name, fell_back)`
  - `option_recommended(key)`
  - 所有带方法参数的函数都接受 canonical 名、别名或整数编码。

## 新增函数（C++ / GLSL / Python）

| 功能 | C++ | GLSL | Python |
|---|---|---|---|
| Brutsaert 发射率 | `skyEmissivityBrutsaert1975(e_hPa, T)` | `float ue_skyEmissivityBrutsaert1975(float, float)` | `sky_emissivity_brutsaert1975(e, T)` |
| Brutsaert L↓ | `brutsaertLongwave(e, T)` | `float ue_brutsaertLongwave(float, float)` | `brutsaert_longwave(e, T)` |
| 按方法分派的晴空 L↓ | `WithFallback<T> clearSkyLongwave(LongwaveFallback, e, T)`（重载；原来的两参数版不变） | `vec2 ue_clearSkyLongwave(int method, float e, float T)` → (L, 标志) | `clear_sky_longwave_method(method, e, T) -> (L, fell_back)` |
| 城市经验比例 | `UrbanRoughness<T>{displacement, z0m} urbanRoughnessRuleOfThumb(h)` | `vec2 ue_urbanRoughnessRuleOfThumb(float h)` → (d, z0) | `urban_roughness_rule_of_thumb(h) -> (d, z0)` |
| 城市方法分派 | `urbanDisplacementRoughness(UrbanRoughnessMethod, h, λp, λf)` | `vec2 ue_urbanDisplacementRoughness(int, float h, float lp, float lf)` | `urban_displacement_roughness(method, h, lp, lf)` |
| 天空方向辐亮度 | `skyAngularRadiance(L↓, cosθ, SkyAngularModel, T_air = −1)` | `float ue_skyAngularRadiance(float L, float cosθ, int model, float Tair)`，另有 3 参数重载 | `sky_angular_radiance(L, cos_theta, model="isotropic", air_temperature=None)` |
| SCOPE 土壤（地面面积制） | `scopeSoilResistance(above, lai, rws, rbs)` | `ue_scopeSoilResistance` | `scope_soil_resistance` |
| SCOPE 叶（单叶面积制） | `scopeLeafResistance(above, lai, w, u)` | `ue_scopeLeafResistance` | `scope_leaf_resistance` |
| SCOPE 叶（地面面积制，st） | `scopeLeafResistanceGround(above, lai, w, u)` | `ue_scopeLeafResistanceGround` | `scope_leaf_resistance_ground` |
| 按网络分派 | `canopySoilResistance(net, above, lai, rws, rbs)`、`canopyLeafResistancePerLeaf(net, above, lai, w, u)`、`canopyLeafResistanceGround(net, …)` | `ue_canopySoilResistance(int, …)` 等 | `canopy_soil_resistance(network, …)` 等 |
| constant kB⁻¹ | `WithFallback<double> constantHeatRoughnessKb(value)` | `vec2 ue_constantHeatRoughnessKb(float)` | `constant_heat_roughness_kb(value) -> (kb, fell_back)` |

以上 C++ 函数都是模板（`constantHeatRoughnessKb` 除外，它只处理配置里的 double），可以混传 double 和 Ad。分支按值选择，导数取被选中的分支。

### 公式与回退

- **Brutsaert**：ε = 1.24·(max(e, 0.01)/T)^(1/7)，与 c9dd762 原式相同。e 或 T 非有限、或 T ≤ 0 时返回 0.7，与 prataEmissivity 一致。L↓ = εσT⁴。
- **clearSkyLongwave(method)**：有效湿度指 e 有限且 ≥ 0。
  - prata、brutsaert：有湿度时用对应公式；没有湿度时改用 Swinbank，并置 fellBack。
  - swinbank：始终用 Swinbank，不置标志。
  - none 或未知编码：按 prata 计算并置 fellBack，对应 fe/ve 的“none 视为 prata 并警告”。st 的 none 表示缺 L↓ 时报错，**须由 st 在调用前自己处理**。
  - 注意：e = 0 时 Brutsaert 按原式把 e 夹到 0.01 hPa，ε ≈ 0.29，结果明显偏低（例：260 K 时 75 W m⁻²，而 Prata 为 172 W m⁻²）。这是原式本身的性质，我没有修改。
- **ruleOfThumb**：d = 0.7h，z0 = clamp(0.1h, 0.01, 5) m；h ≥ 0.1 m，非有限时取 0.1。λp、λf 不参与。未知方法编码 → macdonald。
- **skyAngularRadiance**：选用 Unsworth & Monteith (1975) 的 ε(θ) = a + b·ln(u·secθ)，即 ε_z + b·ln secθ；论文摘要见 [Wiley](https://rmets.onlinelibrary.wiley.com/doi/10.1002/qj.49710142703)。
  - secθ 截断到 S = 10 后，半球积分有解析式：∫₀¹ 2μ·ln min(1/μ, S) dμ = (1 − 1/S²)/2。
  - 由此 L(θ) = (L↓/π)·[1 + (b/ε_h)·(ln min(secθ, S) − (1 − 1/S²)/2)]，对任意 ε_h 都**精确**满足 ∫L cosθ dΩ = L↓。GLSL 中只多一次 `log`。
  - 给出气温时 ε_h = L↓/(σT_a⁴)，此时结果就是 U&M 原式；没给气温时 ε_h 取 a + b/2 = 0.745。ε_h 再夹到 [0.1, 1]。
  - cosθ ≤ 0.1（含地平线以下）按 secθ = 10 处理，所以地平线附近有界。
  - 例：L↓ = 340、T = 293 时，天顶为 102.3 W m⁻² sr⁻¹，各向同性值为 108.2，地平线为 129.9。
  - 其他情况：L↓ ≤ 0 或非有限 → 0；cosθ 非有限 → 各向同性值；未知 model → isotropic。
  - 原来的程序化式 +8(1−cosθ)+22·云量 没有恢复。
- **SCOPE 网络**：above = rai + rar + rac，下限均为 1e-3。LAI 非有限或 < 0 时按 0 处理；地面面积制的叶阻抗中 LAI 下限为 1e-6。
  - 土壤：(LAI+1)·(above + rws + rbs)。
  - 叶（单叶面积制）：(LAI+1)·above + 70√(w/u)。
  - 叶（地面面积制）：上式除以 LAI。
  - 它与 ground 网络的对应关系：`soilPathResistance` = above + rws + rbs；`leafPathResistancePerLeaf` = LAI·above + 70√(w/u)；`leafPathResistanceGround` = 后者 / LAI。两套网络只差公共路径的系数（LAI 换成 LAI+1，土壤另乘 LAI+1）。
- **constantHeatRoughnessKb**：值 ≤ 0 或非有限（视为未给）→ 2.3026，置标志；> 25 → 25，置标志；其他情况原样返回。

## 核对原式时发现的两处差异（需要主代理知悉）

1. **决定 #6 的土壤式与两份原代码都不符**。决定写的是 `(LAI+1)(rai+rar+rws)+rbs`。但 c9dd762 energyphysics.h:407 是 `(area+1)*(raa + rws + 10)`（raa = rai+rar+rac），aeresist.comp:653 是 `(laimax+1)*(rai+rar+rac+rwcs+rbs)`，SCOPE ebal.m 也是 ras = (LAI+1)(raa + raws)，其中 raws = rws + rbs。三者都把 **rac 包含在内、rbs 放在括号里**。我按任务要求“核对后照原义实现”，采用了原式 `(LAI+1)(above + rws + rbs)`。
2. **叶式的两份原代码互相不一致**。energyphysics.h:405 是 `(LAI+1)·raa + 70√(w/u)`（叶边界层不放大），与决定文字一致，我采用了这个。aeresist.comp:698 是 SCOPE 的严格式 `2·(LAI+1)·(raa + 70/LAI·√(w/u))`（×2 是 ve 的每面约定），比采用的式子每片叶多出 70/LAI·√(w/u)。如果要改用严格式，只需改 `scopeLeafResistance` 一处。

## 需要其他代理或主代理处理

- st 恢复 classes.json 的 `heatRoughnessKbConstant` 时，Ground 缺省写 `2.302585092994046`（ln 10）或直接用 `kKbConstantDefault`，**不要写 2.3026**。否则 st 与 fe/ve 会相差 1.5e-5，违反用户规则 1。
- 旧键名的别名（如 `soilThermal`、`rssMethod`、`variables.longwaveDown.fallback`、`backgroundHeterogeneity`）按决定放在各引擎的配置读取处。库只负责解析取值，可以直接用 `parseOption<E>(旧值)`。
- st 的 `longwaveFallback = none` 须在调用 `clearSkyLongwave(method, …)` 之前自行报错。
- 带方法分派的函数都接受整数编码；GPU 字段直接用 `UE_*` 宏比较即可。原有整数字段（rssMethod、thermalMethod、soilTemperatureMethod、vegetationTemperatureMethod、diffuseFractionMode）的数值没有改变。

## 验证

- `gen_unified_exchange_vectors.py`（打包的 Python 3 + numpy 2.3.5，无 JAX）：
  - 常数核对通过：C++ 121 个、GLSL 118 个，对照 TOML 121 键。
  - 方法编码核对通过：13 个键 30 个取值，Python 与 GLSL `#define` 一致。
  - 天空辐亮度归一化通过：6 组，复合 Gauss–Legendre 积分，相对误差 ≤ 1e-10。
  - 写出 441 条函数向量（69 个函数）和 93 条 option 行。新函数都有向量，覆盖边界与回退情况：NaN/Inf、e < 0、e = 0、T ≤ 0、ε_h 夹上下限、cosθ = 0 和 < 0、未知方法编码 7、kB⁻¹ 为 30/0/−1/NaN、LAI 为 0/NaN/−1。
  - 旧向量行逐字节不变。
- `powershell -ExecutionPolicy Bypass -File models/engine/tests/unified/build-check.ps1`：MSVC /W4 /permissive- C++17 编译无警告，**退出码 0**。
  - `vectors: 534 lines, 596 values, 70 functions, 0 failures (relative tolerance 1.0e-12; 0 values passed only via the 1e-13 absolute floor); worst relative difference 0.000e+00`
  - `Ad checks: 43, failures 0`（新增 13 项）
  - `unit checks (options, sky normalisation): 111, failures 0`：13 个枚举的名称往返与编码往返、非法编码回退、旧 GPU 整数编码不变、20 组 Simpson 积分归一化（≤ 1e-9）、地平线有界。
- Python numpy 路径自测：数组输入，方法参数传字符串、别名、未知值和整数，结果与 C++ 一致。设置 `warnings.simplefilter("error")` 后没有警告。`settings/engine_settings.py check` 输出 OK。**JAX 分支没有实测**：本机没有 JAX，新代码只用了 where、clip、log、power、zeros_like。
- GLSL：用 Vulkan SDK 1.3.275 的 `glslc --target-env=vulkan1.2`（与 CMake 相同），按构建时的暂存目录结构编译了以下着色器，全部退出码 0：
  - 一个调用全部新函数和宏的测试着色器
  - faceteb/energy.comp（启用 UE_FP64）
  - voxeleb/aeresist.comp（普通与 -DVOXELEB_MOST 两种）、evapo.comp、budget.comp（MOST）、updateTp.comp、biochemical.comp

  这一步只检查语法和类型。GLSL 的数值没有在 GPU 上跑过，但公式与 C++ 逐式对应。临时目录已删除。
- 没有运行 tools/build-engine.ps1，没有提交。
