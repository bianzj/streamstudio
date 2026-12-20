# 方法选项恢复与键名统一：三维引擎（FacetEB / FacetRT / VoxelEB / VoxelRT）报告

代理：opt-hs2（接手 opt-hs，前任因额度中断：代码基本已改完、已构建，未写报告）。仓库 `C:\work\streamstudio`，起点 `895a946`，未提交。
依据：`method-options-decisions.md`（含末尾“补充”的 GUI 键位置）、`options-lib-report.md`（共用库 parseOption / UE_* 编码）。

## 1. 结论

- 决定 #1–#14 在 fe / ve / FacetRT / VoxelRT 中全部落实；取值一律用共用库 `stream::unified::parseOption`（C++）/ `UE_*`（GLSL）解析，旧键、旧值只作别名（stderr `stream-engine: note:`），未知值 → 推荐值 + `warning:`，不报错退出。
- 本轮核对后**没有再改代码**（前任改动经逐项 grep 核对，完整）；没有改 `tests/` 示例（理由见 §4）。
- 验证（新 exe，私有运行目录 `opt-hs\rt-new`，是 `models\bin_x64\Release` 18:26 构建的副本）：
  - 内置示例原样（旧键写着旧值）与基线 `engine-before.exe`：**逐位相同**（crop 49/49 个输出文件，ubve 17/17，ubfe 7/7）。
  - 去掉旧键、用**新键**显式写回旧值（soilHeatMethod=depth、diffuseSplit=fixed、soilEmissivityModel=constant）：与基线**逐位相同**（三例同上）。
  - 缺省配置（不写这些键）只因有意的默认变化（surface / erbs / hapke）而变，全部收敛。
  - 每个新选项各跑一次：都能跑、收敛（下面有一个例外，属已知的求解器脆弱点，不是选项代码问题）、数值合理。
  - tests/histream 7 个 CPU 测试全部通过。

## 2. 改动（文件:行号，均带 `2026-12-09 方法选项（决定 #n）` 注释）

| 决定 | 内容 | 位置 |
|---|---|---|
| 公共 | 新文件：三维工程 JSON 的选项读取（键在哪里、旧键怎样映射、警告只打一次）；取值解析全交共用库 | `models/engine/shared/io/method_options.h`（新文件，1–238） |
| #1 stabilityCorrection | true \| false \| "prescribedL"。false 为纯中性；VoxelEB 只有 prescribedL 才取 XML 的 L；FacetEB 没有给定 L，prescribedL 按中性处理并警告 | `shared/io/fileio_json.cpp:297-303`、`shared/io/fileio.cpp:1427-1443`（XML 路径）、`voxeleb/voxeleb.cpp:1715-1721`、`shared/physics/facetrtcore.cpp:3885-3887,3930` |
| #2 heatRoughnessMethod | formula \| constant；constant 没给值时用 `kKbConstantDefault` = 2.302585092994046；>25 夹到 25 并警告；只写正数 heatRoughnessKb、没写方法键 → constant | `method_options.h:106-138`、`fileio_json.cpp:304-310`、`facetrtcore.cpp:3888,3901,3931-3932` |
| #3 urbanRoughnessMethod | macdonald \| ruleOfThumb（库 urbanDisplacementRoughness） | `shared/io/projectjson.cpp:145`、`shared/physics/urban_aerodynamics.h:27,70-74`、`voxeleb/shader/aeresist.comp:303-308`、`voxeleb/command.cpp:730-734`、`shared/histream/structs_cg.h:563`、`shared/shader/histream/parameters.h:405` |
| #4 longwaveFallback | prata \| brutsaert \| swinbank \| none；fe/ve 的 none → prata 并警告；无湿度时退到 swinbank 并计数 | `method_options.h:146-156`、`fileio.cpp:2141-2150`（VoxelEB 气象读取）、`facetrtcore.cpp:3902,7638-7648,6212`（FacetEB，运行结束汇总警告） |
| #5 skyAngularModel | isotropic \| angular（库 skyAngularRadiance，半球积分归一到同一 L↓）。只作用于方向成像的天空项：VoxelEB/VoxelRT 图像着色器的天空像元（因子 = L(θ)/(L↓/π)，特化常量 2）；有 LUT 但 LUT 没给天空辐亮度时走 atmosphere_lut 的 Planck 分支，同样乘这个因子。EB 用的 L↓ 不变。FacetEB/FacetRT：面元图像没有天空像元，反射天空是朗伯辐射度项，只取决于半球 L↓（归一化后不变），所以 angular 不起作用并给出警告 | 新文件 `shared/shader/histream/sky_angular.glsl`；`voxeleb/shader/voxelrad_image.comp:67,300-304`、`voxelrt/shader/voxelrad_image.comp:57,238-243`、`voxeleb/pipeline.cpp:124-135`、`voxelrt/pipeline.cpp:94-104`、`voxelrt/voxelrtio.h:153`、`voxelrt/host_scene.cpp:36`、`voxelrt/voxelrt.cpp:622`、`shared/physics/atmosphere_lut.h:387,426-434`、`facetrtcore.cpp:3889-3892` |
| #6 canopyResistanceNetwork | ground \| scope（库 canopySoilResistance / canopyLeafResistancePerLeaf）；GPU 在 VoxelEB aeresist，CPU 在 FacetEB energyphysics（VoxelEB 的 CPU 路径只算裸土，不涉及冠层） | `voxeleb/shader/aeresist.comp:103-108,393-421`、`shared/physics/energyphysics.h:361-403`、`facetrtcore.cpp:6106-6121,7766-7767` |
| #7 soilBottomBoundary | zeroFlux \| fixedTemperature（只对 depth 土柱有效）；固定底温取材质 Tsoil（°C；>150 视为 K） | GPU：`shared/shader/histream/functions.glsl:1818-1878`、`voxeleb/shader/evapo.comp:346-351`、`updateTp.comp:238-244`、`budget.comp:347-351`；CPU：`voxeleb/cpu_soil_energy.cpp:76-81`、`cpu_soil_energy.h:37-39`、`cpu_voxeleb.cpp:414-417`、`energyphysics.h:138-160`、`facetrtcore.cpp:299-300,7399-7414,9081-9085` |
| #8 / #9 | 材质 params.soilResistanceMethod（sellers \| constant；旧 rssMethod）、params.soilThermalMethod（johansen \| constant；旧 thermalMethod）；编码就是原来的 rssMethod / thermalMethod 整数 | `method_options.h:173-183`、`fileio_json.cpp:834-837`、`facetrtcore.cpp:4725-4735` |
| #10 soilHeatMethod | control.soilHeatMethod（surface \| depth \| direct），旧 control.soilTemperatureMethod、材质 params.method 1/2/0 作别名；缺省 surface | `method_options.h:158-171`、`fileio_json.cpp:823-825`、`facetrtcore.cpp:4052-4065` |
| #11 photosynthesisModel | collatz \| md12，旧 vegetationTemperatureMethod 0/1 作别名 | `fileio_json.cpp:294-295`、`facetrtcore.cpp:3936-3937` |
| #12 diffuseSplit | light.diffuseSplit（erbs \| fixed），旧 diffuseFractionMode 作别名；缺字段 erbs（原来是 fixed）；固定比例仍用 light.direct / diffuse | `method_options.h:192-197`、`fileio_json.cpp:423-425`、`fileio.cpp:1335-1346`、`facetrtcore.cpp:3950-3952` |
| #13 soilEmissivityModel | scene.background.soilEmissivityModel（hapke \| constant），旧 heterogeneityEnabled 作别名；缺字段 hapke；强度 angularEffectStrength 是隐藏参数，缺省 0.5（理由见 §5） | `method_options.h:199-227`、`fileio_json.cpp:553-555`、`facetrtcore.cpp:3965-3968,5447-5450` |
| #14 indoorHeatTransferCoefficient | fe/ve 原本就读材质 params.indoorHeatTransferCoefficient（缺省 7.69，2026-12-08 已统一），本轮不用改 | `facetrtcore.cpp:4112`、`fileio_json.cpp:909` |
| 诊断 | VoxelEB 能量平衡诊断 JSON 写出实际生效的 `methodOptions`；FacetEB 运行摘要同样写出 | `voxeleb/voxeleb.cpp:1259-1275`、`facetrtcore.cpp:10201-10222` |
| 结构 | settings 加方法编码字段；GPU fluidParameters.methodOptions（x 城市粗糙度，y 冠层网络，z 底边界） | `shared/histream/structs.h:400-409`、`structs_cg.h:563-568`、`voxeleb/voxelebio.h:170-175`、`voxeleb/voxeleb.cpp:247-251` |
| 测试 | cpu_voxel_soil_test 增加 fixedTemperature 用例 | `tests/histream/cpu_voxel_soil_test.cpp:60-79` |

## 3. 验证数字

工具：`opt-hs\batch.mjs`（调 `run.mjs` 改 JSON 再运行；比较根目录输出 .tif/.csv/.txt/.bin 的 MD5），`opt-hs\lists.json`，结果在 `opt-hs\summary-{A,B,C,D}.jsonl`，运行目录在 `opt-hs\runs\`。输入是前任从示例生成的 seproject，在 `opt-hs\inputs\{crop,ubve,ubfe}`；`*-nolw` 是把气象第 7 列 Rli 置 0 的副本，用来触发长波回退。基线 `base-*` 是 `engine-before.exe` 的结果（前任跑的）。
crop = 001-maize/crop_gpp_npp VoxelEB（47 个节点，基线 stabilityCorrection=true）；ubve / ubfe = 003-urban/urban_block 的 VoxelEB / FacetEB（5 个节点，stabilityCorrection=false）。下表 T 是 10.5 µm 亮温的时间平均（K），后面是 [最小, 最大]；Ts 是 FacetEB 土柱表面温度（K），按节点列出。

### 3.1 与基线一致性
| 运行 | 结果 |
|---|---|
| crop / ubve / ubfe 原样（旧键旧值） | 49/49、17/17、7/7 逐位相同（前任的 new-* 与本轮的 *-oldnew 都是这样） |
| `*-oldnew`：删掉旧键，用新键写旧值（depth / fixed / constant） | 49/49、17/17、7/7 逐位相同 |
| `*-def`：缺省（surface + erbs + hapke） | crop T 297.699 → 298.018 [285.50, 309.82]，47/47 收敛；ubve 308.127 → 307.749；ubfe 5/5 收敛，不收敛面元比例 ≤ 0.08 % |
| stabilityCorrection="prescribedL" 与 false 比较 | crop 49/49、ubve 17/17、ubfe 7/7 逐位相同（工程 JSON 的 L 恒为 0）；FacetEB 给出警告 |
| heatRoughnessKb=2.302585…、不写方法键（旧写法）与 heatRoughnessMethod=constant（不写值）比较 | 49/49 逐位相同 |
| longwaveFallback=none 与 prata 比较（缺 L↓） | crop 49/49、ubfe 7/7 逐位相同，并警告“none → prata” |
| longwaveFallback=brutsaert，有实测 L↓ | 与基线逐位相同（回退式没有用上） |

### 3.2 各新选项一次运行（都能跑，数值合理）
| 选项 | crop（VE）T 平均 [min,max]，收敛节点 | ubfe（FE）Ts，收敛 | ubve（VE）T |
|---|---|---|---|
| 基线 | 297.699 [286.27, 308.78]，47/47 | 303.866/306.008/307.675/309.551/311.073，5/5 | 308.127 |
| stabilityCorrection=false / true | false：298.027（与基线 true 比较） | true：303.664…310.944，5/5（最多 65 次迭代） | true：307.773 |
| heatRoughnessMethod=constant | 297.947 | 303.892…311.113 | — |
| heatRoughnessKb=30 → 夹到 25 并警告 | 300.135 [287.27, 314.04] | 304.023…311.382 | — |
| urbanRoughnessMethod=ruleOfThumb | — | 303.998…311.514 | 308.384 |
| canopyResistanceNetwork=scope | 297.708 | 303.964…311.267 | 308.319 |
| soilBottomBoundary=fixedTemperature | 与基线逐位相同（见注 a） | 表面逐位相同；底部通量 5.45→5.38 W m-2（原来为 0） | 逐位相同（注 a） |
| soilResistanceMethod=constant | 299.184 | 304.640…313.972 | — |
| soilThermalMethod=constant | 297.677 | 304.183…311.646 | — |
| photosynthesisModel=md12 | 297.680，47/47 | 303.862…311.061，5/5 | — |
| diffuseSplit=erbs | 297.685 | 303.751…311.083 | — |
| soilEmissivityModel=hapke | 297.677 | 303.915…311.215 | — |
| soilHeatMethod=surface | 298.009 | 5/5 收敛 | — |
| skyAngularModel=angular | 与基线逐位相同（注 b） | 逐位相同 + 警告（设计如此） | 逐位相同（注 b）；打开天空盒、VZA=80 时：300.303 → 300.353，只有 7 张图像变，流体与能量输出 10 个文件逐位相同 |
| 缺 L↓：prata / brutsaert / swinbank | 297.705 / 297.674 / 297.636 | 304.099…311.456 / 304.102…311.450 / 304.092…311.618 | — |

注 a：底温在 3 m 处，几小时到一天内对表面的影响小于 float32 能分辨的量级，图像逐位不变是正常的。FacetEB 的底部通量变化、CPU 测试，以及 GLSL Soilheatflux 底部 Dirichlet 项的代码核对（`functions.glsl:1842-1846`），说明这个选项确实接上了；诊断 JSON 的 methodOptions 里也记为 fixedTemperature。
注 b：两个示例都是 skyboxEnabled=false，图像里没有天空项，所以不变。打开天空盒的对照（D 组）证明 angular 生效，而且只改变方向成像。

**例外（需要关注）**：`crop-nolw-brutsaert` 的节点 35（傍晚转入稳定层结、低风）用满 450 次迭代，3476 个单元里 1533 个没有收敛，状态 warning，exit=2；没有超过 maxUnconvergedFraction，输出照常写出。这个节点本来就难：基线 147 次，prata 回退 216 次，swinbank 58 次。Brutsaert 的 L↓ 稍低，把它推过了上限。这属于 VoxelEB MOST 迭代在稳定转换时段的已知脆弱点（同 formula-ve-conv-report 一类），不是选项代码的问题；本轮没有改求解器。

### 3.3 CPU 测试（tests/histream）
目标被 EXCLUDE_FROM_ALL，我在构建锁下逐个 `cmake --build … --target`。7 个全部通过：cpu_executor、cpu_ray_bvh、cpu_voxel_fluid、cpu_voxel_ray、cpu_voxel_soil（含 fixedTemperature；“low-wind MOST: 153 of 153 closed”）、facet_backend、liberty。

## 4. 示例改动：没有
决定 #1 要求“依赖旧 XML-L 行为的示例改写为 prescribedL”。核对结果是**没有示例依赖它**：
- tests/ 下写 stabilityCorrection=false 的都是工程 JSON（001-maize、002-rainforest、003-urban、004-yanqing 及子目录），没有 VoxelEB XML 工程（tests/ 下的 xml 里没有 aerocond/stabilityCorrection）。
- JSON 路径的 AeroCond 固定为 `{type 0, L 0, ustar .3, …}`（`fileio_json.cpp:973`），所以旧行为“false 时取 XML 的 L”实际就是 L=0，即中性，和新的 false 完全一样。实测：urban_block 的 ve（false）与基线 17/17 逐位相同，prescribedL 与 false 也逐位相同。
- 把这些示例改成 "prescribedL" 不会改变结果，反而会让 FacetEB 打印“没有给定 L”的警告，所以没有改。

## 5. 决定 #13 的强度缺省：保留 0.5
st 的 Hapke（`shared/imaging/physics/hapke.h`）反求 w，让**半球**发射率等于基础发射率，方向发射率直接取 Hapke 值，不做混合。fe/ve（`shared/shader/histream/background_hapke.glsl:114-137`，FacetEB CPU 同式）用 w = 1−ε² 并按**天底**归一（天底保持基础值），再按 strength 和朗伯值线性混合。两者归一方式不同，strength=1.0 也不等价于 st，所以按规则保留 0.5（`method_options.h:202`）。

## 6. 需要主代理处理 / 未做项
1. **构建后处理失败（影响所有人）**：`build/engine/CMakeCache.txt` 里的 `Z_VCPKG_PWSH_PATH` / `Z_VCPKG_POWERSHELL_PATH` 指向一个已经不存在的 Codex pwsh（`C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime…/pwsh.exe`）。vcpkg applocal 的 post-build 因此报 MSB3073，`build-engine.ps1` 报失败，但 exe 已经链接好。一次 `--target` 构建多个目标时，MSBuild 会在第一个目标后停止。修法：重新配置时传 `-DZ_VCPKG_PWSH_PATH=<现有 pwsh/powershell.exe>`，或删掉这两个缓存项。我没有动共享的构建缓存。
2. VoxelEB 傍晚稳定转换节点的收敛脆弱点（§3.2 例外），建议另开任务。
3. VoxelRT / FacetRT 没有单独跑示例：VoxelRT 的天空项和 VoxelEB 用同一个 sky_angular.glsl，构建时 SPIR-V 编译通过；FacetRT 按设计不受 skyAngularModel 影响。
4. fe/ve 里 7.69 仍是字面量（值与 `kIndoorConvection` 相同），没有改成库常量，以免为此重新构建。
5. 共用库 GLSL 注释写的是 “2.3026”（`unified_exchange.glsl:49,340`，属于 lib 文件），实际常量是 2.302585092994046，只是注释写法。
