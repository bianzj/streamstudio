# 公式统一 收尾：文档与界面说明同步（2026-12-08，unify-docs）

依据：`formula-spec.md`、`formula-lib-report.md`（§7 文献）、`formula-st-report.md`（§3 docs 建议）、`formula-hs-report.md`（§2 GUI、§3 docs 建议）、`formula-py-report.md`。仓库 `C:\work\streamstudio`。
`models/engine/docs/stream.md`、`stream-porting.md`（STREAM 代理已改）与 `python/stream-jax/docs/unified-modules.md`、`registry/modules.md`、`docs/python-tasks.md` 3.6（Python 代理已改）**未动**。
所有编辑都用定点 edit（无全局替换脚本）；改动处注明“2026-12-08 公式统一”。没有构建前端、没有启动或触碰服务器（4199）。

## 0. 验证

| 检查 | 结果 |
|---|---|
| `node --check`：main.js、project-schema.js、param-defaults.js、i18n.js、stream/forcing-panel.js、server/stream/config.mjs | 全部 exit 0 |
| node 导入 project-schema.js 的功能检查 | FacetEB/VoxelEB 新建工程 `stabilityCorrection` = true；删掉字段后 normalize → true；显式 false → false；soilset 带 `rssMethod: sellers`、`thermalMethod: johansen`；building_surface h_in = 7.69；`projectToXml` 写出 `<stabilityCorrection>1`、`<urbanPlanAreaIndex>0.4`、`<rssMethod>sellers</rssMethod><thermalMethod>johansen</thermalMethod>`、`<indoorHeatTransferCoefficient>7.69`；validate 通过。`rssMethod: 'bogus'` → 报错；未引用材质 R_f = 9 → 告警 |
| i18n.js 重复键检查 | 无重复 |
| 与备份 `backup-20261208-before-formula` 逐行 difflib 比对（14 个改动文件） | 所有“替换”行都是本次有意改动（含“2026-12-08/公式统一”或新常量引用的行，其余 13 行逐条人工看过，是同一处改动的续行），没有误改字符 |

## 1. 文档改动（docs/ 及其他 *.md）

### docs/runtime-principles.md
- 2.2.3 light：`skyTemperature` 只用于无气象 RT 模式，EB 由 L↓ 推出、缺测回退 Prata/Swinbank。
- 2.2.4 control 表：`stabilityCorrection` 新工程 true、缺字段按 true（原仅 eVoxelEB、缺字段 false）。
- 2.3 校验表：墙体 h_in 缺键回退 7.69；新增“公式方法键”行（rssMethod/thermalMethod/roughnessMultiplier/convectiveScale 校验）。
- 3.x 光源：天空温度只给 RT；VoxelEB/FacetEB 天空 (Rli/σ)^¼ 各向同性，删程序化角度项。
- 4.3 FacetEB：控制表 `stabilityCorrection` 缺省 true、新增 `heatRoughnessKb` 行；SPA 海拔（工程 `meteo.elevation`，缺省 0 m，原 100 m）；耦合准备段（DOE-2、U_eff、长波缺测 Prata/Swinbank，删 250 K）；4.3.7 显热（DOE-2 全式、R_f 表、TARP、V 定义、水面 Charnock + Brutsaert）、潜热（凝露、删 θ<0.03、Sellers）、地面阻抗（Yang kB⁻¹ + bulk、删 (LAI+1)、smoothstep、删 Kondo–Ishida `groundExchange`）；方法 2 土柱 17 层零通量；新增 Johansen 热物性段；气孔 Ball–Berry 自洽（40 次、1e-6 ppm）；4.3.8 MOST 缺省开、Garratt φ*、Deardorff w* 每次迭代更新、删 P[28] 地面模式；成像天空改 (L↓/σ)^¼（原 DEFERRED 说明）；待核对项中“海拔 100 m”两处更新。
- 4.4 VoxelEB：气象文件 Rli 缺测按晴空补、不再报错（含 2026-12-05 修补规则）；TLAST 17 槽（规模检查表 17×8 B）；迭代循环后补 w* 收敛与新诊断字段；土壤方法 2（17 层零通量、Johansen、h_in 7.69、Sellers、删干土截断与 θref/θ 缩放、凝露旁路）；与 FacetEB 对照段；植被 Ball–Berry 自洽；新增“气动阻抗（2026-12-08 公式统一）”段；稳定度段（缺省开、legacy 兼容点）；过程文件剖面 17 层、recordFloats 10 + 层数。
- 5.x STREAM：`soilHeatMethod` depth 3 m/17 层；`heatRoughnessKb` 行（≤0 按公式、classTable 地类覆盖、classes.json 删常数）；`soilThermal` 4.186e6；强迫 `fallback: brutsaert` → Prata（两处）；节点流程补 SPA ΔT/折射、括号法回退改为所有节点，新增 STREAM EB 物理一段摘要（指向 stream.md 新节）。

### docs/theory-manual.md
- 7.2 新增 **“统一交换公式（2026-12-08 公式统一）”** 一节，20 条：ψ（Paulson/Dyer，ζ∈[−5,1]）、Garratt φ*、Deardorff w*、kB⁻¹（Yang 2008 β=7.2/Re_c=70、Kanda 2007、Brutsaert 光滑面 30ν/u*·e^(−13.6κPr^⅔) ≤ 0.01 m、ν(T,p)、覆盖规则）、整体阻抗、阻抗网络（删 (LAI+1)、70√(w/u) 不乘 2、smoothstep）、Macdonald（A 4.43、β 1、C_D 1.2、λf）、DOE-2/TARP（系数、R_f 表、V 定义、路面例外）、Churchill–Bernstein、水面 Charnock、Prata/Swinbank 与 T_sky、soilwat 共享内核、Ball–Berry 自洽、Sellers、凝露、Johansen、17 层土柱、ISO 6946 h_in、SPA（ΔT、折射、海拔）、Hapke K=1.0；文献核实情况指向 formula-lib-report §7、§9。
- 历史段落加取代说明：rar 积分形式、VoxelEB 地面自由对流、VoxelEB MOST 迭代、FacetEB 地面自由对流、城市街谷（Masson/Rowley）。
- 0.2：反射天空的 strd 回退 Prata；soilwat 共享内核；起转段 depth 土柱 3 m。
- 7.2 末 Ball–Berry/Sellers 句；7.3 土柱段（新统一描述 + 旧描述标为历史）；土壤热物性口径（Johansen 缺省）；12 层→17 层；FacetEB 水面 h → 对数律；墙体 h_in 7.69；FacetEB 船舶 h_in 与相对风 DOE-2；VoxelEB 船舶 DOE-2；车辆 DOE-2（R_f 1.11/1.00）。

### docs/user-manual.md
- 5.2 末新增 **“公式统一（2026-12-08）”**：新键与缺省（STREAM `heatRoughnessKb`、`indoorConvection`；三维 `stabilityCorrection`、`rssMethod/thermalMethod/Satwater`、`roughnessMultiplier/convectiveScale`、`planAreaIndex/frontalAreaIndex`、h_in 7.69、`meteo.elevation`；气象长波回退）与**结果变化提示**（叶温、裸土、城市、物体、土壤、天空、太阳位置）。
- 7.1 天空温度说明；9.3.1 墙体表 h_in 7.69，新增 `roughnessMultiplier`、`convectiveScale` 两行；9.3.2/9.3.3 船舶航速 DOE-2、h 7.69（3 处）；13.3 方法 2 土柱统一描述，新增“土壤阻抗与热物性方法”段（rssMethod/thermalMethod）、cs/rhos/lambdas 仅 constant；植被方法后补 Ball–Berry 自洽；大气稳定度两段（缺省开、删自由对流、w*）；TEB 街谷段（Macdonald、DOE-2、Kanda、λp/λf 界面项、结果升温提示）；“多层土壤温度”改为 0–3 m 17 层、零通量、记录 27 float、显存 ×2.1。

### docs/code-modules.md
- 新增行：`param-defaults.js`（FORMULA_DEFAULTS 等）、`unified_exchange.h`（共用库）、`pixeleb/urban_energy.*`。
- `urban_aerodynamics.h`：删除 `neutralExchange/surfaceCoefficient/convectiveVelocity`，新增 `canyonGeometry/Exchange/macdonaldExchange`、`kFallbackPlanAreaIndex`、`kRoadRoughness`，行数 96。
- `energyphysics.h` 6.7.1 表：`soilEdges` 18 界/17 层零通量、ψ 转调共用库、`aerodynamics` 新内容、`BareSoilExchange`、新增 `doe2Exchange/ConvectionExchange`、删除 `groundFreeConductance/groundExchange`；`energy_math.glsl` 行（删 groundExchange、加 doe2Exchange 与 Ball–Berry 循环）。
- `atmosphere_lut.h`（各向同性天空）；VoxelEB：`fluid_coupling.glsl` 新函数（voxelDoe2Coefficient、surfaceExchangeRaa、surfaceSensibleSlope、localSoilResistance、localSoilThermal）与删除项、`unified_exchange.glsl`、functions.glsl 改动；新增 `cpu_soil_energy` 段（新字段 stabilityCorrection、heatRoughnessKb、kCpuSoilColumnLayers）；`FluidParameters` 128 → 176 B（unifiedExchange、urbanWinds）、`SoilSet.rssMethod/thermalMethod`；`SOIL_COLUMN_LAYERS/TLAST_STRIDE`；过程文件 recordFloats 27、元数据 17 层深度；VoxelEB SPA 海拔 0 m；第二份 SPA 删除、`spaDeltaT`。
- STREAM：`optics.cpp` → `shared/optics/bsm_soil.h`；`spa.h/.cpp` 新增 `spaDeltaT`；`energy.h/.cpp` 改调共用库、`heatRoughnessScheme`；`heat_conduction` 3 m/17 层（两处）；`forcingBrutsaertLongwave` → `forcingClearSkyLongwave`。

### docs/forcing-metadata.md
- 4.6 `fallback: "brutsaert"`：键名沿用、按 Prata 1996（含公式与新旧数值），露点缺测时 Swinbank、不再给 NaN。
- 第 7 节警告文字改为 Prata。
- 新增第 11 节“三维引擎气象文件的长波缺测”：VoxelEB Rli ≤ 0/非有限 → 晴空补、不报错；FacetEB 删 250 K；STREAM `none` 仍报错（未改）。

### 其他
- `docs/lst-lsct-inversion.md`：strd 回退改 Prata 一句。
- `docs/vehicle-thermal.md`：行驶外表面对流改 DOE-2（R_f 1.11/1.00）。
- `docs/release-next-draft.md`：顶部新增“公式统一”变更条目（主要变化、新键、结果变化、各报告位置）。
- `tests/003-urban/urban_block/README.md`：城市交换说明改为 Macdonald/DOE-2/Kanda。
- `tests/README.md`：看过，没有公式描述，不改。

## 2. 界面与服务端

| 文件 | 改动 |
|---|---|
| `src/renderer/src/param-defaults.js` | 新增 `FORMULA_DEFAULTS`（stabilityCorrection true；rssMethod/rssMethods；thermalMethod/thermalMethods；roughnessMultiplier 0 与 roughnessByCategory 1.52/1.00/1.11；urbanPlanAreaIndex 0.3；heatRoughnessKb 0；soilColumnLayers 17、soilColumnDepth 3）；`SCENE_FALLBACKS.wallIndoorHeatTransferCoefficient = 7.69`；`SKY_TEMPERATURE` 注释改为仅 RT 模式 |
| `src/renderer/src/project-schema.js` | 导入 `FD`；新建工程 `stabilityCorrection = FD.stabilityCorrection`（**全部模式 true**，原仅 VoxelEB）；normalize 缺字段 → true、显式 false 保留；XML 导出 `stabilityCorrection === false ? 0 : 1`；`urbanPlanAreaIndex/urbanFrontalAreaIndex`（> 0 才写）；建筑表面/屋顶/外保温墙与船舶 h_in 8 → 7.69（载具各部件 h_in 是按部件取的值，未改）；三种土壤预设加 `rssMethod`、`thermalMethod`；墙体校验与 XML 缺键回退 8 → 7.69；soilSet XML 对 Soil 写 `<rssMethod>`、`<thermalMethod>`；validate 新增方法键、R_f（0–5）、convectiveScale > 0 检查 |
| `src/renderer/src/main.js` | 导入 `FORMULA_DEFAULTS`；XML 导入：缺 stabilityCorrection → 开、读 urbanPlan/FrontalAreaIndex、soilSet 的 rssMethod/thermalMethod、h_in 缺省 7.69；稳定度下拉“Monin–Obukhov 修正（默认）/中性大气”，缺字段显示为开；VoxelEB 耦合说明加 w*；TEB 街谷增加“平面面积指数 λp（可选）”“迎风面积指数 λf（可选）”输入（留空/≤0 删除键）与 Macdonald/DOE-2/Kanda 说明；天空温度 title 与说明“仅无气象的 RT 模式使用，EB 由 L↓ 推出”；土壤方法 2 说明“0–3 m 17 层、零通量（原 VoxelEB 0–1 m 8 层）”；材质编辑（物化预设对话框与对象物化表单两处）：土壤显示“土壤表面阻抗方法 Sellers/常数”“土壤热物性方法 Johansen/常数”下拉，rss、cs、rhos、λ 标签改“仅常数…时使用”，饱和含水量标签加 θs；建筑/船/车等非土壤固体显示 DOE-2 `roughnessMultiplier`（0 = 按类别）与“对流换热倍率（乘在 DOE-2 h 上）”及说明；墙体室内换热系数缺省 7.69；`physicalFromForm` 读回 rssMethod、thermalMethod、roughnessMultiplier、convectiveScale；预设摘要显示方法与 R_f |
| `src/renderer/src/i18n.js` | 19 条新界面文字的英文 |
| `src/renderer/src/stream/forcing-panel.js` | 注释：brutsaert 值名沿用、引擎按 Prata（界面文字本来就是“晴空参数化”，未改） |
| `server/stream/config.mjs` | `heatRoughnessKb` 校验信息“≤0 表示按地类”→“按公式计算 kB⁻¹”（加注释）。核对：服务端只在工程写了数值时才转发 `heatRoughnessKb`，不写死缺省；`soilThermal` 转发 moisture/constant，与引擎一致；无其他旧公式相关键 |

## 3. 未改与理由

1. **历史记录类文档未改写**：`docs/release-2.0.1/2.1.0/2.2.0.md`、`model-remaining-issues-20261005.md`、`review/*.md`、`docs/superpowers/plans/*`、`docs/testing/*`、`streamjax-refactor-plan.md`、`voxel-adaptive-and-direction.md`（实验条件“天空 250 K”）记录的是当时的做法与数字，改写会失真；现行说明集中在 runtime-principles / theory-manual / user-manual / code-modules，release-next-draft 加了统一条目。theory-manual、user-manual 中的旧段落保留并标为历史。
2. **`.packaging/` 下的 README 副本**（打包暂存）未改，打包时由脚本重新生成。
3. **载具 `indoorHeatTransferCoefficient`**（车身 7、玻璃 8、引擎盖 10）是 vehicle-thermal 按部件设计的值，不是缺省回退，未改为 7.69。
4. **GUI XML 导出未写 `roughnessMultiplier`**：引擎直接 XML 路径只在 `surfaceEnergy` 块读 R_f，而界面 XML 对非光伏材质只写 soilSet；主路径（project.json → 引擎）已带该键。光伏材质的 surfaceEnergy 会自动展开 params，含 R_f。
5. **FacetEB `meteo.elevation`、`control.heatRoughnessKb` 没有界面输入项**（任务清单未要求；工程 JSON 可直接写），文档已说明。
6. **旧工程缺 `stabilityCorrection` 现在按开**：与引擎缺键行为一致（spec §23），但会改变缺字段旧工程的结果；内置示例若显式写了 false 仍为中性。`tools/regression` 等用 `createDefaultProject` 生成的冻结输入会随之变化，需主代理重生成基线时留意。
7. 数值、行号均取自各阶段报告与源码现状；未运行引擎（不允许构建），文档中的“结果变化”量级来自各报告的独立小程序与合成场景，不是整景回归。
