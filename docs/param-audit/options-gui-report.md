# 方法选项恢复与键名统一：界面与服务端部分（opt-gui，2026-12-09）

仓库 `C:\work\streamstudio`，起点 `895a946`，未提交。依据 `method-options-decisions.md`（14 个键）。改动处都注了 `2026-12-09 方法选项（决定 #n）`。

## 1. 结论

- **写出**：三维工程（project.json / 统一工程 / 运行目录 seproject.json）和 STREAM 工程、STREAM 引擎配置只写新键名、新取值名。
- **读入**：旧键、旧取值只作别名，打开时转换为新键，设置不丢；隐藏值（中性大气、prescribedL、SCOPE 网络、固定深层温度、direct、swinbank / none）原样保留。无效取值按推荐值处理并给出提示，不报错。
- **默认值**：新三维工程 `soilHeatMethod = surface`（不再写 2 / depth），`diffuseSplit = erbs`，`soilEmissivityModel = hapke`，其余取推荐值。Hapke 强度不再写缺省 0.5；旧工程原有的值保留。
- **界面**：推荐项排第一，标“（推荐）”。隐藏项只在旧工程用到时出现，标“（旧工程设置）”，可以改回推荐值。新增 4 个备选：晴空长波 prata / brutsaert，kB⁻¹ formula / constant（选 constant 时出现数值框），城市 d、z0 macdonald / ruleOfThumb，天空角度 isotropic / angular。室内换热系数、Hapke 强度滑块和逐材质“方法”输入框已从界面移除。
- **收敛判断**：服务端和界面都没有用“迭代数 == 预算”判断收敛（收敛状态一直取自引擎）。唯一相关处是 VoxelEB 运行质量摘要硬写的“/50”，已经去掉。服务端改为读取引擎的新诊断字段，汇总进运行清单，并在日志里提示。
- **验证**：`npm run build:gui` 通过（只有原有的 chunk 大小提示）。仓库没有 `npm test`，我写了 4 个自检脚本，全部通过（见 §5）。

## 2. 键名与位置（GUI 写出；引擎需按此读取，新旧键都要接受）

### 三维（FacetEB / VoxelEB）
引擎输入 `input/seproject.json` → `modes[mode].configuration`，与 project.json 的 `configuration` 同构。由 fileio_json.cpp 和 facetrtcore.cpp 的 projectToXml 读取。

| # | 新键（位置） | 取值（首个为推荐） | 旧键 / 旧值（GUI 读入时转换，写出时删除） |
|---|---|---|---|
| 1 | `control.stabilityCorrection` | `true` \| `false` \| `"prescribedL"` | 1/0、"true"/"false" 也接受 |
| 2 | `control.heatRoughnessMethod` + `control.heatRoughnessKb`（只在 constant 时写） | formula \| constant | 只写正数 heatRoughnessKb → constant；constant 无值 → 2.3026；> 25 夹到 25 并提示 |
| 3 | `control.urbanRoughnessMethod` | macdonald \| ruleOfThumb | — |
| 4 | `control.longwaveFallback` | prata \| brutsaert \| swinbank \| none | — |
| 5 | `control.skyAngularModel` | isotropic \| angular | — |
| 6 | `control.canopyResistanceNetwork` | ground \| scope | — |
| 7 | `control.soilBottomBoundary` | zeroFlux \| fixedTemperature | — |
| 8 | Soil 材质 `params.soilResistanceMethod` | sellers \| constant | `params.rssMethod` |
| 9 | Soil 材质 `params.soilThermalMethod` | johansen \| constant | `params.thermalMethod`（moisture 也读作 johansen） |
| 10 | `control.soilHeatMethod` | surface \| depth \| direct | `control.soilTemperatureMethod` 0/1/2；缺时取第一个 Soil 材质 `params.method`。**GUI 不再写任何材质的 `params.method`**（Building/Vehicle/Ship/木质也不写） |
| 11 | `control.photosynthesisModel` | collatz \| md12 | `control.vegetationTemperatureMethod` 0/1 |
| 12 | `light.diffuseSplit` | erbs \| fixed | `light.diffuseFractionMode`；新旧都缺 → erbs。fixed 的比例仍用 `light.direct` / `light.diffuse` |
| 13 | `scene.background.soilEmissivityModel` | hapke \| constant | `scene.background.heterogeneityEnabled`（true → hapke，false → constant）；`angularEffectStrength` 为隐藏参数，只在工程已有时写 |
| 14 | 材质 `params.indoorHeatTransferCoefficient` | 7.69 | 键名不变；界面不显示，物化对话框用隐藏字段带回原值 |

统一工程（project-unified.js）的共享层天空也改为 `shared.sky.diffuseSplit`，旧 `diffuseFractionMode` 作别名。JS 的 `projectToXml`（仓库内没有调用方）同样改写新标签：Control 下 `<soilHeatMethod>`、`<photosynthesisModel>` 等方法标签；`<diffuseSplit>`；`<soilEmissivityModel>`；soilSet 下 `<soilResistanceMethod>` / `<soilThermalMethod>`，不再写 `<method>`。

### STREAM（`server/stream/config.mjs` → 引擎 JSON 的 `temperature.energy.*`）
- **总是写出**：`soilThermalMethod`（johansen \| constant，替代旧 `soilThermal`，旧 moisture = johansen）和 `soilEmissivityModel`。
- **工程写了才转发，未写时用引擎缺省 = 推荐值**：`stabilityCorrection`（布尔）、`heatRoughnessMethod`（+ `heatRoughnessKb`，只在 constant 且给了值时写，上限 25；constant 无值时**不写数值**，由引擎查地类常数表）、`urbanRoughnessMethod`、`longwaveFallback`、`skyAngularModel`（EB 与 RT 都转发）、`canopyResistanceNetwork`、`soilBottomBoundary`（+ `deepSoilTemperature`，K，只在 fixedTemperature 时写）、`photosynthesisModel`、`diffuseSplit`（+ `diffuseFraction` 0–1）、`soilHeatMethod`。
- **土壤阻抗**：`soilResistanceMethod` + `soilResistance: { value }`，不再写 `soilResistance.method`。
- **别名**：`soilThermal`；`soilResistance.method`（只写 value → constant）；`diffuseFraction = -1` → diffuseSplit erbs（不再写 −1），0–1 且无 diffuseSplit → fixed；正数 `heatRoughnessKb` 且无方法 → constant。
- **城市**：`surface.urban[].indoorHeatTransferCoefficient`，旧 `indoorConvection` 为别名。
- **长波回退**：forcing 元数据里的 `variables.longwaveDown.fallback` 是旧键。元数据编辑器不再写它；已有时显示为“保留旧设置 fallback = …”，可勾掉删除。方法改在 STREAM“能量平衡方法 → 晴空长波回退”里选（`temperature.energy.longwaveFallback`）。

## 3. 改动清单（文件:行号）

- [param-defaults.js](C:\work\streamstudio\src\renderer\src\param-defaults.js)
  - :101 新增 `METHOD_OPTIONS`（values 首个为推荐；ui 为界面可选值，其余为隐藏）。
  - :117 新增 `methodDefault`。
  - :86–90 新增 `heatRoughnessKbMax 25`、`heatRoughnessKbConstant 2.3026`。
  - 删除 `rssMethod / thermalMethod(s)`。
  - :39 在 diffuseFraction 0.2 处注明它只是 fixed 时的比例。
- [method-options.js](C:\work\streamstudio\src\renderer\src\method-options.js)（新文件，界面与服务端共用，纯函数）
  - :16 界面文字。
  - :39 `methodOptionsHtml`。
  - :48 `methodFromOption`。
  - :95 `heatRoughnessSettings`。
  - :113 `sceneMethodSettings`（三维 control / light / background 别名）。
  - :153 `sceneMaterialMethods`（材质别名，删除 params.method）。
  - :178 `streamEnergyMethods`（STREAM energy 别名）。
  - :225 `streamUrbanMethods`。
- [project-schema.js](C:\work\streamstudio\src\renderer\src\project-schema.js)
  - :845–931 材质预设去掉 `method`，土壤用新键。
  - :984–995 新工程 background / light。
  - :1062–1076 新工程 control 的方法键。
  - :1206 `normalizeProject` 调用别名转换；:1372 background；:1388 light；:1482 control（删除旧键）；:1565 材质。
  - :1688 校验新键。
  - :1963 起 XML 导出。
- [project-unified.js](C:\work\streamstudio\src\renderer\src\project-unified.js)
  - :63 `skyDiffuseSplit`；:230、:372、:458 共享层天空改用新键。
  - :264 `mergeSceneEngine` 合并时，缺省底不再带方法键。否则统一工程里的旧键（如 soilTemperatureMethod = 2）会被缺省的新键 surface 盖掉。这是自检中发现并修好的问题。
- [main.js](C:\work\streamstudio\src\renderer\src\main.js)
  - :38 imports。
  - :192–219 `ensureMaterialPresets`：改用材质别名，不再同步 params.method。
  - :289–302 旧 XML 导入：材质新旧标签都读，缺 `<method>` 不再默认 2。
  - :514–534、:593 XML 导入的 background / light / control。
  - :2801 背景面板：土壤发射率模型下拉，去掉强度滑块。
  - 辐照条件面板：直散拆分、晴空长波回退、天空亮温角度分布，只在 EB 模式显示。
  - :3016–3036 耦合面板：稳定度只在隐藏值时出现；kB⁻¹ 方法与常数框；隐藏项（SCOPE、固定下边界）只在旧工程出现；城市 d、z0 方法（选 ruleOfThumb 时隐藏 λp、λf）。
  - :3037 温度方法面板：土壤热通量、表面热历史（只在 surface 时显示）、光合模型。
  - :3269–3320、:3388 事件绑定 `bindMethod`。
  - :4316–4330 土壤方法对话框用新键；墙体对话框的室内换热系数改为隐藏字段。
  - :5565 物化表单保存。
  - 去掉“方法”输入框两处。
  - :6691 运行日志的方法摘要。
  - :6826 VoxelEB 运行质量去掉“/50”。
- [workspace.js](C:\work\streamstudio\src\renderer\src\stream\workspace.js)
  - :38 imports。
  - :305 草稿 / 工程载入时做别名转换。
  - :1014–1085 EB 区新增折叠块“能量平衡方法”：土壤热通量、直散拆分 + 固定比例、晴空长波回退、土壤表面阻抗 + 常数 rss、土壤热物性、kB⁻¹ + 常数、城市 d、z0；隐藏项只在已有时出现。EB / RT 共用两行：土壤发射率模型、天空亮温角度分布。
  - :1389 输入常数值而方法键未写时，先写入界面显示的推荐方法，避免别名规则与下拉显示不一致。
  - :2757 折叠状态保持。
  - 光合模型 md12 没有放进 STREAM 界面，因为 st 没有实现（引擎回退 Collatz）。
- [forcing-panel.js](C:\work\streamstudio\src\renderer\src\stream\forcing-panel.js)
  - :444 只允许删除旧 fallback 键。
  - 元数据编辑器改为旧设置提示 + 说明。
- [i18n.js](C:\work\streamstudio\src\renderer\src\i18n.js)
  - :892 起新增约 55 条英文；:1189 方法摘要的动态翻译。
- [config.mjs](C:\work\streamstudio\server\stream\config.mjs)
  - :30 import。
  - :89 ENERGY_KEYS 增加新键。
  - :102、:109 土壤阻抗改新键。
  - :118–147 校验：方法键取值，kB⁻¹ 上限 20 → 25，deepSoilTemperature 200–350 K。
  - :221 `migrateMethodKeys`（readProjectFile / saveProjectFile 调用）。
  - :609、:626 `sanitizeScene` 先做别名转换（带 warning），再处理城市别名。
  - :975–1000 `emission` 加 skyAngularModel；`energyMethods` 汇总新方法键。
  - :1023、:1033、:1053 引擎配置的写出。
- [server.mjs](C:\work\streamstudio\server.mjs)
  - :157–163 `voxelEbNodeDiagnostics` 读取 `stability.bracketFallbackIterations`。
  - :5592–5606 汇总 `stabilityFallbackNodes`：FacetEB 节点记录的 `stabilityFrozenPhase` / `iterationLimit` / `stabilityUnconvergedColumns`，以及 VoxelEB 的 `bracketFallbackIterations`。结果写入运行清单 `diagnostics.stabilityFallbackNodes`，并输出日志行“稳定度收敛：…”。只用于提示，不改变运行状态。

## 4. 旧工程兼容方式

- **三维**：所有打开路径都会转成新键，包括 `normalizeProject`（服务端读工程、界面打开、保存序列化）、统一工程 `unifiedToSceneProject`、旧 XML `parseXml`、`ensureMaterialPresets`。保存后旧键不再出现；对转换结果再次规范化，结果不变（幂等）。
- **STREAM**：服务端读写工程（`migrateMethodKeys`）、工作台草稿（`normalizeScene`）、提交运行（`sanitizeScene`，带 warning）三处都转换。
- **内置示例的读入结果**：
  - 001-maize（FacetEB）：soilTemperatureMethod 2 → depth；stabilityCorrection false 保留；heterogeneityEnabled false → constant；没有 diffuseFractionMode → erbs。最后一项是决定文档认可的默认变化。
  - crop_gpp_npp（VoxelEB）：depth / collatz / constant / erbs，stability 缺省为 true。
  - 002、004 统一工程：同样转换，统一工程保存往返不变。
  - 005 / 006 / 007 STREAM：转换为 soilResistanceMethod = constant + value 200，diffuseFraction 0.2 → diffuseSplit fixed。生成的引擎配置与改前语义相同。改前引擎在“只写 value”时同样按常数处理，soilThermal 缺省同样是 moisture，所以引擎更新前后结果都不变。
- **需要主代理确认**：`tests/004-yanqing` 是 VoxelEB，`stabilityCorrection = false`。按决定 #1，ve 的 false 改为纯中性；如果这个示例原来依赖“取 XML L”，需要把示例改写为 `"prescribedL"`（GUI 已支持保留并显示这个值）。

## 5. 验证

- `npm run build:gui`：通过（✓ built），只有原有的 chunk > 500 kB 提示。仓库没有 `npm test`，也没有单元测试文件。
- 自检脚本（都在 `C:\work\streamsim\scratch\param-audit\`），全部通过：
  - `opt-gui-check.mjs`：新工程默认、旧工程别名、隐藏值保留、无效值回退、幂等、XML 导出、STREAM 别名、下拉生成。
  - `opt-gui-server-check.mjs`：005 / 006 / 007 读入并生成引擎配置，配置里没有旧键，没有 warning；旧写法迁移，城市别名。
  - `opt-gui-examples-check.mjs`：三维内置示例（含统一工程）的转换与保存往返。
  - `opt-gui-ui-check.cjs`：在 4211 端口临时启动 `node server.mjs`，用 Electron 隐藏窗口检查。各面板都出现了新下拉，选项文字、顺序和缺省正确；kB⁻¹ 选常数后出现数值框；STREAM 工作台的“能量平衡方法”块和两行共用下拉都正常；页面没有 JS 错误。临时服务已关闭（端口没有残留监听）。
- 没有检查的部分：在界面里打开带隐藏值的旧工程时的实际渲染（由 `methodOptionsHtml` 的单测覆盖），以及引擎实跑（引擎由其他代理负责）。

## 6. 需要引擎端配合（键名与位置）

1. **fileio_json.cpp / facetrtcore.cpp（projectToXml 与 XML 读取）**
   - 读取 §2 表中的新键。
   - **材质的土壤热方法要以 `control.soilHeatMethod` 为准**：GUI 不再写 `params.method`，也不再写 `control.soilTemperatureMethod`。fileio_json.cpp:805 与 facetrtcore.cpp:4025 现在缺键回退到 1（surface），恰好等于新推荐值，但仍要改为读新键。
   - VoxelEB 材质读取 `params.soilResistanceMethod` / `params.soilThermalMethod`（fileio_json.cpp:814–815 现在只读旧键）。
   - 我看到 `shared/io/method_options.h` 的位置与本报告一致。
2. **STREAM config.cpp**
   - 读取 `temperature.energy.soilThermalMethod`、`soilResistanceMethod`、`diffuseSplit`、`heatRoughnessMethod`（constant 无 `heatRoughnessKb` 时用地类常数表）、`longwaveFallback`、`skyAngularModel`、`stabilityCorrection`、`urbanRoughnessMethod`、`canopyResistanceNetwork`、`soilBottomBoundary` + `deepSoilTemperature`、`photosynthesisModel`。
   - urban_scene.cpp:63 要接受 `indoorHeatTransferCoefficient`（服务端只写新键）。
3. **forcing_metadata.cpp**
   - GUI 新写的元数据不再带 `variables.longwaveDown.fallback`。没有长波源变量时，应按 `temperature.energy.longwaveFallback`（缺省 prata）放行并给出警告。现在的规则是“缺 longwaveDown 且没有 fallback = brutsaert 就报错”（:481、:530、:882）。forcing 校验接口（元数据编辑器的“校验”）也应把这种情况降为警告。
   - 旧值 `brutsaert` 按字面实现 Brutsaert。
4. **过渡期**：引擎更新前，GUI 写出的新键会被旧引擎忽略。影响有两点：三维新工程的 diffuseSplit（旧引擎缺字段按 fixed）和 soilEmissivityModel（旧引擎缺字段按关）；STREAM 显式选择的新方法也会被忽略。引擎更新后自动生效。

## 7. 不在我范围、建议处理

- `docs/forcing-metadata.schema.json:127`：fallback 的枚举和说明（交给文档代理）。
- 下列文件仍写旧键（读入时 GUI 和引擎都按别名接受，不影响运行），建议顺手改成新键：
  - `tools/generate-crop-example.mjs:85,124-125`、`tools/generate-forest-example.mjs:116`；
  - `tests/007-beijing-multisensor/run_all.mjs:118`（直接写引擎配置的 `soilThermal`）。
- server.mjs 位于仓库根目录，我按“server 部分”一并修改（只改了 §3 列出的两处）。
