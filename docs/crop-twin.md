# 作物地块数字孪生：twin.crop

一个请求对应一块平地、一个生长季和一个实况截止日。沿用作物点模式的生长、气象和根区水量模型。三维重建先支持夏玉米和春玉米。该任务不启动后台监听，收到新数据后再次提交即可。不改 `growth.crop` 的普通输入和断点格式。

## 运行两期示例

在源码根目录执行（PowerShell；Python 3.11+ 和 NumPy）。示例只使用已有编号工程。首期从播种起算到 7 月 15 日，第二期截至 7 月 20 日。**气象为栾城 NASA POWER 历史回放；六株调查、根区读数及预报是合成输入，不是田间验证。**

```powershell
$env:PYTHONPATH = 'python\stream-core;python\stream-growth'
python -m streamcore.run tests/008-growth/request-twin-maize.json
python -m streamcore.run tests/008-growth/request-twin-maize-update.json
```

打开 `tests/008-growth/output/twin-maize/summary.json`。第二期 `result.resumedFrom` 应为 `2022-07-15`，`computedDays` 为 5，`historyDays` 为 36，`forecastDays` 为 5。首期预测的 16–20 日不进入第二期历史。结果路径相对 `outputDir`：

- `observed/<截止日>/history.json`：原子替换的实况存档，包含未舍入物理状态、输入指纹和历史逐日表。预测没有续算存档。收获后不再出新断点。
- `issues/<截止日>/observed.csv`、`forecast.csv`：完整实况驱动的模拟序列与独立预测。`observed` 不代表所有物理量都是直接测量值。无预测时不登记预测表。
- `issues/<截止日>/timeline.json`：当次实况、预测、收支摘要、降级标志和场景路径。以本次清单为准。不同日期的发布分开存放；同一截止日重跑会重写同名产品，需要并排比较时用不同的 `outputDir`。
- `issues/<截止日>/{observed,forecast}/scenes/<日期>/project.json`：在三维工作台打开。`sceneModel` 缺省改为 `voxelrt`；选择 `voxeleb` 时还需要逐节点气象，原面元路径可显式设 `facetrt`。任务只生成场景，不自动启动原生渲染。保留同目录的 `models`、`positions` 及气象目录。分层水热须通过下述 CPU 入口启用。

## 换用地块数据

复制两个请求，使用同一 `outputDir` 和原始 `startDate`。相对输入路径以请求目录或 `baseDir` 为基准。每个地块、季节单独使用输出目录。`inputNote` 随时间轴和三维工程保存，替换演示数据时请同步更新来源。

1. `weather` 是与 [growth.crop](python-tasks.md) 相同的逐日气象 CSV，必须保留播种日起的历史。每次更新 `asOf`（含当天）。补缺和单位判断前先截断未来记录，实况不足时停在最新气象日。缺测补齐、缺少降水等会标注。默认查找同输出目录下早于本期的最近实况，也可用 `checkpointIn` 指定先前实况存档。输入指纹覆盖作物参数、位置、土壤、历史驱动及有效根区观测。迟到观测或历史驱动订正触发重算，不拼接不兼容的状态。自动查找时若最新文件损坏，会尝试较早存档，再不行则从头重算；显式指定文件时不搜索其他文件。`growth.crop` 的点断点不能替代孪生存档。
2. `observations` 是可选 UTF-8 CSV：`date,root_moisture,qa`。每天开始时使用当前根深范围内的体积平均含水量（m³/m³）；`qa` 列可省略，提供时仅接受 `0`。按日取最后一条通过基本质控的数值，再按土壤饱和量筛选。不读截止日之后的观测。缺测日用模型推进。直接替换水量而非统计同化，改变量单列在 `observation_delta_mm`。不要把单深度探头或表层遥感湿度直接当成根区均值。
3. `forecastDays` 为 0–90。`forecastWeather` 与气象表同格式，单独读取预测期，内部短缺测按气象读取规则补齐。未覆盖日期使用最近日温湿风辐射、降雨设零，逐日标为 `persistence-dry`；这只是无雨情景，不是天气预报。预测阶段可以使用预先给定的未来灌溉事件。缺少预报不会回读未来实况。
4. 三维可选。`sceneTemplate` 指向 [001 玉米双叶模板](../tests/001-maize/stage-01/project.json)，保留其相对资源目录。`surveyDate` 必须在已计算实况内。`sceneDates` 指定要生成的历史或预测日期，缺省为实况末日及预测末日。调查日之前的历史快照是按调查日结构回推，不是当日独立测量。
5. `survey` 为 UTF-8 CSV，表头 `x_m,y_m,height_m,id,crown_width_m,rotation_deg,plot_x_m,plot_y_m`，前三列必填。本地平面坐标按北、东，株高从地面量起，均为米；冠幅为直径，转角从北向东。推荐提供整块地的北向、东向边长（原点 0,0，首行给一次即可），没有时按模板种植密度估算地块面积。也可将 `height_m` 换成 `h_agl_m` 读离地高度点云，按 5 cm 网格取最高点、18 cm 邻域抑制低峰。输入必须已经地面归一化；不负责 LAS 解码、坐标系转换或密植条件下的精细分割。首次未给 `survey` 时明确使用模板示例位置。已有调查对象后缺测不再用模板补株。调查文件打不开时跳过场景、保留物理状态。

## 对象与时间事件

运行 `python -m streamcore.run tests/008-growth/request-twin-maize-events.json`。在[事件样例](../tests/008-growth/inputs/twin-demo-events.json)中，第一笔 12 mm 灌溉的 UTC 日期为 7 月 17 日，换到地块当地是 18 日。19 日停用 `demo-03`，20 日实况场景有 5 株。22 日计划灌溉 8 mm，23 日计划恢复到 6 株。若把 `asOf` 推到 25 日而未确认这两条计划，则实况里没有这笔灌溉，仍是 5 株。

- `fieldId` 是地块的稳定命名空间，建议显式给定，特别是共用气象站的相邻地块。不填时按作物、播种日及经纬度生成。每块地使用独立的输出目录。对象编号优先用调查编号；匿名个体以未平移坐标登记，后续按平面距离 10 cm 内一对一关联，有争议时标注。没有足够的调查编号和位置精度时不能保证个体识别正确。
- `timeline.json` 的 `scenes[].objectIndex` 指向各快照的 `objects.json`，在 `state.objects` 中按 `id` 查找 `sourceId`、原始坐标、株高、叶面积、原型、位置文件及从 1 开始的行号。`active` 为正常实例，`inactive` 为明确停用，`missing` 为缺测，`bare` 表示当前无绿叶。最近实况索引保存在 `observed/<截止日>/objects.json`，预测不能覆盖。场景内不重复摊分被移除植株的叶面积：`modelLai` 为生长模型原值，`lai` 为实际渲染叶面积除以地块面积。
- `eventsFile` 是完整季节的 JSON 数组，每次提交都要带历史事件，不是只包含新增记录。每条有 `id`、`time`、`event`、`status`。同一 ID 最后一条有效版本优先；取消只需 `id` 和 `status: cancelled`。日期或无时区时间按本地日解释；带偏移或 Z 的时间需用 `utcOffsetHours` 指定固定气象时区，日内先后按当地时间及行号。日模型不模拟分钟级响应。
- `actual`（默认）仅可作用于截止日及以前；`planned` 只作用于未来预测日，不会因到期自动转为已执行。将同一 ID 的状态改为 `actual` 即确认。无效行跳过并标注；`events` 是排入计算窗口的事件，`skippedEvents` 记录未排入原因。排入不等于实际用水，应查逐日 `irrigation_mm`。
- `irrigation`：`target` 为 `field` 或本地块编号，同一天各事件 `amountMm` 相加，覆盖同日旧 `irrigationEvents`，不替代自动灌溉。原 `irrigationEvents` 保持固定农事日程语义。`remove`/`restore`：`target` 为稳定 ID 或调查编号，影响三维对象可见性、几何和叶面积，事件日自动生成场景快照；不等于生物量移除，也不更改地块平均生长模型。

## 原生 VoxelEB CPU 分段推进

另一条入口用于固定几何下的能量平衡，独立于上述作物日模型。使用已构建的新引擎，在仓库根目录执行，输出目录必须尚不存在：

```powershell
$p = 'tests/001-maize/crop_gpp_npp/project.json'
node tools/voxel-eb-advance.mjs $p D:/cases/streamstudio/voxel-a --end 14
node tools/voxel-eb-advance.mjs $p D:/cases/streamstudio/voxel-b --end 17 --from D:/cases/streamstudio/voxel-a/state.bin
```

输入为 `mode=eVoxelEB` 且含 `configuration.meteo` 的工程。保持原 `start` 与完整气象前缀。`end` 不包含该节点且不能超过工程配置：示例先算 1–13，再只算 14–16。`segment.json` 的 `first`、`alreadyComplete`、`nextState` 分别记录本段起点、是否无须再算、供下次使用的断点路径。每段输出和统计表独立，不会自动合并。保持原生退出码，包括能量收敛警告。

直接调原生 CPU 时，可分别指定环境变量 `STREAM_ENGINE_VOXELEB_CHECKPOINT_IN` 和 `STREAM_ENGINE_VOXELEB_CHECKPOINT_OUT` 为断点绝对路径（建议不同，父目录必须存在）。未设置时保持原行为。每个已提交节点原子替换输出断点；读入检查版本、布局、物理输入、已有气象及文件完整性。兼容则从下一节点推进；仅改未来气象不失效。读取失败打印 `VOXELEB_CHECKPOINT fallback`，从原起点重算；写失败提示 `save-failed`，继续输出模拟产品。已算完的重复请求沿用输入断点。

仅支持原生 CPU 已支持的无流场平坦裸土和土壤上方植被冠层；不恢复流体、GPU、FacetEB 或 PixelEB 状态。断点含受光/阴影温度、叶阻抗、土柱和热惯性历史，不是逐个对象的通用归档。几何变化或热方法改变应重算，不做跨网格状态搬移。动态 FacetRT 快照和 VoxelEB 暂未自动耦合。

## 体元三层水分：VoxelEB 逐体元水柱，VoxelRT 回放

**原生 CPU 与 GPU（Vulkan）VoxelEB 都支持（2026-12-15 起逐体元水柱）。** 推荐在工程里加配置键 `configuration.scene.soilWater`（对象，内容与 [水量示例](../tests/001-maize/crop_gpp_npp/water.json) 相同；无界面，打开/保存工程时原样保留）；`"enabled": false` 关闭。下面的脚本仍用兼容入口：在源码根目录执行，输出目录不可已存在。第一段算节点 1–15，第二段恢复并算 16–20，最后按第 20 节点求解时的全场平均表层水分重新成像。无需改写原工程。

```powershell
$p = 'tests/001-maize/crop_gpp_npp/project.json'
$w = 'tests/001-maize/crop_gpp_npp/water.json'
node tools/voxel-eb-advance.mjs $p D:/cases/streamstudio/water-a --water $w --end 16
node tools/voxel-eb-advance.mjs $p D:/cases/streamstudio/water-b --water $w --end 21 --from D:/cases/streamstudio/water-a/state.bin
node tools/voxel-eb-advance.mjs $p D:/cases/streamstudio/water-rt --rt --water D:/cases/streamstudio/water-b/diagnostics/water_node=20.json
```

也可先运行 `python -m streamcore.run tests/008-growth/request-twin-voxel.json`，然后用生成的 `tests/008-growth/output/twin-voxel/issues/2022-08-02/observed/scenes/2022-08-02/project.json` 替换上面的 `$p`。该演示使用 008 的合成调查和 001 的独立 DOY 214 气象，不作同址实测解释。`voxelSizeM` 控制体元边长，缺省沿用模板。`voxelMeteo` 接收首行为行数、其后至少两行等时间间隔的原生逐节点气象，可用 `{date}` 代表 YYYY-MM-DD。日序不符或缺表时，生成 VoxelRT 并标注降级；不会用逐日均值伪造半小时气象。文件只含日序时需要自行确认年份、站点和时区。模拟预测场景时须使用相应预报强迫。

### 输入与状态

- 配置（工程键或 JSON 文件）给三个 `initialTheta` 值（体积比 m³/m³，非百分数）；工程键可省略 `kind`（缺省 `voxel-water`）与 `schemaVersion`（缺省 1），JSON 文件仍须写明。未给 `initialTheta` 时各柱取其土壤材质 `smc`。GPU 开启 `terrainEnvironment.soilEnabled` 时，表层初值取该体元的地形经验场，深层按“配置剖面 × 经验场 / 配置表层”缩放（保留配置的垂向形状）。`thicknessM` 是三层厚度，不是累计深度，缺省 0.10、0.90、2.00 m。默认 `wiltingPoint` 0.10、`fieldCapacity` 0.32、`saturation` 0.43、`rootDepthM` 1 m。启用时该饱和值同时用于土壤热参数和阻抗（GPU 把土壤材质的饱和含水量设为同一值），示例显式用原工程的 0.45。`infiltrationMmDay`、`drainageMmDay` 默认各 100 mm/d。`stressWiltingWetness`、`stressCriticalWetness` 是相对饱和度阈值 0.2、0.6；`compensate` 缺省 true。设 `rootDepthM: 0` 关闭吸水。
- `inputs` 每行用原气象数组下标 `node`（从 0 计数）给出该节点累计 `rainMm` 和 `irrigationMm`，二者均为冠层上方的液态水量 mm，不是 mm/h，全场均匀（2026-12-15 起降雨先经冠层截留，见下方方法选项；`interception: "none"` 时与原来一样视为到达土面）。不自动叠加作物日模型或事件表的水量。无记录按零，重复节点取最后一条有效记录，坏行跳过并提示。降雨和灌溉均经过入渗限制（缺省 Green–Ampt，见“积水、入渗与湿叶”），超量部分先成地表积水；`lateralFlow: "routing"`（缺省）时超过微地形蓄水的积水沿坡向下游柱汇流、在洼地蓄积，`"none"` 时留在本柱。逐日作物模型与原生水量柱相互独立，不要从两套模型重复扣水。
- 兼容入口：环境变量 `STREAM_ENGINE_VOXEL_WATER` 指定 JSON 路径；与工程键同时给出时以工程为准并提示。参数损坏或配置越界时提示并退回固定水分。流场可与水柱同时使用（每柱只用本体元的潜热）。原生 CPU 的分层模式断点为 V6（2026-12-15 第四批，记录布局同 V5，积水深在 `overlandFlow: "kinematic"` 时即节点末仍在坡面上流动的地表水）：在温度、叶阻抗、热历史之外保存柱数和每柱三个 θ、冠层截留量、待入流地表水、地表积水深与 Green–Ampt 事件累计入渗；旧 V2（全场单水柱）、V3（无截留与汇流状态）、V4（无积水与入渗状态）、V5（无漫流、原下渗口径）断点不兼容，提示后从头重算。方法选项不同的断点也不通用。续算要再次给出完整配置。历史降雨、灌溉或初值改变会拒绝旧断点并重算，未来输入可变。GPU 没有断点。

### 一个节点如何推进

1. 每个地面土壤体元柱（同一 (x,z)）各有一个三层水柱，逐节点独立推进；叶片体元归入正下方的柱（找不到时归最近的柱）。每柱先做冠层截留（`bucket`），再处理入渗、地表径流、重力下渗和深渗；`routing` 时按地表高程从高到低逐柱处理，上游柱的超渗径流作为本节点下游柱的来水与穿透雨一起入渗（2026-12-15 第四批起缺省 `overlandFlow: "kinematic"`：地表水在节点内按 Manning 漫流与入渗逐子步交替，见下方“地表漫流与层间下渗”）。用分层水分和根系接触厚度给出根区平均含水量，三角形根密度分布加权胁迫。胁迫按柱作用于该柱上方叶片的生化参数（CPU 为材质副本，GPU 为 `voxelAirs.rootStress`），不逐节点累乘。
2. 每个土壤体元用本柱表层含水量计算 Sellers 土壤阻抗与 Johansen 热性质（常数方法保持常数）。BSM 传感器光谱、短波吸收和长波发射率按 `soilSpectrum`：`per-column`（缺省）时每列用其求解时刻表层含水量（按 0.01 m³/m³ 量化）的 BSM 光谱变体，`field-mean` 时按全场平均表层含水量更新一次（诊断 `bsmSpectrum` / `soilSpectrumEffective` 注明实际生效的方法）。三层水分不是三套独立热柱：当前用表层含水量得到等效热物性，原热传导算法保持不变。
3. 可供水量在能量迭代内限制正潜热，凝结不截断：土壤体元受本柱蒸发上限约束，叶片受本柱蒸腾可供量（按该柱叶面积均分）约束；CPU 与 GPU 同一规则（GPU 在 `evapo.comp` 截断 LE、`budget.comp` 令潜热斜率为 0）。表层可同时供根系和蒸发时，对超过可吸水下限的部分预留一半给根系，这是保守的供水上限近似。叶片按双面、叶面积密度和受光比例加权，裸土按单面，使用表面温度对应的汽化潜热将 LE 转为 mm。节点末每柱只扣一次：叶片潜热先从截留库扣（湿叶蒸发），余下为蒸腾、从根区分层吸水；叶面凝露先进截留库，满后与土面凝露一起回补表层，超饱和部分计入径流（`routing` 时下一节点进入下游柱）。随后 `routing` 做一次浅层壤中流再分配。缺额、无效通量或收支异常有标注。
4. `diagnostics/water_node=N.json` 保留原字段，改为全场（等面积柱）平均：`thetaAtSolve` 是求解时水量，`thetaEnd` 是下一步初值；`surfaceMoisture`、`rootMoisture`、`stress` 对应求解时刻。新增 `columnCount`、`surfaceMoistureStats` / `surfaceMoistureEndStats` / `rootMoistureEndStats` / `stressStats`（mean、min、max、stdev）、`balanceResidualMm`、`maxAbsColumnResidualMm`、`degradedColumnCount` 等。2026-12-15 起 `rainMm` / `irrigationMm` 为冠层上方总量，`condensationMm` 为全部凝露（含叶面），`residualMm` 为单柱完整闭合（含截留、侧向流）的平均；新增 `lateralFlowMethod`、`interceptionMethod`、`soilSpectrumMethod`、`soilSpectrumEffective`、`interceptionMm`、`throughfallMm`、`interceptionEvaporationMm`、`canopyCondensationMm`、`canopyStorageBefore/AfterMm`、`pendingRunOnBefore/AfterMm`、`surfaceRunOnMm`、`subsurfaceLateralMm`、`lateralInflowMm`、`lateralOutflowMm`、`boundaryOutflowMm` 及逐柱统计。全场闭合 `balanceResidualMm` = (`storageBeforeMm` + `canopyStorageBeforeMm` + `pendingRunOnBeforeMm`) + `rainMm` + `irrigationMm` + `condensationMm` − `evaporationMm` − `transpirationMm` − `interceptionEvaporationMm` − `deepDrainageMm` − `boundaryOutflowMm` − (`storageAfterMm` + `canopyStorageAfterMm` + `pendingRunOnAfterMm`)，应接近 0（列间侧向流在全场相消；`lateralFlow: "none"` 时 `boundaryOutflowMm` = `runoffMm`）。`degraded`、`bsmUpdated` 和能量收敛日志分别检查。逐柱产品 `soil_water_T=DOY…_HH-MM.tif` 为俯视 GeoTIFF：求解时/节点末表层含水量、节点末根区含水量、胁迫、土面蒸发与蒸腾（mm），2026-12-15 起后加侧向流入（mm）、边界出流（mm）、节点末截留量（mm）与地表高程（m）四个波段。
5. 被动微波、雷达与毫米波（CPU、GPU 相同）使用最后节点求解时刻的逐体元表层含水量；毫米波摘要 `mmwave_summary.json` 的 `sceneDiagnostics.soilMoisture` 写明来源（逐体元水柱 / 材质）、体元数与范围。`--rt` 仅使用全场平均的求解时刻表层含水量，也可直接读取水量配置的初始表层。光照、视角及给定温度仍来自工程，不恢复 EB 的三维温度场，不能把热红外结果当成 EB 温度预测。几何变更须重算。

### 方法选项（2026-12-15）

三个键都在 `configuration.scene.soilWater` 里，CPU 与 GPU 同一键名、取值与缺省；取值名不认识或数值越界时写 warning 并用缺省，不关闭水量平衡。

| 键 | 取值（缺省加粗） | 含义 |
|---|---|---|
| `lateralFlow` | `none` / **`routing`** | 列间侧向汇流。列高程 = 该列最高土壤体元顶面（体元 y × 体元高，与地形经验场同一函数）。只流向严格更低的 8 邻柱，多方向流权重 tanβ·L（Quinn et al. 1991，正向 L = 0.5Δx、对角 0.354Δx）。①地表径流：同一节点内按高程从高到低处理，上游超渗径流作为下游柱本节点来水；体元化地形的台面沿等高柱流向最近的有出口柱；无出口（全场平坦、闭合洼地、场景边缘的平台）的径流在 `ponding: "none"` 时计为边界出流（原行为），缺省 `fill-spill` 时见下节“积水、入渗与湿叶”。②浅层壤中流：只有超过田间持水量的可动水可侧向移动，三层各自流向下游柱的同一层；Darcy / Dupuit–Forchheimer 运动波近似（TOPMODEL，Beven & Kirkby 1979；SWAT 运动蓄水模型，Sloan & Moore 1984）q = Ks·tanβ·(W/(θs−θfc))·L/Δx；显式子步，每子步流出 ≤ 可动水的一半，接收层不超过饱和。平地两项均为 0，与 `none` 逐位相同。原生 CPU 只支持平坦土壤，地形汇流实际只在 GPU 后端起作用。 |
| `lateralConductivityMmDay` | 缺省 = 土壤 Ks | 壤中流饱和侧向导水率（mm/d）。各向同性假设（SWAT 以同一层 Ksat 计垂向与侧向流）。2026-12-15 第四批起未给时取土壤 Ks（`saturatedConductivityMmDay`，再缺省 `infiltrationMmDay`），`percolation: "capped"` 时仍取 `drainageMmDay`（原行为）。 |
| `interception` | `none` / **`bucket`** | 冠层截留水桶：容量 = `interceptionPerLai` × 该列上方 LAI（与蒸腾同一 LAD 权重）。降雨先充满截留库，余为穿透雨；叶片潜热先由截留水供给（湿叶蒸发），余为蒸腾；叶面凝露先进截留库。叶片可蒸散上限 = 根区可供量 + 截留量。`wetCanopy: "none"` 时叶片能量平衡不区分干湿叶面，只分配水源；缺省 `deardorff` 见下节。 |
| `interceptionPerLai` | 0.2 mm | 单位叶面积截留容量：Noilhan & Planton (1989) ISBA 0.2·LAI mm（BATS，Dickinson 1984 为 0.1）。与作物日模型 `canopyCapacityMmPerLai` 示例值相同。 |
| `irrigationAboveCanopy` | **false** | 缺省按地面灌溉（滴灌/漫灌）不经截留；true 时与降雨一样先经截留（喷灌）。 |
| `soilSpectrum` | `field-mean` / **`per-column`** | BSM 土壤光谱随含水量：`per-column` 时在光谱表末尾预留 θ = 0, step, 2·step … θs 的 BSM 变体行（首次用到才解析），土壤体元指向本列表层含水量的量化变体（CPU：`VoxelebIO::voxelSpectralRows`；GPU：`VoxelAir.soilSpectrum`，同一变体表）；CPU 短波散射、成像、长波发射率、能量收支诊断与 GPU 着色器都按体元取行。背景不是 BSM（自定义面板/文件）时两种选项都保持固定光谱。原生 CPU 平坦土壤（无冠层）路径的成像与宽带吸收取代表柱的变体（无流场时各柱相同）。 |
| `soilSpectrumStep` | 0.01 m³/m³ | 逐列光谱的含水量量化步长（0.001–0.1）。 |

### 积水、入渗与湿叶（2026-12-15 第三批）

同样在 `configuration.scene.soilWater` 里，CPU 与 GPU 同一键名、取值与缺省；推荐的方法排第一作缺省，原方法保留为备选（四个都取原方法时与上一批结果逐位相同，回归算例 `crop-water-legacy` 验证）。

| 键 | 取值（缺省加粗） | 含义 |
|---|---|---|
| `ponding` | **`fill-spill`** / `none` | 地表积水与洼地蓄水。每柱新状态 `pondMm`（地表积水深）。本节点地表供水 = 穿透雨 + 灌溉 + 上游来水 + 已有积水，入渗后剩余的先留作微地形蓄水（≤ `depressionStorageMm`，不参与列间流动），超出部分（可动水）：有下游的柱按 Quinn 权重交给下游柱（同一节点内入渗）；场景边缘出口柱流出场景；无出口柱（闭合洼地、闭合台面）的水在节点内按水面高程蓄积：以洼地为湖，优先队列按邻柱水面高程从低到高淹没（Priority-Flood，Barnes, Lehman & Mulla 2014），湖面在湖内持平，遇到比湖面低的柱即溢出、余水顺下游流到其他洼地或出口，水面同高的两湖合并（Fill-Spill-Merge 的做法，Barnes, Callaghan & Wickert 2020）。湖内各柱积水 = 微地形蓄水 + (湖面 − 地面)；下一节点湖水先入渗，再重新汇集，所以等高平地的水面趋于持平。`lateralFlow: "none"` 时积水只留在本柱。`none` 为原行为（无出口柱的径流计为边界出流，露水超渗下一节点进入下游柱）。 |
| `boundary` | **`open`** / `closed` | fill-spill 的场景边界。`open`：位于柱范围边缘、没有更低邻柱的柱为出口，边界外视为与该柱同高，只有超过微地形蓄水的积水流出；`closed`：不出流，与边缘相连的平原、台面也成为洼地。 |
| `depressionStorageMm` | 2 mm | 微地形蓄水：积水不超过它时不参与列间流动。SWMM（Rossman 2015）不透水面 1.3–2.5 mm、透水面 2.5–5 mm，HEC-HMS 地表蓄水常用 1.3–5 mm。 |
| `pondSpectrumMm` | 1 mm | 积水深超过它时该列按饱和含水量取 BSM 光谱变体（`per-column` 光谱）；发射率、反照率随变体，不另做水体（积水浅，不建水面体元）。 |
| `infiltration` | **`green-ampt`** / `constant` | 入渗能力。Green–Ampt（Green & Ampt 1911；降雨情形 Mein & Larson 1973）：f = Ks·(1 + ψΔθ/F)，Δθ = θs − θ0（θ0 为节点开始时表层含水量），F 为本次事件累计入渗（每柱新状态，无任何供水的节点后清零）。节点内 150 s 显式子步：每子步可用水 = 积水 + 该子步来水（来水在节点内均匀到达），积水条件下用 Green–Ampt 精确积分式 F1 − F − ψΔθ·ln((F1+ψΔθ)/(F+ψΔθ)) = Ks·Δt 求子步末 F1，入渗 = min(可用水, F1 − F)；再与供水和储水能力（表层剩余孔隙 + 本节点下渗）取小。`constant` 为原行为：上限 `infiltrationMmDay` × 节点天数。 |
| `saturatedConductivityMmDay` | 缺省 = `infiltrationMmDay` | 土壤饱和导水率 Ks（mm/d）：Green–Ampt 入渗、`percolation: "campbell"` 的层间下渗与壤中流缺省共用这一个值；未给时沿用旧键 `infiltrationMmDay`（缺省 100 mm/d），保持旧配置含义。 |
| `wettingFrontSuctionMm` | 110 mm | 湿润锋吸力 ψ。Rawls, Brakensiek & Miller (1983) 质地表：砂壤土 110.1 mm、壤土 88.9 mm、粉壤土 166.8 mm。 |
| `wetCanopy` | **`deardorff`** / `none` | 叶片能量平衡区分湿叶 / 干叶（需 `interception: "bucket"`）。湿叶比例 fwet = (S/Smax)^(2/3)（Deardorff 1978；ISBA、Noah、CLM 同式），S 为求解时刻截留量、Smax 为截留容量。叶片潜热 = min(fwet·LE(rs = 0), 截留量上限) + min((1 − fwet)·LE(气孔阻抗), 根区供水上限)：湿叶部分只有边界层阻抗；潜热对叶温的斜率按两部分是否受限分别求和，叶温与显热随之闭合。节点末只有能量平衡给出的湿叶部分从截留库扣除（超出截留量的极少部分计入蒸腾），截留库耗尽后 fwet = 0。CPU：`cpu_canopy_balance.h` budget；GPU：`evapo.comp`（写 `voxelAirs.wetLatent`）与 `budget.comp`，同一公式；光合与气孔导度不变。`none` 为原行为（叶片潜热先由截留水供给，不改能量平衡）。 |

积水的蒸发：求解时刻积水 ≥ 0.01 mm 的列按自由水面蒸发（土壤表面阻抗 rss = 0；CPU `soilAtMoisture`、GPU `fluid_coupling.glsl` 的 `localSoilResistance` 读 `voxelAirs.wetFraction`，同一规则），蒸发上限 = 积水 + 表层可蒸发水，节点末土面蒸发先耗积水。更薄的积水（舍入残量、露水超渗薄膜）只计入蒸发上限。GPU 的 `VoxelAir` 由 48 字节扩为 64 字节（`wetFraction`、`wetLimit`、`wetLatent[2]`；未启用时 −1 / 0，结果逐位不变）。

诊断 `water_node=N.json` 新增：`pondingMethod`、`boundaryMethod`、`infiltrationMethod`、`wetCanopyMethod`（与 `wetCanopyEffective`）、`depressionStorageMm`、`saturatedConductivityMmDay`、`wettingFrontSuctionMm`、`pondBeforeMm` / `pondAtSolveMm` / `pondAfterMm`、`pondEvaporationMm`、`pondMmStats`、`pondedColumnCount`、`lakeCount`、`lakeColumnCount`、`lakeBoundaryOutflowMm`、`fillSpillDegraded`、`surfaceTransferInMm` / `surfaceTransferOutMm`、`cumulativeInfiltrationMm`、`wetLeafFractionMean`、`wetLeafLatentMm`、`wetLeafShareOfLeafLatent`。fill-spill 时全场闭合式两边各加积水储量与积水蒸发：Δ(土壤 + 截留 + 待入流 + 积水) = 降雨 + 灌溉 + 凝结 − 土面蒸发 − `pondEvaporationMm` − 蒸腾 − 湿叶蒸发 − 深层排水 − 边界出流。逐柱产品加第 11 波段“节点末积水深”（mm），第 5 波段土面蒸发含积水蒸发。原生 CPU 只支持平坦土壤（无地形洼地），地形积水与汇流只在 GPU 后端起作用。

### 地表漫流与层间下渗（2026-12-15 第四批）

同样在 `configuration.scene.soilWater` 里，CPU 与 GPU 同一键名、取值与缺省（水量平衡在主机端，两后端同一份实现）。`overlandFlow: "instant"` + `percolation: "capped"` 时与第三批缺省逐位相同（004 山地 14 节点：诊断 1806 项、栅格 15.8 万值全部相同）。

| 键 | 取值（缺省加粗） | 含义 |
|---|---|---|
| `overlandFlow` | **`kinematic`** / `instant` | 地表漫流（只在 `lateralFlow: "routing"` 且 `ponding: "fill-spill"` 时起作用）。原来超过微地形蓄水的积水在同一节点内瞬时交给下游、出口或洼地；`kinematic` 让它在节点内按 Manning 公式流动：显式子步，Δt ≤ Δx/c（c = 5/3·v，运动波波速）且 ≤ 150 s；单宽流量 q = (1/n)·d^(5/3)·S^(1/2)，d 为超过 `depressionStorageMm` 的水深，S 为水面（地面 + d）坡度、取最陡方向，出流宽度取柱宽，按 Quinn 权重 S·L 分给水面更低的邻柱；每子步流出不超过可动水，并按两柱水面高差的 1/16 限幅（平地、湖面上不振荡）。坡面上就是运动波；平地只由水面坡度驱动（零惯性形式），不另设坡度下限。每个子步先漫流、再让本子步的降雨/灌溉到达并按 Green–Ampt 子步公式入渗（与 `infiltration` 同一函数），上游来水在下游柱同一子步就开始入渗（run-on）。`open` 边界的边缘出口柱（与 instant 同一判据）向场景外按同一公式出流（外侧同高、无积水，S = d/距离），`closed` 不出流；洼地的水按水面坡度流入、升到溢出口后再按 Manning 流出。节点末仍在坡面上的水留在 `pondMm`（下一节点继续流动、入渗、蒸发）。子步超过 20000 时该节点降级为 `instant` 并标注。节点末各柱入渗总量交给水柱（只与储水能力取小）做层间下渗。 |
| `manningN` | 0.1 | Manning 糙率（s m⁻¹ᐟ³），全场一个值。Engman (1986) 坡面漫流：休耕地 0.05、传统耕作 0.06–0.22、天然草场 0.13、短草 0.15；取农田/稀疏草地 0.1。 |
| `percolation` | **`campbell`** / `capped` | 层间重力下渗。`campbell`：各层向下排水 = 非饱和导水率 K(θ) = Ks·(θ/θs)^(2b+3)（Campbell 1974；Noah、CLM 的重力排水同形式），单位梯度，节点内按 dθ/dt = −K(θ)/d 的解析解积分；只排田间持水量以上的水（与水桶原约定相同）。Ks 就是 Green–Ampt 的 `saturatedConductivityMmDay`（同一物理量同一参数）。`capped`：原行为，每个界面每节点 ≤ `drainageMmDay` × 天数（旧键只用于此方法；`campbell` 时给了不同的 `drainageMmDay` 会提示）。不引入 Richards 方程。 |
| `campbellB` | 5.39 | Clapp & Hornberger (1978) b：砂土 4.05、砂壤土 4.90、壤土 5.39、粉壤土 5.30、黏壤土 8.52；缺省壤土。 |

诊断 `water_node=N.json` 新增 `overlandFlowMethod`、`overlandFlowEffective`（`kinematic` / `instant` / `instant (degraded)`）、`manningN`、`percolationMethod`、`campbellB`、`percolationConductivityMmDay`、`overlandDegraded`；kinematic 节点另有 `overland`：`substeps`、`minStepSeconds`、`maxVelocityMs`、`maxCourant`、`boundaryOutflowMm` 与每 150 s 的 `boundaryOutflowSeriesMm`、`pondSeriesMm`、`infiltrationSeriesMm`（全场平均 mm）。kinematic 时列间地表水收支记在 `surfaceTransferInMm` / `surfaceTransferOutMm`，湖为“与洼地相连、有自由水面的柱组”。全场闭合式不变。

## 物理边界和检验

- 水分受限的点模式中，日初根区观测先于自动灌溉。冠层最大蓄水为日初绿叶 LAI × `canopyCapacityMmPerLai`（示例默认 0.2 mm，经验量，0 可关闭）。储水加降雨超过蓄水容量后形成穿透雨；湿冠层蒸发先占用冠层潜在蒸散，剩余需求受根区可用水约束。实际蒸腾影响生长和衰老，次日的叶面积、根深又影响截留、耗水和根区供水。灌溉直接入根区。水田和无水分限制模式不做这套收支。
- `water_balance_error_mm` 为日初冠层和两层土壤储水，加降雨、灌溉、观测改变量，减日末储水、湿冠层蒸发、土壤蒸发、蒸腾、深渗和径流。摘要用未舍入值统计；逐日 CSV 保留六位小数。闭合只验证数值收支，不代表田间精度。
- 结构使用测量日株高与模拟株高之比，逐株缩放；绿叶单面面积按地块 LAI × 地块面积分配，叶形来自模板中面。冠幅、株高及生化参数驱动实际几何与材料。`localOriginM` 用于恢复局部坐标；扩域防裁剪时 `geometricLai` 可能小于地块 `lai`。暂不建模独立茎、穗、枯叶。根区水分仅作表层光谱的近似。FacetRT 光照和温度沿用模板，不是目标日能量平衡，三维辐射尚不反馈生长。
- 008 验收：第二期与同配置从头计算的实况存档逐字节相等；切换无雨情景只改变预测。把 7 月 18 日根区输入从 0.260 改为 0.130，20 日模拟 LAI 从 3.134 降为 2.587。三期工程在原生 CPU FacetRT 下均输出六波段 GeoTIFF。异常检查包括历史损坏、历史改写、调查丢失、归一化点云和观测 QA。
