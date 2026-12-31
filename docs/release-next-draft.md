# 下一版本更新说明（草稿，测试中）

状态：开发版测试阶段，**未发布**。2.3.1（2026-12-10）之前的全部变更已写入 [Stream Studio 2.3.1 发布说明](release-2.3.1.md)。本文件记录 2.3.1 之后、尚未发布的变更；版本号保持 2.3.1，发布时再定新版本号并改写为正式发布说明。

## 变更内容

### 主引擎一致性收尾：水热、气孔、建筑和城市边界（2027-01-01）

- 土壤：启用水柱时，表层栅格初值按水柱 `saturation`（显式值优先，否则背景饱和含水量）限幅，不再先被较干的背景材质截断；过程图按冻结的 VoxelEB 配置补默认值。体元原生 CPU 的裸土与冠层 `depth` 初始化使用 `meteo.soilTemperatureProfile`，并在断点指纹包含有效剖面；无剖面时仍为原线性初始化。分层温差、固定深层温度与均匀场守恒由像元核测试独立核对。
- 叶片：气孔斜率显式为 0 时与无光、无 CO₂、完全胁迫一致，仅保留暗呼吸与 `g0`，避免像元 Ci 下限把导度抬高。
- 建筑：`wallMode=wall` 时非空 `layers` 优先，缺省或空数组使用均质墙；建筑默认室温 22 ℃、缺键厚度 0.5 m；编辑已保存均质墙不再隐式带入新建工程的分层构造。面元和体元均按同一外墙构造层求解。
- 城市：体元道路显热参考温度优先用实际贴面气温，否则用街谷空气；增强周期流场写入的背景温度不作为贴面气温。像元屋顶、墙和街道在受光面积变化时按面积守恒转移热历史。
- 水体：非正或非有限体积热容告警并回退 4,186,000 J·m⁻³·K⁻¹，混合层深度仍缺省 2 m、下限 0.01 m；无效值不中止整个工程。
- 冰雪：像元城市覆雪只限制街道阳、阴面温度，不限制屋顶、墙和叶片；达到 273.15 K 后的正余热按面积记入通量第 19 带并参与能量闭合，`temperature.energy.iceMelt=false` 保持旧行为。普通地面冰雪仍用原有限温与融化热汇。
- 验证：体元土温剖面 CPU 裸土/冠层、显式水柱饱和度、墙体与水面热容回退、普通/增强流场显热、城市覆雪开关及 MODIS 像元跨后端定向检查通过。普通 MODIS 旧基线经独立历史构建确认对应提交 `8e68559`，当前结果对应提交 `cb1602d`；基线未刷新，详见[主引擎一致性审查表](param-audit/thermal-consistency.md)。

### FacetEB / VoxelEB：城市默认街谷风、自然地表默认统一风，VoxelEB 新增增强流体风（2026-12-30）

- 新建工程写 `control.urbanAerodynamics = {"auto": true}`：有建筑时墙面用街谷风、屋顶用屋顶风，建筑高度与街宽由场景几何推算；没有建筑，或 `meteo.z` 不高于平均建筑高度时用统一风。界面“TEB 街谷显热”开关改为“地表风速”三选一。没有该字段的旧工程仍是统一风。
- **改变数值**：VoxelEB 已开启街谷的工程，墙面和屋顶由统一风廓线改为街谷风、屋顶风（与 FacetEB 相同）。同时开基本流体的，街谷气温闭合中的墙面风速改用流体的局地风速。
- 新增 `fluid.model = "enhanced"`（增强流体风）与 `fluid.steps`，新建工程选它，但流体开关仍默认关闭；没有该字段的旧工程按 `basic`。只支持 VoxelEB 的 GPU 后端。气象文件可选第 10 列为风的来向。
- 运行记录：`methodOptions.windMethod`（`uniform`、`canyon`、`fluid-basic`、`fluid-enhanced`）；FacetEB 另记 `urbanBuildingHeight_m`、`urbanStreetWidth_m`。
- 验证：森林、玉米（VoxelEB）和玉米（FacetEB）写 `auto` 后，除诊断汇总外的输出与改动前逐字节相同；山地基本流体算例同样如此。哈尔滨 5 m 场景推算出建筑高 19.7 m、街宽 44.5 m（由建筑矢量求得 20.1 m、44.6 m），`urban_block` 为 30.8–31.1 m、32.8–33.2 m（工程给定 31 m、31.5 m）。
- 哈尔滨 2019-01-11 对 AHI（24 个时次，室温 22 ℃）全天 RMSE：统一风 2.02 K，街谷风（自动）2.54 K，增强流体风 2.81 K；夜间为 1.87、1.60、1.49 K，白天为 2.24、3.60、4.16 K。街谷风和流体风只改善夜间，白天偏暖加大，全天误差没有减小。31 个时次耗时：街谷风 58 s，增强流体风（每节点 4000 步）852 s。
- 局限：StreamJAX 没有自动街谷和增强流体风，读到 `auto` 时警告并按统一风计算。

### 像元引擎：光合模型新增备选 CB6F，缺省仍为 Collatz（2026-12-27）

- `temperature.energy.photosynthesisModel = "cb6f"`（Johnson & Berry 2021）。只替换 C3 叶片的光限制速率；Rubisco 限制、呼吸、气孔和 C4 不变。Vqmax25 = `cb6fVqmaxRatio` × Vcmax25，缺省 3.5，界面不显示。不写该键的工程仍用 `collatz`。
- 界面：“能量平衡方法 → 光合模型”列 Collatz（推荐）与 CB6F。三维引擎与 StreamJAX 没有实现，写了按 `collatz` 计算并警告。
- 数值影响（2019 年 1、4、7、9 月各一天，全球陆地，对比 MODIS 晴空地表温度）：白天 RMSE 4.81 K，与 Collatz 相同；森林 3.40 → 3.53 K，其中常绿阔叶林 3.84 → 4.15 K；中午 C3 植被 GPP 减少 10–13%。没有改善短植被白天偏冷，因此只作备选。
- 验证（独立目录编译，正式版引擎未替换）：不写该键时，8 个像元算例的 CPU 影像与正式版逐位相同；GPU 与正式版 GPU 有编译级差别（`modis` 17352 个像元中 23 个超过 0.01 K，最大 0.30 K）。`cb6f` 在 `modis` 算例中 CPU 与 GPU 都收敛的像元最大差 0.57 K（`collatz` 为 0.36 K）；CPU 未收敛像元由 1 个增至 8 个，已在 `converged` 波段标出，其中 1 个与 GPU 差 7.9 K。FacetEB 写 `cb6f` 时警告，结果与 `collatz` 逐字节相同。同化路径未测试。
- 局限：没有细胞色素 b6f 活性的全球图，比值取原文示例；未与 GPP 或荧光观测对比。

### FacetEB：默认外墙改为外层→保温→钢筋混凝土，新增砖墙；土壤可给分层初温（2026-12-26）

- 新建工程的“建筑表面”由外到内改为 5 mm 抹面、0.08 m EPS、0.20 m 钢筋混凝土、0.02 m 内抹灰（U 0.43）；此前是 0.10 m 混凝土在保温层外侧（U 0.44）。新增“建筑外墙（外保温砖墙）”`building_wall_brick`（0.37 m 砖，U 0.38）。“建筑外墙（外保温薄抹灰）”名称保留，构造与新默认相同。室温仍为 22 ℃。已保存的工程自带 `layers`，不受影响；新建工程的外墙昼夜温差会变大。
- 可选 `meteo.soilTemperatureProfile = [{depth, temperature}]`（m，K），用于 FacetEB 和 VoxelEB 的 `depth` 首节点剖面，界面不显示。缺省时面元用均匀初温，体元从表温线性过渡至深层温度；写错时警告并回退，不中止。原生 CPU 裸土、冠层均使用此剖面，变更剖面后不复用不匹配的断点。
- 验证：哈尔滨街区 52 个节点，不给分层初温时新旧引擎的面元结果逐字节相同；5 种错误写法都退回均匀初温且结果相同；`faceteb`、`facetrt` 基线算例与 `--facet-checks` 16 项通过。
- 哈尔滨冬季对比卫星（模拟 − 观测，外墙 U 1.16、屋顶 U 1.0、屋顶反射率 0.15；Open-Meteo 默认源即 ECMWF IFS 的四层土温作初温，不是 ERA5-Land）：ECOSTRESS 四夜平均偏差 −5.77 → −4.80 K，MODIS 九夜 −3.85 → −3.12 K；Landsat 四个上午 −0.06 → +0.66 K，平均绝对误差 1.48 → 1.57 K。夜间仍偏冷，建筑稀少处与密集处相近（−4.87 / −4.67 K），供暖不是主因。
- 回归：完整运行有 8 项像元算例与基线不符（`modis`、`modis-urban`、`modis-cones`、`pixelrt`、`pixelrt-rows`、`pixelrt-urban`、`pixelrt-cones`、`pixelrt-hyper-toa`），与本条无关。新旧引擎之间只有沙漠（IGBP 16）像元不同（每例 1 或 27 个），来自下一条改动随本次编译进入引擎；其中 `pixelrt-hyper-toa` 用编译前的引擎也与基线不符，原因未查。基线未更新。

### 像元引擎：沙漠与冰雪各给一组参数（波谱、热参数、表面阻抗），BSM 只用于土壤（2026-12-26）

- 地类表 `ground.spectrum`：裸地/沙漠（IGBP 16）用 `spectra/sand_desert_dark.txt`（粗砂与砾石），冰雪（15）用 `spectra/snow_medium_grain.txt`（与原内置积雪曲线相同）；其他土壤地类仍由 BSM 计算。给定波谱与 BSM 输出共用同一接口，不随土壤水分变化。文件来自 `assets/spectral-library`，构建时部署到 `stream-defined/spectra`；相对路径先在引擎数据目录里找。文件不可用时写警告并回退（16 回退 BSM，15 回退内置积雪曲线）。
- 公式不变，只换参数：沙漠（16）给定导热率 0.65 W m⁻¹ K⁻¹、热惯量 1000 J m⁻² K⁻¹ s⁻¹ᐟ²、表面阻抗 10000 s/m（对比 ERA5 选出的等效值，不是实测）；冰雪（15）沿用原值 0.5、600、100。地类 `ground` 块自己写了这些值时以地类为准，运行配置的 `soilResistance*`、`soilThermalMethod`、`soilConductivity`、`soilVolumetricCapacity` 只作用于其他土壤。要让 16 回到普通土壤，在 `classTable` 写 `{"code": 16, "ground": {"surface": "soil"}}`。
- 光谱文件读取同时识别两列格式和波谱库的按行格式（原来按行文件会被静默读错）；反射率明显超出 0–1 时警告并回退。
- 用户 `classTable` 只改 `ground.reflectance` 或 `ground.surface`、没给 `spectrum` 时，去掉该地类的内置波谱，用户设置照常生效。
- 数值影响：只有 IGBP 16 像元有实质变化。全球陆地 337837 个像元、4 天（2019 年 1、4、7、9 月 15 日）检查：其他地类逐位不变；冰雪平均差 < 1e-4 K，个别时次最大 0.56 K（两版都收敛的时次最大 0.05 K）。4 天全球对 ERA5 的全天 RMSE 由 2.70–3.56 K 降到 2.06–3.01 K。独立检验（2019 年 4 月、9 月各 10 天，全球裸地，晴空，减 MYD11C1）：白天偏差 +7.3 / +5.6 K → +0.6 / −0.5 K，夜间 −3.4 / −3.9 K → −1.1 / −1.5 K；中亚与中国西北 9 月白天变差（+0.2 → −5.0 K）。
- 局限：沙、雪波谱均为合成示例，不是实测；StreamJAX 尚未同步。回归基线未更新。

### 三维场景反演：反演范围固定与热红外神经代理（2026-12-18 第二版）

- 反演范围固定：光学 → LAI、土壤含水量、Cab；热红外 → 地表温度、地表发射率、组分温度；光学 + 热红外 → LAI、土壤含水量、组分温度。新增只有热红外的路径（LAI/土壤取先验、不发布光学产品，输出 `pixel/<观测>_lst_emissivity.tif`）；能量平衡阶段不在范围内（只在显式配置时运行）。
- 热红外组分温度阶段缺省改为可微神经代理（阶段特征：可见权重加权的组分 Planck 辐亮度；`thermalMethod: fd` 为备选线性有限差分）。
- 参数恢复测试算例改为 `optical-tree`、`optical-crop`、`thermal-crop`、`optical-thermal-crop`：光学 LAI、Cab 误差中位 0.7–1.5%（最大 ≤ 6.6%），林分通过；地表温度误差中位 0.09 K（最大 0.49 K）、发射率 0.001（最大 0.005）通过；组分温度阳照组分 0.4–0.8 K，阴影组分（阴叶 2.1 K、阴土 4.7 K）恢复不了；作物 1 个遮挡土壤斑块 0.05。判据未放宽，详见 `docs/scene-retrieval.md` 第 5 节。

### 三维场景反演：只用可微神经代理（缺省）与参数恢复标准测试（2026-12-18）

- 缺省 `method: "surrogate"` 改为只用代理、不跑有限差分（光学与能量平衡阶段；EB 阶段也不再请求引擎切线）。`surrogate-fd`、`fd` 为备选。代理加割线校正（梯度贴合引擎）、信赖域塌缩时本地增训、四象限邻域特征、按引擎量化状态训练；雅可比核对上限 15%，超限仍出后验并标 QA `surrogate-jacobian-unverified`。
- 标准测试流程：`node tools/scene-retrieval-recovery.mjs`（算例 `tests/013-scene-retrieval/recovery/`），模拟数据 + 小误差（光学 max(0.002, 1%)、热红外 0.1 K），只比较预设真值与反演结果（判据 `RECOVERY_CRITERIA`，见 `docs/scene-retrieval.md` 第 5 节）；`tools/scene-retrieval.mjs osse` 退出码同样按参数恢复。观测新增 `sigmaFloor`。
- 首次结果：`tree-small` 通过（20 次引擎运行，LAI 误差中位 0.6%、最大 3.0%，土壤取整后与真值相同）；`crop-small` LAI 1.1% / 6.6% 通过、土壤 49 个斑块中 1 个误差 0.05（遮挡斑块，DFS 0.63）未通过；`crop-eb-small` ΔTa 误差 0.11 K、Vcmax 2.8% 通过，风速倍率 −52%（DFS 0.39，单时相热红外与 ΔTa/土壤强相关）未通过。判据未放宽。

### 三维场景反演改用可微神经代理（推荐、缺省）与 12-17 审阅修复（2026-12-17）

- **可微神经代理反演**（`server/scene-retrieval/surrogate.mjs`，纯 JS，不依赖 Python）：光学阶段 A 与能量平衡阶段 B-EB 缺省 `method: "surrogate"`。每景一个逐观测像元 MLP 集成，输入为可微的支撑区/邻域特征（覆盖度、可见土壤含水量、覆盖加权 ln Cab、高度加权覆盖等，加 EB 的全局状态），代理自动微分 × 特征解析导数给稀疏雅可比；背景 + 6 次分层设计运行训练，留出检验；代理 MAP + 引擎校正（信赖域）；最终用一次引擎扰动核对代理雅可比（≤ 30%），通过则给 Laplace 后验，否则改用着色有限差分 / 混合雅可比求后验。代理不可用时自动回退到原有限差分路径（`method: "fd"` 可直接指定）。`retrieval.json` 新增 `method`、`surrogate`（留出 R²、核对误差、引擎次数）。
- 验证（RTX PRO 6000，`tests/013-scene-retrieval`，同一 OSSE 与种子）：
  - 作物 3×3 地块光学：代理 13 次引擎运行（有限差分 60 次），LAI RMSE 0.177 / 0.173（先验 0.655），土壤 θ RMSE 0.018 / 0.019，χ²/m 4.07 → 0.91（两者相同）；代理留出 R² 0.994，雅可比核对 8.4%；LAI 2σ 覆盖 89% / 100%。
  - 作物 + Cab + VoxelEB：通过；能量平衡阶段代理 18 次运行（此前混合雅可比 24 次），土壤 θ RMSE 0.012（此前 0.016），ΔTa 0.88 K（真值 1.0），Vcmax ×1.24（×1.3），风速 ×1.04（真值 ×1.25，DFS 0.08，先验主导，与此前一样基本不可辨识）；核对 11.6%；在 10 步上限处停止（`max-iterations`）。
- 审阅修复（文档 `b18e8619`）：补成正方形的计算域不再拿补齐带（假裸土）与观测比对（`validArea` 限定原始范围，含 `window-mean`）；对象类别为非植被时 LAI 单元退回像元植被类别，先验 σ/τ 须 > 0；串扰超限后同一着色的后续雅可比不再标为完整；EB 收敛前先求新状态雅可比（正常收敛也有后验），某列失败只取 0 并标 `jacobian-failed`、不作废整个雅可比；Vcmax 材质不存在时不加该状态；气象文件非 7 列数字时报错；热红外雅可比失败标 QA、足迹写 `complete/incompleteColumns`；TIFF 按 SampleFormat 读整数栅格、稀疏块不再报错、noData 按 float32 精度比较；class/instance 无 CRS 时按 chm/清单解读；阶段 0 清空输出目录、区分超时与停止、`overpass` 不再丢失；分块记录缺失产品与丢弃对象；`/api/retrieval` 输出目录总加任务子目录、日志限 2000 行；退出时同步结束反演引擎进程；膨胀距离按各景太阳天顶角与 |VZA|；`sceneLai` 按原始场景面积；产品 TIFF 写线性单位。
- 回归工具：`.las` 比较时清零 LAS 头创建日期（字节 90–93），消除跨日误报；`lidar-airborne`、`mmwave-vehicle` 基线哈希按新规则更新。引擎 LAS 写出支持 `SOURCE_DATE_EPOCH` 固定头日期。
- 引擎 VoxelEB `control.voxelSensitivity` 修复：土壤组 θ(1±h) 先取到 BSM 变体格点，阻抗/热性质与光谱/发射率两条通路用同一 θ±，分母取实际 ln(θ₊/θ₋)（index.json 新增 `effectiveStep`、`lnThetaDelta`、`quantization`、`voxelsUnchanged`）；每侧求解与恢复前回到角度 0 的太阳/传感器几何（多视角）；快照纳入成像环境项，各组结果不再依赖组顺序；恢复失败时 index.json 仍写出（`stateRestored`）；CPU 失败分支补 `refreshSoilOptics`。数值：001 玉米 θ = 0.25 时土壤组 10.5 µm 亮温导数 GPU −3.795 → −3.695、CPU −4.214 → −4.109（原分母按 2h = 0.1，实际量化后 Δln θ = 0.080）；气温、Vcmax 组不变；组顺序互换与 61 视角下逐位相同。`surface_raster`：Beta 连分式不收敛计数告警，HEX 告警统一、只含 HEX 的列计入 `columnsHexOnly`。
- 验证：`node tools/regression/run.mjs` 54 项全部通过（基线算例逐位不变）；能量平衡代理 OSSE 在新引擎上复跑结果相同。

### 三维反演健壮性与典型作物模式（2026-12-16）

- 校验 GeoTIFF CRS/仿射和 CSM 辅助层；`box` 按重叠面积积分；按波长对照引擎的排序/去重；斜视仅允许显式近似全窗口对照，禁用斜视的逐像元硬配准。
- 分块与命令行区分失败、取消和回退；为各反演阶段提供正演预算，GPU 设备重试可取消；EB 土壤切线缺失按景/组回退，不以零导数冒充有效结果；过期或不完整雅可比不用于报告后验；LSCT 不接受失败的上坡步。Beta 分布不再误导出为均匀 LAD。
- 高覆盖作物可用 `thermalComponents: "canopy"` 估一个有效冠温并固定土温，旧四组分模式仍可用。2×2 合成小区的热红外调用由 12 次降至 6 次；这是参数缩减结果，不是大场景性能承诺。无原生引擎重构、未引入神经代理或端到端自动微分。

### VoxelEB 热启动切线敏感度 `control.voxelSensitivity`（三维场景反演 P3 / V4-EB）（2026-12-16）

- 配置（只 VoxelEB，界面不显示）：`control.voxelSensitivity = {iterations: 24, step: 0.05, groups: [{name, parameter, mask?, step?}]}`；`parameter` 为 `soilMoisture`（相对，mask 列的背景土壤体元含水量；含水量来源与现有栅格 / 水柱 / 材质一致，阻抗、热性质、热红外发射率随之变化，逐列 BSM 光谱变体可用时（三维栅格或 soilWater per-column）同时重取光谱行并重算短波）、`vcmax`（相对，mask 列的植被体元）、`airTemperature`（绝对 K，全场）、`windScale`（相对，全场）；`mask` 与三维栅格参数同格式（`{file, band}` 或路径，逐列 ≥ 0.5 为选中，最近邻），省略 = 全场。`tools/runtime-scene.mjs` 新增 `controlRasterRefs`，把 mask 文件与三维栅格一样绝对化 / 冻结。
- 做法同 FacetEB `control.facetSensitivity`（G2a）：只在最后一个节点（过境节点）；节点按原流程收敛并写出全部原产品之后，每组从收敛态热启动，两侧（θ(1±h) 或 T±h）各做固定 K 次耦合迭代（不按收敛判据退出）+ 一次收尾，各成像一次，写 `sensitivity/<组名>_T=…_VZA=…_VAA=…_v.tif`（(Y₊ − Y₋)/(2h)：相对参数为 dY/d ln θ，气温为 dY/dK；与原影像同尺寸、同波段顺序，热红外为亮温导数）与 `sensitivity/index.json`（组、参数、步长、迭代数、体元数、是否重算短波、耗时、警告）。某组失败只 warning 跳过。
- 局限：节点间热历史冻结（温度历史取上一节点，只扰动过境节点）；场景 1/L、Deardorff w*、场景显热（及街谷气温、船体水温）冻结在收敛值，气动阻抗按扰动后的气象重算一次；原生 CPU 只在冠层路径（场景有对象）实现，平坦土壤路径写跳过记录与 warning。
- 实现：GPU `Command::runShortwave`（runEB 短波段原样移出，逐位不变）/ `runEnergyFixed` / `commitHistory`；runEB 在提交温度历史前调用快照钩子，`Voxeleb::runSensitivity` 用快照（温度、温度历史与土壤记忆、VoxelAir、Rss、Raa、通量、净辐射、PAR、太阳可见度）逐组恢复，结束后恢复快照并重新提交历史（运行结束时的 GPU 状态与未配置时相同）；逐体元 Vcmax 倍数新增 binding 42（`voxel_leaf_bio.h` Collatz 与 MD12 两处，占位为单个 1，> 0 且 ≠ 1 才乘）；原生 CPU `solveCanopyEnergy` 加固定迭代模式、`observeCanopy` 加只取影像模式，工作副本 = 收敛态 + 求解前的土壤历史。共用部分 `voxeleb/voxel_sensitivity.h`。VoxelEB 若干状态缓冲加 TRANSFER_SRC/DST 用法位（不影响结果）。
- 验证（001 玉米 crop_gpp_npp，VoxelEB，背景土壤 Sellers 阻抗，`soilMoisture` 常数 0.25（逐列 BSM 变体），单节点 12:20（节点 24），波段 668 / 842 / 10500，64 × 64，h = 0.05，气温 0.5 K）：
  - 未配置逐位不变：`crop`（191 个产品文件）、`raster-soil(-gpu)`、`raster-lai(-gpu)`、`crop-water(-gpu)`、`urban`、`voxeleb-canopy-cpu8 / gpu8` 改动前后字节相同；配置时原产品（影像、过程与诊断文件，除散射诊断里的耗时字段）与不配置字节相同；敏感度影像重跑逐位相同。
  - 10.5 µm 亮温导数全图均值，敏感度 vs 外部重跑差分（两次完整运行，参数 ±h；逐像元相关）：

    | 组 | GPU K=24 | GPU K=48 | 外部差分（GPU） | GPU 相对差 / 相关 | CPU K=24 | CPU 相对差 / 相关 |
    |---|---|---|---|---|---|---|
    | soilMoisture（K / ln θ） | −3.795 | −3.796 | −3.694 | −2.7% / 0.999 | −4.214 | −14.1% / 0.998 |
    | airTemperature（K / K） | 0.318 | 0.319 | 0.355 | −10.7% / 0.981 | 0.309 | −13.2% / 0.984 |
    | vcmax（K / ln Vcmax） | −1.201 | −1.211 | −0.951 | −26.3% / 0.997 | −1.319 | −38.7% / 0.996 |
    | windScale（K / ln u） | −0.065 | −0.065 | −0.006 | 量级不同 / 0.65 | −0.146 | 量级不同 / 0.85 |

    外部差分重新收敛了 1/L、w* 与场景显热，敏感度冻结它们：土壤组最接近，气温 / Vcmax 偏 10–40%，风速的外部响应被稳定度反馈抵消到很小（−0.006 K），冻结后不抵消——风速组只适合作“冻结交换”的局部导数，反演中慎用。K = 24 与 48 的逐像元差均值 ≤ 1.3e-2 K（Vcmax 组最大 0.12 K）。左半列掩膜的土壤组：选中半边 −3.87 K、另一半 −0.004 K。
  - 耗时（RTX PRO 6000，3476 体元）：GPU 每组 0.3–0.7 s（土壤组含短波重算 0.7 s），完整单节点运行约 1.2 s（外部差分每组两次 2.3–2.5 s）；原生 CPU 每组约 0.5 s，完整运行约 0.85 s。

### LAI 垂直分配 `lai.profile`（VoxelRT / VoxelEB，三维场景反演 V1 补完）（2026-12-16）

- 三维栅格参数 `scene.lai` 新增子键 `profile`（`surface_raster.cpp applyVegetation`，两个体元引擎、GPU 与原生 CPU 共用）：`uniform`（缺省，原行为，逐位不变）；`scale`——保留体元已有的叶面积密度分布（几何导出的 `leafDensity > 0` 用它，`== 0` 用冠层 density），每列乘同一因子使列 LAI = 目标，原列 LAI 为 0 的列退回 uniform 并 warning 计数，`vegetationHeight` / `vegetationBase` 只在退回的列使用；`beta`——`profileA`、`profileB`（> 0，缺省 2、2）在 [base, top] 的相对高度上按 Beta(a, b) 分配，体元权重 = 该体元区间上 Beta CDF 之差（正则化不完全 Beta 函数），列 LAI 守恒。
- 作用对象与原来相同：Vegetation、冠层 structureType = canopy、非 HEX 的体元——OBJ 体元化的树叶（如 002 森林的叶网格，`leafDensitySource` 为 geometry 时是几何密度，否则冠层 density）本来就在内；HEX 体元（`heterogeneousVoxel`）的叶密度来自 `voxelHexs`，不改，非 uniform 时 warning 计数。
- 诊断：`surface_rasters.json` 的 `vegetation.profile`（及 beta 参数、`scaledColumns`、`scaleFallbackColumns`、`hexVoxelsSkipped`、`laiBefore`、`ladCentroidBefore/After`）；非 uniform 时 `surface_rasters.tif` 另加原有列 LAI 与 LAD 重心高度（前 / 后）三个波段；日志 `SURFACE_RASTER laiProfile`。
- 验证：uniform 时 `urban`、`raster-soil(-gpu)`、`raster-soil-rt(-gpu)`、`raster-lai(-gpu)`、2 m 草层（光学 / 热红外）与 002 森林（eVoxelRT，CPU / GPU）改动前后影像字节相同。002 森林 `lai` 常数 4、`scale`：16566 个有树列全部缩放（原列 LAI 0.5–6.5，均值 1.56），每列 applied LAI 与目标相对差 0，LAD 重心高度前后完全相同（均值 7.62 m），CPU / GPU 诊断一致；2 m 草层（LAI 3，冠层 0–2 m，0.5 m 体元）：uniform 重心 1.00 m，beta(5, 2) 1.43 m，beta(2, 5) 0.57 m（理论 2·a/(a+b) = 1.43 / 0.57 m），列 LAI 守恒（相对差 0）；beta 影像 CPU / GPU 均值差 ≤ 8e-6。

### 逐列组分温度（VoxelRT，三维场景反演 P2 / V2）（2026-12-16）

- 三维栅格参数新增嵌套键 `configuration.scene.componentTemperatures = {soilSunlit, soilShaded, leafSunlit, leafShaded}`（K，有效 150–400；组分名同 PixelEB `temperature.components`），每个子键取值结构与其它三维栅格参数相同。只 **VoxelRT**（GPU 与原生 CPU）使用，界面不显示；供热红外组分温度（LSCT）反演做正向。
- 语义：VoxelRT 原来按材质 thermals 的向阳 / 背阴温度、按向阳比例混合发射项；给了栅格时背景土壤体元（meshId 0 且 Soil）改用该列 `soilSunlit` / `soilShaded`，湍流植被体元（Vegetation、structureType = canopy、无 HEX）改用该列 `leafSunlit` / `leafShaded`，混合规则不变。缺失 / nodata / 越界的组分回落到材质值并写 `SURFACE_RASTER warning`；建筑、木质、刚体、参与介质等不变。
- 实现：逐体元温度覆盖 `VoxelrtIO::voxelTemperatures`（每体元向阳、背阴两个 float，≤ 0 / NaN = 材质值），GPU 新绑定 binding 19（`bindingLayout.h` `voxelTemperature()`，`voxelrad_image.comp` 湍流叶片与表面分支、`voxelrad_diffuse_single.comp` 单波段 / 光谱包的植被与表面分支共 6 处），原生 CPU `cpu_voxelrt.cpp` 的材质变体键加（向阳、背阴）温度（与逐体元光谱行共用 `materialOf`），`voxelrt.bin` 导出同一规则；未配置时只上传占位 (-1, -1)。`tools/runtime-scene.mjs` 的 `sceneRasterRefs` 处理 `componentTemperatures.<子键>.file`（另补 `cca` / `cant` 别名），引擎 `fileio_json.cpp` 同样把子键文件解析为绝对路径。VoxelEB 不支持（温度来自能量平衡），给了只 warning 并忽略。诊断：`surface_rasters.tif` 加各组分输入波段，json 加 `componentTemperatures`（含作用体元数），日志 `SURFACE_RASTER componentTemperature`。
- 验证（001 玉米 eVoxelRT，2 m 草层 LAI 3 只铺 z ≥ 10 m 半场、另一半为裸土，波段 560 / 668 / 842 / 10500，材质 土壤 305 / 295 K、叶片 300 / 296 K、天空 250 K）：
  - 逐位不变：`urban`、`raster-soil-rt(-gpu)`、`raster-lai(-gpu)`、`voxelrt-canopy-cpu8 / gpu8`、`voxelrt-buildings-cpu8 / gpu8`、上次的 2 m 草层与 Cab 渐变算例、本次半场草层（CPU、GPU）改动前后影像字节相同；四个组分常数等于材质 thermals、两个组分越界（500 / 100 K）时与不给字节相同；VoxelEB 给组分温度与不给字节相同。
  - `leafSunlit` 沿 x 295 → 315 K：植被半场 10.5 µm 亮温 8 段 296.61 / 297.83 / 299.04 / 300.26 / 301.55 / 302.81 / 304.06 / 305.37 K（单调），裸土半场与不给时差 ≤ 0.004 K；`soilSunlit` / `soilShaded` 320 / 300 K：裸土半场 +14.7 K，植被半场 +2.3 K（冠层间隙可见土壤）。GPU 与 CPU 段均值差 ≤ 0.001 K。
  - 四组分都设 300 K：天空 250 K 时植被半场 299.80 K、裸土半场 298.71 K（差值为天空反射）；天空也设 300 K 时裸土 300.000 K、植被 299.988 K（场景边缘段 299.96 K）。

### 逐列叶片 PROSPECT 参数（VoxelRT，三维场景反演 P1 / V1）（2026-12-16）

- 三维栅格参数（2026-12-15）新增 6 个键，只 **VoxelRT**（GPU 与原生 CPU）使用，界面不显示。键在 `configuration.scene`，名称、单位、有效范围同 PixelEB 的 `surface.*`：`cab`（μg cm⁻²，0–150）、`car`（别名 `cca`，μg cm⁻²，0–60）、`anth`（别名 `cant`，μg cm⁻²，0–30）、`cw`（cm，1e-5–0.1）、`cdm`（g cm⁻²，1e-5–0.1）、`leafN`（1–4）；取值结构与已有键相同（`{source, value, file, band, times, resample}`）。超出范围 / nodata / 读不了的列回落到网格光谱原值并写 `SURFACE_RASTER warning`。
- 作用对象：湍流植被体元（Vegetation、冠层 structureType = canopy、无 HEX，与 LAI 栅格同一判据）且其网格光谱为 Prospect 模型（非 Prospect 的体元 warning 后不变）。每个体元取所在列的参数，给出的参数按步长量化（Cab 0.5、Car 0.25、Anth 0.05、Cw 0.0005、Cdm 0.0002、N 0.01，夹到有效范围），没给的取该网格光谱自己的参数（Car / Anth 工程光谱不给，为 0）；量化后与网格光谱参数完全相同的体元直接用网格光谱。相同组合只算一次 PROSPECT-D（`Compo::resolveSpectrals`，与网格光谱同一实现；`FluspectParam` 新增 `Car` / `Anth`，缺省 0 时与原 5 参数逐位相同），变体行追加到 `spectrals`，`voxelSpectralRows`（GPU binding 18）与土壤 BSM 变体共用（土壤体元写土壤变体，植被体元写叶片变体）。组合超过 20000 时步长加倍（同 PixelEB）。
- 着色器：VoxelRT 湍流叶片原先直接取网格光谱（`meshLinks[].spectralId`），现 `voxelrad_image.comp`（湍流分支）与 `voxelrad_diffuse_single.comp`（单波段漫射、光谱包漫射、高阶碰撞三处植被分支）改经 `voxelSpectralId`；原生 CPU（`cpu_voxelrt.cpp`）植被体元的材质改经 `materialOf`。未配置时 `voxelSpectralId` / `materialOf` 退回网格光谱。
- VoxelEB 暂不支持：给了这些键只写 warning “VoxelEB 暂不支持逐列叶片参数…，已忽略”，结果与不给逐位相同。诊断：`surface_rasters.tif` 增加各叶片参数输入波段，`diagnostics/surface_rasters.json` 增加各键与 `leaf`（体元数、变体体元数、变体行数、量化步长）；日志 `SURFACE_RASTER leafSpectrum`。
- 验证（001 玉米 eVoxelRT，覆盖全场 2 m 草层 `green_leaf`（Cab 40），LAI 常数 3、冠层高 1 m，波段 560 / 668 / 842，64 × 64，40 × 40 列）：
  - 逐位不变：`urban`、`raster-soil-rt(-gpu)`、`raster-lai(-gpu)`（VoxelEB）、`--voxel-checks` 的 `voxelrt-canopy-cpu8 / gpu8` 与上述草层（CPU、GPU）在改动前后的引擎上全部影像字节相同；`cab` 常数 40（= 网格光谱）、`cab` 200 与 `leafN` 0.5（越界回落）与不给 `cab` 字节相同；VoxelEB 给 `cab` 栅格与不给字节相同。
  - `cab` 栅格沿 x 10 → 70（最近邻，40 个变体行，6400 个体元）：8 段（Cab 13.8 → 66.3）绿 0.1457 / 0.1061 / 0.0848 / 0.0709 / 0.0603 / 0.0532 / 0.0477 / 0.0437，红 0.0456 / 0.0324 / 0.0285 / 0.0268 / 0.0261 / 0.0258 / 0.0256 / 0.0259（末段为场景边缘效应，不给 `cab` 时末段同样高 0.0003；相对不给 `cab` 的差值单调下降 +0.0180 → −0.0009），近红外 0.3565 / 0.3560 / … / 0.3528 与不给 `cab` 逐段相同到 1e-5。GPU 与 CPU 段均值差 ≤ 2e-5（逐像元最大差 2.2e-4 / 9e-4 与不给 `cab` 时同量级，为原有的 CPU / GPU 采样差）。
  - 土壤含水量栅格与 `cab` 栅格同时给：土壤 BSM 变体 2 行与叶片变体 40 行共存，CPU / GPU 均正常；`car` / `cant` / `cw` / `cdm` / `leafN` 常数同时给出时生成 1 个变体行，影像随之变化（近红外 +0.059）。

### 三维场景驱动多尺度反演：光学、热红外组分温度、能量平衡与分块（VoxelRT / VoxelEB 主线）（2026-12-16）

- 新增 `server/scene-retrieval/`（命令行 `tools/scene-retrieval.mjs run|osse`，服务端 `/api/retrieval/start|osse|status|stop`，界面不显示），说明见 `docs/scene-retrieval.md`，示例 `tests/013-scene-retrieval/`。输入场景底座 CSM（`csm.json`：CHM、类别、对象编号栅格 + `objects.json`）与任意分辨率的多光谱/高光谱反射率、热红外亮温影像，以体元引擎为正向模型：
  - 阶段 A 光学（VoxelRT）：逐对象（单木/地块）与背景斑块的 LAI、Cab（`cab: true`），逐土壤斑块的表层含水量（经 BSM 逐列土壤光谱）；
  - 阶段 B-LSCT（缺省，VoxelRT 逐列组分温度）：逐对象/斑块阳、阴叶片温度，逐土壤斑块阳、阴土壤温度；
  - 阶段 B-EB（`thermalMode: "eb"`，VoxelEB）：土壤含水量、气温偏差、风速倍率、Vcmax 倍率；
  - 分块（`tile`）：核心区 + 缓冲带逐块反演、全图拼接。
- 方法：栅格驱动的湍流冠层（每个对象一个包围盒长方体，叶面积/叶片参数/组分温度由逐列栅格决定）；层次先验（类内均值积分掉，B = τ²I + σ²11ᵀ）；**着色有限差分雅可比**（影响区不相交的单元同一次运行同时扰动，运行次数与对象数无关）+ 随机全体扰动核对串扰；LM + Laplace 后验，逐单元 DFS 与 QA 位。热红外组分温度阶段利用辐亮度对 B(T) 严格线性：B 空间雅可比只求一次，迭代不再跑引擎，最后用引擎核对一次。能量平衡阶段缺省为混合雅可比（见下面的补充）。
- 产品：`retrieval.json`、`pixel/{lai,cab,soil_moisture,component_temperature,soil_moisture_eb}.tif`、观测网格等效 LAI、残差、`objects_retrieved.geojson`、逐体元 LAD 与阳/阴叶温（`voxel/*.bin`）、可重跑 VoxelRT 工程 `analysis-project/`。
- 补充（同日）：能量平衡阶段缺省 `eb.jacobian = hybrid`——土壤斑块用 VoxelEB 引擎内热启动切线（`control.voxelSensitivity`，每个土壤颜色一个掩膜组，随正向运行顺带算出），全局参数（气温偏差、风速、Vcmax）仍为外部有限差分（引擎切线冻结稳定度，对全局参数偏差大）；同类 OSSE 运行次数 66 → 24，土壤 θ RMSE 0.012。热红外阶段写出足迹 `footprint/<观测>.{bin,json}`（每个观测像元对 (单元, 组分) 的 dL/dB 压缩稀疏行 + L0、T0），用它重建分析场亮温与引擎差 RMS 0.0006 K。`profile: { type: 'beta', a, b }` 接到引擎 `scene.lai.profile`（林分 2 m OSSE：LAI RMSE 0.064，E[z²] 0.96）。
- 新增 `server/float-tiff.mjs`（float32 GeoTIFF 读写，含地理参考与 nodata），`tools/regression/tiff.mjs` 改为从它转出；`src/renderer/src/param-defaults.js` 新增 `PLANCK_C1/C2`、`planckRadiance`、`brightnessTemperature`（与引擎 `brightness.h` 同值；`server.mjs`、`tools/run-multiscale-rt.mjs` 里原有的同值字面量未动）；`tools/runtime-scene.mjs` 的三维栅格参数路径处理补上叶片参数键。
- 实测发现并在反演里规避的引擎行为（引擎未改）：① 无地理参考的逐列栅格（`surface_raster.h` 情形 B）相对体元平行投影影像是转置的（体元 x 指北、z 指东，影像北上）；② 长方形计算域的平行投影相机按包围球拟合，场景只占影像中部且两轴比例不同——反演一律补成正方形计算域；③ VoxelRT 逐列 BSM 土壤光谱按 0.01 m³ m⁻³ 量化（`voxelrt/host_scene.cpp` 固定值），土壤导数按 3 个量化级差分；④ 覆盖全场、高到树顶的湍流长方体让空体元代理面挤满 BVH（100 m 林分单次 85 s），按对象包围盒放置后 6.5 s，结果逐位不变。
- 验证（RTX PRO 6000，OSSE：同一引擎生成真值；光学噪声 2%，热红外 0.3 K）：作物 3×3 地块、10 m：LAI RMSE 0.173（先验 0.655），2σ 覆盖 100%，土壤 θ RMSE 0.019（先验 0.070）；加 Cab：Cab RMSE 1.40 µg cm⁻²（先验 11.2）；林分 24 株、2 m：LAI RMSE 0.057（先验 0.995），2σ 覆盖 96%；林分 10 m：LAI RMSE 0.730（先验 0.995），2σ 覆盖 83%，E[z²] 1.58（后验偏窄）；2 m 热红外组分温度：叶阳 RMSE 0.63 K（先验 3.31），土阳 0.17 K，线性模型与引擎核对差 0.0002 K；VoxelEB：ΔTa 1.13 K（真值 1.0）、风速 ×1.31（×1.25）、Vcmax ×1.33（×1.3）、土壤 θ RMSE 0.016；分块（4 块）与不分块逐对象差在 1σ 内。

### 正向模拟与反向反演/同化审阅优化（2026-12-16）

- **三维 FacetEB 参数反演与 StreamSim 代理兼容 2.3.0+ 土壤默认方法**：2.3.0 起三维 Soil 材质缺省为 `sellers` / `johansen`，原先 `server/facet-inversion.mjs` 与 `python/stream-sim/hsml/params.py` 只改 `rss` / `lambdas` 而不切换方法，导致默认工程下引擎在初始化时直接覆盖反演缩放值。现 `scaleProject` 与 `server.mjs` 的 `analysis-project/project.json` 导出在遇到默认/Sellers/Johansen 土壤材质时，按当前含水量对应的精确 Sellers/Johansen 等效值（与 `unified_exchange.h` 同式）缩放、切换为 `constant` 并保持 Johansen 等效体积热容（`cs × rhos` 不变）；`python/stream-sim/hsml/params.py` 同步显式写入 `constant`。验证：内置 `tests/001-maize/maize_faceteb`（缺省 Sellers/Johansen）OSSE 通过（土壤表面阻抗 ×0.65 → ×0.813，z = 0.88，不确定度下降 63%；土壤导热率 ×1.45 → ×1.719，z = 0.80，不确定度下降 69%；χ²/m 2.30 → 1.32）。
- **无 Python 安装包下分裂窗引擎回退补齐**：`server/python-bridge.mjs` 的 `splitWindowScene` 补齐与 Python `inv.split_window` 一致的三条发射率路径——直接有效发射率、TiRT 四组分（土壤/叶片发射率 + LAI + sza/saa/vaa，缺叶片发射率自动补 0.975 并标注 `leaf-emissivity-default`）、以及缺几何或未给发射率时的常数发射率降级（不再拒绝对接引擎）；同步修正无 Python 时的安装提示文案。验证：北京 MODIS B31/B32 实跑 C++ 回退输出 17,352 有效像元，`emissivitySource = "TiRT homogeneous canopy"`。
- **像元正向—反演—同化算子闭合升级**：
  - `inversion.{h,cpp}` 与 `image.cpp`：LST / LSCT 反演接入 `canopyStructures`、`rowTables`、`coneTerrains`，垄行、离散树冠与统计锥复合地形与正向热红外成像精确闭合（`rows` 与 `cones` LST 反演残差 ~4e-14 K，与 `directional` 正向表面温度均值差 0 K）；更新对应告警，不再误报反演退回平地/均质。
  - `image.cpp`：光学 LAI / Cab 反演移到地形坡度/坡向场构建之后，接入与正向一致的单一坡/DEM 面元坡面反射率（`px_opticalPrepareSlope`）、垄行/树冠结构化冠层、统计锥地形及逐像元叶片光谱键；`atmosphere.enabled = true` 时在光学反演、LST/LSCT 反演与同化阶段统一给出不阻断的 TOC 口径提醒。
  - `canopy.{h,cpp}`、`thermal_view.{h,cpp}`、`assimilation.{h,cpp}` 与 `pixeleb.cpp`：新增可微 `canopySlopeReflectanceT`、`structuredTerrainReflectanceT`、`coneSceneReflectanceT` 及 `thermalPixel<Ad>` 的垄行/树冠与统计锥链式求导，并在 `PixelEbSolve::solveAtControls` 中补齐垄行/树冠与统计锥的能量平衡重解及单过境节点中心差分导数（土壤水步长对齐 BSM `1/kMoistureSteps`）；同化光学与热红外算子全面接入单坡/DEM 面元、垄行/离散树冠、统计锥与逐像元叶片光谱键，不再对垄行/树冠或统计锥发出“同化退回均质/平地”的失配告警。验证：北京 25° 单一坡 3581 像元 RT 同化 100% 收敛（O−B −1.99 K → O−A −0.0026 K，DFS 1.86）；`rows` 与 `cones` RT 光学+热红外同化均 400/400 收敛（`rows` O−B −1.995 K → O−A −0.0061 K，`cones` O−B −0.970 K → O−A −0.0099 K，0 警告）；`rows` / `cones` EB 同化（Sellers 阻抗）63/63 全部正常分析（`rows` O−B −1.296 K → O−A −0.270 K，DFS 0.91）。
- **三维反演能力扩展与界面升级**：
  - `server/facet-inversion.mjs` 与 `server.mjs`：新增 `soilMoisture` 反演参数（联动缩放 `Soil` 材质与 `BSM` 光谱 `SMC`，同步驱动 Sellers 阻抗、Johansen 热物性与 BSM 光学/热红外发射率，并同步写入 `analysis-project/project.json`）；实现引擎内切线与有限差分补列的**混合雅可比（`hybrid`）**；新增整场景面积加权观测类 `scene`（别名 `all`/`total`/`tower`，适配通量塔与大视场观测，切线按面积精确合成）；优化 LM 迭代停机逻辑（平缓极小值提前判收敛，多节点强热历史耦合连拒两步时做一次完整轨迹有限差分刷新雅可比）。验证：`vcmax + soilMoisture` + `scene` 通量观测混合雅可比 OSSE 通过（`vcmax` ×1.35 → ×1.359，z = 0.01；`soilMoisture` ×0.70 → ×0.674，z = −0.33，不确定度下降 83%；χ²/m 2.35 → 0.57）；`surfaceResistance + thermalConductivity` OSSE 仅 5 次运行即收敛通过（原 10 次）。
  - `src/renderer/src/{stream/workspace.js,styles.css,main.js,facet-inversion-panel.js}`：进入三维反演视图（`is-center-3d`）时隐藏无关的二维参数左栏与二维运行按钮，改为两栏自适应布局；非 FacetEB 模式下提供一键“切换为面元能量平衡（FacetEB）”按钮；面板新增 `土壤含水量 SMC` 备选项、“填入格式示例”按钮、混合雅可比标识以及结果卡片上的“打开分析工程”一键加载按钮；清理 `tests/` 中 5 个遗留的 `.stream-runtime-*` 临时目录。
- **验证**：`stream-engine.exe` 与 `gui/` 重建通过；`stream_pixel_kernel_check`（20 万均质 + 2 万结构化 + 500 锥群，0 不一致）、`stream_jacobian_check`（0 失败）、`tools/regression/run.mjs --cases=pixelrt,pixelrt-rows,pixelrt-cones,modis,modis-cones,faceteb`（含 17 项单元防退化检查，新增 Sellers/Johansen 缩放、无 Python 分裂窗回退、`soilMoisture` 联动缩放与 `scene` 观测解析 3 项）全部通过且既有基线逐位不变。

### 三维栅格参数（土壤含水量、LAI、冠层高度）（2026-12-15）

- 体元引擎（VoxelRT、VoxelEB；GPU 与原生 CPU）可用一张俯视栅格给每个地面列 (x, z) 赋值，只有三个量，界面不显示。键在 `configuration.scene`，名称与取值结构同 PixelEB 的 `surface.*`：`soilMoisture`（m³/m³）、`lai`（m²/m²）、`vegetationHeight`（冠层顶，m，地面以上）、新增 `vegetationBase`（冠层底，缺省 0）；每个为 `{"file", "band"}` 或 `{"value"}`，可加 `source: "constant" | "raster"`、`times`（各波段时刻，与气象节点 t 同一格式，按节点线性插值）、`resample`（`bilinear` / `nearest`）。旧 LAD 栅格（`background.ladfile`，原路径从未接通、原生 CPU 直接拒绝）改为兼容键 `scene.ladFile`，走同一读取，原生 CPU 不再拒绝。
- 共用实现 `shared/geometry/surface_raster.*`：栅格与场景 DEM 都有地理参考时按 DEM 在场景中的实际摆放对齐（坐标系不同时转换，双线性 / 最近邻）；否则整幅覆盖场景、俯视北上（与 `soil_water_T=*.tif` 同一方向），尺寸与列网格不同时按比例最近邻并 warning。读不了、波段不存在、超出有效范围、nodata、越界的列回落到原值并写 `SURFACE_RASTER warning`，不中止。
- 土壤含水量优先级：开 `soilWater` 时以水量平衡为准、栅格作表层初值；否则 栅格 > `terrainEnvironment` 经验场 > 材质 smc。VoxelEB 用于土壤阻抗、热性质与热红外发射率（GPU `voxelAirs.soilMoisture`，原生 CPU 逐体元材质，与 soilWater 同一函数）；两个引擎的 BSM 土壤光谱按列含水量取变体行（与 soilWater per-column 同一变体表；VoxelRT 新增逐体元光谱行缓冲，binding 18）；被动 / 主动微波与毫米波用逐体元含水量。原生 CPU 平坦土壤在有栅格时逐体元求解与成像（原来无流场时全场一个解）。
- LAI：列内 LAD = LAI / (height − base)，体元按与 [base, height] 的重叠比例取值，范围外体元记为无叶（`leafDensity < 0`，着色器 `ResolveTurbidDensity` 与主机端 `resolvedLeafDensity` 同一规则）；只作用于已有的湍流植被体元，缺体元或不覆盖时 warning。
- 输出 `surface_rasters.tif` 与 `diagnostics/surface_rasters.json`。未用新键的工程结果逐位不变。
- 验证：`node tools/regression/run.mjs` 50 个算例全部通过（基线算例逐位不变），新增 6 个自检算例（不进基线，001 玉米 40 × 40 列）：
  - `raster-soil(-gpu)`（VoxelEB 裸土，左半 θ 0.35 / 右半 0.12，含 1 个 nodata 列与两波段时间插值）：逐列诊断与输入差 0（nodata 列回落 0.25）；12:20 影像湿 / 干半边近红外 0.187 / 0.227，亮温 CPU 307.67 / 314.87 K（干 − 湿 7.20 K）、GPU 307.42 / 315.00 K（7.58 K）；CPU 与 GPU 半边亮温差 0.25 / 0.13 K，近红外差 1.6e-8。
  - `raster-lai(-gpu)`（覆盖全场的 2 m 草层，LAI 沿 x 0 → 4、冠层高 1 m，短波散射 3 阶）：逐列作用 LAI 与输入差 0，1 m 以上的体元为无叶（3280 / 6400）；近红外 4 段 0.246 / 0.329 / 0.364 / 0.367（单调），CPU 与 GPU 最大差 3.3e-6。短波散射 1 阶时 LAI 0 → 4 四段为 0.261 / 0.341 / 0.357 / 0.348（高 LAI 段被截断的多次散射拉低），是散射阶数截断，不是栅格问题。
  - `raster-soil-rt(-gpu)`（VoxelRT）：近红外湿 / 干 0.189 / 0.232；VoxelRT 温度固定，热红外只差发射率（湿半边亮温高 0.58 K）；CPU 与 GPU 一致（近红外差 1.5e-8）。
  - 另手工核对：文件不存在、常数超范围时全部回落并 warning，运行照常完成；开 soilWater 时栅格作水柱表层初值（节点 22 表层 0.12–0.349）。

### VoxelEB 逐体元土壤水（2026-12-15）

- 原来分层土壤水（三层水柱：入渗、排水、土面蒸发、根系吸水、胁迫）只有一根全场水柱、只在原生 CPU 后端、只能用环境变量启用。现在每个地面土壤体元（按 x,z 列）有自己的三层水柱，逐节点用该体元自己的土面蒸发与正上方叶片的蒸腾更新；土壤阻抗、导热与热容、蒸发上限按该体元含水量，叶片的根系胁迫与蒸腾上限取其所属水柱。水柱物理仍只有 `cpu_water_column.h` 一份，逐列模块 `voxeleb/voxel_water_field.*` 由 CPU 与 GPU 后端共用。
- GPU 后端同样支持：逐体元含水量、蒸发上限与根系胁迫写入体元空气缓冲（未启用时为 −1，结果逐位不变）；CPU 与 GPU 逐列含水量差 ≤ 5e-8 m³/m³。
- 启用：工程 `configuration.scene.soilWater`（内容同原 water.json：thicknessM、initialTheta、wiltingPoint、fieldCapacity、saturation、rootDepthM、inputs 等；界面不显示）；环境变量 `STREAM_ENGINE_VOXEL_WATER` 保留兼容，两者都给时以工程为准。
- 输出：逐节点俯视 GeoTIFF `soil_water_T=….tif`（表层含水量（求解时/节点末）、根区含水量、胁迫、蒸发、蒸腾）；`diagnostics/water_node=*.json` 保留原字段（改为全场均值）并加 min/max/标准差与闭合残差。毫米波使用最后节点的逐体元含水量。
- 暂不做：原生 CPU 的地形（CPU 只支持平坦土壤，地形汇流与洼地积水只在 GPU）、毫米深积水的水体光学与发射率（只按饱和土壤光谱变体）、雪、Richards 方程（仍为三层水桶）。原生 CPU 断点的水量格式升级为 v6（每柱 θ×3 + 截留量 + 待入流地表水 + 积水深 + Green–Ampt 累计入渗；v6 与 v5 记录相同，积水深在 kinematic 时为仍在流动的地表水），旧 v2–v5 断点冷启动重算。（第一、二批的“积水与洼地蓄水”“叶片区分干/湿叶面”已在第三批完成；“地表水的流动时间”已在第四批完成。）
- **方法选项（2026-12-15 第四批，地表漫流 / 层间下渗）**：两个新键，CPU 与 GPU 同一键名与缺省；`overlandFlow: "instant"` + `percolation: "capped"` 时与第三批缺省逐位相同（004 山地 14 节点：诊断 1806 项、逐柱栅格 15.8 万值全部相同；`mountain-storm-legacy-gpu` 同样逐位相同）。
  - `overlandFlow`：`kinematic`（缺省）/ `instant`。超过微地形蓄水的积水在节点内按 Manning 漫流：显式子步（Courant Δt ≤ Δx/c，c = 5/3·v，且 ≤ 150 s），q = (1/n)·d^(5/3)·S^(1/2)，S 为水面坡度（最陡方向），Quinn 权重分给水面更低的邻柱，每子步 ≤ 可动水、按水面高差 1/16 限幅；每子步漫流后降雨到达、按 Green–Ampt 子步公式入渗（与 `infiltration` 同一函数），上游来水在下游柱入渗（run-on）。open 边界的边缘出口按同一公式出流（外侧同高、S = d/距离），closed 不出流；洼地水面升到溢出口后按 Manning 流出。`manningN` 缺省 0.1（Engman 1986 农田/稀疏草地）。子步 > 20000 时该节点降级为 instant 并标注。漫流状态即逐柱积水深。
  - `percolation`：`campbell`（缺省）/ `capped`。层间重力排水 K(θ) = Ks·(θ/θs)^(2b+3)（Campbell 1974），节点内解析积分，只排田间持水量以上的水；Ks 与 Green–Ampt 是同一个 `saturatedConductivityMmDay`（未给时 `infiltrationMmDay`），壤中流缺省导水率也取它；`campbellB` 缺省 5.39（Clapp & Hornberger 1978 壤土）。`capped` 为原行为（`drainageMmDay` 只用于它，campbell 时给了不同值会提示）。
  - 诊断新增 `overlandFlowMethod/Effective`、`manningN`、`percolationMethod`、`campbellB`、`percolationConductivityMmDay`、`overlandDegraded`，kinematic 节点有 `overland`（子步数、最小子步、最大流速、最大 Courant 数，每 150 s 的边界出流 / 积水 / 入渗序列）。
  - 验证：`node tools/regression/run.mjs` 44 个算例全部通过（基线算例逐位不变），`--voxel-checks` 57 项通过；新增 `mountain-storm-instant-gpu`、`mountain-storm-capped-gpu`、`mountain-recession(-none)-gpu`；全部水量闭合残差 ≤ 3.3e-12 mm。001 玉米土壤水算例（crop-water / -gpu / -legacy）与第三批逐位相同（无积水、各层低于田间持水量）；`mountain-water-uniform-gpu` 边界出流 9.1 → 6.8 mm。
  - **mountain-storm（缺省 kinematic + campbell，open）**：漫流子步 40 / 158 / 40 / 14（节点 19–22），最大流速 0.10 m/s；全场积水（节点末）3.79、7.34、2.30、0.86、0.12、0 mm；边界出流 0.08、6.97、2.06、0.04 mm（共 9.15 mm；instant 12.03、legacy 25.64），节点 20 内每 150 s 出流 0.10 → 0.85 mm、雨停后节点 21 0.66 → 0.03 mm；累计入渗 20.0 mm（instant 17.4、none 28.1）；坡脚积水 5.9、15.3、6.0、2.4、0.4、0 mm。坡脚−坡顶 Δθ 表层/根区：雨停后首节点 0.0109/0.0012，末节点 0.0252/0.0066（表层达到 0.02，根区未达到）。对照末节点：instant −0.0006/0.0004、kinematic + capped 0.0052/0.0066、none −0.0003/0.0001、legacy −0.0006/0.0001、closed 0.1019/0.0240。
  - **mountain-recession（同一降雨，节点 18–47；004 气象只有 48 个节点，雨停后 27 个节点）**：末节点坡脚/坡顶表层 0.348/0.330、根区 0.2753/0.2686（Δ 0.0179/0.0067）；routing − none 的坡脚/坡顶根区差从节点 26 起稳定在 −0.0054/−0.0120（地表水在降雨后 3 个节点内已流出或入渗）；壤中流全场 0.024 → 0.0035 mm/节点。根区差达不到 0.02 的原因：根区 1 m 要差 0.02 需坡脚多入渗约 20 mm；坡脚表层 10 cm 已被本地降雨饱和，run-on 只能按表层向下的排水速率进入（Ks 100 mm/d，饱和时每 30 min ≤ 1.6–2.1 mm，θ 0.40 时 K ≈ 20 mm/d），而 open 边界下坡脚积水只停留约 3 个节点；根层与深层低于田间持水量（0.26–0.28 < 0.32），壤中流只移动表层的水。未为此调参数。
- **方法选项（2026-12-15 第三批，积水 / 入渗 / 湿叶）**：四个新键，CPU 与 GPU 同一键名与缺省，推荐的作缺省，原方法保留（`infiltration: "constant"`、`ponding: "none"`、`wetCanopy: "none"` 时与第二批逐位相同，`crop-water-legacy` 与改动前输出逐位对照：诊断 952 项、产品栅格 12.8 万值、8 幅热红外图全部相同）。
  - `ponding`：`fill-spill`（缺省）/ `none`。每柱新状态积水深；入渗剩余先留作微地形蓄水 `depressionStorageMm`（缺省 2 mm，SWMM / HEC-HMS 1.3–5 mm），超出部分交下游、边缘出口流出，无出口柱按水面高程在洼地蓄积（Priority-Flood，Barnes et al. 2014；同高两湖合并、低于湖面的邻柱溢出，Fill-Spill-Merge，Barnes et al. 2020）。`boundary`：`open`（缺省，柱范围边缘、无更低邻柱的柱为出口，外侧视为同高）/ `closed`。有积水（≥ 0.01 mm）的列按自由水面蒸发（rss = 0，蒸发上限 = 积水 + 表层可蒸发水，先耗积水；CPU `soilAtMoisture` 与 GPU `localSoilResistance` 同一规则）；积水 > `pondSpectrumMm`（1 mm）时按饱和含水量取 BSM 光谱变体。
  - `infiltration`：`green-ampt`（缺省，Green & Ampt 1911；Mein & Larson 1973；节点内 150 s 子步、积水条件用精确积分式）/ `constant`。`saturatedConductivityMmDay` 缺省 = `infiltrationMmDay`，`wettingFrontSuctionMm` 缺省 110 mm（Rawls et al. 1983 砂壤土 110.1 mm、壤土 88.9 mm）。
  - `wetCanopy`：`deardorff`（缺省，fwet = (S/Smax)^(2/3)，Deardorff 1978）/ `none`。湿叶部分按只有边界层阻抗的潜在蒸发（上限 = 截留量），干叶部分按气孔导度（上限 = 根区供水），潜热斜率分别求和，叶温与显热随之闭合；节点末湿叶部分从截留库扣。CPU `cpu_canopy_balance.h` 与 GPU `evapo.comp` / `budget.comp` 同一公式；`VoxelAir` 48 → 64 字节（`wetFraction`、`wetLimit`、`wetLatent[2]`，未启用时 −1 / 0）。
  - 诊断新增积水、湖、入渗与湿叶分项（`pondAfterMm`、`pondEvaporationMm`、`lakeCount`、`cumulativeInfiltrationMm`、`wetLeafLatentMm`、`wetLeafShareOfLeafLatent` 等）；全场闭合含积水；逐柱产品第 11 波段为节点末积水深。
  - 验证：`node tools/regression/run.mjs` 40 个算例全部通过（基线算例逐位不变），新增 7 个：`crop-water-legacy`、`crop-wetleaf(-gpu)`、`mountain-storm-gpu`、`mountain-storm-none-gpu`、`mountain-storm-closed-gpu`、`mountain-storm-legacy-gpu`；全部水量闭合残差 ≤ 1.6e-11 mm。已有土壤水算例因缺省选项变化：crop-water 末节点全场表层 θ 0.1714 → 0.1712（deardorff 时只有湿叶部分取截留水，干叶蒸腾仍从根区取，none 时叶片潜热先全部由截留水供给；GA 对 1.5 mm 雨与 2 mm 灌溉同样全部入渗）；mountain-water-uniform-none（无侧向流）积水留在本柱、全部入渗，末节点表层 0.352 → 0.446；mountain-water-uniform 边界出流 15.6 → 9.1 mm；判据未放宽（坡脚/坡顶取样改为同高程按到坡面的距离排序，平原上取紧挨坡面的柱）。
  - **crop-wetleaf（001 玉米，节点 13 降雨 1.5 mm）**：deardorff − none 冠层温度 −0.07（雨节点）、−0.28、−0.72、−1.37、−1.65、−1.81 K（雨后第 5 个节点，fwet 0.52，湿叶蒸发占叶片潜热 77%），截留库耗尽后回到 −0.17 K；CPU 与 GPU 的 ΔT 相同（−1.812 / −1.812 K），逐节点冠层温度差 ≤ 3e-6 K、逐柱 |Δθ| ≤ 4.5e-8。
  - **mountain-storm（004 山地，GPU，节点 18–31，节点 19、20 各 15 mm，之后雨停 11 个节点，统一初值 θ 0.22/0.26/0.28）**：缺省选项（open 边界）积水 1.84 → 1.83 → 0 mm（雨停后一个节点入渗完），累计入渗 17.4 mm（原行为 4.2 mm）、边界出流 12.0 mm（原行为 25.6 mm）；末节点坡脚/坡顶表层 0.298/0.299、根区 0.271/0.270 m³/m³（差 < 0.001，未达 0.02 目标）。原因：本 DEM 的平原（476 柱，高程 0）与场景边缘相连，open 时没有闭合洼地，平原上超过 2 mm 的积水在节点内流出；降雨强度（30 mm/h）远大于 Ks（4.2 mm/h），坡顶与坡脚的 10 cm 表层都饱和，根区只能按 drainageMmDay（每 30 min 2.1 mm）接收，坡脚多收的来水入渗不进去。`closed` 边界（平原成一个 476 柱的湖）：坡脚积水 5.7 → 28.1 mm，雨停后逐节点 24.4、20.9、17.8、14.7、11.7、8.8、6.0、3.2、0.5、0 mm（入渗 + 积水蒸发 1.7 mm），末节点坡脚/坡顶表层 0.361/0.299、根区 0.296/0.270（差 0.062 / 0.025）。lateralFlow `none`（积水留在本柱）坡脚—坡顶差 ≈ 0、边界出流 0。
- **方法选项（2026-12-15 第二批，`configuration.scene.soilWater`，CPU 与 GPU 同一键名与缺省）**：
  - `lateralFlow`：`none` / `routing`（缺省）。列高程 = 最高土壤体元顶面（与地形经验场同一函数 `voxel_ground_height.h`）；8 邻域多方向流（Quinn et al. 1991）。地表径流在同一节点内按高程从高到低作为下游柱来水入渗（台面沿等高柱流向最近出口）；浅层壤中流按 Darcy 运动波近似（TOPMODEL / Sloan & Moore 1984）只移动超过田间持水量的水，`lateralConductivityMmDay` 缺省 = `drainageMmDay`。平地与 `none` 逐位相同。
  - `interception`：`none` / `bucket`（缺省），容量 `interceptionPerLai`（缺省 0.2 mm，Noilhan & Planton 1989）× 该列 LAI；叶片潜热先由截留水供给（湿叶蒸发），余为蒸腾；叶面凝露先进截留库；`irrigationAboveCanopy` 缺省 false（地面灌溉不经截留）。
  - `soilSpectrum`：`field-mean` / `per-column`（缺省）。BSM 变体表（`soilSpectrumStep` 缺省 0.01 m³/m³，按需解析）由 CPU 与 GPU 共用；GPU 经 `VoxelAir.soilSpectrum`（48 字节）在 VNIR 直射/散射、TIR、能量收支、成像着色器中按体元取光谱行；非 BSM 背景保持固定光谱。
  - 诊断 `water_node=*.json` 保留原字段，新增方法名、截留与侧向汇流分项（`lateralInflowMm`、`boundaryOutflowMm` 等）；全场闭合含截留与待入流地表水。逐柱产品加侧向流入、边界出流、截留量、地表高程 4 个波段。毫米波摘要（体元）新增 `sceneDiagnostics.soilMoisture`（来源、体元数、范围）。
  - 验证：`node tools/regression/run.mjs` 33 个算例（原有 27 个 + 新增 6 个）与 `--voxel-checks` 53 项全部通过（基线算例逐位不变）。crop-water 因缺省截留与逐列光谱变化：末节点全场表层 θ 0.1740 → 0.1717、蒸腾 0.075 mm 中 0.0745 mm 改由截留水供给、土壤/冠层温度 +0.008 K；CPU 与 GPU 逐柱 |Δθ| ≤ 4.5e-8。新增自检算例 `crop-water-none`（平地 none 与 routing 逐位相同）、`mountain-water-gpu`（004 山地 + 地形经验场初值，GPU）、`mountain-water-uniform(-none)-gpu`（统一初值，routing − none：坡脚根区 Δθ +4.1e-4、坡顶 −7.0e-4）、`crop-water-mmwave(-gpu)`（毫米波用逐体元含水量 0.1263–0.1349，CPU 与 GPU 相同）；全部闭合残差 ≤ 4e-12 mm。原生 CPU 断点续算与连续运行逐位相同。
- 验证：001 玉米 8 个节点、1600 列，全场与单列水量闭合残差 ≤ 4e-12 mm；冠层下与裸地列含水量分开；已有 29 个回归算例与 24 个体元原生 CPU/GPU 检查全部通过且逐位不变；新增回归 `crop-water`、`crop-water-gpu`。

### 12-15 审阅遗留修复（第二批）

- **像元 TOA**：近似口径（只计透过率，不含程辐射与球面反照率）是确定的产品口径，不再每次运行写警告，只在 `scene_summary.atmosphereDetails.opticalModel` 注明。
- **一个地类只有一条地面光谱**：内置非植被光谱或自定义 `ground.spectrum`（含 `ground.reflectance` 缩放，>1 时同样截断）同时用于光学波段、PixelEB 短波分箱、光学 LAI/Cab 反演与同化光学算子。城市屋顶/墙面未手填时改用内置 `UrbanRoof` / `UrbanWall` 物理光谱（光学按波段，能量平衡按太阳加权宽带）；街道宽带反照率同一规则。数值影响：北京 MODIS 不透水面（IGBP 13）像元 LST 约 −0.02 K、Rn 约 −2 W m⁻²；城市像元光学变化均值 4e-4–6e-3，阳照屋顶 −0.3 K。
- **坡面直射因子**：局地/水平直射比的太阳天顶余弦下限统一为 cos 85°（单源核一处定义，光学与能量平衡共用），sza > 85° 迎阳陡坡不再发散。背向传感器的坡面像元不计入有效光学像元数；`auto` 后端耗时估算按光学波段数加权。
- **水面耀斑**：镜面项乘 (1 − diffuseFraction)，与方向反射率自洽；成像值的透射分离与 Hapke 同一结构。只影响含水面的工程（缺省约 2%）。
- **统一协议**：引擎命令行用法错误退出码改为 64（原 2，与“未收敛”冲突）；`seproject.json` 的 `modes` 子键按协议别名（大小写不敏感）匹配；求解器列表与标签由协议推导，统计 CSV 中 `Raytracing` → `RayTracing`；前端/服务端工程模式写标准名或别名时正确归一，不再静默改成 eVoxelEB。
- **大气参数范围全项目统一**：水汽 0–20 g cm⁻²、能见度 0.5–200 km（C++ 一处常量、JS 一处常量、Python 一处设置；原三维侧为 0.5–5 与 10–50）。超出内置查找表格点的值按端点取值。
- **三尺度调度**：三尺度同一有效像元判据（VoxelRT 未覆盖的 0 不计入）、同一热红外判据（> 2500 nm，μm 自动换算）、PixelRT 单色波段（fwhm 0）、发射率 1 − ρ − τ、BSM 土壤亮度/含水量透传、天空长波限幅、经纬度 0° 不再被改写、子进程日志上限与错误码、多角度按 VZA/VAA 匹配输出。
- **FacetEB 部分节点引擎出图失败**：服务端对剩余节点走旧出图兜底后再删面元几何；`sensor.image = false` 时不再启动兜底读取；删除不可达的逐节点握手代码。
- **StreamJAX 跟上像元引擎**：接受统一工程 v2；光学 400–2500 nm、≤ 512 波段（外延与 C++ 逐位相同）；外部 `srf`；PROSPECT-D `car`/`anth`（含逐像元）；像元 TOA 与轴外处理与 C++ 同一公式。400–2400 nm 工程结果逐位不变。
- `tools/modtran-lut.mjs` 不再删除输出目录里已有的同名 CSV。
- 回归：29 个算例通过；`modis`、`modis-urban`、`modis-cones`、`pixelrt-urban`（地面/城市光谱）、`pixelrt-hyper-toa`（警告移除）、`lidar-airborne`、`mmwave-vehicle`（统计 CSV 模式标签）按上述原因更新基线，其余算例逐位不变。

### 12-15 审阅修复（新增模块：高光谱/TOA、激光雷达/毫米波、打包与 Python 任务）

- **激光雷达、毫米波暂不在界面显示**：`tests/catalog.json` 中 011、012 的 5 个示例标 `hidden`，界面示例列表不列出；结果列表不列出点云及 `mmwave_ra_f*.tif`，但仍登记进 run-manifest，删除结果时一并删除。配置与引擎功能不变。
- **像元引擎**：
  - 光学 LAI/Cab 反演的有效波段数组由固定 64 改为 512（高光谱下越界写栈）。
  - 水体像元不带冠层（LAI 置 0）：原先水体上有正 LAI 时 GPU 在水面上叠一层“黑冠层”，与 CPU 差一个量级。
  - 逐像元叶片缓存键加地类代码（避免不同地类错用 cs），量化值夹到有效范围；步长放宽提示补 Car/Anth。
  - 多于 24 波段的产品按波段存储（`INTERLEAVE=BAND`），≤ 24 波段的产品逐字节不变。
- **大气查找表只留一份实现**（`shared/physics/atmosphere_lut_core.h`）：三维 `sampleAtmosphereLut` 与像元 `pixel_atmosphere.h` 都调用它。补上：像元端 `.csv → .bin` 回退；二进制表分配前校验维度与文件长度；波长超出 350–14000 nm 时不校正（像元热红外 TOA 该波段记空值并告警，原先取 14 μm 端点值）；model/aerosol 不在表中时跳过 TOA 并告警（原先静默写出与 TOC 相同的“TOA”）；传感器高度低于表最低格点（1 km）时按路径长度归向无大气，天顶角超过 60° 时按大气质量外推。三维引擎开启大气校正、传感器低于 1 km 或视天顶角 > 60° 的工程数值会变化。
  - 像元光学 TOA：下行透过率改按整层大气（表最高格点），不再按传感器高度；仍不含程辐射与球面反照率，运行时写明是近似。
  - Python `streamjax.obs.atmosphere`：损坏的二进制表返回 None（原先抛异常）。
- **激光雷达 / 毫米波物理**：
  - 体元 LiDAR 改为直接递推单站双程透过率 E[τ^{2K}]（原先单程平均再平方，冠层回波少一半、地面回波偏低数倍）。
  - 毫米波相干叠加改用按射线/片段可复现的随机相位（原先确定性相位使平整面与二面角功率随射线加密线性增大）；二面角加回程遮挡与回程植被衰减，面积改为射线管截面；`fovElevationDeg = 0` 不再随 `raySpacing` 缩放；波束宽度下限 0.5°，RCS 反算非有限时跳过该点。
  - 中文输出目录：点云文件按本地代码页路径写出（原先按 UTF-8 解码写到乱码目录）。
  - CPU VoxelEB 的毫米波传入能量平衡体元温度；体元主求解失败时跳过主动传感器；`atmosphere.enabled = false` 时毫米波也按 `atmosphere.model / waterVapor`；星载 LAS 时间从 0 单调递增；FacetEB 运行索引登记主动传感器产品。
  - 验证（012 车载，`raySpacingDeg` 0.25 → 0.125）：相干模式检测点平均 RCS −4.8 → −3.0 dBsm，非相干 −3.3 → −3.5 dBsm，不再随射线加密发散。011 无人机：体元与三角网格的地面点 64.6 万 / 71.4 万。
- **打包**：变体示例用 `../` 引用的案例级共享输入（011/012 的 positions、meteorology）一并复制；`.stream-runtime-*` 暂存目录不打包。
- **服务端与界面**：
  - 统一工程不再丢像元侧 `atmosphere`、`microwave`、`radar`、`classTable` 等字段。
  - `atmosphere.lutFile` 相对路径按工程目录 → 资源库解析，并回落 `.bin`，找不到时提示；`cca` / `cant` 归一化为 `car` / `anth`；`srf` 结构校验；TOA 产品进入波段统计与分地类统计。
  - TIFF 读取支持 BigTIFF，按需读取所需条带，像元交错文件只缓存所需波段；高光谱分地类统计每产品解码一次、超过 24 波段只算代表波段，运行后不再自动统计。
  - Python 桥接：去掉开发机硬编码路径、按 PATH 查找；超时结束整个进程树；从混有警告的输出中提取 JSON；输出目录拒绝 UNC 与相对路径。
- **Python 任务**：`sensors.read` 新增 `staticFile`（MSG 原始输入必需，原先读取器拿不到，MSG 原始输入必然失败）。
- **回归**：新增 `pixelrt-hyper-toa`（40 波段 + TOA，CPU 基线）与 `-gpu`、`lidar-airborne`、`mmwave-vehicle`；全部 29 个算例通过，基线已更新（原有算例逐位不变）。

### 三维激光雷达点云与全波形模拟（RayTracing，配置级，2026-12-15）

- RayTracing 工程新增 `configuration.lidar`（缺省关闭，界面暂不显示参数）：机载/无人机（摆镜往复、多面镜单向、圆锥扫描，自动布航带）、地基全景（多站）、星载大光斑全波形（GEDI 类）三种平台。
- 单次散射激光雷达方程：高斯光斑子射线、叶片按激光波长透射率双程衰减、朗伯后向回波，与高斯脉冲卷积成全波形，阈值以上局部峰为离散回波（≤7）。材质在激光波长的反射率/透射率沿用光学同一套光谱模型（PROSPECT/BSM/导入/面板）。
- 输出 LAS 1.2（点格式 1，ASPRS 分类、强度为距离归一化表观反射率、可写 EPSG GeoKey）、摘要 JSON；可选全波形二进制与星载 RH25–RH100 光斑指标 CSV。GPU 与原生 CPU 后端都在全部观测之后运行一次，失败只写 warning、不影响其他产品。
- 新增内置案例 `tests/011-lidar-forest/`（无人机、地基、星载三个变体）。参数与格式见 `models/engine/docs/stream.md`。

### 激光雷达与毫米波雷达接入 VoxelRT / VoxelEB（配置级，2026-12-15）

- 体元模式（GPU 与原生 CPU）同样支持 `configuration.lidar` / `configuration.mmwave`：植被按浑浊介质沿射线逐格积分（`shared/physics/voxel_active.cpp`），其余与 RayTracing 同一核心与输出；VoxelEB 的毫米波使用能量平衡后的体元温度与土壤水分。
- 激光雷达、毫米波核心改为“场景模型”接口（`lidar::SceneModel`、`mmwave::ScatterScene`），三角网格与体元各自实现射线行进；三角网格结果逐字节不变。
- 体元网格写入对象的微波表面类别（`MeshIO::microwaveKinds`），`Vehicle`/`Ship` 等在体元被动/主动微波中也按金属处理（与 RayTracing、面元同一规则；体元微波产品中车辆/船舶的值会变化）。
- 像元模式启用这两节时写一条“已忽略”提示。

### 激光雷达与毫米波雷达接入 FacetRT / FacetEB（配置级，2026-12-15）

- `configuration.lidar` / `configuration.mmwave` 在面元模式同样生效，与 RayTracing 同一核心、同一键名与输出；FacetEB 的毫米波水体温度取最后一个节点的能量平衡温度。
- 面元被动/主动微波的表面分类抽成 `facetSurfaceKind`，与主动传感器共用（行为不变，回归 facetrt / faceteb 通过）。
- 像元模式启用这两节时写一条“已忽略”提示（像元无显式三维几何）；体元模式见上一节（已支持）。

### 三维主动毫米波雷达点云（RayTracing，配置级，2026-12-15）

- RayTracing 工程新增 `configuration.mmwave`（缺省关闭，界面暂不显示参数）：FMCW 成像雷达（缺省 77 GHz、1 GHz 带宽）的车载多帧、路侧固定站、无人机三种平台。
- 射线追踪 + 与三维主动微波同一套表面算子（Oh 土壤、Bragg/Cox–Munk 水面、复介电粗糙面、Water Cloud 植被、二面角），雷达方程含天线方向图、热噪声与氧气/水汽/雾液水衰减；相干叠加形成相干斑，CA-CFAR 检测，输出 RCS、SNR、径向速度、多径标记。
- 输出 LAS 点云、逐点 CSV、逐帧距离–方位 SNR 图（TIFF）与摘要。新增内置案例 `tests/012-mmwave-road/`（车载、路侧两个变体）。
- 主动微波频率上限由 40 GHz 放宽为 100 GHz（引擎 `radar.h`、服务端 `config.mjs`、`streamjax.obs.radar` 同步），高于 40 GHz 时写外推 warning。
- 激光雷达与毫米波雷达共用 CPU 射线场景（`shared/physics/ray_scene.*`）与 LAS/TIFF 写出（`pointcloud_io.*`）；激光雷达输出逐字节不变。

### PixelRT / PixelEB 多光谱与高光谱第一要务重构（2026-12-14）

以**多光谱/高光谱为主力通道、热红外为可选第二通道**升级像元引擎、服务端与工作台：

- **高光谱 400–2500 nm 与 512 波段**：放宽光学波段上限 `64 → 512`（热红外保持 64），光谱网格由 `400–2400 nm` 扩展至 **`400–2500 nm`**（2101 点，400–2400 nm 与旧版逐位不变，2401–2500 nm 平滑外延并插值 `Esun_`/`Esky_`）；新增外部实测响应函数 **`srf`** 支持（`[[wl_nm, weight], ...]`）；GPU 分块内存按波段数动态限幅（约 64 MB/块），CPU 成像外提每像元冠层几何准备（`px_opticalPrepare`/`px_opticalPrepareSlope`）。实测北京 300 m 18.2 万像元 × 211 波段（3844 万样本）CPU 4.68 s / GPU 7.77 s，CPU/GPU 最大差 `2.98e-7`；512 波段压测最大差 `7.75e-7`。
- **PROSPECT-D 完整色素（`Car` / `Anth`）**：`leaf_optics.h/.cpp` 接入 `kca`、`kcant` 吸收系数，公式与 `streamjax.optics.prospect` 完全一致（`car = 0, anth = 0` 时与旧 5 参数逐位一致）；支持地类表与逐像元栅格/常数 `surface.car`（`cca`）/ `surface.anth`（`cant`）的 6 维量化缓存。
- **均质冠层 DEM 坡面光学（CPU/GPU 单源同构）**：在单源核 `pixel_canopy.h` 新增 `px_opticalPrepareSlope`，使均质冠层在 `terrain.mode = single / facet` 时按坡面局地入射/观测角与辐照度投影计算光学反射率（默认开启，`optical.terrainSlope` 可控），CPU 与 GPU 差 `4.02e-6`。
- **全地类非植被光学光谱（水体 / 冰雪 / 城市不透水面）**：水体（IGBP 17）不再跳过输出 NaN，改为内置 400–2500 nm 光谱（蓝绿峰 ~0.048、SWIR < 0.005）；冰雪（IGBP 15）与不透水面（IGBP 13）分别内置含 1500/2000 nm 冰吸收谷与建材斜率的全谱曲线，并支持地类表 `ground.spectrum` 自定义（文件路径或内联点列），经现有 `soilBands` 缓冲直通 GPU（默认开启，`optical.nonVegetationSpectra` 可控）。
- **像元级可选大气 TOA 正演（`atmosphere`）**：新增独立头文件 `pixel_atmosphere.h` 直接读取内置 `simple_modtran_lut.bin`（`SMLUT001`）或 CSV；开启后保留全部 TOC 产品，额外输出 `optical_toa_reflectance.tif`（按波段权重预建 1° 天顶角双向透过率表 `T_down(sza)·T_up(vza)`）与 `tir_toa_brightness_temperature.tif`（`L·T_up + L_path`）；LUT 不可用时健壮降级并告警，不丢 TOC 产品。
- **光学优先工作台与高光谱预设**：`workspace.js` 与 `server/stream/config.mjs` 新增 5 套高光谱预设（400–2500 nm 10 nm / 20 nm、GF-5 AHSI、EnMAP 224、PRISMA 239），超过 24 波段自动切换紧凑摘要视图，左栏默认按“多光谱/高光谱波段 → 大气传输 → 热红外波段（可选）→ 温度与能量平衡”排布。

### 统一 7 大求解器架构与三尺度正向 RT 调度（2026-12-14）

- **协议单一真相（`protocol/engine.json`）**：将 7 大正向求解器（`facetrt / faceteb / voxelrt / voxeleb / pixelrt / pixeleb / raytracing`）及其家族/物理类型/显示名/兼容别名（含 `ePixelRT` / `ePixelEB`）纳入 `protocol/engine.json`，由 `tools/generate-engine-protocol.mjs` 同步生成 C++（`engine_protocol_generated.h`）与 JS（`engine-protocol.generated.js`）。
- **引擎 CLI 与 `seproject.json` 对称化**：`engine_main.cpp`、`stream_main.cpp`、`scene_main.cpp`、`seproject.cpp` 与服务端 `server.mjs` / `server/engine-project.mjs` / `model-families.js` / `run-history.js` / `tests/catalog.json` 全部共用协议表；命令行与 `seproject.json` 对 7 个求解器及 `e*` 别名（含 `ePixelRT`/`ePixelEB`）完全对称。
- **三尺度正向 RT 统一调度（`tools/run-multiscale-rt.mjs`）**：单场景输入一个三维 `project.json`，自动对齐平行投影、TOC 辐射口径、波段、漫射比例、天空长波与 SPA 太阳几何，生成唯一一份包含 `modes.facetrt` / `modes.voxelrt` / `modes.pixelrt` 的 `seproject.json`，依次调度 `stream-engine.exe` 并按光学均值 / 热红外 Planck 辐亮度平均输出 `multiscale-summary.json/.csv`（单尺度失败不阻断其余尺度）。

### 内置案例与数据库分层整理（2026-12-14）

- **内置小案例（仓库 `tests/`，100% 打包进安装包）**：重构为 **11 个全功能轻量内置示例**（含 1 个并列反演工程，共 **~5.8 MB**；12-15 起另有 011 激光雷达 3 个、012 毫米波 2 个变体，目录共 16 个工程，其中这 5 个暂标 `hidden`、不在界面示例列表中显示，较原 515 MB 瘦身 98.9%），完整覆盖 7 大模式与核心方法：`eVoxelEB`（玉米/森林/山地 DEM+LBM 风场+LIBERTY 针叶）、`eFacetEB`（玉米面元）、`eVoxelRT`（城市街区/UAV 透视+物理纹理+火雾参与介质）、`eFacetRT`（倾斜光伏板+镜面 BRDF+主平面多角度）、`eRaytracing`（船舶海面 Cox–Munk+半球多角度+大气 MODTRAN LUT）、`STREAM EB`（北京 MODIS 1 km）、`STREAM 同化/反演`（1 km 亮温同化与 LSCT 组分温度反演）、`STREAM RT`（北京多传感器多角度精简版）。全部新增案例已实跑引擎退出码 0。
- **外部发布案例（`D:/releases/streamstudio/cases/`）**：原 `001–004` 研究变体、`008-growth` 以及 `006-landsat`/`007` 完整旧参考图均已整理为 6 个完全自包含的外部发布案例（`Maize-Light-Thermal`、`Rainforest-Layered`、`Urban-Block-Thermal`、`Yanqing-Mountain-Wind`、`Vegetation-Growth-Twin`、`Beijing-Landsat-Multisensor`，均带 `交付清单.json`、`SHA256SUMS.txt` 与 zip）。
- **通用数据库 vs 加强数据库**：仓库 `assets/` 瘦身为随安装包打包的通用数据库（由 284.3 MB 降至 **87.6 MB**，48 个通用 OBJ 模型，打包时 0 个超大排除项）；未进安装包的 5 棵 >15 MB 真实树（99.8 MB）、8 个作物多生育期 OBJ 与完整 RAMI-V 森林基准库（71.4 MB）另行打包为**加强数据库**放在 `D:/releases/streamstudio/databases/Enhanced-Assets/`（含合并 `catalog.json` 与 zip，解压覆盖到安装目录 `resources/assets/` 即可全局启用）。
- **大气查找表二进制化（`SMLUT001`，28.72 MB → 3.31 MB）**：`assets/atmosphere/simple_modtran_lut.csv` 经 `tools/convert-atmosphere-lut.mjs` 无损转为小端 float32 规则网格 `simple_modtran_lut.bin`（缩小 8.7 倍、加载提速）；C++（`atmosphere_lut.h`）、Node（`server.mjs`、`runtime-scene.mjs`）与 Python（`streamjax/obs/atmosphere.py`）三端均支持 `.bin` 与用户自定义 `.csv`，且对旧工程里的 `simple_modtran_lut.csv` 自动透明回退到 `.bin`。核对：`009-ship-sea` 用 `.bin` 与 `.csv` 回退两种方式实跑 129 个输出文件与原 CSV 逐字节一致（0 差异）。原可读 CSV 备份在 `D:/releases/streamstudio/databases/Atmosphere-LUT-CSV/`。
- **文档与案例图件迁出发布目录（`docs/` 56.48 MB → 5.67 MB）**：`docs/cases/` 下的 6 个重型案例报告图件目录（48.62 MB，含新增归档的 `Photovoltaic-Grassland`）与不进安装包的两本开发文档 PDF（`Code_Modules`、`Runtime_Principles`）迁至 `D:/releases/streamstudio/`；仓库 `docs/` 只保留源码 Markdown、公式图及随安装包打包的两本核心 PDF 手册，`docs/cases/README.md` 改为指向发布目录的轻量索引。

### 模型健壮性与一致性第三批（2026-12-14）

承接同日第二批，继续修复 12-11 逐文件审阅中剩余的模型物理、几何、着色器与像元同化问题：

- **面元与物理（A1-3、A1-8、A2-1、A2-4、A2-5、SPIR-V）**：
  - `FacetRT` GPU 路径现在读取工程 `control.gpu`（`<GPU>`），与 `FacetEB` 一致（A1-3）。
  - `FacetRT` 输出数组含非有限值时改为与 `FacetEB` 一致：JSON 写 `null`、二进制原样写并输出汇总 warning，不再抛异常丢掉整次结果（A1-8）。
  - `FacetEB` XML 入口与 `VoxelEB` 统一，经 `parseOption<DiffuseSplit>` 按 `diffuseSplit` → `diffuseFractionMode` 读取，默认 `erbs`、未知值写 warning（A2-1）。
  - CPU/GPU 的 `doe2Exchange`（`energyphysics.h`、`energy_math.glsl`）入口统一按 `unified_exchange` 规则清洗 `roughness`，保证换热系数与斜率一致（A2-5）。
  - `facetrt_vulkan.cpp` 的 `loadShader` 校验完整读取与 SPIR-V 魔数 `0x07230203`；可见性与日照命令录制加 RAII guard，异常时释放命令缓冲不泄漏（A2-4）。
- **体元、光追与着色器（A7-2、A7-3、A7-5、A7-6、A8-1、A8-5、A9-3、A10-1、A10-2）**：
  - 网格 DDA 遍历上限由写死 `1024` 放宽为 `max(1024, nx+ny+nz+3)`（含周期遍历每块步数），大场景及掠射方向不再静默截断光学厚度（A7-2）。
  - HEX LOD 根节点（`model == 5`）在 `TurbidCellExtinction`、`HexHotspotDensity`、`ResolveTurbidInteraction` 中改用绝对轴向消光系数 `(ax, ay, az)`，与 `HierarchyTransmission` 量纲统一（A7-3）。
  - `sampling.glsl` 的 `sampleHemisphereCosine` 统一对 `sqrt` 下限截 0（A7-5）；`facet_view_optics.h` 的水面 Cox–Munk 半程向量 `wi + wo` 增加零长保护（A7-6）。
  - `offline.rgen` 开启天空盒时热红外主光线逃逸始终累加天空热辐亮度，输出开关不再把辐亮度模式下的天空样本清零（A8-1）；每次追踪首块用 `vkCmdFillBuffer` 清零非有限样本计数器，不再跨视角累加（A8-5）。
  - `VoxelEB` 的 `outputTxt` 对透视/UAV 投影不再做正射多项式重采样，与 `output()` 一致（A9-3）。
  - `VoxelRT`/`VoxelEB` 管线创建前校验全部阶段 SPIR-V 长度、4 字节对齐与魔数 `0x07230203`，并检查 `vkCreatePipelineLayout` 返回值、移除 Windows 专有 `<io.h>`（A10-1）；`VoxelRT` 销毁时按指针释放占位 `m_pBufferThermal`（A10-2）。
- **几何构建（A5-2、A5-5、A5-6、A5-15）**：
  - `VoxelEB`/`VoxelRT` 平面背景改用与 `voxelSize_XZY` 一致的整数格数（`createTriBackgroundGrid`），尺寸非步长整数倍时告警，NanoVDB 背景写入增加水平域裁剪（A5-2）。
  - `RayTracing` 多网格 OBJ 的热属性与类型绑定改用 `mappedId`/沿用末项，与光谱及体元路径一致（A5-5）。
  - 树冠基元及形状文件不再允许 `type=2`（PLANE）或零尺寸生成空网格进 BLAS，改为跳过并汇总告警（A5-6）；`ObjLoader::interpolateZValues` 缺高程图时保留用户离地高度（A5-15）。
- **像元成像与同化（A3-3、A3-4、A3-5、A3-8、A3-10、A3-12）**：
  - EB 同化背景 `Vcmax25` 优先取逐像元栅格，与 EB 背景场一致（A3-3）。
  - 分裂窗与光学 LAI/Cab 两条早返回路径的 `scene_summary.json` 补齐 `warnings`/`degraded`（A3-4）。
  - 光学 LAI/Cab 反演改用 `ParallelError::tolerate()` 像元级容错（A3-5）。
  - `soilEmissivity: null` 不再误判为显式覆盖（A3-8）；热红外/反演/同化波长合法范围统一为 `3.0–20.0 μm`（A3-10）；同化像元异常回退同步清理控制量与通量（A3-12）。
- **实测否决项（A9-1）**：复核发现 `VoxelEB` 开 MOST 时 50 次迭代处 `1/L` 在傍晚 H 过零时可能瞬时满足 `stabilityConverged` 但仍有数千体元未闭合（实测 `crop` 节点 32 有 5623 个未闭合状态），且括号法内循环满 40 次时温度可能仍在快速收敛（`crop-hapke` 节点 36 在第 124 次闭合）。若按静态审阅建议提前截断会导致 `crop` 退化为退出码 2，因此保留原有括号法逻辑并在 `voxeleb/command.cpp` 补注原因。
- **验证**：引擎及全部 50 个着色器重建通过（`sha256 93d1c2db`）；最小回归（含 `crop`、`crop-hapke`、`urban`、`modis`、`facetrt`、`faceteb` 及全部 15 个像元 CPU/GPU/故障注入算例）与基线一致、`--facet-checks` 16 项通过、关键 `--voxel-checks` 5 项通过、12 个 C++ 单元测试/核检查全部退出码 0。

### 健壮性第二批：出错降级而不中止、用户数据不丢（2026-12-14）

依据 12-11 逐文件审阅的复核结果（同日上午已完成的第一批：VoxelEB 流体切片写盘、CPU 光追非有限像元、A-buffer 扩层、异质体元回退、海平面气压兜底、城市 8 组分温度校验、Python 桥接异步化、影像任务无输出看门狗等，本节不再重复）。原则：中间出错也给结果并标注；产品写失败如实计入。

- **FacetEB 中文路径（A1-1）**：运行索引、后端切换原因、影像警告等写进 JSON 前由本地代码页转 UTF-8，`dump` 统一用替换式错误处理，不再因编码抛 `type_error.316` 整次失败。核对：工程与输出放在中文目录、命令行运行并在第 2 时次注入能量 GPU 故障，`faceteb_run.json` 正常写出，`input` 为正确的中文 UTF-8。
- **FacetEB 节点时间重名（A1-5）**：时间标签只到分钟，重复时追加 `_n<节点号>` 并写 warning，不再互相覆盖；服务端 `FACET_STEP` 解析同步接受该后缀。
- **FacetEB CPU 叶片求根失败（A2-3）**：单个面元生理/叶温求根抛错时该面元降级（沿用上轮气孔阻抗，无则闭气孔；叶温保持），不再中止整次运行；节点 warning 与 `solverDiagnostics.leafSolveFailures` 记数。求根成功的面元不变。
- **FacetRT 光谱校验（A1-4）**：校验期望值与着色器同为 `max(0, ·)`，表观反射率 > 1 不再误报 mismatch。
- **统计锥缓坡（A4-1）**：坡度 ≤ 7.5° 时单源核 `px_coneScatterTerms` 的三处 0/0 退回平地等价值（CPU/GPU 同一份源码），热红外与反射率不再为 NaN / 只剩天空项；`thermal_view` 遇非有限权重计数并写 warning。核对：β≈2.9°、5.7° 的锥群 CPU/GPU 结果与平地一致，63° 锥群不变。
- **PixelEB 起转（A11-1、A11-5）**：起转期某时次强迫无效时该像元保持状态（土壤记忆持平推进）跳过该时次，不再永久退出；只有过境时次无效才记失败，跳过数汇总 warning（CPU、GPU、GPU 气象前置三条路径一致）。过境前没有可用整点时降级为 0 个起转节点继续并写 warning，不再整次中止。
- **网格强迫时区（A11-3）**：网格 NetCDF 也应用 `time.utcOffsetHours`（与站点源同语义）；时间单位自带时区时以其为准并提示。偏移为 0 时不变。站点源 seaLevel 气压的降级提示改为准确措辞（A11-2）。
- **RayTracing（A8-2、A8-3、A8-4）**：`albedo.txt` 写不出计入输出失败（退出码 1，其余产品照常）；`auto`/`gpu` 在设备初始化或资源创建阶段失败时改用 CPU 软件 Vulkan（lavapipe）重试一次并标注 `fallback`；原生 CPU 路径逐样本丢弃非有限样本（与 GPU 一致）。
- **VoxelEB（A9-5）**：`result_statistics.txt` 写不出计入产品失败，不再静默退出码 0。
- **影像运行不再自动清理（B2-1）**：影像运行目录就是用户最终产品，默认不再按 30 次 / 50 GB 删除；需要时设 `STREAM_STUDIO_IMAGE_RUNS_PRUNE=1`。三维运行的清理只处理三维运行类型，不会误删同目录下的影像运行。
- **界面**：JSON 抽屉未应用的手工编辑不再被检查器修改静默覆盖，两边都改过时保存会让用户选以哪边为准（C1-1）；另存为不再误弹“放弃修改”、DEM 元数据失败不影响另存为、手工改的顶层字段（mode 等）随另存为保留（C1-3、C1-7、C1-8）；导入 OBJ 清空的温度/热红外框不再写成 0（C1-6）；新建介质、水面缺省位置计入场景偏移（C1-4）；中心投影传感器高度 ≤ 0 运行前拦截（C1-9）。
- **服务端**：另存为复制 `textures/`（B1-4）；非桌面模式 PowerShell 文件选择器中文路径不再乱码（B1-3）。
- 验证：引擎重建后最小回归全部 21 个算例与基线一致（含 GPU 对照与故障注入算例）、`--facet-checks` 16 项通过、像元单源核/能量/短波/雅可比检查 0 不一致、静态与 8 项单元检查通过（新增 C1-9、B2-1）。未单独构造算例验证：A1-5、A2-3、A11-1、A11-3、A11-5、A8-2/A8-3、A9-5 的故障路径（正常路径已由回归覆盖）。
### FacetRT / FacetEB 后端与性能（2026-12-12）

- `auto` 和显式 `gpu` 在 GPU 主求解不可用时都可回退原生 CPU；FacetEB 只有能量核不可用时保留 GPU 辐射。受光、短波或能量迭代阶段遇到 GPU 故障，保留已完成时次，从失败阶段转 CPU，记录切换原因和节点。数值审计失败不当作设备故障。
- FacetEB 的 Vcmax、Ball–Berry 斜率、地表阻抗和土壤导热率敏感度新增 CPU 路径；不改变原有参数名和二进制布局。
- 两套引擎复用 Vulkan 传输缓冲；CPU 辐射度迭代仅在前后结果逐位相同时提前结束。FacetEB 的常规耦合迭代只回读显热、上传交换参数，街谷和审计另取温度；保留双精度求根和原收敛判据。集总热质量仍由 CPU 做能量平衡。
- 定向验证：`node tools/regression/run.mjs --cases=facetrt,faceteb` 和 `node tools/regression/run.mjs --facet-checks`，后者单独验证后端选择、故障恢复、审计及敏感度，不改基线。详见 [面元能量后端说明](faceteb-gpu-energy.md)。

### PixelRT / PixelEB 完整 GPU 版本（2026-12-11 起）

- 原来：像元模式的“Vulkan 加速”只做最后一步 Planck 合成（`thermal_observation.comp`），四组分权重等全部物理仍在 CPU，每个分块每个波段同步一次，实测比 128 线程 CPU 还慢（0.56 s 对 0.36 s）；服务端也从不传 `--backend`，界面运行一直是 CPU。
- 现在（第 1 阶段，PixelRT 成像与 PixelEB 的成像阶段）：
  - 逐像元物理写成 GLSL/C++ 单源核：`shared/shader/stream/pixel_canopy.h`（均质冠层：四组分比例、一次散射、hom3 节点辐射度、热红外多次散射、方向多次散射、局地坡面几何、土壤含水量发射率、Planck 与观测合成）、`pixel_structured.h`（垄行 row3 / 树冠 crown2 标准闭合与坡面局地坐标）。C++ 端 `physics/pixel_kernels.h` 实例化为 double（与原 canopy / radiosity / thermal_view / structured_canopy 逐位相同，`stream_pixel_kernel_check` 守住）与 Ad（同化自动微分，值与导数逐位相同）。
  - GPU：`shared/shader/stream/pixel_imaging.comp` + `shared/imaging/pixel_vulkan.{h,cpp}`（取代 ThermalVulkan，已删除）。四个管线（同一份源码以 `PX_KERNEL` 编译）：均质冠层、垄行 / 树冠（平地、单坡、DEM 面元）、城市（`pixel_urban.h`）、统计锥（`pixel_cones.h`），PixelRT 的全部像元路径都在 GPU 上成像（平地锥群、锥类超过 4 类时那几类像元留 CPU）。
  - 单源核按“每像元几何一次、每波段 / 每发射率只做材料相关的消元”组织：既省计算，也把重函数的调用点降到 1–2 处——否则驱动把它们全部内联，编译失败或长时间不返回（实测城市核 17 分钟、44 GB）。
  - 回退（健壮优先）：设备不可用、初始化失败、运行中途失败（本分块用 CPU 重做、其后全用 CPU）都回退 CPU；某个管线编译失败或超过 `STREAM_ENGINE_PIXEL_GPU_COMPILE_TIMEOUT`（缺省 180 s）只让那类像元交 CPU；`gpu` 写 warning，`auto` 写日志；`scene_summary.execution` 写实际后端（gpu / gpu+cpu / cpu）、`gpuPixels`、`gpuFallback`。故障注入 `STREAM_ENGINE_PIXEL_GPU_FAIL=<k>`（第 k 次渲染失败）、`STREAM_ENGINE_PIXEL_GPU_KERNEL_FAIL=<k>`（第 k 个管线失败）。反演 / 同化运行仍全在 CPU（观测算子须与 CPU 重解一致）。
  - `auto`：CPU 预估成像时间 < 0.25 s 的小场景直接用 CPU（GPU 设备初始化约 0.2 s）。
  - 服务端：像元运行传 `--backend`（工程 `scene.computeBackend`，缺省 `auto`；环境变量 `STREAM_ENGINE_COMPUTE_BACKEND` 优先）。
- 验证：007 北京（18 万像元，4 光学 + MODIS B31）六个变体（均质、DEM 面元、垄行、树冠、城市、统计锥）全部 182182 个像元在 GPU 上成像，CPU/GPU counts 与掩膜完全相同；反射率最大差 ≤ 3.2e-5，亮温最大差 9.2e-5 K（垄行一个像元 3.7e-3 K，float 下条带情形分段边界）。逐像元成像耗时（CPU 128 线程 → GPU）：均质 0.064 → 0.026 s，统计锥 0.880 → 0.126 s，垄行 0.101 → 0.027 s。单源核 double 实例化与原 C++ 实现逐位相同（均质、垄行 / 树冠、城市、统计锥）。
- 回归新增 `pixelrt`、`pixelrt-rows`、`pixelrt-urban`、`pixelrt-cones`（CPU，进基线）与对应的 `-gpu` 算例（与同次 CPU 逐像元比较，不进基线）。
- 第 2 阶段（PixelEB 能量平衡，2026-12-12；按用户决定用单精度——全 double 版在本机 RTX PRO 6000（FP64 = FP32/64）上比 128 线程 CPU 慢约 25 倍）：
  - 单源核 `shared/shader/stream/pixel_energy.h`：四组分能量平衡（Raupach / SCOPE 阻抗网络、kB⁻¹ 三方案、Farquhar + Ball–Berry 自洽、hom3 长波、direct / surface（7 h 卷积）/ depth（3 m 土柱）土壤热、冰雪上限、温度–阵风–1/L 联合迭代 + 1/L 括号法 + 有界 LM 联合后备）与城市 8 组分迭代（DOE-2 屋面 / 墙面、Masson 街谷风、路面对数律 + Kanda kB⁻¹、街道树叶片路径）。C++ double 实例化与 `solveEnergyNode` 逐位相同（`stream_pixel_energy_check`，20 万节点 0 不一致），城市与 `solveUrbanEnergyNode` 差 ≤ 5e-11 K。CPU 回退仍是原实现，结果逐位不变。
  - GPU：`pixel_energy.comp`（四组分）、`pixel_urban_energy.comp`（城市）+ `pixeleb/energy_gpu.{h,cpp}`。状态（组分温度、1/L、阵风显热、7 h 历史、3 m 土柱）留在 GPU 缓冲里跨时次推进；每个时次 CPU 做强迫插值、SPA 与短波准备并打包，GPU 一次求解。四组分分两遍：第一遍迭代 20 次仍未闭合的像元推迟到第二遍集中算，长尾像元不再拖住整个 warp。垄行 / 树冠 / 统计锥的长波用 4×5 线性算子（CPU 按单位输入逐列求出），城市用 8×7 算子、围护结构与街道热通量用 G = A + B·T（都对输入线性，只差舍入）；城市热状态的提交（围护结构剖面、街道热历史）在 CPU。
  - 精度（单精度对 CPU double）：收敛标志一致 99.96%；组分温度 |ΔT| 中位数 2e-5 K、p99 0.007 K、p99.9 0.02 K；约十万分之五的像元差 > 1 K（低风近中性的长尾像元在 float 下落到另一个根）。MODIS 北京实例：counts 与掩膜相同，组分温度均值差约 1e-3 K、p99.9 0.13 K；城市 8 组分最大差 6.4e-4 K。
  - 速度：每时次 100 万像元，CPU 128 线程 0.40 s，GPU 0.23 s。`auto`：CPU 预估（约 51 µs·像元·时次 / 线程数）> 1.5 s 才用 GPU；`gpu` 总是尝试。
  - 回退：设备不可用、小场景（auto）用 CPU；运行中失败（故障注入 `STREAM_ENGINE_PIXEL_EB_GPU_FAIL=<k>`）整次改用 CPU 重算，产品与 CPU 逐位相同；开启同化时能量平衡走 CPU。`scene_summary.execution` 增加 `energyBalance`（gpu / gpu+cpu / cpu）、`energyBalanceGpuPixels`、`energyBalanceDevice`、`energyBalanceGpuFallback`。调参：`STREAM_ENGINE_PIXEL_EB_GPU_DEFER`（第一遍迭代门限，缺省 20）、`STREAM_ENGINE_PIXEL_EB_GPU_BATCH`（每次 dispatch 的像元数上限）。
  - 界面：像元工作区“计算范围”组新增“计算设备”（自动 / GPU / CPU，缺省自动），写入 `scene.computeBackend`。
  - 回归新增 `modis-urban`、`modis-cones`（CPU，进基线）与 `modis-gpu`、`modis-urban-gpu`、`modis-cones-gpu`（与同次 CPU 按统计判据比较：温度差 > 0.05 K 的像元 ≤ 1%、p99.9 ≤ 0.5 K，通量差 > 1 W m⁻² + 0.1% 的像元 ≤ 1%）。已有算例的基线结果不变。
- 第 3 阶段（EB 前置计算，2026-12-12）：逐光谱组的短波吸收（均质 hom3、垄行 / 树冠、统计锥 13 面元群与互易交换）写成单源核 `shared/shader/stream/pixel_shortwave.h`（C++ double 实例化与 shortwaveComponents / structuredShortwaveComponents / coneShortwave 逐位相同，`stream_pixel_shortwave_check`），GPU 像元在能量平衡核之前由 `pixel_energy_prep.comp` 求出；光谱、节点与锥形表常驻 GPU，CPU 只给每个时次的标量。统计锥的与太阳无关的几何按锥形缓存（逐位不变，CPU 回退也快了约 40%）。007（18 万像元、4 个时次）统计锥 EB：CPU 2.5 s → GPU 0.8 s（准备 3.9 → 0.43 s）；精度与第 2 阶段相同（组分温度均值差 ≤ 3e-3 K）。
- 统计锥的长波 4×5 算子与土壤面积比也由 GPU 前置核求（与 CPU 算子相对差 ≤ 1.2e-15），GPU 像元的 CPU 准备不再建面元群：007 统计锥 EB 2.5 s（CPU）→ 0.56 s（GPU）。
- 大场景分块：GPU 能量平衡按块存放像元（每块的缓冲不超过一个存储缓冲上限，约 1142 万像元一块），按块绑定后 dispatch；强制分块与单块逐位相同（`STREAM_ENGINE_PIXEL_EB_GPU_CHUNK` 可设小块测试）。原来超过一块时整景回退 CPU。
- 一个关系只留一份实现：冠层四组分比例 / 反射率、hom3 节点辐射度（吸收、热红外散射、方向多次散射、长波）、热红外权重、能量平衡的短波组分吸收（均质 / 垄行 / 树冠，含同化的自动微分版本）、垄行 / 树冠全部闭合、城市光学与热红外、统计锥地形的热红外权重与反射率，CPU 都改为调用 GPU 用的同一份单源核，原 C++ 实现删除（约 2300 行）。CPU 结果逐位不变：对照程序按删除前记录的输出指纹核对（`tests/stream/data/*.reference`，含自动微分的全部导数），同化雅可比检查、TiRT 对照与回归全部通过。
- 统计锥：一个地物类最多 16 种锥形（超过时该类按无锥处理并报告原因；GPU 仍按每类 4 种，超过 4 种的类在 CPU 上算）。
- 能量平衡同样只留一份实现：四组分求解（含垄行 / 树冠的 row3 / crown2 长波、统计锥的线性长波）、同化用的残差（double 与自动微分，含 Ball–Berry 的隐函数导数）、统计锥短波 / 长波合成、城市 8 组分迭代，CPU 都改为调用 GPU 用的单源核 `pixel_energy.h` / `pixel_shortwave.h`，原实现删除（约 1500 行）。CPU 结果逐位不变：对照程序指纹、同化雅可比检查、TiRT 对照、回归与 007 四种能量平衡场景的全部输出逐位相同；CPU 耗时不变或略快。
- 强迫步长短于约 18 min 时（7 h 土壤热历史超过 GPU 状态的 24 个），能量平衡直接用 CPU 并写明原因；原来 GPU 会截断历史而不报告。
- GPU 影子校验 `STREAM_PIXELEB_VALIDATE=1`（每个时次抽样 2 万个像元，同一份输入在 CPU 上用双精度单源核重解，比较组分温度、显热、潜热与收敛标志；同时给出 CPU 自身对 1 个单精度舍入的敏感度作参照）/ `=2`（再用 CPU 完整重算一遍比较过境时刻温度）。结果写日志与 `scene_summary.json` 的 `execution.energyBalanceGpuValidation`，超出验收线（收敛标志一致率 ≥ 99.5%，两侧收敛像元超 0.05 K 或 1 W m⁻² 的 ≤ 1%）写 warning。007 四种场景：一致率 ≥ 99.96%，超线 0.5–0.8%；长尾集中在约一半像元走括号法的时次，CPU 双精度自身对 1 ulp 扰动在该时次有同样的长尾。
- 回归加故障注入算例（成像 GPU 中途失败 → 改用 CPU；能量平衡 GPU 中途失败 → 整次 CPU 重算），两者都写 warning、结果与 CPU 相同；GPU 算例同时跑影子校验。
- SPA 的站心部分（按像元）改成 GLSL / C++ 单源核 `pixel_solar.h`，CPU 结果逐位不变；垄行 / 树冠的长波算子移到 GPU 前置核。
- 能量平衡的气象前置也在 GPU 上（方案步 6 完成）：强迫的空间加权与时间插值、高程订正、水平短波、太阳位置（SPA 站心部分）、直散分配、坡面短波都写成 GLSL / C++ 单源核 `pixel_meteo.h` / `pixel_solar.h`，CPU 回退调用同一份源码、结果逐位不变；每个时次 CPU 只上传逐格点的强迫与按时刻的天文量。GPU 反复读写的数据改放显存里可映射的部分（ReBAR），气象前置 66 ms → 1 ms 以内。007 场景（18 万像元 4 个时次）能量平衡：均质 1.33 s（CPU）→ 0.27 s（GPU），城市 1.35 → 0.38 s，统计锥 2.22 → 0.56 s；1000 万像元的单个时次 4.2 s → 0.76 s（约 5.5 倍，128 线程对 RTX PRO 6000）。能量平衡状态常驻显存，CPU 只读诊断与过境时次的温度。

### FacetRT / FacetEB 传感器成像迁入引擎：GPU 主路径 + 原生 CPU 回退（2026-12-11）

- 原来：面元引擎只算每个面元的受光/阴影状态，传感器影像由服务端 `server.mjs` 的 `writeRadiosityTiffForAngle`（Node worker 里单线程 JS 软件光栅）生成；FacetEB 每个节点都要写一份全部面元状态 `.facet_steps/energy_T=*.bin`（大场景每份数百 MB），并通过 `FACET_STEP`/`FACET_ACK` 握手等服务端出完图才继续。物理（Planck、大气查找表、天空、水面耀斑）在 JS 里又写了一遍。
- 现在：引擎在每个节点（FacetRT 为唯一节点）求解后自己逐视角成像，直接写 `SZA=…_f.tif` / `T=…_f.tif` 与 `result_statistics_facetrt|faceteb.csv`（与体元引擎同一个 `FileIO::writeTIFData`，文件名、波段名不变）。
  - GPU：`facetrt/shader/image.comp`、`faceteb/shader/image.comp`（主体 `shared/shader/histream/facet_image.glsl`），硬件光线查询求每个输出像元的最近面元与太阳阴影；`FacetrtVulkan::renderFacetImage`。
  - CPU 回退：`shared/physics/facet_image.cpp` 的 `CpuRenderer`（OpenMP + `raytracing/cpu_ray_bvh` 两级 BVH），不依赖 Vulkan。GPU 不可用、初始化失败或成像**中途失败**（任一视角/节点抛错）时，剩余影像改用 CPU 并写 warning（`faceteb_run.json` 的 `sensorImages.warnings`、运行日志），显式 `gpu` 也回退。测试钩子 `STREAM_ENGINE_FACET_IMAGE_GPU_FAIL=<k>` 让第 k 次 GPU 成像失败。
  - 逐像元物理与相机几何是 GLSL/C++ 单源核 `shared/shader/histream/facet_view_optics.h`（C++ 经 `shared/physics/facet_view_optics_cpp.h` 实例化），GPU 与 CPU 编译同一份源码；水面耀斑也只剩这一份（`water_brdf.glsl` 改为调用它，`server/water-optics.mjs` 已删除）。
  - 天空像元与大气校正改用引擎 `atmosphere_lut.h`（与体元引擎同一实现；新增 `atmosphereApplyCorrection`，`atmosphereCorrectOutputValue` 改为调用它）。
  - FacetRT 原生 CPU 后端（`runCpu`）补上逐波段光谱求解与受光/阴影状态（原来只有宽波段辐射度，GPU 不可用时每个波段的影像都是同一个宽波段值 W m-2 却标成反射率）。
  - FacetEB 不再写 `energy_T=*.bin`（只在逐节点握手、或该节点引擎没出成图时写，作为服务端旧出图的兜底），服务端不再握手；`STREAM_ENGINE_FACET_STEP_SYNC=1` 仍可用（工具脚本）。
  - 服务端：收到引擎 `FACET_IMAGE` 行即登记引擎影像、不再出图；引擎没写出影像时才用旧 JS 出图兜底（保留一个版本）。
- 与旧 JS 出图的对照（基线工程 `D:\cases\streamstudio\facet-image-baseline`，脚本在 `D:\cases\streamstudio\维护记录\20261211面元成像迁移方案`）：
  - 有效像元掩膜完全相同（主平面 61 视角、斜视 30°、大气校正、透视、FacetEB 3 节点反射/辐亮度与温度输出）。
  - 约 1–3% 的像元受光/阴影判定不同（叶片阴影边缘）：旧方法是太阳方向阴影光栅（有限分辨率 + 容差），新方法是每像元一条太阳阴影线。这些像元的值在受光值与阴影值之间互换；场景平均反射率差 ≤ 2e-3、10.5 µm 辐亮度平均差 ≤ 0.025 W m-2 sr-1 µm-1。
  - 透视投影的热红外天空像元：旧为经验方向天空（天顶发射率 0.72 插值到地平线），新为 2026-12-08 统一后的各向同性 Planck(T_sky)（与体元引擎相同；EB 的 T_sky = (L↓/σ)^¼）。光学天空像元不变。
  - GPU 与 CPU 成像逐像元：除掠射视角（VZA 60°）下约 0.01% 的受光/阴影翻转外完全相同。
  - 平静水面四引擎对照（`D:\cases\streamstudio\glint-4engines`）与 JS 版耀斑结果相同（见下一节表）。
- 回归：体元与 MODIS 算例逐位不变；`facetrt`、`faceteb` 算例的面元结果文件不变，只多了引擎写的 TIFF 与统计表；差异经用户确认后已用 `--update-baseline` 更新基线，全套 9 项通过。
- 背景土壤 Hapke 的影像改为按**真实观测方向**（原来不论观测方向都按天底视线，斜视影像没有热点与临边变化）：Hapke 公式（H 函数、核、限幅 BRF、热红外方向发射形状）移进单源核 `facet_view_optics.h`（`fvoHapke*`，`facetrtcore.cpp` 的同名函数改为转发，公式只有一份），成像时对 Hapke 背景面元把引擎的天底状态换算到该像元的观测方向：光学漫射部分乘 imageDiffuse_v/imageDiffuse_z、受光点光束换成 view 的 BRF；热红外漫射乘 beam_v/beam_z、发射换成 ε_v·B(T)。反照率表与求解共用（GPU 绑定 10）。求解（能量守恒）不变。
  - 验证（`frt-crop-hapke`，SZA 30°、SAA 135°，842 nm 主平面场景平均）：天底 0.1711 → 0.1711（不变）；热点 VZA 30° 太阳同侧 0.193 → 0.252；临边 ±75° 0.18–0.22 → 0.22–0.27；10.5 µm 辐亮度随角度降低 ≤0.5%（方向发射率）。GPU 与 CPU 逐像元一致（掠射下 0.01% 受光/阴影翻转除外）；FacetEB（`feb-maize-hapke`，3 节点 × 61 视角）GPU/CPU 相同。Hapke 关闭的工程逐位不变。

### 水面太阳耀斑：VoxelRT / VoxelEB / FacetRT / FacetEB 四引擎统一（2026-12-11）

- 问题：
  - VoxelEB（12-11 逐文件审阅 A7-1）：`surface_brdf.glsl` 的 `surfaceReflectanceWeight` 先判背景角度效应强度（缺省 1）就返回土壤 Hapke，水体 Cox–Munk 走不到；背景为水体时没有耀斑、反带土壤热点，热红外发射率也按土壤 Hapke。
  - VoxelRT：`compo.cpp` 的 VoxelRT 材质准备不建 waterSets，GPU 只有一个缺省占位项（brdfModel 0），JSON 工程里的水体一律按朗伯渲染、没有耀斑，并告警“unknown water property name”。
  - FacetRT / FacetEB：水面面元只有朗伯反射，没有耀斑与方向发射率。
  - 两个体元引擎的天空漫射都按“法线方向入射”取 Cox–Munk 权重，会在天底造出一块假“天空耀斑”。
- 修改（一套公式，四个引擎）：
  - `shared/shader/histream/water_brdf.glsl` 成为水面光学唯一的 GLSL 实现（菲涅耳、斜率方差、Cox–Munk 权重、方向反射率）；`surface_brdf.glsl` 里的重复实现删去，改为调用它。
  - 风速：能量平衡模式（VoxelEB、FacetEB）用逐节点气象风速；辐射传输模式（VoxelRT、FacetRT）没有气象，统一 2 m/s（GLSL `WATER_RT_WIND_SPEED`，C++ `kWaterRtWindSpeed`）；工程写了 `slopeVariance` 时以它为准。
  - 直射：Cox–Munk 权重（耀斑）；天空漫射与环境多次散射：方向反射率 mix(F(μv), R, diffuseFraction)；热红外：发射率 = 1 − 方向反射率 − τ。四个引擎同一组成。
  - VoxelEB：`surfaceReflectanceWeight` 先判水体；新增 `surfaceDiffuseReflectanceWeight`、`surfaceThermalEmissivityByType/ReflectanceByType`，`voxelrad_image.comp`、`voxelrad_diffuse_TIR_single.comp` 改用。
  - VoxelRT：`compo.cpp` 按材质表建立 waterSets；`voxelrad_image.comp`、`voxelrad_diffuse_single.comp` 的漫射权重改为方向反射率。
  - FacetRT / FacetEB：求解与表面状态仍按朗伯（能量守恒的半球反照率）；引擎读水面光学参数（`brdfModel`、`refractiveIndex`、`slopeVariance`、`diffuseFraction`，与 waterSet 同键同缺省）。成像时（同日迁入引擎，见上一节）对水面像元按该像元的观测方向换算：漫射部分乘 R_v/ρ，受光点直射改为 Cox–Munk 权重，发射改为 ε_v·B(T)（单源核 `facet_view_optics.h` 的 `fvoWaterImageValue`）。温度输出不做此换算。（当天先在服务端 JS 里实现过一版，迁移后已删除。）
  - `facetrtcore.cpp` 新增 `facetRtBandLight`，GPU 光谱、CPU 光谱与成像共用同一份波段光源与缩放（原来两处各写一遍）。
- 验证（001 crop 派生的平静水面：体元用水体背景，面元用覆盖全场的水面 OBJ；太阳 SZA 22.16°、SAA 178.55°；主平面扫描；脚本与结果在 `D:\cases\streamstudio\维护记录\20261211水面耀斑验证`，工程在 `D:\cases\streamstudio\glint-4engines`）：

  | 842 nm 场景平均反射率 | 太阳对侧 25° | 太阳对侧 20° | 天底 | 同侧 20° | 75° |
  |---|---|---|---|---|---|
  | VoxelRT（2 m/s） | 0.356 | 0.348 | 0.025 | 0.005 | 0.045 |
  | FacetRT（2 m/s） | 0.385 | 0.376 | 0.025 | 0.004 | 0.031 |
  | VoxelEB（气象风速） | 0.921 | 0.927 | 0.004 | 0.003 | 0.028 |
  | FacetEB（气象风速） | 0.922 | 0.927 | 0.004 | 0.003 | 0.028 |

  3.8 µm 亮温耀斑峰：VoxelRT 330.7 K / FacetRT 331.1 K，VoxelEB 353.9 K / FacetEB 353.9 K；10.5 µm 亮温天底到 75°：RT 294.27 → 287.3 K（两引擎差 ≤ 0.07 K），EB 299.98 → 296.1 K（差 ≤ 0.05 K）。RT 与 EB 之间的差别来自风速（耀斑宽窄）与水温（RT 用材质温度 295 K，EB 为能量平衡结果）。
- 影响面：只影响含水面的工程。内置示例没有水面，回归 4 个算例（crop、crop-hapke、urban、modis）逐位不变。

### 最小回归入口（2026-12-10）

- `tools/regression/run.mjs` 恢复为 `npm test`：静态检查（全部 JS 语法、服务端 import 的前端共享模块是否在 `electron-builder.yml` 的 `files` 里、`files` 条目是否存在）+ 4 个算例真实跑引擎（001 crop eVoxelEB、001 crop 的 Hapke 变体、003 urban_block eVoxelRT、005 MODIS EB）。
- 基线 `tools/regression/baseline.json` 记录退出码、产品文件内容摘要（JSON 去掉 `elapsedSeconds` 这类计时键）与 `scene_summary` 的 counts/temperature；数值变化会让比较失败，确认合理后用 `--update-baseline` 更新。`--static-only` 只跑静态检查，`--engine=` 可指定其它构建做对照。
- 输出写在 `.test/regression/`（已忽略），不污染 `tests/` 与用户工程。当前全套约 45 s。

### Hapke 土壤方向发射率 CPU 与 GPU 统一（2026-12-10）

- CPU `shared/imaging/physics/hapke.h`：半球平均由 180 段中点积分改为闭式（`E(b)=(2/(a²b²))[u²/2+(b−1)u+(1−b)ln(1+u)]`，`a=2/K`，`u=ab`），仍由二分反求 b 使半球平均等于地类发射率。
- GPU `shared/shader/histream/background_hapke.glsl`：不再用 `w=1−ε²` + 天底归一，改为同一闭式 + 二分 20 次反求 b，再按同一公式取方向发射率。三引擎（STREAM/FacetEB/VoxelEB）方向发射率现在同一算法。
- `scene.background.angularEffectStrength`（隐藏）缺省 0.5 → 1.0，与 STREAM 完全一致。显式写了 0.5 的旧工程保留原值。
- 数值影响（001 crop，背景改 Hapke、其余不变，与 2.3.1 引擎对照）：10.5 µm 方向亮温平均 +0.026 K、最大 +0.355 K；地面 24 个时次中节点 35 出现 87/3476 个单元未收敛（`non_converged`，结果照常写出）。只影响使用 Hapke 背景的工程；内置 001/003 示例写的是 `heterogeneityEnabled: false`（constant），逐位不变。
- 校验：`stream_audit_numeric_check` 新增 Hapke 锚定检查（闭式 = 目标、与中点法差 <2e-5、天底 0.955 → 0.9662）；引擎重建，4 个回归算例通过并更新基线。

### 分裂窗 Python 发射率改用引擎四组分（2026-12-10）

- `inv.split_window`：给土壤/叶片发射率 + LAI 时，改用引擎同一套 TiRT 四组分热权重（`streaminv.rt.hom.component_emissivities`，顺序 soilSun/soilShade/leafSun/leafShade），不再用 LS4T 的 `exp(−G·LAI/cosθ)` 近似。
- 新增可选输入 `sza`、`saa`、`vaa` 与参数 `hotspot`（缺省 0.2，与引擎 `inversion.tirt.hotspot` 相同）；`scatteringFactor` 参数停用（旧请求里多出的键被忽略）。
- 缺太阳几何时无法按四组分计算，按常数发射率并写 `degraded: emissivity-geometry-default`（不再静默换用第二套公式）。
- 数值示例：LAI=2、sza=30°、vza=20°、相对方位 20°、土壤 0.955、叶片 0.975、hotspot 0.2 时，有效发射率 0.9908（原 LS4T 混合像元约 0.968），LST 相应偏低约 1–2 K。
- 校验：合成 4×4 栅格端到端跑通（exit 0，`emissivitySource` 为 TiRT 四组分，只报水汽缺省降级），产物 `lst.tif`/`emissivity.tif`/`quality.tif` 正常。

### 三组分 / 顺带 LST 发射率统一到四组分，MSG 云掩膜不再静默全晴（2026-12-14）

- `inv.lsct3`（`observationType=lst`，E1-1）：表观辐射 `B(LST)·ε_eff` 的 ε_eff 改为同一组 TiRT 四组分权重之和（`streaminv/lsct3_staged.py` `build_view`），删掉 LS4T 半球覆盖度近似（`fvc=1−exp(−0.825·LAI·0.5)` + 5% 散射、上限 0.995）。原先两套关系不自洽，等温像元反演偏冷（LAI 1.5 天底 Σw 0.9882 vs 旧 ε 0.9654）。校验：11×11 合成双视角等温 305 K，49 个窗口四项终解与输入差 ≤ 0.0015 K（余量来自阳照−阴影温差开区间的 0.001 K 内缩）；同一数据按旧 ε 混合土壤 −1.66 K、植被 −1.51 K、阴影土壤 −2.17 K。`brightness_temperature` 输入不受影响。
- `sensors.read` 顺带分裂窗 LST（E1-9）：发射率改走 `inv.split_window` 的同一实现（`streamcore.tasks.inversion.split_window_emissivity`，两任务共用 `hotspot`、`defaultEmissivityShort/Long` 参数定义），不再调用 `streaminv.lst.retrieve_dual_channel_lst` 的 LS4T 旧发射率。太阳几何从数据对象或 LST 辅助文件的可选波段 `solar_zenith_deg`/`solar_azimuth_deg`/`view_azimuth_deg`（或 `sza`/`saa`/`vaa`）取；缺时按常数并写 `degraded: emissivity-geometry-default`。另写出 `emissivity.tif`。校验：合成 MODIS 景与 `inv.split_window` 同数据结果逐位相同；与旧口径比发射率 +0.007…+0.022、LST −0.6…−1.8 K。
- `streaminv.lst.retrieve_dual_channel_lst` / `effective_emissivity` 仍保留：它们是同步来的 LS4T 批处理 API（`dual_thermal.produce_sensor_lst`、`aatsr_lst`、`slstr_lst`、`msg_lst` 等，由 cases 调用），这些数据对象不带太阳几何，无法改用四组分；StreamStudio 任务路径已不再用它们。
- `sensors.read` 顺带 LST 出错（E1-8，系数文件坏、数组不匹配等）只降级 `lst-failed`，观测 `observation.tif` 照常完成，半途写出的 LST 产品不登记。
- MSG 原始输入（E2-6，`streamsensors/msg/msg_data.py`，同步映射表登记为有意修改 `ls4t-fix-5*`）：`read_native_product` 新增可选 `cloud_mask_file`（逐时次云掩膜，`clm` 波段按 EUMETSAT CLM 编码 2=云、3=未处理；其他波段非 0 为云），`sensors.read` 新增参数 `cloudMask` 传入。没有时按 BT10.8 < 250 K 粗判冷云（Saunders & Kriebel 1988 / MOD35 的粗温度检验），并发出告警，`sensors.read` 记为 `degraded: cloud-mask-threshold`；静态文件里的 `cloud_mask` 只作附加剔除。暖低云、薄卷云检不出，极寒晴空可能被误判为云。
