# 三维场景驱动的多尺度反演（VoxelRT / VoxelEB 主线）

2026-12-16 起。状态：阶段 A（光学：LAI、Cab、土壤含水量）、阶段 B-LSCT（热红外组分温度，VoxelRT）、阶段 B-EB（热红外 + VoxelEB 能量平衡：土壤含水量、强迫偏差、Vcmax）与分块均已实现，并通过 OSSE。界面暂不显示，入口为命令行与服务端接口。设计依据见 `C:\work\streamsim\streamstudio-scene-driven-multiscale-retrieval-design-2026-12-16.md`（第二版）。

实现（`server/scene-retrieval/`）：

| 文件 | 内容 |
|---|---|
| `csm.mjs` | 场景底座 CSM 读写、校验、补正方形、合成场景（OSSE） |
| `voxel-scene.mjs` | CSM → 体元工程（栅格驱动湍流冠层）、投影算子（单元 → 逐列栅格） |
| `engine.mjs` | 一次体元正向（运行时场景 + stream-engine + 读影像） |
| `observation.mjs` | 观测读取、PSF 聚合算子、单元影响区、着色 |
| `retrieval.mjs` | 阶段 A（光学）与产品 |
| `thermal.mjs` | 阶段 B-LSCT（热红外组分温度）与产品 |
| `eb.mjs` | 阶段 B-EB（VoxelEB 能量平衡）与产品 |
| `pixel-initial.mjs` | 阶段 0：PixelRT 像元 LAI（对照、可选初值、降级产品） |
| `tiles.mjs` | 分块与拼接 |
| `index.mjs` | 入口（业务运行、OSSE） |

另有 `server/float-tiff.mjs`（GeoTIFF 读写，回归工具共用）、命令行 `tools/scene-retrieval.mjs`、服务端 `/api/retrieval/*`（`server.mjs`）。用到的引擎能力：三维栅格参数 `scene.lai / vegetationHeight / vegetationBase / soilMoisture`（2026-12-15），以及本次新增的 VoxelRT 逐列叶片参数 `scene.cab / car / anth / cw / cdm / leafN` 与逐列组分温度 `scene.componentTemperatures`（见 `docs/release-next-draft.md`）。

## 1. 做什么

输入**场景底座 CSM**（冠层高度、类别、对象编号栅格）和若干景**观测影像**（多光谱/高光谱地表反射率、热红外亮温，任意分辨率），以体元引擎为正向模型反演：

| 阶段 | 正向模型 | 支撑单元 | 反演量 |
|---|---|---|---|
| 0 像元（对照与降级） | PixelRT（现有光学 LAI 反演） | 观测像元 | 像元 LAI（`pixel/initial_lai_pixelrt.tif`）；体元阶段整体失败时作为 pixel-only 产品 |
| A 光学 | VoxelRT | 对象（单木/地块）、植被斑块、土壤斑块 | LAI；Cab（`cab: true`）；土壤表层含水量（经 BSM 逐列土壤光谱） |
| B-LSCT 热红外（推荐） | VoxelRT（逐列组分温度） | 同上 | 阳/阴叶片温度（逐对象/斑块）、阳/阴土壤温度（逐土壤斑块） |
| B-EB 热红外（备选） | VoxelEB（能量平衡，需气象） | 土壤斑块 + 全场 | 土壤含水量、气温偏差 ΔTa、风速倍率、Vcmax 倍率 |

同一结果同时给出**一维**（CSM 网格逐像元、观测网格等效 LAI）与**三维**（逐体元 LAD、逐体元阳/阴叶温）产品，以及可重跑的体元工程 `analysis-project/`。三维场是对象/斑块状态经投影算子展开的结果，**不是逐体元独立反演**。

## 2. 用法

```
node tools/scene-retrieval.mjs run  <retrieval.json> [--out <dir>] [--backend gpu|cpu|auto]
node tools/scene-retrieval.mjs osse <osse.json>      [--out <dir>] [--backend gpu|cpu|auto]
```

服务端：`POST /api/retrieval/start { configPath }`、`POST /api/retrieval/osse { configPath }`、`GET /api/retrieval/status`、`POST /api/retrieval/stop`。与 `/api/run`、`/api/inversion3d` 互斥。

示例：`tests/013-scene-retrieval/`——`crop-plots`（业务格式输入）、`osse-crop`、`osse-crop-thermal`、`osse-crop-eb`、`osse-tree`。

### 2.1 场景底座 `csm.json`

```json
{
  "version": 1,
  "grid": { "resolution": 0.5, "epsg": 32650 },
  "rasters": { "chm": "chm.tif", "class": "class.tif", "instance": "instance_id.tif", "dtm": "dtm.tif" },
  "classMap": {
    "0": { "name": "soil", "kind": "soil" },
    "1": { "name": "maize", "kind": "crop", "spectralName": "maize_leaf", "canopyName": "maize_crop_canopy", "materialName": "leaf_c4", "laiPrior": 3.0 },
    "2": { "name": "poplar", "kind": "tree", "spectralName": "broadleaf_tree_leaf", "canopyName": "tree_leaf_canopy", "crownRatio": 0.6 }
  },
  "objects": "objects.json",
  "background": { "patch": 5 }
}
```

- 栅格北上、同尺寸；尺寸与地理参考取自 `chm.tif`。`instance` 的 0 = 不属于对象。缺 `class` 时 CHM > 0 按第一个植被类别；缺 `instance` 时没有对象（全部按斑块）。
- `kind`：`tree` / `crop` / `grass` / `soil`。每类可给 `laiPrior`、`laiPriorSigmaLn`、`laiObjectTauLn`、`cabPrior`、`cabPriorSigmaLn`、`cabObjectTauLn`、`crownRatio`（冠底 = 树高 × (1 − crownRatio)），缺省见 `CLASS_KIND_DEFAULTS`（`voxel-scene.mjs`）；Cab 先验缺省取该类叶片光谱的 Cab。`spectralName` / `canopyName` / `materialName` / `thermalName` 引用基础工程的叶片光谱、湍流冠层、叶片材质、温度。
- `objects.json`：`[{ "id": 1, "class": 2, "height": 12.5, "confidence": 0.9, "segmentation": "ok" | "merged" | "fragment", "name": "..." }]`，可省略。

### 2.2 反演配置 `retrieval.json`

```json
{
  "csm": "csm/csm.json",
  "baseProject": "../001-maize/crop_gpp_npp/project.json",
  "observations": [
    { "name": "s2", "image": "obs/s2_l2a.tif", "bands": [490, 560, 665, 705, 740, 783, 842, 865, 1610],
      "relativeSigma": 0.03, "psf": { "type": "box" }, "view": { "vza": 0, "vaa": 0 }, "sun": { "zenith": 32, "azimuth": 150 } },
    { "name": "uav-tir", "image": "obs/uav_tir.tif", "bands": [10500], "sigma": [0.3] }
  ],
  "support": "object", "voxel": 0.5, "patch": 5, "soilPatch": 10, "collisionOrders": 3, "cab": true,
  "thermalMode": "lsct", "eb": { "node": 24, "spinupNodes": 4 },
  "tile": { "size": 160, "buffer": 20 },
  "maxIterations": 8, "maxRuns": 120, "backend": "gpu", "outputDir": "retrieval-out"
}
```

- `baseProject`：提供光谱、冠层、材质、温度、气象与光照的三维工程（背景土壤是 BSM 光谱时才反演土壤含水量）。
- 观测：光学为 TOC 地表反射率，热红外为亮温 K；波段 nm（≤ 50 视为 µm）；`sigma`（每波段 1σ）或 `relativeSigma`（光学缺省 2%，下限 0.005；热红外缺省 0.5 K = `LSCT_DEFAULTS.sigmaBrightnessK`）；`psf.type` 为 `box`（缺省）或 `gaussian`（`fwhm` m）；影像带地理参考时按 CSM 对齐，否则用 `pixelSize` 与 `origin`（观测左上角相对 CSM 左上角的东、南偏移 m）。PSF 支撑须整个落在场景内（分块时落在块的可用区内）的观测像元才使用。
- `support`：`object`（缺省）或 `pixel`（忽略对象，全部按 `patch` m 斑块）。`cab: true` 反演 Cab。
- `thermalMode`：`lsct`（缺省）、`eb`、`both`；`eb.node` 为过境节点（气象行号），`eb.spinupNodes` 为前置节点数。`thermal: false` 关闭热红外阶段。
- **高覆盖作物的单角度案例建议**：固定 Cab、土壤参数，采用 `"cab": false, "soil": false, "thermalMode": "lsct", "thermalComponents": "canopy"`。每个对象/斑块只估一个 LAI 和一个有效冠温（正演给阳、阴叶片同一温度；固定土温，先验可用 `thermalPrior.leafCanopy` 等配置），输出 `pixel/canopy_temperature.tif`，两波段为有效冠温和 1σ。它不是单独的日照/阴影温度，不建议用于裸土主导窗口。省略 `thermalComponents` 仍使用四组分兼容路径。
- `stage0`（缺省 true）：先跑 PixelRT 像元 LAI；`stage0Initial: true` 时用它（除以像元植被覆盖度后）作 LAI 初值。缺省不作初值：像元引擎是均质冠层与地类缺省叶片参数，合成作物地块上冠层内 LAI 系统偏高（真值 1.42 的地块给 2.49），不比类别先验好。
- `profile`：冠层内 LAD 垂直剖面，`{ "type": "beta", "a": 3, "b": 2 }` 写成引擎 `scene.lai.profile = beta`（`profileA`、`profileB`）；缺省 uniform（列内均匀）。引擎另有 `scale`（保留 OBJ 冠形只缩放总量），用于 OBJ 实例冠层。
- 配准：观测与 CSM 使用同一米制投影、北上方格；坐标系不同请先重投影。不支持拿斜视相机影像和北上网格逐像元硬对齐（准天底容差为 1°）。斜视只可显式用 `comparison: "window-mean"` 做近似全窗均值比较：一个 `box` 像元覆盖整个正方形模拟域、局部原点为 `[0, 0]`、禁用分块。该近似不是地面足迹重投影。`box` 按交叠面积加权；波段按波长对应引擎输出，不要求输入升序。
- `tile`：缺省按 160 m 核心区分块；推荐缓冲还考虑冠高、阴影/斜视位移与 PSF，手动指定不足会告警；`tile.enabled: false` 关闭。分块失败不抹掉已有局部产品，像元回退留在各块目录，不混入体元拼图。
- 正演次数上限：`maxRuns`（光学，缺省 80）、`thermalMaxRuns`（组分温度）、`eb.maxRuns`（能量平衡）均为单块、单阶段的硬上限。光学始终以及后两阶段在显式设置上限时关闭设备丢失自动重试。预算不足时保留最近有效结果；没有该状态对应的可用雅可比时，σ/DFS 不输出。
- `method`：反演方法。`surrogate`（**推荐，缺省**）= 可微神经代理 + 引擎校正（3.7 节），**只用代理，不跑有限差分**（代理雅可比核对超限时仍用它给后验并标 QA `surrogate-jacobian-unverified`；代理无法建立时输出代理阶段最低代价状态、不报告后验）；`surrogate-fd` = 代理不可用或核对不过时以代理解为起点用有限差分精修（备选）；`fd` = 着色有限差分 LM（能量平衡阶段为混合雅可比 LM，备选）。`eb.method` 可单独指定能量平衡阶段。`surrogate` 对象覆盖代理设置（`designRuns`、`members`、`hidden`、`steps`、`trustRegion`、`checkLimit` 等，见 `server/scene-retrieval/surrogate.mjs` 的 `SURROGATE_DEFAULTS`）。代理不可用时自动回退到 `fd`，`retrieval.json` 的 `method` 与 `surrogate` 记录实际所用方法、留出检验与雅可比核对结果。
- 命令行 `run` 退出码：`0` 完成，`3` 已有产品但降级，`2` 失败，`130` 取消；最终状态与各阶段结果见 `retrieval.json`。OSSE 另外检查请求的热红外阶段是否有结果、后验与残差，LSCT 还核对线性模型与引擎。通过不等同于 VoxelEB 全局参数真值恢复。
- Beta 剖面随分析工程保存。当前均匀剖面的 `voxel/lad.bin` 不能表达 Beta 垂直分布，因此 Beta 案例不发布该 LAD 文件（逐列 LAI 仍发布）。

### 2.3 OSSE 配置

```json
{ "scene": "crop", "sceneOptions": { "plotsX": 3, "plotsY": 3, "plotSize": 20, "gap": 2, "resolution": 0.5 },
  "baseProject": "...", "truth": { "laiSpreadLn": 0.35, "soilMoisture": 0.18 },
  "observation": { "pixelSize": 10, "relativeSigma": 0.02, "thermal": { "bands": [10500], "pixelSize": 2, "sigmaK": 0.3 } },
  "cab": true, "thermalMode": "lsct", "seed": 3, "outputDir": "out" }
```

`scene: "tree"` 时 `sceneOptions` 为 `{ size, count, resolution, seed, heightRange, radiusRange, crownRatio }`。真值：LAI = 类别先验 × exp(N(0, laiSpreadLn²))；Cab = 叶片光谱 Cab × exp(N(0, cabSpreadLn²))（缺省 0.25）；组分温度 = 先验 + 全场偏移 + 逐对象叶温扰动（`leafTemperatureSpreadK` 缺省 2 K、`soilTemperatureSpreadK` 3 K）；`thermalMode: "eb"` 时热红外真值由 VoxelEB 生成（`airTemperatureOffset` 1 K、`windScale` 1.25、`vcmaxScale` 1.3）。OSSE 同时写出业务格式输入（`csm/`、`observation*.tif`、`retrieval-config.json`），可直接用 `run` 复现。结果 `osse.json`。

## 3. 方法

### 3.1 正向几何：栅格驱动的湍流冠层

- 每个对象一个湍流植被长方体（对象列的包围盒 × [最低冠底, 最高冠顶]），不属于对象的植被列按 16 × 16 列分块；叶面积、叶片参数、组分温度由逐列栅格决定。投影算子 = 单元值按 CSM 归属写逐列栅格。
- 只按包围盒放冠层：覆盖全场、高到树顶的长方体让空体元代理面挤满 BVH（100 m 林分 0.5 m 体元单次 85 s → 6.5 s，结果逐位不变）。
- 方向约定（合成地块核对）：体元 x 轴指北、z 轴指东，平行投影影像北上、与 CSM 逐像元对齐；引擎无地理参考的逐列栅格读法（`surface_raster.h` 情形 B）相对地理方向转置，由 `columnToCsmIndex` 换算。
- 计算域一律正方形（`padCsmToSquare` 在东、南补裸土）：长方形域的平行投影相机按包围球拟合，场景只占影像中部且两轴比例不同。
- 体元引擎确定性：同一输入两次运行逐位相同；改一个地块的 LAI，远处像元的变化 ≤ 2e-5。

### 3.2 阶段 A：光学

- 状态：ln LAI（0.05–10）、ln Cab（5–100 µg cm⁻²）、ln θ（0.03–min(0.6, 背景土壤饱和含水量)）。
- 层次先验：同类别同参数的单元 x_u = μ_c + δ_u，μ_c ~ N(m_c, σ_c²)，δ_u ~ N(0, τ_c²)；积分掉 μ_c 得 B = τ²I + σ²11ᵀ，B⁻¹ 由 Sherman–Morrison 解析给出。观测弱的单元回落到同类均值。
- 雅可比：着色有限差分。单元影响区 = 其像元按“阴影 + 斜视位移 + 2 个体元”膨胀后与 PSF 支撑相交的观测行；影响区不相交的同参数单元同色、一次运行同时扰动。运行次数 = 各参数颜色数之和，与单元数无关。每次求雅可比后做一次随机符号全体扰动核对串扰（> 10% 时膨胀距离加倍、重新着色，QA 标 `jacobian-crosstalk`）。
- 土壤含水量量化：VoxelRT 逐列 BSM 光谱按 0.01 m³ m⁻³ 取变体行（`voxelrt/host_scene.cpp`），土壤值按 0.01 取整写栅格，差分步长取 3 个量化级（未处理前串扰 20%，处理后 3–9%）。
- 求解：Levenberg–Marquardt（连续两次拒绝且代价变化 < 0.5% 判为收敛），Laplace 后验，逐单元 DFS = 1 − (P B⁻¹)_uu。单块单元上限 2500。

### 3.3 阶段 B-LSCT：热红外组分温度（推荐）

- VoxelRT 的温度是给定量，热红外辐亮度对各组分 Planck 辐亮度 B(T_c) **严格线性**（发射 + 叶片/土壤间反射，天空项与温度无关）。B 空间雅可比是常数：每色、每组分一次运行（ΔT = 2 K）得到精确 ∂L/∂B_c；之后 Gauss–Newton 在线性模型上迭代，不再需要引擎；最后用估计值跑一次核对。
- 观测与模拟都在辐亮度空间比较（观测亮温 → 辐亮度，σ_L = σ_T·dB/dT；模拟细像元亮温 → 辐亮度后按 PSF 平均）。
- 先验：组分 × 类别分组的层次先验，σ = `LSCT_DEFAULTS.priorSdK`（5 K），τ = 2 K；均值取基础工程温度（`thermals`）或 `thermalPrior`。几何、LAI、Cab、土壤含水量取阶段 A 分析场。

### 3.4 阶段 B-EB：VoxelEB 能量平衡（备选）

- 状态：土壤斑块 ln θ（先验取阶段 A 估计与 σ，对角近似，σ 下限 0.1）、ΔTa（N(0, 1.5²) K）、ln 风速倍率（N(0, 0.3²)）、ln Vcmax 倍率（N(0, ln2²)，叶片材质全场同一）。强迫扰动通过改写气象文件副本（列 t Ta ea p u Rin Rli）。
- 雅可比（`eb.jacobian`）：缺省 `hybrid`——土壤斑块用 VoxelEB 引擎内热启动切线（`control.voxelSensitivity`：过境节点收敛后从收敛态热启动、两侧固定 24 次耦合迭代、中心差分影像 dBT/d ln θ；每个土壤颜色一组掩膜，**随同一次正向运行算出，不另运行**），全局参数（ΔTa、风速、Vcmax）用外部有限差分（每次从 spin-up 起点完整运行到过境节点，步长 ΔTa 1 K、ln 0.2）。全局参数不用引擎切线：引擎冻结稳定度（1/L、w*），与外部差分比气温、Vcmax 偏 10–40%，风速差一个量级。`external` = 全部外部有限差分（土壤步长 ln θ 0.15）。
- 注意：缺省 `soilResistance` 为常数时土壤水对表面温度几乎无敏感度（见 FacetEB/PixelEB 的同一结论），应使用 Sellers 阻抗（2.3.0 起 Soil 材质缺省）。

### 3.5 分块

CSM 切成“核心区 + 缓冲带”的正方形块，逐块反演；观测影像不裁剪、只平移原点，块的可用观测区为窗口内缩半个缓冲带（全图边界一侧不缩）。全图逐像元产品取各块核心区，对象按质心所在块取估计。块内产品、残差、体元与可重跑工程保留在 `tiles/tile-NNN/`。某块失败只缺该块产品。

### 3.6 健壮性

体元光学阶段整体失败时，有阶段 0 结果就降级输出像元 LAI（`status: degraded-pixel-only`）；背景运行失败才中止该阶段；热红外阶段失败只输出光学产品；雅可比某色组失败只把这些导数取 0、单元 QA 标 `jacobian-failed`，雅可比标为不完整（不据此报告后验）；试探步失败只拒绝该步；每接受一步原子写一次 `retrieval.json`（`partial: true`）；产品写出失败只记警告。神经代理留出检验不过、设计运行太少或预算不足时回退到有限差分路径（保留代理阶段已跑出的最低代价状态作初值）。

补成正方形的计算域：补齐带（东、南的假裸土）只为让相机成方形，观测的有效区限定在原始 CSM 范围（`validArea`），补齐带内的观测像元不参与比对；对象类别为非植被时 LAI 单元退回像元的植被类别（不会出现 σ = τ = 0 的发散先验）。

### 3.7 可微神经代理反演（推荐，`method: "surrogate"`）

StreamSim 神经代理的场景反演版本（纯 JS，服务端直接可用，不依赖 Python），光学阶段与能量平衡阶段共用 `surrogate.mjs`：

- **代理**：每景一个逐观测像元的 MLP 集成（线性旁路 + 两层 SiLU，缺省 3 成员 × 32 宽），输出该景全部波段。输入是可微特征：支撑区内平均 LAI、覆盖度 Σw(1 − e^{−kL})、可见土壤含水量 Σw e^{−kL} θ、平均含水量、覆盖加权 ln Cab、高度加权覆盖、邻域环（按阴影/斜视膨胀距离）覆盖与高度加权覆盖、Σw L²，以及全局状态（能量平衡阶段的 ΔTa、ln 风速、ln Vcmax）。特征对状态的导数解析给出，网络对特征的导数用前向模式自动微分，链式得到稀疏雅可比 ∂y/∂x。
- **训练**：背景运行 + `designRuns`（缺省 6）次分层设计运行（每单元在 ±√3·先验 sd 内分层、层序随机），每次运行的每个观测像元是一条样本；留出最后一次设计运行检验（R² 中位 ≥ 0.5 或 RMSE ≤ 观测 σ），不过则回退。之后每次引擎运行都加入样本在线增训。
- **求解**：代理 MAP + 引擎校正（与 `python/stream-sim` 路线 A 同一做法）：在当前引擎点用 y_引擎 − y_代理 修正代理，在信赖域内解修正后的 MAP（代理上 LM），再跑一次引擎核对；代价下降则接受（顶到边界且 ρ > 0.25 时信赖域加倍），否则减半，缩到下限判为收敛。
- **割线校正与本地增训**（2026-12-18）：引擎校正除常数偏差外加一阶项 C·(x − x_k)，C 由 x_k 附近已跑过的引擎运行拟合（逐观测行在代理雅可比非零列上做岭回归），使修正后的代理在当前点的梯度也贴合引擎；信赖域塌缩时在当前解周围加 4 次随机符号扰动运行（加权进训练集）后重置信赖域，最多 2 轮。邻域环特征分北/东/南/西四个象限（阴影方向性由网络学）；训练特征与试探点取引擎实际用到的状态（土壤含水量按 0.01 光谱量化级）。
- **后验**：最终雅可比 = 代理自动微分 + 割线校正；用一次不参与拟合的随机符号引擎扰动核对（|J·δ − Δy|_W / |Δy|_W ≤ 15%）。缺省只用代理：核对超限时仍用它给 Laplace 后验，QA 标 `surrogate-jacobian-unverified`（位 13；留出检验偏低标 `surrogate-low-skill`，位 14）。
- 局限：代理是固定几何下的参数响应面，每块、每阶段现训；邻域环是各向同性的，阴影方向性靠引擎校正吸收；引擎校正的不动点只有代理雅可比准确时才严格等于引擎 MAP（核对误差写进 `retrieval.json`）。

## 4. 产品

| 文件 | 内容 |
|---|---|
| `retrieval.json` | 状态、停止原因、运行次数、着色与串扰、χ²/m、逐单元估计（值、ln σ、±1σ 范围、先验、DFS、QA）、热红外/能量平衡阶段结果、迭代历史、警告；分块时为全图汇总 + 每块状态 |
| `pixel/lai.tif` | CSM 网格 4 波段：LAI、1σ、DFS、QA 位 |
| `pixel/cab.tif` | Cab、1σ、DFS（`cab: true`） |
| `pixel/soil_moisture.tif` | 含水量、1σ（光学） |
| `pixel/component_temperature.tif` | 8 波段：叶阳、叶阳 1σ、叶阴、叶阴 1σ、土阳、土阳 1σ、土阴、土阴 1σ（K） |
| `pixel/soil_moisture_eb.tif` | 能量平衡阶段的含水量、1σ |
| `pixel/initial_lai_pixelrt.tif` | 阶段 0 像元 LAI（观测网格） |
| `pixel/<观测>_lai_effective.tif` | 观测网格等效 LAI（像元内平均，含裸土 0） |
| `residuals/` | 光学：观测 − 分析与分析值；热红外：亮温残差 K（LSCT、EB 各一） |
| `objects_retrieved.geojson` | 每对象轮廓（凸包）与 LAI、Cab 的值、σ、范围、先验、DFS、QA |
| `voxel/lad.bin` + `.json` | 逐体元 LAD（x 下标（北）、z 下标（东）、y 下标、LAD） |
| `voxel/leaf_temperature.bin` + `.json` | 逐体元阳/阴叶片温度（与 lad.bin 同一体元集合） |
| `footprint/<观测>.bin` + `.json` | 热红外足迹（设计 V3）：每个观测像元对 (单元, 组分) 的权重 dL/dB（压缩稀疏行），附背景 L0、T0；L = L0 + Σ W·(B(T) − B(T0))，可直接用于外部线性反演/同化 |
| `analysis-project/project.json` + `rasters/` | VoxelRT 工程（反演后的 LAI、Cab、土壤含水量、组分温度逐列栅格），打开即可重跑任意传感器 |

QA 位：0 `prior-dominated`（DFS < 0.2）、1 `at-bound`、2 `degraded-forward`、3 `not-converged`、4 `misregistration`、5 `segmentation-low`、6 `unseen`、7 `model-discrepancy-high`、8 `footprint-stale`、9 `jacobian-crosstalk`、10 `rows-unresolved`、11 `tile-edge`（2、4、7、8、10、11 尚未启用）。

## 5. 标准测试流程：参数恢复测试（2026-12-18 起）

反演方法的验收一律用**参数恢复测试**：同一引擎按预设真值生成模拟观测、加小误差，用缺省方法（可微神经代理，只用代理，不跑有限差分）反演，**只比较预设真值与反演结果**，不再与有限差分结果对比。

- 命令：`node tools/scene-retrieval-recovery.mjs [算例 …]`；算例在 `tests/013-scene-retrieval/recovery/`，输出 `.test/scene-retrieval-recovery/<算例>/`（`osse.json` 的 `recovery`、汇总 `summary.json`）。退出码 0 全部通过、1 有未通过、2 运行失败。单个配置也可 `node tools/scene-retrieval.mjs osse <配置>`，退出码同样按参数恢复。
- 小误差：光学 σ = max(0.002, 1% 反射率)（`observation.relativeSigma: 0.01`、`sigmaFloor: 0.002`），热红外 0.1 K；合成噪声与反演似然用同一个 σ（`sigmaOf`）。
- **反演范围（固定，不扩大，需要时再实现）**：光学 → LAI、土壤含水量、Cab；热红外 → 地表温度、地表发射率、组分温度；光学 + 热红外 → LAI、土壤含水量、组分温度。只有热红外时 LAI、土壤含水量取先验（不反演、不发布光学产品）；能量平衡阶段（`thermalMode: eb`）不在范围内，只在显式配置时运行。
- 算例（均为小运行，单 GPU 1–2 min，2026-12-18 第二版）：`optical-tree`（40 m、12 株、1 m 体元、2 m 观测：LAI、Cab、土壤）、`optical-crop`（3×3 地块、10 m 观测：LAI、Cab、土壤）、`thermal-crop`（只有 2 m、10.5 µm 热红外：地表温度、地表发射率、四组分温度）、`optical-thermal-crop`（10 m 光学 + 2 m 热红外：LAI、土壤、四组分温度）。热红外阶段缺省也是神经代理（`thermalMethod: fd` 为备选线性有限差分）。
- 地表温度与发射率的定义：组分温度全场一致的两次 VoxelRT 运行（290、310 K）给出逐观测像元 L = ε·B(T) + R，ε 为有效（方向）发射率、R 为反射天空项，LST = B⁻¹((L_obs − R)/ε)；真值用同一定义在真值场景上计算。产品 `pixel/<观测>_lst_emissivity.tif`（每个热红外波段 LST、ε、R 三个波段）。
- 第二版结果（2026-12-18，神经代理，只比真值）：

  | 算例 | 引擎运行 | LAI | Cab | 土壤含水量 | 地表温度 / 发射率 | 组分温度（阳叶 / 阴叶 / 阳土 / 阴土，误差中位） | 结论 |
  |---|---|---|---|---|---|---|---|
  | optical-tree | 26 | 1.1% / 5.7% | 1.1% / 4.8% | 0 / 0 | — | — | 通过 |
  | optical-crop | 13 | 1.5% / 3.8% | 0.7% / 3.9% | 0 / **0.050** | — | — | 未通过（1 个遮挡斑块） |
  | thermal-crop | 26 | 先验 | — | 先验 | **0.09 K / 0.49 K；0.001 / 0.005** | 0.53 / **2.07** / 0.59 / **4.71** K | 地表通过；组分未通过 |
  | optical-thermal-crop | 35 | 1.1% / 6.6% | — | 0 / **0.050** | — | 0.79 / **2.12** / 0.42 / **4.79** K | 未通过 |

  （LAI、Cab 为相对误差中位 / 最大，土壤为绝对误差中位 / 最大 m³ m⁻³。）组分温度：阳照组分恢复（阳叶 0.5–0.8 K、阳土 0.4–0.6 K），**阴影组分基本恢复不了**（阴土恢复率 0.00–0.02，即停在先验）。单一天底、单波段热红外里阴影组分的可见比例小，与阳照组分强相关；这是可辨识性问题，热红外代理的雅可比核对 25–30%（超过 15%）也说明代理在这一维上不可靠。按“不放宽判据”记录。可选方向（需要时再实现）：热红外改为两组分（`canopy` 模式：有效冠温 + 土温），或加多角度观测。
- 判据（`RECOVERY_CRITERIA`，`server/scene-retrieval/index.mjs`）：LAI、Cab 相对误差中位 ≤ 10%、最大 ≤ 25%；土壤含水量绝对误差中位 ≤ 0.02、最大 ≤ 0.04 m³ m⁻³；组分温度中位 ≤ 1 K、最大 ≤ 2 K；ΔTa ≤ 0.5 K；Vcmax 倍率 ≤ 10%；风速倍率 ≤ 15%。单个全局参数 DFS < 0.2 时判为不可辨识，只报告、不计入通过。另报每个参数的恢复率 = 1 − |估计 − 真值| / |先验 − 真值|。
- 2026-12-18 首次结果：

  | 算例 | 引擎运行 | LAI 误差中位 / 最大 | 土壤误差中位 / 最大 | 其它 | 结论 |
  |---|---|---|---|---|---|
  | tree-small | 20 | 0.6% / 3.0% | 0.000 / 0.000（取整后等于真值） | — | 通过 |
  | crop-small | 12 | 1.1% / 6.6% | 0.000 / **0.050**（49 个斑块中 1 个） | — | 未通过（土壤最大） |
  | crop-eb-small | 29 | 1.1% / 6.6% | 光学同上；EB 0.003 / **0.044** | ΔTa 误差 0.11 K、Vcmax 2.8%、**风速 −52%**（DFS 0.39） | 未通过（风速、土壤最大） |

  失败项分析：作物土壤最差的斑块（`s3_5` 等）位于地块之间、被冠层大部遮挡，光学 DFS 0.63，属于观测约束弱的单元而非代理失效；风速倍率在单个过境时刻的热红外里与 ΔTa、土壤含水量强相关（DFS 0.39），12 次设计运行时仍为 −51%，ΔTa 0.02 K、Vcmax 1.4%（其余参数更准），说明是可辨识性问题。这两项按“不放宽判据”记录，后续考虑：土壤最大误差判据只对 DFS ≥ 0.8 的斑块计；风速改为多时相或通量观测约束。

## 6. 验证（2026-12-16，RTX PRO 6000，GPU）

单次运行（0.5 m 体元）：VoxelRT 作物 66 m 1.8 s、132 m 4.3 s；林分（树高 8–14 m）60 m 3.5 s、100 m 6.5 s；原生 CPU 作物 66 m 94 s。VoxelEB 作物 66 m、5 个节点约 2.4 s。

OSSE（同一引擎生成真值与观测，几何与光照已知；光学噪声 2%，热红外 0.3 K）：

| 场景与观测 | 阶段 | 结果 |
|---|---|---|
| 作物 3×3 地块，10 m 9 波段 | A | LAI RMSE 0.173（先验 0.655），2σ 覆盖 100%，E[z²] 0.64；土壤 θ RMSE 0.019（先验 0.070）；χ²/m 4.07 → 0.91，62 次运行 |
| 同上 + Cab | A | LAI RMSE 0.102；Cab RMSE 1.40 µg cm⁻²（先验 11.2），2σ 覆盖 89%，E[z²] 1.06；χ²/m 7.04 → 0.88，93 次运行 |
| 林分 24 株，2 m | A | LAI RMSE 0.057（先验 0.995），2σ 覆盖 96%，E[z²] 1.10；χ²/m 7.68 → 1.02，80 次运行 |
| 林分 24 株，10 m | A | LAI RMSE 0.730（先验 0.995），2σ 覆盖 83%，E[z²] 1.58（后验偏窄）；χ²/m 5.59 → 0.80，109 次运行 |
| 作物 + 2 m 热红外 | B-LSCT | 叶阳 RMSE 0.63 K（先验 3.31），叶阴 1.43 K（4.19），土阳 0.17 K（0.78），土阴 0.76 K（4.81），2σ 覆盖 96–100%；χ²/m 38.8 → 0.99；线性模型与引擎核对差 0.0002 K；18 次运行 |
| 作物 + 2 m 热红外（VoxelEB 真值），外部差分 | B-EB | ΔTa 1.13 K（真值 1.0，z 0.93），风速 ×1.31（×1.25），Vcmax ×1.33（×1.3）；土壤 θ RMSE 0.016，2σ 覆盖 92%；χ²/m 2.56 → 1.08，66 次运行 |
| 同上 + Cab，hybrid（土壤用引擎切线） | B-EB | ΔTa 0.81 K（z −1.88），风速 ×0.90（z −1.26），Vcmax ×1.23（z −2.07）；土壤 θ RMSE 0.012，2σ 覆盖 98%；χ²/m 2.51 → 1.10，**24 次运行** |
| 2 m 热红外足迹（`footprint/`）重建分析场亮温 | B-LSCT | 与引擎分析场差 RMS 0.0006 K，最大 0.003 K（1156 行，平均每行 5.9 个非零） |
| 林分 2 m，`profile: beta(3,2)` | A | LAI RMSE 0.064，2σ 覆盖 96%，E[z²] 0.96 |
| 作物 + Cab，分块（34 m 核心 + 12 m 缓冲，4 块） | A | 逐对象 LAI、Cab 与不分块结果之差在 1σ 内；各块 χ²/m 0.76–1.15 |

### 6.1 真实数据：黑河 2019-07-22（Landsat 8 + 站点 + S3A + MODIS LAI）

案例与报告：`D:\cases\streamstudio\scene-retrieval\heihe-2019\`（`REPORT.md`；准备脚本 `prep/prepare_sites.py`，验证 `validate.mjs`）。只有 **大满玉米（DM，630 m 窗口，1 m 体元，光学 + LSCT + EB，102 次运行约 63 min）** 完整跑完；四道桥柽柳、混合林胡杨按用户要求中途停止。

| 项目 | 反演 | 独立观测 |
|---|---|---|
| S3A 天顶 − 斜视（55°）亮温差（独立预测） | 0.30 K | 0.36 K |
| 窗口面积平均 LAI | 2.43 | MODIS 2.73 |
| 宽波段反照率 | 0.177 | Landsat 0.182、站点 0.160 |
| 站点地表温度 | 302.8 K | 站点 ULR 298.9 K（Landsat ST 302.9 K） |
| 净辐射 | 630 W m⁻² | 四分量 669 W m⁻² |

结论：方向性、LAI、反照率独立验证通过；绝对温度跟随输入的 Landsat ST（在大满比站点高约 4 K）。能量平衡反演把这一偏差解释成“气温 +3.6 K、风速 ×3、Vcmax ×0.4”——**热红外产品有系统偏差时 B-EB 的全局参数不可信**，应先做温度产品偏差校正或收紧强迫先验。

真实数据暴露、合成 OSSE 发现不了的问题：
1. **体元尺寸**：2 m 体元下玉米冠层近红外偏低约 15%（0.34 vs 观测 0.40），LAI 被压低（1.69 vs MODIS 2.83）；1 m 体元闭合。冠层高度 ≤ 3 m 时体元应 ≤ 1 m。
2. **GPU 超时重置**：1.26 km × 1 m 体元（约 160 万列）长时间连续运行反复触发 Windows TDR；引擎调用已加设备丢失后重试，大区域应分块。
3. 站点数据质量：大满净辐射表（820 W m⁻²）与四分量（669）不一致，Ts_0cm 卡值。

## 7. 局限与后续

1. 单一植被光谱、LIDF 与叶片材质（取第一个植被类别）；多类别场景需逐列冠层结构参数。
2. 平地；DTM 起伏只记警告。
3. 能量平衡：引擎内切线只用于土壤（冻结稳定度与节点间热历史，只扰动过境节点；GPU 与 CPU 的切线相差约 10%，原因未查清）；全局参数仍为外部有限差分。
4. 林分 10 m 观测时 LAI 后验偏窄（E[z²] 1.58）：近饱和区的非线性使 Laplace 近似偏乐观；后验不含模型结构误差（σ_model 待用体元加密、散射阶与面元对比标定）。
5. 服务端路径不做纯 ASCII 别名（非 ASCII 路径下引擎可能读不了文件，后续接 `ascii-path.mjs`）。
6. 只支持单时相；多时相 / 日循环需要带历史的雅可比。
7. 引擎行为记录：VoxelRT 逐列 BSM 光谱量化步长固定 0.01；长方形计算域的平行投影影像与场景不对齐；无地理参考逐列栅格相对影像转置。
