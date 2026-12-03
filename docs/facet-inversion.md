# 三维场景参数反演（FacetEB）与 OSSE 自检

2026-12-03 起（2.2.0）。实现：`server/facet-inversion.mjs`（算法）、`server.mjs` 的 `/api/inversion3d/*`（准备输入与任务）、`src/renderer/src/facet-inversion-panel.js`（右栏面板）。单元测试：`tools/test-facet-inversion.mjs`。

## 用法

1. 打开三维工程，左栏选择 **面元能量平衡（FacetEB）**。
2. 菜单 **反演** → 任意一项（三维场景里都进入同一个参数反演面板）；中间窗格选 **三维场景**。
3. 右栏面板：
   - **反演参数**：叶片 Vcmax、Ball-Berry 斜率、土壤表面阻抗、土壤导热率（任选，缺省前一和第三项）。
   - **先验倍数**：缩放系数的先验 1σ 为乘以/除以该倍数（缺省 2）。
   - **最多引擎运行**：上限（缺省 10）；两节点的 20 m 玉米样地每次约 10–15 s。
   - **观测（CSV）**：粘贴或从文件读取，列为 `node,class,field,value,sigma`。
4. **运行三维反演** 或 **OSSE 自检**。日志在面板与三维运行日志里同时显示，可随时 **停止**。

### 观测格式

| 列 | 含义 |
| --- | --- |
| `node` | 引擎节点号（气象文件行号，例如 23）或时间标记（例如 `DOY214_11-50`，见运行目录 `faceteb_run.json` 的 `token`） |
| `class` | `leaf`（面元编号 < leafFacetCount 的植被/物体面元）或 `ground`（地面） |
| `field` | `temperature`、`sunlitTemperature`、`shadedTemperature`、`latentHeat`、`sensibleHeat`、`netRadiation`、`surfaceHeatFlux`（也接受 T、Tsun、Tsh、LE、H、Rn、G） |
| `value` | 类别均值（几何法向侧、面积加权；温度 K，通量 W m⁻²） |
| `sigma` | 观测误差 1σ；缺省温度 0.5 K、通量 20 W m⁻² |

不合法的行跳过并在结果 `warnings` 里列出；对不上节点的观测不用，同样记入警告。

## 方法

- 反演变量 x = ln(缩放系数)，对场景内全部叶片材料（Vegetation 且不是 wood 的 `Vcmax`、`m`）或全部土壤材料（Soil 的 `rss`、`lambdas`）同乘；先验 x ~ N(0, ln(先验倍数)²)，边界 ×0.1–×10。
- 每次迭代：用当前参数运行 FacetEB（`control.facetSensitivity` 打开），引擎在每个节点收敛点给出类别均值的 d/d ln θ（中心差分，节点间热历史冻结）。Levenberg–Marquardt：拒绝的步只加大阻尼、不重跑雅可比；代价相对下降 < 1e-3 或步长 < 1e-3 时停止。
- 后验：Laplace 近似 P = (JᵀR⁻¹J + B⁻¹)⁻¹，给出 ±1σ 的缩放范围与不确定度下降比例（1 − σ后验/σ先验）。
- 健壮优先：某次试探运行失败只拒绝该步；GPU 切线不可用（例如 CPU 后端）时自动改用有限差分并标注；节点未收敛照常使用并记警告；缩放到达边界时标注“结果可疑”。

## 输出（`<工程输出目录>/inversions/<id>/`）

- `inversion.json`：估计值、后验、每条观测的背景/分析值与残差、χ²/m、迭代历史、警告。
- `analysis-project/project.json`：材料参数已乘缩放系数的工程（路径为绝对路径），在模拟里直接打开运行即可得到影像等全部产品。
- `input/`：本次冻结的运行输入（与 `/api/run` 相同的运行时场景）。

## OSSE 自检

用已知缩放系数（缺省 Vcmax ×1.3、其余 ×0.75）运行“真值”，取每个节点的叶片/地面温度、潜热与地面表面热通量加噪声作观测（`observations.csv`，可直接用于反演），再从缺省参数出发反演，比较估计与真值。判据：每个参数 |ln 估计 − ln 真值| ≤ 2 个后验 σ，且分析 χ²/m < 4。结果在 `osse.json`。

实测（`crop_gpp_npp` 两节点 23–24，2026-12-03）：真值 Vcmax ×1.3、土壤表面阻抗 ×0.7 → 估计 ×1.84（z = 0.98）、×0.68（z = −0.25），4 次引擎运行、约 50 s，χ²/m 2.9 → 1.1。只用类别均值时 Vcmax 约束弱（后验 σ 约为先验的一半），土壤阻抗与导热率约束较好。

**局限**：同一引擎生成真值与观测、强迫与几何已知，OSSE 只检验流程自洽与后验 σ 的量级；雅可比冻结节点间热历史，多节点日循环里土壤类导数偏差可达 20%（见 `differentiable-inversion-and-surrogate.md`）；后验不含模型结构误差；观测目前只有类别均值，没有影像像元观测算子；只支持 FacetEB；左栏仍显示二维反演的设置（与三维反演无关）。神经代理（`python/stream-proxy`）未接入，本功能只用原生引擎。
