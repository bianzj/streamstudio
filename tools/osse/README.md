# 二维影像同化 OSSE 自检（tools/osse）

一条命令完成 PixelEB 地表温度同化的观测系统模拟试验（OSSE）：先用已知的“真值”土壤水分跑正向模拟，加噪声生成观测；再从错误的背景土壤水分出发做同化；最后检查分析场能否把土壤水分拉回真值，后验 σ 是否可信。全部运行都走服务端 HTTP 接口，路径与 GUI 相同。不修改服务端、引擎和 GUI。

| 文件 | 作用 |
| --- | --- |
| `pixel-osse.mjs` | 主脚本（Node 24、ESM、无第三方依赖） |
| `osse_tools.py` | 两个 Python 辅助子命令：`noise` 生成带可复现高斯噪声的观测；`evaluate` 计算统计量（依赖 rasterio + numpy） |

## 运行

```powershell
cd C:\work\streamstudio
node tools/osse/pixel-osse.mjs                                   # 缺省：两组，工作目录 .test/osse/<时间戳>
node tools/osse/pixel-osse.mjs --seed 7 --groups default         # 换噪声种子，只跑主组
node tools/osse/pixel-osse.mjs --truth 0.12 --background 0.25 --sigma 0.5 --region 55,85,135,165
```

| 参数 | 缺省 | 说明 |
| --- | --- | --- |
| `--work` | `.test/osse/<时间戳>` | 工作目录，不允许放在 `tests/` 下 |
| `--truth` / `--background` | 0.12 / 0.25 | 真值和背景土壤水分（m³/m³，用户常数，须在 0.05–0.55 之间） |
| `--sigma` / `--seed` | 0.5 K / 20261203 | 观测噪声的标准差和随机种子（numpy `default_rng`）。同化的 `sigmaLstK` 取同一个 σ |
| `--region` | `55,85,135,165` | 30×30 像元，行、列终点不含。窗口内没有填充值，含 11 个地类，其中水体 85、城市 59 个像元 |
| `--groups` | `default,legacy` | 主组和对照组，见下文 |
| `--min-reduction` | 0.25 | 判据 B 要求的土壤水分 RMSE 最小下降比例 |
| `--port` | 4394 | 服务端端口，被占用时往后找 |
| `--python` | `C:\work\miniconda\envs\python311\python.exe`（或环境变量 `OSSE_PYTHON`） | 运行 `osse_tools.py` 的解释器。脚本自动设置 `GDAL_DATA`、`PYTHONIOENCODING=utf-8`，并把 conda 的 `Library\bin` 加到 PATH 上 |

输出写在工作目录下：`osse.md`（表格加逐组明细和 LAI 分层）、`osse.json`、`payloads/`（每次实际提交的 `/api/stream/run` 请求体）、`observations/`（含噪声的观测栅格）、`server.log`。退出码：主组通过为 0；主组不通过或脚本出错为 1。对照组的结果不影响退出码。

## 流程

1. 把 `tests/005-modis-beijing-eb` 复制到 `<work>/osse-<组>/`。这个工程用真实的 MODIS 地类、LAI、DEM 和真实 ERA5（2019-08-15），过境时刻 02:30Z。
2. 经 `POST /api/stream/project/open` 读入工程，修改后经 `POST /api/stream/project/save` 保存（与 GUI“保存工程”同一路径），再重新打开。修改内容：
   - `region` 设为上面的窗口；
   - `temperature.soilMoisture.source = "user"`，`surface.soilMoisture = { value: θ_b }`；
   - 主组 `default`（2.2.0 缺省开关）：`temperature.energy.soilResistance = { "method": "sellers" }`，去掉原来的 `constant` 和 `200`；不写 `soilThermal`、`leafWaterStress`，由服务端补成 `moisture`。
   - 对照组 `legacy`（旧开关）：`soilResistance = { method: constant, value: 200 }`，`soilThermal = constant`，`leafWaterStress = constant`。
3. 跑三次 `POST /api/stream/run`。请求体的组法与 `tools/acceptance` 相同，遵循 GUI `runPayload()` 的规则：
   - **真值正向**：`surface.soilMoisture = θ_t`。取 `tir_surface_temperature.tif` 第 1 波段（B31，11.03 μm）加 N(0, σ)，作为 LST 观测。
   - **背景正向**：θ_b，只用来量化“真值 − 背景”的观测信号，不参与同化。
   - **同化**：θ_b 加 `assimilation = { mode: assimilate, observation: lst, data, sigmaLstK: σ, lstWavelengthUm: 11.03 }`。EB 背景下的控制量是土壤水分和 Vcmax25。
4. 用 `osse_tools.py evaluate` 评价。波段**按描述匹配**，不按位置猜，定义见 `models/engine/shared/imaging/assimilation.cpp` 和 `models/engine/docs/stream.md`：
   - `analysis_controls.tif` / `background_controls.tif`：`soil moisture (m3 m-3)`、`Vcmax25`、`LAI`；
   - `analysis_uncertainty.tif`：`soil moisture analysis 1-sigma (m3 m-3)`、`Vcmax25 analysis 1-sigma`；
   - `analysis_qa.tif`：`observations used`（≥1 视为“已分析”）、`analysis adopted (1 yes, 0 kept background)`（=1 视为“被采用”）、DFS、QA 位；
   - `scene_summary.json` 的 `assimilation`：`consistency.meanCostPerObservation`（分析 χ²/m，无 ½ 的 χ² 形式，期望值 1）、Desroziers 指标、`adoptedPixels`、`ebBackgroundRejectedPixels`、`stopReasons`。

   在被采用的像元上统计土壤水分的 bias、RMSE、误差下降比例（1 − RMSE_a/RMSE_b）和 |θa−θt| ≤ 1σa / 2σa 的覆盖率，另外按 LAI 分层（<1、1–3、≥3）。

## 判据

在被采用的像元上判断，只判不调参：

- **判据 A**（任务给出的示例）：RMSE(θ 分析) < RMSE(θ 背景)，且 2σ 覆盖率 ≥ 80%。
- **判据 B（结论）**：满足 A，且 RMSE 下降 ≥ 25%。

为什么要加 B：缺省设定的背景误差是 0.13，约 1.3σ_b，小于 2σ_b。分析几乎不动时 σa ≈ σ_b = 0.10，2σ 覆盖率会自动达到 100%，RMSE 只降 1% 也满足 A。首次运行时对照组正是这样“满足 A”的，所以 A 区分不了能恢复和不能恢复。**B 是看到这个结果之后加上的**，阈值 25% 没有针对主组的结果调整（主组下降约 45–47%）。两个判据都会报告。

Vcmax 没有 scene 级开关：它取 `stream-defined/classes.json` 的地类值，而服务端固定了数据目录。因此真值 Vcmax 就等于背景 Vcmax，脚本只报告分析对 Vcmax 的虚假调整，不参与判定。

## 已知限制

- 观测是模拟加噪声（理想 OSSE）：观测算子与真值同一个模型，没有模型误差，也没有大气。
- 真值和背景都是空间常数土壤水分，误差处处相同。覆盖率主要反映 σa 的量级是否合理，不能代替空间统计。
- 同化里的 `sigmaLstK`、`lstWavelengthUm` 是服务端接受的字段，但 GUI 不暴露。GUI 用户只能用缺省的 1.0 K 和 10.5 μm。
- 一次运行只用一个过境时刻、一个热红外波段的 LST；没有试亮温观测和多波段。
