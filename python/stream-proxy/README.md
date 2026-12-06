# stream-proxy · FacetEB 神经代理与反演研究

stream-engine 三维面元能量平衡（FacetEB）的**神经代理**、**引擎内切线敏感度**的读取，以及基于这两种梯度的参数反演。设计、验证数字与边界见
[docs/differentiable-inversion-and-surrogate.md](../../docs/differentiable-inversion-and-surrogate.md)。

状态：研究原型，命令行使用，**未接入服务端和工作台**。覆盖 `feb_crop`（C4 玉米，FacetEB）：两节点（参数空间 v1）与 48 节点日循环（v2，加 BSM 土壤含水量）。

模型输出是每个气象节点的叶片和地面类别均值。已训练集成可由 `export_streamjax.py` 导出，再由 `streamjax.inv.facet_surrogate.load_facet_surrogate` 加载以预测均值、集成离散度和参数雅可比。5 m STREAM-Net 预测亮温残差，使用独立的模型权重和输入特征。

## 环境

以下 PowerShell 命令从 StreamStudio 仓库根目录运行。为每次研究选择独立的案例目录和 Python 环境。

```powershell
$work = "D:/cases/StreamStudio/facet-surrogate-study"
python -m venv "$work/.venv"
$py = "$work/.venv/Scripts/python.exe"
& $py -m pip install torch --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -r python/stream-proxy/requirements.txt
```

默认引擎为 `models/bin_x64/Release/stream-engine.exe`。环境变量 `STREAM_ENGINE_DIR`（旧名 `HISTREAM_ENGINE_DIR` 仍可用）可指向其他已构建的引擎目录。`control.facetSensitivity` 提供引擎内切线敏感度。

生成样本时同目录的 `.jsonl.plan.json` 记录采样向量、冻结输入、引擎和运行设置。续跑须使用同一采样计划。历史 JSONL 可用于训练和统计。代理反演只读取校验值与当前权重和输出顺序一致的交叉验证残差。

## 流程

```powershell
# 0. 冻结输入（与回归测试相同）：生成 $work/cases/feb_crop/input（两节点）
node tools/regression/prepare.mjs $work feb_crop
#    日循环：复制该目录为 cases/feb_crop_day/input，并把 project.json 的 meteo.start/end 改成 0/48

# 1. 采样并运行引擎（两节点每点约 4 s；日循环约 48 s，用 --lean 只写能量过程文件）
& $py python/stream-proxy/gen_dataset.py --case $work/cases/feb_crop/input --out $work/data/train.jsonl --n 512 --seed 1 --workers 3
& $py python/stream-proxy/gen_dataset.py --case $work/cases/feb_crop/input --out $work/data/test.jsonl  --n 64  --seed 99 --workers 3
& $py python/stream-proxy/gen_dataset.py --case $work/cases/feb_crop/input --out $work/data/repeat.jsonl --repeat 6     # 引擎重复性
& $py python/stream-proxy/gen_dataset.py --case $work/cases/feb_crop_day/input --out $work/day/train.jsonl --n 512 --seed 1 --space v2 --lean

# 2. 训练代理（5 成员集成），测试集评估，导出 ONNX，算交叉验证残差（反演用的代理误差协方差）
& $py python/stream-proxy/train_surrogate.py --train $work/data/train.jsonl --test $work/data/test.jsonl --out $work/surrogate
#    日循环加 --include-unconverged（个别面元在阈值附近振荡，类别均值已稳定，见文档）

# 将同一已训练的集成导出给 StreamJAX，无需重新训练
& $py python/stream-proxy/export_streamjax.py "$work/surrogate" "$work/surrogate/streamjax.npz"

# 3. 核对梯度：代理自动微分雅可比 vs 引擎中心差分
& $py python/stream-proxy/check_gradients.py --case $work/cases/feb_crop/input --model $work/surrogate --test $work/data/test.jsonl

# 4. 单个 OSSE 反演：代理 MAP + Laplace + 引擎校正迭代
& $py python/stream-proxy/invert.py --case $work/cases/feb_crop/input --model $work/surrogate --test $work/data/test.jsonl --index 5 --obs temperature

# 5. 统计 OSSE：多真值 × 多噪声，后验覆盖率；--refine N 再做 N 次引擎校正
& $py python/stream-proxy/osse_stats.py --model $work/surrogate --train $work/data/train.jsonl --test $work/data/test.jsonl `
    --case $work/cases/feb_crop/input --seeds 3 --refine 40 --out $work/osse_stats.json

# 6. 只用引擎（不用代理）的 Gauss–Newton OSSE：雅可比来自引擎内切线敏感度（不支持的参数用引擎差分补列）
& $py python/stream-proxy/osse_engine.py --case $work/cases/feb_crop/input --test $work/data/test.jsonl --truths 6 --out $work/osse_engine.json
```

## 文件

| 文件 | 作用 |
|---|---|
| `hsml/params.py` | 参数空间 v1/v2（Vcmax、Ball-Berry 斜率、土壤导热率、土壤表面阻抗、[v2] BSM 含水量；气温偏移、风速倍率、短波倍率），写入工程与气象文件；数据与模型自动切换到记录的空间 |
| `hsml/engine.py` | 运行 `stream-engine.exe eFacetEB`，把结果压成类别均值观测向量；`run(..., sensitivity=[...])` 读引擎内切线敏感度，返回归一化坐标的雅可比 |
| `hsml/surrogate.py` | MLP 集成（线性旁路 + SiLU）、评估、交叉验证残差与代理误差协方差、ONNX 导出 |
| `hsml/inversion.py` | 可微 MAP（torch 雅可比 + scipy 信赖域，代理误差按完整协方差白化）、Laplace 后验、引擎校正迭代、只用引擎的 Levenberg–Marquardt（`gauss_newton_engine`）、有限差分雅可比 |
| `gen_dataset.py` / `train_surrogate.py` / `check_gradients.py` / `invert.py` / `osse_stats.py` / `osse_engine.py` | 命令行研究入口 |
| `export_streamjax.py` | 将已训练的 PyTorch 集成及归一化参数写为 `streamjax.hsml.v1` NPZ |

## 扩展参数或场景

在 `hsml/params.py` 的 `SPACES` 里加一个新空间（不要改已有空间，否则旧数据与模型对不上），并在 `apply_to_project` / `apply_to_meteo` 写入方式；观测向量在 `hsml/engine.py` 的 `LEAF_FIELDS` / `GROUND_FIELDS`。引擎内敏感度目前支持的参数见 `hsml/engine.py` 的 `ENGINE_SENSITIVITY`（对应引擎 `control.facetSensitivity`：`leaf.vcmax`、`leaf.ballBerrySlope`、`ground.surfaceResistance`、`ground.thermalConductivity`）。
