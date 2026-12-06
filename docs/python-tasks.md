# Python 任务（LS4T 并入）

2026-12-06 起，LS4T 的卫星产品算法（反演、归一化、融合、合成、应用、传感器读取）并入 `python/`，由命令行和服务端接口调用，暂不做界面。设计稿见 `C:\work\streamsim\streamstudio-ls4t-tirt-integration-design-2026-12-05.md` 第 3、5 节。

**参考实现原则（2026-12-06 定，同日澄清）**：LS4T 对 StreamStudio 的支持可以是全面的，但在 StreamStudio 里分三层——①**推荐**：每项能力一个，排第一、作默认，保证业务能跑；②**备选**：用户可以选（如降尺度的 `tsharp`）；③**只在代码里**：同步进来、任务和界面都不体现。哪些进界面由我们决定。多版本的对比和分析在研究库 LS4T（`C:\work\ls4t`）、TIRT（`C:\work\tirt`）里做，研究库有更好的算法时把它设为默认、排第一（见第 2 节末与 2.3 节）。按这条原则，组分温度的推荐实现是两个任务——两组分 `inv.lsct2`（LS4T 的 SLSTR2.2）和三组分 `inv.lsct3`（SLSTR3.2），见 3.5 节；TIRT 的 Python 整包 `python/stream-tirt` 已拿掉（它含多个闭合级别，是对比用的；引擎对照参考值的生成脚本 `tools/tirt-parity/*.py` 本来就直接读 `C:\work\tirt`）。同一算法的 C++ 与 Python 两套实现（分裂窗、用 STREAM 正向算子的反演与同化）仍都保留。

## 1. 包

| 目录 / 包 | 内容 | 来源 |
|---|---|---|
| `python/stream-core/streamcore` | 质量位、产品、Planck、栅格与文件工具、STREAM 互操作；任务调度 `streamcore.run`、可选依赖 `streamcore.optional`、栅格读写 `streamcore.geotiff` | LS4T 11 个模块 + 自有模块 |
| `python/stream-inv/streaminv` | 分裂窗 `lst`、系数读写 `calibration`、冠层辐射辅助 `rt/`；三组分温度参考 `lsct3_staged`（SLSTR3.2）与它的整景编译核 `lsct3_scene_kernel`（都是自有模块）；`lsct`、`lsct_window`、`component_map`、`fitting`（LS4T 的线性/窗口/有先验组分温度方法，第③层：代码里有，没有任务入口，见 2.2） | LS4T 15 个文件 + 自有 2 个 |
| `python/stream-normal/streamnormal` | 角度、日变化、年变化、传感器、空间归一化，降尺度，核函数 | LS4T 14 个文件 |
| `python/stream-fusion/streamfusion` | 多传感器融合 `fusion`、时间合成与月合成 `composite` | LS4T 4 个文件 |
| `python/stream-apps/streamapps` | TVDI | LS4T 2 个文件 |
| `python/stream-sensors/streamsensors` | AATSR、AHI、ASTER、MODIS、MSG、SLSTR、VIIRS 读取与逐景处理，`dual_thermal`、`spatial`；两组分温度参考 `slstr/slstr_lsct2_v2_2`（SLSTR2.2，连同它复用的 `slstr_lsct2_v2_1`、`slstr_lsct2_v2_0` 与逐景/批处理模块） | LS4T 57 个文件 |
| `python/stream-jax`、`python/stream-proxy` | 已有，不动 | — |

依赖方向：`streamcore` 最底层；`streaminv`、`streamnormal`、`streamapps` 只依赖它；`streamfusion` 依赖 `streamnormal`；`streamsensors` 在最上层。原 `stream-inv` 目录里的 autograd 单像元演示保留在 `python/stream-inv/examples/autograd-demo`。

开发机上把各包目录加进 `PYTHONPATH` 即可导入（服务端桥接层自动设置）；每个包也有 `pyproject.toml`，可 `pip install -e`。

## 2. 同步

LS4T 的代码不手工复制，用同步脚本（2026-12-06 起只有 LS4T 一个来源，TIRT 不再同步）：

```bat
C:\work\miniconda\python.exe -X utf8 -B tools\sync-ls4t.py            :: 同步
C:\work\miniconda\python.exe -X utf8 -B tools\sync-ls4t.py --source ls4t --source-root D:\other\ls4t
C:\work\miniconda\python.exe -X utf8 -B tools\sync-ls4t.py --check    :: 只比较，源有变化时退出码 1
```

- 映射表 `tools/sync-ls4t-map.json`：源文件 → 包内模块；排除项（LS4T 的 `base/__init__.py`、`templates/`，以及按单一参考原则不同步的并列变体，见 2.2；`gui/`、`cases/` 不在映射内）；整行替换；可选依赖。2026-12-06 起不再同步 LS4T 的测试。
- 改写只动导入：`base.` 开头的导入与跨包的相对导入改为新包名，写死的模块名字符串同样改写；映射表 `optionalImports` 列出的库（目前只有 `rasterio`、`numba`）的模块级导入改为 `streamcore.optional` 的可选导入（缺库时包照常导入，用到时报出缺什么；`numba.njit` 退回为不加速的原函数）。其余第三方库（h5py、scipy、GDAL、scikit-learn 等）照常导入，缺了任务不能运行，由任务注册表声明并报告（第 3 节）。算法代码不改（2026-12-06 起的 LS4T 缺陷修正除外，见 2.1），所有文件行号与源文件一致。
- 清单 `python/sync-manifests/ls4t.json`：每个源文件与目标文件的 SHA-256、源仓库提交号与未提交改动数（`sourceGit.commit`、`dirtyEntries`）、被同步文件里没有纳入版本库或有未提交改动的清单（`sourceGit.syncedFilesUntracked`、`syncedFilesModified`；两者都为空时 `reproducible: true`，即按提交号能取回这份代码）、每一处改写的前后文本，以及不同步的并列变体和原因。
- 原先同步过来的 LS4T 测试（`python/tests-ls4t/`）已于 2026-12-06 删除，映射表与脚本不再生成测试；测试只用 `tests/` 下的编号工程。
- 可重复性告警（2026-12-06）：同步与 `--check` 都检查 (1) 被同步的源文件在 LS4T 工作树里是否未跟踪（含被忽略）或有未提交改动——有就告警“这次同步不能按提交号复现”并逐个列出，`--check` 另与清单记录的提交号和未提交文件核对；(2) 映射表 `recordedSourceHeaders` 列出的自有模块（目前是 `streaminv/lsct3_staged.py`）文件头记录的来源文件 SHA-256 是否与来源当前内容一致，来源不在本机时跳过并说明。告警行以“告警：”开头，**只提示、不改变退出码**（0 一致，1 源文件或目标有差异）。2026-12-06 的状态：15 个被同步文件在 LS4T 未跟踪（两组分参考 SLSTR2.2 的全部 `slstr_lsct2_*`、`swath.py`、`component_map.py`、`stream_exchange.py` 与 6 个测试、1 个测试数据），10 个有未提交改动，所以清单的 `reproducible` 为 false；`lsct3_staged.py` 记录的 5 个来源哈希都一致。

分工原则（2026-12-06，取代设计稿第 7 节第 6 条原来的“以后算法以 StreamStudio 为准”）：LS4T / TIRT 是研究库，做算法研究、多版本对比与分析；LS4T 对 StreamStudio 的支持可以是全面的，同步进来的代码在 StreamStudio 里分三层：

| 层级 | 含义 | 例子 |
|---|---|---|
| ①推荐 | 每项能力一个，排第一、作默认（注册表参数的 `choices` 与本文列出候选时都把它排第一），保证业务能跑 | `inv.lsct2` = SLSTR2.2，`inv.lsct3` = SLSTR3.2，`normal.downscale` 的 `linear` |
| ②备选 | 用户可以选（任务参数的其他候选） | `normal.downscale` 的 `tsharp` |
| ③只在代码里 | 同步进来，任务和界面都不体现 | `streaminv.lsct` 等线性 / 窗口组分温度方法、`slstr_lsct2_v2_0/v2_1` 的 2.0 / 2.1 入口、各传感器的逐景批处理（2.2 节） |

哪些进界面由我们决定。研究库里有了更好的算法，就把它设为默认、排第一（步骤见 2.3 节）。直接改同步过来的文件会在下次同步时被覆盖；业务侧对同步代码的有意修改登记在映射表 `intentionalFixes`（2.1），同步时自动重新施加。

### 2.1 有意修改（LS4T 缺陷修正，2026-12-06）

业务侧对同步代码的有意修改都登记在这里，同步时自动重新施加，不会被 LS4T 的源文件覆盖（2026-12-06 用户决定：现在不回馈 LS4T，LS4T / TIRT 都不动）。某条修正以后若在 LS4T 里也做了，`find` 会对不上、同步报错，届时把该条从映射表删掉。

映射表每个来源可有 `intentionalFixes`：`{id, file, date, reason, find, replace[, count]}`。同步时在源文件原文里找 `find`（须恰好 `count` 处，缺省 1；映射表里写 `\n`，源文件是 CRLF 时自动按 CRLF 匹配），换成 `replace`，所以每次重新同步都会重新施加，不会被 LS4T 覆盖；LS4T 改了这段原文导致对不上时同步报错，提示人工合并。清单 `intentionalFixes` 与各文件的 `rewrites`（`kind: "intentional-fix"`）记录每一处；`--check` 把它们单独列为“有意修改”，不计入差异。

| id | 文件 | 修正 |
|---|---|---|
| `ls4t-fix-1-window-wavelength` | `base/lsct.py` → `streaminv/lsct.py` | 窗口温差约束 `constraint_func_Nangle_2/3component` 的辐射差下半项写死 `planck(10.8, …)`，改为 `planck(wl, …)`（6 处）。LS4T 的 `lsct_window.py` 已自行修正，`lsct.py` 里的副本没改 |
| `ls4t-fix-2(b)-optimizer-success` | `base/kernel.py` → `streamnormal/kernel.py` | `fitting_kernel_R_min`、`fitting_kernel_RL_min` 的有界优化不检查 `res.success`，失败时返回最后一次迭代；改为失败或非有限时返回 NaN。LS4T 的 `lsct_window.fitting_unknown_nonlinear_min` 已自行加了检查 |
| `ls4t-fix-3-ridge-condition` | `base/lsct.py` | `retrieve_components` 先按未正则化矩阵检查条件数再做岭回归，`ridge>0` 也救不回病态像元；改为按增广矩阵 `[A; √ridge·I]` 计算条件数（`ridge=0` 时不变） |
| `ls4t-fix-4-run-emis2` | `base/lsct.py` | `cal_effective_emissivity_hom` 的 m=2 区域分支经 `sample_hom_Emis2` 调用不存在的 `Hom.run_emis2`（LS4T 旧版里与 `run_emis` 相同），必然 `AttributeError`；改为 `run_emis` |

修正前后的差别当时由 `python/stream-core/tests/test_ls4t_fixes.py`（2026-12-06 已随该目录删除）核对：它把映射表的修正反向替换回 LS4T 原文、现场构造“修正前”的模块，与修正后对照，并把数值写成 `ls4t-fixes-report.json`。2026-12-06 的结果（`D:\cases\streamstudio\python-p4\ls4t-fixes`）：

- 缺陷 1：`wl=10.8` 时前后相同；`wl=12.0` 时 2 组分约束 `constraint3` 由 2.8836 变为 2.0924，`wl=8.6` 时由 3.0374 变为 3.1147（辐射单位 W·m⁻²·sr⁻¹·μm⁻¹）。
- 缺陷 2：优化器报告失败时，修正前返回最后一次迭代 `[1.5, -2.0]`，修正后返回 `[NaN, NaN]`；正常收敛的拟合前后相同。
- 缺陷 3：近共线的 3×2 权重（条件数 6.1×10⁶）、`ridge=1e-4`：修正前仍判 `ILL_CONDITIONED`、温度 NaN；修正后增广条件数 122.5，两组分 299.99 K（真值 301/299 K，近共线时只能定出均值）。`ridge=0` 前后相同。
- `run_emis2`：修正前 `AttributeError: 'Hom' object has no attribute 'run_emis2'`；修正后 m=2 结果与 m=4 结果按组分相加完全一致。

当时同步的 LS4T 测试（`python/tests-ls4t`，已删除）在修正后仍是 250 过、4 跳过、6 预期失败（与修正前相同），说明 LS4T 自带测试不覆盖这几处。（同日按 2.2 精简后为 228 过、3 跳过、6 预期失败：少了 `known_inputs` 的两个测试文件。）

### 2.2 单一参考精简（2026-12-06）

映射表里与此有关的三项，都会抄进清单，`--check` 逐条列出：

- `exclude` + `excludedVariants`（不同步的并列变体及原因）：

  | 源文件 | 是什么 | 为什么可以去掉 |
  |---|---|---|
  | `base/known_inputs.py` | 已知输入的单点组分温度工作台（`least_squares` 直接拟合） | 组分温度的另一种做法；没有保留模块导入它。它的测试 `test_known_inputs.py`、`test_separate_routes.py` 一并不同步 |
  | `base/aatsr/aatsr_lsct.py`、`base/msg/msg_lsct.py`、`base/slstr/slstr_lsct.py` | 三个传感器的旧组分温度入口（`retrieve_components` / `retrieve_components_window` 的线性与窗口变体） | 没有保留模块导入它们 |

- `singleReferenceEdits`（对同步文件的精简，写法与 `intentionalFixes` 相同，清单里记为 `single-reference`）：`single-ref-1-lsct2-cli-version` 把 `slstr_lsct2_scene.batch_cli` 的 `--version` 由 `2.0 / 2.1 / 2.2 / all` 改成只接受 `2.2`（缺省也是 2.2）。只改命令行参数这两行，算法函数不动。
- `retainedVariantCode`（仍同步的变体代码及原因）——按“不为了删而改写算法代码”的约定保留：

  | 源文件 | 为什么去不掉 |
  |---|---|
  | `base/lsct.py`（线性 / 窗口变体 `retrieve_components`、`retrieve_components_window` 等） | SLSTR2.2 的逐景模块 `slstr_lsct2_scene.py` 从它导入 `cal_fvc_from_lai`（方向植被覆盖度，两组分权重要用） |
  | `base/component_map.py`、`base/lsct_window.py`、`base/fitting.py` | `base/lsct.py` 在模块级导入这三个文件 |
  | `base/slstr/slstr_lsct2_v2_0.py` | 2.0 的窗口入口 `fit_swath` 与 2.1 / 2.2 共用的常数、质量筛选、窗口遍历（`WL`、`run_window_methods`、`_WindowOutput`…）在同一个文件里，2.1、2.2、逐景与批处理模块都导入它 |
  | `base/slstr/slstr_lsct2_v2_1.py` | 2.2 的组成部分：留出中心的窗口拟合与中心 MAP |

  这些文件里的函数属于第③层：代码里有，没有任务、命令行或服务端入口，留在代码里是正常状态。`slstr_lsct2_scene.lsct2_scene(method_version=…)` 这类 Python 函数参数仍能选 2.0 / 2.1（LS4T 的逐景函数把三个版本写在一起），任务只用 2.2。

### 2.3 研究 → 业务替换流程（LS4T → StreamStudio）

原则（2026-12-06）：同步进来的方法在 StreamStudio 里分三层——①推荐（排第一、作默认）、②备选（用户可以选）、③只在代码里（任务和界面不体现），哪些进界面由我们决定（第 2 节末）。多版本对比在 LS4T / TIRT 里做。LS4T 里出了更好的算法，就把它设为默认、排第一。按下面的步骤做，每一步留下可核对的记录：

1. **LS4T 提交并记提交号**：新算法及其测试在 LS4T 里提交，记下提交号（建议打标签）。被同步的文件都纳入版本库、没有未提交改动时，`tools/sync-ls4t.py --check` 没有可重复性告警、清单 `sourceGit.reproducible` 为 true，这次同步就能按提交号复现；有告警时同步照样可以做，只是要知道它不能按提交号复现。
2. **改映射表或任务适配层**：新模块加进 `tools/sync-ls4t-map.json` 的 `files`；任务入口在 `python/stream-core/streamcore/tasks/` 的适配层里改为默认调用新函数。适配层尽量只做输入输出与容错，不复刻算法步骤、不依赖 LS4T 的私有函数（目前 `inv.lsct2` 直接调用批处理核的 `_solve`、`v21._finalize` 并在运行时替换波长常数，见 3.5.1；LS4T 有公开接口时可改为直接调用）。
3. **同步**：`python -X utf8 -B tools\sync-ls4t.py`，再跑 `--check` 确认“变化 0、新增 0、移除 0、目标差异 0”，并看告警。
4. **对照测试**：同一批输入下，任务结果与 LS4T 原函数直接调用的结果**逐位相同**；确因执行方式不同（编译核与标量函数等）不能逐位时，差别须在舍入量级（如 float32 的一个末位），并在记录里写明容差和原因。测试只用 `tests/` 下的编号工程，不另写脚本测试（原 `python/stream-core/tests`、`python/tests-ls4t` 已于 2026-12-06 删除）。
5. **改注册表与文档**：`streamcore/tasks/__init__.py` 里该任务的描述、`modules`（逐个屏蔽第三方库动态核对，不要猜）、参数——新实现设为默认，在 `choices` 里排第一；本文、`docs/code-modules.md` 等处列出候选时同样把默认排第一。
6. **安排原来的默认**：原来的推荐实现改为第②层（备选，仍可通过参数选用，排在新默认之后）或第③层（只在代码里，任务和界面不体现）；确实不再需要时才删除（模块移入映射表 `exclude` 并写明原因）。

业务侧对同步代码的有意修改登记在映射表 `intentionalFixes`（2.1），同步时自动重新施加。三组分参考 SLSTR3.2 目前不经同步（`lsct3_staged.py` 取自 `D:\cases` 下的案例脚本，`lsct3_scene_kernel.py` 只在业务侧）；同步脚本 `--check` 核对 `lsct3_staged.py` 文件头记录的来源哈希，来源改了会告警。

## 3. 入口

```
命令行    python -m streamcore.run <request.json>
          python -m streamcore.run --validate <request.json>
          python -m streamcore.run --list-tasks
          python -m streamcore.run --status [--scratch <目录>]
服务端    POST /api/stream/python/run      提交任务（进 STREAM 的串行任务队列，进度与日志走 /api/stream/events）
          GET  /api/stream/python/tasks    可用任务和参数、各库是否可用、每个任务缺哪些库（?refresh=1 重新探测）
          GET  /api/stream/python/status   解释器位置、各库版本、GDAL 读写自检、JAX 是否可用、各任务是否就绪及缺哪些库
```

`--list-tasks` 与 `--status`（及对应的两个接口）里与“缺什么库”有关的字段（2026-12-06，只做信息呈现，不自动安装）：

| 位置 | 字段 | 含义 |
|---|---|---|
| 两者的顶层 | `modules` | 任务表里出现的全部第三方库（按导入名）：`{available, version, role, package, error}`。`role = required` 表示至少有一个任务必须用它，`accelerator` 表示只用于加速（目前只有 numba）；`package` 是安装用的包名（`osgeo` → `gdal`、`sklearn` → `scikit-learn`） |
| `--list-tasks` 的每个任务 | `modules`、`accelerators` | 必需库与加速库的声明（注册表 `TaskSpec.modules` / `TaskSpec.accelerators`），见下表 |
| `--list-tasks` 的每个任务 | `missingModules`、`missingAccelerators` | 当前解释器里缺的必需库、缺的加速库 |
| `--status` 的 `tasks.<任务>` | `ready`、`missing`、`missingAccelerators` | `ready` 只看必需库与包；加速库缺失时任务仍就绪，照常运行但较慢（见 3.5.1）。服务端对未就绪的任务不交给 Python：有引擎实现的改由引擎执行，没有的报出缺什么 |
| `--status` | `versions.numba`、`environment.NUMBA_CACHE_DIR` | numba 版本（没有时为 null）、numba 磁盘缓存目录 |

各任务的必需库（2026-12-06 逐个任务动态核对：用合成算例真正运行任务，逐个拦截第三方库，缺了就运行失败的才算必需；当时用 `python/stream-core/tests/test_task_dependencies.py` 核对“屏蔽全部未声明的库仍能完成”与“屏蔽任一声明的库就失败、且 `missingModules` 报出它”，该测试已于 2026-12-06 删除，改动任务依赖时须重新动态核对）：

| 任务 | `modules` | `accelerators` | 说明 |
|---|---|---|---|
| `inv.split_window` | numpy、osgeo | — | GDAL 用于读 GeoTIFF 输入 |
| `inv.lsct2` | numpy、scipy、h5py、osgeo、sklearn | numba | h5py、scikit-learn、GDAL 都是同步来的 LS4T 模块在模块级连带导入的：`streamcore.files` → h5py；`slstr_lsct2_scene` → `streaminv.lsct` → `fitting` → scikit-learn；`slstr_lsct2_scene` 模块级导入 GDAL（所以 `.npy` 输入也要 GDAL）。LS4T 拆包后可去掉 |
| `inv.lsct3` | numpy、scipy、osgeo | numba | |
| `normal.angle`、`normal.time`、`normal.downscale`、`apps.tvdi`、`fusion.multisensor`、`fusion.temporal` | numpy、scipy、h5py、osgeo | — | scipy 来自 `streamnormal/__init__`（连带导入核函数库）与 `streamfusion.fusion`；h5py 来自连带导入的 `streamcore.files` |
| `fusion.monthly` | numpy、h5py、osgeo | — | 直接用 GDAL 读写日文件，没有 `.npy` 退路 |
| `sensors.read` | numpy、h5py | — | MODIS、VIIRS、AHI、ASTER 的读取模块在导入时就要 h5py；SLSTR 原始产品要 netCDF4、AATSR 要 pyepr、MSG 要 satpy，只在读到该格式时导入，缺了在读取失败的原因里写明，不列入必需库。没有 GDAL 时输出写成 `.npy` 并标注 `no-gdal-output` |
| `jax.stream_project` | numpy、jax | — | 未做动态核对（需要单独的 JAX 环境） |

GDAL 的处理：栅格任务的常规输入是 GeoTIFF，读入要 GDAL，所以都声明 `osgeo`。`streamcore.geotiff` 在没有 GDAL 时只能读写 `.npy`——命令行直接运行（不检查就绪）时这条路还能用，服务端则按“缺 osgeo”处理。

命令行退出码：0 完成（含降级完成），2 请求无效，3 运行失败（仍写 `summary.json`，`status=failed`）。进度行与引擎相同：`STREAM<TAB>progress<TAB>百分比<TAB>阶段`；以“警告：”开头的行在界面日志里显示为警告。

### 3.1 请求

```json
{
  "kind": "stream-python-request",
  "schemaVersion": 1,
  "task": "normal.angle",
  "outputDir": "D:/cases/streamstudio/demo/angle",
  "baseDir": "D:/cases/streamstudio/demo",
  "inputs": {
    "temperature": { "file": "lst.tif", "band": 1 },
    "viewZenith": { "file": "vza.tif" },
    "solarZenith": { "value": 35 },
    "relativeAzimuth": 0
  },
  "parameters": { "coefficientsK": [2.0, 0.5, 1.0], "referenceViewZenith": 0, "referenceSolarZenith": 30 }
}
```

- 输入字段与引擎工程一致：`{file, band}`、`{value}` 或数值；可加 `scale`、`offset`、`nodata`。列表型输入（多角度观测等）写成数组。
- 相对路径按 `baseDir` 解析；没有 `baseDir` 时按请求文件所在目录（服务端提交时就是 `outputDir`），所以经服务端提交时请给绝对路径或 `baseDir`。
- 第一个栅格输入定义网格；其他栅格尺寸须相同（地理变换不同只告警）；文件里的无效值、掩膜都变成 NaN。
- 服务端提交时 `outputDir` 可省，缺省为 `文档\Stream Studio\python\<任务>_<时间>`。请求体也可写成 `{ "request": {...}, "executor": "engine" }`，后者强制由引擎执行（只对有引擎实现的任务有效）。

### 3.2 任务

`python -m streamcore.run --list-tasks` 给出完整的输入与参数说明。

| 任务 | 标题 | 算法（来源） | 引擎对应实现 |
|---|---|---|---|
| `inv.split_window` | 分裂窗地表温度 | `streaminv.lst`（LS4T 广义分裂窗）；系数可为 LS4T `.npz`、引擎 JSON 或旧版 SLSTR 66×15 文本 | `runSplitWindow`（可回退） |
| `inv.lsct2` | 两组分温度（土壤、植被） | SLSTR2.2（LS4T 同步代码）：整景交给 numba 批处理核 `streamsensors.slstr.slstr_lsct2_batch`；没有 numba 时逐像元调用 `slstr_lsct2_v2_2.fit_swath`，见 3.5 | 无 |
| `inv.lsct3` | 三组分温度（阳照土壤、阴影土壤、植被） | SLSTR3.2：`streaminv.lsct3_staged`（自有模块，取自 LS4T 的 EVO 案例脚本），整景由 numba 编译核 `streaminv.lsct3_scene_kernel` 计算；没有 numba 时逐窗口求解，见 3.5 | 无 |
| `normal.angle` | 角度归一化 | `streamnormal.angle.normalize_directional` | 无 |
| `normal.time` | 时间归一化 | `streamnormal.time.normalize_local_solar_time` | 无 |
| `apps.tvdi` | TVDI | `streamapps.tvdi.tvdi`；干湿边不给时按植被指数分箱拟合 | 无 |
| `jax.stream_project` | STREAM 正向算子反演 / 同化 | `streamjax.io.stream_project`（StreamJAX，与引擎同构的 STREAM 正向算子）：工程里配置的 LST、组分温度反演或同化 | `runInversion` / `runAssimilation`（可回退，见 3.4） |
| `normal.downscale` | 热红外降尺度 | `streamnormal.downscale.downscale_temperature`（线性多变量或 TsHARP）；训练失败时退回“细像元取所在粗像元温度”并标注 | 无 |
| `fusion.multisensor` | 多传感器融合 | `streamfusion.fusion.fuse_l3n`（逆方差加权 + 新息检验） | 无 |
| `fusion.temporal` | 时间合成 | `streamfusion.composite.temporal.temporal_composite` | 无 |
| `fusion.monthly` | LST / 组分温度配对月合成 | `streamfusion.composite.monthly_paired` 的同一算术（GDAL 读写，不需要 rasterio；配对用 LS4T `collect_month`） | 无 |
| `sensors.read` | 传感器数据读取 | `streamsensors.<传感器>` 的 `read_data_product` / `read_native_product`、`add_lst_auxiliary`；双通道传感器可顺带分裂窗 LST | 无 |

组分温度任务没有版本或方法参数，也不接受外部给定的权重矩阵：权重由 LAI、组分发射率与各视角几何按参考算法自己的辐射模型计算（3.5 节）。

P4 任务的要点：

- 降尺度的参考网格是粗网格（`coarseTemperature`），辅助变量 `predictors` 在细网格上，须是粗网格的整数倍细分；输出 `temperature.tif`、`quality.tif` 在细网格上，`coarse_diagnostics.tif`（残差、覆盖率）在粗网格上。
- 融合与时间合成的输入是列表（`temperature`、`uncertainty`、`quality` 等长）；个别文件不存在、打不开或网格不一致时跳过并写 `degraded`（`inputs-skipped`），可用输入少于 `minimumSensors` / `minimumObservations` 时降低门槛并标注。融合要求输入已归一化到同一网格与同一参考几何/时刻。
- 月合成读 `<dailyRoot>/lst/<年>/<YYYYMMDD>_lst_nadir_<view>_<tag>_0p01.tif`（uint16，K×100）与 `<dailyRoot>/lsct/<年>/<YYYYMMDD>_lsct2_obliq_<view>_<tag>_0p01.tif`（两个波段：土壤、植被），坏掉的日文件跳过（`days-skipped`）。开发机有 rasterio 时测试会与 LS4T 原函数逐像元对照。
- 传感器读取：`format=auto` 先按 LS4T-DATA 产品读，失败再按原始/预处理输入读，两次都失败才报错并列出两次的原因。MODIS、VIIRS、AHI、ASTER 的预处理输入是 LS4T 规定的 NPZ / GeoTIFF；SLSTR 原始产品需要 netCDF4，AATSR 需要 pyepr、MSG 需要 satpy（都只在读到该格式时导入，缺失时读取失败并报出缺什么）。只用合成的 MODIS 预处理输入验证过，没有用真实卫星数据。

### 3.3 结果摘要 summary.json

| 字段 | 含义 |
|---|---|
| `status` | `completed` / `failed` / `invalid` |
| `executor` | `python` 或 `engine`（回退到引擎时另有 `executorNote: "由引擎执行"`、`engineOutputDir`） |
| `degraded` | 降级列表 `[{code, message}]`：可选输入缺失用了常数、观测不足改用窗口法、某些行计算失败、改由引擎执行等 |
| `warnings`、`errors` | 告警与错误文本 |
| `products` | 产品文件、波段名、统计量 |
| `quality` | 质量位定义（LS4T `QualityFlag`）、各位像元数、可用像元数 |
| `result` | 任务特有的结果（方法、权重来源、干湿边等）；组分温度任务另有 `executionPath`（实际执行方式）与 `execution`（耗时等，见 3.5.1） |
| `optionalMissing` | 本次运行中缺失或退回的可选库 |
| `runtime` | Python 与各库版本（含 numba，没有时为 null）、解释器路径 |

### 3.4 StreamJAX：同化与用 STREAM 正向算子的反演（P3，2026-12-06）

任务 `jax.stream_project` 运行一个 STREAM 工程（Studio 统一工程 `stream-project.json`、引擎 `seproject.json` 或 `stream-image-config`），工程里配置的 `inversion`（`target: lst | lsct`）或 `assimilation` 由 StreamJAX 执行，产品与引擎同名。也可以直接用命令行：

```bat
python -m streamjax.inv <工程.json> [--output <目录>] [--data-dir <引擎 stream-defined>] [--batch-size N]
```

它把参数包成同一个请求交给 `streamcore.run`，进度、`summary.json`、退出码都相同（实现在 `streamcore/tasks/streamjax_tasks.py`）。`dataDir` 缺省依次取参数、环境变量 `STREAM_ENGINE_DATA`、仓库的 `models/bin_x64/Release/stream-defined`。

**JAX 不进默认安装包**（设计稿第 7 节第 5 条）。服务端的执行顺序：

1. 主解释器（随包运行时等，见第 5 节）有 JAX 且任务就绪 → 用主解释器；
2. 否则环境变量 `STREAM_JAX_PYTHON` 指向的单独 JAX 环境能 `import jax, streamcore, streamjax` → 用它（同样设置 PATH、GDAL、PYTHONPATH）；`GET /api/stream/python/status` 的 `jaxInterpreter` 给出它的路径、版本或不可用的原因；
3. 都不行 → 同一工程交给 C++ 引擎（`runInversion` / `runAssimilation`），`summary.json` 写 `executor: "engine"`、`executorNote: "由引擎执行"`、`engineOutputDir`，`degraded` 里有 `engine-fallback` 及原因（例如“缺少依赖：jax；未设置 STREAM_JAX_PYTHON”）。引擎回退只支持 Studio 工程文件。StreamJAX 运行失败时同样自动再排一个引擎任务。

没有 JAX 的解释器直接运行这个任务时，以 `status=failed` 结束并说明要设 `STREAM_JAX_PYTHON`。

开发机的 JAX 环境（2026-12-06）：`C:\work\streamsim\scratch\py\jax-env`，conda-forge 的 Python 3.12.16、numpy 2.5.5、scipy 1.18.1、GDAL 3.13.3，pip（清华镜像）装 jax / jaxlib **0.8.3**（CPU）。0.12.1 也能装，但 StreamJAX 的测试用 `jax.experimental.enable_x64`，0.9 起已删，所以固定 0.8.x。这个环境没有 h5py（`streamcore.files` 等 LS4T 模块要用），只用来跑 StreamJAX。

验证（2026-12-06）：

- StreamJAX 自带测试 `python/stream-jax/tests`（在 JAX 环境里跑，28 分钟）：275 过、3 跳过（缺 torch）、7 失败、295 错误。失败与错误分三类，都不是 JAX 在 Windows 上的问题：
  - 约 135 项要现场用 `c++ -std=c++17` 编译原生对照程序，本机没有 POSIX 风格的 C++ 编译器（只有 MSVC），报 `FileNotFoundError`；
  - 约 160 项是源码哈希守卫（“Recheck reference against shared/shader/histream/…”“Review native formula sources …”），它们钉住 `models/engine` 里 GLSL / C++ 文件的哈希，引擎源码近期改过（工作区有未提交改动），需要维护者核对后更新哈希；另有 5 项错误在同类原生对照模块里，未逐项归类；
  - 2 项是 PixelEB 能量平衡同化 `test_pixel_eb_inverse.py`（`test_native_eb_analysis`、`test_native_eb_project_analysis[crop]`）与原生参考差到 0.82 K；这个测试文件和 `solve/stream_implicit_jacobian.py` 在工作区有他人未提交的改动，没有排查。
  - 除这 2 项外，不依赖编译器和源码哈希的测试（275 项）全部通过。
- StreamJAX 与 C++ 引擎对照（`C:\work\streamsim\scratch\py\compare_assim.py`，3×4 像元、地类 10、10.5 μm，输出在 `D:\cases\streamstudio\python-p3\assim-compare\report.json`）：组分温度同化、亮温同化、LST 反演、组分温度反演（`lsct`，两个波长 + 55° 斜视）四个算例，所有产品所有波段的最大差 ≤ 5×10⁻⁵（float32 舍入量级），同化的迭代次数、自由度、代价函数逐像元相同。
- 服务端与命令行：当时用 `tools/test-python-bridge.mjs`（设 `STREAM_JAX_PYTHON` 时经队列真跑一次）与 `python/stream-core/tests/test_streamjax_task.py`（在 JAX 环境里跑反演、同化与 `python -m streamjax.inv`，在无 JAX 的解释器里检查未就绪与失败摘要）检查；两者已于 2026-12-06 删除。

### 3.5 组分温度：两个参考（2026-12-06）

算法定义在 LS4T 的 `docs/SLSTR_COMPONENT_RETRIEVAL_DRAFT.md`（2026-11-23 稿）。两个任务的输入都是**同一景**的双视角（近天底 + 斜视）观测，输出网格是斜视视角的网格。

| | `inv.lsct2` | `inv.lsct3` |
|---|---|---|
| 参考算法 | SLSTR2.2（草案第三节）：留出中心的 5×5 窗口拟合 → 窗口解与协方差 → 中心像元双视角 MAP（代表性误差 1 K，观测噪声下限 1 K）→ 中心求解中施加 −4 < Ts − Tv < 15 K 的硬边界，越界时在可行域内按同一 MAP 目标联合重求 | SLSTR3.2（草案第四节第 3 条、第五、六节）：含中心的 5×5 窗口，阶段一令阴影土壤与植被同温、先求阳照土壤，阶段二固定阳照土壤、分解阴影土壤与植被；两个阶段都施加三条硬边界（混合土壤−植被 (−4, 15)、阳照−阴影土壤 (0, 20)、阴影土壤−植被 (−10, 10) K，内缩 0.001 K），自由解可行则直接采用，越界才用 SLSQP 重求 |
| 代码 | LS4T 同步代码，未改：整景用批处理核 `streamsensors.slstr.slstr_lsct2_batch._solve`（numba），执行回退用标量函数 `slstr_lsct2_v2_2.fit_swath`（复用 `slstr_lsct2_v2_1` 的窗口拟合与中心 MAP）；观测辐射与两组分权重用 LS4T 的 `slstr_lsct2_scene._view_radiance` | `streaminv/lsct3_staged.py`，整景编译核在 `streaminv/lsct3_scene_kernel.py`。**LS4T `base/` 暂无 3.2 模块，本模块取自 EVO 案例脚本，LS4T 入库后改为同步**。来源脚本（路径与 SHA-256 写在文件头）：`D:\cases\ls4t\evo-slstr3-window-joint-staged-bounds-2017-2018-20261123\compare_window_methods.py` 及它调用的 `compare_slstr3.py`、`compare_boundary_only.py`、LS4T `cases/slstr/amazon/solve_lsct3.py` 的 `build_view`（该文件里的求解器 `solve_scene` 是另一种方案——软先验、AATSR 月气候偏移——没有取用） |
| 输出 | `components.tif`（土壤、植被）、`quality.tif`、`diagnostics.tif` | `components.tif`（阳照土壤、阴影土壤、植被）、`mixed_soil.tif`（派生的混合土壤：按中心像元阳照土壤面积份额对阳照、阴影土壤做 Planck 混合）、`quality.tif`、`diagnostics.tif`；四项共用有效掩膜 |
| 诊断波段 | 留出中心的窗口辐射残差、边界是否激活、状态码（给了配准距离时另有 `nadir_match_distance_km`）。2026-12-06 改为整景计算后去掉了留出中心的窗口解、窗口观测行数、独立近天底观测数、条件数四项——LS4T 的批处理核不保留这些中间量；两种执行方式的波段布局相同 | 去重后两个视角的独立样本数、条件数（三列、阶段一、阶段二）、窗口辐射残差、两个阶段是否重求（位 1、2）、触边项（位图）、阳照土壤份额、三项终解温差、状态码（整景计算后不变） |
| 质量门槛（草案第七节） | 窗口至少 3 对有效观测、至少 2 个独立近天底观测、条件数 ≤ 30、终解 200–380 K（都是 LS4T 模块里的常数） | 去重后每视角至少 8 个独立样本；三列与两个阶段的设计矩阵满秩；两个视角输入温度 ≥ `inputMinimumK`（285 K）；四项终解在 `validRangeK`（285–400 K）内。后两项草案注明“适用区域待审”，所以留作参数 |

**输入**（列表型的两个元素依次是近天底、斜视；其余输入可给两个元素的数组，或两个视角共用的一个字段）：

| 输入 | 说明 |
|---|---|
| `temperature`（必需，列表） | 各视角的方向地表温度 K（已做各自视角的大气与发射率校正）；`observationType = brightness_temperature` 时为地表出射亮温。斜视一项定义输出网格 |
| `viewZenith`（必需，列表） | 观测天顶角 |
| `lai`（必需） | 叶面积指数（0.05–10 之外的像元无效） |
| `emissivitySoil`、`emissivityLeaf` | 组分发射率，栅格或常数；缺失时用 `defaultEmissivitySoil/Leaf`（0.96 / 0.98）并写 `degraded` |
| `mask` | 云/无效掩膜，非 0 为无效 |
| `solarZenith`（`inv.lsct3` 必需）、`viewAzimuth`、`solarAzimuth`（`inv.lsct3`） | 太阳与观测几何；两个方位角缺一时按相对方位角 90° 计算并写 `degraded`。两组分算法只用观测天顶角 |
| `nadirNativeRow`、`nadirNativeCol`、`matchDistance` | 已配准给法的可选项：各格点对应的原生近天底像元行列号（用于去重，同一原生像元映射到多个格点时只算一次独立观测）和配准距离 km（超过 `maxMatchDistanceKm` 的格点不参与）。不给行列号时按每个格点都是独立观测处理，并在摘要里注明 |
| `latitude`、`longitude`、`nadirLatitude`、`nadirLongitude` | 条带给法（四个同时给）：这时各输入的“近天底”一项在近天底原生网格上（尺寸可与斜视网格不同），任务用 LS4T 的 `streamsensors.slstr.swath.nadir_to_oblique` 按实际地理位置把近天底像元配到斜视网格，距离上限 `maxMatchDistanceKm`（缺省 2 km，草案的待审起始值） |

参数：`wavelengthUm`（缺省 10.8）、`observationType`（`lst` / `brightness_temperature`）、两个缺省发射率、`maxMatchDistanceKm`；`inv.lsct3` 另有 `inputMinimumK`、`validRangeK`。没有 `version`、没有 2.0 / 2.1 / 3.0 / 3.1 的开关，也没有选择执行方式的参数。LS4T 的两组分代码把波长写成模块常数 10.8 μm，`wavelengthUm` 取别的值时任务在运行期间临时替换该常数、结束后恢复，摘要里有 `wavelengthNote`；批处理核的处理见 3.5.1。

**从 SLSTR 景直接进**：`sensors.read`（`sensor=SLSTR`，`view=nadir` 与 `view=oblique` 各一次）给出两个视角原生网格上的亮温、观测天顶角、经纬度和云掩膜；各视角的方向 LST 用 `inv.split_window` 算；然后用条带给法把两个视角的 LST、`view_zenith_deg`、`latitude_deg` / `longitude_deg`、`cloud_mask` 交给 `inv.lsct2`，配准在任务里完成。`inv.lsct3` 还需要太阳天顶/方位角与观测方位角的栅格，`sensors.read` 的 SLSTR 读取器不输出这些量（LS4T 的三组分案例读的是它自己预处理目录里的 `sza/saa/vaa_*.tif`），需要另行准备。这条路径只用合成条带验证过（近天底网格比斜视多一列），没有用真实 SLSTR 景跑过；LS4T 的逐景批处理 `slstr_lsct2_scene.batch_cli`（LS4T 预处理目录布局、全球 0.01° 辅助栅格）仍随包同步，但没有接成任务。

**质量位**（LS4T `QualityFlag`）：输入无效或未配准 `INPUT_INVALID`，掩膜标记 `CLOUD`，条带边缘两个像元宽的范围与窗口样本不足 `LOW_SUPPORT`，条件数超限或秩亏 `ILL_CONDITIONED`，终解越出有效范围（`inv.lsct3` 还包括输入温度低于下限）`OUT_OF_RANGE`，求解失败 `RETRIEVAL_FAILED`。摘要 `result` 里有各状态的像元数（`statusCounts`）、边界激活/重求与触边计数（`boundActivePixels`；`boundRefits`、`touchingBounds`）、求解抛错的像元数 `failedPixels`、带约束求解不收敛的像元数 `unconvergedPixels`；`inv.lsct2` 另有与 LS4T 相同格式的 `fitQa.windows`。

**验证**（2026-12-06，输出在 `D:\cases\streamstudio\single-reference-slim\python`；当时的测试 `test_component_tasks.py` 与合成算例 `synthetic_cases.make_lsct2 / make_lsct3` 在 `python/stream-core/tests`，已于 2026-12-06 删除）：

- 合成算例是 16×24 的双视角场，按列分三个区，区内组分温度为常数，LAI 逐像元变化，掩掉一个像元。只在 5×5 窗口整个落在同一区内的像元上与真值比较。
  - `inv.lsct2`：一区 (Ts, Tv) = (310, 300) K，47 个像元与真值的最大差 0.0000 K（float32 输出）；二区真值温差 −8 K、三区 26 K，都越界——留出中心的窗口解（诊断波段）仍等于真值，终解温差分别落在 −3.999 K 与 14.999 K，边界激活 118 个像元。波长换成 12.0 μm，以及 10.8、8.7 μm 的亮温输入，一区同样还原真值（差 < 0.001 K）。
  - `inv.lsct3`：一区 (Tss, Tsh, Tv) = (316, 302, 302) K（阴影土壤与植被同温），47 个像元三个组分和混合土壤与真值的最大差 0.0000 K；二区 (318, 306, 301) K 三者各不相同但都在边界内，不触发重求，与真值最大差 2.38 / 3.13 / 0.23 K——这是分阶段法本身的偏差（阶段一把阴影土壤和植被并成一个组分），不是实现误差；三区真值阳照−阴影 32 K 越界，两个阶段都重求，所有有效解满足三条边界。
- `inv.lsct2` 与直接调用 LS4T 一致（整景计算后的口径，数字见 3.5.1）：对合成算例的同一批输入，任务的两个波段与 LS4T 整景入口 `slstr_lsct2_batch.fit_swath` 逐位相同；与标量函数 `slstr_lsct2_v2_2.fit_swath` 接受的像元相同、各状态计数相同，边界未激活的像元逐位相同，边界激活的像元最多差 float32 的一个末位（3×10⁻⁵ K）。逐像元回退路径与标量函数整幅调用逐位相同（18×23、有噪声、18% / 80% 像元无效、近天底按 2×2 重复映射的四个随机场）。
- `streaminv.lsct3_staged` 与案例脚本一致：案例脚本和 EVO 归档都在本机，`python/stream-core/tests/lsct3_evo_check.py`（已删除）用案例脚本自己的函数（`compare_window_methods.compare_scene`）和本模块分别对 275 景 10×10 窗口求 3.2 解。中心入选 141 景，状态（124 有效、15 超出输出范围、2 样本不足）、去重后的样本数、条件数、阳照土壤份额、两个阶段是否重求、触边项全部相同；按 LS4T `build_view` 的 float32 存储计算时，124 景的四项温度、三项温差和窗口残差**逐位相同**；任务实际使用的 float64 与之最大差 1.4×10⁻⁵ K。没有重跑案例脚本的 `main`（它会改写案例目录里的结果文件）。
- 条带给法与已配准给法结果逐位相同；给原生行列号与配准距离时与 LS4T 整景入口逐位相同；单个像元求解抛错只置 `RETRIEVAL_FAILED` 并计数，其余像元照常输出；`inv.lsct3` 的带约束求解不收敛计入 `unconvergedPixels` 并给出警告（后两项在逐像元 / 逐窗口回退路径上验证）。
- 不收敛确实会出现：在一个 60×80、真值全部越界（阳照−阴影 32 K）的合成场上，4256 个窗口里有 15 个（0.35%）在阶段二被 SLSQP 报 “Positive directional derivative for linesearch”，按草案标为无效；EVO 的 141 景里没有出现。求解器的设置（SLSQP、`ftol=1e-12`、最多 250 次迭代）与案例脚本相同，没有为提高收敛率另加重试，以保持与参考一致。整景编译核不用 SLSQP 解这些窗口（见 3.5.1），所以走整景核时这类“SLSQP 自己不收敛”的无效像元基本不再出现。

### 3.5.1 整景计算（2026-12-06）

原先两个任务都是逐中心像元的 Python 循环（`inv.lsct2` 每个中心切 5×5 子块调一次 LS4T 的标量函数，约 0.2–0.8 ms；`inv.lsct3` 自由解可行时约 0.27 ms，两个阶段都重求时约 2.5–4.5 ms），一景约 10⁶ 个像元要几分钟到一个多小时。现在改为整景编译核，同一景几秒钟算完。**整景计算需要 numba**；没有 numba 时任务照常完成，只是退回原来的逐像元 / 逐窗口路径（见“执行方式与回退”）。安装包今后不带 Python 库，由用户安装（设计稿第 7 节第 7 条），具体的安装流程待定；应用这一侧目前只做到“能查出缺什么”（第 3 节的 `modules`、`missingAccelerators`）。

**`inv.lsct2`**：整幅数组一次交给 LS4T 的批处理核 `slstr_lsct2_batch._solve`（只启用 2.2），调用步骤与 LS4T 自己的整景入口 `slstr_lsct2_batch.fit_swath` 相同——编译核给出每个中心的状态、温度、窗口残差、边界是否激活；带边界的中心解用编译的 `_bounded_center`（沿激活的那条温差边做黄金分割搜索），自由解超出数值温度范围或不能换算成温度的像元（核里的 `FAILURE`）用 LS4T 的 `v21._finalize(v22.bounded_temperature, …)`（scipy SLSQP）完成。适配层只是保留了逐像元状态（`fit_swath` 只返回计数），同步过来的 LS4T 文件没有改。任务不设拟合质量门槛（与标量路径一样），两个上限传 +inf。

- 波长：批处理核在导入时按 `v20.WL = 10.8` 算好 Planck 常数 `C1`、`C2`，numba 编译时把它们冻结进机器码，`cache=True` 还会落盘；运行期间临时替换 `v20.WL` 对它无效。处理办法：(1) 适配层保证批处理核在替换波长**之前**导入，所以它自己的常数和磁盘缓存永远对应 10.8 μm；(2) `wavelengthUm` 不是 10.8 时，取各编译函数的原始 Python 函数（`Dispatcher.py_func`），连同一份把 `C1`、`C2` 换成该波长的模块全局字典重新 `njit`（不用磁盘缓存，每次运行多花 1.4–3.1 s 编译），函数体仍是 LS4T 的原代码；(3) 无论哪个波长，核在首次使用时先过自检——一个 8×12 的小合成场上与标量函数 `v22.fit_swath` 比较，可行区还原真值、越界区贴在温差上界、两者都接受处温度差 < 0.01 K——常数不对（包括误用了别的波长的缓存）时自检不过，任务退回逐像元求解。
- LS4T 的编译核与标量函数是同一算法的两种写法（窗口拟合：正规方程 / lstsq；中心 MAP：信息形式 / 增益形式；边界解：黄金分割 / SLSQP）。差别的量级见下面的“一致性”。

**`inv.lsct3`**：`streaminv/lsct3_scene_kernel.py` 的编译核 `_solve_centers`（`prange` 并行，核内不抛异常，全部用状态码）。算法定义、常数、门槛都取自 `lsct3_staged`，运行时作为参数传进核里（核内不冻结任何算法常数，换波长不需要重新编译）。每个中心像元：

1. 5×5 窗口观测行：近天底按原生像元去重（中心优先，其余按配准距离从小到大，同距按行优先顺序），斜视取全部有效位置；与 `lsct3_staged.window_rows` 逐行相同。
2. 每视角独立样本数门槛；三个设计矩阵（三列、阶段一、阶段二）的奇异值、秩判定（`σ_min ≤ ε·n·σ_max`）与条件数。线性代数不用 LAPACK：窗口矩阵最多 50×3，奇异值与最小二乘都用单边 Jacobi 旋转，精度与 LAPACK 的 SVD 同级，没有线程安全与 BLAS 线程数的问题（开发机 numpy 自带的 OpenBLAS 只允许 24 个线程，本机有 128 个逻辑核）。
3. 两个阶段的自由解与可行性判定（与 `constrained` 里的 `feasible` 同一判据）；自由解可行就直接采用。
4. 自由解越界时的带约束重求，编译实现：两个阶段都是二维问题，目标函数在辐射空间是凸二次型，经逐坐标单调的 Planck 变换后在温度空间只有一个驻点（自由解），所以约束最优解一定在可行域边界上。沿每条约束边（线性温差边显式；混合土壤 − 植被的非线性边给定一个变量可显式解出另一个）扫描目标函数，找出每段可行边上的局部极小（边内极小用解析导数二分求根，段端点即两条约束的交点用可行性二分定位），对每个候选点验 KKT 条件，取目标函数最小者。
5. 编译解的自检，全部通过才采用：最优候选满足 KKT，且按 `constrained` 的同一判据可行；可行域边界上只有这一个满足 KKT 的局部极小（唯一局部极小就是全局极小，SLSQP 收敛时也只能到这一点）；没有候选落在数值温度上下限（120、550 K）上；扫描没有数值异常。任何一项不过，该窗口交给 `lsct3_staged` 的逐窗口 Python 函数（scipy SLSQP）整窗重算，SLSQP 也失败的按原规则标 `optimizer_failed`。阳照土壤份额无效、观测含非有限值的窗口同样交给逐窗口函数，状态与消息文本和逐窗口路径完全相同。
6. 输出筛选、触边位图、窗口辐射残差。

没有照搬 LS4T `cases/slstr/amazon/solve_lsct3.py` 的 `solve_scene`（那是软先验方案，不是 3.2），只参考了它“整景 + 分块”的组织方式。编译解不依赖 SLSQP 的线搜索，所以参考实现里“SLSQP 已经走到最优点、但线搜索报失败”的窗口（下面的验证里约 0.06%）在整景核里是有效解。

**执行方式与回退**（同一算法的不同执行方式，不是版本；请求里没有对应的参数）：

| `result.executionPath` | 含义 | `degraded` |
|---|---|---|
| `scene-kernel` | 整景编译核。个别像元 / 窗口由参考函数重算时仍是这个值，数量在 `result.execution` 的 `referencePixels` / `referenceWindows`、`referenceReasons` 里；某一批中心在核里出错时这批改由参考函数计算，另写 `scene-kernel-partial` | 无（或 `scene-kernel-partial`） |
| `per-pixel-fallback`（`inv.lsct2`）、`per-window-fallback`（`inv.lsct3`） | 整景核不可用，退回逐像元 / 逐窗口 Python 路径。原因在 `result.execution.reason`：缺 numba、核的自检不过、编译失败、每一批都运行出错 | `scene-kernel-unavailable`，消息如“缺 numba，整景核不可用，已退回逐窗口求解，耗时显著增加；安装 numba 后可恢复整景计算” |

- `result.execution` 另有 `prepareSeconds`（首次使用时编译或读缓存加自检）、`kernelSeconds`、`referenceSeconds`、numba 版本；`inv.lsct3` 还有 `threadingLayer`、`threads`、编译边界解的窗口数 `compiledBoundedWindows`。
- 并行线程层：开发机上 tbb、omp、workqueue 三种都能用（缺省选到 tbb）。三种都不可用时 `inv.lsct3` 的核改用同一函数的非并行编译（不用磁盘缓存），任务照常完成，`threadingLayer` 里写明；用 `NUMBA_THREADING_LAYER` 设一个不存在的线程层验证过。`inv.lsct2` 的 LS4T 批处理核本来就是单线程。
- numba 的磁盘缓存：`cache=True` 缺省写在源文件旁的 `__pycache__`，装到 Program Files 后不可写。服务端桥接层给 Python 子进程设 `NUMBA_CACHE_DIR = <数据根>\numba-cache`（数据根是桌面端传来的 `STREAM_STUDIO_DATA_ROOT`，否则 `%LOCALAPPDATA%\StreamStudio`）；命令行直接运行时 `streamcore.run`（以及任何经 `streamcore.optional` 导入 numba 的地方）在没有设置该变量时取同一位置，建不出来就退到系统临时目录下的 `StreamStudio\numba-cache`。已设置的 `NUMBA_CACHE_DIR` 不动。
- 排障：环境变量 `STREAM_STUDIO_PYTHON_DISABLED_MODULES=numba` 让 numba 按缺失处理（不用卸载就能走回退路径）。

**一致性**（2026-12-06，开发机 miniconda：Python 3.11、numpy 2.2.6、scipy 1.17.1、numba 0.65.1；输出在 `D:\cases\streamstudio\component-scene-kernel`）：

- `inv.lsct2`，整景核对逐像元路径（即逐窗口调用 LS4T 的 `v22.fit_swath`）：11 个 200×300 的随机场（各约 4.76 万个中心；含噪声、18% / 80% 无效像元、近天底 2×2 重复映射、温差越界、解超出 200–380 K、近共线权重、12.0 与 8.7 μm）。其中 9 个场状态码、边界激活标志全部相同；边界未激活的像元温度（float32）逐位相同，边界激活的像元 99% 逐位相同、其余差一个 float32 末位（3.05×10⁻⁵ K）；窗口残差最大差 1.3×10⁻⁹。10.8 μm 的 8 个场与 LS4T 整景入口 `slstr_lsct2_batch.fit_swath` 逐位相同。另外 2 个“离群”场（1.5% 的像元辐射被乘以 0.02–6，中心 MAP 的自由解远离可行域）各有 28 / 47747、32 / 47493 个像元状态不同：LS4T 的黄金分割给出解而标量函数的 SLSQP 不收敛（26 个）、黄金分割的解超出 200–380 K 而 SLSQP 不收敛（31 个，两边都是无效）、核里走 scipy 回退的像元：同一个 SLSQP 函数，输入的中心后验均值与协方差分别由编译核和标量函数算出，一个收敛一个不收敛（3 个，没有进一步核对两份输入相差多少）。这些差别来自 LS4T 两条路径本身：10.8 μm 的那个离群场上整景核的结果与 LS4T 整景入口逐位相同。
- `inv.lsct3`，整景核对逐窗口实现：三个 300×400 的随机场（自由解基本可行 / 混合 / 大面积越界，各约 10.24 万个窗口；含噪声、无效像元、近天底 2×2 重复映射、未配准像元、取整到 0.1 km 的配准距离）。样本数、重求标志、触边位图全部相同；状态码不同的窗口 0 / 4 / 58 个，全部是“逐窗口实现的 SLSQP 报不收敛（`optimizer_failed`）、整景核给出有效解”。自由解可行的 183 513 个窗口温度最大差 1.1×10⁻¹¹ K；重求的 123 360 个窗口最大差 7.5×10⁻⁶ K、99% 分位 9×10⁻⁷ K（SLSQP `ftol=1e-12` 的收敛精度）；条件数相对差 ≤ 8×10⁻¹⁵。回退到 SLSQP 的窗口为 0。
- 编译边界解与 SLSQP 逐阶段对照（大面积越界的那个场，两种解法面对相同的子问题）：阶段一 75 206 个、阶段二 42 282 个越界子问题，编译解全部通过自检；与 SLSQP 的温度最大差 1.2×10⁻⁶ / 1.3×10⁻⁶ K；目标函数相对差（编译 − SLSQP）最大 1.7×10⁻¹¹ / 6.1×10⁻¹⁰，没有一个比 SLSQP 差。SLSQP 不收敛 58 个（都在阶段二：56 个 “Positive directional derivative for linesearch”，2 个到迭代上限），它停下的点全部可行，且离编译解不超过 3.4×10⁻⁸ K——SLSQP 实际已经到了最优点，只是没能确认收敛。
- EVO 案例脚本（`lsct3_evo_check.py`，275 景）：逐窗口实现的结论与之前相同（中心入选 141 景：124 有效、15 超出输出范围、2 样本不足；float32 存储下四项温度逐位相同）。整景核：状态、样本数、重求标志、触边项全部相同；float32 存储下 124 景的温度按 float32 逐位相同，float64 最大差 8.1×10⁻⁷ K（58 景触发重求）。
- 边界情况（过小的景、全无效、观测含 NaN / inf、原生行列号全负、配准距离全 NaN、输入温度全 NaN）：整景核与参考路径结果一致，任务不中止。

**耗时**（开发机 Threadripper 9980X，1200×900 的合成景、约 101.8 万个中心像元；新路径是任务从读入到写出的总时间，旧路径是抽 4000 个中心实测后外推的求解时间）：

| 任务与景 | 旧路径（miniconda / 随包运行时） | 新路径首次（含编译） | 新路径（命中缓存） |
|---|---|---|---|
| `inv.lsct2`，自由解基本可行 | 3.5 / 3.6 分钟（0.21 ms/像元） | 6.3 s（编译与自检 3.4 s） | 2.9 s（核 0.63 s） |
| `inv.lsct2`，大面积越界 | 14.1 / 12.7 分钟（0.75–0.83 ms/像元） | — | 3.7 s（核 1.4 s） |
| `inv.lsct3`，自由解基本可行 | 4.6 / 4.4 分钟（0.26–0.27 ms/窗口） | 16.1 s（编译与自检 11.9 s） | 3.9 s（核 0.06 s） |
| `inv.lsct3`，大面积越界（81% 的窗口重求） | 45.3 / 41.6 分钟（2.5–2.7 ms/窗口） | — | 6.9 s（核 2.8 s） |

命中缓存后的几秒钟主要是读写栅格和算权重。`inv.lsct3` 的核用了全部 128 个逻辑核；`inv.lsct2` 的 LS4T 批处理核单线程，约 0.6–1.4 μs/像元。`.packaging/python` 里没有 numba（不随包带），那里走的是回退路径：120×90 的四个合成景耗时 5–22 s（与上表的每像元时间一致），`degraded` 里有 `scene-kernel-unavailable`，产品与开发机整景核的结果相比状态相同、温度最多差 float32 的一个末位（大面积越界的 `inv.lsct3` 有 9 / 9454 个窗口是上面说的 SLSQP 不收敛）。没有用真实 SLSTR 景测过。

## 4. 健壮性

- 可选输入缺失时用参数里的常数继续算，写进 `degraded`。
- 按行块计算：某块出错时逐行重试，单行仍失败只置 `RETRIEVAL_FAILED` 质量位，其余结果照常输出；单个像元失败由 LS4T 算法自己置质量位。
- 组分温度任务：整景编译核内不抛异常，单个像元 / 窗口失败只是状态码；核不可用（缺 numba、自检不过、编译或运行出错）时退回逐像元 / 逐窗口路径并写 `degraded`（`scene-kernel-unavailable`），某一批中心出错时只有这一批改由参考函数计算（`scene-kernel-partial`）。回退路径上单个窗口抛错只置该像元的 `RETRIEVAL_FAILED` 并写 `degraded`（`pixels-failed`）；带约束求解不收敛的像元标为无效并计数。
- 找不到 Python、自检失败或任务缺库时：有引擎实现的任务改由引擎执行并在 `summary.json` 标注；Python 运行失败时同样自动再排一个引擎任务；没有引擎实现的任务直接报错，说明缺什么。
- 可选库缺失（映射表 `optionalImports` 的 rasterio、numba，以及只在读到某种原始格式时才导入的 netCDF4、satpy、pyepr）不会让包导入失败。缺 numba 只影响速度：`--status` / `--list-tasks` 的 `missingAccelerators` 会列出它。任务必需的库缺失时任务不能运行，`missingModules` 报出缺哪些（第 3 节的表）。

## 5. 运行时查找（server/python-bridge.mjs）

依次试：仓库里整理好的随包运行时 `.packaging/python/python.exe` → 安装后的 `<resources>/python/python.exe` → 环境变量 `STREAM_PYTHON` → 开发机 `C:\work\miniconda\python.exe`，取第一个能 `import numpy, streamcore` 的。启动前把解释器目录、`Library\bin`、`Scripts` 放到 `PATH` 最前（conda 环境未激活时 numpy、GDAL 会直接崩溃，退出码 0xc06d007f），设置 `GDAL_DATA`、`PROJ_LIB`/`PROJ_DATA`、`PYTHONPATH`（开发机为 `python/stream-*`，安装后为 `<resources>/python/stream-packages/*`）、`PYTHONUTF8=1`、`PYTHONNOUSERSITE=1`、`NUMBA_CACHE_DIR`（用户数据根下的 `numba-cache`，见 3.5.1）。`STREAM_STUDIO_PYTHON_DISABLED=1` 可强制不用 Python（排障用）；`STREAM_STUDIO_PYTHON_DISABLED_MODULES=numba` 让指定的可选库按缺失处理（对必需库只让 `--list-tasks` / `--status` 把它报成不可用、任务不就绪，并不阻止代码真正导入它；要模拟“没装”须另加导入拦截）。需要 JAX 的任务另外可用 `STREAM_JAX_PYTHON` 指定的单独解释器（见 3.4）。

过渡说明（2026-12-06）：用户已定 Python 库以后不随安装包带，由用户按环境清单自己安装，应用只检查并报告缺什么（第 3 节的 `modules` / `missingModules`）。上面的查找顺序和第 6 节的随包运行时是现行做法，在那件事做完之前保持不变；届时查找顺序、`electron-builder.yml` 与 `.packaging/python` 一并调整。

## 6. 随包运行时

```bat
node tools\build-python-runtime.mjs --channel https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge/
set STREAM_PYTHON_RUNTIME=<上一步给出的环境目录>
npm run stage:package                      :: 或 node tools\stage-package-assets.mjs --python-only
```

- `tools/python-runtime.json` 定义内容：Python 3.12、numpy、scipy、GDAL、h5py、netCDF4、scikit-learn（openblas，不要 MKL）；不加 pandas、matplotlib；JAX 不进默认安装包；numba 也不在其中（2026-12-06 定：Python 库今后不随安装包带，不再往随包运行时里加新库），所以用这个运行时跑组分温度任务走的是逐像元 / 逐窗口回退。
- `tools/build-python-runtime.mjs` 用 conda 建干净环境（缺省 `%LOCALAPPDATA%\stream-studio-build\python312`）。离线或下载失败时退出码 2；此时可设 `STREAM_PYTHON_RUNTIME=C:\work\miniconda` 降级整理（版本 3.11、体积更大，`runtime-manifest.json` 标 `fallback-dev-miniconda`）。
- `tools/stage-package-assets.mjs` 不整目录复制 `Library\bin`：取解释器、DLLs、标准库（去掉 test、idlelib、tkinter 等）、白名单与 conda 依赖闭包里的 site-packages，再从全部 `.pyd/.dll` 的导入表（含延迟导入）补齐依赖 DLL；导入表看不到、运行时才加载的 DLL（openblas 等）按 `dynamicDlls` 带上。另带 `Library\share\gdal`、`proj` 和 `python/stream-*` 各包（放在 `stream-packages/`）。最后在只含运行时目录与 `System32` 的 `PATH` 下做导入与 GDAL 读写自检，结果写进 `.packaging/python/runtime-manifest.json`。
- `electron-builder.yml` 把 `.packaging/python` 带到 `<resources>/python`。

2026-12-06 实测（conda-forge 镜像，Python 3.12.16、numpy 2.5.5、scipy 1.18.1、GDAL 3.13.3、h5py 3.16.0、netCDF4 1.7.5、scikit-learn 1.9.1）：整理后 4432 个文件、279 MB，7z 压缩约 57 MB；同一工作树分别带与不带 Python 构建安装包，为 246.7 MB 与 179.8 MB，增量 66.9 MB。用安装包解包目录 `win-unpacked\resources\python`、`PATH` 只含 `System32` 时，六个 P1 合成算例全部完成，结果与开发机一致。没有在真正未装 Python 的另一台机器上安装验证。P4 的五个合成算例在 `.packaging\python`（`PATH` 只含运行时目录与 `System32`，包用仓库里的 `python/stream-*`）下同样全部完成；`.packaging/python/stream-packages` 是整理时的快照，改了 `python/stream-*` 之后打包前要重新运行 `stage:package`。

2026-12-06 按单一参考原则精简后重新整理（`STREAM_PYTHON_RUNTIME=C:\work\streamsim\scratch\py\python312-build`，不设这个变量会降级到开发机 miniconda 且 scipy 自检不过）：4366 个文件、292 MB（278.5 MiB），`stream-packages` 下是 `stream-core`、`stream-inv`、`stream-normal`、`stream-fusion`、`stream-apps`、`stream-sensors` 六个，没有 `stream-tirt`；`PATH` 只含运行时目录与 `System32` 时 `--list-tasks` 给出 12 个任务（组分温度只有 `inv.lsct2`、`inv.lsct3`），两个新任务的合成算例都完成，产品与开发机 miniconda（numpy 2.2 / scipy 1.17）的结果逐位相同。**这一结论只对当时的快照成立**：之后 3.5.1 的整景计算改动没有重新整理，`.packaging/python/stream-packages` 现在是旧快照（`stream-core` 的 `context.py`、`optional.py`、`run.py`、`tasks/__init__.py`、`tasks/component_tasks.py` 与仓库不同，`stream-inv` 的 `lsct3_staged.py` 不同、缺 `lsct3_scene_kernel.py`；2026-12-06 审计）。在随包运行时去掉之前，打包前必须重新运行 `stage:package`。

## 7. 测试

2026-12-06 起测试只保留 `tests/` 下的编号工程（见 `tests/README.md`），不另写脚本测试。原来的 `tools/test-python-bridge.mjs`、`python/stream-core/tests`（合成算例、组分温度专项、依赖核对、`lsct3_evo_check.py` 等）、`python/tests-ls4t`（同步来的 LS4T 测试）与汇总脚本 `tools/run-all-tests.mjs` 已删除。Python 任务用这些工程经服务端或 `python -m streamcore.run` 运行核对；直接运行时先按第 5 节设置 `PATH`、`GDAL_DATA` 与 `PYTHONPATH`。`python/stream-jax/tests`（StreamJAX 自带测试，见 3.4）不在此次删除范围内。
