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
| `python/stream-jax`、`python/stream-sim` | 已有，不动 | — |
| `python/stream-growth/streamgrowth` | STREAM 植被生长模块（2026-12-08）：作物分支 `cropgrow`（模型）与 `crop`（点 / 栅格入口）、果园分支 `orchard`、森林分支 `threepg`（3-PG）、气象 `weather`、日长与参考蒸散 `atmosphere`、根区水桶 `soilwater`、土壤质地 `soils`、参数 `data/crop_parameters.json`、`data/orchard_parameters.json`、`data/threepg_species.json`；`wofost` 只作物候对照（PCSE），见 3.6 | 自有 |

依赖方向：`streamcore` 最底层；`streaminv`、`streamnormal`、`streamapps` 只依赖它；`streamfusion` 依赖 `streamnormal`；`streamsensors` 在最上层。`streamgrowth` 只依赖 numpy（物候对照用的 `streamgrowth.wofost` 另需 pcse，任务不用），任务适配层在 `streamcore/tasks/growth_tasks.py`。原 `stream-inv` 目录里的 autograd 单像元演示保留在 `python/stream-inv/examples/autograd-demo`。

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
| 两者的顶层 | `modules` | 任务表里出现的全部第三方库（按导入名）：`{available, version, role, package, error}`。`role = required` 表示至少有一个任务必须用它，`accelerator` 表示只用于加速（目前只有 numba），`optional` 表示推荐算法要用、缺了降级为备选算法（注册表支持，2026-12-08 起没有任务使用）；`package` 是安装用的包名（`osgeo` → `gdal`、`sklearn` → `scikit-learn`） |
| `--list-tasks` 的每个任务 | `modules`、`accelerators`、`optionalModules` | 必需库、加速库与可选库的声明（注册表 `TaskSpec.modules` / `accelerators` / `optional_modules`），见下表 |
| `--list-tasks` 的每个任务 | `missingModules`、`missingAccelerators`、`missingOptional` | 当前解释器里缺的必需库、加速库、可选库 |
| `--status` 的 `tasks.<任务>` | `ready`、`missing`、`missingAccelerators`、`missingOptional` | `ready` 只看必需库与包；加速库缺失时任务仍就绪，照常运行但较慢（见 3.5.1）；可选库缺失时任务仍就绪，改用备选算法（见 3.6）。服务端对未就绪的任务不交给 Python：有引擎实现的改由引擎执行，没有的报出缺什么 |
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
| `growth.crop` | numpy | — | 点模式只用 numpy；栅格模式读写 GeoTIFF 要 GDAL（没有时 `streamcore.geotiff` 退回 .npy）。未做逐库拦截的动态核对 |
| `growth.orchard` | numpy | — | 同 `growth.crop` |
| `growth.forest` | numpy | — | 3-PG 是自有实现 |
| `growth.grass`、`growth.scene` | numpy | — | 同 `growth.crop` |
| `growth.stream` | numpy、GDAL | — | 读影像工程的地表类型栅格 |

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
| `inv.split_window` | 分裂窗地表温度 | `streaminv.lst`（LS4T 广义分裂窗）；系数可为 LS4T `.npz`、引擎 JSON 或旧版 SLSTR 66×15 文本。发射率：直接给有效发射率，或由土壤/叶片发射率、LAI 与 sza/saa/vaa 按引擎同一套 TiRT 四组分热权重（`streaminv.rt.hom.component_emissivities`，2026-12-10 起）计算；缺太阳几何时按常数并标注降级 | `runSplitWindow`（可回退；引擎回退只支持直接给有效发射率） |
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
| `sensors.read` | 传感器数据读取 | `streamsensors.<传感器>` 的 `read_data_product` / `read_native_product`、`add_lst_auxiliary`；双通道传感器可顺带分裂窗 LST（发射率与 `inv.split_window` 同一实现；出错只降级 `lst-failed`）；MSG 原始输入须给静态几何 `staticFile`（含 latitude_deg、longitude_deg、view_zenith_deg 波段），可给逐时次云掩膜 `cloudMask`，缺时按 BT10.8 < 250 K 粗判冷云并降级 `cloud-mask-threshold` | 无 |
| `twin.crop` | 作物地块数字孪生 | [实况续算、气象推演、玉米三维工程](crop-twin.md) | 无 |
| `growth.crop` | 作物生长（STREAM 植被生长模块） | `streamgrowth.cropgrow`（作物分支，自有）；点模式或栅格（逐像元）模式；见 3.6 | 无 |
| `growth.orchard` | 果园生长（STREAM 植被生长模块） | `streamgrowth.orchard`（果园分支，自有）；点模式或栅格模式；见 3.6.2 | 无 |
| `growth.forest` | 森林生长（STREAM 植被生长模块 · 3-PG） | `streamgrowth.threepg`（森林分支，自有实现，逐像元向量化，与 r3PG 对照一致）；点模式或栅格模式；见 3.6.3 | 无 |
| `growth.grass` | 草地生长（STREAM 植被生长模块） | `streamgrowth.grass`（草地分支：草本、灌丛）；见 3.6.4 | 无 |
| `growth.scene` | 整景植被生长 | `streamgrowth.scene`：按土地覆盖把像元分派到四个分支；见 3.6.6 | 无 |
| `growth.stream` | 植被生长 → STREAM 影像模拟 | 读影像工程，生成 LAI、土壤水分栅格与新的影像工程；见 3.6.6 | 无 |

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
| 质量门槛（草案第七节） | 窗口至少 3 对有效观测、至少 2 个独立近天底观测、条件数 ≤ 30、终解 200–380 K（都是 LS4T 模块里的常数） | 去重后每视角至少 8 个独立样本；三列与两个阶段的设计矩阵满秩；两个视角输入温度 ≥ `inputMinimumK`（285 K）；四项终解在 `validRangeK`（缺省 200–380 K，2026-12-08 参数统一为产品有效域，原 285–400 K）内。后两项草案注明“适用区域待审”，所以留作参数 |

**输入**（列表型的两个元素依次是近天底、斜视；其余输入可给两个元素的数组，或两个视角共用的一个字段）：

| 输入 | 说明 |
|---|---|
| `temperature`（必需，列表） | 各视角的方向地表温度 K（已做各自视角的大气与发射率校正）；`observationType = brightness_temperature` 时为地表出射亮温。斜视一项定义输出网格 |
| `viewZenith`（必需，列表） | 观测天顶角 |
| `lai`（必需） | 叶面积指数（0.05–10 之外的像元无效） |
| `emissivitySoil`、`emissivityLeaf` | 组分发射率，栅格或常数；缺失时用 `defaultEmissivitySoil/Leaf`（0.955 / 0.975；2026-12-08 参数统一，原 0.96 / 0.98）并写 `degraded` |
| `mask` | 云/无效掩膜，非 0 为无效 |
| `solarZenith`（`inv.lsct3` 必需）、`viewAzimuth`、`solarAzimuth`（`inv.lsct3`） | 太阳与观测几何；两个方位角缺一时按相对方位角 90° 计算并写 `degraded`。两组分算法只用观测天顶角 |
| `nadirNativeRow`、`nadirNativeCol`、`matchDistance` | 已配准给法的可选项：各格点对应的原生近天底像元行列号（用于去重，同一原生像元映射到多个格点时只算一次独立观测）和配准距离 km（超过 `maxMatchDistanceKm` 的格点不参与）。不给行列号时按每个格点都是独立观测处理，并在摘要里注明 |
| `latitude`、`longitude`、`nadirLatitude`、`nadirLongitude` | 条带给法（四个同时给）：这时各输入的“近天底”一项在近天底原生网格上（尺寸可与斜视网格不同），任务用 LS4T 的 `streamsensors.slstr.swath.nadir_to_oblique` 按实际地理位置把近天底像元配到斜视网格，距离上限 `maxMatchDistanceKm`（缺省 2 km，草案的待审起始值） |

参数：`wavelengthUm`（缺省 10.5；2026-12-08 参数统一，原 10.8）、`observationType`（`lst` / `brightness_temperature`）、两个缺省发射率、`maxMatchDistanceKm`；`inv.lsct3` 另有 `inputMinimumK`、`validRangeK`。没有 `version`、没有 2.0 / 2.1 / 3.0 / 3.1 的开关，也没有选择执行方式的参数。LS4T 的两组分代码把波长写成模块常数（StreamStudio 副本 2026-12-08 起为 10.5 μm），`wavelengthUm` 取别的值时任务在运行期间临时替换该常数、结束后恢复，摘要里有 `wavelengthNote`；批处理核的处理见 3.5.1。`inv.lsct3` 的均质冠层热点参数缺省 0.2（原 0.25）。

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

- 波长：批处理核在导入时按 `v20.WL`（2026-12-08 起 10.5，原 10.8）算好 Planck 常数 `C1`、`C2`，numba 编译时把它们冻结进机器码，`cache=True` 还会落盘；运行期间临时替换 `v20.WL` 对它无效。处理办法：(1) 适配层保证批处理核在替换波长**之前**导入，所以它自己的常数和磁盘缓存永远对应 `v20.WL`；(2) `wavelengthUm` 不是 `v20.WL` 时，取各编译函数的原始 Python 函数（`Dispatcher.py_func`），连同一份把 `C1`、`C2` 换成该波长的模块全局字典重新 `njit`（不用磁盘缓存，每次运行多花 1.4–3.1 s 编译），函数体仍是 LS4T 的原代码；(3) 无论哪个波长，核在首次使用时先过自检——一个 8×12 的小合成场上与标量函数 `v22.fit_swath` 比较，可行区还原真值、越界区贴在温差上界、两者都接受处温度差 < 0.01 K——常数不对（包括误用了别的波长的缓存）时自检不过，任务退回逐像元求解。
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

### 3.6 STREAM 植被生长模块：作物、果园、森林、草地与整景（2026-12-08）

经过：2026-12-08 先接了 WOFOST（经 PCSE）+ SAFY 降级 + 3-PG；同日用户定改为**自己的植被生长模块**——WOFOST、LINTUL / SAFY、3-PG 各取所长，补上引擎需要而它们都不给的量（株高、茎 / 穗面积、枯叶面积、Cab、Vcmax25、Cw、Cdm），不依赖 PCSE（EUPL）和来源不明的参数文件，安装包里能跑。随后用户定了**至少要有**的种类：作物 玉米、水稻、小麦、大豆；植被 棉花、果园；林地 栎类、杉木、杨树、马尾松、桉树。之后补了草地分支，并加了整景入口与对接 STREAM 影像模拟的任务。四个分支、六个任务：

| 分支 | 任务 | ①推荐（默认） | 已标定 | ③只在代码里 / 不做 |
|---|---|---|---|---|
| 作物（一年生） | `growth.crop` | 作物分支 `streamgrowth.cropgrow` | 小麦（冬、春）、玉米（夏、春）、水稻（单季、东北粳稻、双季早 / 晚）、大豆（春、夏）、棉花 | `streamgrowth.wofost`：经 PCSE 调用 WOFOST 7.2，只用来核对物候实现；SAFY 已并入（同一种光能利用率碳来源），模块删除。AquaCrop、DSSAT、APSIM 不接 |
| 果园（多年生果树） | `growth.orchard` | 果园分支 `streamgrowth.orchard` | 苹果（黄土高原）、柑橘（赣南脐橙） | — |
| 森林 | `growth.forest` | 森林分支 3-PG `streamgrowth.threepg`（逐像元向量化，点 / 栅格） | 杉木、马尾松、桉树（尾巨桉）、杨树（欧美杨）、栎类（蒙古栎）；另有蓝桉、欧洲赤松、欧洲山毛榉（与 r3PG 对照用） | r3PG（GPL）只作对照；个体树模型、LPJ-GUESS / Biome-BGC 不接 |
| 草地（多年生草本、灌丛） | `growth.grass` | 草地分支 `streamgrowth.grass` | 典型草原（锡林浩特）、高寒草甸（海北）、灌丛、湿地草本、城市草坪（北京） | — |
| 整景 | `growth.scene` | `streamgrowth.scene`：按土地覆盖（缺省 IGBP）把像元分派到四个分支 | — | — |
| 对接影像模拟 | `growth.stream` | 读影像工程，生成 LAI、土壤水分栅格与新的影像工程 | — | — |

②备选（计划）：作物与果园的碳来源改用引擎逐日 GPP 的“耦合模式”。

**层级**：这一节是**模块层级**——回答“有没有这个功能”（各分支能不能算、整景能不能分派、能不能把结果交给影像引擎）。产品工作流程（**业务层级**，如用遥感 LAI 反演 / 同化订正生长状态、界面上的操作流程）另行考虑，不在这里。

各分支共用：`weather`（气象读取）、`atmosphere`（日长、FAO-56 参考蒸散）、`soilwater`（根区水桶，作物、果园、草地共用）、`soils`（土壤质地分级）。

2026-12-08 公式统一（规范 §1.21）：饱和水汽压在本包只有一处实现 `atmosphere.saturation_vapour_pressure_hpa`，与引擎同式的 Tetens es = 6.107·10^(7.5c/(237.3 + c)) hPa（`weather`、`threepg`、FAO-56 的 `svp_kpa` 都调用它，FAO-56 的斜率 Δ 取它的解析导数）；原 FAO 0.6108·exp(17.27c/(c + 237.3)) 与 6.1078·exp(17.269c/(237.3 + c)) 已删除。太阳赤纬 `atmosphere.solar_declination` 用 NOAA 分数年级数、日地距离订正 `inverse_relative_distance` 用 Spencer (1971) 级数（与引擎 `pixel_forcing.cpp`、`shortwave_split.h` 同一组系数，γ = 2π(doy − 1)/365），日长、天文辐射 Ra 与 3-PG 的日长都用它们；原 Cooper 23.45° 式、FAO 0.409·sin、1 + 0.033cos 与 3-PG 的 0.4·sin 已删除。FAO-56 ET0 的其余部分保持标准方法。数值影响：30 °C 时饱和水汽压差约 0.02 %，春秋分附近赤纬差 0.4–1.1°（日长差 2–4 min），日地距离差约 0.1 %。

#### 3.6.1 作物分支

**组成**（`cropgrow.py` 文件头有逐项来源）：

| 部分 | 做法 |
|---|---|
| 物候 | WOFOST 7.2 的写法：播种-出苗积温（`TBASEM`、`TEFFMX`、`TSUMEM`）；出苗后 DVS（0 出苗、1 开花、2 成熟），开花前 `TSUM1`、开花后 `TSUM2`，有效温度表 `DTSMTB`；`IDSL` ≥ 1 加日长修正（`DLO`、`DLC`，−4° 光周期日长），≥ 2 再加春化（`VERNSAT`、`VERNBASE`、`VERNDVS`、`VERNRTB`）；开花当天 DVS 取 1 |
| 碳来源 | 截获 PAR（0.5 × 总辐射 × (1 − e^(−K·GAI))，GAI = LAI + ½(茎 + 穗面积)）× `RUE` × 白天温度修正 `RUETEMPTB` × 随 DVS 的折减 `RUEDVSTB` × CO2（1 + β·ln(CO2/360)）× 水分（实际 / 潜在蒸腾）× 管理系数 `rueScale` |
| 分配 | 按 DVS 的 `FRTB`（根）、`FLTB` / `FSTB` / `FOTB`（地上部给叶 / 茎 / 储藏器官）；水分胁迫时根的比例按 WOFOST 加大（上限 0.6）；开花后到 `DVSTRANS` 把开花时茎重的 `FTRANSL` 按 DVS 进度转运到储藏器官；储藏器官按相对转化效率 `CVO_REL` 折算（WOFOST 的 CVO / CVL 之比：谷物 1，大豆 0.45，棉花 0.6——高蛋白、高油的籽粒合成成本高） |
| 叶面积与衰老 | 幼苗期（DVS < 0.2 且 LAI < 0.75）积温驱动的指数扩展（`RGRLAI`、`TBASE`），受同化物限制；之后叶重 × 比叶面积 `SLATB`。叶片相对死亡率取三者最大（LINTUL3）：开花后的发育老化 `RDRTB`（`DVSSEN` 起）、遮荫（LAI 超过 `LAICR`）、水分胁迫 `RDRWS`；枯叶按 `KDET` 脱落 |
| 土壤水（`soilwater.Bucket`） | 根区水桶 + 根下土层（可扎根深度取土壤与作物 `RDMCR` 的小者，根系 `RRI` cm/d 下扎到 `DVSROOT`，带入下层的水）；FAO-56 参考蒸散；潜在蒸腾 = ET0 × (1 − e^(−0.75·KDIF·GAI))，实际蒸腾按 WOFOST 的临界含水量（抗旱组 `DEPNR`）减少；土壤蒸发按 WOFOST 经典水量平衡（入水 ≥ 1 cm 当天取潜在值，否则按距上次湿润天数的 √t 递减）；超过田间持水量下渗、超过饱和产流 |
| 水分管理 | `rainfed` 雨养；`irrigated` 根区可用水比例低于 `autoIrrigationThreshold`（0.65）时灌到田间持水量；`irrigationEvents` 定时灌溉；`paddy` 水田（饱和、无水分胁迫）；`potential` 不算水 |
| 结构与生化（经验） | 株高：`HMAX` × 潜在曲线 `HTB`(DVS) 的增量 × (0.5 + 0.5 × 水分系数)；茎面积指数 = 茎重 × `SSA`；穗（荚、铃）面积 = `EAIMAX` × `EARTB`(DVS)；Cab = `CABMAX` × `CABTB`(DVS)；Vcmax25 = `VCMAX25` × `VCMTB`(DVS)；Cdm = 1 / 比叶面积；Cw = Cdm × `CW_RATIO` × (0.75 + 0.25 × 水分系数)；PROSPECT N = 1.5 → 2.0（开花到成熟） |
| 产品 | 产量按标准含水率报告（小麦 13%、玉米 15.5%、水稻 14%、大豆 13%、籽棉 8%）；有 `PRODUCT_FRACTION` 时另报产品（棉花：皮棉 = 籽棉 × 0.40） |

参数在 `streamgrowth/data/crop_parameters.json`（含每个参数的中文说明 `parameterInfo`、中文别名 `aliases`：如“春玉米”“粳稻”“早稻”“夏大豆”“棉花”）。按公开文献（WOFOST / LINTUL 的参数化与综述）取初值，再按典型农时与产量量级标定，不来自 WOFOST_crop_parameters 文件：

| 作物键 | 作物（代表站点） | 缺省 | `TSUM1` / `TSUM2` | 典型农时目标（起始 / 开花 / 成熟） | 产量目标 |
|---|---|---|---|---|---|
| `wheat` | 冬小麦（栾城） | 播种，雨养；`IDSL = 2` | 698 / 811 | 10-10 / 05-03 / 06-08 | 灌溉 7.5 t/ha |
| `wheat-spring` | 春小麦（银川） | 播种，自动灌溉；`IDSL = 1` | 892 / 842 | 03-08 / 06-05 / 07-10 | 6.0 |
| `maize` | 夏玉米（栾城），C4 | 播种，雨养 | 952 / 1103 | 06-15 / 07-30 / 09-28 | 8.5 |
| `maize-spring` | 春玉米（哈尔滨），C4 | 播种，雨养 | 996 / 779 | 05-01 / 07-25 / 09-20 | 8.5 |
| `rice` | 单季稻（南京） | 移栽（`startDate` 为移栽日），水田 | 1518 / 756 | 06-15 / 08-28 / 10-15 | 8.5 |
| `rice-japonica` | 东北粳稻（哈尔滨） | 移栽，水田 | 972 / 540 | 05-20 / 08-01 / 09-20 | 7.5 |
| `rice-early` | 双季早稻（南昌） | 移栽，水田 | 796 / 544 | 04-25 / 06-15 / 07-12 | 6.0 |
| `rice-late` | 双季晚稻（南昌） | 移栽，水田 | 1026 / 661 | 07-25 / 09-12 / 10-25 | 6.5 |
| `soybean` | 春大豆（哈尔滨） | 播种，雨养 | 588 / 1053 | 05-05 / 07-05 / 09-20 | 2.3 |
| `soybean-summer` | 夏大豆（栾城） | 播种，雨养 | 703 / 1262 | 06-15 / 07-20 / 09-28 | 2.7 |
| `cotton` | 棉花（石河子，膜下滴灌） | 播种，自动灌溉 | 759 / 1028 | 04-20 / 07-05（开花）/ 09-10（吐絮） | 籽棉 5.5（皮棉约 2.2） |
| `generic-c3`、`generic-c4` | 通用 C3 / C4（未标定） | 其他作物名落到这里并写 `crop-generic`（高粱、谷子、甘蔗按 C4） | — | — | — |

“大豆”（`soybean`）是东北春大豆的参数；黄淮海夏播请用 `soybean-summer`（用春大豆参数夏播，生育期太短、产量偏低）。用户可以用 `tsum1`、`tsum2`、`maxCanopyHeightM` 直接改物候和株高，`cropParameterOverrides` 覆盖任意参数（不认识的参数名忽略并写 `crop-override-unknown`），`cropLibrary` 新增作物。

**两种运行方式**（同一个逐像元向量化的模型，同一景共用一个站点的气象）：

| | 点模式（没有栅格输入） | 栅格模式（给了任一栅格输入） |
|---|---|---|
| 输入 | 全部是参数 | 另可给栅格：`sowingOffsetDays`（相对 `startDate` 的播种偏移天数）、`wiltingPoint`、`fieldCapacity`、`saturation`、`rootingDepthCm`、`initialWaterFraction`、`rueScale`、`mask`；第一个栅格定义网格，NaN 用参数缺省值 |
| 产品 | `crop_daily.csv`（逐日，见 `streamgrowth.crop.STATE_COLUMNS`）；`stream_states.json`（schemaVersion 3：3.6.5 的共用字段，另有 `dvs`、`stemAreaIndex`、`earAreaIndex` 与 `keyDates`） | 按输出日期（`outputDates`，缺省从播种起每 `outputIntervalDays` = 10 天，去掉全部收获之后的日子）的多波段 GeoTIFF：`lai`、`lai_senescent`、`green_area_index`、`cover`、`canopy_height`、`soil_moisture`、`dvs`、`cab`、`vcmax25`、`stage`；`key_dates.tif`（出苗、开花、成熟、收获距 `startDate` 的天数）、`yield.tif`（干重、标准含水率产量、地上生物量、最大 LAI；棉花另有皮棉）、`status.tif`（0 成熟、1 未成熟、2 失败、255 掩膜外）、`scene_mean.csv` |
| `summary.json` 的 `result` | 关键日期、产量（干重与标准含水率）、产品（皮棉）、地上生物量、收获指数、最大 LAI、蒸腾 / 土壤蒸发 / 灌溉 / 降水总量、水分管理、所用参数 | 像元数、成熟 / 失败像元数、产量的均值与范围 |

**作物点模式：日末断点与情景分支（2026-12-13）。** `growth.crop` 可按日期分段推进。断点保存未舍入的积分状态（积温、春化、物候事件、器官干重、开花时茎储备、叶面积、根深、两层水量、距湿润天数及累计量等）。`stream_states.json` 是供成像使用的逐日产品，不是断点。栅格和其他生长分支未接入；这不是任务意外退出时的自动存档。

例：以 `tests/008-growth/request-maize.json` 为模板，在同目录准备两个请求，保留原有作物、播种日、土壤、气象和灌溉设置。分别用 `python -m streamcore.run <请求路径>` 执行：

1. 第一个请求把 `outputDir` 设为 `output/maize-a`，在 `parameters` 增加 `"stopDate": "2022-07-31"`。计算包含该日，实际停在收获日、可用气象末日或请求截止日中较早的一天。未收获且状态有效时，写出 `crop_checkpoint_2022-07-31.json`。
2. 第二个请求把 `outputDir` 设为 `output/maize-b`，移除 `stopDate`，在 `parameters` 增加 `"checkpointIn": "output/maize-a/crop_checkpoint_2022-07-31.json"`。成功恢复后从 8 月 1 日推进到收获；要再次分段可设置更晚的 `stopDate`。每段使用不同输出目录，避免覆盖前段的逐日表。
3. 要做灌溉对照，再复制第二个请求到独立输出目录，将 `irrigationEvents` 设为 `["2022-06-16:60", "2022-08-01:20"]`。断点之后的灌溉计划和天气可以变化，无须重新积分早期日期。

续算仍需气象覆盖原 `startDate` 起的历史，用于检查实际驱动和模型配置。断点缺失、损坏、版本不兼容、历史气象或历史灌溉改变、没有可推进日期时，标注 `checkpoint-recomputed` 并从原起始日重算；断点写失败标注 `checkpoint-write`，保留逐日产品。读取 `summary.json` 的 `result.resumedFrom` 判断是否真正恢复（未恢复为 null），`checkpointOut` 为本次断点文件名（收获后为 null）。`days`、`simulatedPeriod` 和逐日产品仅对应本次实际计算的日期；`cumulativePeriod`、关键日期、最大值、产量和水量累计覆盖从原起始日到本段末日。点模式水量统计现与逐日表一起截止到收获日，不再累计收获后的降雨和土壤蒸发。

#### 3.6.2 果园分支

多年生果树（`orchard.py` 文件头有逐项说明）：木质结构（树高、冠幅、树冠投影覆盖度、枝干面积指数）按经营水平给定、年内不变；冠层与果实逐年循环，可连续跑多年。

| 部分 | 做法 |
|---|---|
| 物候 | 每年 1 月 1 日（南半球 7 月 1 日）起累计 > `TBASE_BUD` 的积温（有效温度上限 `TEFFMX`），到 `GDD_BUD` 萌芽；DVS 0 → 1（盛花，`TSUM1`）→ 2（果实成熟，`TSUM2`）；成熟即采收，但限定在 `HARVEST_EARLIEST`–`HARVEST_LATEST`（年内日序）之间，也可用 `harvestDate`（MM-DD）给固定采收日 |
| 叶面积 | 落叶果树：萌芽后按积温 `GDD_LEAF` 展到 `LAIMAX`（水分胁迫累计折减）；9 月起日长短于 `DL_FALL` 或最低气温低于 `T_FROST` 时开始落叶（`RDR_FALL`），LAI < 0.05 休眠。常绿果树：平时为 `LAIMAX`，春梢新叶按 `GDD_LEAF` 展开（LAI 暂时升到 (1 + `LEAF_TURNOVER`) × `LAIMAX`），盛花后 30 天内老叶按 `LEAF_TURNOVER` 脱落。干旱都加速落叶（`RDRWS`） |
| 碳来源 | 0.5 × 辐射 × 覆盖度 × (1 − e^(−K·LAI/覆盖度))（成行树冠的聚集截获）× `RUE` × 白天温度、CO2、水分修正 × 管理系数 |
| 果实 | 盛花后按 `FRTB_FRUIT`(DVS) 把当天干物质分给果实（`CVO_REL` 折算）；鲜果 = 果实干重 / `FRUIT_DM` |
| 水分 | 与作物分支同一个根区水桶（根深固定为可扎根深度，缺省 200 cm）；蒸腾随叶、枝干面积变化 |
| 地面尺度 | LAI 与枝干面积按覆盖度相对参考覆盖度 `COVER` 等比缩放；`cover`、`treeHeightM`、`crownDiameterM`、`laiMax` 可改 |
| 生化（经验） | Cab、Vcmax25 随新叶成熟上升、随落叶下降；Cdm = 1 / `SLA`；Cw = Cdm × `CW_RATIO` × 水分修正；PROSPECT N 固定 |

参数在 `streamgrowth/data/orchard_parameters.json`：

| 键 | 果树（代表站点） | 习性 | `GDD_BUD` / `TSUM1` / `TSUM2`（基温） | 典型物候目标（萌芽 / 盛花 / 成熟） | 单产目标 |
|---|---|---|---|---|---|
| `apple` | 苹果（洛川，富士类） | 落叶 | 106 / 105 / 2466（5 °C，上限 22 °C）；采收窗口 9-25 – 11-05 | 04-03 / 04-20 / 10-15 | 鲜果 35 t/ha |
| `citrus` | 柑橘（赣州，脐橙） | 常绿 | 63 / 146 / 2786（12.5 °C，上限 28 °C）；采收窗口 11-10 – 12-20 | 03-05 / 04-05 / 11-20 | 鲜果 30 t/ha |
| `generic-deciduous`、`generic-evergreen` | 通用落叶 / 常绿果树（同苹果 / 柑橘参数，未标定） | | | | |

荔枝、龙眼、芒果、柚、枇杷按常绿通用参数并写 `orchard-generic`。

产品：点模式 `orchard_daily.csv`（逐日物候、LAI、枯叶、枝干面积、覆盖度、树高、冠幅、根区含水量、水分胁迫、蒸腾、生产量、树上果实干重与鲜重、Cab、Vcmax25、Cdm、Cw、N）、`orchard_seasons.csv`（逐年萌芽、盛花、成熟、采收、落叶、休眠日期，鲜果产量、最大 LAI、生产量、蒸腾、灌溉、降水）、`stream_states.json`（schemaVersion 3：共用字段，另有 `dvs`、`woodyAreaIndex`、`treeHeightM`、`crownDiameterM`、`fruitFreshKgHa`）。栅格模式（给了 `cover`、`treeHeight`、`crownDiameter`、土壤、`rootingDepthCm`、`initialWaterFraction`、`rueScale`、`mask` 任一栅格）：按输出日期的 `lai`、`lai_senescent`、`cover`、`canopy_height`、`soil_moisture`、`fruit_fresh`、`cab`、`vcmax25`、`stage`，逐年的 `fruit_yield.tif`、`bloom_doy.tif`、`harvest_doy.tif`，以及 `status.tif`。

#### 3.6.3 森林分支 3-PG

`streamgrowth/threepg.py`，按 Landsberg & Waring 1997、Sands & Landsberg 2002、Forrester & Tang 2016 的方程编写。核心 `simulate` 逐像元向量化（numpy，一次算 n 个林分，共用同一份逐月气象与一套树种参数），按月步进；`run_3pg` 是单个林分（n = 1）的接口。

- **与作物 / 果园分支对齐（2026-12-08）**：
  - 同一份逐日气象驱动（逐日按月聚合；也可直接给逐月表）。
  - 输出逐日：月末状态在相邻两个月末之间按日线性插值；水分胁迫（3-PG 的 fSW）取日期所在月。落叶树有逐日气象时展叶、落叶按日：每年 1 月 1 日起 > `TBASE_LEAF`（5 °C）的积温到 `GDD_LEAF_START` 开始展叶、到 `GDD_LEAF_FULL` 展完，9 月起日长短于 `DL_FALL` 或最低气温低于 `T_FALL` 时开始落叶、`FALL_DAYS` 天落完；LAI = 夏季叶量（无叶期取 3-PG 记下的展叶欠账）按月插值 × 逐日叶量比例（缺省 120 / 400 °C·d、11 h、−2 °C、30 天；杨树 60 / 250 °C·d、10.3 h）。这只改输出的叶量与物候阶段，3-PG 的生长仍按 `leafgrow` / `leaffall` 月。只有逐月气象表时按月插值、阶段取所在月，写 `forest-monthly-phenology`。物候阶段：常绿树 `evergreen`（常绿）；落叶树 `leaf-out`（展叶）、`leaf-on`（有叶期）、`leaf-fall`（落叶）、`leafless`（无叶期）。
  - 土壤水分换成与作物分支同口径的根区体积含水量：凋萎点 + (ASW / ASWmax) × (田间持水量 − 凋萎点)，凋萎点、田间持水量按 `soilTexture`（缺省 medium）或 `wiltingPoint`、`fieldCapacity`；`waterLimited = false` 时为 null。
  - 字段与作物、果园分支统一（3.6.5 的共用字段）；森林的枯叶 LAI 为 0（落叶直接进凋落物）。
- **点模式**（没有栅格输入）：`forest_monthly.csv`（逐月林龄、株数、胸径、树高、冠幅、冠长、枝下高、树冠覆盖度、LAI、断面积、材积、叶 / 干 / 根生物量、GPP / NPP、蒸散与蒸腾、土壤可用水、修正因子、自疏与死亡株数，内容不变）、`forest_daily.csv`（逐日：物候、LAI、枯叶 LAI、树高、覆盖度、根区含水量、水分胁迫、株数、胸径、冠幅、冠长、枝下高、材积、地上生物量、Cab、Vcmax25、Cdm、Cw、N）、`stream_states.json`（schemaVersion 3，逐日：共用字段，另有 `stemsPerHa`、`dbhCm`、`crownDiameterM`、`crownLengthM`、`crownBaseM`、`volumeM3Ha`、`aboveGroundTHa`）。
- **栅格模式**（给了任一栅格输入）：栅格输入 `standAge`、`stemsPerHa`、`dbhCm` / `stemBiomass`、`lai` / `foliageBiomass`、`rootBiomass`、`fertility`、`aswMaxMm`、`aswInitialMm`、`wiltingPoint`、`fieldCapacity`、`speciesId`、`mask`；第一个栅格定义网格，NaN 用同名参数（参数也没有时按起始林分的缺省值）。树种编号图 `speciesId` 的含义由 `speciesCodes`（如 `["1:杉木", "2:马尾松"]`）给出，编号缺失或不认识的像元用 `species` 参数并写 `species-id-default`；按树种分组、每组按 `chunkPixels`（缺省 20 万）分批计算。只记录输出日期前后的月末状态。产品：按输出日期（`outputDates`，缺省为每年盛夏——北半球 7 月 1 日、南半球 1 月 1 日——加最后一个月末）的多波段 GeoTIFF `lai`、`canopy_height`、`cover`、`soil_moisture`、`stage`、`dbh`、`stems`、`crown_diameter`、`volume`、`cab`、`vcmax25`，`status.tif`（0 正常、2 失败、255 掩膜外）、`scene_mean.csv`。
- `startYear` / `endYear` 只用一段气象（如一个轮伐期）。
- 国内树种（`data/threepg_species.json`，树种名也认中文“杉木”“马尾松”“桉树”“杨树”“栎类”等）：初值取 3-PG 缺省值 + 树种特性（木材密度、比叶面积、物候、温度三基点、自疏上限）+ 由典型林分（胸径、树高、冠幅、冠长、材积）反推的异速关系，生产力 `alphaCx` 按典型生长量级标定；**没有逐项采用某篇文献的参数表**。

  | 树种键 | 树种（代表站点） | 习性 | 标定目标（林龄：胸径 cm / 树高 m / 材积 m³/ha） | `alphaCx` |
  |---|---|---|---|---|
  | `cunninghamia-lanceolata` | 杉木（会同），2500 株/ha | 常绿针叶 | 10 年：11 / 8.5；20 年：16 / 14 / 230 | 0.0342 |
  | `pinus-massoniana` | 马尾松（千烟洲），2500 株/ha | 常绿针叶 | 10 年：9 / 6.5；20 年：14.5 / 12 / 160 | 0.0447 |
  | `eucalyptus-urophylla-grandis` | 桉树 尾巨桉（南宁），1600 株/ha | 常绿阔叶 | 3.5 年：10.5 / 14；6.5 年：14 / 21 / 150 | 0.0673 |
  | `populus-euramericana` | 杨树 欧美杨（高唐），667 株/ha | 落叶阔叶（4 月展叶、11 月落叶） | 5 年：16 / 15；10 年：24 / 21 / 230（按土壤水不受限标定：华北平原杨树多有灌溉或浅层地下水） | 0.0844 |
  | `quercus-mongolica` | 栎类 蒙古栎（清原），天然次生林 20 年生、1500 株/ha、胸径 10 cm 起 | 落叶阔叶（5 月展叶、10 月落叶） | 30 年：13.5 / 11；40 年：17 / 13 / 130 | 0.0478 |

  其他树种按 `functionalType` 取通用参数（常绿针叶 → 杉木，落叶阔叶 → 栎类，常绿阔叶 → 桉树）并写 `species-functional-type`；`speciesParameters` 可给参数文件。蓝桉、欧洲赤松、欧洲山毛榉是 r3PG 示例参数集（只取参数数值），留作与 r3PG 对照。
- 时间约定与 r3PG 相同：第一个月输出初始状态；年龄相关参数用月初年龄；生产用上月末的 LAI；月日数不分闰年。落叶树落叶月起叶全部凋落（记为欠账），无叶期不生长、不周转；展叶月按欠账长出新叶，欠账从 NPP 扣还——所以落叶树要给**夏季**叶量或 LAI，给 0 时按 LAI = 3 × 郁闭进度起算并写 `stand-deciduous-foliage`。
- 起始林分各项都可缺（按胸径 10 cm、LAI = 3 × 郁闭进度、根 = 干的 25% 起算并标注）；树种没有树高 / 冠幅 / 冠长异速关系时用经验式（冠幅由林内树冠覆盖度 0.75 反推），写 `degraded`；栅格模式里这些缺省按像元数汇总成一条（如“（616 个像元）”）。林龄截到 0.1–500 年、株数截到 1–10⁵ 株/ha、最大可用水至少 1 mm；单个像元出现非有限值或株数为 0 时只让该像元失败。

#### 3.6.4 草地分支

`streamgrowth/grass.py`（多年生草本与灌丛），逐日、逐像元向量化，可连续多年，与作物分支共用根区水桶：

| 部分 | 做法 |
|---|---|
| 物候 | 每年 1 月 1 日（南半球 7 月 1 日）起 > `TBASE` 的积温到 `GDD_GREEN` 返青；8 月起日长短于 `DL_SEN`、最低气温低于 `T_SEN`、或返青后积温超过 `GDD_SEN_MAX` 时枯黄；绿叶 LAI < 0.05 休眠 |
| 返青 | 根与储藏库把最多 `FRES_GREEN` 转成新叶，返青 LAI = `LAI_GREEN0` |
| 碳来源 | 0.5 × 辐射 × (1 − e^(−K·LAI)) × `RUE` × 白天温度、CO2、水分修正 × 管理系数 |
| 分配 | 生长期 `FL` 进绿叶，其余进根与储藏库（保留 `RES_EFF`，日周转 `RES_TURN`） |
| 衰老与立枯物 | 叶片相对死亡率取老化、遮荫、水分胁迫、枯黄期四者最大；枯叶按 `KDET` 倒伏，立枯物按 `DEAD_AREA` 计入枯叶 LAI |
| 管理 | 放牧 `grazing`（每天取食绿叶比例）、刈割（`mowIntervalDays` 或 `mowingDates`，割到 `LAI_CUT`） |
| 灌丛 | 常绿部分 `LAI_EVERGREEN`、枝干面积 `WAI`、固定高度 `HEIGHT_WOODY` |
| 结构与生化 | 草层高 = `HMAX` × (地上生物量 / `W_HMAX`)^0.5；覆盖度 1 − e^(−0.5·(LAI + 0.5·(枯叶 + 枝干)))；Cab、Vcmax25 随返青上升、随枯黄下降 |

参数在 `streamgrowth/data/grass_parameters.json`（中文别名：典型草原、高寒草甸、灌丛、湿地、城市草坪等），按典型物候与地上生物量量级标定：

| 键 | 类型（代表站点） | 返青 / 枯黄目标 | 峰值 LAI / 地上生物量目标 |
|---|---|---|---|
| `grass-temperate` | 典型草原（锡林浩特） | 04-25 / 09-15 | 1.1 / 1.6 t/ha |
| `grass-alpine` | 高寒草甸（海北，3200 m） | 05-10 / 09-10 | 2.5 / 3.2 t/ha（放牧前） |
| `shrub` | 温带灌丛（北京） | 04-10 / 10-01 | 2.5 |
| `wetland` | 湿地草本（北京，水分饱和） | 04-05 / 10-05 | 4.0 / 12 t/ha |
| `lawn` | 城市草坪（北京，灌溉、每 15 天修剪） | 03-25 / 10-25 | 2.5 |

点模式输出 `grass_daily.csv`、`grass_seasons.csv`（逐年返青、枯黄、休眠日期，峰值 LAI 与地上生物量、生产量、蒸腾、降水）、`stream_states.json`（共用字段，另有 `woodyAreaIndex`、`agbKgHa`）；整景用 `growth.scene`。状态码：0 休眠、1 返青-生长、2 枯黄、5 失败。

#### 3.6.5 共用输出字段、气象与健壮性

**共用输出字段**（2026-12-08 对齐）：四个分支的 `stream_states.json` 都是 schemaVersion 3、逐日（`timeStep: "day"`），`branch` 为 `crop` / `orchard` / `forest` / `grass`，`fields` 里写明每个字段。共用字段：

| 字段 | 作物 | 果园 | 森林 | 草地 |
|---|---|---|---|---|
| `date`、`stage`、`stageName` | 生育期（按 DVS 分段） | 休眠、萌芽-盛花、果实发育、采收后、落叶 | 常绿；展叶、有叶期、落叶、无叶期 | 休眠、返青-生长、枯黄 |
| `lai`、`laiSenescent` | 绿叶 / 枯叶 LAI | 叶 / 枯叶 LAI（地面尺度） | 林分 LAI；枯叶为 0 | 绿叶 / 立枯物 LAI |
| `canopyHeightM` | 株高 | 树高 | 平均树高 | 草层高（灌丛为固定高度） |
| `cover` | 1 − e^(−0.5·GAI)（天顶方向、球形叶角） | 树冠投影覆盖度 | 树冠投影覆盖度 | 同作物 |
| `soilMoisture` | 根区体积含水量 | 同左 | 3-PG 可用水换算的根区体积含水量 | 根区体积含水量 |
| `waterStress` | 实际 / 潜在蒸腾 | 同左 | fSW | 实际 / 潜在蒸腾 |
| `cab`、`vcmax25`、`cdm`、`cw`、`prospectN` | 按 DVS 的经验关系 | 随新叶成熟 / 落叶变化 | 按功能型典型值，Cdm 由比叶面积换算 | 随返青、枯黄变化 |

栅格产品的文件名也统一：`lai.tif`、`lai_senescent.tif`、`canopy_height.tif`、`cover.tif`、`soil_moisture.tif`、`cab.tif`、`vcmax25.tif`、`stage.tif`、`status.tif`（作物另有 `green_area_index`、`dvs`、`key_dates`、`yield`；果园另有 `fruit_fresh`、`fruit_yield`、`bloom_doy`、`harvest_doy`；森林另有 `dbh`、`stems`、`crown_diameter`、`volume`）。状态码各分支不同（见各分支说明）。


**气象**（`streamgrowth.weather`，三个分支共用）：逐日 CSV 的列名不分大小写、认常见别名（`date` 或 `year`+`doy`；`tmin`、`tmax`、`tmean`；`radiation`/`srad` MJ m⁻² d⁻¹，也认 J、kJ 与 W m⁻²；`vap` hPa / kPa、`rh`、`tdew`；`wind`（2 m）或 `wind10m`；`rain`/`prcp` mm）。NASA POWER 的 CSV 可以直接用。缺测（−999 等）、超出合理范围的值、缺的日子线性插值补齐；没有辐射按 Hargreaves 估算、没有湿度取露点 = 最低气温、没有风速按 2 m/s，都写 `degraded`。没有降水时：雨养作物 / 果园改按 `potential`（`no-rain-potential`），自动灌溉照常（水全靠灌溉），森林按土壤水不受限。3-PG 给逐日就按月聚合，也可直接给逐月表。

**健壮性**：某个像元出现非有限值只让该像元失败（`status.tif` = 2），其余照常；水量平衡整体出错时按 `potential` 重跑并写 `water-balance-failed`；播种偏移超出气象时段、土壤常数不满足 凋萎点 < 田间持水量 < 饱和、格式不对的灌溉事件 / 采收日、气象时段外的灌溉 / 输出 / 收获日期、不认识的作物 / 果树 / 树种 / 覆盖参数，都改用缺省、通用参数或忽略并标注。播种日期早于气象起点、掩膜后没有像元、`startYear` / `endYear` 里不足两个月气象时任务失败并说明原因。

#### 3.6.6 整景与对接 STREAM 影像模拟

**引擎里原来就有的部分**（`models/engine/shared/imaging`、`resources/stream/classes.json`；见 [用户手册](user-manual.md) 5.2）：影像工程的地表输入是**地表类型（IGBP 0–17）栅格 + 逐像元 LAI（必填）+ 土壤水分（可选，EB 缺省取气象强迫的 `swvl1`）+ DEM**；冠层高度、叶宽、叶片光学（Cab、Cw、Cdm、Cs、N）、光合（C3 / C4、Vcmax、Ball-Berry 斜率）和地面参数原来都**按地类**从 `classes.json` 取。2026-12-08 引擎加了两种给法（见 [用户手册](user-manual.md) 5.2“植被参数的两种给法”）：工程的 `classTable` 指向引擎外的地类参数文件（按地类码合并到内置表，改参数不改引擎），或 `surface.cab` / `cw` / `cdm` / `leafN` / `vcmax` / `vegetationHeight` 逐像元栅格（NaN 按地类）；EB 只在过境时刻前几个小时求解瞬时能量平衡与叶片光合（三维 VoxelEB 另输出瞬时 GPP / NPP）。引擎**没有**任何随时间的植被生长、物候或碳累积；同化模块能把 LAI、土壤水分作为控制量用观测订正。所以植被生长模块与引擎的接口是**逐像元的 LAI、土壤水分与植被参数（Cab、Cw、Cdm、Vcmax25、植被高度）**：生长模块给出某天的状态，引擎在那一天成像与求能量平衡。

**`growth.scene`（整景）**：按土地覆盖栅格（缺省 IGBP，与影像工程地表类型同一套编码）把每个像元分派到四个分支，同一景共用一个站点的逐日气象，在输出日期写统一字段的栅格：`lai`、`lai_senescent`、`canopy_height`、`cover`、`soil_moisture`、`water_stress`、`cab`、`vcmax25`、`stage`，以及 `branch.tif`（0 不模拟、1 作物、2 果园、3 森林、4 草地）、`class_rules.csv`、`class_mean.csv`。

| IGBP | 地类 | 缺省规则 |
|---|---|---|
| 1、2 | 常绿针叶 / 阔叶林 | 森林（功能型：杉木 / 桉树参数） |
| 3、4、5 | 落叶针叶林、落叶阔叶林、混交林 | 森林（栎类参数；暂无落叶松参数） |
| 6、7、8 | 灌丛、木本稀树草原 | 草地分支 · 灌丛 |
| 9、10 | 稀树草原、草地 | 草地分支 · 典型草原 |
| 11 | 永久湿地 | 草地分支 · 湿地 |
| 12 | 农田 | 作物 · 冬小麦（10-10 播）–夏玉米（06-15 播）轮作 |
| 14 | 农田与自然植被镶嵌 | 同上，植被比例 0.6 |
| 13 | 城市 | 草地分支 · 城市草坪，绿地比例 0.3（STREAM 把城市按不透水地面 + 绿地冠层，LAI 是像元平均的绿地冠层） |
| 0、15、16、17、18、255 | 未分类、冰雪、裸地、水体、填充 | 不模拟：LAI 0，土壤水分取模拟像元的全景平均（水体取饱和） |

`classMap` 覆盖或补充规则：`"代码=分支:类型"`，作物写播种季（`"12=crop:wheat@10-10,maize@06-15"` 按月-日每年重复，`"12=crop:maize-spring@2019-05-01"` 只种一季），`"20=orchard:apple"`、`"4=forest:杨树"`、`"10=grass:高寒草甸"`、`"16=none"`；末尾 `*比例` 是像元内植被比例（LAI、枯叶 LAI、覆盖度按它缩放）。作物像元在每个输出日期取最近一个已开始的季节，季间为休闲地（LAI 0）。森林起始林分可给栅格 `standAge`、`stemsPerHa`、`dbhCm`、`forestLai`（缺省 30 年、1000 株、18 cm、夏季 LAI 3.5），土壤可给 `wiltingPoint`、`fieldCapacity`、`saturation`、`rueScale` 栅格。格式不对的规则汇总成一条 `class-map-invalid`、没有规则的代码按不模拟（`class-unknown`）、某个分支整体出错时只让那些像元为 NaN（`branch-failed`）。

**`growth.stream`（对接影像模拟）**：给影像工程（`stream-image-project`，工程文件或目录）和逐日气象（要覆盖过境日之前至少一年，否则写 `weather-spinup-short`）。任务读工程的地表类型栅格（纬度缺省取栅格中心），在工程的过境日（或 `overpassDates` 给的多个日期，沿用工程的 UTC 时分）运行整景植被生长，写出同网格的 `lai_YYYYMMDD.tif`、`soil_moisture_YYYYMMDD.tif`、`canopy_height`、`cab`、`cw`、`cdm`、`vcmax25`（不模拟与无叶的像元为 NaN）与 `cover`，并生成新的影像工程 `project_YYYYMMDD.json`：LAI、土壤水分与逐像元植被参数（`surface.cab` / `cw` / `cdm` / `vcmax` / `vegetationHeight`；`vegetationParameters = false` 时只换 LAI 与土壤水分）换成植被生长的结果，给了 `classTable` 时一并写进工程，EB 的土壤水分来源改为用户栅格，相对路径换成绝对路径，输出目录放在任务输出下，其余设置不变，可在影像工作台打开或直接运行。原工程有 LAI 时另写 `lai_vs_project.csv`（各地类两者的平均）。工程的 EB 气象数据包不覆盖某个日期时照常写工程，并写 `forcing-outside-YYYYMMDD`（运行前要换数据包或改用 RT）。

叶片结构参数 N、叶宽、热点、Ball-Berry 斜率等仍按地类（可用 `classTable` 改）；反演与同化的观测算子仍按地类参数（业务层级另行考虑）。逐日玉米三维工程、实况续算、根区观测和独立预报使用单独的 `twin.crop` 任务，见[作物地块数字孪生](crop-twin.md)。`growth.stream` 本身仍只生成影像工程。

#### 3.6.7 验证（2026-12-08）

开发机 miniconda Python 3.11；对照与标定脚本在 `C:\work\streamsim\scratch\growth\`（`calibrate.py`、`calibrate_orchard.py`、`calibrate_forest.py`、`calibrate_grass.py`、`robust_scene.py`、`run_stream_project.mjs`、`compare_stream_runs.py`、`check_engine_veg.py`、`compare_vegparams.py`、`compare_stream_dirs.py`、`compare_pheno_pcse.py`、`compare_3pg*.py`、`compare_vector_3pg.py`、`check_forest_raster_point.py`、`compare_baseline.py`、`robust_check.py`、`robust_forest.py`），不入库。

- 物候实现与 PCSE WOFOST 7.2（6.1.0）对照：把 10 个 WOFOST 品种（冬小麦 4 个、玉米 2 个、水稻、大豆、向日葵、春大麦）的物候参数原样放进作物分支，同一气象、同一播种日，出苗日期都早 1 天（PCSE 把状态记在次日），开花、成熟早 1–3 天。
- 作物标定：典型农时是农事历常见日期（不是田间观测）；每个作物 2–3 季（2021–2023），按二分法定 `TSUM1`、`TSUM2`，各季开花 / 成熟与目标差多在 ±8 天以内（东北、西北站点年际差异较大）。产量靠 `RUE`、比叶面积、`CVO_REL` 调到目标量级。
- 水桶抽成共用模块 `soilwater.py` 前后，作物分支的全部产品（点模式 CSV 与栅格 GeoTIFF）逐值相同。
- 森林分支向量化（2026-12-08）：
  - 与改造前的逐点实现对照（8 个算例：5 个国内树种、杨树土壤水不受限、欧洲山毛榉、带死亡与自疏的年轻蓝桉；23 年 276 个月）：每一行的字段相同，数值最大相对差 1.2×10⁻¹²（`math` 与 numpy 的末位舍入差）；50 个随机林分一起算与逐个算逐值相同。与 r3PG 的对照结论不变（除材积外 ≤ 1×10⁻⁸）。
  - 对齐后，tests/008-growth 原有产品（作物、果园、森林的 CSV 与 GeoTIFF）逐值不变，只新增了 `cover` 列 / 文件与 `forest_daily.csv`。
  - 栅格模式与点模式一致：`request-forest-raster.json` 里 4 个像元（杉木、马尾松、编号不认识按杉木）用同样参数跑点模式，输出日期上的 LAI、树高、覆盖度、土壤水分、胸径、株数、材积、Cab 最大相对差 1.3×10⁻⁶（点模式 CSV 保留 6 位小数、栅格为 float32）。
  - 规模：杉木 23 年（276 个月）、23 个输出日期，1 万 / 20 万 / 100 万像元分别 0.6 / 30 / 148 s（单线程 numpy；逐点循环 100 万像元约 45 分钟）。
  - 健壮性（`robust_forest.py`）：林龄缺失或为负、株数为 0 或极大、极端胸径、负的可用水、格式不对 / 不存在的树种编号、时段外的输出日期，都完成并标注；输出日期全在时段外时失败并说明原因。
- 草地分支标定（`calibrate_grass.py`；典型物候与生物量是常见水平，不是样地观测）：典型草原 2018–2023 返青 04-18 – 04-29、枯黄 09-14 – 09-15、峰值地上生物量 1.1–2.3 t/ha（随降水 280–420 mm 变化）；高寒草甸返青 05-02 – 05-15、峰值 1.7–2.5 t/ha（含 0.5% 日放牧）；城市草坪返青 03-22 – 03-27、峰值 LAI 3.1–3.2。
- 整景与对接（北京 Landsat 300 m 地类栅格，592 × 598，模拟像元 180 408；NASA POWER 北京 2018–2019 气象）：`growth.scene` 4 个日期约 6 s；`growth.stream` 在 2019-05-01、2019-08-15 生成影像工程约 5.5 s。用服务端同一套 `buildEngineConfig` 和 `stream-engine.exe run` 实际运行：2019-08-15 的工程跑通（1.7 s，过境时刻收敛 180 356 / 180 408，与原工程同量级）；2019-05-01 因工程自带的 ERA5 数据包只有 2019-08-15 而按预期失败（任务已写 `forcing-outside-20190501`）。2019-08-15 各地类平均（原工程 → 接入植被生长）：

  | 地类 | LAI | 土壤水分 | NDVI | 地表温度 K | 潜热 W/m² |
  |---|---|---|---|---|---|
  | 落叶阔叶林（62 642） | 1.86 → 3.18 | 0.344 → 0.227 | 0.830 → 0.895 | 301.88 → 301.39 | 457 → 476 |
  | 常绿针叶林（5 510） | 1.58 → 2.72 | 0.340 → 0.265 | 0.678 → 0.781 | 302.33 → 301.54 | 341 → 385 |
  | 农田（51 748） | 1.55 → 3.75 | 0.332 → 0.308 | 0.777 → 0.907 | 304.27 → 303.41 | 404 → 439 |
  | 草地（30 195） | 1.72 → 1.33 | 0.340 → 0.312 | 0.762 → 0.712 | 304.29 → 304.51 | 228 → 231 |
  | 城市（29 846） | 0.83 → 0.60 | 0.328 → 0.313 | 0.533 → 0.439 | 307.94 → 308.23 | 116 → 93 |

  原工程的 LAI 来自 30 m 产品聚合，300 m 像元里混有其他地类；植被生长模块按纯像元给出地类的典型生长，农田、森林 LAI 偏高、空间上按地类成块。这只说明模块接口能跑通、量级合理，不是精度检验；模块层级可用的订正手段是按像元植被比例（`*比例`）与 `classMap`，用遥感 LAI 反演 / 同化订正属于业务层级，另行考虑。南部边缘一条原 LAI 约 0.06 的像元（2 531 个），接入后按地类给 LAI，地表温度降 4–9 K。
- 引擎植被参数（2026-12-08，`check_engine_veg.py`、`compare_vegparams.py`，北京 Landsat 300 m，2019-08-15，重新构建的 stream-engine.exe）：
  - 原工程（不给 `classTable`、不给逐像元参数）与改动前的引擎逐位相同（全部 7 个 GeoTIFF）。
  - `classTable` 给与内置相同的值、逐像元栅格给每个像元所在地类的值：结果都与原工程逐位相同。
  - `classTable.entries` 改农田（12）的 Cab 35 → 25、Vcmax 45 → 40、高度 1 → 0.5 m：只有农田像元变化（地表温度平均 +0.22 K、红波段反射率 +0.005），其他地类不变。
  - 农田逐像元 Cab 西 20 → 东 60：红波段反射率西 0.048、东 0.028，其他地类不变。
  - 健壮性：读不到的地类参数文件（服务端去掉并提示）、N < 1 的条目、没有 `code` 的条目、Cab = 500 的栅格，都完成并标注；有效的条目照常生效。
  - 全景随机的 Cab / Cw / Cdm / N（4 个参数都连续）：量化后 54 173 组叶片光谱，步长放宽到 Cab 4 并写 warning，整次运行 2.4 s（原 1.5 s）。
  - `growth.stream` 生成的 2019-08-15 工程（带逐像元 Cab、Cw、Cdm、Vcmax25、植被高度与示例 `classTable`）跑通，过境时刻收敛 180 405 / 180 408。与只换 LAI、土壤水分相比（各地类平均）：落叶阔叶林 Vcmax 90 → 55、高度 15 → 13.2 m，潜热 476 → 420 W/m²、地表温度 +0.6 K；草地 Cab 20 → 45，绿波段反射率 0.089 → 0.055；农田高度 1 → 2.3 m、潜热 439 → 455 W/m²。
- 健壮性（`robust_scene.py`）：土地覆盖含 NaN 与未知代码、格式不对的 `classMap`、不存在的树种、田间持水量低于凋萎点、时段外的输出日期、输出日期在森林逐月时段之前、作物季在输出日期前没有开始、未知草地类型与错误刈割日、过境日不在气象时段内，都完成并标注；缺土地覆盖栅格时请求无效，`project` 不是影像工程时失败并说明原因。随包运行时（Python 3.12）跑 `growth.grass`、`growth.scene`、`growth.stream`，结果与开发机逐值相同。
- `tests/008-growth` 的 28 个请求都完成，各约 1 s（2022 年季，产量为标准含水率）：

  | 请求 | 开花 / 成熟 | 产量 | 最大 LAI | 说明 |
  |---|---|---|---|---|
  | 冬小麦 灌溉 / 雨养（栾城） | 05-04 / 06-10 | 8.5 / 4.1 t/ha | 6.5 / 4.8 | 灌溉 291 mm |
  | 春小麦（银川，灌溉） | 06-01 / 07-06 | 6.3 | 3.6 | 灌溉 328 mm |
  | 夏玉米（栾城）/ 春玉米（哈尔滨） | 07-31 / 09-28；07-27 / 09-27 | 9.2 / 9.6 | 5.0 / 5.9 | |
  | 单季稻（南京）/ 粳稻（哈尔滨） | 08-24 / 10-09；08-03 / 09-28 | 8.1 / 8.5 | 6.7 / 5.4 | 水田 |
  | 双季早稻 / 晚稻（南昌） | 06-17 / 07-14；09-11 / 10-22 | 6.2 / 7.5 | 4.4 / 4.8 | |
  | 春大豆（哈尔滨）/ 夏大豆（栾城） | 07-07 / 09-28；07-21 / 09-28 | 2.8 / 2.3 | 5.1 / 3.4 | |
  | 棉花（石河子，膜下滴灌） | 06-27 / 09-02 | 籽棉 5.6、皮棉 2.2 | 4.8 | 灌溉 563 mm |
  | 冬小麦栅格（40 × 30，掩膜 94 像元，雨养） | — | 1106 像元全部成熟，2.0–4.5 t/ha（干重） | | |
  | 苹果（洛川，2021–2023） | 盛花 04-19 – 04-23，采收 10-02 – 10-30 | 鲜果 35 / 40 / 38 t/ha | 2.8 | 11 月中旬休眠 |
  | 柑橘（赣州，2021–2023） | 盛花 03-30 – 04-09，采收 11-10 – 12-20 | 鲜果 36 / 31 / 34 t/ha | 3.5（春梢时 4.0） | 2022 年到最晚采收日仍未成熟 |
  | 苹果栅格（40 × 30） | — | 1106 像元，无失败 | | |
  | 杉木（会同，1 → 24 年） | — | 胸径 18.4 cm、树高 15.7 m、材积 277 m³/ha | 约 4–4.5 | |
  | 马尾松（千烟洲，1 → 24 年） | — | 15.8 cm、12.9 m、201 m³/ha | 1.5–2.5 | |
  | 桉树（南宁，0.5 → 7.4 年） | — | 15.0 cm、21.7 m、162 m³/ha | 3–5 | |
  | 杨树（高唐，1 → 12.9 年，土壤水不受限） | — | 27.5 cm、22.6 m、326 m³/ha | 5–5.5（夏季） | |
  | 栎类（清原，20 → 43 年） | — | 17.6 cm、12.9 m、157 m³/ha | 3.5–4（夏季） | |
  | 森林栅格（40 × 30，会同 2013–2023，杉木 / 马尾松按编号图） | — | 1106 像元无失败；2023 年底全景平均胸径 16.3 cm、树高 13.6 m、材积 200 m³/ha | 2.6–3.0 | 林龄 2–30 年按林班 |
  | 欧洲赤松参数（赛罕坝） | — | 十年后胸径 14 → 15.9 cm | | 与 r3PG 对照用的树种 |

  量级与各地常见水平一致，但没有与田间、样地实测对比。
- 3-PG 与 r3PG 0.1.6 逐月对照（5 个算例，含落叶、死亡、自疏、缺水）：除材积外相对差 ≤ 1×10⁻⁸；年轻林分材积最多差 0.07%（r3PG 输出的材积滞后一个月，不照搬）。
- 规模：作物栅格模式 1 万 / 25 万 / 100 万像元一季冬小麦（36 个输出日期）分别 0.4 / 26 / 101 s（单线程 numpy）。
- 健壮性（`robust_check.py`）：只有日期和气温（缺几天、有 −999）的气象、没有降水的自动灌溉、未知作物（高粱 → 通用 C4）、中文作物名（“春玉米”）、雨养棉花、格式不对 / 时段外的灌溉事件 + 不认识的覆盖参数、收获早于成熟、气象只到生长季中途、栅格里土壤常数为 NaN 或无效 + 播种偏移超出时段、未知果树（荔枝 → 通用常绿）、格式不对的采收日、落叶树起始叶量为 0、未知树种，都完成并标注；播种早于气象起点、全部掩膜、年份范围里没有气象时失败并说明原因；缺 `startDate` 时请求无效（退出码 2）。

## 4. 健壮性

- 可选输入缺失时用参数里的常数继续算，写进 `degraded`。
- 按行块计算：某块出错时逐行重试，单行仍失败只置 `RETRIEVAL_FAILED` 质量位，其余结果照常输出；单个像元失败由 LS4T 算法自己置质量位。
- 组分温度任务：整景编译核内不抛异常，单个像元 / 窗口失败只是状态码；核不可用（缺 numba、自检不过、编译或运行出错）时退回逐像元 / 逐窗口路径并写 `degraded`（`scene-kernel-unavailable`），某一批中心出错时只有这一批改由参考函数计算（`scene-kernel-partial`）。回退路径上单个窗口抛错只置该像元的 `RETRIEVAL_FAILED` 并写 `degraded`（`pixels-failed`）；带约束求解不收敛的像元标为无效并计数。
- 找不到 Python、自检失败或任务缺库时：有引擎实现的任务改由引擎执行并在 `summary.json` 标注；Python 运行失败时同样自动再排一个引擎任务；没有引擎实现的任务直接报错，说明缺什么。
- 可选库缺失（映射表 `optionalImports` 的 rasterio、numba，以及只在读到某种原始格式时才导入的 netCDF4、satpy、pyepr）不会让包导入失败。缺 numba 只影响速度：`--status` / `--list-tasks` 的 `missingAccelerators` 会列出它。任务必需的库缺失时任务不能运行，`missingModules` 报出缺哪些（第 3 节的表）。

## 5. 运行时查找（server/python-bridge.mjs）

依次试：仓库里整理好的随包运行时 `.packaging/python/python.exe` → 安装后的 `<resources>/python/python.exe` → 环境变量 `STREAM_PYTHON` → 开发机 `C:\work\miniconda\python.exe`，取第一个能 `import numpy, streamcore` 的。启动前把解释器目录、`Library\bin`、`Scripts` 放到 `PATH` 最前（conda 环境未激活时 numpy、GDAL 会直接崩溃，退出码 0xc06d007f），设置 `GDAL_DATA`、`PROJ_LIB`/`PROJ_DATA`、`PYTHONPATH`（开发机为 `python/stream-*`；安装后不带包，用解释器自己 site-packages 里 pip 安装的 StreamStudio 包）、`PYTHONUTF8=1`、`PYTHONNOUSERSITE=1`、`NUMBA_CACHE_DIR`（用户数据根下的 `numba-cache`，见 3.5.1）。`STREAM_STUDIO_PYTHON_DISABLED=1` 可强制不用 Python（排障用）；`STREAM_STUDIO_PYTHON_DISABLED_MODULES=numba` 让指定的可选库按缺失处理（对必需库只让 `--list-tasks` / `--status` 把它报成不可用、任务不就绪，并不阻止代码真正导入它；要模拟“没装”须另加导入拦截）。需要 JAX 的任务另外可用 `STREAM_JAX_PYTHON` 指定的单独解释器（见 3.4）。

过渡说明（2026-12-06，2026-12-09 执行）：Python 不随安装包带，由用户按环境清单自己安装（含用 pip 安装 `python/stream-*` 各包），应用只检查并报告缺什么（第 3 节的 `modules` / `missingModules`）。2026-12-09 起 `electron-builder.yml` 不再带 `.packaging/python`，`stage:package` 不再整理 Python；安装后用户的解释器经 `STREAM_PYTHON` 指定，StreamStudio 包从该解释器自己的 site-packages 导入。下面第 6 节的随包运行时整理（`stage-package-assets.mjs --python-only`）只留作开发者自用。

## 6. 随包运行时

```bat
node tools\build-python-runtime.mjs --channel https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge/
set STREAM_PYTHON_RUNTIME=<上一步给出的环境目录>
npm run stage:package                      :: 或 node tools\stage-package-assets.mjs --python-only
```

- `tools/python-runtime.json` 定义内容：Python 3.12、numpy、scipy、GDAL、h5py、netCDF4、scikit-learn（openblas，不要 MKL）；不加 pandas、matplotlib；JAX 不进默认安装包；numba 也不在其中（2026-12-06 定：Python 库今后不随安装包带，不再往随包运行时里加新库），所以用这个运行时跑组分温度任务走的是逐像元 / 逐窗口回退。
- `tools/build-python-runtime.mjs` 用 conda 建干净环境（缺省 `%LOCALAPPDATA%\stream-studio-build\python312`）。离线或下载失败时退出码 2；此时可设 `STREAM_PYTHON_RUNTIME=C:\work\miniconda` 降级整理（版本 3.11、体积更大，`runtime-manifest.json` 标 `fallback-dev-miniconda`）。
- `tools/stage-package-assets.mjs` 不整目录复制 `Library\bin`：取解释器、DLLs、标准库（去掉 test、idlelib、tkinter 等）、白名单与 conda 依赖闭包里的 site-packages，再从全部 `.pyd/.dll` 的导入表（含延迟导入）补齐依赖 DLL；导入表看不到、运行时才加载的 DLL（openblas 等）按 `dynamicDlls` 带上。另带 `Library\share\gdal`、`proj` 和 `python/stream-*` 各包（放在 `stream-packages/`）。最后在只含运行时目录与 `System32` 的 `PATH` 下做导入与 GDAL 读写自检，结果写进 `.packaging/python/runtime-manifest.json`。
- `electron-builder.yml` 曾把 `.packaging/python` 带到 `<resources>/python`；2026-12-09 起不再打包。

2026-12-06 实测（conda-forge 镜像，Python 3.12.16、numpy 2.5.5、scipy 1.18.1、GDAL 3.13.3、h5py 3.16.0、netCDF4 1.7.5、scikit-learn 1.9.1）：整理后 4432 个文件、279 MB，7z 压缩约 57 MB；同一工作树分别带与不带 Python 构建安装包，为 246.7 MB 与 179.8 MB，增量 66.9 MB。用安装包解包目录 `win-unpacked\resources\python`、`PATH` 只含 `System32` 时，六个 P1 合成算例全部完成，结果与开发机一致。没有在真正未装 Python 的另一台机器上安装验证。P4 的五个合成算例在 `.packaging\python`（`PATH` 只含运行时目录与 `System32`，包用仓库里的 `python/stream-*`）下同样全部完成；`.packaging/python/stream-packages` 是整理时的快照，改了 `python/stream-*` 之后打包前要重新运行 `stage:package`。

2026-12-06 按单一参考原则精简后重新整理（`STREAM_PYTHON_RUNTIME=C:\work\streamsim\scratch\py\python312-build`，不设这个变量会降级到开发机 miniconda 且 scipy 自检不过）：4366 个文件、292 MB（278.5 MiB），`stream-packages` 下是 `stream-core`、`stream-inv`、`stream-normal`、`stream-fusion`、`stream-apps`、`stream-sensors` 六个，没有 `stream-tirt`；`PATH` 只含运行时目录与 `System32` 时 `--list-tasks` 给出 12 个任务（组分温度只有 `inv.lsct2`、`inv.lsct3`），两个新任务的合成算例都完成，产品与开发机 miniconda（numpy 2.2 / scipy 1.17）的结果逐位相同。**这一结论只对当时的快照成立**：之后 3.5.1 的整景计算改动没有重新整理，`.packaging/python/stream-packages` 现在是旧快照（`stream-core` 的 `context.py`、`optional.py`、`run.py`、`tasks/__init__.py`、`tasks/component_tasks.py` 与仓库不同，`stream-inv` 的 `lsct3_staged.py` 不同、缺 `lsct3_scene_kernel.py`；2026-12-06 审计）。在随包运行时去掉之前，打包前必须重新运行 `stage:package`。

## 7. 测试

2026-12-06 起测试只保留 `tests/` 下的编号工程（见 `tests/README.md`），不另写脚本测试。原来的 `tools/test-python-bridge.mjs`、`python/stream-core/tests`（合成算例、组分温度专项、依赖核对、`lsct3_evo_check.py` 等）、`python/tests-ls4t`（同步来的 LS4T 测试）与汇总脚本 `tools/run-all-tests.mjs` 已删除。Python 任务用这些工程经服务端或 `python -m streamcore.run` 运行核对；直接运行时先按第 5 节设置 `PATH`、`GDAL_DATA` 与 `PYTHONPATH`。`python/stream-jax/tests`（StreamJAX 自带测试，见 3.4）不在此次删除范围内。
