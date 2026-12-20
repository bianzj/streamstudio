# 公式统一收尾：开 MOST 后的能量平衡收敛退化（VoxelEB / FacetEB）报告（unify-ve-conv，2026-12-08）

仓库 `C:\work\streamstudio`，下文路径相对 `models/engine/`。**没有改物理公式**，只改了收敛判据、欠松弛和回退。`unified_exchange.h/.glsl`、着色器、`pixeleb/`、`python/`、`docs/` 都没有动。
工作目录 `C:\work\streamsim\scratch\param-audit\ve-conv\`：运行脚本 `run.ps1`、`summary.ps1`、`cmp.ps1`（逐文件 MD5）、`final-suite.ps1`、`fe-cpu-suite.ps1`；结果在 `runs\`；构建日志 `build-*.log`；改后源码副本 `src-final\`。
引擎：`stream-engine-before.exe`（任务开始时 bin_x64 的 exe，即出问题的 run 用的那个）、`stream-engine-baseline.exe`（22:43 用当时源码重新构建，未含本次改动，作对照基线）、`stream-engine-final.exe`（最终版，**已部署**在 `models/bin_x64/Release/stream-engine.exe`，SHA256 AC2BCAD0…86BD）。

## 0. 结果（先看这里）

| 检查 | 改前（基线） | 改后 |
|---|---|---|
| 001-maize crop_gpp_npp，VoxelEB，**开 MOST** | 47 个节点中 6 个未收敛（4、32、33、35、37、38），未收敛单元合计 20279；节点 4 为 83 %，32/33/35/37/38 为 100 %；运行状态 non_converged（exit 2） | **47/47 全部收敛**，未收敛单元 0，exit 0。2 个节点（33、35）进入括号法回退（分别多用 183、96 次迭代），最大迭代 234 次。整次运行 17.1 s（改前 16.6 s） |
| 同上，**关 MOST** | 47/47 收敛 | 输出 239 个文件（tif、bin、csv、txt）与基线**逐位相同** |
| 003-urban urban_block，VoxelEB（复制后改 stabilityCorrection=true） | 5/5 收敛 | 开 MOST、关 MOST 都与基线**逐位相同**（各 44 个文件） |
| 003-urban urban_block，**FacetEB 开 MOST**（GPU 能量） | **5/5 节点未闭合**（60 轮用完，未闭合面元 3324–11348，即 2.7–9.2 %），status non_converged | **5/5 闭合**（39–65 轮，未闭合面元 53–119，< 0.1 % 判据），status completed |
| FacetEB 开 MOST，CPU 能量路径（`STREAM_ENGINE_FACET_ENERGY_BACKEND=cpu`） | 5/5 未闭合（3214–11607 面元） | 5/5 闭合（39–65 轮） |
| FacetEB **关 MOST**（GPU 与 CPU 能量路径） | 5/5 闭合 | 两种路径的输出都与基线**逐位相同**（各 28 个文件） |
| `histream_cpu_voxel_soil_test`（VoxelEB CPU 回退，cmake 目标） | 通过 | 通过；新增 153 个低风、H ≈ 0 的开 MOST 用例，全部闭合（平均 4.6 次，最多 10 次；改前同样用例平均 6.5 次，也全部闭合）。关 MOST 的各项输出与改前相同；开 MOST 白天例 320.558 → 320.593 K |
| 构建 | — | `tools/build-engine.ps1` exit 0，command/facetrtcore/voxeleb/cpu_soil_energy 无新增告警 |

开 MOST 的 crop 示例，在改前已收敛的节点 1–3、5–31 上，10.5 µm 亮温场景均值与基线之差 ≤ 0.015 K（节点 5 为 0.05 K，原因是节点 4 现在收敛到不同的状态，经热历史带过来）。原来未收敛的节点变化 0.2–1.2 K，变化后的亮温更接近关 MOST 的结果（例如节点 32：基线 307.60 K，改后 308.76 K，关 MOST 309.05 K）。节点 39–47 的差 0.01–0.24 K 来自 32–38 的热历史。逐节点对照见 `ve-conv\crop-most-compare.csv`。

## 1. 原因

### 1.1 VoxelEB（GPU 主路径）

在 `command.cpp` 加了临时逐轮打印（已删除），打印场景 H、w*、1/L、u*、未收敛状态数。根因有两个，都出在**场景标量的不动点迭代**上，而不是逐体元的温度牛顿迭代：

1. **低风时 1/L 在稳定 / 不稳定两支之间做 4 周期振荡**。节点 4（02:20，风速 0.19 m/s）的 u* 为 0.010–0.027 m/s。这时 ∂(1/L)/∂H = κg/(ρcpTa u*³) ≈ 1.5–13 m⁻¹ 每 W m⁻²，H 只要变 ±0.1 W m⁻²，目标 ζ 就在限幅 −5 与 +1 之间跳。原判据 |Δζ| ≤ 0.02 + 0.02|ζ| 要求场景 H 稳定到约 0.003 W m⁻²，实际做不到。实测轨迹（每 4 轮重复一次，直到第 50 轮）：
   ```
   1/L=+0.058(ζ 0.2) → H=−0.57 → 目标 ζ=+1 → 1/L=+0.175
   1/L=+0.175(ζ 0.6) → H=+0.13 → 目标 ζ=−5 → 1/L=−0.640
   1/L=−0.640       → H=−13.4 → 目标 ζ=+1 → 1/L=−0.175
   1/L=−0.175       → H=−8.65 → 目标 ζ=+1 → 1/L=+0.058
   ```
   每轮 1/L 一变就重算气动阻抗，ra 在几十到几百 s/m 之间跳，体元温度追不上，残差 > 2 W m⁻² 的状态数一直在 3000–6600。0.5 的固定欠松弛正好形成这个极限环。
2. **w* 在 H → 0 处斜率无穷**。1/L 稳住后（只改第 1 条时，节点 33、35），剩下的振荡来自 w*：w* = c·max(H,0)^⅓，c ≈ 0.32，H = +0.2 W m⁻² 就给出 w* ≈ 0.19 m/s，大于实际风速 0.06–0.4 m/s 的一半。判据 |Δw*| ≤ 0.05 m/s 要求 H 稳定到 0.004 W m⁻²，也做不到。同时这是正反馈：H > 0 → w* 增大 → 交换增强 → H 改变，场景 H 在 ±1 W m⁻² 之间以约 10 轮的周期振荡。
3. **不是**下面两个原因：DOE-2 自然对流（crop 场景没有建筑）、Ball–Berry（生理在第 25 轮后冻结；振荡在前 10 轮就已出现，周期由 1/L 和 w* 决定）。新 Ball–Berry 让白天、傍晚的冠层显热接近 0（16:20–19:20 的场景 H 为 −8 到 +1 W m⁻²），这只是让场景更常落到 H ≈ 0 的区域，是**触发条件**。

### 1.2 VoxelEB CPU 回退（cpu_soil_energy）

单一平坦土壤，每轮做完整牛顿步，原判据下 153 个低风用例也都能收敛，所以**没有出现**这个问题。为保持判据一致，仍按同一思路改了（见 §2.2）。

### 1.3 FacetEB（urban_block，白天 10:20–12:20）

FacetEB 每个地面柱都有自己的 1/L（65536 个柱）。在临时打印里看到，未闭合的面元主要是**街道树叶片**（约 80 %），其余是地面面元。所在柱的特点：LAI 2–5、h 4–5 m、z − d ≈ 41 m、u* ≈ 0.08–0.15 m/s，柱显热 H 在 ±5 W m⁻² 之间来回（树在蒸腾，接近“绿洲”状态）。原来每轮都对 1/L 做 0.5 的无条件松弛，而 z − d = 41 m 时，ζ 判据 0.02 相当于 1/L 只允许差 5e-4 m⁻¹。于是这几千个柱的 1/L 每轮都在变，它们的叶片 / 土壤阻抗也跟着变，叶片残差闭合不了。另外，FacetEB 的收敛判据只看能量残差，不看 1/L，60 轮用完后状态是 non_converged。

## 2. 改动（只改收敛控制，三引擎判据思路一致）

各引擎的共同做法如下（与 st 的 §2.11 同源）：

- **H 空间容差**：1/L 的收敛容差按显热精度换算。满足下面任一条件就算收敛：原 ζ 判据；或 |H − H(1/L)| ≤ ΔH，其中 H(1/L) = −ρcpTa u*³(1/L)/(κg)，ΔH = 1 W m⁻²。第二个条件等价于 st 的 |1/L − target| ≤ |b|ΔH/u*³。
- **符号一致性保护**（st 没有，本次新增）：用 H 空间判据判收敛时，还要求 1/L 与 H 不矛盾，即 sign(1/L)·H ≤ ΔH/4（允许的噪声），或者近中性 |ζ| ≤ 0.1。原因：u* 很小时 H(1/L) ≈ 0，任何稳定的 1/L 都会“满足”H 判据。试验版（v2）里就出现过早晨节点 15 停在 H = +0.75 W m⁻²、ζ = +0.5 的错误稳定支，而正确解是 H = 14 W m⁻²、ζ = −0.9。加了这条保护以后不再出现。
- **自适应欠松弛**：与 st 的常数相同。误差变号时松弛系数减半（下限 0.02），同号时每步 ×1.1（上限 0.5）。
- **回退**：原迭代预算内闭合的节点不进入回退；关 MOST 的节点从不进入。

### 2.1 VoxelEB GPU — `voxeleb/command.cpp`

| 位置 | 内容 |
|---|---|
| :246 `stabilitySensibleMismatch` | 新辅助函数，返回 \|H + ρcpTa u*³(1/L)/(κg)\|（u* 下限 0.001，与 `desiredInverseObukhov` 相同） |
| :256 `convectiveSensibleHeat` | 新辅助函数，Deardorff w* 的反函数 H(w*) = w*³ρcpT/(g zi)，常数取共用库 |
| :801–815 | 常数：`kStabilitySensibleTolerance = 1`、自适应松弛常数、括号法常数（`kNormalIterations 50`、`kBracketBudget 8`、`kBracketDamping 0.25`、`kBracketInnerLimit 40`） |
| :865–872 w* 判据 | 原条件 \|Δw*\| ≤ 0.05 m/s，现在也可以用 \|max(H,0) − H(w*)\| ≤ ΔH 满足。**只在开 MOST 时启用**：试验中对所有节点启用后，关 MOST 的结果从节点 4 起就变了，不满足“关 MOST 结果不变”，所以限定在开 MOST |
| :911–940 1/L 判据与更新 | H 空间判据 + 符号保护；用自适应松弛替代固定 0.5 |
| :942–975、:977–982 括号法回退 | 开 MOST 且 50 轮内没有闭合时，最多再迭代 8×50 轮（与 st 的 `kBracketBudget = 8` 相同）。做法：先冻结 1/L，把温度、w*、街谷闭合（w* 与场景 H 欠松弛 0.25；冻结 40 轮仍未闭合也继续往下）；然后按 target − 1/L 的符号做扩展 + 二分，1/L 限在 ζ ∈ [−5, 1] 内。回退阶段的判据放宽到 2 倍容差（即 st 的验收容差） |
| `voxelebio.h` `stabilityBracketIterations`、`voxeleb.cpp` 诊断 | energy_balance 诊断 JSON 的 `stability` 下新增 `bracketFallbackIterations` 和 `convergence`（判据说明文字）。这两个字段只在开 MOST 时输出 |

### 2.2 VoxelEB CPU 回退 — `voxeleb/cpu_soil_energy.cpp`:200–245

做法同上：H 空间判据（ΔH = 1 W m⁻²，即该函数原有的显热容差）、符号保护、自适应松弛；1/L 只在未收敛时移动（原来每轮都移动）。没有加括号法：单土壤每轮做完整牛顿步，用例中最多 10 轮就闭合。`tests/histream/cpu_voxel_soil_test.cpp` 新增 153 个低风、H ≈ 0 的开 MOST 回归用例（风速 0.06/0.19/0.32 m/s × L↓ 380–420 W m⁻² × 3 个初温），并断言全部闭合。

### 2.3 FacetEB — `shared/physics/facetrtcore.cpp`

| 位置 | 内容 |
|---|---|
| :6069–6072 `couplingLimit` | 开 MOST 时，迭代上限为 2 × `couplingIterations`（缺省 60 → 120）。超出原预算的轮次冻结各柱 1/L（w* 照常更新），只闭合温度，即 st 括号法的第一步“先在冻结的 1/L 下闭合温度”。FacetEB 每柱一个 1/L，不再逐柱二分 |
| :8147–8205 `updateStability` | 各柱判据为原 ζ 判据，或 H 空间判据 + 符号保护（ΔH = 1 W m⁻²，H 用柱显热）；满足就不再移动该柱的 1/L。未满足时逐柱自适应松弛 |
| :8604、:8813 | GPU 与 CPU 两条耦合循环都改为 `coupling < couplingLimit`，并设置 `stabilityFrozen` |
| :8909–8915 节点记录 | 只在开 MOST 时新增 `iterationLimit`、`stabilityFrozenPhase`、`stabilityUnconvergedColumns`（最后一次更新时仍未满足判据的柱数，urban_block 为 10–178 个，共 65536 个） |

urban_block 开 MOST 的结果：节点 20–22 在原 60 轮内闭合（40–50 轮）；节点 23、24 进入冻结阶段，各再用 5 轮闭合。

## 3. 关 MOST 时是否逐位不变

**是**，按逐文件 MD5 比较（`cmp.ps1`；JSON / 日志含时间戳和路径，不比较）：

| 算例 | 比较的文件 | 结果 |
|---|---|---|
| crop_gpp_npp VoxelEB 关 MOST（基线 exe vs 最终 exe） | 239（47 个 tif、189 个 process/diagnostics bin、csv、txt） | 0 处差异 |
| urban_block VoxelEB 关 MOST | 44 | 0 处差异 |
| urban_block FacetEB 关 MOST，GPU 能量 | 28 | 0 处差异 |
| urban_block FacetEB 关 MOST，CPU 能量 | 28 | 0 处差异 |
| cpu_voxel_soil_test 关 MOST 各项 | 打印值 | 与改前相同 |

另外，urban_block VoxelEB **开 MOST** 也逐位不变：那里的节点原来就在普通迭代内闭合，也没有触发误差变号。同一输入、同一 exe 跑两次，开 MOST 的 crop 输出逐位相同，结果可复现（用试验版 v5 验证；最终版的计算路径与 v5 相同，只是去掉了滞回）。

保证逐位不变的方式：所有新判据和回退都放在 `stability` / `stabilityCorrection` 分支里。关 MOST 时 1/L 恒为 0，w* 判据仍走原条件，迭代上限仍为 50 / 60。

## 4. 风险与说明

1. **开 MOST 的结果有变化**（不是逐位）。自适应松弛与“已收敛就不再移动 1/L”会让少数白天节点多走几轮（crop 节点 1–10 多 2–5 轮），结果差 ≤ 0.015 K。H 空间容差意味着低风、H ≈ 0 的节点，其 1/L 只确定到 ΔH = 1 W m⁻² 对应的范围（例如节点 4 收敛在 ζ = 0.49，而 ζ 判据下的“完全不动点”会是限幅 ζ = 1）。这与 st 接受的判据含义相同：H 本身只精确到 ΔH。
2. **符号保护是在 st 之外新加的**，st（pixeleb/energy.cpp）没有。st 的目标 1/L 不限幅、u* 一般较大，暂时没有遇到错误稳定支。是否把它补进 st 请主代理决定；按本文的写法加一行即可（H 判据再与上 `sign(1/L)·H ≤ ΔH/4 || |ζ| ≤ 0.1`）。
3. **迭代数可能超过 50 / 60**。VoxelEB 的 `temperatureIterations` 最多可到 450（本例最多 234）；FacetEB 的 `iterations` 最多可到 2 × `iterationBudget`（本例 65 > 60）。如果 server / GUI 用“iterations == 预算”判断预算用完，需要改用新字段（ve：`stability.bracketFallbackIterations`；fe：`stabilityFrozenPhase`、`iterationLimit`）。我没有检查 `server/`、`src/`（不在范围内）。
4. 括号法的二分在 ζ 限幅处若仍指向区间外（`next == 1/L`），直接结束迭代，节点照常按未收敛报告；本例没有发生。st 会在回退失败后恢复“最佳估计”，VoxelEB 的温度在 GPU 上，没有做快照恢复。
5. Python 镜像（stream-jax 的 ve/fe 求解器）**未同步**（不在范围内）。若 Python 也要逐项对齐 C++ 的收敛控制，需要补同样的判据、符号保护、自适应松弛与回退。
6. 建议 `docs/` 补充（我没有改）：runtime-principles / theory-manual 的 VoxelEB、FacetEB MOST 部分写明 §2 的判据、回退和新诊断字段；code-modules 写明 `command.cpp` 的两个新辅助函数和 `cpu_voxel_soil_test` 的新用例。
7. 没有覆盖到的路径：VoxelEB 的局地闭合（`fluid.localExchange`，该模式下 MOST 被关闭）、城市街谷 + 开 MOST 的 VoxelEB 括号法分支。urban_block VoxelEB 开 MOST 在普通迭代内就闭合，没有进入回退。
