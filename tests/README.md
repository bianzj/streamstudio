# tests：测试工程与案例

本目录是仓库里**唯一**的工程目录。内置示例、研究案例和后续新增的测试都放在这里，**不再区分回归、示例或研究案例**；正向模拟和反演（同化）测试放在**同一个案例目录**里，由工程 JSON 本身区分。

## 目录约定

| 位置 | 内容 |
| --- | --- |
| `NNN-名称/` | 一个案例（编号三位，续排）。主工程和各变体共用案例编号，每个三维工程在自己的目录中以 `project.json` 为入口 |
| `inputs/` | 研究案例 001–004 共用的、按内容去重的输入（OBJ、位置文件等）；工程里的路径都是相对路径 |
| `catalog.json` | 内置示例索引（打包进安装包的示例，服务端按它列出“打开示例”） |
| `README.md`、`.gitattributes` | 本说明；字节保持规则 |

- **正向与反演同在一个案例里**：STREAM 遥感工程的 `scene.assimilation` 缺省即直接（正向）模拟，`scene.assimilation.mode = "assimilate"` 即同化（反演；旧的 `scene.inversion` 块也属反演）。同一个案例目录可以并列 `project.json`（正向）和 `project-assimilation-*.json`（反演），共用同一份 `inputs/`。stream-engine 三维工程目前没有反演字段，三维案例里的反演工作（`python/stream-sim`）在命令行侧，对应的三维工程放进同一个案例目录。
- 工程里的路径都用相对路径；运行输出写入工程目录下的 `output/`（已被 `.gitignore` 忽略，不入库）。
- 仓库内测试采用 `project.json`。打开目录时默认读取该文件，显式选择 `project-maize1.json` 等文件时，StreamStudio 按工程内容校验并使用所选文件。
- 001–004 的变体目录用场景或参数命名，例如 `001-maize/stage-01/project.json`、`003-urban/baseline/project.json`。同一案例下的输入仍引用 `tests/inputs/`。
- 新增变体时，在案例下建一个新目录，放入有效的 `project.json` 并按该目录调整输入路径。直接打开即可运行。需要在案例库中列出时，再登记相应索引。
- 工程引用共享资源库（OBJ 库、光谱库）时写成以 `assets/` 开头的路径，由服务端解析到资源根。
- 复制案例使用时，整个 `tests/` 复制到全英文可写路径，保持案例目录与 `inputs/` 的相对关系；请勿只下载单个 JSON。

## 现有案例

| 编号 | 目录 | 内容 | 来源 |
| --- | --- | --- | --- |
| 001 | `001-maize/` | 玉米：生长阶段与 Vcmax 对照（FacetEB），以及内置示例 `crop_gpp_npp/`（VoxelEB） | 研究案例 + 内置示例 |
| 002 | `002-rainforest/` | 热带雨林三维场景与多波段光线追踪，以及内置示例 `forest/`（VoxelEB） | 研究案例 + 内置示例 |
| 003 | `003-urban/` | 城市街区热环境（基线、绿化、浅色屋顶），以及内置示例 `urban_block/`（VoxelRT/VoxelEB/FacetEB，含 TEB 街谷显热） | 研究案例 + 内置示例 |
| 004 | `004-yanqing/` | 延庆山地风场 | 研究案例 |
| 005 | `005-modis-beijing-eb/` | 北京 MODIS 1 km，ERA5 能量平衡（STREAM 遥感） | 内置示例 |
| 006 | `006-landsat-beijing-eb/` | 北京 Landsat 300 m，ERA5 能量平衡（STREAM 遥感） | 内置示例 |
| 007 | `007-beijing-multisensor/` | 北京多传感器观测模拟（7 个传感器、16 个观测角变体，`run_all.mjs`） | 内置示例 |
| 008 | `008-growth/` | STREAM 植被生长模块 Python 任务（28 个请求）：小麦、玉米、水稻、大豆、棉花的主要种植类型，苹果、柑橘果园，杉木、马尾松、桉树、杨树、栎类与欧洲赤松森林，典型草原、高寒草甸、城市草坪，作物、果园、森林各一个栅格模式，北京地类栅格的整景植被生长与对接 STREAM 影像工程；`request-*.json` 用 `python -m streamcore.run` 运行，气象是 NASA POWER 逐日数据（`inputs/`） | 测试工程 |

图文案例库（报告、图件、`manifest.json` 的文件哈希清单）在 [docs/cases](../docs/cases)。001–004 的输入和发布字节用 SHA-256 登记，`.gitattributes` 保持这些文件不做行尾转换；原内置示例（`crop_gpp_npp`、`forest`、`urban_block`、005–007）沿用仓库默认的行尾规范化。

## 与其他位置的关系

- 引擎回归（`tools/regression`）从这里的内置示例生成冻结输入，示例名与目录的映射在 `tools/regression/cases.mjs` 的 `EXAMPLE_DIRS`。
- 安装包只带 `catalog.json` 列出的示例目录（`tools/stage-package-assets.mjs` 整理到 `.packaging/tests/`，安装后在 `resources/tests/`），不带 `inputs/`。
- 原始运行日志、对比结果和一次性验证放在被忽略的 `.test/`，不入库；用户自己的工程放在仓库之外（例如 `D:/cases/StreamStudio`）。
- 2026-11-27 之前：内置示例在 `assets/examples/`，研究案例在 `tests/research-cases/`；两处已合并到本目录，旧路径不再存在。
