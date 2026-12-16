# 开发更新与用户发布

用户于 2026-11-01 明确区分两类交付，适用于当前各软件项目：

- 日常开发：代码、测试代码、最小验证材料和开发文档保留在 C 盘项目，通过 GitHub 提交与推送更新。小修改完成相应测试级别检查即可，不自动增加版本号、构建安装包或创建 GitHub Release。
- 用户发布：安装包、可实际运行的案例、必要用户说明和文件清单放在 D:/releases/<项目>/<版本>。同一项目的安装包与案例在一个发布目录内。用户明确要求发布、或明确安排发布版本时再执行发布流程。
- 研究数据、历史运行、SCOPE 对比、维护记录与开发归档保留在相应研究/归档目录，不自动混入用户包。
- 开发文档在 C 盘维护；供用户阅读的手册可以随发布包提供副本。测试脚本、验收摘要在 C 盘项目；原始测试日志和输出在项目忽略目录 .test/，不随用户包分发。**2026-12-14 分层整理**：
  - 仓库 `tests/` 只放**一定会随安装包一起打包进程序的全功能轻量小案例**（当前 11 个注册示例 + 1 个并列反演工程，共约 5.8 MB，全部登记在 `tests/catalog.json`，覆盖全部 7 大模式与核心物理方法，不依赖已移除的 `tests/inputs/`；见 `tests/README.md`）。大体积研究案例（001–004 研究变体）、Python 生长/孪生案例（008-growth）与北京 300 m 完整参考图均已自包含迁出到外部发布目录 `D:/releases/streamstudio/cases/`。
  - 仓库 `assets/` 只放**随安装包打包的通用数据库**（约 87.6 MB：3.31 MB 紧凑二进制大气 LUT `simple_modtran_lut.bin`、光谱库、DEM 库、纹理库、48 个通用 OBJ 模型）。大体积精细植被模型（5 棵 >15 MB 真实树）、8 个作物多生育期 OBJ 以及 RAMI-V 森林基准场景库（`HET07_JPS_SUM`，71.4 MB）归入**加强数据库**，单独放在 `D:/releases/streamstudio/databases/Enhanced-Assets/`；原始可读大气 CSV 备份在 `D:/releases/streamstudio/databases/Atmosphere-LUT-CSV/`；案例重型报告图件与非随包开发文档 PDF 放 `D:/releases/streamstudio/cases/` 与 `D:/releases/streamstudio/docs/`。
- 可行案例必须具备完整输入、相对路径、操作说明和明确的运行核验范围。文件齐全或哈希相同只能证明文件完整性，不能替代运行检查或科学精度验证。
- 公开发布的网盘分享链接记在仓库首页 README 的“百度网盘”一节、[在线图文案例库](cases/README.md)与 [开发更新与用户发布](development-and-release.md) 里；更换分享链接时三处同步更新，旧链接注明被替换，避免同一入口出现两个有效链接。当前链接（2026-12-10 起，网盘内「STREAM 分享」）：https://pan.baidu.com/s/1mfdpK94ORjf75R8xSZTJqg?pwd=j2pn ，提取码 `j2pn`。

Stream Studio 开发入口：C:/work/streamstudio。用户交付入口：D:/releases/streamstudio/2.3.1（2026-12-10 起；2.0.1、2.1.0、2.2.0、2.3.0 的交付目录保留）。2.3.1 的发布说明见 [release-2.3.1.md](release-2.3.1.md)；2.3.0 的发布说明见 [release-2.3.0.md](release-2.3.0.md)；2.2.0 的发布说明见 [release-2.2.0.md](release-2.2.0.md)；2.1.0 的发布说明见 [release-2.1.0.md](release-2.1.0.md)，验收记录见 [user-release-cases-20261127.md](testing/user-release-cases-20261127.md)。2.3.1 之后的开发版变更记在 [下一版本更新说明（草稿）](release-next-draft.md)，版本号保持 2.3.1，不构建正式安装包、不创建新的交付目录，直到用户再次要求发布。交付目录用 `tools/prepare_user_release.py` 生成（2.1.0 首次实际使用）：在 Windows 下用 `cmd /c "powershell -File tools\build-engine.ps1 ... > log 2>&1"` 构建引擎（`build-engine.ps1` 设了 `$ErrorActionPreference='Stop'`，在 PowerShell 里用 `2>&1` 合并输出会把 CMake 警告当成错误；`npm run pack:win` 里的 `build:all` 步骤在部分 shell 下静默不执行，打包前应核对 `models/bin_x64/Release/build-manifest.json` 的版本与时间）。访问 GitHub 超时时，把本机缓存的 Electron 压缩包（`%LOCALAPPDATA%\electron\Cache`）解压后用 `npx electron-builder --win nsis -c.electronDist=<目录>` 打包（之前必须先运行 `npm run stage:package`：它除了整理资源与示例，还把引擎依赖的 VC++ 运行库与 `vulkan-1.dll` 复制到 `.packaging/engine-runtime/` 并入安装包的 `engine/`，缺来源时中止；见 [2.3.0 发布说明](release-2.3.0.md)“安装包随带引擎运行库”）；在 DSH 等 Electron 宿主的 shell 里运行 `StreamStudio.exe` 前先清除 `ELECTRON_RUN_AS_NODE`。

构建陷阱（2026-12-09）：`build/engine/CMakeCache.txt` 里的 `Z_VCPKG_PWSH_PATH`（及 `Z_VCPKG_POWERSHELL_PATH`）若指向已不存在的 pwsh（例如卸载后的 `C:/Program Files/WindowsApps/...Codex.../pwsh.exe`），vcpkg applocal 的 post-build 步骤报 MSB3073，`build-engine.ps1` 报失败、不写构建清单 `build-manifest.json`（exe 其实已链接好；一次 `--target` 多个目标时 MSBuild 会在第一个目标后停止）。现已改为 Windows PowerShell 路径（`C:/Windows/System32/WindowsPowerShell/v1.0/powershell.exe`）。再遇到时改这两个缓存项或重新配置时传 `-DZ_VCPKG_PWSH_PATH=<存在的 powershell.exe>`，然后核对构建清单的时间。

详见 [案例验收记录](testing/user-release-cases-20261101.md)。

服务端开发约定（2026-11-23 起）：HTTP 服务线程只做请求调度与小文件读写。会整读大文件、解析大 JSON、解码/编码 TIFF/ENVI、整读 OBJ 或遍历结果目录的新接口，应作为任务加入 `server.mjs` 的 `HEAVY_TASKS`，经 `heavyTasks.run(...)`（常驻线程池，`server/task-pool.mjs`）或 `runPostprocessTask`（一次性线程，用于运行结束后的出图/转换）执行；返回 JSON 的任务在线程内序列化成 `bytes`，以 Transferable ArrayBuffer 传回，由 `json()` 原样发送。线程入口是 `server.mjs` 本身（按 `workerData.kind` 分支，与 FacetEB 出图线程相同），打包时无需额外文件；线程无法启动时自动退回服务线程同步执行。`STREAM_STUDIO_TASK_WORKERS=0` 可整体关闭，用于对比排查。服务端改动的响应一致性与并发延迟可用临时脚本对比（不进仓库）。

打包后检查（2026-12-09 起）：用 node 模式检查打包后的服务端时（`ELECTRON_RUN_AS_NODE=1`，`<安装目录>\StreamStudio.exe <安装目录>\resources\app.asar\server.mjs`，两个路径写绝对路径），还要设 `STREAM_STUDIO_RESOURCE_ROOT=<安装目录>\resources`（桌面壳会自动传）；否则资源根落在 app.asar 内部，示例列表为空、找不到引擎。服务端运行期 import 的前端模块必须同时列在 `electron-builder.yml` 的 `files` 里（2.3.0 漏了 `method-options.js`，打包前补上）。安装包不打包 Python（不带解释器，也不带 StreamStudio 的 Python 包，2026-12-09 定）：`electron-builder.yml` 不再引用 `.packaging/python`，`npm run stage:package` 只删除旧的 `.packaging/python`（`--python-only` 仍可单独整理，供开发者自用）。
