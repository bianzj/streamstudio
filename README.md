# Stream Studio

Stream Studio 是 STREAM 模型的桌面与 Web 平台。像元成像和高分辨率三维场景统一由 `stream-engine` 运行。

## 源码与模型入口

按功能查找实现、共享规则和专属能力，见 [Facet、Voxel、Pixel 对照表](docs/model-parity.md)。同步自 LS4T 的 Python 模块和函数见[契约索引](docs/ls4t-python-contracts.md)。

| 部分 | 源码入口 | 用途 |
| --- | --- | --- |
| 原生物理引擎 | [models/engine/](models/engine/README.md) | C++、OpenMP 和 Vulkan。统一执行像元、面元、体元和射线追踪七个模式，供 GUI 和命令行使用。 |
| StreamJAX 可微模型 | [python/stream-jax/](python/stream-jax/README.md) | 物理过程的 JAX 重构，支持梯度、灵敏度分析和反演研究。各模块的对照范围见 [模块注册表](python/stream-jax/registry/modules.md)。 |
| StreamSim 神经代理 | [python/stream-sim/](python/stream-sim/README.md) | 用原生引擎生成训练样本，训练、验证和导出 STREAM 模拟的神经代理。通过实验性导出接口供 StreamJAX 使用，当前验证范围见 [代理研究说明](docs/differentiable-inversion-and-surrogate.md)。 |
| 卫星产品 Python 任务 | [python/stream-core/](python/stream-core/) · [stream-inv/](python/stream-inv/README.md) · [stream-normal/](python/stream-normal/) · [stream-fusion/](python/stream-fusion/) · [stream-apps/](python/stream-apps/) · [stream-sensors/](python/stream-sensors/) | 2026-12-06 起由 LS4T 并入：分裂窗 LST、两组分 / 三组分温度（`inv.lsct2` / `inv.lsct3`）、角度与时间归一化、降尺度、多传感器融合与合成、TVDI 和七类传感器读取。经 `python -m streamcore.run` 或服务端 `/api/stream/python/*` 运行，暂无界面。说明见 [Python 任务](docs/python-tasks.md)。单像元 autograd 示例保留在 [stream-inv/examples/](python/stream-inv/examples/autograd-demo/README.md)。 |
| 植被生长模块 Python 任务 | [python/stream-growth/](python/stream-growth/) | 2026-12-08 起：自有的 STREAM 植被生长模块。作物分支 `growth.crop`（WOFOST 式物候与分配 + 光能利用率 + LINTUL 衰老 + 根区水桶；小麦、玉米、水稻、大豆、棉花的主要种植类型已标定），果园分支 `growth.orchard`（苹果、柑橘），森林分支 `growth.forest`（3-PG；杉木、马尾松、桉树、杨树、栎类），草地分支 `growth.grass`（典型草原、高寒草甸、灌丛、湿地、城市草坪）。各分支都能逐像元计算，输出逐日、字段统一；`growth.scene` 按土地覆盖（缺省 IGBP）把整景像元分派到各分支，`growth.stream` 读 STREAM 影像工程、按其地表类型与过境日期生成 LAI 和土壤水分栅格并写出新的影像工程，直接接到 PixelRT/PixelEB。输出给引擎用的 LAI、枯叶 LAI、茎 / 穗面积、株高、土壤水分、生育期、Cab、Vcmax25、Cdm、Cw 与树高、冠幅、覆盖度等状态。说明见 [Python 任务](docs/python-tasks.md) 3.6 节。 |
| GUI 与服务端 | [src/renderer/](src/renderer/) · [desktop/](desktop/) · [server.mjs](server.mjs) · [server/stream/](server/stream/) | 前端页面、Electron 外壳、本地服务和影像任务接口。三维仿真、遥感影像模拟均调用原生引擎。 |
| 工程案例 | [tests/](tests/README.md) | 编号工程与共享输入（测试只用这些工程）。三维工程目录默认打开 `project.json`，也可显式打开结构一致的 `project-maize1.json` 等 JSON 文件。 |

开发时用原生引擎做正向结果对照，用有限差分核对 JAX 梯度。代理按训练覆盖范围报告误差和越域状态，针对现场观测的精度另行验证。GUI 中的 Stream3D 画面代理是独立集成。

**参考实现原则**：Stream Studio 是业务产品，每项能力只放一个推荐实现，排第一、作默认，保证业务能跑；少数备选供用户选择，其余同步进来的代码只在代码和配置里保留，不在界面体现。多版本对比与算法研究在研究库 TIRT 与 LS4T 中进行，研究库有了更好的正向或逆向算法时再设为默认。LS4T 的代码用 `tools/sync-ls4t.py` 同步，不手工复制；引擎移植的 TIRT 物理用 [tools/tirt-parity/](tools/tirt-parity/) 逐项对照。旧配置里已去掉的选项不报错，会降级或换算，并写入 warning。

仓库版本为 **2.3.1**。本地安装包及其验证范围见 [2.3.1 发布说明](docs/release-2.3.1.md)（上一版见 [2.3.0](docs/release-2.3.0.md)、[2.2.0](docs/release-2.2.0.md)、[2.1.0](docs/release-2.1.0.md)），2.3.1 之后的改动记在 [下一版变更草稿](docs/release-next-draft.md)。下方链接提供 GitHub 上的 2.0.1 安装包。

GitHub 下载：[2.0.1 Windows 安装程序、手册与案例包](https://github.com/bianzj/streamstudio/releases/tag/v2.0.1)。

百度网盘（网盘内「STREAM 分享」，安装包、手册与案例包）：

- 链接：https://pan.baidu.com/s/1mfdpK94ORjf75R8xSZTJqg?pwd=j2pn
- 提取码：`j2pn`

桌面程序为 `StreamStudio.exe`，应用标识为 `cn.stream.studio`。用户数据位于 `%APPDATA%\Stream Studio`，桌面数据目录为 `%LOCALAPPDATA%\StreamStudio`，默认输出与示例目录为 `文档\Stream Studio`。

## 安装与案例入口

开发源码、测试和文档在本仓库维护。本地研究案例与发布目录见 [开发更新与用户发布](docs/development-and-release.md)。

| 内容 | 入口 |
| --- | --- |
| 用户安装包、两本手册、九个随附案例（四个已核验影像案例 + 五个三维培训案例） | D:/releases/streamstudio/2.0.1；见 [案例目录](docs/example-library.md) |
| 六个内置精选案例 | 安装后从案例库打开；源码索引 [tests/catalog.json](tests/catalog.json)，工程在 [tests/](tests/README.md) |
| 研究案例与导航 | D:/cases/streamstudio；原 D:/examples 已于 2026-11-04 并入发布目录 |
| 新增研究案例：玉米、雨林、城市街区、延庆山地、光伏草场 | [在线图文案例库](docs/cases/README.md)；含图文报告；001–004附工程输入，005为宣传材料 |
| 测试脚本和验收摘要 | tools/check-user-release-cases.mjs、[本次验收范围](docs/testing/user-release-cases-20261101.md) |

随附四例为 MODIS-ERA5、Landsat-ERA5、MODIS-LSCT、Landsat-LSCT；默认 4×4 区域已通过影像引擎检查。请先将案例文件夹复制到全英文可写路径，再在软件中打开 project.json；当前 ERA5 读取不能保证支持中文路径。LSCT 条目读取已有组分温度用于正向模拟，不做温度反演。

干净环境安装、全部三维模式及科学精度等尚未完成的验收仍保留原范围，见 [2.0.1 发布说明](docs/release-2.0.1.md)。

## 命名约定

| 层级 | 名称 | 落点 |
| --- | --- | --- |
| 产品 | Stream Studio | `StreamStudio.exe`、`cn.stream.studio`、`STREAM_STUDIO_*` 环境变量、三维工程 `stream-studio-project` |
| 模型族 | STREAM | 论文、理论手册 |
| 原生程序 | `stream-engine` | Windows 为 `stream-engine.exe`，运行设置使用 `STREAM_ENGINE_*` |
| 像元模式 | PixelRT、PixelEB | `pixelrt`、`pixeleb`、`/api/stream/*` |
| 三维模式 | VoxelRT、VoxelEB、FacetRT、FacetEB、RayTracing | `voxelrt`、`voxeleb`、`facetrt`、`faceteb`、`raytracing` |

## 结果展示

<table>
  <tr>
    <td width="50%" align="center">
      <img src="src/renderer/public/references/forest-workflow.png" alt="森林场景构建与三维预览"><br>
      <strong>森林场景构建与三维预览</strong>
    </td>
    <td width="50%" align="center">
      <img src="src/renderer/public/references/urban-scene.png" alt="城市建筑三维场景"><br>
      <strong>城市建筑三维场景</strong>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="src/renderer/public/references/crop-temperature.png" alt="作物场景表面温度分布"><br>
      <strong>作物场景表面温度分布</strong>
    </td>
    <td width="50%" align="center">
      <img src="src/renderer/public/references/photovoltaic-scene.png" alt="光伏阵列三维场景"><br>
      <strong>光伏阵列三维场景</strong>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="src/renderer/public/references/ship-scene.png" alt="船舶与海面场景"><br>
      <strong>船舶与海面场景</strong>
    </td>
    <td width="50%" align="center">
      <img src="src/renderer/public/references/angular-effect.png" alt="热红外角度效应极坐标图"><br>
      <strong>热红外角度效应</strong>
    </td>
  </tr>
</table>

## 1.1 重点：异质性体元

Stream Studio 1.1 着重完善了异质性体元工作。传统均质体元只给每个体元一种平均介质属性，网格变粗后容易丢失树叶聚集、枝叶空隙、建筑—植被交错和不同地物重叠形成的方向遮挡。异质性体元在体元化阶段回到原始 OBJ 三角面，对每个有效体元一次性提取真实结构统计量：

- 叶面积/结构体密度 `rho`，描述体元中“有多少结构”；
- X、Y、Z 三个方向的聚集指数 `CIx/CIy/CIz`，描述结构“如何排列和遮挡”；
- 最重要的两个地物类别及其遮挡贡献权重，用于综合光谱、温度与物化属性。

正式 VoxelRT/VoxelEB 求解时不再逐面追踪体元内部几何，而是根据射线方向组合三轴聚集指数，并以 `rho × G × CI(direction)` 进入消光、直射、天空漫射、多次散射和热辐射计算。这样既保留粗体元内部的方向异质性，又维持体元方法适合森林、作物和城市大场景的计算规模。该功能可在“仿真控制 → 异质性体元”中启用；均匀或低细节场景可关闭以减少预处理时间。

详细算法、适用边界和验证方法见[模型理论手册：异质性体元](docs/theory-manual.md#6-异质性体元11-重点)。

## 遥感影像模拟（STREAM）

Stream Studio 通过同一个 CMake 工程构建 `stream-engine.exe`。七个模式及共用模块位于 [models/engine](models/engine/README.md)。

菜单栏“遥感影像模拟”打开 STREAM 工作台。一次模拟对应一个 UTC 过境时刻，输入地表类型 IGBP、LAI、土壤水分、DEM、经纬度（可由 GeoTIFF 地理参考换算）和观测天顶/方位角，得到整景光学反射率（PROSPECT + BSM + STREAM 方向闭合）和热红外亮温。组分温度有两种来源：

- **RT**：已知组分温度，给出 Tss/Tsh/Tcs/Tch（常数、栅格或 4 波段组分温度文件）；
- **EB**：未知温度，用登记好的 ERA5 / ERA5-Land 数据包（一天到一年均可）驱动，从过境当天 00 UTC 逐时次求解四组分能量平衡（`hom3` 节点辐射度、Farquhar 气孔；土壤热默认采用 7 h 表面温度历史卷积）到过境时刻；土壤水分取 ERA5 或用户输入，城市按四组分简化。内置示例“北京市 Landsat 影像-ERA5 单日驱动”附带 2019-08-15 单日 ERA5 数据。

2026-12-06 起，像元引擎移植了 TIRT 的几类非均质地表。按 standard 闭合计算，不给结构参数时结果逐位不变；界面暂无入口，在工程配置或地类表中填写参数：

- **垄行与离散树冠**（`surface.canopyStructure`）：适用于平地、单一坡和 DEM 面元，支持光学、热红外和能量平衡。
- **城市**（`surface.urban`）：按建筑屋顶、墙面和街道成像，街道可含植被；EB 模式下求解 8 组分温度，另写 `urban_components.tif`。
- **统计锥复合地形**（`surface.terrain.mode = "cones"`）：是唯一的复合地形模型。旧的 `hill`、`ridge` 会换算成等价锥群并给出警告。

反演与同化的观测算子仍按均质冠层计算。超出适用范围的情形会降级运行，并在 `scene_summary.json` 的 `warnings` 中标注。参数说明见 [stream.md 的冠层结构、锥群地形和城市章节](models/engine/docs/stream.md#冠层结构垄行与离散树冠)。

结果为保留原网格和坐标系的 GeoTIFF。使用方法见[模型使用手册 5.2 节](docs/user-manual.md#52-遥感影像模拟stream)，引擎与物理模块说明见 [models/engine/docs/stream.md](models/engine/docs/stream.md) 和 [models/engine/docs/stream-porting.md](models/engine/docs/stream-porting.md)。

```text
streamstudio/
├─ models/
│  ├─ engine/                   原生物理源码、着色器和输入资源
│  ├─ bin_x64/Release/          stream-engine.exe 和运行资源
│  └─ nvpro_core/               三维模式的 C++ 构建依赖
├─ python/
│  ├─ stream-jax/               JAX 可微物理与反演
│  ├─ stream-sim/               StreamSim 神经代理训练、评估和导出
│  ├─ stream-core/              任务调度 streamcore.run、栅格与公共工具
│  ├─ stream-inv/               分裂窗 LST、组分温度反演（examples/ 为单像元示例）
│  ├─ stream-normal/            角度、时间、传感器与空间归一化，降尺度
│  ├─ stream-fusion/            多传感器融合与时间合成
│  ├─ stream-apps/              TVDI 等应用
│  ├─ stream-sensors/           AATSR、AHI、ASTER、MODIS、MSG、SLSTR、VIIRS 读取
│  ├─ stream-growth/            STREAM 植被生长模块：作物、果园、森林（3-PG）、草地分支与整景入口
│  └─ sync-manifests/           LS4T 同步清单（来源提交与 SHA-256）
├─ src/renderer/                GUI 源码（src/stream/ 为遥感影像工作台）
├─ desktop/                     Electron 桌面端
├─ server.mjs                   HTTP 服务与三维任务
├─ server/stream/               遥感影像任务
├─ server/python-bridge.mjs     Python 任务的运行时查找与调用
├─ gui/                         GUI 构建产物
├─ build/engine/                原生引擎 CMake 构建产物
├─ assets/                      随附的场景和物理输入
├─ tests/                       编号工程与共享输入
├─ statistic/                   结果统计脚本
└─ tools/                       构建、打包、LS4T 同步和 TIRT 对照脚本
```

克隆仓库并启动 Web 界面：

```powershell
git clone https://github.com/bianzj/streamstudio.git
cd streamstudio
npm ci
npm run build:gui
npm start
```

浏览器打开 `http://127.0.0.1:4173`。本地 API 只接受来自本机地址、`Content-Type: application/json` 的请求，以防其他网页跨站调用。

测试只用 [tests/](tests/README.md) 下的编号工程，可从界面打开，也可以经服务端或 `python -m streamcore.run` 运行核对，不另写脚本测试；原 `npm test` 及 `tools/test-*`、`tools/regression` 等脚本已于 2026-12-06 删除。需要从界面执行模拟时，请先完成下方的统一构建。

文档：

- [模型使用手册](docs/user-manual.md)
- [模型理论手册](docs/theory-manual.md)
- [地表温度与组分温度反演：方法与接口](docs/lst-lsct-inversion.md)
- [Python 任务（LS4T 并入）：包、同步、入口与运行时](docs/python-tasks.md)

统一构建：

```powershell
npm run build:all
```

`build:all` 先编译 GUI，再编译 Release 引擎。CMake 优先使用环境变量 `VCPKG_ROOT`，未设置时会查找项目同级的 `vcpkg` 目录。

模型重新编译入口：

- [三维模式构建配置](models/engine/cmake/histream/CMakeLists.txt)
- `models/engine/cli/scene_main.cpp`
- [三维求解调度](models/engine/shared/histream/engine.cpp)
- `models/engine/facetrt/`（FacetRT 入口、I/O 和着色器）
- `models/engine/faceteb/`（FacetEB 入口、I/O 和着色器）
- `models/engine/shared/physics/`（面元核心及 Vulkan 实现）

CMake 编译依赖本机 Vulkan SDK、Visual Studio 和 vcpkg。`stream-engine.exe` 执行 FacetRT 或 FacetEB 时分别加载 `shader/facetrt` 和 `shader/faceteb`。

## SCOPE 对比资料

唯一保留的一组对比资料位于本机外部目录 `D:\cases\streamstudio\模型对比\SCOPE`，不随项目源码或安装包分发。只有用户明确要求与 SCOPE 对比时才执行；日常开发仅做当前任务相关测试，不自动运行 SCOPE 对比或扩大为正式发布。历史对比说明与结果保存在该目录。

## 主要参考文献

1. Bian, Z., et al. (2017). Modeling the Temporal Variability of Thermal Emissions From Row-Planted Scenes Using a Radiosity and Energy Budget Method. *IEEE Transactions on Geoscience and Remote Sensing*. [DOI: 10.1109/TGRS.2017.2719098](https://doi.org/10.1109/TGRS.2017.2719098)
2. Bian, Z., et al. (2018). Modeling the Distributions of Brightness Temperatures of a Cropland Scene Using the Radiosity and Energy Budget Methods. *Remote Sensing*, 10(5), 736. [DOI: 10.3390/rs10050736](https://doi.org/10.3390/rs10050736)
3. Bian, Z., et al. (2020). Modeling the Directional Anisotropy of Fine-Scale TIR Emissions Over Tree and Crop Canopies Based on UAV Measurements. *Remote Sensing of Environment*, 252, 112150. [DOI: 10.1016/j.rse.2020.112150](https://doi.org/10.1016/j.rse.2020.112150)
4. 卞尊健等（2021）. 光学遥感三维计算机模拟模型的研究进展与应用. *遥感学报*. [DOI: 10.11834/jrs.20219274](https://doi.org/10.11834/jrs.20219274)
5. Bian, Z., et al. (2022). A GPU-Based Solution for Ray Tracing 3-D Radiative Transfer Model of Complex Land Surface Scenes. *IEEE Geoscience and Remote Sensing Letters*. [DOI: 10.1109/LGRS.2022.3206312](https://doi.org/10.1109/LGRS.2022.3206312)
6. Fan, M., et al. (2024). Modeling the Topographic Effect on Directional Anisotropies of Land Surface Temperature. *Journal of Remote Sensing*. [DOI: 10.34133/remotesensing.0226](https://doi.org/10.34133/remotesensing.0226)
7. Fan, M., et al. (2025). STREAM: A System for Tracing Radiative Transfer and Energy Balance in Three-Dimensional Land Surface Scenes. *International Journal of Applied Earth Observation and Geoinformation*, 104763. [DOI: 10.1016/j.jag.2025.104763](https://doi.org/10.1016/j.jag.2025.104763)
8. Bian, Z., et al. (2025). Evaluation of Three Modeling Frameworks of Thermal Infrared Radiative Transfer for Directional Anisotropies of Temperatures. *IEEE Transactions on Geoscience and Remote Sensing*, 63, 5001315. [DOI: 10.1109/TGRS.2025.3530503](https://doi.org/10.1109/TGRS.2025.3530503)

完整理论说明和分章节参考文献见[模型理论手册](docs/theory-manual.md)。

## 许可证 / License

本项目采用 [PolyForm Noncommercial License 1.0.0](LICENSE)。允许依照许可证进行非商业使用、修改和分发；任何商业使用均须事先取得许可方的单独书面授权。

This project is licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE). Noncommercial use, modification, and distribution are permitted under its terms. Commercial use requires a separate prior written license from the licensor.
