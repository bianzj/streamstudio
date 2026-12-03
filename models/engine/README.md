# Stream Studio 原生引擎

PixelRT、PixelEB、VoxelRT、VoxelEB、FacetRT、FacetEB 和 RayTracing 都由 `stream-engine.exe` 执行。工程文件决定本次运行的模式。

| 位置 | 内容 |
| --- | --- |
| 各模式目录 | 模式入口、专用 I/O、求解实现和专用着色器 |
| `shared/imaging/` | 共用的像元成像、光学、热红外、反演及同化 |
| `shared/io/`、`shared/geometry/` | 栅格、三维工程文件及共用几何 |
| `shared/physics/`、`shared/compute/` | 面元核心、体元射线核、共用物理量与线程管理 |
| `shared/shader/` | 共用 GLSL 和像元热红外着色器 |
| `cli/`、`cmake/` | 命令行入口、编译和部署 |
| `resources/` | 共用太阳光谱和两套各自的光学、地类及材质参数 |
| `tests/` | C++ 专项检查。工程案例位于仓库根目录的 `tests/` |

在仓库根目录运行 `npm run build:engine`。构建树位于 `build/engine/`，Release 的 `stream-engine.exe` 位于 `models/bin_x64/Release/`，同级的 `defined/`、`stream-defined/`、`shader/` 是部署资源。像元（Pixel）模式的 Vulkan 加速**默认开启**（`-DisableStreamVulkan` 才会关闭），构建清单 `build-manifest.json` 的 `capabilities.pixelVulkan` 记录结果，缺失时构建脚本会告警。

使用 `-DENGINE_BUILD_3D=OFF` 可构建只含 Pixel 模式的 `stream-engine`。三维模式的 `nvpro_core` 依赖位于相邻的 `models/nvpro_core/`。

## 单文件工程

`seproject.json` 以 `modes` 保存各模式的设置。顶层 `mode` 指定本次运行读取的区块，例如 `"mode": "faceteb"` 对应 `modes.faceteb`。

```jsonc
{
  "format": "stream-engine-project",
  "schemaVersion": 1,
  "mode": "faceteb",
  "modes": {
    "pixelrt": {
      // 填入 PixelRT 的 overpass、surface、view、thermal、temperature 等设置
      "outputDir": "output/pixelrt"
    },
    "faceteb": {
      // configuration 中填入场景、材质、传感器、气象及求解设置
      "configuration": {},
      "outputDir": "output/faceteb"
    }
  }
}
```

同一规则适用于 `pixelrt`、`pixeleb`、`voxelrt`、`voxeleb`、`facetrt`、`faceteb` 和 `raytracing`。Pixel 区块直接存放影像设置，`temperature.mode` 由区块名推得，`dataDir` 缺省为引擎旁的 `stream-defined/`。三维模式区块使用 `configuration` 存放既有工程设置，支持其中的 `outDir`。

各区块都可以设置 `outputDir`，缺省为 `output/<模式名>/`。输入和输出的相对路径都基于 `seproject.json` 的目录。FacetEB 自动生成 `output/faceteb/faceteb.json` 等产品，`faceteb.json` 是运行结果。

StreamStudio 点击运行时写入顶层 `mode` 和对应的配置区块。影像模拟将 `seproject.json` 保存在本次输出目录，三维模拟将它保存在本次输出目录的 `input/`。面元模式可以用区块中的 `resultFile` 指定输出目录内的 `.json` 文件名。

## 运行选项

工程里的 `mode` 使用小写模式名。可在文件路径后附加 `--backend` 和 `--threads`，顺序可以互换。

```powershell
stream-engine.exe seproject.json
stream-engine.exe seproject.json --backend cpu --threads 8
stream-engine.exe usd read scene.usda out
```

| 选项 | 行为 |
| --- | --- |
| `--backend cpu` | 原生 CPU。VoxelRT、VoxelEB 和 RayTracing 的 CPU 适用范围见 `stream-engine.exe --capabilities`。 |
| `--backend gpu` | 使用 Vulkan。Pixel 的 GPU 阶段为热红外合成。 |
| `--backend auto` | Pixel 选 CPU，Facet 自动选择 GPU 或 CPU，Voxel 与 RayTracing 选 Vulkan GPU。 |
| `--backend vk-cpu` | VoxelRT、VoxelEB 和 RayTracing 可显式选择 Mesa lavapipe。 |
| `--threads N` | 设定 CPU 线程预算，超过机器逻辑线程数的请求会被限幅。 |

显式命令行选项优先。省略选项时读取各模式的默认值、工程配置和环境变量。已有脚本可继续使用 `run <run-config.json>` 或 `eVoxelRT <project.json>`，以及 `--thermal-vulkan` 和 `--native-cpu`。设备查询和气象强迫命令也由同一个程序处理。

仅传入 `seproject.json` 时，VoxelRT、VoxelEB 和 RayTracing 可在相应模式的 `configuration.control.computeBackend` 中用 `native-cpu` 选择原生 CPU。`cpu` 使用 Mesa lavapipe 执行 Vulkan 着色器，`auto` 在没有可用 GPU 时回退到 Mesa lavapipe。各原生求解器的适用范围见 `--capabilities`。FacetRT 和 FacetEB 通过 `configuration.control.facetBackend` 选择设备，其 `cpu` 使用原生 CPU。

## 能量平衡的场景收敛判定

PixelEB、VoxelEB 和 FacetEB 在每个时次求解结束后按有效计算单元统计未收敛比例。低于 1% 的节点按通过记录。从 1% 起继续推进并记录警告；**严格超过 `maxUnconvergedFraction` 的节点同样不中止**（2026-12-01 起三个模式一致）：本节点结果照常提交与输出，标注为“结果可疑”，后面的节点继续。PixelEB 在过境节点通过或带警告完成后生成影像，`scene_summary.json` 记录节点收敛状态、未收敛比例及无气象强迫的像元数。

默认阈值是 50%。超过阈值时：PixelEB 在 `scene_summary.json` 的 `warnings`、`convergenceStatus=warning` 与日志“警告：”行里写明哪个时次、多少像元未收敛，退出码为 `2`；FacetEB 与 VoxelEB 在节点诊断里写 `convergenceStatus=warning` 与 `exceedsMaxUnconvergedFraction=true`，退出码同为 `2`。StreamStudio 的 EB 参数以百分比显示。直接编辑 `seproject.json` 时，FacetEB 和 VoxelEB 使用 `configuration.control.maxUnconvergedFraction`，PixelEB 使用 `temperature.energy.maxUnconvergedFraction`。取值为 0.01–1 的小数。

运行退出码 `0` 表示通过，`2` 表示完成且有未收敛比例警告（含超过阈值的“结果可疑”节点），`6` 为保留值（旧引擎的超过阈值中止，现在没有任何模式返回）。Pixel CLI 的用法错误也会返回 `2`，运行警告同时附有结构化收敛记录。旧的 `run <config>` 影像命令完成后返回 `0`，警告写入 `scene_summary.json`。

[STREAM 使用说明](docs/stream.md) · [STREAM 物理模块说明](docs/stream-porting.md) · [stream-engine 说明](docs/3d-solvers.md)
