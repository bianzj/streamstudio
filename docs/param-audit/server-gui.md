## 总体结论

在本次范围内（server/、server.mjs、dev.mjs、src/renderer/src/），STREAM 服务端大部分引擎默认值与 C++ 一致，但仍写死在 JS 里。[config.mjs](<C:/work/streamstudio/server/stream/config.mjs>) 每次运行都把 diffuseFraction、spectralBinNm、soilResistance 等值显式发给引擎，所以以后改引擎默认值对界面发起的运行不起作用。

有两处真的不一致：
- **LSCT 反演界面默认值与引擎不同。** 界面实际提交的是 prior.correlation 0.25、window 3、σ 1 K，引擎、服务端和文档写的是 0、1、0.5 K。
- **天空温度取值范围有五套。** 界面允许 0–1000 K，各引擎路径分别截到 100–400、150–350 或下限 120 K。

classTable 外置机制最严重的问题是：classes.json 的 `soil.conductivity / thermalInertia / surfaceResistance / resistance` 和 `atmosphere.referenceHeight`，在 PixelEB 里会被运行配置的值覆盖。用 classTable 改这几项会悄悄不生效，而 JS 每次都写 `soilResistance.value = 200`，又加固了这种绕过。

三维部分把整个材质库、质量档位、流体参数、地形环境参数都写在 [project-schema.js](<C:/work/streamstudio/src/renderer/src/project-schema.js>) 里；[server.mjs](<C:/work/streamstudio/server.mjs>) 还完整复制了一份引擎的大气查找表和经验天空模型。这些最适合改成资源文件。

可以照着做的现成范例是 `ENERGY_CONVERGENCE`：由 protocol/engine.json 生成 [engine-protocol.generated.js](<C:/work/streamstudio/src/renderer/src/engine-protocol.generated.js>) 和 C++ 头文件，两边同源，没有重复。

## 写死参数清单

| 优先级 | 类别 | 文件:行号 | 参数/常数 | 当前值 | 含义 | 建议外置到哪里 |
|---|---|---|---|---|---|---|
| 高 | A | [workspace.js:314](<C:/work/streamstudio/src/renderer/src/stream/workspace.js#L314>) | LSCT `prior.correlation` 界面默认 | 0.25 | 背景场相关系数 | 改用引擎缺省 0（见不一致 #1）；统一放进 protocol/engine.json 新增的 `inversion` 节并生成 JS/C++ |
| 高 | A | [workspace.js:315](<C:/work/streamstudio/src/renderer/src/stream/workspace.js#L315>) | `inversion.window` 界面默认 | 3 | 同地类窗口 | 同上（引擎缺省 1） |
| 高 | A | [workspace.js:328-333](<C:/work/streamstudio/src/renderer/src/stream/workspace.js#L328-L333>) | 观测 `kind` / `wavelength` / `sigma` 界面默认 | lst / 10.5 μm / 1 K | 观测类型、等效波长、观测误差 | 同上（引擎缺省 brightness / 无 / 0.5 K） |
| 高 | A | [config.mjs:970](<C:/work/streamstudio/server/stream/config.mjs#L970>)，[:96](<C:/work/streamstudio/server/stream/config.mjs#L96>) | `soilResistance.value` 总是写出；method 缺省 sellers | 200 s m⁻¹ / sellers | 土壤表面阻抗 | 只在用户给出时写；缺省应取 classes.json `soil.surfaceResistance / soil.resistance`（见绕过清单 B1） |
| 高 | A | [config.mjs:943](<C:/work/streamstudio/server/stream/config.mjs#L943>) | `diffuseFraction` 总是写出 | 0.2 | 直散比 | 未给出时不写，由引擎缺省；缺省值放 protocol/engine.json 的 `energyDefaults` |
| 中 | B | [config.mjs:949](<C:/work/streamstudio/server/stream/config.mjs#L949>) | `spectralBinNm` 总是写出 | 50 | 光谱分组宽度 | 同上 |
| 中 | A | [config.mjs:941-942](<C:/work/streamstudio/server/stream/config.mjs#L941-L942>)，[:912-914](<C:/work/streamstudio/server/stream/config.mjs#L912-L914>) | soilHeatMethod / temperatureMethod / soilEmissivityModel / surfaceTemperatureNormalisation | surface / robust / hapke / retrieval | 方法选择 | 同上（未给出时不写） |
| 高 | A+D | [server.mjs:1870-1902](<C:/work/streamstudio/server.mjs#L1870-L1902>) | 经验天空模型：0.10、0.025、(550/λ)^1.8、0.55、0.008、限幅 0.002–0.85、天顶发射率 0.72、cosθ 下限 0.12/0.05 | 同 C++ | 三维结果 TIFF 的天空背景值 | 是 [atmosphere_lut.h:382-439](<C:/work/streamstudio/models/engine/shared/physics/atmosphere_lut.h#L382-L439>) 的逐字复制。应只保留一份：由引擎输出天空值，或改为资源文件 `resources/shared/atmosphere/sky_empirical.json`，两边都读它 |
| 中 | D | [server.mjs:1391-1493](<C:/work/streamstudio/server.mjs#L1391-L1493>) | 大气查找表读取与四线性插值；v1 表缺省 midlatitude-summer / rural / 水汽 2；有效波长 350–14000 nm | 同 C++ | 大气校正 | 同上（属于重复实现，不是外置问题） |
| 中 | A | [server.mjs:1852-1855](<C:/work/streamstudio/server.mjs#L1852-L1855>)，[:1864](<C:/work/streamstudio/server.mjs#L1864>) | 水汽 2 [0.5,5]、能见度 23 [10,50] km、天空温度 ≥120 / 缺省 250 K | — | 大气与天空参数缺省 | 与 [fileio_json.cpp:235-238](<C:/work/streamstudio/models/engine/shared/io/fileio_json.cpp#L235-L238>) 共用一份 protocol 定义 |
| 高 | A | [main.js:3359](<C:/work/streamstudio/src/renderer/src/main.js#L3359>) | skyTemperature 界面截断 | 0–1000 K，缺省 250 | 天空等效温度 | 统一到一个范围（见不一致 #2），范围写进 protocol/engine.json |
| 中 | D/A | [project-schema.js:772-924](<C:/work/streamstudio/src/renderer/src/project-schema.js#L772-L924>) | `createMaterialPresets`：光谱（PROSPECT/BSM 参数）、冠层（LIDF、hspot、火/雾消光 1.2/0.08、散射率、不对称因子）、温度预设、物化参数（墙体分层 λ/ρ/cp、光伏 η25/γ、C3/C4 Vcmax/m/Rd/Tparam、土壤 rss/λ/cs/ρ、车辆座舱、水体 mixingDepth 2 等） | 数百项 | 新建三维工程的材质库 | 新资源文件 `resources/histream/material-presets.json`（与 classes.json 同样的“内置 + 用户覆盖”机制） |
| 中 | A | [project-schema.js:86-90](<C:/work/streamstudio/src/renderer/src/project-schema.js#L86-L90>) | `TERRAIN_ENVIRONMENT_DEFAULTS`：referenceHeight 2、温度递减率 0.0065、vaporScaleHeight 2000、soilDry 0.08、soilValley 0.35、soilScaleHeight 30 | 与 C++ 一致 | 地形环境外推 | 与 [terrain_environment.h:30-35](<C:/work/streamstudio/models/engine/shared/physics/terrain_environment.h#L30-L35>) 共用 protocol 或资源文件 |
| 中 | A | [project-schema.js:39-49](<C:/work/streamstudio/src/renderer/src/project-schema.js#L39-L49>) | `LIBERTY_FIELDS`：缺省值与范围（如 airSpace 0.045 ≤0.5、needleThickness 1–10） | 与 C++ 一致 | LIBERTY 针叶模型 | 与 [liberty.h:8-16](<C:/work/streamstudio/models/engine/shared/optics/liberty.h#L8-L16>) 共用一份（如 `resources/shared/liberty-defaults.json`） |
| 中 | A | [project-schema.js:1055-1070](<C:/work/streamstudio/src/renderer/src/project-schema.js#L1055-L1070>) | 流体：buoyancy 0.033、drag 0.3、diffusivity 0.1、smokeEmission 0.02、maxVelocity 30、timeStep 5、pressureIterations 20 | — | 风场/烟羽 | 资源文件 `resources/histream/fluid-defaults.json`（数值控制部分放 solver/numerics 节） |
| 低 | A | [project-schema.js:1078-1084](<C:/work/streamstudio/src/renderer/src/project-schema.js#L1078-L1084>)，[project-unified.js:346](<C:/work/streamstudio/src/renderer/src/project-unified.js#L346>)，[:562-565](<C:/work/streamstudio/src/renderer/src/project-unified.js#L562-L565>) | 气象缺省：z 15、Tsold 300、SatWater 0.45、Ca 380、纬度 40 / 经度 116、时区 8、年份 2019 | — | 三维工程气象 | 新工程模板文件 `resources/histream/project-template.json` |
| 低 | A | [project-schema.js:976](<C:/work/streamstudio/src/renderer/src/project-schema.js#L976>)，[project-unified.js:354-359](<C:/work/streamstudio/src/renderer/src/project-unified.js#L354-L359>) | 光照缺省 30° / 135° / 0.8 / 0.2 / 250 K（JS 内部两份） | — | 太阳几何、直散比 | 同上 |
| 中 | B | [project-schema.js:124-131](<C:/work/streamstudio/src/renderer/src/project-schema.js#L124-L131>)，[:1043](<C:/work/streamstudio/src/renderer/src/project-schema.js#L1043>) | 质量档位（samples / depth / orders / steps / coupling）；temperatureTolerance 0.05、relaxation 0.8 | — | 求解精度 | `resources/histream/quality-presets.json`（solver/numerics） |
| 低 | B | [main.js:3188-3259](<C:/work/streamstudio/src/renderer/src/main.js#L3188-L3259>) | 各 control / fluid 输入的截断范围 | — | 界面校验 | 跟着上面的资源文件一起定义 |
| 中 | A | [facet-inversion.mjs:93](<C:/work/streamstudio/server/facet-inversion.mjs#L93>) | 观测 σ 缺省：温度 0.5 K、通量 20 W m⁻² | — | 观测噪声先验 | `resources/inversion/facet-inversion.json` 的 `observationSigma` |
| 中 | A | [facet-inversion.mjs:65](<C:/work/streamstudio/server/facet-inversion.mjs#L65>)，[:316](<C:/work/streamstudio/server/facet-inversion.mjs#L316>) | 缩放边界 ln10（×10）；priorFactor 缺省 2，下限 1.05 | — | 参数先验 | 同上 `prior` |
| 低 | B | [facet-inversion.mjs:266-278](<C:/work/streamstudio/server/facet-inversion.mjs#L266-L278>)，[:367](<C:/work/streamstudio/server/facet-inversion.mjs#L367>)，[:429-488](<C:/work/streamstudio/server/facet-inversion.mjs#L429-L488>) | coupling 30、sensitivity 24、差分步长 0.05、LM λ₀ 1e-2、×4、上限 1e6、ρ 阈 0.25/0.75、收敛 1e-3 | — | LM 数值控制 | 同上 `numerics` |
| 低 | A | [facet-inversion.mjs:550-553](<C:/work/streamstudio/server/facet-inversion.mjs#L550-L553>)，[:564](<C:/work/streamstudio/server/facet-inversion.mjs#L564>)，[:590](<C:/work/streamstudio/server/facet-inversion.mjs#L590>) | OSSE 观测 σ 表、真值缩放 1.3 / 0.75、通过判据 χ²/m < 4 | — | 自检设计 | 同上 `osse` |
| 低 | A | [python-bridge.mjs:149-153](<C:/work/streamstudio/server/python-bridge.mjs#L149-L153>) | 分裂窗回退：水汽 2 cm、VZA 0°、过境时刻 2000-01-01T12:00Z | — | 缺输入时的回退值（已标注 degraded） | 放进请求 parameters 的文档化缺省，或 `resources/inversion/split-window-defaults.json` |
| 中 | D | [workspace.js:45-56](<C:/work/streamstudio/src/renderer/src/stream/workspace.js#L45-L56>) | 传感器波段预设（S2 / L8-9 / MODIS / SLSTR 的中心波长与 FWHM） | — | 波段定义 | `resources/stream/sensors.json`，由服务端读取后下发 |
| 低 | D | [project-schema.js:72](<C:/work/streamstudio/src/renderer/src/project-schema.js#L72>)，[workspace.js:1466](<C:/work/streamstudio/src/renderer/src/stream/workspace.js#L1466>) | 三维默认波段 475…10500 nm；新增波段默认 665/30 nm、10.5/1 μm | — | 波段 | 同上 |
| 中 | D | [workspace.js:67-71](<C:/work/streamstudio/src/renderer/src/stream/workspace.js#L67-L71>) | IGBP 地类名称表 | 0–17、18 / 255 | 地类显示名 | 从 classes.json（合并 classTable 后）的 `name` 读取，由服务端 API 下发 |
| 中 | A | [workspace.js:279](<C:/work/streamstudio/src/renderer/src/stream/workspace.js#L279>)，[:269](<C:/work/streamstudio/src/renderer/src/stream/workspace.js#L269>) | RT 组分温度缺省 315/303/305/300 K；过境 03:00Z；显示时区 +8 | — | 新建场景默认 | `resources/stream/scene-template.json` |
| 中 | A/B | [workspace.js:410](<C:/work/streamstudio/src/renderer/src/stream/workspace.js#L410>)，[:445-459](<C:/work/streamstudio/src/renderer/src/stream/workspace.js#L445-L459>) | 起转缺省 7 个节点；“过境前 5 min”规则；ERA5-Land 多读 1 h | 与引擎一致 | EB 起转计划 | protocol/engine.json 的 `spinup` 节，生成到 JS 与 C++（引擎侧见 [pixelebio.cpp:135](<C:/work/streamstudio/models/engine/pixeleb/pixelebio.cpp#L135>)） |
| 中 | D | [forcing.mjs:28](<C:/work/streamstudio/server/stream/forcing.mjs#L28>)，[forcing-panel.js:24](<C:/work/streamstudio/src/renderer/src/stream/forcing-panel.js#L24>)，[workspace.js:725](<C:/work/streamstudio/src/renderer/src/stream/workspace.js#L725>) | 气象强迫预设名单 | 5 个 | 预设清单 | 改用 `stream-engine forcing-preset` 的输出（[index.mjs:591](<C:/work/streamstudio/server/stream/index.mjs#L591>) 已调用它） |
| 低 | A | [forcing-panel.js:270](<C:/work/streamstudio/src/renderer/src/stream/forcing-panel.js#L270>)，[:275](<C:/work/streamstudio/src/renderer/src/stream/forcing-panel.js#L275>)，[:571-576](<C:/work/streamstudio/src/renderer/src/stream/forcing-panel.js#L571-L576>) | 土层厚度 0.1 m；IDW 指数 2、最多 4 站；风 10 m、粗糙度 0.03 m、气温 2 m、递减率 0.0065 K/m、6.5 K/km | 与 forcing_metadata.h 一致 | 强迫高度订正与插值 | 由引擎 preset JSON 提供缺省，界面只读不写 |
| 低 | A | [workspace.js:156](<C:/work/streamstudio/src/renderer/src/stream/workspace.js#L156>)，[config.mjs:846](<C:/work/streamstudio/server/stream/config.mjs#L846>) | 提示文字“留空取 0.25”（土壤水分、土壤亮度） | 0.25 | 引用 classes.json 的值 | 提示从合并后的地类表取值（见绕过清单 B4） |
| 低 | A | [workspace.js:1130](<C:/work/streamstudio/src/renderer/src/stream/workspace.js#L1130>) | TiRT 热点占位文字“默认 0.1” | 0.1 | 分裂窗 TiRT 热点参数 | 写进文档，并从 protocol 统一取值 |
| 低 | B | [workspace.js:1632-1642](<C:/work/streamstudio/src/renderer/src/stream/workspace.js#L1632-L1642>)，[config.mjs:363-373](<C:/work/streamstudio/server/stream/config.mjs#L363-L373>)，[:749-750](<C:/work/streamstudio/server/stream/config.mjs#L749-L750>) | 光学 400–2400 nm、热红外 3–20 μm、≤64 个波段、fwhm ≤ 2(center−0.1) | 与引擎一致 | 波段校验 | protocol/engine.json 的 `bands` 节（三处同源） |
| 低 | B | [workspace.js:1599-1603](<C:/work/streamstudio/src/renderer/src/stream/workspace.js#L1599-L1603>)，[config.mjs:394-419](<C:/work/streamstudio/server/stream/config.mjs#L394-L419>) | 反演取值范围（σ 0.01–10、sd 0.1–100、相关系数 0–0.95、窗口 1–9 奇数、迭代 1–100） | — | 校验 | protocol 的 `inversion` 节 |
| 低 | B | [index.mjs:59-64](<C:/work/streamstudio/server/stream/index.mjs#L59-L64>)，[server.mjs:132](<C:/work/streamstudio/server.mjs#L132>) | 强迫检查 60 s / 15 s；STREAM 任务 2 h（可用环境变量改）；三维运行 15 min（可用环境变量改） | — | 超时 | 已部分外置；60 s / 15 s 可加环境变量 |
| 低 | B | [server.mjs:284](<C:/work/streamstudio/server.mjs#L284>)，[:2745](<C:/work/streamstudio/server.mjs#L2745>)，[:2917](<C:/work/streamstudio/server.mjs#L2917>)，[:4714](<C:/work/streamstudio/server.mjs#L4714>)，[index.mjs:727](<C:/work/streamstudio/server/stream/index.mjs#L727>)，[python-bridge.mjs:21-23](<C:/work/streamstudio/server/python-bridge.mjs#L21-L23>) | 60 s、120 s、30 min、120 s、90 s、90 s / 180 s / 5 min | — | 子进程超时与缓存 | 集中到一个 `timeouts` 配置（环境变量或 server 配置） |
| 中 | 路径 | [python-bridge.mjs:20](<C:/work/streamstudio/server/python-bridge.mjs#L20>) | `DEV_MINICONDA` | `C:\work\miniconda\python.exe` | 开发机的解释器，发行版也会尝试它 | 只留环境变量 `STREAM_PYTHON`，或仅在开发模式启用 |
| 低 | 端口 | [server.mjs:6079](<C:/work/streamstudio/server.mjs#L6079>)，[:6138](<C:/work/streamstudio/server.mjs#L6138>)；[dev.mjs:12](<C:/work/streamstudio/dev.mjs#L12>)（注释） | Vite 端口 5173（与 vite.config.js 重复）；4173 已可用 `STREAM_STUDIO_PORT` 改 | — | 开发端口 | 从 vite.config.js 或环境变量读取 |

## 不一致与重复清单

**数值或范围不一致**
1. **LSCT 反演缺省值。** 界面 [workspace.js:314-333](<C:/work/streamstudio/src/renderer/src/stream/workspace.js#L314-L333>) 是 correlation 0.25、window 3、σ 1 K、kind lst；服务端 [config.mjs:406-418](<C:/work/streamstudio/server/stream/config.mjs#L406-L418>)、引擎 [config.cpp:500-523](<C:/work/streamstudio/models/engine/shared/imaging/config.cpp#L500-L523>) 和 runtime-principles.md:2356 都是 0、1、0.5 K、brightness。界面会把自己的值写进工程，所以界面建的工程实际用的是 0.25 / 3 / 1。
2. **skyTemperature 范围有五套：**
   - 界面 0–1000 K：[main.js:3359](<C:/work/streamstudio/src/renderer/src/main.js#L3359>)
   - FacetRT 100–400 K：[facetrtcore.cpp:4679](<C:/work/streamstudio/models/engine/shared/physics/facetrtcore.cpp#L4679>)
   - 另一路径 150–350 K：[facetrtcore.cpp:6071](<C:/work/streamstudio/models/engine/shared/physics/facetrtcore.cpp#L6071>)
   - 经验天空下限 120 K：[atmosphere_lut.h:435](<C:/work/streamstudio/models/engine/shared/physics/atmosphere_lut.h#L435>) 与 [server.mjs:1864](<C:/work/streamstudio/server.mjs#L1864>)
   - 结构体缺省 150.1 K（其余各处缺省 250 K，代码注释里已登记为 DEFERRED）：[structs_cg.h:68](<C:/work/streamstudio/models/engine/shared/histream/structs_cg.h#L68>)
3. **BSM 土壤亮度跨产品不同。** 三维部分缺省 0.5（[main.js:455](<C:/work/streamstudio/src/renderer/src/main.js#L455>)、[project-schema.js:776](<C:/work/streamstudio/src/renderer/src/project-schema.js#L776>)、引擎 fileio.cpp:613），STREAM 的 classes.json `soil.optics.brightness` 是 0.25。可能是有意的，但两边各写一份，也没有说明。
4. **典型壤土导热率跨产品不同。** 三维 `soilset` λ = 1.0（[project-schema.js:878](<C:/work/streamstudio/src/renderer/src/project-schema.js#L878>)，注释说明了理由），STREAM classes.json 和 energy 缺省是 1.55；同一行注释还说明引擎对缺字段的回退仍是旧的 SCOPE 值（1180 / 1800 / 1.55）。
5. **priorFactor 下限不同：** 面板 1.1（[facet-inversion-panel.js:33](<C:/work/streamstudio/src/renderer/src/facet-inversion-panel.js#L33>)），服务端 1.05（[facet-inversion.mjs:316](<C:/work/streamstudio/server/facet-inversion.mjs#L316>)）。
6. **观测 σ 下限不同：** JS 0.01 K（[config.mjs:406](<C:/work/streamstudio/server/stream/config.mjs#L406>)、[workspace.js:1600](<C:/work/streamstudio/src/renderer/src/stream/workspace.js#L1600>)），C++ 只要求 >0（[config.cpp:509](<C:/work/streamstudio/models/engine/shared/imaging/config.cpp#L509>)）。

**绕过 classes.json 或配置（classTable 改了也不生效）**

- **B1：PixelEB 的土壤热参数和阻抗。** 对土壤地类，[pixeleb.cpp:241-244](<C:/work/streamstudio/models/engine/pixeleb/pixeleb.cpp#L241-L244>) 总是用运行配置的 `soilConductivity`(1.55)、`soilVolumetricCapacity`(1.298e6)、`soilResistance`(200) 和缺省 sellers 方法，覆盖 classes.json 的 `soil.conductivity / thermalInertia / surfaceResistance / resistance("constant")`。JS 每次都写 `soilResistance:{method, value:200}`（[config.mjs:968-971](<C:/work/streamstudio/server/stream/config.mjs#L968-L971>)），加固了这个问题。user-manual.md:303 写的是“顶层 soil 同样合并”，与实际行为不符。
- **B2：参考高度。** classes.json `atmosphere.referenceHeight` = 15，在 [classes.cpp:364](<C:/work/streamstudio/models/engine/shared/imaging/classes.cpp#L364>) 读入（代码回退值是 10，又是一处不一致），但 PixelEB 用的是 `config.referenceHeight`（[pixeleb.cpp:259](<C:/work/streamstudio/models/engine/pixeleb/pixeleb.cpp#L259>)，缺省 15），表里的值没有用上。
- **B3：diffuseFraction 和 spectralBinNm。** 服务端总是写出，C++ 的缺省值对界面发起的运行永远不会生效（[config.mjs:943](<C:/work/streamstudio/server/stream/config.mjs#L943>)、[:949](<C:/work/streamstudio/server/stream/config.mjs#L949>)）。
- **B4：界面写死的地类表信息。** 名称表（[workspace.js:67](<C:/work/streamstudio/src/renderer/src/stream/workspace.js#L67>)）和“留空取 0.25”提示写死；用户用 classTable 新增地类或改 `soil.defaultMoisture` 后，界面显示会是错的。

**重复但目前一致（以后改一处就会不一致）**
- 引擎 energy 缺省：0.2 / 50 / 200 / 起转 7 / 0–240，分布在 [config.mjs](<C:/work/streamstudio/server/stream/config.mjs>)、[workspace.js](<C:/work/streamstudio/src/renderer/src/stream/workspace.js>)、config.cpp 三处。
- 大气查找表和经验天空模型：[server.mjs](<C:/work/streamstudio/server.mjs>) 与 atmosphere_lut.h。
- 地形环境参数、LIBERTY 参数、镜面反射缺省（[material-specular.js:27-28](<C:/work/streamstudio/src/renderer/src/material-specular.js#L27-L28>) 与 fileio_json.cpp:676-677）。
- 强迫元数据缺省和预设名单（forcing_metadata.h:112-118）。
- 波段和反演取值范围（三处）。
- Planck c1 = 1.19104297239718841e8、c2 = 14387.768775039338：[server.mjs:1499](<C:/work/streamstudio/server.mjs#L1499>)、[:1505](<C:/work/streamstudio/server.mjs#L1505>)、brightness.h:24-29、atmosphere_lut.h:298-315、facetrtcore.cpp:942，共五份。数值相同，都是 CODATA 2018。
- CO₂ 380 和饱和含水量 0.45：三维 meteo（[project-schema.js:1080](<C:/work/streamstudio/src/renderer/src/project-schema.js#L1080>)）与 classes.json 各一份。

**有配置键或默认值、但文档没写**
- `inversion.tirt.hotspot` 缺省 0.1：只出现在 config.cpp:161 和界面占位文字里。
- 三维反演：`priorFactor` / `maxRuns` 只在 [server.mjs:5916](<C:/work/streamstudio/server.mjs#L5916>) 的注释里；观测 σ 缺省 0.5 K / 20 W m⁻² 只在代码注释里。
- 分裂窗回退参数 `parameters.defaultWaterVapourCm`（缺省 2 cm）没有文档。
- `classTable` 没有写进字段权威文档 models/engine/docs/stream.md（[config.mjs:18](<C:/work/streamstudio/server/stream/config.mjs#L18>) 指向这份文档）；只在 runtime-principles.md 和 user-manual.md 里出现。
- 文中提到的 STREAM_STUDIO_* 环境变量都有文档。

**顺带一点（与健壮优先原则不符）：** `soilBrightness` 越界时直接报错中止（[config.mjs:846](<C:/work/streamstudio/server/stream/config.mjs#L846>)），而 energy 项越界会被忽略并给 warning（`sanitizeScene`）。建议改成同样的降级处理。

## 建议保持写死的项目
- **物理和大地测量常数：** Planck c1/c2、273.15、WGS84 a = 6378137 与 f、UTM k0 = 0.9996（[workspace.js:498](<C:/work/streamstudio/src/renderer/src/stream/workspace.js#L498>)）、平均地球半径 6371.0088 km（[rasters.mjs:230](<C:/work/streamstudio/server/stream/rasters.mjs#L230>)，用于像元面积）。这些是定义值，不需要外置；只建议 Planck 常数从 protocol 生成一份，不要手抄五份。
- **格式和协议常量：** TIFF 标签号（[rasters.mjs:59](<C:/work/streamstudio/server/stream/rasters.mjs#L59>)）、uint16 掩码上限 65535、kind / schemaVersion、文件名、MIME、退出码（已从 protocol 生成）。
- **物理合法范围：** 纬度 / 经度、VZA < 90、组分温度 150–400 K（与 inversion.cpp:48 的搜索域一致）、年份 1900–2200（引擎限制）。这些是有效性检查，不是可调参数。
- **安全和资源上限：** MAX_REQUEST_BYTES、元数据大小、站点数 256、≤64 个文件等。其中涉及用户数据规模的已经可以用环境变量调。
- **可复现用的 LCG 常数**（[project-schema.js:210](<C:/work/streamstudio/src/renderer/src/project-schema.js#L210>)、[facet-inversion.mjs:535](<C:/work/streamstudio/server/facet-inversion.mjs#L535>)）、界面色带、缩放倍数、日志行数：属于实现或显示，与模型结果无关。
