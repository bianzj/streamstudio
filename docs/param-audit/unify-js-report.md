# 服务端与界面参数统一报告（unify-js，2026-12-08）

依据：`canonical.md`（含主代理补充：σ 缺省按观测类型 LST 1 K / 亮温 0.5 K）。范围：`server/`、`server.mjs`、`src/renderer/src/`。
未改 `models/`、`python/`、`classes.json`。`server/stream/config.mjs` 里主代理今天的改动（soilResistanceOverride、只在工程给出时转写 energy 键等）全部保留，本次只改了 `buildInversion`、`sanitizeScene` 和 soilBrightness 三处。
三维缺键回退值已和 unify-3d 逐项核对（它改 `fileio_json.cpp` / `facetrtcore.cpp`），双方用同一组数。

## 0. 新增的单一定义

| 文件 | 内容 |
|---|---|
| `src/renderer/src/param-defaults.js`（新建） | `LSCT_DEFAULTS`（sd 5、correlation 0.25、window 3、σ lst 1 / brightness 0.5、σ 下限 0.01、LST 代表波长 10.5）、`SKY_TEMPERATURE`（100–400，缺省 250）、`DEFAULT_HOTSPOT` 0.2、`FACET_INVERSION_PRIOR`（缺省 2，范围 1.05–10）、`SCENE_FALLBACKS`（三维新建工程和缺字段回退值，见第 3 节） |
| `electron-builder.yml:26-27`、`:99-100` | 打包清单加入 `param-defaults.js`（`files` 与 `extraResources` 各一行）。服务端 `config.mjs` 和 `facet-inversion.mjs` 运行时会 import 它，不加的话安装包里的服务端会启动失败。**这个文件不在指定范围内，只加了这两行。** |

界面（workspace.js、main.js、project-schema.js、project-unified.js、facet-inversion-panel.js）和服务端（config.mjs、facet-inversion.mjs）都从这个文件取值，不再各写一份。

## 1. 组分温度 / LST 反演缺省（以界面为准）

| 变量 | 旧值 → 新值 | 文件:行号 | 影响 |
|---|---|---|---|
| 背景场相关系数 prior.correlation 缺省 | 服务端 0 → 0.25 | `server/stream/config.mjs:430` | 只影响接口调用方**省略**该字段的情况；界面总是显式写 0.25，界面建的工程结果不变 |
| 同地类窗口 window 缺省 | 服务端 1 → 3 | `config.mjs:433` | 同上 |
| 背景场 sd 缺省 | 5 → 5（不变，改为引用常量） | `config.mjs:429` | 无 |
| 观测 σ 缺省 | 服务端一律 0.5 → 按类型：lst 1 K、brightness 0.5 K | `config.mjs:419-420` | 省略 σ 的 lst 观测从 0.5 变为 1 |
| 观测 σ 缺省（界面） | 一律 1 → 按类型（lst 1 / 亮温 0.5） | `src/renderer/src/stream/workspace.js:329-338` | 只影响旧工程里 kind=brightness 且没写 σ 的观测（1 → 0.5）；新建观测 kind=lst、σ=1，不变 |
| LST 代表波长缺省 | 服务端无缺省（缺了就报错）→ kind=lst 缺省 10.5 µm；亮温观测仍必须给波长 | `config.mjs:418` | 只影响接口调用方 |
| 校验提示文字 | 加上“缺省 …”说明（σ 按类型、sd、相关系数、窗口） | `config.mjs:396-398`（函数说明）、`:420`、`:429-433`；`workspace.js:1604` | 只改文字 |
| 界面缺省改为引用常量 | 5 / 0.25 / 3 / 10.5 / 1（数值不变） | `workspace.js:315-317`、`:335-337` | 无 |
| σ 下限 | JS 两处都是 0.01 K（不变，改为引用 `LSCT_DEFAULTS.sigmaMinK`） | `config.mjs:419`、`workspace.js:1604` | 引擎 `config.cpp:519` 只要求 σ > 0（提示文字写的是“0–10 K”），由主代理统一为 0.01 K |

## 2. 天空温度、热点、先验倍数、健壮性

| 变量 | 旧值 → 新值 | 文件:行号 | 影响 |
|---|---|---|---|
| 天空等效温度：界面输入截断 | 0–1000 K（输入 0 或非数字时取 250）→ 100–400 K（非数字或 ≤0 时取 250） | `src/renderer/src/main.js:3361-3365`；输入框加 min/max 和 title 提示：`main.js:2817` | 界面输入超出 100–400 时就地截断到边界 |
| 天空等效温度：读工程时规整 | 不检查 → 截断到 100–400，缺失或 ≤0 时取 250 | `src/renderer/src/project-schema.js:1358-1362`（normalizeProject） | 已有工程 skyTemperature 超出 100–400 时，打开后按截断值显示和写出；tests/ 下的工程都是 250 或 295，不受影响 |
| 天空温度缺省 250 | 数值不变，改为引用常量 | `project-schema.js:981`、`:2025`；`src/renderer/src/project-unified.js:357-360` | 无 |
| 直射/漫射缺省 0.8/0.2 | 数值不变，改为引用常量 | `project-schema.js:981`、`:2026`；`project-unified.js:358-359` | 无 |
| 地表短波缺省的界面说明 | FacetRT 显示“700·cosθs + 50 W/m²”→ 各模式统一显示 Haurwitz 1098·cosθs·exp(−0.057/cosθs) | `main.js:2817`（辐照条件说明） | 只改文字。引擎 FacetRT 的公式由 unify-3d 按 canonical 改，**两边都改完说明才与引擎一致** |
| TiRT 热点参数占位提示 | “默认 0.1”→“默认 0.2”（引用 `DEFAULT_HOTSPOT`） | `workspace.js:1134` | 只改文字。引擎 `shared/imaging/physics/constants.h:29` 的 `kDefaultHotspot` 现在是 0.2，原提示已经过时 |
| 三维反演 priorFactor 下限 | 面板 1.1，服务端 1.05 → 两边都是 1.05；上限都是 10（服务端原来没有上限），缺省 2 | 面板 `src/renderer/src/facet-inversion-panel.js:34`（min/max/step=0.05、提示）、`:63`；服务端 `server/facet-inversion.mjs:22`、`:304`、`:317-322` | 服务端原来超出范围时静默钳位，现在钳位后会在 `warnings` 里说明；超过 10 的请求按 10 计算 |
| soilBrightness 越界 | 直接报错，整次提交失败 → 在 sanitizeScene 里忽略该项并登记 warning，沿用地类表 0.25（与 energy 项的处理方式相同）；buildEngineConfig 里仍无效的值不再写给引擎，也不再抛错 | `config.mjs:690-698`（sanitizeScene）、`:864-873` | 越界的工程现在能运行，并收到 warning |

## 3. 三维新建工程 / 缺字段回退值（与 classes.json、fileio_json.cpp 一致）

| 变量 | 旧值 → 新值 | 文件:行号 | 影响 |
|---|---|---|---|
| BSM brightness：缺字段回退 | 0.5 → 0.25 | `project-schema.js:1236`（normalize）、`:1830`（写 XML）；`main.js:457`（读 XML） | 已有工程中 BSM 光谱**缺** BSMBrightness 字段时改按 0.25（与引擎回退相同）；写了该字段的工程不受影响 |
| BSM brightness：“典型土壤”预设（新工程背景的缺省土壤光谱） | 0.5 → 0.25 | `project-schema.js:778-780` | 只影响新建工程（以及缺 `soil` 预设、由 normalize 补入的工程） |
| BSM brightness：新建光谱表单初值 | 0.5 → 0.25 | `main.js:4678` | 界面新建 BSM 光谱 |
| “典型土壤”干端 TIR 反射率 | 0.05 → 0.045（干端发射率 0.955，与 canonical 的土壤干端发射率一致） | `project-schema.js:780` | 新建工程背景土壤的热红外发射率从 0.95 变为 0.955 |
| 光谱 refTir 缺键回退 | 一律 0.05 → 按模型：BSM（土壤）0.045（= 1 − 干端发射率 0.955），其余（叶片、custom、file、Liberty）0.025；tauTir 回退 0，不变。新函数 `tirReflectanceFallback(model)`，与 unify-3d 在 fileio_json.cpp / facetrtcore.cpp / fileio.cpp 的实现相同 | `param-defaults.js`（`tirReflectanceFallback`）；`project-schema.js:532-533`（开孔等效）、`:1823`（写 XML）；`main.js:446`（读 XML）、`:4717`、`:5642`（表单初值） | 只影响缺 refTir 的光谱条目；预设里写明的值不变 |
| “典型壤土” soilset（新工程背景的缺省土壤材质） | rss 2000 → 200；λ 1.0 → 1.55；cs 1300 → 1180；rhos 1600 → 1100（C 从 2.08e6 变为 1.298e6，热惯量从约 1440 变为 1418.4）；Satwater 0.45、SMC 25 不变 | `project-schema.js:879-883`；原来说明 1.0 / 2.08e6 依据的英文注释（“SCOPE 值仍是引擎回退”）**已删除**，换成统一说明 | 新建工程的背景土壤：表面阻抗降为原来的 1/10、导热率升高、热容降低，地表温度日较差和蒸发都会变；已有工程文件里的 soilset 不变 |
| soilSet 缺键回退（写 XML / 读 XML） | rss 2000 → 200；rhos 1800 → 1100；cs 1180、λ 1.55、SMC 25、Satwater 0.45 不变 | `project-schema.js:1918-1921`；`main.js:289-292` | 只影响缺字段的材质 |
| Vegetation leafBio 缺键回退 | Vcmax 80 → 60；m 9 → 8；Tcor 0 → 1；Rdparam 0.015 不变 | `project-schema.js:1871`；`main.js:266-273` | 只影响缺字段的植被材质 |
| C3 / C4 预设的 Tcor | 0 → 1 | `project-schema.js:861-869` | 新建工程的 C3/C4 植被开启温度修正（与 classes.json 所有 C3/C4 地类一致）。Vcmax/m（C3 80/9、C4 60/4）是两种光合途径各自的值，**保留**（见第 4 节） |
| 气象 z / SatWater / Ca / Tsold 缺省 | 15 / 0.45 / 380 / 300，数值不变，改为引用常量 | `project-schema.js:1085-1086`、`:2087` | 无 |
| Tsold 读工程截断 | 150–400 K → 175–380 K | `project-schema.js:1541-1553`（同步改了 DEFERRED 注释里的“150 K”） | 已有工程 Tsold 超出 175–380 时截断到边界 |
| 水体 mixingDepth 缺键回退 | 0.5 → 2 m | `project-schema.js:1872`（写 XML）；`main.js:278`（读 XML）、`:5718-5719`（编辑已有水体时显示）；预设注释 `:925-926` | 只影响缺该字段的水体；新工程原本就是 2 |
| FacetEB 墙体缺键回退 | 厚度 0.2 → 0.5 m；室内 22 → 24 ℃；校验用回退 λ/ρ/cp 1.4/2300/880 → 1.5/1000/1000 | `project-schema.js:1877-1879`（写 XML）、`:1659-1661`（校验）；`main.js:295-296`（读 XML） | 只影响 wallMode=wall 且缺字段的材质；建筑/载具预设都写明了厚度和室内温度（22 ℃，按 GB 50176 构造），**保留** |
| 热状态回退 305/295 K | 已一致，未改 | `project-schema.js:1849`、`main.js:460` | — |
| 提示文字“留空取 0.25”（土壤水分） | 与 classes.json `soil.defaultMoisture` 0.25 一致，未改 | `workspace.js:157` | — |
| soilBrightness 服务端提示“默认 0.25” | 与 classes.json `soil.optics.brightness` 0.25 一致 | `config.mjs:695`、`:849-850` | — |

## 4. 未改项和理由

- **server.mjs 经验天空下限 120 K**（`server.mjs:1862-1864`）：与引擎 `atmosphere_lut.h:435` 相同，是经验天空模型的保护下限，不是输入范围，按要求未改。注意这里直接作用在输入 `light.skyTemperature` 上：现在输入有效范围是 100–400，100–120 K 的值在这条“三维结果 TIFF 天空背景”路径里会被抬到 120 K（引擎同一模型行为相同）。
- **Planck 常数**（`server.mjs:1496-1505`）：c1 = 1.19104297239718841e8，c2 = 14387.768775039338，已是 CODATA 2018，核对无误，未改。
- **C3 / C4 预设的 Vcmax / m**（80/9 与 60/4）：这两条是不同光合途径的具体材料，不是缺字段回退值，保留；缺字段回退已改成 60/8。
- **干燥 / 湿润土壤预设**（soil_dry、soil_wet、soil_dry_spectral、soil_wet_spectral）：明确是另外的材料，保留。
- **各叶片光谱预设的 refTir**（0.025–0.05）、建筑/载具墙体预设的厚度和室内 22 ℃：都是写明数值的具体材料，保留。
- **三维面元反演观测 σ 缺省**（温度 0.5 K、通量 20 W m⁻²，`facet-inversion.mjs:69`）：这是面元类别均值观测（叶片/地面温度、通量），不是热红外像元观测 σ，不属于 canonical 那一项，未改。
- **观测类型 kind 缺省**：服务端省略 kind 时按 brightness（与引擎 `config.cpp:509` 相同），界面新建观测为 lst。canonical 没有规定 kind 缺省，未改。
- **LST 代表波长**：服务端 kind=lst 缺波长时补 10.5 µm，但引擎 `config.cpp:514` 对 lst 仍要求显式波长（NaN 会报错）。因为服务端总是写出波长，实际运行没有影响；如果要完全同源，可由引擎在 lst 时取 `kDefaultLstWavelengthUm`（不在本代理范围内）。
- **σ 下限**：JS 保持 0.01 K；引擎目前是 > 0（`config.cpp:519`，提示文字写“0–10 K”），由主代理改为同一下限 0.01 K。
- **tools/generate-forest-example.mjs、generate-crop-example.mjs**：从 `createDefaultProject` 取预设，下次重新生成示例时会用新的 soilset / soil 值；tests/ 下已有的示例工程文件没改。
- **审计报告里的其他写死项**（传感器预设、流体、质量档位、地形环境、强迫预设、超时等）：不在 canonical 里，未改。

## 5. 检查

- `node --check` 全部通过（exit 0）：`server/stream/config.mjs`、`server/facet-inversion.mjs`、`src/renderer/src/param-defaults.js`、`stream/workspace.js`、`main.js`、`project-schema.js`、`project-unified.js`、`facet-inversion-panel.js`。
- 仓库里没有与这些改动对应、且不需要启动 GUI 的现成测试脚本（package.json 只有 dev/build），所以另写了冒烟脚本 `C:\work\streamsim\scratch\param-audit\smoke-unify-js.mjs`（只 import 模块，不启动服务器、不构建前端），全部 OK：
  - 新工程：soil 的 BSM 为 0.25、refTir 为 0.045；soilset 为 200 / 1180 / 1100 / 1.55；C3 Tcor 1；meteo 15/380/0.45；light 0.8/250
  - normalizeProject：sky 1000 → 400，非数字 → 250；Tsold 150 → 175；BSM 缺 brightness → 0.25
  - projectToXml 缺字段回退：soilSet 200/1180/1100/1.55；leafBio Vcmax 60、m 8、Tcor 1；ref_TIR 为 BSM 0.045、custom 0.025；BSMBrightness 0.25
  - 服务端 sceneWarnings：soilBrightness 5 → warning（不再报错）
  - 服务端 buildEngineConfig：prior {sd 5, correlation 0.25}、window 3；lst 观测 σ 1、波长 10.5；brightness 观测 σ 0.5
- 没有构建前端，也没有启动服务器。界面改动要重新构建前端才会在 GUI 里生效（`npm run build:gui`，等同 `npm run build` = `vite build`）。服务端改动要重启服务才生效。
