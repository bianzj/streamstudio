# 参数统一改动清单：3D 引擎（faceteb / facetrt / voxeleb / voxelrt / raytracing / shared 非 imaging 部分）

日期：2026-12-08；执行：unify-3d。依据：`canonical.md`。只做静态修改，**未构建、未运行测试**（按约定由主代理统一构建）。
路径相对 `C:\work\streamstudio\`；引擎文件相对 `models\engine\`。改动处都加了 `2026-12-08 参数统一` 注释。
编码与换行已核对：所有改过的文件无 BOM、未出现 CRLF/LF 混用（各文件保持原来的 CRLF 或 LF）。

## 1. 改动清单

### 1.1 物理常数

| # | 变量 | 旧值 → 新值 | 文件:行号 | 可能影响 |
|---|---|---|---|---|
| 1 | σ（GLSL 发射项与反函数 `Stefen_Boltzmann` / `Inv_Stefen_Boltzmann`） | 5.6704e-8 → 5.670374419e-8 | shared/shader/histream/functions.glsl:433-445 | VoxelEB 全部长波发射与 `budget.comp` 牛顿迭代（此前发射项 5.6704、导数 SIGMASB 混用，现同值）；VoxelEB 热红外图像、voxelrad_diffuse_TIR_single.comp 环境辐射、voxelrad_image.comp 天空亮温反演。相对差 −4.6e-6，300 K 时约 −0.002 W m⁻²，温度 ~1e-4 K |
| 2 | σ（VoxelEB 能量输出诊断 `emittedFlux`） | 5.6704 → 5.670374419 | shared/histream/energy_output.h:61-69 | VoxelEB 能量收支诊断输出（与着色器同值） |
| 3 | σ（VoxelEB CPU 土壤：导数 / 发射项） | 5.67e-8 / 5.6704e-8 → `physconst::kStefanBoltzmann` | voxeleb/cpu_soil_energy.cpp:13-14、:90 | VoxelEB CPU 土壤路径温度（~1e-4 K） |
| 4 | σ（VoxelEB CPU `broadbandStefan`，Rli→环境温度） | 5.6704 → kStefanBoltzmann·1e8 | voxeleb/cpu_voxeleb.cpp:36-37（新增 include physical_constants.h :19） | 同上 |
| 5 | σ（运行摘要文字） | "sigma=5.6704e-8" → "sigma=5.670374419e-8" | voxeleb/voxeleb.cpp:1481 | 只改诊断 JSON 的说明文字 |
| 6 | ψm 中的 π/2（VoxelEB 非 MOST 不稳定分支） | PID2 = 1.557963 → M_PI_2（精确 π/2）；`PID2` 宏本身也改为 1.5707963267948966（已无使用者，保留兼容） | voxeleb/shader/aeresist.comp:110-112；shared/shader/histream/global.glsl:86-91 | VoxelEB `L≠0` 的非 MOST 不稳定层结：ψm +0.0128（z/L=−0.01 时相对 34%、−1 时约 1%），影响 r_a、H、LE、温度 |
| 7 | ln10（饱和水汽压斜率） | 2.3026 → 精确值 | voxeleb/cpu_soil_energy.cpp:98-99；shared/shader/histream/functions.glsl:200-206（`s_fun`）；faceteb/shader/energy_math.glsl:69-70；shared/physics/facetrtcore.cpp:1533、:1545 | 只进入牛顿分母/潜热斜率，结果变化极小（收敛点不变，迭代路径 1e-5 量级） |
| 8 | 新增单一定义 | `physconst::kLn10`、`physconst::kHalfPi` | shared/physics/physical_constants.h:26-28 | 无（供上面引用） |

### 1.2 光合回退值（缺字段时）

| # | 变量 | 旧值 → 新值 | 文件:行号 | 可能影响 |
|---|---|---|---|---|
| 9 | VoxelEB JSON 叶片 Vcmax / m / Tcor | 80 / 9 / 0 → 60 / 8 / 1 | shared/io/fileio_json.cpp:781-782 | VoxelEB 工程叶片材料缺这些键时：光合、气孔阻抗、LE、叶温。新建工程预设里显式写了 Vcmax 80、m 9、Tcor 0（project-schema.js，unify-js 负责），显式值不受影响 |
| 10 | FacetEB JSON→XML 叶片 Tcor | 0 → 1 | shared/physics/facetrtcore.cpp:4194 | FacetEB Collatz 法（方法 0）缺 `Tcor` 时温度修正打开；MD12 法不受影响 |
| 11 | FacetEB 直接 XML 叶片 Tcor（缺标签） | 0 → 1 | shared/physics/facetrtcore.cpp:5506 | 同上（旧 XML 工程） |
| 12 | `LeafBiochemistry::temperatureCorrection` 结构体缺省 | 0 → 1 | shared/physics/leafbiochemistry.h:40 | 只在上面两个读取路径都没有覆盖时生效 |
| — | Vcmax 60、m 8、Rdparam 0.015、Tparam [0.2,0.3,288,313,328] | 已一致，核对未改 | facetrtcore.cpp:4180-4199；leafbiochemistry.h:33-41；fileio_json.cpp:770-777 | — |

### 1.3 光学 / 土壤 / 热参数回退

| # | 变量 | 旧值 → 新值 | 文件:行号 | 可能影响 |
|---|---|---|---|---|
| 13 | 光谱 `refTir` 缺键回退（VoxelEB/RayTracing/VoxelRT JSON） | 0.05 → BSM 土壤 0.045（干端发射率 0.955）、其余 0.025 | shared/io/fileio_json.cpp:652-655、:668 | 缺 refTir 的光谱：热红外发射率 0.95 → 0.975（叶片等）/0.955（土壤）。热红外图像、VoxelEB 长波、温度 |
| 14 | 同上，FacetRT/FacetEB JSON→XML | 0.05 → 0.045 / 0.025 | shared/physics/facetrtcore.cpp:3982-3983 | 同上 |
| 15 | `SpectralXml::refl_tir` 结构体缺省（直接 XML 缺 `ref_TIR`） | 0（发射率 1）→ 0.025；XML BSM 光谱缺 `ref_TIR` 时 0.045 | shared/histream/structs.h:268；shared/io/fileio.cpp:618-620 | 旧 XML 工程缺 ref_TIR 时的热红外结果 |
| 16 | `resolveSpectrals` 非法 refl_tir 回退 | 0.05 → 0.025 | shared/histream/compo.cpp:322、:330 | 只在 refTir 非有限/越界时 |
| 17 | `soiloptics::tirReflectance` 干端回退（非有限输入） | 0.05 → 0.045 | shared/physics/soil_tir_emissivity.h:77-79 | 只在输入非有限时 |
| 18 | FacetRT/EB `SurfaceParameters::tirReflectance` 结构体缺省（物体） | 0.03 → 0.025 | shared/physics/facetrtcore.cpp:271-277 | OBJ 直接输入或材料无光谱块时的物体发射率 0.97 → 0.975 |
| 19 | FacetRT/EB 地面缺省 tirReflectance（三处：`FacetRTParameters::ground`、OBJ 场景地面材料、`surfaceForFacet` 地面 fallback） | 0.05 → 0.045 | shared/physics/facetrtcore.cpp:373-374、:816-820、:1368 | OBJ 输入/无光谱块地面发射率 0.95 → 0.955 |
| 20 | BSM brightness 回退 | 0.5 → 0.25（lat 25 / lon 45 已一致） | fileio_json.cpp:682-685；facetrtcore.cpp:3989（JSON→XML）、:4556（XML 读取）；fileio.cpp:606-613；structs.h:236-240（`BSMParam`） | 缺 BSMBrightness 的 BSM 土壤：可见–短波红外反射率约减半，影响光学图像、短波吸收、土壤温度 |
| 21 | 土壤 rss 回退（JSON） | 2000 → 200 s m⁻¹ | fileio_json.cpp:797-799；facetrtcore.cpp:4016-4025 | 缺 rss 的土壤蒸发显著增大、地表变冷 |
| 22 | 土壤 rss 结构体缺省（OBJ 直接输入/无 soilSet） | 120 → 200 | facetrtcore.cpp:276 | OBJ 直接输入的 FacetEB 地面与物体潜热 |
| 23 | 土壤体积热容回退 cs×rhos | 1180×1800 = 2.124e6 → **1180×1100 = 1.298e6**（保留 SCOPE 比热 1180，只改密度；与 unify-js 约定的拆分，JSON 中无 721.11 这样的非整数） | fileio_json.cpp:799；facetrtcore.cpp:4023-4025（JSON→XML）、:276-278（结构体 specificHeat/density） | 缺 cs/rhos 的土壤热惯量 1814 → 1418：日较差变大、G 变小。已核对 facetrtcore 中 density 只以 cs·rhos 乘积出现（:1706、:6949、:7272、:8551、:8827、:8847），VoxelEB 同样只用乘积 |
| 24 | 土壤 λ 1.55、Satwater 0.45、meteo.SatWater 0.45 | 已一致，核对未改 | fileio_json.cpp:799、:903 | — |

### 1.4 参考高度、温度范围、限幅

| # | 变量 | 旧值 → 新值 | 文件:行号 | 可能影响 |
|---|---|---|---|---|
| 25 | FacetEB 参考高度回退（JSON→XML） | 10 → 15 m | facetrtcore.cpp:4252 | 缺 `meteo.z` 的 FacetEB 工程：r_a、u*、城市街谷判据 |
| 26 | FacetEB 参考高度回退（XML 读取） | 10 → 15 m | facetrtcore.cpp:6503-6508 | 旧 XML 缺 referenceHeight |
| 27 | FacetEB Tsold 采用范围 | 150–400 → 175–380 K（引用 kSurfaceTemperatureMin/Max） | facetrtcore.cpp:6504-6512 | 只影响 Tsold 在 150–175 或 380–400 K 的工程（改为取首节点气温） |
| 28 | VoxelEB GPU Tsold 采用范围 | 150–400 → 175–380 K | voxeleb/voxeleb.cpp:286-296 | 同上（越界时沿用气温） |
| 29 | VoxelEB CPU Tsold 校验 | 220–373 → 175–380 K（保留原有 require，没有新增中止） | voxeleb/cpu_voxeleb.cpp:347-349 | CPU 参考路径现在接受 175–220 K 与 373–380 K |
| 30 | `MeteoMeta::Tsold` 结构体初值 | 25（注释称 °C，实际各处按 K 使用）→ 300 K | shared/histream/structs.h:502-511 | XML 路径 Tsold 是必填项，JSON 缺省本来就是 300，实际无路径用到该初值 |
| 31 | 饱和水汽压限幅（VoxelEB 地形水汽 `terrainSaturationHpa`） | ±80 °C → 175–380 K（−98.15–106.85 °C） | voxeleb/shader/fluid_coupling.glsl:29-40 | 只在气温超 ±80 °C 时 |
| 32 | 饱和水汽压 `es_fun` | 不限幅 → 175–380 K | shared/shader/histream/functions.glsl:188-198 | VoxelEB 表面温度一般已在 175–380 K（TMIN/TMAX）内，正常算例无变化 |

### 1.5 天空温度与光照

| # | 变量 | 旧值 → 新值 | 文件:行号 | 可能影响 |
|---|---|---|---|---|
| 33 | FacetEB 天空温度范围 | 150–350 → 100–400 K | facetrtcore.cpp:6095-6097 | 天空温度设在 100–150 或 350–400 K 的工程 |
| 34 | VoxelEB/RayTracing/VoxelRT 天空温度（JSON，原不限幅） | → 限幅 100–400 K | fileio_json.cpp:386-395 | 越界输入（原样使用 → 截断） |
| 35 | 同上（直接 XML） | → 限幅 100–400 K | fileio.cpp:1323-1325 | 同上 |
| 36 | 天空像元经验辐亮度 | 下限 120 K → 100–400 K | shared/physics/atmosphere_lut.h:434-436 | 天空温度 100–120 K 或 >400 K 时的天空像元 |
| 37 | `LightSet` 结构体缺省 direct / diffuse / skyTemperature | 0.9 / 0.1 / 150.1 K → 0.8 / 0.2 / 250 K | shared/histream/structs_cg.h:60-71 | `createLight` 总会覆盖，正常路径无影响 |
| 38 | `LightXml` 结构体缺省 direct / diffuse | 0 / 0 → 0.8 / 0.2 | shared/histream/structs.h:329-333 | **直接 XML 且没有 `directScatteringRatio` 的旧工程**：此前 direct=0、diffuse=0（VoxelEB 的短波全按散射；RT 光源直射 0），现为 0.8/0.2。JSON 路径无影响（一直显式写 0.8） |
| 39 | FacetRT 缺省水平短波总量（2.5–6 µm 太阳项 `facetRtThermalSolar`） | 700·cosθ + 50 → Haurwitz 1098·cosθ·exp(−0.057/cosθ)（新增 `clearSkyGlobalShortwave`，与 mwir_solar.glsl 同式） | facetrtcore.cpp:235-242、:905-916 | 未设 `light.shortwaveIrradiance` 的 FacetRT 2.5–6 µm 波段（如 3.8 µm）亮温：θ=30° 时总量 656 → 890 W m⁻²，白天 MWIR 太阳反射约 +36% |
| 40 | FacetRT `configureFacetRTLight` 水平总量 | 同上；太阳在地平线或以下时（Haurwitz=0）提前返回，保留 Scene 宽带缺省照明，不中止 | facetrtcore.cpp:4925-4930（注释 :4896-4903、:408） | 光学输出已归一化，只影响打印的绝对量与夜间路径（夜间不再按光谱形状分波段，改用宽带缺省——光学输出夜间本无意义） |
| 41 | VoxelRT 水面 Cox–Munk 斜率方差（≤0 时） | 固定 0.01324 → 0.003 + 0.00512·U（与 surface_brdf.glsl 同式），VoxelRT 无气象风速，取 U = 2 m/s（`WATER_RT_WIND_SPEED`） | shared/shader/histream/water_brdf.glsl:10-20、:49-53 | 数值相同（0.01324），结果逐位不变；只统一了公式 |
| 42 | Kuusk 热点参数初值 `HSPOT`（射线尚未穿过冠层时） | 0.5 → 0.2 | shared/shader/histream/global.glsl:74-79 | 命中冠层后即取冠层 hspot（voxelrt/shader/voxelrad_image.comp:365、voxeleb/shader/voxelrad_image.comp:468），预计无可见影响 |

### 1.6 墙体、热状态、水体回退

| # | 变量 | 旧值 → 新值 | 文件:行号 | 可能影响 |
|---|---|---|---|---|
| 43 | FacetEB 墙体回退（JSON→XML，wallMode wall 且缺字段） | 厚度 0.2 m、λ 1.4、ρ×c 2300×880（2.024e6）、室内 22 ℃ → 0.5 m、1.5、1000×1000（1.0e6）、24 ℃（297.15 K） | facetrtcore.cpp:4065-4070 | 只影响 wallMode wall 却缺这些键的材料（新建工程预设都显式写了，且多带 layers） |
| 44 | 同上（直接 XML / soilSet 块） | 同上 | facetrtcore.cpp:5553-5560 | 同上 |
| 45 | `WallLayer` / `WallSlab` 结构体缺省 | 0.2 / 1.4 / 2.024e6、295.15 K → 0.5 / 1.5 / 1.0e6、297.15 K | shared/physics/energyphysics.h:179-190 | 同上 |
| 46 | 室内换热系数 h_in | **8 保持不变**：城市 T5（urban_spec.h / urban_energy.h）没有 h_in 参数 | — | — |
| 47 | VoxelEB 船体钢板回退：厚度 / 室内温度 | 0.2 m / 22 ℃ → 0.5 m / 24 ℃（与 FacetEB 同名键 `thickness`、`indoorTemperature` 一致） | fileio_json.cpp:848-849、:872；shared/histream/structs_cg.h:624（`plateIndoorC`） | 只在 Ship + wallMode wall + voxelWall 且缺键时 |
| 48 | 热状态占位 / 缺省（sunlit/shaded） | RayTracing 占位 300/300、VoxelEB 占位 300/300、VoxelRT 占位 300/300、FacetRT/EB `SurfaceParameters` 300/296、`ThermalXml` 未初始化（0 K）→ 一律 305/295 K（工程 JSON 缺省） | compo.cpp:213-215、:369-372；voxelrt/buffer.cpp:91-94；facetrtcore.cpp:271-275；structs.h:282-288 | 没有热属性或热属性缺字段时的热红外图像温度 |
| 49 | 水体混合层回退 | JSON 0.5（VoxelEB 与 FacetEB 两处）、直接 XML 0.5、VoxelEB 占位 1.0 → 2 m（新建工程 water_set 值） | fileio_json.cpp:784-787；facetrtcore.cpp:4039-4041、:5462；compo.cpp:445-446 | **缺 `mixingDepth` 的水体**：面热容 ×4，水温日较差约 8 K → 2.2 K。tests/ 下的示例工程都显式写了 0.5，不受影响；VoxelEB 占位水体只在场景无水时存在，不参与计算 |

### 1.7 测试与文档

| # | 内容 | 文件:行号 |
|---|---|---|
| 50 | CPU 土壤测试的零通量平衡入射长波改用新 σ（否则残差 ~0.002 W > 0.001 W 容差会失败）。tests/ 不在我的目录清单里，但它直接依赖我改的常数，故改一行并在此报告 | tests/histream/cpu_voxel_soil_test.cpp:32-34 |
| 51 | theory-manual：R1-8 的 σ；FacetRT 缺省总量（两处）；土壤缺字段回退；水体 mixingDepth 回退；墙体室内温度与单层回退 | docs/theory-manual.md:609-613、:287、:418、:705、:751、:775 |
| 52 | user-manual：FacetRT 缺省短波（两处）；mixingDepth 回退；土壤回退表新增一行；光合回退值（原文档只有键名、没有缺省值） | docs/user-manual.md:482、:509、:625、:926-927、:937 |
| 53 | runtime-principles：refTir/BSM 缺省；FacetRT 总量；FacetEB/VoxelEB Tsold 范围；FacetEB 天空温度限幅；VoxelEB 温度限幅（文档仍写 220–373，代码 11-28 已是 175–380）；RT 热属性占位 | docs/runtime-principles.md:1244、:1631、:1712、:1730、:1883、:1970、:2887 |

## 2. 不在范围或决定不改的项

| 项 | 理由 |
|---|---|
| 流体拖曳系数 `fluid.dragCoefficient` 0.3（structs.h:439、fileio_json.cpp:924、structs_cg.h:547）对冠层 `CD` 0.2（global.glsl:170） | **不是同一参数**：0.3 是 LBM 动量方程里的冠层体积拖曳汇 C_d·LAD·\|u\|·u（fluid_lbm.comp:236-245、cpu_fluid_lbm.cpp:302）；0.2 是 Raupach/SCOPE 粗糙度与零平面位移公式中的元素拖曳参数（√(C_d·Λ) 等），两者标定方式不同。不改 |
| FacetEB 对流换热 5.8+4.1√U 与 VoxelEB 8.3+4.1U | canonical 明确：公式不同，不在范围 |
| FacetEB 裸地 kB⁻¹=0 | canonical 明确不在范围 |
| FacetEB 缺 Tsold 时取首节点气温，VoxelEB JSON 缺 Tsold 时取 300 K | 是"缺省语义"（用气温 vs 固定值），不是同一变量的两个数值；FacetEB 这一约定有文档。保留并报告，如需统一请主代理决定 |
| OBJ 输入（无光照设置）的 FacetRT 直散拆分 700 W m⁻² 法向 / 50 W m⁻² 天空 | 这是拆分方式（法向直射常数），不是 0.8/0.2 比例参数，且夜间需要非零天空以免归一化输出为 0；只改了总量（#39–40），拆分保留 |
| 墙体室内换热系数 h_in 8 | 城市侧没有该参数，保持 8（#46） |
| FacetEB 缺省单位面积热容（光伏 12000、叶片 1000、其他 60000）、Hapke B0/h/g、干土阈值 0.03、自由对流 0.0025 等 | canonical 未列出；各处数值本来一致 |
| FacetEB/VoxelEB 气温合理性限幅 220–340 K（facetrtcore.cpp:7287、:7497）、水体初始温度校验 223–373 K（facetrtcore.cpp:5318） | 是气温/水温输入的合理性检查，不是"能量平衡组分温度牛顿括号"，canonical 未列出 |
| xmlexamples.cpp 中 direct 0.9 / diffuse 0.1、refl_tir 0.04/0.05 等 | 这些是死代码示例里显式写的输入值（文件内 DEFERRED 注明"在 src 中无任何调用"），不是回退值 |
| VoxelEB 不读 `meteo.Oa`、FacetEB 写死 O₂ 209 | 数值本来一致（209），canonical 只要求 CO₂/O₂ 值统一；"改为读配置"属于外置化，不在本次范围 |
| `PID2` 宏 | 已改为精确 π/2，但没有删除（项目外可能还有着色器引用；engine 内已无使用者） |
| shared/imaging/、pixeleb/、server/、src/、python/、classes.json | 按分工不改 |

## 3. 需要主代理注意

1. **Python 侧要同步 σ**：VoxelEB 着色器、CPU 路径、energy_output.h 现在都用 5.670374419e-8；`python/.../net.py` 原本有意复刻 VoxelEB 的 5.6704e-8，需要由 Python 范围的代理改成 CODATA 值，否则 StreamJAX 与 VoxelEB 对照会出现 ~4.6e-6 的相对差。
2. **JS 侧回退值已与 unify-js 对齐**：soil rss 200、λ 1.55、cs 1180 / rhos 1100、SMC 25、Satwater 0.45；leafbio Vcmax 60、m 8、Rdparam 0.015、Tparam、Tcor 1；refTir 缺键回退 BSM 0.045、其余 0.025；BSMBrightness 0.25 / 25 / 45；light direct 0.8、sky 250（100–400）；meteo z 15、Tsold 300（175–380）、Ca 380；thermal 305/295；mixingDepth 2；墙体 0.5 m / 1.5 / rhos 1000 × cs 1000 / 室内 24 ℃ / h_in 8。注意：新建工程预设里显式写的 Vcmax 80 / m 9 / Tcor 0（叶片）、室内 22 ℃、土壤预设 rss 2000 等**显式值**是否也要改，由 unify-js / 主代理决定；本次引擎只改"缺字段时"的回退。
3. **需要重新编译的着色器**：shared/shader/histream/functions.glsl、global.glsl、water_brdf.glsl（被大量 VoxelEB/VoxelRT 着色器包含），voxeleb/shader/aeresist.comp、fluid_coupling.glsl，faceteb/shader/energy_math.glsl。
4. **静态检查中值得编译时留意的点**：
   - `ThermalXml` 新增了默认成员初值（structs.h:282-288），仍是聚合体，`thermals.push_back({name, a, b})`（fileio_json.cpp:706-710）在 C++14 及以上可编译；
   - cpu_voxeleb.cpp 新增 `#include "../shared/physics/physical_constants.h"`；cpu_soil_energy.cpp 通过 energyphysics.h 间接包含；
   - facetrtcore.cpp 新增自由函数 `clearSkyGlobalShortwave`（:238），engine 内无同名 C++ 符号；
   - fileio_json.cpp:668 用到 `value.type`，它在 :659-663 已赋值。
5. **预计会改变结果的回归算例**：VoxelEB 全部（σ、ψm 非 MOST 不稳定分支）；FacetRT 的 2.5–6 µm 波段（未设 shortwaveIrradiance 时）；任何缺 refTir / BSMBrightness / rss / cs / rhos / mixingDepth / Tcor / meteo.z 的工程；直接 XML 且缺 directScatteringRatio 的旧工程（#38）。仓库 tests/ 下的示例工程都显式写了 mixingDepth 0.5 等，回退值变更对它们无影响。
