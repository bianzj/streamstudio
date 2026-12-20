# StreamStudio 统一参数表（2026-12-08，用户规则：同一个变量在各模块、各语言里必须用同一个参数值）

仓库：C:\work\streamstudio（无 git 命令）。所有改动只把"同一变量的不同取值"统一到下表；不改模型公式。
代码里的数值尽量引用单一定义（C++：models/engine/shared/physics/physical_constants.h 或 shared/imaging/physics/constants.h；
Python：stream-jax settings/defaults.toml 或包内一个常量；JS：一个常量）；改动处加 `2026-12-08 参数统一` 注释。

## 物理常数（CODATA 2018）
| 变量 | 统一值 |
|---|---|
| Stefan–Boltzmann σ | 5.670374419e-8 |
| 重力 g | 9.80665 |
| ψm 中的 π/2 | 精确 π/2（1.5707963267948966），去掉 1.557963 |
| Planck c1（辐亮度，µm 形式） | 1.19104297239718841e8 W m⁻² sr⁻¹ µm⁴ |
| Planck c2 | 14387.768775039338 µm K（去掉 TiRT 旧值 14388.291 等） |
| ln10 | 精确（std::log(10.0) / math.log(10)），去掉 2.3026 |
| cp 1004、κ 0.4、Rd 287.05、M_air 28.96、M_H2O 18、气体常数 R 8.31（光合） | 现已一致，保持 |

## 地类 / 材料参数（以 models/engine/resources/stream/classes.json 为准；3D 引擎与各处"缺字段时的回退值"也用这些）
| 变量 | 统一值 |
|---|---|
| 叶片宽带热红外发射率 | 1 − reflTir − transTir（地类值；回退 reflTir 0.025、transTir 0 → 0.975）。STREAM 能量平衡改用地类值；`energy.leafEmissivity` 写了时同时作用于能量平衡与成像/反演 |
| 土壤干端发射率 | 0.955 |
| 热点参数 hotspot | 地类值；不知道地类时回退 0.2 |
| 土壤导热率 / 体积热容 / 表面阻抗 rss / 饱和含水量 | 1.55 W m⁻¹ K⁻¹ / 1.298e6 J m⁻³ K⁻¹（热惯量 1418.4）/ 200 s m⁻¹ / 0.45 |
| BSM 土壤 brightness / latitude / longitude | 0.25 / 25 / 45 |
| 光合回退值（缺字段时）Vcmax25 / Ball-Berry m / 暗呼吸比 / 温度参数 / 温度修正 Tcor | 60 / 8 / 0.015 / [0.2, 0.3, 288, 313, 328] / 开（true、1） |
| 大气 CO₂ / O₂ | 380 ppm / 209 ‰（classes.json atmosphere.co2 / o2；生长模块也用 380，能读 classes.json 就读） |
| 气象参考高度 | 15 m |
| 城市墙体缺省（厚度 / 导热率 / 体积热容 / 室内温度） | 0.5 m / 1.5 / 1.0e6 / 297.15 K（urban_spec.h，TiRT 来源）；FacetEB 墙体回退值改成同一套 |
| kB⁻¹（热量粗糙度） | 地类 ground.heatRoughnessKb；PixelEB 城市分支也读它 |
| 土壤边界层阻抗 rbs | aerodynamics.soilBoundaryResistance（10 s m⁻¹）；城市分支也读它 |

## 取值范围 / 有效域
| 变量 | 统一值 |
|---|---|
| 能量平衡组分温度牛顿括号 / 限幅（含城市分支、FacetEB、VoxelEB、初始土壤温度 Tsold 校验、饱和水汽压限幅） | 175–380 K |
| 地表温度产品有效域（LST/LSCT/同化/分裂窗 QA，Python 产品同） | 200–380 K |
| 组分温度输入合理性检查（界面、服务端、引擎、Python） | 150–400 K |
| 天空等效温度：有效范围 / 缺省 | 100–400 K / 250 K |
| 土壤体积含水量输入截断（STREAM 用户栅格、生长模块写给 STREAM 的栅格、StreamJAX、同化控制量上下界） | 0.05–0.55 m³ m⁻³ |
| 土壤含水量写法 | 大于 1 一律按百分数（÷100），各处同一规则 |

## 反演 / 同化缺省（用户定：以界面为准）
| 变量 | 统一值 |
|---|---|
| 组分温度先验 sd / 相关系数 | 5 K / 0.25（同化写死的 0.5、引擎反演缺省 0 都改成 0.25） |
| 同地类窗口 window | 3 |
| 热红外观测误差 σ（缺省） | 按观测类型：LST 1 K、亮温 0.5 K（与同化 sigmaLstK / sigmaBrightnessK 相同；界面新建观测 kind lst σ 1） |
| LST 当亮温用的代表波长 | 10.5 µm（LS4T 侧的 10.8 也改） |
| LS4T 混合像元发射率多次散射因子 | 0.05（lst / lsct / split_window 任务的 0.75 改为 0.05） |

## 光照缺省（3D）
| 变量 | 统一值 |
|---|---|
| 直射 / 漫射比例缺省 | 0.8 / 0.2（结构体 0.9 / 0.1 改掉） |
| 未给 shortwaveIrradiance 时的地表短波 | Haurwitz：1098·cosθ·exp(−0.057/cosθ)（FacetRT 的 700·cosθ+50 改掉） |
| 水面 Cox–Munk 斜率方差 | ≤0 时由风速 0.003 + 0.00512·U 推导（water_brdf 固定 0.01324 改掉） |

## 不在本次范围（如实报告，不改）
- 公式不同而非参数不同：FacetEB 对流换热 5.8+4.1√U 与 VoxelEB 8.3+4.1U；城市位移高度 Macdonald 与 h/3；FacetEB 裸地 kB⁻¹=0（没有地类概念）。
- 外部参考模型的内部常数（3-PG 的 λ=2.46e6、ρ=1.2；WOFOST；SPA 表；为 TiRT 逐位对照保留的离散化）。
- 含义不同的界限：LAI 输入有效性 20 与先验上限 10；Vcmax 输入截断 0–300 与同化控制量 5–250；DFS 阈值。
