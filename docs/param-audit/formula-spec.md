# StreamStudio 统一公式规范（2026-12-08，用户批准“全部按推荐执行”）

用户规则：同一个物理关系在各引擎（STREAM/PixelEB = st，FacetEB = fe，VoxelEB = ve）、各语言（C++、GLSL、Python）里只能有一种做法；取文献上最好的。
依据：scratch/param-audit/formula-literature.md（文献）、formula-inventory.md（现状清单 A1–A22，带文件:行号）。A21（LSCT 反演多次散射）本次不动。
仓库 C:\work\streamstudio，无 git；改前完整备份在 C:\work\streamsim\scratch\backup-20261208-before-formula。

## 0. 共用公式库（第 1 阶段先建，第 2 阶段各引擎改为调用）
- C++：`models/engine/shared/physics/unified_exchange.h`（header-only，`namespace stream::unified`，模板化以便 st 的 Ad 自动微分类型可用；double 版供 fe/ve CPU）。
- GLSL：`models/engine/shared/shader/histream/unified_exchange.glsl`（与 C++ 逐式对应；fe、ve 着色器 include 它）。
- Python：`python/stream-jax/streamjax/physics/unified_exchange.py`（jax.numpy 写法；同时给纯 numpy 可用的实现以便无 JAX 环境测试）。
- 参数集中：C++ `constexpr` 放在同一头文件；GLSL `#define`/const；Python 读 `settings/defaults.toml` 新节 `[common.param.unified]`。三处数值必须一致，并提供一份测试向量文件 `models/engine/tests/unified/unified_exchange_vectors.txt`（Python 生成，C++ 检查程序比对，容差 1e-12 相对）。
- 健壮优先：所有函数对非有限/越界输入给回退值（并可由调用方标注），不抛异常。

## 1. 函数清单（库必须提供）
1. **稳定度（A2/A3）**：Paulson(1970)/Dyer(1974)：不稳定 x=(1−16ζ)^¼，ψm=2ln((1+x)/2)+ln((1+x²)/2)−2atan x+π/2，ψh=2ln((1+x²)/2)；稳定 ψm=ψh=−5ζ。**ζ 一律先夹到 [−5, 1]**。提供 `psim(zeta)`、`psih(zeta)`、`zeta(z_minus_d, invL)`。
2. **粗糙子层（A4）**：Garratt φ*（与 st energy.cpp 现行 `phstar` 相同）：φ*(z)=(z−d)/(zr−d)·((x²−1)/(x²+1))……按 st 现式原样搬入库，rar 与冠顶 Kh 的稳定度修正用 st 现行形式（kh·√(1−16ζ) / (1+5ζ)）。
3. **阵风（A5）**：Deardorff w*=(g·zi·max(H,0)/(ρ cp T))^(1/3)，zi=1000 m；有效风速 U_eff=hypot(U, w*)；最小风速 0.05 m/s。fe/ve 的 Kondo–Ishida 地面自由对流删除，改用 U_eff；城市街谷的 Masson 局地 w* 也改为同一个 w*（场景平均 H）。
4. **kB⁻¹（A13）**：
   - 自然土壤/裸地/冰雪：Yang et al. 2008：z0h=(70ν/u*)·exp(−7.2·u*^½·|T*|^¼)，T*=−H/(ρ cp u*)；kB⁻¹=ln(z0m/z0h)。
   - 不透水面/屋面/路面/城市：Kanda 2007：kB⁻¹=1.29·Re*^¼−2，Re*=u*·z0m/ν。
   - 水面：用 Brutsaert(1982) 光滑面关系（库作者须查原文核实系数后实现，并在注释给出处）。
   - ν(T,p)=1.327e-5·(101325/p)·(T/273.15)^1.81（CLM 写法）；kB⁻¹ 夹到 [0, 25]；u* 下限 0.01。
   - 运行配置 `energy.heatRoughnessKb>0` 仍是显式覆盖；用户 classTable 写了 `ground.heatRoughnessKb` 也作为该地类的显式覆盖；内置 classes.json 删除各地类的 heatRoughnessKb（改为说明使用上述公式）。
5. **整体阻抗**：`bulkResistance(z−d, z0m, kB⁻¹, U_eff, ψ)`：ra=[ln((z−d)/z0m)−ψm+ψm0]·[ln((z−d)/z0h)−ψh+ψh0]/(κ²U)（现 st energy.cpp 同式），裸土、路面、水面共用。
6. **城市形态（A15）**：Macdonald et al. 1998 交错阵列：d/h=1+4.43^(−λp)(λp−1)；z0/h=(1−d/h)·exp{−[0.5·1.0·(1.2/κ²)(1−d/h)λf]^(−½)}。λf 有建筑几何时 =密度·宽·高（风向未知时取两立面平均），否则 λf=λp。z0 上限 5 m。街谷风沿用 Masson 式但用此 d、z0；屋顶风按对数廓线到屋顶高度。
7. **固体外表面对流换热（A14）**：DOE-2（EnergyPlus 默认）：h_c=h_n+R_f·(√(h_n²+(aV^b)²)−h_n)；迎风 a=3.26,b=0.89；背风 a=3.55,b=0.617；风向未知时迎/背风取平均；水平屋面按迎风。h_n（TARP）：立面 1.31|ΔT|^⅓；倾斜不稳定 9.482|ΔT|^⅓/(7.238−|cosΣ|)；稳定 1.810|ΔT|^⅓/(1.382+|cosΣ|)。R_f 缺省 MediumRough 1.52（混凝土/砖/一般物体），玻璃 1.00，金属 1.11（MediumSmooth 1.13 可用于涂层）；V=面心高度的局地风（ve：贴面流体格；fe：按对数廓线换到面心高度；街谷墙：U_can；屋面：屋顶高度风）；V 下限 0.05。用于墙、屋面、建筑与一般固体物体、车辆、船体。**路面/地面不用它**，走 5 的对数律 + Kanda kB⁻¹（TEB 2002 做法）。
8. **枝干（B1，文献推荐）**：Churchill–Bernstein 圆柱：Nu=0.3+0.62Re^½Pr^⅓/[1+(0.4/Pr)^⅔]^¼·[1+(Re/282000)^⅝]^⅘，h=Nu·k_air/D，k_air=0.0257，Pr=0.71，Re=V·D/ν；D 缺省 0.1 m（有半径数据就用）。
9. **叶片边界层**：保留 rb=70·√(w/u)（双面合计、按单面叶面积），u 为叶处局地风；不得再乘 2。
10. **冠层阻抗网络（A1）**：按地面面积的串联网络（st 现行）：土壤 r_soil=above+rws+rbs；冠层叶片（地面面积制）r_leaf=above+70/LAI·√(w/u)。fe/ve 删除 SCOPE 的 (LAI+1) 放大；需要“按单片叶面积”的阻抗时（fe 面元叶、ve 每面）用 LAI·above+70√(w/u)（每面再按现有面数约定换算，不重复计）。
11. **长波（A6/A7）**：晴空 L↓ 回退：有水汽压 e(hPa) 时 Prata 1996：ε=1−(1+ξ)exp(−√(1.2+3ξ))，ξ=46.5·e/T；只有气温时 Swinbank：L↓=5.31e-13·T⁶。反射天空/天空温度一律 T_sky=(L↓/σ)^¼，L↓ 与能量平衡用的是同一个值；RT 模式（没有气象）用户给的 skyTemperature 即 L↓=σT_sky⁴。fe 的固定 250 K 回退删除；ve 没有 Rli 时也按此回退而不是报错（健壮优先）；体素天空像元的程序化角度项（+8(1−cosθ)+22·云量）删除，改为各向同性 T_sky。
12. **湿土反射率（A8）**：SCOPE soilwat（st `shared/imaging/physics/optics.cpp` 现行实现）为唯一实现；fe/ve 的 `shared/histream/compo.cpp` 改为调用同一函数（必要时把它移到共享位置）。SMC 截断 0.05–0.55、>1 按百分数。
13. **Ball–Berry（A9/A10）**：叶面水汽压 e_s=(gb·ea+gs·ei)/(gb+gs)，ei=es(Tl)；RH_s=e_s/es(Tl)；叶面 CO₂：Cs=Ca−1.37·A/gb（mol 制）；gs=g0+m·A·RH_s/Cs，自洽求解（对 Ci 或 gs 二分/牛顿，最多 24 次，收敛容差与 fe 现行相同）。ve 的 Ca 用局地 CO₂ 场。st、fe、ve 三处同一函数。
14. **土壤表面阻抗（A11）**：Sellers 1992：rss=exp(8.206−4.255·θ/θs)；θs 为地类/材料饱和含水量；删除 θ<0.03 时 LE=0 的截断（Sellers 自然给出大阻抗）。常数 rss 仍是可选方法（配置 `constant`），缺省 Sellers。
15. **凝露（A12）**：允许负潜热；叶面凝露（e_a>es(Tl)）时绕过气孔阻抗，只用边界层/空气动力阻抗；土壤凝露时绕过 rss。
16. **土壤热物性（A16）**：Johansen（st energy.cpp 现行 `johansenSoilThermal`，参数原样）；fe、ve 同一函数；“constant”仍是可选方法。水的体积热容统一 4.186e6 J m⁻³ K⁻¹。
17. **深层土柱（A17）**：顶层 1 cm，按 1.3 倍加厚到 3 m，下边界零通量；st `depth`、fe 方法 2、ve 方法 2 都用这一网格与边界（半无限“surface/方法1”历史法本次不动）。
18. **墙体室内边界（A18）**：Robin 边界，h_in=7.69 W m⁻² K⁻¹（ISO 6946：Rsi=0.13 m²K/W，含室内辐射的综合值）；fe 现行 8 改为 7.69；st 城市改 Dirichlet 为 Robin；室内温度 297.15 K（已统一）。
19. **水面（A19）**：fe、ve 的水面 ra 都用 5 的对数律：z0m 用 Charnock z0=0.011u*²/g+0.11ν/u*，z0h 用 4 的水面关系；st 直接用 ERA5 skt 保留为备选（不改）。
20. **太阳位置（A20）**：只保留一份 SPA 源码（NREL SPA）；ΔT 用 Espenak–Meeus 多项式（`shared/histream/utils.cpp` 现行）一处定义；做大气折射，p、T 取气象（无气象时 1013.25 hPa、15 °C）；海拔取 DEM 或场景海拔，没有时 0 m。st 的强迫插值里的 NOAA 级数可保留（它只用于插值权重），但赤纬/日地距离与 22 共用同一函数。
21. **生长模块（A22）**：饱和水汽压用引擎同一 Tetens（6.107·10^(7.5c/(237.3+c)) hPa）；赤纬与日地距离用 NOAA/Spencer 级数（与 st 一致）；FAO-56 ET0 保持标准方法（B9）。
22. **残留参数**：Hapke 热红外粗糙度 K=1.0（fe/ve 的 1.5 改为 1.0）；SPA 海拔见 20；水的热容见 16。
23. **MOST 开关（A2）**：三个引擎缺省都开 MOST（fe `stabilityCorrection`、ve `structs.h`、GUI 新工程已开）；ve 的 legacy 中性 ψ 管线只在显式关掉 MOST 时用于旧工程兼容。

## 2. 交付要求（每个阶段）
- 改动处注释 `2026-12-08 公式统一（规范 §n）`；文档（models/engine/docs/stream.md、docs/runtime-principles.md、docs/theory-manual.md、docs/user-manual.md、python 相关文档）同步。
- 不要运行 `tools/build-engine.ps1`（主代理统一构建）；可以做静态检查、编译单个检查程序、py_compile、不依赖 JAX 的测试。
- 写改动清单到 scratch/param-audit/formula-<阶段名>-report.md（旧式→新式、文件:行号、影响、未做项与理由）。
