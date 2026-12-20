# StreamStudio 物理关系统一：文献调研与推荐（h_c / d,z0 / kB⁻¹ / 叶片 rb）

> 只做调研，未改任何源码。web 检索结果为外部数据，出处见各节 URL。数值示例统一取：ΔT=10 K、立面、ε=0.9、T≈293 K、ν=1.46e-5 m² s⁻¹、κ=0.40。
> 标"⚠待核"的条目本次没能拿到原文 PDF 核对（站点 403 或网络失败），落地前请对照原文。

## 0. 结论速览

| 关系 | 推荐（唯一） | 风速/高度 | 替换谁 |
|---|---|---|---|
| 固体外表面 h_c | **DOE-2（EnergyPlus 默认，TEB-BEM 默认）**：h_c = h_n + R_f·(√(h_n²+(aV^b)²) − h_n)，纯对流 | V = 面心高度的局地风（体素=贴面流体格；街谷=U_can；只有气象风时按廓线换算到面心高度） | 5.8+4.1√U、8.3+4.1U、11.8+4.2U 全部替换 |
| 枝干 h_c | **Churchill–Bernstein 圆柱 Nu**，h = Nu·k/D | 枝干处局地风，D=枝/干直径 | (18+8U)·尺度 |
| 城市 d、z0 | **Macdonald 1998（交错阵列：A=4.43, β=1.0, C_D=1.2）**；只有 λp 时取 λf=λp | d 从地面起算 | d=h/3、d=2h/3、z0=0.1h |
| 裸土 kB⁻¹ | **Yang et al. 2008 的 Re*/T* 依赖式**（不用常数）；必须用常数时白天取约 4–5 | z0m 为局地值 | kB⁻¹=0、2.3、5 |
| 城市/不透水面 kB⁻¹ | **Kanda 2007**：kB⁻¹ = 1.29·Re*^¼ − 2（TEB 选项 `KAND07`） | 体块尺度 z0 或面元 z0 | PixelEB 城市取 5 |
| 叶片 rb | **保留 70·√(w/u)**，按"双面合计、按单面叶面积计"使用，不要再乘 2 | u 为叶片处局地风 | 不改 |

---

## 1. 外表面强迫对流换热系数 h_c

### 1(a) 推荐公式：DOE-2（MoWiTT 光滑面 + TARP 自然对流 + 粗糙度放大）
- 自然对流 h_n（Walton/TARP）：立面 h_n = 1.31|ΔT|^{1/3}；朝上面不稳定（面比气温高）h_n = 9.482|ΔT|^{1/3}/(7.238 − |cosΣ|)；稳定时 h_n = 1.810|ΔT|^{1/3}/(1.382 + |cosΣ|)（Σ 为倾角）。
- 光滑面 h_glass = √(h_n² + (a·V^b)²)。迎风面 a=3.26、b=0.89；背风面 a=3.55、b=0.617。水平屋面/路面按迎风面处理。
- 粗糙面 h_c = h_n + R_f·(h_glass − h_n)。R_f 取值：VeryRough 2.17、Rough 1.67、MediumRough 1.52（混凝土/砖）、MediumSmooth 1.13、Smooth 1.11、VerySmooth（玻璃）1.00。
- 不知道风向时，按 TEB 实现的做法对迎风面和背风面的 h 取平均。

### 1(b) 风速定义（关键）
- EnergyPlus 7.2 起使用 Booten et al. (2012) 修正后的 a=3.26/3.55，配套的是**面心高度的局地风 V_z**；Yazdanian & Klems (1994) 原始系数 a=2.38/2.86 配套的是**气象站风速**。换算关系为 a* = a/0.702^b（[E+ 工程参考 md](https://raw.githubusercontent.com/NatLabRockies/EnergyPlus/972c32dc03f7862172b701dae844de6b9beee6e7/doc/src/docs/EngineeringReference/03-SurfaceHeatBalance.md)，[LBNL 报告附录 D](https://digital.library.unt.edu/ark:/67531/metadc846270/m2/1/high_res_d/1051164.pdf)）。
- 对 StreamStudio 的建议：VoxelEB 用贴面第一层流体格的风速；FacetEB/街谷用 U_can（墙、路）和屋顶高度风（屋面）；只有参考风速时，按对数廓线或幂律换算到面心高度。三套引擎都用这个约定，不再引入 10 m 风。
- TEB-BEM 在街谷风上用了原始系数 2.38/2.86（[mode_conv_DOE.F90](https://teb-model.github.io/teb/sourcefile/mode_conv_doe.f90.html)），按上面的配对关系会偏低约 25–35%。建议采用 EnergyPlus 的配对：3.26/3.55 + 局地风。

### 1(c) 核实结论与出处
- **Jürges 原式是线性的，不是 √U。** Nusselt & Jürges (1922) / Jürges (1924) 的 0.5 m 加热板风洞实验：光滑面 h = 5.8 + 3.95v（v ≤ 5 m/s），v > 5 m/s 时 h = 7.1v^0.78；粗糙面约 6.2 + 4.26v（⚠待核）。原式里没有 4.1 这个系数，也没有 √v。文献表格注明它**包含辐射损失**（[BSA 2013 表1](https://bia.unibz.it/esploro/fulltext/editedBook/Building-Simulation-Applications-BSA-2013-1st/991005772269001241?repId=12235197560001241&mId=13235248730001241&institution=39UBZ_INST)）。EnergyPlus 文档把它写成 5.8 + 3.94V_z，并说明截距代表自然对流等非强迫部分（[E+ 工程参考](http://dl.icdst.org/pdfs/files3/13a5f02cef65a50fe4e967964e66ed0d.pdf)）。所以 FacetEB 的"5.8+4.1√U（Jürges 型）"既不是 Jürges 原式，截距里还带着辐射。
- **McAdams (1954) 5.7 + 3.8V** 源自 Jürges，可能含自然对流和辐射。**Watmuff et al. (1977)** 扣除这两部分后得到 2.8 + 3.0V（同上表；Palyvos 2008 综述 [doi:10.1016/j.applthermaleng.2007.12.005](https://www.scopus.com/pages/publications/40049105510)）。
- **Rowley, Algren & Blackshaw (1930)**（ASHVE Trans. 36:429）测的是 ASHVE 口径的 "surface conductance"，即对流加辐射的综合膜系数。TEB 原版（Masson 2000）的墙和路都用 11.8 + 4.2√(U_can² + w*²)。Masson, Grimmond & Oke (2002) 把路改成了粗糙长度法（z0_road = 5 cm），墙保留 Rowley（[JAM 41:1011](https://journals.ametsoc.org/downloadpdf/view/journals/apme/41/10/1520-0450_2002_041_1011_eotteb_2.0.co_2.pdf)）。SURFEX/TEB-BEM 中屋面和墙外表面对流选项 `CCH_BEM` 的默认值为 'DOE-2'（[NAM_TEBn](https://mesonh-beta-test-guide.readthedocs.io/en/latest/documentation/users_guide/executables_namelists/namelists/nam_tebn.html)，[modd_teb_optionn](https://teb-model.github.io/teb/sourcefile/modd_teb_optionn.f90.html)）。
- **ISO 6946:2017** 把外表面换热拆成 h_c = 4 + 4v（v 为贴近表面风速）和 h_r = ε·4σT_m³（[AixLib 文档](https://build.openmodelica.org/Documentation/AixLib.Utilities.HeatTransfer.HeatConvOutside.html)、[TN01](https://www.zenodo.org/records/22998482/files/TN01_Thermal_Transmittance_Scientific_Edition_1.0.pdf?download=1)）。这是纯对流式，但属于设计规范的简化值。
- **CFD 路线**：Defraeye, Blocken & Carmeliet (2011, Energy Convers. Manage. 52:512, [OSTI](https://www.osti.gov/etdeweb/biblio/21368033)) 指出各经验式差异很大。Montazeri & Blocken (2017, Build. Environ. 119:153, [doi:10.1016/j.buildenv.2017.04.012](https://pure.tue.nl/ws/files/62893488/1_s2.0_S0360132317301725_main.pdf)) 给出以 U10、建筑宽高为变量的强迫 CHTC 多项式。EnergyPlus 收录的 Blocken 迎风式为 h_f = 5.15·V10^0.81（θ ≤ 22.5°）。这类式子都以 **10 m 自由来流风**为输入，适合不解析局地风的 BES，不适合已经有局地风的体素/街谷模型。
- **现场实测**：Loveday & Taki (1996, IJHMT, [doi:10.1016/0017-9310(95)00268-5](https://www.socolar.com/articleDetails?articleId=1821006457388573288)) 用离面 1 m 的局地风和屋顶上 11 m 的风分别给出了拟合。Hagishima & Tanimoto (2003, Build. Environ. 38:873, [doi:10.1016/S0360-1323(03)00033-7](https://researchmap.jp/read0184703/misc/22616196))。Liu & Harris (2007, Build. Environ. 42:2718) 是遮蔽条件下低层建筑的实测。

### 1(d) 数值对比（W m⁻² K⁻¹；DOE-2 取 MediumRough R_f=1.52、立面 ΔT=10 K）
| 公式 | 含辐射? | 风速口径 | U=0 | U=2 | U=5 |
|---|---|---|---|---|---|
| FacetEB 5.8+4.1√U | 截距含 | 未定义 | 5.8 | 11.6 | 15.0 |
| VoxelEB 8.3+4.1U | 截距疑含 | 未定义 | 8.3 | 16.5 | 28.8 |
| TEB/Rowley 11.8+4.2U | 含（综合膜系数） | U_can（含 w*） | 11.8 | 20.2 | 32.8 |
| Jürges 5.8+3.95U | 含 | 风洞自由流 | 5.8 | 13.7 | ≈25 |
| McAdams 5.7+3.8U | 含 | — | 5.7 | 13.3 | 24.7 |
| Watmuff 2.8+3.0U | 不含 | — | 2.8 | 8.8 | 17.8 |
| ISO 6946 4+4v | 不含 | 贴面风 | 4.0 | 12.0 | 24.0 |
| **DOE-2 迎风（3.26/0.89）** | 不含 | 面心局地风 | 2.8 | **8.7** | **19.7** |
| **DOE-2 背风（3.55/0.617）** | 不含 | 面心局地风 | 2.8 | **7.9** | **13.7** |
| TEB-BEM DOE-2 迎风（2.38，U_can） | 不含 | 街谷风 | 2.8 | 6.5 | 14.3 |

参照：线性化长波 h_r = 4εσT³ ≈ 5.1 W m⁻² K⁻¹。引擎另算长波时，凡截距 ≥ 5.7 的式子（Jürges、McAdams、Rowley、8.3+…）都会重复计入约 4.5–6 W m⁻² K⁻¹ 的辐射。U=2 m/s 时，现有三式比 DOE-2 高 +33%（11.6）、+90%（16.5）、+130%（20.2）。

### 1(e) 推荐理由
DOE-2 有五点依据：(1) 纯对流，与另算长波的引擎在物理上自洽；(2) 系数来自建筑尺度的现场实测（MoWiTT，迎风不确定度约 ±2.5%）；(3) 是 EnergyPlus 的默认算法，TEB 自己的 BEM 版本也已从 Rowley 切换到它；(4) 自带自然对流下限，弱风时不会塌到 0；(5) 用局地风作输入，正好对应体素和街谷引擎已经算出的风场。线性的 Watmuff 或 ISO 6946 只能作为"无风向、无 ΔT"情况下的退化备选，不建议作为主式，以免再引入第二套口径。

### 1(f) 枝干（圆柱）
- 推荐 **Churchill & Bernstein (1977, J. Heat Transfer 99:300)**：Nu_D = 0.3 + 0.62Re^{1/2}Pr^{1/3}/[1+(0.4/Pr)^{2/3}]^{1/4}·[1+(Re/282000)^{5/8}]^{4/5}，h = Nu·k_air/D（k_air ≈ 0.0257），按侧表面积计。适用范围是全 Re·Pr > 0.2。Hilpert（Re 分段的 C·Re^m）结果相同，相差约 3%。
- 不建议套用叶片式 70√(w/u)，原因有三：它是层流平板、双面合计、按单面叶面积计的阻抗，几何和面积口径都不同；按它算 D=0.1 m、U=2 时 h ≈ 77（双面），而圆柱只有 16。
- 数值对比（U=2）：D=0.02 m → h≈34；D=0.1 m → h≈16；D=0.3 m → h≈10。现式 (18+8U)·尺度 = 34·尺度，尺度=1 时只对 2 cm 细枝成立，对粗干高估 2–3 倍。室外湍流增强因子（C&N 对叶片取 1.4）默认不加；如需与叶片口径一致，可统一乘同一因子并在参数表中写明。

---

## 2. 城市零平面位移 d 与动量粗糙度 z0

### 2(a) 推荐：Macdonald, Griffiths & Hall (1998)（Atmos. Environ. 32:1857）
- d/h = 1 + A^{−λp}(λp − 1)，**A = 4.43（交错阵列）**
- z0/h = (1 − d/h)·exp{−[0.5·β·(C_D/κ²)·(1 − d/h)·λf]^{−1/2}}，**β = 1.0、C_D = 1.2、κ = 0.4**
- 参数配对已核实：交错阵列为 α=4.43、β=1.0（[scite 引文](https://scite.ai/reports/modelling-the-mean-velocity-profile-glGEb9)）；方形阵列为 3.59 / 0.55。任务描述里"A=4 + β=0.55"是两套参数混用。A≈4、C_D≈1.2 是 Hanna & Britter (2002) 对立方体的简化取值（[vdoc 摘录](https://vdoc.pub/documents/wind-flow-and-vapor-cloud-dispersion-at-industrial-and-urban-sites-25h82oq7tm20)）。
- **只有 λp 时**取 λf = λp（立方体，正是 A 值拟合所依据的形状）。备选是 Kanda et al. (2013) 基于六城数据库的回归 λf ≈ 1.42λp² + 0.4λp（⚠待核系数）。
- **可选升级**（有 σH、Hmax 时）：Kanda et al. (2013, BLM 148:357, [doi:10.1007/s10546-013-9818-x](https://www.scopus.com/pages/publications/84880508388))，d/Hmax = c0X² + (a0λp^{b0} − c0)X，X = (σH + H̄)/Hmax，a0=1.29、b0=0.36、c0=−0.17（[Kent 2017 引述](https://link.springer.com/article/10.1007/s10546-017-0248-z)）。z0 在 Macdonald 值上乘 (b1Y² + c1Y + a1)，Y = λpσH/H̄（a1=0.71、b1=20.21、c1=−0.77，⚠待核）。Kent et al. (2017) 的评估推荐 Macdonald 和 Kanda 这两种形态学方法；SUEWS/UMEP 同时提供 GO99 经验法和 Macdonald 1998（[SUEWS 文档](https://docs.suews.io/2020a/input_files/RunControl/scheme_options.html)）。

### 2(b) 高度约定与 TEB 核实
- d 一律从**地面**起算。Grimmond & Oke (1999, JAM 38:1262, [doi:10.1175/1520-0450(1999)038<1262:APOUAD>2.0.CO;2](https://ui.adsabs.harvard.edu:443/abs/1999JApMe..38.1262G/exportcitation)) 的经验法是 d ≈ 0.7h、z0 ≈ 0.1h。
- TEB（Masson 2000）：z0_town = h/10。屋顶风由 U_top = U_a·ln((h/3)/z0_town)/ln((Δz + h/3)/z0_town) 推得，其中 **h/3 是屋顶到位移面的距离**，对应 d = 2h/3（从地面算）。所以"d = h/3"只有理解为"从屋顶向下 h/3"才与 TEB 一致；如果代码把 h/3 当作离地高度，d 就被低估了一半（⚠Masson 2000 原文式号待对照）。

### 2(c) 数值对比
| λp | Macdonald A=4.43 d/h | A=4 | GO99 0.7 | TEB 2/3 | 误读 h/3 | z0/h Macdonald（β=1，λf=λp） | β=0.55 | 现 0.1 |
|---|---|---|---|---|---|---|---|---|
| 0.2 | 0.41 | 0.39 | 0.70 | 0.67 | 0.33 | 0.133 | 0.079 | 0.1 |
| 0.3 | 0.55 | 0.54 | 0.70 | 0.67 | 0.33 | 0.110 | 0.067 | 0.1 |
| 0.5 | 0.76 | 0.75 | 0.70 | 0.67 | 0.33 | 0.053 | 0.032 | 0.1 |

A 取 4 还是 4.43，d 只差 ≤ 0.015h，可以忽略。主要差别在于常数 d 在低 λp 时高估 60–70%。z0 = 0.1h 只在 λp ≈ 0.25–0.3 时恰好成立，λp = 0.5 时高估约 2 倍。

---

## 3. kB⁻¹ = ln(z0m/z0h)

### 3(a) 裸土：Yang et al. (2008, JAMC 47:276, [doi:10.1175/2007JAMC1547.1](https://katalog.slub-dresden.de/en/id/ai-49-aHR0cDovL2R4LmRvaS5vcmcvMTAuMTE3NS8yMDA3amFtYzE1NDcuMQ))
- z0h = (70ν/u*)·exp(−β·u*^{1/2}·|T*|^{1/4})，β = 7.2（SI），T* = −H/(ρc_p u*)；kB⁻¹ = ln(z0m/z0h)，需与稳定度迭代。该式源自 Yang et al. (2002, QJRMS 128:2073)，2008 年在亚洲 7 个干旱、半干旱、半湿润裸土站检验。文中观测到 kB⁻¹ 有明显日变化（白天大、夜间小），并比较了 Zilitinkevich、Brutsaert 82（B82）、Kanda 07（K07）等方案（[AMS 摘要](https://journals.ametsoc.org/view/journals/apme/47/1/2007jamc1547.1.xml?rskey=6vFok1&result=947)）。
- 主流模型的采纳情况：CTSM 的 `z0param_method = Meier2022` 对裸土、雪、冰采用 Yang 2008（[CTSM PR #1596](https://github.com/ESCOMP/CTSM/pull/1596/)，Meier et al. 2022 GMD 15:2365）。CLM 默认用 Zeng & Dickinson (1998, J. Clim. 11:537)：ln(z0m/z0h) = 0.13Re*^{0.45}。Noah 用 Zilitinkevich (1995)：kB⁻¹ = κC√Re*，C = 0.1。已有文献记录 C = 0.1 会高估短植被和裸地的换热（Chen & Zhang 2009 GRL 改为 C = 10^{−0.4h/0.07}，[JHM 2014 综述段](https://journals.ametsoc.org/configurable/content/journals$002fhydr$002f15$002f2$002fjhm-d-13-0113_1.xml?result=435&rskey=owIkiT&t:ac=journals%24002fhydr%24002f15%24002f2%24002fjhm-d-13-0113_1.xml)）。
- **推荐用 Re*/T* 依赖式，不用常数**：热红外遥感关注的正是白天热裸土，这时 kB⁻¹ 最大且变化最剧烈。
- 必须用常数时：白天取 4–5，**更接近现 PixelEB 的 5**。2.3（z0h = 0.1z0，Garratt & Hicks 1973 的植被值）对裸土白天偏低；FacetEB 的 0 不可取。

示例（z0m = 0.01 m、u* = 0.3、H = 200 W m⁻²，Re* ≈ 205）：
| 方案 | kB⁻¹ |
|---|---|
| Zilitinkevich C=0.1（Noah） | 0.57 |
| Zeng–Dickinson（CLM 默认） | 1.4 |
| **Yang 2008（白天）/（T*→0 夜间）** | **4.4 / 1.0** |
| Brutsaert 1982（bluff，2.46Re*^¼ − 2） | 7.3 |
| 现 FacetEB / TiRT / PixelEB | 0 / 2.3 / 5 |

影响量级：在 2 m 高度、中性条件下，r_ah ∝ ln(z/z0m)·ln(z/z0h)。kB⁻¹ 取 0、2.3、5 时比值为 28.1 : 40.3 : 54.6，即同一 ΔT 下感热通量比为 1 : 0.70 : 0.51。

### 3(b) 城市/不透水面：Kanda et al. (2007, JAMC 46:1067)
- kB⁻¹ = 1.29·Re*^{1/4} − 2，等价于 z0h = 7.4·z0·exp(−1.29Re*^{1/4})。这是 Brutsaert 1982 bluff 式（系数 2.46）用 COSMO 室外缩尺模型（Re* 在 10–10⁴）重新回归的结果。TEB 中有选项 `KAND07` / `BRUT82` / `MASC95`（[urban_exch_coef.F90](https://teb-model.github.io/teb/sourcefile/urban_exch_coef.f90.html)；[Lemonsu 2010 综述段](https://journals.ametsoc.org/view/journals/apme/49/1/2009jamc2153.1.xml?rskey=DmmiU5&result=730)）。
- **核实"城市 kB⁻¹ 常大于 10"**：成立，但只限体块尺度并使用辐射表面温度的情形。Voogt & Grimmond (2000, JAM 39:1679) 在温哥华轻工业区反演得到 z0m/z0h 为 10⁶–10¹¹，即 kB⁻¹ ≈ 14–25（[Lemonsu 2004 引述](https://journals.ametsoc.org:443/downloadpdf/view/journals/apme/43/2/1520-0450_2004_043_0312_mtsebo_2.0.co_2.pdf)）。用 Kanda 式在 z0 = 1 m、u* = 0.4 时得 kB⁻¹ ≈ 14.6，Brutsaert 式得 29.6。
- 面元尺度（屋面、路面 z0 = 0.05–0.15 m，u* = 0.2）用 Kanda 式得 4.6–6.7，与 TEB 默认的 MASC95 z0/z0h = 200（ln200 = 5.3）一致。**一个公式就能覆盖两种尺度**。PixelEB 城市像元目前取 5，相当于面元值，用于体块像元偏低约 3 倍。
- 植被 kB⁻¹（短植被 2、森林 1.5 等）不在本次争议范围，保持现状即可。

---

## 4. 叶片边界层阻抗 rb = 70√(w/u) 与 Campbell & Norman

- 70√(w/u) 用于 SCOPE 的 resistances.m（来源 Wallace & Verhoef 2000，冠层版为 rbc = 70/LAI·√(w/u)，[STEMMUS_SCOPE resistances.m](https://github.com/EcoExtreML/STEMMUS_SCOPE/blob/f2b7d417d0defe24a73bd4c6fe4ac62b63bf5849/src/resistances.m)）。它与 Choudhury & Monteith (1988) 的 a = 0.01 m s^{-1/2}、双面形式 g = 2a√(u/w) 同族（[bigleaf 文档](https://cran.r-project.org/web/packages/bigleaf/refman/bigleaf.html)）。
- 换算：1/rb = 0.0143√(u/w) m s⁻¹ ≈ 0.59√(u/w) mol m⁻² s⁻¹（取 41.6 mol m⁻³）。
- C&N：g_Ha = 1.4 × 0.135√(u/d)，d = 0.72w（C&N 的常用写法是 0.7w，[HESS 补充材料](https://hess.copernicus.org/preprints/hess-2020-549/hess-2020-549-supplement.pdf)），这是**单面**值。单面约为 0.223√(u/w) mol，对应 r ≈ 187√(w/u) s/m；**双面合计**约 0.446√(u/w)，对应 r ≈ 93√(w/u)。Bonan 的单面式 r_b = 200√(d/u)（[Bonan Ch.7](http://www.cgd.ucar.edu/tss/aboutus/staff/bonan/ecoclim/1sted/Chapter07.pdf)）换成双面约为 85√(w/u)。
- **结论**：70 式对应的是双面合计阻抗，导度比 C&N 或 Bonan 的双面值大 25–33%，在室外湍流增强因子的文献离散范围（1–2.5）之内。**引擎都用 70 式的话不用改**。只需确认两点：(1) 感热按 H = ρc_p(T_L − T_a)/rb 计（按单面叶面积），不要再 ×2；(2) u 用叶片处的冠层内局地风。示例：w = 0.05 m、u = 1 m/s 时，70 式等效 h ≈ 77 W m⁻² K⁻¹（双面），C&N 双面约为 58。

---

## 5. 待核清单（落地前请查原文）
1. Jürges 粗糙面系数 6.2/4.26 与 7.52v^0.78；Rowley 1930 截距的辐射占比（原文 ASHVE Trans. 36:429）。
2. Masson 2000（BLM 94:357）中 U_top 公式与 z0_town = h/10 的原式号。
3. Kanda 2013 的 λf–λp 回归系数及 z0 修正系数 a1、b1、c1。
4. Yang 2008 中 β = 7.2 的单位与适用的 z0m 下限。
5. SCOPE 中 70 系数的原始推导（Wallace & Verhoef 2000）。
