# 同一物理关系、不同公式或实现方式清单

扫描日期：2026-12-08。源码只读，未改任何文件。典型工况的数值由 [formula_calc.py](formula_calc.py) 算出，按引擎原式逐行搬写。

路径缩写：`E/` = `C:\work\streamstudio\models\engine\`，`P/` = `C:\work\streamstudio\python\`，`R/` = `C:\work\streamstudio\src\renderer\src\`。
引擎记号：**fe** = FacetEB（`shared/physics/*` C++ 与 `faceteb/shader`），**ve** = VoxelEB，**st** = STREAM/PixelEB（`pixeleb`、`shared/imaging`），**hs** = fe 与 ve 共用代码，**py** = Python。
StreamJAX（`P/stream-jax`）用 `variant="fe"/"ve"/"st"` 逐引擎镜像，**镜像本身不算新差异**，但它的 `settings/defaults.toml` 和 `docs/unified-modules.md` 正好记录了差异，这份清单也用它们交叉核对。

分类：**A** 表示同一关系、同一对象却用了不同公式或实现，需要统一。**B** 表示对象不同，或是配置键选择的推荐/备选方法、精度层级，属于有意的方法选项，只列出、不要求统一。

## 一、A 类（需要统一）：22 项

按影响从大到小排列。

| # | 关系 | 适用对象 | 各处公式（文件:行号） | 差异量级（典型工况） | 类 | 建议统一为 |
|---|---|---|---|---|---|---|
| A1 | 冠层阻抗网络的组合方式（SCOPE 的 (LAI+1) 因子） | 植被冠层下的土壤；叶片 | **fe**：叶 `(LAI+1)(rai+rar+rac)+70√(w/uz0)`，土 `(LAI+1)(rai+rar+rac+rws+10)`，见 `E/shared/physics/energyphysics.h:398-408`。**ve**：叶每面 `2(LAI+1)(rai+rar+rac+70/LAI·√(w/uz0))`，土 `(LAI+1)(…+rwcs+rbs)`，见 `E/voxeleb/shader/aeresist.comp:621,652,697`。**st**：地面面积制，叶 `above+70/LAI·√`，土 `above+rws+rbs`，**没有** (LAI+1)，见 `E/pixeleb/energy.cpp:290-297`。镜像在 `P/stream-jax/streamjax/aero/resistance.py:157-160,295-301` | h=1 m、LAI=3、U=3 m/s@15 m、w=5 cm、中性。**土壤阻抗**：fe=ve=380 s/m，st=95 s/m，相差 **4 倍**（=LAI+1）。换算到单位叶面积的**叶阻抗**：fe 165、ve 172、st 129 s/m（−22～−25 %） | A | 统一一种面积约定和 (LAI+1) 处理。推荐 st 的地面面积串联网络（不含 SCOPE 的经验 (LAI+1) 放大）；如果保留 SCOPE，三处一起改 |
| A2 | MOST 稳定度修正是否启用（默认），以及 1/L 的取法 | 所有地表交换 | **st** 始终用 MOST，1/L 按像元场景平均 H 迭代并加括号回退，见 `E/pixeleb/energy.cpp:105-147,770-` 。**fe** 引擎缺省中性（`stabilityCorrection=false`，`E/shared/physics/facetrtcore.cpp:6032`；`E/shared/io/fileio_json.cpp:293`），开启时按柱平均 H 计算，见 `energyphysics.h:459-463`。**ve** 引擎缺省中性（`E/shared/histream/structs.h:392`），但 GUI 新建工程缺省开 MOST（`R/project-schema.js:1052`），开启时用域平均 H 和地面柱平均 u*，见 `E/voxeleb/voxeleb.cpp:1255`。**ve 中性管线**另有一套 legacy ψ（|L|≥500 视为中性，粗糙子层用 phstar；冠内 kh 用不含稳定度的 kh0），见 `aeresist.comp:98-166,602-610` | 午间不稳定时，中性与 MOST 的 ra 常差 30–60 %（ζ=−1 时 ψh≈1.9，ln(z/z0)≈7.3）。同一组气象、同一植被，fe/ve 缺省结果与 st 不可比 | A | 统一为三个引擎缺省都开 MOST（st 已经如此）；legacy 中性管线只留作兼容开关 |
| A3 | ψ 的 ζ 适用范围与限幅 | 同上 | **fe/ve-MOST**：ζ 夹到 [−5, 1]，见 `energyphysics.h:316-330`、`E/voxeleb/shader/fluid_coupling.glsl:356-376`。**st**：不稳定侧不限幅（只给 `1−16ζ` 设下限 1e-8），稳定侧用 `−5·z·min(1/L, 1/z_ref)`，见 `energy.cpp:113,121,124`。**ve-legacy**：\|L\|≥500 时取 0，见 `aeresist.comp:108,115` | ζ=−10 时，st ψm=2.60，fe 夹到 −5 得 2.07；ψm 差 0.53，相当于 u* 差约 7 % | A | 统一为一个函数和一种限幅（建议 ζ∈[−5, 1]） |
| A4 | 粗糙子层阻抗 rar 和冠顶 Kh 的稳定度处理 | 植被冠层 | **fe/ve-MOST**：对 [h, min(z, zr)] 用 8 点中点法积分 φH，`kh=κu*(zr−d)/φH`，见 `energyphysics.h:380-386`、`aeresist.comp:545-569`。**st**：用 Garratt/SCOPE 的 phstar 差 `(zr−h)/(zr−d)−φ*(zr)+φ*(h)`，kh 另乘 √(1−16ζ) 或除以 (1+5ζ)，见 `energy.cpp:270-285`。**ve-legacy**：phstar，kh 用 kh0，见 `aeresist.comp:581-610` | 中性时三者相同；不稳定 ζ=−1 时 rar 相差约 10–20 %（形式不同，未逐点算） | A | 统一为 φH 积分（与 MOST 一致） |
| A5 | 低风或对流时的交换增强（自由对流与阵风 w*） | 地面；所有组分 | **fe/ve**：只对地面加 Kondo–Ishida 自由对流 `g=0.0025x(x²+1)^(-1/3)`，中性时并联、MOST 时取较大者，见 `energyphysics.h:429-453`、`E/faceteb/shader/energy_math.glsl:252-259`。**st**：所有组分用 Deardorff `w*=(g·1000·H/ρcpT)^(1/3)`，以 `hypot(U, w*)` 并入风速，见 `energy.cpp:228-233`、`E/pixeleb/urban_energy.cpp:484-486`。**fe/ve 城市街谷**：Masson 街谷 `w*=(g/T·Q0·h)^(1/3)`，见 `E/shared/physics/urban_aerodynamics.h:56-66`。最小风速三处都是 0.05 m/s，一致 | H=300 W/m² 时，st 的 w*=2.04 m/s；街谷（h=15 m）w*=0.50 m/s；Kondo–Ishida 在 ΔT=12 K 时 g=0.0057 m/s（6.6 W m⁻² K⁻¹）。U=1 m/s 时 st 的有效风速是 2.27 m/s（ra 降为 1/2.3），fe 只有地面受影响 | A | 统一一套（建议 MOST 加 Deardorff w*，zi 作参数；街谷保留 Masson 作为城市子模型） |
| A6 | 晴空向下长波回退（缺测 L↓） | 能量平衡强迫 | **fe**：`σ·T_sky⁴`，T_sky 取固定 250 K，见 `E/shared/physics/facetrtcore.cpp:7501-7503`。**st 强迫**：Brutsaert `1.24(e/T)^(1/7)σTa⁴`，见 `E/pixeleb/forcing/forcing_metadata.cpp:757-762`、`forcing_resample.cpp:265-269`。**st 成像（RT）**：Swinbank `5.31e-13·T⁶`，T 取阴影组分温度，见 `E/shared/imaging/thermal_view.cpp:343-347`、`image.cpp:1243-1253`。**ve**：必须给 Rli，没有回退，见 `E/voxeleb/cpu_voxeleb.cpp:79` | Ta=293 K、e=15 hPa：Brutsaert 340、Swinbank 337 W/m²，**fe 回退只有 221 W/m²（少约 119 W/m²）** | A | 统一为 Brutsaert（有 e 时），没有 e 时用 Swinbank；fe 删掉 250 K 常数回退 |
| A7 | 热红外成像中被反射的天空辐亮度 | 热红外图像、亮温 | **facetRT**：各向同性 `Planck(T_sky=250 K)`，与能量平衡用的 meteo L↓ 不一致，见 `facetrtcore.cpp:9472-9477`。**ve/voxelRT 天空像元**：程序化天空 `T_sky+8(1−cosθ)+22·云量`，见 `E/shared/shader/histream/functions.glsl:94-100`、`E/voxeleb/shader/voxelrad_image.comp:296`。**ve 表面反射**：`(Rli/σ)^¼`，见 `cpu_voxeleb.cpp:484`、`voxelrad_image.comp:202-208`。**st**：`(L↓/σ)^¼`，RT 模式用 Swinbank 估算，见 `thermal_view.cpp:312-316`。**hs LUT 回退**：天顶发射率 0.72 再按 cosθ 插值，见 `E/shared/physics/atmosphere_lut.h:416-437` | 在 L↓≈340 W/m² 时，(L↓/σ)^¼≈278 K，比 250 K 高 28 K；以 ε=0.97 估算，亮温差约 0.5–0.8 K | A | 统一为由 L↓ 推出等效天空温度（与能量平衡一致）；角度分布作为可选项 |
| A8 | BSM 湿土反射率 | 土壤光学 | **hs**：旧闭式 `rdry·e^−μ + Rw(1−e^−μ) + Radd(e^{twμ}−1)e^−μ`（单程 tw，Radd 不含 tw，不截断，不设上限），见 `E/shared/histream/compo.cpp:499-515`。**st**：SCOPE soilwat，k=1..6 层水膜 Poisson 混合，tw 为双程，SMC 夹到 [0.05, 0.55]，见 `E/shared/imaging/physics/optics.cpp:87-105`。镜像在 `P/stream-jax/streamjax/optics/soil.py:54-86` | B=0.5、θ=0.30：860 nm 一致；1650 nm 时 hs 高 **+7 %**；2200 nm 时 hs 高 **+16 %**（θ=0.45 时 +28 %） | A | 统一为 st 的 soilwat（st 注释已说明旧式 SWIR 偏高 10–20 %） |
| A9 | Ball–Berry 中的湿度定义（以及 Cs） | 叶片气孔 | **fe/ve**：叶面水汽压 `hs=ea+(es−ea)·rb/(rb+rs)`，RH=hs/es(Tl)，见 `energy_math.glsl:221-224,128`、`E/voxeleb/shader/biochemical.comp:375-377,136`；ve 的 Cs 取局地或叶面 CO2（`biochemical.comp:308,342`）。**st**：RH=ea/es(Tl)，Cs=Ca，见 `energy.cpp:399-403` | Tl=30 °C、ea=15 hPa、rb=50、rs=150、m=8：fe/ve 的 RH=0.52，Ci/Cs=0.61；st 的 RH=0.35，Ci/Cs=0.43。**st 的 gs 明显偏小** | A | 统一为叶面湿度（Ball–Berry 原义）；st 补上与 rs 的耦合 |
| A10 | Ball–Berry 截距 g0 的处理 | 叶片气孔 | **fe**：g0>0 时对 Ci 二分（最多 24 次），`gs=g0+m·RH·A/Cs`，见 `energy_math.glsl:139-152`。**ve**：Ci 直接取 Cs(1−1.6/(mRH))，g0 并联，见 `biochemical.comp:136-164`。**st**：同样的 Ci 闭式，再取 `gs=max(1.6A/(Cs−Ci), g0)` 作下限，见 `energy.cpp:403,411-413` | 白天 A 较大时差 <5 %；弱光或夜间，st 取 g0 下限，fe/ve 取 g0+项，相差可达 2 倍 | A | 统一为 fe 的自洽二分（或者统一为并联），三处一致 |
| A11 | 土壤表面阻抗随含水量的关系 | 裸土蒸发 | **fe**：材质 rss 常数（缺省 200），见 `E/shared/io/fileio_json.cpp:799`。**ve**：`rss·θref/θ`，见 `fluid_coupling.glsl:64-74`。**st**：常数或 Sellers `exp(8.206−4.255·θ/θs)`，2026-12-03 起缺省为 Sellers，见 `energy.cpp:417-426`、`P/stream-jax/streamjax/io/stream_project.py:226-232`。**fe/ve** 另有干土截断：θ<0.03 时 LE=0，见 `facetrtcore.cpp:7974`、`E/voxeleb/shader/evapo.comp:202`；st 没有 | θs=0.45、θref=0.25。θ=0.10：fe 200、ve 500、st 1424 s/m；θ=0.30：fe 200、ve 167、st 215 s/m | A | 统一为 Sellers 型（带 θs），干土截断要么统一保留，要么统一删掉 |
| A12 | 凝露（负潜热） | 所有蒸发面 | **fe**：亏缺 `max(0, es−e)`，不允许凝露，见 `energy_math.glsl:76`、`facetrtcore.cpp:1531-1560`。**ve/st**：带符号，允许凝露，见 `E/voxeleb/shader/evapo.comp:171`、`energy.cpp:489-494`；镜像在 `P/stream-jax/streamjax/flux/latent.py:46,86,107` | 晴夜 LE 约 −5 至 −30 W/m²，fe 记为 0 | A | 统一允许凝露（气孔阻抗在凝露时应旁路） |
| A13 | 裸地热量粗糙度 kB⁻¹ 与裸地参考几何 | 裸地或稀疏植被 | **st**：`z0h=z0·e^{−kB}`，kB 缺省 2.3（地类可改），见 `energy.cpp:167-178`、`E/pixeleb/energy.h:42`。**fe**：z0h=z0，z=max(2, zref)−0.01，见 `energyphysics.h:353-358`。**ve**：z0h=z0，d=z0=zr=0.01，raa 无效时取 50，见 `aeresist.comp:484-512`。另外 LAI 过渡也不同：st 用 smoothstep(LAI/0.5)，fe 在 LAI≤0.01 切换，ve 在 hc≤0.01 切换 | U=3 m/s@15 m、z0=1 cm：fe=ve=111 s/m，st=147 s/m（**+32 %**） | A | 三个引擎统一用 `z0h=z0·e^{−kB}`，kB 由地类给出；LAI 过渡统一为 smoothstep |
| A14 | 非叶固体或建筑的对流换热系数 h | 墙、屋顶、路面、物体 | **fe**：`(5.8+4.1√U)·scale`（2 面或 1 面），U 取参考高度风速，见 `E/faceteb/shader/energy.comp:140`、`facetrtcore.cpp:7506-7507,7540,7552`。**ve**：`8.3+4.1U`，U=max(uh, 0.5·u_local)，见 `aeresist.comp:671-673`、`fluid_coupling.glsl:223`。**fe/ve 街谷**：TEB/Rowley `11.8+4.2√(Ucan²+(u*+w*)²)`，见 `urban_aerodynamics.h:48,65`、`facetrtcore.cpp:7696-7713`、`E/voxeleb/command.cpp:689,811`。**st 城市**：整体阻抗 `bulk(z0=0.05√(WL), kB)+rbs`，屋顶 `bulk(z−d, 0.1h)+rbs`，见 `urban_energy.cpp:508-512` | U=1/3/6 m/s 时 h 分别为：fe 9.9/12.9/15.8；ve 12.4/20.6/32.9；TEB 16.0/24.4/37.0 W m⁻² K⁻¹。U=3 时 **ve 与 TEB 比 fe 高 60–90 %** | A | 开放墙面和屋顶统一用一个式子（建议 TEB/Rowley 加明确的风速定义）；st 城市也改为 h-系数形式 |
| A15 | 城市位移高度 d、粗糙度 z0、街谷风 | 城市冠层 | **st**：Macdonald `d=(1+4^{−λp}(λp−1))h`，z0=0.1h；Ucan 取 roof 风×(2/π)e^{−h/4W}（log 比值相消），见 `urban_energy.cpp:492-504`。**fe/ve 街谷**：Masson，屋顶以下位移 h/3（即 d=2h/3），z0=min(h/10, 5)，见 `urban_aerodynamics.h:39-46`；镜像在 `P/stream-jax/streamjax/aero/urban_canyon.py:57-65`。**ve 城市气动条目**：d=2h/3，z0=max(h/10, 0.01)，zr=2h，见 `aeresist.comp:420-422`；镜像在 `P/stream-jax/streamjax/aero/voxel.py:129-130`。**st 行道树风速**：Ucan·e^{−0.5LAI}（其他地方用 n=cd·LAI/2κ²），见 `urban_energy.cpp:515`。Python 没有 st 城市（Macdonald）的镜像 | h=15、W=15、λp=0.3、zref=30：d 为 8.07（Macdonald）对 10.0；U_roof/U_ref 为 0.570 对 0.465（**+23 %**） | A | 统一一种 d/z0 参数化（建议 Macdonald，它显式依赖 λp），Masson 的 Ucan 公式共用 |
| A16 | 土壤导热率和热容随含水量的变化 | 土壤 | **st**：选项 `moisture` 时用 Johansen（k 和 C 都随 θ 变），见 `energy.cpp:699-715`、`E/pixeleb/pixeleb.cpp:250`。**ve**：只有土柱热容 `+4.195e6(θ−θref)`，k 不变，见 `E/shared/shader/histream/functions.glsl:1821-1835`。**fe**：k、C 都是常数 | θ 从 0.1 变到 0.3 时，Johansen 的 k 约 0.6→1.4 W m⁻¹ K⁻¹（热惯量约 ×1.8）；fe 不变，ve 只变 C | A | 统一为 Johansen（或者三处都用常数），作为同一个选项 |
| A17 | 土柱离散与下边界（“深层”方法） | 土壤 G | **fe 方法 2**：12 层，到 3 m，下边界 Dirichlet，见 `energyphysics.h:73,125-144`。**ve 方法 2**：8 个节点，到 1 m，Dirichlet（Tsoil），见 `functions.glsl:1826-1847`。**st `depth`**：1 cm 起按 1.3 倍加厚，到 2 m，零通量，见 `E/pixeleb/heat_conduction.cpp:25-49`。半无限历史法也不同：fe/ve 方法 1 用 8 个显式节点加 12 个指数模态（最慢 10 年），见 `functions.glsl:1922`；st `surface` 用 7 h 窗口，见 `heat_conduction.cpp:29` | 日循环振幅相差约 5 %；多日起转后，下边界取 Dirichlet 还是零通量会导致约 1 K 量级的漂移差（未逐点算） | A | 统一网格和下边界（建议用 fe 的 12 层到 3 m）；半无限历史统一为“显式节点加模态” |
| A18 | 墙体或屋顶导热的室内边界 | 建筑围护 | **fe**：Robin 边界，h_in=8 W m⁻² K⁻¹，单元按非均匀比例划分，见 `energyphysics.h:183-311`、`P/stream-jax/streamjax/storage/wall.py`。**st 城市**：均匀层，室内为 Dirichlet `T=indoor`，见 `urban_energy.cpp:525-534` | 墙体（λ=1.5，0.3 m）的内表面热流：Dirichlet 比 Robin 大约 1.5–2 倍（1/h_in 相当于额外 0.125 m²K/W 热阻） | A | 统一为 Robin（加 h_in） |
| A19 | 水面温度与蒸发 | 开阔水体 | **fe**：混合层能量平衡，ra=ρcp/(5.8+4.1√U)，见 `facetrtcore.cpp:7853-7856`。**ve**：混合层，ra 走裸地对数廓线（与土壤同一分支），见 `aeresist.comp:333-342,484-514`。**st**：不算能量平衡，直接用 ERA5 skt，见 `E/pixeleb/pixeleb.cpp:757-763` | U=3 时 ra 分别为 fe 91、ve 111 s/m；st 的水温完全由再分析给定 | A | 统一 ra 的取法；st 是否也解水体能量平衡另行决定（可列为 B 选项） |
| A20 | 太阳位置的细节 | 所有引擎 | **fe/ve**：SPA，ΔT 用多项式（2026 年约 75.4 s），按气象 p、T 做折射修正，海拔固定 100 m，见 `facetrtcore.cpp:6240-6257`、`E/shared/geometry/geometry.cpp:811-818`、`E/shared/histream/utils.cpp:689-721`。**st**：SPA，ΔT=69 s，不做折射（p=0），海拔用 DEM，见 `E/shared/imaging/thermal_view.cpp:35-47`。**st 强迫插值**：NOAA 级数，见 `E/pixeleb/forcing/pixel_forcing.cpp:44-64`。SPA 源码有两份：`E/thirdparty/histream/src/spa.cpp` 和 `E/shared/imaging/physics/spa.cpp` | 太阳高度角 1°/5°/10° 时，折射差 0.36°/0.16°/0.09°；ΔT 差 6 s，可忽略 | A（小） | 统一 ΔT 函数和折射开关（建议都用几何位置或都做折射）；海拔取 DEM；SPA 只保留一份 |
| A21 | 方向热辐射的多次散射 | 均匀冠层热红外（成像与反演） | **st 引擎**：hom3 三节点辐射度，见 `thermal_view.cpp:56-60`、`E/shared/imaging/physics/canopy.cpp`、`radiosity.cpp`；镜像在 `P/stream-jax/streamjax/obs/thermal.py`。**py LSCT 反演**：TiRT 解析式（α 查表，M=exp(−0.825·LAI)），见 `P/stream-inv/streaminv/rt/scatter.py:6-33`、`gap.py:24-34`、`hom.py:20-35`。组分比例和热点两边都按 TiRT 实现 | 未做数值对比。两者都是 ε 的二阶小量（约 0.005–0.015），但会造成反演正演与成像正演不自洽 | A | 统一为 hom3（stream-jax 已有可微版本），stream-inv 改为调用它 |
| A22 | stream-growth 中的大气基础量：饱和水汽压、赤纬、日地距离 | 作物、森林生长模型 | **饱和水汽压**：`0.6108·exp(17.27c/(c+237.3))`，见 `P/stream-growth/streamgrowth/atmosphere.py:65`；`6.1078·exp(17.269…)`，见 `weather.py:151`、`threepg.py:109`；引擎为 Tetens `6.107·10^{7.5c/(237.3+c)}`。**赤纬**：Cooper 23.45° 式（`atmosphere.py:41`）、FAO `0.409·sin`（`:58`），引擎为 SPA 或 NOAA。**日地距离**：`1+0.033cos`（`:57`），引擎为 Spencer | 30 °C 时饱和水汽压只差 0.02 %；赤纬在春秋分附近差约 0.4–1.1°（日长差约 2–4 min）；日地距离差约 0.1 % | A（微） | 饱和水汽压改为共用 Tetens 函数；赤纬改用 NOAA 级数（与 st 一致）。FAO-56 的 ET0 整体见 B9 |

## 二、B 类（有意的方法选项、不同对象或精度层级）：12 项

| # | 关系 | 适用对象 | 各处公式（文件:行号） | 差异量级 | 类 | 说明 |
|---|---|---|---|---|---|---|
| B1 | 对流换热：枝干/圆柱、叶片、墙 | 不同对象 | **ve 枝干**：`scale·(18+8U)`，见 `aeresist.comp:679-680`。**叶片**：边界层 70√(w/u)。**墙**：见 A14 | U=3 时 42 W m⁻² K⁻¹ 对墙 13–24 | B | 对象不同，合理；但“墙”这一类本身应统一（A14） |
| B2 | 光合模型：Collatz 与 Farquhar/MD12 | 叶片 | 配置键 `vegetationTemperatureMethod` 0/1。fe 见 `energy_math.glsl:104-217`、`E/shared/physics/leafbiochemistry.h`；ve 见 `biochemical.comp` 与 `biochemical_m12.comp`；st 只有 Collatz（`energy.cpp:347`） | — | B | 有意的选项。气孔导度都是 Ball–Berry，没有 Medlyn 或 Leuning |
| B3 | 土壤热通量方法 | 土壤 | st：`direct`（0.35Rn）/`surface`/`depth`，见 `E/shared/imaging/config.cpp:728-732`；fe/ve：`soilTemperatureMethod` 0/1/2，见 `fileio_json.cpp:799`、`facetrtcore.cpp:7987-7990`。缺省值不同：st 为 surface，fe/ve 引擎为 1，GUI 新工程为 2（`R/project-schema.js:1053`） | — | B | 选项本身合理；同名方法的实现差异见 A17，建议统一缺省值 |
| B4 | 短波直散拆分 | 强迫 | Erbs、Spencer、1367 已统一（`E/shared/physics/shortwave_split.h`、`E/pixeleb/shortwave.cpp`）。fixed 与 erbs 是选项：st 缺省 fixed 0.2，GUI 新 EB 工程缺省 erbs（`R/project-schema.js:979-981`）。DNI 的 Meinel+Kasten–Young 上限只有 st 开（`shortwave.cpp:49-56`，hs 中 `dni_limit=false`） | — | B | 建议统一缺省值；DNI 上限可列为共用选项 |
| B5 | 晴空短波模型 | RT 缺省照明与 DNI 上限 | RT 的 GHI 缺省用 Haurwitz `1098cosZ·e^{−0.057/cosZ}`（`facetrtcore.cpp:235-241`、`E/shared/shader/histream/mwir_solar.glsl:76-84`）；st 用 Meinel 求 DNI 上限；天空辐亮度用 LUT 经验质量 1/cosθ（`atmosphere_lut.h:396-406`） | SZA=30° 时 Haurwitz GHI=889 W/m² | B | 用途不同 |
| B6 | 冠层辐射传输与多次散射 | 不同场景表示 | st：hom3 均匀冠层；ve：体元 RT 加 p 理论再碰撞（`P/stream-jax/settings/defaults.toml:597-600`）；fe：面元辐射度 | — | B | 几何表示不同，属于精度层级 |
| B7 | 叶倾角分布 | 冠层 | st 与 py-TiRT：球面分布，G=0.5（`canopy.cpp:29`、`P/stream-inv/streaminv/rt/gap.py:10`）；ve：13 类 LIDF，退化时取常数 G（`E/shared/shader/histream/lidf_common.h`）；fe：显式面元 | — | B | 精度层级 |
| B8 | 水面 BRDF | 水体 | Lambert 或 Fresnel+Cox–Munk（`brdfModel`）；斜率方差 0.003+0.00512U（`E/shared/shader/histream/surface_brdf.glsl:51-55`、`water_brdf.glsl:50-53`，VoxelRT 固定 U=2） | — | B | 选项 |
| B9 | FAO-56 参考蒸散 | 作物模型 | λ 取 2.45（0.408），γ=0.000665P，Rnl 用 FAO 式，见 `P/stream-growth/streamgrowth/atmosphere.py:68-87`；3-PG 用 Penman 简式（`threepg.py:351-355`） | 30 °C 时 λ 比引擎 λ(T)=2.43 高约 0.8 % | B | 标准化参考方法，有意保留 |
| B10 | 局部空气闭合（流体耦合） | ve 植被或土壤体元 | 叶片每面 `max(1, 140√(w/u))`，土壤 `ln²(h/0.01)/(κ²u)`，见 `aeresist.comp:346-361` | — | B | 由 `localExchange` 选择 |
| B11 | ve 的 legacy 中性 ψ 管线 | 兼容旧工程 | `aeresist.comp:90-169`（文件头写明为逐位兼容保留） | — | B | 兼容开关；缺省值问题见 A2 |
| B12 | Planck 与亮温 | 热红外 | 全部用单色等效波长（缺省 10.5 µm），没有一处做波段积分。CODATA 2018 常数已统一，但实现有 7 份：`E/shared/imaging/physics/brightness.h:38`、`atmosphere_lut.h:298-324`、`E/voxeleb/voxeleb.cpp:59`、`functions.glsl:382-412`、`E/shared/shader/stream/thermal_observation.comp:21`、`P/stream-core/streamcore/radiometry.py`、`P/stream-jax/streamjax/obs/planck.py` | 公式一致 | B（一致） | 建议以后需要时再加 SRF 积分选项；重复实现存在漂移风险 |

## 三、已核实一致的项（不用处理）

- **饱和水汽压及斜率**：三引擎、着色器和 stream-jax 都用 Tetens 6.107/7.5/237.3，斜率用精确 ln10（`energy.cpp:33-84`、`energy_math.glsl:67-70`、`facetrtcore.cpp:1531-1546`、`functions.glsl:188-205`、`fluid_coupling.glsl:38-42`、`E/shared/physics/terrain_environment.h:61-65`、`forcing_metadata.cpp:732-741`）。冰面都没有另用公式（`pixeleb.cpp:233` 已登记为 DEFERRED）。fe 对 c 限幅，st 不限幅，只影响 175–380 K 以外。
- **其他常数与基础公式**：L(T)=2.501−0.002361c；湿空气密度用虚温式；cp=1004；κ=0.4；g=9.80665；比湿用 ε·e/p。
- **稳定度函数的系数**：16/5/π/2（Paulson 加线性稳定段）各处相同；差别只在限幅和开关（见 A2、A3）。ve 的 PID2 已改为精确 π/2。
- **Raupach 位移与粗糙度**：d、z0、G1=max(3.3,(cs+cr·LAI/2)^−½)、n=cd·LAI/2κ²、zr=2.5h、cd=0.2 三引擎相同。
- **土壤热红外发射率随含水量**：`E/shared/imaging/physics/soil_emissivity.h` 和 `E/shared/physics/soil_tir_emissivity.h` 是同式的两份拷贝（权重 1−e^{−(θ−0.05)/0.25}，增益 0.03，上限 0.995）。
- **叶片光学**：PROSPECT 只有一份实现（`E/shared/optics/leaf_optics.cpp`，参数为 Cab、Cw、Cdm、Cs、N），st 和 hs 都调用它；LIBERTY 也只有一份（`E/shared/optics/liberty.cpp`，py 为镜像）。
- **直散拆分**：Erbs 分段系数、Spencer 日地距离、1367 W/m²、太阳高度 <1° 全漫射，hs 与 st 相同。

## 四、重复实现（公式相同，有漂移风险）

- SPA 有两份：`E/thirdparty/histream/src/spa.cpp`、`E/shared/imaging/physics/spa.cpp`。
- `E/pixeleb/urban_energy.cpp:220-250` 自带一份 `Stability`/`bulkResistance`，与 `energy.cpp:105-178` 同式但独立维护。
- Planck 有 7 份（见 B12）；土壤 TIR 发射率有 2 份（见第三节）。

## 五、顺带发现的残留参数差异（不属于公式差异）

- 水的体积热容有三个值：4.186e6（`fileio_json.cpp:787`）、4.18e6（st Johansen，`energy.cpp:715`）、4.195e6（ve 土柱，`functions.glsl:1832`）。
- Hapke 热红外粗糙度：fe/ve 为 1.5，st 为 1.0（`P/stream-jax/settings/defaults.toml:293,614,799`）。
- SPA 海拔：fe/ve 固定 100 m（`geometry.cpp:818` 已登记为 DEFERRED），st 用 DEM。

## 六、建议的统一优先顺序

1. **A1、A2、A3、A13**：阻抗网络、MOST 开关、kB⁻¹，决定显热和潜热的量级。土壤阻抗最多差 4 倍，裸地 ra 差 32 %。
2. **A6、A7**：长波回退与反射天空。fe 回退少约 119 W/m²；成像亮温差约 0.5–0.8 K。
3. **A8**：BSM。SWIR 湿土高 7–28 %，直接影响土壤水反演。
4. **A9、A10、A11、A12**：气孔与土壤蒸发，决定 LE 的日变化和干湿响应。
5. **A14、A15、A18**：城市交换。h 差 60–90 %，屋顶风差 23 %。
6. 其余：A4、A5、A16、A17、A19、A20、A21、A22。
