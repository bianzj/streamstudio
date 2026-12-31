# Stream Studio｜Facet、Voxel、Pixel 功能与实现对照

**选型**：关心单个物面的朝向、遮挡和温度，选 Facet；关心大场景内部传播、冠层结构或逐列水分，选 Voxel；关心按地理网格推演区域影像或同化，选 Pixel。已知温度选 RT，需要气象驱动求温选 EB。独立的 RayTracing 是第七个求解器，不是这三族的别名。

**判读**：同源＝共用实现或同一协议生成；同式＝共享物理关系，存在不同语言或精度的实现；同目标＝功能相似但离散、输入或计算路径不同；专用＝条件或能力并非三方都具备。方法数只数本行列明的路径，不把 CPU/GPU、旧键拼写或参数组合重复算作科学方法。相同判据不意味着三种模型数值应逐位相等。

## 1　功能、算法与共享边界

| 环节 | 功能 | Facet 面元 | Voxel 体元 | Pixel 像元 | 关系 | 做法与统一边界 | 依据 |
|---|---|---|---|---|---|---|---|
| 入口 | 求解模式 | facetrt / faceteb | voxelrt / voxeleb | pixelrt / pixeleb | 同源 | 2 类任务 × 3 族；按 family、physics、domain 路由，旧名由协议生成 | [协议](../protocol/engine.json) |
| 入口 | 配置段选择 | 按模式取三维 configuration | 同面元；反演先校验族 | 旧清单 rt / eb 补像元前缀 | 同源 | 1 套服务端规则；同模式多别名按文档顺序取首个有效对象，与原生端一致 | [工程读写](../server/engine-project.mjs) |
| 入口 | 数据组织 | OBJ 三角面、位置、材质 | 场景体元化，或直接给逐列场 | GeoTIFF、常量和地类表 | 同目标 | 3 种输入适配；共用外壳，内部字段不可直接互换 | [多尺度桥接](../tools/run-multiscale-rt.mjs) |
| 空间 | 状态与面积 | 面元正反两侧分别参与交换 | 稀疏格、叶面积密度和柱内分布 | 地面面积上的土壤与冠层分量 | 同目标 | 3 种离散；总量比较前明确双侧、单侧叶面积和地面面积的换算 | [面积约定](../python/stream-jax/docs/unified-modules.md) |
| 空间 | 冠层结构 | 显式叶片、枝干及其法向 | 浑浊介质，叶倾角与方向聚集 | 均质、垄行、离散树冠 | 同目标 | 3 类几何表示；共享 LAI 等物理含义，不直接复制状态向量 | [冠层](../models/engine/shared/imaging/physics/structured_canopy.cpp) |
| 空间 | 地形与城市 | 建筑和地表实际三角片 | 离散地面、实体和植被混合格 | 坡面、DEM 面元、统计锥及城市组合 | 同目标 | 3 类遮挡表示；显式几何和统计闭合保留独立 | [统计锥](../models/engine/shared/imaging/physics/terrain_cones.cpp) |
| 观测 | 太阳和观测方向 | 太阳角与逐视角投影 | 相同太阳几何可复用传播 | UTC、经纬度与 SPA，逐像元视角 | 同目标 | 三尺度工具可同步 Pixel 太阳角或保留三维设置；多视角对照取首角并提示 | [三尺度运行](../tools/run-multiscale-rt.mjs) |
| 观测 | 波长单位与光热界限 | TIFF 标签、天空和查表先转 nm | 观测映射统一换算 | 对照前拆为光学和热波段 | 同源 | 1 个 JS 入口；0 < λ ≤ 50 视为 µm，换算后 ≤ 2500 nm 为光学。实际可用范围另检 | [波段规则](../src/renderer/src/param-defaults.js) |
| 辐射 | 温度已知的 RT | 面元材料和亮阴温度 | 材质或逐列组分温度 | 阳土、阴土、阳叶、阴叶，常数或栅格 | 同目标 | 3 种适配；RT 不应自动启动 EB。Pixel 输入四分量不代表一片叶的两面 | [像元输入](../models/engine/pixelrt/pixelrtio.cpp) |
| 辐射 | 直射与可见性 | 光栅 A-buffer 或硬件 ray query | 稀疏格射线积分和太阳透过率 | 统计空隙率、方向可见比例 | 同目标 | 面元有 2 条采样路径，现共用建边；不能以统计透过率替代精确遮挡 | [建边](../models/engine/shared/shader/histream/facet_visibility_edges.glsl) |
| 辐射 | 多次散射 | 互易边表转 CSR，Jacobi 迭代 | 按碰撞阶数沿离散方向传播 | 组分辐射度或解析方向闭合 | 同目标 | 3 种传播算子；统一输入物理量，不统一矩阵形状、步数与收敛量 | [面元求解](../models/engine/shared/shader/histream/facet_radiosity.glsl) |
| 辐射 | 叶片与土壤光谱 | 材质与波段光学参数 | 逐列含水量选择 BSM 光谱变体 | 叶片参数与土壤参数生成波段表 | 同目标 | 可交换的是反射率、透过率、发射率及其单位；波段索引和缓存维度依几何实现 | [土壤变体](../models/engine/voxeleb/cpu_water_optics.h) |
| 辐射 | 热红外正反变换 | 天空背景、路径辐射与亮温反算 | PSF 聚合在辐亮度域完成 | 影像亮温转辐亮度后再汇总 | 同源 | JS 共用 Planck / 逆 Planck，输入 K 和 µm，输出 W m⁻² sr⁻¹ µm⁻¹；不能直接平均亮温 | [温度算子](../src/renderer/src/param-defaults.js) |
| 辐射 | 气象短波分解 | 气象节点与太阳可见率 | 节点直射、散射进入传播场 | 强迫场与坡面短波准备 | 同源 | fixed / Erbs 两法；三维 erbs 优先用成对实测。统一日地距离、晴空指数与分段式，坡面投影与 DNI 上限另计 | [气象核](../models/engine/shared/shader/stream/pixel_meteo.h) |
| 辐射 | 天空长波 | 天空视因子 × 辐亮度 | 各方向天空贡献 | 组分天空权重与下行长波 | 同式 | 各向同性或角度分布；缺测估算以 Prata 为推荐，Brutsaert 可选，旧值兼容 | [交换公式](../models/engine/shared/physics/unified_exchange.h) |
| 辐射 | 土壤热红外发射率 | 背景模型与材质参数 | 土壤方向响应 | 地类表及像元视角 | 同式 | Hapke 角度响应、常数 2 种；比较前固定发射率及观测角 | [土壤发射率](../models/engine/shared/physics/soil_tir_emissivity.h) |
| 能量 | 强迫时间序列 | 三维气象文件与节点范围 | 节点文件、状态推进与续算 | ERA5 或自定义网格、站点 CSV，插值至过境 | 同目标 | 均以气象驱动，但输入时钟不同；须核对起算时刻、时区和预热历史 | [像元强迫](../models/engine/pixeleb/forcing/pixel_forcing.cpp) |
| 能量 | 未知温度的 EB | 辐射与表面温度交替更新 | 冠层、地面与土柱按节点耦合 | 常规四组分，城市八组分 | 同目标 | 都闭合能量收支，3 种状态组织；保留局部残差和迭代策略 | [像元求解](../models/engine/pixeleb/pixeleb.cpp) |
| 能量 | 大气稳定度 | 面元交换与阻力 | MOST，保留指定 L 的旧输入 | 逐像元稳定度修正 | 同式 | MOST 与中性 2 类；prescribedL 仅兼容特定旧输入，不能宣称三端都有 | [方法解析](../models/engine/shared/io/method_options.h) |
| 能量 | 热粗糙度 | 公式或常数 | 同面元 | 公式或地类常数 | 同式 | 2 种；显式常数上限 25，缺省时三维用 ln 10，像元查地类；比较时填相同显式值 | [参数转换](../src/renderer/src/method-options.js) |
| 能量 | 土壤表面阻抗 | Soil 材料 | Soil 材料及水分反馈 | energy 中的阻抗设置 | 同源 | 2 种：Sellers、constant。共用旧键映射；随水分变化的基准值不能当常数直接放大 | [方法映射](../src/renderer/src/method-options.js) |
| 能量 | 土壤导热与热容 | 材料含水量或常数 | 逐列水分或常数 | 像元水分或常数 | 同源 | 2 种：Johansen、constant；旧 moisture 统一解释为 johansen。仅映射同源，数值内核另有适配 | [方法映射](../src/renderer/src/method-options.js) |
| 能量 | 土壤热通量 | 表面历史或土柱 | 表面历史或逐列土柱 | 表面历史或多层热传导 | 同式 | surface、depth 和旧 direct 共 3 个编码；土柱底边界有零通量与定温，不与方法数相乘 | [土柱](../models/engine/pixeleb/heat_conduction.cpp) |
| 生理 | 叶片光合与气孔 | Collatz / MD12 | Collatz / MD12 | Collatz / CB6F（仅替换 C3 光限制） | 同目标 | 共有 1 种 Collatz，合计 3 种；三维请求 cb6f、像元请求 md12 均告警后回到 Collatz | [三维生化](../models/engine/shared/physics/leafbiochemistry.h)、[像元解析](../models/engine/shared/imaging/config.cpp#L1277) |
| 水文 | 水量收支及反馈 | 不走体元列水量管线 | 降水、截留、入渗、汇流、蒸散，更新光谱 | 以输入或强迫水分驱动，可参与同化 | 专用 | 逐列预报与给定含水量不是同一能力；不可用缺失值冒充零通量 | [列水量](../models/engine/voxeleb/voxel_water_field.cpp) |
| 收敛 | 内循环停止 | 面元残差与等效温差等 | 活跃单元残差、稳定度回退 | 组分解算与稳定度状态 | 同目标 | 各内核先确定本尺度的失败单元；不要把内部迭代容差与运行警告阈值混用 | [面元核心](../models/engine/shared/physics/facetrtcore.cpp) |
| 收敛 | 节点告警 | 失败面元 / 场景面元 | 失败单元 / 活跃单元 | 失败数 / 参与统计单元 | 同源 | 同一 robust 判定；< 1% 通过，≥ 1% 警告，严格超过上限另标记，不因比例超限截断 | [收敛判定](../models/engine/shared/physics/energy_convergence.h) |
| 收敛 | 节点诊断 | 写出比例、阈值、超限标志 | CPU / GPU 均有超限标志 | 日志与摘要新增同名布尔量 | 同源 | `exceedsMaxUnconvergedFraction` 不等于 warning；无有效过境温度也可警告。零分母比例为 0 | [像元诊断](../models/engine/pixeleb/pixelebio.cpp) |
| 执行 | CPU / GPU 选择 | CPU 与 Vulkan，部分路径受设备特性限制 | 原生 CPU 为有限子集；另有 Vulkan | 成像与能量核可分别调度，允许部分 CPU | 同目标 | 统一请求 auto / cpu / gpu；不得把编译能力当作实际执行后端 | [调度](../models/engine/cli/stream_main.cpp) |
| 执行 | 计算精度 | 主机求解与 GPU 阶段按需使用双精度 | 主机与着色器以各自布局计算 | EB 单源核 CPU double / GPU float | 同式 | 比较物理误差、收敛与掩膜；跨精度不能只看散列值 | [像元单源核](../models/engine/shared/shader/stream/pixel_energy.h) |
| 输出 | 过程量与影像 | 面元 JSON / 二进制旁路，投影成像 | 三维过程记录、体元影像与节点诊断 | 保持地理参考的多波段产品和摘要 | 同目标 | 同为影像不代表像元一一对应；固定投影、角度、波段和覆盖域后再比 | [结果读取](../server/facet-result.mjs) |
| 输出 | 有效采样 | 排除非有限值 | 光学零值可代表未覆盖 | 排除非有限值并遵守 NoData | 同源 | 三尺度工具按量分类：光学可屏蔽零、辐亮度须为正、亮温取 (50, 2000) K；不替代各反演的质控 | [有效像元](../tools/run-multiscale-rt.mjs) |
| 反演 | 参数反演 | FacetEB 单独面板；引擎切线或差分 | 体元正向、着色差分或代理校正 | 像元反演也可为三维提供 LAI 初值 | 同目标 | 3 条观测链；主按钮不代表所有反演入口。面元和体元共用可读退出码判据 | [场景反演](../server/scene-retrieval/index.mjs) |
| 反演 | 同化 | 三维工作台未接入 | 三维工作台未接入 | 像元有独立同化及协同配置 | 专用 | 明确能力边界，引导切换到二维；不静默换模型 | [像元同化](../models/engine/shared/imaging/assimilation.cpp) |

## 2　统一的实现与保留的区别

### 2.1　同一类任务按相同的物理顺序计算

调度见 [physical_flow.h](../models/engine/shared/physics/physical_flow.h)。**步骤顺序一致，不要求算法、内部循环、缓存粒度或结果相同。** RT 只使用给定温度；EB 先求温，再按需要观测。短波可以在上游预计算；批内多个视向可以复用同一太阳场。表中列的是生产调用，不是另行运行的校验器。

| 任务与阶段 | 面元 | 体元 | 像元 |
|---|---|---|---|
| RT `runTransfer`：准备照明与光谱 → 传播 → 观测 | [互见图与辐射度](../models/engine/shared/physics/facetrtcore.cpp#L6783) | [CPU 按太阳组](../models/engine/voxelrt/cpu_voxelrt.cpp#L437)、[GPU 按带批](../models/engine/voxelrt/command.cpp#L101) | [光学与热成像](../models/engine/shared/imaging/image.cpp#L2338)，可按像元、波段或 GPU 分块 |
| EB `runEnergyStep`：接收节点强迫与短波 → 耦合求温并终评 → 提交接受状态 | [阳阴通量终评后合并](../models/engine/shared/physics/facetrtcore.cpp#L10171) | [GPU](../models/engine/voxeleb/command.cpp#L540)、[CPU 冠层](../models/engine/voxeleb/cpu_canopy_balance.h#L543)、[CPU 裸土](../models/engine/voxeleb/cpu_soil_energy.cpp#L353) | [四组分](../models/engine/pixeleb/energy.cpp#L223)、[城市八组分](../models/engine/pixeleb/urban_energy.cpp#L614)、[GPU 四组分](../models/engine/pixeleb/pixeleb.cpp#L1733)；[城市 GPU](../models/engine/pixeleb/pixeleb.cpp#L1812)分批求解后由 CPU 提交 |

- [共同能量残差](../models/engine/shared/shader/physical_budget.h)：`R = Rn + Q源 − H − LE − G/储热 − P外取`，各项 W m⁻²，先统一面积；导热或储热对同一热库只计一次。叶片双面换算、冻结融化、水体和光伏仍由相应物理分支处理。
- `couple` 的停止信号不等于收敛。面元、体元即使迭代耗尽仍重评最终温度，像元在[单源能量核](../models/engine/shared/shader/stream/pixel_energy.h)内终评。布尔阶段失败会跳过后续回调；可用但未收敛的状态按各自规则提交并诊断，不等于回滚已完成的整个节点或工程。
- [三尺度 RT 对照工具](../tools/run-multiscale-rt.mjs#L84)才把 `light.direct` 统一解释为水平直射份额 d。面元用 d、像元固定漫射 1−d、体元用 `d/(d+μ·(1−d))`，μ 按体元实际天顶角计算；μ < 0.01 时体元改全散并提示。普通工程原有字段语义不变。
- [像元服务配置](../server/stream/config.mjs#L1190)保留显式地表参数、胁迫作用目标与生态通量开关；[面元缺测](../models/engine/shared/physics/facetrtcore.cpp#L7141)不再把缺湿度误当实测零用于长波填补。输入缺失与物理零需分开核查。

### 2.2　其他共同约定

| 层 | 原先的分歧 | 现在的规则 | 核对入口 |
|---|---|---|---|
| RT 含水量 | 三维 BSM 的体积分数会被对照工具再次除以 100 | 桥接仅传体积分数（典型 0.25 m³/m³），旧三维工程在导入时迁移。摘要记录规范化工程值、桥接值、单位、缺省与迁移标志。光谱限幅另算 | [桥接](../tools/run-multiscale-rt.mjs#L291) |
| 土壤热红外 | 像元成像有局部干端值，反演与同化却只用地类表 | 求温、正演、LST/LSCT 与同化各视角按同一规则取有效干端；`surface.soilEmissivity` 优先于全局覆盖与地类。只统一干端来源，不取消湿度或方向修正 | [读取规则](../models/engine/shared/imaging/physics/soil_emissivity.h#L45)、[热材料](../models/engine/shared/imaging/thermal_view.cpp#L157) |
| 光学反演 | `biochem` 可被当作正演或单参数 LAI | 尚无联合生化求解器，服务和原生入口均明确报错；须显式选择 `lai` 或 `cab` 才运行单参数光学反演 | [服务](../server/stream/config.mjs#L915)、[引擎](../models/engine/shared/imaging/config.cpp#L897) |
| 体元 CPU 冠层 | 未超过最大比例的一般告警可被写成通过 | 同一节点的诊断与退出码判断复用求解判定，叠加状态可疑、保留旧状态等警告；运行中的 I/O 错误优先 | [节点状态](../models/engine/voxeleb/voxeleb.h#L53) |
| 模式协议 | 校验、C++ 与 JS 各自组别名，原生未清理首尾空白 | 一处产生别名集合，统一处理 ASCII 空白、大小写和冲突 | [生成器](../tools/generate-engine-protocol.mjs) |
| 工程读写 | 三维偏爱标准键、像元取首键、序列化取末键，反演硬编码段名 | 统一取首个有效对象；同模式冲突提示，未知扩展保留。体元族校验先于删除临时运行目录 | [服务层](../server/engine-project.mjs) |
| 波长与亮温 | 面元曾将 10.5 µm 标为光学，统计脚本漏识别 10500 nm；多处各写换算代码 | 统一按 2500 nm 分界；[统计脚本](../statistic/scene_statistics.py)遵循显式单位。JS 的 Planck 用 expm1，逆变换用 log1p。场景配置共用构造函数并分别克隆 | [物理常数](../src/renderer/src/param-defaults.js) |
| 物理选项 | 材质与像元各写一份土壤别名表 | 阻抗、热参数共用别名表。无字段时保留各自合法的补值位置 | [兼容设置](../src/renderer/src/method-options.js) |
| 面元着色器 | RT / EB 的 11 对文件重复维护 | 两套入口包含 11 个共享实现；另把两种可见性路径的建边抽为 1 个公共文件。image 原已共享，spectral 与 energy 仍专用 | [共享实现](../models/engine/shared/shader/histream/) |
| 能量收敛 | PixelEB 单独把中止转为警告，节点缺少显式超限字段 | 三族调用同一个稳健分类器；默认上限 50%，超限仍提交并保留警告。保留旧退出码兼容 | [节点判定](../models/engine/shared/physics/energy_convergence.h) |
| 后端与界面 | 能力声明仍称像元 EB 仅 CPU；主入口笼统提示三维反演不可用 | 描述编译能力与 CPU 回退；操作提示区分 FacetEB 独立面板、切换模型、二维同化 | [工作台](../src/renderer/src/main.js) |

## 3　如何核查

- 先固定同一时间、太阳方向、观测角、波段和光谱参数，再统一比较范围。若比较温度，先按波长转换成辐亮度，按有效权重平均后反解亮温；不把非覆盖区当成低温。
- [统一公式库](../models/engine/shared/physics/unified_exchange.h)、[三维着色器](../models/engine/shared/shader/histream/unified_exchange.glsl)、[像元核](../models/engine/shared/shader/stream/pixel_energy.h) 与 [Python 对照](../python/stream-jax/streamjax/physics/unified_exchange.py) 有同式多实现。校验常数和参照向量，不把它们误称为单一源码或全域数值等价。
- 复查入口：`node tools/regression/run.mjs --static-only`；`models/engine/tests/unified/build-check.ps1`；构建后使用 `node tools/regression/run.mjs --cases facetrt,faceteb,urban,crop,pixelrt,modis`。这些检查不覆盖所有传感器、全部边界条件或实测科学精度。
- 注释面向文件职责、模块边界和具名定义（含绑定箭头、方法及局部函数）。不要求为每个匿名表达式单独写注释。同步清单管理的 Python 副本见[独立契约索引](ls4t-python-contracts.md)，第三方依赖、数据、二进制和构建输出不作为自有源码处理。

## 4　历史验证记录（早于第 2.1 节的流程改造）

以下六个算例的结果只对应当时的改动，不能作为当前共享流程的回归证据。本轮检查范围为编译、独立公式和流程检查、配置转换，未运行模型算例。

基准为改动前的 `cb1602dc`，从该提交独立导出并在同机重建。下表每行比较**同一模式改动前后**的结果，不是把面元、体元和像元影像互相比对。旧基线列则是两版分别与仓库既存回归基线比较的结果；本次没有刷新基线。

| 编号工程入口 | 模式 | 产品数 | TIFF 字节一致 | 与旧基线（前 / 后） | 其余差异 |
|---|---|---:|---:|---|---|
| facetrt | FacetRT | 4 | 1 / 1 | 通过 / 通过 | 计时 |
| faceteb | FacetEB | 15 | 3 / 3 | 不符 / 不符 | 计时、时间戳和输入路径 |
| urban | VoxelRT | 4 | 1 / 1 | 不符 / 不符 | 无 |
| crop | VoxelEB | 521 | 47 / 47 | 不符 / 不符 | 47 份散射统计 JSON 的计时和浮点累加差异 |
| pixelrt | PixelRT | 5 | 4 / 4 | 不符 / 不符 | 计时 |
| modis | PixelEB | 9 | 7 / 7 | 不符 / 不符 | 计时、气象包路径，4 个节点新增超限标志，已逐一按比例和上限复算 |

- 6 个引擎进程均正常退出。558 个产品路径一一对应，507 个文件字节一致，包括全部 63 幅 TIFF 及其他非 JSON 文件。两版部署的 52 个 SPIR-V 文件也逐字节相同。
- `crop` 的 `absorbedShortwave`、`absorbedPar`、`transmittanceResidual` 和 `thresholdResidualSum` 最终复测最大相对差为 4.555 × 10⁻⁷，原版自身重复计算为 4.004 × 10⁻⁷。相对差以第一份原版结果绝对值为分母，下限 10⁻²⁰。[散射统计](../models/engine/voxeleb/shader/scatter_stats.glsl)采用浮点原子加法，累加顺序可能不同；这些结果不构成所有场景的误差上界。
- 其他检查：前端与原生 Release 构建、18 项单元检查、统一公式库 70 个函数的 535 组向量（596 个值，最大相对差 0）。未做全量科学回归；既有基线差异、经验参数标定和外部资料出处需要独立核实。
