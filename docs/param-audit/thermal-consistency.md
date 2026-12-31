# 主引擎一致性审查表：水热、气孔和城市边界

2027-01-01 · 新工程 JSON · 主引擎 Release · 仅定向验收。对应[参数口径](canonical.md)。本表不覆盖旧工程迁移、JAX、神经代理、反演或同化。下述数值用于检验实现，不是对观测精度的评价。

## 过程与验收

| 过程 | 应用规则及共用实现 | 证据与状态 |
|---|---|---|
| 水柱与栅格 | 启用水柱：显式 θs > 背景土壤 θs > 0.45；初值不能先按背景截断。关闭时按材质限幅。过程图按冻结工程读取。 | **已修复**。001 背景 0.40、水柱 0.60、栅格 0.52，体元 CPU/GPU 均应用 0.52，初储水 1258.40 mm。关闭水柱，0.04 按 0.03 限幅。显式/继承对照 254 个诊断值与产品栅格相同。 |
| 根区胁迫与气孔 | β 与材质胁迫分开；零斜率时不再由 Ci 下限反抬导度。保留不同光合模型。 | **已修复**。像元核检查 `m=0`、`g0=0/0.01`，总同化为零、净同化为负。体元完全干旱时阴叶阻抗 625000 s/m，湿润时约 3345 s/m。 |
| 17 层土温 | 面元及体元 `depth` 共用 [soil_temperature_profile.h](../../models/engine/shared/io/soil_temperature_profile.h)。深度 m、温度 K，层中心插值，不改表温；仅冷启动使用。体元 CPU 将显式初温纳入断点指纹。 | **已修复**。001 浅层 280/305 K：裸土 CPU 亮温 297.217/311.032 K、GPU 297.214/311.003 K；冠层 CPU 298.196/307.267 K、GPU 298.196/307.267 K。 |
| 土柱守恒和底边界 | 像元用层底节点，表面另有半层储热；面元与体元用单元中心，表面和固定底温各经半层热阻。两种离散不等价，分别核对自身通量与储热。 | **通过，未改实现**。[核测试](../../models/engine/tests/stream/pixel_energy_check.cpp)增加独立断言：四种步长 3600、600、7200、60 s，零通量与固定底温，储热变化与通量的误差满足相对容差；均匀场维持原温度。原有随机剖面 CPU/GPU 对照 480 样本、2449 节点无差异。 |
| 分层建筑 | 面体共用 [WallSlab](../../models/engine/shared/physics/energyphysics.h)。每层 10 个单元，层间热阻串联，内侧 Robin 边界。默认 22 ℃、7.69 W/(m²·K)。非空构造层优先，否则均质墙缺省 0.5 m、1.5 W/(m·K)、1000 kg/m³、1000 J/(kg·K)。 | **已修复**。003 运行副本将建筑及网格从干土改绑四层外墙。缺省与显式 22 ℃亮温相同，改变室温有响应；面元 CPU、GPU 和体元 GPU 均通过。新建外墙保留饰面、保温、钢筋混凝土或砖、内抹灰；不改船车。 |
| 城市显热 | 体元读实算贴面气温，否则道路、街谷墙、街树及树下地面用街谷空气，屋面回退背景。周期增强风写入的背景温度不是独立求得的贴面气温。水下船体仍用水温。通量与迭代共用 [sensibleReferenceC](../../models/engine/voxeleb/shader/fluid_coupling.glsl)。 | **已修复**。003 关闭流场，按建筑投影排除覆盖地面，两个 kB⁻¹ 设置各核对 15480 个道路格；`H = g(Troad − Tcan)` 最大绝对误差小于 0.000001 W/m²。面元两后端另验 kB⁻¹ 响应。开启基本流场，15480 个未遮挡道路格中 13842 格参考气温异于街谷（2105 格流体中心为固体，取有效邻居均值），`H = g(Troad − Tlocal)` 最大差 0.000037 W/m²。增强风用夜间合成压力算例（初始土温 288.5 K），2337 个道路格的温度位于街谷与流体背景气温之间（最大差 0.166 K），显热符号全部与街谷参考一致，错用背景温度会有 2337 格反号。 |
| 移动阴影储热 | 像元屋顶、墙和街道在准备本步通量前用 `sunlitStateTransfer` 重分配历史。只改接收侧，按层保持 `p·T阳 + (1−p)·T阴`，不混合时间间隔，不推进新步。 | **已修复**。原断言复现无传热时屋顶加权温度跳变 298.534→300.433 K。修复后随机城市 276 节点逐层守恒，直接求解与打包线性化对照无超差。 |
| 混合水层 | 面体 JSON 共用 [water_thermal_input.h](../../models/engine/shared/io/water_thermal_input.h)。非正或无效体积热容警告并回退 4186000 J/(m³·K)；深度缺省 2 m、下限 0.01 m。面元有效面热容覆盖仍优先。 | **已修复**。009 只留海面、切换 EB、关闭大气。负热容与显式默认值结果相同，减小有效热容后亮温改变；面元 CPU/GPU、体元 GPU 通过。 |
| 雪面阻抗 | 有林积雪、低植被积雪和无雪地面分开；不把城市、冰盖当林下雪，不把冰雪或沙漠的地表光谱改回 BSM。 | **保持**。原生核加载实际地类表，检查森林积雪、灌丛积雪与草地退雪恢复。 |
| 城市冰雪热汇 | 与普通地面共用 [pxe_meltSurplus](../../models/engine/shared/shader/stream/pixel_energy.h)。仅街道阳/阴面限温；将冰点处正余热按面积写入第 19 带，收支为 Rn−H−LE−G−融热。强反馈采用现有稳定度松弛和阵风阻尼，不放宽残差判据。 | **已修复**。005 夏季强迫下将第 13 类设为雪面做合成压力测试。CPU、GPU 各 3809/3809 城市像元收敛，街道最高 273.15 K，屋顶最高 328.36 K，最大收支差分别为 0.4253、0.4250 W/m² 以内。关闭融雪时最高街温 311.26 K，恢复 18 带。 |

## 不强行合并的差异

- **离散不同**：像元土柱为层底节点加表面半层储热，面元和体元为层中心有限体积。相同层数不等于瞬态响应相同。缺少初温剖面时，面元用均匀初温，体元按表温至深层温度线性过渡。
- **方法与能力不同**：像元城市围护为均质分段，不等价于面体多材料构造；像元不单独求街谷空气温度。像元纯水采用外部皮肤温度，不是三维混合层。积雪热汇不等价于积雪厚度、水量演化或屋顶积雪模型。
- **后端范围**：体元原生 CPU 的裸土、冠层有实算；城市建筑和海面用 Vulkan 验收，不能把回退到 Vulkan 的运行标作原生 CPU。

## 旧 MODIS 基线隔离

普通 005（不加城市覆雪）CPU 与本轮开工前的存档对照：7 幅 TIFF 和组分说明逐字节一致，运行摘要仅 `elapsedSeconds` 不同。CPU/GPU 影子校验通过，17241 个能量像元均收敛。**2026-12-20 基线摘要不同不是本轮修改或运行环境差异，而是基线早于其后的像元提交。**

- 在独立目录以提交 `8e68559` 的像元源码、相同工具链和历史地类表单独构建并运行，7 幅 TIFF 哈希全部匹配 2026-12-20 基线；`components.json` 去除计时字段后也匹配，能量像元 17241/17241 收敛。
- 以当前提交 `cb1602d` 的源码构建并运行，7 幅 TIFF 与当前工作区逐字节一致。基线之后的 `76b14e4`、`cb1602d` 没有改动像元求解源码；导致差异的是 `d9bb432` 的像元参数、光学和能量更新。该提交后基线一直未更新，差异无需用本轮修改解释。
- 因此保留旧基线作历史参考，未用新结果覆盖；是否重建应作为基线发布决定。本轮的土层、气孔、墙体和城市覆雪修改均不改变这个普通 MODIS 算例的像素结果。

## 复验入口

从仓库根目录执行。测试只修改运行副本。普通 `modis` 仍会因旧基线早于像元更新而报告摘要差异，见上节。

```text
node tools/regression/run.mjs --voxel-checks --cases voxeleb-profile-bare-cpu,voxeleb-profile-bare-gpu,voxeleb-profile-canopy-cpu,voxeleb-profile-canopy-gpu,voxeleb-water-saturation-cpu,voxeleb-water-saturation-gpu,voxeleb-low-saturation-cpu,voxeleb-low-saturation-gpu,voxeleb-road-kb-gpu,voxeleb-road-fluid-gpu,voxeleb-road-enhanced-gpu,voxeleb-root-stress-cpu,voxeleb-root-stress-gpu,voxeleb-building-wall-gpu,voxeleb-water-capacity-gpu
node tools/regression/run.mjs --facet-checks --cases faceteb-road-kb-cpu,faceteb-road-kb-gpu,faceteb-building-wall-cpu,faceteb-building-wall-gpu,faceteb-water-capacity-cpu,faceteb-water-capacity-gpu
node tools/regression/run.mjs --cases crop-water,crop-water-gpu,crop-water-explicit,crop-water-inherited,modis-urban-snow-cpu,modis-urban-snow-gpu,modis-urban-snow-off
node tools/regression/run.mjs --cases modis,modis-gpu
build/engine/cmake/stream/tests/Release/stream_pixel_energy_check.exe 480 models/bin_x64/Release/stream-defined/classes.json
```
