# 2.1.0 用户案例运行核验

完成时间（UTC）：2026-11-27T13:38:06.759Z。打包的 stream.exe SHA256：6f4cad0708058b1967c4ddb891f983a735c8b65a92f7e7c678e1232a621cb738；打包的 histream.exe SHA256：a9c47a61a87d89eabada1e491da77ef4905a6c069ad16b73ad228469a6b4ac95。

本次用 `tools/check-user-release-cases.mjs` 通过项目的配置转换接口调用 2.1.0 已打包影像引擎（`release/win-unpacked/resources/engine`），执行交付副本的原样 project.json（案例沿用 2.0.1 交付，仅 README 中的版本号改为 2.1.0，project.json 与输入文件的 SHA256 与 2.0.1 相同），四个案例均为 4×4 像元、2 个线程，使用随附 ERA5 / 组分温度输入。区域与 2.0.1 相同：MODIS 行 [85,89)、列 [107,111)；Landsat 行 [299,303)、列 [296,300)。

| 案例 | 光学 / 热红外像元 | EB 收敛 / RT 输入 | 用时 |
| --- | --- | --- | --- |
| MODIS-ERA5 | 16 / 16 | 16 / 16 | 1.452 s |
| Landsat-ERA5 | 16 / 16 | 16 / 16 | 1.604 s |
| MODIS-LSCT | 16 / 16 | 读取随附 components.tif | 1.373 s |
| Landsat-LSCT | 16 / 16 | 读取随附 components.tif | 1.508 s |

四例均 exit 0，无 invalidInputPixels、unknownTypePixels、solarFailedPixels、thermalFailedPixels；两例 EB 各 16 像元收敛，failedPixels 和 noForcingPixels 均为 0，TIFF 输出存在且非空。

**与 2.0.1 的差别**：两个 ERA5 案例的气象数据包只覆盖 2019-08-15 00:00Z 起，而 2.0.1 之后 STREAM EB 缺省起转改为 7 个 ERA5 整点时次（见发布说明“STREAM EB 起转与稳定度迭代”），引擎因此从数据包最早时次起转，只用 3 个时次，并在运行摘要里给出“起转不足”提示：结果的土壤热历史偏短，不同于 2.0.1 的结果。要得到完整起转，需补充更早的逐小时 ERA5 数据。EB 输入不含地表位势 z，交付副本仍明确设置 elevationCorrection=false。

LSCT 案例由旧 EB 结果提供温度，不是温度反演或独立观测真值；reference 目录仍为历史参考，不属于本次小区域输出。

同日另做的打包引擎冒烟（不是上面四个案例）：`histream --list-devices`；FacetEB 作物与城市（开启城市街谷显热）、VoxelEB 城市三个冻结算例的产品与部署引擎逐位相同；桌面程序启动并由内置服务返回示例列表。三维随附案例（Forest、Grassland-Pine、Beijing-Urban、Tilted-PV、Ship-Sea）**未运行**。

这些检查不覆盖桌面按钮流程、干净机器安装/升级/卸载、跨显卡、三维案例完整回归、全图计算和科学精度验证。

手工复核入口与 2.0.1 相同：

```powershell
cd C:\work\streamstudio
node tools/check-user-release-cases.mjs D:/StreamStudioExamples .test/user-release-check-new
```

第二个参数必须是尚不存在的记录目录。2.0.1 的核验记录见 [user-release-cases-20261101.md](user-release-cases-20261101.md)。
