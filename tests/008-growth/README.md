# 008 STREAM 植被生长模块

`growth.crop`（作物分支）、`growth.orchard`（果园分支）、`growth.forest`（森林分支，3-PG）、`growth.grass`（草地分支）、`growth.scene`（整景）与 `growth.stream`（对接 STREAM 影像模拟）的测试请求。说明见 `docs/python-tasks.md` 第 3.6 节。

| 请求 | 任务 | 内容 |
| --- | --- | --- |
| `request-wheat-irrigated.json` / `request-wheat-rainfed.json` | 作物 | 栾城（37.89°N）冬小麦，2021-10-10 播种，自动灌溉 / 雨养 |
| `request-wheat-spring.json` | 作物 | 银川（38.47°N）春小麦，2022-03-08 播种，自动灌溉 |
| `request-maize.json` | 作物 | 栾城夏玉米，2022-06-15 播种，雨养，播种后定时灌溉 60 mm |
| `request-maize-spring.json` | 作物 | 哈尔滨（45.75°N）春玉米，2022-05-01 播种，雨养 |
| `request-rice.json` | 作物 | 南京（32.05°N）单季稻，2022-06-15 移栽，水田 |
| `request-rice-japonica.json` | 作物 | 哈尔滨粳稻，2022-05-20 移栽 |
| `request-rice-early.json` / `request-rice-late.json` | 作物 | 南昌（28.68°N）双季早稻 04-25、晚稻 07-25 移栽 |
| `request-soybean.json` / `request-soybean-summer.json` | 作物 | 哈尔滨春大豆 05-05、栾城夏大豆 06-15 播种，雨养 |
| `request-cotton.json` | 作物 | 石河子（44.31°N）棉花，2022-04-20 播种，膜下滴灌（自动灌溉），成熟后 15 天采收 |
| `request-wheat-raster.json` | 作物（栅格） | 冬小麦 2021-10-05 起，`inputs/raster/` 的 40 × 30 合成栅格（播种偏移 −5 到 +19 天、田间持水量 0.24–0.36、管理系数 0.75 / 1.0 棋盘、掩膜一条道路和一个村庄），雨养，5 个输出日期 |
| `request-apple.json` | 果园 | 洛川（35.76°N）苹果园，2021–2023 |
| `request-citrus.json` | 果园 | 赣州（25.85°N）柑橘（脐橙）园，2021–2023 |
| `request-apple-raster.json` | 果园（栅格） | 洛川苹果，同一组合成栅格（田间持水量、管理系数、掩膜），2022 年 5 个输出日期 |
| `request-forest-fir.json` | 森林 | 会同（26.85°N）杉木，2001 年 1 年生、2500 株/ha 起，到 2023 年 |
| `request-forest-masson-pine.json` | 森林 | 千烟洲（26.74°N）马尾松，2001 年 1 年生、2500 株/ha 起 |
| `request-forest-eucalyptus.json` | 森林 | 南宁（22.82°N）尾巨桉，2001 年 0.5 年生、1600 株/ha 起，到 2007 年（一个轮伐期） |
| `request-forest-poplar.json` | 森林 | 高唐（36.86°N）欧美杨，2001 年 1 年生、667 株/ha 起，到 2012 年，土壤水不受限 |
| `request-forest-oak.json` | 森林 | 清原（41.85°N）蒙古栎天然次生林，20 年生、1500 株/ha、胸径 10 cm 起 |
| `request-forest-3pg.json` | 森林 | 赛罕坝（42.40°N）20 年生针叶林，欧洲赤松参数（与 r3PG 对照用的树种），2014–2023 |
| `request-forest-raster.json` | 森林（栅格） | 会同杉木 / 马尾松林，2013–2023：`inputs/raster/` 的林龄（2–30 年按林班）、树种编号（1 杉木、2 马尾松、9 不在编号表里按杉木）、最大可用水（80–180 mm）栅格，掩膜同上，5 个输出日期 |
| `request-grass-steppe.json` | 草地 | 锡林浩特（43.95°N，1000 m）典型草原，2018–2023 |
| `request-grass-alpine.json` | 草地 | 海北（37.61°N，3200 m）高寒草甸，2018–2023，日放牧 0.5% |
| `request-grass-lawn.json` | 草地 | 北京城市草坪（灌溉、每 15 天修剪），2018–2019 |
| `request-scene-beijing.json` | 整景 | `../006-landsat-beijing-eb/inputs/type.tif`（北京 300 m IGBP 地类）按缺省规则分派到各分支，北京 2018–2019 气象，4 个输出日期 |
| `request-stream-beijing.json` | 对接影像模拟 | 读 `../006-landsat-beijing-eb/project.json`，在 2019-05-01、2019-08-15 生成 LAI、土壤水分、逐像元植被参数（Cab、Cw、Cdm、Vcmax25、植被高度）栅格与新的影像工程 `project_YYYYMMDD.json`，并把示例地类参数文件 `inputs/class_table_beijing.json`（农田高度 2.2 m、草地 Cab 35）写进工程（工程自带的 ERA5 只有 2019-08-15，所以 05-01 的工程写了 `forcing-outside` 提示） |

`inputs/weather_*.csv` 是 NASA POWER 逐日气象（`T2M_MAX`、`T2M_MIN`、`T2M`、`ALLSKY_SFC_SW_DWN`、`T2MDEW`、`WS2M`、`PRECTOTCORR`），原样保存，任务直接读：作物、果园站点 2021–2023，森林站点 2001–2023（赛罕坝 2014–2023），草地站点锡林浩特、海北 2018–2023，北京 2018–2019。

运行（开发机；输出写到 `output/`，不入库）：

```bat
set PYTHONPATH=<仓库>\python\stream-core;<仓库>\python\stream-growth
C:\work\miniconda\python.exe -X utf8 -m streamcore.run request-wheat-irrigated.json
```

只依赖 numpy（栅格模式读写 GeoTIFF 用 GDAL）。`growth.stream` 生成的工程可在影像工作台打开，或在服务端同一套配置下用 `stream-engine.exe run` 运行（2019-08-15 已跑通）。2026-12-08 的结果见 `docs/python-tasks.md` 3.6.5 节的验证表。
