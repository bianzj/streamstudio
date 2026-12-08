"""STREAM 植被生长模块（StreamStudio 自有，2026-12-08）。

- 作物分支：``streamgrowth.cropgrow``（逐像元向量化的模型：WOFOST 式物候与分配、光能利用率碳来源、LINTUL 式衰老），
  参数在 ``data/crop_parameters.json``；入口 ``streamgrowth.crop``（点模式 ``run_point``、栅格模式 ``run_cells``，含降级）。
- 果园分支：``streamgrowth.orchard``（多年生果树：积温物候、落叶 / 常绿冠层、成行树冠截获、果实分配；入口 ``run_point``），
  参数在 ``data/orchard_parameters.json``。
- 森林分支：``streamgrowth.threepg``（3-PG，逐像元向量化，与 r3PG 对照一致；落叶树逐日展叶 / 落叶），树种参数在 ``data/threepg_species.json``。
- 草地分支：``streamgrowth.grass``（多年生草本、灌丛：积温返青、日长 / 霜冻枯黄、储藏库、立枯物、放牧 / 刈割），参数在 ``data/grass_parameters.json``。
- 整景：``streamgrowth.scene``（按土地覆盖把像元分派到四个分支，统一字段；缺省 IGBP 规则，可用 classMap 改）。
- 共用：``streamgrowth.weather``（逐日 / 逐月气象读取、补缺、聚合）、``streamgrowth.atmosphere``（日长、FAO-56 参考蒸散）、
  ``streamgrowth.soilwater``（根区水桶，作物、果园、草地共用）、``streamgrowth.soils``（土壤质地分级）。
- 只在代码里：``streamgrowth.wofost``（经 PCSE 调用 WOFOST 7.2，用来核对作物分支的物候实现；任务不用）。

任务入口在 ``streamcore.tasks.growth_tasks``（``growth.crop``、``growth.orchard``、``growth.forest``、``growth.grass``、``growth.scene``、``growth.stream``——后者读 STREAM 影像工程，生成 LAI / 土壤水分栅格与新的影像工程），说明见 docs/python-tasks.md 第 3.6 节。
"""

__all__ = ["weather", "atmosphere", "soilwater", "soils", "cropgrow", "crop", "orchard", "threepg", "grass", "scene", "wofost"]
