# -*- coding: utf-8 -*-
"""Python 任务注册表（StreamStudio 自有）。

每个任务声明：名字、标题、所需第三方库（modules，缺了任务不能运行）、加速用的可选库（accelerators，缺了任务照常运行，
只是退回较慢的执行方式并在结果里标注）、输入（栅格字段或字段列表）、参数（类型、缺省值）、
是否有 C++ 引擎的对应实现（engineFallback），以及实现函数的位置（"模块:函数"）。
实现模块在调用时才导入，所以 streamcore 不在导入期依赖 streaminv 等上层包。
``python -m streamcore.run --list-tasks`` 输出本表的 JSON（另含各库是否可用、每个任务缺哪些库），
服务端 GET /api/stream/python/tasks 原样转发。

modules 写导入名（osgeo = GDAL、sklearn = scikit-learn；安装用的包名见 MODULE_PACKAGES）。它是逐个任务动态核对出来的
（2026-12-06：用合成算例真正运行任务，逐个拦截第三方库，缺了就运行失败的才算必需，见 tests/test_task_dependencies.py），
包括同步来的 LS4T 模块在模块级连带导入的库（例如 streamcore.files 导入 h5py）。栅格任务的常规输入是 GeoTIFF，读入要 GDAL，
所以都声明 osgeo；没有 GDAL 时 streamcore.geotiff 只能读写 .npy（命令行直接运行时可用，服务端按“缺 osgeo”处理）。
"""
from __future__ import annotations

import importlib
import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Param:
    type: str  # number | integer | string | boolean | number-list | path | string-list
    default: object = None
    description: str = ""
    required: bool = False
    choices: tuple = ()
    minimum: float | None = None
    maximum: float | None = None


@dataclass(frozen=True)
class Input:
    description: str
    required: bool = False
    list: bool = False  # True：字段列表（多角度、多时相）


@dataclass(frozen=True)
class TaskSpec:
    name: str
    title: str
    description: str
    entry: str
    modules: tuple = ("numpy",)
    accelerators: tuple = ()  # 加速用的可选库（如 numba）：缺失时任务仍可运行，退回较慢的执行方式并写 degraded
    packages: tuple = ("streamcore",)
    inputs: dict = field(default_factory=dict)
    parameters: dict = field(default_factory=dict)
    engine_fallback: str = ""  # 非空表示有 C++ 引擎对应实现（服务端可回退）
    notes: str = ""

    def parameter_values(self, supplied: dict) -> dict:
        values = {key: param.default for key, param in self.parameters.items()}
        values.update({key: value for key, value in supplied.items()})
        return values

    def function(self):
        module, name = self.entry.split(":")
        return getattr(importlib.import_module(module), name)

    def describe(self) -> dict:
        return {
            "name": self.name, "title": self.title, "description": self.description,
            "modules": list(self.modules), "accelerators": list(self.accelerators), "packages": list(self.packages),
            "engineFallback": self.engine_fallback or None, "notes": self.notes or None,
            "inputs": {k: {"description": v.description, "required": v.required, "list": v.list} for k, v in self.inputs.items()},
            "parameters": {k: {"type": v.type, "default": v.default, "description": v.description, "required": v.required,
                               **({"choices": list(v.choices)} if v.choices else {}),
                               **({"minimum": v.minimum} if v.minimum is not None else {}),
                               **({"maximum": v.maximum} if v.maximum is not None else {})}
                           for k, v in self.parameters.items()},
        }


def _check_type(name: str, param: Param, value) -> str | None:
    if value is None:
        return None if not param.required else f"参数 {name} 必须给出"
    number = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))  # noqa: E731
    if param.type == "number" and not number(value):
        return f"参数 {name} 须为有限数值"
    if param.type == "integer" and not (isinstance(value, int) and not isinstance(value, bool)):
        return f"参数 {name} 须为整数"
    if param.type in ("string", "path") and not (isinstance(value, str) and value.strip()):
        return f"参数 {name} 须为非空字符串"
    if param.type == "boolean" and not isinstance(value, bool):
        return f"参数 {name} 须为 true 或 false"
    if param.type == "number-list" and not (isinstance(value, list) and value and all(number(v) for v in value)):
        return f"参数 {name} 须为数值数组"
    if param.type == "string-list" and not (isinstance(value, list) and all(isinstance(v, str) for v in value)):
        return f"参数 {name} 须为字符串数组"
    if param.choices and value not in param.choices:
        return f"参数 {name} 只能取 {list(param.choices)}"
    if number(value) and param.minimum is not None and value < param.minimum:
        return f"参数 {name} 不能小于 {param.minimum}"
    if number(value) and param.maximum is not None and value > param.maximum:
        return f"参数 {name} 不能大于 {param.maximum}"
    return None


def validate_request(request) -> tuple[list[str], list[str]]:
    """返回 (错误, 告警)。错误非空时不运行任务。"""
    errors, warnings = [], []
    if not isinstance(request, dict):
        return ["请求须为 JSON 对象"], warnings
    if request.get("kind") != "stream-python-request":
        errors.append('kind 须为 "stream-python-request"')
    if request.get("schemaVersion") != 1:
        errors.append("schemaVersion 须为 1")
    task = request.get("task")
    spec = TASKS.get(task) if isinstance(task, str) else None
    if spec is None:
        errors.append(f"未知任务 {task!r}；可用：{sorted(TASKS)}")
    if not isinstance(request.get("outputDir"), str) or not request["outputDir"].strip():
        errors.append("outputDir 须为非空字符串（输出目录）")
    inputs = request.get("inputs", {})
    parameters = request.get("parameters", {})
    if not isinstance(inputs, dict):
        errors.append("inputs 须为对象")
        inputs = {}
    if not isinstance(parameters, dict):
        errors.append("parameters 须为对象")
        parameters = {}
    if spec is None:
        return errors, warnings
    for name, item in spec.inputs.items():
        value = inputs.get(name)
        present = value is not None and value != {} and value != []
        if item.required and not present:
            errors.append(f"缺少必需输入 {name}（{item.description}）")
        if present and item.list and not isinstance(value, list):
            errors.append(f"输入 {name} 须为数组（{item.description}）")
        if present:
            for entry in (value if isinstance(value, list) else [value]):
                if isinstance(entry, list):
                    for sub in entry:
                        if not isinstance(sub, (dict, int, float)) or isinstance(sub, bool):
                            errors.append(f"输入 {name} 的元素须为 {{file, band}}、{{value}} 或数值")
                elif not isinstance(entry, (dict, int, float)) or isinstance(entry, bool):
                    errors.append(f"输入 {name} 须为 {{file, band}}、{{value}} 或数值")
    for name in inputs:
        if name not in spec.inputs:
            warnings.append(f"任务 {spec.name} 不使用输入 {name}，已忽略")
    for name, param in spec.parameters.items():
        problem = _check_type(name, param, parameters.get(name, param.default if param.default is not None else None))
        if problem:
            errors.append(problem)
    for name in parameters:
        if name not in spec.parameters:
            warnings.append(f"任务 {spec.name} 不使用参数 {name}，已忽略")
    return errors, warnings


def _field_doc(text):
    return text + "；{file, band} 栅格或 {value} 常数"


# 归一化、TVDI、融合、时间合成：streamnormal/__init__（→ kernel、kernels）与 streamfusion.fusion 在模块级导入 scipy，
# streamcore.files（LS4T 文件工具，经 streamnormal、streamapps 等连带导入）在模块级导入 h5py；GeoTIFF 输入要 GDAL。
_LS4T_RASTER_MODULES = ("numpy", "scipy", "h5py", "osgeo")

# 导入名 → 安装用的包名（conda-forge / pip），--list-tasks / --status 的 modules[*].package 给出，供提示用户安装
MODULE_PACKAGES = {"numpy": "numpy", "scipy": "scipy", "h5py": "h5py", "osgeo": "gdal", "sklearn": "scikit-learn",
                   "numba": "numba", "jax": "jax"}


SPLIT_WINDOW = TaskSpec(
    name="inv.split_window", title="分裂窗地表温度",
    description="LS4T 广义分裂窗（8 项特征、视角插值、水汽分箱）。发射率可直接给两个波段的有效发射率，"
                "也可给土壤/叶片发射率与 LAI 由 LS4T 混合像元公式计算。与引擎 runSplitWindow 公式相同。",
    entry="streamcore.tasks.inversion:split_window", modules=("numpy", "osgeo"), packages=("streamcore", "streaminv"),
    inputs={
        "btShort": Input(_field_doc("短波段（约 11 μm）大气顶亮温 K"), required=True),
        "btLong": Input(_field_doc("长波段（约 12 μm）大气顶亮温 K"), required=True),
        "emissivityShort": Input(_field_doc("短波段有效发射率")),
        "emissivityLong": Input(_field_doc("长波段有效发射率")),
        "soilEmissivityShort": Input(_field_doc("短波段土壤发射率（与 LAI 一起用，替代有效发射率）")),
        "soilEmissivityLong": Input(_field_doc("长波段土壤发射率")),
        "leafEmissivityShort": Input(_field_doc("短波段叶片发射率")),
        "leafEmissivityLong": Input(_field_doc("长波段叶片发射率")),
        "lai": Input(_field_doc("叶面积指数")),
        "waterVapour": Input(_field_doc("柱水汽 cm；缺失时用参数 defaultWaterVapourCm 并标注降级")),
        "vza": Input(_field_doc("观测天顶角 度；缺失时按 0° 并标注降级")),
        "mask": Input(_field_doc("云/无效掩膜，非 0 为云")),
    },
    parameters={
        "coefficients": Param("path", None, "系数文件：LS4T .npz、引擎 JSON（viewZenithNodesDeg/waterVapourEdgesCm/coefficients）或旧版 SLSTR 66×15 文本", required=True),
        "scatteringFactor": Param("number", 0.75, "LS4T 混合发射率的多次散射因子"),
        "defaultWaterVapourCm": Param("number", 2.0, "缺少水汽输入时使用的常数（cm）", minimum=0),
        "defaultEmissivityShort": Param("number", 0.97, "既无有效发射率也无土壤/叶片发射率时使用的常数", minimum=0.5, maximum=1),
        "defaultEmissivityLong": Param("number", 0.975, "同上，长波段", minimum=0.5, maximum=1),
        "validRangeK": Param("number-list", [220.0, 365.0], "有效地表温度范围 K"),
    },
    engine_fallback="stream-engine 分裂窗（runSplitWindow），只支持直接给有效发射率的写法",
)

# ---------------------------------------------------------------------------
# 组分温度（2026-12-06 单一参考原则）：两组分只有 SLSTR2.2，三组分只有 SLSTR3.2；任务不带版本或方法开关。
# 多版本的对比与分析在 LS4T 里做，有更好的算法时替换这里的参考实现。
# ---------------------------------------------------------------------------
def _view_doc(text):
    return text + "；两个元素的数组 [近天底, 斜视]，或两个视角共用的一个 {file, band} / {value}"


_DUAL_VIEW_INPUTS = {
    "temperature": Input("双视角方向地表温度 K（或地表出射亮温，见 observationType）：[近天底, 斜视]，斜视一项定义输出网格", required=True, list=True),
    "viewZenith": Input("两个视角的观测天顶角 度：[近天底, 斜视]", required=True, list=True),
    "lai": Input(_view_doc("叶面积指数（各视角足迹上的值）"), required=True),
    "emissivitySoil": Input(_view_doc("土壤发射率；缺失时用参数 defaultEmissivitySoil 并标注降级")),
    "emissivityLeaf": Input(_view_doc("叶片发射率；缺失时用参数 defaultEmissivityLeaf 并标注降级")),
    "mask": Input(_view_doc("云/无效掩膜，非 0 为无效")),
    "nadirNativeRow": Input("已配准给法：各格点对应的原生近天底像元行号（负值为未配准），与 nadirNativeCol 一起用于去重"),
    "nadirNativeCol": Input("已配准给法：各格点对应的原生近天底像元列号"),
    "matchDistance": Input("已配准给法：近天底像元到斜视格点的配准距离 km；超过 maxMatchDistanceKm 的格点不参与"),
    "latitude": Input("条带给法：斜视网格的纬度 度（与 longitude、nadirLatitude、nadirLongitude 同时给出）"),
    "longitude": Input("条带给法：斜视网格的经度 度"),
    "nadirLatitude": Input("条带给法：近天底原生网格的纬度 度；这时各输入的“近天底”一项在近天底原生网格上"),
    "nadirLongitude": Input("条带给法：近天底原生网格的经度 度"),
}
_DUAL_VIEW_PARAMETERS = {
    "wavelengthUm": Param("number", 10.8, "反演波长 μm（辐射换算口径）", minimum=3, maximum=20),
    "observationType": Param("string", "lst", "输入温度的含义：lst（各视角已做大气与发射率校正的方向地表温度）或 "
                             "brightness_temperature（地表出射亮温）", choices=("lst", "brightness_temperature")),
    "defaultEmissivitySoil": Param("number", 0.96, "缺少土壤发射率时的常数", minimum=0.5, maximum=1),
    "defaultEmissivityLeaf": Param("number", 0.98, "缺少叶片发射率时的常数", minimum=0.5, maximum=1),
    "maxMatchDistanceKm": Param("number", 2.0, "双视角配准的距离上限 km（草案的待审起始值）", minimum=1e-3, maximum=100),
}

LSCT2 = TaskSpec(
    name="inv.lsct2", title="两组分温度（土壤、植被）",
    description="两组分温度的参考实现：LS4T 的 SLSTR2.2。留出中心的 5×5 窗口拟合给出窗口解与协方差，再用中心像元自己的双视角观测做 MAP 更新"
                "（代表性误差 1 K），并在中心求解中施加 −4 < Ts − Tv < 15 K 的硬边界。直接调用同步来的 LS4T 代码："
                "整景交给 numba 批处理核 streamsensors.slstr.slstr_lsct2_batch；没有 numba 时退回逐像元调用 slstr_lsct2_v2_2（结果一致，慢两到三个数量级）。"
                "质量门槛：窗口至少 3 对有效观测、至少 2 个独立近天底观测、条件数 ≤ 30、终解 200–380 K。",
    # h5py、sklearn、osgeo 是同步来的 LS4T 模块在模块级连带导入的：streamcore.files → h5py；slstr_lsct2_scene → streaminv.lsct → fitting → sklearn；
    # slstr_lsct2_scene 模块级导入 GDAL（所以 .npy 输入也要 GDAL）。只有 LS4T 那边拆包后才能去掉
    entry="streamcore.tasks.component_tasks:lsct2", modules=("numpy", "scipy", "h5py", "osgeo", "sklearn"), accelerators=("numba",),
    packages=("streamcore", "streaminv", "streamsensors"),
    inputs=dict(_DUAL_VIEW_INPUTS),
    parameters=dict(_DUAL_VIEW_PARAMETERS),
    notes="输出 components.tif（土壤、植被）、quality.tif、diagnostics.tif（留出中心的窗口辐射残差、边界是否激活、状态码）。"
          "条带边缘两个像元宽的范围不反演。整景计算需要 numba（summary.result.executionPath 给出实际执行方式）。",
)

LSCT3 = TaskSpec(
    name="inv.lsct3", title="三组分温度（阳照土壤、阴影土壤、植被）",
    description="三组分温度的参考实现：SLSTR3.2。含中心的 5×5 窗口内先求阳照土壤，再固定它分解阴影土壤和植被；两个阶段都施加温差硬边界"
                "（混合土壤−植被 (−4, 15) K、阳照−阴影土壤 (0, 20) K、阴影土壤−植被 (−10, 10) K），越界时在可行域内按同一辐射残差目标重求。"
                "混合土壤温度由中心像元的阳照土壤面积份额按 Planck 混合派生。实现在 streaminv.lsct3_staged（取自 LS4T 的 EVO 案例脚本），"
                "整景由 numba 编译核 streaminv.lsct3_scene_kernel 计算；没有 numba 时退回逐窗口求解（结果一致，慢两到三个数量级）。"
                "质量门槛：去重后每视角至少 8 个独立样本、三列与两个阶段的设计矩阵满秩、两个视角输入温度 ≥ inputMinimumK、四项终解在 validRangeK 内。",
    entry="streamcore.tasks.component_tasks:lsct3", modules=("numpy", "scipy", "osgeo"), accelerators=("numba",),
    packages=("streamcore", "streaminv", "streamsensors"),
    inputs={**_DUAL_VIEW_INPUTS,
            "viewAzimuth": Input("两个视角的观测方位角 度：[近天底, 斜视]；与 solarAzimuth 缺一时按相对方位角 90° 并标注降级", list=True),
            "solarZenith": Input(_view_doc("太阳天顶角 度（只反演白天，须小于 90°）"), required=True),
            "solarAzimuth": Input(_view_doc("太阳方位角 度"))},
    parameters={**_DUAL_VIEW_PARAMETERS,
                "inputMinimumK": Param("number", 285.0, "两个视角输入温度的下限 K（草案第七节的白天筛选，适用区域待审）", minimum=200, maximum=360),
                "validRangeK": Param("number-list", [285.0, 400.0], "四项终解（三个组分与混合土壤）的共同有效范围 K")},
    notes="输出 components.tif（阳照土壤、阴影土壤、植被）、mixed_soil.tif（派生的混合土壤）、quality.tif、diagnostics.tif。"
          "条带边缘两个像元宽的范围不反演。整景计算需要 numba（summary.result.executionPath 给出实际执行方式）。",
)

ANGLE = TaskSpec(
    name="normal.angle", title="角度归一化",
    description="LS4T 三核角度归一化（normalize_directional）：把观测温度移到参考几何。系数给常数或栅格。",
    entry="streamcore.tasks.normalization:angle", modules=_LS4T_RASTER_MODULES, packages=("streamcore", "streamnormal"),
    inputs={
        "temperature": Input(_field_doc("待归一化地表温度 K"), required=True),
        "quality": Input(_field_doc("输入质量位（LS4T QualityFlag），可选")),
        "viewZenith": Input(_field_doc("观测天顶角 度"), required=True),
        "solarZenith": Input(_field_doc("太阳天顶角 度"), required=True),
        "relativeAzimuth": Input(_field_doc("相对方位角 度；缺失时由 viewAzimuth 与 solarAzimuth 计算")),
        "viewAzimuth": Input(_field_doc("观测方位角 度")),
        "solarAzimuth": Input(_field_doc("太阳方位角 度")),
        "coefficients": Input("三核系数（K）：[k_secant, k_secant·cos(raa), k_secant·cos(sza)]，元素为 {file, band} 或 {value}", list=True),
    },
    parameters={
        "coefficientsK": Param("number-list", None, "三核系数常数（与 coefficients 输入二选一）"),
        "referenceViewZenith": Param("number", 0.0, "参考观测天顶角 度", minimum=0, maximum=89),
        "referenceSolarZenith": Param("number", 30.0, "参考太阳天顶角 度", minimum=0, maximum=180),
        "referenceRelativeAzimuth": Param("number", 0.0, "参考相对方位角 度"),
    },
)

TIME = TaskSpec(
    name="normal.time", title="时间（地方太阳时）归一化",
    description="LS4T 日变化余弦模型（normalize_local_solar_time）：按给定振幅与峰值时刻把温度移到参考地方太阳时。",
    entry="streamcore.tasks.normalization:time", modules=_LS4T_RASTER_MODULES, packages=("streamcore", "streamnormal"),
    inputs={
        "temperature": Input(_field_doc("待归一化地表温度 K"), required=True),
        "quality": Input(_field_doc("输入质量位，可选")),
        "localSolarTime": Input(_field_doc("观测地方太阳时 h；缺失时由 overpassUtc 与经度计算（仅地理坐标网格）")),
        "amplitude": Input(_field_doc("日变化振幅 K；缺失时用参数 amplitudeK")),
        "peakHour": Input(_field_doc("日变化峰值地方太阳时 h；缺失时用参数 peakHour")),
    },
    parameters={
        "referenceHour": Param("number", 13.5, "参考地方太阳时 h", minimum=0, maximum=23.999),
        "amplitudeK": Param("number", None, "日变化振幅常数 K", minimum=0),
        "peakHour": Param("number", None, "峰值时刻常数 h", minimum=0, maximum=23.999),
        "overpassUtc": Param("string", None, "过境 UTC 时间（ISO 8601），用于计算地方太阳时"),
    },
)

TVDI = TaskSpec(
    name="apps.tvdi", title="温度植被干旱指数 TVDI",
    description="LS4T TVDI（tvdi）：干湿边可给定；不给时按植被指数分箱拟合干湿边（StreamStudio 补充）。",
    entry="streamcore.tasks.applications:tvdi", modules=_LS4T_RASTER_MODULES, packages=("streamcore", "streamapps"),
    inputs={
        "temperature": Input(_field_doc("地表温度 K"), required=True),
        "vegetationIndex": Input(_field_doc("植被指数（NDVI 等）"), required=True),
        "quality": Input(_field_doc("质量位，可选")),
    },
    parameters={
        "dryEdge": Param("number-list", None, "干边 [截距, 斜率]：T = a + b·VI"),
        "wetEdge": Param("number-list", None, "湿边 [截距, 斜率]"),
        "bins": Param("integer", 20, "拟合干湿边时植被指数的分箱数", minimum=4),
        "minimumPerBin": Param("integer", 10, "每箱最少像元数", minimum=1),
    },
)

STREAM_PROJECT = TaskSpec(
    name="jax.stream_project", title="STREAM 正向算子反演 / 同化（StreamJAX）",
    description="用 StreamJAX（与 C++ 引擎同构、可微的 STREAM 正向算子）运行一个 STREAM 工程，工程里配置的 LST/组分温度反演或同化随之执行，"
                "产品与引擎同名。JAX 不进默认安装包；不可用时服务端把同一工程交给 C++ 引擎（runInversion / runAssimilation）并标注“由引擎执行”。",
    entry="streamcore.tasks.streamjax_tasks:stream_project", modules=("numpy", "jax"), packages=("streamcore", "streamjax"),
    inputs={},
    parameters={
        "project": Param("path", None, "STREAM 工程：Studio 工程（stream-project.json）、引擎 seproject.json 或 stream-image-config", required=True),
        "dataDir": Param("path", None, "引擎 stream-defined 数据目录（服务端自动填）"),
        "region": Param("number-list", None, "只算一个窗口（与 streamjax prepare_stream_project 的 region 相同）"),
        "batchSize": Param("integer", 128, "每批像元数", minimum=1),
        "crop": Param("boolean", False, "只写窗口范围"),
        "x64": Param("boolean", True, "双精度（与引擎对照时用）"),
    },
    engine_fallback="stream-engine 运行同一 Studio 工程（runInversion / runAssimilation）",
)

# ---------------------------------------------------------------------------
# P4（2026-12-06）：降尺度、融合、合成、传感器读取
# ---------------------------------------------------------------------------
DOWNSCALE = TaskSpec(
    name="normal.downscale", title="热红外降尺度",
    description="LS4T 降尺度（streamnormal.downscale）：粗分辨率温度对细分辨率辅助变量的块平均回归，预测细像元温度后按粗像元残差订正，"
                "保证粗像元温度均值闭合。method=linear 为任意辅助变量多元线性，tsharp 为单个 NDVI 的 TsHARP。",
    entry="streamcore.tasks.normalization:downscale", modules=_LS4T_RASTER_MODULES, packages=("streamcore", "streamnormal"),
    inputs={
        "coarseTemperature": Input(_field_doc("粗分辨率地表温度 K（定义粗网格）"), required=True),
        "coarseQuality": Input(_field_doc("粗分辨率质量位，可选")),
        "predictors": Input("细分辨率辅助变量（NDVI、DEM 等）栅格列表，细网格须是粗网格的整数倍细分；tsharp 只给一个 NDVI", required=True, list=True),
        "fineQuality": Input("细分辨率质量位 {file, band}，可选"),
    },
    parameters={
        "method": Param("string", "linear", "linear（多元线性）或 tsharp（单 NDVI）", choices=("linear", "tsharp")),
        "minimumCoverage": Param("number", 1.0, "粗像元内有效细像元面积比例的下限（0–1]", minimum=1e-6, maximum=1),
        "fallbackNearest": Param("boolean", True, "训练失败时退回“细像元取所在粗像元温度”并标注降级；false 时报错"),
    },
)

_STACK_INPUTS = {
    "temperature": Input("温度栅格列表 K（每个元素一个传感器或时相）", required=True, list=True),
    "uncertainty": Input("与 temperature 等长的 1σ 不确定度栅格列表 K；缺失时用参数 defaultUncertaintyK", list=True),
    "quality": Input("与 temperature 等长的 LS4T 质量位栅格列表，可选", list=True),
}

FUSION = TaskSpec(
    name="fusion.multisensor", title="多传感器融合",
    description="LS4T 多传感器 L3N 融合（streamfusion.fusion.fuse_l3n）：逆方差加权，新息超过阈值的传感器剔除（置 FUSION_REJECTED），"
                "全部离群时保留最精确的一个。输入须已归一化到同一网格与同一参考几何/时刻。个别输入坏掉时跳过并标注。",
    entry="streamcore.tasks.fusion_tasks:multisensor", modules=_LS4T_RASTER_MODULES, packages=("streamcore", "streamnormal", "streamfusion"),
    inputs=_STACK_INPUTS,
    parameters={
        "names": Param("string-list", None, "各输入的传感器名（不能重复），缺省 sensor1、sensor2…"),
        "defaultUncertaintyK": Param("number", 1.0, "没有不确定度输入时各传感器的 1σ（K）", minimum=1e-6),
        "innovationThresholdSigma": Param("number", 4.0, "新息检验阈值（σ 的倍数）", minimum=1e-6),
        "minimumSensors": Param("integer", 1, "每像元最少参与融合的传感器数", minimum=1),
        "profileName": Param("string", "streamstudio-l3n", "归一化约定名（只作记录）"),
        "temporalInterval": Param("string", "instant", "时间区间说明（只作记录）"),
    },
)

TEMPORAL = TaskSpec(
    name="fusion.temporal", title="时间合成",
    description="LS4T 时间合成（streamfusion.composite.temporal.temporal_composite）：逐像元逆方差加权平均多时相温度，"
                "有效时相少于下限时置 LOW_SUPPORT。个别时相文件坏掉时跳过并标注。",
    entry="streamcore.tasks.fusion_tasks:temporal", modules=_LS4T_RASTER_MODULES, packages=("streamcore", "streamfusion"),
    inputs=_STACK_INPUTS,
    parameters={
        "names": Param("string-list", None, "各时相的标签（如日期），缺省 t1、t2…"),
        "defaultUncertaintyK": Param("number", 1.0, "没有不确定度输入时各时相的 1σ（K）", minimum=1e-6),
        "minimumObservations": Param("integer", 1, "每像元最少有效时相数", minimum=1),
    },
)

MONTHLY = TaskSpec(
    name="fusion.monthly", title="LST / 组分温度配对月合成",
    description="LS4T 月合成（streamfusion.composite.monthly_paired）的同一算术：只在 LST 与 LSCT2 土壤、植被组分同时有效的日子求月平均，"
                "输出 4 波段（LST、Ts、Tv 月均与配对天数）。用 GDAL 读写，不需要 rasterio；坏掉的日文件跳过并标注。",
    # GDAL 直接用于读写日文件（没有 .npy 退路）；h5py 经 streamcore.files 连带导入
    entry="streamcore.tasks.fusion_tasks:monthly", modules=("numpy", "h5py", "osgeo"), packages=("streamcore", "streamfusion"),
    inputs={},
    parameters={
        "dailyRoot": Param("path", None, "每日镶嵌目录：<dailyRoot>/lst/<年>/<YYYYMMDD>_lst_nadir_<view>_<tag>_0p01.tif 与 lsct/<年>/<YYYYMMDD>_lsct2_obliq_<view>_<tag>_0p01.tif", required=True),
        "tag": Param("string", None, "区域标签（文件名里的 <tag>）", required=True),
        "year": Param("integer", None, "年", required=True, minimum=1900, maximum=2200),
        "month": Param("integer", None, "月", required=True, minimum=1, maximum=12),
        "view": Param("string", "day", "day 或 night", choices=("day", "night")),
    },
)

SENSOR_READ = TaskSpec(
    name="sensors.read", title="传感器数据读取",
    description="LS4T 传感器读取（streamsensors）：读一景 MODIS、VIIRS、AHI、ASTER、SLSTR、AATSR 或 MSG 数据（LS4T-DATA 产品或原始/预处理输入），"
                "把同网格的二维字段写成多波段 GeoTIFF；双通道传感器给了辅助文件和系数时顺带算分裂窗 LST。",
    # h5py：MODIS、VIIRS、AHI、ASTER 的读取模块在模块级导入（经 streamcore.files）；原始格式各自另需的库（SLSTR 的 netCDF4、
    # AATSR 的 pyepr、MSG 的 satpy）只在读到该格式时才导入，缺了在读取失败的原因里写明，不列在这里。输出没有 GDAL 时写 .npy 并标注
    entry="streamcore.tasks.sensor_tasks:read", modules=("numpy", "h5py"), packages=("streamcore", "streaminv", "streamsensors"),
    inputs={},
    parameters={
        "sensor": Param("string", None, "传感器", required=True, choices=("MODIS", "VIIRS", "AHI", "ASTER", "SLSTR", "AATSR", "MSG")),
        "file": Param("path", None, "数据文件或目录（SLSTR 原始产品为 .SEN3 目录）", required=True),
        "format": Param("string", "auto", "auto（先按 LS4T-DATA 读，再按原始输入读）、data 或 native", choices=("auto", "data", "native")),
        "view": Param("string", None, "SLSTR / AATSR 原始产品的视角 nadir 或 oblique"),
        "auxiliary": Param("path", None, "LST 辅助文件（发射率、LAI、水汽），可选"),
        "coefficients": Param("path", None, "分裂窗系数（LS4T .npz、引擎 JSON 或旧版 SLSTR 文本），可选；只对双通道传感器"),
        "validRangeK": Param("number-list", [220.0, 365.0], "有效地表温度范围 K"),
    },
)

TASKS: dict[str, TaskSpec] = {spec.name: spec for spec in (SPLIT_WINDOW, LSCT2, LSCT3, ANGLE, TIME, TVDI, STREAM_PROJECT,
                                                            DOWNSCALE, FUSION, TEMPORAL, MONTHLY, SENSOR_READ)}


def register(spec: TaskSpec) -> None:
    TASKS[spec.name] = spec


def module_states() -> dict:
    """注册表里出现的全部第三方库（必需的 modules 与加速用的 accelerators）是否可用及版本。会真的导入各库。
    package 是安装用的包名（导入名 osgeo 对应 gdal、sklearn 对应 scikit-learn）。"""
    from .. import optional
    names = sorted({name for spec in TASKS.values() for name in (*spec.modules, *spec.accelerators)})
    roles = {name: ("required" if any(name in spec.modules for spec in TASKS.values()) else "accelerator") for name in names}
    return {name: {**optional.module_state(name), "role": roles[name], "package": MODULE_PACKAGES.get(name, name)} for name in names}


def missing_modules(spec: TaskSpec, states: dict) -> tuple[list, list]:
    """(缺失的必需库, 缺失的加速库)。"""
    return ([name for name in spec.modules if not states[name]["available"]],
            [name for name in spec.accelerators if not states[name]["available"]])


def describe_all() -> dict:
    """任务表。modules：各库是否可用及版本（role = required 表示至少有一个任务必须用它，accelerator 表示只用于加速）；
    每个任务的 missingModules（缺了不能运行）与 missingAccelerators（缺了照常运行但较慢）供界面提示用户安装。"""
    states = module_states()
    tasks = []
    for name in sorted(TASKS):
        entry = TASKS[name].describe()
        entry["missingModules"], entry["missingAccelerators"] = missing_modules(TASKS[name], states)
        tasks.append(entry)
    return {"kind": "stream-python-tasks", "schemaVersion": 1, "modules": states, "tasks": tasks}
