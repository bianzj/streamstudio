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

# 2026-12-08 参数统一：任务参数缺省值引用统一定义（streamcore.unified_params，纯常数模块，无第三方依赖）
from streamcore.unified_params import (
    LEAF_EMISSIVITY as _LEAF_EMISSIVITY,
    LST_WAVELENGTH_UM as _LST_WAVELENGTH_UM,
    PRODUCT_TEMPERATURE_RANGE_K as _PRODUCT_RANGE_K,
    SOIL_EMISSIVITY as _SOIL_EMISSIVITY,
)
from streamcore.unified_params import ATMOSPHERE_CO2_PPM as _CO2_PPM  # 生长任务 co2 缺省 415 / 400 → 380（classes.json atmosphere.co2）


# 描述单个参数的类型、缺省值和取值约束。
@dataclass(frozen=True)
class Param:
    type: str  # number | integer | string | boolean | number-list | path | string-list
    default: object = None
    description: str = ""
    required: bool = False
    choices: tuple = ()
    minimum: float | None = None
    maximum: float | None = None


# 描述一个输入槽是否必填、是否接受字段列表。
@dataclass(frozen=True)
class Input:
    description: str
    required: bool = False
    list: bool = False  # True：字段列表（多角度、多时相）


# 将任务入口与依赖、参数和输入契约放在同一份注册信息中。
@dataclass(frozen=True)
class TaskSpec:
    name: str
    title: str
    description: str
    entry: str
    modules: tuple = ("numpy",)
    accelerators: tuple = ()  # 加速用的可选库（如 numba）：缺失时任务仍可运行，退回较慢的执行方式并写 degraded
    optional_modules: tuple = ()  # 推荐算法用的可选库：缺失时任务仍可运行，降级为备选算法并写 degraded（2026-12-08 起没有任务使用）
    packages: tuple = ("streamcore",)
    inputs: dict = field(default_factory=dict)
    parameters: dict = field(default_factory=dict)
    engine_fallback: str = ""  # 非空表示有 C++ 引擎对应实现（服务端可回退）
    notes: str = ""

    # 合并请求值与缺省值，显式 null 不覆盖已有的非空缺省值。
    def parameter_values(self, supplied: dict) -> dict:
        values = {key: param.default for key, param in self.parameters.items()}
        for key, value in supplied.items():
            # E1-2：显式传入 null 时不覆盖非 None 缺省值，避免后续 float(None) 导致任务崩溃（exit 3）。
            if value is None and key in self.parameters and self.parameters[key].default is not None:
                continue
            values[key] = value
        return values

    # 按“模块:符号”延迟加载执行函数，枚举任务时无需导入算法包。
    def function(self):
        module, name = self.entry.split(":")
        return getattr(importlib.import_module(module), name)

    # 将任务定义展开为供调用方展示和校验的字段说明。
    def describe(self) -> dict:
        return {
            "name": self.name, "title": self.title, "description": self.description,
            "modules": list(self.modules), "accelerators": list(self.accelerators), "optionalModules": list(self.optional_modules),
            "packages": list(self.packages),
            "engineFallback": self.engine_fallback or None, "notes": self.notes or None,
            "inputs": {k: {"description": v.description, "required": v.required, "list": v.list} for k, v in self.inputs.items()},
            "parameters": {k: {"type": v.type, "default": v.default, "description": v.description, "required": v.required,
                               **({"choices": list(v.choices)} if v.choices else {}),
                               **({"minimum": v.minimum} if v.minimum is not None else {}),
                               **({"maximum": v.maximum} if v.maximum is not None else {})}
                           for k, v in self.parameters.items()},
        }


# 逐项检查必填、类型与取值限制；通过时返回 None。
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
        raw = parameters.get(name)
        effective = param.default if raw is None else raw
        problem = _check_type(name, param, effective)
        if problem:
            errors.append(problem)
    for name in parameters:
        if name not in spec.parameters:
            warnings.append(f"任务 {spec.name} 不使用参数 {name}，已忽略")
    return errors, warnings


# 附加栅格波段与常量两种字段写法。
def _field_doc(text):
    return text + "；{file, band} 栅格或 {value} 常数"


# 归一化、TVDI、融合、时间合成：streamnormal/__init__（→ kernel、kernels）与 streamfusion.fusion 在模块级导入 scipy，
# streamcore.files（LS4T 文件工具，经 streamnormal、streamapps 等连带导入）在模块级导入 h5py；GeoTIFF 输入要 GDAL。
_LS4T_RASTER_MODULES = ("numpy", "scipy", "h5py", "osgeo")

# 导入名 → 安装用的包名（conda-forge / pip），--list-tasks / --status 的 modules[*].package 给出，供提示用户安装
MODULE_PACKAGES = {"numpy": "numpy", "scipy": "scipy", "h5py": "h5py", "osgeo": "gdal", "sklearn": "scikit-learn",
                   "numba": "numba", "jax": "jax", "pcse": "pcse"}


SPLIT_WINDOW_EMISSIVITY_PARAMETERS = {
    # 2026-12-10：混合像元发射率改用引擎同一套 TiRT 四组分；原 LS4T scatteringFactor 不再使用。
    # 2026-12-14：inv.split_window 与 sensors.read 的顺带 LST 共用这组参数和同一实现（inversion.split_window_emissivity）。
    "hotspot": Param("number", 0.2, "热点参数（与引擎 inversion.tirt.hotspot 缺省相同）", minimum=0, maximum=1),
    "defaultEmissivityShort": Param("number", 0.97, "既无有效发射率也无土壤/叶片发射率（或缺太阳几何）时使用的常数", minimum=0.5, maximum=1),
    "defaultEmissivityLong": Param("number", 0.975, "同上，长波段", minimum=0.5, maximum=1),
}

SPLIT_WINDOW = TaskSpec(
    name="inv.split_window", title="分裂窗地表温度",
    description="LS4T 广义分裂窗（8 项特征、视角插值、水汽分箱）。发射率可直接给两个波段的有效发射率，"
                "也可给土壤/叶片发射率、LAI 与太阳/观测几何（sza、saa、vaa），按引擎同一套 TiRT 四组分热权重"
                "（streaminv.rt.hom.component_emissivities）计算；缺太阳几何时按常数发射率并标注降级。"
                "直接给有效发射率时与引擎 runSplitWindow 结果口径相同。",
    entry="streamcore.tasks.inversion:split_window", modules=("numpy", "osgeo"), packages=("streamcore", "streaminv"),
    inputs={
        "btShort": Input(_field_doc("短波段（约 11 μm）大气顶亮温 K"), required=True),
        "btLong": Input(_field_doc("长波段（约 12 μm）大气顶亮温 K"), required=True),
        "emissivityShort": Input(_field_doc("短波段有效发射率")),
        "emissivityLong": Input(_field_doc("长波段有效发射率")),
        "soilEmissivityShort": Input(_field_doc("短波段土壤发射率（与 LAI、太阳几何一起用，替代有效发射率）")),
        "soilEmissivityLong": Input(_field_doc("长波段土壤发射率")),
        "leafEmissivityShort": Input(_field_doc("短波段叶片发射率")),
        "leafEmissivityLong": Input(_field_doc("长波段叶片发射率")),
        "lai": Input(_field_doc("叶面积指数")),
        "sza": Input(_field_doc("太阳天顶角 度；与 saa、vaa 一起用于四组分发射率")),
        "saa": Input(_field_doc("太阳方位角 度（自北起顺时针）")),
        "vaa": Input(_field_doc("观测方位角 度（自北起顺时针）")),
        "waterVapour": Input(_field_doc("柱水汽 cm；缺失时用参数 defaultWaterVapourCm 并标注降级")),
        "vza": Input(_field_doc("观测天顶角 度；缺失时按 0° 并标注降级")),
        "mask": Input(_field_doc("云/无效掩膜，非 0 为云")),
    },
    parameters={
        "coefficients": Param("path", None, "系数文件：LS4T .npz、引擎 JSON（viewZenithNodesDeg/waterVapourEdgesCm/coefficients）或旧版 SLSTR 66×15 文本", required=True),
        "defaultWaterVapourCm": Param("number", 2.0, "缺少水汽输入时使用的常数（cm）", minimum=0),
        **SPLIT_WINDOW_EMISSIVITY_PARAMETERS,
        "validRangeK": Param("number-list", list(_PRODUCT_RANGE_K), "有效地表温度范围 K"),
    },
    engine_fallback="stream-engine 分裂窗（runSplitWindow），只支持直接给有效发射率的写法",
)

# ---------------------------------------------------------------------------
# 组分温度（2026-12-06 单一参考原则）：两组分只有 SLSTR2.2，三组分只有 SLSTR3.2；任务不带版本或方法开关。
# 多版本的对比与分析在 LS4T 里做，有更好的算法时替换这里的参考实现。
# ---------------------------------------------------------------------------
# 补充双视角输入约定：既可按近天底、斜视传一对字段，也可共享单个字段。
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
    # 2026-12-08 参数统一：wavelengthUm 10.8 → 10.5；defaultEmissivitySoil 0.96 → 0.955；defaultEmissivityLeaf 0.98 → 0.975
    "wavelengthUm": Param("number", _LST_WAVELENGTH_UM, "反演波长 μm（辐射换算口径）", minimum=3, maximum=20),
    "observationType": Param("string", "lst", "输入温度的含义：lst（各视角已做大气与发射率校正的方向地表温度）或 "
                             "brightness_temperature（地表出射亮温）", choices=("lst", "brightness_temperature")),
    "defaultEmissivitySoil": Param("number", _SOIL_EMISSIVITY, "缺少土壤发射率时的常数", minimum=0.5, maximum=1),
    "defaultEmissivityLeaf": Param("number", _LEAF_EMISSIVITY, "缺少叶片发射率时的常数", minimum=0.5, maximum=1),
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
                # 2026-12-08 参数统一：validRangeK [285, 400] → 产品有效域 [200, 380]（inputMinimumK 285 是白天输入筛选，另一个变量，不改）
                "validRangeK": Param("number-list", list(_PRODUCT_RANGE_K), "四项终解（三个组分与混合土壤）的共同有效范围 K")},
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
        "auxiliary": Param("path", None, "LST 辅助文件（发射率、LAI、水汽；可另含太阳天顶角/太阳方位角/观测方位角波段 "
                                         "solar_zenith_deg、solar_azimuth_deg、view_azimuth_deg 或 sza、saa、vaa），可选"),
        "cloudMask": Param("path", None, "逐时次云掩膜栅格（如 MSG CLM 转成的 GeoTIFF：clm 波段按 EUMETSAT 编码 2=云、3=未处理，"
                                         "其他波段名非 0 为云），可选；只对提供逐时次云掩膜入口的读取器（MSG 原始输入）"),
        # 2026-12-15：MSG 原始输入（.nat）必需的静态几何 GeoTIFF（latitude_deg、longitude_deg、view_zenith_deg，可选 cloud_mask）；
        # 原先任务没有这个参数，读取器的 static_file 恒为空，MSG 原始输入必然失败
        "staticFile": Param("path", None, "MSG 原始输入的静态几何 GeoTIFF（含 latitude_deg、longitude_deg、view_zenith_deg 波段），"
                                          "读 MSG 原始 .nat 时必需；其他传感器不用"),
        "coefficients": Param("path", None, "分裂窗系数（LS4T .npz、引擎 JSON 或旧版 SLSTR 文本），可选；只对双通道传感器"),
        # 2026-12-14：顺带 LST 的发射率与 inv.split_window 同一实现、同一组参数（TiRT 四组分；缺太阳几何时按常数并标注降级）
        **SPLIT_WINDOW_EMISSIVITY_PARAMETERS,
        # 2026-12-08 参数统一：分裂窗 LST 有效域 [220, 365] → 产品有效域 [200, 380]
        "validRangeK": Param("number-list", list(_PRODUCT_RANGE_K), "有效地表温度范围 K"),
    },
)

# ---------------------------------------------------------------------------
# STREAM 植被生长模块（2026-12-08）：作物分支 growth.crop（自有：WOFOST 式物候与分配 + 光能利用率 + LINTUL 衰老 + 根区水桶），
# 森林分支 growth.forest（3-PG，自有实现）。PCSE 的 WOFOST 只在代码里作物候对照（streamgrowth.wofost），任务不用。
# ---------------------------------------------------------------------------
_WEATHER_DOC = ("逐日气象 CSV（date 或 year + doy、tmin、tmax、radiation MJ/m²/d、vap hPa 或 rh / tdew、wind m/s、rain mm；NASA POWER 的 CSV 可直接用；"
                "缺辐射、湿度、风速时估算并标注降级，缺降水时雨养改按无水分限制运行）")


# 说明任一栅格输入都会使任务切换为逐像元模式。
def _raster_doc(text):
    return text + "；{file, band} 栅格或 {value} 常数。给了任一栅格输入时任务按栅格（逐像元）模式运行"


CROP_GROWTH = TaskSpec(
    name="growth.crop", title="作物生长（STREAM 植被生长模块）",
    description="STREAM 植被生长模块的作物分支（自有实现）：WOFOST 式物候（积温、日长、春化），光能利用率驱动的干物质生产（截获 PAR × RUE × 温度、"
                "CO2、水分修正），按发育期分配到根、叶、茎、籽粒并在开花后转运茎储备，LINTUL 式叶片衰老，根区水桶（FAO-56 参考蒸散、"
                "雨养 / 自动灌溉 / 定时灌溉 / 水田）。逐日给出发育期、生育期、绿叶与枯叶 LAI、茎 / 穗面积、株高、根区含水量、水分胁迫、"
                "器官干重、产量，以及引擎用的 Cab、Vcmax25、Cdm、Cw。已标定小麦（冬、春）、玉米（夏、春）、水稻（单季、粳稻、双季早 / 晚）、大豆（春、夏）、棉花；"
                "其他作物用通用 C3 / C4 参数并标注。点模式输出 crop_daily.csv 与 stream_states.json；给了栅格输入时逐像元计算并按输出日期写 GeoTIFF。",
    entry="streamcore.tasks.growth_tasks:crop", modules=("numpy",), packages=("streamcore", "streamgrowth"),
    inputs={
        "sowingOffsetDays": Input(_raster_doc("各像元播种（出苗）日相对 startDate 的天数，可为负")),
        "wiltingPoint": Input(_raster_doc("凋萎点体积含水量")),
        "fieldCapacity": Input(_raster_doc("田间持水量体积含水量")),
        "saturation": Input(_raster_doc("饱和体积含水量")),
        "rootingDepthCm": Input(_raster_doc("土壤可扎根深度 cm")),
        "initialWaterFraction": Input(_raster_doc("初始根区可用水占田间可用水的比例 0–1")),
        "rueScale": Input(_raster_doc("管理 / 肥力系数（乘在光能利用率上，1 为标定水平）")),
        "mask": Input(_raster_doc("掩膜，非 0 为不计算")),
    },
    parameters={
        "weather": Param("path", None, _WEATHER_DOC, required=True),
        "latitude": Param("number", None, "纬度 度（日长、参考蒸散）", required=True, minimum=-90, maximum=90),
        "longitude": Param("number", 0.0, "经度 度（只作记录）", minimum=-180, maximum=180),
        "elevation": Param("number", 50.0, "海拔 m（参考蒸散）", minimum=-300, maximum=6000),
        "crop": Param("string", "wheat", "作物（已标定，也认中文名）：wheat 冬小麦（华北）、wheat-spring 春小麦（西北）、maize 夏玉米（华北）、"
                                         "maize-spring 春玉米（东北）、rice 单季稻（长江中下游）、rice-japonica 粳稻（东北）、rice-early / rice-late 双季早 / 晚稻、"
                                         "soybean 春大豆（东北）、soybean-summer 夏大豆（黄淮海）、cotton 棉花（新疆膜下滴灌）；generic-c3 / generic-c4 "
                                         "或其他名称用通用参数并标注（高粱、谷子、甘蔗按 C4）"),
        "startDate": Param("string", None, "播种日期 YYYY-MM-DD（水稻为移栽日）", required=True),
        "stopDate": Param("string", None, "仅点模式：推进至该日结束 YYYY-MM-DD；未收获时自动写出可续算的断点"),
        "checkpointIn": Param("path", None, "仅点模式：从日末断点次日续算；保留原 startDate 及历史气象，校验失败时标注并重算"),
        "startType": Param("string", None, "startDate 是播种（sowing）还是出苗 / 移栽（emergence）；缺省按作物（水稻为 emergence）",
                           choices=("sowing", "emergence")),
        "harvestDate": Param("string", None, "收获日期 YYYY-MM-DD；缺省为成熟后 harvestDelayDays 天"),
        "harvestDelayDays": Param("integer", 3, "没有给收获日期时，成熟到收获的天数", minimum=0, maximum=60),
        "maxDurationDays": Param("integer", 330, "出苗后最长天数（超过即收获）", minimum=30, maximum=400),
        "waterRegime": Param("string", None, "水分管理：rainfed 雨养、irrigated 自动灌溉、paddy 水田、potential 无水分限制；缺省按作物（水稻 paddy，其余 rainfed）",
                             choices=("rainfed", "irrigated", "paddy", "potential")),
        "irrigationEvents": Param("string-list", None, "定时灌溉 [\"YYYY-MM-DD:毫米\", ...]（rainfed / irrigated 时有效）"),
        "autoIrrigationThreshold": Param("number", 0.65, "自动灌溉：根区可用水比例低于它时灌到田间持水量", minimum=0.05, maximum=0.95),
        "soilTexture": Param("string", "medium", "土壤质地（决定凋萎点、田间持水量、饱和含水量）",
                             choices=("medium", "coarse", "medium-fine", "fine", "very-fine", "peat")),
        "wiltingPoint": Param("number", None, "凋萎点体积含水量（覆盖质地缺省值）", minimum=0.01, maximum=0.6),
        "fieldCapacity": Param("number", None, "田间持水量体积含水量", minimum=0.05, maximum=0.7),
        "saturation": Param("number", None, "饱和体积含水量", minimum=0.1, maximum=0.9),
        "rootingDepthCm": Param("number", 120.0, "土壤可扎根深度 cm", minimum=10, maximum=300),
        "initialWaterFraction": Param("number", 0.8, "初始根区可用水占田间可用水的比例", minimum=0, maximum=1),
        "rueScale": Param("number", 1.0, "管理 / 肥力系数（乘在光能利用率上）", minimum=0, maximum=3),
        "co2": Param("number", _CO2_PPM, "大气 CO2 ppm", minimum=150, maximum=2000),
        "tsum1": Param("number", None, "覆盖出苗-开花积温 TSUM1 °C·d（按当地物候标定用）", minimum=50, maximum=4000),
        "tsum2": Param("number", None, "覆盖开花-成熟积温 TSUM2 °C·d", minimum=50, maximum=4000),
        "maxCanopyHeightM": Param("number", None, "覆盖最大株高 HMAX m", minimum=0.05, maximum=6),
        "cropParameterOverrides": Param("path", None, "覆盖作物参数的 JSON 文件 {\"参数名\": 值}（参数名见 streamgrowth/data/crop_parameters.json）"),
        "cropLibrary": Param("path", None, "新增作物的参数文件 {\"crops\": {键: {...}}}（格式同 crop_parameters.json）"),
        "outputDates": Param("string-list", None, "栅格模式的输出日期 [\"YYYY-MM-DD\", ...]；缺省按 outputIntervalDays 间隔"),
        "outputIntervalDays": Param("integer", 10, "栅格模式缺省输出间隔 天", minimum=1, maximum=60),
    },
    notes="点模式与栅格模式共用同一个逐像元向量化的模型；同一景共用一个站点的气象。株高、茎 / 穗面积、Cab、Vcmax25、Cw、PROSPECT N 是按发育期的经验关系。"
          "物候实现与 PCSE WOFOST 7.2 对照：同一套物候参数下出苗、开花、成熟日期差 1–3 天（PCSE 把状态记在次日）。",
)
ORCHARD_GROWTH = TaskSpec(
    name="growth.orchard", title="果园生长（STREAM 植被生长模块）",
    description="STREAM 植被生长模块的果园分支（自有实现）：多年生果树，木质结构（树高、冠幅、覆盖度、枝干面积）按经营水平给定，冠层与果实逐年循环。"
                "积温物候（萌芽、盛花、果实成熟，限定采收窗口），落叶果树按积温展叶、按日长 / 霜冻落叶，常绿果树春梢更替老叶；"
                "光能利用率（成行树冠的聚集截获）驱动生产，盛花后按发育期分给果实；与作物分支共用根区水桶（雨养、自动 / 定时灌溉）。"
                "已标定苹果（黄土高原）、柑橘（赣南脐橙）；其他果树按落叶 / 常绿通用参数并标注。可连续跑多年。"
                "点模式输出 orchard_daily.csv、orchard_seasons.csv、stream_states.json；给了栅格输入时逐像元计算并写 GeoTIFF。",
    entry="streamcore.tasks.growth_tasks:orchard", modules=("numpy",), packages=("streamcore", "streamgrowth"),
    inputs={
        "cover": Input(_raster_doc("树冠投影覆盖度 0–1")),
        "treeHeight": Input(_raster_doc("树高 m")),
        "crownDiameter": Input(_raster_doc("冠幅 m")),
        "wiltingPoint": Input(_raster_doc("凋萎点体积含水量")),
        "fieldCapacity": Input(_raster_doc("田间持水量体积含水量")),
        "saturation": Input(_raster_doc("饱和体积含水量")),
        "rootingDepthCm": Input(_raster_doc("可扎根深度 cm")),
        "initialWaterFraction": Input(_raster_doc("初始根区可用水比例 0–1")),
        "rueScale": Input(_raster_doc("管理 / 肥力系数（乘在光能利用率上）")),
        "mask": Input(_raster_doc("掩膜，非 0 为不计算")),
    },
    parameters={
        "weather": Param("path", None, _WEATHER_DOC + "；最好从 1 月 1 日开始、覆盖整年", required=True),
        "latitude": Param("number", None, "纬度 度", required=True, minimum=-90, maximum=90),
        "elevation": Param("number", 50.0, "海拔 m（参考蒸散）", minimum=-300, maximum=6000),
        "orchard": Param("string", "apple", "果树：apple（苹果，黄土高原）、citrus（柑橘，赣南脐橙）已标定；generic-deciduous / generic-evergreen "
                                            "或其他名称用通用参数并标注（荔枝、龙眼、芒果、柚、枇杷按常绿）"),
        "cover": Param("number", None, "树冠投影覆盖度（缺省按果树参数 COVER）", minimum=0.05, maximum=1),
        "treeHeightM": Param("number", None, "树高 m（缺省按果树参数）", minimum=0.5, maximum=15),
        "crownDiameterM": Param("number", None, "冠幅 m（缺省按果树参数）", minimum=0.3, maximum=15),
        "laiMax": Param("number", None, "覆盖参考覆盖度下的地面尺度最大 LAI", minimum=0.3, maximum=10),
        "harvestDate": Param("string", None, "每年固定采收日 MM-DD；缺省为成熟即采收（限定在采收窗口内）"),
        "waterRegime": Param("string", None, "rainfed 雨养、irrigated 自动灌溉、potential 无水分限制；缺省按果树（rainfed）",
                             choices=("rainfed", "irrigated", "potential")),
        "irrigationEvents": Param("string-list", None, "定时灌溉 [\"YYYY-MM-DD:毫米\", ...]"),
        "autoIrrigationThreshold": Param("number", 0.6, "自动灌溉：根区可用水比例低于它时灌到田间持水量", minimum=0.05, maximum=0.95),
        "soilTexture": Param("string", "medium", "土壤质地", choices=("medium", "coarse", "medium-fine", "fine", "very-fine", "peat")),
        "wiltingPoint": Param("number", None, "凋萎点体积含水量", minimum=0.01, maximum=0.6),
        "fieldCapacity": Param("number", None, "田间持水量体积含水量", minimum=0.05, maximum=0.7),
        "saturation": Param("number", None, "饱和体积含水量", minimum=0.1, maximum=0.9),
        "rootingDepthCm": Param("number", 200.0, "可扎根深度 cm（果树取作物参数 RDMCR 与它的小者）", minimum=20, maximum=400),
        "initialWaterFraction": Param("number", 0.8, "初始根区可用水比例", minimum=0, maximum=1),
        "rueScale": Param("number", 1.0, "管理 / 肥力系数", minimum=0, maximum=3),
        "co2": Param("number", _CO2_PPM, "大气 CO2 ppm", minimum=150, maximum=2000),
        "orchardParameterOverrides": Param("path", None, "覆盖果树参数的 JSON 文件 {\"参数名\": 值}（参数名见 streamgrowth/data/orchard_parameters.json）"),
        "orchardLibrary": Param("path", None, "新增果树的参数文件 {\"orchards\": {键: {...}}}"),
        "outputDates": Param("string-list", None, "栅格模式的输出日期；缺省按 outputIntervalDays 间隔覆盖整个气象时段"),
        "outputIntervalDays": Param("integer", 10, "栅格模式缺省输出间隔 天", minimum=1, maximum=60),
    },
    notes="木质结构年内不变；参数按典型物候与单产量级标定，未与果园实测对比。同一景共用一个站点的气象。",
)

FOREST_GROWTH = TaskSpec(
    name="growth.forest", title="森林生长（STREAM 植被生长模块 · 3-PG）",
    description="STREAM 植被生长模块的森林分支（3-PG：3-PGpjs 的光能利用、冠层蒸腾、土壤水与生理修正，3-PGmix 的树高 / 冠幅 / 冠长异速关系），"
                "逐月给出株数、胸径、树高、冠幅、冠长、LAI、各器官生物量、GPP/NPP、蒸散、土壤可用水，以及按功能型的叶片参数。"
                "国内树种杉木、马尾松、桉树（尾巨桉）、杨树（欧美杨）、栎类（蒙古栎）按典型生长量级标定；另有蓝桉、欧洲赤松、欧洲山毛榉（与 r3PG 对照用）。"
                "其他树种按功能型取通用参数（常绿针叶 → 杉木、落叶阔叶 → 栎类、常绿阔叶 → 桉树）并标注，或用 speciesParameters 给参数文件。"
                "与 r3PG 对照逐月一致（生物量、结构、通量相对差 ≤ 1e-8）。核心逐像元向量化：点模式输出 forest_monthly.csv、forest_daily.csv"
                "（月末状态按日插值，字段与作物 / 果园统一）与 stream_states.json；给了任一栅格输入时为栅格模式，按输出日期写多波段 GeoTIFF。",
    entry="streamcore.tasks.growth_tasks:forest", modules=("numpy",), packages=("streamcore", "streamgrowth"),
    inputs={
        "standAge": Input(_raster_doc("林龄 年")),
        "stemsPerHa": Input(_raster_doc("株数 株/ha")),
        "dbhCm": Input(_raster_doc("平均胸径 cm（与 stemBiomass 二选一）")),
        "stemBiomass": Input(_raster_doc("干生物量（含枝、皮）t DM/ha")),
        "lai": Input(_raster_doc("LAI（落叶树给夏季值；与 foliageBiomass 二选一）")),
        "foliageBiomass": Input(_raster_doc("叶生物量 t DM/ha")),
        "rootBiomass": Input(_raster_doc("根生物量 t DM/ha")),
        "fertility": Input(_raster_doc("立地肥力等级 FR 0–1")),
        "aswMaxMm": Input(_raster_doc("最大土壤可用水 mm")),
        "aswInitialMm": Input(_raster_doc("初始土壤可用水 mm")),
        "wiltingPoint": Input(_raster_doc("凋萎点体积含水量（只用于把可用水换成体积含水量）")),
        "fieldCapacity": Input(_raster_doc("田间持水量体积含水量（同上）")),
        "speciesId": Input(_raster_doc("树种编号（含义由 speciesCodes 给出）")),
        "mask": Input(_raster_doc("掩膜，非 0 为不计算")),
    },
    parameters={
        "weather": Param("path", None, "气象 CSV：逐日（同 growth.crop）或逐月（year、month、tmin、tmax、rain mm/月、srad MJ/m²/d、"
                                        "frost_days 可缺、tmean 可缺、co2 可缺）", required=True),
        "latitude": Param("number", None, "纬度 度（昼长）", required=True, minimum=-90, maximum=90),
        "species": Param("string", None, "树种：cunninghamia-lanceolata（杉木）、pinus-massoniana（马尾松）、eucalyptus-urophylla-grandis（桉树）、"
                                         "populus-euramericana（杨树）、quercus-mongolica（栎类），也认中文名；另有 eucalyptus-globulus、pinus-sylvestris、"
                                         "fagus-sylvatica，或 speciesParameters 里的键；缺省或没有参数时按 functionalType"),
        "functionalType": Param("string", "evergreen-needleleaf", "功能型（树种没有参数时用）",
                                choices=("evergreen-needleleaf", "deciduous-broadleaf", "evergreen-broadleaf")),
        "speciesParameters": Param("path", None, "树种参数 JSON：{species: {键: {title, parameters}}} 新增树种，或 {parameters: {...}} 覆盖所选树种的部分参数"),
        "standAge": Param("number", 10.0, "起始林龄 年", minimum=0.1, maximum=500),
        "stemsPerHa": Param("number", 1500.0, "起始株数 株/ha", minimum=1, maximum=100000),
        "stemBiomass": Param("number", None, "起始干生物量（含枝、皮）t DM/ha；与 dbhCm 二选一", minimum=0.001),
        "dbhCm": Param("number", None, "起始平均胸径 cm（由干重异速关系换成干生物量）", minimum=0.1, maximum=300),
        "foliageBiomass": Param("number", None, "起始叶生物量 t DM/ha；与 lai 二选一", minimum=0),
        "lai": Param("number", None, "起始 LAI（由比叶面积换成叶生物量）", minimum=0, maximum=15),
        "rootBiomass": Param("number", None, "起始根生物量 t DM/ha；缺省为干生物量的 25%", minimum=0),
        "fertility": Param("number", 0.6, "立地肥力等级 FR（0–1）；国内树种按 0.5–0.7 标定", minimum=0, maximum=1),
        "soilClass": Param("string", "clay-loam", "土壤类别（决定土壤水分修正的形状）；species 表示用树种参数",
                           choices=("clay-loam", "sand", "sandy-loam", "clay", "species")),
        "aswMaxMm": Param("number", 150.0, "最大土壤可用水 mm", minimum=1, maximum=2000),
        "aswMinMm": Param("number", 0.0, "最小土壤可用水 mm", minimum=0, maximum=2000),
        "aswInitialMm": Param("number", None, "初始土壤可用水 mm；缺省为最大值", minimum=0, maximum=2000),
        "co2": Param("number", _CO2_PPM, "大气 CO2 ppm（逐月气象里有 co2 列时用该列）", minimum=150, maximum=2000),
        "waterLimited": Param("boolean", True, "考虑土壤水分限制（false 时 fSW = 1）"),
        "startYear": Param("integer", None, "只用这一年起的气象（起始林分对应该年 1 月）", minimum=1800, maximum=2300),
        "endYear": Param("integer", None, "只用到这一年的气象（如一个轮伐期结束）", minimum=1800, maximum=2300),
        "soilTexture": Param("string", "medium", "土壤质地（只用于把 3-PG 可用水换成与作物分支同口径的体积含水量）",
                             choices=("medium", "coarse", "medium-fine", "fine", "very-fine", "peat")),
        "wiltingPoint": Param("number", None, "凋萎点体积含水量（覆盖质地缺省值）", minimum=0.01, maximum=0.6),
        "fieldCapacity": Param("number", None, "田间持水量体积含水量（覆盖质地缺省值）", minimum=0.05, maximum=0.7),
        "speciesCodes": Param("string-list", None, "栅格模式的树种编号 [\"1:杉木\", \"2:马尾松\", ...]；编号缺失或不认识的像元用 species"),
        "outputDates": Param("string-list", None, "栅格模式的输出日期 [\"YYYY-MM-DD\", ...]；缺省为每年盛夏（北半球 7 月 1 日）加最后一个月末"),
        "chunkPixels": Param("integer", 200000, "栅格模式每批计算的像元数（控制内存）", minimum=1000, maximum=10000000),
    },
    notes="林分尺度（每个像元单树种、同龄林）。第一个月输出初始状态，月末状态按日期线性插值（落叶树的展叶、落叶分摊在 leafgrow / leaffall 月）。"
          "缺树高 / 冠幅 / 冠长异速参数时用经验关系（冠幅由林内树冠覆盖度 0.75 反推）并标注。同一景共用一个站点的气象。",
)


_SOIL_TEXTURES = ("medium", "coarse", "medium-fine", "fine", "very-fine", "peat")

GRASS_GROWTH = TaskSpec(
    name="growth.grass", title="草地生长（STREAM 植被生长模块）",
    description="STREAM 植被生长模块的草地分支（自有实现）：多年生草本与灌丛，积温返青、日长 / 霜冻枯黄，光能利用率生产，根与储藏库、"
                "立枯物（枯叶 LAI），放牧与刈割，与作物分支共用根区水桶。已标定典型草原（锡林浩特）、高寒草甸（海北）、灌丛、湿地草本、"
                "城市草坪（北京）。可连续跑多年。点模式输出 grass_daily.csv、grass_seasons.csv、stream_states.json；整景请用 growth.scene。",
    entry="streamcore.tasks.growth_tasks:grass_task", modules=("numpy",), packages=("streamcore", "streamgrowth"),
    inputs={},
    parameters={
        "weather": Param("path", None, _WEATHER_DOC + "；最好从 1 月 1 日开始，多跑一年起转", required=True),
        "latitude": Param("number", None, "纬度 度", required=True, minimum=-90, maximum=90),
        "elevation": Param("number", 50.0, "海拔 m（参考蒸散）", minimum=-300, maximum=6000),
        "grass": Param("string", "grass-temperate", "类型（也认中文）：grass-temperate 典型草原、grass-alpine 高寒草甸、shrub 灌丛、wetland 湿地草本、"
                                                      "lawn 城市草坪；其他名称按典型草原并标注"),
        "grazing": Param("number", None, "放牧：每天取食绿叶的比例（如 0.01）", minimum=0, maximum=0.2),
        "mowIntervalDays": Param("integer", None, "刈割间隔天数（0 不刈割；草坪缺省 15）", minimum=0, maximum=365),
        "mowingDates": Param("string-list", None, "每年固定刈割日 [\"MM-DD\", ...]（给了就不按间隔刈割）"),
        "waterRegime": Param("string", None, "rainfed 雨养、irrigated 自动灌溉、paddy 水分饱和、potential 不限水；缺省按类型",
                             choices=("rainfed", "irrigated", "paddy", "potential")),
        "soilTexture": Param("string", "medium", "土壤质地", choices=_SOIL_TEXTURES),
        "wiltingPoint": Param("number", None, "凋萎点体积含水量", minimum=0.01, maximum=0.6),
        "fieldCapacity": Param("number", None, "田间持水量体积含水量", minimum=0.05, maximum=0.7),
        "saturation": Param("number", None, "饱和体积含水量", minimum=0.1, maximum=0.9),
        "rootingDepthCm": Param("number", 100.0, "可扎根深度 cm（取类型参数 RDMCR 与它的小者）", minimum=10, maximum=400),
        "initialWaterFraction": Param("number", 0.8, "初始根区可用水比例", minimum=0, maximum=1),
        "rueScale": Param("number", 1.0, "管理 / 肥力系数", minimum=0, maximum=3),
        "co2": Param("number", _CO2_PPM, "大气 CO2 ppm", minimum=150, maximum=2000),
        "grassParameterOverrides": Param("path", None, "覆盖草地参数的 JSON 文件（参数名见 streamgrowth/data/grass_parameters.json）"),
    },
    notes="参数按典型物候与地上生物量量级标定，未与样地实测对比。",
)

_SCENE_PARAMETERS = {
    "classMap": Param("string-list", None, "土地覆盖规则，覆盖或补充缺省 IGBP 规则：[\"代码=分支:类型\", ...]，分支 crop / orchard / forest / grass / none；"
                                           "作物写播种季 \"12=crop:wheat@10-10,maize@06-15\"（轮作）或 \"12=crop:maize-spring@2019-05-01\"；"
                                           "末尾 *比例 为像元内植被比例（如 \"13=grass:lawn*0.3\"）"),
    "soilTexture": Param("string", "medium", "缺省土壤质地", choices=_SOIL_TEXTURES),
    "wiltingPoint": Param("number", None, "凋萎点体积含水量（全景缺省）", minimum=0.01, maximum=0.6),
    "fieldCapacity": Param("number", None, "田间持水量体积含水量（全景缺省）", minimum=0.05, maximum=0.7),
    "saturation": Param("number", None, "饱和体积含水量（全景缺省）", minimum=0.1, maximum=0.9),
    "co2": Param("number", _CO2_PPM, "大气 CO2 ppm", minimum=150, maximum=2000),
}
_SCENE_INPUTS = {
    "wiltingPoint": Input(_raster_doc("凋萎点体积含水量")),
    "fieldCapacity": Input(_raster_doc("田间持水量体积含水量")),
    "saturation": Input(_raster_doc("饱和体积含水量")),
    "rueScale": Input(_raster_doc("管理 / 肥力系数")),
    "standAge": Input(_raster_doc("森林林龄 年（缺省 30）")),
    "stemsPerHa": Input(_raster_doc("森林株数 株/ha（缺省 1000）")),
    "dbhCm": Input(_raster_doc("森林平均胸径 cm（缺省 18）")),
    "forestLai": Input(_raster_doc("森林起始夏季 LAI（缺省 3.5）")),
    "mask": Input(_raster_doc("掩膜，非 0 为不计算")),
}
_SCENE_DESCRIPTION = ("缺省按 IGBP：1、2 常绿针叶 / 阔叶林 → 森林（杉木 / 桉树参数），3、4、5 → 森林（栎类），6、7、8 → 灌丛，9、10 → 典型草原，"
                      "11 → 湿地草本，12 → 冬小麦–夏玉米轮作，14 → 同上（植被比例 0.6），13 城市 → 草坪（绿地比例 0.3），"
                      "0、15、16、17、18、255 → 不模拟。同一景共用一个站点的气象。")

SCENE_GROWTH = TaskSpec(
    name="growth.scene", title="整景植被生长（STREAM 植被生长模块）",
    description="STREAM 植被生长模块的整景入口：按土地覆盖栅格把每个像元分派到作物 / 果园 / 森林 / 草地分支（逐像元向量化），"
                "在输出日期写统一字段的多波段 GeoTIFF：LAI、枯叶 LAI、冠层高、覆盖度、根区土壤水分、水分胁迫、Cab、Vcmax25、状态码，"
                "另有 branch.tif、各地类规则与平均值表。" + _SCENE_DESCRIPTION,
    entry="streamcore.tasks.growth_tasks:scene_task", modules=("numpy", "osgeo"), packages=("streamcore", "streamgrowth"),
    inputs={"landCover": Input(_raster_doc("土地覆盖（IGBP 或 classMap 里的编码）；定义网格"), required=True), **_SCENE_INPUTS},
    parameters={
        "weather": Param("path", None, _WEATHER_DOC + "；要覆盖第一个输出日期之前至少一年（森林、草地、果园起转，冬小麦跨年）", required=True),
        "latitude": Param("number", None, "纬度 度", required=True, minimum=-90, maximum=90),
        "elevation": Param("number", 50.0, "海拔 m", minimum=-300, maximum=6000),
        "outputDates": Param("string-list", None, "输出日期 [\"YYYY-MM-DD\", ...]", required=True),
        **_SCENE_PARAMETERS,
    },
    notes="作物、果园、草地按日，森林按月（月末状态按日插值）。某个分支整体出错时只让对应像元为 NaN 并标注。",
)

STREAM_COUPLING = TaskSpec(
    name="growth.stream", title="植被生长 → STREAM 影像模拟",
    description="把植被生长模块接到 STREAM 遥感影像模拟：读取影像工程（stream-image-project），按它的地表类型栅格与过境日期"
                "（或 overpassDates 给的多个日期）运行整景植被生长，写出同网格的 LAI、根区土壤水分栅格（另有冠层高、覆盖度、Cab、Vcmax25 供参考），"
                "并生成新的影像工程 project_YYYYMMDD.json：LAI、土壤水分与逐像元植被参数（Cab、Cw、Cdm、Vcmax25、植被高度）换成植被生长的结果，"
                "EB 的土壤水分来源改为用户栅格，其余设置不变，"
                "可在影像工作台打开或用 stream-engine 直接运行。" + _SCENE_DESCRIPTION,
    entry="streamcore.tasks.growth_tasks:stream_task", modules=("numpy", "osgeo"), packages=("streamcore", "streamgrowth"),
    inputs=_SCENE_INPUTS,
    parameters={
        "project": Param("path", None, "STREAM 影像模拟工程（stream-project.json / project.json 或其目录）", required=True),
        "weather": Param("path", None, _WEATHER_DOC + "；要覆盖过境日之前至少一年", required=True),
        "latitude": Param("number", None, "纬度 度；缺省取地表类型栅格中心", minimum=-90, maximum=90),
        "elevation": Param("number", 50.0, "海拔 m", minimum=-300, maximum=6000),
        "overpassDates": Param("string-list", None, "要生成的日期 [\"YYYY-MM-DD\", ...]（过境时刻沿用工程的 UTC 时分）；缺省为工程的过境日"),
        "vegetationParameters": Param("boolean", True, "把逐像元植被参数（Cab、Cw、Cdm、Vcmax25、植被高度）写进生成的工程；false 时只写 LAI 与土壤水分"),
        "classTable": Param("path", None, "写进生成工程的用户地类参数文件（按地类码合并到引擎内置 classes.json）"),
        **_SCENE_PARAMETERS,
    },
    notes="叶片结构参数 N 与其他参数仍按地类（classes.json，可用 classTable 改）；不模拟的像元、无叶像元的植被参数为 NaN，由引擎按地类参数。",
)

CROP_TWIN = TaskSpec(
    name="twin.crop", title="作物地块数字孪生（逐日）",
    description="日初根区实测更新、冠层截留与作物生长双向反馈、实况续算、独立气象预测；玉米可输出逐日三维工程。",
    entry="streamcore.tasks.twin_tasks:crop_twin", packages=CROP_GROWTH.packages,
    parameters={
        **{k: v for k, v in CROP_GROWTH.parameters.items() if k not in ('stopDate', 'outputDates', 'outputIntervalDays', 'checkpointIn')},
        "crop": Param("string", "maize", CROP_GROWTH.parameters["crop"].description),
        "asOf": Param("string", None, "实况截止日 YYYY-MM-DD（含当天）", required=True),
        "fieldId": Param("string", None, "稳定地块标识，隔离对象与历史；缺省按位置、作物和播种日确定"),
        "eventsFile": Param("path", None, "全季管理事件 JSON 数组，支持灌溉和按对象移除 / 恢复"),
        "utcOffsetHours": Param("number", None, "气象日相对 UTC 的固定时差（小时）。事件时间带时区时需指定", minimum=-12, maximum=14),
        "inputNote": Param("string", None, "输入来源与适用限制，随时间轴和三维工程保留"),
        "observations": Param("path", None, "日初根区观测 CSV：date,root_moisture,qa（体积比，0 合格）"),
        "checkpointIn": Param("path", None, "上一期实况 history.json；缺省在同一输出目录自动找较早的实况"),
        "canopyCapacityMmPerLai": Param("number", 0.2, "日冠层水库每单位绿叶 LAI 的最大蓄水 mm，0 关闭截留", minimum=0, maximum=5),
        "forecastWeather": Param("path", None, "预报逐日气象 CSV，未覆盖日采用无雨持续情景"),
        "forecastDays": Param("integer", 0, "从最后实况日次日算起的预测天数", minimum=0, maximum=90),
        "sceneTemplate": Param("path", None, "001-maize/stage-01 三维工程；不填则仅计算逐日序列"),
        "sceneModel": Param("string", "voxelrt", "三维快照模型；voxelEB 缺少对应日期气象时退回 VoxelRT",
                            choices=("voxelrt", "voxeleb", "facetrt")),
        "voxelMeteo": Param("path", None, "VoxelEB 逐节点气象表；可在路径中写 {date} 代表 YYYY-MM-DD，日序须匹配"),
        "voxelSizeM": Param("number", None, "体元边长（米）；默认沿用模板", minimum=0.01, maximum=100),
        "survey": Param("path", None, "玉米单株调查或归一化点云 CSV；未提供时用模板示例位置"),
        "surveyDate": Param("string", None, "测量日期 YYYY-MM-DD（提供调查表时必填）"),
        "sceneDates": Param("string-list", None, "输出三维工程的日期列表；缺省实况末日及预测末日"),
    },
)

TASKS: dict[str, TaskSpec] = {spec.name: spec for spec in (SPLIT_WINDOW, LSCT2, LSCT3, ANGLE, TIME, TVDI, STREAM_PROJECT,
                                                            DOWNSCALE, FUSION, TEMPORAL, MONTHLY, SENSOR_READ,
                                                            CROP_GROWTH, ORCHARD_GROWTH, FOREST_GROWTH, GRASS_GROWTH, SCENE_GROWTH,
                                                            STREAM_COUPLING, CROP_TWIN)}


# 以任务名为唯一键登记定义，同名条目会被替换。
def register(spec: TaskSpec) -> None:
    TASKS[spec.name] = spec


def module_states() -> dict:
    """注册表里出现的全部第三方库（必需的 modules 与加速用的 accelerators）是否可用及版本。会真的导入各库。
    package 是安装用的包名（导入名 osgeo 对应 gdal、sklearn 对应 scikit-learn）。"""
    from .. import optional
    names = sorted({name for spec in TASKS.values() for name in (*spec.modules, *spec.accelerators, *spec.optional_modules)})

    # 同一库有多种用途时，优先标记为必需，其次为可选，最后为加速。
    def role(name):
        if any(name in spec.modules for spec in TASKS.values()):
            return "required"
        if any(name in spec.optional_modules for spec in TASKS.values()):
            return "optional"
        return "accelerator"
    return {name: {**optional.module_state(name), "role": role(name), "package": MODULE_PACKAGES.get(name, name)} for name in names}


def missing_modules(spec: TaskSpec, states: dict) -> tuple[list, list]:
    """(缺失的必需库, 缺失的加速库)。"""
    return ([name for name in spec.modules if not states[name]["available"]],
            [name for name in spec.accelerators if not states[name]["available"]])


def missing_optional(spec: TaskSpec, states: dict) -> list:
    """缺失的可选库（推荐算法用；缺了任务照常运行、降级为备选算法）。"""
    return [name for name in spec.optional_modules if not states[name]["available"]]


def describe_all() -> dict:
    """任务表。modules：各库是否可用及版本（role = required 表示至少有一个任务必须用它，accelerator 表示只用于加速，
    optional 表示推荐算法用、缺了降级）；每个任务的 missingModules（缺了不能运行）、missingAccelerators（缺了照常运行但较慢）、
    missingOptional（缺了照常运行、改用备选算法）供界面提示用户安装。"""
    states = module_states()
    tasks = []
    for name in sorted(TASKS):
        entry = TASKS[name].describe()
        entry["missingModules"], entry["missingAccelerators"] = missing_modules(TASKS[name], states)
        entry["missingOptional"] = missing_optional(TASKS[name], states)
        tasks.append(entry)
    return {"kind": "stream-python-tasks", "schemaVersion": 1, "modules": states, "tasks": tasks}
