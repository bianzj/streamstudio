# -*- coding: utf-8 -*-
"""可选第三方库的导入（StreamStudio 自有模块，不来自 LS4T）。

tools/sync-ls4t.py 把同步代码里映射表 optionalImports 列出的库（目前只有 ``import rasterio`` 与 ``from numba import njit``）
的模块级导入改写成这里的调用；StreamStudio 自有模块也可直接用（如 lsct3_scene_kernel 的 numba）。库存在时得到真正的模块或对象；库缺失时
包照常导入，用到时抛出写明缺什么、影响哪项功能的 ImportError，或退回到映射表指定的替代实现
（例如 numba.njit 退回为不加速的原函数）。缺失与退回都记在 ``MISSING`` 里，任务调度把它写进结果摘要。

这里只管“可选”的库。任务必需的库（h5py、scipy、GDAL 等）照常 import，缺了任务无法运行；它们由任务注册表
（streamcore.tasks 的 TaskSpec.modules）声明，``--list-tasks`` / ``--status`` 据此报告缺哪些库，由用户自己安装。
"""
from __future__ import annotations

import importlib
import os
import sys
import tempfile
import types

# 名称 → 说明；只记录本进程里实际遇到的缺失或退回
MISSING: dict[str, str] = {}


def _is_stub(module) -> bool:
    """只找到占位模块（没有 __spec__、__file__、__path__）的情况，例如别的代码在库缺失时往 sys.modules 里塞的空模块；按缺失处理。"""
    return getattr(module, "__spec__", None) is None and not hasattr(module, "__file__") and not hasattr(module, "__path__")


class MissingModule(types.ModuleType):
    """缺失库的占位：导入时不报错，访问任何属性时给出明确的 ImportError。"""

    # 暂存缺失模块名、用途和底层错误，待调用时报告。
    def __init__(self, name: str, feature: str, error: str = ""):
        super().__init__(name)
        self.__dict__["_missing_name"] = name
        self.__dict__["_missing_feature"] = feature
        self.__dict__["_missing_error"] = error

    # 特殊属性查询按 Python 约定报 AttributeError，其他缺失属性说明依赖错误。
    def __getattr__(self, attribute):
        if attribute.startswith("__") and attribute.endswith("__"):
            raise AttributeError(attribute)
        raise ImportError(
            f"{self._missing_name} 不可用（{self._missing_feature or '可选依赖'}）；"
            f"当前 Python 环境没有安装或无法加载此库。{self._missing_error}".strip())

    # 使可用性分支将缺失模块判为假。
    def __bool__(self):
        return False


class MissingAttribute:
    """缺失库里某个名字的占位：调用或取属性时报错。"""

    # 保留全限定符号名和依赖用途，供延迟报错。
    def __init__(self, module: str, name: str, feature: str):
        self._label = f"{module}.{name}"
        self._feature = feature

    # 以实际请求的符号名报告可选库不可用。
    def _fail(self):
        raise ImportError(f"{self._label} 不可用（{self._feature or '可选依赖'}）；当前 Python 环境没有安装或无法加载此库。")

    # 在首次调用占位符时抛出依赖错误。
    def __call__(self, *args, **kwargs):
        self._fail()

    # 允许反射探测特殊属性，普通访问转为显式依赖错误。
    def __getattr__(self, attribute):
        if attribute.startswith("__") and attribute.endswith("__"):
            raise AttributeError(attribute)
        self._fail()

    # 缺失符号不应通过布尔可用性判断。
    def __bool__(self):
        return False


def _passthrough_decorator(*args, **kwargs):
    """numba.njit 的退回：支持 @njit 与 @njit(cache=True) 两种写法，原样返回函数。"""
    if len(args) == 1 and callable(args[0]) and not kwargs:
        return args[0]
    return lambda function: function


FALLBACKS = {"passthrough_decorator": _passthrough_decorator}


DISABLED_ENV = "STREAM_STUDIO_PYTHON_DISABLED_MODULES"


def disabled(name: str) -> bool:
    """环境变量 STREAM_STUDIO_PYTHON_DISABLED_MODULES（逗号分隔的顶层包名，如 "numba"）列出的库按缺失处理。
    排障与测试用：不卸载库就能走“缺这个库”的路径（只对经本模块导入的可选库有效）。"""
    names = {item.strip() for item in os.environ.get(DISABLED_ENV, "").split(",")}
    return name.split(".")[0] in names


# 先应用禁用名单，首次加载 Numba 前准备缓存目录。
def _import(name: str):
    if disabled(name):
        raise ImportError(f"已由环境变量 {DISABLED_ENV} 停用")
    if name.split(".")[0] == "numba" and "numba" not in sys.modules:
        ensure_numba_cache_dir()
    return importlib.import_module(name)


# 实际创建临时文件来探测目录写权限。
def _writable(directory: str) -> bool:
    try:
        os.makedirs(directory, exist_ok=True)
        with tempfile.TemporaryFile(dir=directory):
            pass
        return True
    except OSError:
        return False


def ensure_numba_cache_dir() -> str | None:
    """给 numba 的磁盘缓存（@njit(cache=True)）定一个用户可写的目录；须在导入 numba 之前调用。

    numba 缺省把缓存写在源文件旁的 __pycache__，装到 Program Files 后不可写。环境变量 NUMBA_CACHE_DIR 已设置时不动
    （服务端桥接层 server/python-bridge.mjs 会设）；未设置时依次试 <STREAM_STUDIO_DATA_ROOT 或 %LOCALAPPDATA%\\StreamStudio>\\numba-cache、
    系统临时目录下的 StreamStudio\\numba-cache，取第一个可写的；都不可写就不设置，由 numba 自己决定。返回最终的目录或 None。"""
    current = os.environ.get("NUMBA_CACHE_DIR")
    if current:
        return current
    roots = [os.environ.get("STREAM_STUDIO_DATA_ROOT")]
    if os.environ.get("LOCALAPPDATA"):
        roots.append(os.path.join(os.environ["LOCALAPPDATA"], "StreamStudio"))
    roots.append(os.path.join(tempfile.gettempdir(), "StreamStudio"))
    for root in roots:
        if root and _writable(os.path.join(root, "numba-cache")):
            os.environ["NUMBA_CACHE_DIR"] = os.path.join(root, "numba-cache")
            return os.environ["NUMBA_CACHE_DIR"]
    return None


# 导入失败或导入结果只是占位模块时均视为不可用。
def available(name: str) -> bool:
    try:
        module = _import(name)
    except Exception:
        return False
    return not _is_stub(module)


def module_state(name: str) -> dict:
    """一个库是否可用及版本：{"available": bool, "version": str | None, "error": str（不可用时）}。会真的导入该库。"""
    try:
        module = _import(name)
        if _is_stub(module):
            raise ImportError("只找到占位模块")
    except Exception as exc:  # noqa: BLE001  缺库或库本身加载失败（DLL 等）
        return {"available": False, "version": None, "error": f"{type(exc).__name__}: {exc}"}
    version = getattr(module, "__version__", None)
    return {"available": True, "version": None if version is None else str(version)}


def optional_module(name: str, feature: str = "", bind_top: bool = False):
    """``import name`` 的可选版本。bind_top=True 对应不带 as 的 ``import a.b``（绑定顶层包 a）。"""
    try:
        module = _import(name)
        if _is_stub(module):
            raise ImportError("只找到占位模块")
        return importlib.import_module(name.split(".")[0]) if bind_top else module
    except Exception as exc:  # 缺库或库本身加载失败（DLL 等）都按缺失处理
        MISSING[name] = feature or str(exc)
        top = name.split(".")[0] if bind_top else name
        return MissingModule(top, feature, f"（{type(exc).__name__}: {exc}）")


def optional_attr(module: str, name: str, feature: str = "", fallback: str | None = None):
    """``from module import name`` 的可选版本；fallback 是 FALLBACKS 里的替代实现名。"""
    try:
        loaded = _import(module)
        if _is_stub(loaded):
            raise ImportError("只找到占位模块")
        return getattr(loaded, name)
    except Exception as exc:
        if fallback:
            MISSING[f"{module}.{name}"] = f"{feature}；已退回 {fallback}"
            return FALLBACKS[fallback]
        MISSING[f"{module}.{name}"] = feature or str(exc)
        return MissingAttribute(module, name, feature)
