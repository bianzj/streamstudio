"""参数空间定义。

每个参数有物理取值范围 [lo, hi]；log=True 时在对数坐标上归一化（电阻、风速倍率等跨度大的量）。
代理和反演都在归一化坐标 u ∈ [0, 1]^d 中工作，物理量只出现在写入工程文件与报告里。

两类参数：
- 待反演参数（role="state"）：叶片 Vcmax、Ball-Berry 斜率、土壤导热率、土壤表面阻抗；
- 强迫扰动（role="forcing"）：气温偏移、风速倍率、下行短波倍率。反演时通常当作已知（测站给定）
  或带紧先验的干扰量，训练代理时一并采样，使代理能在不同天气下使用。
"""
from __future__ import annotations

import math
import re
import warnings
from dataclasses import dataclass
from typing import Callable

import numpy as np


# 描述一个参数的物理边界、缺省值、作用和线性或对数坐标变换。
@dataclass(frozen=True)
class Param:
    name: str
    lo: float
    hi: float
    default: float
    role: str          # "state" | "forcing"
    unit: str
    log: bool = False
    note: str = ""

    # 把物理值映射到单位坐标，对数参数先取对数；不在此处截断越界值。
    def to_unit(self, value):
        value = np.asarray(value, dtype=float)
        if self.name == "bsm_smc" and not np.all(np.isfinite(value) & (value >= 0.0) & (value <= 1.0)):
            raise ValueError("bsm_smc 须为 [0, 1] 内的体积分数 m³/m³")
        if self.log:
            return (np.log(value) - math.log(self.lo)) / (math.log(self.hi) - math.log(self.lo))
        return (value - self.lo) / (self.hi - self.lo)

    # 将单位坐标还原到物理范围，对数参数在插值后取指数。
    def from_unit(self, u):
        u = np.asarray(u, dtype=float)
        if self.log:
            return np.exp(math.log(self.lo) + u * (math.log(self.hi) - math.log(self.lo)))
        return self.lo + u * (self.hi - self.lo)


# 参数空间。v1：feb_crop 两节点原型（2026-11-27 第一版）；v2：再加 BSM 光谱土壤含水量（48 节点日循环）。
# 默认值等于示例工程里的设置。代码一律通过 P.PARAMS / P.NAMES / P.BY_NAME 取当前空间，
# 用 set_space() 切换；Surrogate.load 会按模型里保存的参数名自动切换。
_COMMON: tuple[Param, ...] = (
    Param("vcmax", 25.0, 120.0, 60.0, "state", "umol m-2 s-1", note="materials[leaf_c4].params.Vcmax"),
    Param("ball_berry_m", 2.0, 9.0, 4.0, "state", "-", note="materials[leaf_c4].params.m"),
    Param("soil_lambda", 0.4, 2.5, 1.0, "state", "W m-1 K-1", note="materials[soilset].params.lambdas（土壤导热率）"),
    Param("soil_rss", 500.0, 6000.0, 2000.0, "state", "s m-1", log=True, note="materials[soilset].params.rss"),
)
_FORCING: tuple[Param, ...] = (
    Param("d_ta", -4.0, 4.0, 0.0, "forcing", "K", note="气象文件 Ta 列整体偏移"),
    Param("u_scale", 0.5, 2.0, 1.0, "forcing", "-", log=True, note="气象文件风速列倍率"),
    Param("rin_scale", 0.6, 1.05, 1.0, "forcing", "-", note="气象文件下行短波列倍率"),
)
# 只改物理单位，不改变训练空间：θ=0.05–0.40，低于 0.05 的干土光谱对水分导数为 0。
_BSM_SMC = Param("bsm_smc", 0.05, 0.40, 0.25, "state", "m3/m3", note="spectra[soil].params.SMC（BSM 反射率与 TIR 发射率）")
SPACES: dict[str, tuple[Param, ...]] = {
    "v1": _COMMON + _FORCING,
    "v2": _COMMON + (_BSM_SMC,) + _FORCING,
}
SPACE = "v1"
PARAMS: tuple[Param, ...] = SPACES[SPACE]
NAMES = tuple(p.name for p in PARAMS)
BY_NAME = {p.name: p for p in PARAMS}


# 切换全局参数空间并同步刷新参数顺序、名称和索引表。
def set_space(name: str) -> None:
    global SPACE, PARAMS, NAMES, BY_NAME
    if name not in SPACES:
        raise KeyError(f"未知参数空间 {name}（可选 {sorted(SPACES)}）")
    SPACE, PARAMS = name, SPACES[name]
    NAMES = tuple(p.name for p in PARAMS)
    BY_NAME = {p.name: p for p in PARAMS}


def set_space_for(names) -> None:
    """按参数名列表找到对应空间（读旧模型/数据时用）。"""
    for key, space in SPACES.items():
        if tuple(p.name for p in space) == tuple(names):
            set_space(key)
            return
    raise KeyError(f"没有与参数名 {list(names)} 匹配的参数空间")


# 按当前参数空间生成从参数名到物理缺省值的字典。
def defaults() -> dict[str, float]:
    return {p.name: p.default for p in PARAMS}


def moisture_metadata(metadata: dict) -> dict:
    """只迁移显式标注 % 的代理物理边界，不修改源工件和网络使用的归一化坐标。"""
    if "bsm_smc" not in metadata["param_names"]:
        return metadata
    params = [dict(p) for p in metadata.get("params", [])]
    entries = [p for p in params if p["name"] == "bsm_smc"]
    if len(entries) != 1 or entries[0].get("unit") not in ("%", "m3/m3"):
        raise ValueError("代理 bsm_smc 缺失单位或单位未知，无法验证训练空间")
    entry = entries[0]
    if entry["unit"] == "%":
        warnings.warn("旧代理 bsm_smc 物理边界由 % 转为 m³/m³，归一化坐标不变", UserWarning, stacklevel=2)
        entry.update(unit="m3/m3", lo=entry["lo"] / 100.0, hi=entry["hi"] / 100.0)
    if entry.get("log") or (entry["lo"], entry["hi"]) != (_BSM_SMC.lo, _BSM_SMC.hi):
        raise ValueError("代理 bsm_smc 训练空间与当前参数边界不一致")
    return dict(metadata, params=params)


# 依照固定名称顺序，将物理参数字典打包成单位空间向量。
def to_unit(theta: dict[str, float]) -> np.ndarray:
    return np.array([BY_NAME[n].to_unit(theta[n]) for n in NAMES], dtype=float)


# 按当前名称顺序反变换单位空间向量，返回标量物理参数字典。
def from_unit(u) -> dict[str, float]:
    u = np.asarray(u, dtype=float)
    return {n: float(BY_NAME[n].from_unit(u[i])) for i, n in enumerate(NAMES)}


# 按材料名查找工程配置，找不到时明确抛出键错误。
def _material(project: dict, name: str) -> dict:
    for item in project["configuration"]["materials"]:
        if item["name"] == name:
            return item
    raise KeyError(f"工程里没有材料 {name}")


def apply_to_project(project: dict, theta: dict[str, float]) -> None:
    """把状态参数写进工程 JSON（就地修改）。强迫参数由 apply_to_meteo 处理。"""
    cfg = project["configuration"]
    if "bsm_smc" in theta and (isinstance(theta["bsm_smc"], bool) or not 0.0 <= float(theta["bsm_smc"]) <= 1.0):
        raise ValueError("bsm_smc 须为 [0, 1] 内的体积分数 m³/m³")
    legacy = "soilMoistureUnit" not in cfg
    if not legacy and cfg["soilMoistureUnit"] != "m3/m3":
        raise ValueError("configuration.soilMoistureUnit 必须为 m3/m3")
    for item in (*cfg.get("spectra", ()), *cfg["materials"]):
        params = item.get("params") or {}
        for key in ("SMC", "Satwater"):
            if params.get(key) is None:
                continue
            if isinstance(params[key], bool):
                raise ValueError(f"{item['name']}.{key} 必须是数值，不接受布尔值")
            value = float(params[key])
            if legacy and 1.0 < value <= 100.0:
                warnings.warn(f"旧工程 {item['name']}.{key} 由 {value}% 转为 {value / 100.0} m³/m³", UserWarning, stacklevel=2)
                value /= 100.0
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{item['name']}.{key} 须为 [0, 1] 内的体积分数 m³/m³")
            params[key] = value
    cfg["soilMoistureUnit"] = "m3/m3"
    leaf = _material(project, "leaf_c4")["params"]
    leaf["Vcmax"] = float(theta["vcmax"])
    leaf["m"] = float(theta["ball_berry_m"])
    soil = _material(project, "soilset")["params"]
    # 2026-12-16：2.3.0 起 Soil 缺省启用 Sellers/Johansen 会覆盖 rss/lambdas；显式设为 constant 才按采样值运行。
    soil["soilThermalMethod"] = "constant"
    soil["soilResistanceMethod"] = "constant"
    soil.pop("thermalMethod", None)
    soil.pop("rssMethod", None)
    soil["lambdas"] = float(theta["soil_lambda"])
    soil["rss"] = float(theta["soil_rss"])
    if "bsm_smc" in theta:
        spectral = [s for s in project["configuration"]["spectra"] if s["name"] == "soil" and s.get("model") == "BSM"]
        if not spectral:
            raise KeyError("工程里没有 BSM 光谱 soil")
        spectral[0]["params"]["SMC"] = float(theta["bsm_smc"])


_NUMBER = re.compile(r"\S+")


def apply_to_meteo(text: str, theta: dict[str, float]) -> str:
    """气象文件：首行记录数，之后每行 JulianTime Ta ea p u Rin Rli [Rb Rd]。

    只改 Ta（偏移）、u（倍率）、Rin 与可选的 Rb/Rd（同一倍率，保持直散比例）。
    Rli 与 ea 不变：气温偏移因此同时改变饱和差（相对湿度随之变化），这是有意的。
    """
    d_ta, u_scale, rin_scale = float(theta["d_ta"]), float(theta["u_scale"]), float(theta["rin_scale"])
    lines = text.splitlines()
    out = [lines[0]]
    for line in lines[1:]:
        cols = line.split()
        if len(cols) < 7:
            out.append(line)
            continue
        cols[1] = f"{float(cols[1]) + d_ta:.6g}"
        cols[4] = f"{float(cols[4]) * u_scale:.6g}"
        cols[5] = f"{float(cols[5]) * rin_scale:.6g}"
        if len(cols) >= 9:
            cols[7] = f"{float(cols[7]) * rin_scale:.6g}"
            cols[8] = f"{float(cols[8]) * rin_scale:.6g}"
        out.append(" ".join(cols))
    return "\n".join(out) + "\n"


def sobol_unit(n: int, seed: int, dims: int | None = None) -> np.ndarray:
    """n 个 Sobol 点（带扰动，n 取 2 的幂时平衡性最好）。"""
    from scipy.stats import qmc
    d = dims or len(PARAMS)
    return qmc.Sobol(d=d, scramble=True, seed=seed).random(n)
