# -*- coding: utf-8 -*-
"""WOFOST 7.2（经 PCSE 调用）的对照接口：作物参数获取、天气/土壤/农事组装、逐日运行。

第③层（只在代码里）：任务不用它；用来核对 STREAM 植被生长模块作物分支的物候实现（同一套物候参数下出苗、开花、成熟日期应一致）。

PCSE（Python Crop Simulation Environment，瓦赫宁根大学，EUPL-1.2）作为外部库原样调用，不修改、不随仓库分发。
作物参数用 WOFOST_crop_parameters（wofost72 分支，YAML）。参数文件按以下顺序找，找不到就交给调用方降级：
1. 请求参数 cropParameterDir（本地目录，含 crops.yaml 与各作物 YAML）；
2. 缓存目录 <数据根>/wofost-crop-parameters/wofost72（数据根：STREAM_STUDIO_DATA_ROOT，否则 %LOCALAPPDATA%/StreamStudio）；
3. 依次从 GitHub raw 与 jsDelivr 镜像下载到缓存目录（国内常连不上 raw.githubusercontent.com，所以带镜像）。
"""
from __future__ import annotations

import datetime as dt
import os
import tempfile
from pathlib import Path

from .soils import SOIL_TEXTURES  # noqa: F401  （对照脚本用）

PARAMETER_BRANCH = "wofost72"
PARAMETER_MIRRORS = (
    "https://raw.githubusercontent.com/ajwdewit/WOFOST_crop_parameters/{branch}/{file}",
    "https://fastly.jsdelivr.net/gh/ajwdewit/WOFOST_crop_parameters@{branch}/{file}",
    "https://cdn.jsdelivr.net/gh/ajwdewit/WOFOST_crop_parameters@{branch}/{file}",
)

# 按环境配置选择本地数据根目录，必要时使用临时目录。
def data_root() -> Path:
    root = os.environ.get("STREAM_STUDIO_DATA_ROOT")
    if root:
        return Path(root)
    local = os.environ.get("LOCALAPPDATA")
    return Path(local) / "StreamStudio" if local else Path(tempfile.gettempdir()) / "StreamStudio"


# 按参数分支隔离 WOFOST 作物库缓存。
def parameter_cache_dir() -> Path:
    return data_root() / "wofost-crop-parameters" / PARAMETER_BRANCH


# 同时检查品种索引和相应的作物参数文件是否齐备。
def _has_parameters(directory: Path) -> bool:
    if not (directory / "crops.yaml").is_file():
        return False
    try:
        import yaml
        crops = yaml.safe_load((directory / "crops.yaml").read_text(encoding="utf-8"))["available_crops"]
    except Exception:  # noqa: BLE001
        return False
    return all((directory / f"{name}.yaml").is_file() for name in crops)


def download_parameters(target: Path, log=print, timeout=30) -> str:
    """把 wofost72 分支的 crops.yaml 与全部作物 YAML 下载到 target。返回成功的镜像地址模板；全失败抛 RuntimeError。"""
    import requests
    import yaml
    target.mkdir(parents=True, exist_ok=True)
    errors = []
    for template in PARAMETER_MIRRORS:
        try:
            # 按选定分支读取参数文本，HTTP 失败直接抛出异常。
            def get(name):
                response = requests.get(template.format(branch=PARAMETER_BRANCH, file=name), timeout=timeout)
                response.raise_for_status()
                return response.text
            index = get("crops.yaml")
            crops = yaml.safe_load(index)["available_crops"]
            files = {name: get(f"{name}.yaml") for name in crops}
            for name, text in files.items():
                (target / f"{name}.yaml").write_text(text, encoding="utf-8")
            (target / "crops.yaml").write_text(index, encoding="utf-8")
            (target / "SOURCE.txt").write_text(
                f"WOFOST_crop_parameters ({PARAMETER_BRANCH}) downloaded {dt.datetime.now().isoformat(timespec='seconds')}\n"
                f"from {template}\nhttps://github.com/ajwdewit/WOFOST_crop_parameters\n", encoding="utf-8")
            return template
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{template.split('/')[2]}: {type(exc).__name__}")
            log(f"作物参数下载失败（{errors[-1]}: {str(exc)[:120]}），换下一个镜像")
    raise RuntimeError("WOFOST 作物参数下载失败（" + "、".join(errors) + "）；可把 WOFOST_crop_parameters 的 wofost72 分支放到本地并用 cropParameterDir 指定")


def locate_parameters(explicit: str | None, log=print) -> tuple[Path, str]:
    """返回 (参数目录, 来源说明)。找不到且下载失败时抛 RuntimeError。"""
    if explicit:
        path = Path(explicit)
        if _has_parameters(path):
            return path, f"本地目录 {path}"
        log(f"cropParameterDir={path} 里没有完整的 crops.yaml 与作物 YAML，改用缓存")
    cache = parameter_cache_dir()
    if _has_parameters(cache):
        return cache, f"缓存 {cache}"
    template = download_parameters(cache, log=log)
    return cache, f"下载自 {template.split('/')[2]}，缓存到 {cache}"


# 从本地 YAML 库提取各作物可选品种名称。
def crop_varieties(directory: Path) -> dict:
    import yaml
    result = {}
    crops = yaml.safe_load((directory / "crops.yaml").read_text(encoding="utf-8"))["available_crops"]
    for name in crops:
        data = yaml.safe_load((directory / f"{name}.yaml").read_text(encoding="utf-8"))
        result[name] = list(data["CropParameters"]["Varieties"].keys())
    return result


class ArrayWeather:
    """把 DailyWeather 包成 PCSE 的 WeatherDataProvider（E0/ES0/ET0 用 PCSE 的 reference_ET 计算）。"""

    # 调用时才导入 PCSE，并以适配后的气象提供者实例作为构造结果。
    def __new__(cls, daily, latitude, longitude, elevation, angstrom=(0.25, 0.50)):
        from pcse.base import WeatherDataContainer, WeatherDataProvider
        from pcse.util import reference_ET

        # 将 StreamStudio 逐日驱动包装为 PCSE 读取接口。
        class _Provider(WeatherDataProvider):
            # 填入站点信息并逐日构造天气记录，供 PCSE 按日期查询。
            def __init__(self):
                WeatherDataProvider.__init__(self)
                self.latitude, self.longitude, self.elevation = latitude, longitude, elevation
                self.description = [f"StreamStudio weather: {daily.source}"]
                rain = daily.rain
                for i, day in enumerate(daily.dates):
                    irrad = float(daily.radiation[i]) * 1e6
                    tmin, tmax = float(daily.tmin[i]), float(daily.tmax[i])
                    vap, wind = float(daily.vap[i]), float(daily.wind[i])
                    e0, es0, et0 = reference_ET(day, latitude, elevation, tmin, tmax, irrad, vap, wind, angstrom[0], angstrom[1], ETMODEL="PM")
                    clip = lambda v: min(max(v / 10.0, 0.0), 2.5)  # mm → cm，PCSE 的取值范围  # noqa: E731
                    wdc = WeatherDataContainer(
                        LAT=latitude, LON=longitude, ELEV=elevation, DAY=day, IRRAD=irrad, TMIN=tmin, TMAX=tmax, VAP=vap, WIND=wind,
                        RAIN=min((float(rain[i]) if rain is not None else 0.0) / 10.0, 24.9), E0=clip(e0), ES0=clip(es0), ET0=clip(et0))
                    self._store_WeatherDataContainer(wdc, day)

        return _Provider()


OUTPUT_VARIABLES = ("DVS", "LAI", "TAGP", "TWSO", "TWLV", "TWST", "TWRT", "TRA", "TRAMX", "RD", "SM", "WLV", "DWLV")


def run_wofost(*, daily, latitude, longitude, elevation, crop, variety, start_date, start_type, end_date, max_duration,
               water_limited, soil, rooting_depth_cm, initial_water_cm, parameter_dir: Path, overrides: dict | None = None,
               notes: list | None = None):
    """运行 WOFOST 7.2，逐日步进并取 OUTPUT_VARIABLES。返回 (逐日 list[dict]（含 day）, 汇总 dict, 模型名)。

    overrides：覆盖品种参数（如 TSUM1、TSUM2、SPAN、TDWI），不认识的参数名写进 notes 后忽略。
    品种的播种-出苗积温 TSUMEM 为 0（移栽稻等）而 start_type 是播种时，改按出苗（移栽）日起算并写进 notes。"""
    from pcse.base import ParameterProvider
    from pcse.input import WOFOST72SiteDataProvider, YAMLCropDataProvider
    from pcse import models

    notes = notes if notes is not None else []
    model_class = models.Wofost72_WLP_CWB if water_limited else models.Wofost72_PP
    cropd = YAMLCropDataProvider(model=model_class, fpath=str(parameter_dir))
    cropd.set_active_crop(crop, variety)
    if start_type == "sowing" and float(cropd.get("TSUMEM", 1.0) or 0.0) <= 0.0:
        start_type = "emergence"
        notes.append(("start-as-emergence", f"品种 {variety} 没有播种-出苗积温（TSUMEM = 0，移栽作物），startDate 按出苗 / 移栽日处理"))
    soild = {"K0": 10.0, "SOPE": 10.0, "KSUB": 10.0, "RDMSOL": float(rooting_depth_cm), **soil}
    sited = WOFOST72SiteDataProvider(WAV=float(initial_water_cm))
    params = ParameterProvider(cropdata=cropd, soildata=soild, sitedata=sited)
    applied = {}
    for name, value in (overrides or {}).items():
        if value is None:
            continue
        if name not in cropd:
            notes.append(("crop-override-unknown", f"WOFOST 品种参数里没有 {name}，覆盖值已忽略"))
            continue
        params.set_override(name, value, check=False)
        applied[name] = value
    if applied:
        notes.append(("crop-overrides", "已覆盖品种参数：" + "，".join(f"{k} = {v}" for k, v in applied.items())))
    weather = ArrayWeather(daily, latitude, longitude, elevation)
    calendar = {"crop_name": crop, "variety_name": variety, "crop_start_date": start_date, "crop_start_type": start_type,
                "crop_end_date": end_date, "crop_end_type": "harvest" if end_date else "maturity", "max_duration": int(max_duration)}
    campaign_start = max(start_date - dt.timedelta(days=1), daily.dates[0])
    agro = [{campaign_start: {"CropCalendar": calendar, "TimedEvents": None, "StateEvents": None}}]
    engine = model_class(params, weather, agro)
    rows = []
    last_day = daily.dates[-1]
    while not engine.flag_terminate and engine.day < last_day:
        engine.run(days=1)
        row = {"day": engine.day}
        for name in OUTPUT_VARIABLES:
            row[name] = engine.get_variable(name)
        rows.append(row)
    summary = engine.get_summary_output()
    return rows, (summary[0] if summary else {}), model_class.__name__

