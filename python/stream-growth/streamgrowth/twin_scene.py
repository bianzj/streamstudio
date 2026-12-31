# -*- coding: utf-8 -*-
"""玉米日快照：单株调查 + 作物点模式日末状态 → 自包含的 VoxelRT / VoxelEB 或兼容的 FacetRT 工程。

UTF-8 CSV 必需 x_m,y_m,height_m（也接受 north_m,east_m）；可选 id,crown_width_m,
rotation_deg,plot_x_m,plot_y_m。位置为本地米坐标：向北、向东；高度从地面量起；
冠幅为水平直径；旋转按原生 positionFile，正角从北向东。完整地块两边长只需填一次。
将 height_m 换为 h_agl_m 表示离地高度点云，而非逐株调查。无测量时用 None 或模板
positionFile 文本（北 东 离地高 缩放 转角），绝不将其标作实测。只支持 001/stage-01
双叶 OBJ 拓扑、水平地面。太阳角和给定温度是模板场景条件，不是目标日观测或 EB 结果。
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import math
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .twin_objects import match_objects, object_prefix


# 保存单株调查标识、局部平面位置、高度与几何变换信息。
@dataclass(frozen=True)
class _Plant:
    key: str | None  # 读取时为显式调查编号，匹配后为稳定 ID
    north: float
    east: float
    height: float  # 调查日实测 m；模板示例为相对缩放
    width: float | None = None
    rotation: float = 0.0
    base: float = 0.0


# 把调查字段解析为有限数值，无法解析时返回 None。
def _number(value):
    try:
        result = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return result if math.isfinite(result) else None


# 从位置表生成单株记录，将朝向归一到一周内。
def _positions(path, warnings):
    plants = []
    with path.open(encoding="utf-8-sig") as f:
        for i, line in enumerate(f, 1):
            fields = line.partition("#")[0].replace(",", " ").split()
            if not fields:
                continue
            values = [_number(x) for x in fields]
            if not 2 <= len(values) <= 5 or None in values:
                warnings.append(f"示例位置第 {i} 行格式错误，已跳过")
                continue
            x, y, z, scale, angle = values + [0., 1., 0.][len(values) - 2:]
            if scale <= 0 or z < 0:
                warnings.append(f"示例位置第 {i} 行缩放或离地高无效，已跳过")
                continue
            plants.append(_Plant(None, x, y, scale, rotation=angle % 360, base=z))
    return plants


# 按高度和邻近距离筛选点云局部峰值，避免重复布株。
def _peaks(cells):
    # 5 cm 稀疏 CHM；相距不足 18 cm 的较低峰合并。不按坐标范围分配稠密栅格。
    radius = 0.18
    bins = defaultdict(list)
    peaks = []
    for h, x, y in sorted(cells.values(), reverse=True):
        i, j = math.floor(x / radius), math.floor(y / radius)
        if any((x - u) ** 2 + (y - v) ** 2 < radius ** 2
               for a in range(i - 1, i + 2) for b in range(j - 1, j + 2) for u, v in bins.get((a, b), ())):
            continue
        bins[i, j].append((x, y))
        peaks.append(_Plant(None, x, y, h))
    return peaks


# 从调查表或点云提取植株位置，同时记录筛选与缺测情况。
def _survey(path, warnings):
    plants, cells = [], {}
    plot = None
    rejected = optional_bad = 0
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        reader.fieldnames = [s.strip().lower() for s in reader.fieldnames or []]
        names = set(reader.fieldnames)
        xy = ("x_m", "y_m") if {"x_m", "y_m"} <= names else ("north_m", "east_m")
        cloud = "h_agl_m" in names
        if not set(xy) <= names or cloud == ("height_m" in names) or len(names) != len(reader.fieldnames):
            raise ValueError("调查 CSV 需要唯一列名 x_m,y_m,height_m；归一化点云则用 x_m,y_m,h_agl_m")
        for record in reader:
            x, y, h = (_number(record[k]) for k in (*xy, "h_agl_m" if cloud else "height_m"))
            if None in record or None in (x, y, h) or not 0 < h <= 8 or (cloud and h < 0.05):
                rejected += 1
                continue
            if record.get("plot_x_m") or record.get("plot_y_m"):
                sides = tuple(_number(record.get(k)) for k in ("plot_x_m", "plot_y_m"))
                if None in sides or min(sides) <= 0 or (plot and sides != plot):
                    raise ValueError("plot_x_m、plot_y_m 应同时给出正数且全表一致")
                plot = sides
            if cloud:
                cell = (math.floor(x / 0.05), math.floor(y / 0.05))
                cells[cell] = max((h, x, y), cells.get(cell, (0., 0., 0.)))
                continue
            key = (record.get("id") or "").strip() or None
            width = _number(record.get("crown_width_m"))
            angle = _number(record.get("rotation_deg"))
            if record.get("crown_width_m") and (width is None or not 0 < width <= 8):
                width = None
                optional_bad += 1
            if record.get("rotation_deg") and angle is None:
                optional_bad += 1
            plants.append(_Plant(key, x, y, h, width, (angle or 0.) % 360))
    if rejected:
        warnings.append(f"忽略 {rejected} 条缺失、非有限或高度超界的记录（玉米 0–8 m；点云另排除低于 5 cm）")
    if optional_bad:
        warnings.append(f"{optional_bad} 个可选值无效，冠幅按模板比例、转角按 0° 回退")
    if cloud:
        plants = _peaks(cells)
        warnings.append("离地高度点云按 5 cm 格网取最高点、18 cm 半径抑制邻峰；株数与株位为估计，未做地面归一或单木精分割")
    return plants, plot, "canopy-points" if cloud else "survey"


# 读取模板顶点，估计用于单株几何缩放的轮廓比例。
def _profiles(path):
    # 001-stage-01 是有厚度的叶壳：前 24 个顶点与后 24 个一一对应。取中面，
    # 不把上下表面、封边重复计入单面 LAI。沿叶脉从根部到叶尖读取每个横截面。
    with path.open(encoding="utf-8-sig") as f:
        vertices = np.asarray([line.split()[1:4] for line in f if line.startswith("v ")], dtype=float)
    if vertices.shape != (48, 3) or not np.isfinite(vertices).all():
        raise ValueError("需要 001-maize/stage-01 的 48 顶点玉米双叶模板")
    mid = (vertices[:24] + vertices[24:]) * 0.5
    profiles = []
    for edges in (((11, 12), (1, 3), (0, 2), (4, 5), (6, 7), (8, 9), (10, 10)),
                  ((14, 16), (13, 15), (17, 18), (19, 20), (21, 22), (23, 23))):
        cuts = mid[np.asarray(edges)]
        centers = cuts.mean(axis=1)
        centers -= centers[0]
        reach = np.linalg.norm(centers[:, [0, 2]], axis=1)
        rise = centers[:, 1]
        width = np.linalg.norm(cuts[:, 0] - cuts[:, 1], axis=1)
        if min(reach[-1], rise[-1], width.max()) <= 0:
            raise ValueError("玉米模板叶片退化，无法提取叶形")
        profiles.append((reach / reach.max(), rise / rise.max(), width / width.max()))
    return profiles, float(np.ptp(mid[:, 0]) / np.ptp(mid[:, 1]))


def _mesh(profiles, height, diameter, area, leaf_width):
    """按模板叶形沿株高交错展开。每段为平面梯形，面积与叶宽严格成正比。"""
    # 叶对数按当前面积和模板叶宽估计，不代表观测到的叶数。
    pairs = max(1, min(10, math.ceil(area / (leaf_width * math.hypot(diameter, height)))))
    centers, offsets, faces = [], [], []
    for layer in range(pairs):
        angle = math.radians(layer * 30)
        radial = np.array([math.cos(angle), 0., math.sin(angle)])
        transverse = np.array([-radial[2], 0., radial[0]])
        for side, (reach, rise, width) in enumerate(profiles):
            level = (2 * layer + side) / (2 * pairs - 1)
            base = 0.65 * level
            tip = 0.45 + 0.55 * level
            for j in range(len(reach)):
                center = (1 - 2 * side) * radial * (diameter * reach[j] / 2)
                center[1] = height * (base + rise[j] * (tip - base))
                delta = transverse * (width[j] / 2)
                index = len(centers)
                centers.append(center)
                offsets.append(delta)
                if j:
                    faces.append((index - 2, index - 1, index))
                if j + 1 < len(reach):
                    centers.append(center)
                    offsets.append(-delta)
                    if j:
                        faces.append((index - 1, index + 1, index))
    centers, offsets, faces = np.asarray(centers), np.asarray(offsets), np.asarray(faces)
    a, b, c = (centers + offsets)[faces].transpose(1, 0, 2)
    unit_area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()
    width = area / float(unit_area)
    return centers + width * offsets, faces, width


# 写出 OBJ 顶点与三角面，将数组下标转换为从 1 开始的面索引。
def _write_obj(path, xyz, faces):
    with path.open("w", encoding="ascii", newline="\n") as f:
        f.write("o MaizeLeaf\n")
        np.savetxt(f, xyz, fmt="v %.10g %.10g %.10g")
        np.savetxt(f, faces + 1, fmt="f %d %d %d")


# 按当日状态原位更新玉米冠层和叶片参数；缺失性状保留模板值并告警。
def _properties(cfg, row, height, lai, warnings):
    # 模板其他地物带有外部纹理路径；仅保留本场景引用的自包含光谱。
    cfg["spectra"] = [s for s in cfg["spectra"] if s["name"] in ("maize_leaf", "soil")]
    # 模板只在导入时迁移；输出前连未被当日状态覆盖的土壤参数也必须采用同一单位。
    legacy = "soilMoistureUnit" not in cfg
    if not legacy and cfg["soilMoistureUnit"] != "m3/m3":
        raise ValueError("模板 soilMoistureUnit 必须是 m3/m3")
    for item in (*cfg["spectra"], *cfg["materials"]):
        params = item["params"]
        for key in ("SMC", "Satwater"):
            if params.get(key) is None:
                continue
            if isinstance(params[key], bool):
                raise ValueError(f"模板 {item['name']}.{key} 必须是数值，不接受布尔值")
            value = float(params[key])
            if legacy and 1.0 < value <= 100.0:
                warnings.append(f"旧模板 {item['name']}.{key} 由 {value}% 转为 {value / 100.0} m³/m³")
                value /= 100.0
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"模板 {item['name']}.{key} 须在 [0, 1] m³/m³ 内")
            params[key] = value
    cfg["soilMoistureUnit"] = "m3/m3"
    spectra = {s["name"]: s["params"] for s in cfg["spectra"]}
    materials = {m["name"]: m["params"] for m in cfg["materials"]}
    canopy = next(c for c in cfg["canopies"] if c["name"] == "maize_crop_canopy")
    canopy.update(lai=lai, hc=height, density=lai / height if height else 0.)
    if height:
        for source, target in (("cab", "Cab"), ("cw", "Cw"), ("cdm", "Cdm"), ("prospect_n", "N"), ("vcmax25", "Vcmax")):
            value = _number(row.get(source))
            if value is None or value < 0 or (target == "N" and value == 0):
                warnings.append(f"{source} 无有效值，保留模板参数")
                continue
            params = materials["leaf_c4"] if target == "Vcmax" else spectra["maize_leaf"]
            params[target] = value
    moisture = _number(row.get("soil_moisture"))
    if moisture is not None and 0 <= moisture <= 1:
        spectra["soil"]["SMC"] = materials["soilset"]["SMC"] = moisture
        warnings.append("BSM 和土壤材料的 SMC 使用根区体积含水量（m³/m³）近似，不是实测表层水分")
    else:
        warnings.append("无有效根区体积含水量，保留模板土壤水分")
    return float(canopy["leafwidth"])


def _voxel_snapshot(cfg, day, output_dir, requested, meteo, voxel_size, utc_offset, warnings):
    """使用同一套对象和材质；逐日气象不能直接当作逐节点能量强迫。"""
    cfg['scene']['voxel'] = voxel_size or cfg['scene']['voxel']
    cfg['sensor'].update(image=True, process=False, energyProcess=False, radiationProcess=False,
                         albedo=False, projection='parallel')
    cfg['control'].update(computeBackend='cpu', heterogeneousVoxel=False, periodicTraversalCount=0,
                          skyboxEnabled=False, radiationSolver='traditional')
    cfg['fluid'].update(enabled=False, outputWind=False, outputAirTemperature=False)
    if requested == 'voxeleb':
        try:
            if not meteo:
                raise ValueError('未指定 voxelMeteo')
            source = Path(str(meteo).replace('{date}', day.isoformat()))
            lines = [s for s in source.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
            if len(lines) < 3 or int(lines[0]) != len(lines) - 1:
                raise ValueError('气象表须有行数和至少两个气象节点')
            doy = day.timetuple().tm_yday
            times = []
            for text in lines[1:]:
                values = [float(x) for x in text.split()]
                if len(values) < 7 or not all(math.isfinite(x) for x in values) or math.floor(values[0]) != doy:
                    raise ValueError('气象缺列、非有限或日序与场景不匹配')
                times.append(values[0])
            step = round(86400 * (times[-1] - times[0]) / (len(times) - 1))
            if step <= 0 or any(b <= a or abs((b - a) * 86400 - step) > 10 for a, b in zip(times, times[1:])):
                raise ValueError('仅支持等间隔且递增的节点')
            if utc_offset is not None and not float(utc_offset).is_integer():
                raise ValueError('原生气象表要求整小时时区')
            local = 'meteorology/forcing.txt'
            target = output_dir / local
            if target.resolve() == source.resolve():
                raise ValueError('不覆盖气象输入文件')
            target.parent.mkdir(exist_ok=True)
            target.write_text('\n'.join(lines) + '\n', encoding='utf-8')
            cfg['meteo'].update(path=local, start=0, end=len(times), dTime=step)
            if utc_offset is not None:
                cfg['meteo']['timezone'] = int(utc_offset)
            warnings.append('VoxelEB 以快照时刻的固定植被结构重放该日节点；仅核对气象日序，年份、站点和实况/预报来源需自行确认')
            return 'eVoxelEB'
        except (OSError, ValueError, OverflowError) as exc:
            warnings.append(f'VoxelEB 气象不可用（{exc}），回退到 VoxelRT')
    warnings.append('VoxelRT 使用模板固定太阳角、光照及组分温度，并非该日温度预测')
    return 'eVoxelRT'


def build_scene(template: Path, survey: Path | None, output_dir: Path, row: dict, reference: dict, *,
                latitude: float, longitude: float, period=None, issued=None, input_note=None,
                object_namespace='default', previous_objects=None, inactive_ids=(), scene_model='facetrt',
                voxel_meteo=None, voxel_size=None, utc_offset=None) -> dict:
    """以测量日 reference 校准株高；row 和 reference 为 crop.run_point().rows 原始行。

    实测株高随模型株高比变化，冠幅按相似生长估计。绿叶总面积 = 当日 LAI × 地块面积，
    按各株高度平方分配。无完整地块边界时用模板株均占地，避免少量样株摊满整幅模板。
    previous_objects 为上期摘要 objects；inactive_ids 是截至当日累计的停用稳定 ID 或调查编号。
    停用、缺测及无叶对象保留身份但不写几何。positionLine 从 1 开始，对应当期 positionFile。
    返回值仅含 JSON 基本类型；位置文本为北、东、离地高、等比缩放、转角，OBJ 为北、上、东。
    """
    template, output_dir = Path(template), Path(output_dir)
    if template.is_dir():
        template = template / "project.json"
    if output_dir.resolve() == template.resolve().parent:
        raise ValueError("日快照目录不可覆盖模板工程")
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise ValueError("经纬度须为有效十进制度")
    day, measured = row["date"], reference["date"]
    if not isinstance(day, dt.date) or not isinstance(measured, dt.date):
        raise ValueError("row 和 reference 需要作物模型的 date 日期")
    project = json.loads(template.read_text(encoding="utf-8-sig"))
    cfg = project["configuration"]
    scene = cfg["scene"]
    source = cfg["objects"]["items"][0]
    profiles, aspect = _profiles(template.parent / source["fileName"])
    warnings = []
    if scene_model == 'facetrt':
        warnings.append('FacetRT 使用模板固定太阳角、光照及组分温度，不绑定历史气象，不代表目标日实测温度或能量平衡')
    positions = template.parent / source["positionFile"]
    plot = None
    prefix = object_prefix(object_namespace, 'plant')
    if survey is None and any(isinstance(old, dict) and str(old.get('id')).startswith(prefix)
                              and old.get('source') in ('survey', 'canopy-points') for old in previous_objects or ()):
        # 既有调查地块暂时没有读数时，不用模板的示例植株抢占历史身份。
        plants, kind = [], 'unobserved'
    elif survey is None or Path(survey).suffix.lower() == ".txt":
        plants = _positions(Path(survey) if survey is not None else positions, warnings)
        kind = "example-positions"
        warnings.append("positionFile 仅为非实测示例，位置和相对株高来自模板式摆放记录")
    else:
        plants, plot, kind = _survey(Path(survey), warnings)
    if len(plants) > 100000:
        raise ValueError("超过单个工程的 100000 株重建限制，请按地块拆分")
    current, missing = match_objects(((p.key, p.north, p.east) for p in plants), namespace=object_namespace,
                                     kind='plant', warnings=warnings, previous_objects=previous_objects,
                                     inactive_ids=inactive_ids)
    objects = [*current.values(), *missing]
    if not objects:
        raise ValueError("没有有效株位，不能用模板冒充调查数据")
    # 使用未平移的株位做匹配，之后的几何与文件索引只依赖稳定 ID。
    plants = [replace(plants[i], key=obj['id']) for i, obj in current.items()]
    index = {obj['id']: obj for obj in objects}
    if not plot:
        # 调查表可能只在首株记录边界；该株暂时缺测不应改变地块大小。
        for old in previous_objects or ():
            if not isinstance(old, dict) or not isinstance(old.get('id'), str) or old['id'] not in index:
                continue
            sides = (_number(old.get('plotXM')), _number(old.get('plotYM')))
            if None not in sides and min(sides) > 0:
                plot = sides
                warnings.append('本期未提供地块尺寸，沿用上一期边界')
                break
    if plot:
        plot_area = math.prod(plot)
        scene["x"], scene["y"] = plot
    else:
        example = plants if survey is None and plants else _positions(positions, warnings)
        if not example:
            raise ValueError("模板无有效位置，无法确定示例种植密度")
        plot_area = scene["x"] * scene["y"] * len(objects) / len(example)
        if kind != "example-positions":
            warnings.append("未提供完整地块尺寸，用模板每株占地 × 登记株数估算 LAI 对应的地块面积")
    lai, model_h = _number(row.get("lai")), _number(row.get("canopy_height_m"))
    if lai is None or model_h is None or min(lai, model_h) < 0:
        raise ValueError("目标日需有效的非负 lai 与 canopy_height_m")
    ref_h = _number(reference.get("canopy_height_m"))
    if kind == "example-positions" or not ref_h or ref_h < 0:
        ref_h = math.fsum(p.height for p in plants) / len(plants) if plants else 1.
        if kind != "example-positions" and plants:
            warnings.append("测量日模拟株高为零或无效，按实测相对差异分配当日模拟株高，未校准绝对高度")
    for p in plants:
        obj = index[p.key]
        obj.update(heightFactor=p.height / ref_h, lastSeen=measured.isoformat(), source=kind)
        if plot:
            obj.update(plotXM=plot[0], plotYM=plot[1])
        if obj['status'] == 'active' and (not model_h or not lai):
            obj.update(status='bare', heightM=0.)
    # 先在完整登记群体上分配面积，再剔除停用/缺测实例。剩余植株不能分摊消失的叶面积。
    for obj in missing:
        factor = _number(obj.get('heightFactor'))
        obj['heightFactor'] = factor if factor and factor > 0 else 1.
    mean_factor = math.fsum(obj['heightFactor'] for obj in objects) / len(objects)
    mean = mean_factor * ref_h
    prototype_height = model_h * mean_factor
    model_lai = lai
    area_sum = math.fsum(obj['heightFactor'] ** 2 for obj in objects)
    prototype_area = model_lai * plot_area * mean_factor ** 2 / area_sum
    plants = [p for p in plants if index[p.key]['status'] == 'active']
    for p in plants:
        scale = p.height / mean
        index[p.key].update(heightM=prototype_height * scale, leafAreaM2=prototype_area * scale ** 2)
    height = math.fsum(index[p.key]['heightM'] for p in plants) / len(plants) if plants else 0.
    if len(plants) == len(objects):
        leaf_area = model_lai * plot_area  # 无缺测、停用时精确保留原始地块 LAI
    else:
        leaf_area = math.fsum(index[p.key]['leafAreaM2'] for p in plants)
        lai = leaf_area / plot_area
    if not plants:
        warnings.append("当日无可渲染的绿色植株，仅生成裸地场景；不将缺测、停用或枯叶作为绿叶")
    leaf_width = _properties(cfg, row, height, lai, warnings)
    # 实测株高差异交由原生实例缩放，冠高比不同的植株使用不同的原型。
    groups = defaultdict(list)
    if height:
        warnings.append("按模板双叶中面与绿叶面积重建，叶数、叶宽及叶序为估计；未单独建模茎、穗和枯叶")
        if any(p.width is None for p in plants):
            warnings.append("无冠幅的植株按模板冠高比估算水平直径")
        for p in plants:
            groups[p.width / p.height if p.width else aspect].append(p)
        if len(groups) > 64:
            warnings.append("冠高比超过 64 种，按 64 档合并原型；株高和总叶面积不变")
            limits = np.linspace(min(groups), max(groups), 65)
            merged = defaultdict(list)
            for ratio, group in groups.items():
                i = min(63, int(np.searchsorted(limits[1:], ratio)))
                merged[float((limits[i] + limits[i + 1]) / 2)].extend(group)
            groups = merged
    out = []
    ids, source_ids = {}, {}
    if groups:
        (output_dir / "models").mkdir(parents=True, exist_ok=True)
        (output_dir / "positions").mkdir(parents=True, exist_ok=True)
    else:
        output_dir.mkdir(parents=True, exist_ok=True)
    shapes = []
    lo_x = lo_y = 0.
    hi_x, hi_y, hi_z = scene["x"], scene["y"], scene["height"]
    for ratio, group in groups.items():
        xyz, faces, width = _mesh(profiles, prototype_height, ratio * prototype_height, prototype_area, leaf_width)
        shapes.append((group, xyz, faces))
        radius = float(np.linalg.norm(xyz[:, [0, 2]], axis=1).max())
        if width > 2 * leaf_width and not any("叶宽过大" in w for w in warnings):
            warnings.append("面积约束导致叶宽过大，建议核查株数、地块面积、实测株高与冠幅")
        for p in group:
            scale = p.height / mean
            lo_x, lo_y = min(lo_x, p.north - radius * scale), min(lo_y, p.east - radius * scale)
            hi_x, hi_y = max(hi_x, p.north + radius * scale), max(hi_y, p.east + radius * scale)
            hi_z = max(hi_z, p.base + prototype_height * scale)
    if lo_x or lo_y or hi_x > scene["x"] or hi_y > scene["y"] or hi_z > scene["height"]:
        warnings.append("为防原生裁剪，已扩展计算域；局部坐标 = 位置文件前两列 + localOriginM")
    scene.update(x=hi_x - lo_x, y=hi_y - lo_y, height=hi_z)
    for i, (group, xyz, faces) in enumerate(shapes):
        name = f"Maize_{i:03d}"
        obj = f"models/{name}.obj"
        pos = f"positions/{name}.txt"
        _write_obj(output_dir / obj, xyz, faces)
        lines = [f"{p.north-lo_x:.12g} {p.east-lo_y:.12g} {p.base:.12g} {p.height/mean:.12g} {p.rotation:.12g}" for p in group]
        text = "\n".join(lines)
        (output_dir / pos).write_text(text + "\n", encoding="ascii")
        ids[pos] = [p.key for p in group]
        source_ids[pos] = [index[p.key]['sourceId'] or p.key for p in group]
        for line, p in enumerate(group, 1):
            index[p.key].update(positionFile=pos, positionLine=line, prototype=name, prototypeFile=obj)
        mesh = dict(source["meshes"][0], name="MaizeLeaf")
        out.append(dict(source, name=name, fileName=obj, positionFile=pos, meshes=[mesh], instanceCount=len(group),
                        dimensions=np.ptp(xyz, axis=0).tolist(), spectralName=mesh["spectralName"], thermalName=mesh["thermalName"],
                        distribution=dict(mode="manual", basis="count", count=len(group), points=text)))
    cfg["objects"] = dict(count=len(out), names=[item["name"] for item in out], items=out)
    cfg["sensor"].update(positionX=scene["x"] / 2, positionY=scene["y"] / 2, temperature=False, energyProcess=False)
    cfg["meteo"].update(path="", start=1, end=1, latitude=float(latitude), longitude=float(longitude), year=day.year)
    cfg["atmosphere"].update(enabled=False, lutFile="")
    mode = 'eFacetRT' if scene_model == 'facetrt' else _voxel_snapshot(
        cfg, day, output_dir, scene_model, voxel_meteo, voxel_size, utc_offset, warnings)
    summary = dict(date=day.isoformat(), referenceDate=measured.isoformat(), source=kind, plantCount=sum(x["instanceCount"] for x in out),
                   heightM=height, modelHeightM=model_h, lai=lai, leafAreaM2=leaf_area, plotAreaM2=plot_area,
                   sceneAreaM2=scene["x"] * scene["y"], geometricLai=leaf_area / (scene["x"] * scene["y"]),
                   localOriginM=[lo_x, lo_y], mode=mode, warnings=warnings)
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    summary.update(period=period, issued=issued, inputNote=input_note, modelLai=model_lai,
                   objectNamespace=object_namespace.strip(), objects=objects)
    project.update(name=f"Maize twin {day.isoformat()} ({period or 'snapshot'}, {kind})", mode=mode, createdAt=now, updatedAt=now,
                   twinScene=dict(summary, plantIdsByPositionFile=source_ids, objectIdsByPositionFile=ids))
    (output_dir / "project.json").write_text(json.dumps(project, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    return summary
