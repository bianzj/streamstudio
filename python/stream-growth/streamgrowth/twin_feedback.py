# -*- coding: utf-8 -*-
"""3D VoxelEB 水热诊断 → 作物地块数字孪生的反向物理反馈桥接。

读取一个或多个 VoxelEB 分段输出目录（含 diagnostics/water_node=*.json 或 feedback.json），
按日期汇总日末分层水分（表层 / 根区）、日蒸散与冠层总光合（GPP），经覆盖率与残差质控后
供给 cropgrow 日模型与下一期三维场景（BSM 真实表层含水量）。

健壮优先：单个坏文件、缺目录、降级节点或覆盖时长不足只跳过并记录告警，绝不中止孪生计算。
"""
from __future__ import annotations

import datetime as dt
import json
import math
import re
from pathlib import Path

# 光合有效干物质转换常数（WOFOST / LINTUL 常规口径）：
# 1 umol CO2 m-2 = 12e-6 g C m-2；作物干物质含碳约 0.45 g C / g DM；
# 扣除自养呼吸后的净碳利用效率 CUE ≈ 0.65；1 g m-2 = 10 kg ha-1。
_UMOL_CO2_TO_KG_DM_HA = 12e-6 * (1.0 / 0.45) * 0.65 * 10.0
_DATE_RE = re.compile(r"(20\d{2}-\d{2}-\d{2})")


# 将可解析的有限数值转为浮点数，其余输入按缺失处理。
def _finite(value):
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return num if math.isfinite(num) else None


# 在给定日期区间反查年积日，有多个候选时取最后一个。
def _date_from_doy(doy_value, start: dt.date, end: dt.date) -> dt.date | None:
    doy = _finite(doy_value)
    if doy is None or doy < 1 or doy > 366:
        return None
    doy_int = int(math.floor(doy))
    candidates = []
    for year in range(start.year, end.year + 1):
        try:
            day = dt.date(year, 1, 1) + dt.timedelta(days=doy_int - 1)
        except OverflowError:
            continue
        if day.year == year and start <= day <= end:
            candidates.append(day)
    return candidates[-1] if candidates else None


# 从路径末端向上查找合法的日期标记。
def _date_from_path(path: Path, start: dt.date, end: dt.date) -> dt.date | None:
    for part in reversed(path.parts):
        match = _DATE_RE.search(part)
        if match:
            try:
                day = dt.date.fromisoformat(match.group(1))
                if start <= day <= end:
                    return day
            except ValueError:
                pass
    return None


# 按序筛选 Voxel 水量节点，根据时长和日期信息汇总日反馈。
def _summarize_nodes(node_records: list[tuple[int, dict]], *, source: str, date_hint: dt.date | None,
                     start: dt.date, end: dt.date, notes: list) -> tuple[dt.date | None, dict | None]:
    if not node_records:
        return None, None
    node_records.sort(key=lambda item: item[0])
    valid = []
    degraded_count = 0
    inferred_day = date_hint
    for _, rec in node_records:
        if rec.get("kind") != "voxel-water-node":
            continue
        if inferred_day is None and rec.get("doy") is not None:
            inferred_day = _date_from_doy(rec.get("doy"), start, end)
        dt_sec = _finite(rec.get("stepSeconds"))
        if dt_sec is None or dt_sec <= 0:
            degraded_count += 1
            continue
        if rec.get("degraded"):
            degraded_count += 1
        valid.append(rec)

    if not valid:
        notes.append(("voxel-feedback-empty", f"3D 反馈来源 {source} 无有效 water_node 节点，已跳过"))
        return None, None
    if inferred_day is None:
        notes.append(("voxel-feedback-date", f"3D 反馈来源 {source} 缺少日期/DOY 信息，无法匹配到日模型"))
        return None, None
    if not (start <= inferred_day <= end):
        return None, None

    total_seconds = 0.0
    evap_mm = 0.0
    trans_mm = 0.0
    cond_mm = 0.0
    gpp_umol_m2 = 0.0
    stress_weighted = 0.0
    soil_t_weighted = 0.0
    soil_t_sec = 0.0
    canopy_t_weighted = 0.0
    canopy_t_sec = 0.0
    clean_nodes = 0

    for rec in valid:
        dt_sec = float(rec["stepSeconds"])
        total_seconds += dt_sec
        if not rec.get("degraded"):
            clean_nodes += 1
        evap_mm += max(0.0, _finite(rec.get("evaporationMm")) or 0.0)
        trans_mm += max(0.0, _finite(rec.get("transpirationMm")) or 0.0)
        cond_mm += max(0.0, _finite(rec.get("condensationMm")) or 0.0)
        gpp_rate = _finite(rec.get("grossPhotosynthesis"))
        if gpp_rate is not None and gpp_rate > 0.0:
            gpp_umol_m2 += gpp_rate * dt_sec
        stress = _finite(rec.get("stress"))
        if stress is not None:
            stress_weighted += max(0.0, min(1.0, stress)) * dt_sec
        soil_t = _finite(rec.get("soilTemperatureK"))
        if soil_t is not None and 175.0 <= soil_t <= 380.0:
            soil_t_weighted += soil_t * dt_sec
            soil_t_sec += dt_sec
        canopy_t = _finite(rec.get("canopyTemperatureK"))
        if canopy_t is not None and 175.0 <= canopy_t <= 380.0:
            canopy_t_weighted += canopy_t * dt_sec
            canopy_t_sec += dt_sec

    if clean_nodes == 0:
        notes.append(("voxel-feedback-degraded", f"{inferred_day} 的 3D 反馈全部 {len(valid)} 个节点处于降级状态，已跳过"))
        return None, None
    if total_seconds < 1800.0:
        notes.append(("voxel-feedback-short", f"{inferred_day} 的 3D 反馈有效时长仅 {total_seconds:.0f} s，已跳过"))
        return None, None

    last = valid[-1]
    theta_end_raw = last.get("thetaEnd")
    theta_end = None
    if isinstance(theta_end_raw, list) and len(theta_end_raw) == 3:
        parsed = [_finite(x) for x in theta_end_raw]
        if all(v is not None and 0.0 <= v <= 1.0 for v in parsed):
            theta_end = parsed

    surface_end = theta_end[0] if theta_end is not None else _finite(last.get("surfaceMoisture"))
    root_at_solve = _finite(last.get("rootMoisture"))
    theta_at_solve = last.get("thetaAtSolve")
    root_weight = last.get("rootWeight")
    root_end = root_at_solve
    if (root_at_solve is not None and theta_end is not None and isinstance(theta_at_solve, list)
            and len(theta_at_solve) == 3 and isinstance(root_weight, list) and len(root_weight) == 3):
        # 将末节点求解态到节点末的含水量增量按根重映射至根区末态
        delta = 0.0
        for i in range(3):
            t0 = _finite(theta_at_solve[i])
            w_i = _finite(root_weight[i])
            if t0 is not None and w_i is not None:
                delta += w_i * (theta_end[i] - t0)
        root_end = max(0.0, min(1.0, root_at_solve + delta))

    coverage = min(1.0, total_seconds / 86400.0)
    # 覆盖率 ≥ 0.5 才启用日通量/GPP 融合；较短分段仅吸收日末水分状态与表层含水量并提示。
    flux_weight = coverage if coverage >= 0.5 else 0.0
    moisture_weight = min(1.0, max(0.25, coverage))
    if degraded_count:
        scale = clean_nodes / len(valid)
        moisture_weight *= scale
        flux_weight *= scale
        notes.append(("voxel-feedback-partial-degraded",
                      f"{inferred_day} 的 3D 反馈有 {degraded_count}/{len(valid)} 个降级节点，已按比例折减权重"))
    if flux_weight == 0.0:
        notes.append(("voxel-feedback-partial-day",
                      f"{inferred_day} 的 3D 反馈仅覆盖 {total_seconds / 3600.0:.1f} h（< 12 h），仅采用表层/根区水分反馈，保留 1D 日通量与生长"))

    gpp_dm_kg_ha = gpp_umol_m2 * _UMOL_CO2_TO_KG_DM_HA
    summary = {
        "date": inferred_day.isoformat(),
        "source": source,
        "nodeCount": len(valid),
        "degradedNodes": degraded_count,
        "coveredSeconds": round(total_seconds, 1),
        "coverage": round(coverage, 4),
        "moistureWeight": round(moisture_weight, 4),
        "fluxWeight": round(flux_weight, 4),
        "surfaceMoistureEnd": surface_end,
        "rootMoistureEnd": root_end,
        "thetaEnd": theta_end,
        "evaporationMm": evap_mm,
        "transpirationMm": trans_mm,
        "condensationMm": cond_mm,
        "stressMean": stress_weighted / total_seconds if total_seconds > 0 else None,
        "gppDmKgHa": gpp_dm_kg_ha,
        "soilTemperatureK": soil_t_weighted / soil_t_sec if soil_t_sec > 0 else None,
        "canopyTemperatureK": canopy_t_weighted / canopy_t_sec if canopy_t_sec > 0 else None,
    }
    return inferred_day, summary


# 读取单个反馈来源，将可用的水热诊断按日期归档。
def _load_one_source(path: Path, start: dt.date, end: dt.date, notes: list) -> dict[dt.date, dict]:
    result: dict[dt.date, dict] = {}
    if not path.exists():
        notes.append(("voxel-feedback-missing", f"3D 反馈路径不存在，已跳过：{path}"))
        return result

    if path.is_file():
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            notes.append(("voxel-feedback-invalid", f"无法读取 3D 反馈文件 {path}：{exc}"))
            return result
        if isinstance(payload, dict) and payload.get("kind") == "voxel-eb-feedback":
            entries = payload.get("days") if isinstance(payload.get("days"), list) else [payload]
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                day_str = entry.get("date")
                day = None
                if isinstance(day_str, str) and day_str:
                    try:
                        day = dt.date.fromisoformat(day_str[:10])
                    except ValueError:
                        day = None
                if day is None and entry.get("doy") is not None:
                    day = _date_from_doy(entry.get("doy"), start, end)
                if day is None:
                    day = _date_from_path(path, start, end)
                if day is None or not (start <= day <= end):
                    continue
                if isinstance(entry.get("nodes"), list):
                    recs = [(int(n.get("node", i)), n) for i, n in enumerate(entry["nodes"]) if isinstance(n, dict)]
                    d, summary = _summarize_nodes(recs, source=str(path), date_hint=day, start=start, end=end, notes=notes)
                    if d and summary:
                        result[d] = summary
                else:
                    # 已经汇总好的 feedback.json 条目
                    total_sec = _finite(entry.get("coveredSeconds")) or 0.0
                    coverage = _finite(entry.get("coverage"))
                    if coverage is None:
                        coverage = min(1.0, total_sec / 86400.0) if total_sec > 0 else 1.0
                    mw = _finite(entry.get("moistureWeight"))
                    fw = _finite(entry.get("fluxWeight"))
                    if mw is None:
                        mw = min(1.0, max(0.25, coverage))
                    if fw is None:
                        fw = coverage if coverage >= 0.5 else 0.0
                    theta_end = entry.get("thetaEnd")
                    if not (isinstance(theta_end, list) and len(theta_end) == 3
                            and all(_finite(x) is not None and 0.0 <= float(x) <= 1.0 for x in theta_end)):
                        theta_end = None
                    else:
                        theta_end = [float(x) for x in theta_end]
                    result[day] = {
                        "date": day.isoformat(),
                        "source": str(path),
                        "nodeCount": int(entry.get("nodeCount") or 1),
                        "degradedNodes": int(entry.get("degradedNodes") or 0),
                        "coveredSeconds": total_sec,
                        "coverage": max(0.0, min(1.0, coverage)),
                        "moistureWeight": max(0.0, min(1.0, mw)),
                        "fluxWeight": max(0.0, min(1.0, fw)),
                        "surfaceMoistureEnd": _finite(entry.get("surfaceMoistureEnd")),
                        "rootMoistureEnd": _finite(entry.get("rootMoistureEnd")),
                        "thetaEnd": theta_end,
                        "evaporationMm": max(0.0, _finite(entry.get("evaporationMm")) or 0.0),
                        "transpirationMm": max(0.0, _finite(entry.get("transpirationMm")) or 0.0),
                        "condensationMm": max(0.0, _finite(entry.get("condensationMm")) or 0.0),
                        "stressMean": _finite(entry.get("stressMean")),
                        "gppDmKgHa": max(0.0, _finite(entry.get("gppDmKgHa")) or 0.0),
                        "soilTemperatureK": _finite(entry.get("soilTemperatureK")),
                        "canopyTemperatureK": _finite(entry.get("canopyTemperatureK")),
                    }
            return result
        if isinstance(payload, dict) and payload.get("kind") == "voxel-water-node":
            day = _date_from_path(path, start, end)
            d, summary = _summarize_nodes([(int(payload.get("node", 0)), payload)], source=str(path),
                                          date_hint=day, start=start, end=end, notes=notes)
            if d and summary:
                result[d] = summary
            return result
        notes.append(("voxel-feedback-format", f"无法识别的 3D 反馈文件格式：{path}"))
        return result

    # 目录：优先 feedback.json，其次 diagnostics/water_node=*.json，再退而扫描一级子目录
    fb_file = path / "feedback.json"
    if fb_file.is_file():
        return _load_one_source(fb_file, start, end, notes)
    diag_dir = path / "diagnostics" if (path / "diagnostics").is_dir() else path
    node_files = sorted(diag_dir.glob("water_node=*.json"))
    if node_files:
        date_hint = _date_from_path(path, start, end)
        # 若 segment.json 记录了输入工程路径，也可从中提取日期
        seg = path / "segment.json"
        if date_hint is None and seg.is_file():
            try:
                seg_data = json.loads(seg.read_text(encoding="utf-8-sig"))
                if isinstance(seg_data.get("input"), str):
                    date_hint = _date_from_path(Path(seg_data["input"]), start, end)
            except (OSError, ValueError):
                pass
        by_doy: dict[dt.date | None, list[tuple[int, dict]]] = {}
        for nf in node_files:
            try:
                rec = json.loads(nf.read_text(encoding="utf-8-sig"))
                node_id = int(rec.get("node", 0))
            except (OSError, ValueError, TypeError):
                notes.append(("voxel-feedback-node-corrupt", f"跳过损坏的诊断节点文件：{nf.name}"))
                continue
            d = _date_from_doy(rec.get("doy"), start, end) if rec.get("doy") is not None else date_hint
            by_doy.setdefault(d, []).append((node_id, rec))
        for d_hint, recs in by_doy.items():
            d, summary = _summarize_nodes(recs, source=str(path), date_hint=d_hint, start=start, end=end, notes=notes)
            if d and summary:
                result[d] = summary
        return result

    # 扫描包含 feedback.json 或 diagnostics/ 的子目录（支持传入汇总根目录）
    for child in sorted(path.iterdir()):
        if child.is_dir() and ((child / "feedback.json").is_file() or (child / "diagnostics").is_dir()):
            result.update(_load_one_source(child, start, end, notes))
    return result


def load_voxel_feedback(sources, start: dt.date, end: dt.date, notes: list) -> dict[dt.date, dict]:
    """读取一个或多个 VoxelEB 反馈来源，返回 {date: 反馈字典}，只保留 [start, end] 窗口内记录。"""
    if not sources:
        return {}
    items = [sources] if isinstance(sources, (str, Path)) else list(sources)
    merged: dict[dt.date, dict] = {}
    for raw in items:
        if not raw:
            continue
        text = str(raw)
        if "{date}" in text:
            day = start
            while day <= end:
                candidate = Path(text.replace("{date}", day.isoformat()))
                if candidate.exists():
                    merged.update(_load_one_source(candidate, start, end, notes))
                day += dt.timedelta(days=1)
        else:
            merged.update(_load_one_source(Path(text), start, end, notes))
    if merged:
        notes.append(("voxel-feedback-applied",
                      f"已加载 {len(merged)} 天的 3D VoxelEB 水热/光合反馈（{min(merged)} 至 {max(merged)}）"))
    return merged
