"""单地块、单季作物孪生。实况按日落盘；预测只读实况，不能成为下一期的初值。"""
from __future__ import annotations

import csv
import datetime as dt
import math
from dataclasses import fields, replace
from pathlib import Path

import numpy as np

from . import checkpoint
from .crop import run_point
from .weather import DailyWeather, read_daily

ARCHIVE = 'twin.crop.history.v1'
DAY = dt.timedelta(days=1)


def root_measurements(path, first, last, notes):
    """通过质控的日初根区剖面均值；重复时取当天最后一条有效记录。"""
    result = {}
    if not path:
        return result
    rejected = duplicates = 0
    try:
        with Path(path).open(encoding='utf-8-sig', newline='') as fp:
            reader = csv.DictReader(fp)
            if not {'date', 'root_moisture'} <= set(reader.fieldnames or ()):
                raise ValueError('缺少 date,root_moisture 列')
            for row in reader:
                try:
                    day = dt.date.fromisoformat(row['date'])
                    if not first <= day <= last:
                        continue
                    value = float(row['root_moisture'])
                    if not 0 <= value <= 1 or row.get('qa', '0') != '0':
                        raise ValueError('无效观测')
                except (ValueError, TypeError):
                    rejected += 1
                    continue
                duplicates += day in result
                result[day] = value
    except (OSError, ValueError, csv.Error) as exc:
        notes.append(('root-observation-file', f'观测文件不可用，保留水量模型：{exc}'))
        return {}
    if rejected or duplicates:
        notes.append(('root-observation-qa', f'跳过 {rejected} 行无效观测；{duplicates} 行同日重复，取最后有效值'))
    return result


# 尝试恢复历史实况，读取失败时返回空状态并保留诊断。
def load_history(path, start, cutoff, notes, field_id=None):
    if not path:
        return None, []
    try:
        day, signature, archive = checkpoint.load(path, model=ARCHIVE)
        if archive.get('fieldId') != field_id:
            raise ValueError('历史地块标识不匹配')
        rows = archive['rows']
        if not start <= day < cutoff or len(rows) != (day - start).days + 1:
            raise ValueError('实况日期或历史长度不匹配')
        for i, row in enumerate(rows):
            row['date'] = dt.date.fromisoformat(row['date'])
            if row['date'] != start + i * DAY:
                raise ValueError('历史日期不连续')
        return dict(day=day, model=archive['model'], inputs_hash=signature, state=archive['physical']), rows
    except (OSError, ValueError, TypeError, KeyError, RecursionError) as exc:
        notes.append(('history-invalid', f'历史不可用：{exc}'))
        return None, []


# 将单点物理状态与输入摘要封装为可恢复的实况断点。
def save_history(path, point, rows, *, field_id=None):
    # 日表只供查看和生成过去的场景；续算只恢复 physical 中未舍入的积分状态。
    archive = {'model': point['model'], 'physical': point['state'],
               'rows': [dict(r, date=r['date'].isoformat()) for r in rows]}
    if field_id is not None:
        archive['fieldId'] = field_id
    checkpoint.save(path, model=ARCHIVE, day=point['day'], inputs_hash=point['inputs_hash'], state=archive)


def extend_weather(history, forecast_path, latitude, days, notes):
    """分开补缺；预报未覆盖的日期沿用最近气象、降雨设零，并按日登记。"""
    start = history.dates[-1] + DAY
    dates = [start + i * DAY for i in range(days)]
    future = None
    if forecast_path:
        try:
            future = read_daily(forecast_path, latitude, since=start, until=dates[-1], min_days=1)
            notes.extend(('forecast-' + code, msg) for code, msg in future.notes)
        except (OSError, ValueError, csv.Error) as exc:
            notes.append(('forecast-unavailable', f'预报读取失败，使用无雨持续情景：{exc}'))
    indices = {day: i for i, day in enumerate(future.dates)} if future else {}
    missing = [day for day in dates if day not in indices]
    if missing:
        notes.append(('forecast-persistence', f'{len(missing)} 天无外部预报，沿用最近温湿风辐射、无降雨；仅为情景推演'))
    if future and future.rain is None:
        notes.append(('forecast-no-rain', '预报没有降雨，按 0 mm 处理'))
    values = {}
    for field in fields(DailyWeather):
        name = field.name
        if name in ('dates', 'notes', 'source'):
            continue
        obs = getattr(history, name)
        if obs is None:
            values[name] = None  # 保持实况的无降水数据口径，不能让预测改变历史水分管理
            continue
        pred = getattr(future, name) if future else None
        tail = []
        for day in dates:
            if day in indices and pred is not None:
                value = pred[indices[day]]
            elif name == 'rain':
                value = 0.0
            else:
                value = tail[-1] if tail else obs[-1]
            tail.append(value)
        values[name] = np.concatenate((obs, tail))
    return DailyWeather(history.dates + dates, **values), set(missing)


# 只推进到最后一个可用实况日，再从该状态独立生成预测。
def advance(cfg, weather, as_of, *, observations=None, previous=None, forecast=None, horizon=0, events=None, field_id=None):
    notes = []
    actual = read_daily(weather, cfg.latitude, until=as_of, min_days=1)
    cutoff = actual.dates[-1]
    if cutoff < as_of:
        notes.append(('actual-lag', f'最新实况气象为 {cutoff}，预测从其次日算起，不把预报补入实况'))
    cfg = replace(cfg, root_observations=root_measurements(observations, cfg.start_date, cutoff, notes))
    if events is not None:
        cfg = replace(cfg, irrigation_events=events.schedule(cfg.start_date, cutoff, horizon, cfg.irrigation_events))
        notes.extend(events.notes)
    if previous is not None and Path(previous).is_dir():
        candidates = sorted((p for p in Path(previous).glob('????-??-??/history.json')
                             if cfg.start_date.isoformat() <= p.parent.name < cutoff.isoformat()), reverse=True)
    else:
        candidates = [Path(previous)] if previous else []
    initial, past = None, []
    for candidate in candidates:
        problems = []
        initial, past = load_history(candidate, cfg.start_date, cutoff, problems, field_id)
        if initial:
            break
        if candidate == candidates[0]:
            notes.append(('history-invalid', f'跳过不可用存档 {candidate.parent.name}：{problems[0][1]}'))
    if candidates and not initial:
        notes.append(('history-recomputed', '没有可恢复存档，按完整气象驱动重算'))
    elif initial and candidate != candidates[0]:
        notes.append(('history-older', f'改用较早的实况存档 {initial["day"]}'))
    current = run_point(actual, cfg, stop_date=cutoff, checkpoint_in=initial)
    notes.extend(current.notes)
    rows = (past if current.resumed_from else []) + current.rows
    if 'water_balance_error_mm' not in current.rows[-1]:
        notes.append(('no-water-budget', '水田或无水分限制模式不计算冠层水库和根区观测更新'))
    pred = []
    if horizon and current.checkpoint:
        try:
            extended, missing = extend_weather(actual, forecast, cfg.latitude, horizon, notes)
            branch = run_point(extended, cfg, stop_date=extended.dates[-1], checkpoint_in=current.checkpoint)
            notes.extend(branch.notes)
            if branch.resumed_from != cutoff:
                raise ValueError('未从本期实况恢复，拒绝拼接独立冷启动结果')
            pred = [dict(row, forcing='persistence-dry' if row['date'] in missing else 'forecast-csv') for row in branch.rows]
        except (ValueError, ArithmeticError, RuntimeError) as exc:
            notes.append(('forecast-failed', f'预测不可用，保留实况：{exc}'))
    elif horizon:
        notes.append(('forecast-ended', '已收获或没有有效的日末物理状态，未向后推进'))
    return current, rows, pred, notes


# 仅汇总有水量账本的日期，并报告最大绝对闭合误差。
def water_summary(rows):
    budget = [row for row in rows if row.get('water_balance_error_mm') is not None]
    if not budget:
        return None
    return {'days': len(budget), 'observations': sum(r.get('observed_root_moisture') is not None for r in budget),
            'wetEvaporationMm': math.fsum(r['wet_evaporation_mm'] for r in budget),
            'observationDeltaMm': math.fsum(r['observation_delta_mm'] for r in budget),
            'maxAbsBalanceErrorMm': max(abs(r['water_balance_error_mm']) for r in budget)}
