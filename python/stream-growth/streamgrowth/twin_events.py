"""地块事件表：时间归一、按事件 ID 去重，实况和计划走不同时间窗。"""
from __future__ import annotations

import datetime as dt
import json
import math
from dataclasses import dataclass, field
from pathlib import Path


# 去除首尾空白，拒绝缺失、非文本或空白的必填字段。
def _required_text(record, key):
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{key} 应为非空字符串')
    return value.strip()


# 校验单条事件并规范日期与类型，拒绝未支持的操作。
def _parse(record, zone):
    if not isinstance(record, dict):
        raise ValueError('事件必须是 JSON 对象')
    key = _required_text(record, 'id')
    status = record.get('status', 'actual')
    if status == 'cancelled':
        return {'id': key, 'status': status}
    if status not in ('actual', 'planned'):
        raise ValueError('status 应为 actual、planned 或 cancelled')
    stamp = _required_text(record, 'time')
    when = dt.datetime.fromisoformat(stamp.removesuffix('Z') + ('+00:00' if stamp.endswith('Z') else ''))
    if when.tzinfo is not None:
        if zone is None:
            raise ValueError('带时区的时间需设置 utcOffsetHours 以确定本地气象日')
        when = when.astimezone(zone)
    elif zone is not None:
        when = when.replace(tzinfo=zone)
    kind = _required_text(record, 'event')
    event = dict(id=key, status=status, event=kind, time=when.isoformat(), day=when.date())
    if kind == 'irrigation':
        value = record.get('amountMm')
        if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
            raise ValueError('amountMm 必须是非负有限数值')
        event.update(amountMm=float(value), target=_required_text(record, 'target') if 'target' in record else 'field')
    elif kind == 'thinning':
        value = record.get('fraction')
        if type(value) not in (float, int) or not math.isfinite(value) or not (0.0 < value <= 1.0):
            raise ValueError('thinning 事件的 fraction 必须在 (0, 1] 之间')
        event.update(fraction=float(value), target=_required_text(record, 'target') if 'target' in record else 'field')
    elif kind in ('remove', 'restore'):
        event['target'] = _required_text(record, 'target')
    else:
        raise ValueError(f'未支持的事件类型 {kind}')
    return event


# 保存地块事件及选定的时间窗口，供农事与对象状态重放。
@dataclass
class EventPlan:
    field_id: str
    entries: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    selected: list = field(default_factory=list)
    ignored: list = field(default_factory=list)

    # 按地块读取并整理事件顺序；无输入路径时返回空计划。
    @classmethod
    def read(cls, path, field_id, offset):
        plan = cls(field_id)
        if not path:
            return plan
        zone = dt.timezone(dt.timedelta(hours=offset)) if offset is not None else None
        try:
            records = json.loads(Path(path).read_text(encoding='utf-8-sig'))
            if not isinstance(records, list):
                raise ValueError('地块事件文件须为 JSON 数组')
        except (OSError, ValueError, RecursionError) as exc:
            plan.notes.append(('event-file', f'事件表不可用，保留基础管理配置：{exc}'))
            return plan
        latest = {}
        errors = []
        duplicates = 0
        for number, item in enumerate(records, 1):
            try:
                event = _parse(item, zone)
                if event.get('event') in ('irrigation', 'thinning') and event['target'] not in ('field', field_id):
                    raise ValueError(f"{event['event']} 仅支持本地块，target 不匹配")
                duplicates += event['id'] in latest
                latest[event['id']] = (number, event)
            except (TypeError, ValueError, OverflowError) as exc:
                errors.append(f'第 {number} 条：{exc}')
        if errors:
            plan.notes.append(('event-invalid', f'跳过 {len(errors)} 条无效事件；' + '；'.join(errors[:3])))
        if duplicates:
            plan.notes.append(('event-revision', f'{duplicates} 条重复 ID，采用最后一条有效版本，取消项不生效'))
        # 相同时刻按事件表的最终行号排序，不受重复 ID 第一次出现的位置影响。
        plan.entries = [e for _, e in sorted(latest.values(), key=lambda item: (item[1].get('time', ''), item[0]))]
        return plan

    def schedule(self, start, cutoff, horizon, baseline):
        """日模型只把已确认事件放入历史。计划到期后不自动变成已执行。"""
        self.selected.clear()
        self.ignored.clear()
        end = cutoff + dt.timedelta(days=horizon)
        amounts = {}
        for event in self.entries:
            status = event['status']
            day = event.get('day')
            if status == 'cancelled':
                reason = 'cancelled'
            elif not start <= day <= end:
                reason = 'outside-window'
            elif status == 'planned' and day <= cutoff:
                reason = 'not-confirmed'
            elif status == 'actual' and day > cutoff:
                reason = 'future-actual'
            else:
                self.selected.append(dict(event, period='observed' if day <= cutoff else 'forecast'))
                if event['event'] == 'irrigation':
                    amounts.setdefault(day, []).append(event['amountMm'])
                continue
            self.ignored.append({'id': event['id'], 'reason': reason})
        if amounts.keys() & baseline.keys():
            self.notes.append(('event-overlap', '事件表灌溉量替代同日 irrigationEvents，不重复加水'))
        return {**baseline, **{day: math.fsum(values) for day, values in amounts.items()}}

    def thinning_schedule(self):
        """返回 {date: 保留比例 (0, 1]}；同一天多次疏苗按连乘合并。"""
        factors = {}
        for event in self.selected:
            if event['event'] != 'thinning':
                continue
            day = event['day']
            keep = max(0.0, 1.0 - float(event['fraction']))
            factors[day] = factors.get(day, 1.0) * keep
        return factors

    # 重放截至指定日的移除与恢复操作，返回当前失活对象集合。
    def inactive(self, day, previous):
        # 原始调查 ID 与稳定 ID 都可以作为事件目标。重放的是整张事件表而非上次预测。
        aliases = {item['sourceId']: item['id'] for item in previous if item.get('sourceId')}
        inactive = set()
        for event in self.selected:
            if event['day'] > day:
                break
            target = aliases.get(event['target'], event['target'])
            if event['event'] == 'remove':
                inactive.add(target)
            elif event['event'] == 'restore':
                inactive.discard(target)
        return inactive
