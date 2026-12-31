"""地块的对象索引：只从更早实况恢复，几何和物理存档分离。"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

from . import checkpoint

MODEL = 'twin.objects.v1'


# 优先使用地块标识，否则由作物、起始日期及经纬度派生稳定命名空间。
def namespace(cfg, field_id):
    if field_id:
        return field_id.strip()
    # 不以文件路径、显示名、日末日期或调查表的行号作键。
    identity = [cfg.crop, cfg.start_date.isoformat(), cfg.latitude, cfg.longitude]
    return 'plot-' + checkpoint.digest(identity)[:20]


# 查找早于本次实况的对象索引；读取失败发出提示而不恢复预测对象。
def load_registry(root, field_id, start, issue, warn):
    if not root:
        return [], None
    root = Path(root)
    if root.is_file():
        paths = [root.with_name('objects.json')]
    else:
        paths = sorted(root.glob('????-??-??/objects.json'), reverse=True)
    for path in paths:
        if not path.is_file() or not start.isoformat() <= path.parent.name < issue:
            continue
        try:
            day, _, state = checkpoint.load(path, model=MODEL)
            if state['fieldId'] != field_id or not start <= day < dt.date.fromisoformat(issue):
                continue
            records = state['objects']
            if not isinstance(records, list) or not all(isinstance(r, dict) and r.get('id') for r in records):
                raise ValueError('对象映射不完整')
            return records, day
        except (OSError, KeyError, TypeError, ValueError, RecursionError) as exc:
            warn(f'跳过损坏的对象索引 {path}：{exc}')
    return [], None


# 将对象状态与地块、日期和工程身份关联后写入独立断点。
def write_registry(path, field_id, day, project, objects):
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {'fieldId': field_id, 'project': project, 'objects': objects}
    checkpoint.save(path, model=MODEL, day=day, inputs_hash=checkpoint.digest([field_id, day.isoformat(), project]), state=state)
