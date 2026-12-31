"""孪生对象身份与平面位置匹配。坐标为原始局部米坐标，不使用渲染原点、行号或冠高。"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
import math
from urllib.parse import quote


# 分别转义命名空间与对象类型，避免分隔符与原始标识混淆。
def object_prefix(namespace, kind):
    if not isinstance(namespace, str) or not namespace.strip() or not isinstance(kind, str) or not kind.strip():
        raise ValueError("对象命名空间和类型不可为空")
    return f"{quote(namespace.strip(), safe='')}:{quote(kind.strip(), safe='')}:"


# 将调查标识规范为去空白的字符串，空标识按缺失处理。
def _key(source_id):
    return None if source_id is None else (str(source_id).strip() or None)


def stable_id(namespace, kind, source_id, north_m, east_m):
    """首次登记：有调查编号用编号；无编号用唯一可往返的坐标文本，统一 ±0。"""
    prefix = object_prefix(namespace, kind)
    key = _key(source_id)
    if key is not None:
        return prefix + 'src:' + quote(key, safe='')
    x, y = float(north_m), float(east_m)
    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError("无编号对象须有有限局部坐标")
    return f"{prefix}xy:{x or 0.0},{y or 0.0}"


def match_objects(points, *, namespace, kind, warnings, previous_objects=None, inactive_ids=(), radius_m=0.10):
    """points 为 (sourceId 或 None, northM, eastM) 序列，返回 {原始下标: 对象} 和缺测对象列表。

    先锁定相同调查编号，剩余候选按距离和稳定键一对一分配，不把不同显式编号混为一株。
    调用方每期传入累计停用集合；未观测到的旧对象保留末次位置供重现，不继承本期实例行号。
    """
    prefix = object_prefix(namespace, kind)
    if not math.isfinite(radius_m) or radius_m <= 0:
        raise ValueError("匹配半径须为有限正数")
    old, by_source = {}, {}
    skipped = 0
    for item in previous_objects or ():
        try:
            ident = item['id']
            x, y = float(item['northM']), float(item['eastM'])
            key = _key(item.get('sourceId'))
            if (not isinstance(ident, str) or not ident.startswith(prefix) or ident in old or key in by_source
                    or not math.isfinite(x) or not math.isfinite(y)):
                raise ValueError
        except (KeyError, TypeError, ValueError, OverflowError):
            skipped += 1
            continue
        old[ident] = dict(item, northM=x, eastM=y, sourceId=key)
        if key is not None:
            by_source[key] = ident
    if skipped:
        warnings.append(f"忽略 {skipped} 条跨命名空间、重复或无效的旧对象记录")

    # 有编号优先。对重复编号、重复坐标按固定顺序选取，避免按调查表行号分配身份。
    records = [(_key(key), float(x), float(y)) for key, x, y in points]
    order = sorted(range(len(records)), key=lambda i: (records[i][0] is None, *records[i]))
    labels, positions, unique = set(), set(), []
    taken, assigned = set(), {}
    for i in order:
        key, x, y = records[i]
        if not (math.isfinite(x) and math.isfinite(y)) or key in labels or (x, y) in positions:
            continue
        positions.add((x, y))
        unique.append(i)
        if key is not None:
            labels.add(key)
        if key in by_source:
            ident = by_source[key]
            taken.add(ident)
            assigned[i] = (ident, 'sourceId')
    if len(order) != len(unique):
        warnings.append(f"跳过 {len(order) - len(unique)} 条重复调查编号、重复坐标或坐标无效的记录")

    # 稀疏空间索引，避免整景距离矩阵。先生成全部候选再分配，排序不影响冲突时的归属。
    # 以匹配半径为格宽对局部坐标向下取整，得到空间分桶键。
    def cell(x, y):
        return math.floor(x / radius_m), math.floor(y / radius_m)

    grid = defaultdict(list)
    for ident, prev in old.items():
        if ident not in taken:
            grid[cell(prev['northM'], prev['eastM'])].append(ident)
    candidates, hits, claims = [], Counter(), Counter()
    for rank, i in enumerate(unique):
        if i in assigned:
            continue
        key, x, y = records[i]
        a, b = cell(x, y)
        for u in range(a - 1, a + 2):
            for v in range(b - 1, b + 2):
                for ident in grid.get((u, v), ()):
                    prev = old[ident]
                    if key is not None and prev['sourceId'] is not None:
                        continue
                    distance = math.hypot(x - prev['northM'], y - prev['eastM'])
                    if distance <= radius_m:
                        candidates.append((distance, rank, ident, i))
                        hits[i] += 1
                        claims[ident] += 1
    ambiguous = {i for _, _, ident, i in candidates if hits[i] > 1 or claims[ident] > 1}
    if ambiguous:
        warnings.append(f"{len(ambiguous)} 个对象的空间匹配有歧义，按距离和稳定键一对一分配，请核查调查编号")
    neighbors, owners = defaultdict(list), {}
    for _, _, ident, i in sorted(candidates):
        if i in ambiguous:
            neighbors[i].append(ident)
        if i not in assigned and ident not in taken:
            assigned[i] = (ident, 'spatial')
            owners[ident] = i
            taken.add(ident)

    # 最近邻先占有时会使另一株无 ID 可用；仅在有争议的局部找增广路。
    # 已按调查编号锁定的对象不在候选图里，绝不参与换位。
    for start in neighbors:
        if start in assigned:
            continue
        queue, via = deque([start]), {}
        while queue:
            i = queue.popleft()
            for ident in neighbors[i]:
                if ident in via:
                    continue
                via[ident] = i
                if ident in owners:
                    queue.append(owners[ident])
                    continue
                taken.add(ident)
                while ident is not None:
                    j = via[ident]
                    prior = assigned.get(j, (None,))[0]
                    assigned[j], owners[ident] = (ident, 'spatial'), j
                    ident = prior
                queue.clear()
                break

    reserved = set(old)
    current = {}
    for i in unique:
        key, x, y = records[i]
        if i in assigned:
            ident, match = assigned[i]
            key = key or old[ident]['sourceId']
        else:
            ident = base = stable_id(namespace, kind, key, x, y)
            suffix = 1
            while ident in reserved:  # 原坐标已由漂移对象占用；不能复用其旧标识
                suffix += 1
                ident = f'{base}~{suffix}'
            reserved.add(ident)
            match = 'new'
        current[i] = dict(id=ident, sourceId=key, northM=x, eastM=y, match=match,
                          ambiguous=i in ambiguous, status='active')
    missing = [dict(old[ident], match='unobserved', ambiguous=False, status='missing')
               for ident in sorted(old.keys() - taken)]
    if missing:
        warnings.append(f"{len(missing)} 个历史对象本期缺测，保留标识和末次坐标，未自动判定为移除")
    # 停用在匹配后处理，旧株的 ID 不因本期过滤而被邻株使用。稳定 ID 优先于同名调查编号。
    targets = (inactive_ids,) if isinstance(inactive_ids, str) else (inactive_ids or ())
    targets = {str(t).strip() for t in targets if t is not None and str(t).strip()}
    aliases = targets - reserved
    resolved = set()
    for obj in [*current.values(), *missing]:
        if obj['id'] in targets or obj['sourceId'] in aliases:
            obj['status'] = 'inactive'
            resolved.update((obj['id'], obj['sourceId']))
        obj.update(heightM=None, leafAreaM2=0.0, positionFile=None, positionLine=None, prototype=None, prototypeFile=None)
    if targets - resolved:
        warnings.append(f"{len(targets - resolved)} 个停用标识未匹配到本命名空间对象")
    return current, missing
