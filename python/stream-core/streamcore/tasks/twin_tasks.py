"""作物孪生任务：按实况日期分开保存历史、预测和可独立打开的三维工程。"""
from __future__ import annotations

import csv

from ..geotiff import InputError
from .growth_tasks import _crop_config, _date, _note_all, _path, _write_csv, _write_json


# 根据模板和调查数据生成日快照；对象索引失败不影响实况物理状态。
def _scenes(ctx, cfg, crop_key, rows, predicted, issue, events, previous):
    template = _path(ctx, 'sceneTemplate')
    survey = _path(ctx, 'survey')
    if not template:
        if survey or ctx.parameters.get('sceneDates'):
            ctx.degrade('scene-template', '未指定 sceneTemplate，仅输出逐日状态')
        return []
    if crop_key not in ('maize', 'maize-spring'):
        ctx.degrade('scene-crop', '当前仅支持玉米三维重建；保留该作物的状态和预测')
        return []
    from streamgrowth.twin_scene import build_scene
    actual = {r['date']: r for r in rows}
    by_date = {**actual, **{r['date']: r for r in predicted}}
    reference = rows[-1]
    if survey:
        try:
            reference = actual[_date(ctx.parameters.get('surveyDate'), 'surveyDate')]
        except (KeyError, InputError):
            ctx.degrade('survey-date', '测量日必须在已计算的实况内，未用未知或未来调查表生成工程')
            return []
    dates = ctx.parameters.get('sceneDates') or [rows[-1]['date'], *([predicted[-1]['date']] if predicted else [])]
    from streamgrowth.twin_registry import load_registry, write_registry
    issued = rows[-1]['date'].isoformat()
    prior, prior_day = load_registry(previous, events.field_id, cfg.start_date, issued, ctx.warn)
    selected = set()
    for raw in dates:
        try:
            day = _date(raw, 'sceneDates')
            if day in by_date:
                selected.add(day)
            else:
                ctx.warn(f'{raw} 未计算，跳过该三维快照')
        except InputError as exc:
            ctx.warn(str(exc))
    selected.update(e['day'] for e in events.selected if e['event'] != 'irrigation' and e['day'] in by_date)
    scenes = []
    latest = None
    previous_objects = []
    for day in sorted(selected):
        try:
            if prior and day >= prior_day:
                previous_objects, prior = prior, []
            inactive = events.inactive(day, previous_objects)
            kind = 'forecast' if day not in actual else 'observed'
            relative = f'{issue}/{kind}/scenes/{day}'
            scene = build_scene(template, survey, ctx.output_dir / relative, by_date[day], reference,
                                latitude=cfg.latitude, longitude=cfg.longitude, period=kind,
                                issued=issued, input_note=ctx.parameters['inputNote'], object_namespace=events.field_id,
                                previous_objects=previous_objects, inactive_ids=inactive, scene_model=ctx.parameters['sceneModel'],
                                voxel_meteo=_path(ctx, 'voxelMeteo'), voxel_size=ctx.parameters['voxelSizeM'],
                                utc_offset=ctx.parameters['utcOffsetHours'])
            if ctx.parameters['sceneModel'] == 'voxeleb' and scene['mode'] != 'eVoxelEB':
                ctx.degrade(f'voxel-forcing-{day}', f'{day} 无可用逐节点气象，保留 VoxelRT 快照')
            name = f'{relative}/project.json'
            # 大型逐株映射单独写出，不在摘要和时间轴中重复嵌入。
            previous_objects = scene.pop('objects')
            if kind == 'observed':
                latest = day, name, previous_objects
            known = {key for obj in previous_objects for key in (obj['id'], obj.get('sourceId')) if key}
            for target in inactive - known:
                ctx.warn(f'对象 {target} 未匹配，无法在场景中移除')
            index = f'{relative}/objects.json'
            try:
                write_registry(ctx.output_dir / index, events.field_id, day, name, previous_objects)
            except (OSError, ValueError, TypeError) as exc:
                ctx.degrade(f'object-index-{day}', f'对象映射写入失败，保留场景：{exc}')
                index = None
            scenes.append(dict(scene, project=name, objectIndex=index))
            ctx.products.append({'file': name, 'description': f'玉米三维场景 {day}（{kind}）'})
            for message in scene['warnings']:
                ctx.warn(message)
        except (ValueError, TypeError, OSError, ArithmeticError, KeyError, IndexError, csv.Error, InputError) as exc:
            ctx.degrade(f'scene-{day}', f'{day} 三维重建失败，保留逐日状态：{exc}')
    if latest and (prior_day is None or latest[0] >= prior_day):
        try:
            path = f'observed/{issued}/objects.json'
            write_registry(ctx.output_dir / path, events.field_id, *latest)
            ctx.products.append({'file': path, 'description': '最近实况的对象与三维原型、位置行映射（不含预测）'})
        except (OSError, TypeError, ValueError) as exc:
            ctx.degrade('object-index', f'对象索引未保存，实况物理状态不受影响：{exc}')
    return scenes


# 分开生成实况与预测，并将逐日状态和场景索引写入任务输出。
def crop_twin(ctx):
    from streamgrowth import twin
    from streamgrowth.twin_events import EventPlan
    from streamgrowth.twin_registry import namespace
    from streamgrowth.crop import STATE_COLUMNS
    from streamgrowth.soilwater import CanopyWater

    p = ctx.parameters
    cfg = _crop_config(ctx)
    cfg.canopy_capacity = p['canopyCapacityMmPerLai']
    field_id = p['fieldId'].strip() if p['fieldId'] else None
    events = EventPlan.read(_path(ctx, 'eventsFile'), namespace(cfg, field_id), p['utcOffsetHours'])
    cutoff = _date(p['asOf'], 'asOf')
    if cutoff < cfg.start_date:
        raise InputError('asOf 不可早于播种 / 移栽日')
    previous = _path(ctx, 'checkpointIn')
    if previous is None and (ctx.output_dir / 'observed').is_dir():
        previous = ctx.output_dir / 'observed'
    ctx.progress(10, '核对实况日期、历史驱动和根区观测')
    try:
        point, rows, predicted, notes = twin.advance(
            cfg, _path(ctx, 'weather', required=True), cutoff, observations=_path(ctx, 'observations'),
            previous=previous, events=events, field_id=field_id,
            forecast=_path(ctx, 'forecastWeather'), horizon=p['forecastDays'])
    except (ValueError, OSError, csv.Error) as exc:
        raise InputError(str(exc)) from None
    _note_all(ctx, notes)
    issued = rows[-1]['date'].isoformat()
    history = None
    ctx.progress(60, '保存日末状态与逐日水量账')
    if point.checkpoint:
        name = f'observed/{issued}/history.json'
        try:
            path = ctx.output_dir / name
            path.parent.mkdir(parents=True, exist_ok=True)
            twin.save_history(path, point.checkpoint, rows, field_id=field_id)
            history = name
            ctx.products.append({'file': name, 'description': '实况历史与可续算状态；不含预测'})
        except (ValueError, TypeError, OSError) as exc:
            ctx.degrade('history-write', f'保存实况断点失败，保留计算结果：{exc}')
    issue = f'issues/{issued}'
    (ctx.output_dir / issue).mkdir(parents=True, exist_ok=True)
    columns = (*STATE_COLUMNS, 'observed_root_moisture', *CanopyWater.FIELDS)
    _write_csv(ctx, f'{issue}/observed.csv', rows, columns, '截至实况日的完整逐日状态与水量账')
    if predicted:
        _write_csv(ctx, f'{issue}/forecast.csv', predicted, (*columns, 'forcing'), '独立预测，不纳入实况断点')
    ctx.progress(80, '按调查数据和生长状态重建三维场景')
    scenes = _scenes(ctx, cfg, point.info['cropKey'], rows, predicted, issue, events, previous)
    ctx.result.update({'asOf': issued, 'inputNote': p['inputNote'], 'resumedFrom': point.resumed_from, 'checkpointOut': history,
                       'fieldId': events.field_id, 'scheduledEvents': len(events.selected), 'ignoredEvents': len(events.ignored),
                       'computedDays': len(point.rows), 'historyDays': len(rows), 'forecastDays': len(predicted),
                       'observedWater': twin.water_summary(rows), 'forecastWater': twin.water_summary(predicted),
                       'waterRegime': point.info['waterRegime'], 'crop': point.info['cropKey'], 'scenes': scenes})
    _write_json(ctx, f'{issue}/timeline.json', {'kind': 'stream-crop-twin', 'schemaVersion': 1, **ctx.result,
                'events': events.selected, 'skippedEvents': events.ignored,
                'observed': rows, 'forecast': predicted, 'degraded': ctx.degraded}, '实况、预测及三维快照索引（路径相对任务输出目录）')
