# ==========================================================================
# 文件：test-stream-robustness-20261201.py
# 功能：STREAM 引擎“健壮优先”（工业级 = 中间出错也要有结果）的最低级故障注入测试：
#   坏输入、缺失的同化/反演观测、超过阈值的 EB 未收敛，都必须仍写出产品、在 scene_summary.json 里标注
#   （warnings / degraded / skipped），不得中止运行。只验证“跑得出来并标注”，不验证精度。
# 运行：python -m pytest tools/test-stream-robustness-20261201.py（需先构建 Release 引擎；复用
#   test-stream-fixes-20261121.py 的 run / eb_config / rt_config）
# 约定：退出码 0 = 正常；2 = 收敛警告（EB 有未收敛像元，产品照常）；其余非零 = 失败。
# ==========================================================================

"""Fault-injection checks for the robust-first rule: a suspicious input or an unconverged solve is flagged, never fatal."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from osgeo import gdal

gdal.UseExceptions()
HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('fixes20261121', HERE / 'test-stream-fixes-20261121.py')
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)
run, eb_config, rt_config = base.run, base.eb_config, base.rt_config
OK_CODES = (0, 2)  # 0 ok, 2 non-converged warning (products still written)


def summary(out):
    return json.loads((out / 'scene_summary.json').read_text(encoding='utf-8'))


# 2026-12-01：EB 未收敛像元超过 maxUnconvergedFraction 时，原先整次运行中止（无任何产品、退出码 6）；
# 现在降为警告：照常输出，convergenceStatus=warning，warnings 里给出“超过阈值”，退出码 2。
def test_eb_unconverged_beyond_threshold_is_flagged_not_aborted(tmp_path):
    ret, out = run(tmp_path, 'abort', eb_config(maxIterations=1, maxUnconvergedFraction=0.01))
    assert ret.returncode in OK_CODES, ret.returncode
    assert ret.returncode != 6, 'must not exit with the convergence-abort code'
    for product in ('components.tif', 'eb_fluxes.tif', 'tir_brightness_temperature.tif', 'scene_summary.json'):
        assert (out / product).exists(), product
    data = summary(out)
    assert data['temperature']['convergenceStatus'] == 'warning'
    assert data['degraded'] is True
    assert any('超过阈值' in text for text in data['warnings']), data['warnings']
    assert '警告：' in ret.stdout


# 同化观测文件读不出来（文件不存在）：同化已跳过，退回背景场正向模拟并输出；runMode=simulation。
def test_missing_assimilation_observation_falls_back_to_simulation(tmp_path):
    config = eb_config()
    config['assimilation'] = dict(observation='lst', data=str(tmp_path / 'missing.tif'))
    ret, out = run(tmp_path, 'noobs', config)
    assert ret.returncode in OK_CODES, ret.stderr + ret.stdout
    data = summary(out)
    assert data['runMode'] == 'simulation'
    assert data['assimilation']['skipped'] is True and data['assimilation']['reason']
    assert data['degraded'] is True and any('同化已跳过' in text for text in data['warnings'])
    for product in ('components.tif', 'tir_brightness_temperature.tif'):
        assert (out / product).exists(), product
    assert not (out / 'analysis_components.tif').exists()
    with gdal.Open(str(out / 'tir_surface_temperature.tif')) as ds:
        assert np.isfinite(ds.ReadAsArray()).any()  # the background simulation really ran


# 同化观测的波段数不对（亮温观测需要 1 个热红外波段，这里给 2 个以外的错误文件）也属于“读不出来”，同样降级。
def test_wrong_band_count_assimilation_observation_falls_back(tmp_path):
    cfg = eb_config()
    with gdal.Open(str(base.CASE / 'inputs/dem.tif')) as ds:  # a valid raster with the right grid, but components need 4 bands
        obs = gdal.GetDriverByName('GTiff').Create(str(tmp_path / 'one_band.tif'), ds.RasterXSize, ds.RasterYSize, 1, gdal.GDT_Float32)
        obs.SetGeoTransform(ds.GetGeoTransform()); obs.SetProjection(ds.GetProjection())
        obs.GetRasterBand(1).WriteArray(np.full((ds.RasterYSize, ds.RasterXSize), 300, np.float32)); obs = None
    cfg['assimilation'] = dict(observation='components', data=str(tmp_path / 'one_band.tif'))
    ret, out = run(tmp_path, 'wrongbands', cfg)
    assert ret.returncode in OK_CODES, ret.stderr + ret.stdout
    data = summary(out)
    assert data['assimilation']['skipped'] is True and data['runMode'] == 'simulation'
    assert (out / 'components.tif').exists()


# LSCT 反演的观测文件读不出来：反演已跳过，背景（正向）产品照常输出。
def test_missing_inversion_observation_falls_back(tmp_path):
    config = rt_config(tmp_path, 'noinv', inversion=dict(target='lsct', observations=[
        dict(kind='brightness', value=dict(file=str(tmp_path / 'missing.tif')), wavelength=10.5, sigma=1.),
        dict(kind='brightness', value=dict(file=str(tmp_path / 'missing2.tif')), wavelength=11.5, sigma=1.)]))
    ret, out = run(tmp_path, 'noinv_out', config)
    assert ret.returncode in OK_CODES, ret.stderr + ret.stdout
    data = summary(out)
    assert data['inversion']['skipped'] is True and data['degraded'] is True
    assert any('反演已跳过' in text for text in data['warnings'])
    assert (out / 'tir_brightness_temperature.tif').exists()


# 对照：没有任何问题的运行，degraded=false 且 warnings 为空（标注不能误报）。用单像元 RT 做干净场景。
def test_clean_run_is_not_marked_degraded(tmp_path):
    ret, out = run(tmp_path, 'clean_out', rt_config(tmp_path, 'clean'))
    assert ret.returncode == 0, ret.stderr + ret.stdout
    data = summary(out)
    assert data['degraded'] is False and data['warnings'] == []


# 标准示例（005 MODIS 北京 EB，3×3）：数据包只有 3 个起转时次，第 3 个时次 6/9 像元未收敛。旧引擎在这里判 Aborted、
# 退出码 6、没有任何产品；现在照常出产品，并把它标成可疑。degraded 与 warnings 必须一致，且至少有那条“超过阈值”。
def test_standard_eb_example_runs_and_flags_the_suspect_node(tmp_path):
    ret, out = run(tmp_path, 'example', eb_config())
    assert ret.returncode in OK_CODES, ret.stderr + ret.stdout
    data = summary(out)
    assert data['degraded'] == bool(data['warnings'])
    assert any('超过阈值' in text for text in data['warnings']), data['warnings']
    assert (out / 'eb_fluxes.tif').exists() and (out / 'tir_brightness_temperature.tif').exists()
