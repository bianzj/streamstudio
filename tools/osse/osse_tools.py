# ==========================================================================
# 文件：osse_tools.py
# 功能：二维影像同化 OSSE 自检（pixel-osse.mjs）的栅格辅助工具，两个子命令：
#   noise    从真值正向输出取指定波段，加可复现的高斯噪声（numpy default_rng(seed)），写成观测 GeoTIFF；
#   evaluate 读同化输出（analysis_controls / background_controls / analysis_uncertainty / analysis_qa），
#            对真值统计土壤水分与 Vcmax25 的 bias、RMSE、1σ/2σ 覆盖率、误差下降比例，并按 LAI 分层；
#            同时给出“真值 − 背景”正向方向温度差（土壤水分对观测量的敏感度，信号）与观测噪声的比值。
# 波段定义（models/engine/shared/imaging/assimilation.cpp 写出时的描述，运行时再按描述核对一次，不按位置猜）：
#   analysis_controls.tif / background_controls.tif：1 soil moisture (m3 m-3)、2 Vcmax25、3 LAI
#   analysis_uncertainty.tif：1–4 组分温度 1σ，5 soil moisture analysis 1-sigma，6 Vcmax25 1-sigma，7 LAI 1-sigma
#   analysis_qa.tif：1 QA flags … 5 DFS、6 observations used … 12 analysis adopted (1 yes, 0 kept background)
# 用法：python osse_tools.py noise --input t.tif --band 1 --sigma 0.5 --seed 1 --output obs.tif
#       python osse_tools.py evaluate --analysis <同化输出目录> --truth-run <真值正向目录> --background-run <背景正向目录>
#              --truth-moisture 0.12 --lai inputs/lai.tif --region 55,85,135,165 [--band 1]
# 输出：stdout 一行 JSON。依赖 rasterio + numpy；运行前设置 GDAL_DATA，并把 conda 的 Library\bin 放到 PATH 上。
# ==========================================================================
import argparse
import json
import math
from pathlib import Path

import numpy as np
import rasterio


def read_all(path):
    with rasterio.open(path) as source:
        data = source.read().astype('float64')
        if source.nodata is not None and np.isfinite(source.nodata):
            data[data == source.nodata] = np.nan
        return data, list(source.descriptions), source.profile.copy()


def band_by_name(path, text):
    """按波段描述（子串，不区分大小写）找波段，找不到就报错——不按位置猜。"""
    data, names, _ = read_all(path)
    for index, name in enumerate(names):
        if name and text.lower() in name.lower():
            return data[index], name
    raise SystemExit(f'{path} 里找不到描述含“{text}”的波段：{names}')


def noise(options):
    data, names, profile = read_all(options.input)
    bands = [int(b) for b in options.band.split(',')]
    rng = np.random.default_rng(options.seed)
    out = np.stack([data[b - 1] for b in bands])
    valid = np.isfinite(out)
    out[valid] += rng.normal(0.0, options.sigma, size=int(valid.sum()))
    profile.update(count=len(bands), dtype='float32', nodata=float('nan'), compress='deflate')
    with rasterio.open(options.output, 'w', **profile) as target:
        target.write(out.astype('float32'))
        for index, band in enumerate(bands, 1):
            target.set_band_description(index, f'{names[band - 1] or "band"} + N(0, {options.sigma} K) seed {options.seed}')
    added = out[valid] - np.stack([data[b - 1] for b in bands])[valid]
    print(json.dumps({'output': options.output, 'bands': bands, 'valid': int(valid.sum()),
                      'noiseMean': float(added.mean()) if added.size else None,
                      'noiseStd': float(added.std()) if added.size else None}))


def stats(error, sigma=None):
    error = error[np.isfinite(error)]
    if not error.size:
        return {'n': 0}
    result = {'n': int(error.size), 'bias': float(error.mean()), 'rmse': float(math.sqrt(float((error ** 2).mean()))),
              'mae': float(np.abs(error).mean())}
    return result


def coverage(error, sigma):
    mask = np.isfinite(error) & np.isfinite(sigma) & (sigma > 0)
    if not mask.any():
        return {'n': 0}
    z = np.abs(error[mask]) / sigma[mask]
    return {'n': int(mask.sum()), 'within1Sigma': float((z <= 1).mean()), 'within2Sigma': float((z <= 2).mean()),
            'meanSigma': float(sigma[mask].mean()), 'medianZ': float(np.median(z))}


def evaluate(options):
    run = Path(options.analysis)
    r0, r1, c0, c1 = [int(v) for v in options.region.split(',')]
    window = (slice(r0, r1), slice(c0, c1))
    a_moisture, a_name = band_by_name(run / 'analysis_controls.tif', 'soil moisture')
    a_vcmax, _ = band_by_name(run / 'analysis_controls.tif', 'Vcmax25')
    b_moisture, b_name = band_by_name(run / 'background_controls.tif', 'soil moisture')
    b_vcmax, _ = band_by_name(run / 'background_controls.tif', 'Vcmax25')
    s_moisture, s_name = band_by_name(run / 'analysis_uncertainty.tif', 'soil moisture analysis 1-sigma')
    s_vcmax, _ = band_by_name(run / 'analysis_uncertainty.tif', 'Vcmax25 analysis 1-sigma')
    used, _ = band_by_name(run / 'analysis_qa.tif', 'observations used')
    adopted, _ = band_by_name(run / 'analysis_qa.tif', 'analysis adopted')
    dfs, _ = band_by_name(run / 'analysis_qa.tif', 'degrees of freedom')
    flags, _ = band_by_name(run / 'analysis_qa.tif', 'QA flags')
    lai = read_all(options.lai)[0][0]

    def cut(array):
        return array[window]

    analysed = np.isfinite(cut(used)) & (cut(used) >= 1)
    adopted_mask = analysed & (cut(adopted) == 1)
    truth_moisture = options.truth_moisture
    # Vcmax 真值 = 地类表缺省值；真值与背景用同一份 classes.json，所以真值 Vcmax = 背景 Vcmax。
    truth_vcmax = cut(b_vcmax)
    groups = {}
    for label, mask in [('analysed', analysed), ('adopted', adopted_mask)]:
        m_a = np.where(mask, cut(a_moisture) - truth_moisture, np.nan)
        m_b = np.where(mask, cut(b_moisture) - truth_moisture, np.nan)
        v_a = np.where(mask, cut(a_vcmax) - truth_vcmax, np.nan)
        sa, sb = stats(m_a), stats(m_b)
        groups[label] = {
            'pixels': int(mask.sum()),
            'moisture': {'background': sb, 'analysis': sa,
                         'errorReduction': (1 - sa['rmse'] / sb['rmse']) if sa.get('n') and sb.get('rmse') else None,
                         'coverage': coverage(m_a, np.where(mask, cut(s_moisture), np.nan)),
                         'analysisMean': float(np.nanmean(np.where(mask, cut(a_moisture), np.nan))) if mask.any() else None},
            'vcmax': {'analysis': stats(v_a), 'coverage': coverage(v_a, np.where(mask, cut(s_vcmax), np.nan)),
                      'relativeRmse': (stats(v_a)['rmse'] / float(np.nanmean(np.where(mask, truth_vcmax, np.nan))))
                      if mask.any() and stats(v_a).get('n') else None},
            'meanDfs': float(np.nanmean(np.where(mask, cut(dfs), np.nan))) if mask.any() else None,
        }
    # 按 LAI 分层（只看被采用的像元）：土壤水分对方向温度的影响随植被覆盖增大而减弱。
    layers = []
    lai_cut = cut(lai)
    for low, high in [(0, 1), (1, 3), (3, 100)]:
        mask = adopted_mask & np.isfinite(lai_cut) & (lai_cut >= low) & (lai_cut < high)
        m_a = np.where(mask, cut(a_moisture) - truth_moisture, np.nan)
        m_b = np.where(mask, cut(b_moisture) - truth_moisture, np.nan)
        sa, sb = stats(m_a), stats(m_b)
        layers.append({'lai': f'[{low}, {high if high < 100 else "∞"})', 'pixels': int(mask.sum()),
                       'backgroundRmse': sb.get('rmse'), 'analysisRmse': sa.get('rmse'), 'analysisBias': sa.get('bias'),
                       'within2Sigma': coverage(m_a, np.where(mask, cut(s_moisture), np.nan)).get('within2Sigma')})
    # 信号：真值与背景正向方向温度之差（同一波段），与观测噪声比较。
    signal = {}
    if options.truth_run and options.background_run:
        band = options.band
        truth = read_all(Path(options.truth_run) / options.product)[0][band - 1][window]
        background = read_all(Path(options.background_run) / options.product)[0][band - 1][window]
        diff = truth - background
        valid = np.isfinite(diff) & analysed
        if valid.any():
            signal = {'product': options.product, 'band': band, 'pixels': int(valid.sum()),
                      'meanTruthMinusBackgroundK': float(diff[valid].mean()),
                      'rmsTruthMinusBackgroundK': float(math.sqrt(float((diff[valid] ** 2).mean()))),
                      'maxAbsK': float(np.abs(diff[valid]).max())}
    flag_values = cut(flags)[analysed]
    bits = {str(bit): int(((flag_values.astype('int64') >> bit) & 1).sum()) for bit in range(13) if flag_values.size}
    print(json.dumps({'bandNames': {'analysisMoisture': a_name, 'backgroundMoisture': b_name, 'moistureSigma': s_name},
                      'regionPixels': int((r1 - r0) * (c1 - c0)), 'groups': groups, 'laiLayers': layers,
                      'signal': signal, 'qaBitCounts': bits}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description='二维影像同化 OSSE 辅助工具')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('noise')
    p.add_argument('--input', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--band', default='1', help='逗号分隔的 1 起波段号')
    p.add_argument('--sigma', type=float, default=0.5)
    p.add_argument('--seed', type=int, default=20261203)
    p = sub.add_parser('evaluate')
    p.add_argument('--analysis', required=True)
    p.add_argument('--truth-run', default='')
    p.add_argument('--background-run', default='')
    p.add_argument('--truth-moisture', type=float, required=True)
    p.add_argument('--lai', required=True)
    p.add_argument('--region', required=True, help='startRow,endRow,startColumn,endColumn（终点不含）')
    p.add_argument('--product', default='tir_surface_temperature.tif')
    p.add_argument('--band', type=int, default=1)
    options = parser.parse_args()
    noise(options) if options.command == 'noise' else evaluate(options)


if __name__ == '__main__':
    main()
