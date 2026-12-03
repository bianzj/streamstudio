# ==========================================================================
# 文件：make_observation.py
# 功能：真实示例验收（run-acceptance.mjs）的“观测”栅格生成小工具：从一幅正向模拟输出的 GeoTIFF
#       取出指定波段，乘系数、加偏移后另存为 Float32 GeoTIFF（地理参考与网格不变）。
#       用于把正向模拟结果“当作观测”喂给反演 / 同化（不是真实卫星观测，验收清单里如实注明）。
# 用法：python make_observation.py --input in.tif --output out.tif [--bands 1,2] [--offset 2] [--scale 1]
#       --bands 缺省取全部波段；nodata（含 NaN）像元输出为 NaN，并把输出 nodata 设为 NaN。
# 依赖：rasterio + numpy（C:\work\miniconda\envs\python311 自带）；运行前设置 GDAL_DATA。
# 输出：在 stdout 打印一行 JSON：{"output":…, "bands":n, "width":w, "height":h, "valid":有限像元数}
# ==========================================================================
import argparse
import json

import numpy as np
import rasterio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--bands', default='', help='逗号分隔的 1 起波段号；缺省全部波段')
    parser.add_argument('--offset', type=float, default=0.0, help='加到每个有效像元上的偏移（例如 +2 K）')
    parser.add_argument('--scale', type=float, default=1.0, help='先乘的系数（例如反射率 ×1.05）')
    options = parser.parse_args()

    with rasterio.open(options.input) as source:
        bands = [int(item) for item in options.bands.split(',') if item.strip()] or list(range(1, source.count + 1))
        for band in bands:
            if band < 1 or band > source.count:
                raise SystemExit(f'波段号 {band} 超出范围 1–{source.count}：{options.input}')
        data = source.read(bands).astype('float64')
        nodata = source.nodata
        invalid = ~np.isfinite(data)
        if nodata is not None and np.isfinite(nodata):
            invalid |= data == nodata
        result = data * options.scale + options.offset
        result[invalid] = np.nan
        profile = source.profile.copy()
        profile.update(count=len(bands), dtype='float32', nodata=float('nan'), compress='deflate')
        # 保留输入波段描述，便于在结果查看器里辨认来源波段。
        descriptions = [source.descriptions[band - 1] for band in bands]
        with rasterio.open(options.output, 'w', **profile) as target:
            target.write(result.astype('float32'))
            for index, text in enumerate(descriptions, 1):
                if text:
                    suffix = f' (offset {options.offset:+g}, scale {options.scale:g})' if options.offset or options.scale != 1 else ''
                    target.set_band_description(index, text + suffix)
    print(json.dumps({'output': options.output, 'bands': len(bands), 'width': int(result.shape[2]),
                      'height': int(result.shape[1]), 'valid': int(np.isfinite(result).sum())}, ensure_ascii=False))


if __name__ == '__main__':
    main()
