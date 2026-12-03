# ==========================================================================
# 文件：compare.py
# 功能：回归测试第 3 步——对比两个变体（如 base 与 new 引擎）在每个共同算例上的运行结果与耗时，
#       并可用 --tolerance 作为“纯性能改动不得改变结果”的门禁（超限时以状态 1 退出）。
# 主要模块：
#   1. stats / Variant：数组统计量（均值、中位数、p99、最大值、非有限值个数）与变体目录访问；
#   2. tiffs：各 TIFF 每个波段的统计（反射率波段另数大于 1 的像元数）；
#   3. voxeleb：VoxelEB 按体元类型（土壤/植被/建筑/水体）平均的 T、H、LE、G、SW、Rn 与迭代数；
#   4. facet_convergence：从 stdout.txt 的 FACET_CONVERGENCE 行取 FacetEB 每节点收敛信息；
#   5. facetrt：FacetRT 各波段 bandRadiosity 统计与图边数；
#   6. summary / relative_change / main：按模式汇总、计算相对变化并打印、写 --json、判定门禁。
# 数据流：<workDir>/runs/<变体>/<算例>/{result.json, stdout.txt, out/*} → 屏幕报告（可选 JSON）。
# 与其他文件的关系：用 rasterio_lite.read_tiff 读 TIFF；result.json 由 run.mjs 写；
#       算例名与模式来自 cases.mjs（经 result.json 的 mode 字段）。
# 约定：容差是“被比较的均值”的最大相对变化 |b-a|/max(|a|,1e-12)；仅 TIFF 均值、VoxelEB 的 T 与 Rn、
#       FacetRT 波段均值参与门禁，FacetEB 收敛信息、迭代数和耗时只打印、不判定；
#       其中 FacetEB 收敛状态/迭代数、VoxelEB 迭代数的差异会在对应行标 [CHANGED, not gated]，并在末尾汇总列出。
# 用法：python -I tools/regression/compare.py <workDir> <A> <B> [--json out.json] [--tolerance 1e-4]
# ==========================================================================

"""Compare two regression variants over every prepared case.

usage: python -I tools/regression/compare.py <workDir> <variantA> <variantB> [--json out.json] [--tolerance 1e-3]

Prints, per case: exit codes and run time, per-band means/p99 of every TIFF,
VoxelEB per-type energy terms and iteration counts, FacetEB convergence lines,
FacetRT per-band statistics. With --tolerance the script exits with status 1
when any compared mean changes by more than that relative amount (use it for
changes that must not alter results, e.g. pure performance work).
"""
import argparse, glob, hashlib, json, os, re, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rasterio_lite import read_tiff  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from facet_document import read_document  # noqa: E402  (JSON / binary facet result reader)

# 体元类型编号（voxel_scene_links.bin 第 5 列）对应的名称。
TYPE_NAMES = {0: 'null', 1: 'soil', 2: 'veg', 3: 'bldg', 4: 'water'}


# 作用：有限值的 mean/p50/p99/max 及非有限值个数；全部非有限时只返回个数。
def stats(a, finite=None):
    a = np.asarray(a, np.float64)
    if finite is None:
        finite = np.isfinite(a)
    if not finite.any():
        return {'n': int(a.size), 'nonfinite': int((~finite).sum())}
    v = a[finite]
    return {'mean': float(v.mean()), 'p50': float(np.median(v)), 'p99': float(np.percentile(v, 99)),
            'max': float(v.max()), 'nonfinite': int((~finite).sum())}


# 一个变体的运行根目录 <workDir>/runs/<name>；result(case) 读 run.mjs 写的 result.json。
class Variant:
    def __init__(self, work, name):
        self.root = os.path.join(work, 'runs', name)

    def path(self, case, *parts):
        return os.path.join(self.root, case, *parts)

    def result(self, case):
        p = self.path(case, 'result.json')
        return json.load(open(p)) if os.path.isfile(p) else None


def masked_dataset(path):
    try:
        from osgeo import gdal
    except ImportError as error:
        raise ValueError(f'{path}: reading the explicit TIFF mask requires GDAL Python bindings') from error
    dataset = gdal.Open(path)
    if dataset is None:
        raise ValueError(f'{path}: GDAL could not open the masked TIFF')
    return dataset


# 作用：统计算例 out/ 下每个 TIFF 的每个波段；键为“文件名|波段名”。
# 波段名缺失时用 b0、b1…；名称含 Reflectance 的波段额外统计 > 1 的像元数（反射率不应超过 1）。
def tiffs(v, case):
    out = {}
    for p in sorted(glob.glob(v.path(case, 'out', '*.tif'))):
        bands, names, metadata = read_tiff(p)
        dataset = masked_dataset(p) if metadata['explicit_mask'] else None
        nodata = float(metadata['gdal_nodata']) if 'gdal_nodata' in metadata else None
        dtype = np.dtype(metadata['sample_dtype'])
        if nodata is not None and dtype.kind == 'f' and abs(nodata) <= np.finfo(dtype).max:
            nodata = float(dtype.type(nodata))
        for i, n in enumerate(names):
            band = bands[i]
            valid = np.isfinite(band)
            if nodata is not None:
                valid &= band != nodata
            if dataset is not None:
                mask = dataset.GetRasterBand(i + 1).GetMaskBand().ReadAsArray()
                if mask is None or mask.shape != band.shape:
                    raise ValueError(f'{p}: could not read the valid-pixel mask for band {i + 1}')
                valid &= mask != 0
            e = stats(band, valid)
            e['shape'] = band.shape
            e['validMaskSha256'] = hashlib.sha256(np.packbits(valid)).hexdigest()
            if 'Reflectance' in n:
                e['gt1'] = int(np.count_nonzero(valid & (band > 1)))
            label = n if names.count(n) == 1 else f'b{i}:{n}'
            out[os.path.basename(p) + '|' + label] = e
    return out


# 作用：读 VoxelEB 的过程输出，按体元类型对每个节点取平均。
# 输入：process/voxel_scene_links.bin（int32 x 6，第 5 列为类型）、voxeleb_T=*.bin/json（能量项）、
#       voxelrt_T=*.bin（辐射项，8 列）、diagnostics/energy_balance_node=*.json（迭代数）。
# 输出：{节点标记: {类型: {T,H,LE,G,SW,Rn,G/Rn}, _iter, _outside}}。
def voxeleb(v, case):
    base = v.path(case, 'out')
    links_path = os.path.join(base, 'process', 'voxel_scene_links.bin')
    if not os.path.isfile(links_path):
        return {}
    typ = np.fromfile(links_path, dtype='<i4').reshape(-1, 6)[:, 4]
    res = {}
    for meta in sorted(glob.glob(os.path.join(base, 'process', 'voxeleb_T=*.json'))):
        tok = re.search(r'T=(.*)\.json', meta).group(1)
        # （下面按元数据取记录宽度 recordFloats（缺省 18）和温度列偏移；缺省温度列取最后一列。）
        # Record width depends on the soil method (method 2 appends the
        # layer temperatures); read it and the temperature offset from metadata.
        info = json.load(open(meta, encoding='utf-8'))
        width = int(info.get('recordFloats', 18))
        tcol = next((f['offset'] for f in info.get('fields', []) if f.get('id') == 'temperature'), width - 1)
        eb = np.fromfile(os.path.join(base, 'process', f'voxeleb_T={tok}.bin'), dtype='<f4').reshape(-1, width)
        rt = np.fromfile(os.path.join(base, 'process', f'voxelrt_T={tok}.bin'), dtype='<f4').reshape(-1, 8)
        node = {}
        for tid in sorted(set(typ.tolist())):
            m = typ == tid
            row = {k: float(np.nanmean(a[m, col])) for k, a, col in
                   (('T', eb, tcol), ('H', eb, 4), ('LE', eb, 3), ('G', eb, 5), ('SW', rt, 3), ('Rn', rt, 5))}
            row['G/Rn'] = row['G'] / row['Rn'] if abs(row['Rn']) > 1 else None
            node[TYPE_NAMES.get(tid, str(tid))] = row
        diag = glob.glob(os.path.join(base, 'diagnostics', f'energy_balance_node=*_T={tok}.json'))
        if diag:
            d = json.load(open(diag[0], encoding='utf-8'))
            node['_iter'] = d.get('temperatureIterations')
            node['_outside'] = d.get('budgetStatesOutsideTolerance')
        res[tok] = node
    return res


# 作用：解析 stdout.txt 中以 FACET_CONVERGENCE 开头的行，字段依次为节点、是否收敛、迭代数、
# 最大温度变化 dT、最大残差 maxRes、等效温差 maxEqK（列含义按引擎输出，待核对）。
def facet_convergence(v, case):
    p = v.path(case, 'stdout.txt')
    rows = []
    if os.path.isfile(p):
        for line in open(p, encoding='utf-8', errors='replace'):
            if line.startswith('FACET_CONVERGENCE'):
                f = line.split()
                rows.append({'node': int(f[1]), 'conv': int(f[2]), 'iter': int(f[3]), 'dT': float(f[4]),
                             'maxRes': float(f[5]), 'maxEqK': float(f[6])})
    return rows


# 作用：读 FacetRT 的 facetrt.json：有向边数与各波段 bandRadiosity 的统计
# （数组按 2 x facetCount 个面元记录重排，每个波段一行）。
def facetrt(v, case):
    p = v.path(case, 'out', 'facetrt.json')
    if not os.path.isfile(p):
        return {}
    d = read_document(p, only={'bandRadiosity'})  # JSON or binary facet result (tools/facet_document.py)
    out = {'graphEdges': d.get('graph', {}).get('directedEdges')}
    if 'bandRadiosity' in d:
        n = 2 * d['facetCount']
        br = np.asarray(d['bandRadiosity'], np.float64).reshape(-1, n)
        for i, w in enumerate(d['wavelengths']):
            out[f'band{w}'] = stats(br[i]) | {'gt1': int((br[i] > 1).sum())}
    return out


# 作用：按计算模式选择需要汇总的内容（TIFF / VoxelEB / FacetEB / FacetRT）；无 out 目录则只含 run。
def summary(v, case, run):
    s = {'run': run}
    if not run or not os.path.isdir(v.path(case, 'out')):
        return s
    mode = run.get('mode')
    if mode in ('eRaytracing', 'eVoxelRT', 'eVoxelEB'):
        s['tif'] = tiffs(v, case)
    if mode == 'eVoxelEB':
        s['voxeleb'] = voxeleb(v, case)
    if mode == 'eFacetEB':
        s['conv'] = facet_convergence(v, case)
    if mode == 'eFacetRT':
        s['facetrt'] = facetrt(v, case)
    return s


# 作用：对两个变体共有的算例逐一打印对比；worst 记录门禁指标的最大相对变化。
# 退出状态：指定 --tolerance 且 worst 超限时为 1，否则 0。
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('work'); parser.add_argument('a'); parser.add_argument('b')
    parser.add_argument('--json')
    # --tolerance 的覆盖范围见文件头“约定”：只有下面这些均值参与判定，其余（收敛状态、迭代数、耗时等）只打印并在末尾汇总。
    parser.add_argument('--tolerance', type=float,
                        help='fail (exit 1) if the mean of any gated quantity changes by more than this relative amount. '
                             'Gated: TIFF band means, VoxelEB T and Rn per voxel type, FacetRT band means. '
                             'NOT gated (printed only): FacetEB convergence flag / iteration count / residuals, '
                             'VoxelEB iteration counts and out-of-tolerance states, graph edges, run time, p99, gt1 counts.')
    args = parser.parse_args()
    if args.tolerance is not None and (not np.isfinite(args.tolerance) or args.tolerance < 0):
        parser.error('--tolerance must be finite and nonnegative')
    A, B = Variant(args.work, args.a), Variant(args.work, args.b)
    # 只比较两个变体都有运行目录的算例。
    def case_dirs(variant):
        if not os.path.isdir(variant.root):
            return set()
        return {c for c in os.listdir(variant.root) if os.path.isdir(variant.path(c))}

    a_cases, b_cases = case_dirs(A), case_dirs(B)
    cases = sorted(a_cases & b_cases)
    missing_cases = sorted(a_cases ^ b_cases)
    gate_issues = []
    if missing_cases:
        gate_issues.append('missing cases in one variant: ' + ', '.join(missing_cases))
    worst = 0.0
    compared = 0

    def compare_mean(a, b, label):
        nonlocal worst, compared
        a_valid = a is not None and np.isfinite(a)
        b_valid = b is not None and np.isfinite(b)
        if a_valid != b_valid:
            gate_issues.append(f'{label}: finite mean available in only one variant')
        if a_valid and b_valid:
            compared += 1
            worst = max(worst, abs(b - a) / max(abs(a), 1e-12))

    def common_keys(a, b, label):
        for key in sorted(a.keys() ^ b.keys()):
            variant = args.a if key in a else args.b
            gate_issues.append(f'{label}: {key} only in {variant}')
        return sorted(a.keys() & b.keys())

    report = {}
    # 不参与门禁、但变了就值得提醒的信息：FacetEB 收敛状态/迭代数、节点数；VoxelEB 迭代数。
    notes = []
    for case in cases:
        ra, rb = A.result(case) or {}, B.result(case) or {}
        mode = ra.get('mode')
        succeeded = all(type(run.get('exitCode')) is int and run['exitCode'] == 0 for run in (ra, rb))
        if succeeded or args.tolerance is None:
            a, b = summary(A, case, ra), summary(B, case, rb)
        else:
            a, b = {'run': ra}, {'run': rb}
        report[case] = {args.a: a, args.b: b}
        print(f"\n## {case} [{mode}]: exit {ra.get('exitCode')} -> {rb.get('exitCode')}, time {ra.get('elapsedSec')} s -> {rb.get('elapsedSec')} s")
        if not succeeded:
            gate_issues.append(f'{case}: both runs must exit successfully')
            if args.tolerance is not None:
                continue
        if not mode or mode != rb.get('mode'):
            gate_issues.append(f'{case}: run modes are missing or different')
            continue
        compared_before = compared
        ta, tb = a.get('tif', {}), b.get('tif', {})
        for key in common_keys(ta, tb, f'{case} TIFFs'):
            x, y = ta[key], tb[key]
            if x['shape'] != y['shape'] or x['validMaskSha256'] != y['validMaskSha256']:
                gate_issues.append(f'{case} {key}: raster shape or valid-pixel mask changed')
            compare_mean(x.get('mean'), y.get('mean'), f'{case} {key}')
            print(f"  {key:78s} mean {x.get('mean', float('nan')):.5f} -> {y.get('mean', float('nan')):.5f}  p99 {x.get('p99', float('nan')):.5f} -> {y.get('p99', float('nan')):.5f}  gt1 {x.get('gt1', '')} -> {y.get('gt1', '')}")
        va, vb = a.get('voxeleb', {}), b.get('voxeleb', {})
        for tok in common_keys(va, vb, f'{case} VoxelEB nodes'):
            x, y = va[tok], vb[tok]
            changed = x.get('_iter') != y.get('_iter') or x.get('_outside') != y.get('_outside')
            print(f"  node {tok}: iterations {x.get('_iter')} -> {y.get('_iter')}, states outside {x.get('_outside')} -> {y.get('_outside')}"
                  + ('  [CHANGED, not gated]' if changed else ''))
            if changed:
                notes.append(f"{case} node {tok}: VoxelEB iterations {x.get('_iter')}->{y.get('_iter')}, states outside {x.get('_outside')}->{y.get('_outside')}")
            xa = {key: row for key, row in x.items() if not key.startswith('_')}
            yb = {key: row for key, row in y.items() if not key.startswith('_')}
            for t in common_keys(xa, yb, f'{case} VoxelEB node {tok} types'):
                row, other = xa[t], yb[t]
                for k in ('T', 'Rn'):
                    compare_mean(row[k], other[k], f'{case} VoxelEB node {tok} {t} {k}')
                print(f"    {t:5s} " + ' '.join(f"{k} {row[k]:.3f}->{other.get(k, float('nan')):.3f}" if row[k] is not None and other.get(k) is not None else f"{k} -" for k in ('T', 'H', 'LE', 'G', 'Rn', 'G/Rn')))
        if len(a.get('conv', [])) != len(b.get('conv', [])):
            notes.append(f"{case}: FacetEB convergence lines {len(a.get('conv', []))} -> {len(b.get('conv', []))}")
        for x, y in zip(a.get('conv', []), b.get('conv', [])):
            changed = x['conv'] != y['conv'] or x['iter'] != y['iter']
            print(f"  node {x['node']}: converged {x['conv']}->{y['conv']} iterations {x['iter']}->{y['iter']} maxRes {x['maxRes']:.3f}->{y['maxRes']:.3f} maxEqK {x['maxEqK']:.3f}->{y['maxEqK']:.3f}"
                  + ('  [CHANGED, not gated]' if changed else ''))
            if changed:
                notes.append(f"{case} node {x['node']}: converged {x['conv']}->{y['conv']}, iterations {x['iter']}->{y['iter']}")
        fa, fb = a.get('facetrt', {}), b.get('facetrt', {})
        if fa:
            print(f"  graph edges {fa.get('graphEdges')} -> {fb.get('graphEdges')}")
        fa_bands = {key: row for key, row in fa.items() if key.startswith('band')}
        fb_bands = {key: row for key, row in fb.items() if key.startswith('band')}
        for key in common_keys(fa_bands, fb_bands, f'{case} FacetRT bands'):
            x, y = fa_bands[key], fb_bands[key]
            compare_mean(x.get('mean'), y.get('mean'), f'{case} {key}')
            print(f"  {key}: mean {x.get('mean', float('nan')):.5f} -> {y.get('mean', float('nan')):.5f} p99 {x.get('p99', float('nan')):.5f} -> {y.get('p99', float('nan')):.5f} gt1 {x['gt1']} -> {y['gt1']}")
        if mode == 'eFacetEB':
            if not a.get('conv') or not b.get('conv'):
                gate_issues.append(f'{case}: missing FacetEB convergence diagnostics')
        elif compared == compared_before:
            gate_issues.append(f'{case}: no comparable finite product means')
    if args.json:
        json.dump(report, open(args.json, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(f"\nlargest relative change of a compared mean: {worst:.3e}")
    # 汇总未参与判定的变化，避免只靠 --tolerance 通过就漏看收敛状态/迭代数的变化。
    if notes:
        print(f"convergence / iteration differences (reported only, not part of --tolerance): {len(notes)}")
        for note in notes[:40]:
            print('  ' + note)
        if len(notes) > 40:
            print(f"  ... {len(notes) - 40} more")
    if not compared:
        gate_issues.append('no finite product means were compared')
    for issue in gate_issues:
        print(f'  {issue}')
    if args.tolerance is not None and (gate_issues or worst > args.tolerance):
        print('FAIL: incomplete or incompatible results' if gate_issues else f'FAIL: exceeds tolerance {args.tolerance:g}')
        sys.exit(1)


if __name__ == '__main__':
    main()
