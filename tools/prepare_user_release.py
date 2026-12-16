# ==========================================================================
# 文件：prepare_user_release.py
# 功能：组装 Stream Studio 用户交付目录 D:/releases/streamstudio/<version>（发布辅助脚本，
#       目前尚未实际使用；详见 docs/development-and-release.md）
# 主要步骤（main）：
#   1. 解析参数并检查：输出目录不得已存在；安装包必须存在且文件名含版本号
#   2. 复制安装包、LICENSE、用户手册与理论手册 PDF
#   3. 原样带入上一版交付的 examples，并按 --add-example 追加新案例（NAME=目录=案例JSON）
#   4. 写 案例目录.json（沿用上一版 requiredRunLocation / scope，追加新案例并记录项目文件 sha256）
#   5. 写 交付清单.json（列出此前所有文件的大小与 sha256）与 SHA256SUMS.txt
# 约定：路径记录统一为正斜杠；sha256 以 1 MiB 分块计算；不会覆盖已有交付目录。
# ==========================================================================

"""Assemble a Stream Studio user delivery directory D:/releases/streamstudio/<version> (not yet used; for a future release).

Copies the new installer, the two manual PDFs and LICENSE, carries the examples of the previous delivery
over unchanged, adds new examples, and writes 案例目录.json, 交付清单.json (all files except itself),
SHA256SUMS.txt (all files) and 开始使用.txt. Never overwrites an existing delivery directory.

usage: prepare_user_release.py --version X.Y.Z --previous D:/releases/streamstudio/2.0.1
           --installer release/Stream-Studio-Setup-X.Y.Z-x64-slim.exe --out D:/releases/streamstudio/X.Y.Z
           --start-text FILE [--add-example NAME=DIR=CASE_JSON ...]
CASE_JSON is a JSON file with the 案例目录 entry of the added example (name/project are filled in).
"""
import argparse, datetime, hashlib, json, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


# 作用：分块计算文件的 SHA-256，返回十六进制字符串。
def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


# 作用：按命令行参数生成交付目录（步骤见文件头）。出错时通过 SystemExit 给出原因。
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--version', required=True); p.add_argument('--previous', type=Path, required=True)
    p.add_argument('--installer', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--add-example', action='append', default=[]); p.add_argument('--start-text', type=Path, required=True)
    # 本版的检查范围说明；省略时沿用上一版（只有案例与安装包都未变时才合适）。
    p.add_argument('--scope', default=None)
    a = p.parse_args()
    if a.out.exists():
        raise SystemExit(f'delivery directory already exists: {a.out}')
    if not a.installer.is_file() or a.version not in a.installer.name:
        raise SystemExit(f'installer missing or not for {a.version}: {a.installer}')
    previous = json.loads((a.previous / '案例目录.json').read_text(encoding='utf-8'))
    a.out.mkdir(parents=True)
    shutil.copy2(a.installer, a.out / a.installer.name)
    license_source = next((p for p in (ROOT / 'LICENSE', ROOT / 'LICENSE.txt', a.previous / 'LICENSE.txt') if p.exists()), None)
    if license_source is None:
        raise SystemExit('LICENSE file not found in repository or previous release')
    shutil.copy2(license_source, a.out / 'LICENSE.txt')
    shutil.copy2(ROOT / 'docs' / 'Stream_Studio_User_Manual_CN.pdf', a.out / f'StreamStudio-{a.version}-用户使用手册.pdf')
    shutil.copy2(ROOT / 'docs' / 'Stream_Studio_Theory_Manual_CN.pdf', a.out / f'StreamStudio-{a.version}-模型理论与方法.pdf')
    # 步骤 3：先整体拷贝上一版 examples，再逐个追加新案例；案例名重复则中止。
    # Previous examples unchanged (built-in examples and user data are kept).
    shutil.copytree(a.previous / 'examples', a.out / 'examples')
    cases = previous['cases']
    for item in a.add_example:
        name, folder, entry = item.split('=', 2)
        target = a.out / 'examples' / name
        if target.exists():
            raise SystemExit(f'example name already used: {name}')
        shutil.copytree(folder, target, ignore=shutil.ignore_patterns('__pycache__', 'output', '*.log'))
        # 案例 JSON 中的 input 被改写为 examples/<name>/<input>，并记录该工程文件的 sha256。
        record = json.loads(Path(entry).read_text(encoding='utf-8')); record['name'] = name
        record['project'] = f"examples/{name}/{record.pop('input')}"
        record['projectSha256'] = sha(a.out / record['project'])
        cases.append(record)
    shutil.copy2(a.start_text, a.out / '开始使用.txt')
    now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='milliseconds').replace('+00:00', 'Z')
    catalog = dict(version=a.version, checkedAt=now, requiredRunLocation=previous.get('requiredRunLocation'),
                   scope=a.scope if a.scope is not None else previous.get('scope', ''),
                   carriedOverFrom=str(a.previous).replace('\\', '/'), cases=cases)
    (a.out / '案例目录.json').write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding='utf-8')
    # 步骤 5：交付清单只包含此刻已存在的文件（不含它自己和 SHA256SUMS.txt）；
    # SHA256SUMS.txt 则覆盖除自身外的全部文件（含 交付清单.json）。
    files = sorted(f for f in a.out.rglob('*') if f.is_file())
    listing = [dict(path=f.relative_to(a.out).as_posix(), bytes=f.stat().st_size, sha256=sha(f)) for f in files]
    manifest = dict(kind='streamstudio-user-delivery', version=a.version, preparedAt=now, installerUnchanged=False, newSoftwareRelease=True,
                    caseCount=len(cases), caseCheck=catalog['scope'], files=listing)
    (a.out / '交付清单.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    files = sorted(f for f in a.out.rglob('*') if f.is_file() and f.name != 'SHA256SUMS.txt')
    (a.out / 'SHA256SUMS.txt').write_text(''.join(f'{sha(f)}  {f.relative_to(a.out).as_posix()}\n' for f in files), encoding='utf-8')
    print(f'{a.out}: {len(files) + 1} files, {len(cases)} cases')


if __name__ == '__main__':
    main()
