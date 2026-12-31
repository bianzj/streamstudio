# ==========================================================================
# 文件：tools/tirt-parity/tirt_provenance.py
# 功能：TiRT 对照参考值的溯源（generate_t*.py 共用，2026-12-06）。
#   1. attach(path)：检查 TiRT 目录（--tirt，缺省取环境变量 STREAM_TIRT_ROOT，再缺省 C:/work/tirt）；不存在或缺 base/
#      时给出明确提示并以退出码 2 结束（而不是 ImportError）；然后装一个审计钩子（sys.addaudithook 的 "open" 事件），
#      把 TiRT 目录加到 sys.path 前面。
#   2. header_lines(tirt)：生成结束后调用，返回参考文件头：
#        # tirt-commit <git HEAD 提交号 | unknown>
#        # tirt-worktree clean | dirty (...)        —— 只看已跟踪文件（git status --porcelain --untracked-files=no）
#        # sha256 <相对 TiRT 根目录的路径> <SHA-256>  —— 每个依赖一行，按路径排序
#      依赖 = 本次生成实际读到的 TiRT 目录下的全部文件：sys.modules 里位于 TiRT 目录的模块（运行时导入，含传递依赖），
#      加上审计钩子记下的、生成过程中打开过的 TiRT 文件（运行时读取的数据文件），再对其中每个 .py 取静态导入闭包
#      （文件里任何位置的 import 语句，包括函数体里的延迟导入，如 row_closure 里的 row_radiosity、emissivity）。
#      全部由导入可达性得出，不手选；__pycache__ / .pyc 不计。
# 约定：只读 TiRT（不写入、不改 git 状态；git 只用 rev-parse / status，带 --no-optional-locks）。
#   tools/tirt-parity/check-hashes.mjs 按这里的文件头核对 TiRT 当前文件，不一致即失败并提示重新生成。
# ==========================================================================
import ast
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULT_TIRT = "C:/work/tirt"
_opened = set()
_root = None
_GIT_FALLBACKS = (
    r"C:\Program Files\Microsoft Visual Studio\18\Professional\Common7\IDE\CommonExtensions\Microsoft\TeamFoundation\Team Explorer\Git\cmd\git.exe",
    r"C:\Program Files\Git\cmd\git.exe",
)


# 优先使用 STREAM_TIRT_ROOT，未指定时返回约定的本地目录。
def default_root():
    return os.environ.get("STREAM_TIRT_ROOT") or DEFAULT_TIRT


# 解析真实路径并判断是否位于 TiRT 根目录内，无法确认时返回 None。
def _inside(path):
    try:
        resolved = Path(path).resolve()
    except (OSError, ValueError, TypeError):
        return None
    try:
        relative = resolved.relative_to(_root)
    except ValueError:
        return None
    if "__pycache__" in relative.parts or resolved.suffix == ".pyc" or not resolved.is_file():
        return None
    return relative


_busy = False


# 只处理文件打开事件，用重入标志避免追踪逻辑再次触发自身。
def _hook(event, args):
    # 只记录，不抛异常、不改变被审计的操作；_busy 防止钩子内部的文件系统调用再次进入。
    global _busy
    if event != "open" or _busy or _root is None or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    _busy = True
    try:
        relative = _inside(os.fsdecode(args[0]))
        if relative is not None:
            _opened.add(relative)
    except Exception:
        pass
    finally:
        _busy = False


def attach(path=None):
    """Check the TiRT directory, record every file read from it, and put it first on sys.path."""
    global _root
    tirt = Path(path or default_root())
    if not tirt.is_dir() or not (tirt / "base").is_dir():
        sys.stderr.write(f"TiRT not found: {tirt} (expected a TiRT checkout with base/). Pass --tirt <dir> or set "
                         f"STREAM_TIRT_ROOT; the parity references can only be regenerated from TiRT.\n")
        raise SystemExit(2)
    _root = tirt.resolve()
    sys.dont_write_bytecode = True
    sys.addaudithook(_hook)
    sys.path.insert(0, str(_root))
    return _root


# 优先从 PATH 查找 Git，再检查已知候选路径。
def _git():
    found = shutil.which("git")
    if found:
        return found
    for candidate in (os.environ.get("STREAM_GIT"), *_GIT_FALLBACKS):
        if candidate and Path(candidate).is_file():
            return candidate
    return None


# 只在 Git 命令成功时返回输出，失败时由上层记录未知状态。
def _git_output(git, *args):
    try:
        result = subprocess.run([git, "--no-optional-locks", "-C", str(_root), *args], capture_output=True,
                                encoding="utf-8", errors="replace", timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout if result.returncode == 0 else None


def _module_file(name):
    """Path (relative to the TiRT root) of a dotted module name, if it is a TiRT file."""
    base = _root.joinpath(*name.split("."))
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.is_file():
            return candidate.relative_to(_root)
    return None


def _static_imports(relative):
    """TiRT modules named by every import statement of one file, including imports inside functions (lazy imports)."""
    try:
        tree = ast.parse((_root / relative).read_bytes(), filename=str(relative))
    except (OSError, SyntaxError, ValueError):
        return set()
    package = list(relative.parent.parts)  # base/x.py and base/__init__.py both live in package "base"
    found = set()
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                anchor = package[:len(package) - (node.level - 1)] if node.level > 1 else package
                prefix = ".".join(anchor + ([node.module] if node.module else []))
            else:
                prefix = node.module or ""
            names = [prefix] + [f"{prefix}.{alias.name}" if prefix else alias.name for alias in node.names if alias.name != "*"]
        for name in names:
            parts = name.split(".")
            for k in range(1, len(parts) + 1):  # packages on the way (base/__init__.py) and the module itself
                hit = _module_file(".".join(parts[:k]))
                if hit is not None:
                    found.add(hit)
    return found


def dependencies():
    """Files under the TiRT root this run depends on, without hand-picking:
    imported modules (sys.modules), files opened at run time (audit hook), and the static import closure of every
    TiRT .py among them (import statements anywhere in the file, so lazy imports inside functions count too)."""
    found = set(_opened)
    for module in list(sys.modules.values()):
        relative = _inside(getattr(module, "__file__", None) or "")
        if relative is not None:
            found.add(relative)
    queue = [item for item in found if item.suffix == ".py"]
    while queue:
        for hit in _static_imports(queue.pop()):
            if hit not in found:
                found.add(hit)
                queue.append(hit)
    return sorted(found, key=lambda item: item.as_posix())


# 生成包含版本、工作区状态及逐文件依赖摘要的参考文件头。
def header_lines(tirt=None):
    files = dependencies()
    git = _git()
    commit = (_git_output(git, "rev-parse", "HEAD") or "").strip() if git else ""
    lines = [f"# tirt-commit {commit or 'unknown'}"]
    status = _git_output(git, "status", "--porcelain", "--untracked-files=no") if git else None
    if status is None:
        lines.append("# tirt-worktree unknown (git not available or not a git checkout)")
    else:
        changed = [line[3:].strip().strip('"') for line in status.splitlines() if line.strip()]
        if not changed:
            lines.append("# tirt-worktree clean")
        else:
            hashed = {item.as_posix() for item in files}
            touched = sorted(path for path in changed if path in hashed)
            lines.append(f"# tirt-worktree dirty ({len(changed)} tracked paths changed; hashed dependencies among them: "
                         f"{', '.join(touched) if touched else 'none'})")
        untracked = _git_output(git, "ls-files", "--others", "--exclude-standard", "--", *[item.as_posix() for item in files])
        if untracked and untracked.strip():
            lines.append(f"# tirt-untracked-dependencies {' '.join(untracked.split())}")
    for relative in files:
        digest = hashlib.sha256((_root / relative).read_bytes()).hexdigest()
        lines.append(f"# sha256 {relative.as_posix()} {digest}")
    return lines
