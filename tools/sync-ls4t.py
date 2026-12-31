#!/usr/bin/env python
# -*- coding: utf-8 -*-
# ==========================================================================
# 文件：tools/sync-ls4t.py（2026-12-06）
# 功能：把 LS4T（C:/work/ls4t）的 Python 代码按映射表
#       tools/sync-ls4t-map.json 复制到 python/ 下的各包，并改写导入语句：
#         - `base.` 开头的绝对导入、相对导入 → 新包里的模块（跨包时改为绝对导入）；
#         - 字符串里写死的模块名（importlib.import_module("base.x")、monkeypatch 路径）同样改写；
#         - 映射表 optionalImports 列出的第三方库（目前只有 rasterio、numba）的模块级导入
#           改成 streamcore.optional 的可选导入：库缺失时包照常导入，用到时给出明确的错误或退回；
#           任务必需的库（h5py、scipy、GDAL 等）照常导入，由任务注册表 TaskSpec.modules 声明；
#         - lineEdits 列出的整行替换（只用于去掉 normalization/__init__ 对融合模块的转出）；
#         - intentionalFixes 列出的有意修改（2026-12-06 起：LS4T 已知缺陷的修正）。每次同步重新施加，
#           不会被源文件覆盖；--check 把它们单独列为“有意修改”，不计入差异；源文件改动使原文对不上时报错。
#           业务侧对同步代码的有意修改都登记在这里（2026-12-06 起不回馈 LS4T），见 docs/python-tasks.md 2.1 节。
#         - singleReferenceEdits 列出的单一参考精简（2026-12-06：StreamStudio 每项能力只放一个参考实现，
#           去掉批处理命令行里的版本选择）。写法、施加方式与 intentionalFixes 相同，清单里记为 single-reference。
#       单一参考原则下不再同步的并列变体列在映射表 exclude，原因写在 excludedVariants；因被保留模块导入而仍同步的
#       变体代码及原因写在 retainedVariantCode。两者都抄进清单。
#       2026-12-06 起不再同步 TIRT 的 Python 包（python/stream-tirt 已拿掉，多版本对比留在 C:/work/tirt）。
#       同日起也不再同步 LS4T 的测试（原 python/tests-ls4t 已删除；测试只保留 tests/ 下的编号工程）。
#       除有意修改外算法代码不动，改写尽量保持行号不变。每次运行生成清单 python/sync-manifests/<源>.json，
#       记录每个源文件与目标文件的 SHA-256、全部改写，以及同步时源仓库的提交号、未提交改动数和
#       被同步文件里未跟踪 / 有未提交改动的清单（sourceGit.reproducible 为 false 表示按提交号取不回这份代码）。
# 可重复性告警（2026-12-06，同步与 --check 都输出，不影响退出码）：
#   - 被同步的源文件在源仓库里未跟踪（含被 .gitignore 忽略）或有未提交改动：本次同步不能按提交号复现；
#     --check 另把当前状态与清单记录的提交号、未提交文件逐项核对；
#   - 映射表 recordedSourceHeaders 列出的自有模块（lsct3_staged.py）文件头记录的来源文件 SHA-256
#     与来源当前内容不一致（来源文件不在本机时跳过并说明）。
# 用法：
#   python -X utf8 tools/sync-ls4t.py [--source ls4t|all] [--source-root <目录>] [--check]
#   --check 核对源文件哈希与现有清单，同时逐字节比较重新生成的目标与磁盘副本，不写文件。
# 退出码：0 一致；1 源文件或目标有差异，或同步失败。可重复性告警只打印（行首“告警”），不改变退出码。
# 依赖：只用标准库（Python 3.10+）。
# ==========================================================================
from __future__ import annotations

import argparse
import ast
import datetime as _dt
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PYTHON_DIR = REPO / "python"
MAP_FILE = Path(__file__).with_name("sync-ls4t-map.json")
GIT_CANDIDATES = [
    "git",
    r"C:\Program Files\Microsoft Visual Studio\18\Professional\Common7\IDE\CommonExtensions\Microsoft\TeamFoundation\Team Explorer\Git\cmd\git.exe",
]


# 按原始字节计算 SHA-256，区分同步前后的文件内容。
def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def module_of(rel: str) -> str:
    """'base/rt/hom.py' -> 'base.rt.hom'；'base/rt/__init__.py' -> 'base.rt'。"""
    parts = rel[:-3].split("/") if rel.endswith(".py") else rel.split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def target_module_of(target_rel: str) -> str:
    """'stream-core/streamcore/quality.py' -> 'streamcore.quality'（去掉发行目录一级）。"""
    return module_of(target_rel.split("/", 1)[1])


# 尝试读取源仓库提交和改动数，Git 不可用时保留未知状态。
def git_state(root: Path) -> dict:
    for git in GIT_CANDIDATES:
        try:
            head = subprocess.run([git, "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=30)
            if head.returncode != 0:
                continue
            dirty = subprocess.run([git, "-C", str(root), "status", "--porcelain"], capture_output=True, text=True, timeout=60)
            return {"commit": head.stdout.strip(), "dirtyEntries": len([l for l in dirty.stdout.splitlines() if l.strip()])}
        except (OSError, subprocess.SubprocessError):
            continue
    return {"commit": None, "dirtyEntries": None}


# 依次尝试候选 Git 程序，成功返回标准输出，均失败时返回 None。
def _git(root: Path, *args: str, timeout: int = 120) -> bytes | None:
    for git in GIT_CANDIDATES:
        try:
            result = subprocess.run([git, "-C", str(root), *args], capture_output=True, timeout=timeout)
        except (OSError, subprocess.SubprocessError):
            continue
        if result.returncode == 0:
            return result.stdout
    return None


def synced_files_git_state(root: Path, sources: list[str]) -> dict:
    """被同步的源文件在源仓库里的版本控制状态（2026-12-06，可重复性检查）。

    返回 {"available": bool, "untracked": [...], "modified": {路径: XY 状态码}}。untracked 包括没有纳入版本库的文件
    （未跟踪或被 .gitignore 忽略），modified 是已跟踪但工作树或暂存区与 HEAD 不同的文件。两者都使本次同步不能按提交号复现。
    """
    tracked_raw = _git(root, "ls-files", "-z")
    status_raw = _git(root, "status", "--porcelain=v1", "-z", "--untracked-files=no")
    if tracked_raw is None or status_raw is None:
        return {"available": False, "untracked": [], "modified": {}}
    tracked = {p for p in tracked_raw.decode("utf-8", "replace").split("\0") if p}
    changed: dict[str, str] = {}
    items = status_raw.decode("utf-8", "replace").split("\0")
    index = 0
    while index < len(items):
        item = items[index]
        index += 1
        if len(item) < 4:
            continue
        code, path = item[:2], item[3:]
        changed[path] = code
        if code[0] in "RC":  # 改名 / 复制：下一项是原路径
            index += 1
    wanted = sorted(set(sources))
    return {"available": True,
            "untracked": [p for p in wanted if p not in tracked],
            "modified": {p: changed[p].strip() or changed[p] for p in wanted if p in tracked and p in changed}}


def recorded_source_warnings(header_files: dict) -> tuple[list[str], list[str]]:
    """映射表 recordedSourceHeaders：自有模块文件头里“路径 … SHA-256 <64 位>”形式记录的来源，逐个与来源当前内容核对。

    返回 (告警, 说明)。来源文件不在本机（例如另一台机器上没有 D:/cases）时跳过，只写说明。"""
    warnings, notes = [], []
    path_pattern = re.compile(r"([A-Za-z]:/[^\s（(，,]+)")
    hash_pattern = re.compile(r"SHA-256\s+([0-9a-f]{64})")
    for target, label in header_files.items():
        module = PYTHON_DIR / target
        if not module.is_file():
            warnings.append(f"{target}：文件不存在，无法核对来源哈希（{label}）")
            continue
        text = module.read_text(encoding="utf-8-sig")
        docstring = ast.get_docstring(ast.parse(text)) or ""
        tokens = sorted([(m.start(), "path", m.group(1)) for m in path_pattern.finditer(docstring)] +
                        [(m.start(), "hash", m.group(1)) for m in hash_pattern.finditer(docstring)])
        pairs, current = [], None
        for _, kind, value in tokens:
            if kind == "path":
                current = value
            elif current:
                pairs.append((current, value))
                current = None
        if not pairs:
            warnings.append(f"{target}：文件头里没有找到“路径 + SHA-256”形式的来源记录（{label}）")
            continue
        checked = skipped = 0
        for source, recorded in pairs:
            path = Path(source)
            if not path.is_file():
                skipped += 1
                notes.append(f"{target}：来源 {source} 不在本机，跳过哈希核对")
                continue
            checked += 1
            current_hash = sha256(path.read_bytes())
            if current_hash != recorded:
                warnings.append(f"{target}：文件头记录的来源 {source} 的 SHA-256 {recorded[:12]}… 与该文件当前内容 {current_hash[:12]}… 不一致——"
                                f"来源已改动，业务侧的参考实现可能与研究侧不再相同，请核对后更新（{label}）")
        notes.append(f"{target}：文件头记录的来源 {len(pairs)} 个，核对 {checked} 个，跳过 {skipped} 个（{label}）")
    return warnings, notes


def provenance_report(name: str, spec: dict, root: Path, sources: list[str], previous: dict | None) -> tuple[list[str], list[str], dict]:
    """可重复性检查：返回 (告警, 说明, 写进清单 sourceGit 的附加字段)。告警不影响退出码。"""
    warnings, notes = [], []
    state = synced_files_git_state(root, sources)
    extra: dict = {}
    if not state["available"]:
        notes.append(f"源目录 {root} 不是 git 工作树或找不到 git，无法检查被同步文件的版本控制状态")
    else:
        untracked, modified = state["untracked"], state["modified"]
        extra = {"syncedFilesUntracked": untracked, "syncedFilesModified": modified,
                 "reproducible": not untracked and not modified}
        if untracked or modified:
            warnings.append(f"被同步的源文件里有 {len(untracked)} 个没有纳入版本库（未跟踪或被忽略）、{len(modified)} 个有未提交改动："
                            f"这次同步的内容不能按提交号复现（只是提示，同步结果本身不受影响；要可复现，须在 LS4T 提交这些文件后再同步）")
            for path in untracked:
                warnings.append(f"  未纳入版本库：{path}")
            for path, code in modified.items():
                warnings.append(f"  未提交改动（{code}）：{path}")
        else:
            notes.append(f"被同步的 {len(set(sources))} 个源文件都已提交，内容可按提交号复现")
        if previous is not None:
            recorded = previous.get("sourceGit", {})
            head = git_state(root).get("commit")
            if recorded.get("commit") and head and recorded["commit"] != head:
                notes.append(f"源仓库 HEAD 已从清单记录的 {recorded['commit'][:12]} 变为 {head[:12]}（源文件哈希一致时同步结果不变）")
            if "reproducible" not in recorded:
                notes.append("清单没有记录同步时各被同步文件的版本控制状态（旧清单）；下次同步时会记录")
            else:
                if recorded.get("reproducible") is False:
                    warnings.append(f"清单记录：上次同步时有 {len(recorded.get('syncedFilesUntracked', []))} 个被同步文件未纳入版本库、"
                                    f"{len(recorded.get('syncedFilesModified', {}))} 个有未提交改动（sourceGit.reproducible = false）")
                before = set(recorded.get("syncedFilesUntracked", [])) | set(recorded.get("syncedFilesModified", {}))
                now = set(untracked) | set(modified)
                if before != now:
                    notes.append(f"与清单记录相比：新出现未提交 / 未跟踪 {len(now - before)} 个，已提交 {len(before - now)} 个")
    header_warnings, header_notes = recorded_source_warnings(spec.get("recordedSourceHeaders", {}))
    return warnings + header_warnings, notes + header_notes, extra


# 分别打印可复现性告警和补充说明，不改变同步判定。
def print_provenance(name: str, warnings: list[str], notes: list[str]) -> None:
    if warnings:
        print(f"[{name}] 告警（可重复性，不影响退出码）：")
        for text in warnings:
            print(f"    {text.strip()}" if text.startswith("  ") else f"  告警：{text}")
    for text in notes:
        print(f"[{name}] 说明：{text}")


# 指示映射、源码改写或清单校验无法继续的同步异常。
class SyncError(RuntimeError):
    pass


# 集中管理一组源文件到目标 Python 包的映射、导入改写和差异记录。
class Syncer:
    # 绑定当前来源、映射规则和根路径，初始化本轮映射与告警集合。
    def __init__(self, name: str, spec: dict, root: Path):
        self.name, self.spec, self.root = name, spec, root
        self.pkg = spec["package"]
        self.edits_log: dict[str, list] = {}
        self.warnings: list[str] = []

    # ---------- 映射 ----------
    # 目录规则按前缀匹配，文件规则按完整的源相对路径匹配。
    def excluded(self, rel: str) -> bool:
        for item in self.spec.get("exclude", []):
            if item.endswith("/") and rel.startswith(item):
                return True
            if rel == item:
                return True
        return "__pycache__" in rel.split("/")

    def collect(self) -> dict[str, str]:
        """源 .py 相对路径 → 目标相对路径（相对 python/）。先匹配的规则优先。"""
        mapping: dict[str, str] = {}
        rules = self.spec["files"]
        sources = set()
        for src, _ in rules:
            base = self.root / src
            if src.endswith("/"):
                for path in sorted(base.rglob("*.py")):
                    rel = path.relative_to(self.root).as_posix()
                    if not self.excluded(rel):
                        sources.add(rel)
            elif (self.root / src).is_file():
                sources.add(src)
            else:
                raise SyncError(f"映射表里的源文件不存在：{self.root / src}")
        # 本包下所有 .py 都必须被映射或显式排除，避免漏同步
        for path in sorted((self.root / self.pkg).rglob("*.py")):
            rel = path.relative_to(self.root).as_posix()
            if not self.excluded(rel):
                sources.add(rel)
        for rel in sorted(sources):
            for src, dst in rules:
                if src.endswith("/") and rel.startswith(src):
                    mapping[rel] = dst + rel[len(src):]
                    break
                if rel == src:
                    mapping[rel] = dst
                    break
            else:
                raise SyncError(f"{rel} 没有被映射表覆盖，也没有列入 exclude")
        return mapping

    # 建立源模块到目标模块的索引，并识别包级再导出符号。
    def build_module_maps(self, mapping: dict[str, str]):
        self.src_modules: dict[str, str] = {}  # 源模块名 → 目标模块名
        self.src_is_pkg: set[str] = set()
        for src, dst in mapping.items():
            mod = module_of(src)
            self.src_modules[mod] = target_module_of(dst)
            if src.endswith("__init__.py"):
                self.src_is_pkg.add(mod)
        # 源包里存在、但被排除的包（例如 LS4T 的 base/__init__.py）也视作包
        for path in (self.root / self.pkg).rglob("__init__.py"):
            self.src_is_pkg.add(module_of(path.relative_to(self.root).as_posix()))
        # 包 __init__ 的转出表：包名 → {名字: 定义它的源模块}
        self.reexports: dict[str, dict[str, str]] = {}
        for pkg in self.src_is_pkg:
            init = self.root / (pkg.replace(".", "/") + "/__init__.py")
            if not init.is_file():
                continue
            table: dict[str, str] = {}
            tree = ast.parse(init.read_text(encoding="utf-8-sig"))
            for node in tree.body:
                if isinstance(node, ast.ImportFrom):
                    src_mod = self.resolve_from(pkg, True, node.level, node.module)
                    for alias in node.names:
                        sub = f"{src_mod}.{alias.name}"
                        table[alias.asname or alias.name] = sub if sub in self.src_modules else src_mod
            self.reexports[pkg] = table

    # ---------- 导入解析 ----------
    # 根据当前模块、包入口标记和相对层级解析导入的绝对模块名。
    def resolve_from(self, current: str, current_is_pkg: bool, level: int, module: str | None) -> str:
        if level == 0:
            return module or ""
        package = current if current_is_pkg else current.rsplit(".", 1)[0]
        parts = package.split(".")
        if level - 1 > 0:
            parts = parts[: len(parts) - (level - 1)]
        return ".".join(parts + ([module] if module else []))

    # 用完整包名或点分前缀判断模块归属，避免误认同名前缀包。
    def is_internal(self, mod: str) -> bool:
        return mod == self.pkg or mod.startswith(self.pkg + ".")

    # 将源模块解析为已映射的目标名称，无法映射时拒绝生成失效导入。
    def target_for(self, src_mod: str) -> str:
        if src_mod in self.src_modules:
            return self.src_modules[src_mod]
        raise SyncError(f"导入了未映射的模块 {src_mod}")

    # ---------- 单文件改写 ----------
    def rewrite(self, rel: str, text: str, own_target_mod: str | None, own_is_pkg: bool) -> tuple[str, list]:
        """返回改写后的文本与改写记录。own_target_mod 为 None 表示测试文件（不是包内模块）。"""
        src_mod = module_of(rel)
        tree = ast.parse(text)
        lines = text.splitlines(keepends=True)
        line_bytes = [line.encode("utf-8") for line in lines]
        replacements: list[tuple[int, int, int, int, str, str]] = []  # (l0,c0,l1,c1,new,kind)
        optional = self.spec.get("optionalImports", {})
        top_level_nodes = set(id(n) for n in tree.body)
        fstring_parts = set(id(v) for n in ast.walk(tree) if isinstance(n, ast.JoinedStr) for v in n.values)

        # 按 AST 的 UTF-8 字节列号提取原始代码片段，兼容多行和非 ASCII 字符。
        def segment(node) -> str:
            l0, c0, l1, c1 = node.lineno - 1, node.col_offset, node.end_lineno - 1, node.end_col_offset
            if l0 == l1:
                return line_bytes[l0][c0:c1].decode("utf-8")
            parts = [line_bytes[l0][c0:]] + line_bytes[l0 + 1:l1] + [line_bytes[l1][:c1]]
            return b"".join(parts).decode("utf-8")

        # 保留替换区间、新文本及改写类型，统一应用以免前面的编辑改变后续位置。
        def add(node, new: str, kind: str):
            replacements.append((node.lineno - 1, node.col_offset, node.end_lineno - 1, node.end_col_offset, new, kind))

        for node in ast.walk(tree):
            # 字符串里写死的模块路径
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if id(node) in fstring_parts:
                    continue
                value = node.value
                if re.fullmatch(rf"{re.escape(self.pkg)}(\.\w+)+", value):
                    parts = value.split(".")
                    for cut in range(len(parts), 1, -1):
                        prefix = ".".join(parts[:cut])
                        if prefix in self.src_modules:
                            new_value = ".".join([self.src_modules[prefix]] + parts[cut:])
                            add(node, repr(new_value) if segment(node)[0] == "'" else json.dumps(new_value), "string")
                            break
                continue
            if isinstance(node, ast.Import):
                internal = [a for a in node.names if self.is_internal(a.name)]
                opt = [a for a in node.names if a.name.split(".")[0] in optional]
                if internal:
                    stmts = []
                    for alias in node.names:
                        if self.is_internal(alias.name):
                            if not alias.asname:
                                raise SyncError(f"{rel}:{node.lineno} `import {alias.name}` 没有别名，无法安全改写")
                            stmts.append(f"import {self.target_for(alias.name)} as {alias.asname}")
                        else:
                            stmts.append(f"import {alias.name}" + (f" as {alias.asname}" if alias.asname else ""))
                    add(node, "; ".join(stmts), "import")
                elif opt and id(node) in top_level_nodes:
                    stmts = ["from streamcore.optional import optional_module"]
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        feature = optional.get(top, {}).get("feature", "")
                        if alias.asname:
                            stmts.append(f"{alias.asname} = optional_module({alias.name!r}, {feature!r})")
                        else:
                            stmts.append(f"{top} = optional_module({alias.name!r}, {feature!r}, bind_top=True)")
                    add(node, "; ".join(stmts), "optional")
                continue
            if not isinstance(node, ast.ImportFrom):
                continue
            if node.level == 0 and (node.module or "").split(".")[0] in optional:
                if id(node) not in top_level_nodes:
                    continue
                top = node.module.split(".")[0]
                info = optional.get(top, {})
                stmts = ["from streamcore.optional import optional_attr"]
                for alias in node.names:
                    fallback = info.get("fallbacks", {}).get(alias.name)
                    call = f"optional_attr({node.module!r}, {alias.name!r}, {info.get('feature', '')!r}"
                    call += f", fallback={fallback!r})" if fallback else ")"
                    stmts.append(f"{alias.asname or alias.name} = {call}")
                add(node, "; ".join(stmts), "optional")
                continue
            if node.level == 0 and not self.is_internal(node.module or ""):
                continue
            if node.level > 0 and own_target_mod is None:
                continue  # 测试文件里的相对导入不涉及源包
            resolved = self.resolve_from(src_mod, own_is_pkg, node.level, node.module)
            if not self.is_internal(resolved):
                continue
            # 逐个名字确定目标模块
            groups: dict[str, list[str]] = {}
            submodule_aliases: list[tuple[str, str]] = []
            for alias in node.names:
                if alias.name == "*":
                    groups.setdefault(self.target_for(resolved), []).append("*")
                    continue
                sub = f"{resolved}.{alias.name}"
                bound = alias.asname or alias.name
                if sub in self.src_modules:
                    submodule_aliases.append((self.src_modules[sub], bound))
                    continue
                target_pkg = self.src_modules.get(resolved)
                defined_in = self.reexports.get(resolved, {}).get(alias.name) if resolved in self.src_is_pkg else None
                if target_pkg is None:
                    if not defined_in:
                        raise SyncError(f"{rel}:{node.lineno} 从未映射的包 {resolved} 导入 {alias.name}，且该包没有转出它")
                    target = self.target_for(defined_in)
                elif defined_in and self.target_for(defined_in).split(".")[0] != target_pkg.split(".")[0]:
                    target = self.target_for(defined_in)  # 包转出的名字已移到别的包（如融合模块）
                else:
                    target = target_pkg
                text_alias = alias.name + (f" as {alias.asname}" if alias.asname else "")
                groups.setdefault(target, []).append(text_alias)
            # 只导入子模块的相对导入：新位置上同样的相对写法仍指向同一批模块时保持原样
            if node.level > 0 and own_target_mod is not None and submodule_aliases and not groups:
                own_pkg = own_target_mod if own_is_pkg else own_target_mod.rsplit(".", 1)[0]
                candidate = self.resolve_from(own_pkg, True, node.level, node.module)
                if all(target.rsplit(".", 1)[0] == candidate for target, _ in submodule_aliases):
                    continue
            # 只有一个目标模块且没有子模块别名：只换模块名（保留原有括号、换行和注释）
            if len(groups) == 1 and not submodule_aliases:
                target = next(iter(groups))
                if node.level > 0 and own_target_mod is not None:
                    own_pkg = own_target_mod if own_is_pkg else own_target_mod.rsplit(".", 1)[0]
                    candidate = self.resolve_from(own_pkg, True, node.level, node.module)
                    if candidate == target:
                        continue  # 相对导入在新位置仍指向同一模块，保持原样
                l0 = node.lineno - 1
                raw = line_bytes[l0].decode("utf-8")
                col = len(line_bytes[l0][: node.col_offset].decode("utf-8"))
                match = re.compile(r"from\s+(\.*[\w\.]*)\s+import").match(raw, col)
                if not match:
                    raise SyncError(f"{rel}:{node.lineno} 无法定位 from ... import")
                new_line = raw[: match.start(1)] + target + raw[match.end(1):]
                replacements.append((l0, 0, l0, len(line_bytes[l0]), new_line, "import-head"))
                continue
            stmts = [f"from {t} import " + ", ".join(names) for t, names in groups.items()]
            by_parent: dict[str, list[str]] = {}
            for target, bound in submodule_aliases:
                parent, child = target.rsplit(".", 1)
                by_parent.setdefault(parent, []).append(child + (f" as {bound}" if bound != child else ""))
            stmts += [f"from {parent} import " + ", ".join(names) for parent, names in by_parent.items()]
            add(node, "; ".join(stmts), "import-split")

        if not replacements:
            return text, []
        # 由后往前替换，避免偏移变化
        replacements.sort(key=lambda r: (r[0], r[1]), reverse=True)
        log = []
        seen_lines = set()
        for l0, c0, l1, c1, new, kind in replacements:
            if kind == "import-head":
                if l0 in seen_lines:
                    raise SyncError(f"{rel}:{l0 + 1} 同一行有多处改写")
                before = lines[l0]
                lines[l0] = new
                line_bytes[l0] = new.encode("utf-8")
                log.append({"line": l0 + 1, "kind": kind, "before": before.rstrip("\r\n"), "after": new.rstrip("\r\n")})
                seen_lines.add(l0)
                continue
            head = line_bytes[l0][:c0].decode("utf-8")
            tail = line_bytes[l1][c1:].decode("utf-8")
            if l0 == l1:
                before = line_bytes[l0][c0:c1].decode("utf-8")
            else:
                before = b"".join([line_bytes[l0][c0:]] + line_bytes[l0 + 1:l1] + [line_bytes[l1][:c1]]).decode("utf-8")
            body = tail.rstrip("\r\n")
            ending = tail[len(body):] or "\n"
            if l1 > l0 and (body.strip() == "" or body.strip().startswith("#")):
                # 多行语句改成一行后补空行，保持后面的行号不变
                new_text = head + new + body + ending + ending * (l1 - l0)
            else:
                new_text = head + new + tail
            new_lines = new_text.splitlines(keepends=True)
            lines[l0:l1 + 1] = new_lines
            line_bytes[l0:l1 + 1] = [l.encode("utf-8") for l in new_lines]
            log.append({"line": l0 + 1, "kind": kind, "before": before, "after": new})
        log.reverse()
        return "".join(lines), log

    def apply_intentional_fixes(self, rel: str, text: str) -> tuple[str, list]:
        """映射表 intentionalFixes：StreamStudio 对同步来的算法代码的有意修改（2026-12-06 起，LS4T 已知缺陷修正）。

        每项 {id, file, reason, find, replace[, count]}：在源文件原文里找 find（须恰好 count 处，缺省 1），换成 replace。
        这样重新同步时修正会被重新施加，不会被源文件覆盖；源文件改动导致 find 找不到时报错，提示人工合并。
        """
        log = []
        edits = [("intentional-fix", "有意修改", "intentionalFixes", fix) for fix in self.spec.get("intentionalFixes", [])]
        edits += [("single-reference", "单一参考精简", "singleReferenceEdits", fix) for fix in self.spec.get("singleReferenceEdits", [])]
        for kind, label, key, fix in edits:
            if fix["file"] != rel:
                continue
            find, replace = fix["find"], fix["replace"]
            if "\r\n" in text and "\r" not in find:  # 映射表里统一写 \n；源文件是 CRLF 时按 CRLF 匹配与替换
                find, replace = find.replace("\n", "\r\n"), replace.replace("\n", "\r\n")
            expected = int(fix.get("count", 1))
            found = text.count(find)
            if found != expected:
                raise SyncError(f"{rel}: {label} {fix['id']} 的原文匹配到 {found} 处（应为 {expected}）；"
                                f"源文件可能已改动或已自行修正，请核对后更新映射表 {key}")
            line = text[: text.index(find)].count("\n") + 1
            text = text.replace(find, replace)
            log.append({"line": line, "kind": kind, "id": fix["id"], "reason": fix.get("reason", ""),
                        "before": fix["find"], "after": fix["replace"]})
        return text, log

    # 按来源文件筛选逐行修改规则，匹配原文后替换并记录改动。
    def apply_line_edits(self, rel: str, text: str) -> tuple[str, list]:
        log = []
        edits = [e for e in self.spec.get("lineEdits", []) if e["file"] == rel]
        if not edits:
            return text, log
        lines = text.splitlines(keepends=True)
        for edit in edits:
            hits = [i for i, line in enumerate(lines) if line.strip() == edit["line"]]
            if len(hits) != 1:
                raise SyncError(f"{rel}: lineEdits 的行 {edit['line']!r} 匹配到 {len(hits)} 处（源文件可能已改动，请更新映射表）")
            i = hits[0]
            indent = lines[i][: len(lines[i]) - len(lines[i].lstrip())]
            ending = "\r\n" if lines[i].endswith("\r\n") else "\n"
            log.append({"line": i + 1, "kind": "line-edit", "before": lines[i].rstrip("\r\n"), "after": indent + edit["replace"]})
            lines[i] = indent + edit["replace"] + ending
        return "".join(lines), log


# 同时保留原始字节、解码文本和 BOM 标识，兼顾哈希核对与源码改写。
def read_source(path: Path) -> tuple[bytes, str, bool]:
    raw = path.read_bytes()
    bom = raw.startswith(b"\xef\xbb\xbf")
    text = raw[3:].decode("utf-8") if bom else raw.decode("utf-8")
    return raw, text, bom


# 先在内存生成目标和改写清单；检查模式只比较，写入模式同步文件并更新清单。
def sync_source(name: str, spec: dict, root: Path, check: bool) -> int:
    syncer = Syncer(name, spec, root)
    for rel in list(spec.get("excludedVariants", {})) + list(spec.get("retainedVariantCode", {})):
        if not (root / rel).is_file():
            raise SyncError(f"映射表 excludedVariants / retainedVariantCode 里的 {rel} 在源仓库中不存在，请更新映射表")
    for rel in spec.get("excludedVariants", {}):
        if rel not in spec.get("exclude", []):
            raise SyncError(f"映射表 excludedVariants 里的 {rel} 没有列入 exclude")
    mapping = syncer.collect()
    for rel in spec.get("retainedVariantCode", {}):
        if rel not in mapping:
            raise SyncError(f"映射表 retainedVariantCode 里的 {rel} 已不在同步范围内，请把这一条删掉")
    syncer.build_module_maps(mapping)
    manifest_path = PYTHON_DIR / spec["manifest"]
    previous = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else None

    entries, extras = [], []
    outputs: dict[Path, bytes] = {}

    for src, dst in mapping.items():
        raw, text, bom = read_source(root / src)
        target_mod = target_module_of(dst)
        new_text, log2 = syncer.apply_line_edits(src, text)  # 先整行替换（按源文件原文匹配），再改写导入
        new_text, log3 = syncer.apply_intentional_fixes(src, new_text)  # 有意修改（LS4T 缺陷修正），同样按源文件原文匹配
        log2 = log2 + log3
        new_text, log = syncer.rewrite(src, new_text, target_mod, src.endswith("__init__.py"))
        data = (b"\xef\xbb\xbf" if bom else b"") + new_text.encode("utf-8")
        try:
            ast.parse(new_text)
        except SyntaxError as exc:
            raise SyncError(f"改写后的 {dst} 无法解析：{exc}")
        outputs[PYTHON_DIR / dst] = data
        entries.append({"source": src, "target": dst, "module": target_mod, "sourceSha256": sha256(raw),
                        "targetSha256": sha256(data), "rewrites": log + log2})

    for src, dst in spec.get("extraFiles", []):
        source = root / src
        items = [p for p in sorted(source.rglob("*")) if p.is_file() and "__pycache__" not in p.parts] if src.endswith("/") else [source]
        for path in items:
            rel = path.relative_to(root).as_posix()
            target = dst + rel[len(src):] if src.endswith("/") else dst
            raw = path.read_bytes()
            outputs[PYTHON_DIR / target] = raw
            extras.append({"source": rel, "target": target, "sourceSha256": sha256(raw)})

    synced_sources = [e["source"] for e in entries + extras]
    provenance_warnings, provenance_notes, provenance_git = provenance_report(name, spec, root, synced_sources, previous)

    if check:
        if not previous:
            print(f"[{name}] 没有清单 {manifest_path}，需要先同步")
            return 1
        # 旧清单可能还有 "tests"（2026-12-06 前同步 LS4T 测试），按普通条目参与比较：重新同步后记为“移除”
        old = {e["source"]: e["sourceSha256"] for e in previous["files"] + previous.get("tests", []) + previous["extraFiles"]}
        new = {e["source"]: e["sourceSha256"] for e in entries + extras}
        changed = sorted(k for k in new if k in old and old[k] != new[k])
        added = sorted(set(new) - set(old))
        removed = sorted(set(old) - set(new))
        drift = 0
        for target_path, data in outputs.items():
            if not target_path.is_file() or target_path.read_bytes() != data:
                drift += 1
        print(f"[{name}] 源文件变化 {len(changed)}，新增 {len(added)}，移除 {len(removed)}；目标与重新生成结果不同 {drift}")
        for label, items in (("变化", changed), ("新增", added), ("移除", removed)):
            for item in items:
                print(f"  {label}: {item}")
        fixes = spec.get("intentionalFixes", [])
        if fixes:
            # 有意修改已包含在重新生成结果里，不计入上面的差异；这里逐条列出，提醒目标文件与源文件不同是有意的
            print(f"[{name}] 有意修改（目标与源文件不同，不计入差异，见映射表 intentionalFixes）{len(fixes)} 处：")
            for fix in fixes:
                print(f"  有意修改 {fix['id']}: {fix['file']} — {fix.get('reason', '')}")
        edits = spec.get("singleReferenceEdits", [])
        if edits:
            print(f"[{name}] 单一参考精简（目标与源文件不同，不计入差异，见映射表 singleReferenceEdits）{len(edits)} 处：")
            for edit in edits:
                print(f"  单一参考精简 {edit['id']}: {edit['file']} — {edit.get('reason', '')}")
        excluded = spec.get("excludedVariants", {})
        if excluded:
            print(f"[{name}] 按单一参考原则不同步的并列变体 {len(excluded)} 个：{', '.join(excluded)}")
        print_provenance(name, provenance_warnings, provenance_notes)  # 只提示，不计入退出码
        return 1 if (changed or added or removed or drift) else 0

    # 删除上次同步过、这次不再映射的文件（只删清单里记录过的）
    if previous:
        old_targets = {e["target"] for e in previous["files"] + previous.get("tests", []) + previous["extraFiles"]}
        new_targets = {p.relative_to(PYTHON_DIR).as_posix() for p in outputs}
        for stale in sorted(old_targets - new_targets):
            path = PYTHON_DIR / stale
            if path.is_file():
                path.unlink()
                print(f"[{name}] 删除不再映射的文件 {stale}")

    written = 0
    for target_path, data in outputs.items():
        target_path.parent.mkdir(parents=True, exist_ok=True)
        if not target_path.is_file() or target_path.read_bytes() != data:
            target_path.write_bytes(data)
            written += 1

    manifest = {
        "schema": "streamstudio.python-sync-manifest/v1",
        "source": name,
        "sourceRoot": str(root),
        "sourceGit": {**git_state(root), **provenance_git},
        "generatedAt": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "generator": "tools/sync-ls4t.py",
        "map": "tools/sync-ls4t-map.json",
        "summary": {
            "files": len(entries), "extraFiles": len(extras),
            "rewrites": sum(len(e["rewrites"]) for e in entries),
            "rewritesByKind": {},
        },
        # 有意修改：目标文件与 LS4T 源文件不同是有意的（缺陷修正），每次同步都会重新施加，不会被源文件覆盖
        "intentionalFixes": [{key: fix.get(key) for key in ("id", "file", "date", "reason")} for fix in spec.get("intentionalFixes", [])],
        # 单一参考原则（2026-12-06）：对同步文件的精简、不再同步的并列变体、因被保留模块导入而仍同步的变体代码
        "singleReferenceEdits": [{key: fix.get(key) for key in ("id", "file", "date", "reason")} for fix in spec.get("singleReferenceEdits", [])],
        "excludedVariants": spec.get("excludedVariants", {}),
        "retainedVariantCode": spec.get("retainedVariantCode", {}),
        "files": entries,
        "extraFiles": extras,
    }
    kinds: dict[str, int] = {}
    for entry in entries:
        for item in entry["rewrites"]:
            kinds[item["kind"]] = kinds.get(item["kind"], 0) + 1
    manifest["summary"]["rewritesByKind"] = kinds
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[{name}] 源 {root}：模块 {len(entries)} 个、其他文件 {len(extras)} 个；"
          f"写入 {written} 个；改写 {manifest['summary']['rewrites']} 处，按类 {kinds}")
    print(f"[{name}] 清单：{manifest_path.relative_to(REPO).as_posix()}")
    print_provenance(name, provenance_warnings, provenance_notes)
    return 0


# 按命令行选择来源、根路径及检查模式，汇总各同步任务的退出状态。
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="同步 LS4T 的 Python 代码到 python/ 下的各包")
    parser.add_argument("--source", choices=["ls4t", "all"], default="all")
    parser.add_argument("--source-root", help="覆盖映射表里的源仓库目录（只在 --source 为单个来源时有效）")
    parser.add_argument("--check", action="store_true", help="只检查与清单的差异，不写文件")
    args = parser.parse_args(argv)
    config = json.loads(MAP_FILE.read_text(encoding="utf-8"))
    names = list(config["sources"]) if args.source == "all" else [args.source]
    if args.source_root and len(names) != 1:
        parser.error("--source-root 需要配合 --source ls4t")
    status = 0
    for name in names:
        spec = config["sources"][name]
        root = Path(args.source_root or spec["defaultRoot"]).resolve()
        if not root.is_dir():
            print(f"[{name}] 源目录不存在：{root}", file=sys.stderr)
            status = 1
            continue
        try:
            status |= sync_source(name, spec, root, args.check)
        except SyncError as exc:
            print(f"[{name}] 同步失败：{exc}", file=sys.stderr)
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
