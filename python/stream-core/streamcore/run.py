# -*- coding: utf-8 -*-
"""StreamStudio Python 任务入口。

用法：
    python -m streamcore.run <request.json>             运行一个任务
    python -m streamcore.run --validate <request.json>  只校验请求（输出 JSON）
    python -m streamcore.run --list-tasks               输出任务表 JSON
    python -m streamcore.run --status [--scratch <目录>] 输出运行时自检 JSON（各库版本、GDAL 读写自检、各任务缺哪些库）

退出码：0 完成（包括降级完成）；2 请求无效；3 运行失败（仍写 summary.json，status=failed）。
进度行：STREAM<TAB>progress<TAB>百分比<TAB>阶段（与 stream-engine 相同，服务端任务队列直接解析）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

EXIT_OK, EXIT_INVALID, EXIT_FAILED = 0, 2, 3


# 以可读 JSON 输出命令结果并立即刷新标准输出。
def _print_json(payload) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    sys.stdout.flush()


# 兼容带 BOM 的请求文件，将缺失文件或非法 JSON 转成错误记录。
def _load(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        raise SystemExit(f"请求文件不存在：{path}") from None
    except json.JSONDecodeError as exc:
        return {"__error__": f"请求不是合法 JSON：{exc}"}


# 汇报运行库版本、栅格自检和影响可选依赖的环境变量。
def status(scratch: str | None = None) -> dict:
    from . import optional
    from .context import library_versions
    from .geotiff import self_test
    from .tasks import TASKS, missing_modules, missing_optional, module_states

    versions = library_versions()
    states = module_states()
    packages = {}
    for name in ("streamcore", "streaminv", "streamnormal", "streamfusion", "streamapps", "streamsensors", "streamjax", "streamgrowth"):
        try:
            module = __import__(name)
            packages[name] = {"available": True, "path": str(Path(module.__file__).parent)}
        except Exception as exc:  # noqa: BLE001
            packages[name] = {"available": False, "error": f"{type(exc).__name__}: {exc}"}
    directory = scratch or tempfile.mkdtemp(prefix="streamcore-status-")
    gdal_check = self_test(directory)
    if not scratch:
        try:
            os.rmdir(directory)
        except OSError:
            pass
    jax = {"available": False}
    try:
        import jax as _jax  # noqa: F401
        jax = {"available": True, "version": _jax.__version__, "devices": [str(d) for d in _jax.devices()]}
    except Exception as exc:  # noqa: BLE001
        jax["error"] = f"{type(exc).__name__}: {exc}"
    tasks = {}
    for name, spec in TASKS.items():
        missing, accelerators = missing_modules(spec, states)
        missing += [pkg for pkg in spec.packages if not packages.get(pkg, {}).get("available")]
        # ready 只看必需库；加速库缺失时任务照常运行（较慢），单列在 missingAccelerators 里
        tasks[name] = {"ready": not missing, "missing": missing, "missingAccelerators": accelerators,
                       "missingOptional": missing_optional(spec, states), "engineFallback": spec.engine_fallback or None}
    return {"kind": "stream-python-status", "schemaVersion": 1, "executable": sys.executable, "versions": versions,
            "modules": states, "packages": packages, "gdalSelfTest": gdal_check, "jax": jax, "tasks": tasks,
            "environment": {key: os.environ.get(key) for key in ("GDAL_DATA", "PROJ_LIB", "PROJ_DATA", "PYTHONPATH", "NUMBA_CACHE_DIR",
                                                                 optional.DISABLED_ENV)}}


# 执行请求并写出摘要，以退出码向调用进程传递结果。
def run_request(path: Path) -> int:
    from .context import TaskContext, emit, failure_text, traceback_tail
    from .geotiff import InputError
    from .tasks import TASKS, validate_request

    request = _load(path)
    if "__error__" in request:
        emit(request["__error__"])
        return EXIT_INVALID
    errors, warnings = validate_request(request)
    spec = TASKS.get(request.get("task")) if isinstance(request, dict) else None
    if errors:
        for text in errors:
            emit("请求无效：" + text)
        if spec is not None and isinstance(request.get("outputDir"), str) and request["outputDir"].strip():
            try:
                ctx = TaskContext(request, spec, path)
                ctx.errors.extend(errors)
                ctx.warnings.extend(warnings)
                ctx.write_summary("invalid")
            except Exception:  # noqa: BLE001
                pass
        return EXIT_INVALID
    ctx = TaskContext(request, spec, path)
    for text in warnings:
        ctx.warn(text)
    try:
        ctx.output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        emit(f"错误：无法创建输出目录 {ctx.output_dir}：{exc}")
        return EXIT_FAILED
    ctx.progress(0, f"{spec.title}：开始")
    code = EXIT_OK
    try:
        spec.function()(ctx)
        status_text = "completed"
    except InputError as exc:
        ctx.errors.append(str(exc))
        emit("错误：" + str(exc))
        status_text, code = "failed", EXIT_FAILED
    except Exception as exc:  # noqa: BLE001
        ctx.errors.append(failure_text(exc))
        emit("错误：" + failure_text(exc))
        emit(traceback_tail(exc))
        status_text, code = "failed", EXIT_FAILED
    try:
        summary_path = ctx.write_summary(status_text)
    except OSError as exc:
        emit(f"错误：无法写入结果摘要：{exc}")
        return EXIT_FAILED
    ctx.progress(100, f"{spec.title}：{'完成' if code == EXIT_OK else '失败'}")
    emit(f"结果摘要：{summary_path}")
    return code


# 将命令行分派到任务枚举、环境诊断、请求校验或执行路径。
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m streamcore.run", description="StreamStudio Python 任务入口")
    parser.add_argument("request", nargs="?", help="请求 JSON 文件")
    parser.add_argument("--list-tasks", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--scratch")
    args = parser.parse_args(argv)
    from . import optional
    optional.ensure_numba_cache_dir()  # numba 的磁盘缓存放到用户可写目录（桥接层已设 NUMBA_CACHE_DIR 时不动）
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass
    if args.list_tasks:
        from .tasks import describe_all
        _print_json(describe_all())
        return EXIT_OK
    if args.status:
        _print_json(status(args.scratch))
        return EXIT_OK
    if not args.request:
        parser.error("需要请求文件，或 --list-tasks / --status")
    path = Path(args.request).resolve()
    if args.validate:
        from .tasks import validate_request
        request = _load(path)
        if "__error__" in request:
            _print_json({"ok": False, "errors": [request["__error__"]], "warnings": []})
            return EXIT_INVALID
        errors, warnings = validate_request(request)
        _print_json({"ok": not errors, "errors": errors, "warnings": warnings})
        return EXIT_OK if not errors else EXIT_INVALID
    return run_request(path)


if __name__ == "__main__":
    sys.exit(main())
