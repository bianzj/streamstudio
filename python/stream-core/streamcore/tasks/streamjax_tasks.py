# -*- coding: utf-8 -*-
"""用 STREAM 正向算子的反演与同化：StreamJAX（python/stream-jax）的命令行入口（2026-12-06，设计稿 3.6 节第 2 步）。

任务 ``jax.stream_project`` 读一个 STREAM 工程（引擎的 seproject.json、STREAM v2 配置 stream-image-config，或 Studio 统一工程），
由 ``streamjax.io.stream_project`` 准备、成像并写出与引擎同名的产品（含反演/同化产品），算法与 C++ 引擎同构。
JAX 默认不进安装包；没有 JAX 时服务端把同一工程交给 C++ 引擎执行，并在 summary.json 标注“由引擎执行”。

也可以直接运行：``python -m streamcore.tasks.streamjax_tasks <工程.json> [--output <目录>] [--data-dir <stream-defined>]``。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from ..geotiff import InputError


# 按显式目录、环境变量和本地构建目录的顺序查找引擎数据。
def _data_dir(ctx_value, project: Path):
    candidates = [ctx_value, os.environ.get("STREAM_ENGINE_DATA")]
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidates.append(parent / "models" / "bin_x64" / "Release" / "stream-defined")
    for candidate in candidates:
        if candidate and Path(candidate).is_dir():
            return str(Path(candidate))
    return None


# 从工程配置启动 StreamJAX，并记录设备、元数据与产品路径。
def stream_project(ctx):
    p = ctx.parameters
    project = Path(str(p["project"]))
    if not project.is_absolute():
        project = (ctx.base_dir / project).resolve()
    if not project.is_file():
        raise InputError(f"STREAM 工程文件不存在：{project}")
    ctx.progress(2, "导入 JAX")
    try:
        import jax
    except ImportError as exc:
        raise InputError(f"当前解释器没有 JAX（{exc}）。JAX 不在默认安装包里：经服务端提交时会改由 C++ 引擎执行；"
                         f"要用 StreamJAX，请把环境变量 STREAM_JAX_PYTHON 指向装了 jax 的 Python（见 docs/python-tasks.md）") from None
    jax.config.update("jax_enable_x64", bool(p.get("x64", True)))
    from streamjax.io.stream_project import prepare_stream_project, render_stream_project, write_stream_geotiffs

    data_dir = _data_dir(p.get("dataDir"), project)
    if data_dir is None:
        ctx.warn("没有找到引擎的 stream-defined 数据目录（参数 dataDir 或环境变量 STREAM_ENGINE_DATA），按工程里的设置")
    ctx.progress(5, "准备工程")
    import warnings
    # StreamJAX 用 warnings.warn 说明它与引擎不同或降级的地方（如统计锥地形 cones 按平地处理）；这里把它们写进摘要的 warnings，
    # 其余警告照常发出。
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        prepared = prepare_stream_project(project, data_dir=data_dir, output_dir=str(ctx.output_dir),
                                          region=tuple(p["region"]) if p.get("region") else None)
        if (prepared.scene.get("temperature") or {}).get("mode", "rt") == "eb":
            raise InputError("StreamJAX 任务（jax.stream_project）暂未实现原始气象强迫读取与插值（io.forcing），"
                             "无法直接运行 temperature.mode='eb' 的能量平衡工程；请改由 C++ 引擎（stream-engine）执行，"
                             "或在 Python 中准备好 PreparedStreamForcing 后调用 streamjax.io.stream_project.render_stream_project。")
        ctx.progress(15, "StreamJAX 成像 / 反演 / 同化")
        result = render_stream_project(prepared, batch_size=int(p.get("batchSize") or 128))
    for item in caught:
        if issubclass(item.category, UserWarning) and "streamjax" in str(item.filename).replace("\\", "/").lower():
            ctx.warn(f"StreamJAX：{item.message}")
        else:
            warnings.warn_explicit(item.message, item.category, item.filename, item.lineno)
    ctx.progress(90, "写出产品")
    paths = write_stream_geotiffs(result, str(ctx.output_dir), crop=bool(p.get("crop")), overwrite=True)
    for name, path in paths.items():
        product = result.products[name]
        ctx.products.append({"file": Path(path).name, "bands": list(product.bands), "description": f"StreamJAX {name}",
                             "units": list(product.units) if getattr(product, "units", None) is not None else None})
    metadata = {k: (v if isinstance(v, (str, int, float, bool)) or v is None else str(v)) for k, v in dict(result.metadata).items()}
    ctx.result.update({"project": str(project), "dataDir": data_dir, "jax": jax.__version__, "devices": [str(d) for d in jax.devices()],
                       "metadata": metadata, "products": sorted(paths)})


def main(argv=None) -> int:
    """命令行：把参数包成 jax.stream_project 请求，交给 streamcore.run 的同一套流程（进度、摘要、退出码）。"""
    import argparse
    import json
    import tempfile
    from ..run import run_request

    parser = argparse.ArgumentParser(prog="python -m streamcore.tasks.streamjax_tasks", description="StreamJAX 运行 STREAM 工程（反演 / 同化）")
    parser.add_argument("project")
    parser.add_argument("--output", help="输出目录（缺省为工程旁的 streamjax-output）")
    parser.add_argument("--data-dir")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args(argv)
    project = Path(args.project).resolve()
    output = Path(args.output).resolve() if args.output else project.parent / "streamjax-output"
    request = {"kind": "stream-python-request", "schemaVersion": 1, "task": "jax.stream_project", "outputDir": str(output),
               "parameters": {"project": str(project), "batchSize": args.batch_size, **({"dataDir": args.data_dir} if args.data_dir else {})}}
    output.mkdir(parents=True, exist_ok=True)
    path = output / "request.json"
    path.write_text(json.dumps(request, ensure_ascii=False, indent=2), encoding="utf-8")
    return run_request(path)


if __name__ == "__main__":
    sys.exit(main())
