# -*- coding: utf-8 -*-
"""命令行入口：python -m streamjax.inv <工程.json> [--output <目录>] [--data-dir <stream-defined>] [--batch-size N]

用 StreamJAX（与 C++ 引擎同构的 STREAM 正向算子）运行工程里的 LST/组分温度反演或同化，写出与引擎同名的产品和
StreamStudio 的结果摘要 summary.json。实现在 streamcore.tasks.streamjax_tasks（任务 jax.stream_project），
服务端经 POST /api/stream/python/run 调用；见 docs/python-tasks.md。2026-12-06 新增。
"""
import sys

from streamcore.tasks.streamjax_tasks import main

if __name__ == "__main__":
    sys.exit(main())
