# -*- coding: utf-8 -*-
"""逐日点模型的日末断点。与面向成像的逐日输出分开，不舍入积分变量。"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import tempfile
from pathlib import Path


class CheckpointError(ValueError):
    """断点不可用；调用方可用完整驱动重新计算。"""


# 对键排序后的紧凑 JSON 计算稳定摘要；非有限浮点数不得进入断点标识。
def digest(value):
    encoded = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


# 把模型、日末日期、输入摘要和状态一并写入临时文件，再替换正式断点。
def save(path: Path, *, model: str, day: dt.date, inputs_hash: str, state: dict):
    payload = {"kind": "stream-growth-checkpoint", "schemaVersion": 1, "model": model,
               "date": day.isoformat(), "inputsHash": inputs_hash, "state": state}
    payload["sha256"] = digest(payload)
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    # 同目录临时文件：写盘失败不破坏原断点，读取方也不会读到半截文件。
    fp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=".checkpoint-", delete=False)
    try:
        with fp:
            fp.write(text)
        os.replace(fp.name, path)
    finally:
        Path(fp.name).unlink(missing_ok=True)


# 校验断点格式与模型身份，返回日末日期、输入摘要和积分状态。
def load(path: Path, *, model: str):
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or data.get("kind") != "stream-growth-checkpoint" or data.get("schemaVersion") != 1:
        raise CheckpointError("不是受支持的生长断点版本")
    if data.get("model") != model:
        raise CheckpointError("断点的模型或状态版本不匹配")
    if data.pop("sha256", None) != digest(data):
        raise CheckpointError("断点内容校验失败")
    if not isinstance(data.get("state"), dict) or not isinstance(data.get("inputsHash"), str):
        raise CheckpointError("断点缺少物理状态或输入指纹")
    return dt.date.fromisoformat(data.get("date", "")), data["inputsHash"], data["state"]
