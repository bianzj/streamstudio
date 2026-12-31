"""生成 StreamSim 神经代理的训练/测试数据：Sobol 采样参数空间 → 逐点运行引擎（当前为 FacetEB）→ 追加写入 JSONL（可断点续跑）。

示例：
  python gen_dataset.py --case <work>/cases/feb_crop/input --out <work>/data/train.jsonl --n 256 --seed 1
  python gen_dataset.py --case ... --out <work>/data/test.jsonl  --n 64  --seed 99      # 独立测试集
  python gen_dataset.py --case ... --out <work>/data/repeat.jsonl --repeat 6            # 同一点重复，量化引擎自身的重复性

JSONL 每行：{"id", "theta"(物理量), "u"(归一化), "y", "names", "converged", "iterations", "residual_W_m2", "wall_s"}。
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from hsml import params as P
from hsml.engine import FacetEngine


# 汇总采样设置、引擎和输入文件身份，作为断点续采的一致性依据。
def sampling_plan(case: Path, engine: FacetEngine, args, us: np.ndarray) -> dict:
    # 分块读取文件计算内容摘要，避免将大型引擎文件整体载入内存。
    def digest(path: Path) -> str:
        result = sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                result.update(chunk)
        return result.hexdigest()

    return {
        "version": 1,
        "case": {path.relative_to(case).as_posix(): digest(path)
                 for path in sorted(case.rglob("*")) if path.is_file()},
        "engine": digest(engine.engine_dir / "stream-engine.exe"),
        "space": args.space,
        "parameters": [[p.name, p.lo, p.hi, p.default, p.log] for p in P.PARAMS],
        "rows": len(us),
        "samples": sha256(us.astype("<f8", copy=False).tobytes()).hexdigest(),
        "coupling_iterations": args.coupling_iterations,
        "lean": args.lean,
    }


# 独占锁定采样计划，防止多个进程同时向同一数据集追加记录。
def lock_plan(stream) -> None:
    try:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        raise ValueError("无法锁定采样计划，可能已有实例正在写入该数据集") from error


# 核对已记录计划，扫描已有样本并返回完成索引与观测字段顺序。
def resume_samples(out: Path, stream, plan: dict, us: np.ndarray) -> tuple[set[int], list[str] | None]:
    stream.seek(0)
    recorded = stream.read()
    if recorded:
        if json.loads(recorded) != plan:
            raise ValueError("配置或输入与已记录的采样计划不一致，请使用新的 --out")
    else:
        if out.exists() and out.stat().st_size:
            raise ValueError("已有数据集没有采样计划，无法核对来源，请使用新的 --out")
        json.dump(plan, stream, ensure_ascii=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())

    done: set[int] = set()
    names = None
    if out.exists():
        with out.open(encoding="utf-8-sig") as rows:
            for line in rows:
                if not line.strip():
                    continue
                row = json.loads(line)
                index = row["id"]
                if (type(index) is not int or not 0 <= index < len(us) or index in done
                        or not np.array_equal(row["u"], us[index]) or row["theta"] != P.from_unit(us[index])):
                    raise ValueError(f"样本 {index} 与采样计划不一致")
                if names is None:
                    names = row["names"]
                if names != row["names"] or len(row["y"]) != len(names):
                    raise ValueError(f"样本 {index} 的输出字段与已有结果不一致")
                done.add(index)
    return done, names


# 解析采样参数，在锁定计划后启动新数据集或继续已有采样。
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", required=True, help="冻结输入目录（含 project.json、meteo.txt）")
    ap.add_argument("--out", required=True, help="输出 JSONL")
    ap.add_argument("--n", type=int, default=0, help="Sobol 样本数（建议 2 的幂）")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--repeat", type=int, default=0, help="改为在默认参数点重复运行 N 次")
    ap.add_argument("--workers", type=int, default=2, help="并行引擎进程数（共用一块 GPU）")
    ap.add_argument("--engine-dir", default=None)
    ap.add_argument("--coupling-iterations", type=int, default=60)
    ap.add_argument("--space", default="v1", help="参数空间（hsml/params.py 的 SPACES）")
    ap.add_argument("--lean", action="store_true", help="关闭影像与辐射过程输出（只留能量过程文件），日循环建议开启")
    args = ap.parse_args()
    P.set_space(args.space)

    out = Path(args.out).resolve()
    case = Path(args.case).resolve()
    if out.is_relative_to(case):
        ap.error("--out 必须位于冻结输入目录之外")
    out.parent.mkdir(parents=True, exist_ok=True)
    engine = FacetEngine(case, Path(args.engine_dir).resolve() if args.engine_dir else None,
                         work_dir=out.parent / "runs", coupling_iterations=args.coupling_iterations,
                         lean_outputs=args.lean, timeout_s=3600)
    if args.repeat:
        us = np.tile(P.to_unit(P.defaults()), (args.repeat, 1))
    elif args.n:
        us = P.sobol_unit(args.n, args.seed)
    else:
        ap.error("需要 --n 或 --repeat")

    plan = sampling_plan(case, engine, args, us)
    try:
        with out.with_suffix(out.suffix + ".plan.json").open("a+", encoding="utf-8") as stream:
            lock_plan(stream)
            done, names = resume_samples(out, stream, plan, us)
            return run_samples(out, engine, us, done, names, args.workers)
    except (ValueError, KeyError) as error:
        ap.error(str(error))


# 分配待运行的样本并汇总成功与失败次数，有失败则返回非零退出码。
def run_samples(out: Path, engine: FacetEngine, us: np.ndarray, done: set[int],
                names: list[str] | None, workers: int) -> int:
    lock = threading.Lock()
    stats = {"ok": 0, "failed": 0}

    # 跳过已完成索引，将单个样本转换为引擎参数并同步追加运行记录。
    def work(i: int) -> None:
        nonlocal names
        if i in done:
            return
        theta = P.from_unit(us[i])
        try:
            r = engine.run(theta, f"{out.stem}_{i:05d}")
        except Exception as exc:   # noqa: BLE001  记录失败点，继续其余样本
            with lock:
                stats["failed"] += 1
                print(f"[{i}] 失败：{str(exc)[:300]}", flush=True)
            return
        row = {"id": i, "theta": theta, "u": us[i].tolist(), **r}
        if "bsm_smc" in theta:
            row["soilMoistureUnit"] = P.BY_NAME["bsm_smc"].unit
        with lock:
            if names is None:
                names = row["names"]
            if names != row["names"] or len(row["y"]) != len(names):
                stats["failed"] += 1
                print(f"[{i}] 失败：输出字段与已有结果不一致", flush=True)
                return
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            stats["ok"] += 1
            if stats["ok"] % 10 == 0:
                print(f"已完成 {stats['ok']} / {len(us) - len(done)}，失败 {stats['failed']}，最近一次 {r['wall_s']:.1f} s", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(work, range(len(us))))
    print(f"完成：成功 {stats['ok']}，失败 {stats['failed']}，已有 {len(done)}，输出 {out}")
    return 1 if stats["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
