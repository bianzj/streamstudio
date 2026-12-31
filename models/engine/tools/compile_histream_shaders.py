"""Compile HiStream shaders through the configured native engine build."""

import argparse
from pathlib import Path
import shutil
import subprocess


# 仅构建指定模式的着色器目标；先查 PATH，再查已有 CMake 缓存，透传构建退出码。
def main():
    root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("voxelrt", "voxeleb", "facetrt", "faceteb", "raytracing"))
    parser.add_argument("--build-dir", type=Path, default=root / "build" / "engine")
    parser.add_argument("--config", default="Release")
    args = parser.parse_args()

    cache = args.build_dir / "CMakeCache.txt"
    if not cache.is_file():
        parser.error(f"Configure the native engine build first: {args.build_dir}")
    cmake = shutil.which("cmake")
    if cmake is None:
        for line in cache.read_text(encoding="utf-8").splitlines():
            if line.startswith("CMAKE_COMMAND:INTERNAL="):
                cmake = line.partition("=")[2]
                break
    if cmake is None:
        parser.error("CMake not found")
    return subprocess.call([cmake, "--build", str(args.build_dir), "--config", args.config,
                            "--target", f"histream_{args.mode}_shaders"])


if __name__ == "__main__":
    raise SystemExit(main())
