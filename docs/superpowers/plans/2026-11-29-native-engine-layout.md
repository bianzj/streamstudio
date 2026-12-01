# Native Engine Layout Implementation Plan

**Goal** — Consolidate STREAM and HiStream into `models/engine` with seven directly nested solver directories.

**Architecture** — One CMake source root builds the existing two executable targets. Each mode owns its entry, mode I/O and private shaders. Shared implementation and resource sources have one owner. Preserve existing executable names, data sources and runtime layouts.

**Tech stack** — C++, CMake, GLSL, Windows PowerShell and vcpkg.

**Spec** — The agreed flat engine layout in the request.

- [x] Configure `models/engine` before migration to establish the missing-source failure. Capture the existing index and source bytes before relocating anything.
- [x] Move native sources and shader inputs to the mode folders and `shared/`. Point includes, tests, resources and generated outputs at their new locations.
- [x] Give PixelRT and PixelEB separate temperature and I/O implementations under the shared image pipeline.
- [x] Configure one engine build, compile both executable targets and deploy resources. Update the manifest and regular build script.
- [x] Run the existing project tests and focused native entry-point checks. Review the migration and confirm the original index entries and local physics changes are preserved.

## Verification

- The Windows Release build produced `histream.exe`, `histream-usd.exe`, and `stream.exe`. The build manifest listed 48 deployed shader modules with no stale or missing modules after archiving one obsolete generated file.
- All 14 CPU and GPU smoke runs produced the expected files. A rerun with the pre-migration STREAM executable and matching inputs produced 22 byte-identical TIFFs across the four Pixel cases.
- 52 JavaScript tests and nine native checks passed. The 408 migration mappings and the original Git index were checked against the pre-migration snapshot.
- The logs, per-mode results and original source snapshots are in `.test/engine-layout-migration/`.
