# Single Native Executable Implementation Plan

**Goal** — Run all seven native modes through `stream-engine.exe`.

**Architecture** — Link the Pixel and 3D solvers in one process, with USD import exposed as a subcommand. Preserve CLI input formats, backend semantics, output files, progress markers and solver exit codes.

**Tech stack** — C++, CMake, GDAL, Vulkan, OpenUSD, Node.js.

- [x] Make the CLI regression exercise all mode names through one executable. Confirm failure against the previous binaries.
- [x] Join the native entry points and resource deployment under one target. Verify the combined capabilities and optional independent Pixel build.
- [x] Point desktop, server, packaging, and repository tools at the single executable. Keep the source, shader and resource layout.
- [x] Build the standard Release and check CLI contracts, the seven solver modes, forcing registration and USD import. Check the build manifest and preserve the original Git index.

## Verification

- Release contains `stream-engine.exe` as its sole executable. Three previous executables were archived in `.test/single-native-engine/previous/`.
- All 21 CPU, GPU and auto smoke runs produced their expected files. The four explicit Pixel runs produced 22 byte-identical GeoTIFFs compared with the previous executables. Their results are recorded in `.test/engine-layout-migration/one-engine-204835798/matrix.csv`.
- 23 project tests and 35 CLI and service tests passed. The real NetCDF registration and Unicode-path USD import passed. An independent Linux Pixel-only build also succeeded.
- The build manifest records 48 shader modules with zero missing or stale entries. The original Git index was checked byte for byte.
