# Single-file SEProject input

**Goal** — Run any configured native solver with one `seproject.json` argument.

**Architecture** — The file identifies `stream-engine-project` schema 1, selects the active solver with top-level `mode` and stores native solver settings under `modes.<mode>`. The selected section is read in memory. Relative paths use the file's directory, and each mode defaults to a separate `output/<mode>/` directory.

- [x] Check the single-file CLI contract against the existing Release.
- [x] Add a shared section reader and connect the Pixel and 3D loaders.
- [x] Exercise all seven modes against the same input and verify relative inputs and outputs, mode isolation, and legacy CLI compatibility.
- [x] Generate the engine input from both StreamStudio run endpoints and preserve facet image export and run history.
- [x] Check the generated configurations and products through the StreamStudio HTTP routes.

The Windows Release build passed. One shared project ran all seven modes on the native CPU. Both StreamStudio HTTP run endpoints produced `seproject.json` and returned completed runs across the seven modes. The standard and targeted server suites passed.
