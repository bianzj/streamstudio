# Native FacetRT replay

`native.json` and `visibility.csr` were captured from the same native GPU run.
The scene has one tilted, transmitting Lambertian plate above eight flat ground
triangles. The native graph has 16 directed edges, partial ground shadow, and
downward escape handled by equivalent-ground radiosity. The fixture uses 680
and 10,500 nm.

The runnable `seproject.json`, `plate.obj`, native output and run log are in
`C:/cases/StreamStudio/streamjax-five-tracks-20261130/facetrt-spectral`.
From the repository root, point the two diagnostic variables at a fresh copy
of the native case and run the engine.

```powershell
$env:STREAM_ENGINE_FACET_DUMP_GRAPH = "<case>/graph.bin"
$env:STREAM_ENGINE_FACET_VALIDATE_SPECTRAL = "1"
& ./models/bin_x64/Release/stream-engine.exe "<case>/seproject.json" --backend gpu --threads 2
```

The native GPU audit passed for both bands with its CPU reference on the same
graph and sunlit fractions. Replay imports the native geometry, graph, and
sunlit fractions. At 680 nm the native export is apparent reflectance, so the
test converts JAX radiance by `pi / reference_irradiance`. At 10,500 nm both
exports are radiance in W m⁻² sr⁻¹ µm⁻¹. The comparison uses the native
audit's element-wise tolerance of `5e-5 + 5e-6 * abs(reference)`.

| File | SHA-256 |
|---|---|
| `stream-engine.exe` | `942c6a23b9b24151b0aa78973aaffacd550f2f04d28dc508d96371cbeebb61e6` |
| `seproject.json` | `c64371d4613d5276018014c66346b85da0c510aba1b589aefeac46255d50600c9` |
| `native.json` | `9617e26ec55d07c0c7a458bd2030cf3f99299e2026b8399fde726f8d82bc1a95` |
| `visibility.csr` | `1e88a62e6b1dfbec8d20baa77bcc6fe95226840646df0a9709f95b8420f36525` |

The additional `geometry512.json` and `visibility512.csr` use the same scene
and executable with `STREAM_ENGINE_FACET_RASTER_SIZE=512`. The geometry comparison
rebuilds the graph from the archived triangles and recomputes the solar
projection. The native input, full output, GPU log and graph are in
`D:/cases/StreamStudio/streamjax-facet-native-20261130-211409867/native512`.
The CSR SHA-256 is `45e7114c0d3058a3f03d083491e3f89c33d507f15bf128030074fb9df7a3e546`.
