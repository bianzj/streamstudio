# Native FacetEB two-node references

The reference engine was `models/bin_x64/Release/stream-engine.exe` with SHA-256
`942c6a23b9b24151b0aa78973aaffacd550f2f04d28dc508d96371cbeebb61e6`.
Both runs used the GPU ray-query and traditional radiation backends, 512 square
visibility raster, 40 directions, 4 by 4 solar jitter and a 4 by 4 camera.
The two local weather records are 1800 seconds apart. Ground has 8 triangles,
two thermal states, and 12 subsurface layers. The second scene adds one tilted,
reflecting and transmitting shell. Atmospheric postprocessing was disabled.

`native.json` takes the upward side of one triangle from each bare scene
`.facet_steps/energy_T=*.bin` and both seven-field G2a parameter records
from `process/facetsens_T=*.bin`. All eight ground triangles have equivalent
forcing in the bare scene. The plate files preserve every float of the two
original .facet_steps records, ordered by facet, side and field. The 15 fields
are temperature, total radiosity, shortwave radiosity, longwave radiosity,
net radiation, sensible, latent, storage, sunlit fraction, sunlit temperature,
shaded temperature, the two 680 nm reflectance factors and the two 10500 nm
radiances. Geometry is in the neighboring FacetRT reference fixture.

The native project inputs, logs and full outputs are under
`D:/cases/StreamStudio/streamjax-facet-native-20261130-211409867/` in
`bare-eb-twonode` and `tilted-eb`. The native project SHA-256 hashes are
`72c69b035b90536277a1868abe871484ec4d85d30a4da8028bd6e8f93e2c8fe6` and
`c060c8ea418c4cdde84aeafaa839b672e41975cfa27e9bcee7de59a47c4d8687`.
To repeat a run, copy its input files into a fresh output directory
and execute the following in the repository root.

The third run, `canyon-eb`, has two walls, a roof and the same eight ground
triangles. Native `canyon_node0.f32` and `canyon_node1.f32` preserve both
sides and the same field order. `canyon_visibility.csr` contains the native
512-square raster exchange graph. The project SHA-256 is
`8cc3ea39b3276be4d07efb57c9f71ceb4b4fb6a95aa333449d668517c8e8edde`.

```powershell
$env:STREAM_ENGINE_FACET_RASTER_SIZE = '512'
& ./models/bin_x64/Release/stream-engine.exe '<fresh directory>/seproject.json' --backend gpu --threads 2
```
