# Native wide-field VoxelRT HEX reference

The scene uses the OBJ from ../voxeleb_reference/canopy.obj and a two-level HEX_LOD_V1 table. The four-pixel perspective camera has a 110-degree field of view and uses 16 primary samples per pixel. Every sample begins at x=0.5, y=1.15, z=0.5 m in the JAX Y-up frame.

The original Windows GPU runs are in D:/cases/StreamStudio/streamjax-completion-20261130/native-voxelrt-hex-lod. The native executable was models/bin_x64/Release/stream-engine.exe, SHA-256 942c6a23b9b24151b0aa78973aaffacd550f2f04d28dc508d96371cbeebb61e6, on an NVIDIA RTX PRO 6000 Blackwell. Run a copied project with --backend gpu --threads 2 after creating its output directory. Set STREAM_ENGINE_HEX_LOD_TABLE to the absolute table path. The cone runs additionally set STREAM_ENGINE_HEX_CONE=lod.

- broad-finest and broad-cone use the saved project, leaf reflectance, leaf transmittance, diffuse radiance and differing sunlit/shaded temperatures.
- black-finest and black-cone set all optical and thermal reflectances and transmittances to zero. Leaf temperature is 310 K and soil is 270 K. Radiance therefore measures geometric mixing independently of diffuse irradiation.
- black-cone-minus and black-cone-plus multiply the x-direction extinction in each table row by 0.99 and 1.01. Their native outputs provide the finite-difference reference for the image derivatives.

Native numerical image references are the two original output GeoTIFF bands in [band,row,column] order. They contain 680 nm BRF and 10500 nm spectral radiance in W m-2 sr-1 um-1. The sample coordinates and per-ray scene coverage in native.json came from a separate instrumented shader compiled and run against a private copy of the same runtime. The production executable and installed shaders were untouched.
