# Historical stream-engine examples

The `shader/` and `src/` directories archive the original stream-engine examples.
The archived shader trees depend on their original header layout. The current
engine builds its production shaders from the solver directories.

For runnable projects, see the [case catalog](../../../../tests/README.md) and
the [engine build and run instructions](../../README.md).

VoxelEB surface BRDF selection is optional. Omitted values retain Lambertian
reflection.

```xml
<soilSet name="soil">
  <!-- existing thermal/hydraulic fields -->
  <brdfModel>Hapke</brdfModel>
  <hapkeB0>1.0</hapkeB0>
  <hapkeH>0.1</hapkeH>
  <hapkeG>0.0</hapkeG>
</soilSet>

<waterSet name="water">
  <!-- existing energy-balance fields -->
  <brdfModel>CoxMunk</brdfModel>
  <refractiveIndex>1.333</refractiveIndex>
  <!-- <= 0 derives slope variance from meteorological wind speed -->
  <slopeVariance>0.0</slopeVariance>
  <diffuseFraction>0.02</diffuseFraction>
</waterSet>
```
