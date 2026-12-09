"""aero: aerodynamic resistances and stability.

2026-12-08 公式统一：全部关系调用 :mod:`streamjax.physics.unified_exchange`（规范 §1.1–1.10、§1.19）。

* ``aero.stability.most``, ``aero.stability.inverse_obukhov`` -> :mod:`streamjax.aero.stability`
  (``psi_m``, ``psi_h``, ``phi_h``, ``inverse_obukhov``)
* ``aero.resistance.canopy``, ``aero.resistance.bulk``, ``aero.resistance.gust`` -> :mod:`streamjax.aero.resistance`
  (``canopy`` covers the bare-ground (bulk) regime as well; Kondo–Ishida ``free_convection`` removed)
* ``aero.resistance.forced_object`` -> :mod:`streamjax.aero.resistance` (DOE-2 / Churchill–Bernstein)
* :mod:`streamjax.aero.voxel` handles resolved VoxelEB columns and local-air profiles.
* :mod:`streamjax.aero.urban_canyon` supplies Macdonald roof, canyon (DOE-2 wall, Kanda road) and outlet exchange.
"""
