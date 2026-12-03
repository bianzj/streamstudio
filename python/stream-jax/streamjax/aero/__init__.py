"""aero: aerodynamic resistances and stability.

* ``aero.stability.most``, ``aero.stability.inverse_obukhov`` -> :mod:`streamjax.aero.stability`
  (``psi_m``, ``psi_h``, ``phi_h``, ``inverse_obukhov``)
* ``aero.resistance.canopy``, ``aero.resistance.bulk``, ``aero.resistance.free_convection`` -> :mod:`streamjax.aero.resistance`
  (``canopy`` covers the bare-ground (bulk) regime as well)
* ``aero.resistance.forced_object`` -> :mod:`streamjax.aero.resistance` (``forced_object``)
* :mod:`streamjax.aero.voxel` handles resolved VoxelEB columns and local-air profiles.
* :mod:`streamjax.aero.urban_canyon` supplies stream-engine roof, canyon and outlet exchange.
"""
