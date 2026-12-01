"""storage: heat storage and its history (soil, lumped bodies, walls, sunlit-shaded transfer).

* ``storage.soil.ratio`` -> :mod:`streamjax.storage.soil` (``ratio``)
* ``storage.soil.column``, ``storage.soil.inertia`` -> :mod:`streamjax.storage.soil`
  (``column``, ``inertia``, ``inertia_series``, ``memory_modes``, ``storage_coefficient``)
* ``storage.water_layer``      -> :mod:`streamjax.storage.water_layer` (``water_layer``, ``area_capacity``)
* ``storage.lumped_body``     -> :mod:`streamjax.storage.lumped_body` (``lumped_body``)
* ``storage.wall``            -> :mod:`streamjax.storage.wall` (``wall``, ``make_slab``)
* ``storage.sunlit_transfer`` -> :mod:`streamjax.storage.sunlit_transfer` (``sunlit_transfer``, ``apply``, ``sunlit_mean``)
* ``storage.history``         -> :mod:`streamjax.storage.history` (``roll_soil_history``)
* FacetEB node storage        -> :mod:`streamjax.storage.facet_history` (``prepare_history`,
  ``soil_storage`, ``wall_storage`, ``commit_history``)
* VoxelEB node storage        -> :mod:`streamjax.storage.voxel_history` (``initialize_history``,
  ``prepare_history``, ``commit_history``)
"""
