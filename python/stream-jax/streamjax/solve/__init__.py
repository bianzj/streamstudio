"""Energy-balance solvers and transient forward models.

FacetEB assembles two-state facet balances in facet_coupling and advances
their histories in facet_time_march. STREAM advances each pixel's four
components with stream_node_balance and time_march. VoxelEB uses voxel_node
for prescribed-radiation balances and voxel_time_march for scene feedback.
Their prepared forward entry points are facet_forward, stream_forward and
voxel_forward in the respective modules.
"""
