"""Native finite periodic free flights for VoxelEB direct-sun visibility."""
import jax.numpy as jnp
from jax import lax


def periodic_solar_segments(grid, origin, direction, cell, track, cells, solid, depth, leaf_midplanes, periodic_traversals,
                            *, return_track=False):
    """Limit a periodic X/Z ray to a finite number of copies between successive hits.

    cells contains wrapped physical voxel IDs. With return_track=True, indices
    in the returned track are unwrapped XYZ coordinates for proxy intersections,
    while the caller's cells remain the lookup indices for material properties.
    """
    point = (origin + track.midpoints[:, None] * direction - grid.origin) / grid.spacing
    unwrapped = jnp.floor(point)
    tile = jnp.floor(unwrapped[:, (0, 2)] / jnp.asarray((grid.shape[0], grid.shape[2])))
    delta_tile = jnp.any(tile[1:] != tile[:-1], axis=1)
    crossed = jnp.concatenate((jnp.zeros(1, dtype=bool), delta_tile))
    if leaf_midplanes is None:
        hit = grid.active[cells]
    else:
        moving = jnp.abs(direction) > 1.e-9
        centre = grid.origin + (unwrapped + 0.5) * grid.spacing
        distance = (centre - origin) / jnp.where(moving, direction, 1.)
        has_plane = jnp.any(moving & (distance > .01 * jnp.min(grid.spacing)) &
                            (distance >= track.entry[:, None]) & (distance <= track.exit[:, None]), axis=1)
        hit = grid.active[cells] & (~leaf_midplanes[cells] | has_plane)

    # 遇代理面时重置跨界计数，并标记后续自由程是否仍允许。
    def permit(previous, event):
        crossings, ended = previous
        cross, proxy = event
        crossings += cross.astype(jnp.int32)
        ended = ended | (crossings > periodic_traversals)
        return (jnp.where(proxy, 0, crossings), ended), ~ended

    hit &= track.valid
    _, usable = lax.scan(permit, (jnp.int32(0), False), (crossed, hit))
    reachable = usable & track.valid
    initial = (cells == cell) & jnp.all(tile == tile[0], axis=-1)
    solid = solid & usable & ~initial
    if periodic_traversals > 1:
        # TurbidSegmentOpticalDepth visits the hit and launch
        # copies of a free flight. Crossed copies without a proxy
        # hit contribute only on an escape flight (which uses the
        # separate TurbidPeriodicOpticalDepth walk).
        order = jnp.arange(cells.size)
        event = usable & hit
        previous = lax.associative_scan(jnp.maximum, jnp.where(event, order, -1))
        following = lax.associative_scan(jnp.minimum, jnp.where(event, order, cells.size), reverse=True)
        in_launch = jnp.all(tile == tile[jnp.maximum(previous, 0)], axis=-1)
        in_target = jnp.all(tile == tile[jnp.minimum(following, cells.size-1)], axis=-1)
        usable &= (following == cells.size) | in_launch | in_target
    depth = jnp.where(usable, depth, 0.)
    if return_track:
        return track._replace(valid=reachable, indices=unwrapped.astype(track.indices.dtype),
                              truncated=track.truncated & ~jnp.any(track.valid & ~reachable)), solid, depth
    return solid, depth
