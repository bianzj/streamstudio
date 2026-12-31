"""Deterministic per-voxel SO(3) quadrature rotation from voxel_dirrot.glsl."""
import jax.numpy as jnp


# 用三维 PCG 混合整数分量，为体元方向旋转提供确定性种子。
def _pcg3d(values):
    x, y, z = values * jnp.uint32(1664525) + jnp.uint32(1013904223)
    x += y*z
    y += z*x
    z += x*y
    x, y, z = (v ^ (v >> jnp.uint32(16)) for v in (x,y,z))
    x += y*z
    y += z*x
    z += x*y
    return jnp.stack((x,y,z))


def voxel_dir_rotation(voxel_id, face_id, block_shift, dtype):
    """Rotate y-up column vectors using a signed native voxel ID and a face salt.

    block_shift is a bit count: adjacent cells share a rotation within a
    block of side 2**block_shift. The hash and block membership are discrete.
    """
    coords = jnp.asarray(voxel_id,dtype=jnp.int32) >> jnp.asarray(block_shift,dtype=jnp.int32)
    salt = jnp.asarray(jnp.maximum(face_id,0),dtype=jnp.uint32)
    mix = jnp.array([0x9e3779b9,0x85ebca6b,0xc2b2ae35],dtype=jnp.uint32)
    bits = _pcg3d(_pcg3d(coords.astype(jnp.uint32) ^ (salt*mix)))
    u1,u2,u3 = (bits >> jnp.uint32(8)).astype(dtype) / 16777216.
    a,b = jnp.sqrt(1.-u1),jnp.sqrt(u1)
    x,y = a*jnp.sin(2.*jnp.pi*u2),a*jnp.cos(2.*jnp.pi*u2)
    z,w = b*jnp.sin(2.*jnp.pi*u3),b*jnp.cos(2.*jnp.pi*u3)
    return jnp.array([[1.-2.*(y*y+z*z),2.*(x*y-w*z),2.*(x*z+w*y)],
                      [2.*(x*y+w*z),1.-2.*(x*x+z*z),2.*(y*z-w*x)],
                      [2.*(x*z-w*y),2.*(y*z+w*x),1.-2.*(x*x+y*y)]])


def voxel_rt_diffuse_set(directions, voxel_id, face_id, order, sample_set, rotation_shift=None):
    """Rotate (direction, xyz) rows at one receiver. The legacy set rotates about +Y."""
    if rotation_shift is not None:
        salt = 4096 * order + 8 * sample_set + jnp.maximum(face_id, 0)
        return directions @ voxel_dir_rotation(voxel_id, salt, rotation_shift, directions.dtype).T
    # The shader hash uses single precision, including the product before fract().
    coefficients = jnp.asarray((12.9898, 78.233, 37.719), dtype=jnp.float32)
    hashed = jnp.sin(jnp.dot(voxel_id.astype(jnp.float32), coefficients)) * jnp.float32(43758.5453)
    angle = (hashed - jnp.floor(hashed)) * jnp.float32(2.0 * jnp.pi) + sample_set * jnp.float32(2.39996323)
    c, s = jnp.cos(angle), jnp.sin(angle)
    x, y, z = directions.T
    return jnp.stack((c*x + s*z, y, -s*x + c*z), axis=-1)
