"""Material and thermal image gradients on fixed, resolved camera paths."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from streamjax.radiation.facet_rt import FacetRTLight
from streamjax.radiation.raytracing import RayTracingOptics, RayTracingScene, raytracing
from streamjax.radiation.voxel_rt import VoxelIllumination, VoxelOptics, VoxelScene, voxel_rt


# 在固定相机路径下检查光学和热图像的联合雅可比。
@pytest.mark.parametrize("mode", ("raytracing", "voxelrt"))
def test_optical_and_thermal_image_jacobians(mode):
    with jax.experimental.enable_x64():
        wave = jnp.array([680., 10500.])
        sun = jnp.array([.3, .9, .1])
        rays = (jnp.array([[.3, 2., .4]]), jnp.array([[0., -1., 0.]]))
        start = jnp.array([.28, .09, 301.])
        if mode == "raytracing":
            vertices = jnp.array([[[-1., 0., -1.], [-1., 0., 2.], [2., 0., -1.]]])
            ids = jnp.zeros(1, dtype=jnp.int32)
            light = FacetRTLight(sun_direction=sun, beam_normal=1., sky_diffuse=0., sky_temperature=250.)

            # 用三角形路径追踪产生两波段观测。
            def image(p):
                scene = RayTracingScene(vertices, ids, p[2], p[2])
                return raytracing(scene, RayTracingOptics(p[None, :2]), wave, rays,
                                  light=light, samples=4, max_depth=3, ray_batch_size=1)
        else:
            ids = jnp.zeros((1, 1, 1), dtype=jnp.int32)
            light = VoxelIllumination(sun, 1., 0., 250.)
            ordinates = jnp.array([[0., -1., 0.], [0., 1., 0.]])

            # 用体元传输产生对应波段的观测。
            def image(p):
                scene = VoxelScene(ids, jnp.zeros(3), jnp.ones(3), 0., True, p[2], p[2])
                return voxel_rt(scene, VoxelOptics(p[None, :2], jnp.zeros((1, 2))), light, wave, rays,
                                diffuse_directions=ordinates, collision_orders=2, max_steps=5)

        # 只取光学反射因子与热波段亮温作为求导目标。
        def observed(p):
            output = image(p)
            return jnp.stack((output.brf[0, 0], output.brightness_temperature[0, 1]))

        observed = jax.jit(observed)
        steps = jnp.array([1e-5, 1e-5, 1e-3])
        offsets = jnp.diag(steps)
        fd = (jax.vmap(observed)(start + offsets) - jax.vmap(observed)(start - offsets)).T / (2 * steps)
        for transform in (jax.jacfwd, jax.jacrev):
            derivative = transform(observed)(start)
            np.testing.assert_allclose(derivative, fd, atol=2e-8, rtol=2e-7)
            np.testing.assert_allclose(derivative[0], [1., 0., 0.], atol=1e-8)
            assert derivative[1, 1] < 0. and derivative[1, 2] > .8
