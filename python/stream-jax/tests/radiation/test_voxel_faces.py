"""Generated buildings share one ray cell and retain independent face states."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from streamjax.radiation.voxel_eb import VoxelEBLight, VoxelEBOptics, voxel_eb_shortwave
from streamjax.core.settings import resolve
from streamjax.radiation.voxel_eb import _longwave, _prepare_radiation
from streamjax.radiation.voxel_rt import VoxelFaceStates, VoxelIllumination, VoxelOptics, VoxelScene, voxel_rt
from streamjax.solve.voxel_forward import _accepted_scene


NORMALS = ((0., 0., 1.), (0., 0., -1.), (-1., 0., 0.), (1., 0., 0.), (0., 1., 0.))


def _box(temperature):
    faces = VoxelFaceStates(jnp.array([0]), jnp.zeros((1, 5), jnp.int32),
                            jnp.ones((1, 5), bool), temperature[None, :], temperature[None, :])
    return VoxelScene(jnp.zeros((1, 1, 1), dtype=jnp.int32), jnp.zeros(3), 1., 0., True,
                      280., 280., face_states=faces)


def test_camera_reads_only_the_intersected_face_temperature_and_derivative():
    with jax.experimental.enable_x64():
        normals = jnp.array(NORMALS)
        rays = (.5 + 2 * normals, -normals)
        optics = VoxelOptics(jnp.zeros((1, 1)), jnp.zeros((1, 1)))
        light = VoxelIllumination(jnp.array([1., 1., 1.]), 0., 0., 255.)

        def thermal(temperature):
            return voxel_rt(_box(temperature), optics, light, jnp.array([10500.]), rays,
                            collision_orders=0, max_steps=4).brightness_temperature[:, 0]

        temperature = jnp.array([291., 294., 298., 310., 319.])
        np.testing.assert_allclose(jax.jit(thermal)(temperature), temperature, atol=1e-9)
        for transform in (jax.jacfwd, jax.jacrev):
            np.testing.assert_allclose(transform(thermal)(temperature), np.eye(5), atol=1e-9)


def test_direct_flux_resolves_each_building_face_normal():
    optics = VoxelEBOptics(VoxelOptics(jnp.zeros((1, 1)), jnp.zeros((1, 1))), 0.05)
    light = VoxelEBLight(jnp.array([1., 1., 1.]), jnp.array([120.]), 0., 300.)
    result = voxel_eb_shortwave(_box(jnp.full(5, 295.)), optics, light, jnp.array([680.]),
                                scattering_orders=0, max_steps=4)
    np.testing.assert_allclose(result.radiation.direct_shortwave[-5:], [120., 0., 0., 120., 120.], atol=1e-5)


def test_invalid_face_parent_cannot_overwrite_the_last_physical_voxel():
    scene = _box(jnp.full(5, 320.))
    scene = scene._replace(face_states=scene.face_states._replace(cells=jnp.array([-1])))
    temperature = jnp.array([[292., 290.]] + [[320., 320.]] * 5)
    accepted = jax.jit(_accepted_scene)(scene, temperature)
    np.testing.assert_array_equal(accepted.temperature_sunlit, 292.)
    np.testing.assert_array_equal(accepted.temperature_shaded, 290.)


@pytest.mark.parametrize("orders", [0, 1])
def test_uncollided_sky_at_internal_wall_uses_native_surface_hits(orders):
    # Original GPU sky-only pass, projected on the -Z wall at (2, 0, 2).
    # Four generated voxels share internal planes above the 5 x 5 soil grid.
    material = jnp.full((5, 5, 5), -1).at[:, 0, :].set(1).at[1:3, 1, 1:3].set(0)
    wall = material == 0
    cells = jnp.where(wall.ravel())[0]
    faces = VoxelFaceStates(cells, jnp.zeros((4, 5), jnp.int32), jnp.ones((4, 5), bool),
                            jnp.full((4, 5), 295.), jnp.full((4, 5), 295.))
    scene = VoxelScene(material, jnp.array([0., -1., 0.]), 1., 0., material >= 0, 295., 295.,
                       face_id=jnp.where(material == 1, 5, 0), face_states=faces)
    # Black walls and soil suppress all collisions in the scalar test, so its
    # irradiance must equal the measured native sky result divided by absorptivity.
    rho = jnp.array([[.11], [.28]]) if not orders else jnp.zeros((2, 1))
    tau = jnp.array([[.06], [0.]]) if not orders else jnp.zeros((2, 1))
    optics = VoxelEBOptics(VoxelOptics(rho, tau), .05)
    light = VoxelEBLight(jnp.array([0., 1., 0.]), 0., 126., 360.)
    result = voxel_eb_shortwave(scene, optics, light, jnp.array([550.]), scattering_orders=orders,
                                scattering_closure="scalar")
    expected = 47.59877 if not orders else 47.59877 / .83
    np.testing.assert_allclose(result.radiation.diffuse_shortwave[-4], expected, rtol=0., atol=.001)


def test_longwave_gather_uses_fractional_source_face_sunlit_area():
    # A +X gather from the first box sees only the second box's -X wall.
    # Prescribe its lit area independently of the computed solar visibility.
    with jax.experimental.enable_x64():
        boxes = jnp.array([0, -1, 0]).reshape(3, 1, 1)
        faces = VoxelFaceStates(jnp.array([0, 2]), jnp.zeros((2, 5), jnp.int32), jnp.ones((2, 5), bool),
                                jnp.full((2, 5), 295.), jnp.full((2, 5), 295.))
        scene = VoxelScene(boxes, jnp.zeros(3), 1., 0., boxes >= 0, 295., 295., face_states=faces)
        direction = jnp.array([[1., 0., 0.]])
        light = VoxelEBLight(jnp.array([-1., 1., 0.]), 0., 0., 0.)
        optics = VoxelEBOptics(VoxelOptics(jnp.zeros((1, 1)), jnp.zeros((1, 1))), 0.)
        settings = resolve("ve", None, ("ve",), "test_longwave_gather")
        prepared = _prepare_radiation(scene, optics, light, jnp.array([550.]), direction, None, 4, settings)
        receiver = boxes.size + 3
        source = boxes.size + 5 + 2
        temp = jnp.full((prepared.sunlit.size, 2), 295.).at[source].set(jnp.array([315., 285.]))

        def received(lit_fraction):
            sampled = prepared._replace(sunlit=prepared.sunlit.at[source].set(lit_fraction))
            return _longwave(sampled, temp, 4, settings)[receiver]

        fraction = .25
        flux, derivative = jax.jit(jax.value_and_grad(received))(fraction)
        emitted_hot, emitted_cold = 5.670374419e-8 * np.array([315., 285.])**4
        np.testing.assert_allclose(flux, fraction * emitted_hot + (1. - fraction) * emitted_cold, rtol=1e-10)
        np.testing.assert_allclose(derivative, emitted_hot - emitted_cold, rtol=1e-10)
