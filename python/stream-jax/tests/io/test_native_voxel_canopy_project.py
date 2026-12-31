"""Native two-node GPU VoxelEB capture of a clipped OBJ canopy over four soil cells."""
import json
import shutil
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from streamjax.io.histream_voxel_eb import prepare_voxel_eb_project, run_voxel_eb_project
from streamjax.radiation.voxel_eb import _prepare_radiation, _longwave, _shortwave


CASE = Path(__file__).with_name("voxeleb_reference")
REFERENCE = json.loads((CASE / "canopy_native.json").read_text(encoding="utf-8"))


# 写入混合冠层场景并返回临时工程路径。
@pytest.fixture
def mixed_path(tmp_path):
    config = json.loads((CASE / "seproject.json").read_text(encoding="utf-8"))
    records = json.loads((CASE / "canopy.json").read_text(encoding="utf-8"))
    settings = config["modes"]["voxeleb"]["configuration"]
    settings["objects"] = {"names": ["canopy"], "count": 1, "items": [records["object"]]}
    settings["control"]["shortwaveScatteringOrders"] = 2
    # 2026-12-09 方法选项（决定 #12）：缺字段的缺省改为 erbs；原生参考按固定比例（light.direct）生成，显式写 fixed
    settings["light"]["diffuseSplit"] = "fixed"
    for section, record in (("canopies", "canopy"), ("spectra", "spectrum"),
                            ("materials", "material"), ("thermals", "thermal")):
        settings[section].append(records[record])
    for name in ("canopy.obj", "meteo.txt"):
        shutil.copyfile(CASE / name, tmp_path / name)
    path = tmp_path / "seproject.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


# 预处理含叶片与土壤的体元工程。
@pytest.fixture
def mixed_project(mixed_path):
    return prepare_voxel_eb_project(mixed_path)


# 核对混合场景的原生体元过程量与成像亮温。
def test_native_mixed_voxel_project(mixed_project):
    scene = mixed_project.geometry.scene
    np.testing.assert_array_equal(np.argwhere(scene.leaf_midplanes), [[0, 1, 0]])
    leaf, soil = mixed_project.group_cells
    np.testing.assert_array_equal(leaf, [2])
    np.testing.assert_array_equal(soil, [0, 1, 6, 7])
    result = run_voxel_eb_project(mixed_project)
    for ref, step in zip(REFERENCE["nodes"], result.march.steps, strict=True):
        assert int(step.iterations) == ref["iterations"]
        assert bool(step.converged)
        thermal = np.asarray(ref["thermal"])
        np.testing.assert_allclose(np.concatenate(step.temperature[::-1]),
                                   thermal[:, :2], atol=.085, rtol=0)
        for solution, sl in zip(step.solutions, (slice(4, 5), slice(0, 4)), strict=True):
            weights = np.column_stack((thermal[sl, 2], 1. - thermal[sl, 2]))
            flux = solution.flux
            fields = (flux.latent, flux.sensible, flux.storage)
            actual = np.column_stack([np.sum(field * weights, axis=-1) for field in fields])
            np.testing.assert_allclose(actual, np.asarray(ref["flux"])[sl, :3], atol=1.8, rtol=0)
            net = np.sum(flux.net_radiation * weights, axis=-1)
            np.testing.assert_allclose(net, np.asarray(ref["radiation"])[sl, 2], atol=3., rtol=0)
        photo = step.solutions[0].photosynthesis
        solar = thermal[-1, 2]
        weighted = np.array([solar, 1 - solar])
        carbon = np.array([np.sum(val * weighted) for val in (photo.gross, photo.net)])
        np.testing.assert_allclose(carbon, ref["flux"][-1][3:5], atol=.04, rtol=0)

    ref = REFERENCE["nodes"][-1]
    flat = np.concatenate((soil, leaf))
    sw = result.shortwave
    solar = np.asarray(sw.solar_visibility).ravel()[flat]
    np.testing.assert_allclose(solar, np.asarray(ref["thermal"])[:, 2], atol=2e-6, rtol=0)
    absorbed = np.asarray(sw.radiation.direct_shortwave).ravel()[flat] * solar + np.asarray(sw.radiation.diffuse_shortwave).ravel()[flat]
    np.testing.assert_allclose(absorbed, np.asarray(ref["radiation"])[:, 0], atol=1.05, rtol=0)
    np.testing.assert_array_equal(result.image.mask, True)
    np.testing.assert_allclose(result.image.brf[..., 0], ref["image"][0], atol=.0005, rtol=0)
    np.testing.assert_allclose(result.image.brightness_temperature[..., 1], ref["image"][1], atol=.001, rtol=0)


# 用原生有限差分验证叶片参数对过程量及亮温的影响。
def test_mixed_voxel_leaf_capacity_native_finite_difference(mixed_project):
    first, second = mixed_project.groups
    # 拼接逐步输出和第二波段的平均亮温。
    def observables(capacity):
        leaf = first.surface.leaf.replace(vcmax25=capacity)
        group = first._replace(surface=first.surface._replace(leaf=leaf))
        result = run_voxel_eb_project(mixed_project._replace(groups=(group, second)))
        rows = []
        for ref, step in zip(REFERENCE["nodes"], result.march.steps, strict=True):
            solution = step.solutions[0]
            sun = ref["thermal"][-1][2]
            weight = jnp.asarray([sun, 1 - sun])
            photo = solution.photosynthesis
            rows.append(jnp.r_[solution.temperature[0], weight @ photo.gross[0], weight @ photo.net[0]])
        return jnp.r_[*rows, jnp.mean(result.image.brightness_temperature[..., 1])]
    value = jnp.asarray(80.)
    jac = jax.jit(lambda x: jax.jvp(observables, (x,), (jnp.ones_like(x),))[1])(value)
    lower, upper = REFERENCE["vcmax_values"]
    native = (np.asarray(REFERENCE["plus"]) - np.asarray(REFERENCE["minus"])) / (upper - lower)
    np.testing.assert_allclose(jac, np.r_[native[:, :4].ravel(), native[-1, 4]], atol=.00075, rtol=.012)


# 为变换后的实例准备工程与原生参照。
def _placed_project(mixed_path, label, traversals=None):
    ref = json.loads((CASE / "placed_obj_native.json").read_text(encoding="utf-8"))[label]
    config = json.loads(mixed_path.read_text(encoding="utf-8"))
    settings = config["modes"]["voxeleb"]["configuration"]
    settings["scene"].update(x=5, y=5, height=4)
    settings["objects"]["items"] = [ref["object"]]
    settings["materials"][1] = ref["material"]
    settings["canopies"] = [ref["canopy"]]
    if traversals is not None:
        settings["control"]["periodicTraversalCount"] = traversals
        settings["meteo"]["end"] = 1
        (mixed_path.parent / "meteo.txt").write_text("1\n180.25 22 15 1000 3 260 350\n", encoding="utf-8")
    mixed_path.write_text(json.dumps(config), encoding="utf-8")
    (mixed_path.parent / "tilt.obj").write_text(ref["obj"], encoding="utf-8")
    (mixed_path.parent / "positions.txt").write_text(ref["positions"], encoding="utf-8")
    return prepare_voxel_eb_project(mixed_path), ref


# 检查平移旋转后的体元实例与参照场景。
@pytest.mark.parametrize("label", ["obj", "wall"])
def test_native_transformed_voxel_instances(mixed_path, label):
    project, ref = _placed_project(mixed_path, label)
    scene = project.geometry.scene
    expected = np.asarray(ref["occupied"])
    expected = expected[np.lexsort(expected.T[::-1])]
    np.testing.assert_array_equal(np.argwhere(scene.material_id == 0), expected)
    if label == "obj":
        # Native visibility tests the scaled LAD and sums both instances' LAD
        # in their five overlapping cells before casting the beam.
        radiation = _prepare_radiation(scene, project.optics, project.nodes[0].light,
                                       project.wavelength_nm, None, None, 64, project.settings)
        np.testing.assert_allclose(np.asarray(radiation.solar)[scene.material_id.ravel() >= 0],
                                   ref["native_sorted_solar"], rtol=0, atol=6.e-6)


# 验证周期边界斜射可见性对叶面积密度的导数。
@pytest.mark.parametrize("traversals", [0, 1, 2])
def test_native_periodic_oblique_solar_and_lad_gradient(mixed_path, traversals):
    ref = json.loads((CASE / "periodic_solar_native.json").read_text())[str(traversals)]
    project, _ = _placed_project(mixed_path, "obj", traversals)
    scene = project.geometry.scene
    active = np.flatnonzero(scene.material_id.ravel() >= 0)
    options = {key: project.forward_options[key] for key in ("solar_periodic_traversals", "solar_max_steps")
               if key in project.forward_options}

    # 提取活动体元的太阳可见比例。
    def visibility(scale):
        trial = scene._replace(lad=scale*scene.lad)
        radiation = _prepare_radiation(trial, project.optics, project.nodes[0].light, project.wavelength_nm,
                                       None, None, 64, project.settings, **options)
        return radiation.solar[active]

    value, derivative = jax.jit(lambda x: jax.jvp(visibility, (x,), (jnp.ones_like(x),)))(jnp.asarray(1.))
    np.testing.assert_allclose(value, ref, rtol=0, atol=1.5e-5)
    # Scaling all LAD scales each hit's native optical depth by the same
    # amount in this unclipped case. Differentiate the native captured transmission.
    ref = np.asarray(ref)
    np.testing.assert_allclose(derivative, ref*np.log(ref), rtol=0, atol=2.e-5)


def _native_transfer(project, node, reference, temperature_change=0., perturbation=0.):
    """The two native VNIR spectra are constant, so their broadband transfer is linear in input energy."""
    scene = project.geometry.scene
    cells = np.flatnonzero(scene.material_id.ravel() >= 0)
    native_temp = jnp.asarray(reference[:, 2:]) + perturbation * temperature_change
    temperature = jnp.zeros((scene.material_id.size, 2)).at[cells].set(native_temp).reshape((*scene.material_id.shape, 2))
    light = node.light._replace(direct_horizontal=jnp.sum(node.light.direct_horizontal),
                                diffuse_horizontal=jnp.sum(node.light.diffuse_horizontal),
                                sky_longwave=node.light.sky_longwave + 2. * perturbation)
    material = project.optics.shortwave
    soil_slot = project.geometry.spectrum_names.index("soil")
    rho = material.reflectance[:, :1].at[soil_slot, 0].add(.005 * perturbation)
    optics = project.optics._replace(shortwave=material._replace(reflectance=rho, transmittance=material.transmittance[:, :1]))
    options = {key: project.forward_options[key] for key in ("solar_periodic_traversals", "solar_max_steps")
               if key in project.forward_options}
    prepared = _prepare_radiation(scene, optics, light, jnp.array([550.]), None, None, 64, project.settings, **options)
    lw = _longwave(prepared, temperature, 64, project.settings)
    sw = _shortwave(prepared, optics, 2, 64, project.settings, 1)
    irradiance = sw.radiation.diffuse_shortwave + sw.sunlit_fraction * sw.radiation.direct_shortwave
    return jnp.column_stack((irradiance.ravel()[cells], lw.ravel()[cells]))


# 核对散射通量及耦合输入扰动响应。
@pytest.mark.parametrize("profile", ["rot", "period0", "period1", "period2"])
def test_native_diffuse_fluxes_and_coupled_input_derivatives(mixed_path, profile):
    # The Windows Release engine produced per-voxel SW/LW and both accepted
    # temperatures. The periodic runs use a 78.71-degree sun and two scatter orders.
    with np.load(CASE / "diffuse_native.npz") as data:
        values = data[profile]
        lower, upper = data["minus"][0], data["plus"][0]
    if profile == "rot":
        config = json.loads(mixed_path.read_text(encoding="utf-8"))
        controls = config["modes"]["voxeleb"]["configuration"]["control"]
        controls.update(voxelDirectionRotation="rot", voxelDirectionRotationBlock=1)
        mixed_path.write_text(json.dumps(config), encoding="utf-8")
        project = prepare_voxel_eb_project(mixed_path)
    else:
        project, _ = _placed_project(mixed_path, "obj", traversals=int(profile[-1]))
    for node, ref in zip(project.nodes, values, strict=True):
        actual = _native_transfer(project, node, ref)
        np.testing.assert_allclose(actual[:, 0], ref[:, 0], rtol=0, atol=.025)
        np.testing.assert_allclose(actual[:, 1], ref[:, 1], rtol=0, atol=.011)
    if profile == "period2":
        # Two additional native runs varied ground reflectance by ±.005 and
        # downwelling LW by ±2 W/m², allowing all scene temperatures to respond.
        change = .5 * (upper - lower)
        # 按指定扰动方向评价原生传输通量。
        def flux(x):
            return _native_transfer(project, node, ref, change[:, 2:], x)
        derivative = jax.jit(lambda x: jax.jvp(flux, (x,), (jnp.ones_like(x),))[1])(jnp.asarray(0.))
        np.testing.assert_allclose(derivative, change[:, :2], rtol=.003, atol=.001)
