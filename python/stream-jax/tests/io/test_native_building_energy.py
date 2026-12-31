"""Native two-node VoxelEB outputs for five states at each building voxel."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from streamjax.io.histream_voxel_eb import _group_specs, prepare_voxel_eb_project, run_voxel_eb_project
from streamjax.radiation.voxel_eb import _prepare_radiation


REFERENCE = json.loads((Path(__file__).with_name("voxeleb_reference") /
                        "generated_building_energy_native.json").read_text(encoding="utf8"))


# 加载建筑能量工程，不生成传感器图像。
@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    folder = tmp_path_factory.mktemp("building-energy")
    (folder / "positions.txt").write_text(REFERENCE["positions"], encoding="utf8")
    (folder / "meteo.txt").write_text(REFERENCE["meteo"], encoding="utf8")
    path = folder / "seproject.json"
    path.write_text(json.dumps(REFERENCE["project"]), encoding="utf8")
    return prepare_voxel_eb_project(path, image=False)


# 把原生建筑面编号映射到扩展温度状态索引。
def _state_indices(project):
    scene = project.geometry.scene
    native = np.asarray(REFERENCE["coordinate_face"])
    coords = native[:, :3] - scene.voxel_index_origin
    physical = np.ravel_multi_index(coords.T, scene.material_id.shape)
    slot = np.searchsorted(scene.face_states.cells, physical)
    np.testing.assert_array_equal(scene.face_states.cells[slot], physical)
    return scene.material_id.size + 5 * slot + native[:, 3] - 1


# 按两个气象节点核对自动生成建筑的过程量。
def test_two_node_generated_building_process_parity(prepared, record_property):
    result = run_voxel_eb_project(prepared)
    state = _state_indices(prepared)
    all_states = np.concatenate(prepared.group_cells)
    selected = np.array([np.flatnonzero(all_states == item)[0] for item in state])
    max_temperature, max_flux = 0., 0.
    for node, actual, reference in zip(prepared.nodes, result.march.steps, REFERENCE["nodes"], strict=True):
        assert bool(actual.converged)
        assert int(actual.iterations) == reference["iterations"]
        temp = np.concatenate(actual.temperature)[selected]
        target = np.asarray(reference["temperature"])
        np.testing.assert_allclose(temp, target[:, :2], atol=.002, rtol=0.)
        max_temperature = max(max_temperature, float(np.max(np.abs(temp - target[:, :2]))))
        radiation = _prepare_radiation(prepared.geometry.scene, prepared.optics, node.light,
                                       prepared.wavelength_nm, None, None,
                                       prepared.forward_options["max_steps"], prepared.settings)
        sunlit = np.asarray(radiation.sunlit)[state]
        np.testing.assert_allclose(sunlit, target[:, 2], atol=1e-6, rtol=0.)
        actual_flux = []
        for name in ("latent", "sensible", "storage", "net_radiation"):
            pair = np.concatenate([getattr(s.flux, name) for s in actual.solutions])[selected]
            actual_flux.append(pair[:, 0] * sunlit + pair[:, 1] * (1. - sunlit))
        actual_flux = np.stack(actual_flux, axis=1)
        expected_flux = np.column_stack((reference["energy"], np.asarray(reference["radiation"])[:, 2]))
        np.testing.assert_allclose(actual_flux, expected_flux, atol=.08, rtol=0.)
        max_flux = max(max_flux, float(np.max(np.abs(actual_flux - expected_flux))))
    faces = result.scene.face_states
    observed = np.stack((faces.temperature_sunlit, faces.temperature_shaded), axis=-1).reshape(-1, 2)
    np.testing.assert_array_equal(observed[state - result.scene.material_id.size], temp)
    assert np.ptp(observed[:, 0]) > 2.
    record_property("max_temperature_K", max_temperature)
    record_property("max_flux_W_m2", max_flux)


# 核实墙体导热率扰动会跨两时刻传播。
def test_wall_conductivity_gradient_through_two_weather_nodes(prepared, record_property):
    state = _state_indices(prepared)
    all_states = np.concatenate(prepared.group_cells)
    selected = np.array([np.flatnonzero(all_states == item)[0] for item in state])

    # 按状态索引收集各步建筑表面温度。
    def temperatures(value):
        groups = tuple(group._replace(conductivity=value) if group.material == "building" else group
                       for group in prepared.groups)
        run = run_voxel_eb_project(prepared._replace(groups=groups))
        return jnp.stack(tuple(jnp.concatenate(step.temperature)[selected] for step in run.march.steps))

    # 用单位方向的 JVP 提取导热率灵敏度。
    def jacobian(value):
        return jax.jvp(temperatures, (value,), (jnp.ones_like(value),))[1]

    actual = jax.jit(jacobian)(jnp.asarray(1.55))
    expected = (np.asarray(REFERENCE["plus"])[..., :2] - np.asarray(REFERENCE["minus"])[..., :2]) / .10
    np.testing.assert_allclose(actual, expected, atol=.002, rtol=.002)
    record_property("max_conductivity_gradient_K_per_W_m_K", float(np.max(np.abs(actual - expected))))


# 拒绝活动建筑面引用不存在的材料槽。
def test_prepared_geometry_rejects_invalid_active_face_material(prepared):
    geometry = prepared.geometry
    scene = geometry.scene
    faces = scene.face_states
    invalid = faces._replace(material_id=jnp.asarray(faces.material_id).at[0, 0].set(len(geometry.spectrum_names)))
    changed = geometry._replace(scene=scene._replace(face_states=invalid))
    with pytest.raises(ValueError, match="unknown material slot"):
        _group_specs(changed, {}, 295., 295., None, None, prepared.settings)
