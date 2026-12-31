"""Replay wide-field model-5 transport using the formal VoxelRT project entry point."""

import json
from pathlib import Path
import shutil

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from streamjax.io.histream_rt import prepare_project_geometry, render_histream_rt
from streamjax.radiation.raytracing_sampling import voxel_camera_samples
from streamjax.radiation.voxel_rt import VoxelRadiationField

REFERENCE = Path(__file__).with_name("voxel_lod_reference")
EXPECTED = json.loads((REFERENCE / "native.json").read_text())


# 生成指定层级选项的测试工程文件。
def project_file(tmp_path, material, level_mode):
    doc = json.loads((REFERENCE / "project.json").read_text(encoding="utf-8-sig"))
    config = doc["modes"]["voxelrt"]["configuration"]
    control = config["control"]
    control["hexLodTable"] = "table.txt"
    if level_mode == "cone":
        control["hexCone"] = "lod"
    if material == "black":
        for spectrum in config["spectra"]:
            spectrum.update(refTir=0.0, tauTir=0.0, reflectance="0", transmittance="0")
        for thermal, temperature in zip(config["thermals"], (270.0, 310.0), strict=True):
            thermal.update(sunlitTemperature=temperature, shadedTemperature=temperature)
    shutil.copy(REFERENCE / "table.txt", tmp_path)
    shutil.copy(REFERENCE.parent / "voxeleb_reference/canopy.obj", tmp_path)
    path = tmp_path / "seproject.json"
    path.write_text(json.dumps(doc))
    return path


# 比较宽视场 LOD 的辐射及覆盖率与原生 GPU 结果。
@pytest.mark.parametrize("level_mode", ["finest", "cone"])
@pytest.mark.parametrize("material", ["black", "broad"])
def test_native_gpu_wide_field_lod(tmp_path, level_mode, material):
    path = project_file(tmp_path, material, level_mode)
    with jax.experimental.enable_x64():
        r = render_histream_rt(path).image
    np.testing.assert_array_equal(r.mask, np.ones((2, 2), bool))
    native = np.array(EXPECTED[material][level_mode])
    if material == "black":
        # Different fixed blackbody temperatures isolate geometric mixing.
        np.testing.assert_allclose(r.radiance[..., 1], native[1], rtol=0, atol=8.0e-6)
    else:
        np.testing.assert_allclose(r.brf[..., 0], native[0], rtol=0, atol=4.0e-4)
        np.testing.assert_allclose(r.radiance[..., 1], native[1], rtol=0, atol=0.013)
    np.testing.assert_allclose(
        r.coverage, np.mean(EXPECTED[level_mode + "_coverage"], axis=-1), rtol=0, atol=2.0e-6
    )


# 用原生表格扰动核对锥形相机的正反向导数。
def test_cone_camera_jvp_and_vjp_against_native_perturbed_table(tmp_path):
    path = project_file(tmp_path, "black", "cone")
    with jax.experimental.enable_x64():
        g = prepare_project_geometry(path)
        scene = g.scene
        shape = scene.material_id.shape
        # Black opaque surfaces have zero reflected field. Fixed temperatures
        # make the same zero field an exact substitute during this tangent test.
        field = VoxelRadiationField(jnp.ones(shape), jnp.zeros(shape + (2,)), None, None)

        # 仅取第二波段的相机辐亮度作为求导目标。
        def radiation(scale):
            lod = scene.hex_lod
            levels = tuple(jnp.asarray(k).at[..., 0].multiply(scale) for k in lod.levels)
            geometry = g._replace(scene=scene._replace(hex_lod=lod._replace(levels=levels)))
            return render_histream_rt(path, geometry, field=field).image.radiance[..., 1]

        _, tangent = jax.jit(lambda x: jax.jvp(radiation, (x,), (jnp.ones_like(x),)))(jnp.array(1.0))
        finite = (np.asarray(EXPECTED["plus"]) - np.asarray(EXPECTED["minus"])) / 0.02
        np.testing.assert_allclose(tangent, finite, rtol=0.015, atol=2.0e-4)
        weights = jnp.array([[0.25, 0.1], [-0.7, 0.55]])
        reverse = jax.jit(jax.grad(lambda x: jnp.sum(weights * radiation(x))))(jnp.array(1.0))
        np.testing.assert_allclose(reverse, jnp.sum(tangent * weights), rtol=2.0e-7, atol=1.0e-8)


# 核对相机最初三个子像素偏移。
def test_native_first_camera_samples():
    _, offsets = voxel_camera_samples((2, 2), 16)
    np.testing.assert_array_equal(offsets[..., :3, :], EXPECTED["uv_first_three"])
