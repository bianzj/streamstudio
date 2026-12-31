"""Four soil voxels, two weather nodes and two sensor bands, replaying the native GPU executable."""
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from streamjax.io.histream_voxel_eb import prepare_voxel_eb_project, run_voxel_eb_project


CASE = Path(__file__).with_name("voxeleb_reference")
REFERENCE = json.loads((CASE/"native.json").read_text(encoding="utf-8"))


# 核对原生两时刻土壤温度及双波段观测。
def test_native_two_node_project_and_sensor():
    result = run_voxel_eb_project(CASE/"seproject.json")
    assert len(result.march.steps) == 2
    for ref,step in zip(REFERENCE["nodes"],result.march.steps):
        (solution,) = step.solutions
        assert step.iterations == ref["iterations"]
        assert step.converged
        assert solution.temperature.shape == (4,2)
        np.testing.assert_allclose(solution.temperature, np.tile(ref["temperature"],(4,1)), atol=1e-4,rtol=0)
        flux = solution.flux
        # Native process fluxes are weighted by exposed areas. The ground
        # sees the sun at both weather nodes (sunlit fraction 1).
        values = np.stack([f[:,0] for f in (flux.latent,flux.sensible,flux.storage)],axis=1)
        np.testing.assert_allclose(values,np.tile(ref["flux_mean"],(4,1)),atol=.003,rtol=0)
        np.testing.assert_allclose(flux.net_radiation[:,0],ref["radiation_mean"][2],atol=.002,rtol=0)
    ref = REFERENCE["nodes"][-1]
    assert np.all(result.image.mask)
    assert result.image.mask.shape == (4,4)
    np.testing.assert_allclose(result.image.brf[...,0],ref["brf"],atol=2.e-6)
    np.testing.assert_allclose(result.image.brightness_temperature[...,1],ref["brightness"],atol=2.e-4,rtol=0)


# 检查土壤导热率变化通过时间推进传至热图像。
def test_soil_conductivity_gradient_through_two_nodes_and_thermal_image():
    prepared = prepare_voxel_eb_project(CASE/"seproject.json")
    # 将各步温度与单像素亮温拼成求导向量。
    def observables(conductivity):
        group, = prepared.groups
        result = run_voxel_eb_project(prepared._replace(groups=(group._replace(conductivity=conductivity),)))
        temperatures = jnp.concatenate([step.temperature[0][0] for step in result.march.steps])
        return jnp.r_[temperatures,result.image.brightness_temperature[0,0,1]]
    k = jnp.asarray(1.55)
    jac = jax.jit(lambda x: jax.jvp(observables,(x,),(jnp.ones_like(x),))[1])(k)
    # 按求导向量顺序提取原生扰动记录。
    def fields(name):
        rows = REFERENCE["perturbed"][name]
        return np.r_[rows[0][:2],rows[1][:2],rows[1][2]]
    lower,upper = REFERENCE["conductivity_values"]
    fd = (fields("plus")-fields("minus"))/(upper-lower)
    np.testing.assert_allclose(jac,fd,atol=.0015,rtol=.002)
