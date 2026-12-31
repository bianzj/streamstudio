"""Two forcing nodes from the Vulkan FacetEB process and spectral-state records."""
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from streamjax.core.settings import default_settings
from streamjax.io.histream_facet_eb import prepare_facet_eb_project, run_facet_eb_project
from streamjax.solve.facet_coupling import _with_column_resistances
from streamjax.solve.facet_forward import _prepare_node
from streamjax.solve.facet_time_march import initial_facet_state, prepare_facet_node
from streamjax.solve.implicit_jacobian import coupled_implicit_jacobian


# 核对原生两步面元过程及地面对大气交换。
def test_facet_project_two_native_nodes_and_g2a():
    folder = Path(__file__).with_name("faceteb_reference")
    assets = Path(__file__).resolve().parents[4] / "models/engine/resources/shared"
    expected = json.loads((folder/"native.json").read_text())
    with jax.experimental.enable_x64():
        project = prepare_facet_eb_project(folder/"project.json",assets_root=assets,ground_resolution=2,
                                           raster_size=32,sun_raster_size=64,image=True)
        state = None
        settings = default_settings("fe")
        for i,ref in enumerate(expected):
            result = run_facet_eb_project(project,initial_state=state,start=i,stop=i+1,mode="engine")
            step = result.steps[0]
            energy = step.energy.energy
            assert energy.converged
            values = np.asarray(ref["up"])
            fraction = step.thermal_sunlit[:,0]
            # 按受光比例混合第一侧的双状态量。
            def mix(sun,shade):
                return fraction*sun[:,0]+(1-fraction)*shade[:,0]
            np.testing.assert_allclose(energy.temperature[:,:,0],np.broadcast_to(values[9:11,None],(2,8)),atol=8e-5,rtol=0)
            for slot,flux in [(4,'rn'),(5,'h'),(6,'le'),(7,'g')]:
                np.testing.assert_allclose(mix(getattr(energy.sunlit.flux,flux),getattr(energy.shaded.flux,flux)),
                                           values[slot],atol=.006,rtol=0)
            np.testing.assert_allclose(step.shortwave.transfer.radiosity.sum(axis=0)[::2],values[2],atol=2e-4)
            np.testing.assert_allclose(energy.radiation.radiosity[::2],values[3],atol=2e-4)
            # Each window stops on its first check for this black escape boundary.
            np.testing.assert_array_equal(step.shortwave.transfer.iterations,8)
            spectrum = step.spectrum
            brf=spectrum.state_radiance[0,:,0,:]*np.pi/spectrum.reference_irradiance[0]
            np.testing.assert_allclose(brf,np.tile(values[11:13],(8,1)),rtol=3e-5,atol=2e-6)
            np.testing.assert_allclose(spectrum.state_radiance[1,:,0,:],np.tile(values[13:15],(8,1)),
                                       rtol=2e-5,atol=2e-5)
            assert np.all(step.image.mask)
            np.testing.assert_allclose(step.image.brf[...,0],values[11],atol=1e-5)
            np.testing.assert_allclose(step.image.radiance[...,1],values[13],rtol=2e-5)
            # Planck inverse uses CODATA 2018 constants and micrometre radiance.
            tb=14387.768775039338/(10.5*np.log1p(1.19104297239718841e8/(10.5**5*values[13])))
            np.testing.assert_allclose(step.image.brightness_temperature[...,1],tb,atol=5e-4)

            node = project.nodes[i]
            fixed, *_ = _prepare_node(project.scene,node,project.material,project.window_width,None,"engine",None,settings)
            old = initial_facet_state(project.scene.graph,fixed) if state is None else state
            prepared = prepare_facet_node(project.scene.graph,fixed,old)
            b=fixed.boundary
            facets=len(b.facet_column)
            mask=jnp.ones(facets,dtype=bool)
            batches = _with_column_resistances(prepared.batches,b.facet_column,step.energy.stability.aero,mask,mask,b.enabled)
            jac = coupled_implicit_jacobian(project.scene.graph,batches,fixed.sunlit_fraction,fixed.sky,
                                             soil_columns=prepared.soil_columns,mode="engine",
                                             initial_temperature=energy.temperature)
            assert np.all(jac.valid)
            np.testing.assert_allclose(jac.dlog[2:,:,0], np.tile(np.array(ref['dlog'])[:,None,:],(1,8,1)),
                                       rtol=.004,atol=.012)
            state = result.state



# 检查工程传输结果与原生 GPU 面元顺序一致。
@pytest.mark.parametrize("case",["plate","canyon"])
def test_project_transfer_matches_native_gpu_and_facet_order(tmp_path,case):
    folder = Path(__file__).with_name("faceteb_reference")
    project_file = json.loads((folder/"project.json").read_text())
    cfg = project_file["configuration"]
    cfg["objects"]["items"] = [dict(name="plate",type="Building",fileName=str(folder/f"{case}.obj"),
                                    spectralName="plate",materialName="plateShell")]
    cfg["spectra"].append(dict(name="plate",model="custom",reflectance="0.72",transmittance="0.12",
                               refTir=.35,tauTir=.1))
    cfg["materials"].append(dict(name="plateShell",type="Building",energyModel="shell",
                                 params=dict(heatCapacityPerArea=60000)))
    cfg["meteo"]["path"] = str(folder/"meteo.txt")
    if case == "canyon":
        cfg["control"]["urbanAerodynamics"] = dict(buildingHeight=1.1,streetWidth=1.8)
    path = tmp_path/"project.json"
    path.write_text(json.dumps(project_file))
    graph_dir = folder.parents[1]/"radiation/facetrt_reference"
    assets = Path(__file__).resolve().parents[4] / "models/engine/resources/shared"
    with jax.experimental.enable_x64():
        project = prepare_facet_eb_project(path,assets_root=assets,ground_resolution=2,
                                            graph=(graph_dir/"visibility512.csr" if case=="plate" else folder/"canyon_visibility.csr"),
                                            sun_raster_size=512,image=True)
        native_vertices = np.array(json.loads((graph_dir/"native.json").read_text())["vertexPositions"]).reshape(-1,3,3)
        # JAX project and camera use the scene-corner origin. Native FacetEB uses the center.
        if case == "plate":
            np.testing.assert_allclose(project.scene.vertices,native_vertices+[1.,0.,1.],atol=1e-7)
        else:
            roles=project.nodes[0].canyon.role
            assert {1,2,3} <= set(np.asarray(roles))
        result = run_facet_eb_project(project,mode="engine")
        for i,step in enumerate(result.steps):
            np.testing.assert_array_equal(step.shortwave.transfer.iterations,8 if case=="plate" else 16)
            assert int(step.energy.energy.radiation.iterations)==16
            data=np.fromfile(folder/f'{case}_node{i}.f32',dtype='<f4').reshape(-1,2,15)
            np.testing.assert_allclose(step.thermal_sunlit,data[:,:,8],rtol=0,atol=2e-5)
            np.testing.assert_allclose(step.energy.energy.temperature[0],data[:,:,9],rtol=0,atol=1e-4)
            np.testing.assert_allclose(step.shortwave.transfer.radiosity.sum(axis=0).reshape(-1,2),
                                       data[:,:,2],rtol=0,atol=3e-4)
            np.testing.assert_allclose(step.energy.energy.radiation.radiosity.reshape(-1,2),
                                       data[:,:,3],rtol=0,atol=5e-4)
            spectrum = step.spectrum
            np.testing.assert_allclose(spectrum.state_radiance[0]*np.pi/spectrum.reference_irradiance[0],
                                       data[:,:,11:13],rtol=2e-5,atol=4e-5)
            np.testing.assert_allclose(spectrum.state_radiance[1],data[:,:,13:15],rtol=2e-5,atol=4e-5)


# 核实材料扰动可通过工程入口传至光学和热图像。
def test_thermal_and_optical_images_differentiate_through_project():
    folder = Path(__file__).with_name("faceteb_reference")
    assets = Path(__file__).resolve().parents[4] / "models/engine/resources/shared"
    with jax.experimental.enable_x64():
        project = prepare_facet_eb_project(folder/"project.json",assets_root=assets,ground_resolution=1,
                                           raster_size=16,sun_raster_size=16,image=True)
        # 取两个波段的反射因子和亮温均值。
        def observations(scale):
            material=project.material
            image=material.image._replace(reflectance=material.image.reflectance*scale[0])
            material=material._replace(energy_reflectance=material.energy_reflectance*scale[0],image=image)
            node=project.nodes[0]
            soil=node.storage[0]._replace(conductivity=node.storage[0].conductivity*scale[1])
            node=node._replace(storage=(soil,))
            p=project._replace(nodes=(node,),material=material)
            step=run_facet_eb_project(p,mode="exact").steps[0]
            return jnp.stack((step.image.brf[...,0].mean(),step.image.brightness_temperature[...,1].mean()))
        p=jnp.ones(2)
        fn=jax.jit(observations)
        h=.0003
        fd=np.stack([(fn(p+d)-fn(p-d))/(2*h) for d in h*np.eye(2)],axis=1)
        assert fd[0,0]>.25 and abs(fd[1,0])>.1 and abs(fd[1,1])>.1
        np.testing.assert_allclose(jax.jit(jax.jacfwd(observations))(p),fd,rtol=2e-5,atol=2e-7)
        np.testing.assert_allclose(jax.jit(jax.jacrev(observations))(p),fd,rtol=2e-5,atol=2e-7)

