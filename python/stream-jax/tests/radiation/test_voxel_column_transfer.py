"""Prescribed angular cuts through a ground voxel and a homogeneous turbid foliage voxel."""
from pathlib import Path
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from streamjax.core.settings import load
from streamjax.radiation.voxel_eb import VoxelEBLight, VoxelEBOptics, voxel_eb_longwave, voxel_eb_radiation, voxel_eb_shortwave
from streamjax.radiation.voxel_rt import VoxelIllumination, VoxelOptics, VoxelScene, voxel_radiation
from streamjax.radiation.voxel_transport import match_transport, prepare_voxel_transport


WAVE = np.array([400., 575., 700., 875.])
BEAM = np.array([15., 220., 40., 160.])
SKY = np.array([8., 32., 4., 21.])
TRANSMISSION = np.array([[0., 0., 0., 0.], [.02, .07, .09, .39]])
REFLECTION = np.array([[.14, .13, .17, .26], [.08, .13, .19, .44]])
POINT = np.array([1.31, .42, .95, 304.2, 292.4, 327., .89, 1.06])


# 从土壤和叶层体元提取太阳可见性、短波与 PAR。
def column_model(p, lighting, orders=0):
    lad,g,emis,ts,th,sky_lw,beam_gain,albedo_gain = p
    ids = jnp.arange(2).reshape((1,2,1))
    scene = VoxelScene(ids, jnp.zeros(3), jnp.ones(3), lad, ids == 0, ts, th)
    sw = VoxelOptics(REFLECTION * albedo_gain, jnp.asarray(TRANSMISSION), leaf_projection=g)
    optics = VoxelEBOptics(sw, jnp.array([.035, 1.-emis]), jnp.array([.015, 0.]))
    directions = jnp.array([[0.,1.,0.],[0.,-1.,0.]])
    light = VoxelEBLight(directions[0], BEAM*beam_gain, jnp.asarray(SKY), sky_lw)
    if lighting == "thermal":
        return voxel_eb_longwave(scene,optics,light,WAVE,diffuse_directions=directions).ravel()
    sw = voxel_eb_shortwave(scene,optics,light,WAVE,diffuse_directions=directions,scattering_orders=orders,
                            spectral_packet_size=3)
    r = sw.radiation
    return jnp.stack([x.ravel() for x in (sw.solar_visibility,sw.sunlit_fraction,r.direct_shortwave,
                                         r.diffuse_shortwave,r.direct_par,r.diffuse_par)])


# 构造双方向柱模型的独立直散通量参照。
def reference(p, lighting):
    # voxelrad_solar.comp: trace from the solid upper face or from the leaf
    # centre, multiplying leaf Beer transmittance for each crossed segment.
    lad,g,emis,ts,th,sky_lw,beam_gain,albedo_gain = p
    solar = np.exp(-lad * g * np.array([1.,.5]))
    if lighting == "thermal":
        # voxelrad_diffuse_TIR_single.comp: temperature-weighted emission
        # and attenuated sky or solid contribution at the two vertical ordinates.
        black = 5.670374419*(solar*(ts/100.)**4 + (1.-solar)*(th/100.)**4)
        above_ground = black[1]*(1.-solar[0]) + sky_lw*solar[0]
        above_leaf = black[1]*(1.-solar[1]) + sky_lw*solar[1]
        below_leaf = black[1]*(1.-solar[1]) + .985*black[0]*solar[1]
        return np.array([.95*above_ground, emis*(above_leaf+below_leaf)])
    # voxelrad_direct_VNIR.comp: the sunlight conditional direct bands
    # use projected leaf/solid area. The ground sky traverses the full
    # crown, the leaf upper hemisphere traverses half its own cell.
    a = 1.-albedo_gain*REFLECTION-TRANSMISSION
    direct = a*(BEAM*beam_gain)*np.array([[1.],[g]])
    diffuse = a*SKY*solar[:,None]
    photons = np.where(WAVE<=700.,WAVE/119.626565638697,0.)
    return np.stack([solar,solar,direct.sum(axis=1),diffuse.sum(axis=1),direct@photons,diffuse@photons])


# 核对两离散方向下的体元柱通量及梯度。
@pytest.mark.parametrize("lighting", ["shortwave","thermal"])
def test_two_ordinate_column_fluxes_and_gradients(lighting):
    with jax.experimental.enable_x64():
        run = jax.jit(lambda p: column_model(p,lighting))
        for scale in [0., 1., 5.]:
            p = POINT.copy()
            p[0] *= scale
            np.testing.assert_allclose(run(p),reference(p,lighting),atol=1e-8,rtol=1e-9)
        jac = jax.jacfwd(run)(POINT)
        steps = np.diag(1e-5*np.maximum(np.abs(POINT),1.))
        fd = np.stack([(reference(POINT+dx,lighting)-reference(POINT-dx,lighting))/(2.*dx[i])
                       for i,dx in enumerate(steps)],axis=-1)
        np.testing.assert_allclose(jac,fd,atol=1e-7,rtol=1e-7)


# 测试直射路径是否在首个密叶或遮挡体处终止。
def test_solar_ray_stops_at_first_dense_leaf_or_blocker():
    # Starting at the ground face, optical depth 10 is reached on leaving
    # the first leaf. Only a blocker at that same crossing can take priority.
    with jax.experimental.enable_x64():
        ids = jnp.zeros((1,4,1),dtype=jnp.int32)
        # 提取柱底接收格的太阳可见比例。
        def visibility(lad, top):
            y = jnp.arange(4).reshape(ids.shape)
            scene = VoxelScene(ids, jnp.zeros(3), jnp.ones(3), lad, (y==0)|(y==top), 301., 297.)
            optics = VoxelEBOptics(VoxelOptics(jnp.array([[.1]]),jnp.array([[.1]]),leaf_projection=.5), .05)
            directions = jnp.array([[0.,1.,0.],[0.,-1.,0.]])
            light = VoxelEBLight(directions[0], 60., 12., 318.)
            out = voxel_eb_shortwave(scene,optics,light,jnp.array([600.]),scattering_orders=0,
                                     diffuse_directions=directions)
            return out.solar_visibility[0,0,0]
        run = jax.jit(visibility)
        for blocker,expected in [(-1,np.exp(-10.)),(1,0.),(2,0.),(3,np.exp(-10.))]:
            np.testing.assert_allclose(run(20.,blocker),expected,atol=1e-14)
        np.testing.assert_allclose(jax.grad(run)(20.,3),-.5*np.exp(-10.),atol=1e-14)


# 核实首阶响应满足线性叠加且不依赖光谱分包方式。
@pytest.mark.parametrize('orders', [1, 2])
def test_scalar_first_sweep_preserves_superposition_and_spectral_packets(orders):
    ids = np.arange(2, dtype=np.int32).reshape(1, 2, 1)
    d = jnp.array([[0., 1., 0.], [0., -1., 0.]])
    optics = VoxelEBOptics(VoxelOptics(REFLECTION, TRANSMISSION), .04)

    # 返回指定光源和包宽下的散射短波及 PAR。
    def run(lad, direct, diffuse, width):
        scene = VoxelScene(ids, jnp.zeros(3), 1., lad, ids == 0, 300., 295., canopy_lai=2.)
        light = VoxelEBLight(d[0], direct * jnp.asarray(BEAM), diffuse * jnp.asarray(SKY), 312.)
        r = voxel_eb_shortwave(scene, optics, light, WAVE, diffuse_directions=d, scattering_orders=orders,
                               scattering_closure='scalar', spectral_packet_size=width).radiation
        return jnp.stack([r.diffuse_shortwave, r.diffuse_par])

    # 比较联合光源计算与两次独立计算的和。
    def compare(lad):
        return run(lad, 1., 1., 3), run(lad, 1., 0., 4) + run(lad, 0., 1., 4)

    values, tangents = jax.jit(lambda x: jax.jvp(compare, (x,), (jnp.ones_like(x),)))(1.2)
    for a, b in (values, tangents):
        np.testing.assert_allclose(a, b, rtol=2e-5, atol=2e-5, equal_nan=False)


# 构造重复传输所用的网格、光学和方向样本。
def _transport_fixture():
    ids = np.array([0, 1, -1, 1], dtype=np.int32).reshape(1, 4, 1)
    scene = VoxelScene(ids, np.zeros(3), 1., 1., ids == 0, 302., 292., leaf_midplanes=ids == 1)
    optics = VoxelEBOptics(VoxelOptics(REFLECTION, TRANSMISSION), .04)
    d = np.array([[0., 1., 0.], [0., -1., 0.], [.6, .8, 0.]])
    return scene, optics, d


# 逐层改变输入，检查缓存失效与内存上限处理。
def test_transport_plan_invalidates_each_layer_and_honours_budget():
    scene, optics, d = _transport_fixture()
    s = load('ve')
    # 按固定消光条件和额外选项生成计划。
    def build(**kwargs):
        return prepare_voxel_transport(scene, optics, WAVE, diffuse_directions=d, max_steps=4,
                                       fixed_extinction=True, **kwargs)
    plan = build()
    assert plan.status == 'geometry+depth+longwave'
    assert build(budget_bytes=1).status == 'over-budget'
    assert build(budget_bytes=0).paths is None
    assert build(solar_periodic_traversals=1).paths is None
    geometry = prepare_voxel_transport(scene, optics, WAVE, diffuse_directions=d, max_steps=4)
    assert build(budget_bytes=geometry.nbytes + 16).status == 'geometry'
    # 检查给定场景及角度是否能复用计划。
    def match(scn=scene, opt=optics, angles=d, steps=4):
        return match_transport(plan, scn, opt, WAVE, angles, None, steps, s)
    assert match(scene._replace(temperature_sunlit=310.)) is plan
    assert match(opt=optics._replace(longwave_reflectance=.2)) is plan
    assert match(scene._replace(lad=.5)).paths.depth is None
    assert match(scene._replace(medium_extinction=.2)).longwave is None
    assert match(opt=optics._replace(shortwave=optics.shortwave._replace(leaf_projection=.7))).longwave is None
    assert match(scene._replace(spacing=2.)) is None
    assert match(scene._replace(opaque=~scene.opaque)) is None
    assert match(angles=d[::-1]) is None and match(steps=3) is None
    assert match(opt=optics.shortwave) is None
    scene.material_id[0, 2, 0] = 1
    assert match() is None


# 验证缓存不冻结源项或消光参数的导数。
@pytest.mark.parametrize('closure', ['scalar', 'directional'])
def test_transport_plan_recomputes_sources_and_extinction_gradients(closure):
    scene, optics, d = _transport_fixture()
    plan = prepare_voxel_transport(scene, optics, WAVE, diffuse_directions=d, fixed_extinction=True)
    # 同时收集漫射长波、漫射短波和直射短波。
    def compute(x, table, vary_lad):
        grid = scene._replace(lad=x if vary_lad else scene.lad, temperature_sunlit=295. + x)
        light = VoxelEBLight(jnp.array([.2*x, 1., 0.]), BEAM*x, SKY, 310.+x)
        sw = optics.shortwave._replace(reflectance=jnp.asarray(REFLECTION)*x)
        opt = optics._replace(shortwave=sw, longwave_reflectance=.04*x)
        r = voxel_eb_radiation(grid, opt, light, WAVE, diffuse_directions=d, scattering_orders=1,
                               scattering_closure=closure, transport=table)
        return jnp.stack((r.diffuse_longwave, r.diffuse_shortwave, r.direct_shortwave))
    for vary in (False, True):
        # 用单位方向的 JVP 比较有无传输表时的结果。
        def evaluate(x, table):
            return jax.jvp(lambda v: compute(v, table, vary), (x,), (jnp.ones_like(x),))
        f = jax.jit(evaluate)
        for x in (.7, 1.1):
            actual = f(x, plan)
            expected = f(x, None)
            np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=2e-4, equal_nan=False)


# 检查动态拓扑和反向求导时的计划复用与回退。
def test_rt_transport_plan_reverse_gradient_and_dynamic_topology():
    scene, optics, d = _transport_fixture()
    opt = optics.shortwave
    plan = prepare_voxel_transport(scene, opt, WAVE, diffuse_directions=d, fixed_extinction=True)
    light = VoxelIllumination(d[0], BEAM, SKY)
    # 在给定网格及计划下提取两阶散射结果。
    def flux(lad, table, ids=None):
        grid = scene._replace(lad=lad, material_id=scene.material_id if ids is None else ids)
        return voxel_radiation(grid, opt, light, WAVE, diffuse_directions=d,
                               collision_orders=2, transport=table).diffuse_radiance.sum()
    f = jax.jit(jax.value_and_grad(flux))
    for ids in (None, jnp.ones_like(scene.material_id)):
        np.testing.assert_allclose(f(.8, plan, ids), f(.8, None, ids), rtol=2e-5, atol=1e-5, equal_nan=False)


def scattered_reference(p, orders):
    """Two-stream reduction of voxelrad_scattering_VNIR.comp, in native pi*L units.

    An antipodal vertical pair makes the spherical leaf reflection matrix
    diagonal in propagation directions. Transmission couples opposite sides.
    """
    lad,g,_,_,_,_,beam_gain,albedo_gain = p
    gap = np.exp(-.5*lad*g)
    rho_leaf,rho_ground = albedo_gain*REFLECTION[1],albedo_gain*REFLECTION[0]
    tau = TRANSMISSION[1]
    ground_up = gap**2 * SKY
    leaf_up, leaf_down = gap*SKY, np.zeros_like(SKY)
    ground_total,leaf_total = ground_up.copy(),leaf_up.copy()
    for order in range(orders):
        beam = beam_gain*BEAM if order == 0 else np.zeros_like(BEAM)
        ground_source = rho_ground*(2.*ground_up + gap**2*beam)
        # N/4=1/2 for the two discrete directions.
        source_down = tau*(leaf_up+.5*gap*beam)+rho_leaf*leaf_down
        source_up = rho_leaf*(leaf_up+.5*gap*beam)+tau*leaf_down
        ground_up = (1.-gap**2)*source_down
        leaf_up = (1.-gap)*source_down
        leaf_down = (1.-gap)*source_up+gap*ground_source
        ground_total += ground_up
        leaf_total += leaf_up+leaf_down
    absorption = (1.-albedo_gain*REFLECTION-TRANSMISSION)*np.stack([ground_total,leaf_total])
    photons = np.where(WAVE<=700.,WAVE/119.626565638697,0.)
    return np.stack([absorption.sum(axis=1),absorption@photons])


# 按阶次核对定向散射与双流着色器参照。
@pytest.mark.parametrize("orders", [1,3])
def test_directional_scattering_orders_against_two_stream_shader(orders):
    with jax.experimental.enable_x64():
        run = jax.jit(lambda p: column_model(p,"shortwave",orders)[jnp.array([3,5])])
        np.testing.assert_allclose(run(POINT),scattered_reference(POINT,orders),atol=1e-8,rtol=1e-9)
        jac = jax.jacfwd(run)(POINT)
        steps = np.diag(1e-5*np.maximum(np.abs(POINT),1.))
        fd = np.stack([(scattered_reference(POINT+dx,orders)-scattered_reference(POINT-dx,orders))/(2.*dx[i])
                       for i,dx in enumerate(steps)],axis=-1)
        np.testing.assert_allclose(jac,fd,atol=1e-7,rtol=1e-7)


# 从原生方向表解析三元向量。
def native_ordinates():
    path = Path(__file__).resolve().parents[4] / "models/engine/shared/shader/histream/global.glsl"
    block = path.read_text(encoding="utf-8").split("const vec3 DIFFUSE_DIRECTIONS[64] = {")[1].split("};")[0]
    return np.array([[float(v) for v in row.split(",")] for row in re.findall(r"vec3\(([^)]+)\)",block)])


def cross_voxels(origin, direction, ids):
    """Sort exact ray/box-face intersections, independent of the JAX DDA."""
    crossings = [0.]
    for axis in range(3):
        if abs(direction[axis]) > 1e-12:
            distances = (np.arange(ids.shape[axis]+1)-origin[axis])/direction[axis]
            crossings.extend(distances[distances>1e-10])
    times = np.unique(crossings)
    for start,stop in zip(times,times[1:]):
        centre = np.floor(origin+.5*(start+stop)*direction).astype(int)
        if np.any(centre<0) or np.any(centre>=ids.shape):
            break
        yield tuple(centre),stop-start


# 比较三维网格中的斜射透过与漫射交换。
def test_oblique_solar_and_diffuse_exchange_on_3d_grid():
    ids = np.full((3,3,3),-1)
    ids[:,0,:] = 0
    ids[1,1,1],ids[2,1,1],ids[1,2,1],ids[0,2,2] = 1,0,1,1
    density = np.arange(ids.size).reshape(ids.shape)/16+.15
    receiver = (1,0,1)
    position = np.array(receiver)+[.5,1.,.5]
    angles = native_ordinates()
    sun = np.array([.32,.94,-.13])
    sun /= np.linalg.norm(sun)

    # 用太阳方向和加权上半球方向求透过率参照。
    def native(leaf, projection):
        # 由沿途光学厚度计算指数透过率。
        def gap(d):
            depth = 0.
            for cell,length in cross_voxels(position,d,ids):
                if ids[cell] == 0 and cell != receiver:
                    return 0.
                if ids[cell] == 1:
                    depth += projection*leaf*density[cell]*length
            return np.exp(-depth)
        up = angles[angles[:,1]>0.]
        weights = up[:,1]/sum(up[:,1])
        return np.array([gap(sun),sum(w*gap(d/np.linalg.norm(d)) for w,d in zip(weights,up))])

    # 用接收体元的日照份额和归一化散射量检验传输。
    def model(params):
        leaf,g = params
        scene = VoxelScene(jnp.asarray(ids),0.,1.,leaf*density,ids==0,301.,297.)
        sw = VoxelOptics(jnp.full((2,1),.1),jnp.zeros((2,1)),leaf_projection=g)
        optics = VoxelEBOptics(sw,.05)
        light = VoxelEBLight(jnp.asarray(sun),30.,100.,330.)
        r = voxel_eb_shortwave(scene,optics,light,jnp.array([580.]),scattering_orders=0)
        return jnp.stack([r.sunlit_fraction[receiver],r.radiation.diffuse_shortwave[receiver]/90.])

    with jax.experimental.enable_x64():
        p = np.array([.87,.48])
        run = jax.jit(model)
        np.testing.assert_allclose(run(p),native(*p),atol=1e-7,rtol=1e-7)
        fd = np.column_stack([(native(*(p+dx))-native(*(p-dx)))/(2.e-5) for dx in np.eye(2)*1e-5])
        np.testing.assert_allclose(jax.jacrev(run)(p),fd,atol=1e-7,rtol=1e-7)
