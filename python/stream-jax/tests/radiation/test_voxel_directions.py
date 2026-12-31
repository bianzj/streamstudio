# 对照原生方向旋转、太阳采样及交叉叶面长波传输。
import ctypes
import os
import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from streamjax.geometry.voxel_directions import voxel_dir_rotation
from streamjax.io.histream_voxel_eb import _rotation_shift
from streamjax.radiation.voxel_eb import VoxelEBLight, VoxelEBOptics, voxel_eb_shortwave, voxel_eb_longwave
from streamjax.radiation.voxel_rt import VoxelOptics, VoxelScene


# 准备原生体元方向旋转函数。
@pytest.fixture(scope="module")
def native_rotation(tmp_path_factory):
    twin = (Path(__file__).resolve().parents[4]/"tools/test-diffuse-directions.cpp").read_text(encoding="utf-8")
    code = """#include <cmath>
    #include <cstdint>
    constexpr double kPi=3.14159265358979323846;
    struct Mat3 {double m[3][3];};
    """ + twin[twin.index("struct U3"):twin.index("Mat3 yRotation")] + """
    extern "C" void rotate(int x,int y,int z,int salt,double* matrix){
        Mat3 result=hashedRotation(x,y,z,salt);
        for(int i=0;i<3;++i) for(int j=0;j<3;++j) matrix[3*i+j]=result.m[i][j];
    }"""
    folder = tmp_path_factory.mktemp("native-rotation")
    source,binary = folder/"rotation.cpp",folder/"rotation.so"
    source.write_text(code,encoding="utf-8")
    subprocess.run([os.environ.get("CXX","c++"),"-std=c++17","-shared","-fPIC",str(source),"-o",str(binary)],
                   check=True)
    rotate = ctypes.CDLL(str(binary)).rotate
    rotate.argtypes = [ctypes.c_int]*4+[np.ctypeslib.ndpointer(dtype=np.float64)]
    rotate.restype = None
    # 按指定体元及扰动参数获取旋转结果。
    def run(cell,salt,shift):
        output = np.empty((3,3))
        rotate(*(np.array(cell,dtype=int)>>shift),salt,output)
        return output
    return run


# 检查整数混合、四元数和工程旋转选项。
def test_native_hash_quaternion_and_project_options(native_rotation,monkeypatch):
    monkeypatch.delenv("HISTREAM_VOXEL_DIRROT",raising=False)
    monkeypatch.delenv("HISTREAM_VOXEL_DIRROT_BLOCK",raising=False)
    assert _rotation_shift({}) is None
    ctrl = {"voxelDirectionRotation":"rot","voxelDirectionRotationBlock":7}
    assert _rotation_shift(ctrl)==2
    monkeypatch.setenv("HISTREAM_VOXEL_DIRROT_BLOCK","32")
    assert _rotation_shift(ctrl)==4
    monkeypatch.setenv("HISTREAM_VOXEL_DIRROT","legacy")
    assert _rotation_shift(ctrl) is None
    with jax.experimental.enable_x64():
        for cell,salt,shift in [((0,1,2),0,0),((-3,5,713),5,2),((23,-42,3),1,4)]:
            actual = voxel_dir_rotation(cell,salt,shift,jnp.float64)
            np.testing.assert_allclose(actual,native_rotation(cell,salt,shift),atol=1e-13)


# 比较旋转后的热射线吸收及其参数梯度。
def test_rotated_thermal_ray_and_gradients(native_rotation):
    # A single turbid cell is viewed along an antipodal pair. Native rotated
    # ray lengths from the centre to either cube face are identical.
    direction = np.array([.16,.93,.33])
    direction /= np.linalg.norm(direction)
    face,shift = 0,1
    offset = np.array([5,17,2])
    ray = native_rotation(offset,face,shift)@direction
    distance = .5/max(abs(ray))
    # 用成对方向计算旋转后的体元吸收长波。
    def model(inputs):
        lad,ts,th,sky = inputs
        ids = jnp.zeros((1,1,1),dtype=int)
        scene = VoxelScene(ids,0.,1.,lad,False,ts,th,face_id=face,diffuse_rotation_shift=shift,
                           voxel_index_origin=offset)
        optics = VoxelEBOptics(VoxelOptics(jnp.array([[.2]]),jnp.array([[.16]]),leaf_projection=.5),.07)
        light = VoxelEBLight(jnp.array([0.,1.,0.]),0.,0.,sky)
        return voxel_eb_longwave(scene,optics,light,jnp.array([590.]),
                                 diffuse_directions=jnp.stack([direction,-direction])).squeeze()
    # 按冠层间隙率混合天空与叶片热发射。
    def reference(p):
        lad,ts,th,sky = p
        solar = np.exp(-.25*lad)
        emitted = 5.670374419*(solar*(ts/100.)**4+(1.-solar)*(th/100.)**4)
        gap = np.exp(-.5*lad*distance)
        return .93*(gap*sky+2.*(1.-gap)*emitted)
    with jax.experimental.enable_x64():
        inputs = np.array([1.41,304.,292.,355.])
        np.testing.assert_allclose(jax.jit(model)(inputs),reference(inputs),atol=1e-8)
        fd = [(reference(inputs+dx)-reference(inputs-dx))/(2.*dx[i])
              for i,dx in enumerate(np.eye(4)*1e-4)]
        np.testing.assert_allclose(jax.jit(jax.grad(model))(inputs),fd,atol=1e-6)


# 无指定朝向的建筑应选取日照条件更好的射线。
def test_unoriented_building_uses_best_sun_facing_ray():
    # From the top face the next cell is opaque. The side face opens into air.
    ids = jnp.array([0,0,-1,-1]).reshape((2,2,1))
    building = jnp.zeros_like(ids,dtype=bool).at[0,0,0].set(True)
    optics = VoxelEBOptics(VoxelOptics(jnp.array([[.2]]),jnp.array([[0.]])),.07)
    light = VoxelEBLight(jnp.array([.6,.8,0.]),80.,20.,330.)
    # 提取建筑所在体元的太阳可见性。
    def model(building,normal):
        scene = VoxelScene(ids,0.,1.,0.,ids>=0,300.,297.,normal=normal,face_id=0,building=building)
        out = voxel_eb_shortwave(scene,optics,light,jnp.array([590.]),scattering_orders=0,
                                 diffuse_directions=jnp.array([[0.,1.,0.],[0.,-1.,0.]]))
        return out.solar_visibility[0,0,0]
    run = jax.jit(model)
    assert run(building,jnp.zeros(3))==1.
    assert run(building,jnp.array([0.,1.,0.]))==0.
    assert run(building,jnp.array([1.,0.,0.]))==1.

# 检查交叉面命中和逃向天空的长波贡献。
@pytest.mark.parametrize("ray,sees_leaf_plane", [([0.,1.,0.],True), ([.9,.2,.1],False)])
def test_native_crossed_plane_longwave_hit_and_escape(ray, sees_leaf_plane):
    # The receiver lies directly underneath one OBJ foliage cell. An oblique
    # ray exits across the side before reaching any of its three midplanes.
    ids = jnp.array([0,1]).reshape((1,2,1))
    optics = VoxelEBOptics(VoxelOptics(jnp.zeros((2,1)), jnp.zeros((2,1))), jnp.array([.1,.03]))
    light = VoxelEBLight(jnp.array([0.,1.,0.]), 0., 0., 350.)
    direction = np.asarray(ray) / np.linalg.norm(ray)
    length = min(1. / direction[1], .5 / max(abs(direction[0]),abs(direction[2]),1.e-12))
    # 用两相反方向追踪交叉叶面。
    def forward(x):
        lad, temperature = x
        scene = VoxelScene(ids,0.,1.,jnp.where(ids==1,lad,0.), ids==0, temperature,temperature,
                           face_id=jnp.where(ids==0,5,0),leaf_midplanes=(ids==1))
        return voxel_eb_longwave(scene,optics,light,jnp.array([590.]),
                                 diffuse_directions=jnp.asarray([direction,-direction]))[0,0,0]
    # 按透过率混合天空项和局部发射。
    def expected(x):
        transmission = np.exp(-.5*x[0]*length)
        emission = 5.670374419e-8*x[1]**4 if sees_leaf_plane else 0.
        return .9*(transmission*350.+(1.-transmission)*emission)
    with jax.experimental.enable_x64():
        value=np.array([.83,300.])
        np.testing.assert_allclose(jax.jit(forward)(value),expected(value),atol=1e-8)
        dx=np.eye(2)*1e-4
        fd=[(expected(value+d)-expected(value-d))/(2*d[i]) for i,d in enumerate(dx)]
        np.testing.assert_allclose(jax.jit(jax.grad(forward))(value),fd,atol=1e-7)
