"""Voxel leaf material preparation and projection against the engine host and GPU-shared header."""
import ctypes
import os
from pathlib import Path
import re
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from streamjax.geometry.leaf_angle import leaf_angle, voxel_diffuse_projection, voxel_leaf_metadata, voxel_projection


# 编译原生叶倾角投影参照。
@pytest.fixture(scope="module")
def native(tmp_path_factory):
    shared = Path(__file__).resolve().parents[4] / "models/engine/shared"
    host = (shared / "histream/compo.cpp").read_text(encoding="utf-8")
    prepare = re.search(r"^Canopy withLeafAngles\(.*?^\}", host, re.M | re.S).group()
    code = """
    #include "lidf_common.h"
    #include <iostream>
    #include <string>
    struct Canopy {int structureType, lidfValid; float LIDFa,LIDFb,G,lidf[13],diffuseG[32];};
    """ + prepare + """
    extern "C" void compare(int structure,const float* p,float* out){
        Canopy c{}; c.structureType=structure; c.LIDFa=p[0]; c.LIDFb=p[1]; c.G=p[2];
        c=withLeafAngles(c,"probe");
        out[0]=c.G; out[1]=c.lidfValid;
        for(int i=0;i<13;++i) out[2+i]=c.lidf[i];
        for(int i=0;i<32;++i) out[15+i]=c.diffuseG[i];
        for(int i=0;i<2;++i) {
            float mu=std::cos(p[3+i]*lidf::LIDF_PI/180.f);
            out[47+i]=c.lidfValid ? lidf::lidfProjection(c.lidf,mu) : c.G;
        }
    }"""
    folder = tmp_path_factory.mktemp("voxel-leaf-angle")
    source, binary = folder / "angle.cpp", folder / "angle.so"
    source.write_text(code, encoding="utf-8")
    subprocess.run([os.environ.get("CXX","c++"), "-std=c++17","-O2","-fPIC","-shared",
                    "-I", str(shared/"shader/histream"), str(source), "-o", str(binary)], check=True)
    compare = ctypes.CDLL(str(binary)).compare
    vector = np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS")
    compare.argtypes = [ctypes.c_int,vector,vector]
    compare.restype = None
    # 读取原生叶倾角结果并统一浮点精度。
    def run(p, structure):
        out = np.empty(49, dtype=np.float32)
        compare(structure,np.ascontiguousarray(p,dtype=np.float32),out)
        return out.astype(float)
    return run


# 组合叶倾角分布、投影系数和方向采样。
def geometry(p, structure):
    a,b,g,sun,view = p
    leaf = voxel_leaf_metadata(a,b,g,structure_type=structure)
    kwargs = dict(lidf=leaf.lidf, constant_g=leaf.constant_g, lidf_valid=leaf.lidf_valid)
    polar = leaf_angle(sun,view,0.,variant="ve",**kwargs)
    return jnp.r_[leaf.constant_g,leaf.lidf_valid,leaf.lidf,leaf.diffuse_g,jnp.stack(polar)]


# 核查投影频率、方向表及其参数灵敏度。
def test_projection_frequencies_tables_and_derivatives(native):
    with jax.experimental.enable_x64():
        run = jax.jit(geometry)
        for a,b,structure in [(.35,-.23,0),(-.5,.15,0),(1.5,0.,0),(.8,.7,0),(0.,0.,0),(.4,.2,1)]:
            p = np.array([a,b,.64,51.,108.])
            np.testing.assert_allclose(run(p,structure), native(p,structure), atol=3e-7, rtol=2e-6)
        p = np.array([.35,-.23,.64,51.,108.])
        leaf = voxel_leaf_metadata(*p[:3])
        d = jnp.deg2rad(p[3])
        kwargs = dict(lidf=leaf.lidf, constant_g=leaf.constant_g, lidf_valid=leaf.lidf_valid)
        np.testing.assert_allclose(voxel_projection(jnp.array([2*jnp.sin(d),2*jnp.cos(d),0.]), **kwargs),
                                   native(p,0)[47], atol=2e-7)
        np.testing.assert_allclose(voxel_diffuse_projection(jnp.arange(64), **kwargs),
                                   np.repeat(native(p,0)[15:47],2), atol=2e-7)
        jac = jax.jacrev(run)(jnp.asarray(p),0)
        steps = np.diag([.001,.001,.001,.04,.04])
        fd = np.column_stack([(native(p+dx,0)-native(p-dx,0))/(2*dx[i]) for i,dx in enumerate(steps)])
        np.testing.assert_allclose(jac,fd,atol=1e-4,rtol=1e-3)
