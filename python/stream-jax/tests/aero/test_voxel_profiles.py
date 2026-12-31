"""Run the bare, urban-background and canopy resistance expressions from aeresist.comp."""
import ctypes
from hashlib import sha256
import os
from pathlib import Path
import re
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from streamjax.aero.voxel import VoxelAeroOptions, voxel_aerodynamics, voxel_bulk


ENGINE = Path(__file__).resolve().parents[4] / "models/engine"


# 提取着色器剖面公式并改用双精度作参照。
def native_source():
    raw = (ENGINE / "voxeleb/shader/aeresist.comp").read_bytes()
    assert sha256(raw).hexdigest() == "c34ca45127f06addd56880b24863014f2c0d750088b9d9431c90c6fe98717787"
    shader = raw.decode("utf-8").splitlines()
    # 按闭区间行号复制所需公式。
    def source(first, last):
        return "\n".join(shader[first-1:last]) + "\n"

    fluid = (ENGINE / "voxeleb/shader/fluid_coupling.glsl").read_text(encoding="utf-8")
    common = (ENGINE / "shared/shader/histream/global.glsl").read_text(encoding="utf-8")
    constants = re.findall(r"^#define (?:PID2|CD|CD1|CR|CSSOIL|KAPPA|PSICOR)\s+[^/\n]+", common, re.M)
    most = re.search(r"^float mostPsiM\(.*?^\}\s*#else", fluid, re.M | re.S).group().rsplit("#else", 1)[0]
    # Only the geometry inputs and buffer IO are replaced. Compile separate
    # shared objects for the neutral/legacy and VOXELEB_MOST preprocessor paths.
    code = """
    #include <algorithm>
    #include <cmath>
    using namespace std;
    """ + "\n".join(constants) + "\n" + source(98,167) + most + """
    extern "C" void profile(int city, int material, const double* v, double* out){
        constexpr int TYPE_SOIL=1, TYPE_WATER=2;
        int typeId=material;
        struct {struct {double z,u;} meteo;} ubom={{v[0],v[1]}};
        struct {double hc_build,ustar;} aeroConds[1]={{v[6],0.}};
        int aeroId=0;
        double invL=v[5];
    """ + source(270,273) + """
        L = invL==0. ? 0. : 1./invL;
        hcmax=v[2]; laimax=max(v[3],.001); leafwidth=max(v[4],.0001); rbs=10.;
    """ + source(405,411) + """
        double crownWind=u;
        if (city) {
    """ + source(418,448) + """
        } else {
    """ + source(473,497) + source(500,513) + source(518,622) + """
            crownWind=uh;
    """ + source(639,641) + """
            if (material==TYPE_SOIL || material==TYPE_WATER) {
    """ + source(646,656) + """
            } else {
                hctemp=v[7]; laitemp=v[8]; leafwidthtemp=v[9];
                if(hctemp>=hcmax){
    """ + source(698,699) + """
                } else {
    """ + source(713,724) + """
                }
            }
        }
        }
        out[0]=raa; out[1]=ustar; out[2]=z-d; out[3]=crownWind;
    }
    """
    code = re.sub(r"if\(typeId == TYPE_SOIL \|\| typeId == TYPE_WATER\)\s+reportGroundColumn\([^;]+;", "", code)
    return re.sub(r"\bfloat\b", "double", code)


# 编译剖面参照并提供批量调用接口。
@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    folder = tmp_path_factory.mktemp("native-aero-profile")
    src = folder / "profile.cpp"
    src.write_text(native_source(), encoding="utf-8")
    libs = []
    vector = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
    for most in [False, True]:
        output = folder / f"profile{int(most)}.so"
        flags = ["-DVOXELEB_MOST"] if most else []
        subprocess.run([os.environ.get("CXX","c++"), "-std=c++17", "-fPIC", "-shared", "-O2", *flags,
                        str(src), "-o", str(output)], check=True)
        probe = ctypes.CDLL(str(output)).profile
        probe.argtypes = [ctypes.c_int, ctypes.c_int, vector, vector]
        probe.restype = None
        libs.append(probe)

    # 汇总不同剖面的计算结果供逐项比较。
    def run(x, most, city):
        results = []
        for material in [0,1,2]:
            out = np.full(4, np.nan)
            libs[most](city, material, np.ascontiguousarray(x), out)
            results.append(out)
        return np.r_[[v[0] for v in results], results[2][1:]]
    return run


# 仅堆叠剖面返回的前六项。
def profile(x, most, city):
    z, wind, height, lai, width, inverse, build, lower, lower_lai, lower_width = x
    options = VoxelAeroOptions(urban=city, building_height=build, legacy_length=jnp.where(inverse != 0, 1./inverse, 0.),
                               understory_height=lower, understory_lai=lower_lai, understory_leaf_width=lower_width)
    value = voxel_aerodynamics(z, wind, height, lai, width, inverse, most=most, options=options)
    return jnp.stack(value[:6])


# 在多组高度和稳定度下核对各剖面。
@pytest.mark.parametrize("most", [False, True], ids=["legacy","MOST"])
@pytest.mark.parametrize("city,height,lower", [(False, 0., 0.), (True, 0., 0.), (False, 4.2, 5.), (False, 4.2, .8)])
def test_voxel_profiles_against_shader(reference, most, city, height, lower):
    run = jax.jit(lambda x: profile(x, most, city))
    with jax.experimental.enable_x64():
        for z in [5., 15.]:
            for inv in [-.023, 0., .017]:
                x = np.array([z, 2.3, height, 2.8, .028, inv, 3.8, lower, 1.2, .038])
                native = reference(x, most, city)
                np.testing.assert_allclose(run(x), native, atol=1e-9, rtol=1e-10)
                if not height:
                    options = VoxelAeroOptions(urban=city, building_height=x[6], legacy_length=1./inv if inv else 0.)
                    bulk = voxel_bulk(z, x[1], inv, options=options, most=most)
                    np.testing.assert_allclose(bulk, native[[0,3,4]], atol=1e-9, rtol=1e-10)
                if inv == 0.:
                    continue
                # Exclude the discrete bare/canopy geometry selector. Legacy
                # negative bare L triggers the native phstar zero-denominator fallback.
                moving = [0,1,5,6] if not height else [0,1,2,3,4,5,7,8,9]
                fd = []
                for i in moving:
                    dx = np.zeros_like(x)
                    dx[i] = 1e-6 * max(abs(x[i]), 1.)
                    fd.append((reference(x+dx, most, city)-reference(x-dx, most, city))/(2.*dx[i]))
                jac = jax.jacfwd(run)(x)[:,moving]
                np.testing.assert_allclose(jac, np.array(fd).T, atol=1e-6, rtol=1e-6)
