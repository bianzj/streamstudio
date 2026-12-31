"""Compile the scalar VoxelEB shader expressions and its eight-class loop on the CPU."""
import ctypes
import os
from pathlib import Path
import re
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import root

from streamjax.core.settings import load
from streamjax.leaf.photosynthesis import LeafParams, farquhar, voxel_collatz
from streamjax.leaf.sunlit_classes import sunlit_classes
from streamjax.solve.voxel_node import VoxelForcing, VoxelRadiation, VoxelSurface, node_balance


ENGINE = Path(__file__).resolve().parents[4] / "models/engine"
# Leaf T, PAR diffuse/beam, absorbed diffuse/beam, Ta, vapour, p, density,
# aerodynamic resistance, emissivity, canopy depth, CO2, previous rs, O2, Vcmax, stress.
DAY = np.array([303., 145., 660., 748., 260., 297., 17., 978., 1.17, 54.,
                .965, -.36, 416., 183., 209., 61., .91])


# 检查零氧气条件下 C3 净同化对温度的梯度有限。
@pytest.mark.parametrize("variant", ["fe", "ve"])
@pytest.mark.parametrize(("par", "humidity"), [(0., .1), (660., .7)], ids=["dark-zero-ci", "lit-positive-ci"])
def test_farquhar_c3_zero_oxygen_has_finite_temperature_gradient(variant, par, humidity):
    # 仅取零氧环境下 Farquhar 的净同化结果。
    def net(temperature):
        return farquhar(LeafParams(), temperature, par, humidity, 1000., -.5, 400., 1.2,
                        oxygen=0., variant=variant)[1]

    temperature = 300.
    step = .02
    difference = (net(temperature + step) - net(temperature - step)) / (2 * step)
    assert np.isfinite(net(temperature))
    np.testing.assert_allclose(jax.grad(net)(temperature), difference, rtol=2e-3, atol=2e-5, equal_nan=False)


# 比较循环和展开实现对明暗叶类的数值与梯度。
def test_voxel_ci_loop_matches_unrolled_for_lit_and_dark_classes():
    # 提取胞间 CO₂、净同化及气孔阻抗。
    def solve(temperature, unroll):
        settings = load("ve", overrides={"control.ci_loop_unroll": unroll})
        result = voxel_collatz(LeafParams(), temperature, jnp.array([0., 145., 660.]), 17., 978., -.36,
                                416., 1.17, boundary_resistance=27., settings=settings)
        return jnp.stack((result.ci_ppm, result.net, result.resistance))

    for function in (solve, jax.jacfwd(solve)):
        evaluate = jax.jit(function, static_argnums=1)
        np.testing.assert_allclose(evaluate(303., 4), evaluate(303., 0), rtol=2e-5, atol=1e-6, equal_nan=False)


# 将体元生理着色器片段转换为双精度参照。
def _native_kernel():
    shader = (ENGINE / "voxeleb/shader/biochemical.comp").read_text(encoding="utf-8")
    common = (ENGINE / "shared/shader/histream/functions.glsl").read_text(encoding="utf-8")
    names = ["es_fun", "s_fun", "biochemicalFinite", "biochemicalQuadraticRoot", "biochemicalElectronTransport",
             "biochemicalIntercellularCO2", "biochemicalResistance", "Stefen_Boltzmann"]
    functions = [re.search(rf"^(?:float|bool) {name}\([^)]*\)\s*\{{.*?^\}}",
                           common, re.M | re.S).group() for name in names]
    leaf = shader[shader.index("struct LeafParameters"):shader.index("float dampedResistance")]
    classes = shader[shader.index("float startRcw ="):shader.index("voxelHeatFlux[bufferId0].GPPsunlit = gross")]
    # Widen the original scalar shader to double for centered-difference checks.
    kernel = """
    #include <algorithm>
    #include <cmath>
    using namespace std;
    double RHOA;
    constexpr double MAIR=28.96, CP=1004., SIGMASB=5.670374419e-8;
    constexpr int TMIN_THRESHOLD=175,TMAX_THRESHOLD=380;
    double biochemicalMissing(){return NAN;}
    double sign(double x){return (x>0)-(x<0);}
    """ + "\n".join(functions) + "\n" + leaf + """
    extern "C" void probe(int sun, int c4, const double* x, double* out) {
        constexpr int SUNLIT_CLASSES=8, LEAF_TEMPERATURE_STEPS=6;
        double Tclass=x[0],diffusePar=x[1],directPar=x[2],diffuseAbsorbed=x[3],directAbsorbed=x[4];
        double Ta=x[5]-273.15,ea=x[6],raa=max(1.,x[9]),emis=clamp(x[10],0.,1.),Cs=x[12],previousRcw=x[13];
        double eToQ=18./MAIR/x[7];
        RHOA=x[8];
        LeafParameters P={c4 ? 4. : 3.,x[15]*exp(.6396*x[11]),8.,.015,.01,x[16],.2,.3,288.,313.,328.,1,x[14],x[7]};
        if(!sun) {
            LeafState y=ballBerryLeaf(P,Tclass,diffusePar,Cs,ea);
            out[0]=y.gross; out[1]=y.net; out[2]=y.ciPpm; out[3]=y.rcw; out[4]=y.valid;
            return;
        }
        bool valid=true;
    """ + classes + """
            out[0]=gross/n; out[1]=net/n; out[2]=ci/n; out[3]=classRcw; out[4]=1;
        } else { out[4]=0; }
    }
    """
    far = (ENGINE / "voxeleb/shader/biochemical_m12.comp").read_text(encoding="utf-8")
    declarations = far[far.index("float pmax,"):far.index("float rss,hcmax")]
    body = far[far.index("SCOOP = 2862;"):far.index("if(kt == 0)", far.index("bool resultValid ="))]
    kernel += """
    extern "C" void farprobe(int sun, int c4, const double* v, double* out) {
        constexpr double R=8.31;
    """ + declarations + """
        double rss;
        Tc=v[0]; Q=v[1]; p=v[7]*100.; double ppmToBar=p*1e-11;
        cs=v[12]*ppmToBar; RH=clamp(v[6]/es_fun(Tc-273.15),0.,1.);
        O=v[14]*p*1e-8; Vcmo=v[15]*exp(.6396*v[11]); Rdparam=.015;
        leafM=8.; Tyear=25.; NPQs=0.; qLs=1.; beta=.507; stress=v[16];
        Type=c4 ? 4. : 3.; rhoa=v[8]; Mair=MAIR;
    """ + body + """
        out[0]=max(0.,Ag); out[1]=A; out[2]=ciPpm; out[3]=rss; out[4]=resultValid;
    }
    """
    return re.sub(r"\bfloat\b", "double", kernel)


# 编译叶片生理参照并提供调用接口。
@pytest.fixture(scope="module")
def native(tmp_path_factory):
    folder = tmp_path_factory.mktemp("native-voxel-leaf")
    src = folder / "probe.cpp"
    lib = folder / "probe.so"
    src.write_text(_native_kernel(), encoding="utf-8")
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-shared", "-fPIC",
                    "-ffp-contract=off", str(src), "-o", str(lib)], check=True)
    library = ctypes.CDLL(str(lib))
    vector = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
    for probe in [library.probe, library.farprobe]:
        probe.argtypes = [ctypes.c_int, ctypes.c_int, vector, vector]
        probe.restype = None

    # 执行一次原生叶生理计算并解析返回值。
    def run(sun, c4, x):
        result = np.full(5, np.nan)
        probe = library.farprobe if sun == "farquhar" else library.probe
        probe(int(sun is True), c4, np.ascontiguousarray(x, dtype=np.float64), result)
        return result
    return run


# 把光照及光合路径对应的生理输出堆叠为向量。
def physiology(sun, c4, x):
    leaf = LeafParams(c4=c4, temp_corr=1., vcmax25=x[15], stress=x[16])
    if sun == "farquhar":
        tc = x[0] - 273.15
        rh = jnp.clip(x[6] / (6.107 * 10**(7.5*tc/(237.3+tc))), 0., 1.)
        rates = farquhar(leaf, x[0], x[1], rh, x[7], x[11], x[12], x[8], oxygen=x[14], variant="ve")
        return jnp.stack((*rates, jnp.all(jnp.isfinite(jnp.stack(rates)))))
    if sun:
        y = sunlit_classes(leaf, *x[:13], previous_resistance=x[13], oxygen=x[14])
    else:
        y = voxel_collatz(leaf, x[0], x[1], x[6], x[7], x[11], x[12], x[8], oxygen=x[14])
    return jnp.stack(y)


# 将不同输入的叶生理量与编译后的 GLSL 公式比较。
@pytest.mark.parametrize("sun", [False, True, "farquhar"], ids=["collatz", "classes", "farquhar"])
@pytest.mark.parametrize("c4", [False, True], ids=["C3", "C4"])
def test_voxel_leaf_matches_compiled_glsl(native, sun, c4):
    with jax.experimental.enable_x64():
        run = jax.jit(lambda x: physiology(sun, c4, x))
        for changes in [{}, {1: 0., 2: 0.}, {0: 313., 5: 305., 6: 7.}, {6: 45., 13: -1.},
                        {14: 0., 12: 0.}, {9: .25, 16: 0.}, {0: 285., 13: 625001.}]:
            x = DAY.copy()
            for i, v in changes.items():
                x[i] = v
            np.testing.assert_allclose(run(x), native(sun, c4, x), atol=1e-9, rtol=1e-10)
        jac = jax.jacfwd(run)(jnp.asarray(DAY))
        diff = np.column_stack([(native(sun, c4, DAY + step) - native(sun, c4, DAY - step))
                                / (2. * step[i]) for i, step in
                                enumerate(np.diag(1e-6 * np.maximum(1., np.abs(DAY))))])
        np.testing.assert_allclose(jac, diff, atol=1e-6, rtol=1e-6)


def balance_reference(native, x, c4, method, exact):
    """Native physiology linked to the evapo/budget equations at prescribed radiation."""
    seed = np.array([[x[0], x[0]-4.], [300., 300.], [x[6], x[6]], [x[12], x[12]]])

    # 返回更新状态、光合速率及能量收支向量。
    def evaluate(state, iteration, rates=None):
        t, previous, vapor, co2 = state
        if rates is None:
            rates = []
            for i in range(2):
                q = x.copy()
                q[[0, 6, 12, 13]] = [t[i], x[6] if i == 0 and method == 0 else vapor[i], co2[i], previous[i]]
                if method == 1 and i == 0:
                    q[1] += q[2]
                rates.append(native("farquhar" if method else i == 0, c4, q))
            rates = np.array(rates).T
            if method == 0 and iteration > 0 and not exact:
                rates[3] = np.sqrt(previous * rates[3])
        resistance = rates[3]
        tc = t - 273.15
        ei = 6.107 * 10**(7.5*tc/(237.3+tc))
        lam = (2.501 - .002361*tc)*1e6
        exchange = x[8] * lam * 18./28.96/x[7] / (x[9] + 2.*resistance)
        latent = exchange * (ei - x[6])
        sensible = x[8]*1004.*(t-x[5])/x[9]
        rn = x[3] + np.array([x[4], 0.]) - 2.*x[10]*5.670374419*(t/100.)**4
        residual = rn - 2.*(sensible+latent)
        slope = (8.*x[10]*5.670374419e-8*t**3 + 2.*(x[8]*1004./x[9]
                 + exchange * ei*np.log(10.)*7.5*237.3/(237.3+tc)**2))  # 2026-12-08 参数统一：精确 ln10（原 2.3026）
        share = x[9]/(x[9]+2.*resistance)
        next_vapor = x[6]+(ei-x[6])*share
        next_co2 = x[12]+(rates[2]-x[12])*share
        damping = .5 if iteration < 8 else .3 if iteration < 20 else .2
        next_t = np.clip(t+np.clip(damping*residual/np.maximum(1., slope), -5., 5.), 175., 380.)
        return np.stack([next_t,resistance,next_vapor,next_co2]), rates, np.stack([rn,sensible,latent,residual,slope])

    if exact:
        # 拼接能量与气孔、叶面气体的不动点偏差。
        def defect(v):
            state = v.reshape(4, 2)
            updated, _, flux = evaluate(state, 0)
            return np.r_[flux[3], (state[1:] - updated[1:]).ravel()]
        result = root(defect, seed.ravel(), tol=1e-11)
        assert result.success, result.message
        return result.x[:2]
    state, rates = seed, None
    for i in range(50):
        state, rates, flux = evaluate(state, i, rates if i >= 25 else None)
        if i >= 2 and max(abs(flux[3])) <= 2.:
            break
    _, rates, flux = evaluate(state, i+1, rates if i+1 >= 25 else None)
    return i+1, np.vstack([state[0], rates[:4], flux])


# 同时验证植被能量平衡和隐式梯度。
@pytest.mark.parametrize("method", [0, 1])
@pytest.mark.parametrize("c4", [False, True])
def test_vegetation_balance_and_implicit_gradient(native, method, c4):
    # 构造双状态植被初温并按指定模式求节点平衡。
    def solve(x, mode):
        leaf = LeafParams(c4=c4, vcmax25=x[15], stress=x[16], temp_corr=1.)
        surface = VoxelSurface(x[10], leaf=leaf, rel_depth=x[11])
        forcing = VoxelForcing(x[5], x[6], x[7], x[8], x[12], x[9], .6, oxygen=x[14])
        radiation = VoxelRadiation(x[3], x[4], diffuse_par=x[1], direct_par=x[2])
        return node_balance(jnp.array([x[0], x[0]-4.]), surface, forcing, radiation,
                            material="vegetation", leaf_method=method, mode=mode)

    with jax.experimental.enable_x64():
        x = jnp.asarray(DAY)
        engine = jax.jit(lambda p: solve(p, "engine"))(x)
        iterations, expected = balance_reference(native, DAY, c4, method, False)
        assert engine.iterations == iterations
        flux = engine.flux
        np.testing.assert_allclose(jnp.stack([engine.temperature, *engine.photosynthesis[:4], flux.net_radiation,
                                              flux.sensible, flux.latent, flux.residual, flux.response]),
                                   expected, atol=1e-8, rtol=1e-9)
        exact = jax.jit(lambda p: solve(p, "exact"))(x)
        assert exact.converged
        np.testing.assert_allclose(exact.temperature, balance_reference(native, DAY, c4, method, True), atol=1e-8, rtol=0)
        indices = np.array([4, 6, 15])
        forward = lambda p: solve(x.at[indices].set(p), "exact").temperature
        jac = jax.jit(jax.jacrev(forward))(x[indices])
        fd = []
        for i in indices:
            step = np.zeros_like(DAY)
            step[i] = 1e-4
            fd.append((balance_reference(native, DAY+step, c4, method, True) -
                       balance_reference(native, DAY-step, c4, method, True))/(2.*step[i]))
        np.testing.assert_allclose(jac, np.array(fd).T, atol=1e-7, rtol=1e-5)
