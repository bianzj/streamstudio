"""VoxelEB soil inertia and its paired sunlit/shaded history on the CPU."""

from hashlib import sha256
import os
from pathlib import Path
import re
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from streamjax.storage.soil import inertia, memory_modes, storage_coefficient
from streamjax.storage.voxel_history import VoxelHistory, commit_history, initialize_history, prepare_history


ENGINE = Path(__file__).resolve().parents[4] / "models" / "engine"
NATIVE_SOURCES = {
    "shared/shader/histream/functions.glsl": "2d8f8f967b54aaa9fa9dfb9771677de5709742ffc505dd2743a2c314ab83a7ba",
    "shared/shader/histream/global.glsl": "d94d8340df2abfedeea85376a03ffe82e0986f8c2c3023b7783f49bf29fa6bdd",
    "voxeleb/shader/evapo.comp": "36ae5bb31a51f69fe86ae55a9412b781d29e9d0632299f65ce95d6ed63699f17",
    "voxeleb/shader/budget.comp": "cbee61e9765fbef3c2b9f36a78b2da66b3a7327b2bf2465531beeeaf665cd403",
    "voxeleb/shader/updateTp.comp": "44a9c266aadceb021df971d3b03bf5a20fe52b6fddb558a79c09a6137870530d",
}
NATIVE_DRIVER = r"""
struct vec2 {
    float x, y;
    vec2() = default;
    vec2(float x, float y) : x(x), y(y) {}
    explicit vec2(float value) : x(value), y(value) {}
};
vec2 operator*(float coefficient, vec2 value) {
    return vec2(coefficient * value.x, coefficient * value.y);
}
vec2 operator+(vec2 a, vec2 b) { return vec2(a.x + b.x, a.y + b.y); }
@FUNCTIONS@

struct Record { float sunlit, shaded, solarFraction; };
struct Soil { float cs, rhos, lambdas; int inertiaHistory; };
struct Probe {
    static constexpr unsigned bufferId = 0, TlastId = 0, bioId = 0;
    Record voxelTlasts[TLASTNUM], voxelTempes[1];
    struct { float solar; } voxelDirs[1];
    vec2 soilMemories[SOIL_MEMORY_MODES];
    Soil soilSets[1];
    struct { struct { float dtime; } meteo; } ubom;

    float flux(float Tc, int issunlit) const {
        float dtime = ubom.meteo.dtime;
        float dtime_[TLASTNUM];
        @LAGS@
        float Gst = 0, GAM = 0, ssum = 0;
        @FLUX@
        return Gst;
    }
    float slope() const {
        float storageDerivative;
        @SLOPE@
        return storageDerivative;
    }
    void commit(float Ta) {
        float dtime = ubom.meteo.dtime;
        @COMMIT@
    }
    void commit_water() { @WATER@ }
};

bool read_scalar(float& value) {
    std::string token;
    if (!(std::cin >> token)) return false;
    value = static_cast<float>(std::stod(token));
    return true;
}

int compare(const std::string& mode) {
    Probe p{};
    float& dt = p.ubom.meteo.dtime;
    auto& surface = p.voxelTempes[0];
    auto& soil = p.soilSets[0];
    float Ta;
    while (std::cin >> dt >> soil.cs >> soil.rhos >> soil.lambdas >> soil.inertiaHistory
                    >> surface.solarFraction >> p.voxelDirs[0].solar >> Ta) {
        if (!read_scalar(surface.sunlit) || !read_scalar(surface.shaded)) return 3;
        for (auto& record : p.voxelTlasts) {
            if (!read_scalar(record.sunlit) || !read_scalar(record.shaded)) return 4;
            record.sunlit -= 273.15;
            record.shaded -= 273.15;
        }
        for (auto& memory : p.soilMemories)
            if (!(std::cin >> memory.x >> memory.y)) return 5;
        if (mode == "inertia") {
            std::cout << p.flux(surface.sunlit, 1) << ' ' << p.flux(surface.shaded, 0) << ' ' << p.slope();
            for (int j = 0; j < SOIL_MEMORY_MODES; ++j) {
                float weight, decay;
                soilMemoryMode(j, dt, weight, decay);
                std::cout << ' ' << weight << ' ' << decay;
            }
        } else {
            if (mode == "water") p.commit_water();
            else if (mode == "history") p.commit(Ta - 273.15);
            else return 6;
            std::cout << surface.sunlit << ' ' << surface.shaded << ' ' << surface.solarFraction;
            for (const auto& record : p.voxelTlasts)
                std::cout << ' ' << (record.sunlit + 273.15) << ' ' << (record.shaded + 273.15);
            if (soil.inertiaHistory == 1)
                for (const auto& memory : p.soilMemories)
                    std::cout << ' ' << memory.x << ' ' << memory.y;
        }
        std::cout << '\n';
    }
    return std::cin.eof() ? 0 : 7;
}
"""


# 将体元热历史着色器片段嵌入 CPU 参照驱动。
def _native_driver():
    sources = {}
    for path, digest in NATIVE_SOURCES.items():
        raw = (ENGINE / path).read_bytes()
        assert sha256(raw).hexdigest() == digest, f"Recheck VoxelEB history excerpts from {path}"
        sources[Path(path).name] = raw.decode("utf-8").replace("\r\n", "\n")
    functions = []
    for name in ("thermal_inertial", "sunlitStateTransfer", "soilMemoryMode"):
        function = re.search(rf"^(?:float|void|vec2) {name}\([^)]*\)\s*\{{.*?^\}}",
                             sources["functions.glsl"], re.M | re.S).group()
        functions.append(function.replace("out float ", "float& "))
    constants = re.findall(r"^#define (?:PI|TLASTNUM|SOIL_MEMORY_MODES|TMIN_THRESHOLD|TMAX_THRESHOLD) [^\n/]+",
                           sources["global.glsl"], re.M)
    assert len(constants) == 5
    evapo, budget, commit = (sources[name] for name in ("evapo.comp", "budget.comp", "updateTp.comp"))
    excerpts = {
        "FUNCTIONS": "\n".join(functions),
        "LAGS": re.search(r"for\(int i=0;i<TLASTNUM;i\+\+\) dtime_\[i\] = dtime\*\(i\+1\);", evapo).group(),
        "FLUX": evapo[evapo.index("float cs = soilSets[bioId].cs;"):evapo.index("}else{\n                // 其余 method")],
        "SLOPE": re.search(r"float inertia = thermal_inertial\(.*?storageDerivative = .*?;", budget, re.S).group(),
        "COMMIT": commit[commit.index("float storedSolar ="):commit.index("\n        }\n        // 步骤 5")],
        "WATER": commit[commit.index("for(int i = TLASTNUM - 1;"):commit.index("\n            return;\n        }\n\n        // 步骤 3")],
    }
    code = NATIVE_DRIVER
    for name, excerpt in excerpts.items():
        code = code.replace(f"@{name}@", excerpt)
    code = "\n".join(constants) + "\n" + code
    float32 = re.sub(r"(?<![\w.])(\d+\.\d+(?:e[+-]?\d+)?)(?![\w.])", r"\1f", code)
    # The GLSL pi literal is rounded to float32 before use in the shader.
    float64 = re.sub(r"\bfloat\b", "double", code)
    float64 = re.sub(r"^#define PI [^\n]+", "#define PI 3.1415927410125732", float64, flags=re.M)
    print("GLSL slice SHA-256", sha256("\n".join(excerpts.values()).encode()).hexdigest())
    undefs = "\n".join("#undef " + line.split()[1] for line in constants)
    return ("#include <algorithm>\n#include <cmath>\n#include <iomanip>\n#include <iostream>\n#include <string>\n"
            "using std::abs; using std::clamp; using std::exp; using std::isnan; using std::isinf;\n"
            "using std::log; using std::max; using std::sqrt; using uint = unsigned;\n"
            f"namespace f32 {{\n{float32}\n}}\n{undefs}\nnamespace f64 {{\n{float64}\n}}\n"
            "int main(int argc, char** argv) {\n"
            "    if (argc != 3) return 1;\n    std::cout << std::setprecision(17);\n"
            "    return std::string(argv[1]) == \"32\" ? f32::compare(argv[2]) : f64::compare(argv[2]);\n}\n")


# 编译历史推进参照并返回比较接口。
@pytest.fixture(scope="module")
def native(tmp_path_factory):
    path = tmp_path_factory.mktemp("voxel-native-inertia-history")
    source, binary = path / "probe.cpp", path / "probe"
    source.write_text(_native_driver(), encoding="utf-8")
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-ffp-contract=off",
                    str(source), "-o", str(binary)], check=True)

    # 解析按样本排列的原生输出。
    def compare(bits, mode, points, full):
        # The driver layout places the static history selector after material parameters.
        rows = (np.r_[row[:4], int(full), row[4:]] for row in np.atleast_2d(points))
        data = "".join(" ".join(format(x, ".17g") for x in row) + "\n" for row in rows)
        result = subprocess.run([str(binary), str(bits), mode], input=data, text=True,
                                capture_output=True, check=True)
        return np.loadtxt(result.stdout.splitlines(), ndmin=2)

    return compare


# 将双精度设置限制在当前测试内。
@pytest.fixture(autouse=True)
def double_precision():
    with jax.experimental.enable_x64():
        yield


# dt, soil specific heat, density, conductivity, old and new sunlit fractions,
# air temperature, candidate state temperatures, eight paired samples, twelve paired modes.
RECORDS = np.stack((304. + 2. * np.cos(np.arange(8)), 291. + 3. * np.sin(np.arange(8))), axis=-1)
MEMORY = np.stack((np.linspace(-8., 4., 12), np.linspace(3., -.8, 12)), axis=-1)


# 拼接热物性、日照比例、双状态记录及记忆项。
def _point(dt, old_fraction, new_fraction):
    return np.r_[dt, 845., 1460., 1.25, old_fraction, new_fraction, 296., 311.5, 287.,
                 RECORDS.ravel(), MEMORY.ravel()]


# 把扁平输入恢复为体元历史和当前温度。
def _state(params, full):
    temperature = params[7:9]
    records = params[9:25].reshape(8, 2).T
    memory = params[25:].reshape(12, 2).T if full else None
    return VoxelHistory(records[..., 0], params[4], records, memory), temperature


# 按土壤方法一准备当前步储热。
def _prepare(state, params):
    dt, heat, density, conductivity, _, fraction = params[:6]
    return prepare_history(state, fraction, dt, material="soil", soil_method=1,
                           specific_heat=heat, density=density, conductivity=conductivity)


# 收集热通量、更新斜率和各模态权重与衰减率。
def _inertia_model(params, full, transfer):
    dt, heat, density, conductivity = params[:4]
    state, surface = _state(params, full)
    modes = memory_modes(dt, variant="ve")
    if transfer:
        response = _prepare(state, params).storage(surface)
        flux, slope = response.flux, response.slope[0]
    else:
        flux, slope, _ = inertia(surface, state.records, state.memory, heat, density, conductivity, dt,
                                 modes=modes, variant="ve")
    return jnp.r_[flux, slope, jnp.stack((modes.weight, modes.decay), axis=-1).ravel()]


# 核对完整及截断历史的通量、斜率和模态。
@pytest.mark.parametrize("full", [False, True], ids=["truncated", "full"])
def test_inertia_flux_budget_slope_and_modes_against_shader(native, full):
    points = np.stack([_point(.25, -.1, .4), _point(1., .58, .58), _point(5., .2, .8),
                       _point(900., .73, .19), _point(3600., .8, 1.2), _point(7200., .31, -.2)])
    model = jax.jit(jax.vmap(lambda x: _inertia_model(x, full, True)))
    actual = np.asarray(model(points))
    reference64 = native(64, "inertia", points, full)
    reference32 = native(32, "inertia", points, full)
    np.testing.assert_allclose(actual[:, :3], reference64[:, :3], rtol=2e-9, atol=1e-8)
    np.testing.assert_allclose(actual[:, 3:], reference64[:, 3:], rtol=5e-10, atol=1e-12)
    np.testing.assert_allclose(actual[:, :3], reference32[:, :3], rtol=2e-5, atol=.011)
    np.testing.assert_allclose(actual[:, 3:], reference32[:, 3:], rtol=3e-5, atol=2e-7)
    for index in (0, 1):
        standalone = _inertia_model(points[index], full, False)
        np.testing.assert_allclose(standalone, actual[index], rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(storage_coefficient(*points[0, [1, 2, 3, 0]], variant="ve"), actual[0, 2], rtol=1e-12)
    print(f"inertia full={full}, maximum flux/slope difference f32={np.max(abs(actual[:, :3]-reference32[:, :3])):.3e}, "
          f"f64={np.max(abs(actual[:, :3]-reference64[:, :3])):.3e} W m-2 or W m-2 K-1")


# 通过批量对称扰动构造中心差分。
def _centered(function, point):
    steps = 1e-5 * np.maximum(np.abs(point), .01)
    offsets = np.diag(steps)
    return ((function(point + offsets) - function(point - offsets)) / (2 * steps[:, None])).T


# 用着色器参照扰动检查热惯量灵敏度。
@pytest.mark.parametrize("full", [False, True], ids=["truncated", "full"])
@pytest.mark.parametrize("dt", [.25, 900.], ids=["below-budget-dt-floor", "above-budget-dt-floor"])
def test_inertia_gradients_against_shader_centered_difference(native, dt, full):
    point = _point(dt, .24, .67)
    model = lambda x: _inertia_model(x, full, True)
    centered_native = _centered(lambda x: native(64, "inertia", x, full), point)
    for ad in (jax.jacfwd, jax.jacrev):
        actual = np.asarray(jax.jit(ad(model))(point))
        np.testing.assert_allclose(actual, centered_native, rtol=6e-6, atol=3e-7)
        assert np.all(actual[:2, 0] != 0.)
        assert bool(actual[2, 0] == 0.) == (dt < 1.)
        assert bool(np.any(actual[:2, 25:] != 0.)) == full
        print(f"inertia {ad.__name__} full={full}, dt={dt:g}, "
              f"max scaled |AD - native FD| {np.max(abs(actual-centered_native)/np.maximum(1., abs(centered_native))):.3e}")


# 按是否启用记忆打包提交后的记录。
def _history_model(params, full, material="soil"):
    state, surface = _state(params, full)
    if material == "soil":
        prepared = _prepare(state, params)
    else:
        prepared = prepare_history(state, params[5], params[0], material=material)
    committed = commit_history(prepared, surface, params[6])
    after = jnp.r_[committed.temperature, committed.sunlit_fraction, committed.records.T.ravel()]
    return after if committed.memory is None else jnp.r_[after, committed.memory.T.ravel()]


# 核对历史提交、受光转移及异常值回退。
@pytest.mark.parametrize("full", [False, True], ids=["truncated", "full"])
def test_inertia_history_commit_transfer_and_fallback_against_shader(native, full):
    points = np.stack([_point(.25, -.1, .32), _point(1., .58, .58), _point(5., .2, .8),
                       _point(900., .73, .19), _point(3600., .8, 1.2), _point(7200., .31, -.2),
                       _point(1200., .1, .7), _point(1800., .9, .2)])
    points[-2, [7, 8, 12]] = [np.nan, 391., np.inf]
    # Corrupt the departing explicit sample to verify sanitation precedes the mode update.
    points[-1, [8, 24]] = [173., np.nan]
    expected64 = native(64, "history", points, full)
    expected32 = native(32, "history", points, full)
    actual = np.asarray(jax.jit(jax.vmap(lambda x: _history_model(x, full)))(points))
    np.testing.assert_allclose(actual, expected64, rtol=2e-12, atol=3e-12)
    np.testing.assert_allclose(actual, expected32, rtol=1e-6, atol=7e-5)
    np.testing.assert_array_equal(actual[-2:, 3:5], points[-2:, 6, None] + [2., 1.])
    np.testing.assert_array_equal(actual[-2, 7:9], np.full(2, points[-2, 6]))
    finite = np.isfinite(expected32)
    print(f"history full={full}, max float32 difference {np.max(abs(actual[finite]-expected32[finite])):.3e} K or fraction")


# 验证提交历史对输入的雅可比。
@pytest.mark.parametrize("full", [False, True], ids=["truncated", "full"])
def test_history_commit_gradients_against_shader_centered_difference(native, full):
    point = _point(900., .81, .29)
    model = lambda x: _history_model(x, full)
    expected = _centered(lambda x: native(64, "history", x, full), point)
    for ad in (jax.jacfwd, jax.jacrev):
        actual = np.asarray(jax.jit(ad(model))(point))
        np.testing.assert_allclose(actual, expected, rtol=5e-7, atol=5e-8)
        print(f"history {ad.__name__} full={full}, max |AD - native FD| {np.max(abs(actual-expected)):.3e}")


# 水面按等权温度提交并同步移动两个状态的记录。
def test_water_history_commits_equal_weight_temperature_and_shifts_both_states(native):
    points = np.stack([_point(.25, -.1, .32), _point(900., .73, .19)])
    model = lambda x: _history_model(x, False, material="water")
    actual = np.asarray(jax.jit(jax.vmap(model))(points))
    expected64 = native(64, "water", points, False)
    np.testing.assert_allclose(actual, expected64, rtol=0., atol=1e-12)
    np.testing.assert_allclose(actual, native(32, "water", points, False), rtol=0., atol=3.1e-5)
    np.testing.assert_array_equal(actual[:, :2], actual[:, 3:5])
    np.testing.assert_array_equal(actual[:, 2], points[:, 4])
    expected_gradient = _centered(lambda x: native(64, "water", x, False), points[0])
    for ad in (jax.jacfwd, jax.jacrev):
        np.testing.assert_allclose(ad(model)(points[0]), expected_gradient, rtol=0., atol=3e-8)


# 检查脉冲移出显式窗口后仍由完整记忆保留。
def test_pulse_crosses_explicit_window_into_full_memory(native):
    baseline = np.array([294., 288.])
    temperature = np.tile(baseline, (18, 1))
    temperature[0, :] += [15., 4.]
    settings = _point(900., .42, .42)[:7]

    # 沿试验温度序列逐步计算通量。
    def model(trial_series, full):
        # 将当前温度提交到历史并保留该步通量。
        def step(state, trial):
            prepared = _prepare(state, settings)
            response = prepared.storage(trial)
            return commit_history(prepared, trial), response.flux

        state = initialize_history(baseline, .42, full_history=full)
        return jax.lax.scan(step, state, trial_series)[1]

    # 按推进顺序收集原生通量时间序列。
    def native_series(trial_series, full):
        records = np.tile(baseline, 8)
        memory = np.zeros(24)
        flux = []
        for trial in trial_series:
            point = np.r_[settings, trial, records, memory]
            flux.append(native(64, "inertia", point, full)[0, :2])
            state = native(64, "history", point, full)[0]
            records = state[3:19]
            if full:
                memory = state[19:]
        return np.stack(flux)

    fluxes = []
    for full in (False, True):
        solve = jax.jit(lambda series: model(series, full))
        actual = np.asarray(solve(temperature))
        expected = native_series(temperature, full)
        np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=2e-11)
        fluxes.append(actual)
        step = np.zeros_like(temperature)
        step[0, 0] = .001
        centered = (native_series(temperature + step, full) - native_series(temperature - step, full)) / .002
        gradient = jax.jacfwd(solve)(temperature)[:, :, 0, 0]
        np.testing.assert_allclose(gradient, centered, rtol=2e-8, atol=3e-10)
        print(f"18-node pulse full={full}, max |JAX - native| {np.max(abs(actual-expected)):.3e} W m-2, "
              f"max |AD - native FD| {np.max(abs(gradient-centered)):.3e}")
    truncated, full = fluxes
    np.testing.assert_array_equal(full[:8], truncated[:8])
    assert np.all(full[8, :] != truncated[8, :])
    np.testing.assert_array_equal(truncated[9:, :], 0.)
    assert np.all(full[9:, :] < 0.)
