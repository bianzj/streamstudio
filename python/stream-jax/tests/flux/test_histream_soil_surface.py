"""Native formula and sensitivity checks for HiStream soil and VoxelEB surface gas."""

from hashlib import sha256
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from streamjax.flux.soil_resistance import histream_soil_surface, soil_resistance
from streamjax.flux.surface_state import surface_state


ENGINE = Path(__file__).resolve().parents[4] / "models" / "engine"
SOURCE_HASHES = {
    "shared/physics/facetrtcore.cpp": "70ed9bab53350e2dad740fa711de52b03efbcc34f0859f78e1f9856098028463",
    "voxeleb/shader/evapo.comp": "36ae5bb31a51f69fe86ae55a9412b781d29e9d0632299f65ce95d6ed63699f17",
    "voxeleb/shader/fluid_coupling.glsl": "c4bc34731a145cc0989c537d6422e3b5b2ad3363ea6e96ea532841cdfb37b168",
}
SOIL_CASES = np.array([
    [.35, .25, 150.], [.16, .25, 250.], [.025, .25, 250.], [.03, .24, 180.],
    [-1., .25, 250.], [-.2, .02, 175.], [.0007, .0005, 300.], [0., .15, 130.],
])
GAS_CASES = np.array([
    [10., 32., 390., 280., 120., 180.],
    [24., 18., 401., 425., 90., 120.],
    [10., 10., 380., 380., 120., 230.],
    [16., 33., 408., np.nan, 70., 160.],
    [17., 29., 405., 240., 90., np.inf],
    [18., 26., 405., np.nan, 90., np.nan],
    [12., np.nan, 415., np.nan, 90., np.nan],
])


# 校验原生公式版本并在用例内启用双精度。
@pytest.fixture(scope="module", autouse=True)
def verified_sources_and_x64():
    for name, expected in SOURCE_HASHES.items():
        path = ENGINE / name
        assert sha256(path.read_bytes()).hexdigest() == expected, f"Review native formula sources: {path}"
    with jax.experimental.enable_x64():
        yield


# 构造土壤阻抗、含水量及附加量参照。
def _native_soil(points, scale):
    # 2026-12-08 公式统一（规范 §1.14）：缺省 Sellers rss = exp(8.206 − 4.255·θ/θs)，θs = 0.45（材质 Satwater 缺省），
    # θ 为局部（体素）或材质含水量；θ < 0.03 时 LE = 0 的干土截断已删除（dry 恒为 False）。
    local, ref, fixed = np.asarray(points, dtype=np.float64).T
    moisture = np.where(local < 0, ref, local) if scale else ref
    resistance = np.exp(8.206 - 4.255 * np.clip(moisture / .45, 0.0, 1.0))
    return np.stack((resistance, moisture, np.zeros_like(moisture)), axis=-1)


# 给出叶面水汽压与 CO₂ 浓度参照。
def _native_gas(points):
    # evapo.comp uses face-level ra/rss and separate dirty-state fallbacks
    # for water vapor and intercellular carbon dioxide.
    ea, ei, ca, ci, raa, rss = np.asarray(points, dtype=np.float32).T
    with np.errstate(invalid="ignore", divide="ignore"):
        es = np.where(np.isfinite(rss), ea + (ei - ea) * raa / (raa + rss), ea)
        cs = np.where(np.isfinite(ci), ca - (ca - ci) * raa / (raa + rss), ca)
    return np.stack((es, cs), axis=-1)


# 将土壤计算结果整理为同序向量。
def _soil(point, scale):
    local, reference, value = point
    # FacetEB moisture here is the provided material moisture; there is no
    # local-voxel override in this branch.
    if not scale:
        local = -1.
    result = histream_soil_surface(local, reference, value, scale=scale)
    return jnp.stack(result)


# 堆叠叶面气体状态供求导。
def _gas(point):
    return jnp.stack(surface_state(*point))


# 比较编译后的前向与反向雅可比。
def _gradient_report(fn, point):
    offsets = np.diag(1e-5 * np.maximum(np.abs(point), .001))
    batch = jax.jit(jax.vmap(fn))
    finite = ((np.asarray(batch(point + offsets)) - np.asarray(batch(point - offsets)))
              / (2 * offsets.diagonal()[:, None])).T
    for method in (jax.jacfwd, jax.jacrev):
        actual = jax.jit(method(fn))(point)
        np.testing.assert_allclose(actual, finite, rtol=1e-5, atol=5e-8)
        print(f"{method.__name__} maximum absolute AD vs FD {np.max(np.abs(actual - finite)):.3e}")


# 核实 Sellers 公式不额外截断干土阻抗。
@pytest.mark.parametrize("scale", [False, True], ids=["facet-material", "voxel-local"])
def test_soil_resistance_sellers_without_dry_cutoff(scale):
    expected = _native_soil(SOIL_CASES, scale)
    actual = np.asarray(jax.jit(jax.vmap(lambda p: _soil(p, scale)))(SOIL_CASES))
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    local, ref, fixed = SOIL_CASES.T
    tracked = soil_resistance(local if scale else actual[:, 1], reference_moisture=ref, fixed_resistance=fixed,
                              variant="hs" if scale else "fe")
    np.testing.assert_allclose(tracked, actual[:, 0], rtol=1e-13, atol=0)   # jit vs eager exp: last-ulp only
    print(f"scale={scale} resistance max relative error {np.max(np.abs(actual[:, 0] - expected[:, 0]) / expected[:, 0]):.3e}")


# 覆盖 Sellers 和回退路径的局部导数。
@pytest.mark.parametrize("point", SOIL_CASES[[0, 1, 2, 4, 6]])
def test_local_soil_derivatives_in_sellers_and_fallback_branches(point):
    _gradient_report(lambda p: _soil(p, True), point)
    _gradient_report(lambda p: _soil(p, False), point)


# 检查正常和缺测输入下的叶面气体结果。
def test_leaf_surface_gas_matches_native_in_physical_and_missing_states():
    actual = np.asarray(jax.jit(jax.vmap(_gas))(GAS_CASES))
    expected = _native_gas(GAS_CASES)
    np.testing.assert_allclose(actual, expected, rtol=4e-7, atol=1e-8)
    assert np.isfinite(actual).all()
    print(f"gas maximum native difference [hPa, ppm] {np.max(np.abs(actual - expected), axis=0)}")


# 核对气体状态对局地输入的灵敏度。
@pytest.mark.parametrize("point", GAS_CASES[:3])
def test_leaf_surface_gas_local_derivatives(point):
    _gradient_report(_gas, point)
