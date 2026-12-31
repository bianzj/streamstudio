"""VoxelEB stability and object exchange against pinned GLSL formulas.

2026-12-08 公式统一（规范 §1.1、§1.3、§1.7、§1.8、§1.23）：旧工程（MOST 关）的 legacy ψ 已删除（与 MOST 同为共用库 ψ，
只换 1/L 来源）；Kondo–Ishida 地面自由对流已删除（相应测试删除）；固体改为 DOE-2（平面）/ Churchill–Bernstein（枝干）。
参考式按规范独立写出（不调用 streamjax.physics.unified_exchange）。着色器哈希需在 unify-hs2 改完 VoxelEB 后重新钉住。
"""

from hashlib import sha256
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from streamjax.aero.resistance import forced_object
from streamjax.aero.stability import most
from streamjax.aero.voxel import VoxelAero, VoxelAeroOptions, _inverse_length, _legacy_inverse, voxel_object_resistance
from streamjax.core.settings import default_settings


ENGINE = Path(__file__).resolve().parents[4] / "models/engine"
NATIVE_SOURCES = {
    "shared/shader/histream/global.glsl": "d94d8340df2abfedeea85376a03ffe82e0986f8c2c3023b7783f49bf29fa6bdd",
    "voxeleb/shader/aeresist.comp": "c34ca45127f06addd56880b24863014f2c0d750088b9d9431c90c6fe98717787",
    "voxeleb/shader/budget.comp": "cbee61e9765fbef3c2b9f36a78b2da66b3a7327b2bf2465531beeeaf665cd403",
    "voxeleb/shader/fluid_coupling.glsl": "c4bc34731a145cc0989c537d6422e3b5b2ad3363ea6e96ea532841cdfb37b168",
}
VOXEL_SETTINGS = default_settings("ve")


# 校验体元气动参照公式所锁定的源码版本。
@pytest.fixture(scope="module", autouse=True)
def native_sources():
    for name, digest in NATIVE_SOURCES.items():
        assert sha256((ENGINE / name).read_bytes()).hexdigest() == digest, f"Recheck reference against {name}"


# 将双精度设置限制在用例内。
@pytest.fixture(autouse=True)
def double_precision():
    with jax.experimental.enable_x64():
        yield


# 以对称差分验证前后向雅可比。
def _check_jacobian(function, reference, point, *, atol=1e-9):
    point = np.asarray(point, dtype=float)
    steps = 2e-5 * np.maximum(np.abs(point), 1.0)
    expected = np.stack([
        (reference(point + delta) - reference(point - delta)) / (2.0 * step)
        for delta, step in zip(np.diag(steps), steps)
    ], axis=-1)
    for transform in (jax.jacfwd, jax.jacrev):
        np.testing.assert_allclose(transform(function)(point), expected, rtol=1e-5, atol=atol)


def _native_most(point):
    """fluid_coupling.glsl mostPsiM, mostPsiH and mostPhiH."""
    height, inverse, displacement = point
    zeta = min(max((height - displacement) * inverse, -5.0), 1.0)
    if zeta >= 0.0:
        stable = -5.0 * zeta
        return np.array([stable, stable, 1.0 - stable])
    x = math.pow(1.0 - 16.0 * zeta, 0.25)
    m = 2.0 * math.log((1.0 + x) / 2.0) + math.log((1.0 + x * x) / 2.0) - 2.0 * math.atan(x)
    h = 2.0 * math.log((1.0 + math.sqrt(1.0 - 16.0 * zeta)) / 2.0)
    return np.array([m + math.pi / 2.0, h, 1.0 / math.sqrt(1.0 - 16.0 * zeta)])


# 将高度、逆长度和位移高度传入体元稳定度公式。
def _most(point):
    height, inverse, displacement = point
    return jnp.stack(most(height, inverse, 100.0, displacement, variant="ve"))


# 以着色器公式为准核对单精度稳定度值。
@pytest.mark.parametrize("inverse", [-1.4, -1.0, -0.2, -0.014, 0.0, 0.07, 0.2, 0.37])
def test_voxel_most_matches_shader_values(inverse):
    point = (7.0, inverse, 2.0)
    np.testing.assert_allclose(jax.jit(_most)(jnp.asarray(point, dtype=jnp.float32)),
                               _native_most(point), rtol=1e-5, atol=1e-7)


# 检查体元稳定度自动微分与差分的偏差。
@pytest.mark.parametrize("inverse", [-1.4, -0.25, -0.014, 0.07, 0.37])
def test_voxel_most_ad_matches_centered_difference(inverse):
    _check_jacobian(_most, _native_most, (7.0, inverse, 2.0))


# 零逆长度处应选取稳定侧的切线。
def test_voxel_most_neutral_selects_stable_side_tangent():
    point = (7.0, 0.0, 2.0)
    expected = np.array([[0.0, -25.0, 0.0], [0.0, -25.0, 0.0], [0.0, 25.0, 0.0]])
    for transform in (jax.jacfwd, jax.jacrev):
        np.testing.assert_array_equal(transform(_most)(jnp.asarray(point)), expected)


def _native_legacy_inverse(length):
    """aeresist.comp sceneInverseObukhov (MOST off): 1/L only for 0 < |L| < 500 m, otherwise neutral."""
    return 1.0 / length if length != 0.0 and abs(length) < 500.0 else 0.0


# 验证旧长度输入到逆长度的转换。
@pytest.mark.parametrize("length", [-600.0, -500.0, -499.0, -35.0, 0.0, 30.0, 499.0, 500.0, 550.0])
def test_voxel_legacy_length_selects_inverse(length):
    # 2026-12-08 公式统一：旧工程的 ψ 与 MOST 相同（共用库），只有 1/L 的来源不同
    np.testing.assert_allclose(float(_legacy_inverse(jnp.asarray(length), VOXEL_SETTINGS)),
                               _native_legacy_inverse(length), rtol=1e-12, atol=0)

# 检查场景估计与工程给定长度的选择开关。
@pytest.mark.parametrize("most_pipeline,enabled,expected", [
    (True, True, 0.3), (True, False, -0.05), (False, True, -0.05),
])
def test_voxel_stability_routes_scene_or_xml_length(most_pipeline, enabled, expected):
    inverse, active = _inverse_length(0.3, VoxelAeroOptions(legacy_length=-20.0),
                                      most_pipeline, enabled, VOXEL_SETTINGS)
    assert inverse == expected
    assert bool(active) is (most_pipeline and enabled)


def _nu():
    """ν(15 °C, 101325 Pa) = 1.327e-5·(T/273.15)^1.81 (CLM)."""
    return 1.327e-5 * (288.15 / 273.15) ** 1.81


def _native_object(point, branch, has_canopy):
    """aeresist.comp solidExchangeRaa / fluid_coupling.glsl voxelDoe2Coefficient: max(scale, 0.1)·DOE-2 (ΔT = 0,
    exposure average, R_f 1.52) or max(scale, 0.1)·Churchill–Bernstein (D 0.1 m)."""
    local, crown, scale, density, bulk = point
    v = max(local, 0.05)
    if branch:
        re = v * 0.1 / _nu()
        nu = 0.3 + 0.62 * math.sqrt(re) * 0.71 ** (1 / 3) / (1 + (0.4 / 0.71) ** (2 / 3)) ** 0.25 \
            * (1 + (re / 282000.0) ** 0.625) ** 0.8
        heat = max(scale, 0.1) * nu * 0.0257 / 0.1
    else:
        heat = max(scale, 0.1) * 1.52 * 0.5 * (3.26 * v ** 0.89 + 3.55 * v ** 0.617)
    heat = max(heat, 1.0)
    resistance = density * 1004.0 / heat
    if not math.isfinite(resistance) or resistance < 1.0:
        resistance = 50.0
    return np.array([heat, resistance])


# 组合物体强迫换热和阻抗，允许指定冠层风。
def _object(point, branch, has_canopy):
    local, crown, scale, density, bulk = point
    aero = VoxelAero(0.0, 0.0, bulk, 0.0, 0.0, crown, has_canopy, False, False)
    return jnp.stack([
        forced_object(local, scale, variant="ve", branch=branch, canopy_wind=crown),
        voxel_object_resistance(aero, local, density, branch=branch, scale=scale),
    ])


OBJECTS = [
    (False, True, (1.8, 2.2, 3.0, 1.14, 90.0)),    # plane
    (False, True, (4.0, 0.6, 0.8, 1.14, 90.0)),    # plane, stronger local wind
    (False, True, (0.01, 0.01, 0.8, 1.14, 90.0)),  # wind floor 0.05
    (True, True, (2.0, 4.0, 0.3, 1.14, 90.0)),     # scaled branch with local wind
    (True, True, (0.09, 2.0, 0.01, 1.14, 90.0)),   # branch scale floor
    (True, False, (2.0, 4.0, 0.3, 1.14, 90.0)),    # bare column: same solid exchange (no bulk fallback any more)
    (True, True, (20.0, 4.0, 100.0, 1.14, 90.0)),  # invalid raa < 1 fallback
]


# 按分支及冠层风选项核对物体交换量。
@pytest.mark.parametrize("branch,has_canopy,point", OBJECTS)
def test_voxel_forced_object_matches_shader_values(branch, has_canopy, point):
    result = jax.jit(lambda p: _object(p, branch, has_canopy))(jnp.asarray(point, dtype=jnp.float32))
    np.testing.assert_allclose(result, _native_object(point, branch, has_canopy), rtol=1e-5)


# 以原生扰动验证物体换热分支导数。
@pytest.mark.parametrize("branch,has_canopy,point", [o for o in OBJECTS if o[2][0] > 0.05])
def test_voxel_forced_object_ad_matches_centered_difference(branch, has_canopy, point):
    _check_jacobian(lambda p: _object(p, branch, has_canopy),
                    lambda p: _native_object(p, branch, has_canopy), point)