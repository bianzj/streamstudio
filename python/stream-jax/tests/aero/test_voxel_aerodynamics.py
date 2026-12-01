"""VoxelEB stability and object/ground exchange against pinned GLSL formulas."""

from hashlib import sha256
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from streamjax.aero.resistance import forced_object, free_conductance, free_convection
from streamjax.aero.stability import most
from streamjax.aero.voxel import (
    VoxelAero, VoxelAeroOptions, _inverse_length, _legacy_inverse, _legacy_similarity,
    voxel_object_resistance,
)
from streamjax.core.settings import default_settings


ENGINE = Path(__file__).resolve().parents[4] / "models/engine"
NATIVE_SOURCES = {
    "shared/shader/histream/global.glsl": "d94d8340df2abfedeea85376a03ffe82e0986f8c2c3023b7783f49bf29fa6bdd",
    "voxeleb/shader/aeresist.comp": "c34ca45127f06addd56880b24863014f2c0d750088b9d9431c90c6fe98717787",
    "voxeleb/shader/budget.comp": "cbee61e9765fbef3c2b9f36a78b2da66b3a7327b2bf2465531beeeaf665cd403",
    "voxeleb/shader/fluid_coupling.glsl": "c4bc34731a145cc0989c537d6422e3b5b2ad3363ea6e96ea532841cdfb37b168",
}
VOXEL_SETTINGS = default_settings("ve")


@pytest.fixture(scope="module", autouse=True)
def native_sources():
    for name, digest in NATIVE_SOURCES.items():
        assert sha256((ENGINE / name).read_bytes()).hexdigest() == digest, f"Recheck reference against {name}"


@pytest.fixture(autouse=True)
def double_precision():
    with jax.experimental.enable_x64():
        yield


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


def _most(point):
    height, inverse, displacement = point
    return jnp.stack(most(height, inverse, 100.0, displacement, variant="ve"))


@pytest.mark.parametrize("inverse", [-1.4, -1.0, -0.2, -0.014, 0.0, 0.07, 0.2, 0.37])
def test_voxel_most_matches_shader_values(inverse):
    point = (7.0, inverse, 2.0)
    np.testing.assert_allclose(jax.jit(_most)(jnp.asarray(point, dtype=jnp.float32)),
                               _native_most(point), rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("inverse", [-1.4, -0.25, -0.014, 0.07, 0.37])
def test_voxel_most_ad_matches_centered_difference(inverse):
    _check_jacobian(_most, _native_most, (7.0, inverse, 2.0))


def test_voxel_most_neutral_selects_stable_side_tangent():
    point = (7.0, 0.0, 2.0)
    expected = np.array([[0.0, -25.0, 0.0], [0.0, -25.0, 0.0], [0.0, 25.0, 0.0]])
    for transform in (jax.jacfwd, jax.jacrev):
        np.testing.assert_array_equal(transform(_most)(jnp.asarray(point)), expected)


def _native_legacy(point):
    """aeresist.comp psim, psih and phstar before MOST."""
    z, zr, d, length = point
    if not 0 < abs(length) < 500.0:
        return np.zeros(3)
    if length > 0.0:
        return np.full(3, -5.0 * z / length)
    x = math.pow(1.0 - 16.0 * z / length, 0.25)
    x2 = x * x
    m = 2.0 * math.log(0.5 + 0.5 * x) + math.log(0.5 + 0.5 * x2) - 2.0 * math.atan(x) + 1.557963
    return np.array([m, 2.0 * math.log(0.5 + 0.5 * x2), (z - d) / (zr - d) * (x2 - 1.0) / (x2 + 1.0)])


def _legacy(point):
    z, zr, d, length = point
    return jnp.stack(_legacy_similarity(z, zr, d, _legacy_inverse(length, VOXEL_SETTINGS), VOXEL_SETTINGS))


@pytest.mark.parametrize("length", [-600.0, -500.0, -499.0, -35.0, 0.0, 30.0, 499.0, 500.0, 550.0])
def test_voxel_legacy_stability_matches_shader_values(length):
    point = (6.0, 11.0, 1.5, length)
    np.testing.assert_allclose(jax.jit(_legacy)(jnp.asarray(point, dtype=jnp.float32)),
                               _native_legacy(point), rtol=1e-5, atol=2e-7)


@pytest.mark.parametrize("length", [-600.0, -499.0, -35.0, 30.0, 550.0])
def test_voxel_legacy_stability_ad_matches_centered_difference(length):
    _check_jacobian(_legacy, _native_legacy, (6.0, 11.0, 1.5, length))


@pytest.mark.parametrize("most_pipeline,enabled,expected", [
    (True, True, 0.3), (True, False, -0.05), (False, True, -0.05),
])
def test_voxel_stability_routes_scene_or_xml_length(most_pipeline, enabled, expected):
    inverse, active = _inverse_length(0.3, VoxelAeroOptions(legacy_length=-20.0),
                                      most_pipeline, enabled, VOXEL_SETTINGS)
    assert inverse == expected
    assert bool(active) is (most_pipeline and enabled)


def _native_object(point, branch, has_canopy):
    """aeresist.comp canopy building branch before shipHullRaa."""
    local, crown, scale, density, bulk = point
    bounded = max(max(local, 0.05), 0.1)
    heat = (max(scale, 0.1) * (18.0 + 8.0 * bounded) if branch
            else 8.3 + 4.1 * max(crown, 0.5 * bounded))
    heat = max(heat, 1.0)
    resistance = density * 1004.0 / heat
    if not math.isfinite(resistance) or resistance < 1.0:
        resistance = 50.0
    return np.array([heat, resistance if has_canopy else bulk])


def _object(point, branch, has_canopy):
    local, crown, scale, density, bulk = point
    aero = VoxelAero(0.0, 0.0, bulk, 0.0, 0.0, crown, has_canopy, False, False)
    return jnp.stack([
        forced_object(local, scale, variant="ve", branch=branch, canopy_wind=crown),
        voxel_object_resistance(aero, local, density, branch=branch, scale=scale),
    ])


OBJECTS = [
    (False, True, (1.8, 2.2, 3.0, 1.14, 90.0)),    # plane, canopy wind
    (False, True, (4.0, 0.6, 0.8, 1.14, 90.0)),    # plane, reference-wind lower bound
    (False, True, (0.01, 0.01, 0.8, 1.14, 90.0)),  # both wind floors
    (True, True, (2.0, 4.0, 0.3, 1.14, 90.0)),     # scaled branch with local wind
    (True, True, (0.09, 2.0, 0.01, 1.14, 90.0)),  # local wind and branch scale floors
    (True, False, (2.0, 4.0, 0.3, 1.14, 90.0)),    # retains bulk resistance outside canopy
    (True, True, (20.0, 4.0, 100.0, 1.14, 90.0)),  # invalid raa < 1 fallback
]


@pytest.mark.parametrize("branch,has_canopy,point", OBJECTS)
def test_voxel_forced_object_matches_shader_values(branch, has_canopy, point):
    result = jax.jit(lambda p: _object(p, branch, has_canopy))(jnp.asarray(point, dtype=jnp.float32))
    np.testing.assert_allclose(result, _native_object(point, branch, has_canopy), rtol=1e-5)


@pytest.mark.parametrize("branch,has_canopy,point", OBJECTS)
def test_voxel_forced_object_ad_matches_centered_difference(branch, has_canopy, point):
    _check_jacobian(lambda p: _object(p, branch, has_canopy),
                    lambda p: _native_object(p, branch, has_canopy), point)


def _native_ground(point, stability, applies):
    """fluid_coupling.glsl groundExchangeRaa and budget.comp Newton slope."""
    resistance, excess = point
    resistance = max(resistance, 1.0)
    if not applies or excess <= 0.0:
        return np.array([resistance, 0.0])
    x = min(excess, 60.0)
    free = 0.0025 * x * (x * x + 1.0) ** (-1.0 / 3.0)
    forced = 1.0 / resistance
    conductance = max(forced, free) if stability else forced + free
    slope = 0.0
    if excess < 60.0 and (not stability or free > forced):
        s = x * x + 1.0
        slope = x * 0.0025 * (s ** (-1.0 / 3.0) - (2.0 / 3.0) * x * x * s ** (-4.0 / 3.0))
    return np.array([1.0 / conductance, slope])


def _ground(point, stability, applies):
    return jnp.stack(free_convection(*point, stability, variant="ve", applies=applies))


GROUND = [
    (False, False, (0.1, 10.0)),  # material mask and resistance floor
    (True, True, (0.1, 10.0)),    # resistance floor
    (False, True, (120.0, -4.0)),
    (True, True, (120.0, -4.0)),
    (False, True, (120.0, 4.0)),
    (True, True, (120.0, 4.0)),   # forced dominates
    (True, True, (800.0, 12.0)),  # free dominates
    (False, True, (900.0, 66.0)),
    (True, True, (900.0, 66.0)),
]


@pytest.mark.parametrize("stability,applies,point", [*GROUND,
    (False, True, (120.0, 0.0)), (False, True, (900.0, 60.0)), (True, True, (900.0, 60.0)),
])
def test_voxel_free_convection_matches_shader_values(stability, applies, point):
    result = jax.jit(lambda p: _ground(p, stability, applies))(jnp.asarray(point, dtype=jnp.float32))
    np.testing.assert_allclose(result, _native_ground(point, stability, applies), rtol=1e-5)


@pytest.mark.parametrize("stability,applies,point", GROUND)
def test_voxel_free_convection_ad_matches_centered_difference(stability, applies, point):
    _check_jacobian(lambda p: _ground(p, stability, applies),
                    lambda p: _native_ground(p, stability, applies), point)


def test_voxel_free_convection_analytic_slope_switches_at_kinks():
    excess = 4.0
    tie = 1.0 / free_conductance(excess, variant="ve")
    below, at, above = [free_convection(r, excess, True, variant="ve")
                        for r in (tie * 0.999, tie, tie * 1.001)]
    assert below[1] == at[1] == 0.0
    np.testing.assert_allclose(at[0], tie, rtol=1e-12)
    assert above[1] > 0.0
    assert free_convection(900.0, 59.99, True, variant="ve")[1] > 0.0
    assert free_convection(900.0, 60.0, True, variant="ve")[1] == 0.0
    assert free_convection(900.0, 0.0, False, variant="ve")[1] == 0.0
