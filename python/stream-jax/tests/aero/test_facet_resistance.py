"""FacetEB resistances against the native header and centered differences."""

import os
from pathlib import Path
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from streamjax.aero.resistance import canopy, free_conductance, free_conductance_extra_slope, free_convection


NATIVE_PHYSICS = Path(__file__).resolve().parents[4] / "models" / "engine" / "shared" / "physics"
NATIVE_PROBE = """
#include "energyphysics.h"
#include <iomanip>
#include <iostream>
#include <string_view>

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    std::cout << std::setprecision(17);
    if (std::string_view(argv[1]) == "canopy") {
        double reference, wind, height, lai, width, inverse;
        while (std::cin >> reference >> wind >> height >> lai >> width >> inverse) {
            const auto a = facetphysics::aerodynamics(reference, wind, height, lai, width, inverse);
            std::cout << a.leafResistance << ' ' << a.soilResistance << ' '
                      << a.frictionVelocity << ' ' << a.effectiveHeight << '\\n';
        }
    } else if (std::string_view(argv[1]) == "ground") {
        float resistance, excess;
        int most;
        while (std::cin >> resistance >> excess >> most) {
            const auto g = facetphysics::groundExchange(resistance, excess, most != 0);
            std::cout << g.resistance << ' ' << g.extraSlope << ' '
                      << facetphysics::groundFreeConductance(excess) << ' '
                      << facetphysics::groundFreeConductanceExtraSlope(excess) << '\\n';
        }
    } else {
        return 2;
    }
    return std::cin.eof() ? 0 : 3;
}
"""

# Columns are reference height, wind, canopy height, LAI, leaf width, and 1/L.
CANOPY_INTERIORS = {
    "bare-unstable": [10.0, 2.0, 2.0, -0.1, 0.06, -0.12],
    "bare-stable-wind-height-floor": [1.0, 0.01, 0.0, -0.1, 0.06, 0.1],
    "sparse-unstable-width-floor": [15.0, 1.2, 4.0, 0.004, 0.00005, -0.06],
    "sparse-stable": [4.0, 0.6, 1.8, 0.006, 0.02, 0.05],
    "canopy-raupach-inverse-sqrt": [9.0, 1.1, 3.0, 0.2, 0.03, 0.06],
    "canopy-above-sublayer": [17.0, 2.0, 4.0, 3.0, 0.06, -0.08],
    "canopy-within-sublayer": [9.0, 1.6, 5.0, 2.5, 0.04, 0.07],
    "canopy-reference-margin": [4.0, 1.0, 4.5, 4.0, 0.05, -0.1],
    "canopy-stable-zeta-clamp": [19.0, 1.0, 4.0, 2.0, 0.04, 0.5],
    "canopy-unstable-zeta-clamp": [18.0, 1.0, 4.0, 2.0, 0.04, -1.0],
}
CANOPY_EDGES = [
    [10.0, 2.0, 2.0, 0.0, 0.06, -0.12],   # zero LAI selects bare ground
    [10.0, 2.0, 0.01, 2.0, 0.06, -0.12],  # minimum height selects bare ground
    [10.0, 2.0, 2.0, 0.01, 0.06, -0.12],  # sparse cutoff retains bare soil path
    [10.0, 2.0, 2.0, 0.011, 0.06, -0.12],
    [10.0, 2.0, 4.0, 2.0, 0.06, 0.0],    # at sublayer top and neutral
    [1e5, 0.01, 0.0, -0.1, 0.06, 5.0],    # friction velocity floor (synthetic)
    [2.0, 500.0, 0.0, 0.0, 0.06, 0.0],    # bulk resistance floor
]
GROUND_INTERIORS = {
    "cold-parallel": (100.0, -6.0, False),
    "warm-parallel": (100.0, 12.0, False),
    "capped-parallel": (100.0, 65.0, False),
    "cold-most": (800.0, -6.0, True),
    "forced-most": (100.0, 12.0, True),
    "free-most": (800.0, 12.0, True),
    "capped-most": (800.0, 65.0, True),
}


@pytest.fixture(autouse=True)
def double_precision():
    with jax.experimental.enable_x64():
        yield


@pytest.fixture(scope="module")
def native(tmp_path_factory):
    directory = tmp_path_factory.mktemp("facet-resistance-native")
    source = directory / "probe.cpp"
    binary = directory / "probe"
    source.write_text(NATIVE_PROBE, encoding="utf-8")
    subprocess.run([
        os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-I", str(NATIVE_PHYSICS),
        str(source), "-o", str(binary),
    ], check=True)

    def call(mode, points):
        result = subprocess.run(
            [str(binary), mode],
            input="\n".join(" ".join(format(value, ".17g") for value in row) for row in points),
            text=True, capture_output=True, check=True,
        )
        return np.fromstring(result.stdout, sep=" ").reshape((len(points), 4))

    return call


def _canopy(point):
    return jnp.stack(canopy(*point, variant="fe"))


def _ground(point, most):
    resistance, excess = point
    effective, extra = free_convection(resistance, excess, most, variant="fe")
    return jnp.stack((effective, extra, free_conductance(excess), free_conductance_extra_slope(excess)))


def _centered(fun, point, scales):
    steps = 1e-5 * np.maximum(np.abs(point), scales)
    offsets = np.diag(steps)
    return ((jax.vmap(fun)(point + offsets) - jax.vmap(fun)(point - offsets)) / (2 * steps[:, None])).T


def _check_gradient(fun, point, scales, *, atol):
    fun = jax.jit(fun)
    expected = _centered(fun, point, scales)
    for transform in (jax.jacfwd, jax.jacrev):
        np.testing.assert_allclose(transform(fun)(point), expected, rtol=1e-5, atol=atol)


def test_facet_canopy_and_bulk_match_native_values(native):
    points = np.array([*CANOPY_INTERIORS.values(), *CANOPY_EDGES])
    expected = native("canopy", points)
    actual = np.asarray(jax.jit(jax.vmap(_canopy))(points))
    # Native leaf/soil resistances are float; u* and effective height are double.
    np.testing.assert_allclose(actual[:, :2], expected[:, :2], rtol=1e-5, atol=0)
    np.testing.assert_allclose(actual[:, 2:], expected[:, 2:], rtol=1e-12, atol=0)


@pytest.mark.parametrize("case", CANOPY_INTERIORS)
def test_facet_canopy_and_bulk_interior_jacobians(case):
    point = np.asarray(CANOPY_INTERIORS[case])
    _check_gradient(_canopy, point, (1.0, 0.1, 0.1, 0.02, 0.01, 0.01), atol=1e-7)


def test_facet_sparse_cutoff_uses_bare_soil_tangent():
    point = np.array([10.0, 2.0, 2.0, 0.01, 0.06, -0.12])
    step = np.array([0.0, 0.0, 0.0, 1e-6, 0.0, 0.0])
    # Soil, u* and effective height have a jump to the canopy branch.
    np.testing.assert_array_equal(_canopy(point - step)[1:], _canopy(point)[1:])
    assert np.all(np.abs(_canopy(point + step)[1:] - _canopy(point)[1:]) > 1e-3)
    for transform in (jax.jacfwd, jax.jacrev):
        np.testing.assert_array_equal(transform(_canopy)(point)[1:, 3], np.zeros(3))


def test_facet_neutral_inverse_length_uses_stable_side_tangent():
    point = np.array([15.0, 2.0, 4.0, 3.0, 0.06, 0.0])
    step = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1e-6])
    at = _canopy(point)
    stable_slope = (-3 * at + 4 * _canopy(point + step) - _canopy(point + 2 * step)) / (2 * step[-1])
    unstable_slope = (3 * at - 4 * _canopy(point - step) + _canopy(point - 2 * step)) / (2 * step[-1])
    assert not np.allclose(stable_slope, unstable_slope)
    for transform in (jax.jacfwd, jax.jacrev):
        np.testing.assert_allclose(transform(_canopy)(point)[:, -1], stable_slope, rtol=1e-5, atol=1e-8)


def test_facet_bare_column_jacobian_ignores_inactive_canopy_lai():
    # A sub-threshold height selects bare soil for any foliage input. A large
    # value in the unused LAI slot must not overflow a float32 canopy tangent.
    with jax.experimental.enable_x64(False):
        point = jnp.array([15.0, 2.0, 0.0, 200.0, 0.06, -0.12], dtype=jnp.float32)
        bare = point.at[3].set(0.0)
        np.testing.assert_array_equal(_canopy(point), _canopy(bare))
        for transform in (jax.jacfwd, jax.jacrev):
            derivative = transform(jax.jit(_canopy))
            np.testing.assert_allclose(derivative(point), derivative(bare), rtol=0, atol=0, equal_nan=False)


def test_facet_ground_exchange_matches_native_values(native):
    for most in (False, True):
        points = [row[:2] for row in GROUND_INTERIORS.values() if row[2] == most]
        points.extend(((800.0, 0.0), (800.0, 60.0), (800.0, 0.4), (800.0, 0.7)))
        expected = native("ground", [(*point, most) for point in points])
        actual = jax.jit(jax.vmap(lambda point: _ground(point, most)))(np.array(points))
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=0)


@pytest.mark.parametrize("case", GROUND_INTERIORS)
def test_facet_ground_exchange_interior_jacobians(case):
    resistance, excess, most = GROUND_INTERIORS[case]
    _check_gradient(lambda point: _ground(point, most), np.array([resistance, excess]), (1.0, 1.0), atol=1e-9)


def test_facet_ground_exchange_uses_inactive_branch_at_zero_excess_and_most_tie():
    # Parallel at zero excess and MOST at equal conductance both return the
    # forced resistance and zero extra slope. The inactive-branch tangent is
    # defined even though the positive-side tangent is different.
    excess = 3.0
    tie = 1.0 / float(free_conductance(excess))
    for point, most in ((np.array([800.0, 0.0]), False), (np.array([tie, excess]), True)):
        def exchange(p):
            return _ground(p, most)[:2]

        np.testing.assert_array_equal(exchange(point), [point[0], 0.0])
        assert exchange(point + [0.0, 1e-5])[0] < point[0]
        for transform in (jax.jacfwd, jax.jacrev):
            np.testing.assert_array_equal(transform(exchange)(point), [[1.0, 0.0], [0.0, 0.0]])


def test_facet_ground_exchange_at_excess_cap_excludes_analytic_extra_slope():
    point = np.array([800.0, 60.0])
    step = np.array([0.0, 1e-5])

    def exchange(p):
        return _ground(p, False)[:2]

    assert exchange(point - step)[1] > 0.0
    assert exchange(point)[1] == exchange(point + step)[1] == 0.0
    # Resistance is continuous at the clamp. JAX's clip derivative is the
    # midpoint of its one-sided slopes. The extra slope is discontinuous.
    midpoint = (exchange(point + step)[0] - exchange(point - step)[0]) / (2 * step[-1])
    for transform in (jax.jacfwd, jax.jacrev):
        derivative = transform(exchange)(point)
        np.testing.assert_allclose(derivative[0, 1], midpoint, rtol=1e-5, atol=0)
        np.testing.assert_array_equal(derivative[1], [0.0, 0.0])
