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
    [.35, .25, 150.], [.16, 25., 250.], [.025, 25., 250.], [.03, .24, 180.],
    [-1., 25., 250.], [-.2, 2., 175.], [.0007, .0005, 300.], [0., .15, 130.],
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


@pytest.fixture(scope="module", autouse=True)
def verified_sources_and_x64():
    for name, expected in SOURCE_HASHES.items():
        path = ENGINE / name
        assert sha256(path.read_bytes()).hexdigest() == expected, f"Review native formula sources: {path}"
    with jax.experimental.enable_x64():
        yield


def _native_soil(points, scale):
    # fluid_coupling.glsl's localSoilMoisture/localSoilResistance and
    # evapo.comp's dry cutoff. FacetEB uses the material values directly.
    local, ref, fixed = np.asarray(points, dtype=np.float32).T
    ref = np.where(ref > 1, ref * np.float32(.01), ref)
    if scale:
        moisture = np.where(local < 0, ref, local)
        floor = np.float32(.001)
        scaled = fixed * np.maximum(ref, floor) / np.maximum(moisture, floor)
        resistance = np.where(local < 0, fixed, scaled)
    else:
        moisture, resistance = ref, fixed
    return np.stack((resistance, moisture, moisture < np.float32(.03)), axis=-1)


def _native_gas(points):
    # evapo.comp uses face-level ra/rss and separate dirty-state fallbacks
    # for water vapor and intercellular carbon dioxide.
    ea, ei, ca, ci, raa, rss = np.asarray(points, dtype=np.float32).T
    with np.errstate(invalid="ignore", divide="ignore"):
        es = np.where(np.isfinite(rss), ea + (ei - ea) * raa / (raa + rss), ea)
        cs = np.where(np.isfinite(ci), ca - (ca - ci) * raa / (raa + rss), ca)
    return np.stack((es, cs), axis=-1)


def _soil(point, scale):
    local, reference, value = point
    # FacetEB moisture here is the provided material moisture; there is no
    # local-voxel override in this branch.
    if not scale:
        local = -1.
    result = histream_soil_surface(local, reference, value, scale=scale)
    return jnp.stack(result)


def _gas(point):
    return jnp.stack(surface_state(*point))


def _gradient_report(fn, point):
    offsets = np.diag(1e-5 * np.maximum(np.abs(point), .001))
    batch = jax.jit(jax.vmap(fn))
    finite = ((np.asarray(batch(point + offsets)) - np.asarray(batch(point - offsets)))
              / (2 * offsets.diagonal()[:, None])).T
    for method in (jax.jacfwd, jax.jacrev):
        actual = jax.jit(method(fn))(point)
        np.testing.assert_allclose(actual, finite, rtol=1e-5, atol=5e-8)
        print(f"{method.__name__} maximum absolute AD vs FD {np.max(np.abs(actual - finite)):.3e}")


@pytest.mark.parametrize("scale", [False, True], ids=["facet-material", "voxel-local"])
def test_soil_resistance_and_dry_cutoff_match_native(scale):
    expected = _native_soil(SOIL_CASES, scale)
    actual = np.asarray(jax.jit(jax.vmap(lambda p: _soil(p, scale)))(SOIL_CASES))
    np.testing.assert_allclose(actual, expected, rtol=4e-7, atol=1e-10)
    local, ref, fixed = SOIL_CASES.T
    tracked = soil_resistance(local if scale else actual[:, 1], reference_moisture=ref, fixed_resistance=fixed,
                              variant="hs" if scale else "fe")
    np.testing.assert_array_equal(tracked, actual[:, 0])
    print(f"scale={scale} resistance max relative error {np.max(np.abs(actual[:, 0] - expected[:, 0]) / expected[:, 0]):.3e}")


@pytest.mark.parametrize("point", SOIL_CASES[[0, 1, 2, 4, 6]])
def test_local_soil_derivatives_in_scaled_dry_and_fallback_branches(point):
    _gradient_report(lambda p: _soil(p, True), point)
    _gradient_report(lambda p: _soil(p, False), point)


def test_leaf_surface_gas_matches_native_in_physical_and_missing_states():
    actual = np.asarray(jax.jit(jax.vmap(_gas))(GAS_CASES))
    expected = _native_gas(GAS_CASES)
    np.testing.assert_allclose(actual, expected, rtol=4e-7, atol=1e-8)
    assert np.isfinite(actual).all()
    print(f"gas maximum native difference [hPa, ppm] {np.max(np.abs(actual - expected), axis=0)}")


@pytest.mark.parametrize("point", GAS_CASES[:3])
def test_leaf_surface_gas_local_derivatives(point):
    _gradient_report(_gas, point)
