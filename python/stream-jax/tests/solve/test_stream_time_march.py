"""STREAM PixelEB schedule, initialization, and coupled time-forward derivatives."""

import os
from hashlib import sha256
from pathlib import Path
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from streamjax.core.settings import load
from streamjax.solve.stream_node_balance import StreamForcing, StreamLeafParams, StreamShortwave, stream_surface
from streamjax.solve.time_march import scheduled_time_march, spinup_schedule, spinup_state


jax.config.update("jax_enable_x64", True)


# 构建原生像元时间推进参照。
@pytest.fixture(scope="module")
def native_march(tmp_path_factory):
    engine = Path(__file__).resolve().parents[4] / "models/engine"
    binary = tmp_path_factory.mktemp("native-pixel-time") / "stream_time_reference"
    sources = {
        "pixeleb/energy.cpp": "25d695b216d1f62f0b9fc73e664374fb069243d794a20f4057c6819584e19a44",
        "pixeleb/heat_conduction.cpp": "2d6b0b4db01580b19ab54e886ec33ffb4a002d03e066a237add50b40f44b33d3",
        "shared/imaging/physics/radiosity.cpp": "a788d883f5950123569b7a9860edca2ee4cff0fae7d5e1c005e518006ebd91aa",
        "shared/imaging/physics/canopy.cpp": "9ac68d3bdc11331921a4448d1137f0ab5a255b7d83f00bb4688711cb03590e76",
    }
    for name, digest in sources.items():
        contents = (engine / name).read_bytes().replace(b"\r\n", b"\n")
        assert sha256(contents).hexdigest() == digest, f"Recheck the PixelEB reference: {name}"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++20", "-O2", "-I", str(engine),
                    str(Path(__file__).with_name("stream_time_reference.cpp")),
                    *(str(engine / name) for name in sources), "-o", str(binary)], check=True)

    # 逐行解析原生时间节点与土壤历史。
    def march(header, nodes):
        inputs = "\n".join(" ".join(map(str, row)) for row in (header, *nodes)) + "\n"
        output = subprocess.check_output([binary], input=inputs, text=True)
        return [np.fromstring(line, sep=" ") for line in output.splitlines()]

    return march


# Low-wind forest pixel from the 005 spin-up trace. Each row contains weather,
# solar zenith, four shortwave absorptions, two PAR values and two sunlit areas.
_FOREST_NODES = np.array([
    [297.4133, 21.81638, 970.21773, 1.10168, 367.09221, 61.64503,
     295.23866, 28.18826, 178.93047, 17.39188, 595.44792, 39.62105, .00120032, .94872527],
    [297.68759, 21.60271, 969.95164, .68104, 377.77473, 50.42965,
     411.46106, 40.96554, 193.76154, 23.48260, 638.41256, 52.91628, .00664473, 1.26558450],
    [301.83926, 20.85208, 969.66844, .35649, 385.04379, 39.95768,
     514.72158, 52.84947, 207.13905, 28.76065, 678.04334, 64.36816, .01550040, 1.50927523],
    [301.75374, 21.41148, 969.19246, .80219, 386.18884, 35.29641,
     578.94262, 60.05557, 220.98543, 32.11389, 721.74574, 71.72329, .01997283, 1.59974489],
])


# 核对预定时刻的能量恢复及双状态土壤记录。
@pytest.mark.parametrize(("method", "budget", "invalid_node"), [
    ("surface", 50, None), ("depth", 50, None), ("surface", 2, None), ("surface", 50, 1),
], ids=["failed-spinup", "column", "bracket-budget", "invalid-sky"])
def test_scheduled_time_march_matches_native_energy_recovery(native_march, method, budget, invalid_node,
                                                           record_property):
    settings = load("st", overrides={"method.soil_heat": method, "control.max_iterations": budget})
    schedule = spinup_schedule(7.5 * 3600, 0, 9, requested_nodes=3, settings=settings)
    leaf = StreamLeafParams(3, 90., 12., .01, float(np.float32(.017)), 1., True,
                            tuple(float(x) for x in np.float32([.2, .3, 283., 311., 328.])))
    surface = stream_surface(settings=settings)._replace(
        lai=6.388, height=15., leaf_width=.1,
        soil_emissivity=.9757, soil_moisture=.343, reference_height=15., leaf=leaf,
        conductivity=1.55, volumetric_capacity=1298000., fixed_soil_resistance=200.)
    nodes = _FOREST_NODES
    valid_sky = np.ones(len(nodes), dtype=bool)
    if invalid_node is not None:
        valid_sky[invalid_node] = False
    header = (1 if method == "surface" else 2, budget, len(nodes), nodes[0, 0], surface.lai, surface.height,
              surface.leaf_width, surface.leaf_emissivity, surface.soil_moisture, surface.soil_emissivity,
              surface.conductivity, surface.volumetric_capacity, surface.fixed_soil_resistance,
              leaf.vcmax25, leaf.ball_berry_slope, leaf.respiration_ratio, *leaf.temperature_params)
    reference = native_march(header, [[*node[:6], dt, int(valid), *node[6:]]
                                     for node, dt, valid in zip(nodes, schedule.intervals, valid_sky)])
    forcing = StreamForcing(*jnp.asarray(nodes[:, :4].T), jnp.where(valid_sky, nodes[:, 4], jnp.nan), nodes[:, 5],
                            jnp.ones(len(nodes), dtype=bool), jnp.zeros(len(nodes)))
    shortwave = StreamShortwave(nodes[:, 6:10], nodes[:, 10:12], nodes[:, 12], nodes[:, 13])
    _, series = jax.jit(lambda surface, forcing, shortwave: scheduled_time_march(
        schedule, surface, forcing, shortwave, settings=settings))(surface, forcing, shortwave)
    state, diag = series
    expected_flags = np.stack(reference[2::9])
    if invalid_node is not None:
        assert expected_flags[invalid_node, 0] == 0
    elif budget == 2:
        assert expected_flags[-1, 2] == 1
    elif method == "surface":
        np.testing.assert_array_equal(expected_flags[:, 1], [True, True, False, True])

    coordinates = np.column_stack((state.temperature, state.inverse_l, state.scene_sensible))
    expected = np.stack(reference[0::9])
    np.testing.assert_allclose(coordinates[:, :4], expected[:, :4], rtol=0, atol=2e-9)
    np.testing.assert_allclose(coordinates[:, 4], expected[:, 4], rtol=0, atol=2e-10)
    np.testing.assert_allclose(coordinates[:, 5], expected[:, 5], rtol=0, atol=2e-8)
    record_property("max_temperature_difference_K", float(np.max(np.abs(coordinates[:, :4] - expected[:, :4]))))
    fluxes = np.column_stack((diag.net_radiation, diag.sensible, diag.latent, diag.ground, diag.residual,
                              diag.stability_residual, diag.gust_residual))
    np.testing.assert_allclose(fluxes, np.stack(reference[1::9]), rtol=0, atol=2e-8)
    np.testing.assert_array_equal(np.column_stack((diag.iterations, diag.converged, diag.fallback_used)), expected_flags)
    for offset, soil in ((3, state.soil_sun), (6, state.soil_shade)):
        history = zip(reference[offset::9], reference[offset + 1::9], reference[offset + 2::9])
        for i, (temperature, interval, profile) in enumerate(history):
            assert not soil.overflow[i]
            assert soil.temperature_count[i] == temperature[0] and soil.interval_count[i] == interval[0]
            np.testing.assert_allclose(soil.temperatures[i, :len(temperature) - 1], temperature[1:], rtol=0, atol=2e-9)
            np.testing.assert_array_equal(soil.intervals[i, :len(interval) - 1], interval[1:])
            np.testing.assert_allclose(soil.profile[i], profile[1:], rtol=0, atol=2e-9)


# 初温搜索不得越出已加载气象范围。
@pytest.mark.parametrize(("minute", "requested", "hours", "dt", "first", "last"), [
    (30, 7, (5, 6, 7, 7.5), (3600, 3600, 3600, 1800), 5, 9),
    (30, 0, (7.5,), (3600,), 7, 9),
    (5, 2, (5, 6, 7 + 5 / 60), (3600, 3600, 3900), 5, 9),
    (6, 2, (6, 7, 7.1), (3600, 3600, 360), 6, 9),
    (0, 2, (5, 6, 7), (3600, 3600, 3600), 5, 8),
])
def test_spinup_schedule_limits_initial_temperature_search_to_loaded_hours(minute, requested, hours, dt, first, last):
    schedule = spinup_schedule(7 * 3600 + minute * 60, 5, 35, requested_nodes=requested)
    np.testing.assert_allclose(schedule.times, np.asarray(hours) * 3600, rtol=0, atol=1e-10)
    assert schedule.intervals == dt
    assert schedule.forcing_hours == (first, last)
    assert schedule.requested_nodes == requested
    assert schedule.initial_air_hours == tuple(range(first, last + 1))


# 覆盖预热提前量、资料缺口和跨年边界。
def test_spinup_schedule_handles_lead_hours_coverage_gaps_and_year_edge():
    calls = []

    # 模拟仅有指定小时连续可用的气象窗口。
    def covers(first, last):
        calls.append((first, last))
        return first >= 6 and last <= 9

    schedule = spinup_schedule(7.5 * 3600, 3, 9, requested_nodes=3, lead_hours=1, covers_hours=covers)
    assert schedule.times == (7 * 3600, 7.5 * 3600)
    assert schedule.forcing_hours == (6, 9)
    assert schedule.initial_air_hours == (7, 8, 9)
    assert calls == [(4, 9), (5, 9), (6, 9)]

    with pytest.raises(ValueError, match="do not cover"):
        spinup_schedule(7 * 3600, 7, 7, requested_nodes=2)
    schedule = spinup_schedule(7 * 3600, 7, 7, requested_nodes=2, allow_year_edge=True)
    assert schedule.times == (7 * 3600,)
    assert schedule.forcing_hours == (7, 8)
    assert schedule.initial_air_hours == (7, 8)


# 检查限温后的空气初温用于两类历史与土柱。
def test_spinup_state_initializes_both_histories_and_columns_from_air_with_cap():
    settings = load("st", overrides={"method.soil_heat": "depth"})
    initial = spinup_state(jnp.asarray([290., jnp.nan, 345., jnp.nan]),
                           [[290., 300., 301.], [jnp.nan, 170., 285.], [345., 350., jnp.nan],
                            [jnp.nan, jnp.nan, jnp.nan]],
                           history_capacity=4, temperature_cap=jnp.asarray([0., 273.15, 0., 0.]),
                           settings=settings)
    expected = np.asarray([290., 273.15, 347.5, np.nan])
    np.testing.assert_allclose(initial.temperature, np.broadcast_to(expected[:, None], (4, 4)))
    for history in (initial.soil_sun, initial.soil_shade):
        np.testing.assert_allclose(history.temperatures[:, 0], expected)
        np.testing.assert_allclose(history.profile, np.broadcast_to(expected[:, None], history.profile.shape))
        np.testing.assert_array_equal(history.temperature_count, 1)
        np.testing.assert_array_equal(history.interval_count, 0)
    np.testing.assert_array_equal(initial.inverse_l, 0.)
    np.testing.assert_array_equal(initial.scene_sensible, 0.)


# 核实精确模式的导数能穿过土壤历史更新。
@pytest.mark.parametrize("method", ["surface", "depth"])
def test_exact_time_march_differentiates_through_soil_history(method, record_property):
    settings = load("st", overrides={"method.soil_heat": method})
    schedule = spinup_schedule(20.5 * 3600, 9, 23, requested_nodes=8, settings=settings)
    count = len(schedule.times)
    ramp = jnp.linspace(0., 1., count)
    surface = stream_surface(settings=settings)._replace(lai=2.2, height=1.1, leaf_width=.055)
    forcing = StreamForcing(294 + ramp, 13 + ramp, jnp.full(count, 1000.), 3.5 + ramp,
                            345 + 10 * ramp, 49 - 8 * ramp, jnp.ones(count, dtype=bool), jnp.zeros(count))
    absorption = jnp.array([270., 47., 160., 52.]) + ramp[:, None] * jnp.array([20., 8., 10., 3.])
    shortwave = StreamShortwave(absorption, jnp.tile(jnp.array([560., 160.]), (count, 1)),
                                jnp.full(count, .34), jnp.full(count, .92))

    # 同时返回目标量及收敛、隐式梯度和限幅诊断。
    @jax.jit
    def evaluate(point):
        material = surface._replace(conductivity=point[3])
        weather = forcing._replace(temperature=forcing.temperature.at[-1].set(point[2]))
        light = shortwave._replace(absorbed=absorption.at[2, 0].set(point[1]))
        final, nodes = scheduled_time_march(schedule, material, weather, light, initial_air_temperature=point[0],
                                            mode="exact", settings=settings)
        ground = nodes.diagnostics.ground
        results = jnp.concatenate((nodes.state.temperature.ravel(), ground, final.soil_sun.temperatures[:3]))
        return results, (nodes.diagnostics.converged, nodes.diagnostics.implicit_valid,
                         ~nodes.diagnostics.stability_limited, ~nodes.diagnostics.melt_limited,
                         ~nodes.state.soil_sun.overflow, ~nodes.state.soil_shade.overflow,
                         nodes.state.soil_sun.temperature_count == jnp.array([2, 3, 4, 5, 6, 7, 8, 8, 9]),
                         nodes.state.soil_shade.temperature_count == jnp.array([2, 3, 4, 5, 6, 7, 8, 8, 9]))

    point = jnp.array([293.5, absorption[2, 0], forcing.temperature[-1], surface.conductivity])
    offsets = np.diag([.002, .002, .002, .00002])
    for sample in (point, *(point + offsets), *(point - offsets)):
        _, flags = evaluate(sample)
        assert np.asarray(flags).all()
    forward = lambda p: evaluate(p)[0]
    finite = np.column_stack([(forward(point + offset) - forward(point - offset)) / (2 * step)
                              for offset, step in zip(offsets, offsets.diagonal(), strict=True)])
    # A perturbation at node 2 must still affect the overpass soil through committed state.
    assert abs(finite[4 * (count - 1), 1]) > 1e-5
    assert abs(finite[4 * (count - 1), 0]) > 1e-5
    for label, transform in (("forward", jax.jacfwd), ("reverse", jax.jacrev)):
        actual = np.asarray(transform(forward)(point))
        error = np.abs(actual - finite)
        record_property(label + "_max_abs", float(error.max()))
        mask = np.abs(finite) >= .01
        record_property(label + "_max_relative_at_abs_ge_0.01", float((error[mask] / np.abs(finite[mask])).max()))
        np.testing.assert_allclose(actual[mask], finite[mask], rtol=1e-5, atol=0.)
        np.testing.assert_allclose(actual[~mask], finite[~mask], rtol=0., atol=5e-7)
