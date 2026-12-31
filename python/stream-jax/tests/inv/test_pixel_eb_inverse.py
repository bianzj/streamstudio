"""Single-overpass EB analysis on crop class 12 using case 005 ERA5 forcing."""
from datetime import datetime, timezone
import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import enable_x64

from streamjax.core.settings import load
from streamjax.inv.stream import energy_background, energy_operator, assimilate_energy
from streamjax.io.stream_project import _class_material, geometric_solar_angles
from streamjax.optics.tables import make_tables
from streamjax.solve.stream_forward import StreamLight
from streamjax.solve.stream_node_balance import StreamForcing
from streamjax.solve.time_march import SpinupSchedule

ASSETS = Path(__file__).resolve().parents[4] / "models/engine/resources"
REFERENCE = Path(__file__).with_name("pixel_eb_reference_par_boundary.json")

# 从参照工程构造观测算子、地表参数和设置。
def setup(ref):
    utc = datetime(2019, 8, 15, 2, 30, tzinfo=timezone.utc)
    ts = utc.timestamp()
    hr = int(ts//3600)
    schedule = SpinupSchedule((ts,), (3600.,), (hr, hr+1), (hr,), 0)
    solar = geometric_solar_angles(utc, 40., 116., 0.)
    ta, ea, p, wind, sw, lw, sm = ref["eb_forcing"]
    classes = json.loads((ASSETS/"stream/classes.json").read_text())
    soil = classes["soil"]
    params = soil["optics"]
    energy = {"soilHeatMethod": "direct", "spectralBinNm": 50, "diffuseFraction": .2}
    crop = next(c for c in classes["classes"] if c["code"] == 12)
    surface, leaf, _, _, _, settings = _class_material(crop, soil, classes["atmosphere"], classes["aerodynamics"],
                                                       energy, True, load("st"))
    surface = surface._replace(lai=2.25, soil_moisture=sm)
    spectra = [jnp.asarray(np.loadtxt(ASSETS/"shared"/name)[:2001]) for name in ("Esun_.dat", "Esky_.dat")]
    forcing = StreamForcing(jnp.array([ta]), ea, p, wind, lw, solar[0], True, 3600.)
    optics = jnp.array([params[k] for k in ("brightness", "latitude", "longitude")])
    operator = energy_operator(schedule, surface, forcing, StreamLight(sw, .2, *spectra),
                               make_tables(ASSETS.parent/"shared/optics/optipar_new.csv", variant="st", settings=settings), leaf,
                               history="trajectory", linearization="native_frozen", channels=("components",),
                               initial_air_temperature=ta, bin_width=50, soil_optics=optics, settings=settings)
    return operator, surface, settings

# 核对单次过境的背景预测与能量分析。
def test_native_eb_analysis(record_property):
    ref = json.loads(REFERENCE.read_text())
    with enable_x64():
        operator, surface, settings = setup(ref)
        background = jax.jit(operator.forward)(energy_background(surface))
        result = assimilate_energy(operator, jnp.array([312., 300., 301., 297.]), surface, settings=settings)
        fit = result.fit
        assert fit.valid and result.low_support
        np.testing.assert_allclose(background, ref["background_components"], atol=.015, rtol=0)
        np.testing.assert_allclose(result.temperature, ref["analysis_components"], atol=.015, rtol=0)
        for actual, native, tolerance in zip(fit.analysis, ref["analysis_controls"], (3e-5, .01, 1e-12), strict=True):
            np.testing.assert_allclose(actual, native, atol=tolerance, rtol=0)
        np.testing.assert_allclose(fit.dfs, ref["analysis_qa"][4], atol=2e-5, rtol=0)
        np.testing.assert_allclose(fit.cost, ref["analysis_qa"][8], atol=.008, rtol=0)
        record_property("max_abs_analysis_temperature_K",
                        float(np.max(abs(np.asarray(result.temperature)-ref["analysis_components"]))))
# 从工程入口核查分析后的栅格通量。
@pytest.mark.parametrize("surface_case", ("crop", "snow_water", "joint"))
def test_native_eb_project_analysis(tmp_path, surface_case, monkeypatch):
    rasterio = pytest.importorskip("rasterio")
    from streamjax.io import stream_project
    from streamjax.io.stream_project import PreparedStreamForcing, run_stream_project

    ref = json.loads(REFERENCE.read_text())
    data = tmp_path/"data"
    data.mkdir()
    for path in (ASSETS.parent/"shared/optics/optipar_new.csv", ASSETS/"stream/classes.json",
                 ASSETS/"shared/Esun_.dat", ASSETS/"shared/Esky_.dat"):
        (data/path.name).write_bytes(path.read_bytes())
    snow = surface_case == "snow_water"
    joint = surface_case == "joint"
    classes = [15,17,18] if snow else [12,12] if joint else [12]
    width = len(classes)
    inputs = [("type", [classes]), ("obs", [[v]*width for v in [312.,300.,301.,297.]])]
    if joint:
        inputs.append(("reflectance", [[.025, np.nan], [.42, np.nan]]))
    for filename, bands in inputs:
        with rasterio.open(tmp_path/(filename+".tif"), "w", driver="GTiff", width=width, height=1, count=len(bands),
                           dtype="float32", crs="EPSG:4326", transform=rasterio.transform.from_origin(116,40,.01,.01)) as ds:
            ds.write(np.asarray(bands,np.float32).reshape(-1,1,width))
    utc = datetime(2019,8,15,2,30,tzinfo=timezone.utc)
    config = {"dataDir":"data", "overpass":"2019-08-15T02:30:00Z",
              "surface":{"type":{"file":"type.tif"}, "lai":{"value":2.25}, "latitude":{"value":40},
                         "longitude":{"value":116}, "soilMoisture":{"value":.25}},
              "temperature":{"soilMoisture":{"source":"user"}, "energy":{"soilHeatMethod":"direct","spectralBinNm":50}},
              "assimilation":{"observation":"components", "data":"obs.tif"}}
    if snow:
        config.pop("assimilation")
        config["surface"]["lai"]["value"] = 0.
        config["temperature"]["energy"]["maxUnconvergedFraction"] = 1.
        config["thermal"] = {"enabled":True,"bands":[{"name":"thermal","center":10.5,"fwhm":.5}]}
    if joint:
        config["optical"] = {"enabled":True,"bands":[{"name":"red","center":665,"fwhm":30},
                                                     {"name":"NIR","center":865,"fwhm":20}]}
        config["assimilation"].update(joint=True, optical="reflectance.tif", adoptRejectBits=0)
        # Keep the actual project, observation screening, MAP solve and GeoTIFF writer in this test.
        # The crop cases above exercise the full trajectory against the native energy balance.
        # 用控制量构造已收敛的模拟状态，单独检查联合分析的外围流程。
        def state(control):
            moisture, vcmax, lai = control
            yes, no = jnp.asarray([True]), jnp.asarray([False])
            diagnostics = SimpleNamespace(converged=yes, implicit_valid=yes, stability_converged=yes, fallback_used=no,
                                          net_radiation=jnp.asarray([400.]), sensible=jnp.asarray([100.]),
                                          latent=jnp.asarray([250.]), ground=jnp.asarray([50.]))
            temperature = jnp.array([311. + 2.*moisture, 300., 300.5 + .025*vcmax, 299.])
            brf = jnp.array([.025, .41]) + .01*(lai - 2.25)
            return SimpleNamespace(temperature=temperature, brf=brf, nodes=SimpleNamespace(diagnostics=diagnostics))

        monkeypatch.setattr(stream_project, "energy_operator", lambda *a, **kw: SimpleNamespace(predict_state=state))
        monkeypatch.setattr(stream_project, "stream_forward", lambda _, surface, *a, **kw: state(energy_background(surface)))
        monkeypatch.setattr(stream_project, "flux_products",
                            lambda result, surface, forcing, partition, ice, settings:
                            jnp.zeros(len(stream_project.FLUX_NAMES) + int(ice)))
    project = tmp_path/"seproject.json"
    project.write_text(json.dumps({"format":"stream-engine-project", "schemaVersion":1, "mode":"pixeleb",
                                   "modes":{"pixeleb":config}}))
    ts = utc.timestamp()
    hr = int(ts//3600)
    schedule = SpinupSchedule((ts,), (3600.,), (hr,hr+1), (hr,), 0)
    ta, ea, p, wind, sw, lw, _ = ref["eb_forcing"]
    forcing = StreamForcing(ta, ea, p, wind, lw, geometric_solar_angles(utc,40.,116.)[0], True, 3600.)
    light = StreamLight(sw,.2, *(np.loadtxt(data/name)[:2001] for name in ("Esun_.dat","Esky_.dat")))
    prepared = PreparedStreamForcing(schedule,forcing,light,
                                     water_temperature=ref["snow_water"]["components"][1] if snow else None)
    with enable_x64():
        paths = run_stream_project(project, prepared_forcing=prepared, batch_size=1)
    # 读取指定栅格的所有波段并展平。
    def values(key):
        with rasterio.open(paths[key]) as ds:
            return ds.read().reshape(-1)
    if joint:
        qa = values("analysis_qa").reshape(12, width)
        assert qa[11, 0] == 1. and qa[5, 0] == 6
        assert int(qa[0, 1]) & 4096 and qa[5, 1] == 0
        products = values("analysis_joint").reshape(7, width)
        assert np.all(np.isfinite(products[:, 0])) and np.all(np.isnan(products[:, 1]))
        components = values("analysis_components").reshape(4, width)
        controls = values("analysis_controls").reshape(3, width)
        np.testing.assert_array_equal(products[:, 0], np.r_[controls[2, 0], components[:, 0], controls[:2, 0]])
        assert np.all(np.isnan(controls[:, 1]))
        return
    if snow:
        for key, bands in ref["snow_water"].items():
            np.testing.assert_allclose(values(key), np.asarray(bands,float), atol=.001, rtol=2e-5, err_msg=key)
        with rasterio.open(paths["eb_fluxes"]) as ds:
            assert ds.tags()["convergence_status"] == "warning"
        config["temperature"]["energy"].pop("maxUnconvergedFraction")
        project.write_text(json.dumps({"format":"stream-engine-project", "schemaVersion":1,
                                       "mode":"pixeleb", "modes":{"pixeleb":config}}))
        # 2026-12-05：与 C++ 一致，超过未收敛上限只告警并保留结果（原先 pytest.raises 把“抛异常”固化成了预期）。
        with enable_x64(), pytest.warns(RuntimeWarning, match="unconverged"):
            rerun = run_stream_project(project, prepared_forcing=prepared, batch_size=1, overwrite=True)
        with rasterio.open(rerun["eb_fluxes"]) as ds:
            assert ds.tags()["convergence_status"] == "warning" and ds.tags().get("exceeded_nodes")
        return
    np.testing.assert_allclose(values("analysis_components"), ref["analysis_components"], atol=.015, rtol=0)
    np.testing.assert_allclose(values("components"), ref["components"], atol=6e-5, rtol=0)
    np.testing.assert_allclose(values("eb_forcing"), ref["eb_forcing"], atol=1e-5,rtol=0)
    np.testing.assert_allclose(values("eb_fluxes"), ref["eb_fluxes"], atol=.0004,rtol=2e-5)
    np.testing.assert_allclose(values("analysis_controls"), ref["analysis_controls"], atol=.01, rtol=0)
    np.testing.assert_allclose(values("analysis_uncertainty")[:6], ref["analysis_uncertainty"][:6], atol=.004, rtol=.02)
    np.testing.assert_allclose(values("analysis_fluxes"), ref["analysis_fluxes"], atol=.45,rtol=0)
