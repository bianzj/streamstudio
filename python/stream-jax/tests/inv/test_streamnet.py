"""Opt-in parity with original STREAM-Net checkpoint, scaler and reference inference scripts."""
import importlib
import os
from pathlib import Path

import numpy as np
import pytest


# 核对已部署模型的集成预测和气象灵敏度。
@pytest.mark.parametrize(("suffix", "script", "class_name"), [
    ("", "apply_heihe_dilres_5m", "DilResNet"),
    ("_local", "apply_heihe_dilres_local_5m", "DilResLocalNet"),
])
def test_deployed_streamnet_ensemble(suffix, script, class_name, monkeypatch, record_property):
    torch = pytest.importorskip("torch")
    if not all(os.environ.get(key) for key in ("STREAMNET_BUNDLE_ROOT", "STREAMNET_REFERENCE_SCRIPTS")):
        pytest.skip("set STREAMNET_BUNDLE_ROOT and STREAMNET_REFERENCE_SCRIPTS for checkpoint parity")
    import jax
    import jax.numpy as jnp
    from streamjax.inv.streamnet import load_streamnet, spatial_features

    root = Path(os.environ["STREAMNET_BUNDLE_ROOT"])
    monkeypatch.syspath_prepend(os.environ["STREAMNET_REFERENCE_SCRIPTS"])
    original = importlib.import_module(script)
    common = importlib.import_module("apply_heihe_dilres_local_5m")
    bundle = root / f"deploy_strict5_dilres{suffix}_ens3_5m"
    network = load_streamnet(bundle)
    checkpoint = torch.load(next(bundle.glob("*.pt")), map_location="cpu", weights_only=True)
    scale = common.Scaler(next(bundle.glob("*.npz")))
    rng = np.random.default_rng(411)
    scene = {"optical":rng.uniform(.01, .8, (5, 11, 14)).astype(np.float32),
             "simulated":rng.normal(307., 2., (11, 14)).astype(np.float32),
             "mask":np.ones((11, 14),bool)}
    scene["mask"][0, 0] = False
    scene["simulated"][0, 0] = np.nan
    scene["optical"][0, 1, 3] = np.nan
    features = spatial_features(scene["optical"], scene["simulated"], scene["mask"])
    np.testing.assert_allclose(features[None], common.spatial_features(scene), atol=1e-7, rtol=0)
    weather = np.array([215.4722, 26.12, 18.0433, 837., .8754, 817., 349.], dtype=np.float32)
    tensor = torch.as_tensor(scale.spatial(features[None]))
    meteo = torch.tensor(scale.meteo(weather[None]), requires_grad=True)
    reference = []
    torch.set_num_threads(2)
    for state in checkpoint["state_dicts"]:
        member = getattr(original, class_name)().eval()
        member.load_state_dict(state)
        reference.append(member(tensor, meteo) * scale.target_std + scale.target_mean)
    expected = torch.stack(reference).mean(0)
    grad = torch.autograd.grad(expected[0, 4, 5], meteo)[0].detach().numpy()[0] / scale.meteo_std[0]
    actual = np.asarray(network.correct(scene["optical"], scene["simulated"], scene["mask"], weather))
    ref = np.where(scene["mask"], expected.detach().numpy()[0] + scene["simulated"], np.nan)
    np.testing.assert_allclose(actual, ref, rtol=0, atol=6.2e-5)
    derivative = jax.grad(lambda m: network.residual(jnp.asarray(features)[None], m[None])[0,4,5])(weather)
    np.testing.assert_allclose(derivative, grad, atol=3e-5, rtol=5e-5)
    # Verify the largest gradient against independent PyTorch central differences.
    i = int(np.argmax(np.abs(grad)))
    step = .01 * float(scale.meteo_std[0, i])
    d = np.eye(7, dtype=np.float32)[i] * step
    # 平均 Torch 成员预测后恢复目标变量尺度。
    def torch_residual(m):
        predictions = []
        with torch.no_grad():
            for weights in checkpoint["state_dicts"]:
                member.load_state_dict(weights)
                predictions.append(member(tensor, torch.as_tensor(scale.meteo(m[None])))[0,4,5].item())
        return np.mean(predictions) * scale.target_std + scale.target_mean
    fd = (torch_residual(weather+d)-torch_residual(weather-d))/(2*step)
    np.testing.assert_allclose(derivative[i], fd, rtol=2e-3, atol=2e-4)
    record_property("max_abs_corrected_BT_K", float(np.nanmax(abs(actual-ref))))
    record_property("max_abs_weather_AD", float(np.max(abs(derivative-grad))))

def test_heihe_overpass_scene(monkeypatch, tmp_path, record_property):
    """Compare the complete 60x60 held-out Heihe overpass to the original 5 m forward correction."""
    import json

    torch = pytest.importorskip("torch")
    if not all(os.environ.get(k) for k in ("STREAMNET_BUNDLE_ROOT", "STREAMNET_REFERENCE_SCRIPTS", "STREAMNET_CASE_ROOT")):
        pytest.skip("requires STREAM-Net deployments, reference code and Heihe overpass data")
    from streamjax.inv.streamnet import load_streamnet

    root = Path(os.environ["STREAMNET_CASE_ROOT"])
    monkeypatch.syspath_prepend(os.environ["STREAMNET_REFERENCE_SCRIPTS"])
    original = importlib.import_module("apply_heihe_dilres_5m")
    common = original.common
    # The archived data and case tree are separate. The original reader expects root/data.
    (tmp_path/"data").symlink_to(root/"data/histream-run", target_is_directory=True)
    cases = root/"cases/heihe"
    manifest = json.loads((cases/"batch_scenes_manifest.json").read_text())
    entry = next(r for r in manifest if r["track"] == "track11-1" and r["row"] == 1400)
    entry["case_dir"] = str(cases/"case_track11-1_row01400_300m_trees")
    scene = common.data.load_scene(entry, tmp_path)
    bundle = Path(os.environ["STREAMNET_BUNDLE_ROOT"])/"deploy_strict5_dilres_ens3_5m"
    scaler = common.Scaler(next(bundle.glob("*.npz")))
    weights = torch.load(next(bundle.glob("*.pt")), map_location="cpu", weights_only=True)["state_dicts"]
    spatial = torch.as_tensor(scaler.spatial(common.spatial_features(scene)))
    weather = torch.as_tensor(scaler.meteo(scene["meteo"][None]))
    reference = []
    torch.set_num_threads(2)
    with torch.no_grad():
        model = original.DilResNet().eval()
        for state in weights:
            model.load_state_dict(state)
            reference.append(scene["simulated"] + scaler.inverse_target(model(spatial, weather).numpy()[0]))
    expected = np.where(scene["mask"], np.mean(reference, axis=0), np.nan)
    actual = np.asarray(load_streamnet(bundle).correct(scene["optical"], scene["simulated"], scene["mask"], scene["meteo"]))
    assert actual.shape == (60,60) and np.isfinite(expected).sum() > 3000
    np.testing.assert_allclose(actual, expected, rtol=0, atol=8e-5)
    record_property("valid_pixels", int(np.isfinite(actual).sum()))
    record_property("max_abs_scene_BT_difference_K", float(np.nanmax(abs(actual-expected))))
