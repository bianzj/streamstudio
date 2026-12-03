import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

PROXY = Path(__file__).resolve().parents[1] / "python" / "stream-proxy"
sys.path.insert(0, str(PROXY))


def test_dataset_resume_checks_source_and_sampling_plan(tmp_path, monkeypatch):
    import gen_dataset

    case = tmp_path / "case"
    case.mkdir()
    (case / "project.json").write_text("{}")
    (case / "meteo.txt").write_text("first")
    engine = tmp_path / "engine"
    engine.mkdir()
    (engine / "stream-engine.exe").write_bytes(b"engine")
    out = tmp_path / "train.jsonl"
    calls = []
    monkeypatch.setattr(gen_dataset, "FacetEngine", lambda *_args, **_kw: SimpleNamespace(
        engine_dir=engine,
        run=lambda theta, tag: calls.append(tag) or {"names": ["T"], "y": [300.0]},
    ))
    args = ["gen_dataset.py", "--case", str(case), "--out", str(out), "--n", "2"]
    monkeypatch.setattr(sys, "argv", args)
    assert gen_dataset.main() == 0
    assert len(calls) == 2
    original = out.read_bytes()
    assert gen_dataset.main() == 0
    assert len(calls) == 2
    monkeypatch.setattr(sys, "argv", args + ["--seed", "9"])
    with pytest.raises(SystemExit) as error:
        gen_dataset.main()
    assert error.value.code == 2
    monkeypatch.setattr(sys, "argv", args)
    (case / "meteo.txt").write_text("second")
    with pytest.raises(SystemExit):
        gen_dataset.main()
    assert out.read_bytes() == original


def test_engine_covariance_uses_final_accepted_jacobian():
    pytest.importorskip("torch")
    from hsml.inversion import gauss_newton_engine

    def evaluate(u, need_jacobian):
        return u**2, np.array([[2 * u[0]]]) if need_jacobian else None, 1

    fit = gauss_newton_engine(
        evaluate, np.array([0]), np.array([0.31]), np.array([0.1]),
        np.array([0.5]), np.array([1.0]), np.array([0.5]), tol=0.1, verbose=False,
    )
    assert fit.u[0] > 0.5
    np.testing.assert_allclose(fit.y, fit.u**2)
    np.testing.assert_allclose(fit.cov_u[0, 0], 1.0 / (1.0 + (2 * fit.u[0] / 0.1)**2))


def test_cv_cache_cannot_mix_with_retrained_weights(tmp_path):
    pytest.importorskip("torch")
    from hsml import surrogate

    weights = tmp_path / "surrogate.pt"
    weights.write_bytes(b"first-model")
    residuals = np.array([[0.2], [-0.2]])
    surrogate.save_cv_residuals(tmp_path, ["T"], residuals)
    np.testing.assert_array_equal(surrogate.load_cv_residuals(tmp_path, ["T"]), residuals)
    assert surrogate.load_cv_residuals(tmp_path, ["LST"]) is None
    weights.write_bytes(b"updated-model")
    assert surrogate.load_cv_residuals(tmp_path, ["T"]) is None


def test_proxy_dataset_rejects_reordered_output_names(tmp_path):
    pytest.importorskip("torch")
    from hsml import params, surrogate

    theta = params.defaults()
    row = {"id": 0, "theta": theta, "u": params.to_unit(theta).tolist(), "names": ["T", "H"], "y": [300, 20]}
    path = tmp_path / "shuffled.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in (row, row | {"id": 1, "names": ["H", "T"], "y": [20, 300]})))
    with pytest.raises(ValueError, match="names"):
        surrogate.load_jsonl(path)
