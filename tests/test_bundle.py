"""Requirement E: training and API inference share one pipeline; bundles are saved/loaded with their preprocessing."""
import json, numpy as np, pandas as pd, pytest
from fastapi.testclient import TestClient
from graphguard.api.main import create_app
from graphguard.graph.features import build_feature_table, FeatureConfig
from graphguard.ml.bundle import ModelBundle
from graphguard.store.factory import connect_store


@pytest.fixture(scope="module")
def saved(trained, tmp_path_factory):
    d = tmp_path_factory.mktemp("bundle"); trained["bundle"].save(d); return d


def test_checkpoint_roundtrip_preserves_everything(trained, saved):
    b0 = trained["bundle"]; b1 = ModelBundle.load(saved)
    assert b1.feature_names == b0.feature_names and b1.fcfg == b0.fcfg and b1.threshold == b0.threshold and b1.model_name == b0.model_name
    X = trained["T"]["val"]["X"][b0.feature_names]
    np.testing.assert_array_equal(b0.score(X), b1.score(X))
    spec = json.loads((saved / "pipeline.json").read_text())
    assert spec["feature_names"] == b0.feature_names and spec["feature_config"] == b0.fcfg.to_dict() and "NOT a probability" in spec["score_semantics"]


def test_training_features_equal_inference_features_for_same_records(trained, saved, rails):
    b = ModelBundle.load(saved)
    for name in ("train", "val"):
        ds = trained["splits"][name]; Xt = trained["T"][name]["X"]                      # matrix the model was trained/tuned on
        Xi = b.features(ds.accounts, ds.txns, rails, ds.meta["window_end_ts"]).loc[Xt.index]   # inference path from RAW records
        pd.testing.assert_frame_equal(Xt[b.feature_names], Xi, check_exact=True)
        assert list(Xi.columns) == b.feature_names


def test_inference_ordering_and_missing_value_handling(trained, saved, rails):
    b = ModelBundle.load(saved); ds = trained["splits"]["val"]
    X = b.features(ds.accounts, ds.txns, rails, ds.meta["window_end_ts"])
    with pytest.raises(ValueError): b.score(X[list(reversed(b.feature_names))])           # wrong order is rejected, never silently reordered
    lonely = pd.DataFrame({"account_id": ["Z1"], "created_ts": [0.0]})
    Z = b.features(pd.concat([ds.accounts[["account_id", "created_ts"]], lonely]), ds.txns, rails, ds.meta["window_end_ts"]).loc[["Z1"]]
    assert np.isfinite(Z.to_numpy()).all() and (Z[["n_in", "n_out", "amt_in", "in_deg"]] == b.fcfg.missing_value).all().all()


def test_future_transactions_are_rejected_at_inference(trained, saved, rails):
    b = ModelBundle.load(saved); ds = trained["splits"]["val"]
    with pytest.raises(ValueError, match="after t_end"):
        b.features(ds.accounts, ds.txns, rails, ds.txns.ts.max() - 86400)


def test_tampered_or_drifted_bundles_are_rejected(trained, tmp_path):
    trained["bundle"].save(tmp_path)
    spec = json.loads((tmp_path / "pipeline.json").read_text())
    (tmp_path / "model.joblib").write_bytes((tmp_path / "model.joblib").read_bytes() + b"x")
    with pytest.raises(ValueError, match="tampered|corrupt"): ModelBundle.load(tmp_path)
    trained["bundle"].save(tmp_path); spec["schema_version"] = 99; (tmp_path / "pipeline.json").write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="schema"): ModelBundle.load(tmp_path)
    spec["schema_version"] = 1; spec["feature_names"] = spec["feature_names"] + ["brand_new_feature"]; (tmp_path / "pipeline.json").write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="does not compute"): ModelBundle.load(tmp_path)


def test_feature_config_changes_features_and_is_part_of_the_bundle(trained, rails):
    ds = trained["splits"]["val"]; t = ds.meta["window_end_ts"]
    a = build_feature_table(ds.accounts, ds.txns, rails, t, FeatureConfig(w_rapid=3600.0)); b = build_feature_table(ds.accounts, ds.txns, rails, t, FeatureConfig(w_rapid=60.0))
    assert not a.rapid_forward_share.equals(b.rapid_forward_share)                    # so the saved config really determines features


def test_api_loads_saved_bundle_and_scores_raw_records_like_training(trained, saved, rails, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(saved)); ds = trained["splits"]["val"]
    app = create_app(store=connect_store(ds, prefer="networkx"), dataset=ds); c = TestClient(app)
    assert c.get("/health").json()["model_loaded"] is True
    assert c.get("/model").json()["feature_names"] == trained["bundle"].feature_names
    body = {"as_of_ts": ds.meta["window_end_ts"], "accounts": ds.accounts[["account_id", "created_ts"]].to_dict("records"),
            "transactions": ds.txns[["txn_id", "src", "dst", "amount", "ts", "channel", "txn_type"]].to_dict("records"), "include_features": True}
    j = c.post("/score", json=body); assert j.status_code == 200, j.text
    api = {r["account_id"]: r for r in j.json()["results"]}
    Xt = trained["T"]["val"]["X"]; train_scores = trained["bundle"].score(Xt[trained["bundle"].feature_names])
    got = np.array([api[a]["model_score"] for a in Xt.index])
    np.testing.assert_allclose(got, train_scores, rtol=0, atol=1e-9)                  # API score == training-time score for the same records
    f0 = pd.Series(api[Xt.index[0]]["features"])[trained["bundle"].feature_names]
    np.testing.assert_allclose(f0.to_numpy(float), Xt.iloc[0][trained["bundle"].feature_names].to_numpy(float), rtol=1e-9)
