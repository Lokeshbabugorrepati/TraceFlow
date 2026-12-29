"""Requirement C: test data never influences tuning, early stopping, threshold, model or feature selection."""
import numpy as np, pytest
import graphguard.ml.experiment as E
from graphguard.generator.config import GeneratorConfig
from graphguard.ml.protocol import SealedTest, Selection, select_on_validation
from graphguard.graph.features import ALL_FEATURES


def row(model, pr, lat=1.0, split="val", fs="account+graph"):
    return dict(model=model, features=fs, split=split, pr_auc=pr, latency_ms_per_account=lat, params="")


def test_sealed_labels_unreadable_until_validation_selection():
    s = SealedTest("t", None, [0, 1], ["", "x"])
    with pytest.raises(PermissionError): s.y
    with pytest.raises(PermissionError): s.reveal("anything")
    with pytest.raises(PermissionError): s.reveal(Selection("m", "f", "", "test", 0.9))      # not frozen on validation
    y, _ = s.reveal(Selection("m", "f", "", "validation", 0.5)); assert list(y) == [0, 1] and s.reveals == 1


def test_selection_accepts_validation_rows_only_and_uses_pr_auc():
    with pytest.raises(ValueError): select_on_validation([row("a", .9), row("b", .8, split="test_seen")])
    with pytest.raises(ValueError): select_on_validation([])
    assert select_on_validation([row("a", .6), row("b", .7), row("c", .65)]).model == "b"
    assert select_on_validation([row("a", .7, lat=2.0), row("b", .7, lat=0.5)]).model == "b"      # tie -> faster


def test_pipeline_order_select_then_reveal(rails, monkeypatch):
    log = []
    orig_reveal, orig_sel = SealedTest.reveal, E.select_on_validation
    monkeypatch.setattr(SealedTest, "reveal", lambda self, sel: (log.append(("reveal", self.name)), orig_reveal(self, sel))[1])
    monkeypatch.setattr(E, "select_on_validation", lambda rows: (log.append(("select", len(rows))), orig_sel(rows))[1])
    E.run_replicate(GeneratorConfig(seed=5, n_customers=500, n_merchants=30, n_landlords=10, n_rings=5), rails,
                    models=("logreg",), feature_sets={"account+graph": ALL_FEATURES})
    kinds = [k for k, _ in log]
    assert kinds[0] == "select" and set(kinds[1:]) == {"reveal"} and len(kinds) == 1 + 2        # one selection, then 2 sealed splits


def test_tuning_and_threshold_come_from_validation(trained):
    log, params = trained["tlog"], trained["params"]
    import json
    best = max(log, key=lambda r: r["val_pr_auc"]); chosen = json.loads(params)
    assert (best["num_leaves"], best["n_estimators"]) == (chosen["num_leaves"], chosen["n_estimators"])
    rows = [r for r in trained["rows"]]; thr = {r["split"]: r["threshold"] for r in rows}
    assert thr["val"] == thr["test_seen"] == thr["test_unseen"]
    assert trained["sel"].chosen_on == "validation"


def test_no_early_stopping_or_test_data_in_model_config(trained):
    p = trained["bundle"].model.est.get_params()
    assert "early_stopping_round" not in str(p) or p.get("early_stopping_round") in (None, 0)


def test_split_isolation(trained):
    sets = [set(trained["T"][k]["X"].index if isinstance(trained["T"][k], dict) else trained["T"][k].X.index) for k in ("train", "val", "test_seen", "test_unseen")]
    assert all(not (sets[i] & sets[j]) for i in range(4) for j in range(i + 1, 4))
    seeds = {d.meta["seed"] for d in trained["splits"].values()}; assert len(seeds) == 4
