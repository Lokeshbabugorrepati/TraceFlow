import numpy as np, pandas as pd, pytest
from graphguard.ml.metrics import evaluate, pick_threshold_max_f1, precision_recall_at_k, curves
from graphguard.ml.registry import MODELS
from graphguard.ml.experiment import run_replicate, build_tables, FEATURE_SETS
from graphguard.generator.config import GeneratorConfig


def test_metrics_on_hand_example():
    r = evaluate([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1], 0.75)       # pred = 1,1,0,0
    assert r["confusion"] == {"tp": 1, "fp": 1, "fn": 1, "tn": 1}
    assert r["precision"] == r["recall"] == r["fpr"] == r["fnr"] == 0.5
    assert r["precision_at_npos"] == 0.5 and r["recall_at_npos"] == 0.5     # top-2 holds 1 of 2 positives
    assert r["pr_auc"] == pytest.approx(0.8333, abs=1e-3) and r["roc_auc"] == pytest.approx(0.75)


def test_threshold_is_max_f1_on_given_scores():
    y = np.array([1, 1, 0, 0, 0]); s = np.array([0.9, 0.6, 0.55, 0.2, 0.1])
    thr = pick_threshold_max_f1(y, s)
    f1 = lambda t: evaluate(y, s, t)["f1"]
    assert f1(thr) == max(f1(t) for t in s)


def test_precision_recall_at_k():
    assert precision_recall_at_k([1, 0, 1, 0], [4, 3, 2, 1], 3) == (pytest.approx(2 / 3), 1.0)


def test_curves_shapes():
    c = curves(np.array([1, 0, 1, 0, 0, 1]), np.array([.9, .8, .7, .3, .2, .6]))
    assert len(c["roc"]["x"]) == len(c["roc"]["y"]) and len(c["pr"]["x"]) == len(c["pr"]["y"])


def test_unsupervised_models_ignore_labels():
    rng = np.random.default_rng(0); X = pd.DataFrame(rng.normal(size=(300, 4)), columns=list("abcd"))
    s1 = MODELS["isolation_forest"]().fit(X, None).score(X)
    s2 = MODELS["isolation_forest"]().fit(X).score(X)
    assert np.allclose(s1, s2)


def test_rule_baseline_scores_single_feature():
    X = pd.DataFrame({"near_limit_share": [0.0, 0.5, 1.0]})
    assert list(MODELS["rule_near_limit"]().fit(X).score(X)) == [0.0, 0.5, 1.0]


@pytest.fixture(scope="module")
def tiny(rails):
    base = GeneratorConfig(seed=21, n_customers=600, n_merchants=40, n_landlords=12, n_rings=8)
    return run_replicate(base, rails, models=("lightgbm", "logreg", "isolation_forest"),
                         feature_sets={"account+graph": FEATURE_SETS["account+graph"]})


def test_pipeline_reports_every_split_and_model(tiny):
    rows, T, sel, fitted = tiny
    assert {(r["model"], r["split"]) for r in rows} == {(m, s) for m in ("lightgbm", "logreg", "isolation_forest")
                                                           for s in ("val", "test_seen", "test_unseen")}
    assert all(0 <= r["pr_auc"] <= 1 and r["latency_ms_per_account"] > 0 for r in rows)


def test_threshold_comes_from_validation_only(tiny):
    rows, T, sel, fitted = tiny
    for m in ("lightgbm", "logreg"):
        thr = {r["split"]: r["threshold"] for r in rows if r["model"] == m}
        assert thr["val"] == thr["test_seen"] == thr["test_unseen"]


def test_model_beats_chance_on_independent_test_graph(tiny):
    rows, *_ = tiny
    r = next(r for r in rows if r["model"] == "lightgbm" and r["split"] == "test_seen")
    assert r["pr_auc"] > 3 * (r["n_pos"] / r["n"])


def test_shuffled_training_labels_destroy_performance(tiny):
    """Leakage canary: if the pipeline leaked labels into features, permuting train labels would not hurt."""
    _, T, sel, _ = tiny
    cols = FEATURE_SETS["account+graph"]; rng = np.random.default_rng(0)
    m = MODELS["lightgbm"]().fit(T["train"]["X"][cols], rng.permutation(T["train"]["y"]))
    y, _ = T["test_seen"].reveal(sel)
    r = evaluate(y, m.score(T["test_seen"].X[cols]), 0.5)
    assert r["pr_auc"] < 3 * (r["n_pos"] / r["n"])


def test_splits_use_disjoint_accounts(tiny):
    _, T, *_ = tiny
    sets = [set((T[k].X if hasattr(T[k], "X") else T[k]["X"]).index) for k in ("train", "val", "test_seen", "test_unseen")]
    assert all(not (sets[i] & sets[j]) for i in range(4) for j in range(i + 1, 4))
