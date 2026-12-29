"""Requirement B: no trivial label leakage; realistic overlap between legitimate and suspicious accounts."""
import numpy as np, pandas as pd, pytest
from graphguard.graph.features import build_feature_table, ALL_FEATURES
from graphguard.ml.leakage import detect_label_leakage, single_feature_auc, class_overlap


@pytest.fixture(scope="module")
def tab(ds_big, rails):
    X = build_feature_table(ds_big.accounts, ds_big.txns, rails, ds_big.meta["window_end_ts"])
    a = ds_big.accounts.set_index("account_id"); k = a.index[a.kind == "customer"]
    return X.loc[k], a.is_mule_gt.loc[k].to_numpy(), a.loc[k]


def test_detector_catches_injected_leaks(tab):
    X, y, _ = tab
    assert any("forbidden" in p for p in detect_label_leakage(X.assign(is_mule_gt=y), y)["problems"])
    assert any("equals the label" in p or "AUC" in p for p in detect_label_leakage(X.assign(leak=y.astype(float)), y)["problems"])
    noisy = np.where(np.random.default_rng(0).random(len(y)) < 0.03, 1 - y, y).astype(float)
    assert any("leak" in p for p in detect_label_leakage(X.assign(leak=noisy), y)["problems"])
    ids = np.where(y == 1, 99000 + np.arange(len(y)), np.arange(len(y)))
    assert any("account-id" in p for p in detect_label_leakage(X, y, index_ids=[f"A{i}" for i in ids])["problems"])


def test_real_features_pass_leak_detector(tab):
    X, y, a = tab
    rep = detect_label_leakage(X, y, index_ids=list(X.index))
    assert rep["ok"], rep["problems"]


def test_feature_names_contain_no_ground_truth():
    banned = {"mule", "ring", "label", "fraud", "gt"}
    assert not [f for f in ALL_FEATURES if banned & set(f.split("_"))]


def test_no_single_feature_reveals_the_label(tab):
    X, y, _ = tab; auc = single_feature_auc(X, y)
    assert auc.iloc[0] <= 0.85, auc.head(5).to_dict()


def test_mule_and_legit_feature_distributions_overlap(tab):
    X, y, _ = tab
    top = single_feature_auc(X, y).index[:5]
    for c in top:
        assert class_overlap(X[c], y) >= 0.25, f"{c}: only {class_overlap(X[c], y):.0%} of mules fall in the normal 5-95% range"


def test_mule_account_profiles_look_normal(tab):
    X, y, a = tab
    assert single_feature_auc(X[["account_age_days"]], y).iloc[0] <= 0.8
    old = (X.account_age_days[y == 1] > X.account_age_days[y == 0].quantile(0.25)).mean()
    assert old >= 0.4                                              # many mules have established-looking accounts


def test_hard_negatives_exist_and_look_suspicious_on_single_signals(tab, ds_big):
    X, y, a = tab
    assert {"group_collector", "legit_dormant", "busy_legit", "small_business"} <= set(a.decoy_gt)
    assert "landlord" in set(ds_big.accounts.decoy_gt)
    # thresholds below were set AFTER measuring the generator (documented in the report), to prove decoys really produce the pattern
    assert ((a.decoy_gt == "group_collector") & (X.rapid_forward_share >= 0.2)).sum() >= 3      # legit group collectors forwarding quickly
    assert (X.rapid_forward_share[y == 0] >= 0.1).sum() >= 10
    mule_med_vol = (X.n_in + X.n_out)[y == 1].median()
    assert ((X.n_in + X.n_out)[(y == 0)] > mule_med_vol).sum() >= 20              # high-volume legitimate accounts
    assert a[(a.decoy_gt == "small_business")].shape[0] >= 3 and (X.loc[a.index[a.decoy_gt == "small_business"], "in_deg"] > 20).all()
    assert {"merchant", "landlord"} <= set(ds_big.accounts.kind)


def test_some_mules_have_ordinary_amounts_and_stealthy_timing(ds_big, tab):
    X, y, a = tab
    assert "ordinary" in set(ds_big.rings.amount_profile) and ds_big.rings.stealth.any()
    t = ds_big.txns; f = t[t.is_fraud_gt == 1]; normal_p95 = t[t.is_fraud_gt == 0].amount.quantile(0.95)
    ordinary_rings = set(ds_big.rings[ds_big.rings.amount_profile == "ordinary"].ring_id)
    assert (f[f.ring_id_gt.isin(ordinary_rings)].amount < normal_p95).mean() > 0.6   # ordinary-looking amounts
    assert (X.rapid_forward_share[y == 1] < X.rapid_forward_share[y == 0].quantile(0.95)).mean() >= 0.2   # some mules look slow/normal on timing


def test_account_only_model_is_not_near_perfect(trained):
    """If labels leaked into account-level features an account-only model would be near-perfect; it must not be."""
    from graphguard.ml.registry import lightgbm_with
    from graphguard.ml.metrics import evaluate
    from graphguard.graph.features import ACCOUNT_FEATURES
    T = trained["T"]; m = lightgbm_with().fit(T["train"]["X"][ACCOUNT_FEATURES], T["train"]["y"])
    y, _ = T["test_seen"].reveal(trained["sel"])
    assert evaluate(y, m.score(T["test_seen"].X[ACCOUNT_FEATURES]), 0.5)["pr_auc"] < 0.9
