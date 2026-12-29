"""Requirement D: time-aware snapshots; future edges never leak into earlier graphs, features or labels."""
import numpy as np, pandas as pd, pytest
from graphguard.generator.config import GeneratorConfig
from graphguard.generator.generate import generate, Dataset
from graphguard.graph.features import build_feature_table
from graphguard.graph.snapshots import snapshot, assert_no_future, observable_labels
from graphguard.ml.temporal import run_temporal


@pytest.fixture(scope="module")
def long_ds(rails):
    return generate(GeneratorConfig(seed=77, days=150, n_customers=700, n_merchants=50, n_landlords=15, n_rings=10,
                                    scenarios=("fan_in_collection", "layering_chain", "fan_out_distribution")), rails)


def cut(ds, f): return ds.meta["window_start_ts"] + f * ds.meta["config"]["days"] * 86400


def test_snapshot_contains_only_past(long_ds):
    T = cut(long_ds, 0.5); s = snapshot(long_ds, T)
    assert s.txns.ts.max() <= T and s.meta["window_end_ts"] == T and len(s.txns) < len(long_ds.txns)
    assert set(s.txns.txn_id) == set(long_ds.txns[long_ds.txns.ts <= T].txn_id)


def test_assert_no_future_catches_a_leaky_snapshot(long_ds):
    T = cut(long_ds, 0.5)
    with pytest.raises(AssertionError): assert_no_future(Dataset(long_ds.accounts, long_ds.txns, long_ds.rings, long_ds.meta), T)


def test_deliberately_injected_future_transactions_never_enter_earlier_snapshots(long_ds):
    T = cut(long_ds, 0.5); a = long_ds.accounts.account_id.tolist()
    fut = pd.DataFrame({"txn_id": [f"FUT{i}" for i in range(50)], "src": a[:50], "dst": a[50:100], "amount": 5000.0,
                        "ts": T + 1 + np.arange(50) * 100.0, "channel": "UPI", "txn_type": "P2P", "cap_inr": 1e5,
                        "is_fraud_gt": 0, "ring_id_gt": -1, "scenario_gt": ""})
    poisoned = Dataset(long_ds.accounts, pd.concat([long_ds.txns, fut]).sort_values("ts", kind="stable").reset_index(drop=True), long_ds.rings, long_ds.meta)
    s = snapshot(poisoned, T)
    assert not s.txns.txn_id.str.startswith("FUT").any() and set(s.txns.txn_id) == set(snapshot(long_ds, T).txns.txn_id)
    assert_no_future(s, T)


def test_features_at_T_are_invariant_to_future_data(long_ds, rails):
    T = cut(long_ds, 0.5); clean = snapshot(long_ds, T); a = long_ds.accounts.account_id.tolist()
    rng = np.random.default_rng(0)
    fut = pd.DataFrame({"txn_id": [f"FUT{i}" for i in range(400)], "src": rng.choice(a[:600], 400), "dst": rng.choice(a[:600], 400),
                        "amount": rng.uniform(100, 90000, 400), "ts": T + rng.uniform(1, 40 * 86400, 400), "channel": "UPI", "txn_type": "P2P",
                        "cap_inr": 1e5, "is_fraud_gt": 0, "ring_id_gt": -1, "scenario_gt": ""})
    fut = fut[fut.src != fut.dst]
    poisoned = Dataset(long_ds.accounts, pd.concat([long_ds.txns, fut]).sort_values("ts", kind="stable").reset_index(drop=True), long_ds.rings, long_ds.meta)
    X1 = build_feature_table(clean.accounts, clean.txns, rails, T)
    sp = snapshot(poisoned, T); X2 = build_feature_table(sp.accounts, sp.txns, rails, T)
    pd.testing.assert_frame_equal(X1, X2)                            # communities, pagerank, neighbours: all identical
    with pytest.raises(ValueError, match="after t_end"):                       # the feature layer itself refuses future data
        build_feature_table(poisoned.accounts, poisoned.txns, rails, T)
    leaky = build_feature_table(poisoned.accounts, poisoned.txns, rails, poisoned.txns.ts.max())   # control: WITHOUT a snapshot features change
    assert not X1.equals(leaky.loc[X1.index])


def test_nested_snapshots_train_val_test(long_ds):
    c1, c2, c3 = (cut(long_ds, f) for f in (0.4, 0.7, 1.0)); s1, s2, s3 = (snapshot(long_ds, c) for c in (c1, c2, c3))
    i1, i2, i3 = (set(s.txns.txn_id) for s in (s1, s2, s3))
    assert i1 < i2 <= i3
    later = set(long_ds.txns[(long_ds.txns.ts > c1)].txn_id); assert not (i1 & later)          # training graph has no val/test edges
    assert not (i2 & set(long_ds.txns[long_ds.txns.ts > c2].txn_id))                           # validation graph has no test edges


def test_labels_are_as_of_cutoff_and_monotone(long_ds):
    c1, c2 = cut(long_ds, 0.4), cut(long_ds, 0.7)
    l1, l2 = observable_labels(long_ds, c1), observable_labels(long_ds, c2)
    f = long_ds.txns[long_ds.txns.is_fraud_gt == 1]; mules = set(long_ds.accounts[long_ds.accounts.is_mule_gt == 1].account_id)
    first = pd.concat([f.groupby("dst").ts.min(), f[f.src.isin(mules)].groupby("src").ts.min()]).groupby(level=0).min()
    future_only = [m for m in mules if first.get(m, np.inf) > c1]
    assert future_only and all(l1.get(m, 0) == 0 for m in future_only)                         # future mules are NOT positives at T1
    assert (l2.reindex(l1.index).fillna(0) >= l1).all() and l2.sum() > l1.sum()


def test_temporal_experiment_runs_and_evaluates_only_new_mules(rails):
    rows = run_temporal(GeneratorConfig(seed=78, days=150, n_customers=900, n_merchants=60, n_landlords=20, n_rings=14,
                                        scenarios=("fan_in_collection", "layering_chain", "fan_out_distribution")), rails, models=("lightgbm",))
    assert {r["features"] for r in rows} == {"account", "account+graph"} and all(r["split"] == "temporal_test" for r in rows)
    assert all(r["train_positives"] > 0 and r["n_pos"] > 0 for r in rows)
