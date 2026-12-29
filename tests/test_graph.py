import inspect, numpy as np, pandas as pd, pytest
from graphguard.graph import features as F
from graphguard.graph.build import build_digraph, aggregate_edges
from graphguard.graph.communities import (detect_communities, anomalous_subgraph_communities, ring_recovery,
                                          community_table, METHODS)


@pytest.fixture(scope="module")
def feats(ds_big, rails):
    lab, _ = detect_communities(ds_big.accounts, ds_big.txns, "louvain", seed=1)
    return F.compute_features(ds_big, rails, lab), lab


def test_digraph_matches_transactions(ds_big):
    G = build_digraph(ds_big.accounts, ds_big.txns)
    e = aggregate_edges(ds_big.txns)
    assert G.number_of_nodes() == len(ds_big.accounts) and G.number_of_edges() == len(e)
    assert abs(sum(d["amount"] for *_, d in G.edges(data=True)) - ds_big.txns.amount.sum()) < 1e-3
    assert sum(d["n_txn"] for *_, d in G.edges(data=True)) == len(ds_big.txns)


def test_features_never_touch_ground_truth_columns():
    """AST check (docstrings excluded): no feature/community-detection code may reference *_gt columns.
    ring_recovery is the single evaluation-only function allowed to read ground truth."""
    import ast
    from graphguard.graph import communities as C
    for mod in (F, C):
        tree = ast.parse(inspect.getsource(mod))
        for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
            if fn.name == "ring_recovery":
                continue
            body = fn.body[1:] if ast.get_docstring(fn) else fn.body
            names = {n.attr for b in body for n in ast.walk(b) if isinstance(n, ast.Attribute)}
            names |= {n.value for b in body for n in ast.walk(b) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
            assert not [x for x in names if x.endswith("_gt")], f"{mod.__name__}.{fn.name} reads ground truth"


def test_feature_groups_cover_all_columns(feats):
    X, _ = feats
    assert list(X.columns) == F.ALL_FEATURES
    assert not set(F.ACCOUNT_FEATURES) & set(F.GRAPH_FEATURES)
    assert np.isfinite(X.to_numpy()).all() and len(X) > 0


def test_feature_values_are_correct_on_toy_graph(rails):
    """Hand-checkable example: A pays B 1000, B forwards 900 to C 10 minutes later."""
    from graphguard.generator.generate import Dataset
    acc = pd.DataFrame({"account_id": ["A", "B", "C"], "created_ts": [0.0] * 3})
    t = pd.DataFrame({"src": ["A", "B"], "dst": ["B", "C"], "ts": [1e6, 1e6 + 600], "amount": [1000.0, 900.0],
                      "channel": ["UPI", "UPI"]})
    ds = Dataset(acc, t, pd.DataFrame(), {"window_end_ts": 2e6})
    X = F.compute_features(ds, rails, {"A": 0, "B": 0, "C": 0})
    assert X.loc["B", "rapid_forward_share"] == pytest.approx(0.9)
    assert X.loc["B", "pass_through_ratio"] == pytest.approx(0.9)
    assert X.loc["B", "in_deg"] == 1 and X.loc["B", "out_deg"] == 1
    assert X.loc["A", "rapid_forward_share"] == 0 and X.loc["C", "out_deg"] == 0
    assert X.loc["A", "nbr_out_mean_rapid"] == pytest.approx(0.9)   # A sees B's behaviour; B alone does not


def test_cycle_feature_detects_directed_triangle(rails):
    from graphguard.generator.generate import Dataset
    acc = pd.DataFrame({"account_id": list("ABCD"), "created_ts": [0.0] * 4})
    t = pd.DataFrame({"src": list("ABCD"[:3]) + ["A"], "dst": ["B", "C", "A", "D"], "ts": [1.0, 2.0, 3.0, 4.0],
                      "amount": [10.0] * 4, "channel": ["UPI"] * 4})
    ds = Dataset(acc, t, pd.DataFrame(), {"window_end_ts": 10.0})
    X = F.compute_features(ds, rails, {a: 0 for a in "ABCD"})
    assert X.loc[["A", "B", "C"], "cycle3_count"].eq(1).all() and X.loc["D", "cycle3_count"] == 0


def test_mule_signal_is_present_but_not_perfect(feats, ds_big):
    X, _ = feats
    y = ds_big.accounts.set_index("account_id").is_mule_gt.reindex(X.index)
    assert X.rapid_forward_share[y == 1].median() > X.rapid_forward_share[y == 0].median()
    assert (X.rapid_forward_share[y == 0] > 0.3).sum() >= 1   # hard negatives exist


@pytest.mark.parametrize("m", METHODS)
def test_community_detection_deterministic(ds_big, m):
    a, _ = detect_communities(ds_big.accounts, ds_big.txns, m, seed=2)
    b, _ = detect_communities(ds_big.accounts, ds_big.txns, m, seed=2)
    assert a == b and set(a) == set(ds_big.accounts.account_id)


def test_unknown_method_rejected(ds_big):
    with pytest.raises(ValueError):
        detect_communities(ds_big.accounts, ds_big.txns, "kmeans")


def test_full_graph_communities_are_not_assumed_fraudulent(ds_big, feats):
    """Most communities contain no mule at all: a connected group is not evidence of fraud."""
    X, lab = feats
    s = pd.Series(lab); y = ds_big.accounts.set_index("account_id").is_mule_gt.reindex(s.index)
    share_clean = (y.groupby(s).sum() == 0).mean()
    assert share_clean > 0.3


def test_anomalous_subgraph_is_precise(ds_big, feats):
    X, _ = feats
    sl, seeds = anomalous_subgraph_communities(ds_big.accounts, ds_big.txns, X, top_frac=0.03, method="louvain", seed=1)
    y = ds_big.accounts.set_index("account_id").is_mule_gt.reindex(list(sl))
    assert y.mean() >= 0.6          # a-priori bar; measured value is reported in docs
    rr = ring_recovery(ds_big.accounts, sl)
    assert {"recall", "purity", "scenario"} <= set(rr.columns)


def test_community_table_stats_are_consistent(ds_big, feats):
    X, lab = feats
    t = community_table(ds_big.accounts, ds_big.txns, lab, X)
    assert t.n_accounts.sum() == len(lab)
    assert t.internal_flow_share.between(0, 1).all() and t.density.between(0, 1).all()
    assert "suspicion_score" in t
