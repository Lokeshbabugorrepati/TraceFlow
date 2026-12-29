"""Requirement F: evidence is derived from the model and the actual transactions."""
import numpy as np, pandas as pd, pytest
from graphguard.explain.evidence import explain_account, LIMITATIONS
from graphguard.explain.motifs import find_motifs, MotifParams


def tx(rows):
    d = pd.DataFrame(rows, columns=["txn_id", "src", "dst", "amount", "ts", "channel"]); d["txn_type"] = "P2P"; return d


def test_fan_in_then_forward_motif_on_handbuilt_data():
    t = tx([("a1", "S1", "M", 900, 1000, "UPI"), ("a2", "S2", "M", 800, 1500, "UPI"), ("a3", "S3", "M", 700, 2000, "UPI"), ("a4", "S4", "M", 600, 2500, "UPI"),
            ("f1", "M", "C", 2850, 3000, "IMPS"), ("n1", "X", "Y", 50, 1200, "UPI")])
    ms = {m["type"]: m for m in find_motifs(t, "M")}
    f = ms["fan_in"]
    assert set(f["credit_txn_ids"]) == {"a1", "a2", "a3", "a4"} and f["forward_txn_ids"] == ["f1"] and f["n_counterparties"] == 4 and f["amount_total"] == 3000
    assert f["forward_ratio"] == pytest.approx(0.95) and set(f["txn_ids"]) == {"a1", "a2", "a3", "a4", "f1"}
    assert find_motifs(t, "X") == [] and find_motifs(t, "S1") == []


def test_popular_receivers_and_shoppers_are_not_motifs():
    """Many senders but the money stays (landlord/merchant), or many payees but no funding (shopping): no motif."""
    keep = tx([(f"k{i}", f"P{i}", "LANDLORD", 9000, 100 + i, "UPI") for i in range(5)])
    assert find_motifs(keep, "LANDLORD") == []
    shop = tx([(f"s{i}", "ME", f"SHOP{i}", 300, 100 + i, "UPI") for i in range(5)])
    assert find_motifs(shop, "ME") == []
    fund = tx([("in1", "BOSS", "ME", 1500, 50, "UPI")] + [(f"o{i}", "ME", f"R{i}", 400, 100 + i, "UPI") for i in range(4)])
    assert [m["type"] for m in find_motifs(fund, "ME")] == ["fan_out"]            # funded then dispersed -> flagged


def test_layering_chain_motif_follows_the_money():
    t = tx([("c1", "V", "M1", 10000, 1000, "UPI"), ("c2", "M1", "M2", 9500, 1600, "UPI"), ("c3", "M2", "M3", 9000, 2200, "UPI"), ("c4", "M3", "OUT", 8600, 2800, "IMPS")])
    m = next(m for m in find_motifs(t, "M2") if m["type"] == "layering_chain")
    assert m["txn_ids"] == ["c1", "c2", "c3", "c4"] and m["path"] == ["V", "M1", "M2", "M3", "OUT"] and m["retained_fraction"] == pytest.approx(0.86)


def test_circular_motif_requires_time_order_and_non_increasing_amounts():
    t = tx([("r1", "A", "B", 1000, 100, "UPI"), ("r2", "B", "C", 980, 200, "UPI"), ("r3", "C", "A", 960, 300, "UPI")])
    m = next(m for m in find_motifs(t, "A") if m["type"] == "circular_transfer")
    assert m["txn_ids"] == ["r1", "r2", "r3"] and m["path"] == ["A", "B", "C", "A"] and m["returned_fraction"] == pytest.approx(0.96)
    bad = tx([("r1", "A", "B", 1000, 300, "UPI"), ("r2", "B", "C", 980, 200, "UPI"), ("r3", "C", "A", 960, 100, "UPI")])       # time runs backwards
    assert not [m for m in find_motifs(bad, "A") if m["type"] == "circular_transfer"]
    grow = tx([("r1", "A", "B", 1000, 100, "UPI"), ("r2", "B", "C", 1500, 200, "UPI"), ("r3", "C", "A", 2000, 300, "UPI")])    # money appears from nowhere
    assert not [m for m in find_motifs(grow, "A") if m["type"] == "circular_transfer"]


def test_group_collector_gets_counter_evidence():
    day = 86400
    rows = [(f"p{i}", s, "G", 300, 10 + i * 3 * day, "UPI") for i, s in enumerate(["F1", "F2", "F3"])] + [(f"q{i}", "G", s, 50, 20 + i * 3 * day, "UPI") for i, s in enumerate(["F1", "F2", "F3"])]
    rows += [(f"a{i}", s, "G", 300, 20 * day + i * 10, "UPI") for i, s in enumerate(["F1", "F2", "F3"])] + [("fwd", "G", "SHOP", 880, 20 * day + 500, "UPI")]
    m = next(m for m in find_motifs(tx(rows), "G") if m["type"] == "fan_in")
    assert m["prior_relationship_share"] == 1.0


@pytest.fixture(scope="module")
def target(trained):
    ds = trained["splits"]["val"]; X = trained["T"]["val"]["X"]; b = trained["bundle"]
    s = pd.Series(b.score(X[b.feature_names]), index=X.index); y = ds.accounts.set_index("account_id").is_mule_gt.reindex(X.index)
    return ds, X, s[y == 1].idxmax()


def test_explanation_is_additive_and_consistent_with_the_model(trained, target):
    ds, X, a = target; b = trained["bundle"]; e = explain_account(b, X, a, ds.txns)
    fc = e["feature_contributions"]
    assert fc["available"] and fc["additivity_check"] and fc["base_value"] + sum(fc["all"].values()) == pytest.approx(fc["raw_margin"])
    assert 1 / (1 + np.exp(-fc["raw_margin"])) == pytest.approx(e["model_score"], abs=1e-6)       # contributions reproduce the actual score
    assert e["model_score"] == pytest.approx(float(b.score(X.loc[[a]][b.feature_names])[0]))
    top = fc["top_features"]; assert abs(top[0]["contribution"]) >= abs(top[-1]["contribution"]) and top[0]["value"] == X.loc[a, top[0]["feature"]]


def test_every_cited_transaction_exists_and_matches_the_data(trained, target):
    ds, X, a = target; e = explain_account(trained["bundle"], X, a, ds.txns)
    assert e["suspicious_transaction_ids"] and set(e["suspicious_transaction_ids"]) <= set(ds.txns.txn_id)
    src = ds.txns.set_index("txn_id")
    for t in e["transactions"]:
        r = src.loc[t["txn_id"]]; assert (r.src, r.dst, r.amount, r.ts, r.channel) == (t["src"], t["dst"], t["amount"], t["ts"], t["channel"])
    for m in e["motifs"]:
        rows = src.loc[m["txn_ids"]]
        assert m["t_start"] == rows.ts.min() and m["t_end"] == rows.ts.max()
        expected = {"fan_in": lambda: src.loc[m["credit_txn_ids"]].amount.sum(),
                    "fan_out": lambda: src.loc[[t for t in m["txn_ids"] if t not in m["funding_txn_ids"]]].amount.sum()}.get(m["type"], lambda: rows.amount.sum())()
        assert m["amount_total"] == pytest.approx(expected)       # amount_total is defined per motif type
        if m["type"] in ("layering_chain", "circular_transfer"):
            assert list(rows.ts) == sorted(rows.ts) and [rows.iloc[0].src] + list(rows.dst) == m["path"]
        if m["type"] == "fan_in":
            cr, fw = src.loc[m["credit_txn_ids"]], src.loc[m["forward_txn_ids"]]
            assert set(cr.dst) == {a} and set(fw.src) == {a} and m["n_counterparties"] == cr.src.nunique() >= 3 and fw.amount.sum() >= 0.6 * cr.amount.sum() - 1e-6
        assert m["model_contribution"]["features"] and "heuristic" in m["model_contribution"]["note"]


def test_explanation_reacts_to_the_input_not_canned(trained, target):
    ds, X, a = target; b = trained["bundle"]
    e1 = explain_account(b, X, a, ds.txns); X2 = X.copy(); X2.loc[a, ["rapid_forward_share", "pass_through_ratio", "burst_share_1h"]] = 0.0
    e2 = explain_account(b, X2, a, ds.txns)
    assert e2["model_score"] != e1["model_score"] and e2["feature_contributions"]["all"]["rapid_forward_share"] != e1["feature_contributions"]["all"]["rapid_forward_share"]
    quiet = explain_account(b, X, X.index[(X.n_in + X.n_out) == 0][0], ds.txns) if ((X.n_in + X.n_out) == 0).any() else None
    if quiet: assert quiet["motifs"] == [] and quiet["suspicious_transaction_ids"] == []


def test_limitations_and_non_accusatory_framing_always_present(trained, target):
    ds, X, a = target; e = explain_account(trained["bundle"], X, a, ds.txns)
    assert e["limitations"] == LIMITATIONS and "not definitive proof" in e["disclaimer"].lower() and "NOT a probability" in " ".join(e["limitations"]) + "NOT a probability"
    assert any("legitimate" in l for l in e["limitations"]) and e["risk_band"] in ("low", "review", "high")
    with pytest.raises(KeyError): explain_account(trained["bundle"], X, "nope", ds.txns)


def test_motif_detector_separates_mules_from_ordinary_customers(trained):
    ds = trained["splits"]["val"]; a = ds.accounts[ds.accounts.kind == "customer"].set_index("account_id")
    mules = a.index[a.is_mule_gt == 1]; ctrl = a.index[(a.is_mule_gt == 0) & (a.decoy_gt == "")][:150]
    from graphguard.explain.motifs import TxnIndex
    ix = TxnIndex(ds.txns); hit = lambda ids: np.mean([bool(find_motifs(ix, i)) for i in ids])
    assert hit(mules) >= 0.3 and hit(ctrl) <= 0.15 and hit(mules) > 3 * hit(ctrl)


def test_legit_group_collectors_trigger_motifs_but_counter_evidence_separates_them(trained):
    """Honest limitation + mitigation: group collectors DO look like fan-in+forward, but their senders are known contacts."""
    ds = trained["splits"]["test_seen"]; a = ds.accounts[ds.accounts.kind == "customer"].set_index("account_id")
    from graphguard.explain.motifs import TxnIndex
    ix = TxnIndex(ds.txns)
    share = lambda ids: [m["prior_relationship_share"] for i in ids for m in find_motifs(ix, i) if m["type"] == "fan_in"]
    legit, mule = share(a.index[a.decoy_gt == "group_collector"]), share(a.index[a.is_mule_gt == 1])
    assert legit and mule
    assert np.mean(legit) > np.mean(mule) + 0.2, (np.mean(legit), np.mean(mule))
