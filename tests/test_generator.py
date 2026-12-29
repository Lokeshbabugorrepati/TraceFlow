import networkx as nx, numpy as np, pandas as pd, pytest
from graphguard.generator.config import GeneratorConfig, ALL_SCENARIOS
from graphguard.generator.generate import generate, generate_splits, Dataset
from graphguard.generator.validate import validate_dataset

SMALL = dict(n_customers=700, n_merchants=50, n_landlords=15, n_rings=6)


def test_reproducible_with_same_seed(rails):
    a = generate(GeneratorConfig(seed=11, **SMALL), rails); b = generate(GeneratorConfig(seed=11, **SMALL), rails)
    pd.testing.assert_frame_equal(a.txns, b.txns); pd.testing.assert_frame_equal(a.accounts, b.accounts)


def test_different_seed_differs(rails):
    a = generate(GeneratorConfig(seed=11, **SMALL), rails); b = generate(GeneratorConfig(seed=12, **SMALL), rails)
    assert len(a.txns) != len(b.txns) or not a.txns.amount.equals(b.txns.amount)


@pytest.mark.parametrize("scenario", ALL_SCENARIOS)
def test_each_scenario_valid_and_labelled(rails, scenario):
    ds = generate(GeneratorConfig(seed=7, scenarios=(scenario,), **SMALL), rails)
    assert validate_dataset(ds, rails) == []
    assert set(ds.rings.scenario) == {scenario}
    assert (ds.accounts.is_mule_gt.sum()) == ds.rings.n_mules.sum()


def test_all_account_kinds_and_decoys_present(ds_big):
    a = ds_big.accounts
    assert {"customer", "merchant", "employer", "landlord"} <= set(a.kind)
    assert {"group_collector", "landlord", "legit_dormant", "high_value_p2m"} <= set(a.decoy_gt)
    assert {"mule_receiver", "mule_relay", "mule_cashout", "victim"} <= set(a.role_gt)


def test_channels_and_types_vary(ds_big):
    assert set(ds_big.txns.channel) == {"UPI", "IMPS", "NEFT"}
    assert {"P2P", "P2M", "PAYROLL", "RENT"} <= set(ds_big.txns.txn_type)


def test_validator_flags_fraud_to_non_mule(ds_all, rails):
    bad = ds_all.txns.copy(); i = bad.index[bad.is_fraud_gt == 1][0]
    bad.loc[i, "dst"] = ds_all.accounts[ds_all.accounts.kind == "merchant"].account_id.iloc[0]
    assert validate_dataset(Dataset(ds_all.accounts, bad, ds_all.rings, ds_all.meta), rails)


def test_validator_flags_amount_above_cap(ds_all, rails):
    bad = ds_all.txns.copy(); i = bad.index[bad.channel == "UPI"][0]
    bad.loc[i, "amount"] = bad.loc[i, "cap_inr"] + 1
    assert "amount exceeds applicable rail cap" in validate_dataset(Dataset(ds_all.accounts, bad, ds_all.rings, ds_all.meta), rails)


def test_validator_flags_forwarding_before_receiving(ds_all, rails):
    bad = ds_all.txns.copy()
    f = bad[(bad.is_fraud_gt == 1)]
    mules = set(ds_all.accounts[ds_all.accounts.is_mule_gt == 1].account_id)
    hop = f[f.src.isin(mules)].iloc[0]
    bad.loc[hop.name, "ts"] = ds_all.meta["window_start_ts"] + 1.0
    bad = bad.sort_values("ts", kind="stable").reset_index(drop=True)
    assert any("not received" in p for p in validate_dataset(Dataset(ds_all.accounts, bad, ds_all.rings, ds_all.meta), rails))


def test_validator_flags_label_inconsistency(ds_all, rails):
    acc = ds_all.accounts.copy(); i = acc.index[acc.is_mule_gt == 1][0]
    acc.loc[i, "is_mule_gt"] = 0
    assert validate_dataset(Dataset(acc, ds_all.txns, ds_all.rings, ds_all.meta), rails)


def test_flows_conserve_money_per_mule(ds_all):
    f = ds_all.txns[ds_all.txns.is_fraud_gt == 1]
    mules = set(ds_all.accounts[ds_all.accounts.is_mule_gt == 1].account_id)
    inn, out = f.groupby("dst").amount.sum(), f.groupby("src").amount.sum()
    both = [m for m in mules if m in inn.index and m in out.index]
    assert both and all(out[m] <= inn[m] + 1e-6 for m in both)


def test_victims_are_strangers_not_contacts(ds_big):
    t = ds_big.txns; mules = set(ds_big.accounts[ds_big.accounts.is_mule_gt == 1].account_id)
    dep = t[(t.is_fraud_gt == 1) & ~t.src.isin(mules)]
    legit = t[t.is_fraud_gt == 0]
    pairs = set(zip(legit.src, legit.dst)) | set(zip(legit.dst, legit.src))
    share = np.mean([(s, d) in pairs for s, d in zip(dep.src, dep.dst)])
    assert share < 0.05


def test_scenario_structure_is_what_it_claims(rails):
    for sc in ALL_SCENARIOS:
        ds = generate(GeneratorConfig(seed=9, scenarios=(sc,), **SMALL), rails)
        f = ds.txns[ds.txns.is_fraud_gt == 1]
        mules = set(ds.accounts[ds.accounts.is_mule_gt == 1].account_id)
        for rid, g in f.groupby("ring_id_gt"):
            M = nx.DiGraph([(s, d) for s, d in zip(g.src, g.dst) if s in mules])
            if sc == "circular_flow":
                assert any(True for _ in nx.simple_cycles(M)), "no directed cycle in circular ring"
            if sc == "layering_chain":
                depth = int(ds.rings.set_index("ring_id").depth[rid])
                assert nx.is_directed_acyclic_graph(M)
                assert nx.dag_longest_path_length(M) >= depth
            if sc in ("fan_in_collection", "fan_out_distribution"):
                assert max(dict(M.in_degree()).values()) >= 2 or max(dict(M.out_degree()).values()) >= 2


def test_threshold_proximity_alone_is_not_a_label(ds_big, rails):
    """Near-limit amounts appear in both classes: the label can't be inferred from amount alone."""
    t = ds_big.txns; thr = 0.85 * rails.cap("UPI_P2P")
    near = t[(t.channel == "UPI") & (t.amount >= thr)]
    ids = set(near.src) | set(near.dst)
    labels = ds_big.accounts.set_index("account_id").is_mule_gt.reindex(list(ids))
    assert (labels == 1).sum() >= 3 and (labels == 0).sum() >= 3


def test_splits_are_independent_and_disjoint(rails):
    base = GeneratorConfig(**SMALL)
    sp = generate_splits(base, rails)
    ids = [set(d.accounts.account_id) for d in sp.values()]
    for i in range(4):
        for j in range(i + 1, 4):
            assert not (ids[i] & ids[j])
    assert len({d.meta["seed"] for d in sp.values()}) == 4
    for name in ("train", "val", "test_seen"):
        assert "circular_flow" not in sp[name].meta["config"]["scenarios"]
        assert "circular_flow" not in set(sp[name].rings.scenario)
    assert "circular_flow" in sp["test_unseen"].meta["config"]["scenarios"]
    assert tuple(sp["test_unseen"].meta["config"]["chain_depth_range"]) == (4, 6)
    for d in sp.values():
        assert validate_dataset(d, rails) == []


def test_save_load_roundtrip(tmp_path, ds_all):
    ds_all.save(tmp_path)
    ld = Dataset.load(tmp_path)
    assert len(ld.txns) == len(ds_all.txns) and list(ld.accounts.account_id) == list(ds_all.accounts.account_id)
    assert ld.meta["synthetic"] is True and "disclaimer" in ld.meta


def test_invalid_config_rejected():
    with pytest.raises(ValueError):
        GeneratorConfig(scenarios=("nope",)).validate()
    with pytest.raises(ValueError):
        GeneratorConfig(n_customers=10).validate()
