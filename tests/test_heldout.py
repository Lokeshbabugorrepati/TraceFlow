"""Scenario-held-out evaluation: held-out scenarios never appear in train/val/test_seen, verified on the GENERATED labels."""
import numpy as np, pandas as pd, pytest
import graphguard.ml.experiment as E
import graphguard.ml.registry as R
from graphguard.generator.config import GeneratorConfig
from graphguard.generator.generate import (generate_splits, generate_scenario_holdout_splits, audit_split_scenarios, assert_scenarios_heldout,
                                           SPLIT_OFFSETS, SPLIT_PREFIX, HOLDOUT_OFFSETS, HOLDOUT_PREFIX, DEFAULT_TRAIN_SCENARIOS, DEFAULT_HELDOUT_SCENARIOS)
from graphguard.generator.validate import validate_dataset
from graphguard.graph.features import ALL_FEATURES
from graphguard.ml.heldout import run_heldout_replicate
from graphguard.ml.metrics import evaluate, evaluate_by_scenario
from graphguard.ml.protocol import SealedTest

BASE = GeneratorConfig(seed=11, n_customers=700, n_merchants=50, n_landlords=15, n_rings=8)
TRAIN, HELD = set(DEFAULT_TRAIN_SCENARIOS), set(DEFAULT_HELDOUT_SCENARIOS)
SMALL = dict(models=("lightgbm", "logreg"), feature_sets={"account+graph": ALL_FEATURES})


@pytest.fixture(scope="module")
def hs(rails): return generate_scenario_holdout_splits(BASE, rails)


@pytest.fixture(scope="module")
def hx(rails): return run_heldout_replicate(BASE, rails, **SMALL)


# ---------------------------------------------------------------- design
def test_default_scenario_sets_are_disjoint_and_cover_every_scenario():
    from graphguard.generator.config import ALL_SCENARIOS
    assert TRAIN == {"fan_in_collection", "fan_out_distribution"} and HELD == {"layering_chain", "circular_flow"}
    assert not TRAIN & HELD and TRAIN | HELD == set(ALL_SCENARIOS)


@pytest.mark.parametrize("train,held", [(("fan_in_collection",), ("fan_in_collection", "circular_flow")), ((), ("circular_flow",)), (("fan_in_collection",), ())])
def test_overlapping_or_empty_scenario_sets_rejected(rails, train, held):
    with pytest.raises(ValueError): generate_scenario_holdout_splits(BASE, rails, train, held)


def test_too_few_rings_to_cover_heldout_scenarios_rejected(rails):
    with pytest.raises(ValueError, match="cannot cover"): generate_scenario_holdout_splits(BASE.with_(n_rings=1), rails)


# ---------------------------------------------------------------- actual generated labels
def test_actual_generated_scenarios_match_the_split_design(hs):
    rep = audit_split_scenarios(hs)
    assert set(rep) == {"train", "val", "test_seen", "test_heldout"} and all(v["consistent"] for v in rep.values())   # rings == mule accounts == fraud txns
    for k in ("train", "val", "test_seen"):
        assert set(rep[k]["scenarios"]) <= TRAIN and not set(rep[k]["scenarios"]) & HELD, k
    assert set(rep["test_heldout"]["scenarios"]) == HELD                                                              # ALL held-out scenarios present, nothing else
    seen = set().union(*(set(rep[k]["scenarios"]) for k in ("train", "val", "test_seen")))
    assert not seen & set(rep["test_heldout"]["scenarios"])


def test_labels_are_read_from_data_not_config(hs):
    """Fraud transactions, mule accounts and the ring table must all carry the same scenario, per ring."""
    for k, d in hs.items():
        ring_sc = d.rings.set_index("ring_id").scenario
        f = d.txns[d.txns.is_fraud_gt == 1]
        assert (f.scenario_gt.to_numpy() == ring_sc.reindex(f.ring_id_gt).to_numpy()).all(), k
        m = d.accounts[d.accounts.is_mule_gt == 1]
        assert (m.scenario_gt.to_numpy() == ring_sc.reindex(m.ring_id_gt).to_numpy()).all(), k
    assert set(hs["test_heldout"].txns[hs["test_heldout"].txns.is_fraud_gt == 1].scenario_gt) == HELD


def test_audit_catches_contamination(hs):
    bad = {k: d for k, d in hs.items()}
    contaminated = hs["train"].accounts.copy(); i = contaminated.index[contaminated.is_mule_gt == 1][0]; contaminated.loc[i, "scenario_gt"] = "circular_flow"
    bad["train"] = type(hs["train"])(contaminated, hs["train"].txns, hs["train"].rings, hs["train"].meta)
    with pytest.raises(AssertionError): assert_scenarios_heldout(bad, HELD, TRAIN)                       # label sources disagree / held-out leaked
    rings = hs["test_heldout"].rings.copy(); rings.loc[rings.index[0], "scenario"] = "fan_in_collection"
    bad2 = {**hs, "test_heldout": type(hs["train"])(hs["test_heldout"].accounts, hs["test_heldout"].txns, rings, hs["test_heldout"].meta)}
    with pytest.raises(AssertionError): assert_scenarios_heldout(bad2, HELD, TRAIN)
    assert_scenarios_heldout(hs, HELD, TRAIN)                                                           # untouched design passes


def test_all_splits_are_valid_datasets(hs, rails):
    for k, d in hs.items(): assert validate_dataset(d, rails) == [], k


def test_the_original_test_unseen_was_only_partially_unseen(rails):
    """Documents the defect that motivated this experiment: in the benchmark, layering_chain and fan_in_collection are also training scenarios."""
    old = generate_splits(BASE, rails)
    train_val = set(old["train"].meta["config"]["scenarios"]) | set(old["val"].meta["config"]["scenarios"])
    cfg_unseen = set(old["test_unseen"].meta["config"]["scenarios"])
    assert cfg_unseen & train_val == {"layering_chain", "fan_in_collection"} and cfg_unseen - train_val == {"circular_flow"}
    with pytest.raises(AssertionError):                                                                  # the new audit rejects that design
        assert_scenarios_heldout(old, cfg_unseen, train_val, test_name="test_unseen")


# ---------------------------------------------------------------- independence
def test_accounts_seeds_and_prefixes_are_independent(hs, rails):
    ids = {k: set(d.accounts.account_id) for k, d in hs.items()}; ks = list(ids)
    assert all(not (ids[a] & ids[b]) for i, a in enumerate(ks) for b in ks[i + 1:])
    old = generate_splits(BASE, rails)                                                                   # also disjoint from the benchmark's graphs
    assert all(not (ids[a] & set(d.accounts.account_id)) for a in ks for d in old.values())
    seeds = [d.meta["seed"] for d in hs.values()]; assert len(set(seeds)) == 4
    assert not set(seeds) & {d.meta["seed"] for d in old.values()}
    assert not set(HOLDOUT_OFFSETS.values()) & set(SPLIT_OFFSETS.values()) and not set(HOLDOUT_PREFIX.values()) & set(SPLIT_PREFIX.values())


def test_only_the_scenario_differs_between_splits(hs):
    ignore = {"seed", "id_prefix", "scenarios"}
    ref = {k: v for k, v in hs["train"].meta["config"].items() if k not in ignore}
    for k, d in hs.items(): assert {a: b for a, b in d.meta["config"].items() if a not in ignore} == ref, k


# ---------------------------------------------------------------- protocol
def test_heldout_labels_sealed_and_selection_precedes_reveal(rails, monkeypatch):
    log = []
    orig_reveal, orig_sel = SealedTest.reveal, E.select_on_validation
    monkeypatch.setattr(SealedTest, "reveal", lambda self, sel: (log.append(("reveal", self.name)), orig_reveal(self, sel))[1])
    monkeypatch.setattr(E, "select_on_validation", lambda rows: (log.append(("select", {r["split"] for r in rows})), orig_sel(rows))[1])
    rows, T, sel, *_ = run_heldout_replicate(BASE, rails, **SMALL)
    assert log[0] == ("select", {"val"}) and [k for k, _ in log[1:]] == ["reveal"] * 4 and {n for _, n in log[1:]} == {"test_seen", "test_heldout"}
    with pytest.raises(PermissionError): T["test_heldout"].y


def test_models_are_fitted_on_training_rows_only(rails, monkeypatch):
    seen = []
    orig = R.SkModel.fit; monkeypatch.setattr(R.SkModel, "fit", lambda self, X, y=None: (seen.append(set(X.index)), orig(self, X, y))[1])
    _, T, *_ = run_heldout_replicate(BASE, rails, **SMALL)
    train = set(T["train"]["X"].index); other = set(T["val"]["X"].index) | set(T["test_seen"].X.index) | set(T["test_heldout"].X.index)
    assert seen and all(s <= train for s in seen) and not (train & other)                                # incl. the hyper-parameter search fits


def test_test_labels_cannot_influence_any_decision(rails, monkeypatch):
    """Randomise the sealed test labels: selection, tuned params, thresholds and validation metrics must be IDENTICAL; only test metrics may change."""
    def run():
        rows, T, sel, *_ = run_heldout_replicate(BASE, rails, **SMALL); return rows, sel
    rows1, sel1 = run()
    orig = SealedTest.reveal
    def scrambled(self, s):
        y, sc = orig(self, s); p = np.random.default_rng(0).permutation(len(y)); return y[p], sc[p]
    monkeypatch.setattr(SealedTest, "reveal", scrambled)
    rows2, sel2 = run()
    assert sel1 == sel2
    key = lambda r: (r["model"], r["features"], r["split"])
    d1, d2 = {key(r): r for r in rows1}, {key(r): r for r in rows2}
    for k in d1:
        assert d1[k]["threshold"] == d2[k]["threshold"] and d1[k]["params"] == d2[k]["params"], k
        if k[2] == "val": assert d1[k]["pr_auc"] == d2[k]["pr_auc"]
    assert any(d1[k]["pr_auc"] != d2[k]["pr_auc"] for k in d1 if k[2] == "test_heldout")                 # test metrics DO react to test labels


def test_shuffled_training_labels_destroy_heldout_performance(rails):
    _, T, sel, _, _, _ = run_heldout_replicate(BASE, rails, **SMALL)
    m = R.lightgbm_with().fit(T["train"]["X"], np.random.default_rng(0).permutation(T["train"]["y"]))
    y, _ = T["test_heldout"].reveal(sel); r = evaluate(y, m.score(T["test_heldout"].X[T["train"]["X"].columns]), 0.5)
    assert r["pr_auc"] < 3 * r["n_pos"] / r["n"]


def test_heldout_rows_are_labelled_and_report_per_scenario_metrics(hx):
    rows, T, sel, fitted, splits, audit = hx
    assert {r["split"] for r in rows} == {"val", "test_seen", "test_heldout"} and all(r["experiment"] == "scenario_holdout" for r in rows)
    assert sel.chosen_on == "validation"
    for r in rows:
        if r["split"] == "test_heldout": assert set(r["metrics_by_scenario"]) == HELD and set(r["recall_by_scenario"]) == HELD
        if r["split"] == "test_seen": assert set(r["metrics_by_scenario"]) <= TRAIN
        if r["split"] == "val": assert "metrics_by_scenario" not in r
    for m in ("lightgbm", "logreg"):
        thr = {r["split"]: r["threshold"] for r in rows if r["model"] == m}; assert len(set(thr.values())) == 1     # one threshold, chosen on val
    assert audit["test_heldout"]["scenarios"] == sorted(HELD)


def test_per_scenario_metric_arithmetic():
    out = evaluate_by_scenario([1, 1, 1, 0, 0, 0], [.9, .8, .1, .2, .7, .3], ["a", "a", "b", "", "", ""], 0.5)
    assert out["a"]["n"] == 5 and out["a"]["recall"] == 1.0 and out["a"]["precision"] == pytest.approx(2 / 3)
    assert out["b"]["n"] == 4 and out["b"]["recall"] == 0.0 and out["b"]["pr_auc"] == pytest.approx(0.25)


# ---------------------------------------------------------------- existing benchmark untouched
def test_existing_benchmark_contract_unchanged(rails):
    assert SPLIT_OFFSETS == {"train": 0, "val": 1, "test_seen": 2, "test_unseen": 3} and E.TEST_SPLITS == ("test_seen", "test_unseen")
    rows, *_ = E.run_replicate(BASE, rails, **SMALL)
    assert {r["split"] for r in rows} == {"val", "test_seen", "test_unseen"}
    assert not any("metrics_by_scenario" in r or "experiment" in r for r in rows)                       # default output schema unchanged
