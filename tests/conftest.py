import pytest
from graphguard.generator.config import GeneratorConfig, ALL_SCENARIOS
from graphguard.generator.generate import generate
from graphguard.rails import RailRegistry

SMALL = dict(n_customers=700, n_merchants=50, n_landlords=15, n_rings=6)


@pytest.fixture(scope="session")
def rails():
    return RailRegistry.from_yaml()


@pytest.fixture(scope="session")
def ds_all(rails):
    return generate(GeneratorConfig(seed=5, scenarios=ALL_SCENARIOS, **SMALL), rails)


@pytest.fixture(scope="session")
def ds_big(rails):
    return generate(GeneratorConfig(seed=3, n_customers=1500, n_merchants=80, n_landlords=30, n_rings=10,
                                    scenarios=ALL_SCENARIOS), rails)


@pytest.fixture(scope="session")
def toy():
    """Hand-built dataset with REPEATED transfers between the same pair (A->B x3, B->A x1) and a chain A->B->C."""
    import pandas as pd
    from graphguard.generator.generate import Dataset
    acc = pd.DataFrame({"account_id": ["A", "B", "C"], "kind": "customer", "created_ts": [0.0, 0.0, 0.0], "is_mule_gt": 0,
                        "ring_id_gt": -1, "scenario_gt": "", "role_gt": "customer", "bank": 0, "synthetic": True})
    tx = pd.DataFrame([
        ("T1", "A", "B", 1000.0, 1e6, "UPI", "P2P"), ("T2", "A", "B", 1000.0, 1e6 + 60, "UPI", "P2P"),     # same pair, same amount
        ("T3", "A", "B", 250.5, 1e6 + 7200, "IMPS", "P2P"), ("T4", "B", "A", 40.0, 1e6 + 9000, "UPI", "P2P"),
        ("T5", "B", "C", 2100.0, 1e6 + 600, "UPI", "P2P")], columns=["txn_id", "src", "dst", "amount", "ts", "channel", "txn_type"])
    tx["cap_inr"] = 100000.0; tx["is_fraud_gt"] = 0; tx["ring_id_gt"] = -1; tx["scenario_gt"] = ""
    return Dataset(acc, tx.sort_values("ts", kind="stable").reset_index(drop=True), pd.DataFrame(), {"window_end_ts": 2e6, "synthetic": True, "config": {}})


@pytest.fixture(scope="session")
def trained(rails):
    """Small end-to-end trained bundle (train/val only drive every decision; test revealed after selection)."""
    from graphguard.ml.experiment import run_replicate
    from graphguard.ml.bundle import ModelBundle
    from graphguard.graph.features import FeatureConfig, ALL_FEATURES
    fcfg = FeatureConfig()
    base = GeneratorConfig(seed=31, n_customers=700, n_merchants=50, n_landlords=15, n_rings=8, scenarios=("fan_in_collection", "layering_chain", "fan_out_distribution"))
    from graphguard.generator.generate import generate_splits
    rows, T, sel, fitted = run_replicate(base, rails, models=("lightgbm",), feature_sets={"account+graph": ALL_FEATURES}, fcfg=fcfg)
    m, thr, cols, params, tlog = fitted[("account+graph", "lightgbm")]
    bundle = ModelBundle(m, "lightgbm", list(cols), fcfg, float(thr), {"tuning_on_validation": tlog, "chosen_params": params, "synthetic": True})
    return dict(bundle=bundle, T=T, sel=sel, rows=rows, splits=generate_splits(base, rails), tlog=tlog, params=params)
