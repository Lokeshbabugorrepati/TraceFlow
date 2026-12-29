"""Scenario-held-out experiment (SEPARATE from the independent-graph benchmark in experiment.py).
 train / val / test_seen : only the training scenarios        test_heldout : only the held-out scenarios
Same protocol as the benchmark (shared `run_on_splits`): fit on train; tune, threshold and select on validation;
test labels stay sealed until the Selection is frozen."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
from ..generator.config import GeneratorConfig
from ..generator.generate import (generate_scenario_holdout_splits, assert_scenarios_heldout,
                                  DEFAULT_TRAIN_SCENARIOS, DEFAULT_HELDOUT_SCENARIOS)
from .experiment import run_on_splits, FEATURE_SETS
from .registry import MODELS

HELDOUT_TEST_SPLITS = ("test_seen", "test_heldout")


def run_heldout_replicate(base: GeneratorConfig, rails, models=tuple(MODELS), feature_sets=FEATURE_SETS, fcfg=None,
                          train_scenarios=DEFAULT_TRAIN_SCENARIOS, heldout_scenarios=DEFAULT_HELDOUT_SCENARIOS):
    splits = generate_scenario_holdout_splits(base, rails, train_scenarios, heldout_scenarios)
    audit = assert_scenarios_heldout(splits, heldout_scenarios, train_scenarios)      # refuses to run on a leaky design
    rows, T, sel, fitted = run_on_splits(splits, rails, models, feature_sets, fcfg, HELDOUT_TEST_SPLITS, per_scenario=True)
    for r in rows: r["experiment"] = "scenario_holdout"
    return rows, T, sel, fitted, splits, audit


def run_heldout_experiment(seeds=(42, 1042, 2042), base: GeneratorConfig | None = None, rails=None, out_path=None):
    from ..rails import RailRegistry
    rails = rails or RailRegistry.from_yaml(); base = base or GeneratorConfig()
    rows, sels, audits = [], [], {}
    for sd in seeds:
        r, _, sel, _, _, audit = run_heldout_replicate(base.with_(seed=sd), rails)
        for x in r: x["replicate_seed"] = sd
        rows += r; sels.append({"seed": sd, **sel.__dict__}); audits[sd] = audit
    payload = {"experiment": "scenario_holdout", "seeds": list(seeds), "train_scenarios": list(DEFAULT_TRAIN_SCENARIOS),
               "heldout_scenarios": list(DEFAULT_HELDOUT_SCENARIOS), "base_config": base.to_dict(), "selections_on_validation": sels,
               "scenario_audit_from_generated_labels": audits, "rows": rows,
               "note": "separate from the independent-graph benchmark; held-out scenarios never appear in train/val/test_seen"}
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True); Path(out_path).write_text(json.dumps(payload, indent=1, default=float))
    return pd.json_normalize(rows), payload
