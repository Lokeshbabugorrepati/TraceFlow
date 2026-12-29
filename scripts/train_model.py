"""Train + save the model bundle:  python scripts/train_model.py [--seed 42] [--out models/default] [--customers 2000]
Training uses ONLY the `train` split; hyper-parameters and threshold use ONLY `val`; test metrics are computed last."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from graphguard.generator.config import GeneratorConfig
from graphguard.ml.experiment import run_replicate
from graphguard.ml.bundle import ModelBundle
from graphguard.graph.features import FeatureConfig, ALL_FEATURES
from graphguard.rails import RailRegistry

ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--out", default="models/default")
ap.add_argument("--customers", type=int, default=2000); a = ap.parse_args()
rails = RailRegistry.from_yaml(); fcfg = FeatureConfig()
base = GeneratorConfig(seed=a.seed, n_customers=a.customers, n_merchants=max(40, a.customers // 16), n_landlords=max(15, a.customers // 50))
rows, T, sel, fitted = run_replicate(base, rails, models=("lightgbm",), feature_sets={"account+graph": ALL_FEATURES}, fcfg=fcfg)
m, thr, cols, params, tlog = fitted[("account+graph", "lightgbm")]
val = next(r for r in rows if r["split"] == "val"); tests = {r["split"]: {k: r[k] for k in ("pr_auc", "roc_auc", "precision", "recall", "f1", "fpr")} for r in rows if r["split"] != "val"}
meta = {"trained_on": {"split": "train", "seed": a.seed, "n": len(T["train"]["y"]), "positives": int(T["train"]["y"].sum())},
        "tuning_on_validation": tlog, "chosen_params": params, "validation": {k: val[k] for k in ("pr_auc", "roc_auc", "precision", "recall", "f1", "fpr")},
        "test_final_evaluation": tests, "rails": rails.provenance(), "synthetic": True}
ModelBundle(m, "lightgbm", list(cols), fcfg, float(thr), meta).save(a.out)
print("saved", a.out, "| val PR-AUC", round(val["pr_auc"], 3), "| test", {k: round(v["pr_auc"], 3) for k, v in tests.items()})
