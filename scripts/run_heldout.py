"""Scenario-held-out experiment:  python scripts/run_heldout.py --seeds 42 --out results/heldout_seed42.json   (repeat per seed)
Train/val/test_seen: fan_in_collection + fan_out_distribution | test_heldout: layering_chain + circular_flow."""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from graphguard.generator.config import GeneratorConfig
from graphguard.ml.heldout import run_heldout_experiment
ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1042, 2042])
ap.add_argument("--customers", type=int, default=2000); ap.add_argument("--out", default="results/heldout_seed42.json"); a = ap.parse_args()
base = GeneratorConfig(n_customers=a.customers, n_merchants=max(40, a.customers // 16), n_landlords=max(15, a.customers // 50))
df, payload = run_heldout_experiment(tuple(a.seeds), base, out_path=a.out)
print("saved", a.out, "| selections:", [(s["seed"], s["model"], s["feature_set"]) for s in payload["selections_on_validation"]])
