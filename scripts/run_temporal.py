"""Temporal-snapshot experiment:  python scripts/run_temporal.py [--seeds 77 78 79]
Train on snapshot(T1), tune/threshold on snapshot(T2), final test on snapshot(T3); only NEWLY EMERGING mules are scored."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from graphguard.generator.config import GeneratorConfig
from graphguard.ml.temporal import run_temporal
from graphguard.rails import RailRegistry
ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, nargs="+", default=[77, 78, 79]); ap.add_argument("--out", default="results/temporal.json")
a = ap.parse_args(); rails = RailRegistry.from_yaml(); rows = []
for sd in a.seeds:
    cfg = GeneratorConfig(seed=sd, days=150, n_customers=2000, n_merchants=125, n_landlords=40, n_rings=20)
    for r in run_temporal(cfg, rails): r["replicate_seed"] = sd; rows.append(r)
Path(a.out).write_text(json.dumps({"seeds": a.seeds, "rows": rows}, indent=1, default=float)); print("saved", a.out, len(rows), "rows")
