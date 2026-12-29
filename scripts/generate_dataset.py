"""python scripts/generate_dataset.py --out data/demo --seed 42 [--customers 2000] [--rings 12] [--scenarios a b]"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from graphguard.generator.config import GeneratorConfig, ALL_SCENARIOS
from graphguard.generator.generate import generate
from graphguard.generator.validate import validate_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data/demo"); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--customers", type=int, default=2000); ap.add_argument("--rings", type=int, default=12)
ap.add_argument("--scenarios", nargs="+", default=list(ALL_SCENARIOS), choices=ALL_SCENARIOS)
a = ap.parse_args()
cfg = GeneratorConfig(seed=a.seed, n_customers=a.customers, n_merchants=max(40, a.customers // 16),
                      n_landlords=max(15, a.customers // 50), n_rings=a.rings, scenarios=tuple(a.scenarios))
ds = generate(cfg)
problems = validate_dataset(ds)
if problems:
    sys.exit("VALIDATION FAILED: " + "; ".join(problems))
ds.save(a.out)
print(f"saved {a.out}: {ds.meta['n_accounts']} accounts, {ds.meta['n_txns']} txns, {ds.meta['n_mules']} mule accounts, validation OK")
