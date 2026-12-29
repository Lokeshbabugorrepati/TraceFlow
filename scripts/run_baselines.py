"""Reproduce baseline results:  python scripts/run_baselines.py [--seeds 42 1042 2042] [--customers 2000]"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from graphguard.generator.config import GeneratorConfig
from graphguard.ml.experiment import run_experiment, summarise
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1042, 2042])
ap.add_argument("--customers", type=int, default=2000)
ap.add_argument("--out", default="results/baselines.json")
a = ap.parse_args()
base = GeneratorConfig(n_customers=a.customers, n_merchants=max(40, a.customers // 16), n_landlords=max(15, a.customers // 50))
df, payload = run_experiment(tuple(a.seeds), base, out_path=a.out)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
print(summarise(df).to_string())
