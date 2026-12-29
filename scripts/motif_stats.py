"""Motif detector hit-rates on a saved dataset (ground truth used for EVALUATION only):  python scripts/motif_stats.py [data/demo]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
import pandas as pd
from graphguard.explain.motifs import TxnIndex, find_motifs
d = sys.argv[1] if len(sys.argv) > 1 else "data/demo"
a = pd.read_csv(f"{d}/accounts.csv.gz", keep_default_na=False, low_memory=False); tx = pd.read_csv(f"{d}/txns.csv.gz", keep_default_na=False, na_values=["NaN", ""], low_memory=False)
c = a[a.kind == "customer"].set_index("account_id"); ix = TxnIndex(tx)
h = lambda ids: (sum(bool(find_motifs(ix, i)) for i in ids) / max(1, len(ids)), len(ids))
rows = [("mule accounts (all scenarios)", *h(c.index[c.is_mule_gt == 1])),
        ("ordinary customers (sample 150)", *h(pd.Series(c.index[(c.is_mule_gt == 0) & (c.decoy_gt == "")]).sample(150, random_state=0)))]
rows += [(f"legit decoy: {k}", *h(c.index[c.decoy_gt == k][:30])) for k in ["group_collector", "busy_legit", "small_business", "legit_dormant"]]
rows += [(f"mule scenario: {k}", *h(g.index)) for k, g in c[c.is_mule_gt == 1].groupby("scenario_gt")]
out = pd.DataFrame(rows, columns=["population", "motif_hit_rate", "n"]).round(2).to_markdown(index=False)
Path("results/MOTIF_STATS.md").write_text("# Motif detector hit-rates (demo dataset, seed 7777; synthetic)\n\nParameters (p2p_only, ratio 0.6, 6h delay, fan>=3) were adjusted after viewing hit-rates on THIS dataset.\n\n" + out + "\n"); print(out)
