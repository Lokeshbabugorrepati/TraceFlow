"""Create schema, ingest a saved dataset into Neo4j and verify counts. Exits non-zero if Neo4j is unreachable."""
import argparse, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from graphguard.generator.generate import Dataset
from graphguard.graph.communities import detect_communities
from graphguard.store.factory import connect_store

ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data/demo"); ap.add_argument("--clear", action="store_true")
a = ap.parse_args()
ds = Dataset.load(a.data)
store = connect_store(ds, prefer="neo4j")
print("backend status:", store.status.to_dict())
if store.backend != "neo4j":
    sys.exit("Neo4j unreachable -> nothing ingested (the API would use the NetworkX fallback).")
labels, _ = detect_communities(ds.accounts, ds.txns, "louvain", seed=1)
if a.clear:
    store.clear()
store.init_schema()
print("ingest:", store.ingest(ds, labels))
st = store.stats(); print("stats:", st)
assert st["n_nodes"] == len(ds.accounts) and st["n_edges"] == len(ds.txns), "count mismatch after ingest"
print("OK")
