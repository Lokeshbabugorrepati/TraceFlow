"""Transaction-preserving graph. Every transaction is its own edge (keyed by txn_id) so repeated transfers
between the same pair are never overwritten. Aggregated views (DiGraph) are DERIVED from this and always
carry the list of underlying txn_ids."""
from __future__ import annotations
import json
import networkx as nx
import pandas as pd

TXN_ATTRS = ["txn_id", "src", "dst", "amount", "ts", "channel", "txn_type", "cap_inr"]


def build_multigraph(accounts: pd.DataFrame, txns: pd.DataFrame) -> nx.MultiDiGraph:
    M = nx.MultiDiGraph()
    M.add_nodes_from(accounts.account_id.tolist())
    cols = [c for c in TXN_ATTRS if c in txns.columns]
    for r in txns[cols].itertuples(index=False):
        d = r._asdict()
        if "txn_id" not in d:
            raise ValueError("transactions need a txn_id to be preserved individually")
        if d["txn_id"] in (M.get_edge_data(d["src"], d["dst"]) or {}):
            raise ValueError(f"duplicate txn_id {d['txn_id']}")
        M.add_edge(d["src"], d["dst"], key=d["txn_id"], **{k: v for k, v in d.items() if k not in ("src", "dst")})
    return M


def collapse(M: nx.MultiDiGraph) -> nx.DiGraph:
    """Aggregated analysis view: one edge per ordered pair with n_txn, amount, first/last ts and ALL txn_ids (time-ordered)."""
    G = nx.DiGraph(); G.add_nodes_from(M.nodes(data=True))
    for u, v in {(u, v) for u, v, _ in M.edges(keys=True)}:
        es = sorted(M[u][v].values(), key=lambda d: (d["ts"], d["txn_id"]))
        G.add_edge(u, v, n_txn=len(es), amount=float(sum(e["amount"] for e in es)), first_ts=float(es[0]["ts"]),
                   last_ts=float(es[-1]["ts"]), txn_ids=[e["txn_id"] for e in es])
    return G


def to_transactions(M: nx.MultiDiGraph) -> pd.DataFrame:
    rows = [{"src": u, "dst": v, **d} for u, v, d in M.edges(data=True)]
    return pd.DataFrame(rows).sort_values(["ts", "txn_id"]).reset_index(drop=True)


def dumps(M: nx.MultiDiGraph) -> str:
    """Lossless JSON serialization (nodes + one record per transaction)."""
    return json.dumps({"nodes": list(M.nodes), "transactions": to_transactions(M).to_dict("records")}, default=float)


def loads(s: str) -> nx.MultiDiGraph:
    d = json.loads(s); M = nx.MultiDiGraph(); M.add_nodes_from(d["nodes"])
    for t in d["transactions"]:
        M.add_edge(t["src"], t["dst"], key=t["txn_id"], **{k: v for k, v in t.items() if k not in ("src", "dst")})
    return M
