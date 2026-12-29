"""Graph construction: G = (V, E, X). V=accounts, E=directed aggregated transfers, X=node features."""
from __future__ import annotations
import networkx as nx
import numpy as np
import pandas as pd


def aggregate_edges(txns: pd.DataFrame) -> pd.DataFrame:
    """Aggregated pair view (n_txn, amount, first/last ts, txn_ids). Derived data - individual transactions remain in `txns`."""
    spec = dict(n_txn=("amount", "size"), amount=("amount", "sum"), first_ts=("ts", "min"), last_ts=("ts", "max"))
    if "txn_id" in txns.columns:
        spec["txn_ids"] = ("txn_id", list)
    return txns.groupby(["src", "dst"], sort=False).agg(**spec).reset_index()


def build_digraph(accounts: pd.DataFrame, txns: pd.DataFrame) -> nx.DiGraph:
    """Aggregated DiGraph view (edge attrs: n_txn, amount, first_ts, last_ts, txn_ids). For algorithms that need
    one edge per pair; use graph.multigraph.build_multigraph when individual transactions matter."""
    if "txn_id" in txns.columns:
        from .multigraph import build_multigraph, collapse
        return collapse(build_multigraph(accounts, txns))
    G = nx.DiGraph()
    G.add_nodes_from(accounts.account_id.tolist())
    e = aggregate_edges(txns)
    G.add_edges_from((r.src, r.dst, {"n_txn": int(r.n_txn), "amount": float(r.amount),
                                      "first_ts": float(r.first_ts), "last_ts": float(r.last_ts)})
                     for r in e.itertuples(index=False))
    return G


def adjacency(accounts: pd.DataFrame, edges: pd.DataFrame):
    """Sparse directed adjacency (binary and amount-weighted) in account-table order."""
    from scipy import sparse
    idx = {a: i for i, a in enumerate(accounts.account_id)}
    r = edges.src.map(idx).to_numpy(dtype=np.int64, na_value=0); c = edges.dst.map(idx).to_numpy(dtype=np.int64, na_value=0)
    n = len(idx)
    A = sparse.csr_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
    W = sparse.csr_matrix((edges.amount.to_numpy(dtype=float), (r, c)), shape=(n, n))
    return A, W, idx
