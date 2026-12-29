"""Community detection + subgraph (community) analysis. Hub removal limits the 'everyone shops at the
same merchant' effect; it is degree-percentile based, not label- or kind-based."""
from __future__ import annotations
import networkx as nx
import numpy as np
import pandas as pd
from .build import aggregate_edges

METHODS = ("louvain", "label_propagation")


def weighted_undirected(accounts, txns, hub_percentile=99.0, min_edge_txn=1):
    e = aggregate_edges(txns)
    e = e[e.n_txn >= min_edge_txn]
    deg = pd.concat([e.src, e.dst]).value_counts()
    cutoff = np.percentile(deg.to_numpy(), hub_percentile) if len(deg) else np.inf
    hubs = set(deg[deg > cutoff].index)
    e = e[~e.src.isin(hubs) & ~e.dst.isin(hubs)]
    U = nx.Graph()
    U.add_nodes_from(accounts.account_id)
    for r in e.itertuples(index=False):
        w = np.log1p(r.amount)
        if U.has_edge(r.src, r.dst):
            U[r.src][r.dst]["weight"] += w
        else:
            U.add_edge(r.src, r.dst, weight=w)
    return U, hubs


def detect_communities(accounts, txns, method="louvain", seed=0, resolution=1.0, hub_percentile=99.0):
    U, hubs = weighted_undirected(accounts, txns, hub_percentile)
    if method == "louvain":
        parts = nx.community.louvain_communities(U, weight="weight", resolution=resolution, seed=seed)
    elif method == "label_propagation":
        parts = list(nx.community.asyn_lpa_communities(U, weight="weight", seed=seed))
    else:
        raise ValueError(f"unknown method {method}; choose from {METHODS}")
    parts = sorted((sorted(p) for p in parts), key=lambda p: (-len(p), p[0]))
    return {a: i for i, p in enumerate(parts) for a in p}, hubs


def community_table(accounts, txns, labels: dict, feats: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per-community statistics, all computed from the graph (no labels)."""
    s = pd.Series(labels)
    e = aggregate_edges(txns)
    e["cs"] = e.src.map(s); e["cd"] = e.dst.map(s)
    rows = []
    for cid, members in s.groupby(s):
        m = set(members.index)
        inside = e[(e.cs == cid) & (e.cd == cid)]
        ext_out = e[(e.cs == cid) & (e.cd != cid)]; ext_in = e[(e.cd == cid) & (e.cs != cid)]
        n = len(m)
        r = dict(community_id=int(cid), n_accounts=n, n_internal_edges=len(inside),
                 n_internal_txns=int(inside.n_txn.sum()), internal_amount=float(inside.amount.sum()),
                 external_out_amount=float(ext_out.amount.sum()), external_in_amount=float(ext_in.amount.sum()),
                 density=len(inside) / (n * (n - 1)) if n > 1 else 0.0)
        tot = r["internal_amount"] + r["external_out_amount"] + r["external_in_amount"]
        r["internal_flow_share"] = r["internal_amount"] / tot if tot else 0.0
        if feats is not None:
            f = feats.loc[list(m)]
            r["mean_rapid_forward"] = float(f.rapid_forward_share.mean())
            r["frac_pass_through"] = float(((f.pass_through_ratio > 0.8) & (f.n_in >= 2)).mean())
            r["mean_account_age_days"] = float(f.account_age_days.mean())
        rows.append(r)
    out = pd.DataFrame(rows)
    if feats is not None and len(out):
        out["suspicion_score"] = community_suspicion(out)
    return out


def community_suspicion(t: pd.DataFrame) -> pd.Series:
    """Label-free heuristic: communities that are internally dense, small, move money fast, and pass
    funds through. A *ranking heuristic*, not a probability."""
    small = (t.n_accounts.between(3, 40)).astype(float)
    return small * (0.35 * t.frac_pass_through + 0.35 * t.mean_rapid_forward
                    + 0.20 * t.internal_flow_share + 0.10 * t.density.clip(0, 1))


def ring_recovery(accounts: pd.DataFrame, labels: dict) -> pd.DataFrame:
    """Evaluation vs ground truth (uses *_gt, evaluation only): how well do communities recover rings?"""
    mules = accounts[accounts.ring_id_gt >= 0]
    s = pd.Series(labels)
    rows = []
    for rid, g in mules.groupby("ring_id_gt"):
        comm = s.reindex(g.account_id)
        counts = comm.value_counts()
        best = counts.index[0] if len(counts) else -1
        size_best = int((s == best).sum()) if best != -1 else 0
        hit = int(counts.iloc[0]) if len(counts) else 0
        rows.append(dict(ring_id=int(rid), scenario=g.scenario_gt.iloc[0], n_mules=len(g),
                         recall=hit / len(g), purity=hit / size_best if size_best else 0.0,
                         n_communities_touched=int(comm.nunique())))
    return pd.DataFrame(rows)


def anomalous_subgraph_communities(accounts, txns, feats: pd.DataFrame, top_frac=0.03, min_links=2,
                                   min_link_frac=0.5, method="louvain", seed=0, hub_percentile=99.0):
    """Community detection restricted to an anomalous subgraph (label-free).
    1. seed set = top `top_frac` accounts by rapid-forward share among accounts that both receive and send;
    2. expand with accounts linked to >= `min_links` seed accounts AND whose neighbourhood is mostly
       seeds (>= `min_link_frac`), which captures cash-out sinks but not ordinary victims/merchants;
    3. detect communities (or components) inside that induced subgraph.
    Returns (labels for subgraph nodes, seed set)."""
    f = feats[(feats.n_in >= 1) & (feats.n_out >= 1)]
    k = max(3, int(top_frac * len(feats)))
    seeds = set(f.rapid_forward_share.nlargest(k).index)
    e = aggregate_edges(txns)
    deg = pd.concat([e.src, e.dst]).value_counts()
    hubs = set(deg[deg > np.percentile(deg.to_numpy(), hub_percentile)].index)
    link = pd.concat([e[e.src.isin(seeds)].dst, e[e.dst.isin(seeds)].src]).value_counts()
    nbrs = pd.concat([e.src.rename("a").to_frame().assign(b=e.dst), e.dst.rename("a").to_frame().assign(b=e.src)])
    n_nbrs = nbrs.groupby("a").b.nunique()
    nodes = seeds | {a for a, c in link.items()
                     if c >= min_links and a not in hubs and c / n_nbrs[a] >= min_link_frac}
    sub = e[e.src.isin(nodes) & e.dst.isin(nodes)]
    U = nx.Graph()
    U.add_nodes_from(nodes)
    for r in sub.itertuples(index=False):
        U.add_edge(r.src, r.dst, weight=float(np.log1p(r.amount)))
    if method == "components":
        parts = list(nx.connected_components(U))
    elif method == "louvain":
        parts = nx.community.louvain_communities(U, weight="weight", seed=seed)
    else:
        raise ValueError(method)
    parts = sorted((sorted(p) for p in parts if len(p) >= 2), key=lambda p: (-len(p), p[0]))
    return {a: i for i, p in enumerate(parts) for a in p}, seeds
