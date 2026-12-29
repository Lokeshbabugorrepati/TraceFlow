"""Label-free feature extraction. Two groups, so the value of graph context can be measured:
   ACCOUNT_FEATURES: computed from the account's own transactions only
   GRAPH_FEATURES:   structure, neighbour aggregates, communities (need other accounts' data)
No *_gt column is ever read here (enforced by a test)."""
from __future__ import annotations
import numpy as np
import pandas as pd
import networkx as nx
from scipy import sparse
from .build import aggregate_edges, adjacency, build_digraph

from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class FeatureConfig:
    """Everything that defines how features are computed. Saved with every model bundle so inference
    cannot drift from training."""
    w_rapid: float = 3600.0      # "rapid forward" window (s); a modelling parameter, not a regulatory threshold
    w_burst: float = 3600.0
    near_limit: float = 0.85     # fraction of the *nominal* rail cap
    comm_method: str = "louvain"
    comm_seed: int = 1
    comm_hub_percentile: float = 99.0
    pagerank_weight: str = "n_txn"
    missing_value: float = 0.0   # accounts with no history get this for undefined features

    def to_dict(self): return asdict(self)
ACCOUNT_FEATURES = [
    "n_in", "n_out", "amt_in", "amt_out", "mean_in", "mean_out", "amt_cv", "pass_through_ratio",
    "rapid_forward_share", "burst_share_1h", "interarrival_cv", "night_share", "active_days",
    "first_activity_lag_days", "account_age_days", "max_gap_days", "near_limit_share", "round_amount_share",
    "share_upi", "share_imps", "share_neft"]
GRAPH_FEATURES = [
    "in_deg", "out_deg", "unique_sender_share", "reciprocity", "pagerank", "clustering", "two_hop_size",
    "cycle3_count", "nbr_in_mean_rapid", "nbr_out_mean_rapid", "nbr_in_mean_pt", "nbr_out_mean_pt",
    "nbr_in_mean_age", "comm_size", "comm_internal_flow_share", "comm_mean_rapid", "comm_frac_pass_through"]
ALL_FEATURES = ACCOUNT_FEATURES + GRAPH_FEATURES


def _account_features(accounts, txns, rails, t_end, cfg):
    nominal = {"UPI": rails.cap("UPI_P2P"), "IMPS": rails.cap("IMPS"), "NEFT": np.inf}
    t = txns[["src", "dst", "ts", "amount", "channel"]]
    out = {}
    ins = {k: g for k, g in t.groupby("dst")}
    outs = {k: g for k, g in t.groupby("src")}
    created = dict(zip(accounts.account_id, accounts.created_ts))
    for acct in accounts.account_id:
        gi, go = ins.get(acct), outs.get(acct)
        ti = gi.ts.to_numpy() if gi is not None else np.empty(0)
        ai = gi.amount.to_numpy() if gi is not None else np.empty(0)
        to = go.ts.to_numpy() if go is not None else np.empty(0)
        ao = go.amount.to_numpy() if go is not None else np.empty(0)
        allt = np.concatenate([ti, to]); alla = np.concatenate([ai, ao])
        f = dict.fromkeys(ACCOUNT_FEATURES, 0.0)
        f.update(n_in=len(ti), n_out=len(to), amt_in=ai.sum(), amt_out=ao.sum(),
                 mean_in=ai.mean() if len(ai) else 0.0, mean_out=ao.mean() if len(ao) else 0.0,
                 account_age_days=(t_end - created[acct]) / 86400)
        if len(allt):
            order = np.argsort(allt); s = allt[order]
            f["amt_cv"] = alla.std() / alla.mean() if alla.mean() > 0 else 0.0
            hi, lo = max(f["amt_in"], f["amt_out"]), min(f["amt_in"], f["amt_out"])
            f["pass_through_ratio"] = lo / hi if hi > 0 else 0.0
            cnt = np.arange(1, len(s) + 1) - np.searchsorted(s, s - cfg.w_burst, side="left")
            f["burst_share_1h"] = cnt.max() / len(s)
            gaps = np.diff(s)
            f["interarrival_cv"] = gaps.std() / gaps.mean() if len(gaps) > 1 and gaps.mean() > 0 else 0.0
            f["max_gap_days"] = gaps.max() / 86400 if len(gaps) else 0.0
            hrs = (s % 86400) // 3600
            f["night_share"] = float(np.mean(hrs < 5))
            f["active_days"] = len(np.unique((s // 86400).astype(int)))
            f["first_activity_lag_days"] = (s[0] - created[acct]) / 86400
            chans = np.concatenate([gi.channel.to_numpy() if gi is not None else [], go.channel.to_numpy() if go is not None else []])
            lim = np.array([nominal[c] for c in chans])
            f["near_limit_share"] = float(np.mean(alla >= cfg.near_limit * lim))
            f["round_amount_share"] = float(np.mean(np.isclose(alla % 100, 0)))
            for c in ("UPI", "IMPS", "NEFT"):
                f["share_" + c.lower()] = float(np.mean(chans == c))
        if len(ti) and len(to):
            so = np.argsort(to); to_s = to[so]; cum = np.concatenate([[0], np.cumsum(ao[so])])
            hi_i = np.searchsorted(to_s, ti + cfg.w_rapid, side="right"); lo_i = np.searchsorted(to_s, ti, side="left")
            out_win = cum[hi_i] - cum[lo_i]
            f["rapid_forward_share"] = min(1.0, float(np.minimum(ai, out_win).sum() / ai.sum()))
        out[acct] = f
    return pd.DataFrame.from_dict(out, orient="index")[ACCOUNT_FEATURES]


def _graph_features(accounts, txns, base, comm_labels, cfg):
    edges = aggregate_edges(txns)
    A, W, idx = adjacency(accounts, edges)
    n = A.shape[0]
    G = build_digraph(accounts, txns)
    ids = accounts.account_id.tolist()
    g = pd.DataFrame(index=ids, dtype=float)
    g["in_deg"] = np.asarray(A.sum(0)).ravel(); g["out_deg"] = np.asarray(A.sum(1)).ravel()
    g["unique_sender_share"] = g.in_deg / np.maximum(base.n_in.to_numpy(), 1)
    Ab = A.astype(bool).astype(float)
    mutual = np.asarray(Ab.multiply(Ab.T).sum(1)).ravel()
    union = g.out_deg.to_numpy() + g.in_deg.to_numpy() - mutual
    g["reciprocity"] = np.where(union > 0, mutual / np.maximum(union, 1), 0.0)
    pr = nx.pagerank(G, alpha=0.85, weight=cfg.pagerank_weight)   # count-weighted: amount-weighting made large deposits a trivial label proxy
    g["pagerank"] = [pr[a] for a in ids]
    U = nx.Graph(G)
    cl = nx.clustering(U)
    g["clustering"] = [cl[a] for a in ids]
    Us = ((Ab + Ab.T) > 0).astype(float)
    g["two_hop_size"] = np.asarray(((Us @ Us) > 0).sum(1)).ravel() - 1
    Ab0 = Ab.copy(); Ab0.setdiag(0); Ab0.eliminate_zeros()
    g["cycle3_count"] = (Ab0 @ Ab0 @ Ab0).diagonal()   # directed 3-cycles through the node
    # neighbour aggregates (row-normalised adjacency): what an isolated-account view cannot see
    def nmean(M, vec):
        d = np.asarray(M.sum(1)).ravel(); d[d == 0] = 1
        return (sparse.diags(1.0 / d) @ M) @ vec
    rapid, pt, age = (base[c].to_numpy() for c in ("rapid_forward_share", "pass_through_ratio", "account_age_days"))
    g["nbr_in_mean_rapid"] = nmean(Ab.T.tocsr(), rapid); g["nbr_out_mean_rapid"] = nmean(Ab, rapid)
    g["nbr_in_mean_pt"] = nmean(Ab.T.tocsr(), pt); g["nbr_out_mean_pt"] = nmean(Ab, pt)
    g["nbr_in_mean_age"] = nmean(Ab.T.tocsr(), age)
    # community features (label-free)
    cid = pd.Series(comm_labels).reindex(ids).fillna(-1).astype(int).to_numpy()
    df = pd.DataFrame({"cid": cid, "rapid": rapid, "pt_hi": ((pt > 0.8) & (base.n_in.to_numpy() >= 2)).astype(float)})
    stats = df.groupby("cid").agg(size=("cid", "size"), mr=("rapid", "mean"), fp=("pt_hi", "mean"))
    g["comm_size"] = stats["size"].reindex(cid).to_numpy(); g["comm_mean_rapid"] = stats["mr"].reindex(cid).to_numpy()
    g["comm_frac_pass_through"] = stats["fp"].reindex(cid).to_numpy()
    e = edges.assign(cs=pd.Series(cid, index=ids).reindex(edges.src).to_numpy(), cd=pd.Series(cid, index=ids).reindex(edges.dst).to_numpy())
    internal = e[e.cs == e.cd].groupby("cs").amount.sum()
    touch = pd.concat([e.groupby("cs").amount.sum(), e.groupby("cd").amount.sum()], axis=1).fillna(0).sum(axis=1) - internal.reindex(e.cs.unique()).fillna(0).reindex(range(0)).sum()
    tot = e.groupby("cs").amount.sum().add(e.groupby("cd").amount.sum(), fill_value=0)
    g["comm_internal_flow_share"] = (internal.reindex(cid).fillna(0).to_numpy() * 2 / tot.reindex(cid).replace(0, np.nan).to_numpy())
    g["comm_internal_flow_share"] = g["comm_internal_flow_share"].fillna(0).clip(0, 1)
    return g[GRAPH_FEATURES]


def compute_features(ds, rails, comm_labels: dict, cfg: FeatureConfig | None = None, t_end: float | None = None) -> pd.DataFrame:
    """Feature table indexed by account_id, columns in ALL_FEATURES order. Uses only the dataset's own transactions."""
    cfg = cfg or FeatureConfig()
    t_end = ds.meta["window_end_ts"] if t_end is None else t_end
    base = _account_features(ds.accounts, ds.txns, rails, t_end, cfg)
    graph = _graph_features(ds.accounts, ds.txns, base, comm_labels, cfg)
    return pd.concat([base, graph], axis=1).fillna(cfg.missing_value)[ALL_FEATURES]


def build_feature_table(accounts: pd.DataFrame, txns: pd.DataFrame, rails, t_end: float,
                        cfg: FeatureConfig | None = None) -> pd.DataFrame:
    """THE single feature entry point (training, evaluation, API inference). Raw records in, features out."""
    from .communities import detect_communities
    from ..generator.generate import Dataset
    cfg = cfg or FeatureConfig()
    txns = txns.reset_index(drop=True).astype({"amount": float, "ts": float}) if len(txns) else txns.assign(
        amount=pd.Series(dtype=float), ts=pd.Series(dtype=float), src=pd.Series(dtype=object), dst=pd.Series(dtype=object), channel=pd.Series(dtype=object))
    if len(txns) and txns.ts.max() > t_end + 1e-6:      # causality is enforced HERE, for training and inference alike
        raise ValueError(f"transactions after t_end present (max ts {txns.ts.max():.0f} > {t_end:.0f}); build a snapshot first")
    ds = Dataset(accounts.reset_index(drop=True), txns, pd.DataFrame(), {"window_end_ts": t_end})
    labels, _ = detect_communities(ds.accounts, ds.txns, cfg.comm_method, seed=cfg.comm_seed, hub_percentile=cfg.comm_hub_percentile)
    return compute_features(ds, rails, labels, cfg, t_end)
