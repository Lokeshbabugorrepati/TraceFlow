"""Label-free motif detection on INDIVIDUAL transactions. Every motif lists the exact txn_ids it is built from,
so each claim can be checked against the data. A motif is a pattern worth investigating, never proof of wrongdoing.
Definitions require MONEY MOVEMENT (receive-then-forward / fund-then-disperse), so merely being popular
(merchant, landlord) or merely paying several shops in a day is NOT a motif."""
from __future__ import annotations
from dataclasses import dataclass
import pandas as pd


@dataclass(frozen=True)
class MotifParams:
    fan_min_counterparties: int = 3
    fan_window_s: float = 24 * 3600.0
    forward_delay_s: float = 6 * 3600.0       # forward within this delay after receiving counts as "rapid"
    forward_min_ratio: float = 0.6            # forwarded amount >= ratio * received amount
    chain_max_depth: int = 6
    cycle_max_len: int = 6
    cycle_max_span_s: float = 7 * 24 * 3600.0
    cycle_decay_tolerance: float = 1.02       # each hop may not exceed previous * tolerance
    p2p_only: bool = True                     # fan-in/out count only person-to-person transfers (shop, payroll and rent payments are not dispersal)


class TxnIndex:
    """Per-account time-sorted incoming/outgoing transactions (built once, reused for every motif query)."""
    def __init__(self, txns: pd.DataFrame):
        t = txns.sort_values("ts", kind="stable")
        self.txns = t
        self._in = {k: g for k, g in t.groupby("dst")}
        self._out = {k: g for k, g in t.groupby("src")}
        self._empty = t.iloc[0:0]

    def into(self, a): return self._in.get(a, self._empty)
    def outof(self, a): return self._out.get(a, self._empty)


def _tx(r):
    return {"txn_id": r.txn_id, "src": r.src, "dst": r.dst, "amount": float(r.amount), "ts": float(r.ts), "channel": r.channel}


def _p2p(t, p):
    return t[t.txn_type == "P2P"] if (p.p2p_only and "txn_type" in t.columns) else t


def _fan_in(ix, acct, p):
    t = _p2p(ix.into(acct), p); ts = t.ts.to_numpy(); out = ix.outof(acct); best = None; j = 0
    for i in range(len(t)):
        while ts[i] - ts[j] > p.fan_window_s: j += 1
        w = t.iloc[j:i + 1]; n = w.src.nunique()
        if n < p.fan_min_counterparties: continue
        fw = out[(out.ts >= w.ts.min()) & (out.ts <= w.ts.max() + p.forward_delay_s)]
        total = float(w.amount.sum()); ratio = float(fw.amount.sum()) / total if total else 0.0
        if ratio < p.forward_min_ratio: continue                    # popular receiver that keeps the money: not this motif
        key = (n, total)
        if best is None or key > best[0]: best = (key, w, fw, ratio)
    if best is None: return None
    _, w, fw, ratio = best
    return {"type": "fan_in", "accounts": sorted(set(w.src)), "n_counterparties": int(w.src.nunique()), "credit_txn_ids": w.txn_id.tolist(),
            "forward_txn_ids": fw.txn_id.tolist(), "txn_ids": w.txn_id.tolist() + fw.txn_id.tolist(), "amount_total": float(w.amount.sum()),
            "forwarded_amount": float(fw.amount.sum()), "forward_ratio": ratio, "t_start": float(w.ts.min()), "t_end": float(max(w.ts.max(), fw.ts.max()))}


def _fan_out(ix, acct, p):
    t = _p2p(ix.outof(acct), p); ts = t.ts.to_numpy(); inc = ix.into(acct); best = None; j = 0
    for i in range(len(t)):
        while ts[i] - ts[j] > p.fan_window_s: j += 1
        w = t.iloc[j:i + 1]; n = w.dst.nunique()
        if n < p.fan_min_counterparties: continue
        fund = inc[(inc.ts >= w.ts.min() - p.forward_delay_s) & (inc.ts <= w.ts.max())]
        funded = float(fund.amount.sum()); total = float(w.amount.sum())
        if funded <= 0 or total < p.forward_min_ratio * funded: continue   # paying several shops is not dispersal of just-received money
        key = (n, total)
        if best is None or key > best[0]: best = (key, w, fund)
    if best is None: return None
    _, w, fund = best
    return {"type": "fan_out", "accounts": sorted(set(w.dst)), "n_counterparties": int(w.dst.nunique()), "funding_txn_ids": fund.txn_id.tolist(),
            "txn_ids": fund.txn_id.tolist() + w.txn_id.tolist(), "amount_total": float(w.amount.sum()), "funded_amount": float(fund.amount.sum()),
            "t_start": float(min(w.ts.min(), fund.ts.min())), "t_end": float(w.ts.max())}


def _chain(ix, acct, p):
    """Money-following chain through `acct`: who fed it upstream and where it went downstream (>= 3 hops total)."""
    best = None
    for first in ix.into(acct).sort_values("amount", ascending=False).head(5).itertuples():
        down, cur, t, a, seen = [], acct, first.ts, first.amount, {first.src, acct}
        for _ in range(p.chain_max_depth):
            o = ix.outof(cur); o = o[(o.ts >= t) & (o.ts <= t + p.forward_delay_s) & (o.amount >= p.forward_min_ratio * a) & (o.amount <= a * p.cycle_decay_tolerance)]
            if o.empty: break
            n = o.sort_values("amount", ascending=False).iloc[0]
            if n.dst in seen: break
            down.append(_tx(n)); seen.add(n.dst); cur, t, a = n.dst, n.ts, n.amount
        up, cur, t, a = [], first.src, first.ts, first.amount
        for _ in range(p.chain_max_depth):
            f = ix.into(cur); f = f[(f.ts <= t) & (f.ts >= t - p.forward_delay_s) & (f.amount >= a / p.cycle_decay_tolerance) & (f.amount <= a / p.forward_min_ratio)]
            f = f[~f.src.isin(seen)]
            if f.empty: break
            r = f.sort_values("ts", ascending=False).iloc[0]
            up.append(_tx(r)); seen.add(r.src); cur, t, a = r.src, r.ts, r.amount
        path = list(reversed(up)) + [_tx(first)] + down
        if len(path) >= 3 and (best is None or len(path) > len(best)): best = path
    if not best: return None
    nodes = [best[0]["src"]] + [h["dst"] for h in best]
    return {"type": "layering_chain", "accounts": nodes, "path": nodes, "hops": len(best), "txn_ids": [h["txn_id"] for h in best],
            "amount_total": float(sum(h["amount"] for h in best)), "t_start": best[0]["ts"], "t_end": best[-1]["ts"],
            "retained_fraction": float(best[-1]["amount"] / best[0]["amount"])}


def _cycle(ix, acct, p):
    best = None
    def dfs(cur, path, t_last, a_last, t0):
        nonlocal best
        if len(path) >= p.cycle_max_len: return
        o = ix.outof(cur); o = o[(o.ts > t_last) & (o.ts - t0 <= p.cycle_max_span_s) & (o.amount <= a_last * p.cycle_decay_tolerance)]
        for r in o.sort_values("amount", ascending=False).head(4).itertuples():
            new = path + [_tx(r)]
            if r.dst == acct:
                if len(new) >= 3 and (best is None or len(new) > len(best)): best = new
            elif all(r.dst != h["dst"] for h in path): dfs(r.dst, new, r.ts, r.amount, t0)
    for r in ix.outof(acct).sort_values("amount", ascending=False).head(5).itertuples():
        if r.dst != acct: dfs(r.dst, [_tx(r)], r.ts, r.amount, r.ts)
    if not best: return None
    nodes = [best[0]["src"]] + [h["dst"] for h in best]
    return {"type": "circular_transfer", "accounts": nodes[:-1], "path": nodes, "hops": len(best), "txn_ids": [h["txn_id"] for h in best],
            "amount_total": float(sum(h["amount"] for h in best)), "t_start": best[0]["ts"], "t_end": best[-1]["ts"],
            "returned_fraction": float(best[-1]["amount"] / best[0]["amount"])}


def find_motifs(txns, account: str, params: MotifParams | None = None) -> list[dict]:
    """`txns` may be a DataFrame or a prebuilt TxnIndex (preferred when explaining many accounts)."""
    p = params or MotifParams(); ix = txns if isinstance(txns, TxnIndex) else TxnIndex(txns)
    out = [m for m in (_fan_in(ix, account, p), _fan_out(ix, account, p), _chain(ix, account, p), _cycle(ix, account, p)) if m]
    for m in out:       # evidence AGAINST: fan-in senders that already had a relationship with the account before the window
        if m["type"] == "fan_in":
            known = {x for x in m["accounts"] if
                     ((ix.outof(account).dst == x) & (ix.outof(account).ts < m["t_start"])).any() or ((ix.into(account).src == x) & (ix.into(account).ts < m["t_start"])).any()}
            m["prior_relationship_share"] = len(known) / len(m["accounts"])
    return out
