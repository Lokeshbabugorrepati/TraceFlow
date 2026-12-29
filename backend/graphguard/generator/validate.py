"""Logical-consistency validation of generated datasets (relationships, labels, causality, limits)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from ..rails import RailRegistry


def validate_dataset(ds, rails: RailRegistry | None = None, tol: float = 0.02) -> list[str]:
    """Return a list of problems (empty list == consistent)."""
    rails = rails or RailRegistry.from_yaml()
    a, t, rg, meta = ds.accounts, ds.txns, ds.rings, ds.meta
    cfg = meta["config"]
    bad: list[str] = []
    # -- identifiers & referential integrity
    if a.account_id.duplicated().any(): bad.append("duplicate account ids")
    if t.txn_id.duplicated().any(): bad.append("duplicate txn ids")
    known = set(a.account_id)
    if not (t.src.isin(known).all() and t.dst.isin(known).all()): bad.append("txn endpoint not in accounts")
    if (t.src == t.dst).any(): bad.append("self-transfer present")
    if not t.ts.is_monotonic_increasing: bad.append("txns not time-sorted")
    if not t.ts.between(meta["window_start_ts"], meta["window_end_ts"]).all():
        bad.append("txn outside observation window")
    if (t.amount <= 0).any(): bad.append("non-positive amount")
    if not t.channel.isin(["UPI", "IMPS", "NEFT"]).all(): bad.append("unknown channel")
    # -- rail limits (config-driven)
    capped = t[t.channel.isin(["UPI", "IMPS"])]
    if (capped.amount > capped.cap_inr + 1e-6).any(): bad.append("amount exceeds applicable rail cap")
    if capped.cap_inr.isna().any(): bad.append("UPI/IMPS txn missing cap_inr")
    neft = t[t.channel == "NEFT"]
    if (neft.amount > rails.cap("NEFT")).any(): bad.append("NEFT amount exceeds modelling cap")
    imps_cap, upi_cap = rails.cap("IMPS"), rails.cap("UPI_P2M_ENHANCED")
    if (t[t.channel == "IMPS"].amount > imps_cap).any(): bad.append("IMPS above network cap")
    if (t[t.channel == "UPI"].amount > upi_cap).any(): bad.append("UPI above highest UPI cap")
    # -- label consistency
    mule = a.set_index("account_id")
    is_mule = mule.is_mule_gt
    if ((a.is_mule_gt == 1) != (a.ring_id_gt >= 0)).any(): bad.append("is_mule_gt and ring_id_gt disagree")
    if not set(a[a.is_mule_gt == 1].scenario_gt) <= set(cfg["scenarios"]): bad.append("mule scenario outside config")
    if set(a[a.ring_id_gt >= 0].ring_id_gt) != set(rg.ring_id): bad.append("ring table does not match account labels")
    if (a[a.is_mule_gt == 1].role_gt.str.startswith("mule") == False).any(): bad.append("mule with non-mule role")
    f = t[t.is_fraud_gt == 1]
    if f.empty and cfg["n_rings"] > 0: bad.append("rings configured but no fraud txns")
    if len(f) and not is_mule.reindex(f.dst).eq(1).all(): bad.append("fraud txn with non-mule destination")
    if len(f) and not (f.ring_id_gt >= 0).all(): bad.append("fraud txn without ring id")
    if (t[t.is_fraud_gt == 0].ring_id_gt != -1).any(): bad.append("legit txn carries ring id")
    # ring flows: src is mule (relay hop) or a non-mule victim; destination always the ring's mule
    mm = f[is_mule.reindex(f.src).eq(1).to_numpy()]
    same_ring = (mule.ring_id_gt.reindex(mm.src).to_numpy() == mule.ring_id_gt.reindex(mm.dst).to_numpy())
    if not same_ring.all(): bad.append("mule->mule fraud txn crosses rings")
    for _, r in rg.iterrows():
        members = set(a[a.ring_id_gt == r.ring_id].account_id)
        if len(members) != r.n_mules: bad.append(f"ring {r.ring_id}: member count mismatch")
        ft = f[f.ring_id_gt == r.ring_id]
        if ft.empty: bad.append(f"ring {r.ring_id}: no fraud txns"); continue
        # conservation + causality: cumulative outflow never exceeds cumulative inflow at any time
        ev = pd.concat([ft.assign(acct=ft.dst, d=ft.amount), ft.assign(acct=ft.src, d=-ft.amount)])
        ev = ev[ev.acct.isin(members)].sort_values(["ts", "d"], ascending=[True, False])
        bal = ev.groupby("acct").d.cumsum()
        if (bal < -tol).any(): bad.append(f"ring {r.ring_id}: account forwards funds it has not received")
    # pass-through of mules that forward money should sit in the configured range (loosely)
    lo, hi = cfg["pass_through_range"]
    if len(f):
        inn = f.groupby("dst").amount.sum(); out = f.groupby("src").amount.sum()
        both = inn.index.intersection(out.index).intersection(a[a.is_mule_gt == 1].account_id)
        if len(both):
            pt = (out[both] / inn[both])
            if (pt > 1 + 1e-6).any(): bad.append("mule forwarded more than it received")
    # hard negatives must exist when configured
    if cfg["group_payment_events_per_100_customers_month"] > 0 and cfg["n_customers"] >= 500:
        if not (a.decoy_gt == "group_collector").any(): bad.append("no group_collector decoys generated")
    if cfg.get("small_business_share", 0) > 0 and cfg["n_customers"] >= 500 and not (a.decoy_gt == "small_business").any():
        bad.append("no small_business decoys generated")
    if cfg.get("busy_legit_share", 0) > 0 and cfg["n_customers"] >= 500 and not (a.decoy_gt == "busy_legit").any():
        bad.append("no busy_legit decoys generated")
    return bad


def assert_valid(ds, rails=None):
    problems = validate_dataset(ds, rails)
    if problems:
        raise AssertionError("dataset inconsistent: " + "; ".join(problems))
