"""Time-aware graph snapshots. A snapshot at cutoff T contains ONLY transactions with ts <= T and accounts
created <= T. Features, communities and labels for that snapshot are computed from it alone."""
from __future__ import annotations
import numpy as np
import pandas as pd
from ..generator.generate import Dataset


def snapshot(ds: Dataset, cutoff_ts: float) -> Dataset:
    tx = ds.txns[ds.txns.ts <= cutoff_ts].reset_index(drop=True)
    acc = ds.accounts[ds.accounts.created_ts <= cutoff_ts].reset_index(drop=True)
    known = set(acc.account_id)
    tx = tx[tx.src.isin(known) & tx.dst.isin(known)].reset_index(drop=True)
    meta = {**ds.meta, "window_end_ts": float(cutoff_ts), "snapshot_cutoff_ts": float(cutoff_ts)}
    return Dataset(acc, tx, ds.rings, meta)


def assert_no_future(snap: Dataset, cutoff_ts: float) -> None:
    if len(snap.txns) and snap.txns.ts.max() > cutoff_ts:
        raise AssertionError(f"future transaction in snapshot: max ts {snap.txns.ts.max()} > cutoff {cutoff_ts}")
    if len(snap.accounts) and snap.accounts.created_ts.max() > cutoff_ts:
        raise AssertionError("account created after cutoff present in snapshot")


def observable_labels(ds: Dataset, cutoff_ts: float) -> pd.Series:
    """Ground-truth label AS OF the cutoff (training/evaluation only): an account counts as a mule at T only
    if it has taken part in a ring flow with ts <= T. Mules that become active later are labelled 0 at T."""
    f = ds.txns[(ds.txns.is_fraud_gt == 1) & (ds.txns.ts <= cutoff_ts)]
    mules = set(ds.accounts[ds.accounts.is_mule_gt == 1].account_id)
    seen = set(f.dst) | (set(f.src) & mules)
    a = ds.accounts[ds.accounts.created_ts <= cutoff_ts]
    return pd.Series(a.account_id.isin(seen & mules).astype(int).to_numpy(), index=a.account_id, name="label_at_T")
