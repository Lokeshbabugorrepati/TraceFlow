"""Temporal evaluation with time-aware snapshots. One long history is cut at T1 < T2 < T3.
 train: features+labels from snapshot(T1) only | validation: snapshot(T2) | test: snapshot(T3).
 Evaluated accounts at T2/T3 exclude accounts already known as mules at the previous cutoff, so the model is
 judged on NEWLY EMERGING mules, not on re-finding what it was trained on."""
from __future__ import annotations
import numpy as np
import pandas as pd
from ..generator.config import GeneratorConfig
from ..generator.generate import generate
from ..graph.features import FeatureConfig, build_feature_table, ACCOUNT_FEATURES, ALL_FEATURES
from ..graph.snapshots import snapshot, assert_no_future, observable_labels
from .metrics import evaluate, pick_threshold_max_f1
from .registry import MODELS


def snapshot_table(ds, cutoff, rails, fcfg=None):
    s = snapshot(ds, cutoff); assert_no_future(s, cutoff)
    X = build_feature_table(s.accounts, s.txns, rails, cutoff, fcfg)
    y = observable_labels(ds, cutoff).reindex(X.index).fillna(0).astype(int)
    kind = ds.accounts.set_index("account_id").kind.reindex(X.index)
    keep = kind == "customer"
    return X[keep], y[keep]


def run_temporal(base: GeneratorConfig, rails, fractions=(0.4, 0.7, 1.0), models=("lightgbm", "random_forest", "logreg"), feature_sets=None):
    ds = generate(base, rails); t0, T = ds.meta["window_start_ts"], base.days * 86400
    cuts = [t0 + f * T for f in fractions]
    X1, y1 = snapshot_table(ds, cuts[0], rails); X2, y2 = snapshot_table(ds, cuts[1], rails); X3, y3 = snapshot_table(ds, cuts[2], rails)
    m2 = ~X2.index.isin(y1[y1 == 1].index); m3 = ~X3.index.isin(y2[y2 == 1].index) & ~X3.index.isin(y1[y1 == 1].index)
    feature_sets = feature_sets or {"account": ACCOUNT_FEATURES, "account+graph": ALL_FEATURES}
    rows = []
    for fs, cols in feature_sets.items():
        for mn in models:
            m = MODELS[mn](); m.fit(X1[cols], y1.to_numpy())
            sv = m.score(X2[m2][cols]); yv = y2[m2].to_numpy(); thr = pick_threshold_max_f1(yv, sv)       # threshold: validation only
            st = m.score(X3[m3][cols]); yt = y3[m3].to_numpy()
            r = evaluate(yt, st, thr); r.update(features=fs, model=mn, split="temporal_test", train_positives=int(y1.sum()),
                                                val_positives=int(yv.sum()), cutoffs_days=[f * base.days for f in fractions])
            rows.append(r)
    return rows
