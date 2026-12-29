"""Baseline experiment with a sealed test partition.
Order of operations (enforced in code, verified by tests):
 1. fit every candidate on TRAIN; tune hyper-parameters on VALIDATION only; choose each threshold on VALIDATION
 2. freeze a Selection from validation rows
 3. only then reveal test labels and evaluate (test never feeds back into any decision)."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
from ..generator.config import GeneratorConfig
from ..generator.generate import generate_splits
from ..graph.features import FeatureConfig, build_feature_table, ACCOUNT_FEATURES, GRAPH_FEATURES, ALL_FEATURES
from .metrics import evaluate, evaluate_by_scenario, pick_threshold_max_f1
from .protocol import SealedTest, select_on_validation
from .registry import MODELS, lightgbm_with, LGBM_GRID

FEATURE_SETS = {"account": ACCOUNT_FEATURES, "graph": GRAPH_FEATURES, "account+graph": ALL_FEATURES}
TEST_SPLITS = ("test_seen", "test_unseen")


def build_tables(splits, rails, fcfg: FeatureConfig | None = None, sealed=TEST_SPLITS):
    out = {}
    for name, ds in splits.items():
        X = build_feature_table(ds.accounts, ds.txns, rails, ds.meta["window_end_ts"], fcfg)
        a = ds.accounts.set_index("account_id"); keep = a.index[a.kind == "customer"]   # retail accounts (KYC attribute, not a label)
        X, y, scen = X.loc[keep], a.is_mule_gt.loc[keep].to_numpy(), a.scenario_gt.loc[keep].to_numpy()
        out[name] = SealedTest(name, X, y, scen) if name in sealed else dict(X=X, y=y, scen=scen)
    return out


def _fit(mname, cols, T):
    """Fit on train; tune on validation only (LightGBM small grid)."""
    Xtr, ytr, Xva, yva = T["train"]["X"][cols], T["train"]["y"], T["val"]["X"][cols], T["val"]["y"]
    if mname != "lightgbm":
        m = MODELS[mname](); m.fit(Xtr, ytr if getattr(m, "supervised", True) else None); return m, "default", []
    from sklearn.metrics import average_precision_score
    log, best = [], None
    for p in LGBM_GRID:
        m = lightgbm_with(**p).fit(Xtr, ytr); ap = float(average_precision_score(yva, m.score(Xva)))
        log.append({**p, "val_pr_auc": ap})
        if best is None or ap > best[0]: best = (ap, m, p)
    return best[1], json.dumps(best[2]), log


def run_replicate(base: GeneratorConfig, rails, models=tuple(MODELS), feature_sets=FEATURE_SETS, fcfg=None):
    """The existing independent-graph benchmark (train / val / test_seen / test_unseen)."""
    return run_on_splits(generate_splits(base, rails), rails, models, feature_sets, fcfg, TEST_SPLITS)


def run_on_splits(splits, rails, models, feature_sets, fcfg, test_splits, per_scenario=False):
    """Protocol shared by every experiment: fit on `train`, tune + threshold on `val`, freeze a Selection, THEN reveal sealed test labels."""
    T = build_tables(splits, rails, fcfg, sealed=test_splits)
    fitted, rows = {}, []
    for fs, cols in feature_sets.items():                                  # ---- phase 1: train + validation only
        for mname in models:
            if mname == "rule_near_limit" and "near_limit_share" not in cols: continue
            t0 = time.perf_counter(); m, params, tlog = _fit(mname, cols, T); fit_s = time.perf_counter() - t0
            Xv = T["val"]["X"][cols]; t1 = time.perf_counter(); sv = m.score(Xv); lat = (time.perf_counter() - t1) / len(Xv) * 1000
            thr = pick_threshold_max_f1(T["val"]["y"], sv)
            r = evaluate(T["val"]["y"], sv, thr); r.update(features=fs, model=mname, split="val", params=params, fit_seconds=fit_s, latency_ms_per_account=lat)
            rows.append(r); fitted[(fs, mname)] = (m, thr, cols, params, tlog)
    sel = select_on_validation([r for r in rows if r["split"] == "val"])   # ---- phase 2: freeze selection
    for (fs, mname), (m, thr, cols, params, _) in fitted.items():          # ---- phase 3: sealed test evaluation
        for sp in test_splits:
            y, scen = T[sp].reveal(sel); X = T[sp].X[cols]
            t1 = time.perf_counter(); s = m.score(X); lat = (time.perf_counter() - t1) / len(X) * 1000
            r = evaluate(y, s, thr); r.update(features=fs, model=mname, split=sp, params=params, latency_ms_per_account=lat,
                                              selected=(fs == sel.feature_set and mname == sel.model))
            pos = scen != ""
            r["recall_by_scenario"] = {sc: float(((s >= thr) & (scen == sc)).sum() / max(1, (scen == sc).sum())) for sc in sorted(set(scen[pos]))}
            if per_scenario: r["metrics_by_scenario"] = evaluate_by_scenario(y, s, scen, thr)
            rows.append(r)
    return rows, T, sel, fitted


def run_experiment(seeds=(42, 1042, 2042), base: GeneratorConfig | None = None, rails=None, out_path=None):
    from ..rails import RailRegistry
    rails = rails or RailRegistry.from_yaml(); base = base or GeneratorConfig()
    rows, sels = [], []
    for sd in seeds:
        r, _, sel, _ = run_replicate(base.with_(seed=sd), rails)
        for x in r: x["replicate_seed"] = sd
        rows += r; sels.append({"seed": sd, **sel.__dict__})
    df = pd.json_normalize(rows)
    payload = {"seeds": list(seeds), "base_config": base.to_dict(), "selections_on_validation": sels, "rows": rows,
               "note": "each replicate = 4 independent generated graphs; test labels revealed only after selection was frozen on validation"}
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True); Path(out_path).write_text(json.dumps(payload, indent=1, default=float))
    return df, payload


def summarise(df: pd.DataFrame, metrics=("pr_auc", "roc_auc", "precision", "recall", "f1", "fpr", "precision_at_npos", "recall_at_npos")) -> pd.DataFrame:
    g = df.groupby(["split", "features", "model"])[list(metrics)]
    return g.mean().round(3).astype(str) + " ± " + g.std().round(3).astype(str)
