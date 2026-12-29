"""Evaluation metrics. All thresholds are chosen on validation data and then frozen."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve, roc_curve


def pick_threshold_max_f1(y, s):
    p, r, thr = precision_recall_curve(y, s)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(thr[int(np.argmax(f1))]) if len(thr) else 0.5


def precision_recall_at_k(y, s, k):
    y, s = np.asarray(y), np.asarray(s, float)
    k = min(k, len(y)); top = np.argsort(-s, kind="stable")[:k]
    tp = int(y[top].sum()); pos = int(np.sum(y))
    return tp / k if k else 0.0, tp / pos if pos else 0.0


def evaluate(y, s, thr) -> dict:
    y = np.asarray(y).astype(int); s = np.asarray(s, float)
    pred = (s >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    n_pos = int(y.sum())
    p_k, r_k = precision_recall_at_k(y, s, max(n_pos, 1))
    p50, r50 = precision_recall_at_k(y, s, 50)
    return {"n": int(len(y)), "n_pos": n_pos, "threshold": float(thr),
            "pr_auc": float(average_precision_score(y, s)) if n_pos else float("nan"),
            "roc_auc": float(roc_auc_score(y, s)) if 0 < n_pos < len(y) else float("nan"),
            "precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "fpr": fp / (fp + tn) if fp + tn else 0.0, "fnr": fn / (fn + tp) if fn + tp else 0.0,
            "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
            "precision_at_npos": p_k, "recall_at_npos": r_k, "precision_at_50": p50, "recall_at_50": r50}


def curves(y, s, max_points=200):
    """ROC and PR curve points (thinned) for the UI."""
    fpr, tpr, _ = roc_curve(y, s); p, r, _ = precision_recall_curve(y, s)
    def thin(a, b):
        idx = np.unique(np.linspace(0, len(a) - 1, min(max_points, len(a))).astype(int))
        return {"x": a[idx].tolist(), "y": b[idx].tolist()}
    return {"roc": thin(fpr, tpr), "pr": thin(r, p)}


def evaluate_by_scenario(y, s, scen, thr) -> dict:
    """Per-scenario ranking/detection quality: positives = mules of ONE scenario, negatives = all non-mules
    (mules of other scenarios are excluded so they cannot count as false positives for this scenario)."""
    y, s, scen = np.asarray(y).astype(int), np.asarray(s, float), np.asarray(scen)
    out = {}
    for sc in sorted(set(scen[y == 1])):
        m = (y == 0) | (scen == sc)
        r = evaluate(y[m], s[m], thr)
        out[sc] = {k: r[k] for k in ("n", "n_pos", "pr_auc", "roc_auc", "precision", "recall", "f1", "fpr")}
    return out
