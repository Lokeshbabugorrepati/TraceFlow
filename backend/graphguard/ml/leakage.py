"""Label-leakage and feature-overlap diagnostics (used by tests and by the experiment report)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def single_feature_auc(X: pd.DataFrame, y) -> pd.Series:
    """Direction-free separability (0.5 = none, 1.0 = perfect) of each feature on its own."""
    y = np.asarray(y)
    return pd.Series({c: max(a, 1 - a) for c in X.columns for a in [roc_auc_score(y, X[c].to_numpy())]}).sort_values(ascending=False)


def class_overlap(x: pd.Series, y, lo=5, hi=95) -> float:
    """Share of positive-class values inside the central [lo,hi] percentile range of the negative class."""
    y = np.asarray(y); neg = x[y == 0]; pos = x[y == 1]
    a, b = np.percentile(neg, [lo, hi])
    return float(((pos >= a) & (pos <= b)).mean())


def detect_label_leakage(X: pd.DataFrame, y, index_ids=None, max_auc=0.95, forbidden_suffix="_gt") -> dict:
    """Returns {'ok': bool, 'problems': [...], 'top_auc': Series}. Checks: ground-truth-named columns, features that
    (nearly) reproduce the label on their own, identical-to-label columns, and ID/order artefacts."""
    y = np.asarray(y); problems = []
    problems += [f"forbidden column name: {c}" for c in X.columns if str(c).endswith(forbidden_suffix)]
    num = X.select_dtypes("number")
    auc = single_feature_auc(num, y) if num.shape[1] else pd.Series(dtype=float)
    problems += [f"feature '{c}' alone gives AUC {v:.3f} > {max_auc}" for c, v in auc.items() if v > max_auc]
    problems += [f"feature '{c}' equals the label" for c in num if np.array_equal(num[c].to_numpy() > 0, y > 0) and y.any()]
    if index_ids is not None:     # numeric suffix of the account id must carry no label information
        ids = pd.Series([int("".join(ch for ch in str(i) if ch.isdigit()) or 0) for i in index_ids])
        a = roc_auc_score(y, ids); a = max(a, 1 - a)
        if a > 0.65: problems.append(f"account-id suffix predicts the label (AUC {a:.3f})")
        a = roc_auc_score(y, np.arange(len(y))); a = max(a, 1 - a)
        if a > 0.65: problems.append(f"row order predicts the label (AUC {a:.3f})")
    return {"ok": not problems, "problems": problems, "top_auc": auc.head(10)}
