"""Model registry. Adding a model = adding one entry; nothing else in the pipeline changes.
Each factory returns an object with fit(X, y) and score(X) -> higher = more suspicious.
Hyper-parameters are fixed defaults (no tuning has been performed)."""
from __future__ import annotations
from typing import Callable
import numpy as np


class SkModel:
    def __init__(self, est, supervised=True, proba=True):
        self.est, self.supervised, self.proba = est, supervised, proba

    def fit(self, X, y=None):
        self.est.fit(X, y) if self.supervised else self.est.fit(X)   # unsupervised models never see y
        return self

    def score(self, X):
        if self.proba:
            return self.est.predict_proba(X)[:, 1]
        return -self.est.score_samples(X)


class SingleFeatureRule:
    """Non-learned rule: score = one feature (e.g. share of near-limit amounts)."""
    supervised = False

    def __init__(self, feature):
        self.feature = feature

    def fit(self, X, y=None):
        return self

    def score(self, X):
        return np.asarray(X[self.feature], float)


def _logreg():
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    return SkModel(make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)))


def _rf():
    from sklearn.ensemble import RandomForestClassifier
    return SkModel(RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample",
                                          n_jobs=2, random_state=0))


def _lgbm():
    import lightgbm as lgb
    return SkModel(lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=5,
                                      subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                      class_weight="balanced", random_state=0, verbose=-1, n_jobs=2))


LGBM_GRID = [dict(num_leaves=7, n_estimators=150), dict(num_leaves=15, n_estimators=300), dict(num_leaves=31, n_estimators=300)]


def lightgbm_with(num_leaves=15, n_estimators=300):
    import lightgbm as lgb
    return SkModel(lgb.LGBMClassifier(n_estimators=n_estimators, learning_rate=0.05, num_leaves=num_leaves, min_child_samples=5,
                                      subsample=0.8, subsample_freq=1, colsample_bytree=0.8, class_weight="balanced",
                                      random_state=0, verbose=-1, n_jobs=2))


def _iforest():
    from sklearn.ensemble import IsolationForest
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    est = make_pipeline(StandardScaler(), IsolationForest(n_estimators=300, random_state=0, n_jobs=2))
    class IF(SkModel):
        def score(self, X):
            return -self.est[-1].score_samples(self.est[0].transform(X))
    return IF(est, supervised=False, proba=False)


MODELS: dict[str, Callable] = {
    "logreg": _logreg, "random_forest": _rf, "lightgbm": _lgbm, "isolation_forest": _iforest,
    "rule_near_limit": lambda: SingleFeatureRule("near_limit_share"),
}
