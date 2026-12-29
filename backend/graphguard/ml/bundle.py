"""Model bundle: model + feature pipeline definition saved together; inference loads it instead of re-creating logic."""
from __future__ import annotations
import hashlib, json, time
from dataclasses import dataclass, field
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from ..graph.features import FeatureConfig, build_feature_table, ALL_FEATURES

SCHEMA_VERSION = 1


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass
class ModelBundle:
    model: object                      # fitted scorer exposing score(X); tree models expose .est for TreeSHAP
    model_name: str
    feature_names: list[str]           # ORDER matters: the model was fitted on exactly this column order
    fcfg: FeatureConfig
    threshold: float                   # chosen on validation
    meta: dict = field(default_factory=dict)   # seeds, prevalence, tuning log, validation metrics, rails provenance...

    # ---- inference path (identical code to training: build_feature_table) -------------------------------
    def features(self, accounts: pd.DataFrame, txns: pd.DataFrame, rails, t_end: float) -> pd.DataFrame:
        X = build_feature_table(accounts, txns, rails, t_end, self.fcfg)
        missing = [c for c in self.feature_names if c not in X.columns]
        if missing:
            raise ValueError(f"pipeline drift: features missing at inference: {missing}")
        return X[self.feature_names].fillna(self.fcfg.missing_value)

    def score(self, X: pd.DataFrame) -> np.ndarray:
        if list(X.columns) != self.feature_names:
            raise ValueError("feature order/names differ from the training pipeline")
        return np.asarray(self.model.score(X), float)

    def risk_band(self, s: float) -> str:
        """Heuristic bands on the (uncalibrated) model score: below the validation-chosen threshold -> low."""
        return "low" if s < self.threshold else ("review" if s < self.threshold + 0.5 * (1 - self.threshold) else "high")

    # ---- persistence ---------------------------------------------------------------------------------------
    def save(self, directory: str | Path) -> Path:
        d = Path(directory); d.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, d / "model.joblib")
        spec = {"schema_version": SCHEMA_VERSION, "model_name": self.model_name, "feature_names": self.feature_names,
                "feature_config": self.fcfg.to_dict(), "threshold": self.threshold, "model_sha256": _sha(d / "model.joblib"),
                "score_semantics": "uncalibrated model score in [0,1]; NOT a probability of fraud", "meta": self.meta,
                "saved_at": time.time()}
        (d / "pipeline.json").write_text(json.dumps(spec, indent=2, default=float))
        return d

    @classmethod
    def load(cls, directory: str | Path) -> "ModelBundle":
        d = Path(directory); spec = json.loads((d / "pipeline.json").read_text())
        if spec["schema_version"] != SCHEMA_VERSION:
            raise ValueError(f"unsupported bundle schema {spec['schema_version']}")
        if _sha(d / "model.joblib") != spec["model_sha256"]:
            raise ValueError("model.joblib does not match pipeline.json (corrupt or tampered bundle)")
        unknown = [c for c in spec["feature_names"] if c not in ALL_FEATURES]
        if unknown:
            raise ValueError(f"bundle uses features this code version does not compute: {unknown}")
        fc = FeatureConfig(**spec["feature_config"])
        return cls(joblib.load(d / "model.joblib"), spec["model_name"], spec["feature_names"], fc, spec["threshold"], spec["meta"])
