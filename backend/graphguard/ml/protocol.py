"""Evaluation protocol: the test partition is SEALED. Its labels cannot be read until a Selection that was
frozen on validation data exists, so tuning / threshold / model / feature selection cannot touch test labels."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Selection:
    model: str
    feature_set: str
    params: str
    chosen_on: str            # always "validation"
    val_pr_auc: float


def select_on_validation(val_rows: list[dict]) -> Selection:
    """Pick the final (model, feature set) from VALIDATION rows only: best PR-AUC, ties -> lower latency.
    Unsupervised baselines and the single-feature rule are eligible; the metric decides."""
    if not val_rows or any(r["split"] != "val" for r in val_rows):
        raise ValueError("model selection accepts validation rows only")
    best = sorted(val_rows, key=lambda r: (-round(r["pr_auc"], 6), r["latency_ms_per_account"]))[0]
    return Selection(best["model"], best["features"], best.get("params", ""), "validation", float(best["pr_auc"]))


class SealedTest:
    """Holds a test partition. Features are readable (they are unlabeled); labels are not until `reveal`."""
    def __init__(self, name: str, X, y, scen):
        self.name, self.X, self._y, self._scen, self.reveals = name, X, np.asarray(y), np.asarray(scen), 0

    @property
    def y(self):
        raise PermissionError(f"labels of sealed split '{self.name}' are not available before final evaluation")

    def reveal(self, selection: Selection):
        if not isinstance(selection, Selection) or selection.chosen_on != "validation":
            raise PermissionError("test labels can only be revealed after a validation-frozen Selection")
        self.reveals += 1
        return self._y, self._scen
