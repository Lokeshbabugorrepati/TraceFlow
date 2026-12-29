"""Payment-rail registry loaded from config/payment_rails.yaml (no limits hardcoded in code)."""
from __future__ import annotations
from pathlib import Path
import yaml

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "config" / "payment_rails.yaml"


class RailRegistry:
    def __init__(self, raw: dict):
        self.raw = raw
        self.sources = {s["id"]: s for s in raw["sources"]}
        self.rails = raw["rails"]
        self.profile = raw["account_limit_profile"]
        self.problems = self.validate()
        if self.problems:
            raise ValueError("Invalid rail config: " + "; ".join(self.problems))

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "RailRegistry":
        with open(path or DEFAULT_PATH) as fh:
            return cls(yaml.safe_load(fh))

    def validate(self) -> list[str]:
        out = []
        levels = set(self.raw["verification_levels"])
        for sid, s in self.sources.items():
            if s.get("verification") not in levels:
                out.append(f"source {sid}: unknown verification level")
        for name, r in self.rails.items():
            ids = r.get("source_ids") or []
            if not ids:
                out.append(f"rail {name}: no sources")
            out += [f"rail {name}: unknown source {i}" for i in ids if i not in self.sources]
            if r.get("per_txn_cap_inr") is None and r.get("modelling_cap_inr") is None:
                out.append(f"rail {name}: needs per_txn_cap_inr or modelling_cap_inr")
        p = self.profile
        if len(p["multipliers"]) != len(p["probabilities"]) or abs(sum(p["probabilities"]) - 1) > 1e-9:
            out.append("account_limit_profile: probabilities must match multipliers and sum to 1")
        return out

    def cap(self, rail: str, multiplier: float = 1.0) -> float:
        """Effective per-transaction cap. NEFT has no official cap -> modelling cap, never scaled."""
        r = self.rails[rail]
        if r.get("per_txn_cap_inr") is None:
            return float(r["modelling_cap_inr"])
        return float(r["per_txn_cap_inr"]) * multiplier

    def has_official_cap(self, rail: str) -> bool:
        return self.rails[rail].get("per_txn_cap_inr") is not None

    def provenance(self) -> dict:
        """Compact provenance block stored with every generated dataset."""
        return {
            "config_version": self.raw["version"],
            "retrieved_on": self.raw["retrieved_on"],
            "rails": {k: {"per_txn_cap_inr": v.get("per_txn_cap_inr"),
                          "sources": [{"id": i, "verification": self.sources[i]["verification"]}
                                      for i in v["source_ids"]]}
                      for k, v in self.rails.items()},
        }
