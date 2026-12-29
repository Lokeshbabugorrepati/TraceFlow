"""Account-level evidence: TreeSHAP feature contributions (exact, from the fitted LightGBM) + motifs found in the
actual transactions + limitations. Nothing here is generated independently of the model or the data."""
from __future__ import annotations
import time
import numpy as np
import pandas as pd
from .motifs import find_motifs, MotifParams, TxnIndex

# which model features correspond to which motif (used to attribute part of the model's risk to a pattern)
MOTIF_FEATURES = {
    "fan_in": ["in_deg", "unique_sender_share", "n_in", "amt_in", "nbr_in_mean_rapid", "nbr_in_mean_pt", "nbr_in_mean_age"],
    "fan_out": ["out_deg", "n_out", "amt_out", "nbr_out_mean_rapid", "nbr_out_mean_pt"],
    "layering_chain": ["rapid_forward_share", "pass_through_ratio", "burst_share_1h", "nbr_in_mean_rapid", "nbr_out_mean_rapid"],
    "circular_transfer": ["cycle3_count", "reciprocity", "clustering"],
}
LIMITATIONS = [
    "The model score is uncalibrated and is NOT a probability of fraud.",
    "Motifs are patterns in transaction data; legitimate activity (e.g. group bill-splitting, landlords, small businesses) can produce the same shapes.",
    "Contributions are TreeSHAP attributions of this model's score, not causal effects and not proof of wrongdoing.",
    "Data are synthetic; behaviour on real payment data has not been measured.",
    "A human investigator must verify the evidence before any adverse action.",
]


def contributions(bundle, x_row: pd.DataFrame, top_k: int = 8) -> dict:
    est = getattr(bundle.model, "est", None)
    if est is None or not hasattr(est, "predict"):
        return {"available": False, "reason": f"model '{bundle.model_name}' has no TreeSHAP support"}
    c = np.asarray(est.predict(x_row[bundle.feature_names], pred_contrib=True))[0]
    base, contrib, raw = float(c[-1]), c[:-1], float(c.sum())
    order = np.argsort(-np.abs(contrib))[:top_k]
    return {"available": True, "method": "TreeSHAP (LightGBM pred_contrib), log-odds units", "base_value": base, "raw_margin": raw,
            "additivity_check": bool(abs(base + contrib.sum() - raw) < 1e-9),
            "top_features": [{"feature": bundle.feature_names[i], "value": float(x_row.iloc[0][bundle.feature_names[i]]),
                              "contribution": float(contrib[i]), "direction": "raises risk" if contrib[i] > 0 else "lowers risk"} for i in order],
            "all": {bundle.feature_names[i]: float(contrib[i]) for i in range(len(contrib))}}


def explain_account(bundle, X: pd.DataFrame, account_id: str, txns: pd.DataFrame, motif_params: MotifParams | None = None, top_k: int = 8) -> dict:
    if account_id not in X.index:
        raise KeyError(account_id)
    row = X.loc[[account_id]]
    score = float(bundle.score(row)[0])
    contrib = contributions(bundle, row, top_k)
    motifs = find_motifs(txns, account_id, motif_params)
    pos_total = sum(v for v in contrib.get("all", {}).values() if v > 0) or 0.0
    for m in motifs:
        feats = [f for f in MOTIF_FEATURES.get(m["type"], []) if f in contrib.get("all", {})]
        s = float(sum(contrib["all"][f] for f in feats)) if contrib["available"] else None
        m["model_contribution"] = {"features": feats, "sum_shap": s,
                                   "share_of_positive_contribution": (max(s, 0.0) / pos_total if (pos_total and s is not None) else None),
                                   "note": "sum of TreeSHAP values of the features that describe this pattern (feature-to-pattern mapping is a documented heuristic)"}
    ids = sorted({t for m in motifs for t in m["txn_ids"]})
    base = txns.txns if isinstance(txns, TxnIndex) else txns
    tx = base[base.txn_id.isin(ids)].sort_values("ts")
    cols = [c for c in ["txn_id", "src", "dst", "amount", "ts", "channel", "txn_type"] if c in tx.columns]
    counter = []
    for m in motifs:
        if m["type"] == "fan_in" and m.get("prior_relationship_share", 0) >= 0.5:
            counter.append(f"{m['prior_relationship_share']:.0%} of the fan-in senders had an earlier relationship with this account (consistent with friends/family/group payments).")
    return {"account_id": account_id, "model_score": score, "score_semantics": "uncalibrated model score; not a probability",
            "risk_band": bundle.risk_band(score), "threshold": bundle.threshold, "model": bundle.model_name,
            "feature_contributions": contrib, "motifs": motifs, "suspicious_transaction_ids": ids,
            "transactions": tx[cols].to_dict("records"), "evidence_against": counter,
            "limitations": LIMITATIONS, "generated_at": time.time(),
            "disclaimer": "Decision-support only. Not definitive proof of criminal activity; requires human verification."}
