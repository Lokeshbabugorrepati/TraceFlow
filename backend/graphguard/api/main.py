"""API: graph backend endpoints (Phase 2) + model-backed scoring/explanation (Phase 3).
Inference loads the saved ModelBundle and calls the SAME feature entry point used in training."""
from __future__ import annotations
import os, time
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator
from ..explain.evidence import explain_account
from ..explain.motifs import TxnIndex
from ..generator.generate import Dataset
from ..graph.communities import anomalous_subgraph_communities
from ..ml.bundle import ModelBundle
from ..rails import RailRegistry
from ..store.factory import connect_store

DISCLAIMER = ("Risk scores are decision-support indicators, not definitive proof of criminal activity. "
              "Human investigation and appropriate verification are required before taking adverse action.")
MAX_ACCOUNTS, MAX_TXNS = 5000, 50000


class AccountIn(BaseModel):
    account_id: str = Field(min_length=1, max_length=64)
    created_ts: float


class TxnIn(BaseModel):
    txn_id: str = Field(min_length=1, max_length=64)
    src: str; dst: str
    amount: float = Field(gt=0, lt=1e9)
    ts: float
    channel: Literal["UPI", "IMPS", "NEFT"]
    txn_type: str = "P2P"


class ScoreRequest(BaseModel):
    as_of_ts: float
    accounts: list[AccountIn] = Field(max_length=MAX_ACCOUNTS)
    transactions: list[TxnIn] = Field(max_length=MAX_TXNS)
    account_ids: list[str] | None = None
    include_features: bool = False

    @model_validator(mode="after")
    def _consistent(self):
        ids = [a.account_id for a in self.accounts]
        if len(set(ids)) != len(ids): raise ValueError("duplicate account_id")
        tids = [t.txn_id for t in self.transactions]
        if len(set(tids)) != len(tids): raise ValueError("duplicate txn_id")
        known = set(ids)
        for t in self.transactions:
            if t.src == t.dst: raise ValueError(f"self-transfer {t.txn_id}")
            if t.src not in known or t.dst not in known: raise ValueError(f"transaction {t.txn_id} references an unknown account")
            if t.ts > self.as_of_ts: raise ValueError(f"transaction {t.txn_id} is after as_of_ts (future data is not allowed)")
        if self.account_ids and not set(self.account_ids) <= known: raise ValueError("account_ids contains unknown accounts")
        return self


def create_app(dataset: Dataset | None = None, store=None, bundle: ModelBundle | None = None, rails: RailRegistry | None = None) -> FastAPI:
    app = FastAPI(title="GraphGuard API", version="0.3.0")
    origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",") if o.strip()]
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["Content-Type"])   # explicit allow-list, no "*"
    rails = rails or RailRegistry.from_yaml()
    if store is None:
        if dataset is None:
            path = Path(os.getenv("DATASET_DIR", "data/demo"))
            if not (path / "accounts.csv.gz").exists():
                raise RuntimeError(f"No dataset at {path}. Run scripts/generate_dataset.py first.")
            dataset = Dataset.load(path)
        store = connect_store(dataset)
    if bundle is None:
        md = Path(os.getenv("MODEL_DIR", "models/default"))
        bundle = ModelBundle.load(md) if (md / "pipeline.json").exists() else None
    app.state.store, app.state.bundle, app.state.rails, app.state.dataset = store, bundle, rails, dataset
    app.state.X, app.state.scores, app.state.index = None, None, None
    if bundle is not None and dataset is not None:            # features for the loaded dataset via the saved pipeline
        X = bundle.features(dataset.accounts, dataset.txns, rails, dataset.meta["window_end_ts"])
        app.state.X, app.state.scores = X, dict(zip(X.index, bundle.score(X)))
        app.state.index = TxnIndex(dataset.txns)        # built once; every explanation reuses it

    def need_model():
        if app.state.bundle is None or app.state.X is None:
            raise HTTPException(503, "no model bundle/dataset loaded")
        return app.state.bundle

    @app.get("/health")
    def health():
        return {"status": "ok", "graph_backend": app.state.store.status.to_dict(), "model_loaded": app.state.bundle is not None,
                "synthetic_data": True, "disclaimer": DISCLAIMER}

    @app.get("/graph/backend")
    def backend(): return app.state.store.status.to_dict()

    @app.get("/graph/stats")
    def stats(): return app.state.store.stats()

    @app.get("/graph/neighbourhood/{account_id}")
    def neighbourhood(account_id: str, hops: int = Query(1, ge=1, le=4), limit: int = Query(200, ge=1, le=1000)):
        try:
            return {**app.state.store.neighbourhood(account_id, hops, limit), "backend": app.state.store.backend}
        except KeyError:
            raise HTTPException(404, f"unknown account {account_id}")

    @app.get("/graph/transactions/{account_id}")
    def txns(account_id: str, direction: str = Query("both", pattern="^(in|out|both)$"), limit: int = Query(100, ge=1, le=1000)):
        return {"transactions": app.state.store.transactions(account_id, direction, limit), "backend": app.state.store.backend}

    @app.get("/graph/paths")
    def paths(src: str, dst: str, max_hops: int = Query(4, ge=1, le=4), limit: int = Query(5, ge=1, le=20)):
        try:
            return {"paths": app.state.store.paths(src, dst, max_hops, limit), "backend": app.state.store.backend}
        except KeyError:
            raise HTTPException(404, "unknown account")

    @app.get("/model")
    def model_info():
        b = need_model()
        return {"model_name": b.model_name, "feature_names": b.feature_names, "feature_config": b.fcfg.to_dict(), "threshold": b.threshold,
                "score_semantics": "uncalibrated model score in [0,1]; NOT a probability of fraud", "meta": b.meta}

    @app.get("/accounts/{account_id}/risk")
    def risk(account_id: str):
        b = need_model()
        if account_id not in app.state.scores: raise HTTPException(404, f"unknown account {account_id}")
        s = float(app.state.scores[account_id])
        return {"account_id": account_id, "model_score": s, "risk_band": b.risk_band(s), "threshold": b.threshold,
                "score_semantics": "uncalibrated; not a probability", "model": b.model_name, "scored_at": time.time(),
                "synthetic_data": True, "disclaimer": DISCLAIMER}

    @app.get("/accounts/{account_id}/explanation")
    def explanation(account_id: str):
        b = need_model()
        try:
            return explain_account(b, app.state.X, account_id, app.state.index)
        except KeyError:
            raise HTTPException(404, f"unknown account {account_id}")

    @app.get("/clusters/suspicious")
    def clusters(top_frac: float = Query(0.03, gt=0, le=0.2)):
        need_model(); ds = app.state.dataset
        labels, seeds = anomalous_subgraph_communities(ds.accounts, ds.txns, app.state.X, top_frac=top_frac, method="louvain", seed=1)
        out = {}
        for a, c in labels.items(): out.setdefault(c, []).append(a)
        return {"method": "anomalous-subgraph Louvain (label-free)", "clusters": [
            {"cluster_id": int(c), "n_accounts": len(m), "accounts": m, "mean_model_score": float(sum(app.state.scores[a] for a in m) / len(m))}
            for c, m in sorted(out.items(), key=lambda kv: -len(kv[1]))], "disclaimer": DISCLAIMER}

    @app.post("/score")
    def score(req: ScoreRequest):
        """Score raw records through the saved pipeline (same feature code as training)."""
        import pandas as pd
        b = need_model()
        acc = pd.DataFrame([a.model_dump() for a in req.accounts])
        tx = pd.DataFrame([t.model_dump() for t in req.transactions])
        if acc.empty: raise HTTPException(422, "no accounts")
        if tx.empty: tx = pd.DataFrame(columns=["txn_id", "src", "dst", "amount", "ts", "channel", "txn_type"])
        t0 = time.perf_counter()
        X = b.features(acc, tx.sort_values("ts", kind="stable"), app.state.rails, req.as_of_ts)
        s = b.score(X); ids = req.account_ids or list(X.index)
        res = [{"account_id": i, "model_score": float(s[X.index.get_loc(i)]), "risk_band": b.risk_band(float(s[X.index.get_loc(i)])),
                **({"features": X.loc[i].to_dict()} if req.include_features else {})} for i in ids]
        return {"results": res, "n_accounts": len(acc), "n_transactions": len(tx), "model": b.model_name, "scored_at": time.time(),
                "latency_ms": (time.perf_counter() - t0) * 1000, "score_semantics": "uncalibrated; not a probability", "disclaimer": DISCLAIMER}

    return app
