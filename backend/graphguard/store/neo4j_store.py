from __future__ import annotations
import numpy as np
from . import cypher as C
from .base import GraphStore, StoreStatus, check_hops, check_direction

BATCH = 2000
NODE_PROPS = ["kind", "bank", "created_ts", "synthetic", "is_mule_gt", "ring_id_gt"]
EDGE_PROPS = ["amount", "ts", "channel", "txn_type", "is_fraud_gt"]


def _py(v):
    return v.item() if isinstance(v, np.generic) else v


class Neo4jStore(GraphStore):
    """Thin wrapper around a neo4j driver (anything exposing .session() with .run(query, **params).data())."""
    backend = "neo4j"

    def __init__(self, driver, database: str | None = None, status: StoreStatus | None = None):
        self.driver, self.database = driver, database
        self.status = status or StoreStatus("neo4j", "neo4j", True)

    def _run(self, query, **params):
        kw = {"database": self.database} if self.database else {}
        with self.driver.session(**kw) as s:
            return s.run(query, **params).data()

    # -- lifecycle ------------------------------------------------------------------------------
    def init_schema(self):
        for q in C.SCHEMA:
            self._run(q)

    def clear(self):
        self._run(C.CLEAR)

    def ingest(self, dataset, communities: dict | None = None, batch: int = BATCH) -> dict:
        a = dataset.accounts
        rows = [{"account_id": r["account_id"], "props": {**{k: _py(r[k]) for k in NODE_PROPS if k in a.columns},
                 **({"community": int(communities[r["account_id"]])} if communities and r["account_id"] in communities else {})}}
                for r in a.to_dict("records")]
        for i in range(0, len(rows), batch):
            self._run(C.INGEST_NODES, rows=rows[i:i + batch])
        t = dataset.txns
        erows = [{"txn_id": r["txn_id"], "src": r["src"], "dst": r["dst"],
                  "props": {k: _py(r[k]) for k in EDGE_PROPS if k in t.columns}} for r in t.to_dict("records")]
        for i in range(0, len(erows), batch):
            self._run(C.INGEST_EDGES, rows=erows[i:i + batch])
        return {"nodes_sent": len(rows), "edges_sent": len(erows)}

    def set_scores(self, scores: dict, communities: dict | None = None):
        rows = [{"account_id": k, "score": float(v), "community": (communities or {}).get(k)} for k, v in scores.items()]
        for i in range(0, len(rows), BATCH):
            self._run(C.SET_SCORES, rows=rows[i:i + BATCH])

    # -- queries --------------------------------------------------------------------------------
    def stats(self):
        return {"backend": "neo4j", "n_nodes": self._run(C.COUNT_NODES)[0]["n"], "n_edges": self._run(C.COUNT_EDGES)[0]["n"]}

    def neighbourhood(self, account_id, hops=1, limit=200):
        hops = check_hops(hops)
        seen, frontier = {account_id: 0}, [account_id]          # BFS layer by layer: cost ~ neighbours, not ~ relationship paths
        for d in range(1, hops + 1):
            new = [r["id"] for r in self._run(C.NEIGHBOURS, ids=frontier) if r["id"] not in seen]
            seen.update({i: d for i in new}); frontier = new
            if not frontier: break
        ids = sorted(seen, key=lambda i: (seen[i], i))[:int(limit)]     # same ordering as NetworkXStore: (distance, id)
        nodes = {r["id"]: r["props"] for r in self._run(C.NODE_BY_IDS, ids=ids)}
        if account_id not in nodes:
            raise KeyError(account_id)
        edges = self._run(C.EDGES_AMONG, ids=ids)
        return {"nodes": [{"id": i, **nodes[i]} for i in ids if i in nodes], "edges": edges}

    def transactions(self, account_id, direction="both", limit=100):
        check_direction(direction)
        return self._run(C.transactions(direction), id=account_id, limit=int(limit))

    def paths(self, src, dst, max_hops=4, limit=5):
        return [r["path"] for r in self._run(C.shortest_paths(check_hops(max_hops)), src=src, dst=dst, limit=int(limit))]
