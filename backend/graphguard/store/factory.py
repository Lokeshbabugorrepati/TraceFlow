from __future__ import annotations
import os
from .base import StoreStatus
from .neo4j_store import Neo4jStore
from .networkx_store import NetworkXStore


def connect_store(dataset, prefer: str | None = None, uri: str | None = None, user: str | None = None,
                  password: str | None = None, timeout: float = 3.0, communities: dict | None = None):
    """Try Neo4j (when requested); on ANY failure fall back to NetworkX and say why.
    The returned store's `.status` always reports requested vs active backend."""
    prefer = (prefer or os.getenv("GRAPH_BACKEND", "neo4j")).lower()
    uri = uri or os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user = user or os.getenv("NEO4J_USER", "neo4j")
    password = password or os.getenv("NEO4J_PASSWORD", "")
    if prefer == "networkx":
        return NetworkXStore(dataset, StoreStatus("networkx", "networkx", False, "", ""), communities)
    reason = ""
    try:
        from neo4j import GraphDatabase
        driver = GraphDatabase.driver(uri, auth=(user, password), connection_timeout=timeout,
                                      max_transaction_retry_time=timeout)
        driver.verify_connectivity()
        st = StoreStatus("neo4j", "neo4j", True, "", uri)
        return Neo4jStore(driver, status=st)
    except Exception as e:      # noqa: BLE001 - any connectivity/auth/import problem => fallback
        reason = f"{type(e).__name__}: {str(e)[:160]}"
    return NetworkXStore(dataset, StoreStatus("neo4j", "networkx", False, reason, uri), communities)
