import pytest
from graphguard.store import cypher as C
from graphguard.store.base import StoreStatus
from graphguard.store.factory import connect_store
from graphguard.store.neo4j_store import Neo4jStore
from graphguard.store.networkx_store import NetworkXStore


class FakeSession:
    def __init__(self, log, replies): self.log, self.replies = log, replies
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def run(self, q, **p):
        self.log.append((q, p)); r = self.replies
        class R:
            def data(_): return r(q, p) if callable(r) else r
        return R()


class FakeDriver:
    def __init__(self, replies=()): self.log, self.replies = [], replies
    def session(self, **kw): return FakeSession(self.log, self.replies)


def test_schema_has_unique_constraint_and_indexes():
    d = FakeDriver(); Neo4jStore(d).init_schema()
    qs = [q for q, _ in d.log]
    assert any("REQUIRE a.account_id IS UNIQUE" in q for q in qs) and any("INDEX transfer_ts" in q for q in qs)
    assert all("IF NOT EXISTS" in q for q in qs)                     # idempotent init


def test_ingest_batches_and_binds_parameters(ds_all):
    d = FakeDriver(); out = Neo4jStore(d).ingest(ds_all, {a: 0 for a in ds_all.accounts.account_id}, batch=5000)
    node_calls = [p["rows"] for q, p in d.log if q == C.INGEST_NODES]
    edge_calls = [p["rows"] for q, p in d.log if q == C.INGEST_EDGES]
    assert sum(map(len, node_calls)) == len(ds_all.accounts) == out["nodes_sent"]
    assert sum(map(len, edge_calls)) == len(ds_all.txns) and all(len(c) <= 5000 for c in edge_calls)
    assert "community" in node_calls[0][0]["props"] and "gt_" not in str(node_calls[0][0]["props"])
    sample = edge_calls[0][0]; assert {"txn_id", "src", "dst", "props"} <= set(sample)


def test_ingest_properties_are_plain_python_types(ds_all):
    d = FakeDriver(); Neo4jStore(d).ingest(ds_all)
    for _, p in d.log[:3]:
        for row in p["rows"][:20]:
            for v in row["props"].values():
                assert type(v).__module__ == "builtins"


def test_hops_are_validated_against_injection():
    s = Neo4jStore(FakeDriver())
    for bad in ("1; MATCH (n) DETACH DELETE n", 0, 99, -1):
        with pytest.raises((ValueError, TypeError)):
            s.neighbourhood("x", bad)
        with pytest.raises((ValueError, TypeError)):
            s.paths("a", "b", bad)
    with pytest.raises(ValueError):
        s.transactions("x", "sideways")


def test_values_never_interpolated_into_cypher():
    d = FakeDriver(lambda q, p: [{"id": "A'; DROP", "props": {}}] if "properties(a)" in q else [])
    try: Neo4jStore(d).neighbourhood("A'; DROP", 2)
    except KeyError: pass
    for q, p in d.log:
        assert "DROP" not in q and "A'" not in q
    assert any("A'; DROP" in (p.get("ids") or []) for _, p in d.log)


def test_cypher_shapes():
    assert "$ids" in C.NEIGHBOURS and "DISTINCT" in C.NEIGHBOURS and "*" not in C.NEIGHBOURS          # no variable-length expansion
    assert "allShortestPaths" in C.shortest_paths(4) and "*..4" in C.shortest_paths(4) and "RETURN DISTINCT" in C.shortest_paths(4)


def test_neo4j_neighbourhood_expands_layer_by_layer_with_networkx_ordering():
    layers = {("A",): ["B", "C"], ("B", "C"): ["A", "D", "E"], ("D", "E"): ["B"]}
    def replies(q, p):
        if q == C.NEIGHBOURS: return [{"id": i} for i in layers.get(tuple(p["ids"]), [])]
        if "properties(a)" in q: return [{"id": i, "props": {"kind": "customer"}} for i in p["ids"]]
        return [{"src": "A", "dst": "B", "n_txn": 2, "amount": 50.0}]
    d = FakeDriver(replies); nb = Neo4jStore(d).neighbourhood("A", 2)
    assert [n["id"] for n in nb["nodes"]] == ["A", "B", "C", "D", "E"] and nb["edges"][0]["n_txn"] == 2
    assert [p["ids"] for q, p in d.log if q == C.NEIGHBOURS] == [["A"], ["B", "C"]]                # exactly `hops` layer queries
    assert [n["id"] for n in Neo4jStore(FakeDriver(replies)).neighbourhood("A", 2, limit=3)["nodes"]] == ["A", "B", "C"]


def test_fallback_to_networkx_when_neo4j_unreachable(ds_all):
    s = connect_store(ds_all, prefer="neo4j", uri="bolt://127.0.0.1:1", timeout=1)
    st = s.status
    assert (st.requested, st.active, st.reachable) == ("neo4j", "networkx", False) and st.reason
    assert s.backend == "networkx" and s.stats()["n_edges"] == len(ds_all.txns)


def test_explicit_networkx_backend(ds_all):
    s = connect_store(ds_all, prefer="networkx")
    assert s.status.requested == s.status.active == "networkx" and s.status.reason == ""


@pytest.fixture(scope="module")
def nx_store(ds_all): return NetworkXStore(ds_all)


def test_networkx_neighbourhood_is_consistent(nx_store, ds_all):
    a = ds_all.accounts[ds_all.accounts.is_mule_gt == 1].account_id.iloc[0]
    nb = nx_store.neighbourhood(a, 1)
    ids = {n["id"] for n in nb["nodes"]}
    assert a in ids and all(e["src"] in ids and e["dst"] in ids for e in nb["edges"])
    direct = set(ds_all.txns[ds_all.txns.src == a].dst) | set(ds_all.txns[ds_all.txns.dst == a].src)
    assert direct | {a} == ids or len(ids) == 200
    assert nx_store.neighbourhood(a, 2)["nodes"].__len__() >= len(ids)


def test_networkx_transactions_direction(nx_store, ds_all):
    a = ds_all.accounts[ds_all.accounts.is_mule_gt == 1].account_id.iloc[0]
    assert all(t["dst"] == a for t in nx_store.transactions(a, "in"))
    assert all(t["src"] == a for t in nx_store.transactions(a, "out"))
    ts = [t["ts"] for t in nx_store.transactions(a, "both")]; assert ts == sorted(ts, reverse=True)


def test_networkx_paths_follow_money_direction(nx_store, ds_all):
    f = ds_all.txns[ds_all.txns.is_fraud_gt == 1].iloc[0]
    ps = nx_store.paths(f.src, f.dst, 3)
    assert ps and all(p[0] == f.src and p[-1] == f.dst for p in ps)
    with pytest.raises(KeyError): nx_store.paths("nope", f.dst)


def test_unknown_account_raises(nx_store):
    with pytest.raises(KeyError): nx_store.neighbourhood("nope")


import os
def _neo4j_up():
    try:
        from neo4j import GraphDatabase
        d = GraphDatabase.driver(os.getenv("NEO4J_URI", "bolt://localhost:7687"),
                                 auth=(os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", "")), connection_timeout=2)
        d.verify_connectivity(); d.close(); return True
    except Exception: return False


@pytest.mark.neo4j
@pytest.mark.skipif(not _neo4j_up(), reason="no live Neo4j reachable (set NEO4J_URI/NEO4J_PASSWORD)")
def test_live_neo4j_parity_with_networkx(ds_all):
    s = connect_store(ds_all, prefer="neo4j"); assert s.backend == "neo4j"
    s.clear(); s.init_schema(); s.ingest(ds_all)
    assert s.stats() == {"backend": "neo4j", "n_nodes": len(ds_all.accounts), "n_edges": len(ds_all.txns)}
    ref = NetworkXStore(ds_all); a = ds_all.accounts[ds_all.accounts.is_mule_gt == 1].account_id.iloc[0]
    assert {n["id"] for n in s.neighbourhood(a, 1, 1000)["nodes"]} == {n["id"] for n in ref.neighbourhood(a, 1, 1000)["nodes"]}
