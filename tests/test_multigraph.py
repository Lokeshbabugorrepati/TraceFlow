"""Requirement A: every transaction is preserved through construction, serialization, analysis and API."""
import json, numpy as np, pandas as pd, pytest
from fastapi.testclient import TestClient
from graphguard.api.main import create_app
from graphguard.generator.generate import Dataset
from graphguard.graph.build import aggregate_edges, build_digraph
from graphguard.graph.features import build_feature_table
from graphguard.graph.multigraph import build_multigraph, collapse, dumps, loads, to_transactions
from graphguard.store.factory import connect_store
from graphguard.store.neo4j_store import Neo4jStore
from graphguard.store.networkx_store import NetworkXStore


def test_construction_keeps_each_parallel_transaction(toy):
    M = build_multigraph(toy.accounts, toy.txns)
    assert M.number_of_edges() == 5 and len(M["A"]["B"]) == 3
    assert set(M["A"]["B"]) == {"T1", "T2", "T3"}                      # keyed by txn_id; two have identical amounts
    for _, r in toy.txns.iterrows():
        e = M[r.src][r.dst][r.txn_id]
        assert (e["amount"], e["ts"], e["channel"], e["txn_type"]) == (r.amount, r.ts, r.channel, r.txn_type)


def test_a_plain_digraph_would_have_lost_data_but_the_view_does_not(toy):
    import networkx as nx
    naive = nx.DiGraph(); [naive.add_edge(r.src, r.dst, amount=r.amount) for r in toy.txns.itertuples()]
    assert naive.number_of_edges() == 3 < len(toy.txns) == 5                 # demonstrates the overwrite problem
    G = build_digraph(toy.accounts, toy.txns)
    assert G["A"]["B"]["n_txn"] == 3 and G["A"]["B"]["amount"] == pytest.approx(2250.5) and G["A"]["B"]["txn_ids"] == ["T1", "T2", "T3"]


def test_duplicate_transaction_ids_rejected(toy):
    dup = pd.concat([toy.txns, toy.txns.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError):
        build_multigraph(toy.accounts, dup)


def test_serialization_roundtrips_losslessly(toy, tmp_path):
    M = build_multigraph(toy.accounts, toy.txns); M2 = loads(dumps(M))
    pd.testing.assert_frame_equal(to_transactions(M), to_transactions(M2))
    toy.save(tmp_path); L = Dataset.load(tmp_path)
    assert sorted(L.txns.txn_id) == sorted(toy.txns.txn_id) and L.txns.amount.sum() == pytest.approx(toy.txns.amount.sum())


def test_real_dataset_has_parallel_edges_and_survives_roundtrip(ds_all, tmp_path):
    e = aggregate_edges(ds_all.txns)
    assert (e.n_txn > 1).sum() > 100 and e.n_txn.sum() == len(ds_all.txns)
    M = build_multigraph(ds_all.accounts, ds_all.txns); assert M.number_of_edges() == len(ds_all.txns)
    G = collapse(M); assert sum(len(d["txn_ids"]) for *_, d in G.edges(data=True)) == len(ds_all.txns)
    assert {t for *_, d in G.edges(data=True) for t in d["txn_ids"]} == set(ds_all.txns.txn_id)
    ds_all.save(tmp_path); assert len(Dataset.load(tmp_path).txns) == len(ds_all.txns)


def test_analysis_counts_every_parallel_transaction(toy, rails):
    X = build_feature_table(toy.accounts, toy.txns, rails, 2e6)
    assert X.loc["A", "n_out"] == 3 and X.loc["B", "n_in"] == 3 and X.loc["A", "amt_out"] == pytest.approx(2250.5)
    assert X.loc["B", "in_deg"] == 1 and X.loc["B", "unique_sender_share"] == pytest.approx(1 / 3)   # 1 sender, 3 transactions
    assert X.loc["B", "reciprocity"] > 0


def test_store_and_api_return_every_transaction(toy):
    s = NetworkXStore(toy); assert s.stats()["n_edges"] == 5
    assert [t["txn_id"] for t in s.transactions("A", "out")] == ["T3", "T2", "T1"]          # newest first, none lost
    app = create_app(store=connect_store(toy, prefer="networkx"), rails=None); c = TestClient(app)
    assert c.get("/graph/stats").json()["n_edges"] == 5
    assert {t["txn_id"] for t in c.get("/graph/transactions/B").json()["transactions"]} == {"T1", "T2", "T3", "T4", "T5"}
    e = next(e for e in c.get("/graph/neighbourhood/A").json()["edges"] if (e["src"], e["dst"]) == ("A", "B"))
    assert e["n_txn"] == 3 and sorted(e["txn_ids"]) == ["T1", "T2", "T3"]


def test_neo4j_ingest_sends_one_relationship_per_transaction(toy):
    class D:
        log = []
        def session(self, **k):
            outer = self
            class S:
                def __enter__(s): return s
                def __exit__(s, *a): return False
                def run(s, q, **p): outer.log.append((q, p)); return type("R", (), {"data": lambda _: []})()
            return S()
    d = D(); Neo4jStore(d).ingest(toy)
    rows = [r for q, p in d.log if "TRANSFER" in q for r in p["rows"]]
    assert len(rows) == 5 and len({r["txn_id"] for r in rows}) == 5 and sum(r["src"] == "A" and r["dst"] == "B" for r in rows) == 3
    assert all("MERGE (s)-[t:TRANSFER {txn_id: row.txn_id}]" in q for q, _ in d.log if "TRANSFER" in q)
